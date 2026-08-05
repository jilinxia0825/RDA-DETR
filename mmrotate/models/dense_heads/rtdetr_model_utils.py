# Copyright (c) OpenMMLab. All rights reserved.

import math
import copy
import time
import torch.multiprocessing as mp

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from multiprocessing import get_context

from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors

from ..utils.rtdetr_utils import deformable_attention_core_func, get_activation, inverse_sigmoid

def obb2poly_tr(rboxes):
    """Convert oriented bounding boxes to polygons.

    Args:
        obbs (torch.Tensor): [x_ctr,y_ctr,w,h,angle]

    Returns:
        polys (torch.Tensor): [x0,y0,x1,y1,x2,y2,x3,y3]
    """
    x = rboxes[..., 0]
    y = rboxes[..., 1]
    w = rboxes[..., 2]
    h = rboxes[..., 3]
    a = rboxes[..., 4]
    cosa = torch.cos(a)
    sina = torch.sin(a)
    wx, wy = w / 2 * cosa, w / 2 * sina
    hx, hy = -h / 2 * sina, h / 2 * cosa
    p1x, p1y = x - wx - hx, y - wy - hy
    p2x, p2y = x + wx - hx, y + wy - hy
    p3x, p3y = x + wx + hx, y + wy + hy
    p4x, p4y = x - wx + hx, y - wy + hy
    return torch.stack([p1x, p1y, p2x, p2y, p3x, p3y, p4x, p4y], dim=2)

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, act='relu'):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class ContextAngleGate(nn.Module):
    def __init__(self, dim=256, hid_ratio=0.5, num_layers=2, act='relu'):
        super().__init__()
        hid = max(32, int(dim * hid_ratio))
        self.ln = nn.LayerNorm(dim)
        self.mlp = MLP(dim, hid, 1, num_layers=num_layers, act=act)   # 每个 query 一个标量门控
        self.sigmoid = nn.Sigmoid()

    def forward(self, q_raw):
        # q_raw: (B, N, 256)
        x = self.ln(q_raw)
        g = self.mlp(x)               # (B, N, 1)
        gamma = self.sigmoid(g)       # [0,1]
        return gamma

def create_graph_and_attention_mask_parallel(batch_size, ref_points_detach, tgt, k_layers_neighbors, spatial_k_neighbors, nproc=4):
    ref_points_detach = ref_points_detach.cpu()
    tgt = tgt.cpu()

    pool = get_context('spawn').Pool(nproc)
    results = pool.starmap(create_graph_and_attention_mask,
                           [(ref_points_detach[i], tgt[i], k_layers_neighbors, spatial_k_neighbors) for i in
                            range(batch_size)])

    results = torch.stack(results, dim=0)
    return results

def create_graph_and_attention_mask(ref_points_detach, tgt, k_layers_neighbors=5, spatial_k_neighbors=10):
    num_queries = tgt.shape[0]
    attention_mask = torch.zeros(num_queries, num_queries, dtype=torch.bool, device=tgt.device)

    # Step 1: 基于 (x, y) 坐标生成三角网
    xy_coords = ref_points_detach[:, :2].numpy()  # (batch_size, num_queries, 2)
    # Step 2: 对每个 batch 进行三角网生成与图构建
    tri = Delaunay(xy_coords)

    # 获取三角网的邻接关系
    neighbors = {}
    for simplex in tri.simplices:
        for i in range(3):
            for j in range(i + 1, 3):
                if simplex[i] not in neighbors:
                    neighbors[simplex[i]] = set()
                if simplex[j] not in neighbors:
                    neighbors[simplex[j]] = set()
                neighbors[simplex[i]].add(simplex[j])
                neighbors[simplex[j]].add(simplex[i])

    # Step 3: 计算 k 层邻居
    # 使用 BFS 或 DFS 计算每个节点的 k 层邻居
    layers = torch.zeros((num_queries, num_queries), dtype=torch.bool)
    for node in range(num_queries):
        visited = [False] * num_queries
        queue = [(node, 0)]  # (当前节点, 当前层数)
        visited[node] = True
        while queue:
            current_node, level = queue.pop(0)
            if level < k_layers_neighbors:
                for neighbor in neighbors.get(current_node, []):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append((neighbor, level + 1))

        # 更新该节点对应的 k 层邻居
        for i in range(num_queries):
            if visited[i]:
                layers[node, i] = True

        # Step 4: 计算 k 近邻（基于特征空间）
    # tgt_features = tgt.cpu().numpy()  # (num_queries, feature_dim)
    # nbrs = NearestNeighbors(n_neighbors=spatial_k_neighbors, algorithm='ball_tree').fit(tgt_features)
    # _, indices = nbrs.kneighbors(tgt_features)

    # 更新 attention mask
    for i in range(num_queries):
        for j in range(num_queries):
            # if layers[i, j] or j in indices[i]:
            if layers[i, j]:
                attention_mask[i, j] = True

    result = ~attention_mask

    return result

class MSDeformableAttention(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, num_levels=4, num_points=4, is_output_sampl_locs=False):
        """
        Multi-Scale Deformable Attention Module
        """
        super(MSDeformableAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.total_points = num_heads * num_levels * num_points

        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2,)
        self.attention_weights = nn.Linear(embed_dim, self.total_points)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)

        self.ms_deformable_attn_core = deformable_attention_core_func

        self.is_output_sampl_locs = is_output_sampl_locs

        self.init_weights()

    def init_weights(self):
        # sampling_offsets
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 1, 2).tile([1, self.num_levels, self.num_points, 1])
        scaling = torch.arange(1, self.num_points + 1, dtype=torch.float32).reshape(1, 1, -1, 1)
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()

        # attention_weights
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)

        # proj
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)


    def forward(self,
                query,
                reference_points,
                value,
                value_spatial_shapes,
                value_mask=None):
        """
        Args:
            query (Tensor): [bs, query_length, C]
            reference_points (Tensor): [bs, query_length, n_levels, 2], range in [0, 1], top-left (0,0),
                bottom-right (1, 1), including padding area
            value (Tensor): [bs, value_length, C]
            value_spatial_shapes (List): [n_levels, 2], [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
            value_level_start_index (List): [n_levels], [0, H_0*W_0, H_0*W_0+H_1*W_1, ...]
            value_mask (Tensor): [bs, value_length], True for non-padding elements, False for padding elements

        Returns:
            output (Tensor): [bs, Length_{query}, C]
        """
        bs, Len_q = query.shape[:2]
        Len_v = value.shape[1]

        value = self.value_proj(value)
        if value_mask is not None:
            value_mask = value_mask.astype(value.dtype).unsqueeze(-1)
            value *= value_mask
        value = value.reshape(bs, Len_v, self.num_heads, self.head_dim)

        sampling_offsets = self.sampling_offsets(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points)
        attention_weights = F.softmax(attention_weights, dim=-1).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.tensor(value_spatial_shapes) #
            offset_normalizer = offset_normalizer.flip([1]).reshape(
                1, 1, 1, self.num_levels, 1, 2)
            sampling_locations = reference_points.reshape(
                bs, Len_q, 1, self.num_levels, 1, 2
            ) + sampling_offsets / offset_normalizer
        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2] + sampling_offsets /
                self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5) #采样点数量越多，采样点之间的距离应该越小，根据num_points 进行缩放，可以确保每个采样点之间的距离合理
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".
                format(reference_points.shape[-1]))

        output = self.ms_deformable_attn_core(value, value_spatial_shapes, sampling_locations, attention_weights)
        sampling_locations = sampling_locations.reshape(bs, Len_q, -1, 2)

        output = self.output_proj(output)

        if self.is_output_sampl_locs and (not self.training):
            return output, sampling_locations
        else:
            return output

class RotatedMSDeformableAttention(nn.Module):

    def __init__(self, embed_dim=256, num_heads=8, num_levels=4, num_points=4, is_output_sampl_locs=False):

        super(RotatedMSDeformableAttention, self).__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.total_points = num_heads * num_levels * num_points

        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        self.attention_weights = nn.Linear(embed_dim, self.total_points)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)

        self.ms_deformable_attn_core = deformable_attention_core_func
        self.is_output_sampl_locs = is_output_sampl_locs

        self.init_weights()

    def init_weights(self) -> None:
        """Default initialization for Parameters of Module."""
        init.constant_(self.sampling_offsets.weight, 0)


        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 1, 2).tile([1, self.num_levels, self.num_points, 1])
        scaling = torch.arange(1, self.num_points + 1, dtype=torch.float32).reshape(1, 1, -1, 1)
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()

        # attention_weights
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)

        # proj
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)

    def forward(self,
                query,
                reference_points,
                reference_angles,
                value,
                value_spatial_shapes,
                value_mask=None):

        bs, Len_q = query.shape[:2]
        Len_v = value.shape[1]

        value = self.value_proj(value)
        if value_mask is not None:
            value_mask = value_mask.astype(value.dtype).unsqueeze(-1)
            value *= value_mask
        value = value.reshape(bs, Len_v, self.num_heads, self.head_dim)

        sampling_offsets = self.sampling_offsets(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points)
        attention_weights = F.softmax(attention_weights, dim=-1).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points)

        rotate_part1 = torch.cat((torch.cos(reference_angles), torch.sin(reference_angles)), dim=-1)
        rotate_part2 = torch.cat((-torch.sin(reference_angles), torch.cos(reference_angles)), dim=-1)
        rotate_matrix = torch.stack((rotate_part1, rotate_part2), dim=-2)
        # sampling_offsets_rot = torch.matmul(sampling_offsets.unsqueeze(-2), rotate_matrix).squeeze(-2)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.tensor(value_spatial_shapes).to(reference_points.device)  #
            offset_normalizer = offset_normalizer.flip([1]).reshape(
                1, 1, 1, self.num_levels, 1, 2)
            sampling_locations = (reference_points[:, :, None, :, None, :] +
                                  torch.matmul(sampling_offsets, rotate_matrix[:, :, None, None]) / offset_normalizer)

        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                    reference_points[:, :, None, :, None, :2] + torch.matmul(
                sampling_offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5, rotate_matrix[:, :, None, None]))
                # 采样点数量越多，采样点之间的距离应该越小，根据num_points 进行缩放，可以确保每个采样点之间的距离合理
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".
                format(reference_points.shape[-1]))

        output = self.ms_deformable_attn_core(value, value_spatial_shapes, sampling_locations, attention_weights)
        sampling_locations = sampling_locations.reshape(bs, Len_q, -1, 2)

        output = self.output_proj(output)

        if self.is_output_sampl_locs and (not self.training):
            return output, sampling_locations
        else:
            return output

class DecoupleMultiHeadDeformaAttn(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, num_levels=4, num_points=4, is_output_sampl_locs=False):

        super(DecoupleMultiHeadDeformaAttn, self).__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = 2
        self.total_points = num_heads * num_levels * self.num_points

        self.value_dim = 512
        self.value_proj = nn.Linear(embed_dim, self.value_dim)

        self.reg_sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        self.cls_sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        self.reg_attention_weights = nn.Linear(embed_dim, self.total_points)
        self.cls_attention_weights = nn.Linear(embed_dim, self.total_points)

        self.cls_output_proj = nn.Linear(self.value_dim // 2, embed_dim)
        self.reg_output_proj = nn.Linear(self.value_dim // 2, embed_dim)

        self.ms_deformable_attn_core = deformable_attention_core_func
        self.is_output_sampl_locs = is_output_sampl_locs

        self.init_weights()

    def _build_uniform_dirs(self, H, device=None, dtype=torch.float32, delta=0.0):
        thetas = torch.arange(H, dtype=dtype, device=device) * (2.0 * math.pi / H) + delta
        dirs = torch.stack([thetas.cos(), thetas.sin()], dim=-1)
        dirs = dirs / dirs.abs().max(dim=-1, keepdim=True).values
        return dirs  # (H, 2)

    def _tile_with_radii(self, dirs, L, K, r_min, r_max):
        H = dirs.shape[0]
        grid = dirs.view(H, 1, 1, 2).tile([1, L, K, 1])
        radii = torch.linspace(r_min, r_max, K, dtype=dirs.dtype, device=dirs.device).view(1, 1, K, 1)
        return (grid * radii).flatten()

    def init_weights(self) -> None:
        """Default initialization for Parameters of Module."""

        H, L, K = self.num_heads, self.num_levels, self.num_points
        dev = self.reg_sampling_offsets.bias.device
        dt = self.reg_sampling_offsets.bias.dtype

        init.constant_(self.reg_sampling_offsets.weight, 0)
        init.constant_(self.cls_sampling_offsets.weight, 0)

        # 方向：两支各自均匀覆盖整周（如需交错可设 delta=math.pi/H）
        dirs_reg = self._build_uniform_dirs(H, device=dev, dtype=dt, delta=0.0)
        dirs_cls = self._build_uniform_dirs(H, device=dev, dtype=dt, delta=0.0)

        # 半径：reg 略大（贴边），cls 略小（偏内部）
        reg_bias = self._tile_with_radii(dirs_reg, L, K, r_min=0.75, r_max=1.25)
        cls_bias = self._tile_with_radii(dirs_cls, L, K, r_min=0.25, r_max=0.75)

        self.reg_sampling_offsets.bias.data.copy_(reg_bias.to(dt))
        self.cls_sampling_offsets.bias.data.copy_(cls_bias.to(dt))

        # attention weights
        init.constant_(self.reg_attention_weights.weight, 0)
        init.constant_(self.reg_attention_weights.bias, 0)
        init.constant_(self.cls_attention_weights.weight, 0)
        init.constant_(self.cls_attention_weights.bias, 0)

        # value proj
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)

        # output proj
        init.xavier_uniform_(self.reg_output_proj.weight)
        init.constant_(self.reg_output_proj.bias, 0)
        init.xavier_uniform_(self.cls_output_proj.weight)
        init.constant_(self.cls_output_proj.bias, 0)

    def forward(self,
                query,
                reference_points,
                value,
                value_spatial_shapes,
                value_mask=None,
                reference_angles=None):

        bs, Len_q = query.shape[:2]
        Len_v = value.shape[1]

        # === Project input value
        value = self.value_proj(value)
        if value_mask is not None:
            value_mask = value_mask.to(dtype=value.dtype).unsqueeze(-1)
            value *= value_mask

        head_dim_each = self.value_dim // (2 * self.num_heads)  # = 512 / (2*8) = 32
        value = value.view(bs, Len_v, 2, self.num_heads, head_dim_each)  # (B, Lv, 2, 8, 32)
        value_reg = value[:, :, 0]  # (B, Lv, 8, 32)
        value_cls = value[:, :, 1]  # (B, Lv, 8, 32)

        # === Sampling offsets
        sampling_offsets_reg = self.reg_sampling_offsets(query).view(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2)
        sampling_offsets_cls = self.cls_sampling_offsets(query).view(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2)

        # === Attention weights
        attn_weights_reg = self.reg_attention_weights(query).view(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points)
        attn_weights_reg = F.softmax(attn_weights_reg, dim=-1).view(bs, Len_q, self.num_heads, self.num_levels, self.num_points)

        attn_weights_cls = self.cls_attention_weights(query).view(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points)
        attn_weights_cls = F.softmax(attn_weights_cls, dim=-1).view(bs, Len_q, self.num_heads, self.num_levels, self.num_points)

        if reference_angles is not None:
            c, s = torch.cos(reference_angles), torch.sin(reference_angles)
            rotate_matrix = torch.stack(
                [torch.cat([c, s], dim=-1),
                 torch.cat([-s, c], dim=-1)], dim=-2)  # (B, Lq, 2, 2)
        else:
            rotate_matrix = None

        if reference_points.shape[-1] == 2:
            # dtype 与 offsets 对齐，device 与 reference_points 对齐
            # value_spatial_shapes: Tensor[[H1,W1],[H2,W2],...], L×2 或等价
            offset_normalizer = torch.as_tensor(
                value_spatial_shapes, dtype=value.dtype, device=reference_points.device
            ).flip([1]).view(1, 1, 1, self.num_levels, 1, 2)  # -> (1,1,1,L,1,2)

            def apply_loc(offsets):
                if rotate_matrix is not None:
                    offs = torch.matmul(offsets, rotate_matrix[:, :, None, None])
                else:
                    offs = offsets
                return reference_points[:, :, None, :, None, :] + offs / offset_normalizer

            sampling_locations_reg = apply_loc(sampling_offsets_reg)
            sampling_locations_cls = apply_loc(sampling_offsets_cls)

            # ---- 框参考：无需 offset_normalizer，直接复用 rotate_matrix ----
        elif reference_points.shape[-1] == 4:
            def apply_loc_box(offsets):
                base = (offsets / self.num_points) * reference_points[:, :, None, :, None, 2:] * 0.5
                if rotate_matrix is not None:
                    base = torch.matmul(base, rotate_matrix[:, :, None, None])
                return reference_points[:, :, None, :, None, :2] + base

            sampling_locations_reg = apply_loc_box(sampling_offsets_reg)
            sampling_locations_cls = apply_loc_box(sampling_offsets_cls)

        else:
            raise ValueError("Last dim of reference_points must be 2 or 4.")

        # === Apply deformable attention for reg (前), cls (后)
        out_reg = self.ms_deformable_attn_core(
            value_reg, value_spatial_shapes, sampling_locations_reg, attn_weights_reg)

        out_cls = self.ms_deformable_attn_core(
            value_cls, value_spatial_shapes, sampling_locations_cls, attn_weights_cls)

        # === Output projection
        out_reg = self.reg_output_proj(out_reg)
        out_cls = self.cls_output_proj(out_cls)

        if self.is_output_sampl_locs and (not self.training):
            return out_reg, out_cls, sampling_locations_reg, sampling_locations_cls
        else:
            return out_reg, out_cls


class MSDecoupledAttention(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, num_levels=4, num_points=4,):
        """
        Multi-Scale Deformable Attention Module
        """
        super(MSDeformableAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.total_points = num_heads * num_levels * num_points

        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        self.cls_sampling_offsets = nn.Linear(embed_dim, self.total_points * 2,)
        self.loc_sampling_offsets = nn.Linear(embed_dim, self.total_points * 2, )
        self.cls_attention_weights = nn.Linear(embed_dim, self.total_points)
        self.loc_attention_weights = nn.Linear(embed_dim, self.total_points)

        self.cls_output_proj = nn.Linear(embed_dim, embed_dim)
        self.loc_output_proj = nn.Linear(embed_dim, embed_dim)
        self.query_proj = nn.Linear(embed_dim, 2*embed_dim)

        self.value_proj = nn.Linear(embed_dim, embed_dim)

        self.ms_deformable_attn_core = deformable_attention_core_func

        self._reset_parameters()

    def _reset_parameters(self):
        # sampling_offsets
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 1, 2).tile([1, self.num_levels, self.num_points, 1])
        scaling = torch.arange(1, self.num_points + 1, dtype=torch.float32).reshape(1, 1, -1, 1)
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()

        # attention_weights
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)

        # proj
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)

    def forward(self,
                query,
                reference_points,
                value,
                value_spatial_shapes,
                value_mask=None):
        """
        Args:
            query (Tensor): [bs, query_length, C]
            reference_points (Tensor): [bs, query_length, n_levels, 2], range in [0, 1], top-left (0,0),
                bottom-right (1, 1), including padding area
            value (Tensor): [bs, value_length, C]
            value_spatial_shapes (List): [n_levels, 2], [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
            value_level_start_index (List): [n_levels], [0, H_0*W_0, H_0*W_0+H_1*W_1, ...]
            value_mask (Tensor): [bs, value_length], True for non-padding elements, False for padding elements

        Returns:
            output (Tensor): [bs, Length_{query}, C]
        """
        bs, Len_q = query.shape[:2]
        Len_v = value.shape[1]

        q = self.query_proj(query)
        q_loc, q_cls, = q.chunk(2, dim=-1)

        value = self.value_proj(value)
        if value_mask is not None:
            value_mask = value_mask.astype(value.dtype).unsqueeze(-1)
            value *= value_mask
        value = value.reshape(bs, Len_v, self.num_heads, self.head_dim)

        #loc分支
        loc_sampling_offsets = self.loc_sampling_offsets(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2)
        loc_attention_weights = self.loc_attention_weights(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points)
        loc_attention_weights = F.softmax(loc_attention_weights, dim=-1).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.tensor(value_spatial_shapes)  #
            offset_normalizer = offset_normalizer.flip([1]).reshape(
                1, 1, 1, self.num_levels, 1, 2)
            loc_sampling_locations = reference_points.reshape(
                bs, Len_q, 1, self.num_levels, 1, 2
            ) + loc_sampling_offsets / offset_normalizer
        elif reference_points.shape[-1] == 4:
            loc_sampling_locations = (
                    reference_points[:, :, None, :, None, :2] + loc_sampling_offsets /
                    self.num_points * reference_points[:, :, None, :, None,
                                      2:] * 0.5)  # 采样点数量越多，采样点之间的距离应该越小，根据num_points 进行缩放，可以确保每个采样点之间的距离合理
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".
                format(reference_points.shape[-1]))

        loc_output = self.ms_deformable_attn_core(value, value_spatial_shapes, loc_sampling_locations, loc_attention_weights)

        loc_output = self.output_proj(loc_output)

        sampling_offsets = self.sampling_offsets(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points, 2)
        attention_weights = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, self.num_levels * self.num_points)
        attention_weights = F.softmax(attention_weights, dim=-1).reshape(
            bs, Len_q, self.num_heads, self.num_levels, self.num_points)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.tensor(value_spatial_shapes) #
            offset_normalizer = offset_normalizer.flip([1]).reshape(
                1, 1, 1, self.num_levels, 1, 2)
            sampling_locations = reference_points.reshape(
                bs, Len_q, 1, self.num_levels, 1, 2
            ) + sampling_offsets / offset_normalizer
        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2] + sampling_offsets /
                self.num_points * reference_points[:, :, None, :, None, 2:] * 0.5) #采样点数量越多，采样点之间的距离应该越小，根据num_points 进行缩放，可以确保每个采样点之间的距离合理
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".
                format(reference_points.shape[-1]))

        output = self.ms_deformable_attn_core(value, value_spatial_shapes, sampling_locations, attention_weights)

        output = self.output_proj(output)

        return output

class AgentAttention(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, query_num=500, agent_num=200, dropout=0.,
                 agent_gene_type='linear_trans', **kwargs):
        super(AgentAttention, self).__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.agent_num = agent_num
        self.dropout = dropout
        # self.batch_first = batch_first
        self.head_dim = embed_dim // num_heads
        # self.scale = self.head_dim ** -0.5
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)

        self.softmax = nn.Softmax(dim=-1)

        self.agent_gene_type = agent_gene_type
        assert agent_gene_type in ['linear_trans', 'attention']

        if agent_gene_type == 'linear_trans':
            self.query_to_agent = nn.Linear(query_num, agent_num)
        if agent_gene_type == 'attention':
            # 用于生成 attention logits：QW
            self.attn_proj = nn.Linear(embed_dim, agent_num)

        # Dropout layer
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.init_weights()

    def init_weights(self):

        if self.agent_gene_type == 'linear_trans':
            init.xavier_uniform_(self.query_to_agent.weight)
            init.constant_(self.query_to_agent.bias, 0)
        if self.agent_gene_type == 'attention':
            init.xavier_uniform_(self.attn_proj.weight)
            init.constant_(self.attn_proj.bias, 0)

        # proj
        init.xavier_uniform_(self.q_proj.weight)
        init.constant_(self.q_proj.bias, 0)
        init.xavier_uniform_(self.k_proj.weight)
        init.constant_(self.k_proj.bias, 0)
        init.xavier_uniform_(self.v_proj.weight)
        init.constant_(self.v_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)

    def forward(self, query, key, value):

        b, n, c = query.shape
        # 检查key和value的形状
        assert key.shape == value.shape, "key and value must have the same shape"

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # 获得agent_query
        if self.agent_gene_type == 'linear_trans':
            # 需要调整q的形状以适应线性层
            q_for_agent = q.permute(0, 2, 3, 1)  # (b, n, head_dim, num_heads)
            q_for_agent = q_for_agent.reshape(b, n, -1)  # (b, n, head_dim*num_heads)
            q_for_agent = q_for_agent.permute(0, 2, 1)  # (4, 256, 500)
            agent_query = self.query_to_agent(q_for_agent).permute(0, 2, 1)   # (b, agent_num, head_dim*num_heads)
            agent_query = agent_query.reshape(b, self.agent_num, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        if self.agent_gene_type == 'attention':
            # 1. 计算 attention logits: A = QW
            # q shape: (b, num_heads, n, head_dim)
            # 首先 reshape 回 (b, n, c)
            q_for_attn = q.permute(0, 2, 1, 3).reshape(b, n, -1)  # shape: (b, n, c)

            attn_logits = self.attn_proj(q_for_attn)  # shape: (b, n, agent_num)

            # 2. 计算 attention 权重: S = softmax(A)
            attn_weights = self.softmax(attn_logits)  # shape: (b, n, agent_num)

            # 3. 加权求和: A_final = (S^T)Q
            agent_query = torch.einsum('bna,bnd->bad', attn_weights, q_for_attn)  # (b, agent_num, c)

            # reshape 回多头注意力格式: (b, num_heads, agent_num, head_dim)
            agent_query = agent_query.reshape(b, self.agent_num, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # agent_attn = self.softmax((agent_query * self.scale) @ k.transpose(-2, -1))
        agent_attn = self.softmax(agent_query @ k.transpose(-2, -1))
        agent_attn = self.attn_drop(agent_attn)
        agent_v = agent_attn @ v

        # q_attn = self.softmax((q * self.scale) @ agent_query.transpose(-2, -1))
        q_attn = self.softmax(q @ agent_query.transpose(-2, -1))
        q_attn = self.attn_drop(q_attn)
        tgt = q_attn @ agent_v

        tgt = tgt.transpose(1, 2).reshape(b, n, c)
        tgt = self.output_proj(tgt)
        tgt = self.proj_drop(tgt)

        return tgt

class TransformerDecoderLayer(nn.Module):
    def __init__(self,
                 d_model=256,
                 n_head=8,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 n_levels=4,
                 n_points=4,
                 agent_attention_cfg=None,
                 is_rot_deform_attn=False,
                 is_output_sampl_locs=False,
                 ):
        super(TransformerDecoderLayer, self).__init__()

        # self attention
        self.agent_attention_cfg = agent_attention_cfg
        self.mha_self_attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True)
        if agent_attention_cfg is None:
            self.self_attn = self.mha_self_attn

        else:
            agent_num = agent_attention_cfg['agent_num']
            query_num = agent_attention_cfg['num_queries']
            agent_gene_type = agent_attention_cfg['agent_gene_type']

            # 确保 agent_num 小于 query_num
            assert agent_num < query_num, f"agent_num {agent_num} should be smaller than query_num {query_num}"

            self.self_attn = AgentAttention(d_model, n_head, query_num=query_num, agent_num=agent_num,
                                            dropout=dropout, agent_gene_type = agent_gene_type, use_agent_bias=False)
            if is_rot_deform_attn:
                self.context_gate = ContextAngleGate(dim=256, hid_ratio=0.5)


        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention
        self.is_rot_deform_attn = is_rot_deform_attn
        if is_rot_deform_attn:
            self.cross_attn = RotatedMSDeformableAttention(d_model, n_head, n_levels, n_points, is_output_sampl_locs=is_output_sampl_locs)
        else:
            self.cross_attn = MSDeformableAttention(d_model, n_head, n_levels, n_points, is_output_sampl_locs=is_output_sampl_locs)
        self.is_output_sampl_locs = is_output_sampl_locs

        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = getattr(F, activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        # self._reset_parameters()

    # def _reset_parameters(self):
    #     linear_init_(self.linear1)
    #     linear_init_(self.linear2)
    #     xavier_uniform_(self.linear1.weight)
    #     xavier_uniform_(self.linear2.weight)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        return self.linear2(self.dropout3(self.activation(self.linear1(tgt))))

    def forward(self,
                tgt,
                reference_points,
                memory,
                memory_spatial_shapes,
                attn_mask=None,
                memory_mask=None,
                query_pos_embed=None,
                reference_angle=None,
                num_denoising=0):

        if getattr(self, "is_rot_deform_attn", False):
            assert reference_angle is not None, "`reference_angles` must be provided when `is_rot_deform_attn=True`"

        # self attention
        q_raw = tgt.clone()
        q = k = self.with_pos_embed(tgt, query_pos_embed)

        # if attn_mask is not None:
        #     attn_mask = torch.where(
        #         attn_mask.to(torch.bool),
        #         torch.zeros_like(attn_mask),
        #         torch.full_like(attn_mask, float('-inf'), dtype=tgt.dtype))

        if self.agent_attention_cfg is not None and num_denoising > 0:
            dn_q = q[:, :num_denoising]
            dn_k = k[:, :num_denoising]
            dn_v = tgt[:, :num_denoising]
            dn_attn_mask = None if attn_mask is None else attn_mask[:num_denoising, :num_denoising]
            dn_tgt2, _ = self.mha_self_attn(
                dn_q, dn_k, value=dn_v, attn_mask=dn_attn_mask)

            match_q = q[:, num_denoising:]
            match_k = k[:, num_denoising:]
            match_v = tgt[:, num_denoising:]
            if match_q.shape[1] > 0:
                match_tgt2 = self.self_attn(match_q, match_k, value=match_v)
                tgt2 = torch.cat([dn_tgt2, match_tgt2], dim=1)
            else:
                tgt2 = dn_tgt2
        elif self.agent_attention_cfg is not None:
            tgt2 = self.self_attn(q, k, value=tgt)
        else:
            tgt2, _ = self.mha_self_attn(q, k, value=tgt, attn_mask=attn_mask)

        tgt = tgt + self.dropout1(tgt2) # Add
        tgt = self.norm1(tgt) # Norm

        if self.is_rot_deform_attn:
            q_cross = tgt.clone()
            if self.agent_attention_cfg is not None:
                q_smooth = tgt
                gamma = self.context_gate(q_raw)
                q_cross = (1 - gamma) * q_raw + gamma * q_smooth

            cross_out = self.cross_attn( \
                self.with_pos_embed(q_cross, query_pos_embed),
                reference_points,
                reference_angle,
                memory,
                memory_spatial_shapes,
                memory_mask)
        else:
            cross_out = self.cross_attn( \
                self.with_pos_embed(tgt, query_pos_embed),
                reference_points,
                memory,
                memory_spatial_shapes,
                memory_mask)

        if isinstance(cross_out, tuple):
            tgt2, sampl_locs = cross_out  # 只会在 eval + flag=True 才走到
        else:
            tgt2, sampl_locs = cross_out, None

        tgt = tgt + self.dropout2(tgt2) # Add
        tgt = self.norm2(tgt)  # Norm

        # ffn
        tgt2 = self.forward_ffn(tgt)
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)

        if (sampl_locs is not None) and self.is_output_sampl_locs and (not self.training):
            return tgt, sampl_locs
        else:
            return tgt

def get_proposal_pos_embed(proposals, num_pos_feats=128, temperature=10000):
    """Get the position embedding of proposal."""
    scale = 2 * math.pi
    dim_t = torch.arange(
        num_pos_feats, dtype=torch.float32, device=proposals.device)
    dim_t = temperature**(2 * (dim_t // 2) / num_pos_feats)
    # N, L, 4
    proposals = proposals.sigmoid() * scale
    # N, L, 4, 128
    pos = proposals[:, :, :, None] / dim_t
    # N, L, 4, 64, 2
    pos = torch.stack((pos[:, :, :, 0::2].sin(), pos[:, :, :, 1::2].cos()),
                      dim=4).flatten(2)
    return pos

class TransformerDecoder(nn.Module):
    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1):
        super(TransformerDecoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx

    def forward(self,
                tgt,
                ref_points_unact,
                memory,
                memory_spatial_shapes,
                bbox_head,
                score_head,
                query_pos_head,
                attn_mask=None,
                memory_mask=None,
                num_denoising=0):
        output = tgt
        dec_out_bboxes = []
        dec_out_logits = []

        ref_points_detach = F.sigmoid(ref_points_unact)
        # ref_points_detach = ref_points_unact
        # ref_points_detach = torch.cat([
        #     F.sigmoid(ref_points_unact[..., :4]),  # 对 (x, y, w, h) 归一化
        #     ref_points_unact[..., 4:].detach()  # 保留角度，防止梯度传递
        # ], dim=-1)

        for i, layer in enumerate(self.layers):
            ref_points_input = ref_points_detach.unsqueeze(2)
            query_pos_embed = query_pos_head(ref_points_detach)
            # query_pos_embed = query_pos_head(get_proposal_pos_embed(ref_points_detach))

            output = layer(output, ref_points_input, memory,
                           memory_spatial_shapes,
                           attn_mask, memory_mask, query_pos_embed,
                           num_denoising=num_denoising)

            # bbox_offsets = bbox_head[i](output)
            tmp = bbox_head[i](output)
            reference = inverse_sigmoid(ref_points_detach)
            if reference.shape[-1] == 4:
                tmp[..., :4] += reference
                new_reference_points = tmp[..., :4].sigmoid()
            # elif reference.shape[-1] == 8:
            #     tmp = obb2poly_tr(tmp)
            #     tmp += reference
            #     new_reference_points = tmp.sigmoid()
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
                new_reference_points = tmp[..., :2].sigmoid()

            # inter_ref_bbox = torch.cat([tmp[..., :4].sigmoid(), tmp[..., 4:]], dim=-1)
            inter_ref_bbox = tmp.sigmoid()
            if self.training:
                dec_out_logits.append(score_head[i](output))
                if i == 0:
                    dec_out_bboxes.append(inter_ref_bbox)
                else:
                    s = ref_points.shape[-1]
                    tmp_undetach = bbox_head[i](output)
                    reference_inverse = inverse_sigmoid(ref_points)
                    tmp_undetach[..., :s] += reference_inverse
                    inter_ref_bbox_undetach = tmp_undetach.sigmoid()
                    dec_out_bboxes.append(inter_ref_bbox_undetach)
                    # inter_ref_bbox_undetach = torch.cat([bbox_offsets[..., :s] + inverse_sigmoid(ref_points), bbox_offsets[..., s:]], dim=-1)
                    # dec_out_bboxes.append(inter_ref_bbox_undetach.sigmoid())
                    # dec_out_bboxes.append(torch.cat([F.sigmoid(bbox_offsets[..., :s] + inverse_sigmoid(ref_points)), bbox_offsets[..., s:]],
                    #               dim=-1))  # 不detach，动态预测

            elif i == self.eval_idx:
                dec_out_logits.append(score_head[i](output))
                dec_out_bboxes.append(inter_ref_bbox)
                break

            ref_points = new_reference_points
            ref_points_detach = new_reference_points.detach(
            ) if self.training else new_reference_points

        return torch.stack(dec_out_bboxes), torch.stack(dec_out_logits)

class DecoupleCrossAttnDecoderLayer(nn.Module):
    def __init__(self,
                 d_model=256,
                 n_head=8,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 n_levels=4,
                 n_points=4,
                 agent_attention_cfg=None,
                 is_rot_deform_attn=False,
                 is_refresh_loc=False
                 ):
        super(DecoupleCrossAttnDecoderLayer, self).__init__()

        # self attention
        self.agent_attention_cfg = agent_attention_cfg
        if agent_attention_cfg is None:
            self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        else:
            agent_num = agent_attention_cfg['agent_num']
            query_num = agent_attention_cfg['num_queries']
            agent_gene_type = agent_attention_cfg['agent_gene_type']

            # 确保 agent_num 小于 query_num
            assert agent_num < query_num, f"agent_num {agent_num} should be smaller than query_num {query_num}"

            self.self_attn = AgentAttention(d_model, n_head, query_num=query_num, agent_num=agent_num,
                                            dropout=dropout, agent_gene_type = agent_gene_type)

        self.is_rot_deform_attn = is_rot_deform_attn
        self.is_refresh_loc = is_refresh_loc
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # cross attention
        self.q_proj = nn.Linear(d_model, 2*d_model)

        # Location and classification attention + feedforward
        (self.loc_cross_attn, self.loc_norm2, self.loc_dropout2, self.loc_linear1, self.loc_activation, self.loc_dropout3,
         self.loc_linear2, self.loc_dropout4, self.loc_norm3) = self._create_attention_block(
            d_model, n_head, dim_feedforward, dropout, activation, n_levels, n_points)
        (self.cls_cross_attn, self.cls_norm2, self.cls_dropout2, self.cls_linear1, self.cls_activation,
         self.cls_dropout3, self.cls_linear2, self.cls_dropout4, self.cls_norm3) = self._create_attention_block(
            d_model, n_head, dim_feedforward, dropout, activation, n_levels, n_points)
        # Output transformation layer (512 -> 256)
        self.output_transform = nn.Linear(d_model*2, d_model)

        for block in [
            (self.loc_cross_attn, self.loc_linear1, self.loc_linear2),
            (self.cls_cross_attn, self.cls_linear1, self.cls_linear2)
        ]:
            attn_layer, l1, l2 = block
            if hasattr(attn_layer, 'init_weights'):
                attn_layer.init_weights()
            nn.init.xavier_uniform_(l1.weight)
            nn.init.constant_(l1.bias, 0.)
            nn.init.xavier_uniform_(l2.weight)
            nn.init.constant_(l2.bias, 0.)

    def init_weights(self):
        # q_proj
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.constant_(self.q_proj.bias, 0.)

        # output_transform
        nn.init.xavier_uniform_(self.output_transform.weight)
        nn.init.constant_(self.output_transform.bias, 0.)

        # Initialize all cross-attn & FFN blocks
        for block in [
            (self.loc_cross_attn, self.loc_linear1, self.loc_linear2),
            (self.cls_cross_attn, self.cls_linear1, self.cls_linear2)
        ]:
            attn_layer, l1, l2 = block
            if hasattr(attn_layer, 'init_weights'):
                attn_layer.init_weights()
            nn.init.xavier_uniform_(l1.weight)
            nn.init.constant_(l1.bias, 0.)
            nn.init.xavier_uniform_(l2.weight)
            nn.init.constant_(l2.bias, 0.)

    def _create_attention_block(self, d_model, n_head, dim_feedforward, dropout, activation, n_levels, n_points):
        # Helper function to create location or classification block
        if self.is_rot_deform_attn:
            cross_attn = RotatedMSDeformableAttention(d_model, n_head, n_levels, n_points)

        else:
            cross_attn = MSDeformableAttention(d_model, n_head, n_levels, n_points)

        norm2 = nn.LayerNorm(d_model)
        dropout2 = nn.Dropout(dropout)
        linear1 = nn.Linear(d_model, dim_feedforward)
        act = getattr(F, activation)
        dropout3 = nn.Dropout(dropout)
        linear2 = nn.Linear(dim_feedforward, d_model)
        dropout4 = nn.Dropout(dropout)
        norm3 = nn.LayerNorm(d_model)

        return cross_attn, norm2, dropout2, linear1, act, dropout3, linear2, dropout4, norm3

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def cross_attention_ffn_block(self, tgt, reference_points, reference_angle, memory, memory_spatial_shapes, memory_mask,
                                cross_attn, norm2, dropout2, linear1, activation, dropout3, linear2,
                                dropout4, norm3):
        # Cross Attention
        if self.is_rot_deform_attn:
            tgt2 = cross_attn(tgt, reference_points, reference_angle, memory, memory_spatial_shapes,
                              memory_mask)
        else:
            tgt2 = cross_attn(tgt, reference_points, memory, memory_spatial_shapes,
                              memory_mask)
        tgt = tgt + dropout2(tgt2)  # Add
        tgt = norm2(tgt)  # Norm

        # FFN
        tgt2 = linear2(dropout3(activation(linear1(tgt))))
        tgt = tgt + dropout4(tgt2)
        tgt = norm3(tgt)

        return tgt

    def forward(self,
                tgt,
                ref_points_detach,
                memory,
                memory_spatial_shapes,
                bbox_head,
                score_head,
                angle_head,
                query_pos_head,
                angle_coder=None,
                attn_mask=None,
                memory_mask=None,
                ref_angle_detach=None,
                ):

        reference_points = ref_points_detach.unsqueeze(2)
        reference_angle = ref_angle_detach[:, :, None]

        query_pos_embed = query_pos_head(ref_points_detach)
        # self attention
        q = k = self.with_pos_embed(tgt, query_pos_embed)
        if self.agent_attention_cfg is not None:
            tgt2 = self.self_attn(q, k, value=tgt)
        else:
            tgt2, _ = self.self_attn(q, k, value=tgt, attn_mask=attn_mask)

        tgt = tgt + self.dropout1(tgt2) # Add
        tgt = self.norm1(tgt) # Norm

        # cross attention
        tgt = self.q_proj(tgt)
        loc_tgt, cls_tgt = tgt.chunk(2, dim=-1)

        loc_tgt = self.with_pos_embed(loc_tgt, query_pos_embed)

        # location predict brunch
        # Process location prediction branch
        loc_tgt = self.cross_attention_ffn_block(loc_tgt, reference_points, reference_angle, memory, memory_spatial_shapes, memory_mask,
                                               self.loc_cross_attn, self.loc_norm2, self.loc_dropout2,
                                               self.loc_linear1, self.loc_activation, self.loc_dropout3,
                                               self.loc_linear2, self.loc_dropout4, self.loc_norm3)

        box_pred = bbox_head(loc_tgt)
        reference = inverse_sigmoid(ref_points_detach)

        if reference.shape[-1] == 4:
            box_pred[..., :4] += reference
            new_reference_points = box_pred[..., :4].sigmoid()
        else:
            assert reference.shape[-1] == 2
            box_pred[..., :2] += reference
            new_reference_points = box_pred[..., :2].sigmoid()

        box_pred = box_pred.sigmoid()

        angle_pred = angle_head(loc_tgt)

        # angle act
        coder_name = type(angle_coder).__name__
        if 'ACM' in coder_name or 'PSC' in coder_name:  # 判断是否包含 ACM 或 PSC
            angle_pred = torch.tanh(angle_pred)  # (N, 2, H/4, W/4)
        elif 'CSL' in coder_name:  # 判断是否包含 CSL
            angle_pred = torch.sigmoid(angle_pred)  # (N, 2, H/4, W/4)
        else:
            pass

        # angle decode
        angles_pred_decoded = []
        for b in range(tgt.shape[0]):
            batch_angle = angle_pred[b]  # shape: (500, 3)
            decoded = angle_coder.decode(batch_angle)  # shape: (500,)
            angles_pred_decoded.append(decoded)
        new_reference_angle = torch.stack(angles_pred_decoded, dim=0)

        if self.is_refresh_loc:
            new_ref_points = new_reference_points.unsqueeze(2)
            new_ref_angle = new_reference_angle[:, :, None]

            query_pos_embed = query_pos_head(new_reference_points)
            cls_tgt = self.with_pos_embed(cls_tgt, query_pos_embed)

            # cls brunch
            cls_tgt = self.cross_attention_ffn_block(cls_tgt, new_ref_points, new_ref_angle, memory,
                                                     memory_spatial_shapes, memory_mask,
                                                     self.cls_cross_attn, self.cls_norm2, self.cls_dropout2,
                                                     self.cls_linear1, self.cls_activation, self.cls_dropout3,
                                                     self.cls_linear2, self.cls_dropout4, self.cls_norm3)
        else:
            # cls brunch
            cls_tgt = self.with_pos_embed(cls_tgt, query_pos_embed)
            cls_tgt = self.cross_attention_ffn_block(cls_tgt, reference_points, reference_angle, memory,
                                                     memory_spatial_shapes, memory_mask,
                                                     self.cls_cross_attn, self.cls_norm2, self.cls_dropout2,
                                                     self.cls_linear1, self.cls_activation, self.cls_dropout3,
                                                     self.cls_linear2, self.cls_dropout4, self.cls_norm3)

        cls_pred_logits = score_head(cls_tgt)

        # **Fusion Step**
        # Concatenate `cls_tgt` and `loc_tgt` along the last dimension
        fused_tgt = torch.cat([cls_tgt, loc_tgt], dim=-1)  # Shape: (4, 500, 512)
        output_tgt = self.output_transform(fused_tgt)  # Shape: (4, 500, 256)

        return output_tgt, box_pred, angle_pred, cls_pred_logits, new_reference_points.detach(), new_reference_angle.detach()

class DecoupleCrossAttnDecoder(nn.Module):
    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1):
        super(DecoupleCrossAttnDecoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx

    def forward(self,
                tgt,
                ref_points_unact,
                ref_angle_init,
                memory,
                memory_spatial_shapes,
                bbox_head,
                score_head,
                query_pos_head,
                angle_head=None,
                angle_coder=None,
                attn_mask=None,
                memory_mask=None,
                ):
        output = tgt
        dec_out_bboxes = []
        dec_out_logits = []
        dec_out_angle = []

        ref_points_detach = F.sigmoid(ref_points_unact)
        ref_angle_detach = ref_angle_init.detach()

        for i, layer in enumerate(self.layers):
            # ref_points_input = ref_points_detach.unsqueeze(2)
            # query_pos_embed = query_pos_head(ref_points_detach)
            # query_pos_embed = query_pos_head(get_proposal_pos_embed(ref_points_detach))

            if angle_head is not None:
                output_tuple = layer(output, ref_points_detach, memory, memory_spatial_shapes, bbox_head[i], score_head[i],
                                     angle_head[i], query_pos_head, angle_coder, attn_mask, memory_mask,
                                     ref_angle_detach=ref_angle_detach,)
                (output, box_pred, angle_pred, cls_pred_logits, new_ref_points_detach, new_ref_angle_detach) = output_tuple

            else:
                output_tuple = layer(output, ref_points_detach, ref_angle_detach, memory, memory_spatial_shapes, bbox_head[i],
                                     score_head[i], query_pos_head, attn_mask, memory_mask)
                (output, box_pred, cls_pred_logits, new_ref_points_detach) = output_tuple

            if self.training:
                dec_out_logits.append(cls_pred_logits)
                dec_out_bboxes.append(box_pred)
                if angle_head is not None:
                    dec_out_angle.append(angle_pred)


            elif i == self.eval_idx:
                dec_out_logits.append(cls_pred_logits)
                dec_out_bboxes.append(box_pred)
                if angle_head is not None:
                    dec_out_angle.append(angle_pred)
                break

            ref_points_detach = new_ref_points_detach
            ref_angle_detach = new_ref_angle_detach

        if angle_head is not None:
            return torch.stack(dec_out_bboxes), torch.stack(dec_out_logits), torch.stack(dec_out_angle)
        else:
            return torch.stack(dec_out_bboxes), torch.stack(dec_out_logits)

class DecoupleMultiHeadDecoderLayer(nn.Module):
    def __init__(self,
                 d_model=256,
                 n_head=8,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 n_levels=4,
                 n_points=4,
                 agent_attention_cfg=None,
                 is_rot_deform_attn=False,
                 is_output_sampl_locs=False
                 ):
        super(DecoupleMultiHeadDecoderLayer, self).__init__()
        # cross attention
        self.is_rot_deform_attn = is_rot_deform_attn
        self.is_output_sampl_locs = is_output_sampl_locs

        # self attention
        self.agent_attention_cfg = agent_attention_cfg
        if agent_attention_cfg is None:
            self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        else:
            agent_num = agent_attention_cfg['agent_num']
            query_num = agent_attention_cfg['num_queries']
            agent_gene_type = agent_attention_cfg['agent_gene_type']

            # 确保 agent_num 小于 query_num
            assert agent_num < query_num, f"agent_num {agent_num} should be smaller than query_num {query_num}"

            self.self_attn = AgentAttention(d_model, n_head, query_num=query_num, agent_num=agent_num,
                                            dropout=dropout, agent_gene_type = agent_gene_type)

            if self.is_rot_deform_attn:
                self.context_gate = ContextAngleGate(dim=256, hid_ratio=0.5, num_layers=2, act='relu')

        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = DecoupleMultiHeadDeformaAttn(d_model, n_head, n_levels, n_points, is_output_sampl_locs = is_output_sampl_locs)

        # loc_brunch
        self.loc_dropout2 = nn.Dropout(dropout)
        self.loc_norm2 = nn.LayerNorm(d_model)

        # ffn
        self.loc_linear1 = nn.Linear(d_model, dim_feedforward)
        self.loc_activation = getattr(F, activation)
        self.loc_dropout3 = nn.Dropout(dropout)
        self.loc_linear2 = nn.Linear(dim_feedforward, d_model)
        self.loc_dropout4 = nn.Dropout(dropout)
        self.loc_norm3 = nn.LayerNorm(d_model)

        # cls_brunch
        self.cls_dropout2 = nn.Dropout(dropout)
        self.cls_norm2 = nn.LayerNorm(d_model)

        # ffn
        self.cls_linear1 = nn.Linear(d_model, dim_feedforward)
        self.cls_activation = getattr(F, activation)
        self.cls_dropout3 = nn.Dropout(dropout)
        self.cls_linear2 = nn.Linear(dim_feedforward, d_model)
        self.cls_dropout4 = nn.Dropout(dropout)
        self.cls_norm3 = nn.LayerNorm(d_model)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def loc_forward_ffn(self, tgt):
        return self.loc_linear2(self.loc_dropout3(self.loc_activation(self.loc_linear1(tgt))))

    def cls_forward_ffn(self, tgt):
        return self.cls_linear2(self.cls_dropout3(self.cls_activation(self.cls_linear1(tgt))))

    def forward(self,
                tgt,
                reference_points,
                memory,
                memory_spatial_shapes,
                attn_mask=None,
                memory_mask=None,
                query_pos_embed=None,
                reference_angle=None):

        if getattr(self, "is_rot_deform_attn", False):
            assert reference_angle is not None, "`reference_angles` must be provided when `is_rot_deform_attn=True`"

        q_raw = tgt.clone()
        # self attention
        q = k = self.with_pos_embed(tgt, query_pos_embed)

        if self.agent_attention_cfg is not None:
            tgt2 = self.self_attn(q, k, value=tgt)
        else:
            tgt2, _ = self.self_attn(q, k, value=tgt, attn_mask=attn_mask)

        tgt = tgt + self.dropout1(tgt2) # Add
        tgt = self.norm1(tgt) # Norm

        # cross attention
        if self.is_rot_deform_attn:
            q_cross = tgt.clone()
            if self.agent_attention_cfg is not None:
                q_smooth = tgt
                gamma = self.context_gate(q_raw)
                q_cross = (1 - gamma) * q_raw + gamma * q_smooth

            cross_out = self.cross_attn( \
                self.with_pos_embed(q_cross, query_pos_embed),
                reference_points,
                memory,
                memory_spatial_shapes,
                memory_mask,
                reference_angles=reference_angle)
        else:
            cross_out = self.cross_attn( \
                self.with_pos_embed(tgt, query_pos_embed),
                reference_points,
                memory,
                memory_spatial_shapes,
                memory_mask)

        if isinstance(cross_out, tuple) and len(cross_out) == 4 :
            loc_tgt, cls_tgt, sampl_locs_reg, sampl_locs_cls = cross_out  # 只会在 eval+开启时出现
        else:
            loc_tgt, cls_tgt = cross_out
            sampl_locs_reg = sampl_locs_cls = None

        # loc_brunch
        loc_tgt = tgt + self.loc_dropout2(loc_tgt) # Add
        loc_tgt = self.loc_norm2(loc_tgt)  # Norm

        # ffn
        loc_tgt2 = self.loc_forward_ffn(loc_tgt)
        loc_tgt = loc_tgt + self.loc_dropout4(loc_tgt2)
        loc_tgt = self.loc_norm3(loc_tgt)

        # cls_brunch
        cls_tgt = tgt + self.cls_dropout2(cls_tgt)  # Add
        cls_tgt = self.cls_norm2(cls_tgt)  # Norm

        # ffn
        cls_tgt2 = self.cls_forward_ffn(cls_tgt)
        cls_tgt = cls_tgt + self.cls_dropout4(cls_tgt2)
        cls_tgt = self.cls_norm3(cls_tgt)

        if (sampl_locs_reg is not None) and self.is_output_sampl_locs and (not self.training):
            return loc_tgt, cls_tgt, sampl_locs_reg, sampl_locs_cls
        else:
            return loc_tgt, cls_tgt

class DecoupleMultiHeadDecoder(nn.Module):
    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1, is_output_sampl_locs=False):
        super(DecoupleMultiHeadDecoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.output_transform = nn.Linear(2 * hidden_dim, hidden_dim)
        self.is_output_sampl_locs = is_output_sampl_locs

    def forward(self,
                tgt,
                ref_points_unact,
                ref_angle_init,
                memory,
                memory_spatial_shapes,
                bbox_head,
                score_head,
                query_pos_head,
                angle_head=None,
                angle_coder=None,
                attn_mask=None,
                memory_mask=None,

                ):
        output = tgt
        dec_out_bboxes = []
        dec_out_logits = []
        dec_out_angle = []

        # 仅在推理 + 开关为真时采集采样点；且只保留 eval_idx 那一层
        collect_single_sampl = (self.is_output_sampl_locs and (not self.training))
        eval_sampl_locs_reg = None
        eval_sampl_locs_cls = None

        ref_points_detach = F.sigmoid(ref_points_unact)
        ref_angle_detach = ref_angle_init.detach()

        coder_name = type(angle_coder).__name__

        for i, layer in enumerate(self.layers):
            ref_points_input = ref_points_detach.unsqueeze(2)
            ref_angle_input = ref_angle_detach[:, :, None]

            query_pos_embed = query_pos_head(ref_points_detach)
            # query_pos_embed = query_pos_head(get_proposal_pos_embed(ref_points_detach))

            layer_out = layer(output, ref_points_input, memory,
                          memory_spatial_shapes, attn_mask, memory_mask,
                          query_pos_embed, reference_angle=ref_angle_input)

            if isinstance(layer_out, tuple) and len(layer_out) == 4:
                loc_output, cls_output, sampl_locs_reg, sampl_locs_cls = layer_out
            else:
                loc_output, cls_output = layer_out
                sampl_locs_reg = sampl_locs_cls = None

            # bbox_offsets = bbox_head[i](output)
            tmp_box = bbox_head[i](loc_output)
            reference = inverse_sigmoid(ref_points_detach)
            if reference.shape[-1] == 4:
                tmp_box[..., :4] += reference
                new_reference_points = tmp_box[..., :4].sigmoid()
            else:
                assert reference.shape[-1] == 2
                tmp_box[..., :2] += reference
                new_reference_points = tmp_box[..., :2].sigmoid()

            inter_ref_angle = angle_head[i](loc_output)

            if 'ACM' in coder_name or 'PSC' in coder_name:  # 判断是否包含 ACM 或 PSC
                inter_ref_angle = torch.tanh(inter_ref_angle)  # (N, 2, H/4, W/4)
            elif 'CSL' in coder_name:  # 判断是否包含 CSL
                inter_ref_angle = torch.sigmoid(inter_ref_angle)  # (N, 2, H/4, W/4)
            else:
                pass

            inter_ref_bbox = tmp_box.sigmoid()

            if self.training:
                dec_out_logits.append(score_head[i](cls_output))
                dec_out_angle.append(inter_ref_angle)

                if i == 0:
                    dec_out_bboxes.append(inter_ref_bbox)
                else:
                    s = ref_points.shape[-1]
                    tmp_box = bbox_head[i](loc_output)
                    ref_points_inverse_undetach = inverse_sigmoid(ref_points)  # ref_points是没有被detach的
                    tmp_box[..., :s] += ref_points_inverse_undetach
                    inter_ref_bbox = tmp_box.sigmoid()
                    dec_out_bboxes.append(inter_ref_bbox)
                    # inter_ref_bbox_undetach = torch.cat([bbox_offsets[..., :s] + inverse_sigmoid(ref_points), bbox_offsets[..., s:]], dim=-1)
                    # dec_out_bboxes.append(inter_ref_bbox_undetach.sigmoid())
                    # dec_out_bboxes.append(torch.cat([F.sigmoid(bbox_offsets[..., :s] + inverse_sigmoid(ref_points)), bbox_offsets[..., s:]],
                    #               dim=-1))  # 不detach，动态预测

            elif i == self.eval_idx:
                dec_out_logits.append(score_head[i](cls_output))
                dec_out_bboxes.append(inter_ref_bbox)
                dec_out_angle.append(inter_ref_angle)

                if collect_single_sampl and (sampl_locs_reg is not None):
                    eval_sampl_locs_reg = sampl_locs_reg  # [B, Q, ..., 2]
                    eval_sampl_locs_cls = sampl_locs_cls

                break

            ref_points = new_reference_points
            ref_points_detach = new_reference_points.detach() if self.training else new_reference_points

            if angle_coder is not None:
                decoded_angles = []
                for b in range(tgt.shape[0]):
                    batch_angle = inter_ref_angle[b]  # shape: (500, 3)
                    decoded = angle_coder.decode(batch_angle)  # shape: (500,)
                    decoded_angles.append(decoded)
                ref_angle = torch.stack(decoded_angles, dim=0)
            else:
                ref_angle = inter_ref_angle

            ref_angle_detach = ref_angle.detach() if self.training else ref_angle

            fused_output = torch.cat([cls_output, loc_output], dim=-1)  # Shape: (4, 500, 512)
            output = self.output_transform(fused_output)  # Shape: (4, 500, 256)

        # --- 打包返回 ---
        out_b = torch.stack(dec_out_bboxes)
        out_l = torch.stack(dec_out_logits)
        out_a = torch.stack(dec_out_angle)

        if collect_single_sampl and (eval_sampl_locs_reg is not None):
            # 包成单层维度，兼容上游用 [-1] 取最后一层的写法
            out_sr = eval_sampl_locs_reg.unsqueeze(0)  # [1, B, Q, ..., 2]
            out_sc = eval_sampl_locs_cls.unsqueeze(0)
            return out_b, out_l, out_a, out_sr, out_sc
        else:
            return out_b, out_l, out_a

class AnglePredTransformerDecoder(nn.Module):
    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1, is_output_sampl_locs=False):
        super(AnglePredTransformerDecoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.is_output_sampl_locs = is_output_sampl_locs

    def forward(self,
                tgt,
                ref_points_unact,
                ref_angle_init,
                memory,
                memory_spatial_shapes,
                bbox_head,
                score_head,
                query_pos_head,
                angle_head,
                angle_coder=None,
                attn_mask=None,
                memory_mask=None,
                num_denoising=0,
                # mask_self_attention_cfg=None
                ):
        output = tgt
        dec_out_bboxes = []
        dec_out_logits = []
        dec_out_angle = []

        # 仅在 eval + flag=True 时才收集采样点；且只保存 eval_idx 那一层
        collect_single_sampl = (self.is_output_sampl_locs and (not self.training))
        eval_sampl_locs = None

        ref_points_detach = F.sigmoid(ref_points_unact)
        ref_angle_detach = ref_angle_init.detach()

        coder_name = type(angle_coder).__name__

        for i, layer in enumerate(self.layers):
            ref_points_input = ref_points_detach.unsqueeze(2)
            ref_angle_input = ref_angle_detach[:, :, None]

            query_pos_embed = query_pos_head(ref_points_detach)
            # query_pos_embed = query_pos_head(get_proposal_pos_embed(ref_points_detach))

            layer_out = layer(output, ref_points_input, memory,
                           memory_spatial_shapes,
                           attn_mask, memory_mask, query_pos_embed,
                           reference_angle=ref_angle_input,
                           num_denoising=num_denoising)

            if isinstance(layer_out, tuple):
                output, layer_sampl_locs = layer_out
                if collect_single_sampl and (i == self.eval_idx):
                    eval_sampl_locs = layer_sampl_locs  # 只拿这一层
            else:
                output = layer_out

            # bbox_offsets = bbox_head[i](output)
            tmp_box = bbox_head[i](output)
            reference = inverse_sigmoid(ref_points_detach)
            if reference.shape[-1] == 4:
                tmp_box[..., :4] += reference
                new_reference_points = tmp_box[..., :4].sigmoid()
            # elif reference.shape[-1] == 8:
            #     tmp = obb2poly_tr(tmp)
            #     tmp += reference
            #     new_reference_points = tmp.sigmoid()
            else:
                assert reference.shape[-1] == 2
                tmp_box[..., :2] += reference
                new_reference_points = tmp_box[..., :2].sigmoid()

            inter_ref_angle = angle_head[i](output)

            if 'ACM' in coder_name or 'PSC' in coder_name:  # 判断是否包含 ACM 或 PSC
                inter_ref_angle = torch.tanh(inter_ref_angle)  # (N, 2, H/4, W/4)
            elif 'CSL' in coder_name:  # 判断是否包含 CSL
                inter_ref_angle = torch.sigmoid(inter_ref_angle)  # (N, 2, H/4, W/4)
            else:
                pass

            inter_ref_bbox = tmp_box.sigmoid()

            if self.training:
                dec_out_logits.append(score_head[i](output))
                dec_out_angle.append(inter_ref_angle)
                if i == 0:
                    dec_out_bboxes.append(inter_ref_bbox)
                else:
                    s = ref_points.shape[-1]
                    tmp_box = bbox_head[i](output)
                    ref_points_inverse_undetach = inverse_sigmoid(ref_points)  #ref_points是没有被detach的
                    tmp_box[..., :s] += ref_points_inverse_undetach
                    inter_ref_bbox = tmp_box.sigmoid()
                    dec_out_bboxes.append(inter_ref_bbox)
                    # inter_ref_bbox_undetach = torch.cat([bbox_offsets[..., :s] + inverse_sigmoid(ref_points), bbox_offsets[..., s:]], dim=-1)
                    # dec_out_bboxes.append(inter_ref_bbox_undetach.sigmoid())
                    # dec_out_bboxes.append(torch.cat([F.sigmoid(bbox_offsets[..., :s] + inverse_sigmoid(ref_points)), bbox_offsets[..., s:]],
                    #               dim=-1))  # 不detach，动态预测

            elif i == self.eval_idx:
                dec_out_logits.append(score_head[i](output))
                dec_out_bboxes.append(inter_ref_bbox)
                dec_out_angle.append(inter_ref_angle)
                break

            ref_points = new_reference_points
            ref_points_detach = new_reference_points.detach() if self.training else new_reference_points

            if angle_coder is not None:
                decoded_angles = []
                for b in range(tgt.shape[0]):
                    batch_angle = inter_ref_angle[b]  # shape: (500, 3)
                    decoded = angle_coder.decode(batch_angle)  # shape: (500,)
                    decoded_angles.append(decoded)
                ref_angle = torch.stack(decoded_angles, dim=0)
            else:
                ref_angle = inter_ref_angle

            ref_angle_detach = ref_angle.detach() if self.training else ref_angle

        # ===== 返回 =====
        out_b = torch.stack(dec_out_bboxes)
        out_l = torch.stack(dec_out_logits)
        out_a = torch.stack(dec_out_angle)

        if collect_single_sampl and (eval_sampl_locs is not None):
            # 包成单层 stack，兼容上游 out_sampl_locs[-1] 的写法
            out_s = eval_sampl_locs.unsqueeze(0)
            return out_b, out_l, out_a, out_s
        else:
            return out_b, out_l, out_a

class QueryRefineModule(nn.Module):
    def __init__(self, hidden_dim, decoder_layer, is_pred_topk=True, is_linear_refine=False):
        super(QueryRefineModule, self).__init__()
        self.layer = copy.deepcopy(decoder_layer)  # 复制一层 DecoderLayer
        self.hidden_dim = hidden_dim
        self.is_pred_topk = is_pred_topk
        self.is_linear_refine = is_linear_refine
        if self.is_linear_refine:
            self.linear_transform = nn.Linear(500, 300)

        init.xavier_uniform_(self.linear_transform.weight)
        init.constant_(self.linear_transform.bias, 0)


    def forward(self,
                tgt,
                ref_points_unact,
                ref_angle_unact,
                memory,
                memory_spatial_shapes,
                out_num_queries,
                bbox_head,
                score_head,
                angle_head,
                query_pos_head,
                attn_mask=None,
                memory_mask=None):

        ref_points_detach = F.sigmoid(ref_points_unact)

        # 单层 decoder
        ref_points_input = ref_points_detach.unsqueeze(2)
        query_pos_embed = query_pos_head(ref_points_detach)

        output = self.layer(tgt, ref_points_input, memory,
                            memory_spatial_shapes,
                            attn_mask, memory_mask, query_pos_embed)

        if self.is_pred_topk:

            out_score = score_head(output)
            out_bboxes = bbox_head(output)
            out_angles = angle_head(output)

            reference = inverse_sigmoid(ref_points_detach)

            if reference.shape[-1] == 4:
                out_bboxes[..., :4] += reference
            else:
                assert reference.shape[-1] == 2
                out_bboxes[..., :2] += reference

            _, topk_ind = torch.topk(out_score.max(-1).values, out_num_queries, dim=1)
            # topk_ind = torch.topk(
            #     enc_outputs_class[..., 0], self.num_queries, dim=1)[1]

            reference_points_unact = out_bboxes.gather(dim=1, \
                                                              index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                                  out_bboxes.shape[
                                                                                                      -1]))
            refine_bboxes = F.sigmoid(reference_points_unact)

            refine_logits = out_score.gather(dim=1, \
                                                         index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                             out_score.shape[
                                                                                                 -1]))
            refine_angle_unact = out_angles.gather(dim=1, \
                                                             index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                                 out_angles.shape[
                                                                                                     -1]))
            target = output.gather(dim=1, \
                                          index=topk_ind.unsqueeze(-1).repeat(1, 1, output.shape[-1]))

        elif self.is_linear_refine:
            # 将输出的查询数量从 500 映射到 300，同时保留特征维度
            # 先调整形状以适应线性层的输入
            output = output.view(output.size(0), output.size(1), -1)  # 形状为 (4, 500, 256)
            output = self.linear_transform(output)  # 使用线性层将查询数从 500 映射到 300
            # 现在 output 形状变为 (4, 300, 256)
            reference_points_unact = bbox_head(output)

            refine_logits = score_head(output)
            refine_bboxes = F.sigmoid(reference_points_unact)
            refine_angle_unact = angle_head(output)

            target = output

        else:
            raise ValueError("is_linear_refine and is_pred_topk cannot both be False in QueryRefineModule")

        return target, refine_bboxes, refine_logits, refine_angle_unact, reference_points_unact
