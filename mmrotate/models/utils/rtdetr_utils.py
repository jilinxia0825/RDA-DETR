import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh


def get_contrastive_denoising_training_group(gt_boxes,
                                             gt_labels,
                                             img_metas,
                                             num_classes,
                                             num_queries,
                                             class_embed,
                                             num_denoising=100,
                                             label_noise_ratio=0.5,
                                             box_noise_scale=1.0,
                                             angle_noise_scale=-1,
                                             angle_coder=None,
                                             box_noise_type='cxcywh'):
    if num_denoising <= 0:
        return None, None, None, None

    num_gts = [len(labels) for labels in gt_labels]
    device = gt_labels[0].device

    box_dim = gt_boxes[0].size(-1)
    assert box_dim in (4, 5), f'gt_boxes last dim must be 4 or 5, but got {box_dim}'
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None

    num_group = num_denoising // max_gt_num
    num_group = 1 if num_group == 0 else num_group
    # pad gt to max_num of a batch
    bs = len(num_gts)

    input_query_class = torch.full([bs, max_gt_num], num_classes, dtype=torch.int32, device=device)
    input_query_bbox = torch.zeros([bs, max_gt_num, box_dim], device=device)
    pad_gt_mask = torch.zeros([bs, max_gt_num], dtype=torch.bool, device=device)

    for i in range(bs):
        num_gt = num_gts[i]
        if num_gt > 0:
            input_query_class[i, :num_gt] = gt_labels[i]
            pad_gt_mask[i, :num_gt] = 1

            # 获取当前图像�?img_meta
            img_meta = img_metas[i]

            # 使用 img_meta 中的 img_shape 进行归一�?
            img_h, img_w, _ = img_meta['img_shape']
            if box_dim == 4:
                factor = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32, device=device).unsqueeze(0)
            else:
                factor = torch.tensor([img_w, img_h, img_w, img_h, 1], dtype=torch.float32, device=device).unsqueeze(0)

            # 获取当前批次�?gt_boxes，形状为 (num_gt, 5)，其中包�?[cx, cy, w, h, angle]
            bboxes = gt_boxes[i]

            # 直接进行 box / factor 的操作，角度的因子为 1，保持原值不�?
            bboxes_normalized = bboxes / factor  # 这里每个维度都会除以对应�?factor

            # 更新归一化后�?gt_boxes
            input_query_bbox[i, :num_gt] = bboxes_normalized

    # each group has positive and negative queries.
    input_query_class = input_query_class.tile([1, 2 * num_group])
    input_query_bbox = input_query_bbox.tile([1, 2 * num_group, 1])
    pad_gt_mask = pad_gt_mask.tile([1, 2 * num_group])
    # positive and negative mask
    negative_gt_mask = torch.zeros([bs, max_gt_num * 2, 1], device=device)
    negative_gt_mask[:, max_gt_num:] = 1
    negative_gt_mask = negative_gt_mask.tile([1, num_group, 1])
    positive_gt_mask = 1 - negative_gt_mask
    # contrastive denoising training positive index
    positive_gt_mask = positive_gt_mask.squeeze(-1) * pad_gt_mask
    dn_positive_idx = torch.nonzero(positive_gt_mask)[:, 1]
    dn_positive_idx = torch.split(dn_positive_idx, [n * num_group for n in num_gts])
    # total denoising queries
    num_denoising = int(max_gt_num * 2 * num_group)

    if label_noise_ratio > 0:
        mask = torch.rand_like(input_query_class, dtype=torch.float) < (label_noise_ratio * 0.5)
        # randomly put a new one here
        new_label = torch.randint_like(mask, 0, num_classes, dtype=input_query_class.dtype)
        input_query_class = torch.where(mask & pad_gt_mask, new_label, input_query_class)

    # if box_noise_scale > 0:
    #     known_bbox = box_cxcywh_to_xyxy(input_query_bbox[..., :4])
    #     diff = torch.tile(input_query_bbox[..., 2:4] * 0.5, [1, 1, 2]) * box_noise_scale  # w/2和h/2
    #     rand_sign = torch.randint_like(input_query_bbox, 0, 2) * 2.0 - 1.0  # 噪声方向
    #     rand_part = torch.rand_like(input_query_bbox)
    #     rand_part = (rand_part + 1.0) * negative_gt_mask + rand_part * (
    #                 1 - negative_gt_mask)  # 对负样本随机噪声增加一个固定偏移量�?1.0），让负样本的噪声强度更�?正样本的随机噪声不变
    #     rand_part *= rand_sign  # 将噪声的方向随机化为正或�?
    #     rand_part = rand_part[..., :4]
    #     known_bbox += rand_part * diff  # 施加噪声
    #     known_bbox.clip_(min=0.0, max=1.0)  # 对边界框进行裁剪，确保其值在合法范围�?[0, 1]
    #     input_query_bbox[..., :4] = box_xyxy_to_cxcywh(known_bbox)  # �?xyxy 格式转换�?cxcywh 格式
    #     input_query_bbox[..., :4] = inverse_sigmoid(input_query_bbox[..., :4])  # 反激活函数处理ls

    if box_noise_scale > 0:
        assert box_noise_type in ('cxcywh', 'xyxy'), f'Unsupported box_noise_type: {box_noise_type}'
        rand_sign = torch.randint_like(input_query_bbox[..., :4], 0, 2) * 2.0 - 1.0
        rand_part = torch.rand_like(input_query_bbox[..., :4])
        rand_part = (rand_part + 1.0) * negative_gt_mask + rand_part * (1 - negative_gt_mask)
        rand_part *= rand_sign

        if box_noise_type == 'xyxy':
            known_bbox = box_cxcywh_to_xyxy(input_query_bbox[..., :4])
            diff = torch.tile(input_query_bbox[..., 2:4] * 0.5, [1, 1, 2]) * box_noise_scale
            known_bbox += rand_part * diff
            known_bbox = known_bbox.clamp(min=0.0, max=1.0)
            input_query_bbox[..., :4] = box_xyxy_to_cxcywh(known_bbox)
        else:
            cx, cy, w, h = input_query_bbox[..., :4].unbind(dim=-1)
            center_diff = torch.stack([w * 0.5, h * 0.5], dim=-1) * box_noise_scale
            size_diff = torch.stack([w, h], dim=-1) * box_noise_scale
            rand_part_center = rand_part[..., :2]
            rand_part_size = rand_part[..., 2:]
            cx_new = cx + rand_part_center[..., 0] * center_diff[..., 0]
            cy_new = cy + rand_part_center[..., 1] * center_diff[..., 1]
            w_new = w + rand_part_size[..., 0] * size_diff[..., 0]
            h_new = h + rand_part_size[..., 1] * size_diff[..., 1]
            cx_new = cx_new.clamp(min=0.0, max=1.0)
            cy_new = cy_new.clamp(min=0.0, max=1.0)
            w_new = w_new.clamp(min=0.0, max=1.0)
            h_new = h_new.clamp(min=0.0, max=1.0)
            input_query_bbox[..., :4] = torch.stack([cx_new, cy_new, w_new, h_new], dim=-1)

        input_query_bbox[..., :4] = inverse_sigmoid(input_query_bbox[..., :4])

    if box_dim == 5 and angle_noise_scale > 0:
        known_angle = input_query_bbox[..., 4].unsqueeze(-1)
        rand_sign = torch.randint_like(
            known_angle, low=0, high=2, dtype=torch.float32)
        rand_sign = rand_sign * 2.0 - 1.0
        rand_part = torch.rand_like(known_angle)
        rand_part = rand_part * positive_gt_mask.unsqueeze(-1)
        rand_part *= rand_sign
        angle_noise = rand_part * angle_noise_scale * (math.pi / 2)
        known_angle += angle_noise
        if angle_coder is not None and hasattr(angle_coder, 'check_angle'):
            known_angle = angle_coder.check_angle(known_angle)
        else:
            known_angle = torch.fmod(known_angle + math.pi, 2 * math.pi) - math.pi
            known_angle = torch.clamp(known_angle, min=-math.pi / 2, max=math.pi / 2)
        input_query_bbox[..., 4] = known_angle.squeeze(-1)

    input_query_class = class_embed(input_query_class)  # 拿着标签类别数�?�?embedding matrix 中查找对应的 向量表达

    tgt_size = num_denoising + num_queries
    # attn_mask = torch.ones([tgt_size, tgt_size], device=device) < 0
    attn_mask = torch.full([tgt_size, tgt_size], False, dtype=torch.bool, device=device)
    # match query cannot see the reconstruction
    attn_mask[num_denoising:, :num_denoising] = True

    # reconstruct cannot see each other ；group之间无法互相看到
    for i in range(num_group):
        if i == 0:
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1),
            max_gt_num * 2 * (i + 1): num_denoising] = True  # 看不到除自己以外的group�?
        if i == num_group - 1:
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), :max_gt_num * i * 2] = True
        else:
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), max_gt_num * 2 * (i + 1): num_denoising] = True
            attn_mask[max_gt_num * 2 * i: max_gt_num * 2 * (i + 1), :max_gt_num * 2 * i] = True

    dn_meta = {
        "dn_positive_idx": dn_positive_idx,
        "dn_num_group": num_group,
        "dn_num_split": [num_denoising, num_queries]
    }

    # print(input_query_class.shape) # torch.Size([4, 196, 256])
    # print(input_query_bbox.shape) # torch.Size([4, 196, 4])
    # print(attn_mask.shape) # torch.Size([496, 496])

    return input_query_class, input_query_bbox, attn_mask, dn_meta


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clip(min=0., max=1.)
    return torch.log(x.clip(min=eps) / (1 - x).clip(min=eps))


def deformable_attention_core_func(value, value_spatial_shapes, sampling_locations, attention_weights):
    """
    Args:
        value (Tensor): [bs, value_length, n_head, c]
        value_spatial_shapes (Tensor|List): [n_levels, 2]
        value_level_start_index (Tensor|List): [n_levels]
        sampling_locations (Tensor): [bs, query_length, n_head, n_levels, n_points, 2]
        attention_weights (Tensor): [bs, query_length, n_head, n_levels, n_points]

    Returns:
        output (Tensor): [bs, Length_{query}, C]
    """
    bs, _, n_head, c = value.shape
    _, Len_q, _, n_levels, n_points, _ = sampling_locations.shape

    split_shape = [h * w for h, w in value_spatial_shapes]
    value_list = value.split(split_shape, dim=1)
    sampling_grids = 2 * sampling_locations - 1  # 将[0, 1] 范围内的坐标转换�?[-1, 1]
    sampling_value_list = []
    for level, (h, w) in enumerate(value_spatial_shapes):
        # N_, H_*W_, M_, D_ -> N_, H_*W_, M_*D_ -> N_, M_*D_, H_*W_ -> N_*M_, D_, H_, W_
        value_l_ = value_list[level].flatten(2).permute(
            0, 2, 1).reshape(bs * n_head, c, h, w)
        # N_, Lq_, M_, P_, 2 -> N_, M_, Lq_, P_, 2 -> N_*M_, Lq_, P_, 2
        sampling_grid_l_ = sampling_grids[:, :, :, level].permute(
            0, 2, 1, 3, 4).flatten(0, 1)
        # N_*M_, D_, Lq_, P_
        sampling_value_l_ = F.grid_sample(
            value_l_,
            sampling_grid_l_,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False)
        sampling_value_list.append(sampling_value_l_)
    # (N_, Lq_, M_, L_, P_) -> (N_, M_, Lq_, L_, P_) -> (N_*M_, 1, Lq_, L_*P_)
    attention_weights = attention_weights.permute(0, 2, 1, 3, 4).reshape(
        bs * n_head, 1, Len_q, n_levels * n_points)
    output = (torch.stack(
        sampling_value_list, dim=-2).flatten(-2) *
              attention_weights).sum(-1).reshape(bs, n_head * c, Len_q)

    return output.permute(0, 2, 1)


import math


def bias_init_with_prob(prior_prob=0.01):
    """initialize conv/fc bias value according to a given probability value."""
    bias_init = float(-math.log((1 - prior_prob) / prior_prob))
    return bias_init


def get_activation(act: str, inpace: bool = True):
    '''get activation
    '''
    act = act.lower()

    if act == 'silu':
        m = nn.SiLU()

    elif act == 'relu':
        m = nn.ReLU()

    elif act == 'leaky_relu':
        m = nn.LeakyReLU()

    elif act == 'silu':
        m = nn.SiLU()

    elif act == 'gelu':
        m = nn.GELU()

    elif act is None:
        m = nn.Identity()

    elif isinstance(act, nn.Module):
        m = act

    else:
        raise RuntimeError('')

    if hasattr(m, 'inplace'):
        m.inplace = inpace

    return m

