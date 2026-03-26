"""by lyuwenyu
"""

from collections import OrderedDict
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from mmcv.ops import batched_nms
from mmcv.cnn import Linear, constant_init

from ..utils.rtdetr_utils import get_contrastive_denoising_training_group
from ..utils.rtdetr_utils import bias_init_with_prob

from .rtdetr_model_utils import (MLP, TransformerDecoderLayer, get_proposal_pos_embed, AnglePredTransformerDecoder,
                                 QueryRefineModule, DecoupleCrossAttnDecoderLayer, DecoupleCrossAttnDecoder,
                                 DecoupleMultiHeadDecoderLayer,DecoupleMultiHeadDecoder)

from mmrotate.models.builder import ROTATED_HEADS
from mmdet.core import (bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh,
                        build_assigner, build_sampler, multi_apply,
                        reduce_mean)
from ..builder import build_loss
from mmrotate.core import build_bbox_coder
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
from.rotated_rtdetr_transformer_head import RotatedRTDETRTransformerHead
from mmdet.models.builder import MODELS

@ROTATED_HEADS.register_module()
class RotatedRTDETRAnglePredHead(BaseDenseHead):
    __share__ = ['num_classes']

    def __init__(self,
                 num_classes=80,
                 hidden_dim=256,
                 num_queries=300,
                 query_refine_cfg=None,
                 # position_embed_type='sine',
                 feat_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 num_levels=3,
                 num_decoder_points=4,
                 nhead=8,
                 num_decoder_layers=6,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 num_reg_fcs=2,
                 dn_cfg=None,
                 mask_self_attention_cfg=None,
                 agent_attention_cfg=None,
                 is_rot_deform_attn=False,
                 is_decouple_multihead=False,
                 is_output_sampl_locs=False,
                 dqs_cfg=None,
                 is_decoupled_cross_attn=False,
                 is_refresh_loc=False,
                 learnt_init_query=False,
                 ref_points_trans_query=False,
                 eval_spatial_size=None,
                 eval_idx=-1,
                 eps=1e-2,
                 angle_coder=dict(
                     type='PSCCoder',
                     angle_version='le90',
                     dual_freq=False,
                     num_step=3,
                     thr_mod=0),
                 angle_dual_optimi=False,
                 aux_loss=True,
                 sync_cls_avg_factor=False,
                 # bbox_coder=None,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_bbox=dict(type='L1Loss', loss_weight=5.0),
                 loss_angle=None,
                 loss_iou=dict(type='GIoULoss', loss_weight=2.0),
                 train_cfg=dict(
                     assigner=dict(
                         type='HungarianAssigner',
                         cls_cost=dict(type='ClassificationCost', weight=1.),
                         reg_cost=dict(type='BBoxL1Cost', weight=5.0),
                         iou_cost=dict(
                             type='IoUCost', iou_mode='giou', weight=2.0))),
                 test_cfg=dict(max_per_img=100)
                 ):

        super(RotatedRTDETRAnglePredHead, self).__init__()

        self.bg_cls_weight = 0
        self.sync_cls_avg_factor = sync_cls_avg_factor
        class_weight = loss_cls.get('class_weight', None)
        if class_weight is not None and (self.__class__ is RotatedRTDETRTransformerHead):
            assert isinstance(class_weight, float), 'Expected ' \
                                                    'class_weight to have type float. Found ' \
                                                    f'{type(class_weight)}.'
            # NOTE following the official DETR rep0, bg_cls_weight means
            # relative classification weight of the no-object class.
            bg_cls_weight = loss_cls.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                                                     'bg_cls_weight to have type float. Found ' \
                                                     f'{type(bg_cls_weight)}.'
            class_weight = torch.ones(num_classes + 1) * class_weight
            # set background class as the last indice
            class_weight[num_classes] = bg_cls_weight
            loss_cls.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls:
                loss_cls.pop('bg_cls_weight')
            self.bg_cls_weight = bg_cls_weight

        if train_cfg:
            assert 'assigner' in train_cfg, 'assigner should be provided ' \
                                            'when train_cfg is set.'
            assigner = train_cfg['assigner']
            assert loss_cls['loss_weight'] == assigner['cls_cost']['weight'], \
                'The classification weight for loss and matcher should be' \
                'exactly the same.'
            assert loss_bbox['loss_weight'] == assigner['reg_cost'][
                'weight'], 'The regression L1 weight for loss and matcher ' \
                           'should be exactly the same.'
            assert loss_iou['loss_weight'] == assigner['iou_cost']['weight'], \
                'The regression iou weight for loss and matcher should be' \
                'exactly the same.'
            self.assigner = build_assigner(assigner)
            # DETR sampling=False, so use PseudoSampler
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = build_sampler(sampler_cfg, context=self)

        # assert position_embed_type in ['sine', 'learned'], \
        #     f'ValueError: position_embed_type not supported {position_embed_type}!'
        assert len(feat_channels) <= num_levels
        assert len(feat_strides) == len(feat_channels)
        for _ in range(num_levels - len(feat_strides)):
            feat_strides.append(feat_strides[-1] * 2)

        self.hidden_dim = hidden_dim
        self.feat_strides = feat_strides
        self.num_levels = num_levels
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.feat_channels = feat_channels

        self.num_reg_fcs = num_reg_fcs
        self.num_decoder_layers = num_decoder_layers
        self.eps = eps
        self.eval_spatial_size = eval_spatial_size
        self.aux_loss = aux_loss
        self.angle_coder = build_bbox_coder(angle_coder)
        self.coder_name = type(self.angle_coder).__name__
        self.encode_size = self.angle_coder.encode_size

        self.angle_dual_optim = angle_dual_optimi

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False

        if loss_angle is not None:
            self.loss_angle = build_loss(loss_angle)

        if self.angle_coder is not None and self.loss_angle is None:
            raise ValueError("self.loss_angle 不能为 None，因为 self.angle_coder 存在，需要计算角度损失。")

        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_iou = build_loss(loss_iou)

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1

        # Transformer module
        if agent_attention_cfg is not None:
            agent_attention_cfg['num_queries'] = num_queries
        self.agent_attention_cfg = agent_attention_cfg

        self.is_rot_deform_attn = is_rot_deform_attn
        self.is_decouple_multihead = is_decouple_multihead
        self.is_output_sampl_locs = is_output_sampl_locs

        if is_decoupled_cross_attn:
            decoder_layer = DecoupleCrossAttnDecoderLayer(hidden_dim, nhead, dim_feedforward, dropout, activation,
                                                          num_levels, num_decoder_points,
                                                          agent_attention_cfg=agent_attention_cfg,
                                                          is_rot_deform_attn=is_rot_deform_attn,
                                                          is_refresh_loc=is_refresh_loc)
            self.decoder = DecoupleCrossAttnDecoder(hidden_dim, decoder_layer, num_decoder_layers, eval_idx)

        elif is_decouple_multihead:
            decoder_layer = DecoupleMultiHeadDecoderLayer(hidden_dim, nhead, dim_feedforward, dropout, activation,
                                                          num_levels, num_decoder_points,
                                                          agent_attention_cfg=agent_attention_cfg,
                                                          is_rot_deform_attn=is_rot_deform_attn,
                                                          is_output_sampl_locs=self.is_output_sampl_locs)
            self.decoder = DecoupleMultiHeadDecoder(hidden_dim, decoder_layer, num_decoder_layers, eval_idx,
                                                    is_output_sampl_locs=self.is_output_sampl_locs)
        else:
            decoder_layer = TransformerDecoderLayer(hidden_dim, nhead, dim_feedforward, dropout, activation, num_levels,
                                                    num_decoder_points, agent_attention_cfg=agent_attention_cfg,
                                                    is_rot_deform_attn=is_rot_deform_attn,
                                                    is_output_sampl_locs=self.is_output_sampl_locs)
            self.decoder = AnglePredTransformerDecoder(hidden_dim, decoder_layer, num_decoder_layers, eval_idx,
                                                       is_output_sampl_locs=self.is_output_sampl_locs)

        if query_refine_cfg is not None:

            self.num_query_init = query_refine_cfg['num_query_init']
            assert self.num_query_init > self.num_queries
            self.is_linear_refine = query_refine_cfg['is_linear_refine']
            self.is_pred_topk = query_refine_cfg['is_pred_topk']
            if not self.is_linear_refine and not self.is_pred_topk:
                raise ValueError("is_linear_refine and is_pred_topk cannot both be False in QueryRefineModule")
            self.query_refine_module = QueryRefineModule(hidden_dim, decoder_layer, is_pred_topk=self.is_pred_topk,
                                                         is_linear_refine=self.is_linear_refine)
        self.query_refine_cfg = query_refine_cfg

        if mask_self_attention_cfg is not None:
            mask_self_attention_cfg['num_heads'] = nhead
        self.mask_self_attention_cfg = mask_self_attention_cfg

        self.dqs_cfg = dqs_cfg

        self.dn_cfg = dn_cfg
        if dn_cfg is not None:
            self.num_denoising = dn_cfg['num_denoising']
            self.label_noise_ratio = dn_cfg['label_noise_ratio']
            self.box_noise_scale = dn_cfg['box_noise_scale']
            self.angle_noise_scale = dn_cfg['angle_noise_scale']

        self.learnt_init_query = learnt_init_query
        self.ref_points_trans_query = ref_points_trans_query

        assert not (
                self.learnt_init_query and self.ref_points_trans_query), ("Both learnt_init_query and "
                                                                          "ref_points_trans_query cannot be True simultaneously.")

        # init encoder output anchors and valid_mask
        if self.eval_spatial_size:
            self.anchors, self.valid_mask = self._generate_anchors()

        self._init_layers()

    def _init_layers(self):
        # backbone feature projection
        self._build_input_proj_layer(self.feat_channels)

        # denoising part
        if self.dn_cfg is not None:
            # self.denoising_class_embed = nn.Embedding(num_classes, hidden_dim, padding_idx=num_classes-1) # TODO for load paddle weights
            self.denoising_class_embed = nn.Embedding(self.num_classes + 1, self.hidden_dim,
                                                      padding_idx=self.num_classes)

        # decoder embedding
        if self.learnt_init_query:
            if self.query_refine_cfg is not None:
                self.tgt_embed = nn.Embedding(self.num_query_init, self.hidden_dim)
            else:
                self.tgt_embed = nn.Embedding(self.num_queries, self.hidden_dim)

        self.query_pos_head = MLP(4, 2 * self.hidden_dim, self.hidden_dim, num_layers=2)
        # self.query_pos_head = MLP(2 * self.hidden_dim, 2 * self.hidden_dim, self.hidden_dim, num_layers=2)

        if self.ref_points_trans_query:
            self.pos_trans = MLP(2 * self.hidden_dim, 2 * self.hidden_dim, self.hidden_dim, num_layers=2)
            self.pos_trans_norm = nn.LayerNorm(self.hidden_dim)

        # encoder head
        self.enc_output = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim, )
        )

        self.enc_score_head = nn.Linear(self.hidden_dim, self.num_classes)

        reg_boxes_branch = []
        reg_angles_branch = []

        for _ in range(self.num_reg_fcs):
            reg_boxes_branch.append(Linear(self.hidden_dim, self.hidden_dim))
            reg_boxes_branch.append(nn.ReLU())

            reg_angles_branch.append(Linear(self.hidden_dim, self.hidden_dim))
            reg_angles_branch.append(nn.ReLU())

        reg_boxes_branch.append(Linear(self.hidden_dim, 4))
        reg_boxes_branch = nn.Sequential(*reg_boxes_branch)

        reg_angles_branch.append(Linear(self.hidden_dim, self.encode_size))
        reg_angles_branch = nn.Sequential(*reg_angles_branch)

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

        self.enc_bbox_head = copy.deepcopy(reg_boxes_branch)
        self.enc_angle_head = copy.deepcopy(reg_angles_branch)

        if self.query_refine_cfg is not None:
            self.query_refine_score_head = nn.Linear(self.hidden_dim, self.num_classes)
            self.query_refine_bbox_head = MLP(self.hidden_dim, self.hidden_dim, 4, num_layers=3)
            self.query_refine_angle_head = MLP(self.hidden_dim, self.hidden_dim, self.encode_size, num_layers=3)
            self.query_refine_pos_head = MLP(4, 2 * self.hidden_dim, self.hidden_dim, num_layers=2)

        # decoder head
        self.dec_score_head = nn.ModuleList([
            nn.Linear(self.hidden_dim, self.num_classes)
            for _ in range(self.num_decoder_layers)
        ])

        self.dec_bbox_head = _get_clones(reg_boxes_branch, self.num_decoder_layers)
        self.dec_angle_head = _get_clones(reg_angles_branch, self.num_decoder_layers)

    def init_weights(self):

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.dec_score_head:
                nn.init.constant_(m.bias, bias_init)

        # 对encoder部分进行初始化
        init.constant_(self.enc_bbox_head[0].weight, 0)  # 初始化权重为0
        init.constant_(self.enc_bbox_head[0].bias, 0)  # 初始化偏置为0
        init.constant_(self.enc_bbox_head[0].bias[2:], 0.0)  # 将偏置的第3个及之后的元素设为0

        init.constant_(self.enc_angle_head[0].bias, 0)  # 初始化偏置为0
        init.constant_(self.enc_angle_head[0].bias[2:], -0.0)  # 将偏置的第3个及之后的元素设为-0

        # 对decoder部分进行初始化
        for box_reg_ in self.dec_bbox_head:
            init.constant_(box_reg_[-1].weight, 0)  # 初始化最后一层权重为0
            init.constant_(box_reg_[-1].bias, 0)  # 初始化最后一层偏置为0
        init.constant_(self.dec_bbox_head[0][-1].bias[2:], -2.0)  # 将第3个及之后的偏置设为-2

        for angle_reg_ in self.dec_angle_head:
            init.constant_(angle_reg_[-1].weight, 0)  # 初始化最后一层权重为0
            init.constant_(angle_reg_[-1].bias, 0)  # 初始化最后一层偏置为0
        init.constant_(self.dec_angle_head[0][-1].bias[2:], -2.0)  # 将第3个及之后的偏置设为-2

        # linear_init_(self.enc_output[0])
        init.xavier_uniform_(self.enc_output[0].weight)
        if self.learnt_init_query:
            init.xavier_uniform_(self.tgt_embed.weight)
        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)

    def obb2xyxy(self, rbboxes):
        w = rbboxes[:, 2::5]
        h = rbboxes[:, 3::5]
        a = rbboxes[:, 4::5].detach()
        cosa = torch.cos(a).abs()
        sina = torch.sin(a).abs()
        hbbox_w = cosa * w + sina * h
        hbbox_h = sina * w + cosa * h
        dx = rbboxes[..., 0]
        dy = rbboxes[..., 1]
        dw = hbbox_w.reshape(-1)
        dh = hbbox_h.reshape(-1)
        x1 = dx - dw / 2
        y1 = dy - dh / 2
        x2 = dx + dw / 2
        y2 = dy + dh / 2
        return torch.stack((x1, y1, x2, y2), -1)

    def _build_input_proj_layer(self, feat_channels):
        self.input_proj = nn.ModuleList()
        for in_channels in feat_channels:
            self.input_proj.append(
                nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channels, self.hidden_dim, 1, bias=False)),
                    ('norm', nn.BatchNorm2d(self.hidden_dim, ))])
                )
            )

        in_channels = feat_channels[-1]

        # 基于输入进来的feat_channels，进一步下采样，获得更多尺度的特征图
        for _ in range(self.num_levels - len(feat_channels)):
            self.input_proj.append(
                nn.Sequential(OrderedDict([
                    ('conv', nn.Conv2d(in_channels, self.hidden_dim, 3, 2, padding=1, bias=False)),
                    ('norm', nn.BatchNorm2d(self.hidden_dim))])
                )
            )
            in_channels = self.hidden_dim

    def _get_encoder_input(self, feats):
        # get projection features
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        if self.num_levels > len(proj_feats):
            len_srcs = len(proj_feats)
            for i in range(len_srcs, self.num_levels):
                if i == len_srcs:
                    proj_feats.append(self.input_proj[i](feats[-1]))
                else:
                    proj_feats.append(self.input_proj[i](proj_feats[-1]))

        # get encoder inputs
        feat_flatten = []
        spatial_shapes = []
        level_start_index = [0, ]
        for i, feat in enumerate(proj_feats):
            _, _, h, w = feat.shape
            # [b, c, h, w] -> [b, h*w, c]
            feat_flatten.append(feat.flatten(2).permute(0, 2, 1))
            # [num_levels, 2]
            spatial_shapes.append([h, w])
            # [l], start index of each level
            level_start_index.append(h * w + level_start_index[-1])

        # [b, l, c]
        feat_flatten = torch.concat(feat_flatten, 1)
        level_start_index.pop()
        return (feat_flatten, spatial_shapes, level_start_index)

    def _generate_anchors(self,
                          spatial_shapes=None,
                          grid_size=0.05,
                          dtype=torch.float32,
                          device='cpu'):
        if spatial_shapes is None:
            spatial_shapes = [[int(self.eval_spatial_size[0] / s), int(self.eval_spatial_size[1] / s)]
                              for s in self.feat_strides
                              ]
        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid( \
                torch.arange(end=h, dtype=dtype), \
                torch.arange(end=w, dtype=dtype), indexing='ij')
            grid_xy = torch.stack([grid_x, grid_y], -1)
            valid_WH = torch.tensor([w, h]).to(dtype)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_WH  # 归一化坐标
            wh = torch.ones_like(grid_xy) * grid_size * (2.0 ** lvl)
            anchors.append(torch.concat([grid_xy, wh], -1).reshape(-1, h * w, 4))

        anchors = torch.concat(anchors, 1).to(device)  # 所有层级的锚框
        valid_mask = ((anchors > self.eps) * (anchors < 1 - self.eps)).all(-1, keepdim=True)
        anchors = torch.log(anchors / (1 - anchors))

        anchors = anchors.masked_fill(
            ~valid_mask, 10000)
        # anchors = torch.where(valid_mask, anchors, torch.tensor(float('inf'), dtype=dtype, device=anchors.device))  # 将无效的锚框的值设为无穷大

        return anchors, valid_mask

    def _get_dqs_decoder_input(self,
                           memory,
                           spatial_shapes,
                           level_start_index,
                           denoising_class=None,
                           denoising_bbox_unact=None):

        bs, _, _ = memory.shape
        # prepare input for decoder
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
        else:
            anchors, valid_mask = self.anchors.to(memory.device), self.valid_mask.to(memory.device)

        # memory = torch.where(valid_mask, memory, 0)
        expanded_valid_mask = valid_mask.expand(memory.size(0), -1, -1)
        memory = memory.masked_fill(~expanded_valid_mask, float(0))
        # memory = valid_mask.to(memory.dtype) * memory  # TODO fix type error for onnx export

        output_memory = self.enc_output(memory)  # Linear层 + LayerNorm层

        enc_outputs_class = self.enc_score_head(output_memory)  # Linear层
        enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors
        enc_outputs_angle_unact = self.enc_angle_head(output_memory)

        if 'ACM' in self.coder_name or 'PSC' in self.coder_name:  # 判断是否包含 ACM 或 PSC
            enc_angle_encode = torch.tanh(enc_outputs_angle_unact)  # (N, 2, H/4, W/4)
        elif 'CSL' in self.coder_name:  # 判断是否包含 CSL
            enc_angle_encode = torch.sigmoid(enc_outputs_angle_unact)  # (N, 2, H/4, W/4)
        else:
            enc_angle_encode = enc_outputs_angle_unact.clone()  # 默认情况，直接使用

        topk = self.num_queries

        nms_pre = self.dqs_cfg.pop('nms_pre', None)
        if nms_pre is not None:
            all_cls_scores = []
            all_bbox_preds = []
            all_angle_preds = []
            all_keep_idx = []

            for img_id in range(bs):
                single_cls_score = enc_outputs_class[img_id, :]
                single_bbox_pred = enc_outputs_coord_unact[img_id, :]
                single_angle_pred = enc_angle_encode[img_id, :]

                # 获取每个尺度的分类分数、框预测
                cls_scores = []
                bbox_preds = []
                angle_preds = []
                keep_idx = []

                for lvl in range(len(level_start_index)):
                    # 根据 level_start_index 来获取每个尺度的框和角度
                    level_start = level_start_index[lvl]
                    level_end = level_start_index[lvl + 1] if lvl + 1 < len(level_start_index) else None

                    # 使用切片获取该尺度的分类分数、框预测和角度预测
                    cls_score_lvl = single_cls_score[level_start:level_end]
                    bbox_pred_lvl = single_bbox_pred[level_start:level_end]
                    angle_pred_lvl = single_angle_pred[level_start:level_end]

                    # 对每个尺度选出top_1000的框
                    cls_score_maxval = cls_score_lvl.max(-1).values.sigmoid()  # 获取每个框的最大得分
                    cls_score_sorted, cls_score_idx = cls_score_maxval.sort(descending=True, dim=0)

                    # 如果当前尺度的框数小于 nms_pre，则只选择所有框
                    nms_pre_selected = min(nms_pre, cls_score_lvl.size(0))  # 选择数量为 nms_pre 或当前框的数量
                    cls_score_topk = cls_score_lvl.gather(dim=0,
                                                          index=cls_score_idx[:nms_pre_selected].unsqueeze(-1).repeat(1,
                                                                                                                      cls_score_lvl.size(
                                                                                                                          -1)))
                    # 获取当前尺度框的全局索引
                    global_idx = level_start + cls_score_idx[:nms_pre_selected]  # 将局部索引转为全局索引

                    bbox_pred_topk = bbox_pred_lvl[cls_score_idx[:nms_pre_selected]]
                    angle_pred_topk = angle_pred_lvl[cls_score_idx[:nms_pre_selected]]

                    # 保存每个尺度的分类分数、框预测、角度预测和keep_idx
                    cls_scores.append(cls_score_topk)
                    bbox_preds.append(bbox_pred_topk)
                    angle_preds.append(angle_pred_topk)
                    keep_idx.append(global_idx)

                # 合并每个尺度的结果
                all_cls_scores.append(torch.cat(cls_scores, dim=0))
                all_bbox_preds.append(torch.cat(bbox_preds, dim=0))
                all_angle_preds.append(torch.cat(angle_preds, dim=0))
                all_keep_idx.append(torch.cat(keep_idx, dim=0))

                # 将每张图像的结果合并
            all_cls_scores = torch.stack(all_cls_scores, dim=0)
            all_bbox_preds = torch.stack(all_bbox_preds, dim=0)
            all_angle_preds = torch.stack(all_angle_preds, dim=0)
            all_keep_idx = torch.stack(all_keep_idx, dim=0)
        else:

            all_cls_scores = enc_outputs_class
            all_bbox_preds = enc_outputs_coord_unact
            all_angle_preds = enc_angle_encode

        # 进行NMS
        final_bboxes = []
        final_scores = []
        final_angles = []
        final_keep_idxs = []

        for img_id in range(bs):
            # 对每张图像的所有框进行nms，batched_nms函数返回保留下来的框、其对应的得分以及保留的索引
            boxes = all_bbox_preds[img_id]
            scores = all_cls_scores[img_id]
            angles = all_angle_preds[img_id]

            angles_decoded = self.angle_coder.decode(angles)
            angles_decoded = angles_decoded.unsqueeze(-1)  # 变为 (num_boxes, 1)

            # 合并 boxes 和 angles
            # 通过将角度解码后的结果和边界框连接
            combined_boxes = torch.cat((boxes, angles_decoded), dim=-1)  # 合并：boxes和角度

            # 运行nms
            _, select_idxs = batched_nms(combined_boxes, scores.max(-1).values.sigmoid(), torch.ones(len(scores)), self.dqs_cfg)

            # 选择nms后的结果
            final_bboxes.append(boxes[select_idxs])
            final_scores.append(scores[select_idxs])
            final_angles.append(angles[select_idxs])
            if nms_pre is not None:
                keep_idx = all_keep_idx[img_id]
                final_keep_idxs.append(keep_idx[select_idxs])
            else:
                final_keep_idxs.append(select_idxs)

        # 选择top_k个框送入decoder
        # 每张图像选择 num_queries 个框
        final_bboxes = [bboxes[:topk] for bboxes in final_bboxes]
        final_scores = [scores[:topk] for scores in final_scores]
        final_angles = [angles[:topk] for angles in final_angles]
        final_keep_idxs = [idx[:topk] for idx in final_keep_idxs]

        # 将最终的bbox、得分和标签合并为输出
        enc_topk_bboxes = torch.stack(final_bboxes, dim=0)
        enc_topk_logits = torch.stack(final_scores, dim=0)
        enc_topk_angles_encode = torch.stack(final_angles, dim=0)
        final_keep_idxs = torch.stack(final_keep_idxs, dim=0)

        reference_points_unact = enc_topk_bboxes
        enc_topk_bboxes = F.sigmoid(reference_points_unact)

        reference_angle_encode = enc_topk_angles_encode

        if self.learnt_init_query:
            target = self.tgt_embed.weight.unsqueeze(0).tile([bs, 1, 1])

        elif self.ref_points_trans_query:
            target = self.pos_trans_norm(self.pos_trans(get_proposal_pos_embed(reference_points_unact.detach())))
        # elif self.is_get_rotated_query:
        #
        #     target = self.get_rotated_query(output_memory, enc_topk_bboxes, enc_topk_angles_encode, final_keep_idxs, spatial_shapes, level_start_index)
        else:
            target = output_memory.gather(dim=1, \
                                          index=final_keep_idxs.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1]))

        if denoising_bbox_unact is not None:
            reference_points_unact = torch.concat(
                    [denoising_bbox_unact[..., :4], reference_points_unact], 1)

        if denoising_class is not None:
            target = torch.concat([denoising_class, target], 1)

        target = target.detach()  # object query

        return target, reference_points_unact.detach(), reference_angle_encode.detach(), enc_topk_bboxes, enc_topk_logits, enc_topk_angles_encode


    def _get_decoder_input(self,
                           memory,
                           spatial_shapes,
                           denoising_class=None,
                           denoising_bbox_unact=None):
        bs, _, _ = memory.shape
        # prepare input for decoder
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
        else:
            anchors, valid_mask = self.anchors.to(memory.device), self.valid_mask.to(memory.device)

        # memory = torch.where(valid_mask, memory, 0)
        expanded_valid_mask = valid_mask.expand(memory.size(0), -1, -1)
        memory = memory.masked_fill(~expanded_valid_mask, float(0))
        # memory = valid_mask.to(memory.dtype) * memory  # TODO fix type error for onnx export

        output_memory = self.enc_output(memory)  # Linear层 + LayerNorm层

        enc_outputs_class = self.enc_score_head(output_memory)  # Linear层
        enc_outputs_coord_unact = self.enc_bbox_head(output_memory) + anchors
        enc_outputs_angle = self.enc_angle_head(output_memory)


        # enc_outputs_coord_unact_angle = self.enc_bbox_head(output_memory) + anchors  # MLP 相对偏移+初始预测值

        if self.query_refine_cfg is not None:
            _, topk_ind = torch.topk(enc_outputs_class.max(-1).values, self.num_query_init, dim=1)

        else:
            _, topk_ind = torch.topk(enc_outputs_class.max(-1).values, self.num_queries, dim=1)


        reference_points_unact = enc_outputs_coord_unact.gather(dim=1, \
                                                                    index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                                        enc_outputs_coord_unact.shape[
                                                                                                            -1]))
        reference_points_unact = reference_points_unact.detach()

        enc_topk_bboxes = F.sigmoid(reference_points_unact)

        enc_topk_logits = enc_outputs_class.gather(dim=1, \
                                                       index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                           enc_outputs_class.shape[-1]))
        reference_angle_unact = enc_outputs_angle.gather(dim=1, \
                                                             index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                                 enc_outputs_angle.shape[
                                                                                                     -1]))
        if 'ACM' in self.coder_name or 'PSC' in self.coder_name:  # 判断是否包含 ACM 或 PSC
            enc_topk_angle_encode = torch.tanh(reference_angle_unact)  # (N, 2, H/4, W/4)
        elif 'CSL' in self.coder_name:  # 判断是否包含 CSL
            enc_topk_angle_encode = torch.sigmoid(reference_angle_unact)  # (N, 2, H/4, W/4)
        else:
            enc_topk_angle_encode = reference_angle_unact.clone()  # 默认情况，直接使用

        decoded_angles = []  # 用来收集每个 batch 的结果

        for b in range(bs):
            batch_angle = enc_topk_angle_encode[b]  # shape: (500, 3)
            decoded = self.angle_coder.decode(batch_angle)  # shape: (500,)
            decoded_angles.append(decoded)

        # 拼接回 (4, 500)
        reference_angle_decode = torch.stack(decoded_angles, dim=0)

        # reference_angle = self.angle_coder.decode(reference_angle_unact.detach())

        if self.learnt_init_query:
            target = self.tgt_embed.weight.unsqueeze(0).tile([bs, 1, 1])

        elif self.ref_points_trans_query:
            target = self.pos_trans_norm(self.pos_trans(get_proposal_pos_embed(reference_points_unact.detach())))
        # elif self.is_get_rotated_query:
        #     target = self.get_rotated_query(output_memory, reference_points_unact, level_)
        else:
            target = output_memory.gather(dim=1, \
                                          index=topk_ind.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1]))
            target = target.detach() # object query

        if self.query_refine_cfg is not None:
            target, refine_out_bboxes, refine_out_score, reference_angle_unact, reference_points_unact = self.query_refine_module(
                target,
                reference_points_unact,
                reference_angle_unact,
                memory,
                spatial_shapes,
                self.num_queries,
                self.query_refine_bbox_head,
                self.query_refine_score_head,
                self.query_refine_angle_head,
                self.query_refine_pos_head,
            )

            if 'ACM' in self.coder_name or 'PSC' in self.coder_name:  # 判断是否包含 ACM 或 PSC
                refine_angle_encode = torch.tanh(reference_angle_unact)  # (N, 2, H/4, W/4)
            elif 'CSL' in self.coder_name:  # 判断是否包含 CSL
                refine_angle_encode = torch.sigmoid(reference_angle_unact)  # (N, 2, H/4, W/4)
            else:
                refine_angle_encode = reference_angle_unact.clone()  # 默认情况，直接使用

        if denoising_bbox_unact is not None:
            reference_points_unact = torch.concat(
                    [denoising_bbox_unact[..., :4], reference_points_unact], 1)

        if denoising_class is not None:
            target = torch.concat([denoising_class, target], 1)

        target = target.detach()  # object query

        if self.query_refine_cfg is not None:
            return (target, reference_points_unact.detach(), reference_angle_unact.detach(), enc_topk_bboxes, enc_topk_logits,
                    enc_topk_angle_encode, refine_out_bboxes, refine_out_score, refine_angle_encode)
        else:
            return target, reference_points_unact.detach(), reference_angle_decode, enc_topk_bboxes, enc_topk_logits, enc_topk_angle_encode
            # topk memory、      包含加噪部分的参考点坐标       不加噪的参考点坐标    topk 类别概率（置信度）


    def forward(self, feats, gt_bboxes=None, gt_labels=None, img_metas=None):

        # input projection and embedding
        (memory, spatial_shapes, level_start_index) = self._get_encoder_input(feats)

        # prepare denoising training
        if self.training and self.dn_cfg is not None:
            denoising_class, denoising_bbox_unact, attn_mask, dn_meta = \
                get_contrastive_denoising_training_group(gt_bboxes,
                                                         gt_labels,
                                                         img_metas,
                                                         self.num_classes,
                                                         self.num_queries,
                                                         self.denoising_class_embed,
                                                         num_denoising=self.num_denoising,
                                                         label_noise_ratio=self.label_noise_ratio,
                                                         box_noise_scale=self.box_noise_scale,
                                                         angle_noise_scale=self.angle_noise_scale)
        else:
            denoising_class, denoising_bbox_unact, attn_mask, dn_meta = None, None, None, None

        if self.dqs_cfg is not None:
            decoder_input = self._get_dqs_decoder_input(memory, spatial_shapes, level_start_index, denoising_class, denoising_bbox_unact)
        else:
            decoder_input = self._get_decoder_input(memory, spatial_shapes, denoising_class, denoising_bbox_unact)

        if self.query_refine_cfg is not None:
            (target, init_ref_points_unact, init_reference_angle, enc_topk_bboxes, enc_topk_logits, enc_topk_angle_encode,
             refine_topk_bboxes, refine_topk_logits, refine_topk_angle_encode) = decoder_input

        else:
            (target, init_ref_points_unact, init_reference_angle, enc_topk_bboxes, enc_topk_logits, enc_topk_angle_encode) = decoder_input

        # decoder
        decoder_output = self.decoder(
            target,
            init_ref_points_unact,
            init_reference_angle,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            self.dec_angle_head,
            self.angle_coder,
            attn_mask=attn_mask,
            # mask_self_attention_cfg=self.mask_self_attention_cfg
        )

        if self.is_output_sampl_locs:
            if self.is_decouple_multihead:
                out_bboxes, out_logits, out_angles, out_sampl_locs_reg, out_sampl_locs_cls = decoder_output
            else:
                out_bboxes, out_logits, out_angles, out_sampl_locs = decoder_output
        else:
            out_bboxes, out_logits, out_angles = decoder_output

        if self.training and dn_meta is not None:
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, dn_meta['dn_num_split'], dim=2)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta['dn_num_split'], dim=2)
            dn_out_angles, out_angles = torch.split(out_angles, dn_meta['dn_num_split'], dim=2)


        out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1], 'pred_angles': out_angles[-1]}

        if self.training and self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(out_logits[:-1], out_bboxes[:-1], out_angles[:-1])
            out['aux_outputs'].extend(self._set_aux_loss([enc_topk_logits], [enc_topk_bboxes], [enc_topk_angle_encode]))

            if self.query_refine_cfg is not None:
                out['aux_outputs'].extend(
                    self._set_aux_loss([refine_topk_logits], [refine_topk_bboxes], [refine_topk_angle_encode]))

            if self.training and dn_meta is not None:
                out['dn_aux_outputs'] = self._set_aux_loss(dn_out_logits, dn_out_bboxes, dn_out_angles)
                out['dn_meta'] = dn_meta

        if (not self.training) and self.is_output_sampl_locs:
            if self.is_decouple_multihead:
                out['sampl_locs_reg'] = out_sampl_locs_reg[-1]
                out['sampl_locs_cls'] = out_sampl_locs_cls[-1]
            else:
                out['sampl_locs'] = out_sampl_locs[-1]

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, outputs_angle):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_boxes': b, 'pred_angles': c}
                for a, b, c in zip(outputs_class, outputs_coord, outputs_angle)]

    def get_cdn_matched_indices(self, dn_meta, gt_labels):
        '''get_cdn_matched_indices
        '''
        dn_positive_idx, dn_num_group = dn_meta["dn_positive_idx"], dn_meta["dn_num_group"]
        num_gts = [len(t) for t in gt_labels]
        device = gt_labels[0].device

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)  # 生成真实框索引
                gt_idx = gt_idx.tile(dn_num_group)  # 将真实框索引重复dn_num_group 次，用于匹配每组的去噪正样本
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))  # 去噪正样本的预测框索引和重复后的真实框索引组成一个元组，记录匹配关系
            else:
                dn_match_indices.append((torch.zeros(0, dtype=torch.int64, device=device), \
                                         torch.zeros(0, dtype=torch.int64,
                                                     device=device)))  # num_gt == 0 匹配关系为空，返回两个空张量

        return dn_match_indices

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)]) ##是哪张图像的索引
        src_idx = torch.cat([src for (src, _) in indices]) #被匹配的预测框的索引
        return batch_idx, src_idx


    def loss(self, outputs, gt_bboxes, gt_labels, img_metas, gt_bboxes_ignore=None):
        """
            Loss function for RotatedRTDETRTransformerHead.

            Args:
                outputs (dict): Model output dictionary containing:
                    - 'pred_logits': Final classification logits, shape [bs, num_queries, cls_out_channels].
                    - 'pred_boxes': Final bounding box predictions, shape [bs, num_queries, 5].
                    - 'aux_outputs': Optional, intermediate decoder outputs.
                    - 'dn_aux_outputs': Optional, denoising decoder outputs.
                gt_bboxes (list[Tensor]): Ground truth bounding boxes for each image, shape [num_gts, 5].
                gt_labels (list[Tensor]): Ground truth labels for each image, shape [num_gts].
                img_metas (list[dict]): Image meta information.

            Returns:
                dict: A dictionary of computed losses.
            """

        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        # Extract final layer predictions
        all_cls_scores = outputs['pred_logits']
        all_bbox_preds = outputs['pred_boxes']
        all_angles_preds = outputs['pred_angles']

        # Compute losses for the final layer
        loss_cls, loss_bbox, loss_iou, loss_angle = self.loss_single(
            all_cls_scores, all_bbox_preds, all_angles_preds, gt_bboxes, gt_labels,  img_metas
        )

        # Initialize loss dictionary
        loss_dict = dict(
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            loss_iou=loss_iou,
            loss_angle=loss_angle,
        )

        # Handle auxiliary outputs (intermediate decoder outputs)
        if 'aux_outputs' in outputs:
            aux_outputs = outputs['aux_outputs']
            aux_losses = multi_apply(
                self.loss_single,
                [aux['pred_logits'] for aux in aux_outputs],
                [aux['pred_boxes'] for aux in aux_outputs],
                [aux['pred_angles'] for aux in aux_outputs],
                [gt_bboxes for _ in range(len(aux_outputs))],
                [gt_labels for _ in range(len(aux_outputs))],
                [img_metas for _ in range(len(aux_outputs))]
            )
            for i, (loss_cls, loss_bbox, loss_iou, loss_angle) in enumerate(zip(*aux_losses)):
                loss_dict[f'aux_{i}.loss_cls'] = loss_cls
                loss_dict[f'aux_{i}.loss_bbox'] = loss_bbox
                loss_dict[f'aux_{i}.loss_iou'] = loss_iou
                loss_dict[f'aux_{i}.loss_angle'] = loss_angle

            # Handle denoising auxiliary outputs

        if 'dn_aux_outputs' in outputs:
            assert 'dn_meta' in outputs, ''
            indices = self.get_cdn_matched_indices(outputs['dn_meta'], gt_labels) # 去噪正样本的预测框索引和重复后的真实框索引组成一个元组，记录匹配关系
            num_boxes = sum(len(t) for t in gt_labels) * outputs['dn_meta']['dn_num_group']

            for i, aux_outputs in enumerate(outputs['dn_aux_outputs']):
                # 提取分类和边界框预测
                cls_scores = aux_outputs['pred_logits']  # [bs, num_queries, num_classes]
                bbox_preds = aux_outputs['pred_boxes']  # [bs, num_queries, 4]
                angle_preds = aux_outputs['pred_angles']

                # 根据匹配索引提取正负样本
                idx = self._get_src_permutation_idx(indices)  #（batch_idx, src_idx）
                src_labels = torch.full(cls_scores.shape[:2], self.num_classes,
                                        dtype=torch.long, device=cls_scores.device) # 初始化分类目标（标签）
                src_labels[idx] = torch.cat([t[j] for t, (_, j) in zip(gt_labels, indices)]) #更新匹配预测框的分类目标

                src_label_weights = torch.ones_like(src_labels, dtype=torch.float32, device=cls_scores.device)
                src_cls_scores = cls_scores.reshape(-1, cls_scores.shape[-1])  # [batch_size * num_queries, num_classes]
                src_labels = src_labels.flatten()
                src_label_weights = src_label_weights.flatten()

                # 分类损失
                cls_avg_factor = max(1, len(src_labels))
                loss_cls = self.loss_cls(src_cls_scores, src_labels, src_label_weights, avg_factor=cls_avg_factor)

                # 提取匹配的预测边界框和真实框
                src_bboxes = bbox_preds[idx]  # [matched_queries, 5]
                tgt_bboxes = torch.cat([t[j] for t, (_, j) in zip(gt_bboxes, indices)],
                                       dim=0)  # [matched_queries, 5]

                # 分开(gt_bboxes)中的 (x, y, w, h) 和 (a)
                tgt_xywh = tgt_bboxes[:, :4]  # [matched_queries, 4] (x, y, w, h)
                tgt_angles = tgt_bboxes[:, 4]  # [matched_queries] (a)

                # 提取匹配的预测角度
                src_angles = angle_preds[idx]  # [matched_queries] 预测角度

                # 计算回归损失
                bbox_weights = torch.ones_like(src_bboxes, device=src_bboxes.device)
                loss_bbox = self.loss_bbox(src_bboxes, tgt_xywh, bbox_weights, avg_factor=num_boxes)

                # 计算 IoU 损失

                if self.angle_dual_optim:
                    # 如果 `self.angle_dual_optim` 为 True，合并预测框和角度
                    src_angles_decode = self.angle_coder.decode(src_angles)
                    complete_pred_bboxes = torch.cat([src_bboxes, src_angles_decode.unsqueeze(-1)],
                                                     dim=-1)  # [matched_queries, 5]
                    bbox_weights = torch.ones_like(complete_pred_bboxes, device=complete_pred_bboxes.device)
                    loss_iou = self.loss_iou(self.obb2xyxy(complete_pred_bboxes), self.obb2xyxy(tgt_bboxes), bbox_weights, avg_factor=num_boxes)

                else:
                    # 如果 `self.angle_dual_optim` 为 False，只基于 `x, y, w, h` 计算 IoU
                    loss_iou = self.loss_iou(bbox_cxcywh_to_xyxy(src_bboxes), bbox_cxcywh_to_xyxy(tgt_xywh), bbox_weights, avg_factor=num_boxes)

                angle_weights = torch.ones_like(src_angles, device=src_angles.device)
                tgt_angles_encode = self.angle_coder.encode(tgt_angles.unsqueeze(-1))
                loss_angle = self.loss_angle(src_angles, tgt_angles_encode, angle_weights, avg_factor=num_boxes)

                # 按层存储损失
                loss_dict[f'dn_{i}.loss_cls'] = loss_cls
                loss_dict[f'dn_{i}.loss_bbox'] = loss_bbox
                loss_dict[f'dn_{i}.loss_iou'] = loss_iou
                loss_dict[f'dn_{i}.loss_angle'] = loss_angle

        return loss_dict

    def loss_single(self,
                    cls_scores,
                    bbox_preds,
                    angles_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    img_metas,
                    gt_bboxes_ignore=None):
        """
        Compute loss for a single decoder layer.

        Args:
            cls_scores (Tensor): Classification scores, shape [bs, num_queries, cls_out_channels].
            bbox_preds (Tensor): Bounding box predictions, shape [bs, num_queries, 5].
            gt_bboxes (list[Tensor]): Ground truth bounding boxes for each image.
            gt_labels (list[Tensor]): Ground truth labels for each image.
            img_metas (list[dict]): Image meta information.

        Returns:
            tuple: Classification loss, bbox regression loss, GIoU loss.
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        angles_encode_preds_list = [angles_preds[i] for i in range(num_imgs)]

        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list, angles_encode_preds_list,
                                           gt_bboxes_list, gt_labels_list,
                                           img_metas, gt_bboxes_ignore)

        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         angles_gt_encode_list, angle_weights_list, num_total_pos, num_total_neg) = cls_reg_targets

        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)
        angle_targets = torch.cat(angles_gt_encode_list, 0)
        angle_weights = torch.cat(angle_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
                         num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)

        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        bbox_preds = bbox_preds.reshape(-1, 4)
        loss_iou_name = type(self.loss_iou).__name__

        angle_targets = angle_targets.reshape(-1, self.encode_size)
        angles_preds = angles_preds.reshape(-1, self.encode_size)

        if self.angle_dual_optim:
            assert loss_iou_name in ('RotatedIoULoss', 'KFLoss', 'GDLoss', 'IoULoss')  # 改日再增加KLDLoss

            angle_targets_decode = self.angle_coder.decode(angle_targets).reshape(-1, 1)
            angles_preds_decode = self.angle_coder.decode(angles_preds).reshape(-1, 1)

            rbboxes_gt = torch.cat([bbox_targets, angle_targets_decode], dim=1)  # (num_samples, 5) -> (x, y, w, h, a)
            rbboxes = torch.cat([bbox_preds, angles_preds_decode], dim=1)  # 预测框合并角度信息

            # bbox_weights = torch.cat([bbox_weights, bbox_weights[:, :1]], dim=1)

            if loss_iou_name == 'IoULoss':
                loss_iou = self.loss_iou(
                    self.obb2xyxy(rbboxes), self.obb2xyxy(rbboxes_gt), weight=bbox_weights, avg_factor=num_total_pos
                )
            else:
                bbox_weights_5 = torch.cat([bbox_weights, bbox_weights[:, :1]], dim=1)
                loss_iou = self.loss_iou(rbboxes, rbboxes_gt, weight=bbox_weights_5, avg_factor=num_total_pos)

        else:
            rbboxes_gt = bbox_targets
            rbboxes = bbox_preds
            loss_iou = self.loss_iou(
                bbox_cxcywh_to_xyxy(rbboxes),
                bbox_cxcywh_to_xyxy(rbboxes_gt),
                weight=bbox_weights,
                avg_factor=num_total_pos)

        loss_bbox = self.loss_bbox(
            bbox_preds, bbox_targets, bbox_weights, avg_factor=num_total_pos)


        loss_angle = self.loss_angle(angles_preds, angle_targets, angle_weights, avg_factor=num_total_pos * self.encode_size)

        return loss_cls, loss_bbox, loss_iou, loss_angle


    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    angles_encode_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    img_metas,
                    gt_bboxes_ignore_list=None):

        assert gt_bboxes_ignore_list is None, \
            'Only supports for gt_bboxes_ignore setting to None.'

        num_imgs = len(cls_scores_list)
        gt_bboxes_ignore_list = [
            gt_bboxes_ignore_list for _ in range(num_imgs)
        ]

        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list, angles_gt_encode_list, angle_weights_list,
         pos_inds_list, neg_inds_list) = multi_apply(
            self._get_target_single, cls_scores_list, bbox_preds_list, angles_encode_preds_list,
            gt_bboxes_list, gt_labels_list, img_metas, gt_bboxes_ignore_list)
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
                angles_gt_encode_list, angle_weights_list, num_total_pos, num_total_neg)

    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
                           angles_encode_pred,
                           gt_bboxes,
                           gt_labels,
                           img_meta,
                           gt_bboxes_ignore=None):
        """"Compute regression and classification targets for one image.

        Outputs from a single decoder layer of a single feature level are used.

        Args:
            cls_score (Tensor): Box score logits from a single decoder layer
                for one image. Shape [num_query, cls_out_channels].
            bbox_pred (Tensor): Sigmoid outputs from a single decoder layer
                for one image, with normalized coordinate (cx, cy, w, h) and
                shape [num_query, 4].
            gt_bboxes (Tensor): Ground truth bboxes for one image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (Tensor): Ground truth class indices for one image
                with shape (num_gts, ).
            img_meta (dict): Meta information for one image.
            gt_bboxes_ignore (Tensor, optional): Bounding boxes
                which can be ignored. Default None.

        Returns:
            tuple[Tensor]: a tuple containing the following for one image.

                - labels (Tensor): Labels of each image.
                - label_weights (Tensor]): Label weights of each image.
                - bbox_targets (Tensor): BBox targets of each image.
                - bbox_weights (Tensor): BBox weights of each image.
                - pos_inds (Tensor): Sampled positive indices for each image.
                - neg_inds (Tensor): Sampled negative indices for each image.
        """

        num_bboxes = bbox_pred.size(0)
        num_gts = gt_bboxes.size(0)

        if num_gts == 0:
            # 全部设为背景类
            labels = gt_bboxes.new_full((num_bboxes,), self.num_classes, dtype=torch.long)
            label_weights = gt_bboxes.new_ones(num_bboxes)

            # 回归与角度目标/权重置零（无正样本）
            bbox_targets = bbox_pred.new_zeros((num_bboxes, 4))
            bbox_weights = bbox_pred.new_zeros((num_bboxes, 4))

            angles = angles_encode_pred.new_zeros((num_bboxes, self.encode_size))
            angle_weights = angles_encode_pred.new_zeros((num_bboxes, self.encode_size))

            # 正负样本索引：无正样本，负样本为全部 query
            pos_inds = gt_bboxes.new_zeros((0,), dtype=torch.long)
            neg_inds = torch.arange(num_bboxes, device=bbox_pred.device)

            return (labels, label_weights, bbox_targets, bbox_weights,
                    angles, angle_weights, pos_inds, neg_inds)

        # assigner and sampler
        gt_angles_encode = self.angle_coder.encode(gt_bboxes[:, -1].view(-1, 1))

        assign_result = self.assigner.assign(bbox_pred, cls_score, angles_encode_pred, gt_bboxes[:, :-1], gt_angles_encode,
                                             gt_labels, img_meta, gt_bboxes_ignore,
                                             angle_coder=self.angle_coder,angle_dual_optimi=self.angle_dual_optim)

        sampling_result = self.sampler.sample(assign_result, bbox_pred,
                                              gt_bboxes)
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds

        # label targets
        labels = gt_bboxes.new_full((num_bboxes, ),
                                    self.num_classes,
                                    dtype=torch.long)
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
        # label_weights = gt_bboxes.new_ones(num_bboxes)
        label_weights = gt_bboxes.new_ones(num_bboxes)

        # bbox targets
        bbox_targets = torch.zeros_like(bbox_pred)
        bbox_weights = torch.zeros_like(bbox_pred)
        bbox_weights[pos_inds] = 1.0

        angles = torch.zeros_like(angles_encode_pred)
        angle_weights = torch.zeros_like(angles_encode_pred)
        angle_weights[pos_inds] = 1.0

        img_h, img_w, _ = img_meta['img_shape']

        # DETR regress the relative position of boxes (cxcywh) in the image.
        # Thus the learning target should be normalized by the image size, also
        # the box format should be converted from defaultly x1y1x2y2 to cxcywh.
        factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                       img_h]).unsqueeze(0)

        pos_gt_bboxes_normalized = sampling_result.pos_gt_bboxes[:, :-1] / factor
        # pos_gt_bboxes_targets = bbox_xyxy_to_cxcywh(pos_gt_bboxes_normalized)
        pos_gt_bboxes_targets = pos_gt_bboxes_normalized
        angles[pos_inds] = gt_angles_encode[sampling_result.pos_assigned_gt_inds]

        bbox_targets[pos_inds] = pos_gt_bboxes_targets
        return (labels, label_weights, bbox_targets, bbox_weights, angles, angle_weights,
                pos_inds, neg_inds)

    def forward_train(self,
                      x,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None,
                      proposal_cfg=None,
                      **kwargs):
        """Forward function for training mode.

                Args:
                    x (list[Tensor]): Features from backbone.
                    img_metas (list[dict]): Meta information of each image, e.g.,
                        image size, scaling factor, etc.
                    gt_bboxes (Tensor): Ground truth bboxes of the image,
                        shape (num_gts, 4).
                    gt_labels (Tensor): Ground truth labels of each box,
                        shape (num_gts,).
                    gt_bboxes_ignore (Tensor): Ground truth bboxes to be
                        ignored, shape (num_ignored_gts, 4).
                    proposal_cfg (mmcv.Config): Test / postprocessing configuration,
                        if None, test_cfg would be used.

                Returns:
                    dict[str, Tensor]: A dictionary of loss components.
                """
        assert proposal_cfg is None, '"proposal_cfg" must be None'
        outs = self(x, gt_bboxes, gt_labels, img_metas)
        # if gt_labels is None:
        #     loss_inputs = outs + (gt_bboxes, img_metas)
        # else:
        loss_inputs = (outs, gt_bboxes, gt_labels, img_metas)
        losses = self.loss(*loss_inputs, gt_bboxes_ignore=gt_bboxes_ignore)
        return losses

    def get_bboxes(self,
                   all_cls_scores,
                   all_bbox_preds,
                   all_angle_preds,
                   img_metas,
                   rescale=False,
                   all_sampl_locs=None,
                   all_sampl_locs_reg=None,
                   all_sampl_locs_cls=None
                   ):
        """Transform network outputs for a batch into bbox predictions.

        Args:
            all_cls_scores (Tensor): Classification score of all
                decoder layers, has shape
                [nb_dec, bs, num_query, cls_out_channels].
            all_bbox_preds (Tensor): Sigmoid regression
                outputs of all decode layers. Each is a 4D-tensor with
                normalized coordinate format (cx, cy, w, h) and shape
                [nb_dec, bs, num_query, 4].
            img_metas (list[dict]): Meta information of each image.
            rescale (bool, optional): If True, return boxes in original
                image space. Default False.

        Returns:
            list[list[Tensor, Tensor]]: Each item in result_list is 2-tuple. \
                The first item is an (n, 5) tensor, where the first 4 columns \
                are bounding box positions (tl_x, tl_y, br_x, br_y) and the \
                5-th column is a score between 0 and 1. The second item is a \
                (n,) tensor where each item is the predicted class label of \
                the corresponding box.
        """
        # cls_scores = all_cls_scores[-1]
        # bbox_preds = all_bbox_preds[-1]

        result_list = []
        for img_id in range(len(img_metas)):
            cls_score = all_cls_scores[img_id]
            bbox_pred = all_bbox_preds[img_id]
            angle_pred = self.angle_coder.decode(all_angle_preds[img_id])
            img_shape = img_metas[img_id]['img_shape']
            scale_factor = img_metas[img_id]['scale_factor']

            sampl_locs = all_sampl_locs[img_id] if all_sampl_locs is not None else None
            sampl_locs_reg = all_sampl_locs_reg[img_id] if all_sampl_locs_reg is not None else None
            sampl_locs_cls = all_sampl_locs_cls[img_id] if all_sampl_locs_cls is not None else None

            proposals = self._get_bboxes_single(cls_score, bbox_pred, angle_pred,
                                                img_shape, scale_factor, rescale,
                                                sampl_locs=sampl_locs,
                                                sampl_locs_reg=sampl_locs_reg,
                                                sampl_locs_cls=sampl_locs_cls,
                                                )
            result_list.append(proposals)
        return result_list

    def _get_bboxes_single(self,
                           cls_score,
                           bbox_pred,
                           angle_pred,
                           img_shape,
                           scale_factor,
                           rescale=False,
                           sampl_locs=None,
                           sampl_locs_reg=None,
                           sampl_locs_cls=None
                           ):
        """Transform outputs from the last decoder layer into bbox predictions
        for each image.

        Args:
            cls_score (Tensor): Box score logits from the last decoder layer
                for each image. Shape [num_query, cls_out_channels].
            bbox_pred (Tensor): Sigmoid outputs from the last decoder layer
                for each image, with coordinate format (cx, cy, w, h) and
                shape [num_query, 4].
            img_shape (tuple[int]): Shape of input image, (height, width, 3).
            scale_factor (ndarray, optional): Scale factor of the image arange
                as (w_scale, h_scale, w_scale, h_scale).
            rescale (bool, optional): If True, return boxes in original image
                space. Default False.

        Returns:
            tuple[Tensor]: Results of detected bboxes and labels.

                - det_bboxes: Predicted bboxes with shape [num_query, 5], \
                    where the first 4 columns are bounding box positions \
                    (tl_x, tl_y, br_x, br_y) and the 5-th column are scores \
                    between 0 and 1.
                - det_labels: Predicted labels of the corresponding box with \
                    shape [num_query].
        """
        assert len(cls_score) == len(bbox_pred) == len(angle_pred)
        max_per_img = self.test_cfg.get('max_per_img', self.num_queries)
        # exclude background
        if self.loss_cls.use_sigmoid:
            cls_score = cls_score.sigmoid()
            scores, indexes = cls_score.view(-1).topk(max_per_img)
            det_labels = indexes % self.num_classes
            bbox_index = indexes // self.num_classes
            bbox_pred = bbox_pred[bbox_index]
            angle = angle_pred[bbox_index].view(-1, 1)
            bbox_pred = torch.cat((bbox_pred, angle), dim=1)

        else:
            scores, det_labels = F.softmax(cls_score, dim=-1)[..., :-1].max(-1)
            scores, bbox_index = scores.topk(max_per_img)
            bbox_pred = bbox_pred[bbox_index]
            angle = angle_pred[bbox_index]
            bbox_pred = torch.cat((bbox_pred, angle), dim=1)
            det_labels = det_labels[bbox_index]

        bbox_pred[..., :4] = bbox_pred[..., :4] * img_shape[1]
        if rescale:
            bbox_pred[:, :4] /= bbox_pred[:, :4].new_tensor(scale_factor)
        det_bboxes = torch.cat((bbox_pred, scores.unsqueeze(1)), -1)

        # === 同步筛选采样点（如果有） ===
        has_locs = (sampl_locs is not None) or (sampl_locs_reg is not None) or (sampl_locs_cls is not None)
        if not has_locs:
            return det_bboxes, det_labels

        def _denorm_pts(pts: torch.Tensor) -> torch.Tensor:
            # pts: [K, P, 2]  (x,y) in [0,1]
            if pts is None:
                return None
            pts = pts.clone()
            # 先映射到测试尺度（img_shape: (h, w, 3)）
            pts[..., 0] = pts[..., 0] * img_shape[1]
            pts[..., 1] = pts[..., 1] * img_shape[0]
            # 再映射回原图
            if rescale:
                sf = det_bboxes.new_tensor(scale_factor)  # [w_scale, h_scale, w_scale, h_scale]
                w_scale, h_scale = sf[0], sf[1]
                pts[..., 0] = pts[..., 0] / w_scale
                pts[..., 1] = pts[..., 1] / h_scale
            return pts

        extra = {}
        # 统一假设采样点首维是 query 维（Q, ...），用 bbox_index 选出 topK
        if sampl_locs is not None:
            pts = sampl_locs[bbox_index]  # [K, P, 2] (normed)
            extra['sampl_locs'] = _denorm_pts(pts)  # -> 原图像素

        if sampl_locs_reg is not None:
            pts = sampl_locs_reg[bbox_index]
            extra['sampl_locs_reg'] = _denorm_pts(pts)

        if sampl_locs_cls is not None:
            pts = sampl_locs_cls[bbox_index]
            extra['sampl_locs_cls'] = _denorm_pts(pts)

        return (det_bboxes, det_labels, extra) if len(extra) > 0 else (det_bboxes, det_labels)

    def simple_test_bboxes(self, feats, img_metas, rescale=False):
        """Test det bboxes without test-time augmentation.

        Args:
            feats (tuple[torch.Tensor]): Multi-level features from the
                upstream network, each is a 4D-tensor.
            img_metas (list[dict]): List of image information.
            rescale (bool, optional): Whether to rescale the results.
                Defaults to False.

        Returns:
            list[tuple[Tensor, Tensor]]: Each item in result_list is 2-tuple.
                The first item is ``bboxes`` with shape (n, 5),
                where 5 represent (tl_x, tl_y, br_x, br_y, score).
                The shape of the second tensor in the tuple is ``labels``
                with shape (n,)
        """
        # forward of this head requires img_metas
        outs = self.forward(feats)

        all_cls_scores = outs['pred_logits']
        all_bbox_preds = outs['pred_boxes']
        all_angle_preds = outs['pred_angles']

        # 采样点（可选）
        all_sampl_locs = None
        all_sampl_locs_reg = None
        all_sampl_locs_cls = None
        if getattr(self, 'is_output_sampl_locs', False):
            if getattr(self, 'is_decouple_multihead', False):
                all_sampl_locs_reg = outs.get('sampl_locs_reg', None)  # 形状以你的实现为准，[B,Q,...]
                all_sampl_locs_cls = outs.get('sampl_locs_cls', None)
            else:
                all_sampl_locs = outs.get('sampl_locs', None)

        results_list = self.get_bboxes(
            all_cls_scores=all_cls_scores,
            all_bbox_preds=all_bbox_preds,
            all_angle_preds=all_angle_preds,
            img_metas=img_metas,
            rescale=rescale,
            all_sampl_locs=all_sampl_locs,
            all_sampl_locs_reg=all_sampl_locs_reg,
            all_sampl_locs_cls=all_sampl_locs_cls,
        )
        return results_list






















