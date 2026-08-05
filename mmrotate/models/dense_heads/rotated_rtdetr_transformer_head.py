"""by lyuwenyu
"""
from collections import OrderedDict
import copy
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import torch.nn.init as init
from mmcv.cnn import Linear, constant_init

from ..utils.rtdetr_utils import get_contrastive_denoising_training_group
from ..utils.rtdetr_utils import bias_init_with_prob

from .rtdetr_model_utils import (MLP, TransformerDecoderLayer, get_proposal_pos_embed, TransformerDecoder,
                                 QueryRefineModule, DecoupleCrossAttnDecoderLayer, DecoupleCrossAttnDecoder)

from mmrotate.models.builder import ROTATED_HEADS
from mmdet.models.dense_heads.base_dense_head import BaseDenseHead
from mmdet.core import (bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh,
                        build_assigner, build_sampler, multi_apply,
                        reduce_mean)
from ..builder import build_loss

@ROTATED_HEADS.register_module()
class RotatedRTDETRTransformerHead(BaseDenseHead):
    __share__ = ['num_classes']

    def __init__(self,
                 num_classes=80,
                 hidden_dim=256,
                 num_queries=300,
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
                 learnt_init_query=False,
                 ref_points_trans_query=False,
                 eval_spatial_size=None,
                 eval_idx=-1,
                 eps=1e-2,
                 aux_loss=True,
                 sync_cls_avg_factor=False,
                 # bbox_coder=None,
                 agent_attention_cfg=None,
                 is_decoupled_cross_attn=False,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_bbox=dict(type='L1Loss', loss_weight=5.0),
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

        super(RotatedRTDETRTransformerHead, self).__init__()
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

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        # self.bbox_coder = build_bbox_coder(bbox_coder)
        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_iou = build_loss(loss_iou)

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1

        if agent_attention_cfg is not None:
            agent_attention_cfg['num_queries'] = num_queries
        self.agent_attention_cfg = agent_attention_cfg

        self.is_decoupled_cross_attn = is_decoupled_cross_attn
        if is_decoupled_cross_attn:
            decoder_layer = DecoupleCrossAttnDecoderLayer(hidden_dim, nhead, dim_feedforward, dropout, activation, num_levels,
                                    num_decoder_points, agent_attention_cfg=agent_attention_cfg)
            self.decoder = DecoupleCrossAttnDecoder(hidden_dim, decoder_layer, num_decoder_layers, eval_idx)

        else:
            decoder_layer = TransformerDecoderLayer(hidden_dim, nhead, dim_feedforward, dropout, activation, num_levels,
                                                    num_decoder_points, agent_attention_cfg=agent_attention_cfg)
            self.decoder = TransformerDecoder(hidden_dim, decoder_layer, num_decoder_layers, eval_idx)

        self.dn_cfg = dn_cfg
        if dn_cfg is not None:
            self.num_denoising = dn_cfg['num_denoising']
            self.label_noise_ratio = dn_cfg['label_noise_ratio']
            self.box_noise_scale = dn_cfg['box_noise_scale']
            self.box_noise_type = dn_cfg.get('box_noise_type', 'cxcywh')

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
            self.denoising_class_embed = nn.Embedding(self.num_classes + 1, self.hidden_dim, padding_idx=self.num_classes)

        # decoder embedding
        if self.learnt_init_query:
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

        for _ in range(self.num_reg_fcs):
            reg_boxes_branch.append(Linear(self.hidden_dim, self.hidden_dim))
            reg_boxes_branch.append(nn.ReLU())

        reg_boxes_branch.append(Linear(self.hidden_dim, 5))
        reg_boxes_branch = nn.Sequential(*reg_boxes_branch)

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

        self.enc_bbox_head = copy.deepcopy(reg_boxes_branch)

        self.dec_score_head = nn.ModuleList([
            nn.Linear(self.hidden_dim, self.num_classes)
            for _ in range(self.num_decoder_layers)
        ])

        self.dec_bbox_head = _get_clones(reg_boxes_branch, self.num_decoder_layers)

    def init_weights(self):

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.dec_score_head:
                nn.init.constant_(m.bias, bias_init)

        for m in self.dec_bbox_head:
            constant_init(m[-1], 0, bias=0)
            nn.init.constant_(m[-1].bias.data[2:], 0.0)
        nn.init.constant_(self.dec_bbox_head[0][-1].bias.data[2:], -2.0)

        # 对decoder部分进行初始化
        for box_reg_ in self.dec_bbox_head:
            init.constant_(box_reg_[-1].weight, 0)  # 初始化最后一层权重为0
            init.constant_(box_reg_[-1].bias, 0)  # 初始化最后一层偏置为0
        init.constant_(self.dec_bbox_head[0][-1].bias[2:], -2.0)  # 将第3个及之后的偏置设为-2

        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)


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
            angle = torch.zeros((*grid_xy.shape[:-1], 1), dtype=dtype)
            anchors.append(torch.concat([grid_xy, wh, angle], -1).reshape(-1, h * w, 5))

        anchors = torch.concat(anchors, 1).to(device)  # 所有层级的锚框
        valid_mask = ((anchors[..., :4] > self.eps) * (anchors[..., :4] < 1 - self.eps)).all(-1, keepdim=True)
        anchors[..., :4] = torch.log(anchors[..., :4] / (1 - anchors[..., :4]))  # 对坐标进行 logit 转换（sigmoid 函数的逆变换）
        # anchors = torch.where(valid_mask, anchors, float('inf'))
        # anchors[valid_mask] = torch.inf # valid_mask [1, 8400, 1]
        anchors[..., :4] = anchors[..., :4].masked_fill(
            ~valid_mask, 10000)
        # anchors = torch.where(valid_mask, anchors, torch.tensor(float('inf'), dtype=dtype, device=anchors.device))  # 将无效的锚框的值设为无穷大

        return anchors, valid_mask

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
        # offset = self.enc_bbox_head(output_memory)
        enc_outputs_coord_unact_angle = self.enc_bbox_head(output_memory) + anchors  # MLP 相对偏移+初始预测值

        _, topk_ind = torch.topk(enc_outputs_class.max(-1).values, self.num_queries, dim=1)
        # topk_ind = torch.topk(
        #     enc_outputs_class[..., 0], self.num_queries, dim=1)[1]

        topk_coords_unact = enc_outputs_coord_unact_angle.gather(dim=1, \
                                                                index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                                    enc_outputs_coord_unact_angle.shape[
                                                                                                        -1]))
        topk_coords_unact_detach = topk_coords_unact.detach()

        reference_points_unact = topk_coords_unact_detach[..., :4] #没有角度的reference_points
        # reference_points_unact = reference_points_unact.sigmoid()
        # init_reference_out = reference_points_unact

        # enc_topk_bboxes = torch.cat([
        #     F.sigmoid(topk_coords_unact[..., :4]),  # 归一化的 x, y, w, h
        #     topk_coords_unact[..., 4:].detach()  # 角度不归一化，直接取值
        # ], dim=-1)
        enc_topk_bboxes = F.sigmoid(topk_coords_unact)

        enc_topk_logits = enc_outputs_class.gather(dim=1, \
                                                   index=topk_ind.unsqueeze(-1).repeat(1, 1,
                                                                                       enc_outputs_class.shape[-1]))
        # extract region features
        if self.learnt_init_query:
            target = self.tgt_embed.weight.unsqueeze(0).tile([bs, 1, 1])

        elif self.ref_points_trans_query:
            target = self.pos_trans_norm(self.pos_trans(get_proposal_pos_embed(reference_points_unact.detach())))

        else:
            target = output_memory.gather(dim=1, \
                                          index=topk_ind.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1]))
            target = target.detach() # object query

        if denoising_bbox_unact is not None:
            reference_points_unact = torch.concat(
                [denoising_bbox_unact[..., :4], reference_points_unact], 1)

        if denoising_class is not None:
            target = torch.concat([denoising_class, target], 1)

        return target, reference_points_unact.detach(), enc_topk_bboxes, enc_topk_logits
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
                                                        box_noise_type=self.box_noise_type)
        else:
            denoising_class, denoising_bbox_unact, attn_mask, dn_meta = None, None, None, None

        target, init_ref_points_unact, enc_topk_bboxes, enc_topk_logits = \
            self._get_decoder_input(memory, spatial_shapes, denoising_class, denoising_bbox_unact)

        # decoder
        out_bboxes, out_logits = self.decoder(
            target,
            init_ref_points_unact,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask)

        if self.training and dn_meta is not None:
            dn_out_bboxes, out_bboxes = torch.split(out_bboxes, dn_meta['dn_num_split'], dim=2)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta['dn_num_split'], dim=2)

        out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1]}

        if self.training and self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(out_logits[:-1], out_bboxes[:-1])
            out['aux_outputs'].extend(self._set_aux_loss([enc_topk_logits], [enc_topk_bboxes]))

            if self.training and dn_meta is not None:
                out['dn_aux_outputs'] = self._set_aux_loss(dn_out_logits, dn_out_bboxes)
                out['dn_meta'] = dn_meta

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class, outputs_coord)]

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

        # Compute losses for the final layer
        loss_cls, loss_bbox, loss_piou = self.loss_single(
            all_cls_scores, all_bbox_preds, gt_bboxes, gt_labels, img_metas
        )

        # Initialize loss dictionary
        loss_dict = dict(
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            loss_piou=loss_piou
        )

        # Handle auxiliary outputs (intermediate decoder outputs)
        if 'aux_outputs' in outputs:
            aux_outputs = outputs['aux_outputs']
            aux_losses = multi_apply(
                self.loss_single,
                [aux['pred_logits'] for aux in aux_outputs],
                [aux['pred_boxes'] for aux in aux_outputs],
                [gt_bboxes for _ in range(len(aux_outputs))],
                [gt_labels for _ in range(len(aux_outputs))],
                [img_metas for _ in range(len(aux_outputs))]
            )
            for i, (loss_cls, loss_bbox, loss_piou) in enumerate(zip(*aux_losses)):
                loss_dict[f'aux_{i}.loss_cls'] = loss_cls
                loss_dict[f'aux_{i}.loss_bbox'] = loss_bbox
                loss_dict[f'aux_{i}.loss_piou'] = loss_piou

            # Handle denoising auxiliary outputs

        if 'dn_aux_outputs' in outputs:
            assert 'dn_meta' in outputs, ''
            indices = self.get_cdn_matched_indices(outputs['dn_meta'], gt_labels) # 去噪正样本的预测框索引和重复后的真实框索引组成一个元组，记录匹配关系
            num_boxes = sum(len(t) for t in gt_labels) * outputs['dn_meta']['dn_num_group']

            for i, aux_outputs in enumerate(outputs['dn_aux_outputs']):
                # 提取分类和边界框预测
                cls_scores = aux_outputs['pred_logits']  # [bs, num_queries, num_classes]
                bbox_preds = aux_outputs['pred_boxes']  # [bs, num_queries, 5]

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

                # 计算回归损失
                bbox_weights = torch.ones_like(src_bboxes, device=src_bboxes.device)
                loss_bbox = self.loss_bbox(src_bboxes, tgt_bboxes, bbox_weights, avg_factor=num_boxes)

                # 计算 IoU 损失
                loss_piou = self.loss_iou(src_bboxes, tgt_bboxes, bbox_weights, avg_factor=num_boxes)

                # 按层存储损失
                loss_dict[f'dn_{i}.loss_cls'] = loss_cls
                loss_dict[f'dn_{i}.loss_bbox'] = loss_bbox
                loss_dict[f'dn_{i}.loss_piou'] = loss_piou

        return loss_dict

    def loss_single(self,
                    cls_scores,
                    bbox_preds,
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

        # Match predictions with ground truth
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           gt_bboxes_list, gt_labels_list,
                                           img_metas, gt_bboxes_ignore)

        #每个查询对应的类别标签、权重；        匹配的 GT 边界框及权重；
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets


        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)

        bbox_weights = torch.cat(bbox_weights_list, 0)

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

        # construct factors used for rescale bboxes
        factors = []
        for img_meta, bbox_pred in zip(img_metas, bbox_preds):
            img_h, img_w, _ = img_meta['img_shape']
            factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                           img_h, 1]).unsqueeze(0).repeat(
                bbox_pred.size(0), 1)
            factors.append(factor)
        factors = torch.cat(factors, 0)

        # DETR regress the relative position of boxes (cxcywh) in the image,
        # thus the learning target is normalized by the image size. So here
        # we need to re-scale them for calculating IoU loss
        bbox_preds = bbox_preds.reshape(-1, 5)
        rbboxes_gt = bbox_targets
        rbboxes = bbox_preds
        loss_piou = self.loss_iou(
            rbboxes,
            rbboxes_gt,
            weight=bbox_weights,
            avg_factor=num_total_pos)
        # # regression L1 loss
        loss_bbox = self.loss_bbox(
            rbboxes, rbboxes_gt, bbox_weights, avg_factor=num_total_pos)
        # return loss_cls, loss_bbox, loss_iou
        return loss_cls, loss_bbox, loss_piou


    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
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

        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, pos_inds_list, neg_inds_list) = multi_apply(
            self._get_target_single, cls_scores_list, bbox_preds_list,
            gt_bboxes_list, gt_labels_list, img_metas, gt_bboxes_ignore_list)
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, num_total_pos, num_total_neg)

    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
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
        # assigner and sampler

        assign_result = self.assigner.assign(bbox_pred, cls_score, gt_bboxes,
                                             gt_labels, img_meta,
                                             gt_bboxes_ignore)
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
        img_h, img_w, _ = img_meta['img_shape']

        # DETR regress the relative position of boxes (cxcywh) in the image.
        # Thus the learning target should be normalized by the image size, also
        # the box format should be converted from defaultly x1y1x2y2 to cxcywh.
        factor = bbox_pred.new_tensor([img_w, img_h, img_w,
                                       img_h, 1]).unsqueeze(0)
        pos_gt_bboxes_normalized = sampling_result.pos_gt_bboxes / factor
        # pos_gt_bboxes_targets = bbox_xyxy_to_cxcywh(pos_gt_bboxes_normalized)
        pos_gt_bboxes_targets = pos_gt_bboxes_normalized
        bbox_targets[pos_inds] = pos_gt_bboxes_targets
        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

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
                   enc_cls_scores,
                   enc_bbox_preds,
                   img_metas,
                   rescale=False):
        """Transform network outputs for a batch into bbox predictions.

        Args:
            all_cls_scores (Tensor): Classification score of all
                decoder layers, has shape
                [nb_dec, bs, num_query, cls_out_channels].
            all_bbox_preds (Tensor): Sigmoid regression
                outputs of all decode layers. Each is a 4D-tensor with
                normalized coordinate format (cx, cy, w, h) and shape
                [nb_dec, bs, num_query, 4].
            enc_cls_scores (Tensor): Classification scores of
                points on encode feature map , has shape
                (N, h*w, num_classes). Only be passed when as_two_stage is
                True, otherwise is None.
            enc_bbox_preds (Tensor): Regression results of each points
                on the encode feature map, has shape (N, h*w, 4). Only be
                passed when as_two_stage is True, otherwise is None.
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
            img_shape = img_metas[img_id]['img_shape']
            scale_factor = img_metas[img_id]['scale_factor']
            proposals = self._get_bboxes_single(cls_score, bbox_pred,
                                                img_shape, scale_factor,
                                                rescale)
            result_list.append(proposals)
        return result_list

    def _get_bboxes_single(self,
                           cls_score,
                           bbox_pred,
                           img_shape,
                           scale_factor,
                           rescale=False):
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
        assert len(cls_score) == len(bbox_pred)
        max_per_img = self.test_cfg.get('max_per_img', self.num_queries)
        # exclude background
        if self.loss_cls.use_sigmoid:
            cls_score = cls_score.sigmoid()
            scores, indexes = cls_score.view(-1).topk(max_per_img)
            det_labels = indexes % self.num_classes
            bbox_index = indexes // self.num_classes
            bbox_pred = bbox_pred[bbox_index]
        else:
            scores, det_labels = F.softmax(cls_score, dim=-1)[..., :-1].max(-1)
            scores, bbox_index = scores.topk(max_per_img)
            bbox_pred = bbox_pred[bbox_index]
            det_labels = det_labels[bbox_index]

        bbox_pred[..., :4] = bbox_pred[..., :4] * img_shape[1]
        if rescale:
            bbox_pred[:, :4] /= bbox_pred[:, :4].new_tensor(scale_factor)
        det_bboxes = torch.cat((bbox_pred, scores.unsqueeze(1)), -1)

        return det_bboxes, det_labels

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

        results_list = self.get_bboxes(
            all_cls_scores=all_cls_scores,
            all_bbox_preds=all_bbox_preds,
            enc_cls_scores=None,
            enc_bbox_preds=None,
            img_metas=img_metas,
            rescale=rescale
        )
        return results_list





















