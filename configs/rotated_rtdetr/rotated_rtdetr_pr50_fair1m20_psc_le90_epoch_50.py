angle_version = 'le90'  # The angle version
_base_ = [
    '../_base_/datasets/fair1m2_0.py', '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py'
]

data_root = '/home/jlx/data/FAIR1M2.0_DOTA/split_ss_fair1m20/'

model = dict(
    type='RotatedRTDETR',  # The name of detector
    backbone=dict(  # The config of backbone
        type='PResNet',  # The type of the backbone
        depth=50,
        variant='d',
        freeze_at=0,
        return_idx=[1, 2, 3],
        num_stages=4,
        freeze_norm=True,
        pretrained=True),
    neck=dict(
        type='RotatedRTDETRHybridEncoder',
        in_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32],
        # intra
        hidden_dim=256,
        use_encoder_idx=[2],
        num_encoder_layers=1,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.,
        enc_act='gelu',
        pe_temperature=10000,
        #cross
        expansion=1.0,
        depth_mult=1,
        act='silu',
        # eval
        eval_spatial_size=None),
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        num_classes=37,
        hidden_dim=256,
        num_queries=300,
        # position_embed_type='sine',
        feat_channels=[256, 256, 256],
        feat_strides=[8, 16, 32],
        num_levels=3,
        num_decoder_points=4,
        nhead=8,
        num_decoder_layers=6,
        dim_feedforward=1024,
        dropout=0.,
        activation="relu",
        ref_points_trans_query=True,
        is_output_sampl_locs=False,
        eval_spatial_size=None,
        eval_idx=-1,
        eps=1e-2,
        angle_coder=dict(
            type='PSCCoder',
            angle_version=angle_version,
            dual_freq=False,
            num_step=3,
            thr_mod=0),
        angle_dual_optimi=False,
        aux_loss=True,
        sync_cls_avg_factor=False,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=2.0),
        # loss_iou=dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
        loss_iou=dict(type='GIoULoss', loss_weight=5.0),  #RotatedIoULoss
        loss_angle=dict(type='SmoothL1Loss', loss_weight=2.0),
    ),
    train_cfg=dict(
        assigner=dict(
            type='RotatedRTDETRHungarianAssigner',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBoxL1Cost', weight=2.0, box_format='xywh'),
            iou_cost=dict(type='IoUCost', iou_mode='giou', weight=5.0),  #RotatedIoUCost
            # iou_cost=dict(type='IoUCost', iou_mode='giou', weight=5.0)
            # angle_cost=dict(type='AngleL1Cost', weight=1.0)
        )),
    test_cfg=dict()
)
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RResize', img_scale=(800, 800)),
    dict(
        type='RRandomFlip',
        flip_ratio=[0.25, 0.25, 0.25],
        direction=['horizontal', 'vertical', 'diagonal'],
        version=angle_version),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels'])
]
data = dict(
    train=dict(pipeline=train_pipeline, filter_empty_gt=False, version=angle_version),
    val=dict(version=angle_version),
    test=dict(version=angle_version))
optimizer = dict(
    _delete_=True,
    type='AdamW',
    lr=1e-4,
    weight_decay=0.00001,
    betas=(0.9, 0.999),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
            'sampling_offsets': dict(lr_mult=0.1),
            'reference_points': dict(lr_mult=0.1)
        }))
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
# learning policy
lr_config = dict(policy='step', step=[40])
runner = dict(type='EpochBasedRunner', max_epochs=50)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
