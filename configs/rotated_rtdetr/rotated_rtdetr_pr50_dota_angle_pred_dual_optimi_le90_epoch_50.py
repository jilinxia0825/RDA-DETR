angle_version = 'le90'  # The angle version
_base_ = [
   './rotated_rtdetr_pr50_dota_angle_pred_single_optimi_le90_epoch_50.py'
]

data_root = '/home/jlx/data/DOTA/split_ss_dota/'

model = dict(
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        angle_dual_optimi=True,
        loss_iou=dict(type='RotatedIoULoss', loss_weight=5.0),  # #'RotatedIoULoss', 'KFLoss', 'GDLoss(loss_type)', 'IoULoss'/////'GIoULoss'
    ),
    train_cfg=dict(
        assigner=dict(
            type='RotatedRTDETRHungarianAssigner',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBoxL1Cost', weight=2.0, box_format='xywh'),
            iou_cost=dict(type='IoUCost', iou_mode='giou', weight=5.0),  # #'IoUCost' iou_mode='giou', 'RotatedIoUCost', 'GaussianIoUCost'///
            angle_cost=dict(type='AngleL1Cost', weight=1.0)
        )),
    test_cfg=dict()
)
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RResize', img_scale=(1024, 1024)),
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
lr_config = dict(policy='step', step=[90])
runner = dict(type='EpochBasedRunner', max_epochs=100)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
