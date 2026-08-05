angle_version = 'le90'  # The angle version
data_root = '/data1/jlx/DOTA/split_ss_dota1_5/'
_base_ = [
   './rotated_rtdetr_pr50_dota15_psc_le90_epoch_50.py'
]

model = dict(
    type='RotatedRTDETR',  # The name of detector
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        num_queries=500,
        ref_points_trans_query=True,
        is_rot_deform_attn=True,
        dn_cfg=dict(
            num_denoising=100,
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            box_noise_type='xyxy',
        ),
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
    test_cfg=dict(),
)

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

data = dict(
    samples_per_gpu=4,
    workers_per_gpu=2,
    train=dict(
        ann_file=data_root + 'trainval/annfiles/',
        img_prefix=data_root + 'trainval/images/',
    ),
    val=dict(
        ann_file=data_root + 'trainval/annfiles/',
        img_prefix=data_root + 'trainval/images/',
    ),
    test=dict(
        ann_file=data_root + 'test/images/',
        img_prefix=data_root + 'test/images/',
    ))

# learning policy
lr_config = dict(policy='step', step=[45])
runner = dict(type='EpochBasedRunner', max_epochs=60)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
checkpoint_config = dict(interval=2)