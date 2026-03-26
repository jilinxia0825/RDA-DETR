angle_version = 'le90'  # The angle version

_base_ = [
   './rotated_rtdetr_pr50_dota_psc_le90_epoch_50.py'
]

model = dict(
    type='RotatedRTDETR',  # The name of detector
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        num_queries=300,
        ref_points_trans_query=True,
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

data = dict(
    samples_per_gpu=8,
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
lr_config = dict(policy='step', step=[70])
runner = dict(type='EpochBasedRunner', max_epochs=80)

evaluation = dict(interval=1, metric='mAP', save_best='auto')
checkpoint_config = dict(interval=5)

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
