angle_version = 'le90'  # The angle version
_base_ = [
    './rotated_rtdetr_pr50_dota_angle_pred_single_optimi_le90_epoch_50.py'
]

data_root = '/home/jlx/data/DOTA/split_ss_dota/'

model = dict(
    type='RotatedRTDETR',  # The name of detector
    bbox_head=dict(
        dn_cfg=dict(
            num_denoising=100,
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            angle_noise_scale=0.02,
        ),
        angle_dual_optimi=False,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=2.0),
        # loss_iou=dict(type='GDLoss', loss_type='gwd', loss_weight=5.0)
        loss_iou=dict(type='GIoULoss', loss_weight=5.0),  #RotatedIoULoss
        loss_angle=dict(type='L1Loss', loss_weight=1.0),
    ),
    train_cfg=dict(
        assigner=dict(
            type='RotatedRTDETRHungarianAssigner',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBoxL1Cost', weight=2.0, box_format='xywh'),
            iou_cost=dict(type='IoUCost', iou_mode='giou', weight=5.0),  #RotatedIoUCost
            # iou_cost=dict(type='IoUCost', iou_mode='giou', weight=5.0)
            angle_cost=dict(type='AngleL1Cost', weight=1.0)
        )),
    test_cfg=dict()
)

# learning policy
lr_config = dict(policy='step', step=[90])
runner = dict(type='EpochBasedRunner', max_epochs=100)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
