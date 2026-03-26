angle_version = 'le90'  # The angle version

_base_ = [
   './rotated_rtdetr_pr50_dota_psc_nq300_le90_epoch_80.py'
]
data_root = '/data1/JLX/DOTA/split_ss_dota/'

model = dict(
    type='RotatedRTDETR',  # The name of detector
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        num_queries=300,
        ref_points_trans_query=True,
        is_rot_deform_attn=True,
        is_decouple_multihead=True,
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
    init_cfg = dict(type='Pretrained',
                    checkpoint='../checkpoints/nq300_rotattn_dhead_radius/epoch_120.pth'),
)
# best_mAP_epoch_73.pth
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
lr_config = dict(policy='step', step=[110])
runner = dict(type='EpochBasedRunner', max_epochs=130)

evaluation = dict(interval=1, metric='mAP', save_best='auto')
checkpoint_config = dict(interval=5)

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
