angle_version = 'le90'  # The angle version
_base_ = [
    'rotated_rtdetr_pr50_dota_angle_pred_single_optimi_le90_epoch_50.py'
]

data_root = '/home/sun/data/DOTA/split_ss_dota/'

model = dict(
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        ref_points_trans_query=True,
        dqs_cfg=dict(type='nms_rotated', iou_threshold=0.7),# nms_pre=1000
    ),
)

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
# learning policy
lr_config = dict(policy='step', step=[40])
runner = dict(type='EpochBasedRunner', max_epochs=50)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
