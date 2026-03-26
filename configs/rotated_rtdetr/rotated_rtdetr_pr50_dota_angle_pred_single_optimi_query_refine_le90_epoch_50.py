angle_version = 'le90'  # The angle version
_base_ = [
    './rotated_rtdetr_pr50_dota_angle_pred_single_optimi_le90_epoch_50.py'
]

data_root = '/home/jlx/data/DOTA/split_ss_dota/'

model = dict(
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        query_refine_cfg=dict(
            num_query_init=500,
            is_linear_refine=False,
            is_pred_topk=True,
        ),
        angle_dual_optimi=False,
    ),
)

lr_config = dict(policy='step', step=[90])
runner = dict(type='EpochBasedRunner', max_epochs=100)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
