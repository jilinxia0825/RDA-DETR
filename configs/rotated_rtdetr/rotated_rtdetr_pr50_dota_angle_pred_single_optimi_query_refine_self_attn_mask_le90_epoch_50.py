angle_version = 'le90'  # The angle version
_base_ = [
    './rotated_rtdetr_pr50_dota_angle_pred_single_optimi_query_refine_le90_epoch_50.py'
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
        mask_self_attention_cfg=dict(
            k_layers_neighbors=5,
            spatial_k_neighbors=10
        ),
        angle_dual_optimi=False,
    ),
)

lr_config = dict(policy='step', step=[40])
runner = dict(type='EpochBasedRunner', max_epochs=50)

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        # dict(type='TensorboardLoggerHook')
    ])


evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
