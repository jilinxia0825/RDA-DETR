angle_version = 'le90'  # The angle version
_base_ = [
    './rotated_rtdetr_pr50_dota_angle_pred_single_optimi_le90_epoch_50.py'
]

data_root = '/home/jlx/data/DOTA/split_ss_dota/'

model = dict(
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        num_queries=500,
        agent_attention_cfg=dict(
            agent_num=100,
            agent_gene_type = 'linear_trans'
        ),
        learnt_init_query=False,
        ref_points_trans_query=False,
        angle_dual_optimi=False,
    ),
)

# learning policy
lr_config = dict(policy='step', step=[40])
runner = dict(type='EpochBasedRunner', max_epochs=50)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
