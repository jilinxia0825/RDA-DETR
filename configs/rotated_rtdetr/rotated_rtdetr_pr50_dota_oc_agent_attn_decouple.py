angle_version = 'oc'  # The angle version
_base_ = [
    'rotated_rtdetr_pr50_dota_oc.py'
]

data_root = '/home/jlx/data/DOTA/split_ss_dota/'

model = dict(
    bbox_head=dict(
        num_queries=500,
        agent_attention_cfg=dict(
            agent_num=200,
            agent_gene_type = 'linear_trans'
        ),
        learnt_init_query=False,
        ref_points_trans_query=False,
        is_decoupled_cross_attn=True,
    ),
)

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

# learning policy
lr_config = dict(policy='step', step=[40])
runner = dict(type='EpochBasedRunner', max_epochs=50)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

find_unused_parameters = True
work_dir = 'work_dirs/new_refine/'
