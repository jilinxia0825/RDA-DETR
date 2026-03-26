angle_version = 'le90'  # The angle version

_base_ = [
   './rotated_rtdetr_pr50_dota_psc_nq500_le90_epoch_50.py'
]
data_root = '/data1/JLX/DOTA/split_ss_dota/'
model = dict(
    type='RotatedRTDETR',  # The name of detector
    bbox_head=dict(
        type='RotatedRTDETRAnglePredHead',
        num_queries=500,
        ref_points_trans_query=True,
        is_rot_deform_attn=True,
        agent_attention_cfg=dict(
            agent_num=50,
            agent_gene_type = 'linear_trans'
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
    init_cfg = dict(type='Pretrained',
                    checkpoint='./checkpoints/nq500_agent50_gate_rotattn_noln/best_mAP_epoch_75.pth'),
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
lr_config = dict(policy='step', step=[45])
runner = dict(type='EpochBasedRunner', max_epochs=60)

evaluation = dict(interval=1, metric='mAP', save_best='auto')

custom_imports = dict(
    imports=['mmrotate.custom_hooks.dynamic_ckpt_hook'],  # 路径指向你刚刚保存的 python 文件（不带 .py）
    allow_failed_imports=False
)
checkpoint_config = dict(interval=999)

custom_hooks = [
    dict(
        type='DynamicCheckpointHook',
        small_interval=10,   # 前期：每 5 个 epoch 保存 1 次
        switch_epoch=45,    # 从第 40 个 epoch 起
        large_interval=1,   # 后期：每个 epoch 都保存
        by_epoch=True,
        save_optimizer=False,   # 需要断点续训就设 True；仅推理用模型设 False 更省空间
        max_keep_ckpts=15,       # 可选：只保留最近的 N 个检查点
        priority=50
    )
]

find_unused_parameters = True
work_dir = 'work_dirs/new_refine02/'