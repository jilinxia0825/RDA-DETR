angle_version = 'le90'  # The angle version

_base_ = [
   './rotated_rtdetr_pr50_dota_angle_pred_single_optimi_le90_epoch_50.py'
]

# learning policy
lr_config = dict(policy='step', step=[70])
runner = dict(type='EpochBasedRunner', max_epochs=80)
evaluation = dict(interval=1, metric='mAP', save_best='auto')

work_dir = 'work_dirs/new_refine/'
