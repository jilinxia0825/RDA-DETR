angle_version = 'le90'  # The angle version
_base_ = [
   './rotated_rtdetr_pr50_dota_angle_pred_dual_optimi_le90_epoch_50.py'
]

data_root = '/home/jlx/data/DOTA/split_ss_dota/'


lr_config = dict(policy='step', step=[90])
runner = dict(type='EpochBasedRunner', max_epochs=100)
