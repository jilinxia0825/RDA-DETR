from mmcv.runner import HOOKS, CheckpointHook

@HOOKS.register_module()
class DynamicCheckpointHook(CheckpointHook):
    """前期用 small_interval，到了 switch_epoch 之后用 large_interval（通常=1）"""
    def __init__(self, small_interval=10, switch_epoch=45, large_interval=1, **kwargs):
        super().__init__(**kwargs)  # 可接收 save_optimizer, by_epoch, max_keep_ckpts 等原参
        self.small_interval = int(small_interval)
        self.switch_epoch = int(switch_epoch)
        self.large_interval = int(large_interval)

    def after_train_epoch(self, runner):
        # 计算当前阶段应该使用的 interval
        cur_epoch = runner.epoch + 1  # 人类计数
        interval = self.small_interval if cur_epoch < self.switch_epoch else self.large_interval
        # 暂时改写 interval，调用父类逻辑保存
        orig = self.interval
        self.interval = max(1, interval)
        super().after_train_epoch(runner)
        self.interval = orig