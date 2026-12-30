class Controller:
    def __init__(self, config):
        self.cfg = config
        self.loss_ref = float("inf")
        self.acc_ref = float("-inf")
        self.stale = 0

    def decide(self, epoch, loss, acc, train_change, lr, final=False):
        # 两个参考值独立更新，小幅改善可以跨轮累积到阈值。
        c = self.cfg
        previous_loss, previous_acc = self.loss_ref, self.acc_ref
        loss_gain = loss <= self.loss_ref - c.loss_delta
        acc_gain = acc >= self.acc_ref + c.acc_delta
        if loss_gain:
            self.loss_ref = loss
        if acc_gain:
            self.acc_ref = acc
        self.stale = 0 if loss_gain or acc_gain else self.stale + 1
        observed_stale = self.stale
        new_lr = lr
        action = "hold"
        if final:
            action, reason = "finish", "budget_complete"
        elif loss_gain or acc_gain:
            reason = "validation_progress"
        elif self.stale < c.patience:
            reason = "wait_for_evidence"
        elif lr <= c.min_lr:
            reason = "learning_rate_floor"
        else:
            # 训练损失趋势用于解释平台类型，两种情形均尝试较小步长。
            action = "reduce"
            reason = "plateau_train_falling" if train_change < 0 else "plateau_train_flat_or_rising"
            new_lr = max(c.min_lr, c.factor * lr)
            self.stale = 0
        return dict(
            epoch=epoch, val_loss=loss, val_acc=acc, train_loss_change=train_change,
            loss_ref_before=None if epoch == 1 else previous_loss,
            acc_ref_before=None if epoch == 1 else previous_acc,
            loss_gain=int(loss_gain), acc_gain=int(acc_gain),
            stale_observed=observed_stale, stale_after=self.stale,
            lr_before=lr, lr_after=new_lr, action=action, reason=reason,
        )
