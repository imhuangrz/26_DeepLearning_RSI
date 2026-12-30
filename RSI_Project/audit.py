import math

from io_utils import read_csv, write_json


def require(condition, message):
    if not condition:
        raise ValueError(f"核验失败：{message}")


def audit(root, cfg, n_train):
    # 从指标独立重算触发条件，另检查优化器下一轮实际使用的学习率。
    results = root / "results"
    baseline, rsi, log = [read_csv(results / f"{name}.csv") for name in
                          ("baseline_results", "rsi_results", "controller_log")]
    require(len(baseline) == len(rsi) == len(log) == cfg.epochs, "日志轮数")
    loss_ref, acc_ref = math.inf, -math.inf
    stale, lr = 0, cfg.lr
    reductions = []
    for i, (b, r, d) in enumerate(zip(baseline, rsi, log), 1):
        steps = i * math.ceil(n_train / cfg.batch_size)
        for row in (b, r):
            require(int(row["epoch"]) == i and int(row["optimizer_steps"]) == steps, "训练预算")
            for k in ("train_loss", "val_loss", "train_acc", "val_acc"):
                require(math.isfinite(float(row[k])), "指标有限")
        require(int(d["epoch"]) == i and float(b["lr"]) == cfg.lr, "轮次或基线学习率")
        require(float(r["lr"]) == float(d["lr_before"]) == lr, "决策实际生效")
        if not reductions:
            require(b == r, "首个动作生效前的轨迹")
        loss, acc = float(r["val_loss"]), float(r["val_acc"])
        require((loss, acc) == (float(d["val_loss"]), float(d["val_acc"])), "反馈来源")
        gain_l, gain_a = loss <= loss_ref - cfg.loss_delta, acc >= acc_ref + cfg.acc_delta
        require((int(d["loss_gain"]), int(d["acc_gain"])) == (gain_l, gain_a), "阈值判断")
        if gain_l:
            loss_ref = loss
        if gain_a:
            acc_ref = acc
        stale = 0 if gain_l or gain_a else stale + 1
        require(int(d["stale_observed"]) == stale, "连续未改善计数")
        expected = "hold"
        if i == cfg.epochs:
            expected = "finish"
        elif stale >= cfg.patience and lr > cfg.min_lr:
            expected = "reduce"
            lr = max(lr * cfg.factor, cfg.min_lr)
            stale = 0
            reductions.append(i)
        require(d["action"] == expected and float(d["lr_after"]) == lr, "动作与下一轮配置")
        require(int(d["stale_after"]) == stale, "控制器状态")
    result = dict(epochs_checked=len(log), reduce_epochs=reductions,
                  next_epoch_lr_checked=len(rsi)-1, optimizer_steps_per_group=steps)
    write_json(results / "audit.json", result)
    print("Audit:", result)
    return result
