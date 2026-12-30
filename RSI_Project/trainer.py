import hashlib
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from dataset import tensors
from evaluate import score
from io_utils import write_csv
from model import make_model
from rsi_controller import Controller


def train(group, config, data, ids, root):
    # 每组从相同种子重新开始；洗牌使用独立生成器。
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    net = make_model(config.hidden)
    initial = hashlib.sha256()
    for parameter in net.parameters():
        initial.update(parameter.detach().numpy().tobytes())
    order_hash = hashlib.sha256()
    optim = torch.optim.SGD(net.parameters(), lr=config.lr, momentum=config.momentum)
    x, y = tensors(data, ids["train"])
    vx, vy = tensors(data, ids["val"])
    controller = Controller(config) if group == "rsi" else None
    history, decisions = [], []
    previous_loss = None
    updates = 0
    for epoch in range(1, config.epochs + 1):
        net.train()
        lr = optim.param_groups[0]["lr"]
        order = torch.randperm(len(y), generator=generator)
        order_hash.update(order.numpy().tobytes())
        # 一轮内的训练指标按实际批量大小加权，含最后一个短批次。
        loss_sum = correct_sum = 0
        for batch in order.split(config.batch_size):
            optim.zero_grad()
            logits = net(x[batch])
            loss = F.cross_entropy(logits, y[batch])
            loss.backward()
            optim.step()
            loss_sum += loss.item() * len(batch)
            correct_sum += int((logits.detach().argmax(dim=1) == y[batch]).sum())
            updates += 1
        train_loss = loss_sum / len(y)
        if not math.isfinite(train_loss):
            raise ValueError(f"第 {epoch} 轮训练损失异常")
        val_loss, val_acc, _ = score(net, vx, vy)
        history.append(dict(epoch=epoch, lr=lr, train_loss=train_loss,
                            train_acc=correct_sum / len(y), val_loss=val_loss,
                            val_acc=val_acc, optimizer_steps=updates))
        if controller:
            change = None if previous_loss is None else train_loss - previous_loss
            decision = controller.decide(epoch, val_loss, val_acc, change, lr,
                                         final=epoch == config.epochs)
            optim.param_groups[0]["lr"] = decision["lr_after"]
            decisions.append(decision)
        previous_loss = train_loss
    results = root / "results"
    write_csv(results / f"{group}_results.csv", history)
    if controller:
        write_csv(results / "controller_log.csv", decisions)
    torch.save(dict(weights=net.state_dict(), epoch=config.epochs, group=group,
                    hidden=config.hidden, initial_sha256=initial.hexdigest(),
                    order_sha256=order_hash.hexdigest()),
               root / "checkpoints" / f"{group}.pt")
    print(f"{group}: epochs={epoch}, updates={updates}, "
          f"val_loss={val_loss:.6f}, val_acc={val_acc:.6f}")
