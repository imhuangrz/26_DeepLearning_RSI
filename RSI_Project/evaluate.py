import math

import torch
from torch.nn import functional as F

from model import make_model


@torch.no_grad()
def score(net, x, y):
    net.eval()
    logits = net(x)
    loss = F.cross_entropy(logits, y).item()
    if not math.isfinite(loss):
        raise ValueError("检测到非有限损失，请检查配置和输入。")
    correct = int((logits.argmax(dim=1) == y).sum().item())
    return loss, correct / len(y), correct


def load_final(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = make_model(state["hidden"])
    net.load_state_dict(state["weights"])
    return net, state
