from torch import nn


def make_model(hidden):
    # 输入 8×8 图像展平后的 64 个像素，输出十类的原始分数。
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))
