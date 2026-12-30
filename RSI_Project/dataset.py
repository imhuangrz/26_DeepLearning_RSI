import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def split_indices(config):
    data = load_digits()
    indices = np.arange(len(data.target))
    rest, test = train_test_split(
        indices, test_size=config.test_fraction,
        stratify=data.target, random_state=config.seed,
    )
    train, val = train_test_split(
        rest, test_size=config.val_fraction / (1 - config.test_fraction),
        stratify=data.target[rest], random_state=config.seed,
    )
    return data, dict(train=train, val=val, test=test)


def tensors(data, ids):
    # 像素范围由数据格式给出，除以 16 不需要估计全体样本的统计量。
    x = torch.tensor(data.data[ids], dtype=torch.float32) / 16.0
    y = torch.tensor(data.target[ids], dtype=torch.long)
    return x, y
