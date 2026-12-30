from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # 两组共用此配置，唯一实验变量是是否启用控制器。
    seed: int = 42
    epochs: int = 50
    batch_size: int = 64
    hidden: int = 64
    lr: float = 0.12
    momentum: float = 0.9
    patience: int = 4
    loss_delta: float = 0.005
    acc_delta: float = 0.005
    factor: float = 0.5
    min_lr: float = 0.0075
    test_fraction: float = 0.15
    val_fraction: float = 0.15
    stability_window: int = 10
