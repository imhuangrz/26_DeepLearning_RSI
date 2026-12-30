import argparse
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from audit import audit, require
from config import Config
from dataset import split_indices, tensors
from evaluate import load_final, score
from io_utils import read_csv, read_json, write_csv, write_json
from trainer import train


def prepare(root, cfg, group):
    results = root / "results"
    (results / "figures").mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(exist_ok=True)
    data, ids = split_indices(cfg)
    flat = np.concatenate(list(ids.values()))
    require(np.array_equal(np.sort(flat), np.arange(len(data.target))), "数据划分互斥且完整")
    config_file = results / "run_config.json"
    split_file = results / "split_indices.json"
    indices = {name: arr.tolist() for name, arr in ids.items()}
    info = dict(config=asdict(cfg), python=platform.python_version(), os=platform.platform(),
                device="cpu", torch_cuda_available=torch.cuda.is_available(), threads=1,
                versions={pkg: version(pkg) for pkg in
                          ("torch", "numpy", "scikit-learn", "matplotlib", "scipy")},
                split_sizes={name: len(arr) for name, arr in ids.items()})
    if group == "baseline":
        if config_file.exists() or split_file.exists() or any(root.glob("checkpoints/*.pt")):
            raise FileExistsError("此目录已有实验，请选择新的 --out 目录。")
        write_json(config_file, info)
        write_json(split_file, indices)
    else:
        require(read_json(config_file) == info and read_json(split_file) == indices,
                "环境、参数及数据划分与 Baseline 一致")
    return data, ids


def compare(root, cfg, data, ids):
    from plot_results import plot_all
    results = root / "results"
    review = audit(root, cfg, len(ids["train"]))
    x, y = tensors(data, ids["test"])
    vx, vy = tensors(data, ids["val"])
    rows, identity = [], []
    for group in ("baseline", "rsi"):
        net, state = load_final(root / "checkpoints" / f"{group}.pt")
        require(state["group"] == group and state["epoch"] == cfg.epochs, "最终检查点")
        identity.append((state["initial_sha256"], state["order_sha256"]))
        history = read_csv(results / f"{group}_results.csv")
        vl, va, _ = score(net, vx, vy)
        require((vl, va) == (float(history[-1]["val_loss"]), float(history[-1]["val_acc"])),
                "重载模型的验证指标")
        tl, ta, correct = score(net, x, y)
        tail = [float(r["val_loss"]) for r in history[-cfg.stability_window:]]
        rows.append(dict(group=group, epoch=cfg.epochs, test_correct=correct,
                         test_count=len(y), test_acc=ta, test_loss=tl,
                         final_val_acc=va, final_val_loss=vl, final_lr=history[-1]["lr"],
                         tail_val_loss_std=float(np.std(tail)),
                         reductions=len(review["reduce_epochs"]) if group == "rsi" else 0,
                         optimizer_steps=history[-1]["optimizer_steps"]))
    require(identity[0] == identity[1], "初始参数和历轮样本顺序一致")
    write_csv(results / "comparison.csv", rows)
    write_json(results / "final_evaluation.json",
               dict(checkpoint="final_epoch", initial_sha256=identity[0][0],
                    order_sha256=identity[0][1], models=rows))
    plot_all(results)
    print("Final test:", [(r["group"], r["test_correct"], r["test_count"]) for r in rows])


def main():
    parser = argparse.ArgumentParser(description="运行 Digits 最小 RSI 对照实验")
    parser.add_argument("--stage", choices=["all", "baseline", "rsi", "audit", "evaluate"],
                        default="all")
    parser.add_argument("--out", type=Path, help="输出目录；分步运行时共用同一路径")
    args = parser.parse_args()
    if args.stage != "all" and args.out is None:
        parser.error("分步运行需要显式指定 --out")
    root = args.out or Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    print("Output:", root.resolve(), flush=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Config()
    stages = ["baseline", "rsi", "evaluate"] if args.stage == "all" else [args.stage]
    for stage in stages:
        data, ids = prepare(root, cfg, stage)
        if stage in ("baseline", "rsi"):
            if stage == "rsi":
                require((root / "checkpoints/baseline.pt").exists(), "Baseline 已完成")
                if (root / "checkpoints/rsi.pt").exists():
                    raise FileExistsError("RSI 已完成，请用新的输出目录复跑。")
            train(stage, cfg, data, ids, root)
        elif stage == "audit":
            audit(root, cfg, len(ids["train"]))
        else:
            compare(root, cfg, data, ids)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"实验未完成：{exc}")
