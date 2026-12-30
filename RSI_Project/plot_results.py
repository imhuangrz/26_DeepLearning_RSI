import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rsi_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from io_utils import read_csv


def plot_all(results):
    histories = {g: read_csv(results / f"{g}_results.csv") for g in ("baseline", "rsi")}
    panels = {
        "training_loss": (["train_loss"], "Training cross-entropy"),
        "validation_loss": (["val_loss"], "Validation cross-entropy"),
        "accuracy": (["train_acc", "val_acc"], "Accuracy"),
        "learning_rate": (["lr"], "Learning rate used during epoch"),
    }
    for filename, (metrics, ylabel) in panels.items():
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        for group, rows in histories.items():
            epochs = [int(r["epoch"]) for r in rows]
            for metric in metrics:
                # 对照组使用虚线，便于识别前段两组完全重合的轨迹。
                ax.plot(epochs, [float(r[metric]) for r in rows],
                        label=f"{group.upper()} {metric}",
                        color="#953d17" if group == "baseline" else "#116278",
                        linestyle="--" if group == "baseline" else "-",
                        marker="o" if metric == "train_acc" else None,
                        markevery=5, markersize=3,
                        zorder=3 if group == "baseline" else 2,
                        drawstyle="steps-post" if metric == "lr" else "default")
        ax.set(xlabel="Epoch", ylabel=ylabel, xlim=(1, epochs[-1]))
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(results / "figures" / f"{filename}.png", dpi=160)
        plt.close(fig)
