# 基于反馈驱动的神经网络训练策略自主优化系统

A Feedback-Driven Self-Optimizing Neural Network Training System

一个适合课堂演示的 PyTorch 实验。两组从同一份初始权重开始，在 Digits 上各训练一个 MLP。每轮完成后，RSI 组用验证反馈决定下一轮 SGD 的学习率。提交的运行中发生了四次调整，测试损失下降，测试准确率下降两个样本。课程实验技术报告与综述报告另行提交，不包含在此代码仓库中。

## 从零运行（Windows PowerShell）

解压项目，进入含 `main.py` 的目录。准备 64 位 Python 3.12，输入以下命令。首次安装依赖需要网络与足够的磁盘空间。Digits 随 scikit-learn 安装，训练时可离线运行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe main.py
```

若电脑只有 `python` 命令，可先用 `python --version` 确认是 3.12，再用 `python -m venv .venv` 执行第一行。已进入所需 Python 环境时，**完整实验只需一条命令**：

```shell
python main.py
```

程序依次训练 Baseline、训练 RSI、核验动作、重载最终模型、测试并绘图。屏幕的 `Output` 指向本次结果的根目录，默认为 `runs/<时间戳>/`。其中包含新的 `results/` 和 `checkpoints/`。项目顶层的同名目录保存本次提交的原始实验。独立复跑请使用新的输出目录。运行中断时请在新目录从头重跑。

若在 Linux 或 macOS 上使用 Python 3.12，可用 `python3.12 -m venv .venv` 建环境，使用 `.venv/bin/python` 执行安装和运行命令。已验证的平台是 Windows 11 CPU。精确依赖见 [requirements-lock.txt](requirements-lock.txt)，四个直接依赖见 [requirements.txt](requirements.txt)。

## 分步演示

也可用同一解释器分步执行。以下的 `python` 指安装了项目依赖的解释器，`demo` 为新的实验目录。

```shell
python main.py --stage baseline --out demo
python main.py --stage rsi --out demo
python main.py --stage audit --out demo
python main.py --stage evaluate --out demo
```

`audit` 只读训练与决策日志来核对迭代，输出 `audit.json`。`evaluate` 再次核验、重载模型、评估留出的测试集，并画图。种子、训练轮数及阈值集中在 `config.py`。若修改这些设置，请从 Baseline 开始运行一组新实验。

## 阅读代码

| 文件 | 负责什么 |
|---|---|
| main.py、config.py | 命令入口、参数、阶段顺序、最终对照表 |
| dataset.py、model.py | 分层划分、像素缩放、两层全连接网络 |
| trainer.py | 逐批计算梯度，收集每轮指标，把控制器动作写回优化器 |
| evaluate.py | 推理模式下计算样本平均交叉熵与准确率、重载检查点 |
| rsi_controller.py | 维护两个参考值和连续未改善计数，输出动作与理由 |
| audit.py、io_utils.py | 独立重算触发条件，检查证据链，读写 CSV/JSON |
| plot_results.py | 从 CSV 读取真实序列并输出四张 PNG |

## 核对提交的结果

- [每轮 Baseline 指标](results/baseline_results.csv) 和 [每轮 RSI 指标](results/rsi_results.csv) 各有 50 行数据。`lr` 是该轮真正使用的学习率。准确率范围为 0～1，`optimizer_steps` 为累计梯度更新次数。
- [控制器决策日志](results/controller_log.csv) 逐行记录当前观测、进入本轮时的参考值、是否出现显著改善、计数、调整前后学习率与理由。首轮没有历史参考值和训练损失差，故相应字段为空。`stale_observed` 为本轮观测后的计数，`stale_after` 为决策后的计数。
- 先看决策表第 14～17 轮，等待计数依次为 1、2、3、4。第 17 轮末的 `lr_after` 为 0.06。再看 RSI 指标第 18 轮的 `lr`，即可核对动作生效。相同轮次的 Baseline 仍用 0.12。
- [核验清单](results/audit.json) 给出独立重算的调参轮次与预算。[最终对照表](results/comparison.csv) 比较固定末轮检查点。[评估记录](results/final_evaluation.json) 另附初始参数、样本顺序的 SHA-256 摘要，脚本已检查两个组的摘要分别相等。
- [运行配置与版本](results/run_config.json) 和 [样本索引](results/split_indices.json) 固定了实验条件。模型在 `checkpoints/`，曲线在 `results/figures/`。准确率图同时显示训练和验证准确率；训练集指标是更新过程中逐批累积的值。
- 本次基准值为 Baseline 和 RSI 分别答对 263、261 个测试样本，学习率分别调整 0、4 次。可以对照复跑目录内的文件核验。不同平台、库版本或数值实现可能带来细微差异，若观测值靠近阈值，动作也可能改变。
