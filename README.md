# JointGNN · E1–E4 服务器实验包

对应英文稿 *When and Where Do GNNs Need Joint Aggregation?* 及第 11 版恢复加强稿。解压后可以独立运行。正式训练与数据处理在服务器进行。包内没有模型权重、ZINC 数据、测试集成绩或其他项目的依赖。

**建议先跑 `smoke`，再用一个种子的 `screen` 看验证集。** 完整配置有 15 组、785 次拟合，其中 500 次用于固定候选逐一重训。每次最多 300 个 epoch，具体耗时取决于硬件和早停。`screen` 的 7 个完整检查点会被后续任务复用。

## 1　先确认环境

Linux，Python 3.10 及以上，建议 3.11。神经实验使用单张 CUDA GPU、PyTorch 2.6 及以上。E4 正式版使用 NumPy 与 NetworkX。从 PyG 缓存转换 ZINC 还需 torch-geometric。依赖范围见 [requirements.txt](requirements.txt) 和 [requirements-zinc.txt](requirements-zinc.txt)。脚本不会安装或修改环境。使用已配置好的 Python 环境和调度器分配的 GPU。

```bash
cd JointGNN
bash run_server.sh verify
bash run_server.sh selftest
bash run_server.sh plan
```

如果现场的 Python 命令是 `python`，先在该 shell 中设置 `export PYTHON_BIN=python`。神经实验只接受一张可见 CUDA 卡。调度器已分配单卡时保留其设置。手动选卡时按实际分配设置 `CUDA_VISIBLE_DEVICES`。有跨任务单卡限制时，先确认其他窗口和任务的实际占用。

## 2　短跑与验证集检查

```bash
bash run_server.sh smoke
bash run_server.sh neural --track uniform --k 1 --seed 0 --phase screen
```

- `smoke` 用小图执行所有阶段、单卡梯度检查、临时中断恢复、CPU 并行接口和短训练。它使用 `results/smoke/`，不访问 ZINC。
- `screen` 用正式宽度先训练一个给定正确层序的执行器，再冻结它训练六种路由器。读取训练与验证数据。查看 `results/paper/units/uniform-k1-s0/screen/frozen_validation.csv`。只想先估算一次拟合成本时，将 `screen` 改成 `supplied`。
- 只有 CPU 时可先执行 `bash run_server.sh symbolic-smoke`。这仅覆盖 E1 与 E4 的微型合成检查。E2、E3 不自动回退到 CPU。
- 可选 `bash run_server.sh server-check --memory-probe` 对正式宽度做训练和外推形状检查，具体条件见[服务器手册](docs/SERVER.md)。

## 3　正式运行

已有可信的 PyG ZINC 缓存时，第一行的路径指向同时包含 `subset/processed` 或 `raw` 的根目录。已有规范化 JSONL 时可跳过转换并在 `all` 指定 `--data`。需要新下载时见[数据准备](docs/SERVER.md#zinc)。

```bash
bash run_server.sh prepare-zinc --pyg-root /path/to/your/ZINC
bash run_server.sh all --workers 4
bash run_server.sh report --strict
bash run_server.sh collect
```

`--workers 4` 只影响 E4 的 CPU 评分进程数，按分配的 CPU 核数调整。`all` 自动依次执行 E1、E4、E2/E3 以及汇总。准备 ZINC 前，可以在不同时间分别执行 `bash run_server.sh e1` 和 `bash run_server.sh neural`。后者默认会训练全部组并在各组完成验证选词后计算测试和计时面板。仅做训练时加 `--phase train`。

## 4　检查和取回

- `bash run_server.sh status` 可在运行中查看阶段进度。
- 同一输出根目录只启动一个写进程。中断后使用原命令、同一代码、配置、输入和输出路径重启。E1 重新开始并保留中断目录，E4 恢复已提交图分片，E2/E3 训练从已提交 epoch 恢复，评估按完整面板恢复。
- 结果集中在 `results/paper/report/`。首先读 `status.json`，再读 `table1.csv`、`table2.csv`、`table3.csv` 及 `paired_by_seed.csv`。所有准确率均为 0–1 的比例。`hindsight_only.csv` 保存测试集事后上限。
- `collect` 在 `results/` 生成带完成状态的 ZIP 和 SHA-256 校验文件。默认排除权重、原始数据及 E4 缓存，不会远程传输。用 `bash run_server.sh verify-results /path/to/JointGNN-paper-....zip` 检查取回的归档。`incomplete` 和 `review` 都需要继续检查。

## 实验索引

| 实验 | 目标 | 入口与说明 |
|---|---|---|
| E1 | 有限恢复、混合层序与因果解码 | [E1 口径](docs/E1.md) · [e1.py](jointgnn/e1.py) |
| E2 | 学习联合观测，比较给定、冻结和重训的执行器 | [E2/E3 口径](docs/E23.md) · [neural.py](jointgnn/neural.py) |
| E3 | 初始直方图、首轮预览与在线控制，动作监督和任务损失，深度与拓扑转移 | [训练](jointgnn/train.py) · [评估](jointgnn/evaluate.py) · [计时](jointgnn/timing.py) |
| E4 | ZINC 无标签拓扑上的层序冲突、无限制 β 与分组重采样 | [E4 口径](docs/E4.md) · [e4.py](jointgnn/e4.py) |

更多细节见[服务器手册](docs/SERVER.md)、[结果字段与验收](docs/RESULTS.md)、[方法约定与实现索引](docs/E23.md)及[交付前验证范围](docs/VALIDATION.md)。
