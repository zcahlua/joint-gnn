# 服务器手册

## 解压与预检

把 `JointGNN_E1-E4_v1.zip` 和同名 `.sha256` 文件放到服务器同一目录。建议解压到一个新目录，保留以前的运行记录。

```bash
sha256sum -c JointGNN_E1-E4_v1.zip.sha256
unzip JointGNN_E1-E4_v1.zip
cd JointGNN
bash run_server.sh verify
bash run_server.sh plan
bash run_server.sh selftest
```

入口是 `run.py`，`bash run_server.sh` 自动将工作目录切换到包根目录，并禁用字节码落盘和标准输出缓冲。下列相对路径均基于包根目录。跨目录使用建议传入绝对路径。可设置 `PYTHON_BIN=/absolute/path/to/python`。不带参数执行脚本只显示帮助。

在服务器的独立环境中准备以下组件。代码不会执行 pip、conda、远程登录或任务提交。

| 阶段 | 依赖 |
|---|---|
| 校验、计划、标准库测试、E1、符号小样、汇总、取回核验 | Linux，Python ≥3.10，建议 3.11 |
| E2/E3 | 单张可见 NVIDIA CUDA GPU，CUDA 版 PyTorch ≥2.6 且 <3 |
| E4 完整输入 | NumPy ≥1.24 且 <3，NetworkX ≥3.1 且 <4 |
| `prepare-zinc` | PyTorch，torch-geometric ≥2.5 且 <3，可信 PyG 原始文件或处理后子集 |
| `server-check`、`smoke` | 上述神经和 E4 运行依赖。无须 PyG、外部数据或联网 |

这些版本是支持目标。先确认服务器上已有环境，若需新环境，按所在服务器驱动选择 [PyTorch 官方 CUDA 构建](https://pytorch.org/get-started/locally/)。脚本只对本次 Python 进程把常用 CPU 数学库线程数设为 1。默认使用 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，已有 `:16:8` 也可使用。启用 [PyTorch 确定性算法](https://docs.pytorch.org/docs/2.6/generated/torch.use_deterministic_algorithms.html)，关闭 TF32，执行 float32。若设备或软件不支持某个确定性算子，程序会停止并留下错误。跨版本、驱动和硬件的逐位一致性仍须单独验证。

先查看调度器分配和现有作业。若调度器已设置单卡可见性，不要重新编号物理卡。仅在手动分配且已核实分配编号时，设置 `export CUDA_VISIBLE_DEVICES=0` 等相应值。逻辑设备始终为 `cuda:0`。同一输出根目录只允许一个写入进程，`status` 可并行读取。程序无法判断其他用户或其他窗口的 GPU 用量。

```bash
bash run_server.sh server-check --memory-probe
bash run_server.sh smoke
bash run_server.sh report --smoke --strict
```

- `server-check` 运行标准库测试、CPU 真实依赖在临时小图上的单进程与多进程一致性检查、PyG 张量接口、GPU 交换配对测试、混合批次实际调用检查、首轮预览时序、梯度、置换和中断恢复测试。检查会在临时目录训练极小网络。`smoke` 已包含不带显存探测的 `server-check`。
- `--memory-probe` 用正式宽度的全联合分支对 D=10 的 16 图做一次前向和反向，再对 D=24 的 16 图进行无梯度前向。只检查形状和已分配显存，不保存拟合结果，也不覆盖优化器全部状态和所有路由路径。
- `smoke` 对统一分布 k=2、seed=0 执行单 epoch 小网络检查，包括 29 次小拟合。验证深度 6，测试深度 7，延迟 0、1，另测深度 8、悬挂边和一种树。计时为 1 次预热、2 次正式。E4 使用内置虚构图和 8 次描述性重采样。完成标志只适用于 `scope=smoke`。
- `symbolic-smoke` 使用标准库运行微型 E1 和 E4，无 GPU 路径。只运行它后，完整 smoke 的 `report --smoke --strict` 会因缺少神经阶段而返回非零。

<a id="zinc"></a>
## ZINC 数据准备

只使用可信来源。PyG 缓存和原始 pickle 涉及反序列化。请使用未经自定义特征、过滤或重排的数据集，保存数据来源与版本。子集沿用 [PyG 的 ZINC 实现](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/datasets/zinc.html)和[处理后缓存加载接口](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/data/in_memory_dataset.html)。三个划分依次为 10,000、1,000、1,000 图。导出时只读取节点数、有向边表和键类型，检查逆向记录。

以下三种方式择一。

**A　已有 PyG 缓存。** 根目录内应有 `subset/processed/train.pt`、`val.pt`、`test.pt`。也可提供完整的 `raw/{train,val,test}.{pickle,index}`，此时 PyG 会在同一缓存根目录生成子集文件。离线模式禁用下载。若不希望修改原始缓存，先在服务器将原始六个文件复制到独立的可写目录。

```bash
bash run_server.sh prepare-zinc --pyg-root /absolute/path/to/ZINC
```

**B　服务器允许联网且你决定下载。** 仅此命令允许 PyG 访问官方加载器配置的外部下载源。新建或空的专用缓存目录可防止 PyG 下载过程替换已有原始文件。下载服务和网络可用性未经本机验证。失败后保留部分文件，改用完整可信缓存或另一个新目录。

```bash
bash run_server.sh prepare-zinc --download --pyg-root data/zinc_download_v1
```

A 或 B 生成 `data/zinc.jsonl` 与 `data/zinc.jsonl.source.json`，可用 `--data` 更改输出位置。复用前核对导出内容摘要和划分数量。已有冲突文件不会被替换。

**C　已有规范 JSONL。** 记录格式见 [E4.md](E4.md)。可用 `--data /absolute/path/to/zinc.jsonl` 直接给 `e4` 或 `all`。未附转换记录的输入会被标为外部数据，程序保留结果并在报告中置 `review`，便于单独确认出处。无效行和空目标按预先规定的口径列出。

## 调度和预算

先用 `bash run_server.sh plan --json` 查看计划。下面给出每个种子的规模。验证选词使用验证长度 d₀=10 的所有 k 子集。候选都重新训练时成本最高。

| 分布 | k | 训练图数或每 epoch 抽数 | 验证图 | 主测试图 | 拟合次数 | 其中逐候选重训 |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 1 | 42 | 10 | 11 | 29 | 10 |
| uniform | 2 | 119 | 45 | 55 | 64 | 45 |
| gap | 2 | 56 | 8 | 10 | 64 | 45 |

每组的固定成本为一个给定层序执行器、六个冻结路由器、六个联合优化的路由器与执行器、六个独立重训的非搜索基线，再加上候选重训。五个种子合计 785 次拟合。若全部达到 300 个 epoch，最多有 1,282,500 个训练 minibatch，另有验证、枚举、计时和 I/O。这里给出的是工作量上界。没有实测 GPU 小时或显存保证。

**推荐分阶段执行。** 前两个命令可择一。`supplied` 只完成一个执行器，`screen` 额外训练冻结执行器的六个路由器并在验证集比较全部方法。二者都沿用正式的早停和优化设置，后续阶段复用其已提交检查点。若只想检查服务器代码，优先执行 `smoke`。

```bash
bash run_server.sh neural --track uniform --k 1 --seed 0 --phase supplied
bash run_server.sh neural --track uniform --k 1 --seed 0 --phase screen
bash run_server.sh neural --track uniform --k 1 --seed 0 --phase train
```

仅在锁定方案后启动 `eval`、`timing`。`train` 不构造测试图。`eval` 和 `timing` 对应组均要求已有完整 `training.json`。没有额外筛选条件时 `neural` 包含 15 组。`--track gap` 只支持 k=2。

```bash
bash run_server.sh neural --track uniform --k 1 --seed 0 --phase eval
bash run_server.sh neural --track uniform --k 1 --seed 0 --phase timing
bash run_server.sh report
```

如果希望所有训练结束后才打开任何测试面板，按以下顺序分开执行。E4 也包含验证选词和测试评分。

```bash
bash run_server.sh e1
bash run_server.sh neural --phase train
bash run_server.sh neural --phase eval
bash run_server.sh neural --phase timing
bash run_server.sh e4 --workers 4
bash run_server.sh report --strict
bash run_server.sh collect
```

**单命令完整运行。** 需要准备好 ZINC。默认先跑 E1 和 E4，然后每个神经组依次训练、验证选词、测试、计时并汇总。`--all-timings` 可选，额外为每个迁移面板单独计时。若不需要 ZINC，执行 `synthetic` 即可跑 E1–E3，完整论文状态仍会显示缺少 E4。

```bash
bash run_server.sh all --workers 4
```

## 输出和续跑

- 默认所有记录在 `results/paper/`。所有命令可在相应子命令后设置 `--out /absolute/path/results`，由程序在下面自动创建 `paper`、`smoke` 或 `custom-…`。`prepare-zinc` 使用 `--data` 控制数据路径。自定义参数应先复制 `configs/paper.json` 到新文件并修改，使用 `--config /path/to/file.json`。采用不同配置或修改源代码时，使用新输出根目录。
- `bash run_server.sh status` 不加写锁，适合查看进展。`report` 和 `collect` 会写盘，只在当前写入任务退出后执行。E1 的进度在 `e1_attempts/attempt-*/progress.jsonl`，成功后整体转移至 `e1/`。E4 每 64 个合格图提交一个带摘要的评分分片。中断后按原命令继续。保留同一输入及其转换记录。
- 训练中每个 epoch 保存 `last.pt`，包含当前权重、优化器、最优权重、早停状态、策略梯度基线和累计指标。每个 epoch 使用由组号和轮次确定的独立随机流。中断时从最后完整 epoch 的下一轮继续，重算未提交部分。拟合完成后保留 `best.pt`、`epochs.csv` 和完成凭据，删除本次拟合自身的临时 `last.pt`。只加载本次运行生成的可信本地检查点。
- 服务器训练中断不要求重新选择参数。重启原命令时会校验协议和设备记录。程序不在 CUDA 报错后切换到 CPU。若显存不足，先核对实际占用和 `--memory-probe`，改变 batch 或模型宽度时另建自定义运行，单列结果。若需要跨软件版本续跑，先分开保留两套记录，再核对可比性。
- `collect` 默认不装入 .pt。如需备份训练状态，可执行 `bash run_server.sh collect --checkpoints`。归档不包含原始 ZINC 与 E4 的计算缓存，主要用途是取回证据和汇总。继续计算应保留原服务器工作目录。下载后查看说明见 [RESULTS.md](RESULTS.md)。
