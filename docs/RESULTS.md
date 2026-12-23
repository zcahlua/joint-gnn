# 结果字段、验收和取回

## 怎样判断本次运行是否齐全

在写入任务退出后，在包根目录执行 `bash run_server.sh report --strict`。报告从当前协议下已经提交的记录重建。运行期间可在另一个终端执行 `bash run_server.sh status` 查看进度。`status` 只读完成标志，不重新评分。

| 文件或字段 | 解释 |
|---|---|
| `protocol.json` | 运行配置、程序摘要、运行范围和编号 |
| `device.json` | 神经计算的 Python、PyTorch、CUDA、设备、显存、精度和确定性配置 |
| `events.jsonl` | 阶段开始、正常退出、异常与中断 |
| `report/status.json` | 当前 `scope`、`status`、缺失项、警告、实际与预期拟合数、可用表格片段 |
| `report/progress.csv` | 每个分布、预算和种子的拟合、测试面板与主计时完成度 |
| `report/selection_cost.csv` | 各组训练规模、活跃耗时、冻结选词与独立候选搜索开销 |

`scope=paper` 使用默认完整配置。`smoke` 和 `custom` 单列。`status=complete` 表示当前范围内要求的产物和自动检查均已完成。`incomplete` 表示阶段缺失，`review` 表示有数值、置换、数据来源或有效性问题。严格汇总在后两种情形返回非零状态。摘要损坏、预算记录矛盾或候选搜索不全会使重建直接报错。重建中会先写入 `checking`，捕获异常时写入 `audit_failed`。应根据本次退出状态判断，不能用旧的表格替代本次检查。

全量包含 15 组，每组 2 种训练方式 × 14 个方法 × 10 个面板，即 4,200 行逐种子面板汇总。主测试表按三个分布与预算组合、两种训练方式和 14 个方法给出 84 行五种子统计。实际拟合数和这些行数不同。固定策略共享冻结执行器，每个独立候选又需要自己的拟合。

## 论文表格

| 文件，均相对 `report/` | 用途 |
|---|---|
| `table1.csv` | E1 恢复、层序见证、因果解码的有限检查。不同项目比较单位见 [E1.md](E1.md) |
| `table2_by_seed.csv` / `table2.csv` | 主测试逐种子及跨种子统计。默认区分 k、分布、冻结和独立重训 |
| `all_seed_metrics.csv` / `all_panels.csv` | 含延迟、长图、间距和五种拓扑变化的完整对照 |
| `paired_by_graph.csv`、`paired_by_seed.csv`、`paired_summary.csv` | 同一图、种子、分布、预算、延迟和训练方式下，在线策略减去验证选词或相同训练目标的首轮预览策略 |
| `timing.csv` | 单图同步计时、峰值显存和计算量。额外迁移计时只在 `--all-timings` 后有值 |
| `hindsight_only.csv` | 冻结执行器的同一图逐图选词最优均值、测试集共享最优以及并列数 |
| `theory_only.csv` | 适用原图统一需求分布时的精确符号参照，包括按实际规划器输入计算的直方图上限 |
| `table3.csv` | E4 的 D=6、b=1 验证与测试结果。`validation_word_test` 单列验证选词的测试分数 |

通过完整范围、深度检查且无警告的正式运行会在 `report/tex/` 写出八个 booktabs 表格片段。包含 `table1.tex`、`table3.tex` 和 `table2_{uniform_k1,uniform_k2,gap_k2}_{frozen,refit}.tex` 六种组合。片段仅包含表体及列标题，方便放入论文原有 table 环境。可将目录复制到稿件附近后按需使用 `\input{tex/table2_uniform_k1_frozen.tex}`。不会自动修改原稿。表 2 的前三个指标换算为百分数，显示五种子的均值与样本标准差。延迟列先对每个种子的同步测量取中位数，再跨种子汇总。E4 展示六位小数，精确值见 CSV 的 `_exact` 列。

## 统计与调试

- CSV 中 accuracy、all_correct、coverage 和所有差值均用比例。所有 seed 的均值按同一层次组合。`_sd` 使用 n−1 分母，`_n` 是实际有定义的种子数。只剩一个种子时标准差为空。没有覆盖图时 `accuracy_given_coverage` 为空。
- `calls` 为实际 F 调用数。`rejected_rate` 为预算到顶后被拦截的请求数除以全部物理轮数。`violation_rate` 为实际违规率。全联合端点不受匹配预算约束，违规率为空，`over_reference_cap` 记录多用的实际次数。`teacher_action_accuracy` 只统计无延迟的第 2 至 D 轮、正确历史下的原始请求。`teacher_masked_accuracy` 计算拦截后的动作。自主运行的需求动作一致率为 `route_target_agreement`。
- `units/<组名>/fits/<拟合名>/` 含最佳权重、训练历史及完成凭据。`selection.csv` 保留每个验证候选与开销，`selection.json` 保留选中的有效坐标和对应拟合。`screen/` 是提前查看验证集的可选支线。`selection_s` 在逐 epoch 训练记录中度量训练和验证计算，在候选搜索表中表示候选活跃耗时。发生中断时，已丢弃批次和排队时间不计入活跃耗时。
- `units/<组名>/evaluation/<面板>/predictions.jsonl` 保存逐图实际词、请求词、拦截位串、四边真值与 logit、批次、决策毫秒、实际见证者数和诊断。`graphs.csv` 把精确随机枚举先在每图内平均。`hindsight.jsonl` 单列每个合法测试词的演算。`permutations.csv` 是主面板的重排一致性记录。`modified_graphs.csv` 是拓扑变体逐词的符号复验。`alerts.json` 收集需要检查的样本。
- `units/<组名>/timing/<面板>/passes.csv` 保存每一次计时，`summary.csv` 汇总中位数和 p95。批内决策毫秒按同批所有图均摊，仅用于诊断。`e4/cpu_timing.csv` 测 E4 单图的全部层序与闭包计算，单独列解析时间。E1 与 E4 主进程峰值 RSS 是进程级高水位，不含工作进程总内存，不能当作单图峰值。E4 各 CPU 分片和详细统计见 [E4.md](E4.md)。
- `jointgnn/audit.py` 会在汇总时核验检查点及候选关联、验证平局、可见信息一致性、图级查询标签、执行轨迹与上限、实际计数和两种事后最优。程序不加载训练权重重新做预测。模型输出来自实际服务器运行。运行时数值异常不能靠重新汇总消除。

## 回传

```bash
bash run_server.sh collect
bash run_server.sh verify-results /absolute/path/to/JointGNN-paper-complete-....zip
```

第二行替换成第一行生成的实际绝对路径。`verify-results` 对整个 ZIP 内的文件逐项核对 SHA-256，不解压或加载 PyTorch。旁边存在同名 `.sha256` 时也核对整个归档。`sidecar=false` 时只核对内部清单。校验成功只说明归档完整，正式范围还要确认 `scope=paper`、`status=complete`、`fits=expected_fits=785`。需要备份当前权重时用 `collect --checkpoints`。普通分析只需不带权重的结果 ZIP 和校验文件。
