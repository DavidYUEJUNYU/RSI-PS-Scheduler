# RSI-PS-Scheduler

用户感知约束下的 GPU 调度智能体递归自我改进

四个同构推理实例的离散事件实验。固定模型权重，将感知门限、请求放置和下一轮诊断重点表示成有限规则，使用本地语言模型提出修改。外部仿真评价、验证集选择和测试集计分相互分离。开发、验证和测试种子在 `src/sim.py` 中固定。

`protocol-v1` 保存正式实验前的仿真器、模型接口、实验设计与测试程序。归档版本 `v1.0.0` 补充本轮的真实提案、执行结果、逐请求对照、图件和复核说明。仓库只含前期项目匿名聚合量，详见 [数据说明](data/README.md)。姓名、学号、个人作答、论文文件和模型权重不随仓库分发。

`v1.1.0` 提供报告彩色图件。图 1、2、4 为人工智能辅助绘制的机制示意图，[归档原图与完整提示](illustrations/prompts.md) 随版本提供。脚本从归档原图导出三幅示意图，用实际标定表和同一批实验日志重算图 3、5、6、7、8。图 7 的点面积随重复次数增加，图 8 的左右两幅使用不同纵轴量程。实验协议、原始分数、候选、冻结版本与数值结果沿用 v1.0.0。

## 快速测试

在根目录下使用独立环境。离线复核已在 Python 3.11、NumPy 1.26.4、Matplotlib 3.9.4 下执行。PowerShell 可以用以下命令准备环境。其他平台请使用相应的虚拟环境激活脚本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --mode smoke
```

快速测试仅对两条策略执行 6 秒到达窗口并排空。单元测试会检查计时、功率积分、分离种子、拒绝和版本继承等。若本地已有依赖，无需联网。完全断网的机器可先在同平台和同版本 Python 的联网环境上执行 `python -m pip download -r requirements.txt -d wheels`，再将 wheels 一起复制，在目标机器上执行 `python -m pip install --no-index --find-links wheels -r requirements.txt`。

## 完整离线复算

```text
python reproduce.py --all
python audit.py --out replay/evidence
python figures.py --input replay --output replay/figures
```

第一步依次从保存的分数、温度和随机数恢复每一个字段，重建提示和历史，重跑开发集事件仿真并核对每轮父版本、指标和决定，重新在验证集冻结版本，重算测试数据和置信区间，对照归档的七份结果文件。完成时输出 `PASS 60 rounds, 120 proposals, frozen validation and test results`。任何输入、历史、版本选择或结果不一致均应先检查运行环境和文件是否被修改。不要使用 Python 的优化模式关闭代码中的断言。

第二步以原始日志及结果文件为输入，独立回放请求分发差异并重新计算文中各项派生对照。它不参与策略搜索。第三步从第一步的新结果和三幅归档示意图生成全套图件，需安装黑体或 Noto Sans CJK SC 等支持中文的字体。仓库保存 PNG 和 PDF 两种格式，五张统计图的 PDF 保留矢量图元，三张示意图的 PDF 嵌入已校对的位图。离线复算无需 GPU、模型权重、外部服务或密钥。它可以核验保存分数之后的全部计算，无法单凭保存的分数证明一个未提供的模型会生成完全相同的分布。

## 本地重新提案

原始实验使用 Qwen/Qwen2.5-1.5B-Instruct，版本 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。权重 model.safetensors 的 SHA256 为 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`。请按[模型发布页](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)的许可使用。首轮下载需要网络，推理只读取本地目录。原始硬件为 RTX 4060 Laptop GPU，使用 Python 3.9.21、PyTorch 2.5.1 的 CUDA 12.4 构建、FP16 和 Transformers 4.52.4，详见 [执行配置](logs/model.json)。

在另一独立环境中，可按显卡平台预装兼容的 PyTorch。安装固定依赖并下载指定版本后再运行下列入口。无可用 CUDA 时自动切换到 CPU 和单精度，耗时会增加。浮点实现和显卡差异可能影响结果，新的运行请使用单独目录。

```text
python -m pip install -r requirements-model.txt
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir models/qwen --include "*.json" "*.txt" "*.safetensors"
python run.py --mode rsi --model-dir models/qwen --out fresh_run
python reproduce.py --all --source fresh_run --out replay_new
python audit.py --source fresh_run --out fresh_run/evidence
python figures.py --input fresh_run --output fresh_run/figures
```

完整入口同时执行随机、独立、递归、固定案例四组搜索及所有基线检验。只想检查一条均匀随机轨迹可执行 `python run.py --mode random --out random_only`。此入口不产生完整研究结果。程序拒绝将新提案写入已有非空日志目录。

## 验证一次递归

1. 打开 [首轮失败](logs/rsi_0_1.json)，查看第二个候选的合并上限、各场景风险增量及拒绝理由。
2. 打开 [第二轮接受](logs/rsi_0_2.json)，检查 `context.last_rounds` 中的失败记录、`entries` 中的策略差异与 `after`。胜者把合并上限改成 2，输入上限设为 512。
3. 在 [第三轮继承](logs/rsi_0_3.json) 比较 `parent`、`context.parent` 和上轮的 `after`。检查 [分发对照](evidence/routing_pairs.csv)，第一次更新在开发低负载种子 0 的 121 个请求中改变了 82 个去向。卡号、请求编号和重复编号从 0 起算，轮次和候选序号从 1 起算。
4. 在 [冻结清单](logs/freeze.json) 中检查无反馈组首次重复的最后一次开发更新为何被验证集拒绝。再核对 [测试轨迹](results/test.csv) 的版本号。全程禁止让测试结果进入后续提案。

## 机制与口径

- 预填充产生首词元。每次解码前至多插入一次预填充，设备最大并发数为 16。计时从零至 60 秒或全部排空的较晚时间。功率按并发数和平均输入长度插值，四卡空闲功率均计入总能量。每份结果必须包含全部请求和每请求 127 个间隔。
- 模型每轮用一批两条前缀依次选择 cap、length、risk、rank、focus。各字段只在合法选项字母上做温度 1.2 的归一化采样，选中值进入下一个字段的上下文。语言模型三组共 45 轮、225 次批量前向、90 个候选。随机组为零分数的均匀分布，另有 30 个候选。该实现不执行模型返回的代码。
- rr、base、fixed 分别是轮询、最小负载与固定感知。random 是同空间均匀采样。blind 始终接收初始状态和初始诊断。rsi 使用当前状态、诊断与最近两轮结果。fixed_focus 强制诊断为能耗。uniform 复用递归组已冻结规则，只统一分发时的门限并按原四档计分。
- 各搜索组每次 5 轮，每轮两个候选，重复 3 次。均使用同一组随机数。开发种子 0 至 2、验证种子 10 至 12、测试种子 100 至 109。每个场景在种子间取均值后逐档检查，风险增量最多 0.5 个百分点，首词元延迟第 95 百分位增量最多 50 毫秒，完成率必须为一。接受能耗下降超过数值容差 0.000001 的可行候选，拒绝记录进入历史。验证只在每条搜索结束后对初始和历次接受版本进行。所有测试在全组冻结后执行。
- 主统计量为四类常规场景等权平均，shift 只改变 mid 的请求档位构成，在测试阶段单列。配对区间保留种子内的场景和重复结构，先求每个测试种子的平均值，再使用种子 917 重抽样 10000 次，计算每次均值之比的百分位区间。区间只反映负载种子变化。对比整体电量时另将所有焦耳数求和后除以总输出词元，避免混淆权重。
- 日志 dev 和 results 中 dv 用百分点，dt 用毫秒，e 用焦耳每千输出词元。sensitivity.csv 的 pass_25、pass_50 和 pass_100 分别采用 0.25 与 25、0.5 与 50、1 与 100 的成对容差。pass_r25 只收紧风险，pass_t25 只收紧延迟。主表中首档风险用百分数。

## 数据定位

| 文件 | 复核内容 |
|---|---|
| [代码](src) 与 [测试](tests) | 到达过程、功率积分、规则解码、选择与统计 |
| [候选流水](results/trials.csv) 与 [逐轮版本](evidence/versions.csv) | 120 个候选的字段、决定和 60 轮保留版本 |
| [试验记录](logs) | 每轮模型输入、约束选项原始分数、计分、差异、父子状态、验证选择 |
| [测试汇总](results/summary.json) 与 [逐场景边界](evidence/bounds.csv) | 场景均值、各次重复、配对区间与细分风险 |
| [敏感性](results/sensitivity.csv) 与 [单窗检查](evidence/trace_deltas.csv) | 换算系数、容差和 120 个单独窗口的事后核对 |
| [表格数据](evidence/tables_5_6.csv) 与 [扩展指标](evidence/evidence.json) | 表 5 和表 6、低负载贡献、两种加权口径 |
| [配对候选](evidence/paired_proposals.csv) | 同种子下递归与独立组的即时动作差异 |
| [制图程序](figures.py) 与 [图件](figures) | 原理、标定、架构和实际结果 |

## 结果边界

四场景等权的模拟节能率为 5.48%，按总输出合并为 2.35%。递归组与独立组的三个最终版本逐一相同。随机组中两份达标规则的能耗更低。三个递归版本通过场景均值门槛，但第二份版本在突发种子 100 和 102 上首词元尾延迟分别增加 66.03 和 51.68 毫秒。最慢档阈值高于仿真器的单次间隔上界。结果不支持实际满意度、实机集群净节能或历史反馈优于普通搜索的结论。当前 4 实例均为仿真，前期 RTX 4090 标定数据与本次 RTX 4060 提案模型执行分开计量。
