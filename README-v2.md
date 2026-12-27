# RSI-PS-Scheduler 2.0

用户感知约束下的 GPU 调度智能体递归自我改进

调度器原来只从五个字段的候选值中挑选组合。新版保留这套方法作为对照。现在本地语言模型先作简短诊断，再生成预测特征、评分函数与拥塞保护表达式。新特征参与重新拟合三输出岭回归，评分修改另做整段回放。学习到的系数与实际生效的程序分开存档。

## 最短复核路径

从本目录运行以下命令。推荐 Python 3.11，NumPy 1.26.4，Matplotlib 3.9.4。安装依赖需联网或使用本地 wheel。依赖就绪后，以下复算无需语言模型、密钥或显卡。

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --mode smoke
python study.py replay
python -m src.guard replay
python diagnose.py
python paper.py
~~~

第一条回放命令重新构造三个样本集，从保存的模型文本重新解释程序，拟合历轮参数，核对父版本、提示、筛选与验证结果，生成并比对 10 个统计文件。第二条回放命令从新的修复轨迹重建报警程序的选择并核对另外 3 个结果文件。诊断命令复算触发频次。默认新输出写入 replay/v2。制图命令读取冻结结果，图 1 至图 3 复用原理图与原始标定图，图 4 至图 8 及表 5 和表 6 可在 replay/v2/figures 下找到。若需重算原标定图，另运行 python figures.py --output replay/v1/figures。制图需要黑体或 Noto Sans CJK SC 等中文字体。

## 验收索引

| 证据 | 对应位置 |
|---|---|
| 预先约定及二次实验边界 | [主协议](PROTOCOL.md) 与 [事后修复协议](REPAIR.md) |
| 历史实测汇总及使用限制 | [数据说明](data/README.md) |
| 成对排空标签 | [构造程序](src/forks.py) 与 [训练、筛选、审计三份表](evolution/forks) |
| 提示、诊断、原文、词元编号、系数和逐轮决定 | [作者接口](src/author.py)、[所有轮次](evolution/rounds)、[模型](evolution/model.json) |
| 有限数值表达式解释、岭拟合与运行时改派 | [程序](src/programs.py) |
| 两类接受机制及验证 | [实现](src/revision.py) 与 [冻结清单](evolution/frozen.json) |
| 90 组候选、45 轮轨迹、主表和解释性消融 | [结果目录](evolution/results) |
| 紧急回退的代码生成、18 轮修复与新测试 | [修复程序](src/guard.py) 与 [修复记录](evolution/repair) |
| 报警实际触发次数 | [逐场景明细](evolution/alarms.csv) |
| 最终报告图表 | [图表数据和文件](evolution/figures) 与 [制图程序](paper.py) |
| 第一版规则搜索与原始标定 | [旧版说明](README-v1.md) 与根目录 logs、results、figures |

完整反馈、仅继承程序、独立生成分别记为 feedback、inherit、independent。基础、二阶回归及线性权重网格记为 anchor、quadratic、grid。no_feature 移除附加特征后重拟合，no_score 恢复原始评分。第二阶段的 hand、fresh、repair 对应静态保护、独立修复、递归修复。种子及负载设置见协议。编号从零起算，轮次从一起算。旧版图 4 至图 8 与新版用途不同，请以 evolution/figures 为准。

## 复核一次程序修改

打开 [第二次重复的首轮](evolution/rounds/feedback_1_1.json)。第二项产生剩余容量与压力的乘积，第一项的评分被接纳。再读 [第二轮](evolution/rounds/feedback_1_2.json)，检查 query、basis_trials、program_trials、weights 与 leader。等待和压力的交互被加入回归。下一轮发现的低能耗程序在验证时使最快档风险增加 0.5353253 个百分点，超过 0.5。查冻结清单确认第二轮版本被选回。用 [逐请求对照](evolution/results/dispatch.csv) 验证第二次重复在低负载种子 300 上撤销评分改动后 69 个请求改变去向。

独立复核时可在副本中改变一条 query 或 leader，再回放该副本，预期程序报错。测试程序在临时目录中完成类似检查。分数回放从保存的生成文本开始，无法证明重新运行语言模型一定给出逐词相同的诊断。语言模型的诊断是待验证假设。分母接近零时的处理、数值截断和允许的语法均以解释器为准。程序不执行任意模型源码。

## 原始提案与重新生成

模型和依赖与第一版相同，详见 [模型说明](README-v1.md) 和 [执行配置](evolution/model.json)。本地 Qwen2.5-1.5B-Instruct 使用 RTX 4060 Laptop GPU 和半精度。模型权重固定，改动发生在代价模型和调度程序。主实验三次重复各五轮，两段特征和两段评分按批生成。每组第一轮共享，45 个逻辑轮次对应 39 个不同提示与种子组合。第二阶段 18 个逻辑轮次对应 15 个不同组合。拒绝不补抽。

新运行请在另一个环境按平台安装合适的 PyTorch。权重由原作者提供，首次下载需要网络和存储空间。原始版本号已固定。

~~~powershell
python -m pip install -r requirements-model.txt
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir models/qwen --include "*.json" "*.txt" "*.safetensors"
python study.py generate --source fresh_run --model-dir models/qwen
python study.py evaluate --source fresh_run
python -m src.guard generate --source fresh_run --model-dir models/qwen
python -m src.guard confirm --source fresh_run
python diagnose.py --source fresh_run --out fresh_run
python paper.py --source fresh_run --out fresh_run/figures
~~~

复核另一次新生成的实验时，使用 --source fresh_run 指明输入位置。不能对已冻结目录反复生成，模型版本和设备差异可能造成结果变化。confirm 与 evaluate 只能在对应冻结记录存在后使用。请保留根目录第一版材料用于历史对照。

## 读数边界

先运行 300 至 311，再因首次测试观察到突发超时而设计第二阶段。修复只用 60 至 65 的诊断，确认用 500 至 519，前后对比都在相同的 20 个新种子上计算。第一阶段每版 22493 个常规请求，第二阶段每版 37810 个。主实验所有版本等权能耗比最小负载下降 22.24%，其中完整反馈组三份只有一份合格。另取新轨迹修复时，突发超时由 32 次降为 18 次，平均能耗相对未修复版本增加 10.45%。这些仿真结果不能直接表征实体集群、真实满意度或算法在外部基准上的排名。三个独立搜索重复不足以支持关于生成器普遍优越性的结论。

## 留档顺序

| 提交 | 已保存内容 |
|---|---|
| ef9c622 | 主实验的模型、协议与搜索实现 |
| f24a0ef | 首次测试前的代码、拟合与验证选择 |
| 8080bc8 | 首批结果、后续修复与确认方案 |
| e7552e1 | 新确认集评测前的修复程序和全部选择 |

仓库只存匿名汇总及课程实验，不包含个人姓名、学号、受试者身份或原始作答。报告与答辩材料仅保存在本地。
