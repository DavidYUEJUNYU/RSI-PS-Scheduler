# 研究定位与证据边界

2026年12月30日。本次为针对性查新，非完整系统综述。以2023年至当日可见的原始论文、会议论文集、预印本版本页和作者的公开程序为依据。检索渠道包括 PMLR、ICLR 论文集、OpenReview、NeurIPS、arXiv、期刊出版商和作者仓库。检索短语包括 automatic heuristic design LLM online post-training，counterfactual feedback automated heuristic design，trajectory credit assignment mixed edits，online bin packing OR3 Weibull FunSearch。纳入直接处理程序搜索、反事实归因、模型协同更新、跨任务设计或公开在线装箱协议的工作。排除排行榜转载、离线可重排装箱、仅讨论通用语言能力的论文。同一标题的预印本优先替换为正式条目。下表为与研究设计有直接关系的代表性来源，不声称检全所有论文。预印本单列，不能作为正式会议论文计数。

| 原始来源 | 与当前问题的关系 | 本项目需要单独检验的环节 |
|---|---|---|
| [FunSearch，Nature](https://www.nature.com/articles/s41586-023-06924-6) 和 [配套程序](https://github.com/google-deepmind/funsearch/blob/main/bin_packing/bin_packing.ipynb) | 搜索可执行程序，包含在线装箱 | 同序输入下交付到新任务的程序表现与实际所需箱数 |
| [EoH，ICML 2024](https://proceedings.mlr.press/v235/liu24bs.html) 与 [ReEvo，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4ced59d480e07d290b6f29fc8798f195-Abstract.html) | 思想与启发式程序共同演化、用反思指导后续搜索 | 移除搜索历史后适配器本身能否改变条件选择 |
| [ADAS，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/36b7acf6f6010652b3f2a433774a66fe-Abstract-Conference.html) 与 [AFlow，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5492ecbce4439401798dcd2c90be94cd-Abstract-Conference.html) | 代码化智能体设计与工作流优化 | 把整体替换与局部可学习性分离 |
| [Darwin Gödel Machine，ICLR 2026](https://openreview.net/forum?id=pUpzQZTvGY) | 对智能体实施程序修改并用任务评测筛选 | 有限预算中对照可执行代码与参数的跨轮继承 |
| [CALM，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/75ed738c083f8941cfc990245e4f6265-Abstract-Conference.html) | 语言提示和强化学习共同演化程序生成器 | 不能把调整生成器权重本身称为新贡献 |
| [TRUCE，ICML 2026](https://proceedings.mlr.press/v306/wu26bp.html) | 将多智能体的交互轨迹归因到提示规则 | 这里以同一输入上真实重放两段程序的交换结果作证据 |
| [MTHS，ICML 2026](https://proceedings.mlr.press/v306/liu26ge.html) | 分层演化跨任务元启发式和领域程序 | 方法接口复用、权重直接移植和有限样本再学习应分别报告 |
| [ASRO，ICML 2026](https://proceedings.mlr.press/v306/ke26b.html) | 求解器与实例生成器的对抗演化 | 当前反例来自同一输入上另一模块的变化，不使用对抗生成器 |
| [RePAIR，期刊在线条目](https://doi.org/10.1016/j.ipm.2026.105185) | 成对重放局部回滚并在补丁变化后重新估计 | 要检验相反胜负能否作为两条条件监督保留下来 |
| [CF-AHD，预印本](https://arxiv.org/abs/2612.11831) | 对动作作局部干预，利用小规模离线参考解指导搜索 | 本项目比较自生成代码间的配对替换，无最优动作示范 |
| [EPOCH，预印本](https://arxiv.org/abs/2610.17379) 与 [SVC，预印本](https://arxiv.org/abs/2609.39383) | 实例覆盖与搜索复用价值可变成学习信号 | 控制候选与更新预算，分离配对信息和样本量 |
| [MCTS-EPPL，预印本](https://arxiv.org/abs/2612.37335) | 按后代价值导致的次序变化构造偏好 | 当前待检验的反转来自同一时刻的搭档干预，非后代价值 |
| [Self-Validating Heuristics，预印本](https://arxiv.org/abs/2612.01959) | 在线根据已观察前缀选取归档策略 | 分开报告不选优、校准选择和未见分布，避免把校准收益归给生成器 |
| [LACE，Nature Machine Intelligence 2026](https://www.nature.com/articles/s42256-026-01307-8) 和 [作者提供的程序说明](https://github.com/PJ-NTU/LACE/blob/main/CITATION.cff) | 在指定的输入输出和工具接口内维持互补的算法组合 | 本项目关心互换两个局部片段后胜负关系是否可靠，和按实例选择算法的互补性有不同的估计对象 |
| [CoEvo AHD，预印本](https://arxiv.org/abs/2606.00718) | 两种算子分别演化，通过合作评分和协同交叉处理耦合问题 | 两个模块交叉评测本身已有近邻工作。可检验的增量是把跨输入重复的胜负反转定向，分开学习一般偏好与局部交互，并检验未见代码上的条件预测和实际代价 |

候选贡献是检验一条局部改动与另一个模块的相互作用能否转化成可迁移的条件监督。反事实替换、自动编程、参数更新与跨任务设计均有前例。与历史搜索、等预算非递归学习、无诊断和打乱搭档的控制比较，比仅展示一个胜者更有信息量。文献证据仅界定问题，不替代在本地重新执行的实验。
## 组合改写的研究位置

补充试验登记后另查语义约束解码及可验证智能体。Nagy、Zhou、Polikarpova 等的 [ChopChop](https://doi.org/10.1145/3776708) 提供可编程的语义约束解码框架，见 [POPL 2026](https://popl26.sigplan.org/details/POPL-2026-popl-research-papers/68/ChopChop-A-Programmable-Framework-for-Semantically-Constraining-the-Output-of-Langua)。前缀必须可以补全的思路已有先例。本项目使用一个有限文法，在给定中间排序后按真实选择集合的同分次序重新求出准入的必要及充分条件。该特例可以精确枚举，还可把独立改写和依赖新搭档的改写配对。见 [推导](../derivation.md)。

Banerjee 等的 [SEVerA 预印本](https://arxiv.org/abs/2603.25111) 讨论对所有参数成立的硬约束验证。Sengupta 的 [SEA 预印本](https://arxiv.org/abs/2607.00871) 研究连续修改中带错误预算的接纳判据。本项目没有作出相同保证。旧状态决策保持是有限集合上的构造性质。分布外的服务限制和选择错误由独立实验测量。条件偏好支持预测，硬约束在第二段改写中限制可行选项，两个实验的信息量不同。
