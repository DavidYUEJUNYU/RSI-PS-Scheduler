# RSI-PS-Scheduler 4.0

用户感知约束下的GPU调度智能体递归自我改进

本版把程序是否应当发布和代码是否值得模型模仿分开检验。Qwen读取上一轮的约束与失败信息，写出排序与否决程序。固定一个模块，替换另一个模块，比较相同输入上的执行差别。两种搭配若产生相同的有序动作轨迹对，只算一个支持。至少两个可区分的搭档在两批请求中都支持同一方向，且其余搭配没有反例时，用正负程序微调Qwen的低秩分支。实际胜者单独进入下一轮。

[首次试验协议](TRANSFER.md)　[额外确认协议](FOLLOWUP.md)　[第三版](README-v3.md)　[第二版](README-v2.md)　[第一版](README-v1.md)

## 离线复算

在根目录使用Python 3.11。依赖为NumPy与Matplotlib，中文绘图需要黑体、微软雅黑或Noto Sans CJK SC。首次安装需要网络或预先下载的依赖包。离线程序读取本地生成记录，既不调用在线接口也不要求安装模型。

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --mode smoke
python method.py quick
python budget.py quick
python method.py replay
python method.py verify
python budget.py replay
python paper4.py
~~~

前五行是快速检查。smoke检查基础模拟器。两个quick入口从原始逐轨迹记录核算两次留出结果、训练参数继承与选择。后四行依次从归档词元恢复400轮程序、重建全部开发矩阵与验证选择，再重跑外部搭档和部署检验，重做保护实验并生成图表。长任务可附加 --workers 2 降低并发，绘图除外。CPU验证会对比逐项结果。图表重建到 replay/v4/figures，原始文件位于 study4/figures。前三幅沿用初版理论图及标定图，生成代码为 figures.py。不同字体会影响PNG像素。

## 如何迁移

[src/attribution.py](src/attribution.py) 只接受每次执行的场景、代价、各项约束增量与容差的比值以及动作序列摘要。它不访问硬件、缓存内容或语言模型。计算每个场景内各约束的均值，按最大超额和代价排序。这个模块实现成对行为去重、分批检验、弃权与程序发布。

[src/domains.py](src/domains.py) 定义任务的合法输入名、表达式语义、到达流和评测。GPU选择请求放置位置，否决高风险候选卡。在线缓存为新对象选择牺牲者，或拒绝接纳。两任务使用相同的归因、语法采样与训练程序，生成模型分别初始化，没有共享已训练权重。接入新任务时，应实现能在相同初始条件回放的适配器，明确动作与参照的对应关系，按任务注册观察量和可执行表达式，冻结目标与容差。不能独立交换模块或无法对齐行为的场景不适用。

[src/transfer.py](src/transfer.py) 驱动反馈、表达式生成、验证和参数继承。[src/analysis4.py](src/analysis4.py) 独立处理外来搭档和部署效果。[src/ledger.py](src/ledger.py) 在确认试验中用可观察的到达前缀决定何时退回参照。前缀保护由研究者在看到首次留出失败后设计。它没有读取未来输入，也不保证每条轨迹合格。

## 证据位置

| 复核问题 | 入口 |
|---|---|
| 如何看到反转 | [首轮](study4/gpu/rounds/paired_00_1.json) 中比较零行和第一行的第一、三列，最大约束比来自 all.risk。零行保留原排序。 |
| 参数是否被继承 | [下一次独立重复](study4/gpu/rounds/paired_01_1.json) 的 after 等于[下一轮](study4/gpu/rounds/paired_01_2.json)的 before。adapters 内对应数值文件。 |
| 不同规则用的是否为同一批候选 | [显卡](study4/gpu/swaps.csv)和[缓存](study4/cache/swaps.csv)均使用固定组相同的原始矩阵。每对选中偏好交换两次搭档。训练组沿各自轨迹更新，数量不能混算。 |
| 能耗改善能否归给微调 | [显卡首次部署](study4/gpu/comparison.csv)中双样本与冻结组十次匹配回放行为均相同。缓存数据在同级 cache 目录。 |
| 为什么又做确认 | [保护校准](study4/gpu/budget/selection.json)只访问2800至2831。[GPU确认](study4/gpu/budget/rows.csv)和[缓存确认](study4/cache/budget/rows.csv)使用3000至3099。结果包括单条轨迹失败。 |

试验记录按真实程序摘要去重存储。统计时仍为每个训练重复计入一份结果。测试程序和试验草案分别在 fab9991、09f5488，首批选择在93a789e固定，结果在9c0e614归档。之后提出的保护试验单独记录在ec318ce，确认选择在09de476冻结。真正的复算依据为本包中已保存的输入、程序和逐轨迹数据。不要把一批种子的能耗与另一批直接相减。

## 结论边界

首次检验中，GPU相对最小负载节能21.69%，相对同批第三版节能8.98%，单轨迹超限率10.75%。换搭档后，合并组13次反转共94次比较，双样本组零次反转共38次比较。缓存对应数字为15次共148次及10次共108次。筛选减少可用反馈，不能把平局算成胜利。诊断文本只作为模型输入，无法视为经过实证的推理过程。

新批次十份GPU保护程序的平均节能率为17.95%，同批无保护时为22.24%。轨迹超限由502次降至118次，共4000次。校准选定的一份策略节能19.57%，按全部输出词元合并为8.19%，400条中有12条超限。冻结组得到相同部署结果。缓存保护后平均回源代价下降1.99%，仍有555条超限，较无保护的342条增加。所有收益只描述仿真服务代价，不包括生成、训练与验证开销。没有新的真人满意度或四卡硬件测量。

## 在本地显卡核验

按 README-v1.md 取得匹配的 Qwen2.5-1.5B-Instruct 原始权重，并放在 models/qwen。模型环境为 Python 3.9.21、PyTorch 2.5.1 和 CUDA 12.4。按 requirements-model.txt 安装依赖。原机为 RTX 4060 Laptop。两个任务分进程可减少显存压力。

~~~powershell
python method.py updates --task gpu --model-dir models/qwen
python method.py updates --task cache --model-dir models/qwen
python method.py model --task gpu --model-dir models/qwen
python method.py model --task cache --model-dir models/qwen
~~~

updates 读取原始程序重算每步偏好梯度，model 另从相同父参数重写诊断和代码并检查所有词元。对应的 parameter_audit.txt 与 generation_audit.txt 列依次为任务、文件、偏好对数、参数是否逐位相同、位移相对误差、方向余弦、最大训练统计误差。每次重算后恢复原始端点。首次完整模型核验生成词元全部一致，201个非空步骤中115个逐位相同，最大相对位移误差约2.51%。仅算梯度的独立复核数值略有差异。沿用第三版误差阈值。不同机器的浮点归约、抽样和驱动可能改变结果，离线复算不依赖逐位重现模型。

## 启动新实验

~~~powershell
python method.py train --task gpu --out fresh_run/v4 --model-dir models/qwen
python method.py train --task cache --out fresh_run/v4 --model-dir models/qwen
python method.py inspect --out fresh_run/v4
python method.py test --out fresh_run/v4
python budget.py calibrate --out fresh_run/v4
python budget.py confirm --out fresh_run/v4
~~~

中断后可在同一输出目录继续，程序核对输入及状态。独立新运行仍沿用原协议种子，只能当作复现。要检验新的研究假设，应在启用未见样本前保存修改后的独立协议与选择结果。
