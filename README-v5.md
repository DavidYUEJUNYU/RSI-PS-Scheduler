# RSI-PS-Scheduler 5.0

## 用户感知约束下的GPU调度智能体递归自我改进

一次组合胜出，可能仅是两段代码碰巧配合。这里把是否保留整套程序与是否用其局部代码训练模型分开。Qwen 每轮在受限语法中写两类可执行算术表达式，环境比较所有搭配。系统继承最优程序，同时用有跨搭档证据的偏好更新下一轮生成器的低秩参数。两项任务使用相同的局部学习算法与不同的执行器。第五版只把执行结果通过偏好梯度、父程序及复习样本传递，不依赖语言模型自我打分。受限短程序与人工保护限制了结论的外推范围。

本地真实生成与训练，推理服务和缓存是仿真。前期仅使用匿名感知汇总和单卡标定，见 [数据说明](data/README.md)。没有多人原始答卷、用户身份、云端密钥、模型主干或实际四卡集群测量。

[主协议](STUDY5.md)　[归因与迁移复核](BRIDGE.md)　[模块互换](ATTRIBUTION5.md)　[方向补充](DIRECTION.md)　[共同先验](CONDITIONAL.md)　[提交顺序](study5/release.json)　[第四版与此前各版](README-v4.md)

## 快速检查

完整解压后，在本文件所在目录执行。第一行只需 Python 3.11 标准库，会独立检查参数继承、训练对数、迁移来源、归档逐轨迹代价、风险与受限分布的加权结果。请勿加 Python 的优化参数，以免禁用断言。安装依赖需要网络或本地软件包，之后所有离线检查都不需要模型或接口。

~~~powershell
python audit5.py
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python probe5.py quick
python train5.py quick
python evaluate5.py quick
python swap5.py quick
python direction5.py quick
python condition5.py quick
python paper5.py
~~~

快速模式使用归档观测重新核对算法、配对和统计，不执行每一条负载。图表写入 replay/v5/figures。前3幅沿用既有综述与标定插图。新图与表格从本次归档重建。Windows 使用本机中文字体，跨平台字形或像素可能不同。保留早期版本目录，旧模型诊断及前版策略对照需要这些文件。

## 完整离线复算

~~~powershell
python probe5.py replay --workers 8
python train5.py replay --workers 8
python evaluate5.py replay --workers 8
python swap5.py replay --workers 8
python direction5.py replay --workers 8
python condition5.py replay --workers 8
python paper5.py
~~~

回放从生成日志的代码出发重跑轨迹与评价。会逐项核对排序结果、选样、层次统计或压缩记录。不会根据代价反推梯度或重新调用模型。内存紧张时可减小进程数，建议不同命令顺序执行。原始值中的元组在 JSON 中以数组保存，重算比较前统一数据类型，不舍入原始数值。

## 权重与生成核验

另设模型环境，原机为 RTX 4060 Laptop GPU，Python 3.9.21，PyTorch 2.5.1 的 CUDA 12.4 构建，Transformers 4.52.4。先准备匹配平台的 PyTorch，依赖见 requirements-model.txt 和 [模型配置](study5/model.json)。按模型许可下载主干，已准备好时直接指定本地目录即可。一次只运行一个显卡进程。

~~~powershell
python -m pip install -r requirements-model.txt
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir models/qwen --include "*.json" "*.txt" "*.safetensors"
python probe5.py audit --model models/qwen
python train5.py audit --model models/qwen
python evaluate5.py audit --model models/qwen
python direction5.py audit --model models/qwen
python condition5.py audit --model models/qwen
~~~

[核验日志](study5/audits) 中的 authold 对应旧权重探针，audittrain 对应两任务主梯度，auditgen 为评测样本生成，directionaudit 对应补充训练和生成，condaudit 为共同先验下的程序概率。AUDIT 行按任务、重复、轮次、组、偏好数、指纹相同标记、相对位移误差排列。主试验另列方向余弦和最大训练统计差异。主试验512次和补充256次更新，逐轮恢复归档父参数后均与原始指纹相同。核验不代表更换硬件后连续自由训练仍逐位一致。独立复算要区分模型重做、执行重做和仅重新计算统计量。

## 从零另行训练

使用新目录，下面为一个连续流程。保留 study4 与历史测量用于对照。相同文件存在时部分步骤会复用或验证归档，独立重复请更换输出目录。请勿拿新运行结果覆盖 study5。

~~~powershell
python probe5.py measure --out fresh_run/v5/probes
python probe5.py model --out fresh_run/v5/probes
python train5.py train --out fresh_run/v5
python evaluate5.py generate --out fresh_run/v5
python evaluate5.py calibrate --out fresh_run/v5
python evaluate5.py confirm --out fresh_run/v5
python swap5.py run --out fresh_run/v5
python direction5.py train --out fresh_run/v5/direction
python direction5.py generate --out fresh_run/v5/direction
python direction5.py test --out fresh_run/v5/direction
python condition5.py score --out fresh_run/v5
python condition5.py test --out fresh_run/v5
python paper5.py --study fresh_run/v5 --out fresh_run/v5/figures
~~~

## 证据与局限

| 比较 | GPU | 缓存 |
|---|---:|---:|
| 直接生成，相对冻结的代价降幅 | 11.90% | 4.58% |
| 直接生成，改与等量随机训练比较 | 1.40% | 0.90% |
| 四选后，相对同预算冻结的降幅 | 2.03% | 3.03% |
| 十二选后，相对同预算冻结的降幅 | 0.52% | 1.02% |
| 十二选后，相对任务参照的降幅 | 21.59% | 8.22% |
| 第四版保护组在同批确认输入上相对任务参照的降幅 | 17.64% | 2.09% |
| 异域权重直接生成，相对冻结的降幅 | 5.32% | 1.14% |
| 同一方向约束下，事前指定异域组比受限冻结的降幅 | 6.19% | 1.26% |

前两列分别为目标任务。代价为每千词元估计焦耳数和每访问平均回源代价。任务参照分别是最小负载和最近最少使用。按四个场景等权，按全部词元加权的显卡节能为10.12%。数据见 [显卡直接生成](study5/gpu/direct/table.csv)、[缓存直接生成](study5/cache/direct/table.csv)、[显卡部署](study5/gpu/test/table.csv) 与 [缓存部署](study5/cache/test/table.csv)。轨迹数含相同输入的重复运行，不当成独立训练。相对冻结的改善不等于对最强人工基线的优势，手工程序分别为21.61%和8.13%。成本未计训练及搜索耗能。

* 等量匹配。复核旧样本时将同一偏好的两次搭档检验捆绑抽取，按模块分层精确计算。新实验另一学习者从同轮同模块合并后有稳定偏好的候选中无放回抽等量样本，复习对应位置。各有763对新偏好和798次复习，其中372对新偏好相同。按同一提案池控制执行预算，随机组不自行决定下一轮提案。缓存直接生成相对随机的双侧未校正概率为0.0516。不能据此声称严格筛选在各任务都占优。
* 机制。每个任务16次初始化，每次8轮。总体2048段表达式和6400个比较位置。只保留每模块一对时同批为413对。每轮首先根据父程序与候选的执行表现更新完整方案，再用行为去重且两批无反例的偏好训练生成器。每个训练重复的十二套测试程序都算入直接生成成绩。主试验两项域内更新均为十六次全胜。统计的 rep 为跨训练重复的点估计与配对自助区间，seed 改按共享的负载种子重抽。p 是对原代价差的双侧符号翻转结果，相关检验族分别校正。
* 风险。突发从第四版177次超限共1280条降至16次共2048条，全部为首词元延迟，集中在4898、4900和4913号种子。更强脉冲仍有36次。相同程序换短窗保护为355次。关闭峰后恢复仍有16次，节能降到20.26%。长窗组合改变多个条件，不能只归因于窗口长度。
* 缓存保护。令 D 为相对同步参照累计额外未命中，M 为参照中实际缺失的对象数。保持 D 与 M 之和不超过当前步数的百分之一。两份缓存始终等大。参照命中而实际未命中时 D 加一，补回该对象时 M 减一。实际命中而参照未命中时 D 减一，参照新收的键已在实际中。共同未命中时两边都填入，同步淘汰不会增加已有缺失。若剩余额度不足，只淘汰新参照之外的键，这样的键在真实满缓存缺少当前请求时必存在。只守已发生差额时主场景3555条超限，引入潜在缺失后为0条，共8192条。保证对象等大、无旁路、未命中强制填入，不约束每条访问的价格。
* 单独加载权重。缓存到显卡通过主试验四项校正，显卡到缓存为0.08768。允许十二选时异域组两项都略输冻结。补充的显卡训练优先保留方向违规少的正例，迁入缓存比冻结低1.29%，比同样本普通训练低1.00%，但仍输给直接从20种方向合规表达式中均匀抽样。源任务相对普通学习代价略升0.62%。分开查看 [原检验](study5/adjusted.json)、[方向检验](study5/direction/cache/test/adjusted.json)。
* 在上述反例之后，固定全部生成器的方向先验，先存20种表达式上的条件概率，再用全新请求执行全部400种组合求一次生成的期望代价。未按得分选优。事前指定缓存源主权重用于显卡，比受限冻结低6.19%，比均匀低6.66%。显卡源方向权重用于缓存，比受限冻结低1.26%，比均匀低1.19%。[四项校正](study5/conditional/adjusted.json) 均过0.05。相同硬限制下，方向组未稳胜普通学习，权重迁移不等于方向筛选本身有独立收益。本阶段为事后提出、使用新输入的补充验证，不与主试验合并显著性。共享四个变量、两个执行器，不能推断任意任务迁移。

## 读一条记录

1. 从 study5/gpu/rounds/00_01.json 的 comparisons 开始。轴0为排序，轴1为放行。比较矩阵行列0为父程序，非零为该类候选编号。每个搭档的 votes 依次表示合并、甲批、乙批。正数支持前者。训练 labels 从0开始指向八段新代码。首轮前两段排序在第三个新放行搭档下反转，整组不能当作训练偏好。
2. 在下一轮核对 before 与上一轮 after，以及 parent 与上一轮 feedback.leader。模型文件位于对应任务的 adapters。输入、逐词概率、种子、正负例、损失和梯度均在归档。缓存目录结构相同。
3. new 中存各组模型来源与候选。calibrate/decision.json 给出封存选择。direct 和 test 目录下每个 programs.json 把短编号映射为可读程序，压缩的 rows 文件按场景与种子排列。raw 为原始受限指标，limits 为相对参照的增量除以容差，behavior 为有序动作的摘要。原始动作可经仿真重算。module 下保存互换检验。direction 和 conditional 分别保存两批补充试验。
4. 代码入口按功能拆分。src/policy5.py 为生成和优化，src/train5.py 为训练记录，src/attribution.py 为可复用的行为归因，src/safe5.py 为领域动作与保护，src/study5.py 为独立选择与统计。可执行程序使用受限算术解释器，模型不得修改计量和评价程序。
