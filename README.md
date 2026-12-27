# RSI-PS-Scheduler 3.0

用户感知约束下的 GPU 调度智能体递归自我改进

本地 Qwen 读失败记录、编写特征和报警函数。将一段代码固定，互换另一段以检验优劣是否会反转。稳定的偏好用于更新 Qwen 注意力中的 38912 个低秩参数，更新后的模型参与下一轮生成。实验分别跟踪代码、模型系数、参数更新和实际请求去向。两次未达标的测试也已保留。见[分阶段协议](CREDIT_PROTOCOL.md)、[第二版](README-v2.md)和[第一版](README-v1.md)。

## 离线复核

在仓库根目录执行。Python 3.11，NumPy 1.26.4，Matplotlib 3.9.4。作图需要黑体或 Noto Sans CJK SC。初次安装依赖需网络或本地软件包。仿真复核无需显卡、在线服务或模型权重。

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --mode smoke
python replay_credit.py
python recover.py replay --workers 4
python diagnosis_control.py
python verify_evidence.py
python paper3.py
~~~

快速检查可只运行前三行。第四行从保存的模型输出重新构造标签、重新拟合、交叉回放90轮、解析偏好、核验检查点和最终选择，重算4080条首次测试记录与独立探针。第五行重做10组报警器的三轮训练、低负载校准及两次独立检验，复算8400和20160条记录。内存不足时将并行数调至1。最后一行从归档数据生成八幅图和两张结果表，位于 replay/v3/figures。图一至图三沿用首版理论及标定图，原始脚本见 figures.py。回放写入 replay，不修改原始数据。第二版的预测样本与对照程序生成方式另见 README-v2.md。

第六行只回放开发集的事后诊断干预，重算[90次诊断替换和34次关闭适配器的比较](diagnosis/results.json)。替换诊断时，375段输出改变，原诊断胜出12轮，替换诊断胜出20轮，58轮平局。参数干预改变47段输出，只在2轮改变胜出程序，均由关闭适配器的程序胜出。开发集单轮结论与独立部署效果分别报告。

第七行独立按逐轨迹数据核对场景均值、约束、样本行数、干预胜负与程序配对证据。第八行重绘图表。[语法组运行参数](credit_syntax/model.json)中的 batch 为每轮六条代码，诊断为单条生成。早期运行日志曾沿用第二版的批量元数据，发布时依据实际调用和每轮词元记录修正。原始训练记录、检查点和测量数据未改。

## 沿一次改进复核

| 要回答的问题 | 文件与读法 |
|---|---|
| 模型收到了什么反馈 | [自由生成](credit/rounds)与[受限语法](credit_syntax/rounds)中各45轮。按组名、从零开始的重复序号、从一开始的轮次命名。query 是当轮输入，diagnosis 是本地模型输出，batch 是六段代码和词元。 |
| 为什么拒绝偏好 | [自由组第三次重复第三轮](credit/rounds/cross_2_3.json)的矩阵中，第一和第三段报警在两种特征下优劣反转。interventions 保存各搭档符号，preference 保存实际训练对。parsed 给出解析结果，每格的 ok 反映约束检验。 |
| 哪一层改变 | [学习器](src/learner.py)只训练最后两层注意力查询与值投影的低秩分支。before、after 对应 adapters 中同名 npz，按数值指纹核验。第四轮参数文件成为下一轮起点。weights 是另一个模型的岭回归系数。 |
| 语言模型的改变影响分发吗 | [固定原提示](credit_results/same_context.csv)与[无历史配对](credit_results/probe_routes.csv)。受限交叉组第二次重复第二对在654个请求中有360次分发不同。两端都有合法程序才比较路由。 |
| 三次测试各回答什么 | [初次](credit_results/summary.json)核验验证集选中程序。[直接报警](recovery/summary.json)检验历史连续超时训练的报警器。[最后确认](recovery/calibrated/summary.json)在同一批新种子复测所有对照。每个目录包含逐轨迹 test.csv 和逐场景 cases.json。 |

## 检验边界

新旧方法在同一批60个种子上的四场景等权估算能耗如下。首词元第95百分位增量不超过50毫秒、各档风险增量不超过0.5个百分点、请求全部完成。按场景和用户档分别检查种子均值。合格数按版本统计，单条轨迹仍可能超限。

| 方法 | 每千输出词元焦耳 | 合格版本 |
|---|---:|---:|
| 最小负载 | 1831.79 | 1 份共 1 份 |
| 第一版规则 | 1734.41 | 3 份共 3 份 |
| 第二版生成程序 | 1423.06 | 0 份共 3 份 |
| 直接报警三轮 | 1445.17 | 0 份共 3 份 |
| 低负载校准与交叉归因 | 1558.90 | 3 份共 3 份 |
| 同样校准且只用七个观测 | 1558.58 | 1 份共 1 份 |

最终交叉组相对最小负载节能14.90%，相对冻结组节能0.30%。去掉生成特征后能耗接近。不能将调度端总节能全部归因于语言模型学习。校准后仍有12条突发轨迹等待超限。初次、直接报警与最终确认分别使用20、40、60个新种子，不能跨批次相减。结果不含训练、提案和检验成本，不是实卡集群节能或真人满意度结论。

## 本地模型复核

权重按 README-v1.md 指定的版本下载并放在 models/qwen。先安装匹配 CUDA 的 PyTorch 2.5.1 和 requirements-model.txt 中的依赖。原机为 RTX 4060 Laptop，Python 3.9.21，CUDA 12.4。两个语法批次可以分进程执行以节省显存。

~~~powershell
python model_check.py --model-dir models/qwen --source credit
python model_check.py --model-dir models/qwen --source credit_syntax
python diagnosis_control.py --model-dir models/qwen --generate free
python diagnosis_control.py --model-dir models/qwen --generate syntax
~~~

这两条命令按保存的父参数重算各轮诊断、每个词元、代码偏好损失、梯度及参数位移，再按相同提示和种子关闭适配器做干预。CUDA 归约可能有数值差别。[自由组核查](credit/numeric.json)与[语法组核查](credit_syntax/numeric.json)共90次转换中79次参数逐位一致。最大相对位移误差约0.00639，最小方向余弦约0.99998。初次逐位要求未通过，复核调整为检查每一步的相对误差、方向和训练统计量，之后恢复存档端点。该容差只用于重算，未影响原始训练或方案选择。生成词元仍严格比对，换硬件可能不同。离线入口从记录的输出开始，不重算语言模型梯度。

后两条命令按已存父状态重写所有诊断替换代码，若归档已存在则逐条比对。对照取同组同轮的下一次重复，末次循环到第一次，不使用验证集或测试集重新挑选。比较结果中 control 为干预分支，original 为原生成分支。换诊断会同时改变内容与长度，关闭适配器时则保留原来的整段输入。两种干预都只走一步，不能据此断言长期行为一定改善。

## 独立新运行

~~~powershell
python train_credit.py --model-dir models/qwen --out fresh_run/free
python train_credit.py --model-dir models/qwen --grammar --out fresh_run/syntax
python model_check.py --model-dir models/qwen --source fresh_run/free fresh_run/syntax --collect
python replay_credit.py --sources fresh_run/free fresh_run/syntax --collect --out fresh_run/summary
python recover.py fit --source fresh_run/syntax --out fresh_run/recovery
python recover.py confirm --out fresh_run/recovery
python recover.py calibrate --out fresh_run/recovery
python recover.py final --out fresh_run/recovery
~~~

补跑未完成的训练才添加 --resume。两个生成器以相同数据和种子开始。自由生成的非法输出同样保存。语法约束仅限制表达式，不内置成品规则。新运行沿用已公开的负载，只能用于复现或探索，独立新研究需另设未见样本。完整协议、优化器与各次调整的先后顺序见 CREDIT_PROTOCOL.md 和本仓库提交历史。公开发布前请检查前期聚合数据的共享范围。
