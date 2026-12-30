# 用户感知约束下的 GPU 调度智能体递归自我改进

**第六版**　让模型学习一段程序在什么搭档下有用。一次修改可能只在另一段代码保持不变时有效。我们固定输入，交换两段排序和两段准入，用四次执行找到可重复的胜负反转。这个反馈一部分用于训练可跨轮继承的程序生成器，另一部分用于估计两段代码的配合。最后单独检查一个更强的要求，换掉两个模块时能否同时保留旧程序的指定动作。

[核验顺序](#五分钟核验)　[实验协议](study6/protocol/00_scope.md)　[数学推导](study6/derivation.md)　[相关工作](study6/research/readme.md)　[结果索引](study6/README.md)　[执行变更](study6/protocol/operations.md)　[第五版](README-v5.md)

## 五分钟核验

解压后在含本文件的目录运行，推荐 64 位 Python 3.11，保持断言开启。前两条仅用标准库，不加载语言模型。第一条从日志和原始数组数值复核各组结果，第二条复核两个模块分别正确而共同失败的具体记录。

~~~powershell
python -B -X utf8 audit6.py
python -B -X utf8 swap6.py --task gpu --repeat 3 --draw 24 --sample 148
~~~

随附压缩包中有两个可直接打开的独立网页。也可装好下节的科学计算依赖后按以下命令重新生成。逐轮页显示 480 轮完整组的代码、胜负反转、采纳、失败与复测。组合页可以单独切换排序和准入，观察 734 处选择改变。无需账号、服务器或联网。

~~~powershell
python -B -X utf8 trace6.py --out replay/rounds.html
python -B -X utf8 swap6.py --html replay/swaps.html --summary
~~~

## 重跑仿真

验证环境为 Windows x64、Python 3.11.9。独立环境装齐 [科学计算依赖](requirements-six.txt) 后，以下命令无需模型、显卡、网络或付费服务。随课程归档的 Windows 离线轮子可代替第一条的在线安装。建议解压到较短的目录，保留可用磁盘空间，不要复制其他系统产生的 Numba 缓存。

~~~powershell
python -m pip install -r requirements-six.txt
python -B -X utf8 preflight6.py offline
python -B -X utf8 inspect6.py --task gpu --repeat 0 --round 1 --compare 0 1
python -B -X utf8 case6.py
python -B -X utf8 reproduce6.py quick --workers 4
python -B -X utf8 reproduce6.py full --workers 8
~~~

- 单轮核查重跑两个面板上的 169 种组合，追溯本轮参数、父程序和下一轮继承。第一轮的 R2 与 G0 获选，R0 与 G1 代价未降，第四轮没有替换。第二个例子复核等待保护如何在一条已知轨迹上多接纳一个有风险的请求。
- 快检另重放三个任务中编号零的完整十轮，运行第六版测试，重算单卡遥测、汇总指标及插图。全量入口重跑全部实时组、校准、确认、对照和补充实验，并检查冻结提案、学习标签、随机数、参数摘要与行为约束。它读取保存的模型输出，在本机重跑执行器。它不能独立确定这些词元是否由某一模型产生。
- 两个入口将检查清单、派生结果、图表、网页写到 `replay/six_quick` 或 `replay/six_full`。可用 `--out` 指定新的空目录。耗时受 CPU、内存和首次编译影响，内存不足时可减小并行度。原始归档保持只读。
- 插图采用中文字体。没有可用中文字体的机器可在快检或全量命令末尾增加 `--no-figures`，只跳过论文图表绘制。生成图表需安装黑体或思源黑体等中文字体。完整测试命令为 `python -B -X utf8 -m unittest discover -s tests -v`。

## 本地模型核验

可选的模型路径只读本地目录。原实验在 8 GB 显存的 RTX 4060 Laptop GPU 上完成，Python 3.9.21，PyTorch 2.5.1 编译于 CUDA 12.4，Transformers 4.52.4。先按本机环境准备相符的 CUDA 版 PyTorch 与 [模型依赖](requirements-model-six.txt)。预检会核对 Qwen2.5 1.5B Instruct 主干摘要、分词器及显存，主干文件约 3.09 GB，不在仓库中。主干来源和版本沿用 [模型清单](study5/model.json) 的模型名和修订号，本版预检见 [校验摘要](study6/protocol/gpu.json)。

~~~powershell
python -B -X utf8 preflight6.py local --model ../Qwen2.5-1.5B-Instruct --check-weights
python -B -X utf8 reproduce6.py pilot --model ../Qwen2.5-1.5B-Instruct
python -B -X utf8 reproduce6.py audit-model --model ../Qwen2.5-1.5B-Instruct
python -B -X utf8 reproduce6.py local --model ../Qwen2.5-1.5B-Instruct
~~~

1. 小试只进行第一次显卡任务的十轮生成、训练与重放。实现位于 [受限编程](src/six/writer.py)、[训练](src/six/training.py)、[监督构造](src/six/evidence.py) 与 [更新调度](src/six/experiment.py)。模型不能修改评价器，代码只在有限文法中执行。输出分支折叠由运行程序实现，不计作额外模型创作。
2. 模型复核从原始轮前状态重算 480 轮完整组的诊断、词元与低秩更新，重做集合蒸馏和当前前缀实验。最后一项逐项比较所有训练路径、参数、概率和未筛选输出。仅复核该项的一组可用 `python -B -X utf8 -m src.six.relearn --model ../Qwen2.5-1.5B-Instruct --tasks gpu --end 1`。模型复核请使用新目录，以免旧结果被误认成新计算。不同 GPU 或软件版本可能引起浮点和抽样差异，请保留首个差异。
3. 完整重训在独立目录从头产生新数据，先封存直接迁移，再学习装箱任务。默认不启动实体回放。只有运行者明确选择在本机另测并具备交流供电、兼容的 NVML 遥测和足够显存时，才在完整重训命令后增加 `--measure`。实体回放占用显卡数小时，避免并行运行其他计算。新测数值受设备和温度等因素影响。

## 主要发现

| 比较 | 显卡调度 | 缓存替换 |
|---|---:|---:|
| 直接生成相对冻结模型的代价降幅 | 14.02% | 9.58% |
| 各自校准十二选一后相对冻结模型的降幅 | 2.52% | 5.75% |
| 校准部署相对任务默认方法的降幅 | 27.65% | 11.58% |
| 强化手工规则相对任务默认方法的降幅 | 27.97% | 12.84% |
| 未见反转的方向得分 | 85.20% | 68.89% |
| 打乱搭档后的方向得分 | 52.79% | 50.71% |

主表按四种场景等权，比例是两组平均代价之比的变化。显卡服务按实际输出量汇总降幅为 16.46%。在高负载下，4096 次程序与轨迹配对有 16 次首词元超限。聚合合格不能保证每条请求。显卡直接生成未达到预设的 15% 目标。充分搜索后递归组与只看历史的冻结模型接近。强化手工规则仍有竞争力，在线训练也未在全部任务上胜过共享样本的离线训练。

论文中四实例推理为标定仿真，本地单卡执行检验批处理计算开销。复算原始功率积分不能替代重测。公开到达流只保留到达节奏和近似上下文长度。装箱使用相同分工与学习器，需重新定义动作、特征和目标。未证明普遍迁移、用户满意度改善或领域最优。详见 [模型与证据边界](study6/README.md)。

## 数据与版本

[匿名感知及标定](data/README.md)　[公开到达流](study6/service_external/README.md)　[公开装箱序列](study6/packing_external/NOTICE.md)　[复核顺序](study6/protocol/operations.md)

仓库不包含个人答卷、学生信息、云端密钥或模型主干。公开数据保留各自的来源与许可。旧版代码与结果供历史对照，当前入口以文件名中的数字 6 和 `study6` 为准。
