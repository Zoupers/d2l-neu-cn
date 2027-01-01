# 故障、弹性与有效产出（Failures, Elasticity and Goodput）
:label:`sec_lm_long_runs`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.10 Failures, Elasticity and Goodput · T3 and T4 logs (T0 ledger; T1 gloo)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.8。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 在数千块图形处理器（graphics processing unit, GPU）上，每隔几小时就有东西失败，因此一次运行被设计成检测、替换并继续，而有效产出（goodput）度量集群小时实际买到了什么。
**开篇：** 读者有 6.9 的检查点（checkpoint）间隔，故障间隔作为参数。一个具体例子：一次已发表的 16,384 块 GPU 上 54 天的运行记录了 419 次意外中断，约每三小时一次，其中大多数与 GPU 有关，每一次都让全部 16,384 块 GPU 停到重启。开放问题：真实集群上的故障率是什么，是否每一次故障都必须停下一切，以及一个集群小时里有多大份额变成训练进度。
**要教的内容：**
- 故障统计：由中断计数与暴露量得到的泊松（Poisson）速率及其精确区间，作业的故障间隔作为 1 / (N r_node)，原因（GPU 与高带宽显存（high-bandwidth memory, HBM）、NIC、主机、软件、静默数据损坏（silent data corruption）），以及带三个已发表速率及其表所不一致之处的 `d2l.failure_rate(gpus, source)`。
- 检测：集合通信（collective）超时（6.1）、启动前的健康检查、落后者（straggler）监视器（6.8，一句）、用于静默损坏的副本校验和，以及它们能抓住与抓不住什么（损坏的已存状态在下一次检查时发散；全归约之前损坏的梯度（gradient）被同样平均进每一个副本）。
- 恢复设计：从检查点重启（每一块 GPU 为空闲的重启与重做）；热备（hot spare）与自动重调度；副本组容错（一个数据并行副本退出，其余继续，替换从对等方的权重（weight）愈合）；带全局数据游标的弹性世界大小（world size）（6.9 的 `CursorSampler`，`torchrun --nnodes=min:max`）；流水线模板重配置与可抢占实例训练各一句。
- 有效产出：一个集群小时的账本（检查点停顿、故障后的重做、重启时间、抖动税与落后者、排队与分配），有效产出作为生产性步时除以墙钟时间（wall-clock time）；一段集群层（成组调度（gang scheduling）、为何一项 LLM 作业不能便宜地被抢占、一份已发表轨迹中的排队延迟与利用率），术语起源在把吞吐量乘以统计效率的调度器。
**推导：** 重启对照副本恢复与一阶有效产出（蓝图 ch06 6.8 D6 与 ch05 5.6 D4）。在重启下，一次故障在每一块 GPU 上花费 tau/2 + R，因此有效训练时间比是 1 - delta/tau - (tau/2 + R)/M；有 G 个现场愈合的副本组时，一次故障花费一个组的愈合时间 T_heal = S_rg / beta，其余以 (1 - 1/G) 容量继续，因此比值约 1 - T_heal / (G M)。一阶有效产出 g 是 (1 - delta/tau)(1 - lambda (R + tau/2))，lambda 是作业的故障率。最小数值情形：M = 3.09 h（已发表运行的速率）、delta = 60 s、R = 10 min：tau* = 1,155 s，来自检查点与重做的浪费约 10.4% 加上来自重启的 5.4%，因此约 84% 的时间在训练；八个副本组、一条 25 GB/s 链路上的 16 GB 分片时，愈合每次故障花费不到一秒，比值保持在一的百分之一以内，代价是丢失组在愈合期间的吞吐量份额。
**笔记本：**
1. 问题：在从检查点重启与副本级恢复下，一次运行有多少挺过故障，本书已提交多节点运行的账本是否解释它们的墙钟时间？
2. T0：从转录表拟合速率与 Garwood 区间（`lm-failure-tables`：Llama 3 中断表及其百分比差异被注明、两个研究集群速率、OPT-175B 计数）；复现 16,384 与 131,072 块 GPU 上的已发表投影。
3. T0：64 到 131,072 块 GPU 上 30 天运行的蒙特卡洛（Monte Carlo），在带 6.9 两个 delta 的重启下，对照带第 5 章带宽愈合时间的副本恢复；浪费曲线对照 GPU 数。
4. T3：用 torchft 的副本演示，12 层形状上两个各四块 GPU 的副本组，秩（rank）在第 100 步被杀死；幸存者的步在秩日志中继续，替换愈合；丢失的 GPU 秒对照 6.9 的重启运行；可选，若安装失败则保留为已提交时间线。
5. T3：静默损坏注入：一个副本已存优化器（optimizer）矩中翻转的比特在下一次检查被 `d2l.replica_checksum` 抓住；全归约之前本地梯度中翻转的比特不被抓住，只在肇事秩上表现为梯度范数离群值。
6. T0：6.7 两节点包与 6.9 杀死运行的账本：墙钟时间作为步数乘步时加上停顿、重启与重做，残差被报告；有效产出写入 `lm-par-goodput` 供 5.8。
7. T0：一个单元中的公开集群轨迹（按作业大小的排队延迟、按作业类型的 GPU 小时），以及其上 FIFO 对照优先级成组调度模拟，作为通往练习的桥。
8. 缩减的 T1 配置：2 x 2 个 gloo CPU 秩上带参考模型的 torchft（退路：已提交时间线）；每一个 T0 单元原样。
9. 能经受噪声的主张：蒙特卡洛在小 lambda tau 下与闭式相差在 1% 以内；副本恢复把一次故障的代价从每一块 GPU 的重做变成一个组的愈合（规模上数量级，数字被打印）；账本残差低于墙钟时间的 5%；校验和抓住已存状态损坏并漏掉归约前的损坏，正如所推导。
**图：** `fig_lm_par_failure_ladder`（图：三个速率下故障间隔对照 GPU 数，带已发表点）；`fig_lm_par_recovery_schemes`（一条时间线上的重启、副本愈合与弹性调整大小）；`fig_lm_par_goodput_ledger`（图：已提交运行中一个集群小时去了哪里）。
**重述 / 前向：** `subsec_training_long_run`（告警、损失尖峰手册指针、出处：链接）；一句 6.9 的间隔；一句 6.8 的检测器；5.8 的每词元（token）代价（有效产出作为 g 进入它）；`sec_mdl-statistics`（泊松区间被陈述，不推导）。前向：无。
**练习：** 6 到 8。推导 110,592 节点日中 419 次事件的 Garwood 区间（推导）；推导 G = 8 时副本恢复不再胜过重启的愈合时间（推导）；测量不同显著性下翻转比特的副本校验和检测延迟（测量）；测量公开轨迹中按作业大小的排队延迟（测量）；核对 q = 0.1% 不健康时 4,096 个节点的启动以 6.1 规则的概率成功（核对）；开放：一份 100,000 GPU 故障预算：选择达到 90% 有效产出的间隔、备件与校验和周期。
**作者笔记：** 本节在末尾托管作业 A6b（`sec_lm_a6b`）：6.3 与 6.4 的张量并行与流水线并行块、调度模拟器，以及不同世界大小上的 6.9 杀死并恢复（见章块）。Llama 3 表差异必须按蓝图 ch06 6.8 D1 陈述：18 个计数只在 Faulty GPU = 148 时加到 419，其份额是 35.3% 而表打印 30.1%，因此正文给出两种读法，单元使用计数。默认 `failure_rate` 来源是 Llama 3 的每 1,000 节点日 3.79（2026-10-29 决定），两个研究集群速率作为 `'rsc1'` 与 `'rsc2'`，并有一张展示全部三个的表；跨硬件世代移植的已发表速率标为投影。torchft 可选：若安装失败，本节保留推导与已提交时间线；`torchrun` 弹性标志按弹性文档。公开轨迹的许可证在撰写时核对，只采样所用字段；调度段用一句各点名成组调度与有效产出感知调度器，不再往下（练习，不是一节）。静默数据损坏引用机队规模论文与 LLM 训练论文，说明校验和抓住什么、梯度范数监视器抓住什么。导出：`d2l.failure_rate`、`d2l.replica_checksum`、`d2l.goodput_ledger(bundles) -> DataFrame`；导入 `d2l.StragglerDetector`（6.8）、`d2l.young_daly` 与 `d2l.CursorSampler`（6.9）；工件 `lm-failure-tables`（CSV，每行带来源行）、`lm-ckpt-reshard`（与 6.9 共享）、`lm-par-goodput`（由 5.8 消费）。不再教：Young–Daly（6.9）、alpha-beta 模型（第 5 章）、运行卫生（工具，链接）。细节：蓝图 ch06 6.8（D1、D6、D7、风险）与蓝图 ch05 5.6 D4。轨迹单元使用带抽取脚本的已提交样本，不是完整公开轨迹；弹性调整大小作为 6.9 杀死运行在四个秩上的重启演示，弹性启动器标志在正文中展示。
**来源：**
- 论文：[Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/abs/2410.21680)（速率、原因、被复现的投影）；[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（419 次中断表）；[MegaScale](https://arxiv.org/abs/2402.15627)（健康检查、自动恢复与热备）；[Characterization of Large Language Model Development in the Datacenter](https://arxiv.org/abs/2403.07648)（公开集群轨迹：排队、利用率、故障）；[Oobleck: Resilient Distributed Training of Large Models Using Pipeline Templates](https://arxiv.org/abs/2309.08125)（无重启重配置）；[Bamboo: Making Preemptible Instances Resilient for Affordable Training of Large DNNs](https://arxiv.org/abs/2204.12013)（可抢占训练，一句）；[Pollux: Co-adaptive Cluster Scheduling for Goodput-Optimized Deep Learning](https://arxiv.org/abs/2008.12260)（有效产出的起源）；[Silent Data Corruptions at Scale](https://arxiv.org/abs/2102.11245) 与 [Understanding Silent Data Corruption in LLM Training](https://arxiv.org/abs/2502.12340)（校验和与范数抓住什么）；[OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068)（一份公开的故障日志）。
- 代码与文档：[torchft](https://github.com/pytorch/torchft)（副本组容错）；[torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)、[elastic agent](https://docs.pytorch.org/docs/stable/elastic/agent.html) 与[错误传播](https://docs.pytorch.org/docs/stable/elastic/errors.html)（弹性世界大小与故障处理）；[AcmeTrace](https://github.com/InternLM/AcmeTrace)（公开轨迹）；[SLURM documentation](https://slurm.schedmd.com/documentation.html)（成组调度、重新入队）。
- 课程、教程与博客：Stas Bekman，[Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering)（实践中的容错）；[CMU 11-968 LLM Systems syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf)（容错讲义）；[Berkeley Scalable AI syllabus](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf)（带钉住配置与已存工件的可复现运行）。
-->
