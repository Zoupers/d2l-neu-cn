# 流水线并行（Pipeline Parallelism）
:label:`sec_lm_pipeline_parallel`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.4 Pipeline Parallelism · T3 (T0 simulator; T1 gloo)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.4。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 一条流水线的代价是它的气泡（bubble），每一种调度都以激活（activation）内存或拆开的反向传播（backward pass）为代价缩小气泡。
**开篇：** 读者在 `sec_multi_gpu` 的流水线练习中把一个模型（model）拆成两半，并数过越过切口的字节。一个具体例子：四个阶段与一个批量（batch），每一时刻有三块图形处理器（graphics processing unit, GPU）空闲；八个微批量（microbatch）填上空隙，但仍有一台设备在其他设备预热与排空时等待。开放问题：气泡能有多小，每一种调度在等待时内存里持有什么，以及气泡能否到达零。
**要教的内容：**
- 阶段、微批量、填充与排空；GPipe（全部前向传播（forward pass），然后全部反向）与 1F1B（p-s-1 次前向的预热，然后交替），它们共享同一气泡而激活驻留不同；两端阶段上的嵌入（embedding）与头以及它们造成的不平衡。
- 交错阶段（每设备 v 块）以及气泡除以 v、消息乘以 v；Llama 3 去掉可整除约束的灵活分组。
- 把反向拆成输入梯度（gradient）与权重（weight）梯度两半（零气泡），并在空闲槽运行权重半；一段双向调度（DualPipe）；各自在内存与权重版本簿记上需要什么。
- 带每阶段代价的调度模拟器（`d2l.PipelineSim`）以及由 `isend` 与 `irecv` 构成的执行器（`d2l.PipelineRunner`），每个微批量的损失（loss）被缩放，使累积梯度等于全批量梯度，包括不相等的最后一个微批量。
**推导：** 气泡份额（蓝图 ch06 6.4 D1、D4）。以 p 个阶段、m 个微批量以及相等的每阶段前向时间 F 与反向时间 B，GPipe 与 1F1B 的完工时间（makespan）是 (m + p - 1)(F + B)，每设备空闲时间 (p - 1)(F + B)，空闲份额 (p - 1)/(m + p - 1)；1F1B 在阶段 s 上至多持有 p - s 个微批量的激活，对照 GPipe 的 m。最小数值情形：p = 4、m = 8 给出 3/11，模拟器在单位代价下对 (4, 8)、(4, 16)、(8, 16) 的完工时间是 33、57 与 69。反向拆成 B = B_i + W 且 W 在空闲槽运行时，单位代价情形下气泡降到 (p - 1)(F + B_i - W)，在 F = B_i = W = 1 时即 (p - 1) 对照 3(p - 1)；在那些情形之外模拟器是权威，表达式是下包络。
**笔记本：**
1. 问题：调度模拟器是否在 10% 以内预测 Qwen3-8B 四阶段运行在 GPipe、1F1B、交错与零气泡调度下的步时与峰值激活内存？
2. T0：四种策略的 `d2l.pipeline_schedule(policy, p, m, v)`；模拟器的完工时间、气泡与每阶段峰值对照闭式（单位代价下精确）；甘特图。
3. float64 预言机（oracle）：4 个 gloo 秩（rank）上带 GPipe 与 1F1B 的 `PipelineRunner` 对照全批量参考，损失与每一个梯度在 1e-9 以内，包括不相等的最后一个微批量；`CommCounter` 字节等于每个内部阶段 2 m b s d e。
4. 节点上的校准：Qwen3-8B 的 9 层阶段的每阶段 F、B_i 与 W（提交到 `lm-pp-calibration`）；`d2l.balance_stages` 对照头阶段的朴素 9/9/9/9 拆分。
5. T3：带 `ScheduleGPipe`、`Schedule1F1B`、`ScheduleInterleaved1F1B` 与零气泡调度的 `torch.distributed.pipelining`，m 取 {4, 8, 16}；由 `rank_log` 得到的测得每秩时间线；气泡与峰值内存对照模拟器。
6. 缩减的 T1 配置：4 个 gloo 秩，带睡眠校准的阶段代价（F = 20 ms，B = 40 ms）做计时核对，以及 4 层 float64 堆叠做数值核对。
7. 能经受噪声的主张：每个 m 下测得气泡在模拟器的 10% 以内；GPipe 的峰值激活内存按预测因子超过 1F1B；修整后的划分按校准所预测的量降低最慢阶段的时间。
**图：** `fig_lm_par_pp_gantt`（四个阶段上的三种调度，气泡着色）；`fig_lm_par_pp_memory`（GPipe 与 1F1B 每阶段在飞的激活）；`fig_lm_par_pp_bubble`（图：四种调度的气泡对照 m，预测与测得）。
**重述 / 前向：** `sec_multi_gpu` 的两阶段练习与 `fig_splitting`（用一段回顾）；`subsec_mp-checkpointing`（激活内存与重计算）；`sec_gpt`（块作为阶段）；6.3 用于张量并行（tensor parallelism, TP）对照流水线并行（PP）比较的比值。前向：6.7。
**练习：** 6 到 8。推导 36 层在 4 个阶段上、嵌入与头在两端阶段时的阶段均衡（推导）；推导 v = 2 时间错调度的气泡及其消息计数（推导）；测量 1F1B 下每阶段激活内存对照公式（测量）；测量时间线的钩子（hook）开销并减去它（测量）；核对零气泡表达式对 (F, B_i, W) = (1, 1.2, 0.8) 失败，并读模拟器的调度说明为何（核对）；开放：模拟器中的双向调度及其内存。
**作者笔记：** 陷阱（蓝图 6.4）：“1F1B 的气泡小于 GPipe”是假的，它有同一气泡与更少内存；每阶段相等层数使头阶段成为瓶颈；m 小于 p 让设备空着，m 远更大增加每微批量开销；完全分片的数据并行（Fully Sharded Data Parallelism, FSDP）每微批量重新收集参数（parameter）；把优化器（optimizer）步或数据加载算进气泡测量；F 小时忽略边界延迟；跨不相等微批量的损失归一化。风险：`torch.distributed.pipelining` 调度名跨版本变化（钉住并重新核验；退路：库中的 GPipe、1F1B 与交错，其余来自模拟器）；40 GB 上阶段内存紧（退路序列 2,048）；库提供 `ScheduleZBVZeroBubble` 与 `ScheduleInterleavedZeroBubble` 而不是字面 ZB-H1，因此笔记本在表中把名字映射到策略；CUDA 事件钩子每次动作增加微秒，校准减去它们；`d2l.GPT` 绑定其嵌入与头，因此 float64 测试从 `d2l.TransformerBlock` 构建未绑定堆叠。导出：`d2l.pipeline_schedule`、`d2l.PipelineSim`、`d2l.plot_gantt`、`d2l.PipelineRunner`、`d2l.balance_stages`、`d2l.pp_costs`；工件 `lm-pp-calibration`。A6b 任务 4 到 6 从本节搭脚手架。细节：蓝图 ch06 6.4（D1 到 D6、策略、风险）。DualPipe 被描述而不被模拟；模拟器的双向变体是开放练习。
**来源：**
- 论文：[GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965)（微批量与气泡）；[PipeDream: Fast and Efficient Pipeline Parallel DNN Training](https://arxiv.org/abs/1806.03377)（1F1B 的起源与权重版本）；[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)（交错阶段）；[Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241)（拆开的反向）；[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（训练系统中的 DualPipe）；[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（灵活分组与阶段修整）。
- 代码与文档：[torch.distributed.pipelining](https://docs.pytorch.org/docs/stable/distributed.pipelining.html)（阶段与调度）；[DualPipe](https://github.com/deepseek-ai/DualPipe)（双向参考）。
- 课程、教程与博客：[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（调度图）；[Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)（PP 旋钮）。
-->
