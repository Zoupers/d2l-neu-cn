# 超越单节点的并行（Parallelism Beyond One Node）
:label:`chap_lm_parallelism`

读者在 :numref:`sec_multi_gpu_concise` 中于四块图形处理器（graphics processing unit, GPU）上跑过分布式数据并行（Distributed Data Parallel, DDP），并在 :numref:`sec_sharding` 中于两块 GPU 上跑过一次完全分片的数据并行（Fully Sharded Data Parallelism, FSDP）；一个 8B 模型的 128 GB 训练状态（training state）放不进任何一张卡，因此状态被切开，各片必须跨机器交谈数周，而硬件在它们脚下失效。

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“Chapter 6 Parallelism Beyond One Node”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md。
计划是规格说明，不是书的正文；本章写完后，这条注释会被替换。

**标签：** `chap_lm_parallelism` · 10 节 · T3 到 T4（每一节都有 T0 或 T1 路径）。
**钩子：** 读者在 `sec_multi_gpu_concise` 中于四块 GPU 上跑过 DDP，并在 `sec_sharding` 中于两块 GPU 上跑过一次 FSDP；一个 8B 模型的 128 GB 训练状态放不进任何一张卡，因此状态被切开，各片必须跨机器交谈数周，而硬件在它们脚下失效。
**路线：** 一项作业如何在两台机器上启动，挂起（hang）时又是什么样子（6.1）？不同机器上的秩（rank）如何共享一份分片（sharding）状态，并把全收集（all-gather）藏到计算后面（6.2）？把一个权重（weight）矩阵拆到多块 GPU 上，每一层花费什么（6.3）？流水线有多少在空转，什么能缩小气泡（bubble）（6.4）？一条序列的注意力（attention）如何拆到多块 GPU 上而不改变答案（6.5）？路由偏斜时，一个远端专家（expert）花费什么（6.6）？十六块 GPU 的哪一种布局最快，代价模型（cost model）能否在它们运行之前排出次序（6.7）？一次比预测更慢的运行里，缺失的时间去了哪里（6.8）？一次运行应当多久保存一次、保存得多便宜，又如何在不同硬件上恢复（6.9）？在数千块 GPU 上什么会失败，一次运行如何挺过去，一个集群小时里有多大份额变成训练（6.10）？
**范围之外：** 手写数据并行（data parallelism）、环形全归约（ring all-reduce）、alpha-beta 模型、DDP 分桶（bucketing）、ZeRO 阶段表以及 FSDP 生命周期图由 `sec_multi_gpu`、`sec_multi_gpu_concise` 与 `sec_sharding` 拥有；屋顶线（roofline）与性能分析器基础由 `sec_perf_model` 拥有；激活检查点（activation checkpointing）与每参数 16 字节预算由 `sec_memory_precision` 拥有；路由与均衡由 `sec_moe` 拥有；在线 softmax 由 `sec_attention-at-scale` 拥有；缩放阶梯、库图景与运行卫生由 `sec_training_systems` 拥有（链接）。硬件数字来自 `chap_lm_hardware`；计算核（kernel）是 5.2 与 12.2；跨节点服务是 13.7 与 13.8；节点规模的微调（fine-tuning）是 7.6；强化学习训练系统是 8.5；损失尖峰诊断是 4.2。
**作者笔记：** 运行形状：每一个推导与 T3 运行用 Qwen3-8B（36 层，d = 4,096，32 个查询头与 8 个键值头，头维 128，前馈网络 12,288，未绑定的头），随机初始化；专家并行（expert parallelism）性能分析用 Qwen3-30B-A3B，训练用同一家族的一个 17 亿参数混合（点名为本书自己的配置）；`d2l.TransformerBlock` 在 CPU 上以 float64 堆叠，作为正确性预言机（oracle）；4.2 的参考模型用于 T1 缩减。共享工件：`lm-launch-<tag>` 包（6.1）、`lm-pp-calibration`（6.4）、`lm-qwen3-30b-a3b-expert-load`（6.6，由 14.2 复用）、`lm-matmul-eff` 与 `lm-mfu-table`（6.7，由 5.8 消费）、`lm-par-traces`（6.8）、带 `ckpt_records.jsonl` 的 `lm-par-ckpt`（6.9）、`lm-failure-tables`、`lm-ckpt-reshard` 与 `lm-par-goodput`（6.10）。别处消费的导出：`d2l.launch`、`d2l.init_dist`、`d2l.rank_log`、`d2l.CommCounter`、`d2l.comm_events`（6.1；第 4、5、7、8、9、13 章），`d2l.fsdp_wrap`、`d2l.fsdp_train_step`、`d2l.exposed_comm`（6.2；7.6、8.5），`d2l.a2a_bytes`（6.6；13.7、14.2），`d2l.trace_breakdown`、`d2l.StragglerDetector`（6.8），`d2l.young_daly`、`d2l.ckpt_stall`、`d2l.CursorSampler`、`d2l.validate_checkpoint`（6.9），`d2l.failure_rate`、`d2l.replica_checksum`（6.10；5.8 读取有效产出（goodput））。从第 5 章导入、从不重新定义：`d2l.fit_alpha_beta`（5.4），`d2l.coll_time`、`d2l.parse_nccl_tests`、`d2l.nccl_busbw_factor`（5.5），`d2l.axis_ratio`（5.6），`d2l.ring_allreduce_time`、`d2l.hier_allreduce_time`、`d2l.a2a_inter_node_time`（5.7），以及 `lm-hw-node-p2p` 与 `lm-hw-cluster-nccl` 的 `alpha_beta.json` 摘要；每一节的一阶比值在其极限下都化到 `d2l.axis_ratio`，笔记本断言这一点。本章约定（蓝图 ch06 “Common conventions”）：每一个 `*_costs(shape, par, ...)` 按 GPU 按步返回 `{'comm', 'mem', 'flops'}`；每一节打印一张预测对照测量表；节点的互连在读到 `topo.txt` 之前未知，因此预测带着 NVSwitch 行与 PCIe 对行，已提交的 `topo.txt` 决定报告哪一行；构建机不跑多 GPU 实验，因此 T1 缩减用 gloo CPU 秩、float64、一块 GPU，或 T2 对；`torch==2.15.0` 以及 `fully_shard`、`parallelize_module`、`context_parallel`、`torch.distributed.pipelining`、`torch.distributed.checkpoint` 与飞行记录器（flight recorder）的 API 名已对照 2.15 文档核对。本章托管作业 A6b（`sec_lm_a6b`，托管在 6.10 末尾；张量并行与流水线并行块对照一块 GPU 核验，调度模拟器与测得气泡相差在 10% 以内，以及在不同世界大小（world size）上的杀死并恢复；蓝图 ch06 A6 是其规格加上 6.9 的任务；T1 在 2 到 4 个 gloo 秩上、10 分钟以内）。计算：T2 到 T4 的目标加速器是 A100（不假定有 H100）；构建顺序是先 T0 与 T1 节，再 T2 与 T3（6.2 到 6.6，6.8 到 6.10），最后 T4（6.1、6.7 以及 6.10 的 T4 日志）；每次发布约 105 GPU 小时的 T3 与 T4 运行（6.1 16，6.2 12，6.3 8，6.4 8，6.5 12，6.6 12，6.7 15 核心，6.8 6，6.9 8，6.10 8），外加可选的 4 节点与 EP = 16 遍；构建回放已提交的包。跨章一致性：512 x 4,096 词元（token）的全局批量只属于 6.7，其余各节使用按节点、按其所测数量定大小的批量并如此说明；模型浮点运算利用率（model FLOPs utilization, MFU）遵循 4.2 的约定，笔记本在旁边打印 TorchTitan 的约定；世界大小改变之后的相等是非逐位的，带宽是参考运行自身散布的三倍；5.8 从 6.10 读取有效产出，从 6.7 读取 MFU；13.7 从 6.6 读取 `a2a_bytes`；7.6 用 6.2 的 `fsdp_wrap` 包装 LoRA 模型。
**教学来源：**
- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（Hugging Face，nanotron）：在多达 512 块 GPU 上、数千种配置的测得内存与吞吐量；6.7 的定性地面真值，以及 6.2 到 6.6 的视觉词汇。
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) 及其[训练](https://jax-ml.github.io/scaling-book/training/)与[分片](https://jax-ml.github.io/scaling-book/sharding/)各章：按集合通信（collective）的解析处理；JAX 分片记号译成 DTensor 放置。
- [Stanford CS336](https://cs336.stanford.edu/) 与[作业 2](https://github.com/stanford-cs336/assignment2-systems)：数据并行与优化器分片练习，是 6.2 从零分片之前的一步。
- [CMU 11-968 LLM Systems syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf) 与 [CMU 11-868 LLM Systems, Spring 2026](https://llmsystem.github.io/llmsystem2026spring/)：分布式训练（DDP、GPipe、Megatron、ZeRO）与容错的讲义顺序。
- [Berkeley Scalable AI, Spring 2026 syllabus](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf)：其第一次作业是每组在一台 8x H100 节点上做并行，即 T3 模式。
- [Megatron Core developer guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)：TP、SP、PP、CP 与 EP 旋钮以及分布式优化器的参考。
- [TorchTitan](https://github.com/pytorch/torchtitan) 及其[调试笔记](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md)：每一次库级运行所用的 PyTorch 原生组合（6.2、6.5 到 6.8）。
- [PyTorch distributed documentation](https://docs.pytorch.org/docs/stable/distributed.html)、[torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) 与[飞行记录器教程](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)：钉住版本上的 API 参考。
- Stas Bekman，[Machine Learning Engineering Open Book, debugging chapters](https://github.com/stas00/ml-engineering/tree/master/debug)：挂起、NCCL 变量、SLURM 实践（6.1、6.8）。
- [Holistic Trace Analysis](https://github.com/facebookresearch/HolisticTraceAnalysis) 及其[文档](https://hta.readthedocs.io/)：6.8 重新实现并对照测试的轨迹分解方法。
- [torchft](https://github.com/pytorch/torchft)：副本级容错（6.10）。
**延伸阅读：** 无。
-->

```toc
:maxdepth: 2

multinode-jobs
fsdp
tensor-parallel
pipeline-parallel
context-parallel
expert-parallel
composing-parallelism
distributed-profiling
checkpoints
long-runs
```
