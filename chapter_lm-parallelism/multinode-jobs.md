# 多节点作业与挂起诊断（Multi-Node Jobs and Hang Diagnosis）
:label:`sec_lm_multinode_jobs`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.1 Multi-Node Jobs and Hang Diagnosis · T4 (T0 loopback)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.1。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 跨机器的一项作业是一组进程，它们必须在自己的秩（rank）、自己的组以及每一次集合通信（collective）的顺序上达成一致，而当它们不一致时，作业挂起（hang）而不是失败。
**开篇：** 读者在 `sec_multi_gpu_concise` 中启动过 `torchrun --standalone` 旁路脚本，并在其练习中读过 `NCCL_DEBUG=INFO`。一个具体例子：同一脚本在两台节点各自用 `--standalone` 启动，跑两个彼此独立、永远找不到对方的四秩作业，而一个秩上集合通信顺序的一行改动会把全部八个冻结到超时长度。开放问题：秩必须在什么上达成一致，如何启动它们使它们如此，以及当它们没有时如何读一项冻结作业的状态。
**要教的内容：**
- 会合（rendezvous）：每节点的 `torchrun --nnodes --node_rank --rdzv_backend --rdzv_endpoint`，SLURM 的 `srun` 与 `sbatch` 等价物，以及 `d2l.launch(script, nodes, gpus_per_node, **env)`，它以 `torchrun`、SLURM、`ssh` 或回环（loopback）模式提交一份 `%%writefile` 脚本，并把每秩日志收集进一个包；秩、本地秩（local rank）、世界大小（world size）、节点秩（node rank），以及进程组的后端。
- 设备网格（device mesh）：命名轴上的 `init_device_mesh`、连续性（沿一轴的组位于一个节点内当且仅当其步幅乘其大小至多为每节点图形处理器（graphics processing unit, GPU）数）、作为后续各节在其上分片（sharding）的对象的网格。
- 日志：带墙钟与单调时钟的秩标记 JSON 行、由同步事件得到的跨节点时钟对齐，以及作为作业是否如启动器（launcher）所说的第一项检查的收集主机名。
- 挂起：集合通信在一个通信子（communicator）上按序号匹配，因此交换的调用点在形状一致时组合错误的张量（tensor），否则挂起或出错；超时、`TORCH_NCCL_ASYNC_ERROR_HANDLING`、飞行记录器（flight recorder）对每秩在飞集合通信的转储，以及阅读其输出以点名秩与调用点；作为传输检查的 `NCCL_DEBUG=INFO` 头（NVLink、共享内存、InfiniBand、套接字）。
**推导：** 按序号匹配（蓝图 ch06 6.1 D1）：在一个通信子上，每个秩发出的第 i 次集合通信与每一个其他秩发出的第 i 次匹配，与调用点无关，因此结果是静默损坏当且仅当 (op, count, dtype) 序列一致而缓冲的含义不同，否则是挂起或错误。最小数值情形：两个秩，秩 0 发出 all-reduce(A = 1) 然后 all-reduce(B = 10)，秩 1 相反；两者都完成，秩 0 的 “A” 回来是 11。第二陈述，在一个单元中核对：N 个节点上每次启动、每个节点以概率 q 不健康，以概率 (1 - q)^N 成功，一项作业到第一次失败的时间按 1 / (N r_node) 缩放（D2；6.10 重新拟合速率）。
**笔记本：**
1. 问题：同一数据并行（data parallelism）作业在一台节点与两台节点上是否以第 5 章 alpha-beta 拟合所预测的步时运行，故意不匹配的集合通信顺序能否仅从飞行记录器诊断？
2. 模型与数据：分布式数据并行（Distributed Data Parallel, DDP）下参考模型的形状，合成词元（token），每 GPU 16k 词元；8 个与 16 个秩上的步时对照来自 `d2l.coll_time` 与 `lm-hw-cluster-nccl` 跨节点拟合的预测（若那里缺一类链路，笔记本测量六点扫描，用 `d2l.fit_alpha_beta` 拟合，把结果留在其包内，并不登记新键）。
3. 用 `d2l.launch` 先在一台节点、再在两台节点上启动；读包：主机名、世界大小、来自 `NCCL_DEBUG=INFO` 头的传输、每秩步时。
4. 网格单元：构建一个 (2, 8) 与一个 (4, 4) 网格，对照收集的主机名断言组成员关系，展示第一轴是节点内的反例。
5. 挂起：两个脚本化顺序不匹配，一个形状相等（静默损坏，输出与手算值比较），一个计数不等（由 60 s 超时界定的挂起）；转储飞行记录器，解析它，点名秩与行。
6. 缩减的 T1 配置：`mode='loopback'`，两个各两个 CPU 秩、带 gloo 的“节点”；仅 NCCL 的单元（飞行记录器、传输解析）回放已提交转储并如此说明。
7. 能经受噪声的主张：两节点步时等于一节点时间加上预测的暴露跨节点项，在 15% 以内；飞行记录器在两个脚本化情形中点名肇事秩与调用点；损坏值精确等于手算。
**图：** `fig_lm_par_rendezvous`（两台节点、一个会合端点、秩与本地秩、网格轴）；`fig_lm_par_hang_timeline`（八个秩的集合通信序列，不匹配的索引被高亮，旁边是飞行记录器转储）；`fig_lm_par_two_node_step`（图：8 与 16 个秩上的步时对照预测）。
**重述 / 前向：** `sec_multi_gpu_concise`（`torchrun --standalone` 旁路惯用法与每秩结果文件被保留并推广；DDP 不再教）；`eq_ring_traffic` 与 `eq_dp_cost`（各一句）；`tab_collectives`；`subsec_hw-interconnects`（构建机没有对等访问；其传输行是对照）；`sec_repro`（每秩随机种子）。前向：6.2。
**练习：** 6 到 8。推导网格连续性条件并把它用于一个 (2, 2, 4) 网格（推导）；推导 q = 0.1% 时 2,048 个节点的启动成功概率（推导）；测量 1 台与 2 台节点上从启动到第一次集合通信的时间，并把它归因于会合、NCCL 初始化与第一次全归约（all-reduce）（测量）；由同步事件测量节点之间的时钟偏移及其在一小时内的漂移（测量）；通过只从秩 0 写脚本并在别处读取，核对共享文件系统是共享的（核对）；开放：从 8 个秩写出的包在 16 个秩上恢复一项作业（6.9 的方法，在它被教之前，作为带 6.9 答案的预览练习）。
**作者笔记：** 陷阱（蓝图 6.1）：多节点作业的每台节点上 `--standalone` 是开篇症状；“挂起是慢网络”在飞行记录器另有说法之前是错的；相等形状藏起顺序缺陷；从一个已经持有 GPU 内存的计算核（kernel）启动一次启动；时钟偏斜被读成落后；一个并不共享的共享文件系统；生产中留下 `NCCL_DEBUG=INFO`；不检查世界大小与传输的 `ok=True`。环境变量名漂移（`TORCH_NCCL_DEBUG_INFO_TEMP_FILE` 对照 `TORCH_FR_DUMP_TEMP_FILE`），因此 `launch` 把两者都留在版本检查后面，并在 T2 对上测试。失败启动之后的僵尸秩毒害共享节点上的下一次运行；`launch` 杀死进程组并检查 GPU 所有权，正文说明集群收尾脚本才是真正的修复。飞行记录器仅 NCCL，因此 T1 回放已提交转储，笔记本陈述这一点。不要重教 DDP、分桶、环、alpha-beta 模型或缩放阶梯（`sec_training_systems` 与 `fig_tools_training_ladder` 被链接）。导出：`d2l.launch`、`d2l.LaunchResult`（`.logs(align=True)`、`.rank0_stdout()`、`.nccl_info()`、`.raise_for_status()`）、`d2l.init_dist`、`d2l.rank_log`、`d2l.read_rank_logs`、`d2l.CommCounter`（线上字节因子如 nccl-tests）、`d2l.comm_events`（读取性能分析器轨迹的 `record_param_comms` 事件；库代码的计数器）、`d2l.parse_nccl_info`；工件 `lm-launch-<tag>`（秩日志、NCCL 头、飞行记录器转储、sbatch 脚本、`meta.json`）。细节：蓝图 ch06 6.1（启动契约、包格式、D1 到 D3、陷阱、风险）。`launch` 在第一次发布中支持 `ssh` 模式（它是没有 SLURM 的集群的退路）；这里的 DDP 基线是参考模型，因为一步必须在每 GPU 16k 词元下放入 20 GB。
**来源：**
- 论文：[PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704)（进程组以及启动器所服务的 DDP 设计）；[MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://arxiv.org/abs/2402.15627)（规模上的启动、健康检查与挂起诊断）；[Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/abs/2410.21680)（D2 背后的每节点速率）。
- 代码与文档：[torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)（会合标志）与 [elastic agent](https://docs.pytorch.org/docs/stable/elastic/agent.html)；[DeviceMesh tutorial](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html)；[flight recorder tutorial](https://docs.pytorch.org/tutorials/prototype/flight_recorder_tutorial.html)；[NCCL environment variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) 与 [communicators](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)；[SLURM documentation](https://slurm.schedmd.com/documentation.html)；[TorchTitan debugging notes](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md)。
- 课程、教程与博客：Stas Bekman，[Machine Learning Engineering: debugging](https://github.com/stas00/ml-engineering/tree/master/debug)（挂起与 NCCL 变量）；[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（多节点图景）；[CMU 11-968 LLM Systems syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf)。
-->
