# 规模上的检查点（Checkpoints at Scale）
:label:`sec_lm_checkpoints`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.9 Checkpoints at Scale · T3 (T1 gloo)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.8。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 检查点（checkpoint）是训练状态（training state）的一份分片（sharding）副本，其写入必须藏到训练后面，其布局必须能加载到不同数目的图形处理器（graphics processing unit, GPU）上。
**开篇：** 读者在 `sec_read_write` 中保存过状态字典（state dict），并学会了 `subsec_training_long_run` 的原子重命名（atomic rename）与恢复一致性核对。一个具体例子：Qwen3-8B 被检查点保存的状态在每参数 12 字节下约 98 GB；以 2 GB/s 同步写到共享文件系统会让训练停顿 50 秒，按每半小时保存一次，这在任何一次失败之前就是运行的百分之三。开放问题：多久保存一次，如何让一次保存几乎不花代价，以及当它由八块 GPU 写出时如何把结果加载到四块 GPU 上。
**要教的内容：**
- 检查点持有什么：fp32 主参数（master parameter）与两份 Adam 矩（每参数 12 字节，对照内存中的 16 字节）、调度器、随机数发生器（RNG）、指数移动平均（exponential moving average, EMA）、损失缩放器（loss-scaler）以及数据游标（data cursor）（4.1 的 `d2l.PackedStream.state_dict()`），从不持有梯度（gradient）或激活（activation）；分片保存，每个秩（rank）写自己的分片，副本去重，带块偏移的元数据文件，以及原子提交标记。
- 一次保存的代价：同步时，停顿是写入时间 S / (g beta_w)，共享文件系统的聚合带宽在各秩之间划分；异步时，停顿是设备到主机的暂存复制 S / (g beta_d2h)，写入在后台进行，当写入长于间隔时出现背压（backpressure）；每秩的锁页暂存内存；持久化期间测得的变慢。
- 间隔：由停顿与故障间隔得到的 Young 平方根法则、Daly 修正，以及最优的平坦性；这里故障率是参数（6.10 测量它）。
- 再分片（resharding）：以偏移处的块保存的张量（tensor），通过读取重叠块加载到任何布局；数据游标作为一个全局整数，使任何世界大小（world size）回放同一多重集的样本；加载前的校验（提交标记、分片大小、清单校验和）。
**推导：** Young–Daly 间隔（蓝图 ch06 6.8 D2）。每 tau 秒计算做一次检查点，代价 delta，重启代价 R，均值为 M 的指数故障：完成 T_s 秒工作的期望墙钟时间（wall-clock time）是 (T_s / tau) M e^{R/M} (e^{(tau + delta)/M} - 1)，其极小化点满足 e^{(tau + delta)/M}(1 - tau/M) = 1；到一阶 tau* = sqrt(2 delta M)（Young 1974），delta < 2M 时带 Daly 的高阶项；重启前的最优浪费约 sqrt(2 delta / M)。最小数值情形：delta = 60 s 且 M = 8 h 时，Young 给出 tau* 约 1,859 s，精确值 1,819 s（31 分钟间隔，浪费约 6.5%）；delta = 10 s 的异步保存给出 tau* 约 759 s，浪费约 2.6%。停顿模型 delta_sync = S / (g beta_eff) 与 delta_async = S / (g beta_d2h) 加背压被陈述，并由测量在 30% 以内核对（I/O 栈有噪声；单元打印比值）。
**笔记本：**
1. 问题：一次检查点同步与异步各花费多少训练时间，在八块 GPU 上被杀死的运行能否在四块上以相同损失（loss）与相同样本恢复？
2. 模型与数据：6.2 的 FSDP 配方下的 12 层 Qwen3-8B 宽度形状（训练状态约 42.7 GB；k = 8 时每 GPU 5.3 GB，k = 4 时 10.7 GB，因此恢复放得进 40 GB），经 `d2l.CursorSampler` 或 4.1 的流的合成词元（token）。
3. T3：`torch.distributed.checkpoint` 保存到本地 NVMe 与共享文件系统，同步与异步（带暂存的 `async_save`）；每次保存的停顿、持久化时间、持久化期间的变慢；对照带 5.4 带宽的公式；记录作为 `lm-par-ckpt` 中的 `ckpt_records.jsonl` 提交。
4. T0：`d2l.young_daly` 与 `d2l.expected_waste` 对照精确根以及 10,000 次运行的蒙特卡洛（Monte Carlo）（`d2l.simulate_run`），相差在 1% 以内；在 64 到 131,072 块 GPU 上的演算表，每个规模给出所述 M（6.10 的速率）以及两个测得的 delta。
5. 杀死：秩 3 在第 150 步被杀死；从上一检查点在四个秩上重启（`lm-ckpt-reshard`）；损失轨迹对照未中断参考，在 20 步内落在其自身散布的三倍以内；前十个全局批量的样本 id 等于参考的；规划器对 8 到 4、8 到 6 与 8 到 3 的读取次数对照重叠算术。
6. 守卫：不完整的检查点（一个分片被截断，没有提交标记）被 `d2l.validate_checkpoint` 拒绝，从不作为最新加载。
7. 缩减的 T1 配置：2 个 gloo 秩，参考模型 2.2 GB 状态，杀死一个，在 1 个上重启；同步对照异步停顿对照构建机 NVMe 测量。
8. 能经受噪声的主张：异步停顿小于同步停顿，差值为写入带宽与暂存带宽之比（一个数量级；数字被打印）；在不同世界大小上恢复精确复现样本顺序，损失落在带宽内；蒙特卡洛与闭式相差在 1% 以内。
**图：** `fig_lm_par_ckpt_layout`（八个秩写出、四个秩读取的带偏移块，重叠处着色）；`fig_lm_par_ckpt_timeline`（步时间线上的同步与异步保存：暂存、持久化、背压）；`fig_lm_par_yd`（图：两个测得 delta 下浪费对照间隔，标出 tau*）。
**重述 / 前向：** `subsec_training_long_run`（经临时文件的原子重命名、恢复一致性演练、“演练恢复”：保留并延伸到分片与异步保存）；`sec_read_write`（safetensors 与状态字典）；`sec_repro`（随机种子、确定性限度）；`subsec_mp-anatomy`（内存中 16 字节对照保存的 12 字节）；4.1 的游标；5.4 的层级带宽。前向：6.10（设定 M 的故障率）。
**练习：** 6 到 8。在 delta / M = 0.05 处推导 Daly 修正以及 Young 法则在那里的误差（推导）；推导在 g = 8 时暂存 98 GB 状态的每秩锁页主机内存（推导）；测量持久化时间对照写入线程数（测量）；测量 8 到 6 的规划器读取次数对照重叠界（测量）；核对忘记调度器状态会在恢复后改变学习率（learning rate）（核对）；开放：一种对等内存检查点，每个秩在主机内存中保留邻居的分片，及其对照文件系统路径的恢复时间。
**作者笔记：** 陷阱（蓝图 6.8）：按习惯选间隔（“每 1,000 步”）而不是由 delta 与 M 选出，以及把 delta 减半只按 1/sqrt(2) 有帮助这一事实；把异步保存算成免费（暂存会阻塞，持久化争夺带宽）；没有原子提交的目录，于是部分保存被当作最新捡起；世界大小不同时恢复用每秩数据游标（重复或跳过样本）；忘记优化器（optimizer）、调度器、RNG、EMA 与损失缩放器状态；集合通信超时短到能在一次缓慢但合法的保存期间杀死运行；页缓存让一次保存在尚未持久之前就“完成”（给 `fsync` 计时）。钉住版本上的 API 名：`save`、`load`、返回带 `staging_completion` 与 `upload_completion` 的 `AsyncSaveResponse` 的 `async_save`、`FileSystemWriter`、`DefaultStager`、`Stateful`、`get_state_dict`、`set_state_dict`；漂移是风险（退路：我们自己的基于线程的写入器，带同一停顿测量）。SLURM 上的杀死注入可能留下僵尸；`launch` 清理进程组，重启使用一次新的启动。再分片之后的相等是非逐位的；带宽是参考散布的三倍。对照 `01_interfaces.md` 的接口放置：`ckpt_records.jsonl` 与 `d2l.ckpt_stall` 属于本节与 `lm-par-ckpt`；`d2l.young_daly`、`d2l.expected_waste`、`d2l.simulate_run`、`d2l.CursorSampler`、`d2l.validate_checkpoint` 在这里导出；`d2l.failure_rate` 留在 6.10，在这里是参数。不再教：超出一段的原子重命名与恢复一致性、safetensors。细节：蓝图 ch06 6.8（D2 到 D4、12 层形状与内存算术、风险）以及蓝图 ch05 5.3 D4（停顿模型）。对象存储目标是可选的第三个目的地，从已提交日志展示。
**来源：**
- 论文：[ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development](https://arxiv.org/abs/2407.20143)（生产中的分片、异步与再分片检查点）；[DataStates-LLM: Lazy Asynchronous Checkpointing for Large Language Models](https://arxiv.org/abs/2406.10707)（暂存与惰性持久化）；[Check-N-Run: A Checkpointing System for Training Deep Learning Recommendation Models](https://arxiv.org/abs/2010.08679)（差分与量化检查点，一句）；[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（规模上的检查点存储）；Young，“A First Order Approximation to the Optimum Checkpoint Interval”（CACM 1974）与 Daly，“A Higher Order Estimate of the Optimum Checkpoint Interval for Restart Dumps”（FGCS 2006；[DOI](https://doi.org/10.1016/j.future.2004.11.016)）（间隔）。
- 代码与文档：[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)（`save`、`load`、`async_save`、规划器）；[DCP recipe](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)（再分片走查）；[TorchTitan](https://github.com/pytorch/torchtitan)（生产训练器中的检查点）；[3FS](https://github.com/deepseek-ai/3FS)（为检查点突发而建的文件系统）。
- 课程、教程与博客：Stas Bekman，[Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering)（检查点与存储实践）；[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（检查点在一次运行中的位置）；[CMU 11-968 LLM Systems syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf)（容错讲义）。
-->
