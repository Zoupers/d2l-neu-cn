# 规模上的分片数据并行（Sharded Data Parallelism at Scale）
:label:`sec_lm_fsdp`

<!-- 作者简报，逐字复制自语言模型部分计划
（docs/llm/language_models_part_plan.md，“6.2 Sharded Data Parallelism at Scale · T3 (T1 gloo; T2 pair)”）。
蓝图：docs/llm/blueprints/ch06_parallelism.md section 6.2。
计划是规格说明，不是书的正文；本节写完后，这条注释会被替换。

**想法：** 完全分片的数据并行（Fully Sharded Data Parallelism, FSDP）把每一个参数（parameter）、梯度（gradient）与优化器（optimizer）矩留在一处，并在每一层运行之前收集该层的权重（weight），因此每块图形处理器（graphics processing unit, GPU）的内存随世界大小（world size）下降，而收集必须藏到上一层的计算后面。
**开篇：** 读者在 `tab_mgp-zero` 中推导了 ZeRO 阶段，在 `fig_fsdp_lifecycle` 中看见了 FSDP 生命周期，并在 `sec_sharding` 中于两块 GPU 上跑过一次 FSDP。一个具体例子：八个秩（rank）各自持有 Qwen3-8B 的 131 GB 训练状态的八分之一，并在计算一个块之前收集该块 386 MB 的 bf16 权重；下一次收集是否藏到这一块的计算后面，取决于每 GPU 词元（token）数与链路。开放问题：每 GPU 峰值内存逐项是什么，以及在每 GPU 何种词元计数下通信变得暴露。
**要教的内容：**
- `fully_shard` 生命周期作为每块的状态序列（分片的 fp32 参数、收集的 bf16 权重、本地梯度、归约散射（reduce-scatter）的 fp32 梯度分片、分片的优化器步），每组一块，根组的例外（默认前向之后不再分片），混合精度（mixed precision）策略（参数 bf16，归约 fp32）。
- 旋钮：包装粒度（一块、若干块、整个模型）、前向与反向预取、`reshard_after_forward`、CPU 卸载（offload）、无同步的梯度累积（gradient accumulation）、分片上的全局范数裁剪。
- 从零实现的扁平参数分片层（`d2l.FSDPLite`，二十行一组的单元里约 110 行），在 CPU 上以 float64 精确复现库的字节，以及作为一次调用的生产配方 `d2l.fsdp_wrap`。
- 每步内存与字节作为带项的公式，对照分配器以及对照计数的集合通信（collective）字节核对；收集开始藏起来的临界词元计数 T*，以及它为何不依赖模型大小。
**推导：** 每 GPU 峰值内存与临界词元计数（蓝图 ch06 6.2 D1、D2）。峰值内存约 16P/k（状态）加上 (u_f + u_b) P_L（瞬时未分片层，带预取的前向中 u_f = 4，反向中 u_b 至多 14）加上根组的 bf16 权重与归约缓冲加上激活（activation）与 logit；每 GPU 每步字节是 ((k-1)/k) (b_p P [1 + reshard] + b_r P)，对带再分片的 bf16 收集与 fp32 归约即 8P (k-1)/k。块 l+1 的全收集（all-gather）藏到块 l 后面当且仅当 T >= T_f* = eta F b_p (k-1) / (2 (1 + eps_a) beta k)，eps_a 是注意力（attention）份额；T* 不依赖 P 或 L。最小数值情形：k = 8 的 Qwen3-8B 给出每 GPU 16 x 8.19e9 / 8 = 16.4 GB 状态，在 eta F = 200 TFLOP/s 与 NVSwitch 行的 beta 下，前向阈值是每 GPU 数千词元（单元为 `topo.txt` 的两行都打印数字）。
**笔记本：**
1. 问题：一台 8x A100 节点上 `fully_shard` 下 Qwen3-8B 的峰值内存与步时是否遵循逐项预测，包装与预取旋钮是否按阈值所预测的方式移动暴露通信？
2. 模型与数据：元设备上随机初始化的 Qwen3-8B（`to_empty`，然后 `reset_parameters`），扫描用合成词元，一次损失下降健全运行经 `d2l.PackedStream` 用 200 步 FineWeb-Edu 切片；每一次运行都用分块交叉熵（8,192 词元下未分块的 12.4 GB logit 放不进 40 GB）。
3. float64 预言机（oracle）：2 到 4 个 gloo 秩上的 `FSDPLite` 对照单进程，在参数、梯度与更新上；`CommCounter` 字节精确等于公式。
4. 节点上的扫描：包装（一块、两块、四块、整个模型）、预取开与关、`reshard_after_forward`、每 GPU 词元在 {1/4, 1/2, 1, 2, 4} x T*，四舍五入到 1,024 的倍数并封顶 16,384；每种配置的 `max_memory_allocated`、`max_memory_reserved`、步时，以及性能分析器轨迹上由 `d2l.exposed_comm` 得到的暴露份额；`comm_events` 字节对照公式。
5. 预测表：每一内存项对照快照（假设：总计在 10% 以内；更大的偏差用 `torch.cuda.memory._dump_snapshot` 分解并点名该项）；暴露份额对照每 GPU 词元的阶跃函数。
6. 缩减的 T1 配置：`FSDPLite`，以及若构建镜像支持 gloo，则 2 到 4 个 CPU 秩上 float64 的 `fully_shard`，带隐藏大小 64 的 4 块 `d2l.GPT`；T2 对上的两 GPU `fully_shard` 核对。
7. 能经受噪声的主张：峰值内存在各项之和的 10% 以内；整模型包装暴露收集，带预取的每块包装在 T* 以上把它们藏起来；`comm_events` 字节在公式的 2% 以内。
**图：** `fig_lm_par_fsdp_timeline`（每块一步的阶段：收集、计算、归约散射，带预取重叠）；`fig_lm_par_fsdp_mem`（图：按项与按包装的内存）；`fig_lm_par_fsdp_exposed`（图：暴露份额对照每 GPU 词元，带预测阈值）。
**重述 / 前向：** `tab_mgp-zero` 与带 `fig_fsdp_lifecycle` 的 `subsec_mgp-fsdp`（阶段与生命周期图，用一段回顾）；`subsec_mp-anatomy`（每参数 16 字节）与 `subsec_mp-measuring`（分配轨迹惯用法）；`subsec_adamw-memory`；`eq_ring_traffic`；`sec_training_systems`（库图景，链接）。前向：6.7（组合代价模型消费 `fsdp_costs`）。
**练习：** 6 到 8。推导 k = 64 时 Qwen3-8B 的 ZeRO-2 对照 ZeRO-3 内存（推导）；推导 PCIe 对行与一条跨节点链路的 T*（推导）；在每种包装的每组字节下测量全收集带宽，对照 90% 消息大小 9 alpha beta（测量）；测量关闭同步的梯度累积对峰值内存做什么（测量）；通过读快照核对根组的权重在前向中保持收集（核对）；开放：分层分片（节点内分片，跨节点复制）及其对照跨两节点扁平分片的字节。
**作者笔记：** 陷阱（蓝图 6.2）：“16P/k 就是内存”省略瞬时层、根组、logit 以及分配器之外的内存（NCCL 缓冲、CUDA 上下文）；只包装根给出一个巨大的组且没有重叠；没有重新初始化的 `to_empty`；每一块上的 `reshard_after_forward=False` 在前向中挫败分片；关闭同步的梯度累积保留全尺寸未分片梯度；没有配对比较的步时；扁平分片内对归一化权重的权重衰减（weight decay）。风险：构建镜像中 gloo 上的 `fully_shard` 可能不受支持（T1 只跑 `FSDPLite` 并回放包）；Hugging Face 元设备初始化跨版本不同（改为按 1.2 的 `d2l.Qwen3GPT(**d2l.qwen3_gpt_kwargs(cfg))` 构建模型）；40 GB 上没有余量（整表退路为每 GPU 4,096 词元）；分配器碎片改变 `reserved` 但不改变 `allocated`，两者都报告；A100 没有 FP8 也没有 FlashAttention-3，因此 SDPA 的 flash 后端是注意力，TorchTitan 中任何 FP8 都关闭。导出：`d2l.ModelShape`（带 `from_hf` 以及 4.2 的 `flops_per_token` 与 `mfu` 所读的 HF 命名别名）、`d2l.fsdp_costs`、`d2l.fsdp_wrap`、`d2l.fsdp_train_step`、`d2l.FSDPLite`、`d2l.exposed_comm`、`d2l.saved_bytes`；这里没有 FLOPs 或 MFU 函数（4.2 的随 `ModelShape` 导入）。不要重教 ZeRO 阶段、16 字节预算、集合通信、DDP。细节：蓝图 ch06 6.2（W1 到 W11 配置、D1 到 D3、陷阱、风险）。CPU 卸载臂在节点上作为一点运行，是 5.4 卸载条件的测得实例。
**来源：**
- 论文：[ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)（阶段分类）；[PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)（按实现的生命周期、预取与包装）；[TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training](https://arxiv.org/abs/2410.06511)（生产栈中的 FSDP2）；[ZeRO-Offload: Democratizing Billion-Scale Model Training](https://arxiv.org/abs/2101.06840)（卸载臂）。
- 代码与文档：[fully_shard](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)（`MixedPrecisionPolicy`、`OffloadPolicy`、预取与同步控制）；[Understanding GPU memory](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)（快照）；[TorchTitan](https://github.com/pytorch/torchtitan)（扫描所遵循的配方）。
- 课程、教程与博客：[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（分片与重叠比较）；[Scaling Book: training](https://jax-ml.github.io/scaling-book/training/)（解析阈值）；[CS336 assignment 2](https://github.com/stanford-cs336/assignment2-systems)（本节继续的优化器分片练习）。
-->
