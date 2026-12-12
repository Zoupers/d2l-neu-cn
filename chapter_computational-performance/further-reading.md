# 延伸阅读（Further Reading）
:label:`sec_performance-further-reading`

本章各节为每个想法教一个代表：一条屋顶线（roofline）配一条内存带宽（memory bandwidth），一块 GPU 和它的链路，每个框架（framework）一个编译器（compiler），在一块卡上节省内存的三种办法，一种集合通信（collective）算法，一种在各块 GPU 之间划分模型（model）状态的办法，以及在一台机器上把一个 Transformer 变快。有两本开放获取的书，自然适合陪着整章一起读：[《如何扩展你的模型》（How to Scale Your Model）](https://jax-ml.github.io/scaling-book/)（Austin 等人，2025）把 TPU 和 GPU 上的屋顶线、分片（sharding）记号和集合通信代价算清楚，[《超大规模手册》（The Ultra-Scale Playbook）](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（Hugging Face，2025）则用实证测量综览内存预算、数据并行（data parallelism）、ZeRO 和多节点（multi-node）并行。:numref:`sec_perf_model` 三种情形（regime）的简短入门，见 Horace He 的文章 :cite:`He.2022`。

## 测量与建模（Measuring and Modeling）

### 更精细的性能模型（Finer Performance Models）

:numref:`sec_perf_model` 的屋顶线 :cite:`Williams.Waterman.Patterson.2009` 两个方向都会偏。有些计算核（kernel）跑在它的带宽屋顶之上，因为放得进 72 MB 二级缓存（L2 cache）或共享内存（shared memory）的张量（tensor），到达得比 $\beta$ 快。缓存感知屋顶线（cache-aware roofline） :cite:`Ilic.Pratas.Sousa.2014` 为内存层次（memory hierarchy）的每一级画一条带宽屋顶，:citet:`Yang.Wang.Farrell.ea.2020` 则从硬件计数器（hardware counter）读出这些按级的字节数，对象是深度学习（deep learning）计算核。另一些计算核停在屋顶之下，因为在途字节太少（Little 定律（Little's law），:numref:`subsec_hw-gpu`）。:citet:`Volkov.2016` 表明，一个线程（thread）里的独立指令可以代替额外的线程束（warp），而且更早的 GPU 性能模型由于误用 Little 定律，把吞吐（throughput）预测偏了最多 1.7 倍。

### 设备计时器与系统性能分析器（Device Timers and System Profilers）

`d2l.Benchmark`（:numref:`sec_perf_model`）在读时钟之前先排空队列（queue），这会拖慢正在跑的训练循环。CUDA 事件（`torch.cuda.Event`）在 GPU 的流（stream）上打时间戳，而不排空它，不过它们的间隔包含 GPU 等待主机（host）的任何空隙。:numref:`subsec_perf-profiler` 的性能分析器（profiler）把一个进程的忙碌时间与空闲时间分开，并导出给 Perfetto 的轨迹（trace）。NVIDIA 的 Nsight Systems 把所有进程的操作系统线程、内存拷贝和 NCCL 调用放在同一条时间线上，而 Nsight Compute 对照两道屋顶测量单个计算核。

### 输入流水线（The Input Pipeline）

在图像或音频上训练的读者，往往先碰到饥饿的数据加载器（data loader），然后才碰到 Python 开销：GPU 干等着，CPU 在解码（decode）并增广（augment）下一个小批量（minibatch）。当主机的空闲核心（core）少于 GPU 所需时（:numref:`subsec_hw-cpu`），解码可以挪到 GPU 上（例如经由 NVIDIA DALI）。:citet:`Mohan.Phanishayee.Raniwala.ea.2021` 分析各训练作业上的数据停顿（data stall），并用一个知晓训练的缓存，以及跨超参数（hyperparameter）扫描共享的预处理（preprocessing），去掉大部分停顿时间。

### 利用率与到达目标损失的时间（Utilization and Time to a Target Loss）

案例末尾的计算核分解（:numref:`subsec_ft-account`），:citet:`Ivanov.Dryden.Ben-Nun.ea.2021` 曾对 BERT 做过：他们融合矩阵乘积之间那些带宽受限（bandwidth-bound）的计算核，把一个编码器（encoder）层（layer）加速 $1.3\times$。案例里的 `MFU`（模型浮点运算利用率，model FLOPs utilization）列是大型训练运行所报告的标准指标 :cite:`chowdhery2022palm`。*硬件浮点运算利用率*（hardware FLOPs utilization, HFU）把重算的浮点运算（FLOP）也算进去，因此在激活检查点（activation checkpointing）下它会超过 MFU :cite:`Korthikanti.Casper.Lym.ea.2022`；只有 MFU 能公平地比较系统，因为它只计入模型所要求的工作。

以每秒词元（token）计的吞吐，会奖励任何缩短一步的改动，哪怕它需要更多步才能收敛。因此 modded-nanoGPT 速度挑战 :cite:`Jordan.2024` 按墙钟时间（wall-clock time）给改动排名：在八块 GPU 上把一个 GPT 训练到固定的验证损失（validation loss），并把编译出的计算核、低精度（low-precision）格式与 Muon 优化器（optimizer）配在一起（:numref:`sec_muon`）。

## 硬件与数制（Hardware and Number Formats）

### 其他加速器（Other Accelerators）

屋顶线分析原样适用于 :numref:`tab_gpu_specs` 之外的加速器（accelerator）。AMD 的 Instinct MI355X、Google 的 TPU7x、Intel 的 Gaudi 3 和 AWS 的 Trainium2，全都把堆叠的高带宽显存（high-bandwidth memory, HBM）与矩阵单元（matrix unit）配在一起。它们的 bf16 脊点（ridge point）大约从 230 FLOP/byte（Trainium2）到 450 以上（Gaudi 3），是我们这块 RTX 4090 的 164 FLOP/byte 的 $1.4\times$ 到 $3\times$，于是融合和窄格式更加要紧。

### 统一内存（Unified Memory）

只要权重（weight）放得下，单流解码就不会快过内存带宽除以权重字节数（:numref:`subsec_hw-two-workloads`）。Apple 的 M3 Ultra 在 CPU 与 GPU 之间共享最多 512 GB 内存，带宽 819 GB/s。8 位的 700 亿参数（parameter）模型（约 70 GB）放不进 24 GB 的卡，而在 M3 Ultra 上，带宽上限大约允许每秒十来个词元。这类统一内存（unified memory）的机器用更低的计算屋顶换高容量，适合单流推理（inference），而不是训练（training）。

### 分块缩放格式的细节（Block-Scaled Formats in Detail）

:numref:`subsec_hw-gpu` 的分块缩放（block scale）添上一小笔比特开销。在 OCP 微缩放（microscaling）格式里 :cite:`Rouhani.Zhao.More.ea.2023`，32 个值共享一个 8 位的二的幂缩放（scale），每个值增加 0.25 比特。NVIDIA 的 NVFP4 让 16 个值共享一个 fp8 缩放（每个值 0.5 比特），外加每个张量一个 fp32 缩放，从而每个块的最大值可以映到 6 附近（fp4 范围的顶端），而不是只能落在两倍以内。无论哪种，一个 4 位的权重或激活（activation）最多花费 4.5 比特。

## 编译器与计算核（Compilers and Kernels）

### 编写融合计算核（Writing Fused Kernels）

:numref:`sec_compilation` 的编译器融合逐元素（elementwise）链和归约（reduction）（PyTorch 2 见 :cite:`Ansel.Yang.He.ea.2024`），但发现不了 FlashAttention 这类分块（tiled）的算法改写。Triton :cite:`Tillet.Kung.Cox.2019`（以及 JAX 的 Pallas）把张量分块（tensor tile）当作编程单位：作者指定分块和片上缓冲，编译器管理线程、向量指令和共享内存。FlashAttention-2 :cite:`Dao.2024` 沿查询（query）分块并行，FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` 则在 Hopper GPU 上把数据搬运与张量核心（tensor core）上的乘积和指数运算重叠（overlap），并加上 fp8 支持。

### 大规模下的编译时间（Compile Time at Scale）

编译一小步（:numref:`subsec_comp-wholestep`）要几秒，而编译一个大模型可能每个进程、每种形状（shape）都要几分钟。区域编译（regional compilation）把一个重复的块（例如一个 Transformer 层）为它的全部副本只编译一次（`torch.compiler.nested_compile_region`），持久缓存（persistent cache）则在进程之间共享编译产物（`torch.compiler.save_cache_artifacts`、`jax_compilation_cache_dir`）。自动调优（autotuning）（PyTorch 里的 `mode='max-autotune'`；XLA 内建）在编译时为多种矩阵乘积分块做基准测试，用更长的初次编译换更快的步（:numref:`subsec_comp-wholestep`）。

### 训练中的计算核重放（Kernel Replay in Training）

录好的 CUDA 图（CUDA graph）把形状和内存地址固定下来（:numref:`subsec_comp-overhead`）。`mode='reduce-overhead'` 背后的 CUDA 图树，按每种形状在共享内存池里把前向传播（forward pass）和反向传播（backward pass）各录一次。跨步保留的张量（例如记下来的一份损失（loss））除非克隆，否则会在下一次重放时被覆盖；运行时无法自动认出步边界时，`torch.compiler.cudagraph_mark_step_begin` 显式标出它。

### 导出与更早的图设计（Exporting and Earlier Graph Designs）

捕获到的图也可以在 Python 之外运行：`torch.export` 严格地、不带图中断（graph break）地捕获整张图，jit 过的 JAX 函数则降层（lower）成 StableHLO，以便部署到移动端、网页和服务运行时。更早的框架，例如 Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` 和 TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016`，要求用户显式构造静态符号图（static symbolic graph）；跟踪编译器从普通的即时执行（eager）代码里恢复出同样的整程序图 :cite:`Frostig.Johnson.Leary.2018`。

## 内存（Memory）

### 更小的优化器状态（Smaller Optimizer State）

Adam 的两份矩估计（moment estimate），在 :numref:`subsec_mp-anatomy` 里每个参数的 16 字节中占了 8 字节。与其把它们分片到各块 GPU 上（:numref:`sec_sharding`），8 位 Adam :cite:`Dettmers.Lewis.Shleifer.ea.2022` 把两份矩按块量化（quantize）到每个参数 2 字节，而不损失准确率（accuracy），Adafactor :cite:`Shazeer.Stern.2018` 则省掉一阶矩，并把二阶矩分解成行和与列和。

### 卸载到主机内存与磁盘（Offloading to Host Memory and Disk）

主机的动态随机存取存储器（DRAM）比 GPU 显存大一个数量级，也便宜一个数量级。ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` 把 fp32 主权重（master weight）和 Adam 矩留在主机内存里，在 CPU 上跑优化器更新，GPU 上只留 16 位的权重和梯度（gradient）；ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` 把卸载（offload）延伸到 NVMe 驱动器。

### 选择重算什么（Choosing What to Recompute）

只存块的输入（:numref:`subsec_mp-checkpointing`，:cite:`Chen.Xu.Zhang.ea.2016`）是权衡（trade-off）曲线上的一个点。二项式检查点（binomial checkpointing） :cite:`Griewank.Walther.2008` 在一条链上、对固定数目的已存状态，把重计算（recomputation）降到最少，Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` 则用整数线性规划（integer linear programming）求解一般的计算图（computational graph）。现代编译器也自动做选择性重计算（selective recomputation）（PyTorch 里 AOTAutograd 的最小割划分器），或经由显式策略（JAX 里的 `jax.checkpoint_policies`）。

### 碎片化与预分配（Fragmentation and Preallocation）

张量形状跨步变化时，PyTorch 的缓存分配器（caching allocator）会把空闲内存拆成不连续的碎片（fragment）（“已保留但未分配”）；设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 允许段就地增长。在 JAX 里，默认分配器在启动时预分配（preallocate）75% 的 GPU 显存（`XLA_PYTHON_CLIENT_PREALLOCATE=false` 关掉预分配，`XLA_PYTHON_CLIENT_ALLOCATOR=vmm` 则使用 CUDA 虚拟内存管理）。

## 通信与规模（Communication and Scale）

### 环之外的集合通信算法（Collective Algorithms beyond the Ring）

环状全归约（ring allreduce）（:numref:`subsec_mg-ring`）把搬动的总字节降到最少，但要走 $2(k-1)$ 次顺序的跳（hop）。树算法的跳数按 $\log_2 k$ 缩放，NCCL 配上两棵互补的二叉树，使每台设备（device）在其中一棵里是叶，在另一棵里是内部节点。当 $k$ 是二的幂时，递归折半与加倍（recursive halving and doubling）用 $2\log_2 k$ 步达到环的字节量 :cite:`Thakur.Rabenseifner.Gropp.2005`。

### 参数服务器与异步更新（Parameter Servers and Asynchronous Updates）

在集合通信库成为标准之前，分布式训练（distributed training）在参数服务器（parameter server）上聚合梯度 :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`，并支持异步（asynchronous）更新和局部 SGD :cite:`Stich.2019`。因为过期梯度（stale gradient）会改变优化的动态，同步（synchronous）的全归约/ZeRO（:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`）现在是稠密（dense）模型的标准，而参数服务器在大规模稀疏（sparse）推荐表上仍然常见（:numref:`chap_recsys`）。

### 并行接口与单机之外（Parallelism Interfaces and Beyond One Machine）

PyTorch 通过可组合的 API（`DistributedDataParallel`、`fully_shard`、`torch.distributed.tensor.parallel`、`torch.distributed.pipelining`），在设备网格（device mesh）上暴露每一种并行策略，而 JAX 则通过具名网格上的数组放置，用 GSPMD / Shardy 编译，以声明方式表达全部这些策略 :cite:`Xu.Lee.Chen.ea.2021`。多节点的张量并行（tensor parallelism）、流水线并行（pipeline parallelism）与专家并行（expert parallelism）
[（:numref:`chap_lm_parallelism`）]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`，fp8 训练
[（:numref:`sec_lm_low_precision`）]{.content-visible when-profile="staging"}
:cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`，连续批处理（continuous batching）与 PagedAttention
[（:numref:`chap_lm_serving`）]{.content-visible when-profile="staging"}
:cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023`，以及权重量化（weight quantization）
[（:numref:`chap_lm_compression`）]{.content-visible when-profile="staging"}，是[语言模型部分目前仍在筹备的主题]{.content-hidden when-profile="staging"}[在语言模型部分展开的内容]{.content-visible when-profile="staging"}。

[讨论](https://d2l.discourse.group/t/36854)
