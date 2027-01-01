# 分布式模型训练（Distributed Model Training）
:label:`sec_training_systems`

:numref:`chap_performance` 的多 GPU 各节，通过给每块 GPU 一份模型（model）
副本，在一台机器的四块图形处理器（graphics processing unit, GPU）上训练了一个 ResNet 和一个
GPT，并算出把训练状态（state）在各 GPU 之间拆开，如何给任何单块 GPU 都放不下的
模型腾出空间。人们为真实工作微调（fine-tuning）的模型往往还要更大。一个有 70
亿参数（parameter）、用 Adam 训练的语言模型（language model），在存放任何一个激活（activation）之前，就需要大约 112 GB
来存放它的权重（weight）、梯度（gradient）和优化器（optimizer）状态。这超过一块 H100 的 80 GB，而在一块 GPU 上从头训练
这样一个模型会花上数年。

我们如何把一次训练运行的状态和工作铺到许多加速器（accelerator）上，可能还跨许多机器，使它在更短时间里算出同样的
结果？每一种答案都划分某种东西：批量（batch）、训练状态、层，或序列。每一次划分都增加
通信，而每一个增加的工作者，都是这次运行可能失败的又一个地方。因此我们从一个测过的单设备基线（baseline）出发，并加上
去掉已观察到的内存或吞吐（throughput）限制的最简单技术。我们按每一种技术去掉的限制给它们排序，把它们映射到截至 2026 年 11 月实现它们的
库，并以让一次数周的运行活下去的实践结束。

## 并行的形式（Forms of Parallelism）

### 缩放阶梯（The Scaling Ladder）

下面每一种技术都去掉前一种的一项限制，并增加
通信，因此我们按顺序采用它们，也就是一架*缩放阶梯*的梯级
（:numref:`fig_tools_training_ladder`）。

![一架实用的缩放阶梯，从一块加速器进展到复制、分片（sharding），以及组合起来的并行。](../img/tools-training-ladder.svg)
:label:`fig_tools_training_ladder`

1. **一块加速器**确立参照：损失曲线、每秒词元（token）或
   例子、峰值内存，以及一份你可以信任的检查点（checkpoint）。
1. **数据并行（data parallelism, DDP）**在每块 GPU 上复制模型，给每一块
   喂批量的不同切片，并在每一次反向传播（backward pass）之后对梯度取平均。只要模型、梯度和
   优化器状态放得进一台设备（device），它就是正确的选择。
1. **完全分片的数据并行（Fully Sharded Data Parallel, FSDP）**，零冗余优化器（Zero Redundancy Optimizer, ZeRO）族的第 3 阶段，
   把参数、梯度和优化器状态跨 GPU 分片，并且
   只在某一层正在被使用时才收集它
   （:numref:`subsec_mgp-fsdp`）。它把每台设备的状态内存除以
   GPU 数目，并通信大约 DDP 的 1.5 倍。
1. **张量并行（tensor parallelism）、流水线并行（pipeline parallelism）、上下文并行（context parallelism）和专家并行（expert parallelism）**分别拆开单个
   层、连续层的组、序列维，以及
   混合专家（mixture of experts, MoE）的专家（:numref:`sec_moe`）。
   大型系统组合其中几种，因为没有单一轴能独自缩放得足够远。

在 PyTorch 里，DDP 和 FSDP 需要一个启动器和一个包装器：

```bash
torchrun --standalone --nproc-per-node=4 train.py
```

在 `train.py` 内部，`DistributedDataParallel(model)` 施加 DDP，而
来自 `torch.distributed.fsdp` 的 `fully_shard(model)` 施加 FSDP。这一
API，称为 FSDP2，把每一个分片参数存成一个 `DTensor`，并且
PyTorch 推荐它胜过较老的 `FullyShardedDataParallel` 包装器。
在 JAX 里，数组
在一张设备网格上携带一个 `NamedSharding`，而 `jax.jit` 编译这些放置所隐含的
集合通信（collective communication）
（:numref:`sec_multi_gpu_concise`）。

张量并行在每一层内部交换激活，而
流水线并行只在阶段边界发送激活。在
Hugging Face 的 *Ultra-Scale Playbook* 里，基于最多 512 块 GPU 上的 4,000 多次运行，把张量并行从一个 8 GPU 节点拉到两个节点，
通常损失大约 43% 的吞吐，而用同样方式拉长流水线
并行，在每一步微批量（microbatch）很少时损失 14%。把张量并行留在一个节点内部，
那里 NVLink 承载它的流量，并把流量最大的集合通信
映射到最快的链路上。

每一级梯级上都成立一个恒等式。优化器看到的批量大小（batch size）是

$$
B_{\textrm{global}} = B_{\textrm{device}} \cdot N_{\textrm{ranks}} \cdot N_{\textrm{accumulation}},
$$
:eqlabel:`eq_global_batch`

即每台设备的批量，乘以数据并行的秩（rank）数，再乘以
每个优化器步累积的微批量数。在不调整每台设备批量大小或学习率（learning rate）的情况下改变 GPU 数目，
因此会改变优化问题。另外两条规则关乎
数据：分布式采样器不得复制例子，评估必须以正确的分母聚合指标。违反其中任何一条，都是
多 GPU 运行报告出不同准确率（accuracy）的通常原因。

### 训练内存（Training Memory）

大多数作业超出一块 GPU，是因为训练状态放不下，因此
第一次计算是一份内存预算（:numref:`fig_tools_training_memory`）。

![分片、检查点、累积和卸载，减少不同的内存项，并引入不同的代价。](../img/tools-training-memory.svg)
:label:`fig_tools_training_memory`

峰值训练内存是参数、梯度、优化器状态、
激活、通信缓冲区（buffer）和分配器开销之和。对一个以 BF16 用 Adam 训练的 70 亿参数模型，参数和
梯度各占 14 GB，Adam 的两个 FP32 矩占 56 GB。混合精度（mixed precision）训练保留的参数 FP32
主副本再加
28 GB，总共 112 GB，或每个参数 16 字节。下面的玩具模型
省略那份 28 GB 主副本（把 GB 数字当作 GiB 复用时，留下 $14 + 14 + 56 = 84\text{ GiB}$ 的模型状态），并加上
18 GiB 激活和 5 GiB 临时缓冲区（总共 $107\text{ GiB}$）。它很粗糙，但它
把策略排对了序，并且运行它不需要 GPU：

```{.python .input #training-systems-memory-model}
terms_gib = {"parameters": 14.0, "gradients": 14.0, "optimizer": 56.0,
             "activations": 18.0, "temporary": 5.0}

def per_device_gib(world_size=1, shard_state=False, ckpt_activations=False):
    divisor = world_size if shard_state else 1
    state = sum(terms_gib[k] / divisor
                for k in ("parameters", "gradients", "optimizer"))
    activations = terms_gib["activations"] * (0.35 if ckpt_activations else 1)
    return state + activations + terms_gib["temporary"]

for label, cfg in [("1 GPU, plain", (1, False, False)),
                   ("8 GPU DDP + ckpt", (8, False, True)),
                   ("8 GPU FSDP + ckpt", (8, True, True))]:
    print(f"{label:>20s}: {per_device_gib(*cfg):6.1f} GiB/device")
```

普通训练需要 107 GiB，超过一块 80 GB H100 所能容纳的。带
激活检查点（activation checkpointing）的 DDP 在每块 GPU 上仍需要 95 GiB：它复制
那 84 GiB 状态，只有激活缩小。在八块 GPU 上带
检查点的 FSDP 把状态除以八，每台设备需要 22 GiB。

每一种标准内存技术，都以不同的代价改变求和里的不同项。**混合精度**减少选定张量（tensor）和运算所用的
字节。**梯度累积（gradient accumulation）**每步运行更小的
微批量，同时保持
:eqref:`eq_global_batch` 的全局批量，这减少激活内存，但不减少模型
状态。**激活检查点**在反向传播期间重算选定的激活；它的内存节省和计算开销取决于它保留哪些
激活。**CPU 或 NVMe 卸载**，例如 DeepSpeed 的
ZeRO-Offload，把状态移出设备内存，并给每一步加上主机–设备
传输。
**LoRA 和 QLoRA** 训练小的低秩适配器（low-rank adapter），而不是全部权重，
这去掉大部分梯度和优化器状态；QLoRA 还以 4 位存放
冻结的权重，因此一个 7B 模型可以在一块 16 GB
卡上微调。有意地组合技术：单独看来合理的优化，
可能干扰编译、重叠或数值。

## 软件库（Software Libraries）

超出一个节点之后，很少有人手写这些技术。库
实现它们，而它们之间的选择大多跟随作业的规模。下面的项目截至 2026 年 11 月仍在维护并被广泛使用；这一层变化很快，因此在采用之前先查看一个项目的近期发布。

**PyTorch 内建。** 除 DDP 和 FSDP2 之外，PyTorch 还有建立在 `DTensor` 上的张量并行和
上下文并行 API，以及一个流水线并行 API，
`torch.distributed.pipelining`。它的文档仍把它们标为
实验性或 alpha。下面大多数更高层
工具都生成对这些原语的调用。

**Hugging Face 栈。** `accelerate` 在 DDP、
FSDP2 或 DeepSpeed 上启动同一份脚本，由配置文件而不是代码
改动来选择；`transformers.Trainer` 坐在它上面；`peft` 实现 LoRA
和 QLoRA；`trl` 提供监督微调、DPO 和
GRPO 风格强化学习的训练器。这一栈覆盖一个节点或一个小集群上的大多数微调作业。

**DeepSpeed。** ZeRO 第 1–3 阶段（先分片优化器状态，再分片
梯度，再分片参数）加上 CPU 和 NVMe 卸载。ZeRO 引入了
FSDP2 现在原生提供的分片，而 FSDP2 也可以把
状态卸载到 CPU 内存。当一份作业卸载到 NVMe，或另一个框架建立在它之上时，DeepSpeed 仍是通常的选择。

**Megatron Core 与 TorchTitan。** 面向大规模预训练（pretraining）的库。
NVIDIA 的 Megatron Core 实现张量、流水线、上下文和专家
并行，并带 FP8 和 FP4 训练；Megatron-LM 是它的参照
训练栈。TorchTitan 是 PyTorch 原生的对应物：一套紧凑的
参照栈，把 FSDP2 与张量、流水线、上下文和
专家并行组合起来，模型定义包括 Llama 3 405B 和
DeepSeek-V3，并发布了最多 512 块 GPU 上的测量。两者都适合
同时需要几种并行形式的模型。

**微调前端。** Unsloth 从通过融合计算核（kernel）做快速单 GPU LoRA 和
QLoRA 开始，现在也覆盖完整微调、GRPO
和多块 GPU；它的收益取决于模型、序列长度和
硬件（hardware）。Axolotl 从一份 YAML 文件驱动一个或
几个节点上的完整和参数高效微调，带 FSDP2 和 DeepSpeed 后端。
LLaMA-Factory 以网页界面覆盖类似范围。PyTorch
团队的 `torchtune` 于 2025 年停止积极开发。

**JAX。** MaxText 是在 TPU 和 GPU 上做预训练和后训练的参照栈。Marin 用 Levanter 训练，记录它从原始数据到最终模型的训练
运行，失败实验也包括在内，并
发布代码、数据流水线（data pipeline）和日志，好让别人能够复现
它们。

**强化学习后训练。** veRL 把 FSDP、FSDP2 或
Megatron 训练与用于生成轨迹的 vLLM 或 SGLang 结合起来。OpenRLHF
建立在 Ray、DeepSpeed 和 vLLM 之上。

### 按规模选择工具（Tools by Scale）

:按规模划分的训练工具（截至 2026 年 11 月）
:label:`tab_training_tools`

| 规模 | 典型作业 | 选用 |
|---|---|---|
| 1 块 GPU，≥ 8 GB | LoRA/QLoRA 微调 ≤ 8B | Unsloth，或 PEFT + Trainer |
| 1 个节点，2–8 块 GPU | 完整微调最多约 30B，DDP/FSDP2 | Accelerate 或 Axolotl |
| 少数节点 | 大型微调，小型预训练 | FSDP2 + torchrun，DeepSpeed |
| 许多节点 | 大规模预训练，MoE | Megatron Core、TorchTitan、MaxText |
| 强化学习后训练 | GRPO/DPO 流水线 | TRL（小型），veRL/OpenRLHF（大型） |

模型大小来自完整微调每个参数 16 字节：八块 80 GB GPU 容纳大约 30B 参数的状态，并给激活留出空间。使用满足测得约束的最简单一行，因为表中更靠下的行需要更多配置。

## 长运行中的容错（Fault Tolerance in Long Runs）
:label:`subsec_training_long_run`

一次在第十天崩溃、并且无法恢复的运行，什么也没有产出。随着
工作者数目和作业持续时间增长，硬件、网络和软件的失败变得司空见惯，因此恢复必须像训练的其余部分一样被设计和测试。

* **完整且原子地做检查点。** 一份可恢复的检查点持有
  模型和优化器状态、学习率调度和步数、
  数据加载器位置，以及 RNG 状态。写到一个临时路径，并在完成时
  重命名，使得训练进程在写入中途崩溃
  不能毁掉上一份检查点；在恢复经过测试之前，保留不止一份。分片（按秩）检查点避免
  收集一个比任何单台主机内存都大的模型。
* **演练恢复。** 有意杀掉作业，在新的
  工作者上恢复，并检查损失、步数和数据位置继续，
  仿佛什么也没发生。在依赖竞价定价的
  实例（:numref:`sec_cloud_instances`）之前先测试恢复，它们的节省取决于
  每一次中断之后都能恢复。
* **让加速器不断得到数据。** 把数据加载与计算分开做分析：存储读取、解码和增广、
  分词（tokenization），以及主机到设备的传输。一块等待输入的 GPU
  交付低吞吐，而给一份数据受限的作业增加 GPU，只会增加
  争用而不增加速度。
* **既监视收敛，也监视速度。** 高词元速率对损失什么也不说。把两者都记下来，再加上花在集合通信和
  检查点上的时间。调试分布式失败时，先在一个进程上复现它们，再在一个节点上，再在许多节点上，并且
  每一行日志都带上秩和主机。

这些实践使一次运行可以重启，但每一次检查点和重启
仍花费时间；练习算出这一代价如何为给定失败率设定最好的
检查点间隔。

## 小结

分布式训练把批量、训练状态、层或序列划分到各工作者上。从一个测过的单 GPU 基线出发，在模型状态放得进内存时使用 DDP，在放不下时转到 FSDP 或 ZeRO，并且只在模型规模需要时才加上张量、流水线、上下文或专家并行，同时把通信密集的张量并行留在一个 NVLink 节点内部。因为峰值内存是若干不同项之和，分片、激活检查点、梯度累积、主机卸载和 LoRA 各自以可预期的通信、重算或传输时间代价，缩小某一特定项。截至 2026 年 11 月，常见选择是单块 GPU 上的 Unsloth 或 PEFT、单节点上带 FSDP2 的 Accelerate 或 Axolotl、多节点预训练用的 Megatron Core、TorchTitan 或 MaxText，以及强化学习后训练用的 TRL 或 veRL。当检查点完整且原子写入、恢复事先演练、数据流水线跟上计算、并且收敛与吞吐一起被记录时，数周的运行才能可靠完成。

## 练习

1. **全局批量大小。** 一份预训练作业使用长度为 4,096
   词元的序列，以及 $2^{22} \approx 4.2$ 百万词元的全局批量，也
   就是每个优化器步 1,024 条序列。每块 GPU 每个微批量最多容纳 4
   条序列。
    1. 对 $N_{\textrm{ranks}} \in \{32, 64, 128, 256\}$，选择
       :eqref:`eq_global_batch` 中的
       $B_{\textrm{device}}$ 和 $N_{\textrm{accumulation}}$，使全局批量保持在 1,024
       条序列，并且累积步尽可能少。在仅用数据
       并行时，能以这一全局批量训练的最大世界大小（world size）是多少？
    1. 设一个 4 条序列的微批量耗时 $t_{\textrm{mb}}$，并且
       每个优化器步结束时的梯度全归约（allreduce）耗时
       $t_{\textrm{ar}}$，没有重叠。把每个优化器步的时间和
       每块 GPU 每秒词元数写成
       $N_{\textrm{ranks}}$ 的函数。对 $t_{\textrm{ar}} = 2t_{\textrm{mb}}$，当世界大小从 32 加倍到 64、以及从 128 加倍到
       256 时，在固定词元数上训练的时间缩小多少倍？随着世界大小增长，什么限制加速？
    1. 一位同事把作业从 64 块 GPU 移到 128 块，并保持
       $B_{\textrm{device}}$ 和 $N_{\textrm{accumulation}}$。对固定词元数，
       全局批量和优化器步数如何变化？对 Adam 这类自适应方法，
       :numref:`sec_batch_size` 按批量的平方根缩放学习率，$\eta(b) = \sqrt{b/b_0}\,\eta_0$，其中 $\eta_0$
       在批量大小 $b_0$ 上调好。如果保留更大的批量，这条规则
       建议哪一个学习率，并且以步指定的预热会发生什么？
   :exlabel:`ex_training-systems-global-batch`

1. [code] **带填充的评估分片。** 一个有 10,001
   个例子的评估集在 8 个秩上评估，秩 $r$ 遍历
   `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)`。
   因为 `num_replicas` 和 `rank` 被显式传入，一个进程可以
   在不启动进程组的情况下构造全部秩的采样器。
    1. 对
       `dataset = list(range(10001))` 收集全部 8 个采样器的下标。一共有多少个下标，哪些
       例子出现两次，并且这些重复最多能把测得的准确率移动多少个百分点？
    1. 用 `drop_last=True` 重复。哪些例子从未被评估？
    1. 写一次精确评估，其中各秩在没有填充的情况下划分这 10,001
       个例子，每个秩计数它的正确预测
       和它的例子，并且各秩用
       `torch.distributed.all_reduce` 合并这些计数。在一个进程里测试这次归约：用随机预测模拟 8 个秩，并把
       全归约换成对各秩求和。为什么这 8 个
       按秩准确率的均值，对这些分片并不精确？
   :exlabel:`ex_training-systems-padded-evaluation`

1. [code] **恢复一致性。** 一次恢复的运行是正确的，当它算出
   与一次未中断运行相同的参数。在
   CPU 上构建一个小实验：一个带暂退法（dropout）的两层 MLP，在 1,024 个带
   20 个特征的随机例子上，用带 `LambdaLR` 预热调度的 Adam 训练。例子来自
   一个批量大小 32、`shuffle=True` 的 `DataLoader`，其
   洗牌由它自己的 `torch.Generator` 按轮设种子。
    1. 不中断地训练 64 步。在第二次运行里，训练
       40 步，保存一份检查点，从不同的种子重建模型、优化器、
       调度器和数据加载器，恢复
       检查点，并训练剩下的 24 步。使两次运行的最终
       参数逐位相同。
       :numref:`subsec_training_long_run` 列出的每一块状态，由这个
       实验的哪一个对象持有，并且恢复如何在一轮中间
       恢复数据加载器？
    1. 依次从恢复中省略每一块状态，并报告 64 步之后
       最大的参数差别。哪些省略
       会在损失曲线上显现，哪些会不被注意？
    1. 通过只把一份检查点字节的前一半写到它的最终路径，模拟一次
       `torch.save` 期间的崩溃，并加载该文件。然后
       把每一份检查点写到同一目录里的临时文件，并用 `os.replace` 把它移到位。为什么当训练进程在第二种手续期间崩溃时，最终路径总是持有一份
       完整的检查点，要么是上一份，要么是新的一份？一次断电
       可能让重命名先于文件内容落到磁盘上。该手续还需要哪些调用，才能也在断电中存活？
   :exlabel:`ex_training-systems-resume-parity`

1. **优化器卸载。** ● ZeRO-Offload
   :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` 把 16 位参数留在
   GPU 上做前向和反向传播，并把 FP32 主
   参数和 Adam 的两个矩留在主机内存里，由 CPU 执行
   更新。每一步把 16 位梯度送到主机，并把
   更新后的 16 位参数送回来。论文使用 FP16，它与 BF16 大小相同。考虑一块 GPU 上的一个 7B 模型，它
   维持 400 TFLOP/s，经 PCIe 以每个方向 50 GB/s 连到一台内存交付 200 GB/s 的主机。
    1. 计算这两次传输先后运行时每一步的时间。
    1. CPU 上的更新受访存量（memory traffic）限制。计数这一布局里一次 Adam 更新每个参数读写的
       字节，并估计更新的时间。
    1. 对一个有 $N$ 个参数的模型，一次前向和反向传播每个词元大约花费 $6N$ 次浮点运算
       （:numref:`sec_scaling-laws`）。当什么都不重叠时，一步必须包含多少
       词元，才能使传输和更新
       占用不到步时间的 20%？
    1. ZeRO-Offload 的一步延迟参数更新，在 GPU 用第 $k - 1$ 步梯度所产生的参数运行第 $k + 1$ 步的前向和反向传播时，在 CPU 上从第 $k$ 步的梯度计算
       更新。在什么条件下
       更新于是不花费时间？这一延迟对
       优化改变了什么？
   :exlabel:`ex_training-systems-optimizer-offload`

1. **在更少工作者上恢复。** ● 一份作业在 64 个秩上用 FSDP 训练，
   $B_{\textrm{device}} = 4$ 条序列且 $N_{\textrm{accumulation}} = 4$，
   写入分片检查点，并且在失去两个
   节点之后必须在 48 个秩上恢复。
    1. 把
       :numref:`subsec_training_long_run` 列出的一份可恢复检查点的内容，分成在每一个秩上都相同的状态，以及在秩之间不同的状态。对每一项按秩
       条目，说明当秩数改变时恢复必须做什么。
    1. 证明在 48 个秩上，没有任何
       $B_{\textrm{device}}$ 和
       $N_{\textrm{accumulation}}$ 的选择能复现 1,024 条序列的全局批量。比较两种补救，一种不同的全局批量
       以及各秩上不相等的微批量，看每一种对优化改变了什么，以及每一种对损失
       归一化要求什么。
    1. 设计一种数据顺序，使恢复后的运行对任意秩数都恰好看见这一轮剩下的每一个
       例子一次。为什么
       只存放每个秩在它自己分片里的位置是不够的？
   :exlabel:`ex_training-systems-elastic-resume`

1. [extended] **流水线调度。** ●● 一条 $p$ 个阶段的流水线，每个优化器步在
   $m$ 个微批量上训练。一个微批量经过一个阶段的前向传播耗时 $t_f$，它的反向传播耗时
   $t_b = 2t_f$。一个阶段可以在前一阶段完成微批量 $j$ 的前向传播之后运行它，并且可以在
   下一阶段完成 $j$ 的反向传播之后运行 $j$ 的反向传播。一个阶段从 $j$ 的前向传播起持有它的
   激活，直到它的反向传播。GPipe
   :cite:`Huang.Cheng.Bapna.ea.2019` 在全部反向传播之前运行全部前向传播，而
   :citet:`Narayanan.Shoeybi.Casper.ea.2021` 的 1F1B 调度先运行几次预热前向
   传播，然后交替一次前向和一次反向传播。一种调度的
   气泡份额，是它的步时间减去理想时间
   $m(t_f + t_b)$，再除以理想时间。
    1. 写一个模拟器，它接受每个
       阶段上运算的顺序，一旦该阶段空闲并且它的
       输入就绪就运行每一项运算，并返回步时间，以及对每个阶段，它同时持有激活的微批量的最大数目。
    1. 对任意 $p$ 和 $m$ 生成 GPipe 和 1F1B 顺序，推导 1F1B 每个阶段需要的预热前向
       传播次数。对 $p \in \{2, 4, 8\}$ 和 $m \in \{1, 4, 8, 32\}$ 运行
       它们。从
       结果推导每一种调度的气泡份额和激活内存，作为 $p$ 和 $m$ 的函数。
    1. 在
       :citet:`Narayanan.Shoeybi.Casper.ea.2021` 的交错分配里，每台设备持有 $v$
       块不相邻的层。一个微批量于是经过
       $pv$ 个阶段，并访问每台设备 $v$ 次，每次代价为 $1/v$。对 $v \in \{1, 2, 4\}$ 模拟它，全部前向传播
       在先。气泡份额和每步点对点
       传输次数如何依赖于 $v$？
    1. 在流水线周围加上度数为 $d$ 的数据并行，并且
       微批量为 $b$ 条序列时，练习
       :exref:`ex_training-systems-global-batch` 的 1,024 条序列全局批量给出
       $m = 1024/(db)$。对 $p = 8$ 和 $b = 1$，计算 $d = 8$、16 和 64 时 1F1B 的气泡
       份额。在固定全局批量下，什么限制一份流水线作业的
       数据并行度数？
   :exlabel:`ex_training-systems-pipeline-schedules`

[讨论](https://d2l.discourse.group/t/36846)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.6]{.kicker}

分布式模型训练：DDP、FSDP/ZeRO、三维并行与容错（Distributed Model Training: DDP, FSDP/ZeRO, 3D Parallelism, and Fault Tolerance）<br>**缩放阶梯 · DDP 对 FSDP2 · 张量与流水线并行 · 全局批量不变量 · 内存分片 · ZeRO-Offload · 原子检查点**
:::
:::

::: {.slide title="单加速器训练为何撞墙（Why Single-Accelerator Training Hits a Wall）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **7B 单 GPU 内存墙（$112\text{ GB}$）：** 混合精度 Adam 持有 BF16 权重（$14\text{ GB}$）、BF16 梯度（$14\text{ GB}$）、FP32 主权重（master weight）（$28\text{ GB}$），以及 FP32 Adam $m, v$（$56\text{ GB}$）——在任何激活之前就超过一块 $80\text{ GB}$ H100。
- **四条划分轴：** 拆开批量（DDP）、训练状态（FSDP/ZeRO）、层矩阵/阶段（TP/PP），或序列/专家（CP/EP）。
- **黄金规则：** 从一个核验过的 1 GPU 基线出发，一次只爬一级。
:::

::: {.col .fig .big}
@fig:ch39-tools-7b-wall
:::
:::
:::

::: {.slide title="分布式缩放阶梯（The Distributed Scaling Ladder）"}
[渐进缩放]{.kicker}

按通信量与工程复杂度严格递增的顺序爬缩放阶梯：

::: {.cols .vc}
::: {.col}
1. **单加速器基线：** 核验损失收敛、tok/s 吞吐、峰值内存，以及检查点恢复。
2. **数据并行（DDP）：** 在每块 GPU 上复制模型，拆开批量，并每步对梯度做一次 `all_reduce`。只要状态放得进一块 GPU，就始终使用 DDP。
3. **完全分片的数据并行（FSDP / ZeRO-3）：** 把参数、梯度和优化器状态跨 $W$ 块 GPU 分片；按需 `all_gather` 各层（约 $1.5\times$ DDP 流量）。
4. **组合的三维/四维并行（TP / PP / CP / EP）：** 当单层或激活超过设备容量时，拆开单个层、层阶段、序列或专家。
:::

::: {.col .fig}
![](../img/tools-training-ladder.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="数据并行（DDP）对 FSDP2 / NamedSharding（Data Parallelism (DDP) vs. FSDP2 / NamedSharding）"}
[第 2 与第 3 级]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 2 级：DDP（`DistributedDataParallel`）：** 在每块 GPU 上复制全部 $16N$ 状态，并经由 `all_reduce` 对装进桶的梯度取平均（$\approx 2S$ 流量）；只要状态放得下，就是最好的选择。
- **第 3 级：FSDP2（`fully_shard` / `DTensor` 与 JAX `NamedSharding`）：** 把参数、梯度和 Adam 矩除以 $W$（$16N/W$），并重叠按层的 `all_gather` 和 `reduce_scatter`（$\approx 3S = 1.5\times$ DDP 流量）。
:::

::: {.col .fig .big}
@fig:ch39-tools-ddp-vs-fsdp2
:::
:::
:::

::: {.slide title="张量、流水线、上下文与专家并行（Tensor, Pipeline, Context, and Expert Parallelism）"}
[第 4 级：模型与序列轴]{.kicker}

::: {.cols .vc}
::: {.col}
- **层内对层间拆分：** 张量并行（TP）拆开每个块内部的矩阵（关键路径上每层 2 次集合通信），而流水线并行（PP）只在阶段边界点对点传递激活。
- **硬件拓扑规则（*Ultra-Scale Playbook*）：** 把高频 **TP 留在一个 8 GPU NVLink 节点内部**（$450\text{--}900\text{ GB/s}$；跨节点拉长 TP 损失 $-43\%$），并跨节点缩放 **PP + FSDP/DDP**。
:::

::: {.col .fig .big}
@fig:ch39-tools-node-topology-mapping
:::
:::
:::

::: {.slide title="流水线调度：GPipe 对 1F1B 的气泡与内存（Pipeline Schedules: GPipe vs. 1F1B Bubble and Memory）"}
[流水线机制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Bubble Fraction} = \frac{p - 1}{m}$$

- **GPipe（全部 $m$ 次前向，然后全部 $m$ 次反向）：** 需要 $m \gg p$ 才能缩小气泡，迫使阶段 1 **同时持有全部 $m$ 个微批量激活**（$O(m)$ 内存）。
- **1F1B 调度：** 预热之后交替 1 次前向和 1 次反向，达到同样的 $(p-1)/m$ 气泡，同时把存活激活上限压在 **$\le p$ 个微批量**。
:::

::: {.col .fig}
@fig:ch39-tools-gpipe-vs-1f1b
:::
:::
:::

::: {.slide title="每一级上的全局批量大小不变量（The Global Batch Size Invariant Across Every Rung）"}
[优化语义]{.kicker}

::: {.cols .vc}
::: {.col}
$$B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$$

- **保持优化动力学：** 把 $N_{\text{ranks}}$ 从 $64 \to 128$ 加倍而不把 $N_{\text{accumulation}}$ 减半，会悄悄 **把 $B_{\text{global}}$ 加倍**，并把优化器步减半。
- **当 $B_{\text{global}}$ 增大时：** 按 $\sqrt{B/B_0}$ 缩放 Adam 学习率，并以**词元**而不是步来定义预热。
:::

::: {.col .fig}
@fig:ch39-tools-global-batch-invariant
:::
:::
:::

::: {.slide title="分布式采样器与精确指标聚合（Distributed Samplers and Exact Metric Aggregation）"}
[正确性陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Acc}_{\text{exact}} = \frac{\sum_{r=0}^{W-1} c_r}{\sum_{r=0}^{W-1} n_r} \neq \frac{1}{W} \sum_{r=0}^{W-1} \frac{c_r}{n_r}$$

- **带填充的 `DistributedSampler` 缺陷：** 默认填充重复开头的例子，使每个秩得到 $\lceil N/W \rceil$ 项，从而扭曲验证指标。
- **精确的分布式评估：** 在没有填充的情况下拆开例子，累计本地 `(correct_r, count_r)` 整数，并对分子和分母做一次 `all_reduce(SUM)`。
:::

::: {.col .fig}
@fig:ch39-tools-eval-sampler-pitfalls
:::
:::
:::

::: {.slide title="峰值训练内存的解剖（Anatomy of Peak Training Memory）"}
[内存预算]{.kicker}

每块 GPU 的峰值内存是模型状态、保存的激活、临时通信缓冲区和分配器碎片之和：

::: {.cols .vc}
::: {.col}
- **一个 7B 模型的混合精度 Adam 状态（$16\text{ B/param} = 112\text{ GB}$）：**
  - BF16 参数：$2N = 14\text{ GB}$
  - BF16 梯度：$2N = 14\text{ GB}$
  - FP32 主参数：$4N = 28\text{ GB}$
  - FP32 Adam 一阶与二阶矩（$m, v$）：$8N = 56\text{ GB}$
- **动态项：** 激活随 $B_{\text{device}} \times T$ 线性增长，而集合通信暂存缓冲区再加 $4\text{--}8\text{ GiB}$。
:::

::: {.col .fig}
![](../img/tools-training-memory.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="建模每台设备内存：DDP 对 FSDP（Modeling Per-Device Memory: DDP vs. FSDP）" layout="tight"}
[可执行内存模型]{.kicker}

即使去掉那份 $28\text{ GB}$ 主权重副本（$84\text{ GiB}$ 状态 $+ 18\text{ GiB}$ 激活 $+ 5\text{ GiB}$ 临时缓冲区），我们的定大小脚本仍说明 DDP 为何不能把一次 7B 完整微调放进 80 GB GPU：

::: {.cols .vc}
::: {.col}
- **1 块 GPU 普通（$107.0\text{ GiB}$）：** 超过一块 $80\text{ GB}$ H100。
- **8 GPU DDP + 激活检查点（$95.3\text{ GiB/GPU}$）：** 检查点把激活从 $18\text{ GiB}$ 缩到 $6.3\text{ GiB}$，但 DDP **在每块 GPU 上复制全部 $84\text{ GiB}$ 模型状态**——仍然 OOM。
- **8 GPU FSDP + 激活检查点（$21.8\text{ GiB/GPU}$）：** 把状态按 $8$ 分片，把每块 GPU 状态降到 $10.5\text{ GiB}$，给更大的微批量留下将近 $60\text{ GiB}$ 余量。
:::

::: {.col .fig}
@!training-systems-memory-model
:::
:::
:::

::: {.slide title="建模每台设备内存：DDP 对 FSDP（代码）（Modeling Per-Device Memory: DDP vs. FSDP (Code)）" layout="tight"}
[可执行内存模型]{.kicker}

@-training-systems-memory-model

:::

::: {.slide title="五种正交的内存缩减技术（Five Orthogonal Memory-Reduction Techniques）"}
[内存优化取舍]{.kicker}

::: {.cols .vc}
::: {.col}
- **分片与检查点：** FSDP2/ZeRO 把 $16N$ 状态除以 $W$（约 $1.5\times$ 通信），而激活检查点用 $+25\text{--}33\%$ 浮点运算，只保留每个块的输入（仍是 $O(L)$，但每个词元每个块只有 $d$ 个值）。
- **累积、卸载与适配器：** 梯度累积缩小微批量 $B_{\text{device}}$，CPU 卸载把主权重/Adam 经 PCIe 搬走，而 LoRA/QLoRA 冻结基础权重，去掉 $>98\%$ 的梯度/优化器状态。
:::

::: {.col .fig .big}
@fig:ch39-tools-five-memory-knobs
:::
:::
:::

::: {.slide title="CPU 优化器卸载的算术（ZeRO-Offload）（Arithmetic of CPU Optimizer Offload (ZeRO-Offload)）"}
[主机–设备屋顶线]{.kicker}

::: {.cols .vc}
::: {.col}
- **每步卸载代价（7B 为 $1.54\text{ s}$）：** 经 $50\text{ GB/s}$ PCIe 发送 $14\text{ GB}$ BF16 梯度并接收 $14\text{ GB}$ BF16 权重花费 $0.56\text{ s}$，再加上经 $200\text{ GB/s}$ CPU DDR 流式读取 $196\text{ GB}$（$28\text{ B/param}$）的 $0.98\text{ s}$。
- **摊销与延迟更新：** 在 $400\text{ TFLOP/s}$ 下要把卸载保持在步时间的 $< 20\%$，需要 $\ge 58{,}700\text{ tok/step}$（或一次延迟一步的 CPU 更新）。
:::

::: {.col .fig .big}
@fig:ch39-tools-zero-offload-pipeline
:::
:::
:::

::: {.slide title="为你的规模选择最简单的工具（2026 年 11 月）（Selecting the Simplest Tool for Your Scale (Nov 2026)）"}
[软件生态]{.kicker}

::: {.cols .vc}
::: {.col}
- **1 块 GPU 到 1 个节点（2–8 块 GPU）：** 单 GPU LoRA/QLoRA 用 **Unsloth** 或 **HF PEFT**，单节点 DDP/FSDP2 用 **HF Accelerate**、**Axolotl** 或 **LLaMA-Factory**。
- **多节点与强化学习后训练：** 少数节点用 **PyTorch FSDP2（`fully_shard`）** 或 **DeepSpeed**，64–512+ 块 GPU 用 **TorchTitan / Megatron Core / MaxText**，DPO/GRPO 用 **TRL / veRL / OpenRLHF**。
:::

::: {.col .fig .big}
@fig:ch39-tools-scale-tool-selector
:::
:::
:::

::: {.slide title="容错：完整且原子的检查点（Fault Tolerance: Complete and Atomic Checkpointing）"}
[在硬件失败中存活]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐位完整的检查点捆：** 保存分片模型权重、Adam 矩、**学习率调度器状态**、步/词元计数器、确定性的**数据游标**，以及按秩的 **PRNG 状态**。
- **抗崩溃的原子重命名：** 永远不要就地覆盖 `ckpt`；写到 `ckpt.tmp`，调用 `f.flush()` + `os.fsync()`，经由 **`os.replace("ckpt.tmp", "ckpt")`** 交换，并对目录做 `fsync`。
:::

::: {.col .fig .big}
@fig:ch39-tools-atomic-checkpoint
:::
:::
:::

::: {.slide title="长分布式运行的运维纪律（Operational Discipline for Long Distributed Runs）"}
[生产运维]{.kicker}

四种运维习惯，把能完成的数周训练运行，与停滞或悄悄发散的运行分开：

::: {.cols}
::: {.col}
- **1. 在第一天之前演练恢复：**
  - 在第 40 步有意杀掉训练作业，在新的工作者上恢复，并核验第 41 步的损失、梯度范数和数据批量，与一次未中断运行逐位匹配。
  - 按例子下标全局设计数据顺序，使得即使在失去两个 8 GPU 节点之后必须在 48 块 GPU 上恢复，**弹性恢复**仍然有效。
:::

::: {.col}
- **2. 把输入流水线与 GPU 计算分开做分析：**
  - 独立测量存储读取、图像/文本解码，以及主机到设备的拷贝速率；给一份 I/O 受限的作业增加 GPU，只会增加存储争用。
- **3. 把收敛与系统吞吐一起监视：**
  - 记录 `(step, loss, grad_norm, tok/s, collective_ms, ckpt_ms)`，每一行日志都带上**秩和主机名**；在 $1\text{ 个进程}$ $\to$ $1\text{ 个节点}$ $\to$ $N\text{ 个节点}$ 上隔离缺陷。
:::
:::
:::

::: {.slide title="概念检查：分片、批量不变量与恢复（Concept Check: Sharding, Batch Invariants, and Recovery）"}
[检查你的理解]{.kicker}

用这三种分布式训练情景检验：

1. 一份预训练作业维持固定的全局批量 $B_{\text{global}} = 1{,}024$ 条序列（每条 4,096 个词元 $\approx 4.2\text{M}$ 词元），并且每块 GPU 每个微批量最多容纳 $B_{\text{device}} = 4$ 条序列。在 $N_{\text{ranks}} = 64$ 块 GPU 上，最小的梯度累积 $N_{\text{accumulation}}$ 是多少，并且仅用数据并行能训练这一全局批量的最大世界大小是多少？
2. 在检查点恢复期间，一位同事恢复了模型权重、Adam 矩和数据加载器位置，但忘了恢复 `LambdaLR` 调度器状态。训练运行会发生什么，它会抛出异常吗？
3. 为什么 FSDP2 每步通信的数据大约是 DDP 的 $1.5\times$？
:::

::: {.slide title="概念检查：分片、批量不变量与恢复（续）（Concept Check: Sharding, Batch Invariants, and Recovery (cont.)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 在 64 块 GPU 上且 $B_{\text{device}} = 4$ 时，$N_{\text{accumulation}} = 1024 / (64 \times 4) = \mathbf{4}$。最大的纯数据并行世界大小（在 $B_{\text{device}} = 1, N_{\text{accumulation}} = 1$ 时）是 **$N_{\text{ranks}} = 1{,}024$ 块 GPU**（或者如果保持 $B_{\text{device}} = 4$，则是 $256$ 块 GPU）。
2. **它从不抛出异常**，但学习率重置到第 0 步（重新跑预热，或跳回峰值 $\eta_{\max}$），**造成突然的损失尖峰或悄悄的准确率下降**。
3. 对大小为 $S = 2N$ 字节的 $N$ 个参数，DDP 对梯度运行一次 `all_reduce`（每块 GPU 发送/接收 $\approx 2S$ 字节）。FSDP 在前向运行一次权重的 `all_gather`（$S$），在反向再运行一次权重的 `all_gather`（$S$），并对梯度做一次 `reduce_scatter`（$S$）——总共 **$3S$ 字节（$1.5\times$ DDP）**。
:::
:::

::: {.slide title="小结：多 GPU 与分布式训练系统（Summary: Multi-GPU and Distributed Training Systems）"}
[要点]{.kicker}

| 系统维度 | 核心规则 / 方程 | 实用工程准则 |
| :--- | :--- | :--- |
| **缩放阶梯** | 1 GPU $\to$ DDP $\to$ FSDP2 $\to$ TP + PP + CP/EP | 状态放得下时用 DDP；接着用 FSDP2 分片状态；把 TP 留在一个 NVLink 节点内部 |
| **全局批量大小** | $B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$ | 每当改变 GPU 数目时调整 $N_{\text{accumulation}}$ 或 $\eta(B)$，使优化动力学保持不变 |
| **内存核算** | $M_{\text{state}} = 16N\text{ B}$（BF16 权重/梯度 + FP32 主权重/Adam） | 有意地组合 FSDP（$\div W$）、激活检查点和 LoRA/QLoRA，以放进目标显存 |
| **流水线调度** | 气泡份额 $= (p - 1)/m$ | 用 **1F1B** 而不是 GPipe，把在途激活内存限制在 $p$ 个微批量 |
| **分布式评估** | $\text{Acc} = (\sum_r c_r) / (\sum_r n_r)$ | 在评估集上避免带填充的采样器重复；分别对分子和分母计数做 `all_reduce` |
| **容错** | 原子写入：`tmp` $\to$ `fsync` $\to$ `os.replace` | 保存模型、优化器、调度器、数据游标和 RNG 状态；在长运行或竞价运行之前演练恢复 |
:::
