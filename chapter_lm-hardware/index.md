# 训练与推理的硬件（Hardware for Training and Inference）
:label:`chap_lm_hardware`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "Chapter 5
Hardware for Training and Inference"; blueprint
docs/llm/blueprints/ch05_hardware.md. The plan's Further Reading entry for
this chapter is "none", so the chapter has no further-reading notebook.
Assignment A6a of the plan is deferred and is not referenced. -->

我们已经在四块图形处理器（graphics processing unit, GPU）上训练了一个语言模型（language model），并给它将要生成的词元（token）定了价（:numref:`chap_lm_pretraining`）。这两个数字都属于一台机器：参考模型在我们自己服务器的四张消费级卡上训练，而 :numref:`sec_lm_budgets` 在其中一张卡上给生成的一个词元计了时。假定一位同事给我们一周时间，用一台带八块数据中心 GPU 的服务器。这次运行会更早结束吗？一个词元会更便宜吗？一个大十倍的模型在那里究竟跑得起来吗？我们测过的任何东西都回答不了这类问题。我们给一张卡计了时，却没有问它为什么给出那些数字。

答案来自我们已经用过一次的一个想法。
:numref:`sec_perf_model` 用脊点（ridge point）描述一块 GPU：芯片从自己的内存读出一个字节的时间里，它能做的算术。每用一个字节做得更少的运算，就要等字节，更快的算术帮不了它。无论字节越过什么，这个论证都成立。它们也从主机（host）走到一张卡，从一张卡走到下一张，再从一台服务器走到另一台，每一次都经过一条有自己速率的链路（link），每一次我们都可以问：对每一个必须越过的字节，这项工作做了多少算术。短消息还要加上一项，即第一个字节到达之前的固定延迟（delay）。一个比值和一个延迟，是对这类机器的粗略记述。它们原来足以读懂一张规格表（datasheet）、在集群上布置一个模型、给一个词元定价，我们也报告它们在哪些步骤上失效。

本章从芯片向外展开。
:numref:`sec_lm_accelerator_design` 把规格表读成设计者如何花费裸片（die）面积、功率和封装边缘的记录，而
:numref:`sec_lm_kernels` 写出一个注意力（attention）计算核（kernel），看清软件必须先做什么，芯片才能交出规格表所写的东西。然后是工作本身。训练、读提示（prompt）和写词元，各自被同一块芯片的不同数字限制（:numref:`sec_lm_workload_hardware`），而在放不进 GPU 的那些字节里，有一部分可以住在主机内存或磁盘上，却不让它停顿（:numref:`sec_lm_memory_tiers`）。随后三节跟着离开芯片的字节：经过服务器内部的链路，经过集群的两张网络，以及经过决定 GPU 如何交换消息的那个库（:numref:`sec_lm_server_paths` 到
:numref:`sec_lm_collectives`）。这些节都以一个时间结束，而
:numref:`sec_lm_energy_cost` 把时间换算成焦耳和美元。

屋顶线（roofline）、数制、编译和环形全归约（ring all-reduce）属于
:numref:`chap_performance`，我们假定读者已经掌握它，以及键值缓存（key–value cache）（:numref:`sec_kv-cache`）；需要的内容我们用一句话重述，不再重教。把模型分到各芯片上的算法，以及大规模集群上利用率和故障会变成什么样，是
:numref:`chap_lm_parallelism` 的主题。解码（decoding）与服务系统的计算核随后出现在 :numref:`chap_lm_inference` 和 :numref:`chap_lm_serving`，至于购买和租用，我们指向工具附录
（:numref:`sec_hardware_buyers`，:numref:`sec_cloud_instances`）。

讲硬件的一章有一个别扭的性质：它的对象装不进一本笔记本（notebook）。我们测量自己拥有的那台机器，一台带四张各 24 GB 的 RTX 4090 卡的服务器，并对每一个数字说明它属于四种里的哪一种：在那台服务器上*测得*（measured），从规格表或出版物*引述*（quoted），从模型的配置*算出*（computed），或者*待定*（pending）。实验也为一张 A100 卡、一台由 NVLink 连接八张这种卡的服务器，以及两台这样的服务器接在 RDMA 网络上而设计，那些运行尚未做成。凡是缺了一次运行的地方，正文给出一个预测、会推翻它的结果，以及将要裁定它的机器。消费级卡的任何数字都不能代替数据中心芯片。

表格和图是我们服务器上的记录运行。每个单元格在你的 GPU 上重复其中几个点，并打印结果。一张 24 GB 的 GPU 够用大多数页面。关于服务器、网络和集合通信（collective）的页面要用两张或四张卡，缺卡时只展示记录运行，正如没有 GPU 时每一页所做的那样。模型以带随机权重（weight）的配置进入，因此几乎不下载任何权重。没有笔记本调用付费服务。

```toc
:maxdepth: 2

accelerator-design
kernels
workload-hardware
memory-tiers
server-paths
networks
collectives
energy-cost
```

## 资源与进一步阅读（Resources and Further Reading） {.unnumbered}

下面的资源伴随本章各节，每一项都点明它所配合的那一节。若只读三份，就读 *How to Scale Your Model* 里关于 GPU 和关于推理（inference）的各章、Triton 的融合注意力教程，以及 *The Datacenter as a Computer*。它们合起来覆盖一块芯片及其链路的算术、写出一个分块计算核，以及满楼这样的芯片运行起来要花多少。本章没有进一步阅读的笔记本。

**课程**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 把[第二次作业](https://github.com/stanford-cs336/assignment2-systems)交给系统：学生给一个模型做性能分析，并用 Triton 写出 FlashAttention-2。它是 :numref:`sec_lm_kernels` 最贴近的同伴。
- [CMU 11-868: Large Language Model Systems](https://llmsystem.github.io/llmsystem2026spring/) 在分布式训练之前先教 GPU 编程和 GPU 加速，这正是本章和下一章的顺序。
- [Scalable AI at Berkeley](https://scalable-ai.eecs.berkeley.edu/assets/syllabus.pdf) 的教学大纲覆盖硬件约束和互连拓扑，并给每组学生一台带八块 GPU 的服务器，也就是 :numref:`sec_lm_server_paths` 所画的那种机器。

**芯片、计算核与工作负载**

- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) 从芯片的数字推出一个 Transformer 的性能。把 [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) 与 :numref:`sec_lm_accelerator_design` 和 :numref:`sec_lm_networks` 一起读，把 [All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) 与 :numref:`sec_lm_workload_hardware` 的解码步一起读，并把关于[分片](https://jax-ml.github.io/scaling-book/sharding/)（sharding）的那一章与 :numref:`sec_lm_server_paths` 和 :numref:`sec_lm_collectives` 的集合通信一起读。
- [Modal GPU Glossary](https://modal.com/gpu-glossary) 定义了 :numref:`sec_lm_accelerator_design` 和 :numref:`sec_lm_kernels` 的词汇，从流式多处理器（streaming multiprocessor）和线程束（warp）到张量核心（tensor core），每一条都链到它的邻居。
- [GPU MODE lectures](https://github.com/gpu-mode/lectures) 是实践者关于性能分析、微基准（microbenchmark）和 Triton 的讲座，是 :numref:`sec_lm_kernels` 那些方法的第二种声音。
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) 大约从我们的 RMSNorm 计算核开始的地方起步，而关于[融合注意力](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)的那一份包含 :numref:`sec_lm_kernels` 留给练习的反向传播（backward pass）。
- [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/)，作者之一的暑期学校教程，用幻灯片讲述 :numref:`sec_lm_workload_hardware` 写进公式的东西：为什么预填充（prefill）和解码要不同的加速器（accelerator）。
- [MLCommons inference benchmarks](https://mlcommons.org/benchmarks/inference-datacenter/) 定义了已发表的服务速率是在哪些情景下测得的。在把任何这样的速率放到 :numref:`sec_lm_workload_hardware` 的前沿旁边之前，先读它们的规则。

**服务器、网络与集合通信**

- Stas Bekman 的 [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) 有关于存储、网络和基准测试的实用章节，伴随 :numref:`sec_lm_memory_tiers` 到 :numref:`sec_lm_collectives`，它的全归约（all-reduce）基准是对我们所用那一个的独立核对。
- [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) 记载了 :numref:`sec_lm_collectives` 所设置的环境变量，而 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 是 :numref:`sec_lm_server_paths` 定义其两种带宽（bandwidth）的那个基准。

**存储、功率与成本**

- Barroso、Hölzle 与 Ranganathan 的 [The Datacenter as a Computer](https://link.springer.com/book/10.1007/978-3-031-01761-2)（第三版）是对满仓服务器的标准记述：它的存储对应 :numref:`sec_lm_memory_tiers`，它的网络对应 :numref:`sec_lm_networks`，它的功率、冷却和总拥有成本对应 :numref:`sec_lm_energy_cost`。
- [Latency Numbers Every Programmer Should Know](https://gist.github.com/jboner/2841832) 是一份著名的清单，也是一份旧的。把它放在 :numref:`sec_lm_memory_tiers` 所测的各层旁边来读，当作这些延迟（latency）数字已经走了多远的记录，绝不要当作当前数字的来源。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22]{.kicker}

从芯片的规格表到一个词元的成本<br>
**芯片 · 计算核 · 工作负载 · 内存层次 · 服务器 · 网络 · 集合通信 · 能量与成本**
:::
:::

::: {.slide title="一张卡被计过时；一个集群必须被预测"}
[问题]{.kicker}

我们在四块消费级 GPU 上训练，并在其中一块上给生成的一个词元计了时。那台服务器上的四个观察，在本章解释之前各自都是一个谜：

| 在我们服务器的 RTX 4090 卡上观察到的 | 背后的问题 |
|---|---|
| 为一位用户解码 Qwen3-8B，算术单元在一步里忙碌不到 1% | 芯片的哪一个数字决定解码的速度？ |
| 17 条各 2,048 个词元的序列填满一张卡，而脊点要求批量（batch）大小为 164 | 一项工作负载（workload）最先用尽的是什么？ |
| 这些卡以大约 2.4 GB/s 交换梯度（gradient），而插槽能承载 30 以上 | 芯片之间的字节在哪里失去了速度？ |
| 从批量 1 到 64，小模型解码一个词元的能量降到十九分之一 | 什么决定一个词元的成本？ |

::: {.d2l-note}
一个比值回答全部四个：每搬动一个字节所做的算术，对照那个字节必须走的路径的速率。
:::
:::

::: {.slide title="学完本章你能够"}
[目标]{.kicker}

- 用规格表的三个比值给一块加速器定位，并说出一张满卡的解码下限；
- 计算一块瓦片（tile）的强度，并读懂一个融合的注意力计算核；
- 找出解码的批量和上下文（context）极限，并用已知误差校准一步的模型（model）；
- 决定一项作业的哪些字节可以住在主机内存或磁盘上；
- 把服务器读成一张图，并为一条链路拟合延迟（latency）和带宽；
- 按通信对计算的比值放置每一条并行轴，并检验集合通信库对算法的选择；
- 计算每百万词元的焦耳和美元。

**贯穿例子：** “这台机器”（the box），一台 PCIe 服务器里的四张 RTX 4090 卡，以及作为不含权重的配置的 Qwen3-8B。

**想法：** 在每一层，把每搬动一个字节所做的算术，与那个字节所越过的链路的速率相比较；短消息还要加上固定延迟。
:::

::: {.slide title="从芯片向外：四个段落"}
[本章地图]{.kicker}

| 段落 | 节 | 问题 |
|---|---|---|
| 芯片 | 加速器设计 | 设计者把面积、功率和边缘花在了什么上？ |
| | 计算核、瓦片与融合 | 软件必须做什么才能达到规格表？ |
| 工作 | 训练、预填充与解码工作负载 | 芯片的哪一个数字约束每一项工作负载？ |
| | 内存与存储层次 | 哪些字节可以住在 GPU 下面一层？ |
| 链路 | 服务器内部的数据通路 | 哪些 GPU 交谈得快，一次全到全（all-to-all）要花多少？ |
| | 纵向扩展域与横向扩展网络 | 哪一条并行轴可以越过一块网卡？ |
| | 大规模集合通信 | 库是否选对了算法？ |
| 账单 | 能量、功率与成本 | 一个词元以焦耳和以美元计要花多少？ |
:::

::: {.slide title="每一个数字都是测得、引述、算出或待定"}
[如何读本章]{.kicker}

| 种类 | 来自哪里 | 例子 |
|---|---|---|
| **测得** | 我们的服务器；记录运行，并在你的 GPU 上做现场核对 | 一次很大的 bf16 乘积跑到规格表速率的几个百分点以内 |
| **引述** | 规格表或出版物，并带日期 | A100：内存带宽 1,555 GB/s，NVLink 每个方向 300 GB/s |
| **算出** | 模型的配置和上面各行 | 把一张 40 GB 的 A100 填满的模型，至多每 25.7 ms 完成一次解码步 |
| **待定** | 一个预测、会推翻它的东西、裁定它的那次运行 | 一张 A100；一台 NVLink 上的八卡服务器；两台这样的服务器接在 RDMA 上 |

::: {.d2l-note}
消费级卡的任何数字都不能代替数据中心芯片。**用到：**
屋顶线、键值缓存、环形全归约。**下一步：**
单节点以外的并行，测量训练成本在这里必须假定的两个数字：许多芯片上的模型浮点运算利用率（model FLOPs utilization, MFU），以及有效吞吐（goodput）。
:::
:::
