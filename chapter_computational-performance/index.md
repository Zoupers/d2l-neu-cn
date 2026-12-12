# 计算性能（Computational Performance）
:label:`chap_performance`

到目前为止，我们训练每一个模型（model）的办法，都是写出网络、启动训练（training）循环，然后等待，把每一步所花的时间和所占的内存当作给定的。当一次运行要花好几天、一个模型放不进这张卡、或者第二块图形处理器（graphics processing unit, GPU）反而让训练变慢时，这种办法就行不通了。考虑 :numref:`sec_gpt` 里的 GPT，把它加宽一倍，好让 GPU 有更多的活可干。把一个训练步的运算量除以 GPU 的峰值速率，得到的是这一步可能达到的最短时间，可测得的这一步却要长上好几倍。多出来的时间花到哪里去了？

计算机体系结构的研究者遇到这个问题，远在深度学习（deep learning）之前。到了 1990 年代，处理器把内存甩得太远，许多程序把大部分时间花在等数据上。2009 年，Williams、Waterman 与 Patterson 在*屋顶线*（roofline）模型里概括了这一后果 :cite:`Williams.Waterman.Patterson.2009`：程序跑得不会快过它的运算单元所允许的，也快不过内存送出它所需要的那些字节的速度。用 Python 驱动的 GPU 再添上第三道限制，即从主机（host）发出每一次运算的代价。这三道里是哪一道拖住了一步，就决定了哪一种改动能让它变快。这个看法解释了前面各章里的一些选择，例如大的小批量（minibatch）和 16 位的数（:numref:`sec_numerics`），并给出一套方法：数出一个训练步的运算量和字节数，预言它的时间，测出来，再解释二者的差别。

全章都立在 :numref:`sec_perf_model` 上。这一节引入*算术强度*（arithmetic intensity）（一次运算每搬动一字节所完成的浮点运算次数（FLOPs）），并把这套方法用起来。硬件（hardware）（:numref:`sec_hardware`）解释峰值运算量和带宽（bandwidth）从何而来。编译（compilation）（:numref:`sec_compilation`）与 :numref:`sec_memory_precision` 里的内存技术，是多数实践者每天都在用的、单块 GPU 上的工具。随后三节加上多块 GPU：从原理出发的数据并行（data parallelism）（:numref:`sec_multi_gpu`）和实践中的数据并行（:numref:`sec_multi_gpu_concise`），接着把权重（weight）、梯度（gradient）和优化器（optimizer）状态分片（sharding）到各张卡上（:numref:`sec_sharding`），从而让任何单块 GPU 都放不下的模型能够训练。最后，案例（:numref:`sec_fast_transformer`）回到上面那个 GPT，在一块和四块 GPU 上，按毫秒把它的一步算清楚。

我们假定你能够给 GPU 代码计时，并读出它的峰值内存（:numref:`sec_use_gpu`），知道 bf16 和 tf32（:numref:`sec_numerics`），并且见过 GPT 和它的键值缓存（key–value cache, KV cache）（:numref:`sec_gpt` 与 :numref:`sec_kv-cache`）。每一项测量都来自同一台主机，上面有四张 RTX 4090、PyTorch 2.11 和 JAX 0.12。换到你的机器上，时间会不一样；浮点运算次数和字节数不会变，把它们变成预言的那套方法也不会变。

```toc
:maxdepth: 2

performance-model
hardware
compilation
memory-precision
multiple-gpus
multi-gpu-practice
sharding
fast-transformer
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13]{.kicker}

计算性能：屋顶线模型、硬件、编译器与多 GPU 缩放（Computational Performance: Roofline Models, Hardware, Compilers, and Multi-GPU Scaling）<br>**算术强度 · 屋顶线与派发界限 · 内存与精度 · 融合与 CUDA 图 · 集合通信与 FSDP**
:::
:::

::: {.slide title="四道瓶颈决定训练时间与容量（Four Bottlenecks Govern Training Time and Capacity）"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **运算（$P$）与带宽（$\beta$）：** 大规模的 $8192^2$ `bf16` 通用矩阵乘（general matrix multiply, GEMM）使张量核心（tensor core）在 $165\text{ TFLOP/s}$ 附近饱和，而逐元素（elementwise）加法（$I = 0.25$）停在 $0.25\text{ TFLOP/s}$。
- **主机派发（host dispatch）（$h$）：** 从 Python 启动即时（eager）计算核（kernel），每次运算要花 $10\text{--}100\,\mu\text{s}$，微秒级调用之间 GPU 就闲着。
- **内存容量（$C$）：** 一个 10 亿参数的 GPT 配上 `fp32` 的 Adam，在存下哪怕一个词元（token）的激活（activation）之前，就要吃掉一张 $24\text{ GiB}$ 卡上的 $16N \approx 15.1\text{ GiB}$。
:::

::: {.col .fig .big}
@fig:ch13-perf-four-bottlenecks
:::
:::
:::

::: {.slide title="三层时间模型与屋顶线的脊点（The Three-Floor Time Model and the Roofline Ridge）"}
[统一的解析模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t \;\gtrsim\; \max\!\left(h,\; \frac{\textrm{FLOPs}}{P},\; \frac{\textrm{bytes}}{\beta}\right)$$

- **算术强度（$I = \textrm{FLOPs}/\textrm{bytes}$）：** 统计在片外动态随机存取内存（dynamic random-access memory, DRAM）与片上寄存器和静态随机存取内存（static random-access memory, SRAM）之间，每搬动一字节所完成的运算次数。
- **脊点（ridge point）（$I^* = P/\beta$）：** 带宽屋顶 $I\beta$ 与计算屋顶 $P$ 相遇之处（RTX 4090 上 `bf16` 的 $I^* \approx 164\text{ FLOP/B}$；H100 上约 $295$）。
- **多 GPU 缩放：** 分到 $k$ 块 GPU 上，会添上集合通信（collective）的延迟（latency）和传输时间 $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$。
:::

::: {.col .fig}
@fig:ch13-perf-three-floors
:::
:::
:::

::: {.slide title="五个硬件常数刻画我们的基准主机（Five Hardware Constants Characterize Our Benchmark Host）" only="pytorch"}
[基准机器]{.kicker}

::: {.cols .vc}
::: {.col}
- **运算与带宽（$P, \beta, I^*$）：** 四张 $24\text{ GiB}$ 的 RTX 4090 给出 $P = 165.2\text{ TFLOP/s}$（`bf16`）和 $\beta = 1.01\text{ TB/s}$ 的 DRAM 带宽（$I^* \approx 164\text{ FLOP/B}$）。
- **主机启动（launch）（$h$）：** 单次运算的派发大约要 $13\,\mu\text{s}$。
- **GPU 间链路（$\beta_{\textrm{link}}$）：** 经主机中转（host-staged）的 PCIe 4.0 全归约（allreduce），总线带宽大约 $2.4\text{ GB/s}$（$0.42\text{ ns/B}$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-host-constants@pytorch
:::
:::
:::

::: {.slide title="五个硬件常数刻画我们的基准主机（Five Hardware Constants Characterize Our Benchmark Host）" only="jax"}
[基准机器]{.kicker}

::: {.cols .vc}
::: {.col}
- **运算与带宽（$P, \beta, I^*$）：** 四张 $24\text{ GiB}$ 的 RTX 4090 给出 $P = 165.2\text{ TFLOP/s}$（`bf16`）和 $\beta = 1.01\text{ TB/s}$ 的 DRAM 带宽（$I^* \approx 164\text{ FLOP/B}$）。
- **主机启动（$h$）：** 未经 jit 的单次运算派发要 $50\text{--}100\,\mu\text{s}$。
- **GPU 间链路（$\beta_{\textrm{link}}$）：** 经主机中转的 PCIe 4.0 全归约，总线带宽大约 $2.4\text{ GB/s}$（$0.42\text{ ns/B}$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-host-constants@jax
:::
:::
:::

::: {.slide title="第 §{num:chap_performance} 章的架构路线图（Architectural Roadmap of Chapter §{num:chap_performance}）"}
[本章结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_perf_model}–§{num:sec_hardware} 屋顶线与硬件：** 算术强度、同步计时、内存层次（memory hierarchy）、流式多处理器（streaming multiprocessor, SM）、张量核心，以及 $20\text{ ms}$ 的扫过（sweep）不变量。
- **§{sec_compilation}–§{num:sec_memory_precision} 编译器与内存：** 符号追踪（symbolic tracing）、算子融合（operator fusion）（$9\times$）、CUDA 图（CUDA graph）、$16N$ 的 Adam 状态、`bf16`、重物化（rematerialization），以及累积（accumulation）。
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} 多 GPU 与案例：** 环形全归约（ring allreduce）、分布式数据并行（Distributed Data Parallel, DDP）分桶（bucketing）、ZeRO/FSDP 分片，以及一个 GPT 逐步达到的 $6\times$ 加速。
:::

::: {.col .fig .big}
@fig:ch13-perf-roadmap
:::
:::
:::

::: {.slide title="怎样学习本章（How to Study This Chapter）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **先预言，再测量：** 在跑任何一个基准单元格之前，先写下浮点运算次数、搬动的字节，以及预言的下限 $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$。测量和纸面估计不一致时，这个差别会暴露出没数到的一次内存搬运、隐藏的主机屏障（barrier），或者流式多处理器上的争用（contention）。
:::

::: {.col}
- **先核对数值是否等价：** 一项优化若悄悄改了梯度、批量归一化（batch normalization）的统计量，或者因果掩码（causal mask），那是缺陷，不是加速。每一节都把计时基准和一步的梯度检查（`allclose`），以及端到端（end-to-end）的验证损失（loss）门槛配在一起。
:::
:::

::: {.d2l-note}
**下一节（§{sec_perf_model} 性能模型（The Performance Model））：** 定义算术强度，建立屋顶线下界，避开异步（asynchronous）计时的陷阱，并剖析（profiling）一个完整的多层感知机（multilayer perceptron, MLP）训练步。
:::
:::
