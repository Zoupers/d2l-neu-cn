# 计算（Computation）
:label:`chap_computation`

到目前为止，我们一直依靠框架（framework）在幕后管理模型（model）的构造、参数（parameter）、初始化（initialization），以及在设备（device）上的执行。要从教科书里的原型（prototype）走到生产规模的系统，就得打开这个黑箱。用 Adam、以 32 位浮点训练（training）一个 80 亿参数的语言模型（language model），在存下哪怕一个激活（activation）之前，参数、梯度（gradient）和优化器（optimizer）的状态（state）就已经需要 128 GB；训练还跑在成千上万块图形处理器（graphics processing unit, GPU）上，硬件故障每隔几小时就会把训练打断一次。到了这个规模，就必须弄清框架怎样表示模型、怎样初始化、怎样用它做计算，以及怎样把模型持久化（persistence）。

本章的全部内容都建立在同一个核心数据结构上：神经网络（neural network）是一棵*模块（module）树*，叶子持有它的*状态*（可训练的参数和固定的缓冲区（buffer）都算在内），每一项都由它从根出发的路径（path）来寻址。本章前半部分展开这个结构上的抽象，并说明框架的操作如何遍历（traverse）它。我们从模块的层次、容器（container）的注册（registration）、残差（residual）跳跃连接（skip connection）、惰性形状推断（lazy shape inference），以及由配置驱动的构建器（config-driven builder）讲起（:numref:`sec_model_construction`），然后打开状态树，把可训练的参数和不可训练的缓冲区分开，推导 fp32 的 Adam 训练中每个参数 16 字节的内存下限（memory floor），在不分配存储的情况下清点参数，并共享或冻结权重（weight）（:numref:`sec_parameters`）。接下来，我们从每一层（layer）的方差（variance）规则转到整棵树的初始化与残差初始化，说明未缩放的残差分支（residual branch）为什么会把激活方差放大为 $(1 + g^2)^N$，以及 $1/\sqrt{N}$ 的缩放或把输出投影（output projection）置零如何稳住深层堆叠（:numref:`sec_init_param`），再用无状态层（stateless layer）、带参数的层（parameterized layer）（`RMSNorm`，即均方根归一化（root mean square normalization, RMSNorm））、固定缓冲区层（`RandomFeatures`），以及经由直通估计器（straight-through estimator）的自定义反向规则来扩展框架（:numref:`sec_custom_layer`）。

本章后半部分从模型结构转向数值表示（numerical representation）、持久化、硬件上的执行与诊断（diagnostics）。我们比较 fp32、fp16 与 bf16，解释 16 位权重为什么会把很小的更新舍入掉，以及混合精度训练（mixed-precision training）如何把 fp32 主权重（master weight）与 16 位计算、fp16 损失缩放（loss scaling）配在一起（:numref:`sec_numerics`）。然后，我们对照不安全的 `pickle` 归档与不含代码的 `safetensors` 文件，构造能够逐位恢复的五部分原子（atomic）训练检查点（checkpoint），并在加载预训练（pretraining）骨干网络（backbone）时审计缺失或意外的键（key）（:numref:`sec_read_write`）。最后，我们把张量（tensor）和模型放到 GPU 上，准确地为异步命令队列（asynchronous command queue）计时，把 GPU 内存与 $O(\sqrt{K})$ 激活检查点（activation checkpointing）放在一起剖析（:numref:`sec_use_gpu`），并把对随机种子（seed）的伪随机控制、GPU 确定性（determinism）与非侵入的前向及反向钩子（hook）结合起来（:numref:`sec_repro`）。

## 资源与进一步阅读（Resources and Further Reading） {.unnumbered}

下面的资源配合本章各节；每一条都标明它对应的节。除另行注明外，都可以在网上免费获得。

**书籍**

- [Deep Learning with PyTorch (Stevens, Antiga & Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf)：PyTorch 团队提供的免费 PDF（存档副本）；第 1 部分在与 :numref:`sec_model_construction` 和 :numref:`sec_parameters` 相同的层次上，讲解张量、存储（storage）、自动微分（autograd）与 `nn.Module`。
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/)：可在线免费阅读；围绕本章的系统视角，涵盖框架、数据流水线（data pipeline）、训练基础设施与高效部署（:numref:`sec_use_gpu`、:numref:`sec_repro`）。

**课程与视频讲座**

- [CMU 10-414/714: Deep Learning Systems (Chen & Kolter)](https://dlsyscourse.org/)：免费的讲座与作业；学生在其中构建 “needle”，一个带有自动微分、模块、初始化与 GPU 支持的微型框架（:numref:`sec_model_construction`、:numref:`sec_init_param`、:numref:`sec_use_gpu`）。
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html)：免费视频系列，用纯 Python 从零开始构建自动微分、模块与训练循环（training loop）（:numref:`sec_model_construction`、:numref:`sec_custom_layer`）。
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html)：免费课程，从张量运算向上重建训练框架，包括模块、初始化与混合精度（:numref:`sec_model_construction`、:numref:`sec_init_param`、:numref:`sec_numerics`）。

**教程、笔记与交互材料**

- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/)：导览 PyTorch 内部的张量、步长（stride）、派发（dispatch）与自动微分，比 :numref:`sec_model_construction` 再深一层。
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)：纯函数（pure function）、显式的伪随机数生成器（pseudorandom number generator, PRNG）键，以及即时编译（just-in-time compilation, JIT）约束，把 JAX 背后的函数式设计提炼成一份实践中的易错之处（:numref:`sec_parameters`、:numref:`sec_repro`）。
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)：厂商关于 fp16/bf16 算术与损失缩放的指南，:numref:`sec_numerics` 对它作了提炼。
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)：:numref:`sec_numerics` 里每一个舍入与溢出问题背后的标准参考文献。
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html)：从第一性原理讲解计算、内存带宽（memory bandwidth）与框架开销（overhead）（:numref:`sec_use_gpu`）。
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index)：一种加载时不执行代码即可共享权重的文件格式，以及它为何取代了基于 pickle 的检查点（:numref:`sec_read_write`）。
- [Reproducibility (PyTorch notes)](https://pytorch.org/docs/stable/notes/randomness.html)：确定性标志（flag）、它们的性能代价与限度，作为 :numref:`sec_repro` 的补充。

**奠基论文**

- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul & Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html)：前向模式与反向模式自动微分的权威综述，也就是 :numref:`sec_custom_layer` 中每一个自定义梯度背后的算法。
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740)：:numref:`sec_numerics` 中 fp16、主权重与损失缩放这一配方的出处。
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703)：:numref:`sec_model_construction` 与 :numref:`sec_use_gpu` 里命令式（imperative）风格的设计依据（即时执行（eager execution）、自动微分、缓存分配器（caching allocator））。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5]{.kicker}

深度学习计算：从原型代码到生产系统（Deep Learning Computation: From Prototype Code to Production Systems）<br>**模块树 · 参数状态 · 初始化 · 自定义层 · 数值 · 检查点 · GPU · 可复现性（reproducibility）**
:::
:::

::: {.slide title="从四个数组的多层感知机（multilayer perceptron, MLP）扩展到 80 亿参数的基础模型（Scaling From a 4-Array MLP to an 8B Foundation Model）"}
[系统挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **内存容量（`128 GB` 的下限）：** 以 `bfloat16` 存放 80 亿个权重占 `16 GB`，然而用 `float32` 的 Adam 训练，在算出哪怕一个激活之前，参数、梯度与优化器的矩（moment）就需要 `128 GB`。
- **数值稳定性（numerical stability）与精度（precision）：** 未缩放的残差分支跨过 32 个块（block），会把激活方差放大 $2^{32}$ 倍，而 16 位权重会悄悄把很小的更新舍入掉。
- **容错、安全与异步 GPU：** 原子检查点（`96 GB`）、`safetensors` 与 `pickle` 的远程代码执行（remote code execution, RCE）、经过同步的 GPU 计时器，以及非侵入的层钩子。
:::

::: {.col .fig .big}
@fig:ch05-bg-four-bottlenecks
:::
:::
:::

::: {.slide title="统一的抽象：模型是一棵模块树（The Unifying Abstraction: A Model Is a Tree of Modules）"}
[核心心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **结构化的路径寻址：** 每一个参数和不可训练的缓冲区，都由它从根模块出发的路径唯一寻址（例如第 1 块、第 0 层的权重）。
- **统一的树遍历：** 优化器的设置、初始化、`safetensors` 序列化（serialization）、数据类型（dtype）转换、放到 GPU 上，以及钩子，都递归地走遍已注册的子模块。
- **无声的注册不变量（invariant）：** 任何放在普通 Python 属性或列表里、处在模块注册表之外的层或张量，对优化器、检查点和 GPU 都不可见。
:::

::: {.col .fig .big}
@fig:ch05-bg-module-tree-hub
:::
:::
:::

::: {.slide title="第 §{num:chap_computation} 章路线图：架构、状态与执行（Chapter §{num:chap_computation} Roadmap: Architecture, State, and Execution）"}
[架构与系统路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型结构与状态（§§{sec_model_construction}–§{num:sec_custom_layer}）：** 模块树与 `__setattr__` 注册、fp32 Adam 每个参数 $16\text{ B/param}$ 的下限、权重绑定（weight tying）、按 $(1+g^2)^N$ 缩放的残差方差（$g = 1/\sqrt{N}$）、`RMSNorm`、固定缓冲区，以及直通估计器。
- **精度、输入输出与硬件（§§{sec_numerics}–§{num:sec_repro}）：** 以 `bf16`/`fp16` 计算的 `fp32` 主权重、零拷贝（zero-copy）的 `safetensors` 与五部分原子检查点、异步 GPU 队列、$O(\sqrt{K})$ 激活检查点、为 PRNG 设置随机种子，以及前向与反向钩子。
:::

::: {.col .fig .big}
@fig:ch05-bg-systems-roadmap
:::
:::
:::

::: {.slide title="贯穿本章的具体运行基准（Concrete Running Benchmarks Across the Chapter）"}
[定量锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数与内存的缩放（§§{sec_model_construction}–§{num:sec_parameters}、§{sec_numerics}）：** 玩具规模的 4 块残差 MLP（$729{,}866$ 个参数）对照 Llama 3 8B（$291$ 个张量，`bf16` 推理（inference）占 `16 GB`，`fp32` Adam 训练下限为 `128 GB`）。
- **信号（signal）稳定性与输入输出（§{sec_init_param}、§{sec_read_write}）：** $g = 1/\sqrt{N}$ 把 32 个块的标准差（standard deviation）增长限制在 $\sqrt{e} \approx 1.65\times$（未缩放时为 $65{,}536\times$）；五部分的 `96 GB` 检查点可以逐位恢复。
- **激活内存（§{sec_use_gpu}）：** 把 $K = 16$ 个块按 $s = \sqrt{K} = 4$ 分段，使一步的峰值内存从 $1.1\text{ GiB} \to 0.45\text{ GiB}$ 降下来。
:::

::: {.col .fig .big}
@fig:ch05-bg-8b-benchmarks
:::
:::
:::

::: {.slide title="如何阅读本章（How to Navigate This Chapter）"}
[学习与工程指南]{.kicker}

每一节都把可运行的多框架代码，与防止训练无声失败的系统诊断结合在一起：

- **所有读者的核心路径：** 阅读 **§{sec_model_construction}–§{sec_init_param}**，掌握模块注册、参数与缓冲区的核算，以及残差方差的缩放，再阅读 **§{sec_numerics}–§{sec_use_gpu}**，了解混合精度、安全的检查点与 GPU 内存管理。
- **因框架而异的写法：** 密切注意你的框架如何处理列表容器、惰性形状、PRNG 状态，以及图的编译（graph compilation）。
- **立刻养成的诊断习惯：** 启动作业之前先数清参数与激活所占的字节；用一次前向传播（forward pass）核对初始激活的标准差；每次加载外部权重时，审计缺失或意外的键。
:::
