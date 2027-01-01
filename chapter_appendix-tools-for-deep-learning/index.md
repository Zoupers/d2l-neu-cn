# 深度学习工具（Tools for Deep Learning）
:label:`chap_appendix_tools`

大多数读者第一次运行本书代码，是在笔记本电脑上，或在浏览器标签页里：打开一个笔记本（notebook），运行单元格，改学习率（learning rate），再运行一遍。迟早有什么东西放不下了。模型（model）需要的内存超过笔记本电脑所有，一次训练（training）要跑一周，或者为周末项目下载的开源语言模型（language model）每秒只写出三个词。这些看起来都像是该用哪一种产品的问题。底下反复出现的，仍是同样几个问题：这份工作放得进内存吗，什么限制了它的速度，以及一份完成的结果要花多少钱？

产品几个月就会变，但答案建立在少数几条更持久的规则上。内存决定什么能跑起来，因此我们在让一份工作变快之前，先检查它放不放得下。语言模型生成文本时，每生成一个新词元（token），都要从内存里把用到的每一个权重（weight）读一遍，因此内存带宽（memory bandwidth）决定生成速度。按小时最便宜的机器，如果把工作跑得更慢，或工作中途失败，并不会给出最便宜的实验，因此我们比较的是一份完成结果的代价。而不能根据所记录的内容重新跑一遍的结果，既无法核对，也无法在其上继续，因此可复现性（reproducibility）从第一个单元格起就属于工作流。在 :numref:`chap_performance` 里，程序受限于它的算术、它的内存带宽，或发出运算的开销（overhead）。这些规则把那个模型用到决定跑什么、租什么、买什么和部署什么上。

本章从单个交互式笔记本走到多机训练与生产环境中的对外服务（serving）。我们从代码日常在哪里运行讲起：管理 Jupyter 内核（kernel）状态和本地 `uv` 环境，使结果不依赖于隐藏的执行历史（:numref:`sec_interactive_development`）；在 Colab 和 Kaggle 上零本地配置地运行笔记本（:numref:`sec_hosted_notebooks`）；以及按一份完成结果的总成本给租来的云加速器（accelerator）定价（:numref:`sec_cloud_instances`）。接着转向硬件（hardware）与外部产物：根据内存容量、带宽和计算界限选择买什么（:numref:`sec_hardware_buyers`），以及从公共中心发现、评估、钉住并许可预训练（pretraining）模型与数据集（dataset）（:numref:`sec_software_ecosystem`）。最后，我们跨机器和贡献者扩展：把训练划分到多块加速器上（:numref:`sec_training_systems`），在延迟（latency）目标下为并发用户对外服务（:numref:`sec_model_serving`），并看清本书自身如何从单一来源的 Markdown 文件构建和维护（:numref:`sec_developers_guide`）。

价格、产品名、配额和库版本变化很快。引用它们的各节会给出每一处引用的日期；使用前请核对。

```toc
:maxdepth: 2

interactive-development
hosted-notebooks
cloud-instances
hardware
software-ecosystem
training-systems
model-serving
developers-guide
```

生成的工具函数与 `d2l` API 文档仍是可搜索的 HTML
参考页。它们不属于教学顺序，也不进入 PDF
版本。

## 资源与进一步阅读（Resources and Further Reading） {.unnumbered}

下面的资源配合本章各节，从在一台机器上工作，到大规模训练与对外服务。全部都可以在网上免费获得。

**系统与缩放**

- [How to Scale Your Model — Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/)：一本在线书，讲如何在测量之前预测性能，覆盖屋顶线（roofline）、TPU 与 GPU 的结构、并行，以及为 :numref:`sec_hardware_buyers`、:numref:`sec_training_systems` 和 :numref:`sec_model_serving` 用数字算出的推理（inference）算术。
- [The Ultra-Scale Playbook — Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：一份在 GPU 集群上训练的指南，基于最多 512 块 GPU 上超过 4,000 次实测运行；它用详细的内存预算和并行取舍扩展 :numref:`sec_training_systems`。
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)：YouTube 上的讲座和 GitHub 上的作业，端到端（end-to-end）构建一个语言模型，从分词（tokenization）直到分布式训练与推理；是 :numref:`sec_training_systems` 和 :numref:`sec_model_serving` 的课程同伴。
- [GPU MODE lectures](https://github.com/gpu-mode/lectures)：从 CUDA 基础到 FlashAttention 与量化（quantization）的视频、幻灯片和笔记本，面向想亲手写 :numref:`sec_hardware_buyers` 所估计其界限的那些计算核（kernel）的读者。

**性能思维**

- [Making Deep Learning Go Brrrr From First Principles — Horace He (2022)](https://horace.io/brrr_intro.html)：一篇短文，把程序的时间分成计算、内存带宽和开销，也就是 :numref:`sec_hardware_buyers` 背后的划分。
- [Transformer Inference Arithmetic — kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic)：手算键值缓存（key–value cache, KV cache）大小和解码（decode）的带宽界限，也就是 :numref:`sec_hardware_buyers` 和 :numref:`sec_model_serving` 背后的估计。
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/)：附有 [gpt-fast](https://github.com/meta-pytorch/gpt-fast) 代码；在不到 1,000 行 PyTorch 里逐步搭出接近 $10\times$ 的推理加速，用到编译（compilation）、量化、推测解码（speculative decoding）和张量并行（tensor parallelism）。
- [Which GPU for Deep Learning? — Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)：最后更新于 2023 年 1 月，因此其中的硬件例子已经过时，但它从工作负载出发选择 GPU 的方法补充了 :numref:`sec_hardware_buyers`。

**综述**

- [A Survey on Efficient Inference for Large Language Models — Zhou et al. (2024)](https://arxiv.org/abs/2404.14294)：对数据级、模型级和系统级推理优化的分类，并对有代表性的方法做了比较实验；是 :numref:`sec_model_serving` 的背景。
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li et al. (2024)](https://arxiv.org/abs/2412.19442)：存储、压缩和逐出 :numref:`sec_model_serving` 所引入的键值缓存的方法，并附有整理过的论文列表。

**跟上进展**

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) 与 [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions)：发布报告、量化结果、硬件测量和复现尝试；:numref:`sec_software_ecosystem` 说明如何掂量这类来源。
- [Pro Git — Chacon and Straub](https://git-scm.com/book/en/v2)：一本免费的书，第 1–3 章和第 6 章覆盖 :numref:`sec_developers_guide` 所假定的 Git 与拉取请求（pull request）工作流。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39]{.kicker}

深度学习工具：从本地笔记本到分布式集群与对外服务（Tools for Deep Learning: From Local Notebooks to Distributed Clusters and Serving）<br>**可复现的内核 · 托管运行时 · 云经济学 · 硬件屋顶线 · 开放权重产物 · 分布式训练 · 推理引擎**
:::
:::

::: {.slide title="每一次工具选择背后的四个系统问题（Four Systems Questions Behind Every Tooling Choice）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 放得进内存吗？** 训练在显存里放下参数（parameter）、梯度（gradient）、优化器（optimizer）矩（$16N$）和激活（activation）；内存不足（OOM）会在 FLOP/s 起作用之前就停掉一次运行。
- **2. 什么限制吞吐？** 训练和提示预填充（prefill）是计算受限的，而批量大小为 1 的自回归（autoregressive）解码是内存带宽受限的。
- **3. 代价与可复现性：** 优化每一份完成结果的总成本（包括准备、出站流量和竞价恢复），并从第一个单元格起锁定环境与 SHA。
:::

::: {.col .fig .big}
@fig:ch39-tools-four-questions
:::
:::
:::

::: {.slide title="系统定容的三条第一性原理方程（Three First-Principles Equations for Systems Sizing）"}
[定量规则]{.kicker}

::: {.cols .vc}
::: {.col}
$$M_{\text{train}} \approx 16 N + M_{\text{act}}, \qquad \text{tok/s} \lesssim \frac{\beta}{B_w + b n B_{\text{kv}}}$$

- **训练状态与计算（§{sec_hosted_notebooks}、§{sec_hardware_buyers}、§{sec_training_systems}）：** 混合精度（mixed precision）的 Adam 使用 $16\text{ B/param}$，并在 $N$ 个参数和 $D$ 个词元上花费 $C \approx 6ND\text{ FLOPs}$。
- **解码与检查点（checkpoint）间隔（§{sec_hosted_notebooks}–§{num:sec_model_serving}）：** 批量大小为 1 的解码以带宽 $\beta$ 流过 $B_w + B_{\text{kv}}$，Young 定律每隔 $\tau^* = \sqrt{2\delta M}$ 做一次检查点。
:::

::: {.col .fig}
@fig:ch39-tools-sizing-equations
:::
:::
:::

::: {.slide title="第 §{num:chap_appendix_tools} 章路线图：从笔记本电脑到生产（Roadmap of Chapter §{num:chap_appendix_tools}: From Laptop to Production）"}
[章节架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_interactive_development}–§{num:sec_cloud_instances} 笔记本、托管虚拟机与云：** 内核状态纪律、`uv` 锁定文件、Colab/Kaggle 持久化，以及每一份完成结果的云成本。
- **§{sec_hardware_buyers}–§{num:sec_software_ecosystem} 硬件与生态：** 容量对带宽的屋顶线、面向混合专家（mixture of experts, MoE）的统一内存、Arena Elo 的分辨力，以及 `safetensors`/SHA 钉住。
- **§{sec_training_systems}–§{num:sec_utils} 扩展、对外服务与 D2L 内部：** DDP/FSDP2、三维并行、连续批处理（continuous batching）、PagedAttention，以及 D2L 的单一来源构建。
:::

::: {.col .fig .big}
@fig:ch39-tools-lifecycle-roadmap
:::
:::
:::

::: {.slide title="贯穿本章的具体运行基准（Concrete Worked Benchmarks Across the Chapter）"}
[教学线索]{.kicker}

::: {.cols .vc}
::: {.col}
- **可复现的准备与经济学（§{sec_interactive_development}–§{num:sec_cloud_instances}）：** `uv pip sync`、环境指纹，以及计入工程师时间的云成本模型，覆盖 4090 / A100 / H100。
- **定容与核验（§{sec_hardware_buyers}–§{num:sec_software_ecosystem}）：** 7B 训练状态（完整 $78\text{ GiB}$ 对 QLoRA 约 $4\text{ GiB}$）、解码界限、Bradley–Terry 标准误（$347/\sqrt{v}$），以及冻结的清单。
- **分布式训练、对外服务与构建（§{sec_training_systems}–§{num:sec_developers_guide}）：** 8 块 GPU 上的 FSDP2（$22\text{ GiB}$ 对 DDP 的 $95\text{ GiB}$）、连续批处理模拟器，以及前缀输出哈希。
:::

::: {.col .fig .big}
@fig:ch39-tools-worked-benchmarks
:::
:::
:::

::: {.slide title="怎样阅读本章并跟上进展（How to Navigate This Chapter and Stay Current）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **立刻上手（§{sec_interactive_development}–§{num:sec_hosted_notebooks}）：** 从这里开始，用 `uv` 在本地运行本书笔记本，或在 Colab 和 Kaggle 上运行，而不把工作丢给短暂的会话。
- **基础设施决策（§{sec_cloud_instances}–§{num:sec_software_ecosystem}）：** 在租用云 GPU、组装工作站，或从 Hugging Face 采用一份开放权重检查点之前，先读这些节。
:::

::: {.col}
- **扩展与贡献（§{sec_training_systems}–§{num:sec_utils}）：** 把 §{sec_training_systems}–§{num:sec_model_serving} 与第 §{num:chap_performance} 章（*计算性能*，Computational Performance）一起读，用于多 GPU 训练和大语言模型对外服务；读 §{sec_developers_guide} 以便为 D2L 做贡献；读 §{sec_utils} 查阅 `d2l` 工具函数。
- **配套参考：** 把本章与 DeepMind 的 *How to Scale Your Model*、Hugging Face 的 *Ultra-Scale Playbook* 以及 Stanford CS336 对照阅读。
:::
:::

::: {.d2l-note}
**下一节（§{sec_interactive_development} 笔记本（Notebooks））：** Jupyter 内核执行模型如何工作，隐藏状态为何破坏可复现性，以及如何用 `uv` 搭起确定性的本地环境。
:::
:::
