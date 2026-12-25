# 预训练（Pretraining）
:label:`chap_lm_pretraining`

我们从零训练的最后一个语言模型（language model），是 :numref:`sec_gpt` 里那个小 GPT。它在一块 GPU 上读一份文本文件，训练在任何事情来得及出错之前就结束了。此后我们测量了别人训练好的模型（:numref:`chap_lm_pretrained`），并准备了这类模型所学习的文本，一直到磁盘上的词元（token）文件（:numref:`chap_lm_data`）。从那些文件到一个检查点（checkpoint），这一步我们还没有走。一次预训练（pretraining）运行里有什么，是那么短的一次运行从来不会显现的，我们又怎样知道它的每一部分都在工作？

架构（architecture）不会告诉我们，因为它就是我们所熟悉的 Transformer。新的是这次运行。它持续数小时或数天，因此会被打断，并且必须从停下的那个批量（batch）继续。没有人盯着它，它是否顺利要事后从一份日志（log）来判定。它可能用八位来计算，而我们先前用的是十六位；在它结束很久之后，它还可能在新文本或更长的输入上继续训练。多年来，这门手艺留在少数负担得起这类运行的实验室里。此后已有几家把他们的运行整个公开，连同配置、日志和中间检查点，因此现在可以从证据来讲授它。

我们在一次单台机器就能容纳的运行上讲授它。本章的*参考模型*（reference model）是一个有 1.38 亿个参数（parameter）的解码器（decoder），它读取 :numref:`chap_lm_data` 语料（corpus）中的三十亿个词元。我们搭起这次运行，然后每次只改动一件事。每一节都遇到同一个困难：这类运行里几乎没有什么出错会抛出错误。一次有缺陷的运行仍会训练，仍会报告一个损失（loss）。因此我们在测量一个量之前先算出它应当读出什么，并把两次运行之间的每一个差别，对照两次只在随机种子（seed）上不同的运行之间的差别。不止一次，预期的效应小于这把尺子，那时我们就如实说出来。

本章有三个乐章。第一个是运行本身。:numref:`sec_lm_data_path` 把它的输入做成精确的，使得任何一步的批量在重启之后都能再次产生。:numref:`sec_lm_reference_model` 随后训练参考模型，逐列阅读它的日志，并把学习率（learning rate）抬高直到训练失败，因为一次调得很好的运行提供不了可供研究的失败。第二个乐章改动这次运行。它的算术能否降到八位或四位（:numref:`sec_lm_low_precision`）？一个训练完毕的模型在新一类文本上继续训练时，会丢掉它所知道的什么，对此又能做什么（:numref:`sec_lm_continued_pretraining`）？一个被做成接受四倍长窗口的模型，是否也用上了这段长度（:numref:`sec_lm_long_context`）？第三个乐章退回到这一切都当作理所当然的两个数：模型的大小，以及它的训练词元数。一旦把模型将要生成的词元也算进去，它们应当如何选取（:numref:`sec_lm_budgets`）？

配方的配料不再重新讲授。我们假定读者熟悉 AdamW 及其学习率调度（schedule）（:numref:`sec_adamw`、:numref:`sec_scheduler`）、混合精度（mixed precision）（:numref:`sec_memory_precision`）和旋转位置（:numref:`subsec_pos-rope`）。我们也假定读者熟悉把训练预算（training budget）在参数与词元之间划分的规则（:numref:`sec_scaling-laws`），以及配对误差棒（paired error bars）（:numref:`sec_lm_eval_suites`）。每一项在用到的地方都会用一句话重述。这里的一切都发生在一台机器上：:numref:`chap_lm_hardware` 考察机器对一个词元成本的贡献，:numref:`chap_lm_parallelism` 考察跨越许多机器的运行。微调（fine-tuning）留给 :numref:`chap_lm_finetuning`，把训练完毕的模型为推理（inference）做舍入则留给 :numref:`chap_lm_compression`。

这台机器有四块 24 GB 的 GPU。最长的作业，即参考运行，占用全部四块一个晚上，其余大多数在一块 GPU 上花几分钟到几小时。每一次都只跑一遍，其日志、检查点和评测随书发布：没有人应当需要四块 GPU 才能读一章，计时必须来自一块不做别的事的 GPU，而后面各节必须从同一组权重（weight）出发。笔记本（notebook）会下载这些结果，若其配置与页面上的调用不同就拒绝它们，并重复那些便宜的部分。其中许多检查是在 CPU 上几秒就能跑完的等式，其余部分装得进一块 24 GB 的 GPU。

```toc
:maxdepth: 2

data-path
reference-model
low-precision
continued-pretraining
long-context
budgets
```

## 资源与延伸阅读（Resources and Further Reading） {.unnumbered}

下列资源伴随本章各节，每一条都点名它所对应的那一节。它们都可以在网上免费获取。若只读三份，取 build-nanogpt，看一次从空文件长出来的运行；取 Smol Training Playbook，看一次真实规模的运行如何被其作者跑出来；取 How to Scale Your Model，看算术。本章没有延伸阅读笔记本。

**课程**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 一块一块地搭建语言模型，并测试每一块。它的[第一次作业](https://github.com/stanford-cs336/assignment1-basics)以带检查点的训练循环结束，这正是 :numref:`sec_lm_data_path` 与 :numref:`sec_lm_reference_model` 所覆盖的地面；它的[缩放作业](https://github.com/stanford-cs336/assignment3-scaling)让学生向训练服务请求小型运行，并对它们拟合缩放定律（scaling law），这正是 :numref:`sec_lm_budgets` 在我们自己的十二次运行上所做的练习。
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) 把一讲给预训练，一讲给缩放定律，是穿过 :numref:`sec_lm_reference_model` 与 :numref:`sec_lm_budgets` 那些问题的一条更短的路。

**公开的训练运行**

- Andrej Karpathy 的 [build-nanogpt](https://github.com/karpathy/build-nanogpt) 从空文件出发，一次提交、一段视频地走到对 1.24 亿参数 GPT-2 的复现，带有梯度累积（gradient accumulation）、多块 GPU，以及训练期间的评测。把它放在 :numref:`sec_lm_reference_model` 旁边看。他的 [nanochat](https://github.com/karpathy/nanochat) 以同样的风格走完一整条小型流水线，从分词器（tokenizer）到一个可以与之交谈的模型。
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) 保存一场公开竞赛的记录：谁能在最短时间内把一个小语言模型训练到固定的验证损失（validation loss）。它的历史表明，对配方的哪些改动能缩短一次运行，其中包括 :numref:`sec_muon` 的 Muon 优化器（optimizer），并且在做 :numref:`sec_lm_reference_model` 的最后一道练习之前应当先看这里。
- [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) 由训练 30 亿参数 SmolLM3 的人讲述它是如何训练的，包括他们在运行之前和运行之中所做的检查。它是 :numref:`sec_lm_reference_model` 的一份更长的同伴。
- [SmolLM3 博客文章](https://huggingface.co/blog/smollm3) 用短形式给出同一套配方：三个预训练阶段，然后两个加长窗口的阶段，以及一个在推理轨迹（reasoning traces）上训练的阶段。这些阶段的[中间检查点](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints)是公开的。:numref:`sec_lm_continued_pretraining` 读取其中六个，每个阶段一个，看每一阶段得到了什么、在通用文本上付出了什么。两个长上下文（long-context）阶段是 :numref:`sec_lm_long_context` 的全规模对应物。
- [OLMo-core](https://github.com/allenai/OLMo-core) 是 OLMo 模型背后的训练代码，其报告是 :numref:`sec_lm_reference_model` 里 Adam 的 epsilon 设定以及重复 n 元语法（n-gram）过滤器的来源。把它的数据加载和检查点机制，与 :numref:`sec_lm_data_path` 的流放在一起读。

**系统与算术**

- [TorchTitan](https://github.com/pytorch/torchtitan) 是 PyTorch 用于大规模预训练的平台。它的数据流水线（data pipeline）（带打包（packing）和可做检查点的状态）以及它的训练循环，是 :numref:`sec_lm_data_path` 与 :numref:`sec_lm_reference_model` 的生产对应物。
- [FlexAttention 文章](https://pytorch.org/blog/flexattention/) 介绍了 :numref:`sec_lm_data_path` 把文档掩码（document mask）交给注意力计算核（attention kernel）的接口。文档掩码是它的例子之一，:numref:`sec_lm_reference_model` 作为补救所尝试的注意力得分（attention score）软上限（soft cap）也是。
- [Supercharging Training using float8 and FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/) 用 [`torchao`](https://github.com/pytorch/ao) 测量 fp8 训练——:numref:`sec_lm_low_precision` 用这个库跑了其中两次——模型从 18 亿到 4050 亿参数，并报告在损失不变的情况下吞吐量更高。我们的小模型在速度上显示出相反的结果。读完该节后再读这篇文章，并弄清差别在哪里，基线（baseline）也包括在内。
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) 数出一个 Transformer 在训练和推理中的运算次数与字节数，并把它们对照加速器所提供的能力。它关于 Transformer 和关于推理的章节，与 :numref:`sec_lm_reference_model` 的浮点运算（FLOP）计数以及 :numref:`sec_lm_budgets` 的解码（decode）屋顶线（roofline）相配。
- 教程 [Efficiency in LLMs](https://alex.smola.org/posts/45-mlss-efficiency/) 的幻灯片从推理一侧处理预填充（prefill）与解码、屋顶线，以及八位和四位数字格式，也就是 :numref:`sec_lm_budgets` 所加总的两项成本中的第二项。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21]{.kicker}

一次预训练运行，先搭起来再改动<br>
**数据路径 · 参考运行 · 低精度 · 继续预训练 · 长上下文 · 预算**
:::
:::

::: {.slide title="一次短运行几乎显现不出预训练运行的任何东西"}
[问题]{.kicker}

我们上一次的 GPT 在不到一分钟里在一份文本文件上训练完毕。一次预训练运行有同样的架构，却有不同的一生。

::: {.d2l-note .warn}
这类运行里几乎没有什么出错会抛出错误。一次有缺陷的运行仍会训练，仍会报告一个损失。
:::

| 一次预训练运行 | 必须做对的事 |
|---|---|
| 持续数小时或数天，并且会被重启 | 每一步的批量，重启前后相同 |
| 没有人盯着 | 一份日志，其各列的值事先就能预言 |
| 可能用八位或四位计算 | 哪些张量（tensor）承受得住，以及一步能得到什么 |
| 在新文本或更长的输入上继续训练 | 模型保住了什么，以及它是否用上了这段长度 |
| 有一份预算 | 模型多大，以及多少词元 |
:::

::: {.slide title="一次参考运行，以及其余部分所用的小型预设"}
[贯穿例子]{.kicker}

每一节都在同样两个模型上工作，用同一套配方，在数据一章的词元文件上训练。

::: {.d2l-note}
本章的尺子：小型预设的三个随机种子结束时彼此相差约 0.01 奈特（nat）。两次运行之间的差别，只有在它是这一散布的若干倍、或有一个不含零的区间时，才算数。
:::

| | 参考模型 | 小型预设 |
|---|---|---|
| 参数 | 138M | 25M |
| 训练词元 | 3.15B | 100M |
| 窗口 | 4,096 个词元 | 1,024 个词元 |
| 一次运行 | 四块 24 GB GPU，约四小时 | 一块 GPU，几分钟 |
| 用于 | 被阅读、被改动并被复用的那次运行 | 随机种子、网格、被做成失败的运行 |
:::

::: {.slide title="读完本章你能够"}
[目标]{.kicker}

- 写出一条数据流，使第 $t$ 步的批量只依赖于文件、随机种子和 $t$，并用等式测试它；
- 在运行之前预言训练日志的各列，并把坍塌的注意力（attention）与缓慢的学习区分开；
- 说出一步里哪些张量可以转换成八位或四位，并从一次剖析（profile）给加速设上界；
- 在新文本上继续训练一个完毕的模型，对照遗忘（forgetting）来读增益，并用回放（replay）少忘一些；
- 延长上下文窗口，并测量模型是否用上了它；
- 找出在训练与使用上合计最便宜的模型大小，并说出十几次运行能对缩放定律判定什么。

**想法：** 在测量一个量之前先算出它应当读出什么，并把两次运行之间的每一个差别，对照随机种子之间的散布来读。

**用到：** AdamW 与预热–平稳–衰减（warmup–stable–decay）；混合精度；旋转位置；计算最优（compute-optimal）规则；配对误差棒。
:::

::: {.slide title="三个乐章：运行、对它的改动、它的预算"}
[本章地图]{.kicker}

六个节，三个乐章。下一章转向设定这里所测速率的硬件。

| 乐章 | 节 | 问题 |
|---|---|---|
| 运行 | 预训练数据路径（The Pretraining Data Path） | 第 $t$ 步看到哪一个批量，在任何重启之后、在任意数目的 GPU 上？ |
| | 参考预训练运行（The Reference Pretraining Run） | 日志的每一列应当读出什么，失败看起来是什么样？ |
| 对它的改动 | 低精度训练（Low-Precision Training） | 矩阵乘积能否在八位或四位下运行，一步能得到什么？ |
| | 继续预训练与中期训练（Continued Pretraining and Mid-Training） | 一个新领域在模型所知道的东西上付出什么代价，回放又省下什么？ |
| | 长上下文训练（Long-Context Training） | 一个接受更长窗口的模型是否用上了它？ |
| 它的预算 | 超过计算最优点的训练预算（Training Budgets beyond the Compute Optimum） | 一旦把模型将要生成的词元算进去，模型该多大？ |
:::
