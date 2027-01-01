# 使用预训练语言模型（Working with Pretrained Language Models）
:label:`chap_lm_pretrained`

到现在，你已经能从零构建一个语言模型（language model）。在 :numref:`sec_gpt` 中，我们在几百兆字节的维基百科上训练了一个小型 GPT，并用一张手写的名称映射，把 GPT-2 的发布权重（weight）加载进同一个类（:numref:`subsec_gpt-loading`）。这两个都不是任何人会去查阅的模型（model）。人们真正会去查阅的模型，是在比我们任何人所能调度的更多文本和更多机器上训练出来的。本书的读者很少有人会去训练这样一个模型。但所有人都可以下载一个。

这改变了工作本身。大约从 2019 年起，当一个共享库和公开的权重仓库使预训练（pretraining）模型成为通常的起点之后，工作重心从训练（training）转向了检查与测量。我们下载了什么？它在我们的机器上计算的，是否就是作者在他们机器上计算的？当一个模型比另一个高出两分时，那是模型之间的差异吗？这些问题听起来像是例行事务，而结果恰恰在这里出错。一个分数，原来属于一个模型，连同提示（prompt）、读取答案的规则，以及一组问题样本。本部分后面每一章都在比较两个分数：微调（fine-tuning）后的模型与其基座，或压缩后的模型与原模型；本章则为这些比较打造测量工具。

本章有三个乐章。第一个打开一个检查点（checkpoint）：:numref:`sec_lm_hf_models` 读取它的文件，直到仅凭配置就能说明其权重和缓存的字节数，并给出速度的下界；:numref:`sec_lm_d2l_checkpoint` 则用本书自己的代码运行同样的张量（tensor），这迫使我们说明两个正确程序能有多接近。第二个按分数产生的顺序把它拆开：提示（:numref:`sec_lm_prompting`）、把输出变成一个数的规则（:numref:`sec_lm_scoring`），以及说明差异能否在另一组问题上仍然成立的误差条（error bar）；在没有标准答案时，则用模型作为评判者（judge）（:numref:`sec_lm_eval_suites`）。第三个从两侧观察模型。手里有了权重，我们就可以覆写一个激活（activation）并观察什么发生了变化，这正是检验关于模型内部的断言的方式（:numref:`sec_lm_interpretability`）。最大的那些模型我们根本拿不到，:numref:`sec_lm_api` 追问：当只返回文本时，还能测量什么。

本章中的每个模型都保持其发布时的权重。微调要等到 :numref:`chap_lm_finetuning`，配置文件所展示之外的架构（architecture）要等到 :numref:`chap_lm_architectures`，服务引擎要等到 :numref:`chap_lm_serving`。把文本变成向量（vector）的模型，以及检索，紧随其后出现在 :numref:`chap_lm_encoders`。关于许可证、版本钉扎和硬件选择，我们指向工具附录（:numref:`sec_software_ecosystem`，:numref:`sec_hardware_buyers`）。

我们假定读者熟悉 :numref:`chap_transformers` 的 Transformer 及其键值缓存（key–value cache, KV cache）（:numref:`sec_kv-cache`），并对置信区间（confidence interval）有初步了解。我们在一块 24 GB 显存的 GPU 上运行了这些笔记本（notebook），但它们都不需要 GPU。漫长的计算只做了一次，并随书发布。笔记本会下载这些结果，重复廉价的测量；没有 GPU 时，则退回到更小的模型或更少的例子，并会说明这一点。有一个笔记本在每台机器上都是回放：:numref:`sec_lm_api` 的请求要花钱，也无法精确重复，因此它的单元格重放一次带日期会话的响应。

```toc
:maxdepth: 2

hf-models
d2l-checkpoint
prompting
scoring
eval-suites
interpretability
api
```

## 资源与延伸阅读（Resources and Further Reading） {.unnumbered}

下列资源配合本章各节，每一条都标明它所对应的节。全部都可以在网上免费获取。若只读三份，请读 Miller 关于误差条的笔记、Heimersheim 与 Nanda 关于补丁（patching）的指南，以及 He 关于非确定性（nondeterminism）的文章。本章没有延伸阅读笔记本：微调、架构、服务与检索，这些它略去的主题，在本部分各有专章。

**课程**

- [Hugging Face LLM Course, chapter 2](https://huggingface.co/learn/llm-course/chapter2/1) 是对 Transformers 接口的一次巡览。若 :numref:`sec_lm_hf_models` 的加载调用和 `Auto` 类对你还是新的，请先读它。
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 有关于评测（evaluation）的讲座，养成报告哪些东西被固定下来的习惯；:numref:`sec_lm_scoring` 的约定网格和 :numref:`subsec_lm_reproduce_protocol` 的成绩单，背后正是这一习惯。
- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) 布置了一项关于语言模型基准测试与评测的作业，是 :numref:`sec_lm_scoring` 与 :numref:`sec_lm_eval_suites` 在课程一侧的对应物；其关于可解释性（interpretability）的客座讲座则与 :numref:`sec_lm_interpretability` 配对。
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) 与 [Berkeley CS288](https://cal-cs288.github.io/sp26) 各用一讲讨论实验设计与人工标注，并且都要求学生复现一项已发表结果，也就是 :numref:`subsec_lm_reproduce_protocol` 在一个数字上走完的任务。
- [ARENA](https://github.com/ARENA-education/ARENA_materials) 是一套编程练习课程，其中关于 Transformer 可解释性的一章更详尽地讨论补丁、稀疏自编码器（sparse autoencoder）与转向（steering）。:numref:`sec_lm_interpretability` 在精神上跟随它，在一个已发布模型上，并用普通钩子（hook）。

**提示与评测**

- Lilian Weng 的 [Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) 综述少样本提示（few-shot prompting）、示例的选择与顺序，以及 :numref:`subsec_lm_calibration` 的校准（calibration）意在去除的标签偏置（label bias）。:numref:`sec_lm_prompting` 在两个检查点上测量这些效应。
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 是许多已发表开放模型分数背后的程序，其作者的 [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782) 解释了它的设计。:numref:`sec_lm_scoring` 逐项复现它的分数，:numref:`subsec_lm_protocol_example` 则借用它对 GSM8K 的协议。
- [OLMES](https://aclanthology.org/2025.findings-naacl.282/) 是一项标准，固定提示格式、演示的选择，以及多项选择分数的归一化（normalization），也就是 :numref:`sec_lm_scoring` 一次只改动一项的那些决定。
- Evan Miller 的 [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) 为语言模型评测列出标准误（standard error）、配对差、聚类问题与功效（power）。它是 :numref:`sec_lm_eval_suites` 统计学的紧凑形式，在该节使用自助法（bootstrap）的地方给出公式。
- [NeurIPS 2024](https://neurips.cc/virtual/2024/tutorial/99524) 与 [ICML 2024](https://icml.cc/virtual/2024/tutorial/35227) 上关于语言模型评测的教程综述了该领域的基准（benchmark）与方法，是 :numref:`subsec_lm_benchmark_lifecycle` 的背景。
- Hamel Husain 的 [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) 从真实产品的失败出发构建一小套测试，也就是从业者所维护的 :numref:`subsec_lm_dev_reporting` 开发套件。

**移植与可解释性**

- Sebastian Raschka 的 [Qwen3 from scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3) 用普通 PyTorch 写出 :numref:`sec_lm_d2l_checkpoint` 的模型并加载发布权重，是可以放在我们旁边的第二个独立移植。
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 为许多模型提供激活的记录与覆写。:numref:`sec_lm_interpretability` 的 `d2l.intervene` 则为其中一个写出同样的操作。
- Stefan Heimersheim 与 Neel Nanda 的 [How to Use and Interpret Activation Patching](https://arxiv.org/abs/2404.15255) 讨论 :numref:`subsec_lm_patching` 必须做出的选择：被损坏的提示、度量，以及补丁的方向。
- [Neuronpedia](https://www.neuronpedia.org/) 是已发表稀疏自编码器特征的画廊，并附有它们被激活的上下文（context）。在 :numref:`subsec_lm_sae_features` 之后浏览它，并对那里的每一个标签（label）提出该小节对我们自己的标签所提出的问题。

**托管模型与可复现性**

- Horace He 的 [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) 把所服务模型一次运行到下一次运行的漂移，追溯到算术依赖于批量（batch）的计算核（kernel）。这是 :numref:`subsec_lm_nondeterminism` 以及 :numref:`sec_lm_api` 第三个实验背后的解释。
- [openai-python](https://github.com/openai/openai-python) 是 :numref:`subsec_lm_api_client` 的 `d2l.ChatAPI` 所包装的客户端包。
- Marc Brooker 的 [Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) 为许多相互竞争的客户端模拟 :numref:`subsec_lm_api_client` 的重试日程，并且是全抖动（full jitter）的来源。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18]{.kicker}

检查并测量已发布模型<br>
**文件 · 移植 · 提示 · 打分 · 误差条 · 内部 · API 之后**
:::
:::

::: {.slide title="模型只需下载；工作是检查并测量它（A Model Is a Download Away; the Work Is to Check and Measure It）"}
[问题]{.kicker}

我们可以构建一个小型 GPT，并手工加载 GPT-2。人们会去查阅的模型，我们只能下载，然后有三个问题要由我们来回答。

| 问题 | 为何并不显然 |
|---|---|
| **我们下载了什么？** | 一个模型的名字写着 2B，而它 4.55 GB 的文件装着 2,274,069,824 个数 |
| **它在我们的代码里是否同样运行？** | 两个正确程序不会一致到最后一位，而一个错误程序也可能一致到第三位数字 |
| **两个分数之间的差异是否真实？** | 一个分数属于一个模型、一个提示、一条读取答案的规则，以及一组问题样本 |

::: {.d2l-note}
一旦我们能回答这三个问题，一个已发布的检查点就成为一件仪器。
:::
:::

::: {.slide title="学完本章，你将能够（By the End of This Chapter You Can）"}
[目标]{.kicker}

- 把一份配置读成参数（parameter）、缓存字节与解码（decode）时间；
- 在本书代码中运行一个已发布检查点，并表明它与参考实现一致到舍入；
- 说出一个分数所依赖的提示与打分约定；
- 给一个差异配上配对区间与最小可检测效应；
- 通过覆写一个激活，检验关于模型内部的断言；
- 测量一个托管模型的成本、吞吐与限度。

**贯穿例子：**在一块 24 GB 的 GPU 上，0.6 到几十亿参数的开放检查点；500 道科学题与 100 道算术题。

**想法：**知道文件里装着什么，自己运行那些张量，并给每一个分数配上误差条。
:::

::: {.slide title="打开一个检查点，测量它，从内部与外部观察（Open a Checkpoint, Measure It, Look Inside and from Outside）"}
[本章地图]{.kicker}

| 乐章 | 节 | 问题 |
|---|---|---|
| 打开一个检查点 | 用 Hugging Face 使用预训练模型 | 检查点里有什么，运行它要付出什么代价？ |
| | 用本书自己的代码运行已发布检查点 | 它的张量在我们的代码里是否同样运行？ |
| 测量它 | 提示与上下文学习 | 提示决定了多少？ |
| | 给语言模型打分 | 哪一种约定给出哪一个分数？ |
| | 评测套件、评判者与误差条 | 差异是否真实？ |
| 内部与外部 | 可解释性 | 关于内部的断言如何被检验？ |
| | API 之后的模型 | 托管模型扣下了什么？ |

- **用到：**带 GPT-2 权重的 `d2l.GPT`，以及键值缓存。
- **略去：**微调、新架构、服务引擎。
:::
