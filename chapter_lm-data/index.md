# 语言模型的数据（Data for Language Models）
:label:`chap_lm_data`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "Chapter 3
Data for Language Models"; blueprint docs/llm/blueprints/ch03_data.md. The
plan's Further Reading entry for this chapter is "none", so the chapter has
no further-reading notebook. Rights: Common Crawl text is never committed or
hosted, only pins, manifests and hashes. -->

到现在，你已经能下载一个预训练（pretrained）模型（model），并测量它会做什么
（:numref:`chap_lm_pretrained`）。它所学习的文本是别人准备的，而且对许多已发布的模型来说，从未公开；然而准备这些文本，是训练语言模型（language model）工作中很大的一部分。它从数十亿网页开始，而在第一个批量（batch）之前做出的每一个决定，都会改变模型究竟能学到什么：从页面里抽取什么、丢掉什么、把什么读两遍，以及如何把其余部分切成词元（token）。

很长一段时间里，这类决定靠经验法则做出，也很少公开。最近几年的开放语料（corpus）把流水线（pipeline）连同支撑它的实验一起发表，好让别人能够核验关于数据的选择。本章构建一条单机就能装下的流水线，从一次网页爬取（web crawl）的一条记录，一直做到磁盘上文件里的一个词元。它测量每一步改变了什么，并把每一个决定写进清单（manifest），这样语料就能从哈希（hash）重建、被审计，并在某一页必须删除时得到更正。

本章分三步推进。第一步决定哪些文档存在：它从页面中抽取文本（:numref:`sec_lm_crawl`），过滤文本并审计过滤器（filter）删掉了谁的页面（:numref:`sec_lm_quality_filtering`），再去掉近副本（near-copy）和泄漏进来的测试题（:numref:`sec_lm_dedup`）。这些步骤在一份 Common Crawl 归档（archive）文件四分之一的文档上测量，每一组都与 FineWeb——一份已发布的语料——从同一条记录留下的文本并排放在一起。第二步决定模型把每一种文本读多少遍，那里的度量是一个模型：小型代理（proxy）运行选出域权重（domain weight）（:numref:`sec_lm_data_mixtures`），并检验由模型改写的文本能否把已经见底的来源拉长（:numref:`sec_lm_synthetic_data`）。第三步把文本切成词元，并写出 :numref:`chap_lm_pretraining` 用来训练本书参考模型的那些文件（:numref:`sec_lm_tokenizers`）。第二步和第三步从已发布的 FineWeb-Edu 出发，它持有的文本要多得多。

把词元文件流式送进训练批量属于下一章，而教会模型遵循指令与偏好的数据属于 :numref:`chap_lm_finetuning` 和 :numref:`chap_lm_rl`。我们假定你知道字节级 BPE（byte-level BPE）（:numref:`sec_text-sequence`），知道为什么每字节比特（bits per byte）能比较使用不同分词器（tokenizer）的模型（:numref:`subsec_lm_bpb`），知道成对比较如何给一个差值加上误差条（error bar）（:numref:`sec_lm_eval_suites`），以及什么是文本嵌入（text embedding）（:numref:`sec_lm_text_embeddings`）。

那些很长的计算——用一个 270 亿参数（parameter）的模型给页面打标签（label），以及训练几十个小型语言模型——曾在四块 24 GB GPU 上跑过一次，其结果随书发行。每个笔记本（notebook）下载它们，对照自己的配置核验，并重做一小部分；没有 GPU 时，它会跳过需要 GPU 的部分并说明这一点。Common Crawl 并不为它归档的页面授予许可，因此本书只发布字节范围和哈希，笔记本据此重建文档。没有笔记本调用付费服务。

```toc
:maxdepth: 2

crawl
quality-filtering
dedup
data-mixtures
synthetic-data
tokenizers
```

## 资源与延伸阅读（Resources and Further Reading） {.unnumbered}

下面的资源配合本章各节，每一条都点明它所对应的节。全部都可以在线免费获取。若你只读三份，请读 FineWeb 博文、Smol Training Playbook 的数据各章，以及 `tokenizers` 库的流水线指南：它们合在一起覆盖了如何靠在过滤器输出上训练来检验过滤器、如何规划混合，以及如何组装分词器。本章没有延伸阅读笔记本。

**课程**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) 有关于数据来源、过滤、去重（deduplication）、混合与分词（tokenization）的讲座，以及一项作业：把 Common Crawl 变成经过过滤、去重的训练数据，也就是 :numref:`sec_lm_crawl`、:numref:`sec_lm_quality_filtering` 与 :numref:`sec_lm_dedup` 的流水线。
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/) 与 [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) 各自把讲座留给预训练及其数据，是穿过本章问题的一条更短路径。
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter6/1) 第 6 章用 `tokenizers` 库训练分词器。若这个库对你是新的，请在 :numref:`sec_lm_tokenizers` 之前读它。

**构建网页语料**

- [FineWeb 博文](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) 说明 FineWeb 如何靠在每个候选的输出上训练小模型来选定抽取器（extractor）、过滤器与去重，这是 :numref:`sec_lm_crawl` 到 :numref:`sec_lm_dedup` 背后的方法，也是 :numref:`sec_lm_data_mixtures` 代理运行背后的方法。取用方法即可；它的数字属于它自己的规模。
- Common Crawl 的[入门页](https://commoncrawl.org/get-started)说明其归档如何组织与获取，[trafilatura 文档](https://trafilatura.readthedocs.io/)则列出 :numref:`sec_lm_crawl` 拿来与 FineWeb 设置比较的抽取选项。
- [Datatrove](https://github.com/huggingface/datatrove) 是构建 FineWeb 的库：读取器、抽取器、:numref:`sec_lm_quality_filtering` 用来对照自己规则的启发式过滤器，以及 :numref:`sec_lm_dedup` 的 MinHash 阶段。
- [FineWeb-Edu 数据集卡片](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 给出评分细则（rubric）、分类器（classifier）以及保留文档的份额，也就是 :numref:`sec_lm_quality_filtering` 用更新的标注器重建的配方。[FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) 是它的多语言对应物，其切片被 :numref:`sec_lm_quality_filtering` 与 :numref:`sec_lm_tokenizers` 使用。
- [datasketch](https://github.com/ekzhu/datasketch) 实现 MinHash 与分带（banding），并作为 :numref:`sec_lm_dedup` 的独立核验；[deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) 是后缀数组去重器，该节在一个小样本上写出其方法。
- Hugging Face Hub 的[数据集卡片](https://huggingface.co/docs/hub/datasets-cards)与 [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) 为记录一份语料设定了标准，:numref:`sec_lm_crawl` 的清单与卡片遵循这一标准。

**混合与生成文本**

- [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) 从头到尾规划一个小模型的数据，其中关于混合、退火（annealing）与合成数据（synthetic data）的各章配合 :numref:`sec_lm_data_mixtures` 与 :numref:`sec_lm_synthetic_data`。
- [RegMix](https://github.com/sail-sg/regmix) 与 [DoReMi](https://github.com/sangmichaelxie/doremi) 的参考实现，是 :numref:`sec_lm_data_mixtures` 以缩小规模构建的两种方法的全规模版本；[Dolma 3 池卡片](https://huggingface.co/datasets/allenai/dolma3_pool) 列出该节作为案例研究来读的已发布混合背后的来源。
- [Nemotron-CC-v2](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2) 与 [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) 的卡片描述一份改写过的爬取，以及一份从种子生成的语料，连同它们的生成器、提示（prompt）与许可，也就是 :numref:`sec_lm_synthetic_data` 的两类合成数据。

**分词器**

- `tokenizers` 库的[流水线指南](https://huggingface.co/docs/tokenizers/pipeline)说明归一化器（normalizer）、预分词器（pre-tokenizer）、模型与解码器（decoder），:numref:`sec_lm_tokenizers` 由此组装参考分词器。
- [SentencePiece](https://github.com/google/sentencepiece) 训练 :numref:`sec_lm_tokenizers` 所比较的一元语法（unigram）与 BPE 模型，其文档陈述该节关掉的归一化默认值。
- [minbpe](https://github.com/karpathy/minbpe) 用几百行写出字节级 BPE，是可以与 :numref:`sec_text-sequence` 的分词器并排阅读的第二份实现。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20]{.kicker}

语言模型的数据（Data for Language Models）<br>
**抽取 · 质量过滤器 · 去重 · 混合 · 合成数据 · 分词器**
:::
:::

::: {.slide title="在 9,731 个爬取页面中，大约十分之一进入语料（Of 9,731 Crawled Pages, About One in Ten Reaches the Corpus）"}
[问题]{.kicker}

一份 Common Crawl 归档文件的四分之一，经过前三节：

| 阶段 | 留下的文档 | 节 |
|---|---|---|
| 抽取出文本的 HTML 响应 | 9,286 | 文档抽取 |
| 英语，语言得分至少 0.65 | 3,288 | 文档抽取 |
| 启发式规则之后 | 1,032 | 质量过滤 |
| 精确与近重复去除之后 | 1,014 | 去重 |

::: {.d2l-note}
每一行都是第一个批量之前做出的决定。清单记录每一个决定，做出该决定的那一节测量它去掉了什么。
:::
:::

::: {.slide title="学完本章你将能够（By the End of This Chapter You Can）"}
[目标]{.kicker}

- 从网页归档抽取文本，并测量抽取器丢掉了什么；
- 用规则、以及基于模型标签的分类器来过滤，并审计过滤器删掉了谁的页面；
- 在不必比较每一对的情况下找出近重复，并把测试题挡在训练数据之外；
- 用小型代理运行和噪声底（noise floor）选择域权重；
- 核验模型写出的文本，并在同等代价下把它与真实文本比较；
- 选择词表（vocabulary），并为预训练写出经过核验的词元文件。

**贯穿示例：** 一份 Common Crawl 文件的 256 MiB，与 FineWeb 对同一批记录的文本并排；然后是已发布的 FineWeb-Edu。

**想法：** 把每一个决定记入清单并测量其效果：对抽取、过滤器与去重，看文档；对混合与改写文本，看训练过的小模型。
:::

::: {.slide title="三步：选择文档、给它们加权、把它们切成词元（Three Steps: Choose Documents, Weigh Them, Cut Them into Tokens）"}
[本章地图]{.kicker}

| 步骤 | 节 | 问题 |
|---|---|---|
| 选择文档 | 从网页爬取中抽取文档 | 抽取丢掉了什么，又丢在哪些页面上？ |
| | 质量过滤 | 过滤器去掉了什么，又去掉了谁的页面？ |
| | 去重与去污染 | 怎样在不必比较每一对的情况下找到近副本？ |
| 给它们加权 | 数据混合 | 小型运行能否选出大型运行的域权重？ |
| | 合成与改写数据 | 模型写出的文本何时有帮助？ |
| 切成词元 | 大规模分词器 | 一套词表让每种语言付出什么代价？ |

- **用到：** 字节级 BPE；每字节比特；成对误差条；文本嵌入。
- **下一步：** 参考模型在本章的词元文件上训练。
:::
