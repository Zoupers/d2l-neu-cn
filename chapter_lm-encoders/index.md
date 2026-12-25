# 编码器、嵌入与检索（Encoders, Embeddings and Retrieval）
:label:`chap_lm_encoders`

上一章让我们能用一个已发布的语言模型（language model）做不少事。我们可以加载它，核对它在我们的机器上算出的结果是否与作者在他们的机器上算出的一致，给它写提示（prompt），并给它的得分（score）加上误差条（error bar）。有两个平常的请求仍会难住它。问它本书旧的 `load_array` 辅助函数如何决定要不要打乱数据，它会根据训练（training）时吸收的东西作答。我们将遇到的那个回答流畅却是错的，尽管写明此事的段落就在书里某处。再让它把一个支持台的消息按主题分类，每小时一万条，它会对每一条消息把已解出的例子再读一遍。第一个请求需要一种找到段落的办法。第二个请求需要一个模型，从标签（label）里学一次，然后廉价地给后续数据打标签。

这两个请求都由把文本变成向量（vector）的模型来满足，使得意义相近的文本彼此靠近。这个想法比神经网络（neural network）更早。20 世纪 50 年代的语言学家提出，一个词由其同伴来认识，而 word2vec 让建立在这一想法上的向量可以从数十亿个词里廉价地学到。BERT 从词元（token）两侧的词为每个词元算出一个向量，上面再加一小层就把这些向量变成标签。对比训练（contrastive training）随后教会这类*编码器*（encoder），把一个问题放到回答它的段落旁边。编码器仍在搜索、过滤和标注里承担大量日常工作；一旦它们找到了段落，解码器（decoder）就可以根据训练时从未见过的文档来作答。有一件旧工具在这一切之中仍站得住。搜索引擎的词索引几乎只是在数一个问题与一段文字共有的词，结果却成了在本书上最难被击败的基线（baseline）。

本章分三步走。首先我们计算向量：对词，从共现（co-occurrence）计数来算（:numref:`sec_lm_word_embeddings`）；对上下文中的词元，从一个预训练（pretrained）编码器来算，我们微调（fine-tune）它，并拿它与带提示的解码器对照（:numref:`sec_lm_bert`）；对整段文本，则靠对比训练（:numref:`sec_lm_text_embeddings`）。然后我们用词索引和向量索引一起找段落，并问近似索引为速度放弃了什么（:numref:`sec_lm_retrieval`）。最后我们把找到的内容交给生成器（generator），而当答案回来是错的时，我们追问是哪一阶段把它丢掉的（:numref:`sec_lm_rag`，:numref:`sec_lm_rag_fixes`）。

从第三节起，每个实验都跑在同一份集合上：本书去掉语言模型部分之后，切成段落，并配上我们知道答案和来源段落的问题。起草并核对这些问题的是语言模型，不是人，:numref:`sec_lm_rag` 会说明这可能漏掉什么。`load_array` 那个问题就是其中之一。我们跟着它走：从一次漏掉其段落的搜索，到一个把该段落排在第一的检索器（retriever），再到一个根据书页作答的生成器。语料库（corpus）、检索器和这些问题会在本部分后面再次出现；例如 :numref:`chap_lm_agents` 的智能体（agent）就用这个检索器搜索本书，并自行决定何时搜索。

我们从已发布的编码器出发，并不自己预训练一个；:numref:`sec_transformer` 曾在小规模上展示过那是怎么做的。图像也可以用同样的对比方法与文本放进同一个空间，这里略去。

我们假定读者熟悉 :numref:`chap_transformers` 的 Transformer，以及 :numref:`chap_lm_pretrained` 的提示、评分和成对误差条。我们在一块 24 GB 显存的 GPU 上跑笔记本（notebook），评判答案的评判模型（judge）则用两块，但没有哪个笔记本必须用 GPU。耗时长的计算只做了一次，结果随书发布。每个笔记本取回这些结果，并重算其中一小部分作为核对；没有 GPU 时它走一条更便宜的路径，例子更少或搜索更小，输出会说明走的是哪一条。问题是通过付费 API 起草并核对的，生成器的答案和评判模型的裁决花了数小时 GPU 时间。这些都只记录了一次，因此笔记本回放它们，不调用任何 API。

```toc
:maxdepth: 2

word-embeddings
bert
text-embeddings
retrieval
rag
rag-failures
further-reading
```

## 资源与进一步阅读（Resources and Further Reading） {.unnumbered}

下面的资源配合本章各节，每一条都标明它对应的节。全部都可以在网上免费获得。若只读三份，读 Sentence Transformers 的训练概览、Faiss 维基，以及 Jason Liu 关于改进 RAG 系统的文章：它们合起来覆盖嵌入器（embedder）如何训练、索引如何选择，以及如何决定下一步修什么。建立在本章之上、但本章并不讲授的方法，例如学习得到的稀疏检索（learned sparse retrieval）、延迟交互（late interaction），以及改进检索增强流水线（retrieval-augmented pipeline）的许多办法，收集在 :numref:`sec_lm_encoders_fr`。

**课程**

- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) 从词向量和一份关于它们的第一次作业讲起，也就是 :numref:`sec_lm_word_embeddings` 的材料。它的预训练讲座覆盖 :numref:`sec_lm_bert` 的掩码词元编码器（masked-token encoder），它关于智能体、工具使用和检索增强生成（retrieval-augmented generation）的讲座覆盖 :numref:`sec_lm_rag` 的系统。
- [Berkeley CS288](https://cal-cs288.github.io/sp26) 有关于文本分类（text classification）（:numref:`sec_lm_bert` 的任务）、检索与 RAG，以及实验设计的讲座；实验设计框住了 :numref:`sec_lm_rag_fixes` 里一次只改一处的测量。
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) 把一讲留给检索与 RAG，并附有关于基于检索的语言模型的读物，延伸 :numref:`sec_lm_retrieval` 与 :numref:`sec_lm_rag`。

**图解入门**

- Jay Alammar 的 [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) 画出了跳元模型（skip-gram）的滑动窗口和负样本，可与 :numref:`sec_lm_word_embeddings` 对照着读。
- 他的 [The Illustrated BERT](https://jalammar.github.io/illustrated-bert/) 画出了掩码词元编码器的输入布局和任务头（task head），与 :numref:`sec_lm_bert` 所用的一致。
- 模型作者的 [ModernBERT announcement](https://huggingface.co/blog/modernbert) 解释了 :numref:`sec_lm_bert` 所用编码器的设计，包括该节略去的两项选择：去填充（unpadding）及其注意力计算核（attention kernel）。

**库及其文档**

- [Sentence Transformers documentation](https://sbert.net/) 及其 [training overview](https://sbert.net/docs/sentence_transformer/training_overview.html) 描述了 :numref:`sec_lm_text_embeddings` 用来核对推导的那个库，以及该节的对比损失（contrastive loss）、Matryoshka 训练和量化向量（quantized vector）。
- [Faiss wiki](https://github.com/facebookresearch/faiss/wiki) 解释 :numref:`sec_lm_retrieval` 的倒排文件（inverted file）、乘积量化器（product quantizer）和图，如何给它们的一种组合命名，以及如何按给定规模的集合来选一种。
- [Pyserini](https://github.com/castorini/pyserini) 提供 BM25 和其他词索引基线，设置可复现；[BEIR](https://github.com/beir-cellar/beir) 在多种集合上评估检索器，这正是 :numref:`sec_lm_retrieval` 那条警告背后的测试：在一个集合上训练的稠密检索器（dense retriever），在另一个集合上可能落到 BM25 之下。

**构建检索增强系统**

- Jason Liu 的 [Systematically Improving Your RAG](https://jxnl.co/writing/2024/05/22/systematically-improving-your-rag/) 和 Eugene Yan 的 [Patterns for Building LLM-based Systems and Products](https://eugeneyan.com/writing/llm-patterns/) 把流水线的检索与生成分开并分别测量，这正是 :numref:`sec_lm_rag` 与 :numref:`sec_lm_rag_fixes` 在本书上做的分解。
- Hugging Face cookbook 的 [Advanced RAG](https://huggingface.co/learn/cookbook/advanced_rag) 在一个笔记本里搭出完整流水线，可与 :numref:`sec_lm_rag` 的流水线并排放，逐阶段比较。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19]{.kicker}

编码器、嵌入与检索（Encoders, Embeddings and Retrieval）<br>
**词向量 · 预训练编码器 · 文本嵌入 · 稀疏、稠密与近似检索 · 检索增强生成**
:::
:::

::: {.slide title="找到一段文字、给一条数据流打标签，都是编码器的工作（Finding a Passage and Labeling a Stream Are Jobs for Encoders）"}
[问题]{.kicker}

| 请求 | 带提示的解码器 |
|---|---|
| 书中的 `load_array` 如何决定要不要打乱？ | 没有书时，Qwen3.5-9B 编造了一个 `shuffle` 参数；答案只是 5,324 个段落中的一段 |
| 每小时给 10,000 条支持消息打标签 | 对每一项都重读它的 8 个已解例子：每项约 1,500 个词元，而微调后的编码器只需 40 个 |

::: {.d2l-note}
两项工作都需要把相关文本放到一起的向量：搜索时每个段落一个，给小型标注头用时每个词元一个。
:::
:::

::: {.slide title="学完本章，你能够（By the End of This Chapter You Can）"}
[目标]{.kicker}

- 说出词向量分解的是文本的哪一种统计量，并加以核对；
- 为句子、句对和标注微调编码器，并说明它何时胜过提示；
- 用对比方式训练文本嵌入器，并解释原始池化（pooled）向量为何检索很差；
- 构建 BM25 与稠密检索，融合它们的排序并重排序；
- 按召回率（recall）、延迟（latency）和字节数选择近似索引；
- 逐阶段测量检索增强生成器，并定位它的失败。

**贯穿例子：** 本书，5,324 个段落，以及 220 个已知来源的问题，由模型起草并核对；`load_array` 那个问题贯穿各套幻灯片。

**想法：** 把文本变成把相关文本放到一起的向量，然后快速找到靠近的那些。
:::

::: {.slide title="三个步骤：向量、查找、使用找到的内容（Three Movements: Vectors, Finding, Using What Is Found）"}
[本章地图]{.kicker}

| 步骤 | 节 | 问题 |
|---|---|---|
| 向量 | 词嵌入 | 词向量分解的是哪一种统计量？ |
| | 预训练编码器 | 微调后的编码器何时胜过提示？ |
| | 来自对比训练的文本嵌入 | 池化状态在训练之前为何检索很差？ |
| 查找 | 稀疏、稠密与近似检索 | 向量必须越过哪条地板，索引又用什么换速度？ |
| 使用找到的内容 | 检索增强生成 | 系统的每一阶段如何测量？ |
| | RAG 中的失败与修复 | 每个错误答案是哪一阶段丢掉的，事先选定的修复有没有帮助？ |

- **用到：** Transformer；提示、评分与误差条。
- **略过：** 预训练一个编码器、会搜索的智能体、图像。
:::
