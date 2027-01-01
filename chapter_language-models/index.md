# 语言模型（Language Models）

::: {.content-hidden when-profile="staging"}
这一部分将讲解现代语言模型（language model）如何构建、如何在多台机器上扩展、如何适配（adapt）、对齐（align）并对外服务（serve）。它的新章节正在撰写。在它们就绪之前，这一部分先放本书第一版的两章自然语言处理（natural language processing）：:numref:`chap_nlp_pretrain` 在大规模文本语料（corpus）上预训练（pretrain）词向量（word vector）（word2vec、GloVe、子词嵌入（subword embedding））和 BERT，:numref:`chap_nlp_app` 则用这些表示做情感分析（sentiment analysis）和自然语言推断（natural language inference）。
:::

::: {.content-visible when-profile="staging"}
这一部分讲解现代语言模型如何构建、如何在多台机器上扩展、如何适配、对齐、延伸到工具与多步任务、压缩并对外服务，以及当前的架构如何离开*进阶*部分里搭起来的 Transformer。它从*进阶*停下的地方开始。

<!-- Part introduction still to be written: 250 to 400 words with the route as
questions (docs/llm/language_models_part_plan.md, "Changes outside this part").
The two sentences above are the plan's "Goal", verbatim. The chapters of this
part are skeletons whose files carry the plan entry for each section as an
author brief. -->
:::
