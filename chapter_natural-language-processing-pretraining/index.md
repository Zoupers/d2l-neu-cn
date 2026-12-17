# 自然语言处理：预训练（Natural Language Processing: Pretraining）
:label:`chap_nlp_pretrain`

人需要交流。出于人类处境里的这一基本需要，每天都会产生大量书面文本。社交媒体、聊天应用、电子邮件、产品评论、新闻报道、研究论文和书籍里都有丰富的文本，让计算机读懂它们，从而提供帮助，或基于人类语言做出决策，就变得至关重要。

*自然语言处理*研究的是计算机与人借助自然语言进行的交互。实践中，用自然语言处理技术来处理和分析文本（人类的自然语言）数据非常普遍，例如 :numref:`sec_language-model` 里的语言模型（language model），以及 :numref:`sec_seq2seq` 里的机器翻译（machine translation）模型。

要理解文本，可以从学习它的表示（representation）入手。利用大规模语料库（corpus）里已有的文本序列（sequence），*自监督学习*（self-supervised learning）被广泛用来预训练文本表示，例如用周围文本的某一部分，去预测其中隐藏的另一部分。这样，模型就能从*海量*文本数据里得到监督，而不必付出*昂贵*的标注（labeling）代价。

本章将会看到：把每个词或每个子词（subword）都当作一个单独的词元（token）时，每个词元的表示都可以在大规模语料库上用 word2vec、GloVe 或子词嵌入（subword embedding）模型来预训练。预训练之后，每个词元的表示可以是一个向量（vector），可是它不随上下文（context）改变。例如，“bank”在 “go to the bank to deposit some money” 和 “go to the bank to sit down” 里的向量表示是同一个。因此，更晚近的许多预训练模型会让同一个词元的表示随不同的上下文而变。其中之一是 BERT，一个深得多的、基于 Transformer 编码器（encoder）的自监督模型。本章聚焦于如何为文本预训练这样的表示，如 :numref:`fig_nlp-map-pretrain` 所标出的那样。

![预训练的文本表示可以送进各种深度学习（deep learning）架构，用于不同的下游（downstream）自然语言处理应用。本章聚焦于上游（upstream）的文本表示预训练。](../img/nlp-map-pretrain.svg)
:label:`fig_nlp-map-pretrain`

从全局来看，:numref:`fig_nlp-map-pretrain` 表明，这些预训练的文本表示可以送进多种深度学习架构，用于不同的下游自然语言处理应用。我们将在 :numref:`chap_nlp_app` 里讨论它们。

```toc
:maxdepth: 2

word2vec
approx-training
word-embedding-dataset
word2vec-pretraining
glove
subword-embedding
similarity-analogy
bert
bert-dataset
bert-pretraining

```
