# 自然语言处理：应用（Natural Language Processing: Applications）
:label:`chap_nlp_app`

在 :numref:`chap_nlp_pretrain` 中，我们已经看到如何表示文本序列里的词元（token），并训练这些表征（representation）。这样的预训练（pretraining）文本表征可以送进各种模型（model），用于不同的下游（downstream）自然语言处理任务。

事实上，前面几章已经讨论过一些*不做预训练*的自然语言处理应用，目的只是讲解深度学习（deep learning）的架构（architecture）。例如在 :numref:`chap_rnn` 里，我们依靠循环神经网络（recurrent neural network, RNN）设计语言模型（language model），生成类似中篇小说的文本。在 :numref:`chap_transformers` 和 :numref:`chap_modern_rnn` 里，我们也设计了基于 Transformer 的、以及循环的编码器–解码器（encoder--decoder）模型，用于机器翻译（machine translation）这类序列到序列（sequence-to-sequence）任务。

不过，本书并不打算面面俱到地覆盖全部这类应用。我们关注的是*如何把语言的（深度）表征学习（representation learning）用来解决自然语言处理问题*。给定预训练的文本表征，本章将探讨两个流行且有代表性的下游自然语言处理任务：情感分析（sentiment analysis）和自然语言推断（natural language inference, NLI）。前者分析单条文本（single text），后者分析文本对（text pair）之间的关系。

![预训练的文本表征可以送进各种深度学习架构，用于不同的下游自然语言处理应用。本章关注如何为不同的下游自然语言处理应用设计模型。](../img/nlp-map-app.svg)
:label:`fig_nlp-map-app`

如 :numref:`fig_nlp-map-app` 所示，本章着重说明，如何用不同类型的深度学习架构来设计自然语言处理模型，例如多层感知机（multilayer perceptron, MLP）、卷积神经网络（convolutional neural network, CNN）、循环神经网络和注意力（attention）。:numref:`fig_nlp-map-app` 中的任一应用，都可以把任意一种预训练文本表征和任意一种架构组合起来；我们只挑选若干有代表性的组合。具体而言，情感分析将考察基于循环神经网络和卷积神经网络的流行架构。自然语言推断则选用注意力和多层感知机，说明如何分析文本对。最后，我们介绍如何把一个预训练的 BERT 模型微调（fine-tuning）到相当广的自然语言处理应用上，包括序列级（sequence level）（单文本分类（single text classification）和文本对分类（text pair classification））以及词元级（token level）（文本标注（text tagging）和问答（question answering））。作为一个具体的实证例子，我们将把 BERT 微调到自然语言推断上。

正如 :numref:`sec_bert` 所介绍的，BERT 只需极少的架构改动，就能覆盖相当广的自然语言处理应用。这一好处的代价是，下游应用要微调数量巨大的 BERT 参数（parameter）。当空间或时间有限时，那些基于多层感知机、卷积神经网络、循环神经网络和注意力专门设计的模型更为可行。下面我们从情感分析这一应用开始，分别说明基于循环神经网络和卷积神经网络的模型设计。

```toc
:maxdepth: 2

sentiment-analysis-and-dataset
sentiment-analysis-rnn
sentiment-analysis-cnn
natural-language-inference-and-dataset
natural-language-inference-attention
finetuning-bert
natural-language-inference-bert
```

