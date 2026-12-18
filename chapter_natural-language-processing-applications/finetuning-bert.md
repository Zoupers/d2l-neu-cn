# 为序列级与词元级应用微调 BERT（Fine-Tuning BERT for Sequence-Level and Token-Level Applications）
:label:`sec_finetuning-bert`

在本章前面各节里，我们为自然语言处理（natural language processing）的不同应用设计了不同的模型，例如基于循环神经网络（recurrent neural network, RNN）、卷积神经网络（convolutional neural network）、注意力（attention）和多层感知机（multilayer perceptron, MLP）的模型。空间或时间受限时，这些模型很有用。然而，为每一个自然语言处理任务都专门打造一个模型，实际上并不可行。在 :numref:`sec_bert` 中，我们介绍了预训练（pretraining）模型 BERT。它对广泛的自然语言处理任务只需要极少的架构改动。一方面，在它被提出之时，BERT 提升了多项自然语言处理任务上当时的最优结果（state of the art）。另一方面，如 :numref:`sec_bert-pretraining` 所指出的，原始 BERT 的两个版本分别有 1.1 亿和 3.4 亿个参数（parameter）。因此，当计算资源充足时，可以考虑把 BERT 微调到下游（downstream）的自然语言处理应用上。

下面，我们把一部分自然语言处理应用概括为序列级与词元级。在序列级，我们介绍如何把文本输入的 BERT 表示变换成输出标签（label），用于单文本分类，以及文本对的分类或回归。在词元级，我们会简要介绍文本标注和问答等新应用，并说明 BERT 怎样表示它们的输入，又怎样变换成输出标签。微调时，BERT 在不同应用之间所要求的「极少的架构改动」，就是额外加进的全连接层（fully connected layer）。在下游应用的监督学习（supervised learning）里，这些额外层的参数从头学起，而预训练 BERT 模型中的全部参数则参与微调。

## 单文本分类（Single Text Classification）

*单文本分类*以单条文本序列（text sequence）为输入，输出它的分类结果。除了本章已经讨论过的情感分析（sentiment analysis），语言可接受性语料库（Corpus of Linguistic Acceptability, CoLA）也是一个单文本分类数据集，用来判断给定的句子在语法上是否可接受 :cite:`Warstadt.Singh.Bowman.2019`。例如，“I should study.” 可以接受，而 “I should studying.” 不可以。

![为情感分析、测试语言可接受性等单文本分类应用微调 BERT。设输入的单条文本有六个词元（token）。](../img/bert-one-seq.svg)
:label:`fig_bert-one-seq`

:numref:`sec_bert` 描述了 BERT 的输入表示。BERT 的输入序列既能无歧义地表示单条文本，也能表示文本对（text pair）。其中，特殊分类词元（special classification token）“&lt;cls&gt;” 用于序列分类，特殊分类词元 “&lt;sep&gt;” 标出单条文本的结尾，或者把一对文本分开。如 :numref:`fig_bert-one-seq` 所示，在单文本分类中，“&lt;cls&gt;” 的 BERT 表示编码了整条输入文本序列的信息。作为这条单文本的表示，它会被送进一个由全连接层，也就是稠密层（dense layer），组成的小型多层感知机，输出全部离散标签值的分布。

## 文本对分类或回归（Text Pair Classification or Regression）

本章也考察过自然语言推断（natural language inference）。它属于*文本对分类*（text pair classification），也就是对一对文本进行分类的一类应用。

*语义文本相似度*（semantic textual similarity）同样以一对文本为输入，但输出的是连续值，是一项常见的*文本对回归*（text pair regression）任务。它度量句子之间的语义相似度（semantic similarity）。例如，在语义文本相似度基准（Semantic Textual Similarity Benchmark）数据集中，一对句子的相似度分数是从 0（含义没有重叠）到 5（含义等价）的有序量表（ordinal scale） :cite:`Cer.Diab.Agirre.ea.2017`。目标就是预测这些分数。该数据集中的例子包括（句子 1、句子 2、相似度分数）：

* “A plane is taking off.”，“An air plane is taking off.”，5.000；
* “A woman is eating something.”，“A woman is eating meat.”，3.000；
* “A woman is dancing.”，“A man is talking.”，0.000。

![为自然语言推断、语义文本相似度等文本对分类或回归应用微调 BERT。设输入的文本对分别有两个和三个词元。](../img/bert-two-seqs.svg)
:label:`fig_bert-two-seqs`

与 :numref:`fig_bert-one-seq` 中的单文本分类相比，:numref:`fig_bert-two-seqs` 里为文本对分类微调 BERT，差别在于输入表示。对语义文本相似度这类文本对回归任务，只需很小的改动，例如输出一个连续的标签值，并使用均方损失（mean squared loss）。这些都是回归（regression）里常见的做法。

## 文本标注（Text Tagging）

现在来看词元级的任务，例如*文本标注*（text tagging）：每个词元都被赋予一个标签。在文本标注任务中，*词性标注*（part-of-speech tagging）按照词在句中的角色，给每个词一个词性标记（part-of-speech tag），例如形容词和限定词（determiner）。例如，按照 Penn Treebank II 标记集，句子 “John Smith 's car is new” 应当标成 “NNP（名词，专有、单数） NNP POS（所有格词尾） NN（名词，单数或物质名词） VBZ（动词，第三人称单数现在时） JJ（形容词）”。

![为词性标注等文本标注应用微调 BERT。设输入的单条文本有六个词元。](../img/bert-tagging.svg)
:label:`fig_bert-tagging`

:numref:`fig_bert-tagging` 说明了怎样为文本标注应用微调 BERT。与 :numref:`fig_bert-one-seq` 相比，唯一的区别是：在文本标注中，输入文本*每一个词元*的 BERT 表示都被送进同一组额外的全连接层，以输出该词元的标签，例如一个词性标记。

## 问答（Question Answering）

另一项词元级应用是*问答*（question answering），它反映的是阅读理解（reading comprehension）的能力。例如，斯坦福问答数据集（Stanford Question Answering Dataset, SQuAD v1.1）由阅读篇章和问题组成，每个问题的答案只是该问题所针对的篇章里的一段文本片段（text span） :cite:`Rajpurkar.Zhang.Lopyrev.ea.2016`。举个例子，考虑这样一段篇章：“Some experts report that a mask's efficacy is inconclusive. However, mask makers insist that their products, such as N95 respirator masks, can guard against the virus.” 以及问题 “Who says that N95 respirator masks can guard against the virus?”。答案应当是篇章中的文本片段 “mask makers”。因此，SQuAD v1.1 的目标，是在给定问题和篇章这一对文本时，预测篇章里该文本片段的起点和终点。

![为问答微调 BERT。设输入的文本对分别有两个和三个词元。](../img/bert-qa.svg)
:label:`fig_bert-qa`

为问答微调 BERT 时，问题和篇章分别被打包成 BERT 输入中的第一条和第二条文本序列。为了预测文本片段起点所在的位置，同一个额外的全连接层会把篇章中位置 $i$ 上任一词元的 BERT 表示变换成标量得分（score） $s_i$。篇章里全部词元的这些得分再经过 softmax，变成一个概率分布，于是篇章中每个位置 $i$ 都得到一个概率 $p_i$，表示它作为文本片段起点的概率。预测文本片段的终点与上面相同，只是那一层额外全连接层的参数与预测起点所用的参数彼此独立。预测终点时，位置 $i$ 上的任一篇章词元都由同一个全连接层变换成标量得分 $e_i$。:numref:`fig_bert-qa` 画出了为问答微调 BERT 的做法。

对问答来说，监督学习的训练目标直截了当：最大化真实（ground-truth）起点位置和终点位置的对数似然（log-likelihood）。预测片段时，可以对从位置 $i$ 到位置 $j$（$i \leq j$）的一个合法片段计算得分 $s_i + e_j$，并输出得分最高的那个片段。

## 小结

* 对序列级和词元级的自然语言处理应用，BERT 只需要极少的架构改动（额外的全连接层）。这类应用包括单文本分类（例如情感分析，以及测试语言可接受性）、文本对分类或回归（例如自然语言推断和语义文本相似度）、文本标注（例如词性标注）和问答。
* 在下游应用的监督学习中，额外层的参数从头学起，预训练 BERT 模型中的全部参数则参与微调。

## 练习

1. 取 BERT base。它的隐藏大小（hidden size）为 768，参数大约 1.1 亿。对下面每一种输出层，数出微调时从头学习的参数个数，并把这个数目写成 BERT base 参数量的一个比例：接在 “&lt;cls&gt;” 表示上、用于二分类情感分类的单个全连接层，以及用于三分类自然语言推断的单个全连接层；标记集含 45 个标记时的标注层；问答所用的起点层和终点层。说明起点层与终点层的偏置（bias）既不改变起点概率 $p_i$，也不改变终点概率，因此问答只需要 $2 \times 768$ 个新参数。
1. 问答在 $i \leq j$ 的条件下，预测得分 $s_i + e_j$ 最大的、从位置 $i$ 到位置 $j$ 的片段。
    1. 设 $p_i$ 和 $q_j$ 是由这些得分算出的、起点位置 $i$ 与终点位置 $j$ 的 softmax 概率。说明预测出的片段，在全部合法片段上最大化 $p_i q_j$。
    1. 含 $n$ 个词元的篇章有 $n(n+1)/2$ 个合法片段。给出一个在 $O(n)$ 时间内找出最佳片段的算法。
    1. 答案通常很短，因此系统还会要求 $j - i < L$。把你的算法扩展到这条约束，同时保持 $O(n)$ 时间；并数一数，当 $n = 384$、$L = 30$ 时，在有这条约束和没有这条约束的情况下，对全部合法片段的搜索各要计算多少个片段。
1. 我们来为新闻文章设计一个搜索引擎算法。系统收到一条查询（query），例如 “oil industry during the coronavirus outbreak”，就应当返回与该查询最相关的新闻文章，并排成一个有序列表。假设我们有一个巨大的新闻文章池，以及大量查询。为简化问题，假设每条查询最相关的那篇文章已经被标出。在这个算法的设计里，怎样用上负采样（negative sampling）（见 :numref:`subsec_negative-sampling`）和 BERT？
1. 怎样借助 BERT 来训练语言模型（language model）？
1. 机器翻译（machine translation）里能否用上 BERT？

[讨论](https://d2l.discourse.group/t/396)
