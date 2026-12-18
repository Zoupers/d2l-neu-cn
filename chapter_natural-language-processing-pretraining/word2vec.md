# 词嵌入：word2vec（Word Embedding: word2vec）
:label:`sec_word2vec`

自然语言是用来表达意义的复杂系统。在这个系统里，词是意义的基本单位。顾名思义，*词向量*（word vector）是用来表示词的向量，也可以看成词的特征向量（feature vector）或表示（representation）。把词映射到实向量的技术称为*词嵌入*（word embedding）。近年来，词嵌入逐渐成为自然语言处理（natural language processing）的基础知识。

## 独热向量是个糟糕的选择（One-Hot Vectors Are a Bad Choice）

:numref:`sec_rnn-scratch` 里用独热（one-hot）向量表示词。设词表（dictionary）中不同词的个数，也就是词表大小，为 $N$，每个词对应从 $0$ 到 $N-1$ 的一个不同整数（索引）。要得到索引为 $i$ 的任意词的独热向量表示，就构造一个长度为 $N$、元素全为 0 的向量，并把位置 $i$ 上的元素设为 1。这样，每个词都表示成长度为 $N$ 的向量，神经网络（neural network）可以直接拿来用。

独热词向量虽然容易构造，通常却不是好的选择。一个主要原因是，独热词向量无法准确表达不同词之间的相似度，例如我们常用的*余弦相似度*（cosine similarity）。对向量 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$，其余弦相似度就是它们夹角的余弦：

$$\frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|} \in [-1, 1].$$

任意两个不同词的独热向量，余弦相似度都是 0，因此独热向量编码不了词与词之间的相似。

## 自监督的 word2vec（Self-Supervised word2vec）

[word2vec](https://code.google.com/archive/p/word2vec/) 工具正是为了解决上面的问题而提出的。它把每个词映射到一个固定长度的向量，这些向量能更好地表达不同词之间的相似和类比（analogy）关系。word2vec 工具包含两个模型，即*跳元模型*（skip-gram） :cite:`Mikolov.Sutskever.Chen.ea.2013` 和*连续词袋*（continuous bag of words, CBOW） :cite:`Mikolov.Chen.Corrado.ea.2013`。要得到语义上有意义的表示，它们的训练（training）依赖条件概率（conditional probability），可以看成是在语料库（corpus）里，用周围的一些词去预测另一些词。监督来自没有标签（label）的数据，因此跳元模型和连续词袋都是自监督（self-supervised）模型。

下面介绍这两个模型，以及它们的训练方法。

## 跳元模型（The Skip-Gram Model）
:label:`subsec_skip-gram`

跳元模型假设，一个词可以用来生成文本序列中它周围的词。以文本序列 “the”、“man”、“loves”、“his”、“son” 为例。把 “loves” 选作*中心词*（center word），并把上下文窗口（context window）的大小设为 2。如 :numref:`fig_skip_gram` 所示，给定中心词 “loves”，跳元模型考虑生成*上下文词*（context word）“the”、“man”、“his” 和 “son” 的条件概率，这些词离中心词都不超过 2 个词：

$$P(\textrm{"the"},\textrm{"man"},\textrm{"his"},\textrm{"son"}\mid\textrm{"loves"}).$$

假定给定中心词之后，上下文词独立生成（也就是条件独立（conditional independence））。这时，上面的条件概率可以改写成

$$P(\textrm{"the"}\mid\textrm{"loves"})\cdot P(\textrm{"man"}\mid\textrm{"loves"})\cdot P(\textrm{"his"}\mid\textrm{"loves"})\cdot P(\textrm{"son"}\mid\textrm{"loves"}).$$

![给定中心词，跳元模型考虑生成周围上下文词的条件概率。](../img/skip-gram.svg)
:label:`fig_skip_gram`

在跳元模型里，每个词有两个 $d$ 维向量表示，用来计算条件概率。具体地说，对词表中索引为 $i$ 的任意词，把它用作*中心*词和*上下文*词时的两个向量分别记为 $\mathbf{v}_i\in\mathbb{R}^d$ 和 $\mathbf{u}_i\in\mathbb{R}^d$。给定中心词 $w_c$（词表中的索引为 $c$），生成任意上下文词 $w_o$（词表中的索引为 $o$）的条件概率，可以用向量点积（dot product）上的 softmax 运算来建模：

$$P(w_o \mid w_c) = \frac{\exp(\mathbf{u}_o^\top \mathbf{v}_c)}{ \sum_{i \in \mathcal{V}} \exp(\mathbf{u}_i^\top \mathbf{v}_c)},$$
:eqlabel:`eq_skip-gram-softmax`

其中词表索引集 $\mathcal{V} = \{0, 1, \ldots, |\mathcal{V}|-1\}$。给定长度为 $T$ 的文本序列，把时间步 $t$ 上的词记为 $w^{(t)}$。假定给定任意中心词，上下文词都独立生成。上下文窗口大小为 $m$ 时，跳元模型的似然函数（likelihood function）是给定任意中心词、生成全部上下文词的概率：

$$ \prod_{t=1}^{T} \prod_{-m \leq j \leq m,\ j \neq 0} P(w^{(t+j)} \mid w^{(t)}),$$

小于 $1$ 或大于 $T$ 的任何时间步都可以略去。

### 训练（Training）

跳元模型的参数（parameter）是词表中每个词的中心词向量和上下文词向量。训练时，通过最大化似然函数来学习模型参数，也就是最大似然估计（maximum likelihood estimation）。这等价于最小化下面的损失函数（loss function）：

$$ - \sum_{t=1}^{T} \sum_{-m \leq j \leq m,\ j \neq 0} \log P(w^{(t+j)} \mid w^{(t)}).$$

用随机梯度下降（stochastic gradient descent）最小化损失时，每次迭代可以随机采样一段较短的子序列，算出这段子序列的（随机）梯度（gradient），用来更新模型参数。要计算这个（随机）梯度，需要得到对数条件概率关于中心词向量和上下文词向量的梯度。一般地，根据 :eqref:`eq_skip-gram-softmax`，任意一对中心词 $w_c$ 与上下文词 $w_o$ 的对数条件概率是

$$\log P(w_o \mid w_c) =\mathbf{u}_o^\top \mathbf{v}_c - \log\left(\sum_{i \in \mathcal{V}} \exp(\mathbf{u}_i^\top \mathbf{v}_c)\right).$$
:eqlabel:`eq_skip-gram-log`

求导可得它关于中心词向量 $\mathbf{v}_c$ 的梯度

$$\begin{aligned}\frac{\partial \log P(w_o \mid w_c)}{\partial \mathbf{v}_c}&= \mathbf{u}_o - \frac{\sum_{j \in \mathcal{V}} \exp(\mathbf{u}_j^\top \mathbf{v}_c)\mathbf{u}_j}{\sum_{i \in \mathcal{V}} \exp(\mathbf{u}_i^\top \mathbf{v}_c)}\\&= \mathbf{u}_o - \sum_{j \in \mathcal{V}} \left(\frac{\exp(\mathbf{u}_j^\top \mathbf{v}_c)}{ \sum_{i \in \mathcal{V}} \exp(\mathbf{u}_i^\top \mathbf{v}_c)}\right) \mathbf{u}_j\\&= \mathbf{u}_o - \sum_{j \in \mathcal{V}} P(w_j \mid w_c) \mathbf{u}_j.\end{aligned}$$
:eqlabel:`eq_skip-gram-grad`

注意，计算 :eqref:`eq_skip-gram-grad` 需要以 $w_c$ 为中心词时、词表中每一个词的条件概率。其他词向量的梯度可以用同样的方法得到。

训练之后，对词表中索引为 $i$ 的任意词，我们同时得到词向量 $\mathbf{v}_i$（作为中心词）和 $\mathbf{u}_i$（作为上下文词）。在自然语言处理的应用里，通常把跳元模型的中心词向量用作词的表示。

## 连续词袋模型（Continuous Bag of Words, CBOW）

连续词袋模型与跳元模型相似。与跳元模型的主要差别在于，连续词袋模型假设中心词是根据文本序列中它周围的上下文词生成的。例如，在同一个文本序列 “the”、“man”、“loves”、“his” 和 “son” 里，以 “loves” 为中心词、上下文窗口大小为 2，连续词袋模型考虑的是：根据上下文词 “the”、“man”、“his” 和 “son”，生成中心词 “loves” 的条件概率（如 :numref:`fig_cbow` 所示），即

$$P(\textrm{"loves"}\mid\textrm{"the"},\textrm{"man"},\textrm{"his"},\textrm{"son"}).$$

![给定周围的上下文词，连续词袋模型考虑生成中心词的条件概率。](../img/cbow.svg)
:label:`fig_cbow`

连续词袋模型里有多个上下文词，计算条件概率时要把这些上下文词向量取平均。具体地说，对词表中索引为 $i$ 的任意词，把它用作*上下文*词和*中心*词时的两个向量分别记为 $\mathbf{v}_i\in\mathbb{R}^d$ 和 $\mathbf{u}_i\in\mathbb{R}^d$（含义与跳元模型对调）。给定它周围的上下文词 $w_{o_1}, \ldots, w_{o_{2m}}$（词表中的索引为 $o_1, \ldots, o_{2m}$），生成任意中心词 $w_c$（词表中的索引为 $c$）的条件概率可以建模为

$$P(w_c \mid w_{o_1}, \ldots, w_{o_{2m}}) = \frac{\exp\left(\frac{1}{2m}\mathbf{u}_c^\top (\mathbf{v}_{o_1} + \ldots + \mathbf{v}_{o_{2m}}) \right)}{ \sum_{i \in \mathcal{V}} \exp\left(\frac{1}{2m}\mathbf{u}_i^\top (\mathbf{v}_{o_1} + \ldots + \mathbf{v}_{o_{2m}}) \right)}.$$
:eqlabel:`eq_cbow-full`

为简洁起见，令 $\mathcal{W}_o= \{w_{o_1}, \ldots, w_{o_{2m}}\}$，$\bar{\mathbf{v}}_o = \left(\mathbf{v}_{o_1} + \ldots + \mathbf{v}_{o_{2m}} \right)/(2m)$。于是 :eqref:`eq_cbow-full` 可以简化为

$$P(w_c \mid \mathcal{W}_o) = \frac{\exp\left(\mathbf{u}_c^\top \bar{\mathbf{v}}_o\right)}{\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^\top \bar{\mathbf{v}}_o\right)}.$$

给定长度为 $T$ 的文本序列，把时间步 $t$ 上的词记为 $w^{(t)}$。上下文窗口大小为 $m$ 时，连续词袋模型的似然函数是给定各自的上下文词、生成全部中心词的概率：

$$ \prod_{t=1}^{T}  P(w^{(t)} \mid  w^{(t-m)}, \ldots, w^{(t-1)}, w^{(t+1)}, \ldots, w^{(t+m)}).$$

### 训练（Training）

训练连续词袋模型，与训练跳元模型几乎相同。连续词袋模型的最大似然估计等价于最小化下面的损失函数：

$$  -\sum_{t=1}^T \log P(w^{(t)} \mid  w^{(t-m)}, \ldots, w^{(t-1)}, w^{(t+1)}, \ldots, w^{(t+m)}).$$

注意

$$\log\,P(w_c \mid \mathcal{W}_o) = \mathbf{u}_c^\top \bar{\mathbf{v}}_o - \log\,\left(\sum_{i \in \mathcal{V}} \exp\left(\mathbf{u}_i^\top \bar{\mathbf{v}}_o\right)\right).$$

求导可得它关于任意上下文词向量 $\mathbf{v}_{o_i}$（$i = 1, \ldots, 2m$）的梯度

$$
\begin{aligned}
\frac{\partial \log\, P(w_c \mid \mathcal{W}_o)}{\partial \mathbf{v}_{o_i}}
&= \frac{1}{2m} \left(\mathbf{u}_c - \sum_{j \in \mathcal{V}} \frac{\exp(\mathbf{u}_j^\top \bar{\mathbf{v}}_o)\mathbf{u}_j}{ \sum_{i \in \mathcal{V}} \exp(\mathbf{u}_i^\top \bar{\mathbf{v}}_o)} \right) \\
&= \frac{1}{2m}\left(\mathbf{u}_c - \sum_{j \in \mathcal{V}} P(w_j \mid \mathcal{W}_o) \mathbf{u}_j \right).
\end{aligned}
$$
:eqlabel:`eq_cbow-gradient`

其他词向量的梯度可以用同样的方法得到。与跳元模型不同，连续词袋模型通常把上下文词向量用作词的表示。

## 小结

* 词向量是用来表示词的向量，也可以看成词的特征向量或表示。把词映射到实向量的技术称为词嵌入。
* word2vec 工具同时包含跳元模型和连续词袋模型。
* 跳元模型假设一个词可以用来生成文本序列中它周围的词；连续词袋模型则假设中心词是根据它周围的上下文词生成的。

## 练习

1. 计算每个梯度的计算复杂度是多少？词表很大时会出什么问题？
1. 英语里有些固定短语由多个词组成，例如 “new york”。怎样训练它们的词向量？提示：见 word2vec 论文 :cite:`Mikolov.Sutskever.Chen.ea.2013` 的第 4 节。
1. 以跳元模型为例，回头看 word2vec 的设计。跳元模型里两个词向量的点积和余弦相似度是什么关系？对一对语义相近的词，为什么它们的词向量（由跳元模型训练得到）的余弦相似度可能很高？
1. 考虑对一份有 $T$ 个词元的语料库扫一遍，上下文窗口大小为 $m$，语料库的两端忽略不计。
    1. 这一遍里，跳元模型要计算多少个条件概率，连续词袋模型又要计算多少个？证明：跳元模型里共用一个中心词的那 $2m$ 个概率，也共用 :eqref:`eq_skip-gram-softmax` 的分母，并数一数每个模型每一遍需要对 $\mathcal{V}$ 做多少次求和。
    1. 词 $w$ 的每一次出现，都落在 $2m$ 个中心词的上下文窗口里。比较这一次出现给 $w$ 的表示、在两个模型里分别带来的梯度：跳元模型中它的中心词向量（:eqref:`eq_skip-gram-grad`），以及连续词袋模型中它的上下文词向量（:eqref:`eq_cbow-gradient`）。
    1. 上面链接的 word2vec 项目页报告说，连续词袋模型训练起来要快好几倍，而跳元模型对稀有词的表示更好。假定每个条件概率都可以按不随 $|\mathcal{V}|$ 增长的代价来近似（下一节说明做法），解释这两个观察。
1. 把上下文词 $w_o$ 的独热向量记为 $\mathbf{y}$，把 :eqref:`eq_skip-gram-softmax` 给出的概率 $P(w_j \mid w_c)$（$j \in \mathcal{V}$）所成的向量记为 $\hat{\mathbf{y}}$。
    1. 对 $j = o$ 和 $j \neq o$ 两种情形，推导 $\partial \log P(w_o \mid w_c) / \partial \mathbf{u}_j$，并把两种情形写成关于 $\mathbf{y}$、$\hat{\mathbf{y}}$ 和 $\mathbf{v}_c$ 的同一个表达式。
    1. 从一个（中心词，上下文词）对出发，有多少个上下文词向量得到非零梯度，又有多少个中心词向量得到非零梯度？
    1. 证明关于全部上下文词向量的梯度之和为零。这对随机梯度下降过程中上下文词向量的均值意味着什么？
    1. 证明把同一个向量 $\mathbf{a}$ 加到每个 $\mathbf{u}_i$ 上时，:eqref:`eq_skip-gram-softmax` 不变。因此，训练得到的上下文词向量有哪一条性质并不由训练数据决定？

   *改编自 Stanford CS224N，
   [Assignment 2](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/assignments/a2.pdf)，
   习题 1(c)。*

[讨论](https://d2l.discourse.group/t/381)
