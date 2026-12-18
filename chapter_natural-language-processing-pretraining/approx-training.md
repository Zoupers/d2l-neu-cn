# 近似训练（Approximate Training）
:label:`sec_approx_train`

先回忆 :numref:`sec_word2vec` 里的讨论。跳元模型（skip-gram）的主要想法，是用 softmax 运算去计算 :eqref:`eq_skip-gram-softmax` 中、由给定中心词（center word）$w_c$ 生成上下文词（context word）$w_o$ 的条件概率（conditional probability）。相应的对数损失（loss）由 :eqref:`eq_skip-gram-log` 取相反数给出。

softmax 运算有一个性质：上下文词可以是词表（dictionary）$\mathcal{V}$ 里的任意一个词，因此 :eqref:`eq_skip-gram-log` 的相反数里，求和的项数与整个词表一样多。于是，:eqref:`eq_skip-gram-grad` 中跳元模型的梯度（gradient）计算，以及 :eqref:`eq_cbow-gradient` 中连续词袋（continuous bag of words）模型的梯度计算，都含有这个求和。可惜，对一个很大的词表（常常有几十万甚至上百万个词）做这种求和，梯度的计算代价极大。

为了降低上述计算复杂度，本节介绍两种近似训练（approximate training）方法：*负采样*（negative sampling）和*层序 softmax*（hierarchical softmax）。跳元模型与连续词袋模型很相似，下面只拿跳元模型做例子，来说明这两种近似训练方法。

## 负采样（Negative Sampling）
:label:`subsec_negative-sampling`

负采样改写了原来的目标函数（objective function）。给定中心词 $w_c$ 的上下文窗口（context window），任何一个（上下文）词 $w_o$ 来自这个窗口，都被看成一个事件，其概率建模为

$$P(D=1\mid w_c, w_o) = \sigma(\mathbf{u}_o^\top \mathbf{v}_c),$$

其中 $\sigma$ 采用 sigmoid 激活函数（activation function）的定义：

$$\sigma(x) = \frac{1}{1+\exp(-x)}.$$
:eqlabel:`eq_sigma-f`

我们从最大化文本序列中所有这类事件的联合概率（joint probability）开始，以此来训练词嵌入（word embedding）。具体地说，给定长度为 $T$ 的文本序列，把时间步 $t$ 上的词记为 $w^{(t)}$，上下文窗口大小设为 $m$，考虑最大化联合概率

$$ \prod_{t=1}^{T} \prod_{-m \leq j \leq m,\ j \neq 0} P(D=1\mid w^{(t)}, w^{(t+j)}).$$
:eqlabel:`eq-negative-sample-pos`

然而，:eqref:`eq-negative-sample-pos` 只考虑了涉及正例（positive example）的那些事件。结果是，只有当所有词向量（word vector）都等于无穷大时，:eqref:`eq-negative-sample-pos` 中的联合概率才会被最大化到 1。这样的结果当然没有意义。为了让目标函数更有意义，负采样从预先定义的分布中采样负例（negative example），加进来。

用 $S$ 表示上下文词 $w_o$ 来自中心词 $w_c$ 的上下文窗口这一事件。对这个涉及 $w_o$ 的事件，从预先定义的分布 $P(w)$ 中采样 $K$ 个*噪声词*（noise word），它们并不来自这个上下文窗口。用 $N_k$ 表示噪声词 $w_k$（$k=1, \ldots, K$）并不来自 $w_c$ 的上下文窗口这一事件。假定同时涉及正例和负例的这些事件 $S, N_1, \ldots, N_K$ 相互独立（mutually independent）。负采样把 :eqref:`eq-negative-sample-pos` 里那个只含正例的联合概率改写成

$$ \prod_{t=1}^{T} \prod_{-m \leq j \leq m,\ j \neq 0} P(w^{(t+j)} \mid w^{(t)}),$$

其中的条件概率经由事件 $S, N_1, \ldots, N_K$ 来近似：

$$ P(w^{(t+j)} \mid w^{(t)}) =P(D=1\mid w^{(t)}, w^{(t+j)})\prod_{k=1,\ w_k \sim P(w)}^K P(D=0\mid w^{(t)}, w_k).$$
:eqlabel:`eq-negative-sample-conditional-prob`

用 $i_t$ 和 $h_k$ 分别表示文本序列中时间步 $t$ 的词 $w^{(t)}$ 的索引，以及噪声词 $w_k$ 的索引。:eqref:`eq-negative-sample-conditional-prob` 中这些条件概率的对数损失是

$$
\begin{aligned}
-\log P(w^{(t+j)} \mid w^{(t)})
=& -\log P(D=1\mid w^{(t)}, w^{(t+j)}) \\
&\quad - \sum_{k=1,\ w_k \sim P(w)}^K \log P(D=0\mid w^{(t)}, w_k)\\
=&-  \log\, \sigma\left(\mathbf{u}_{i_{t+j}}^\top \mathbf{v}_{i_t}\right) - \sum_{k=1,\ w_k \sim P(w)}^K \log\left(1-\sigma\left(\mathbf{u}_{h_k}^\top \mathbf{v}_{i_t}\right)\right)\\
=&-  \log\, \sigma\left(\mathbf{u}_{i_{t+j}}^\top \mathbf{v}_{i_t}\right) - \sum_{k=1,\ w_k \sim P(w)}^K \log\sigma\left(-\mathbf{u}_{h_k}^\top \mathbf{v}_{i_t}\right).
\end{aligned}
$$

可以看出，现在每一步训练（training）的梯度计算代价与词表大小无关，只线性依赖于 $K$。把超参数（hyperparameter）$K$ 取得更小，负采样在每一步训练上的梯度计算代价就更小。

## 层序 softmax（Hierarchical Softmax）

另一种近似训练方法是*层序 softmax*，它使用二叉树（binary tree）。这种数据结构如 :numref:`fig_hi_softmax` 所示，树的每个叶节点（leaf node）代表词表 $\mathcal{V}$ 中的一个词。

![用于近似训练的层序 softmax，树的每个叶节点代表词表中的一个词。](../img/hi-softmax.svg)
:label:`fig_hi_softmax`

用 $L(w)$ 表示二叉树中从根节点（root node）到代表词 $w$ 的叶节点这条路径上的节点数（含两端）。令 $n(w,j)$ 为这条路径上的第 $j$ 个节点，它的上下文词向量为 $\mathbf{u}_{n(w, j)}$。例如，:numref:`fig_hi_softmax` 中 $L(w_3) = 4$。层序 softmax 把 :eqref:`eq_skip-gram-softmax` 中的条件概率近似为

$$P(w_o \mid w_c) = \prod_{j=1}^{L(w_o)-1} \sigma\left( [\![  n(w_o, j+1) = \textrm{leftChild}(n(w_o, j)) ]\!] \cdot \mathbf{u}_{n(w_o, j)}^\top \mathbf{v}_c\right),$$

其中函数 $\sigma$ 由 :eqref:`eq_sigma-f` 定义，$\textrm{leftChild}(n)$ 是节点 $n$ 的左子节点（left child）：若 $x$ 为真，则 $[\![x]\!] = 1$；否则 $[\![x]\!] = -1$。

为了具体看一看，我们来计算 :numref:`fig_hi_softmax` 中给定词 $w_c$、生成词 $w_3$ 的条件概率。这需要 $w_c$ 的词向量 $\mathbf{v}_c$ 与从根到 $w_3$ 的路径（:numref:`fig_hi_softmax` 里加粗的那条）上的非叶节点（non-leaf node）向量做点积（dot product）。这条路径先向左，再向右，然后向左：

$$P(w_3 \mid w_c) = \sigma(\mathbf{u}_{n(w_3, 1)}^\top \mathbf{v}_c) \cdot \sigma(-\mathbf{u}_{n(w_3, 2)}^\top \mathbf{v}_c) \cdot \sigma(\mathbf{u}_{n(w_3, 3)}^\top \mathbf{v}_c).$$

由于 $\sigma(x)+\sigma(-x) = 1$，基于任意词 $w_c$，生成词表 $\mathcal{V}$ 中所有词的条件概率之和为 1：

$$\sum_{w \in \mathcal{V}} P(w \mid w_c) = 1.$$
:eqlabel:`eq_hi-softmax-sum-one`

好在由于二叉树的结构，$L(w_o)-1$ 的量级是 $O(\textrm{log}_2|\mathcal{V}|)$。词表大小 $\mathcal{V}$ 很大时，与不做近似训练相比，层序 softmax 每一步训练的计算代价会显著降低。

## 小结

* 负采样通过考虑相互独立、且同时涉及正例和负例的事件来构造损失函数（loss function）。每一步的训练计算代价线性依赖于噪声词的个数。
* 层序 softmax 用二叉树中从根节点到叶节点的路径来构造损失函数。每一步的训练计算代价依赖于词表大小的对数。

## 练习

1. 负采样里怎样采样噪声词？
1. 验证 :eqref:`eq_hi-softmax-sum-one` 成立。
1. 怎样分别用负采样和层序 softmax 来训练连续词袋模型？
1. 对中心词 $w_c$、上下文词 $w_o$ 和噪声词 $w_{h_1}, \ldots, w_{h_K}$，负采样损失是 $\ell = -\log \sigma(\mathbf{u}_o^\top \mathbf{v}_c) - \sum_{k=1}^K \log \sigma(-\mathbf{u}_{h_k}^\top \mathbf{v}_c)$。
    1. 证明 $\sigma'(x) = \sigma(x)(1 - \sigma(x))$，并且 $\log \sigma(x)$ 的导数是 $1 - \sigma(x)$。
    1. 假定这 $K$ 个噪声词互不相同，且都不同于 $w_o$。推导 $\partial \ell / \partial \mathbf{v}_c$、$\partial \ell / \partial \mathbf{u}_o$ 和 $\partial \ell / \partial \mathbf{u}_{h_k}$。有多少个词向量得到非零梯度？计算所有这些梯度要做多少次运算？用 $K$ 和维数 $d$ 来表示。
    1. 现在设某个词 $w$ 在噪声词里被抽到多次。推导 $\partial \ell / \partial \mathbf{u}_w$。

   *改编自 Stanford CS224N，
   [Assignment 2](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/assignments/a2.pdf)，
   习题 1(e)–1(g)。*

1. 负采样拟合的并不是 :eqref:`eq_skip-gram-softmax` 中的概率。为了看出它拟合的究竟是什么，令 $n_{co}$ 为语料库（corpus）中词 $w_o$ 出现在中心词 $w_c$ 的上下文窗口里的次数，令 $n_c = \sum_o n_{co}$，$n_o = \sum_c n_{co}$，并令 $D = \sum_{c, o} n_{co}$ 为（中心词，上下文词）对的个数。把 $x = \mathbf{u}_o^\top \mathbf{v}_c$ 看成每一对词的自由参数。
    1. 证明：语料库上的期望损失中依赖于 $x$ 的那些项是 $n_{co} \log(1 + e^{-x}) + K n_c P(w_o) \log(1 + e^{x})$，并且它们在 $x^\star = \log \left(n_{co} / (K n_c P(w_o))\right)$ 处取到最小。
    1. 令噪声分布为 $P(w_o) = n_o / D$。证明 $x^\star$ 就是点互信息（pointwise mutual information）$\log \left(n_{co} D / (n_c n_o)\right)$ 减去 $\log K$ :cite:`Levy.Goldberg.2014`。
    1. 对两个从未共现（co-occur）的词，$x^\star$ 是多少？解释为什么训练得到的点积仍然保持有限。

[讨论](https://d2l.discourse.group/t/382)
