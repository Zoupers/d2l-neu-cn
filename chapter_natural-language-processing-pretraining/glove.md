# 用全局向量做词嵌入（Word Embedding with Global Vectors (GloVe)）
:label:`sec_glove`

上下文窗口（context window）之内，词与词的共现（co-occurrence）可以携带丰富的语义信息。例如，在大型语料库（corpus）里，词 "solid" 与 "ice" 共现的可能性高于与 "steam" 共现，而词 "gas" 与 "steam" 共现的频率大概高于与 "ice" 共现。此外，这类共现的全局语料统计可以预先算好，从而使训练（training）更高效。为了把整个语料库里的统计信息用到词嵌入上，我们先回到 :numref:`subsec_skip-gram` 中的跳元模型（skip-gram），不过这次用共现计数这类全局语料统计来解释它。

## 带全局语料统计的跳元模型（Skip-Gram with Global Corpus Statistics）
:label:`subsec_skipgram-global`

用 $q_{ij}$ 表示跳元模型里、给定词 $w_i$ 时词 $w_j$ 的条件概率（conditional probability）$P(w_j\mid w_i)$，则有

$$q_{ij}=\frac{\exp(\mathbf{u}_j^\top \mathbf{v}_i)}{ \sum_{k \in \mathcal{V}} \exp(\mathbf{u}_k^\top \mathbf{v}_i)},$$

其中对任意下标 $i$，向量（vector）$\mathbf{v}_i$ 和 $\mathbf{u}_i$ 分别把词 $w_i$ 表示为中心词（center word）和上下文词（context word），$\mathcal{V} = \{0, 1, \ldots, |\mathcal{V}|-1\}$ 是词表（vocabulary）的下标集。

考虑语料库里可能出现多次的词 $w_i$。在整个语料库中，凡是以 $w_i$ 为中心词的那些上下文词，合起来构成词下标的一个*多重集*（multiset）$\mathcal{C}_i$，它*允许同一个元素出现多次*。任一元素出现的次数称为它的*重数*（multiplicity）。举个例子，假设词 $w_i$ 在语料库里出现两次，两次上下文窗口中以 $w_i$ 为中心词的那些上下文词，下标分别是 $k, j, m, k$ 和 $k, l, k, j$。于是多重集 $\mathcal{C}_i = \{j, j, k, k, k, k, l, m\}$，其中元素 $j, k, l, m$ 的重数分别是 2、4、1、1。

把多重集 $\mathcal{C}_i$ 中元素 $j$ 的重数记为 $x_{ij}$。这就是整个语料库里，词 $w_j$（作为上下文词）与词 $w_i$（作为中心词）落在同一个上下文窗口中的全局共现计数。利用这种全局语料统计，跳元模型的损失函数（loss function）等价于

$$-\sum_{i\in\mathcal{V}}\sum_{j\in\mathcal{V}} x_{ij} \log\,q_{ij}.$$
:eqlabel:`eq_skipgram-x_ij`

再把 $x_i$ 记为那些以 $w_i$ 为中心词的上下文窗口里、全部上下文词的个数，它等于 $|\mathcal{C}_i|$。令 $p_{ij}$ 为给定中心词 $w_i$ 时生成上下文词 $w_j$ 的条件概率 $x_{ij}/x_i$，则 :eqref:`eq_skipgram-x_ij` 可以改写成

$$-\sum_{i\in\mathcal{V}} x_i \sum_{j\in\mathcal{V}} p_{ij} \log\,q_{ij}.$$
:eqlabel:`eq_skipgram-p_ij`

在 :eqref:`eq_skipgram-p_ij` 中，$-\sum_{j\in\mathcal{V}} p_{ij} \log\,q_{ij}$ 计算的是全局语料统计的条件分布（conditional distribution）$p_{ij}$ 与模型（model）预测的条件分布 $q_{ij}$ 之间的交叉熵（cross-entropy）。如上所述，这项损失（loss）还用 $x_i$ 加权。最小化 :eqref:`eq_skipgram-p_ij` 中的损失函数，会使预测的条件分布靠近来自全局语料统计的条件分布。

交叉熵损失函数常用来度量概率分布（probability distribution）之间的距离，但在这里未必合适。一方面，正如 :numref:`sec_approx_train` 所说，要把 $q_{ij}$ 做完整的归一化（normalization），代价是对整个词表求和，计算上可能很贵。另一方面，大型语料库里的大量稀有事件，常常会被交叉熵损失赋予过大的权重（weight）。

## 全局向量模型（The GloVe Model）

有鉴于此，*全局向量*（global vectors for word representation, GloVe）模型在平方损失（squared loss）的基础上，对跳元模型做了三处改动 :cite:`Pennington.Socher.Manning.2014`：

1. 使用并非概率分布的变量 $p'_{ij}=x_{ij}$ 和 $q'_{ij}=\exp(\mathbf{u}_j^\top \mathbf{v}_i)$，并对两者取对数，于是平方损失项为 $\left(\log\,p'_{ij} - \log\,q'_{ij}\right)^2 = \left(\mathbf{u}_j^\top \mathbf{v}_i - \log\,x_{ij}\right)^2$。
1. 为每个词 $w_i$ 增加两个标量（scalar）模型参数（parameter）：中心词偏置（bias）$b_i$ 和上下文词偏置 $c_i$。
1. 把每一项损失的权重换成权重函数 $h(x_{ij})$，其中 $h(x)$ 在区间 $[0, 1]$ 上递增。

合在一起，训练 GloVe 就是最小化下面的损失函数：

$$\sum_{i\in\mathcal{V}} \sum_{j\in\mathcal{V}} h(x_{ij}) \left(\mathbf{u}_j^\top \mathbf{v}_i + b_i + c_j - \log\,x_{ij}\right)^2.$$
:eqlabel:`eq_glove-loss`

权重函数的一个建议取法是：若 $x < c$（例如 $c = 100$），则 $h(x) = (x/c) ^\alpha$（例如 $\alpha = 0.75$）；否则 $h(x) = 1$。此时因为 $h(0)=0$，任何 $x_{ij}=0$ 的平方损失项都可以省去，以节省计算。例如，用小批量随机梯度下降（minibatch stochastic gradient descent）训练时，每次迭代随机抽取一个由*非零* $x_{ij}$ 组成的小批量（minibatch），用来计算梯度（gradient）并更新模型参数。这些非零的 $x_{ij}$ 是预先算好的全局语料统计，模型因此得名 GloVe。

应当强调：若词 $w_i$ 出现在词 $w_j$ 的上下文窗口里，则反之亦然。因此 $x_{ij}=x_{ji}$。word2vec 拟合的是非对称（asymmetric）条件概率 $p_{ij}$，GloVe 拟合的则是对称（symmetric）的 $\log \, x_{ij}$。因此在 GloVe 模型里，任意一个词的中心词向量（word vector）和上下文词向量在数学上等价。不过实践中，由于初始化（initialization）的取值不同，同一个词在训练之后，这两个向量仍可能取到不同的值：GloVe 把它们相加，作为输出向量。

## 从共现概率之比解释 GloVe（Interpreting GloVe from the Ratio of Co-occurrence Probabilities）

也可以从另一个角度解释 GloVe 模型。沿用 :numref:`subsec_skipgram-global` 的记号，令 $p_{ij} \stackrel{\textrm{def}}{=} P(w_j \mid w_i)$ 为语料库里、以 $w_i$ 为中心词时生成上下文词 $w_j$ 的条件概率。本节中，$p$ 的*第一个*下标表示作为条件的*中心*词，*第二个*下标表示所生成的*上下文*词；因此下面的 $p_{ji}$ 意思是「给定中心词 $w_j$ 时，上下文 $w_i$ 的概率」。:numref:`tab_glove` 列出了给定词 "ice" 和 "steam" 的若干共现概率，以及根据大型语料库统计得到的比值。

:一张大型语料库中词与词的共现概率及其比值（改编自 :citet:`Pennington.Socher.Manning.2014` 的表 1）
:label:`tab_glove`

|$w_k$=|solid|gas|water|fashion|
|:--|:-|:-|:-|:-|
|$p_1=P(w_k\mid \textrm{ice})$|0.00019|0.000066|0.003|0.000017|
|$p_2=P(w_k\mid\textrm{steam})$|0.000022|0.00078|0.0022|0.000018|
|$p_1/p_2$|8.9|0.085|1.36|0.96|

从 :numref:`tab_glove` 可以观察到：

* 若词 $w_k$ 与 "ice" 有关、与 "steam" 无关，例如 $w_k=\textrm{solid}$，共现概率之比应当较大，例如 8.9。
* 若词 $w_k$ 与 "steam" 有关、与 "ice" 无关，例如 $w_k=\textrm{gas}$，共现概率之比应当较小，例如 0.085。
* 若词 $w_k$ 与 "ice" 和 "steam" 都有关，例如 $w_k=\textrm{water}$，共现概率之比应当接近 1，例如 1.36。
* 若词 $w_k$ 与 "ice" 和 "steam" 都无关，例如 $w_k=\textrm{fashion}$，共现概率之比应当接近 1，例如 0.96。

可见，共现概率之比能够直观地表达词与词之间的关系。因此可以设计一个关于三个词向量的函数，去拟合这个比值。对于共现概率之比 ${p_{ji}}/{p_{ki}}$，其中 $w_j$ 和 $w_k$ 是中心词（在 :numref:`tab_glove` 里由 "ice" 和 "steam" 扮演），$w_i$ 是二者共享的上下文词，我们希望用某个函数 $f$ 来拟合这个比值：

$$f(\mathbf{v}_j, \mathbf{v}_k, \mathbf{u}_i) \approx \frac{p_{ji}}{p_{ki}}.$$
:eqlabel:`eq_glove-f`

$f$ 有许多种可能的设计，下面只取一个合理的选择。共现概率之比是标量，因此要求 $f$ 是标量函数，例如 $f(\mathbf{v}_j, \mathbf{v}_k, \mathbf{u}_i) = f\left((\mathbf{v}_j - \mathbf{v}_k)^\top \mathbf{u}_i\right)$。把 :eqref:`eq_glove-f` 中的词下标 $j$ 和 $k$ 对调，必须有 $f(x)f(-x)=1$，于是一种可能是 $f(x)=\exp(x)$，即

$$f(\mathbf{v}_j, \mathbf{v}_k, \mathbf{u}_i) = \frac{\exp\left(\mathbf{v}_j^\top \mathbf{u}_i\right)}{\exp\left(\mathbf{v}_k^\top \mathbf{u}_i\right)} \approx \frac{p_{ji}}{p_{ki}}.$$

现在取 $\exp\left(\mathbf{v}_j^\top \mathbf{u}_i\right) \approx \alpha p_{ji}$，其中 $\alpha$ 是常数。由于 $p_{ji}=x_{ji}/x_j$，两边取对数得到 $\mathbf{v}_j^\top \mathbf{u}_i \approx \log\,\alpha + \log\,x_{ji} - \log\,x_j$。把下标按 $j \to i$、$i \to j$ 重新命名，使最终关系写成惯用形式（中心词 $w_i$，上下文词 $w_j$），并把 $-\log\alpha + \log x_i$ 吸收进偏置项（中心词用 $b_i$，上下文词用 $c_j$），就得到

$$\mathbf{u}_j^\top \mathbf{v}_i + b_i + c_j \approx \log\, x_{ij}.$$
:eqlabel:`eq_glove-square`

用权重去度量 :eqref:`eq_glove-square` 的平方误差，便得到 :eqref:`eq_glove-loss` 中的 GloVe 损失函数。

## 小结

跳元模型可以用词与词的共现计数这类全局语料统计来解释。度量两个概率分布的差别时，交叉熵损失未必合适，大型语料库上尤其如此。GloVe 用平方损失去拟合预先算好的全局语料统计。在 GloVe 里，任意一个词的中心词向量和上下文词向量在数学上等价。GloVe 也可以从词与词的共现概率之比来解释。

## 练习

1. 若词 $w_i$ 和 $w_j$ 在同一个上下文窗口里共现，怎样利用它们在文本序列（sequence）中的距离，重新设计条件概率 $p_{ij}$ 的计算方法？提示：见 GloVe 论文 :cite:`Pennington.Socher.Manning.2014` 的第 4.2 节。
1. 在 GloVe 里，任意一个词的中心词偏置和上下文词偏置在数学上是否等价？为什么？
1. 令 $X = \sum_{i, j} x_{ij}$，并定义点互信息（pointwise mutual information, PMI）
   $\textrm{PMI}_{ij} = \log \left(x_{ij} X / (x_i x_j)\right)$，其中
   $x_j = \sum_i x_{ji}$ 与正文相同。
    1. 证明：把偏置固定为
       $b_i = \log x_i - \frac{1}{2} \log X$ 和
       $c_j = \log x_j - \frac{1}{2} \log X$ 时，关系
       :eqref:`eq_glove-square` 变成
       $\mathbf{u}_j^\top \mathbf{v}_i \approx \textrm{PMI}_{ij}$。
    1. 假设某个词的出现频率变为原来的两倍，与它共现的那些词保持不变，于是它所在的行和列里每个计数都翻倍。$\log x_{ij}$ 和 $\textrm{PMI}_{ij}$ 哪一个近似保持不变？偏置因此吸收的是什么？
    1. 两个从未共现的词，$\textrm{PMI}_{ij}$ 是多少？$h(0) = 0$ 怎样避开这个问题？与带负采样（negative sampling）的跳元模型比较：后者的点积（dot-product）近似于 $\textrm{PMI}_{ij} - \log K$，其中 $K$ 是噪声词（noise word）的个数 :cite:`Levy.Goldberg.2014`。
1. :eqref:`eq_glove-square` 的推导要求 $f(x) f(-x) = 1$，然后取了 $f(x) = \exp(x)$。
    1. 证明：对每一个奇函数（odd function）$g$，都有 $f(x) = \exp(g(x))$ 满足该条件，因此单凭这个条件并不能唯一确定指数函数。
    1. 下一步用到更强的性质：对所有向量，把
       $f\left((\mathbf{v}_j - \mathbf{v}_k)^\top \mathbf{u}_i\right)$ 写成
       $f(\mathbf{v}_j^\top \mathbf{u}_i) / f(\mathbf{v}_k^\top \mathbf{u}_i)$，
       也就是对所有实数 $a$ 和 $b$ 有 $f(a - b) = f(a) / f(b)$。证明：每一个满足该性质的连续函数 $f > 0$ 都是 $f(x) = \exp(\lambda x)$，其中 $\lambda$ 为某个常数。
    1. 说明为什么 $\lambda$ 的取值对这个模型无关紧要。
1. 令 $\mathbf{A}$ 为可逆（invertible）的 $d \times d$ 矩阵（matrix）。
    1. 证明：把每个 $\mathbf{v}_i$ 换成 $\mathbf{A} \mathbf{v}_i$、每个 $\mathbf{u}_j$ 换成 $\mathbf{A}^{-\top} \mathbf{u}_j$ 时，损失 :eqref:`eq_glove-loss` 不变。
    1. 量 $\mathbf{u}_j^\top \mathbf{v}_i$、$\mathbf{v}_i^\top \mathbf{v}_k$，以及 $\mathbf{v}_i$ 与 $\mathbf{v}_k$ 的余弦相似度（cosine similarity），哪些对每一个可逆的 $\mathbf{A}$ 都不变，哪些只对正交（orthogonal）的 $\mathbf{A}$ 不变？
    1. 这个损失无法在不同的 $\mathbf{A}$ 之间分出高下。那么，训练得到的向量之间的余弦相似度是由什么决定的？这对解释一个词向量的各个坐标意味着什么？

[讨论](https://d2l.discourse.group/t/385)
