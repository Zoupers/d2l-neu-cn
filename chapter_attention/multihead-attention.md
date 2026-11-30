# 自注意力与多个注意力头（Self-Attention and Multiple Heads）
:label:`sec_multihead-attention`

在:numref:`sec_attention-scoring-functions`的例子里，查询（query）来自一个序列（sequence），键（key）和值（value）来自另一个序列。仅解码器（decoder-only）的语言模型（language model）只有一条序列：要为每个词元（token）提供上下文（context），查询、键和值都必须从这条序列本身导出。

考虑句子“Alice gave Bob the book”。要解释*gave*，就得辨认出给予者（*Alice*）、接受者（*Bob*）和客体（*book*）。在自注意力:cite:`Cheng.Dong.Lapata.2016,Lin.Feng.Santos.ea.2017,Vaswani.Shazeer.Parmar.ea.2017`中，每个词元都把自身的表示（representation）投影（projection）成一个查询、一个键和一个值，于是*gave*可以查询句中的其他词，并聚合（aggregate）它们的值。

然而，一次注意力（attention）查找对每个查询只产生*一个*概率分布（probability distribution），并返回单独一个混合向量。一个词元怎样才能取回若干个彼此不同的论元（argument），而不把它们坍缩成一个平均？我们先在这个五词句子上追踪自注意力的单个注意力头，再证明一个信息论下界（information-theoretic lower bound），说明为什么一个注意力头恢复不了两个独立的值，最后构造*多头注意力*（multi-head attention）和*分组查询注意力*（grouped-query attention, GQA）。

```{.python .input #multihead-attention-multi-head-and-cross-attention}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multihead-attention-multi-head-and-cross-attention}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 自注意力（Self-Attention）

在自注意力中，每个词元表示$\mathbf{x}_i \in \mathbb{R}^d$（$\mathbf{X} \in \mathbb{R}^{n \times d}$的第$i$行）经由学习得到的线性投影$\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d \times d_h}$和$\mathbf{W}_v \in \mathbb{R}^{d \times d_v}$扮演三种不同的角色：*查询*$\mathbf{x}_i\mathbf{W}_q$标明该词元在寻找什么，*键*$\mathbf{x}_i\mathbf{W}_k$标明它向其他查询提供什么，*值*$\mathbf{x}_i\mathbf{W}_v$标明被选中时返回的内容。施加缩放点积注意力（scaled dot-product attention），就得到一个宽度为$d_h$的注意力*头*：

$$
\mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v \in \mathbb{R}^{n \times d_v}.
$$
:eqlabel:`eq_self-attention`

### 一个注意力头作用于一个句子（One Head on One Sentence）

为了具体追踪:eqref:`eq_self-attention`，把“Alice gave Bob the book”里的每个词表示成一个9维向量，由4维独热（one-hot）语法角色（人、动作、事物或功能词）和5维独热词身份（word identity）拼接而成。令$\mathbf{W}_q$和$\mathbf{W}_k$只把这4维角色读入$d_h = 2$维，并令$\mathbf{W}_v$抽出5维词指示（word indicator）：

| 角色 | 查询 | 键 |
|:--|:--|:--|
| 人（Alice、Bob） | $(1, -1)$ | $(1, 1)$ |
| 动作（*gave*） | $(1, 1)$ | $(1, -1)$ |
| 事物（book） | $(1, -1)$ | $(1, 1)$ |
| 功能词（“the”） | $(0, 0)$ | $(0, 0)$ |

```{.python .input #multihead-attention-self-attention}
%%tab pytorch, jax
tokens = ['Alice', 'gave', 'Bob', 'the', 'book']
# Role of each token: person, action, thing, function word
roles = d2l.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0],
                    [0, 0, 0, 1], [0, 0, 1, 0]])
X = d2l.concat((roles, d2l.eye(5)), 1)  # (5, 9): the role, then the word
# Queries and keys read the role part (rows: person, action, thing,
# function word), values the word part
W_q = d2l.concat((d2l.tensor([[1.0, -1], [1, 1], [1, -1], [0, 0]]),
                  d2l.zeros((5, 2))))
W_k = d2l.concat((d2l.tensor([[1.0, 1], [1, -1], [1, 1], [0, 0]]),
                  d2l.zeros((5, 2))))
W_v = d2l.concat((d2l.zeros((4, 5)), d2l.eye(5)))
Q, K, V = X @ W_q, X @ W_k, X @ W_v  # (5, 2), (5, 2), (5, 5)
```

对*gave*而言，查询$(1, 1)$与每个名词的键$(1, 1)$的点积为$2$，与*gave*和“the”的点积为$0$。除以$\sqrt{2}$之后，每个名词上的缩放得分（score）为$1.41$，其余位置为$0$，softmax把它们变成每个名词上的注意力权重（attention weight）$e^{1.41}/(3e^{1.41} + 2) \approx 0.29$，以及*gave*和“the”上的$0.07$（:numref:`fig_self-attention`）。

![在“Alice gave Bob the book”上的一个自注意力头，用的是上面代码里手工设定的映射（$d_h = 2$）。每个词元都发出一个查询、一个键和一个值。*gave*的查询$(1, 1)$经由$\mathbf{q} \cdot \mathbf{k}/\sqrt{2}$与每个键打分；softmax把得分$1.41$和$0$变成权重$0.29$和$0.07$；*gave*的输出是这些值的加权和，而这些值标出那五个词。](../img/mdl-attention-self-attention.svg)
:label:`fig_self-attention`

```{.python .input #multihead-attention-self-attention-1}
%%tab pytorch, jax
attention = d2l.DotProductAttention()
Y = attention(Q[None], K[None], V[None])  # A minibatch of one sentence
weights = attention.attention_weights[0]
scores = Q[1] @ K.T / math.sqrt(Q.shape[-1])  # Scaled by sqrt(d_h)
print('scores of gave: ', np.asarray(scores).round(2))
print('weights of gave:', np.asarray(weights[1]).round(2))
print('weights of the: ', np.asarray(weights[3]).round(2))
print('output of gave: ', np.asarray(Y[0, 1]).round(2))
attention(Q[None], K[None], V[None], d2l.causal_mask(5))
print('causal weights of gave:',
      np.asarray(attention.attention_weights[0, 1]).round(2))
d2l.show_heatmaps(weights[None, None], xlabel='keys', ylabel='queries',
                  figsize=(3.2, 3.2), cmap='Blues',
                  xticklabels=tokens, yticklabels=tokens)
```

反过来，每个名词的查询$(1, -1)$在*gave*上的得分是$1.41$（权重$0.51$），其余位置为$0$；而“the”的查询为零，因而均匀地注意（五个词上都是$0.20$）。施加因果掩码（causal mask）之后，*gave*只能看到*Alice*和它自己，得分$(1.41, 0)$被重新归一化（renormalize）为$(0.80, 0.20)$。

### 查询与键的分开映射（Separate Maps for Queries and Keys）

为什么查询和键要用分开的矩阵$\mathbf{W}_q$和$\mathbf{W}_k$？假如同一个投影$\mathbf{u}_i = \mathbf{x}_i\mathbf{W}$既充当查询又充当键，得分矩阵$s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$就会是对称且半正定（positive semidefinite）的，并依柯西–施瓦茨不等式（Cauchy--Schwarz）满足$s_{ij} \le \sqrt{s_{ii}\, s_{jj}} \le \max(s_{ii}, s_{jj})$。于是有两件事不可能。因为$s_{ij} = s_{ji}$，动词寻找名词的强度不可能超过名词寻找动词的强度。两个词元也绝不可能各自把对方的得分打得高于自己：动词只有在名词的范数（norm）更大时，才会偏好名词胜过自己，而那时名词会偏好自己胜过动词。把查询、键和值的投影分开，就解耦（decouple）了*谁在看*、*谁被找到*以及*传递的是什么内容*。

## 单个注意力头的局限（Limits of a Single Head）
:label:`subsec_one-mixture-bottleneck`

在这个五词句子里，*gave*把*Alice*、*Bob*和*book*混成了一个加权平均。为了量化每个查询只有一个注意力分布所造成的瓶颈（bottleneck），考虑*双复制任务*（copy-both task）：两个源位置持有相互独立的标准高斯（Gaussian）值向量$\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$，键是固定的、只由位置决定；单个查询必须经由线性读出（linear readout）输出它们的拼接（concatenation）$\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$。

因为这些键只依赖于位置，单个注意力头赋予固定的softmax权重$(\alpha_1, \alpha_2)$，满足$\alpha_1 + \alpha_2 = 1$，并把单个混合（mixture）$\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2 \in \mathbb{R}^{d_v}$交给线性读出。

**命题。**对于一个注意力头，若它有两个固定的仅位置键、相互独立的标准高斯值$\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d_v}$以及一个线性读出，则在双复制任务上，对每一对softmax权重$(\alpha_1, \alpha_2)$，能够达到的最小相对平方误差（relative squared error）都是$1/2$。

**证明。**给定$\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$，$\mathbf{v}_1$的最小均方误差（mean squared error）估计量是条件期望$\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \tfrac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\, \mathbf{m}$，它关于$\mathbf{m}$是线性的，并在每个坐标上留下残差方差（variance）$1 - \tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2} = \tfrac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$。由对称性，估计$\mathbf{v}_2$在每个坐标上留下残差方差$\tfrac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$。二者之和是每个坐标上的$1$，而目标的总方差是每个坐标上的$2$，因此相对平方误差为$1/2$，与$(\alpha_1, \alpha_2)$无关。$\blacksquare$

要解出双复制任务，需要两个要素：（1）在键上至少有两套线性无关（linearly independent）的*加权*（weighting），以及（2）足够的*输出维度*（output dimension，即放得下的空间），以容纳全部$2d_v$个被取回的坐标（练习:exref:`ex_multihead-what-the-bound-counts`）。我们验证单个注意力头的均方根（root-mean-square）相对误差界$\sqrt{1/2} \approx 0.707$，并说明两个加权不同的注意力头——即便是$(0.88, 0.12)$和$(0.12, 0.88)$这样的软（soft）加权——也能让线性读出在浮点精度（floating-point precision）内求逆这个$2 \times 2$混合矩阵（mixing matrix）（:numref:`fig_one-head-averages`）。

```{.python .input #multihead-attention-one-head-must-average-1}
%%tab pytorch
N, d_v = 10000, 8
V1, V2 = torch.randn(N, d_v), torch.randn(N, d_v)
target = torch.cat([V1, V2], dim=1)

def readout_error(M, target):
    """Best linear readout of target from M, relative error."""
    W = torch.linalg.lstsq(M, target).solution
    return ((M @ W - target).norm() / target.norm()).item()

M = 0.7 * V1 + 0.3 * V2
print(f'one head, weights (0.70, 0.30): relative error '
      f'{readout_error(M, target):.3f}; sqrt(1/2) = {0.5 ** 0.5:.3f}')
for a in (1.0, 0.88):
    M2 = torch.cat([a * V1 + (1 - a) * V2, (1 - a) * V1 + a * V2], dim=1)
    print(f'two heads, weights ({a:.2f}, {1 - a:.2f}) and '
          f'({1 - a:.2f}, {a:.2f}): '
          f'relative error {readout_error(M2, target):.1e}')
```

```{.python .input #multihead-attention-one-head-must-average-1}
%%tab jax
N, d_v = 10000, 8
key1, key2 = jax.random.split(d2l.get_key())
V1, V2 = jax.random.normal(key1, (N, d_v)), jax.random.normal(key2, (N, d_v))
target = jnp.concatenate([V1, V2], axis=1)

def readout_error(M, target):
    """Best linear readout of target from M, relative error."""
    # Full fp32 products: TF32, the default on recent NVIDIA cards, would
    # stop the two-head errors near 1e-4
    with jax.default_matmul_precision('highest'):
        W = jnp.linalg.lstsq(M, target)[0]
        err = jnp.linalg.norm(M @ W - target) / jnp.linalg.norm(target)
    return float(err)

M = 0.7 * V1 + 0.3 * V2
print(f'one head, weights (0.70, 0.30): relative error '
      f'{readout_error(M, target):.3f}; sqrt(1/2) = {0.5 ** 0.5:.3f}')
for a in (1.0, 0.88):
    M2 = jnp.concatenate([a * V1 + (1 - a) * V2, (1 - a) * V1 + a * V2],
                         axis=1)
    print(f'two heads, weights ({a:.2f}, {1 - a:.2f}) and '
          f'({1 - a:.2f}, {a:.2f}): '
          f'relative error {readout_error(M2, target):.1e}')
```

![每个查询一种加权，与两种加权相对照。单个注意力头用一个softmax加权来做双复制任务，于是它的输出把两个被请求的值混合在一起。两个加权不同的注意力头提供两个混合，线性读出从中恢复出这两个值。](../img/mdl-attention-one-head-averages.svg)
:label:`fig_one-head-averages`

## 多头注意力（Multi-Head Attention）

### 投影后的注意力头（Projected Heads）

*多头注意力*:cite:`Vaswani.Shazeer.Parmar.ea.2017`并行运行$H$个相互独立的注意力头，每个头有自己的查询、键和值投影$\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$：

$$
\mathbf{Z}_i = \mathrm{softmax}\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)} \in \mathbb{R}^{n \times d_h}, \qquad i = 1, \ldots, H,
$$
:eqlabel:`eq_multihead-head`

再把它们的输出拼接起来，然后施加最后的线性投影$\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$（:numref:`fig_multi-head-attention`）：

$$
[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\, \mathbf{W}_o \in \mathbb{R}^{n \times d}.
$$
:eqlabel:`eq_multihead-output`

![多头注意力。每个注意力头读入同一组查询、键和值，把它们投影到自己的子空间（subspace）里并在那里做注意力；各头的输出被拼接，再由一个输出投影重新组合。](../img/mdl-attention-multi-head.svg)
:label:`fig_multi-head-attention`

### 参数量与浮点运算次数（Parameter and FLOP Counts）

把注意力头的宽度取为$d_h = d/H$，所有头合在一起的总维度就保持为$H d_h = d$。并排放在一起，$H$个查询投影合成单独一个$d \times d$矩阵，键投影、值投影和输出投影也是如此。把一次乘加（multiply-add）计为$2$次浮点运算（FLOP），则一层作用在$n$个词元上的多头自注意力需要

$$
\underbrace{8nd^2}_{\textrm{projections}} \;+\; \underbrace{4n^2 d}_{\textrm{scores and mixing}} \quad \textrm{FLOPs,} \qquad 4d^2 \ \textrm{parameters.}
$$
:eqlabel:`eq_multihead-flops`

对GPT-2 small的一层（$d = 768$，$n = 1{,}024$）而言，投影是$4.8$ GFLOPs，得分与值的混合是$3.2$ GFLOPs，参数是$2.4 \times 10^6$个。令人惊讶的是，参数量和主导的浮点运算次数都不依赖于头数$H$：把$d$分成$H$个注意力头，每个头的内积（inner product）缩小为原来的$1/H$，同时又要计算$H$个这样的头（只有$O(Hn^2)$的softmax开销（overhead）随$H$增长）。反过来说，$d_h$不能取得任意小：当$d_h = 1$时，标量（scalar）得分$q k_j$关于$k_j$单调（monotone），因此一个查询只能聚焦在极端（extremal）的键上（练习:exref:`ex_multihead-narrow-heads`）。实践中，标准取值是$d_h \in \{64, 128\}$。

### 与卷积和循环的比较（Comparison with Convolution and Recurrence）

:numref:`fig_cnn-rnn-self-attention`和:numref:`tab_cnn-rnn-attn`把一维卷积（convolution）（:numref:`chap_cnn`）、循环（recurrence）（:numref:`sec_rnn`）和自注意力加以比较，它们都是作用在宽度为$d$的$n$个词元上的序列到序列（sequence-to-sequence）层（layer）。

![五个词元的序列层连接。高亮的边表示输入如何在一层之内到达第三个输出：卷积核（kernel）大小为$k = 3$的卷积看得到它的邻居，循环沿着这条链一步一步传递信息，自注意力则把每个位置直接连起来。每个面板下方给出相距较远的词元之间的路径长度（path length），以及输出是否并行计算。](../img/mdl-attention-cnn-rnn-self-attention.svg)
:label:`fig_cnn-rnn-self-attention`

:把维度为$d$的$n$个词元映射为维度为$d$的$n$个词元的每层代价。
:label:`tab_cnn-rnn-attn`

| 层类型 | 复杂度（complexity） | 顺序运算（sequential operation） | 最大路径长度 |
|:--|:--|:--|:--|
| 卷积（核$k$） | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |
| 循环 | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| 自注意力 | $O(nd^2+n^2d)$ | $O(1)$ | $O(1)$ |

自注意力把$O(1)$个顺序步骤（训练（training）因此可以完全并行（parallelism））和任意一对词元之间$O(1)$的最大路径长度结合在一起，消除了长达$O(n)$步的循环梯度（gradient）链（:numref:`sec_bptt`）。代价是二次（quadratic）的$4n^2 d$得分与混合项；一旦$n > 2d$（对GPT-2 small而言是$n > 1{,}536$），它就超过$8nd^2$的投影代价。

### 实现（Implementation）

在`MultiHeadAttention`里，一个线性层一次算出全部$H$个注意力头的投影，`split_heads`把`(batch, length, H * d_h)`重塑为`(batch, H, length, d_h)`，于是`DotProductAttention`就能在一次批量（batch）运算中执行所有的头（:numref:`fig_head-split`）。投影默认省略加性偏置（bias）（`bias=False`），遵循的是现代Transformer的惯例。参数`num_kv_heads`用于键值头的共享（:numref:`subsec_kv-head-sharing`）。

```{.python .input #multihead-attention-linear-init}
%%tab jax
class Linear(nnx.Linear):  #@save
    """nnx.Linear with weights and biases drawn from U(-a, a), where
    a = 1/sqrt(in_features)."""
    def __init__(self, in_features, out_features, *, use_bias=True, rngs,
                 **kwargs):
        a = in_features ** -0.5
        init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(
            key, shape, dtype, -a, a)
        super().__init__(in_features, out_features, use_bias=use_bias,
                         kernel_init=init, bias_init=init, rngs=rngs,
                         **kwargs)
```

```{.python .input #multihead-attention-implementation-1}
%%tab pytorch
class MultiHeadAttention(nn.Module):  #@save
    """Multi-head attention with heads as an explicit axis; num_kv_heads <
    num_heads shares each key-value head across a group of query heads."""
    def __init__(self, num_hiddens, num_heads, dropout=0.0, bias=False,
                 num_kv_heads=None):
        super().__init__()
        assert num_hiddens % num_heads == 0, 'heads must divide num_hiddens'
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert num_heads % self.num_kv_heads == 0
        kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.attention = d2l.DotProductAttention(dropout)
        self.W_q = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        self.W_k = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_v = nn.Linear(num_hiddens, kv_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, mask=None):
        # queries: (batch, no. of queries, num_hiddens); keys and values:
        # (batch, no. of key-value pairs, num_hiddens). mask: boolean,
        # broadcastable to (batch, no. of queries, no. of keys), shared by
        # all heads, or to (batch, num_heads, no. of queries, no. of keys)
        q = self.split_heads(self.W_q(queries), self.num_heads)
        k = self.split_heads(self.W_k(keys), self.num_kv_heads)
        v = self.split_heads(self.W_v(values), self.num_kv_heads)
        group = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        if mask is not None and mask.dim() == 3:
            mask = mask[:, None]           # The same mask for every head
        # Shape of Y: (batch, num_heads, no. of queries, head width)
        Y = self.attention(q, k, v, mask)
        return self.W_o(self.merge_heads(Y))

    @property
    def attention_weights(self):
        """Weights of the last call: (batch, num_heads, queries, keys)."""
        return self.attention.attention_weights
```

```{.python .input #multihead-attention-implementation-1}
%%tab jax
class MultiHeadAttention(nnx.Module):  #@save
    """Multi-head attention with heads as an explicit axis; num_kv_heads <
    num_heads shares each key-value head across a group of query heads."""
    def __init__(self, num_hiddens, num_heads, dropout=0.0, bias=False,
                 num_kv_heads=None, *, rngs):
        assert num_hiddens % num_heads == 0, 'heads must divide num_hiddens'
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert num_heads % self.num_kv_heads == 0
        kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.attention = d2l.DotProductAttention(dropout, rngs=rngs)
        self.W_q = Linear(num_hiddens, num_hiddens, use_bias=bias, rngs=rngs)
        self.W_k = Linear(num_hiddens, kv_hiddens, use_bias=bias, rngs=rngs)
        self.W_v = Linear(num_hiddens, kv_hiddens, use_bias=bias, rngs=rngs)
        self.W_o = Linear(num_hiddens, num_hiddens, use_bias=bias, rngs=rngs)

    def __call__(self, queries, keys, values, mask=None):
        # queries: (batch, no. of queries, num_hiddens); keys and values:
        # (batch, no. of key-value pairs, num_hiddens). mask: boolean,
        # broadcastable to (batch, no. of queries, no. of keys), shared by
        # all heads, or to (batch, num_heads, no. of queries, no. of keys)
        q = self.split_heads(self.W_q(queries), self.num_heads)
        k = self.split_heads(self.W_k(keys), self.num_kv_heads)
        v = self.split_heads(self.W_v(values), self.num_kv_heads)
        group = self.num_heads // self.num_kv_heads
        k, v = jnp.repeat(k, group, axis=1), jnp.repeat(v, group, axis=1)
        if mask is not None and mask.ndim == 3:
            mask = mask[:, None]           # The same mask for every head
        # Shape of Y: (batch, num_heads, no. of queries, head width)
        Y = self.attention(q, k, v, mask)
        return self.W_o(self.merge_heads(Y))

    @property
    def attention_weights(self):
        """Weights of the last call: (batch, num_heads, queries, keys)."""
        return self.attention.attention_weights
```

![注意力头是同一次投影的切片（slice）。$n$个词元被投影后的查询被切成$H$条宽度为$d_h = d/H$的列切片，并成为单独的一条头轴（axis）；每个头各自做注意力，各头的输出在输出投影$\mathbf{W}_o$之前重新并排放好。键和值以同样的方式切开。](../img/mdl-attention-head-split.svg)
:label:`fig_head-split`

两个负责重塑并转置的辅助函数`split_heads`和`merge_heads`（:numref:`fig_head-split`）在做注意力之前，把最后一维$H d_h$折成显式的头轴`(batch, num_heads, length, width)`，事后再把$H$个头的输出重新拼接起来：

```{.python .input #multihead-attention-implementation-2}
%%tab pytorch
@d2l.add_to_class(MultiHeadAttention)  #@save
def split_heads(self, X, num_heads):
    """(batch, length, num_heads * width) -> (batch, num_heads, length,
    width)."""
    return X.reshape(X.shape[0], X.shape[1], num_heads, -1).transpose(1, 2)

@d2l.add_to_class(MultiHeadAttention)  #@save
def merge_heads(self, X):
    """Reverse split_heads: (batch, num_heads, length, width) -> (batch,
    length, num_heads * width)."""
    return X.transpose(1, 2).reshape(X.shape[0], X.shape[2], -1)
```

```{.python .input #multihead-attention-implementation-2}
%%tab jax
@d2l.add_to_class(MultiHeadAttention)  #@save
def split_heads(self, X, num_heads):
    """(batch, length, num_heads * width) -> (batch, num_heads, length,
    width)."""
    return X.reshape(X.shape[0], X.shape[1], num_heads, -1).swapaxes(1, 2)

@d2l.add_to_class(MultiHeadAttention)  #@save
def merge_heads(self, X):
    """Reverse split_heads: (batch, num_heads, length, width) -> (batch,
    length, num_heads * width)."""
    return X.swapaxes(1, 2).reshape(X.shape[0], X.shape[2], -1)
```

### 双复制任务上学习得到的注意力头（Learned Heads on the Copy-Both Task）
:label:`subsec_copy-both-learned`

现在我们在双复制任务上测试宽度$d = 16$的`MultiHeadAttention`（$d_v = 8$，用零填充（padding）到宽度$16$；键为$\mathbf{e}_1, \mathbf{e}_2$，查询为$\mathbf{e}_3$）。

```{.python .input #multihead-attention-learned-heads-on-the-copy-both-task-1}
%%tab pytorch
def copy_both_data(n, d=16, d_v=8):
    """One query, two position-only keys, values of width d_v padded to d."""
    V = torch.randn(n, 2, d_v)
    keys = torch.eye(d)[:2].expand(n, 2, d)    # e_1, e_2 mark the positions
    query = torch.eye(d)[2].expand(n, 1, d)    # e_3 asks for both values
    values = F.pad(V, (0, d - d_v))
    return query, keys, values, V.reshape(n, 1, 2 * d_v)

def train_copy_both(num_heads, num_kv_heads=None, num_steps=2000):
    model = MultiHeadAttention(16, num_heads, num_kv_heads=num_kv_heads)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(num_steps):
        query, keys, values, target = copy_both_data(256)
        loss = ((model(query, keys, values) - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

def evaluate_copy_both(model, n=10000):
    """Relative error on fresh examples; each head's weight on v_1."""
    query, keys, values, target = copy_both_data(n)
    with torch.inference_mode():
        err = (model(query, keys, values) - target).norm() / target.norm()
    return err.item(), model.attention_weights[0, :, 0, 0].tolist()
```

```{.python .input #multihead-attention-learned-heads-on-the-copy-both-task-1}
%%tab jax
def copy_both_data(key, n, d=16, d_v=8):
    """One query, two position-only keys, values of width d_v padded to d."""
    V = jax.random.normal(key, (n, 2, d_v))
    keys = jnp.broadcast_to(jnp.eye(d)[:2], (n, 2, d))  # e_1, e_2: positions
    query = jnp.broadcast_to(jnp.eye(d)[2], (n, 1, d))  # e_3 asks for both
    values = jnp.pad(V, ((0, 0), (0, 0), (0, d - d_v)))
    return query, keys, values, V.reshape(n, 1, 2 * d_v)

@nnx.jit
def copy_both_step(model, optimizer, key):
    query, keys, values, target = copy_both_data(key, 256)
    loss = lambda model: ((model(query, keys, values) - target) ** 2).mean()
    optimizer.update(model, nnx.grad(loss)(model))

def train_copy_both(num_heads, num_kv_heads=None, num_steps=2000):
    model = MultiHeadAttention(16, num_heads, num_kv_heads=num_kv_heads,
                               rngs=nnx.Rngs(d2l.get_key()))
    optimizer = nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param)
    # Full fp32 products: TF32, the default on recent NVIDIA cards, would
    # stop the error of a solved task near 1e-3 instead of fp32 rounding
    with jax.default_matmul_precision('highest'):
        for key in jax.random.split(d2l.get_key(), num_steps):
            copy_both_step(model, optimizer, key)
    return model

def evaluate_copy_both(model, n=10000):
    """Relative error on fresh examples; each head's weight on v_1."""
    query, keys, values, target = copy_both_data(d2l.get_key(), n)
    with jax.default_matmul_precision('highest'):
        Y = model(query, keys, values)
    err = jnp.linalg.norm(Y - target) / jnp.linalg.norm(target)
    return float(err), model.attention_weights[0, :, 0, 0].tolist()
```

对每个人头数$H \in \{1, 2, 4\}$各训练两个随机种子（seed）（它们共享同一个总宽度$d = 16$和参数量$1{,}024$），比较它们的相对重构误差（reconstruction error），以及每个头放在第一个值向量$\mathbf{v}_1$上的注意力权重$\alpha_1$：

```{.python .input #multihead-attention-learned-heads-on-the-copy-both-task-2}
%%tab pytorch, jax
print('H  run  parameters  error    weight on v_1, per head')
for num_heads in (1, 2, 4):
    for run in (1, 2):
        model = train_copy_both(num_heads)
        err, alpha_1 = evaluate_copy_both(model)
        print(f'{num_heads}  {run:3d}  {d2l.num_params(model):10d}  '
              f'{err:<#8.2g} ' + ' '.join(f'{a:.2f}' for a in alpha_1))
```

所有配置都有$4 \times 16^2 = 1{,}024$个参数。正如命题所预言的那样，$H = 1$停在$\sqrt{1/2} \approx 0.71$这个界上，而$H \in \{2, 4\}$学到彼此不同的头加权，并把误差降到$\sim 10^{-7}$。

### 共享的键和值（Shared Keys and Values）
:label:`subsec_kv-head-sharing`

在自回归生成（autoregressive generation）期间，过去的键和值被缓存在内存里，这样每个新词元都能注意此前的所有位置，而不必重算它们的投影（:numref:`sec_kv-cache`）。*分组查询注意力*（GQA）:cite:`Ainslie.Lee-Thorp.Jong.ea.2023`让每个键值头由一组$H / H_\textrm{kv}$个查询头共享，从而把这份缓存（cache）按因子$H / H_\textrm{kv}$缩小；令$H_\textrm{kv} = 1$，就得到*多查询注意力*（multi-query attention, MQA）:cite:`Shazeer.2019`。

在双复制任务上，共享的值头对每个值至多张成（span）$H_\textrm{kv} d_h$个坐标，因此要恢复一个$d_v$维的值，就需要$H_\textrm{kv} d_h \ge d_v$（练习:exref:`ex_multihead-sharing-keys-and-values`）。当$d = 16$、$d_v = 8$时，布局（layout）$(H, H_\textrm{kv}) = (2, 1)$和$(4, 2)$有$H_\textrm{kv} d_h = 8$，能把任务解到fp32精度；而$(4, 1)$的$H_\textrm{kv} d_h = 4$，尽管四个查询头学到了不同的加权，仍然回到$0.71$这个瓶颈：

```{.python .input #multihead-attention-sharing-keys-and-values}
%%tab pytorch, jax
print('H  H_kv  run  parameters  error    weight on v_1, per head')
for num_heads, num_kv_heads in ((2, 1), (4, 2), (4, 1)):
    for run in (1, 2):
        model = train_copy_both(num_heads, num_kv_heads)
        err, alpha_1 = evaluate_copy_both(model)
        print(f'{num_heads}  {num_kv_heads:4d}  {run:3d}  '
              f'{d2l.num_params(model):10d}  {err:<#8.2g} '
              + ' '.join(f'{a:.2f}' for a in alpha_1))
```

## 交叉注意力（Cross-Attention）

自注意力把同一个序列$\mathbf{X}$同时当作查询、键和值（`attention(X, X, X)`），*交叉注意力*则从目标序列$\mathbf{A}$取查询、从源序列$\mathbf{B}$取键和值（`attention(A, B, B)`），并且对$\mathbf{A}$的每个词元产生一行输出。编码器–解码器（encoder–decoder）Transformer在翻译时用交叉注意力读取已经编码的源句，多模态（multimodal）模型用它来让文本词元查询视觉特征（feature）:cite:`alayrac2022flamingo`。

不过，即便有多个注意力头，自注意力对词序仍然是盲的：在“Alice gave Bob the book”里交换*Alice*和*Bob*，*gave*处的输出并不改变。怎样注入序列的顺序，是:numref:`sec_positional-information`的主题。

## 小结

自注意力把序列中的每个词元投影成一个查询、一个键和一个值，以$O(nd^2 + n^2d)$次浮点运算，用$O(1)$个顺序步骤和$O(1)$的路径长度连接所有的位置对。因为单个注意力头对每个查询只形成值的一个凸混合（convex mixture），任何单个注意力头在同时检索两个独立的值时，相对平方误差至少为$1/2$。多头注意力并行运行$H$个宽度为$d_h = d/H$的子空间头，再经由$\mathbf{W}_o$组合它们的输出，从而越过这一瓶颈；它需要$4d^2$个参数和$8nd^2 + 4n^2d$次浮点运算，二者都不依赖于$H$。分组查询注意力和多查询注意力在查询组之间共享$H_\textrm{kv} < H$个键值头，把生成时的缓存按因子$H/H_\textrm{kv}$缩小；只要共享值的宽度$H_\textrm{kv} d_h$容得下被检索的特征，检索能力就得以保持。

## 练习

1. [code] **窄的注意力头。**在$d_h = d/H$时，:eqref:`eq_multihead-flops`的主导计数并不依赖于$H$，因此头的个数看起来可以不另花代价，自由取到$H = d$。考虑一个注意力头，它对键$\mathbf{k}_1, \ldots, \mathbf{k}_m \in \mathbb{R}^{d_h}$的得分是$\mathbf{q}^\top \mathbf{k}_j / \sqrt{d_h}$，并且没有掩码。当查询被乘上一个无界增大的因子之后，若它的权重集中到$\mathbf{k}_j$上，就称这个查询在键$j$上是尖锐的（sharp）。
    1. 设$d_h = 1$，且各标量键互不相同。证明每个查询的权重都关于$k_j$单调。由此得出：这种注意力头的查询，只能在最大的键或最小的键上是尖锐的。
    1. 证明当$d_h = 2$时，可以选取键和查询，使得对查询到键的每一种指派，$n$个查询中的每一个都在它自己选定的那个键上是尖锐的。
    1. 用这两条结果说明，当$H$趋近$d$时，一层会放弃哪些注意力模式。
    1. 对`MultiHeadAttention`的前向传播（forward pass）计时，暂退法（dropout）取0，做自注意力，取$d = 256$、$n = 512$，小批量（minibatch）含$8$条序列，$H \in \{1, 2, 4, 8, 16, 32, 64\}$。先做一次热身调用，并且要等到结果返回再停表。报告最慢配置与最快配置的比值。指出哪一项代价随$H$增长、而又被:eqref:`eq_multihead-flops`漏掉了，并验证它能够解释这一趋势。
   :exlabel:`ex_multihead-narrow-heads`

1. [code] **注意力头即切片。**`MultiHeadAttention`对查询、键和值各自计算一个宽度为$d$的投影，再用`split_heads`把它切成若干个注意力头。
    1. 头$i$拥有`W_q`、`W_k`和`W_v`输出特征的一个切片。确定`W_o`的哪些输入特征接收该头的输出。写一段前向传播，对各个头做循环，施加切出来的投影，并且每个头调用一次`d2l.DotProductAttention`。在带填充掩码的随机输入上验证，它与暂退法为0的`MultiHeadAttention`一致，再把循环推广到`num_kv_heads < num_heads`。
    1. 把`split_heads`的函数体换成`X.reshape(X.shape[0], num_heads, X.shape[1], -1)`，它返回的张量（tensor）形状相同。说明此时每个“头”持有的是哪些数，在随机输入上表明输出发生了变化，并解释为什么没有任何形状检查能发现这个错误。哪些输入长度和宽度（如果有的话）会让两个版本给出相同的结果？

1. **置换源。**在交叉注意力中，查询来自$\mathbf{A} \in \mathbb{R}^{n \times d}$，键和值来自$\mathbf{B} \in \mathbb{R}^{m \times d}$，两者都不携带位置信息（positional information）。设$\boldsymbol{\Pi}$是一个$m \times m$的置换矩阵（permutation matrix）。
    1. 证明：在不加掩码时，若把键参数和值参数中的$\mathbf{B}$都换成$\boldsymbol{\Pi}\mathbf{B}$，则`MultiHeadAttention`的输出不变；若只在键参数中替换，输出在一般情况下会改变。
    1. 现在设填充掩码只把$\mathbf{B}$的前$\ell$行标为有效。当掩码保持不动时，哪些置换不会改变输出？
   :exlabel:`ex_multihead-permuting-the-source`

1. [code] **几乎相同的注意力头。** ● 权重为$(0.5 + \epsilon, 0.5 - \epsilon)$和$(0.5 - \epsilon, 0.5 + \epsilon)$的两个注意力头给出两个不同的混合，因此对每一个$\epsilon > 0$，线性读出都能精确地把它们求逆。
    1. 写出这个$2 \times 2$混合矩阵，计算它的特征值（eigenvalue）和特征向量（eigenvector），并把条件数（condition number）表示成$\epsilon$的函数。
    1. 给两个混合都加上标准差（standard deviation）为$\sigma = 0.01$的独立高斯噪声（noise），并对$\epsilon \in \{0.4, 0.1, 0.03, 0.01, 0.003, 0.001\}$用`readout_error`测量误差。在对数（logarithmic）坐标轴上把误差对$\epsilon$作图，读出曲线呈直线那一段的斜率，并用（a）中的条件数加以解释。
    1. 一层在刚初始化时，每个注意力头对双复制任务两个位置所赋的权重都接近$(0.5, 0.5)$。修改`train_copy_both`，每隔20步记录相对误差和每个头的权重，并对$H = 2$把这两者都画出来。用混合矩阵的条件（conditioning）解释前几百步里误差曲线的形状。再对$H = 8$重复一次，并把最终的注意力头分成：接近独热的、软但彼此不同的、以及几乎是在复制另一个头的。
   :exlabel:`ex_multihead-nearly-identical-heads`

1. **界所计数的是什么。** ● :numref:`subsec_one-mixture-bottleneck`的命题把softmax权重固定住了，但它的误差界依托一个更弱的事实：读出收到的是单个向量$\mathbf{m} \in \mathbb{R}^{d_v}$，而必须产出的目标是$\mathbf{t} \in \mathbb{R}^{2d_v}$。
    1. 设$\mathbf{m} \in \mathbb{R}^{d_v}$是$\mathbf{v}_1$和$\mathbf{v}_2$的任意函数，包括权重依赖于这些值的混合，并设$\mathbf{W}_o \in \mathbb{R}^{d_v \times 2d_v}$为任意矩阵。证明
       $$\mathbb{E}\,\|\mathbf{m}\mathbf{W}_o - \mathbf{t}\|^2 \geq \tfrac{1}{2}\, \mathbb{E}\,\|\mathbf{t}\|^2.$$
       由此得出：只要读出是线性的，并且收到的是$d_v$个数，那么依赖于内容的键、更多的层，或残差连接（residual connection），都不会使这个界失效。
    1. 宽度为$d$、含有两个宽度$d_h = d/2$的注意力头的一层，接收值$\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^{d/2}$，并用零填充到宽度$d$。给出每个头的注意力权重、值投影$\mathbf{W}_i^{(v)}$，以及一个能精确解出该任务的输出投影$\mathbf{W}_o$。把你的权重与:numref:`subsec_copy-both-learned`中打印出来的那些比较。
    1. 把该命题推广到$k$个源位置，其上的值$\mathbf{v}_1, \ldots, \mathbf{v}_k \in \mathbb{R}^{d_v}$是相互独立的标准高斯，目标是$[\mathbf{v}_1; \ldots; \mathbf{v}_k]$。$H$个头中的每一个都对值施加固定权重，头$i$的权重构成矩阵$\mathbf{A} \in \mathbb{R}^{H \times k}$的第$i$行，线性读出看得到全部$H$个混合。证明最佳相对平方误差是
       $$1 - \frac{\operatorname{rank}(\mathbf{A})}{k},$$
       并且元素全为正的softmax权重可以达到$\operatorname{rank}(\mathbf{A}) = \min(H, k)$。
   :exlabel:`ex_multihead-what-the-bound-counts`

1. [code] **在双复制任务上共享键和值。** ● 设宽度为$d$的一层有$H$个宽度为$d_h = d/H$的查询头，以及$H_\textrm{kv} < H$个键值头。
    1. 用练习:exref:`ex_multihead-what-the-bound-counts`中的计数证明：它能够解出该任务，仅当$H_\textrm{kv} d_h \ge d_v$，并且这个条件是充分的。
    1. 用`train_copy_both(2, 1)`训练一层，其中两个查询头共享一个键值头。找出两个头之间不相同的参数，以及它们所共享的参数，并根据双复制任务解释，为什么这种差异必然出现在你找到的地方。
   :exlabel:`ex_multihead-sharing-keys-and-values`

[讨论](https://d2l.discourse.group/t/36770)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.3]{.kicker}

自注意力、多头注意力与键值共享<br>**自注意力 · 单头混合瓶颈 · 并行子空间头 · 浮点运算与参数量 · GQA与MQA**
:::
:::

::: {.slide title="为什么一个序列必须以多种方式查询自身"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **多个句法论元：**在“Alice gave Bob the book”中，解释动词*gave*需要辨认出给予者（*Alice*）、接受者（*Bob*）和客体（*book*）。
- **单头瓶颈：**单个注意力头对每个查询计算*一个*概率分布，并返回单独一个混合向量（GPT-2 small中是$64$个浮点数（float）），把所有被注意到的论元平均在一起。
- **并行的子空间头：**并行做$H$次相互独立的查找，一个词元就能同时取回多个彼此不同的论元。
:::

::: {.col .fig .big}
@fig:ch10-attn-mha-multi-arg
:::
:::
:::

::: {.slide title="自注意力：每个词元三个学习得到的投影"}
[自注意力的形式]{.kicker}

::: {.cols .vc}
::: {.col}
- **同一个输入$\mathbf{X} \in \mathbb{R}^{n \times d}$上的三种角色：**
  $$\textrm{SelfAttention}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_q)(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$$
- **查询（$\mathbf{q}_i = \mathbf{x}_i \mathbf{W}_q$）：**位置$i$所寻找的上下文特征。
- **键（$\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_k$）与值（$\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_v$）：**位置$j$向外展示的是什么，以及被选中时它返回的内容向量。
:::

::: {.col .fig}
@fig:ch10-attn-mha-qkv-projections
:::
:::
:::

::: {.slide title="为什么查询和键需要分开的矩阵"}
[查找的不对称]{.kicker}

::: {.cols .vc}
::: {.col}
- **对称的半正定陷阱（$\mathbf{W}_q = \mathbf{W}_k = \mathbf{W}$）：**取$\mathbf{u}_i = \mathbf{x}_i \mathbf{W}$会使得分矩阵$s_{ij} = \mathbf{u}_i^\top \mathbf{u}_j / \sqrt{d_h}$既对称又半正定。
- **柯西–施瓦茨自亲和（self-affinity）界：**
  $$s_{ij} \le \sqrt{s_{ii}\,s_{jj}}$$
- **语言上的失效方式：**得分是对称的（$s_{ij} = s_{ji}$），而且由于$s_{ij} \le \max(s_{ii}, s_{jj})$，一个动词和一个名词永远不能*各自*偏好对方胜过自己。分开的$\mathbf{W}_q \neq \mathbf{W}_k$去掉了这两条限制。
:::

::: {.col .fig}
@fig:ch10-attn-mha-asymmetry
:::
:::
:::

::: {.slide title="演算例子：五词句子上的一个注意力头"}
[追踪自注意力]{.kicker}

把“Alice gave Bob the book”中的每个词表示成一个$9\text{D}$向量，由$4\text{D}$独热语法角色和$5\text{D}$独热词指示拼接而成，头宽为$d_h = 2$：

::: {.cols .vc}
::: {.col}
| 词元 | 语法角色 | 查询$\mathbf{x}_i\mathbf{W}_q$ | 键$\mathbf{x}_i\mathbf{W}_k$ |
| :--- | :--- | :---: | :---: |
| *Alice, Bob* | 人 | $(1, -1)$ | $(1, 1)$ |
| *gave* | 动作（动词） | $(1, 1)$ | $(1, -1)$ |
| *book* | 事物 | $(1, -1)$ | $(1, 1)$ |
| *the* | 功能词 | $(0, 0)$ | $(0, 0)$ |
:::

::: {.col}
- **为*gave*打分：**它的查询$(1, 1)$与每个名词的键$(1, 1)$的点积为$2$，与*gave*和*the*的点积为$0$。
- **缩放与softmax：**除以$\sqrt{2}$之后，三个名词上的得分是$1.41$，其余位置为$0$，于是每个名词的权重为$e^{1.41}/(3e^{1.41}+2) \approx \mathbf{0.29}$，*gave*和*the*上为$\mathbf{0.07}$。
:::
:::
:::

::: {.slide title="可视化“Alice gave Bob the book”上的一个注意力头"}
[几何与因果掩码]{.kicker}

![一个自注意力头把“gave”对全部五个词打分。](../img/mdl-attention-self-attention.svg){.nostretch width=90%}
:::

::: {.slide title="计算“Alice gave Bob the book”上的一个注意力头"}
[几何与因果掩码]{.kicker}

@!multihead-attention-self-attention-1
:::

::: {.slide title="单头瓶颈：双复制任务"}
[信息论极限]{.kicker}

在我们的句子里，*gave*得到的是等权混合$0.29\,\mathbf{v}_{\textrm{Alice}} + 0.29\,\mathbf{v}_{\textrm{Bob}} + 0.29\,\mathbf{v}_{\textrm{book}}$。为了量化为什么一个注意力头拆不开多个论元，定义**双复制任务**：

::: {.cols .vc}
::: {.col}
- **设定：**两个源位置持有相互独立的高斯值$\mathbf{v}_1, \mathbf{v}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_v})$，键是固定的、只含位置；一个查询必须经由线性读出输出$\mathbf{t} = [\mathbf{v}_1; \mathbf{v}_2] \in \mathbb{R}^{2d_v}$。
- **单一混合的瓶颈：**因为键是固定的，单个注意力头赋予固定权重$(\alpha_1, \alpha_2)$，交给读出的只有*一个*$d_v$维向量$\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$。
:::

::: {.col .fig}
![一个注意力头产生单一的混合；两个注意力头提供两个相互独立的混合。](../img/mdl-attention-one-head-averages.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定理：任何单个注意力头都损失一半方差"}
[下界的证明]{.kicker}

::: {.cols .vc}
::: {.col}
- **最优贝叶斯（Bayes）估计量：**给定$\mathbf{m} = \alpha_1 \mathbf{v}_1 + \alpha_2 \mathbf{v}_2$，$\mathbf{v}_1$的最小均方误差估计量是$\mathbb{E}[\mathbf{v}_1 \mid \mathbf{m}] = \frac{\alpha_1}{\alpha_1^2 + \alpha_2^2}\,\mathbf{m}$，留下的残差方差为$\frac{\alpha_2^2}{\alpha_1^2 + \alpha_2^2}$。
- **误差守恒：**估计$\mathbf{v}_2$留下残差方差$\frac{\alpha_1^2}{\alpha_1^2 + \alpha_2^2}$；二者之和是$1$，目标方差是$2$，因此对*每一个*$(\alpha_1, \alpha_2)$，相对均方误差都是**$1/2$**（均方根误差$\sqrt{1/2} \approx 0.707$）。
- **两个注意力头可以精确求逆：**两个不同的加权构成一个可逆的$2 \times 2$混合矩阵。
:::

::: {.col .fig}
@fig:ch10-attn-mha-copy-both-bound
:::
:::
:::

::: {.slide title="两个注意力头把混合求逆到机器精度"}
[实验验证]{.kicker}

两个加权不同的注意力头（即便是$(0.88, 0.12)$和$(0.12, 0.88)$这样的软加权）提供两个线性无关的混合$[\mathbf{m}_1; \mathbf{m}_2] \in \mathbb{R}^{2d_v}$，线性读出把它们求逆到`float32`精度：

@!multihead-attention-one-head-must-average-1

::: {.d2l-note .rule}
同时恢复$k$个相互独立的$d_v$维值，需要两样资源：（1）**至少$k$套线性无关的注意力加权**（$\operatorname{rank}(\mathbf{A}) = k$），以及（2）**至少一共$k\,d_v$个输出坐标**（放得下的空间）。
:::
:::

::: {.slide title="多头注意力：并行的子空间查找"}
[多头架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **子空间投影（$i = 1, \ldots, H$）：**每个头$i$经由$\mathbf{W}_i^{(q)}, \mathbf{W}_i^{(k)}, \mathbf{W}_i^{(v)} \in \mathbb{R}^{d \times d_h}$，把$\mathbf{X} \in \mathbb{R}^{n \times d}$投影到宽度$d_h = d/H$：
  $$\mathbf{Z}_i = \mathrm{softmax}\!\left(\frac{(\mathbf{X}\mathbf{W}_i^{(q)})(\mathbf{X}\mathbf{W}_i^{(k)})^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_i^{(v)}$$
- **拼接与输出投影：**把全部$H$个头的输出拼接成$n \times H d_h$，再用$\mathbf{W}_o \in \mathbb{R}^{H d_h \times d}$在头与头之间混合：
  $$\textrm{MHA}(\mathbf{X}) = [\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\,\mathbf{W}_o \in \mathbb{R}^{n \times d}$$
:::

::: {.col .fig}
![多头注意力并行做H次子空间查找，并投影拼接之后的输出。](../img/mdl-attention-multi-head.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数量与浮点运算次数不依赖于H"}
[计算复杂度]{.kicker}

::: {.cols .vc}
::: {.col}
- **主导复杂度（$d_h = d / H$）：**
  $$\textrm{Params} = 4d^2, \qquad \textrm{FLOPs} = 8nd^2 + 4n^2 d$$
- **GPT-2 Small的一层（$d = 768, n = 1{,}024$）：**$2.36\text{M}$个参数，投影$4.83\text{ GFLOPs}$，得分与值的混合$3.22\text{ GFLOPs}$——无论$H = 1$还是$H = 12$都相同。
- **为什么不能取$H = d$（$d_h = 1$）？**当$d_h = 1$时，标量得分$q_i k_j$关于$k_j$单调，因此查询只能锐化到极端的键上。
:::

::: {.col .fig}
@fig:ch10-attn-mha-flop-invariance
:::
:::
:::

::: {.slide title="比较卷积、循环与注意力"}
[序列层的分类]{.kicker}

::: {.cols .vc}
::: {.col}
| 层类型 | 浮点运算复杂度 | 顺序步骤 | 最大路径长度 |
| :--- | :--- | :---: | :---: |
| **一维卷积（核$k$）** | $O(knd^2)$ | $O(1)$ | $O(n/k)$ |
| **循环神经网络（recurrent neural network, RNN）** | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| **自注意力** | $O(nd^2 + n^2d)$ | **$O(1)$** | **$O(1)$** |

- 自注意力同时达到$O(1)$的并行训练深度，以及$O(1)$的词元到词元直接路径长度；它的$4n^2d$项只有在$n > 2d$时才超过$8nd^2$。
:::

::: {.col .fig}
![卷积、循环与自注意力的连接方式、路径长度和并行性。](../img/mdl-attention-cnn-rnn-self-attention.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用张量重塑与转置把注意力头向量化"}
[批量的头轴]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们并不在Python循环里发起$H$次分开的矩阵乘法（matrix multiplication），而是一次把所有头投影到`(batch, n, H * d_h)`。
- **`split_heads`：**把特征轴重塑为`(batch, n, H, d_h)`，再把轴`1`和`2`对调，得到`(batch, H, n, d_h)`，于是`H`充当批量维。
- **`merge_heads`：**把轴`1`和`2`换回来，并在$\mathbf{W}_o$之前把`(H, d_h)`展平为`H * d_h`。
:::

::: {.col .fig}
![把投影得到的（n, d）张量切成H个宽度为d_h = d/H的头。](../img/mdl-attention-head-split.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现MultiHeadAttention"}
[模块实现]{.kicker}

一个模块同时覆盖多头注意力（`num_kv_heads = num_heads`）和分组查询注意力（`num_kv_heads < num_heads`）。构造函数按`num_kv_heads`来确定键投影和值投影的尺寸：

@-multihead-attention-implementation-1[1-16]
:::

::: {.slide title="实现MultiHeadAttention（续）"}
[模块实现]{.kicker}

前向传播先切分注意力头，再把每个键值头在它的查询组上重复，然后做注意力：

@multihead-attention-implementation-1[17-]
:::

::: {.slide title="陷阱：直接重塑为(B, H, n, d_h)"}
[静默的张量错误]{.kicker}

::: {.cols .vc}
::: {.col}
- **正确做法（先重塑，再交换轴1和轴2）：**把每个词元的$d$维向量分成$H$段，每段宽度为$d_h$。
- **错误做法（`X.reshape(B, H, n, d_h)`）：**内存沿序列轴$n$是行主序（row-major）的，直接重塑会把前$n/H$个*词元*装进“头0”。
- **形状恰好吻合，因而隐蔽：**两者都返回`(B, H, n, d_h)`，所以没有任何形状检查能抓住这个错误。
:::

::: {.col .fig}
@fig:ch10-attn-mha-reshape-bug
:::
:::

@multihead-attention-implementation-2
:::

::: {.slide title="在双复制任务上训练的多头层"}
[实验验证]{.kicker}

我们在双复制任务上，用Adam把`MultiHeadAttention`训练$2{,}000$步（$d = 16$，值的$d_v = 8$填充到$16$，所有模型都有$4 \times 16^2 = 1{,}024$个参数）：

@!multihead-attention-learned-heads-on-the-copy-both-task-2

- **$H = 1$个头：**相对误差停在$0.71 \approx \sqrt{1/2}$，注意力权重接近$(0.50, 0.50)$，与定理相符。
- **$H \in \{2, 4\}$个头：**会自动分工（一个头在$\mathbf{v}_1$上放置的权重$> 0.80$，另一个在$\mathbf{v}_1$上放置的权重$< 0.20$），把相对误差降到`float32`的舍入水平（$\sim 10^{-7}$）。
:::

::: {.slide title="分组查询注意力（GQA）与多查询注意力（MQA）"}
[键值头共享]{.kicker}

::: {.cols .vc}
::: {.col}
- **生成时的瓶颈：**自回归解码（decode）把过去的键和值缓存在GPU内存中（每层每个词元$2 \cdot H \cdot d_h$个浮点数）。
- **GQA（$H_{\textrm{kv}} < H$）与MQA（$H_{\textrm{kv}} = 1$）：**每个键值头由一组$H / H_{\textrm{kv}}$个查询头共享，从而把键值缓存（key–value cache, KV cache）缩小$H / H_{\textrm{kv}}$倍（例如，16位的GPT-2 small在$12 \to 4$时，每个词元$36\text{ KiB} \to 12\text{ KiB}$）。
- **子空间容量条件：**共享的值头对每个词元张成$H_{\textrm{kv}} d_h$个坐标，因此要复制$d_v$维的值，就需要$H_{\textrm{kv}} d_h \ge d_v$：
:::

::: {.col .fig}
![多头注意力（MHA）、GQA与MQA的键值头共享拓扑（topology）。](../img/mdl-transformers-gqa.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在双复制上检验键值头共享"}
[GQA与MQA实验]{.kicker}

取$d = 16$和$d_v = 8$，评估$(H, H_{\textrm{kv}}) \in \{(2, 1), (4, 2), (4, 1)\}$，以检验子空间容量的阈值$H_{\textrm{kv}} d_h \ge d_v$：

@!multihead-attention-sharing-keys-and-values

- **值宽度足够（$(2, 1)$和$(4, 2)$）：**两者都有$H_{\textrm{kv}} d_h = 8 = d_v$，并且只用$768$个参数而不是$1{,}024$个，就把双复制任务解到了机器精度（machine precision）（$\sim 10^{-7}$）。
- **值的瓶颈（$(4, 1)$）：**有四个查询头（四种不同的加权），但共享的值坐标只有$H_{\textrm{kv}} d_h = 1 \times 4 = 4 < 8$个，于是回到$0.71$的误差界。
:::

::: {.slide title="自注意力与交叉注意力"}
[输入路由]{.kicker}

::: {.cols .vc}
::: {.col}
- **自注意力（`attention(X, X, X)`）：**查询、键和值都来自同一个序列$\mathbf{X} \in \mathbb{R}^{n \times d}$，得分矩阵是$n \times n$。
- **交叉注意力（`attention(A, B, B)`）：**查询来自目标$\mathbf{A} \in \mathbb{R}^{n \times d}$，键和值来自源$\mathbf{B} \in \mathbb{R}^{m \times d}$，得分矩阵是$n \times m$。
- **源的置换不变性（permutation invariance）：**在不加掩码的交叉注意力中，把各行按$\mathbf{B} \mapsto \boldsymbol{\Pi}\mathbf{B}$置换，不会改变$\mathbf{A}$的每个查询处的输出。
:::

::: {.col .fig .big}
@fig:ch10-attn-mha-self-vs-cross
:::
:::
:::

::: {.slide title="概念检查：注意力头、浮点运算与GQA容量"}
[检查你的理解]{.kicker}

检验你对多头的缩放和容量界的理解：

1. **浮点运算的交叉点（crossover）：**对于隐藏宽度（hidden width）为$d = 4{,}096$、有$H = 32$个注意力头（$d_h = 128$）的一层，序列长度$n$等于多少时，二次的得分与混合浮点运算次数（$4n^2 d$）等于线性的QKVO（查询、键、值、输出）投影浮点运算次数（$8nd^2$）？把$H$改成$64$会改变这个交叉点吗？
2. **一般的$k$值复制界：**如果一个查询用$H$个注意力头、以固定的注意力权重矩阵$\mathbf{A} \in \mathbb{R}^{H \times k}$去检索$k$个相互独立的高斯值$[\mathbf{v}_1; \ldots; \mathbf{v}_k]$，最小相对平方误差是多少？
3. **词序不变性：**如果把*Alice*和*Bob*对调，得到“Bob gave Alice the book”，在$H = 12$个注意力头时，*gave*处不加掩码的自注意力输出会改变吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$n = 2d = 8{,}192$个词元**（$4n^2d = 8nd^2 \iff n = 2d$）。把$H$改成$64$，两项主导的浮点运算次数和这个交叉点都不变。
2. **$1 - \operatorname{rank}(\mathbf{A}) / k$**（前提是输出有足够的空间$H d_h \ge k d_v$）；当$H = 1$且$k = 2$时，$\operatorname{rank}(\mathbf{A}) = 1$，得到$1 - 1/2 = 1/2$。
3. **不会。**对调两个词元，会在每一个注意力头上把它们的键和值一起置换，因此*gave*处的加权和完全相同——这正是要引入位置编码（positional encoding）的原因（§{sec_positional-information}）。
:::
:::

::: {.slide title="小结：自注意力与多个注意力头"}
[要点]{.kicker}

| 概念 / 变体 | 数学形式 / 维度 | 参数与浮点运算 | 关键能力 / 瓶颈 |
| :--- | :--- | :--- | :--- |
| **单个注意力头（$H=1$）** | $\mathrm{softmax}\!\left(\frac{\mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top}{\sqrt{d_h}}\right)\mathbf{X}\mathbf{W}_v$ | $3d d_h$个参数；$O(nd d_h + n^2 d_h)$ | 每个查询形成1个混合；复制2个值时均方误差$\ge 1/2$ |
| **分开的$\mathbf{W}_q \neq \mathbf{W}_k$** | 非对称的得分矩阵$\mathbf{Q}\mathbf{K}^\top$ | 把查询子空间和键子空间解耦 | 摆脱共享映射的半正定界$s_{ij} \le \sqrt{s_{ii}s_{jj}}$ |
| **多头注意力（MHA）** | $[\mathbf{Z}_1, \ldots, \mathbf{Z}_H]\mathbf{W}_o$，$d_h = d/H$ | **$4d^2$个参数；$8nd^2 + 4n^2d$次浮点运算** | 每个查询有$H$个不同的混合，代价不随$H$改变 |
| **分组查询（GQA）** | $H$个查询头共享$H_{\textrm{kv}}$个键值头 | $(2 + 2 H_{\textrm{kv}}/H)d^2$个参数 | 把生成时的键值缓存缩小$H/H_{\textrm{kv}}$倍；需要$H_{\textrm{kv}}d_h \ge d_v$ |
| **多查询（MQA）** | 全部$H$个查询头共享$H_{\textrm{kv}} = 1$个键值头 | $(2 + 2/H)d^2$个参数 | 键值缓存至多缩小$H\times$ |
| **交叉注意力** | `attention(A, B, B)`（$n$个查询，$m$个键） | $O((n+m)d^2 + nmd)$次浮点运算 | 把信息从源$\mathbf{B}$路由（routing）到目标$\mathbf{A}$ |
:::
