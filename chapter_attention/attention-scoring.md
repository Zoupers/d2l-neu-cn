# 注意力得分与掩码（Attention Scoring and Masking）
:label:`sec_attention-scoring-functions`

在 :numref:`sec_attention-pooling` 中，注意力权重（attention weight）由输入空间里欧氏距离（Euclidean distance）上的一个固定高斯核（Gaussian kernel）决定。然而在序列（sequence）模型中，相似度必须学习得到——动词在寻找自己的主语时，要的是扮演该句法角色的那个词，而不是原始嵌入（embedding）离得最近的词。把这种软查找做成可训练的网络层（layer），会引出两个问题：这一层应当计算哪种得分（score）函数 $a(\mathbf{q}, \mathbf{k})$，以及哪些查询（query）–键（key）对应当被排除在查找之外？

一个注意力头（attention head）在读取 $n = 1{,}024$ 个词元（token）时，每个序列都要评估 $n^2 = 1{,}048{,}576$ 个查询–键对，因此得分必须足够便宜，并能干净地映射到矩阵乘法（matrix multiplication）硬件上。此外，无效的对——例如变长小批量（minibatch）中的填充（padding）词元，或自回归（autoregressive）语言模型（language model）中的未来词元——必须在归一化（normalization）之前被置零。

本节推导*缩放点积注意力*（scaled dot-product attention）（$\mathbf{q}^\top\mathbf{k}/\sqrt{d}$），解释因子 $1/\sqrt{d}$ 如何在初始化（initialization）时防止 softmax 饱和，实现布尔掩码（mask）及其复合，并展示学习得到的注意力如何仅凭输出监督就恢复序列对齐（alignment）。

```{.python .input #attention-scoring-attention-scoring-and-masking}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #attention-scoring-attention-scoring-and-masking}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 点积注意力（Dot-Product Attention）

把 :numref:`sec_attention-pooling` 中单位带宽（bandwidth）高斯核的负平方距离展开，可以得到一个内积（inner product），再加上两个平方范数（norm）：

$$
a(\mathbf{q}, \mathbf{k}_i) = -\frac{1}{2} \|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i -\frac{1}{2} \|\mathbf{k}_i\|^2 -\frac{1}{2} \|\mathbf{q}\|^2.
$$
:eqlabel:`eq_gaussian-expansion`

由于 $-\tfrac{1}{2}\|\mathbf{q}\|^2$ 对所有键 $i$ 都是常数，softmax 归一化会把它消掉。若所有键的范数相等，$-\tfrac{1}{2}\|\mathbf{k}_i\|^2$ 同样会被消掉。即便键的范数并不相同，丢掉这两项范数，就得到*点积得分* $\mathbf{q}^\top \mathbf{k}_i$。不同于会惩罚较大 $\|\mathbf{k}_i\|$ 的高斯核，点积允许键的范数充当乘性先验（prior）：更长的键会从每一个与它对齐的查询那里吸引到更大的权重（练习 :exref:`ex_queries-keys-values-average-two-values`c）。

早期的神经机器翻译（neural machine translation）模型用的则是一个单隐藏层的多层感知机（multilayer perceptron, MLP），称为*加性注意力*（additive attention） :cite:`Bahdanau.Cho.Bengio.2014`：

$$a(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k}) \in \mathbb{R},$$
:eqlabel:`eq_additive-attn`

其中学习得到的矩阵为 $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$、$\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$，权重向量为 $\mathbf{w}_v \in \mathbb{R}^{r}$。尽管加性得分与点积得分的渐近运算次数相近（对 $n$ 个查询和 $m$ 个键而言，$O(nmr)$ 相对于 $O(nmd)$），加性注意力必须物化一个 $n \times m \times r$ 的隐藏激活（activation）张量（tensor），并逐元素施加 $\tanh$。点积注意力则用单独一次矩阵乘法 $\mathbf{Q}\mathbf{K}^\top$ 算出全部 $n \times m$ 个得分。双线性（bilinear）得分不如多层感知机一般，不过当查询和键本身是由学习得到的投影（projection）$(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ 产生时，少掉的这点一般性在实践上并无影响（另见练习 :exref:`ex_attention-scoring-additive-near-zero`）。

还剩下一个关键的缩放因子。设 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^d$ 的各个坐标是均值为 $0$、方差（variance）为 $1$ 的独立随机变量。于是每一项 $q_j k_j$ 的均值都是 $0$、方差都是 $1$，因此和 $\mathbf{q}^\top \mathbf{k}$ 的均值为 $0$、方差为 $d$（$d = 64$ 时标准差（standard deviation）为 $8$）。为避免过大的点积在 $d$ 很大时把 softmax 推进梯度（gradient）消失的区域，:citet:`Vaswani.Shazeer.Parmar.ea.2017` 将其除以 $\sqrt{d}$ 以恢复单位方差，得到*缩放点积*得分：

$$a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i / \sqrt{d}.$$
:eqlabel:`eq_dot_product_attention`

这里 $1/\sqrt{d}$ 扮演的是 :numref:`sec_attention-pooling` 中逆温度（inverse temperature）$1/\sigma^2$ 的角色，并自动按向量宽度 $d$ 标定。随后 softmax 归一化给出注意力权重

$$\alpha(\mathbf{q}, \mathbf{k}_i) = \mathrm{softmax}(a(\mathbf{q}, \mathbf{k}_i)) = \frac{\exp(\mathbf{q}^\top \mathbf{k}_i / \sqrt{d})}{\sum_{j=1}^m \exp(\mathbf{q}^\top \mathbf{k}_j / \sqrt{d})},$$
:eqlabel:`eq_attn-scoring-alpha`

而输出为 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$。

### 一个手算示例（A Worked Example）
:label:`subsec_attention-worked-example`

设 $d = 4$（因此 $1/\sqrt{d} = 1/2$），并有两个查询和三个键值对（key–value pair）：

$$
\begin{aligned}
\mathbf{q}_1 &= (2, 2, 0, 0), & \mathbf{k}_1 &= (1, 1, 0, 0), & \mathbf{v}_1 &= (1, 0),\\
\mathbf{q}_2 &= (0, 0, 2, 0), & \mathbf{k}_2 &= (0, 0, 1, 1), & \mathbf{v}_2 &= (0, 1),\\
& & \mathbf{k}_3 &= (0, 0, 1, -1), & \mathbf{v}_3 &= (1, 1).
\end{aligned}
$$

1. *得分：* $\mathbf{q}_1$ 与三个键的原始点积为 $(4, 0, 0)$；$\mathbf{q}_2$ 的原始点积为 $(0, 2, 2)$。
2. *缩放：* 除以 $\sqrt{4} = 2$，得到 $(2, 0, 0)$ 和 $(0, 1, 1)$。
3. *Softmax：* $\mathbf{q}_1$ 分配的权重为 $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx (0.787, 0.107, 0.107)$；$\mathbf{q}_2$ 分配的权重为 $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx (0.155, 0.422, 0.422)$。
4. *加权和：* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2 + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$，以及 $\mathbf{o}_2 \approx (0.578, 0.845)$。

即便一个正交（orthogonal）的键也会得到非零的 softmax 权重（$0.107$），而在某个查询的有效坐标上打成平手的键（$\mathbf{q}_2$ 之下的 $\mathbf{k}_2$ 与 $\mathbf{k}_3$）会把剩余权重均分。若省去 $1/2$ 这个缩放因子，$\mathbf{q}_1$ 在 $\mathbf{k}_1$ 上的权重会从 $0.787$ 锐化到 $e^4/(e^4 + 2) \approx 0.96$。

### 得分方差与 $1/\sqrt{d}$ 因子（Score Variance and the $1/\sqrt{d}$ Factor）

当某一个得分大幅超过其余所有得分时，权重向量 $\boldsymbol{\alpha}$ 会趋近一个独热（one-hot）向量，softmax 随之*饱和*。$\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$ 的雅可比矩阵（Jacobian）

$$
\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha} \boldsymbol{\alpha}^\top,
$$
:eqlabel:`eq_softmax-jacobian`

会在 $\boldsymbol{\alpha}$ 变成独热时收敛到零矩阵（练习 :exref:`ex_attention-scoring-softmax-jacobian`）。在饱和的一行里，关于得分的反向传播（backpropagation）梯度消失，未被选中的键便很难在训练（training）过程中获得权重。

我们可以在随机的标准正态查询上测量这一效应（$2{,}048$ 个查询，每个查询对 $64$ 个随机键做注意力），维度取 $d \in \{4, \ldots, 512\}$，并比较未缩放的得分与按 $1/\sqrt{d}$ 缩放的得分。均匀分给 $64$ 个键的权重，其熵（entropy）为 $\log 64 \approx 4.16$ 奈特（nat），而独热分布的熵为 $0$。

```{.python .input #attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-1}
%%tab pytorch
def softmax_weights(d, scale, num_keys=64, num_queries=2048):
    """Log-weights of random queries over random keys, scores scaled."""
    q = torch.randn(num_queries, d)
    keys = torch.randn(num_queries, num_keys, d)
    scores = (keys @ q[..., None]).squeeze(-1) * scale
    return F.log_softmax(scores, dim=-1)

def entropy(log_alpha):
    return -(log_alpha.exp() * log_alpha).sum(-1).mean().item()

def largest_weight(log_alpha):
    return log_alpha.exp().max(-1).values.mean().item()

def jacobian_norm(log_alpha):
    """Mean Frobenius norm of the Jacobian diag(alpha) - alpha alpha^T."""
    alpha = log_alpha.exp()
    J = torch.diag_embed(alpha) - alpha[..., :, None] * alpha[..., None, :]
    return torch.linalg.matrix_norm(J).mean().item()
```

```{.python .input #attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-1}
%%tab jax
def softmax_weights(d, scale, num_keys=64, num_queries=2048):
    """Log-weights of random queries over random keys, scores scaled."""
    q = jax.random.normal(d2l.get_key(), (num_queries, d))
    keys = jax.random.normal(d2l.get_key(), (num_queries, num_keys, d))
    scores = (keys @ q[..., None]).squeeze(-1) * scale
    return jax.nn.log_softmax(scores, axis=-1)

def entropy(log_alpha):
    return float(-(jnp.exp(log_alpha) * log_alpha).sum(-1).mean())

def largest_weight(log_alpha):
    return float(jnp.exp(log_alpha).max(-1).mean())

def jacobian_norm(log_alpha):
    """Mean Frobenius norm of the Jacobian diag(alpha) - alpha alpha^T."""
    alpha = jnp.exp(log_alpha)
    J = (alpha[..., None] * jnp.eye(alpha.shape[-1])
         - alpha[..., :, None] * alpha[..., None, :])
    return float(jnp.linalg.norm(J, axis=(-2, -1)).mean())
```

在对数轴上把注意力头宽度 $d$ 从 $4$ 扫到 $512$，可以看到未缩放的点积注意力随着 $d$ 增大而迅速发生熵塌缩，而按 $1/\sqrt{d}$ 缩放则使注意力的熵在所有宽度上保持平坦：

```{.python .input #attention-scoring-score-variance-and-the-1-sqrt-d-factor-1}
%%tab pytorch, jax
ds = [2**k for k in range(2, 10)]
entropies = [[entropy(softmax_weights(d, 1.0)) for d in ds],
             [entropy(softmax_weights(d, 1 / math.sqrt(d))) for d in ds]]
d2l.plot(ds, entropies, 'width d', 'entropy (nats)',
         legend=['unscaled', 'scaled by 1/sqrt(d)'], xscale='log')
```

下表给出五个宽度上的熵、平均最大权重，以及 softmax 雅可比矩阵的平均弗罗贝尼乌斯范数（Frobenius norm）。

```{.python .input #attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-2}
%%tab pytorch, jax
print('      entropy (nats)    largest weight     Jacobian norm')
print('  d' + '   unscaled scaled' * 3)
for d in (4, 16, 64, 128, 512):
    stats = [(entropy(la), largest_weight(la), jacobian_norm(la))
             for la in (softmax_weights(d, 1.0),
                        softmax_weights(d, 1 / math.sqrt(d)))]
    print(f'{d:3d}' + ''.join(f'   {u:8.3f} {s:6.3f}'
                              for u, s in zip(*stats)))
```

在 $1/\sqrt{d}$ 缩放之下，熵在所有宽度上都停留在 $\log 64 - \tfrac{1}{2} \approx 3.66$ 奈特附近（练习 :exref:`ex_attention-scoring-entropy-of-random-scores`），最大权重 $\approx 0.11$，雅可比范数 $\approx 0.18$。若不缩放，得分的标准差按 $\sqrt{d}$ 增长：到 $d = 512$ 时，熵塌缩到 $\approx 0.2$ 奈特，在随机初始化下得分最高的键拿走超过 $90\%$ 的权重，雅可比范数则下降一半。除以 $1/\sqrt{d}$ 把初始时 softmax 的尖锐程度与注意力头宽度解耦，同时仍让学习得到的投影能够在训练中自由地把权重变尖锐（一旦查询与键对齐，点积就按 $O(d)$ 增长，这正是最大更新参数化（maximal update parametrization）里采用 $1/d$ 缩放的动机，见 :numref:`sec_scaling`）。近来许多模型根本不把温度（temperature）留给投影去决定：它们把查询和键归一化到单位长度，并把得分的尺度作为单独的参数（parameter）来学习，这种设计称为*查询–键归一化*（query–key normalization, QK-Norm），我们将在 :numref:`sec_transformer-block` 中遇到它。

这一缩放相对于宽度 $d$ 固定了尖锐程度，却没有相对于键的个数 $m$ 把它固定下来。单位方差的得分所对应的熵大约是 $\log m - \tfrac{1}{2}$，因此权重铺展在大约 $0.6\,m$ 个键上：无论上下文（context）有多长，都只占其中固定的一个比例。查找也会以同样的方式被稀释。若匹配上的那个键比其余每一个 $m - 1$ 键都高出得分差距 $g$，它得到的权重就是 $1/(1 + (m-1)e^{-g})$。差距 $g = 9$ 在 $1{,}000$ 个键里大约给出 $0.9$，在 $100{,}000$ 个键里则不到 $0.1$。要想保持尖锐，这个差距必须像 $\log m$ 那样增长。因此，在某一个上下文长度上训练出来的模型，换到更长的上下文时会注意得更弥散，这也是有些模型会随着上下文长度提高得分尺度的原因（:numref:`sec_attention-further-reading`）。

## 掩码（Masking）

有两种标准条件会把特定的查询–键对排除在注意力之外：

1. **填充：** 当不等长的序列用 `<blank>` 词元填充成一个小批量时，任何查询都不应当关注填充位置。
2. **因果性（causality）：** 在自回归语言建模中，位置 $t$ 上的查询只能关注位置 $j \le t$ 的键。

这两种约束都表示为一个布尔*掩码*张量：查询 $i$ 被允许关注键 $j$ 的地方取 `True`。

### 掩码 Softmax 运算（The Masked Softmax Operation）

为了保持稠密（dense）张量的形状，*掩码 softmax* 在调用 `softmax` 之前，把被排除的得分（`~mask`）替换成一个很大的负数。填充值的选择在各种浮点格式下都需要小心：

* 写死的常数，例如 $-10^6$，会在 float16 上溢出（overflow）（其最大有限值是 $65{,}504$）。
* 字面量 $-\infty$ 会在一整行查询都被掩掉时产生 `NaN`，因为数值稳定的 softmax 要减去该行的最大值 $-\infty$，从而得到 $-\infty - (-\infty) = \mathrm{NaN}$。
* 使用该张量数据类型中最负的*有限*值（`finfo(dtype).min`），可以让被排除项的指数在 float16、bfloat16 和 float32 中下溢（underflow）到精确的零，并且不产生 `NaN`。对所有键都被掩掉的任意查询行（`~mask.any(-1)`），`masked_softmax` 会把得到的权重显式置零。

```{.python .input #attention-scoring-the-masked-softmax-operation-1}
%%tab pytorch
def masked_softmax(X, mask=None):  #@save
    """Softmax over the last axis with zero weight where mask is False."""
    if mask is None:
        return F.softmax(X, dim=-1)
    # Most negative finite value: zero weight at any precision, no NaN
    X = X.masked_fill(~mask, torch.finfo(X.dtype).min)
    weights = F.softmax(X, dim=-1)
    # A query without any valid key gets zero weights, not a uniform row
    return torch.where(mask.any(-1, keepdim=True), weights, 0.0)
```

```{.python .input #attention-scoring-the-masked-softmax-operation-1}
%%tab jax
def masked_softmax(X, mask=None):  #@save
    """Softmax over the last axis with zero weight where mask is False."""
    if mask is None:
        return jax.nn.softmax(X, axis=-1)
    # Most negative finite value: zero weight at any precision, no NaN
    X = jnp.where(mask, X, jnp.finfo(X.dtype).min)
    weights = jax.nn.softmax(X, axis=-1)
    # A query without any valid key gets zero weights, not a uniform row
    return jnp.where(mask.any(-1, keepdims=True), weights, 0.0)
```

因为 `mask` 只需要能够对 `X` 做广播（broadcasting），一条序列中所有查询共用的填充掩码可以按形状 `(batch, 1, keys)` 存放。

```{.python .input #attention-scoring-the-masked-softmax-operation-4}
%%tab pytorch
def padding_mask(valid_lens, num_keys):  #@save
    """Boolean mask that is True for the first valid_lens keys."""
    # valid_lens of shape (batch,) gives (batch, 1, keys); per-query
    # lengths of shape (batch, queries) give (batch, queries, keys)
    if valid_lens.dim() == 1:
        valid_lens = valid_lens[:, None]
    keys = torch.arange(num_keys, device=valid_lens.device)
    return keys < valid_lens[..., None]
```

```{.python .input #attention-scoring-the-masked-softmax-operation-4}
%%tab jax
def padding_mask(valid_lens, num_keys):  #@save
    """Boolean mask that is True for the first valid_lens keys."""
    # valid_lens of shape (batch,) gives (batch, 1, keys); per-query
    # lengths of shape (batch, queries) give (batch, queries, keys)
    if valid_lens.ndim == 1:
        valid_lens = valid_lens[:, None]
    return jnp.arange(num_keys) < valid_lens[..., None]
```

在一个批量（batch）中有两条得分全为零、长度为 $4$ 的序列，有效长度分别为 $2$ 和 $3$，`masked_softmax` 把权重均匀分配到每一行的有效前缀上：

```{.python .input #attention-scoring-the-masked-softmax-operation-2}
%%tab pytorch
masked_softmax(torch.zeros(2, 2, 4), padding_mask(torch.tensor([2, 3]), 4))
```

```{.python .input #attention-scoring-the-masked-softmax-operation-2}
%%tab jax
masked_softmax(jnp.zeros((2, 2, 4)), padding_mask(jnp.array([2, 3]), 4))
```

### 因果掩码（Causal Masking）

因果掩码（causal mask）仅当 $j \le i$ 时允许查询 $i$ 关注键 $j$，从而形成一个下三角矩阵，排除掉 $n^2$ 对之中的 $n(n-1)/2$ 对（$n = 1{,}024$ 时为 $523{,}776$ 对）。当 `num_queries < num_keys` 时（例如在带缓存的生成过程中），`causal_mask` 把这些查询对齐到序列末尾的位置。

```{.python .input #attention-scoring-causal-masking}
%%tab pytorch
def causal_mask(num_queries, num_keys=None, device=None):  #@save
    """Boolean (queries, keys) mask, True where a query may see a key."""
    # Queries are the last positions, as when new tokens attend to a
    # cache: query i sees key j if j <= i + num_keys - num_queries
    num_keys = num_queries if num_keys is None else num_keys
    i = torch.arange(num_queries, device=device)[:, None]
    j = torch.arange(num_keys, device=device)[None, :]
    return j <= i + (num_keys - num_queries)
```

```{.python .input #attention-scoring-causal-masking}
%%tab jax
def causal_mask(num_queries, num_keys=None):  #@save
    """Boolean (queries, keys) mask, True where a query may see a key."""
    # Queries are the last positions, as when new tokens attend to a
    # cache: query i sees key j if j <= i + num_keys - num_queries
    num_keys = num_queries if num_keys is None else num_keys
    i = jnp.arange(num_queries)[:, None]
    j = jnp.arange(num_keys)[None, :]
    return j <= i + (num_keys - num_queries)
```

### 复合掩码（Composing Masks）
:label:`subsec_composing-masks`

当多个约束同时起作用时，一个查询–键对只有在每一个约束都允许时才有效，因此布尔掩码在广播之下通过逻辑与（`&`）来复合（:numref:`fig_mask-algebra`）。

![掩码通过逻辑与来复合。对于长度为 6、有效长度为 3 的序列，填充掩码只存放一行键，广播时为每个查询重复这一行（图中较淡）；因果掩码是一个下三角；二者做与之后，仅当双方都允许时才允许这一对。行是查询，列是键，填色的条目表示允许。](../img/mdl-attention-mask-algebra.svg)
:label:`fig_mask-algebra`

在彼此相等的得分上，把填充掩码（有效长度为 $6$ 和 $3$）与因果掩码合在一起，会为第一条序列给出完整的因果三角形，并把第二条序列的所有行都截断在键 $3$：

```{.python .input #attention-scoring-composing-masks}
%%tab pytorch
n = 6
padding = padding_mask(torch.tensor([6, 3]), n)  # (batch, 1, key)
causal = causal_mask(n)                          # (query, key)
mask = padding & causal                          # (batch, query, key)
weights = masked_softmax(torch.zeros(2, n, n), mask)  # Equal scores
d2l.show_heatmaps(weights[None], xlabel='keys', ylabel='queries',
                  titles=['valid length 6', 'valid length 3'],
                  figsize=(5, 2.5))
```

```{.python .input #attention-scoring-composing-masks}
%%tab jax
n = 6
padding = padding_mask(jnp.array([6, 3]), n)  # (batch, 1, key)
causal = causal_mask(n)                       # (query, key)
mask = padding & causal                       # (batch, query, key)
weights = masked_softmax(jnp.zeros((2, n, n)), mask)  # Equal scores
d2l.show_heatmaps(weights[None], xlabel='keys', ylabel='queries',
                  titles=['valid length 6', 'valid length 3'],
                  figsize=(5, 2.5))
```

在较短的那条序列里，查询 $4$ 到 $6$ 本身就是填充，但每一个仍然有有效的键，因为因果三角形总会回到键 $1$。这是形状的性质，而不是与运算的性质。假如把填充掩码与一个*滑动窗口*（sliding window）合在一起——滑动窗口让每个查询只能看到自己最近的少数几个键——那么窗口完全落在填充之内的查询就会一个有效键都不剩。单独看来无害的掩码合在一起却可能留下空行，而这正是 `masked_softmax` 要置零的情形。

同一套布尔代数也处理*打包序列*（packed sequences），也就是把多篇短文档拼成单独的一行，以避免填充带来的开销。把表示同一文档的指示 `doc[:, None] == doc[None, :]` 与 `causal_mask` 做逻辑与，就得到一个块对角的因果掩码：

```{.python .input #attention-scoring-composing-masks-1}
%%tab pytorch
doc = torch.tensor([0, 0, 0, 1, 1, 2])  # Document of each position
same_doc = doc[:, None] == doc[None, :]
packed = same_doc & causal_mask(6)
d2l.show_heatmaps(packed.float()[None, None], xlabel='keys',
                  ylabel='queries', cbar=False)
```

```{.python .input #attention-scoring-composing-masks-1}
%%tab jax
doc = jnp.array([0, 0, 0, 1, 1, 2])  # Document of each position
same_doc = doc[:, None] == doc[None, :]
packed = same_doc & causal_mask(6)
d2l.show_heatmaps(packed.astype(jnp.float32)[None, None], xlabel='keys',
                  ylabel='queries', cbar=False)
```

## 小批量上的注意力（Attention for a Minibatch）

把 $n$ 个查询排成 $\mathbf{Q} \in \mathbb{R}^{n \times d}$，把 $m$ 个键排成 $\mathbf{K} \in \mathbb{R}^{m \times d}$，把 $m$ 个值（value）排成 $\mathbf{V} \in \mathbb{R}^{m \times d_v}$，缩放点积注意力就可以写成两次矩阵乘法加上一次按行的 softmax（:numref:`fig_attention-shapes`）：

$$\mathrm{softmax}\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d}}\right) \mathbf{V} \in \mathbb{R}^{n \times d_v}.$$
:eqlabel:`eq_softmax_QK_V`

![缩放点积注意力中的形状。$\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ 存放全部 $n \times m$ 个查询–键对的得分；掩码与对每一行做的 softmax 把它们变成权重 $\mathbf{A}$（这里用了因果掩码，上三角留空）；乘以 $\mathbf{V}$ 之后，每个查询得到各值的一个加权和。](../img/mdl-attention-shapes.svg)
:label:`fig_attention-shapes`

对于带有前导批量轴（以及注意力头轴）的成批输入，成批矩阵乘积 `@` 作用在最后两个维度上，并自动广播前导轴。对 GPT-2 small 的一个注意力头（$n = m = 1{,}024$，$d = d_v = 64$），得分矩阵含有 $1{,}048{,}576$ 个浮点数（fp32 下为 4 MiB），两次乘积需要 $4n^2 d \approx 0.27$ 十亿次浮点运算（GFLOPs）——二者关于 $n$ 都是二次的。

### DotProductAttention 类（The DotProductAttention Class）
:label:`subsec_dot-product-attention-class`

`DotProductAttention` 实现 :eqref:`eq_softmax_QK_V`，可以选用掩码，也可以对注意力权重使用暂退法（dropout）（默认 $0.0$），并把最近一次的注意力权重存在 `attention_weights` 里供查看。

```{.python .input #attention-scoring-the-dotproductattention-class-1}
%%tab pytorch
class DotProductAttention(nn.Module):  #@save
    """Scaled dot-product attention over the last two axes."""
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None

    # Leading axes (batch, and heads if present) are carried along.
    # Shape of queries: (..., no. of queries, d)
    # Shape of keys: (..., no. of key-value pairs, d)
    # Shape of values: (..., no. of key-value pairs, value dimension)
    # mask: boolean, broadcastable to (..., no. of queries, no. of keys),
    # True where a query may attend to a key
    def forward(self, queries, keys, values, mask=None):
        d = queries.shape[-1]
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(d)
        self.attention_weights = masked_softmax(scores, mask)
        return self.dropout(self.attention_weights) @ values
```

```{.python .input #attention-scoring-the-dotproductattention-class-1}
%%tab jax
class DotProductAttention(nnx.Module):  #@save
    """Scaled dot-product attention over the last two axes."""
    def __init__(self, dropout=0.0, *, rngs=None):
        # rngs is needed only to draw dropout masks (dropout > 0)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        # A Variable, so that views of the module (nnx.view) share it
        self.last_weights = nnx.Intermediate(None)

    # Leading axes (batch, and heads if present) are carried along.
    # Shape of queries: (..., no. of queries, d)
    # Shape of keys: (..., no. of key-value pairs, d)
    # Shape of values: (..., no. of key-value pairs, value dimension)
    # mask: boolean, broadcastable to (..., no. of queries, no. of keys),
    # True where a query may attend to a key
    def __call__(self, queries, keys, values, mask=None):
        d = queries.shape[-1]
        scores = queries @ keys.swapaxes(-2, -1) / math.sqrt(d)
        weights = masked_softmax(scores, mask)
        if not isinstance(weights, jax.core.Tracer):
            # Record the weights of eager calls for inspection; inside
            # jit-compiled code skip it, so the module state keeps a
            # fixed structure and the compiled step is reused
            self.last_weights.set_value(weights)
        return self.dropout(weights) @ values

    @property
    def attention_weights(self):
        """Weights of the last eager call: (..., queries, keys)."""
        return self.last_weights.get_value()
```

在 :numref:`subsec_attention-worked-example` 的向量上计算 `DotProductAttention`，会复现我们的手算：

```{.python .input #attention-scoring-the-dotproductattention-class-2}
%%tab pytorch, jax
queries = d2l.tensor([[[2.0, 2, 0, 0], [0, 0, 2, 0]]])           # (1, 2, 4)
keys = d2l.tensor([[[1.0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]]])  # (1, 3, 4)
values = d2l.tensor([[[1.0, 0], [0, 1], [1, 1]]])                   # (1, 3, 2)
attention = DotProductAttention()
output = attention(queries, keys, values)
print('weights:', np.asarray(attention.attention_weights[0]).round(3))
print('output: ', np.asarray(output[0]).round(3))
```

### 匹配两个单词的字母（Matching the Letters of Two Words）
:label:`subsec_cross-attention-alignment`

为了看清未经投影的内容匹配能够区分什么、不能区分什么，给 `"attention"` 和 `"translation"` 里每一个不同的字母一个随机的标准正态嵌入 $\mathbf{e} \in \mathbb{R}^{32}$，并让 `"attention"` 的字母去查询 `"translation"` 的字母。相同字母的期望缩放得分为 $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32} \approx 5.7$，而不同字母的期望得分为 $0$，且具有单位方差。

```{.python .input #multihead-attention-an-alignment-you-can-read}
%%tab pytorch
words = 'attention', 'translation'
letters = sorted(set(''.join(words)))
emb = torch.randn(len(letters), 32)
queries, keys = (emb[[letters.index(c) for c in w]][None] for w in words)
attention = DotProductAttention()
attention(queries, keys, keys)
d2l.show_heatmaps(attention.attention_weights[None], xlabel='keys',
                  ylabel='queries', figsize=(4, 3.5), cmap='Blues',
                  xticklabels=words[1], yticklabels=words[0])
```

```{.python .input #multihead-attention-an-alignment-you-can-read}
%%tab jax
words = 'attention', 'translation'
letters = sorted(set(''.join(words)))
emb = jax.random.normal(d2l.get_key(), (len(letters), 32))
queries, keys = (emb[jnp.array([letters.index(c) for c in w])][None]
                 for w in words)
attention = DotProductAttention()
attention(queries, keys, keys)
d2l.show_heatmaps(attention.attention_weights[None], xlabel='keys',
                  ylabel='queries', figsize=(4, 3.5), cmap='Blues',
                  xticklabels=words[1], yticklabels=words[0])
```

有三种行为很突出：

1. 唯一的匹配（`i`、`o`）把几乎全部权重集中到它们的配对字母上。
2. 重复的匹配（`a`、`t`、`n`）把权重均分到 `"translation"` 里该字母的每一次出现上，因为只含内容的键并不携带位置身份。
3. 没有匹配上的查询（`e`）把概率质量铺到随机的键上，因为即便不存在相关的键，softmax 权重也必须求和为 1（在训练好的语言模型里，起始词元常常作为*注意力下沉*（attention sink）吸收这些用不上的质量，:cite:`Xiao.Tian.Chen.ea.2024`）。

## 作为学习对齐的注意力（Attention as Learned Alignment）
:label:`subsec_learned-alignment`

学习得到的注意力起源于神经机器翻译 :cite:`Bahdanau.Cho.Bengio.2014`，用来缓解序列到序列（sequence-to-sequence）循环神经网络（recurrent neural network, RNN）的固定向量瓶颈（:numref:`sec_seq2seq`）。在每一个解码步，解码器（decoder）都去查询全部编码器（encoder）状态，学到的注意力权重会自发地恢复源语言与目标语言之间的词对齐——一条单调的对角线，并在词序不同的地方出现对角线之外的交叉（例如英语 *"black cat"* 相对于法语 *"chat noir"*）。

我们可以在一个极小的模型 `ToyAligner` 里观察对齐是如何出现的。源序列由 $8$ 个词元组成，抽自大小为 $16$ 的词表（vocabulary），目标序列则施加一个固定置换（permutation）$\pi$，用来交换位置 $3$ 和 $4$。每个输出位置 $j$ 有一个学习得到的查询向量；每个源键是把独热词元与独热的源位置拼接起来之后再做的线性投影；值就是独热的源词元。

```{.python .input #attention-scoring-attention-as-learned-alignment-1}
%%tab pytorch
class ToyAligner(nn.Module):
    """One learned query per output position; keys from token and position."""
    def __init__(self, seq_len=8, vocab_size=16, d=16):
        super().__init__()
        self.vocab_size, n_in = vocab_size, vocab_size + seq_len
        self.queries = nn.Parameter(torch.randn(seq_len, d))
        self.W_k = nn.Parameter(torch.randn(n_in, d) / math.sqrt(n_in))
        self.attention = DotProductAttention()

    def forward(self, X):
        # X: (batch, seq_len) token ids; the values are their one-hot vectors
        tokens = F.one_hot(X, self.vocab_size).float()
        eye = torch.eye(X.shape[1], device=X.device)
        positions = eye.expand(len(X), -1, -1)
        keys = torch.cat((tokens, positions), -1) @ self.W_k
        # The queries broadcast over the batch: (batch, seq_len, vocab_size)
        return self.attention(self.queries, keys, tokens)
```

```{.python .input #attention-scoring-attention-as-learned-alignment-1}
%%tab jax
class ToyAligner(nnx.Module):
    """One learned query per output position; keys from token and position."""
    def __init__(self, seq_len=8, vocab_size=16, d=16, *, rngs):
        self.vocab_size, n_in = vocab_size, vocab_size + seq_len
        self.queries = nnx.Param(
            jax.random.normal(rngs.params(), (seq_len, d)))
        self.W_k = nnx.Param(jax.random.normal(rngs.params(), (n_in, d))
                             / math.sqrt(n_in))
        self.attention = DotProductAttention()

    def __call__(self, X):
        # X: (batch, seq_len) token ids; the values are their one-hot vectors
        tokens = jax.nn.one_hot(X, self.vocab_size)
        n = X.shape[1]
        positions = jnp.broadcast_to(jnp.eye(n), (len(X), n, n))
        keys = jnp.concatenate((tokens, positions), -1) @ self.W_k
        # The queries broadcast over the batch: (batch, seq_len, vocab_size)
        return self.attention(self.queries, keys, tokens)
```

我们用 Adam 把 `ToyAligner` 训练 100 步，最小化经过置换的目标词元的负对数似然（negative log-likelihood）。

```{.python .input #attention-scoring-attention-as-learned-alignment-2}
%%tab pytorch
perm = torch.tensor([0, 1, 2, 4, 3, 5, 6, 7])  # Output j copies source perm[j]

def align_data(n, seq_len=8, vocab_size=16):
    X = torch.randint(0, vocab_size, (n, seq_len))
    return X, X[:, perm]

def train_aligner(num_steps=100):
    model = ToyAligner()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(num_steps):
        X, Y = align_data(128)
        loss = -model(X).gather(-1, Y[..., None]).log().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model
```

```{.python .input #attention-scoring-attention-as-learned-alignment-2}
%%tab jax
perm = jnp.array([0, 1, 2, 4, 3, 5, 6, 7])  # Output j copies source perm[j]

def align_data(key, n, seq_len=8, vocab_size=16):
    X = jax.random.randint(key, (n, seq_len), 0, vocab_size)
    return X, X[:, perm]

@nnx.jit
def align_step(model, optimizer, key):
    X, Y = align_data(key, 128)
    loss = lambda model: -jnp.log(
        jnp.take_along_axis(model(X), Y[..., None], -1)).mean()
    optimizer.update(model, nnx.grad(loss)(model))

def train_aligner(num_steps=100):
    model = ToyAligner(rngs=nnx.Rngs(d2l.get_key()))
    optimizer = nnx.Optimizer(model, optax.adam(0.05), wrt=nnx.Param)
    for key in jax.random.split(d2l.get_key(), num_steps):
        align_step(model, optimizer, key)
    return model
```

在 $1{,}000$ 条测试序列上，把未训练的模型与三次独立的训练运行相比较，可以看到梯度下降（gradient descent）可靠地收敛到 $100\%$ 的准确率（accuracy），并且对各个输出位置取平均后，有超过 $99\%$ 的权重落在 $\pi(j)$ 上：

```{.python .input #attention-scoring-attention-as-learned-alignment-3}
%%tab pytorch
X, Y = align_data(1000)

def evaluate_aligner(model, X, Y, name):
    with torch.inference_mode():
        accuracy = (model(X).argmax(-1) == Y).float().mean()
    weights = model.attention.attention_weights  # (1000, 8, 8)
    largest = (weights.argmax(-1) == perm).float().mean()
    on_perm = weights[:, torch.arange(8), perm].mean()
    print(f'{name:>9}: accuracy {accuracy:.3f}, largest weight on pi(j) '
          f'{largest:.3f}, mean weight on pi(j) {on_perm:.3f}')

untrained = ToyAligner()
evaluate_aligner(untrained, X, Y, 'untrained')
for run in range(1, 4):
    model = train_aligner()
    evaluate_aligner(model, X, Y, f'run {run}')
```

```{.python .input #attention-scoring-attention-as-learned-alignment-3}
%%tab jax
X, Y = align_data(d2l.get_key(), 1000)

def evaluate_aligner(model, X, Y, name):
    accuracy = (model(X).argmax(-1) == Y).mean()
    weights = model.attention.attention_weights  # (1000, 8, 8)
    largest = (weights.argmax(-1) == perm).mean()
    on_perm = weights[:, jnp.arange(8), perm].mean()
    print(f'{name:>9}: accuracy {accuracy:.3f}, largest weight on pi(j) '
          f'{largest:.3f}, mean weight on pi(j) {on_perm:.3f}')

untrained = ToyAligner(rngs=nnx.Rngs(d2l.get_key()))
evaluate_aligner(untrained, X, Y, 'untrained')
for run in range(1, 4):
    model = train_aligner()
    evaluate_aligner(model, X, Y, f'run {run}')
```

把第一条测试序列在训练之前和之后的注意力权重矩阵可视化，可以确认 `ToyAligner` 把没有结构的初始分布变成了 $\pi$ 的精确置换矩阵（位置 $3$ 和 $4$ 处有对角线之外的交换）：

```{.python .input #attention-scoring-attention-as-learned-alignment-4}
%%tab pytorch, jax
letters = 'abcdefghijklmnop'  # One letter per token id
maps = d2l.stack([untrained.attention.attention_weights[0],
                  model.attention.attention_weights[0]])
d2l.show_heatmaps(maps[None], xlabel='source', ylabel='target',
                  titles=['untrained', 'trained'], figsize=(5.5, 3),
                  cmap='Blues', xticklabels=[letters[int(i)] for i in X[0]],
                  yticklabels=[letters[int(i)] for i in Y[0]])
```

训练得到的注意力热图（heatmap）恢复出 $\pi$ 的精确置换矩阵，即便源序列里的词元有重复也是如此，因为键在词元身份之外还编码了位置。然而在一般的序列建模中，查询必须从序列本身导出，单个位置可能需要同时取出多个不同的值（:numref:`sec_multihead-attention`），而且位置编码（positional encoding）必须能够跨序列长度泛化（generalization）（:numref:`sec_positional-information`）。

## 小结

缩放点积得分 $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ 丢掉了高斯核的二次范数惩罚，并在一次矩阵乘法 $\mathbf{Q}\mathbf{K}^\top$ 中算出全部成对得分。除以 $\sqrt{d}$ 使单位方差的输入保持单位得分方差，从而在注意力头宽度 $d$ 增长时防止 softmax 饱和以及得分梯度的消失。序列填充和因果解码这类结构约束，通过在逻辑与之下复合的布尔掩码来实施，并配合 `finfo(dtype).min` 与对空行的显式置零，以避免 `float16` 溢出和 `NaN` 传播。最后，只含内容的键会把注意力在重复词元上均分，而带有位置信息的键则让序列对齐可以端到端（end-to-end）地学习。

## 练习

1. **得分的不变性（invariance）。** 高斯得分 :eqref:`eq_gaussian-expansion` 与缩放点积 :eqref:`eq_dot_product_attention` 都通过 softmax :eqref:`eq_attn-scoring-alpha` 定义注意力权重。
    1. 对这两种得分，分别判断下列变换中哪些不改变权重：给每一个键加上同一个向量 $\mathbf{c}$；给查询以及每一个键都加上 $\mathbf{c}$；把查询和每一个键同乘一个正交矩阵。
    1. 查询和键通常由输入经仿射（affine）映射得到，$\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$，以及 $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$。把 $\mathbf{q}^\top \mathbf{k}_i$ 展开成四项，并证明权重不依赖于 $\mathbf{b}_k$。损失（loss）关于 $\mathbf{b}_k$ 的梯度是什么？
    1. $\mathbf{b}_q$ 通过这四项中的哪一项影响权重？它又能对键表达出哪种无偏置（bias）得分所不能表达的偏好？

1. [code] **Softmax 的雅可比矩阵。** `jacobian_norm` 度量雅可比矩阵 :eqref:`eq_softmax-jacobian` 的弗罗贝尼乌斯范数。
    1. 由 :eqref:`eq_attn-scoring-alpha` 推导 :eqref:`eq_softmax-jacobian`，证明对有限的得分而言，其零空间（null space）由全 1 向量张成，并在一个随机得分向量上用自动微分核对这个公式。
    1. 对均匀摊在 $m$ 个键中 $k$ 个键上的权重计算该范数，找出使它最大的 $k$，并通过对随机权重向量抽样来确认没有任何一个超过这一最大值。用这个结果解释，为什么表中未缩放的范数从 $d = 4$ 升到 $d = 16$ 之后又下降。
   :exlabel:`ex_attention-scoring-softmax-jacobian`

1. **整行都被掩掉。** `masked_softmax` 用该数据类型最负的有限值覆盖被排除的得分，再把没有任何有效键的查询行置零。
    1. 构造一行四个得分，其中每一个键都被排除。分别用 float16 中的 $-10^6$、float32 中的 $-\infty$，以及 float32 中的 `finfo(dtype).min` 来填充，并对每一种施加框架的 softmax，且不要做 `masked_softmax` 最后的置零。报告你得到的结果，并顺着减去行最大值的过程把每一个结果追溯一遍。
    1. 在自注意力（self-attention）层中，查询、键和值都来自同一条序列。让填充位置上的一个查询没有任何有效键，正如 :numref:`subsec_composing-masks` 的复合掩码所能安排的那样，并让被排除的得分被改写成 $-\infty$，从而使该位置的输出为 NaN。这个输出会被丢掉，而且在下一层注意力中，每一个有效查询都会把该填充位置排除在键之外。解释为什么这个 NaN 仍然会在下一层污染该序列所有有效位置的输出。

1. **复合掩码。** :numref:`subsec_composing-masks` 用逻辑与组合掩码，并警告单独无害的掩码可能让某个查询没有任何有效键。宽度为 $w$ 的因果滑动窗口允许位置 $t$ 的查询关注位置 $t - w + 1, \ldots, t$ 上的键。
    1. 对长度为 $6$、有效长度为 $3$ 的序列，把填充掩码和宽度为 $2$ 的因果滑动窗口写成 $6 \times 6$ 的布尔矩阵。验证每一个都给每个查询留下至少一个键，并找出做与之后那一行为空的查询。
    1. 证明：若每一个掩码都允许各查询关注自己的位置，则这些掩码的与没有空行。填充、因果、滑动窗口和打包序列这几种掩码中，哪些满足这个条件？这个答案对你找到的空行说明了什么？
    1. 有些实现加上一个偏置矩阵，允许的对记 $0$，排除的对记 $c < 0$，并通过把偏置相加来复合掩码。把 $c$ 取为最负的有限单精度（single precision）值，大约 $-3.4 \times 10^{38}$。在单精度下计算两个这样的偏置之和，并确定 softmax 对下面两种行分别返回什么：每一个键都被两个掩码同时排除的行，以及每一个键都被排除、但有些键只被其中一个掩码排除的行。
   :exlabel:`ex_attention-scoring-composite-masks`

1. **随机得分的熵。** ● 上面那条经过缩放的熵曲线停留在 $3.7$ 奈特附近，低于均匀值 $\log 64 \approx 4.16$。固定一个查询 $\mathbf{q} \in \mathbb{R}^d$，并像 `softmax_weights` 那样抽取 $m$ 个坐标相互独立、服从标准正态的键。
    1. 证明缩放得分 $a_i = \mathbf{q}^\top \mathbf{k}_i / \sqrt{d}$ 是相互独立的正态变量，均值为 $0$、方差为 $s^2 = \|\mathbf{q}\|^2 / d$，并在 $\mathbf{q}$ 按 `softmax_weights` 的方式抽取时计算 $s^2$ 的期望。
    1. 权重的熵为 $H = \log Z - \sum_i \alpha_i a_i$，其中 $Z = \sum_j \exp(a_j)$。当 $m$ 较大时，把 $Z/m$ 与 $\sum_i \exp(a_i)\, a_i / m$ 换成它们的期望值，并推导
       $$H \approx \log m - \frac{s^2}{2}.$$
       对 $m = 64$ 和 $s = 1$ 计算该近似。
    1. 这一近似需要 $Z$ 集中在其均值附近。把 $Z$ 的相对标准差写成 $s$ 与 $m$ 的函数，并由此导出近似成立时 $s^2$ 应满足的条件。未缩放得分满足 $s^2 = \|\mathbf{q}\|^2$，其期望为 $d$。对 $m = 64$，在 $s^2 = 4$ 和 $s^2 = 8$ 处计算相对标准差，并把该近似与上面所绘 $d = 4$ 和 $d = 8$ 的未缩放熵作比较。
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

1. [code] **零点附近的加性得分。** ● 加性得分 :eqref:`eq_additive-attn` 在 $\tanh$ 内部把投影后的查询与投影后的键相加。
    1. 把 $\tanh$ 换成恒等映射，并证明此时注意力权重不依赖于查询。
    1. 把 $\tanh$ 在零点附近展开到三阶，指出权重赖以依赖于查询的最低阶项，并说明当 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 同时乘以一个小因子 $\epsilon$ 时，这一依赖如何缩放。
    1. 对 $\mathbb{R}^8$ 中带有标准正态条目的 $3$ 个查询和 $6$ 个键实现加性得分，隐藏宽度取 $r = 16$；抽取 $\mathbf{W}_q$、$\mathbf{W}_k$ 和 $\mathbf{w}_v$ 时，使用标准正态条目并除以它们输入宽度的平方根。把 $\mathbf{W}_q$ 和 $\mathbf{W}_k$ 乘以 $\epsilon \in \{1, 0.3, 0.1, 0.03\}$，测量三个查询的权重行之间的最大差异，对许多次抽取取平均，并核对你推导出的缩放。在这些尺度中，哪些使权重明显依赖于查询？
   :exlabel:`ex_attention-scoring-additive-near-zero`

1. [code] **对齐的变体。** ● :numref:`subsec_learned-alignment` 中的 `ToyAligner` 靠每个输出位置一个学习得到的查询，以及携带词元和位置的键，来学习置换 $\pi$。
    1. 从键中去掉独热位置，使它们只依赖于词元。在训练之前预测：输出位置 $j$ 是否仍能把权重放在 $\pi(j)$ 上，以及模型大致能达到怎样的准确率；然后训练并比较。把结果与 :numref:`subsec_cross-attention-alignment` 中的字母联系起来。
    1. 把得分替换为加性规则 :eqref:`eq_additive-attn`，并比较每个模型达到 $99\%$ 准确率所需的步数。在训练之前，借助练习 :exref:`ex_attention-scoring-additive-near-zero` 预测：当投影初始化得很小时，加性模型会如何起步，并检验这一预测。
    1. 给查询和键以宽度 $d \in \{16, 256, 1024\}$，采用标准正态初始化，并在有因子 $1/\sqrt{d}$ 与没有该因子的两种情况下训练。把训练曲线与初始化时权重的熵联系起来。
    1. 证明 `ToyAligner` 学不会一种依赖于词元的重排，例如仅当两个相邻词元中的前一个属于词表的某个指定子集时才交换它们。（提示：它的得分是所有位置共享的一个词元项，再加上一个位置项；比较这两个相邻位置的得分。）说明查询或者键必须依赖于什么。

[讨论](https://d2l.discourse.group/t/36769)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.2]{.kicker}

注意力得分函数、缩放点积与掩码<br>**点积得分对比加性得分 · 1/√d 方差缩放 · softmax 雅可比矩阵 · 布尔掩码代数 · 学习得到的对齐**
:::
:::

::: {.slide title="可训练注意力层的两项要求"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 快速、可学习的得分（$n^2$ 对）：** 单个注意力头在读取 $n = 1{,}024$ 个词元时，每一层要评估 $1{,}024^2 = 1{,}048{,}576$ 个查询–键对；得分规则 $a(\mathbf{q}, \mathbf{k})$ 必须直接映射到稠密的 GPU 矩阵乘法硬件上。
- **2. 排除无效的对（掩码）：** 经过填充的小批量含有 `<blank>` 词元，因果语言模型必须挡住 $n(n-1)/2 = 523{,}776$ 个未来的对，使位置 $t$ 不能窥见 $> t$ 的词元。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-two-reqs
:::
:::
:::

::: {.slide title="从高斯距离到点积得分"}
[推导得分]{.kicker}

::: {.cols .vc}
::: {.col}
- **高斯距离的展开：**
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$
- **查询的范数被消掉：** 因为 $-\frac{1}{2}\|\mathbf{q}\|^2$ 对所有键 $i$ 都是常数，softmax 的平移不变性会把它消掉。
- **键的长度作为一种先验：** 丢掉 $-\frac{1}{2}\|\mathbf{k}_i\|^2$ 就得到 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$，从而让 $\|\mathbf{k}_i\|$ 充当乘性的显著性先验。
:::

::: {.col .fig}
@fig:ch10-attn-score-gaussian-to-dot
:::
:::
:::

::: {.slide title="加性（MLP）得分与点积得分"}
[硬件效率]{.kicker}

::: {.cols .vc}
::: {.col}
- **加性注意力（Bahdanau 等人，2014）：** $a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$ 会物化一个三维的 $(n, m, r)$ 中间激活张量。
- **小权重的隐患：** 在 $0$ 附近，$\tanh(u) \approx u$ 是线性的，因此查询项 $\mathbf{W}_q\mathbf{q}$ 会在 softmax 里跨键抵消。
- **缩放点积（$\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$）：** 在一次 Tensor Core 通用矩阵乘（GEMM）中算出全部 $n \times m$ 个得分，并在所有尺度上把 $\mathbf{q}$ 与 $\mathbf{k}$ 双线性地耦合起来。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-additive-vs-dot
:::
:::
:::

::: {.slide title="未缩放的点积为何随 √d 增长"}
[方差标定]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差的线性增长：** 对于相互独立、方差为 1 的坐标 $q_j, k_j$：
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$
- **散布越来越大：** 未缩放点积的标准差为 $\sqrt{d}$（$d = 64$ 时为 $8$；$d = 512$ 时为 $22.6$），把 softmax 推进饱和。
- **自动温度（$1/\sqrt{d}$）：** 除以 $\sqrt{d}$ 使所有注意力头宽度 $d$ 上的得分方差都恢复为单位方差。
:::

::: {.col .fig}
@fig:ch10-attn-score-variance-scaling
:::
:::
:::

::: {.slide title="手算示例：逐步算出缩放点积"}
[逐步推演]{.kicker}

::: {.cols .vc}
::: {.col}
- **设定（$d = 4$，缩放 $1/\sqrt{4} = 1/2$）：** 查询 $\mathbf{q}_1 = (2,2,0,0)$、$\mathbf{q}_2 = (0,0,2,0)$ 关注键 $\mathbf{k}_1 = (1,1,0,0)$、$\mathbf{k}_2 = (0,0,1,1)$、$\mathbf{k}_3 = (0,0,1,-1)$。
- **正交的键仍然得到权重：** 键 $\mathbf{k}_2, \mathbf{k}_3$ 与 $\mathbf{q}_1$ 的点积为 $0$，但 $e^0 = 1$ 仍给每个键 $10.7\%$ 的权重。
- **缩放的作用：** 省去 $1/2$ 这个缩放因子，会把 $\mathbf{q}_1$ 在 $\mathbf{k}_1$ 上的权重从 $0.787$ 锐化到 $0.965$。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-worked-trace
:::
:::
:::

::: {.slide title="Softmax 饱和与 Softmax 雅可比矩阵"}
[梯度动态]{.kicker}

::: {.cols .vc}
::: {.col}
- **对称的 Softmax 雅可比矩阵：**
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$
- **在独热的角点处消失：** 当 $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$ 时，每一个对角元 $\alpha_i(1 - \alpha_i) \to 0$，非对角元 $-\alpha_i \alpha_j \to 0$。
- **对训练的后果：** 在饱和的一行里，经反向传播得到的得分梯度 $\partial \mathcal{L} / \partial \mathbf{a}$ 消失，未被选中的键就此冻住。
:::

::: {.col .fig}
@fig:ch10-attn-score-jacobian-saturation
:::
:::
:::

::: {.slide title="测量各注意力头宽度上的熵塌缩"}
[实验验证]{.kicker}

::: {.cols .vc}
::: {.col}
- **实验设定：** $2{,}048$ 个标准正态查询对 $m = 64$ 个标准正态键做注意力，宽度取 $d \in \{4, \ldots, 512\}$。
- **缩放后保持不变：** 有 $1/\sqrt{d}$ 时，权重的熵在所有宽度上都保持平坦，接近 $\log 64 - \frac{1}{2} \approx 3.66$ 奈特（有效池规模为 $\approx 39$ 个键）。
- **不缩放时的塌缩：** 没有 $1/\sqrt{d}$ 时，熵到 $d = 512$ 会跌到 $\approx 0.2$ 奈特，在任何一次梯度更新之前就已经接近独热。
:::

::: {.col .fig}
@!attention-scoring-score-variance-and-the-1-sqrt-d-factor-1
:::
:::
:::

::: {.slide title="最大权重与雅可比范数随维度 d 的变化"}
[定量诊断]{.kicker}

比较平均最大权重 $\max_i \alpha_i$ 与平均弗罗贝尼乌斯范数 $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$，可以确认 $1/\sqrt{d}$ 如何稳住梯度：

@!attention-scoring-softmax-saturation-and-the-1-sqrt-d-factor-2

::: {.d2l-note}
未缩放的雅可比范数为什么会从 $d = 4$（$\approx 0.26$）升到 $d = 16$（$\approx 0.29$）之后才下降？$\|\mathbf{J}\|_F$ 在权重被 $k = 2$ 个相互竞争的键均分时达到最大（$\|\mathbf{J}\|_F = 1/2$），而这会在权重从均匀（$m = 64$）走向独热（$k = 1$）的过渡中短暂出现。
:::
:::

::: {.slide title="序列模型为何需要布尔注意力掩码"}
[注意力掩码]{.kicker}

稠密的 GPU 矩阵乘法会一次算出全部 $n \times m$ 个查询–键对，因此结构约束要在 softmax 归一化之前，把被禁止的对掩掉：

::: {.cols}
::: {.col}
- **1. 填充掩码（变长的批量）：** 当长度为 $2, 3, 4$ 的序列用 `<blank>` 词元填充、以便共享一个 `(batch, 4)` 张量时，任何查询都不应当去读一个 `<blank>` 键。
- 广播形状 `(batch, 1, keys)` 把同一段有效键的前缀用到一条序列里的每一个查询上。
:::

::: {.col}
- **2. 因果掩码（自回归解码）：** 当根据位置 $\le t$ 来预测词元 $t + 1$ 时，查询 $i$ 只有在 $j \le i$ 时才能关注键 $j$。
- 形状为 `(queries, keys)` 的下三角布尔矩阵排除全部 $n(n-1)/2$ 个位于上三角的未来对。
:::
:::
:::

::: {.slide title="陷阱：为掩码 Softmax 选择填充值"}
[浮点隐患]{.kicker}

::: {.cols .vc}
::: {.col}
- **写死的 `-1e6`：** 会在 `float16` 上溢出（其最大有限值是 $65{,}504$）。
- **字面量 `-inf`：** 在任意被完全掩掉的行（`all False`）上，该行的最大值是 $-\infty$，于是减去最大值得到 $-\infty - (-\infty) = \mathrm{NaN}$，并感染下一层 GEMM 中的每一个词元。
- **`finfo(dtype).min` 再加置零：** 在 `float16`、`bfloat16` 和 `float32` 中把被排除项的指数下溢到 `0.0`，同时 `where(mask.any(-1))` 把空行干净地置零。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-mask-fill-hazards
:::
:::
:::

::: {.slide title="实现安全的掩码 Softmax 与填充掩码"}
[实现]{.kicker}

`masked_softmax` 用 `finfo(X.dtype).min` 填充被排除的条目，并把没有任何有效键的查询行显式置零：

@attention-scoring-the-masked-softmax-operation-1

@attention-scoring-the-masked-softmax-operation-2
:::

::: {.slide title="用布尔代数复合掩码（逻辑与）"}
[掩码复合]{.kicker}

::: {.cols .vc}
::: {.col}
- **合取规则：** 当多个约束同时起作用时，查询 $i$ 可以关注键 $j$，当且仅当*每一个*约束都允许 $(i, j)$：
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$
- **广播下的交集：** 一个 `(batch, 1, n)` 的填充掩码与一个 `(n, n)` 的因果掩码在 `&` 下干净地广播成 `(batch, n, n)`。
:::

::: {.col .fig}
![填充掩码与因果掩码在广播下通过逻辑与复合。](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="可视化填充与因果复合而成的掩码"}
[掩码热图]{.kicker}

::: {.cols .vc}
::: {.col}
- **填充 `&` 因果：** 在均匀的零得分上，第 $i$ 行对 $\min(i+1, \ell_{\textrm{valid}})$ 个键取平均，并把第二条序列截断在键 $3$。
:::

::: {.col .fig}
@!attention-scoring-composing-masks
:::
:::
:::

::: {.slide title="可视化打包文档的掩码"}
[掩码热图]{.kicker}

::: {.cols .vc}
::: {.col}
- **文档打包：** 把短文档 `doc = [0,0,0, 1,1, 2]` 拼成一行，并计算 `(doc[:, None] == doc[None, :]) & causal_mask(6)`，就得到块对角的因果掩码，跨文档的泄漏为零。
:::

::: {.col .fig}
@!attention-scoring-composing-masks-1
:::
:::
:::

::: {.slide title="成批注意力是两次矩阵乘法"}
[矩阵形式]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $n$ 个查询排成 $\mathbf{Q} \in \mathbb{R}^{n \times d}$，把 $m$ 个键排成 $\mathbf{K} \in \mathbb{R}^{m \times d}$，把 $m$ 个值排成 $\mathbf{V} \in \mathbb{R}^{m \times d_v}$，用两次 GEMM 完成全部 $n$ 次查找：
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$
- **GPT-2 Small 的一个注意力头（$n=m=1{,}024, d=d_v=64$）：** 得分矩阵含有 $1{,}024^2 = 1{,}048{,}576$ 个浮点数（`float32` 下为 $4\text{ MiB}$）；两次乘积的代价是 $4n^2 d \approx 0.27\text{ GFLOPs}$。
:::

::: {.col .fig}
![成批缩放点积注意力中的张量形状。](../img/mdl-attention-shapes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="DotProductAttention 模块"}
[模块实现]{.kicker}

作用在最后两轴上，`DotProductAttention` 会把任何前导的批量轴和注意力头轴一并带上：

@attention-scoring-the-dotproductattention-class-1
:::

::: {.slide title="在代码里核对手算"}
[健全性检查]{.kicker}

把我们手算示例中的两个 $4\text{D}$ 查询和三个 $4\text{D}$ 键送进 `DotProductAttention`，会复现我们精确手算得到的权重和输出：

@attention-scoring-the-dotproductattention-class-2

::: {.d2l-note}
在按大规模进行训练之前，始终先用已知闭式 softmax 输出的小输入，核对手写的注意力模块和掩码模块。
:::
:::

::: {.slide title="只按内容匹配能做什么、不能做什么"}
[只按内容查找]{.kicker}

::: {.cols .vc}
::: {.col}
- 给 `"attention"` 和 `"translation"` 里每一个不同的字母一个随机嵌入 $\mathbf{e} \in \mathbb{R}^{32}$（相同字母的得分 $\approx \sqrt{32} \approx 5.7$；不同字母的得分 $\approx 0 \pm 1$）：
- **唯一匹配（`i`、`o`）：** 把将近 $100\%$ 的权重集中到自己的配对字母上。
- **重复匹配（`a`、`t`、`n`）：** 把权重*均分*到所有副本上——仅凭内容无法区分位置。
- **没有匹配的查询（`e`）：** 被迫求和为 $1$，把质量铺到随机的键上（这促使人们在大语言模型（LLM）里使用**注意力下沉**）。
:::

::: {.col .fig}
@!multihead-attention-an-alignment-you-can-read
:::
:::
:::

::: {.slide title="端到端学习序列对齐"}
[学习得到的对齐]{.kicker}

梯度下降能不能仅凭输出监督就发现一种词的重排？在 `ToyAligner` 里，输出位置 $j$ 必须复制源词元 $\pi(j)$，其中 $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ 交换位置 $3$ 和 $4$：

- **模型结构：** 每个输出位置 $j$ 持有一个可训练的查询 $\mathbf{q}_j \in \mathbb{R}^{16}$。
- **带位置的键：** 源位置 $i$ 先把自己的独热词元（$16\text{D}$）和独热位置（$8\text{D}$）拼接起来，再乘以 $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$。
- **值：** 独热的源词元，因此注意力的输出直接就是预测的词元分布。
:::

::: {.slide title="端到端学习序列对齐（续）"}
[学习得到的对齐]{.kicker}

`ToyAligner` 构造带位置的键，并让 `DotProductAttention` 读出独热的值：

@attention-scoring-attention-as-learned-alignment-1
:::

::: {.slide title="ToyAligner 中置换矩阵的出现"}
[训练结果]{.kicker}

::: {.cols .vc}
::: {.col}
- 在随机序列上用 Adam 最小化负对数似然、做完 $100$ 步之后，三次运行都达到 $100\%$ 的测试准确率，并且平均把超过 $99\%$ 的权重放在 $\pi(j)$ 上：
- 即便源词元有重复，学到的键投影也能把每个查询干净地送到 $\pi(j)$，表现为位置 $3$ 和 $4$ 处对角线外的交换（从 $0$ 数起）。
:::

::: {.col .fig}
@!attention-scoring-attention-as-learned-alignment-4
:::
:::
:::

::: {.slide title="概念检查：缩放、掩码与不变性"}
[检查你的理解]{.kicker}

检验你对缩放点积得分和布尔掩码的理解：

1. **不缩放时的得分之比：** 在宽度为 $d = 64$ 的注意力头里，两个键的原始点积得分相距一个标准差（$\Delta = \sqrt{64} = 8$）。没有 $1/\sqrt{d}$ 时与有 $1/\sqrt{d}$ 时，它们的 softmax 权重之比分别是多少？
2. **仿射键偏置的不变性：** 设键由仿射层 $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$ 产生。为什么在点积注意力中，偏置向量 $\mathbf{b}_k$ 的梯度为零（$\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$）？
3. **窗口与填充复合的隐患：** 设序列 2 在填充后长度为 $6$ 的张量中有效长度为 $3$，并使用 `padding_mask & sliding_window(w=2)`。查询位置 $i = 5$ 的那一行掩码会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **未缩放：** $e^8 \approx 2{,}981 : 1$。**按 $1/\sqrt{64} = 1/8$ 缩放：** $\Delta' = 1$，得到 $e^1 \approx 2.72 : 1$。
2. 把 $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$ 展开后可以看到，$\mathbf{q}^\top\mathbf{b}_k$ 与键的下标 $i$ 无关，因此 softmax 的平移不变性把它原样消掉。
3. **第 $i = 5$ 行完全为空（`all False`）。** 窗口允许的键是 $\{4, 5\}$，填充允许的是 $\{0, 1, 2\}$，交集为 $\emptyset$——这正是 `masked_softmax` 必须安全地把空行置零的原因。
:::
:::

::: {.slide title="小结：注意力得分与掩码"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **缩放点积（$\mathbf{q}^\top\mathbf{k} / \sqrt{d}$）：** 在一次 GEMM（$2nmd$ 浮点运算次数（FLOPs））中评估全部 $n \times m$ 对，同时保持 $\textrm{Var}(a) = 1$，使 softmax 雅可比矩阵 $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ 不会消失。
- **加性得分：** 借助 $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ 处理 $d_q \neq d_k$，内存代价为 $O(nmr)$。
- **安全的掩码代数：** 用布尔 `&` 把填充掩码和因果掩码组合起来，并在 softmax 之前填上被禁止的得分。
:::

::: {.col .fig .big}
@fig:ch10-attn-score-summary
:::
:::
:::
