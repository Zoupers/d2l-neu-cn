# 位置信息（Positional Information）
:label:`sec_positional-information`

句子*“狗咬人”*与*“人咬狗”*含有相同的三个词。它们经过 :numref:`sec_multihead-attention` 中未加掩码（mask）的自注意力（self-attention）层（layer）后，会在置换后的顺序下产生完全相同的输出向量，因为注意力权重（attention weight）只取决于词元（token）的内容。要区分词序，就必须把位置信息注入表示，或者注入得分（score）规则。

位置方案主要有三族：把位置向量 $\mathbf{p}_i$ 加到每个词元嵌入（embedding）上；按随位置变化的角度旋转查询（query）与键（key），即旋转位置编码（rotary position embedding, RoPE）；或者从注意力得分中减去一项距离惩罚，即线性偏置注意力（Attention with Linear Biases, ALiBi）。这三者都能区分训练（training）上下文（context）长度之内的位置，但一旦要外推（extrapolation）到更长的序列（sequence），表现就大不相同。我们先形式化自注意力的置换对称性，再在一个两层、只含注意力（attention）的字节语言模型（language model）上构造并比较五种位置方案。该模型是 `TinyCharLM`（微型字节语言模型），在长度 $128$ 上训练，并一直评估到长度 $512$。

```{.python .input #positional-information}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #positional-information}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 置换等变性（Permutation Equivariance）
:label:`subsec_pos-ignores-order`

设 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 存放 $n$ 个词元向量。令 $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$，其中 $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$。这一函数表示关闭了暂退法（dropout）的未加掩码自注意力（:numref:`sec_multihead-attention`）。把这 $n$ 个词元重新排序，相当于用一个 $n \times n$ 的置换矩阵（permutation matrix） $\boldsymbol{\Pi}$ 左乘 $\mathbf{X}$。

**命题（置换等变性）。** 对每一个置换矩阵 $\boldsymbol{\Pi}$，都有 $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$。

**证明。** 因为线性投影按行作用，$(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$ 对 $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ 成立。得分矩阵变为 $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$。因为逐行 softmax 与行置换和列置换可交换，$\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) = \boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$。再乘以置换后的值（value） $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$，并利用 $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$，即得 $\boldsymbol{\Pi} f(\mathbf{X})$。把各注意力头（attention head）拼接起来，再按行乘以 $\mathbf{W}_o$，等变性仍然保持。$\blacksquare$

我们在一个四注意力头的 `MultiHeadAttention`（多头注意力（multi-head attention））层上，数值验证置换等变性：

```{.python .input #positional-information-attention-ignores-order}
%%tab pytorch
attention = d2l.MultiHeadAttention(num_hiddens=64, num_heads=4)
X = torch.randn(1, 8, 64)
perm = torch.randperm(8)
Y = attention(X, X, X)
Y_perm = attention(X[:, perm], X[:, perm], X[:, perm])
print(f'max |Y[perm] - Y_perm|: {(Y[:, perm] - Y_perm).abs().max():.2e}')
```

```{.python .input #positional-information-attention-ignores-order}
%%tab jax
attention = d2l.MultiHeadAttention(num_hiddens=64, num_heads=4,
                                   rngs=nnx.Rngs(d2l.get_key()))
key_X, key_perm = jax.random.split(d2l.get_key())
X = jax.random.normal(key_X, (1, 8, 64))
perm = jax.random.permutation(key_perm, 8)
Y = attention(X, X, X)
Y_perm = attention(X[:, perm], X[:, perm], X[:, perm])
print(f'max |Y[perm] - Y_perm|: {jnp.abs(Y[:, perm] - Y_perm).max():.2e}')
```

把等变的层堆叠起来，或者堆叠逐词元的多层感知机（multilayer perceptron, MLP），等变性都保持。不过请注意，*因果掩码*（causal mask）会打破置换对称性，因为位置 $i$ 只对 $i+1$ 个前驱计算注意力——下文的 *无位置编码*（No Positional Encoding, NoPE）利用的正是这种不对称。

## 绝对位置嵌入（Absolute Position Embeddings）

最初的 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017` 在输入处打破置换对称性：把位置向量 $\mathbf{p}_i \in \mathbb{R}^d$（$\mathbf{P}$ 的第 $i$ 行）加到每个词元嵌入 $\mathbf{x}_i$ 上。打乱词元会把 $\mathbf{X} + \mathbf{P}$ 映到 $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$。

### 可学习位置（Learned Positions）

BERT :cite:`Devlin.Chang.Lee.ea.2018` 与 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 这类模型把 $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ 当作一张可训练的嵌入表，在固定的最大长度 $L_{\max}$ 之内，每个位置对应一行参数（parameter）。超出训练上下文长度的那些行永远得不到梯度（gradient），因此可学习的表无法外推到未见过的位置。

### 正弦位置编码（Sinusoidal Encodings）
:label:`subsec_pos-sinusoidal`

要在没有可学习参数的情况下为任意长度定义位置向量，:citet:`Vaswani.Shazeer.Parmar.ea.2017` 用 $d/2$ 个几何间隔的频率 $\omega_m = 10000^{-2m/d}$ 上的正弦与余弦填充 $\mathbf{P}$ 的第 $i$ 行：

$$
p_{i, 2m} = \sin\left(\frac{i}{10000^{2m/d}}\right), \qquad p_{i, 2m+1} = \cos\left(\frac{i}{10000^{2m/d}}\right).
$$
:eqlabel:`eq_sinusoidal-def`

当 $\omega_m$ 从每个词元 $1$ 弧度（$m = 0$）减小到 $10^{-4}$（$m = d/2 - 1$）时，这些列对就相当于二进制计数器的连续类比：编号小的列快速振荡，用以分开相邻位置，而编号大的列则在很宽的区域上缓慢变化。

```{.python .input #positional-information-sinusoidal-encodings-1}
%%tab pytorch
def sinusoidal_encoding(max_len, num_hiddens):  #@save
    """The (max_len, num_hiddens) table of sinusoidal position codes."""
    theta = torch.arange(max_len)[:, None] / 10000 ** (
        torch.arange(0, num_hiddens, 2) / num_hiddens)
    return torch.stack([torch.sin(theta), torch.cos(theta)],
                       -1).reshape(max_len, num_hiddens)

P = sinusoidal_encoding(60, 32)
d2l.plot(torch.arange(60), P[:, 6:10].T, xlabel='position',
         figsize=(6, 2.5), legend=[f'column {d}' for d in range(6, 10)])
```

```{.python .input #positional-information-sinusoidal-encodings-1}
%%tab jax
def sinusoidal_encoding(max_len, num_hiddens):  #@save
    """The (max_len, num_hiddens) table of sinusoidal position codes."""
    theta = jnp.arange(max_len)[:, None] / 10000 ** (
        jnp.arange(0, num_hiddens, 2) / num_hiddens)
    return jnp.stack([jnp.sin(theta), jnp.cos(theta)],
                     -1).reshape(max_len, num_hiddens)

P = sinusoidal_encoding(60, 32)
d2l.plot(jnp.arange(60), P[:, 6:10].T, xlabel='position',
         figsize=(6, 2.5), legend=[f'column {d}' for d in range(6, 10)])
```

把完整的 $60 \times 32$ 编码矩阵 `P` 画成热图（heatmap），可以看到左侧快速振荡的高频对如何过渡到右侧缓慢变化的低频对，很像整数计数器的二进制数位：

```{.python .input #positional-information-sinusoidal-encodings-3}
%%tab pytorch, jax
d2l.show_heatmaps(P[None, None], xlabel='column (encoding dimension)',
                  ylabel='row (position)', figsize=(3.5, 4), cmap='Blues')
```

### 正弦位置编码作为旋转（Sinusoidal Encodings as Rotations）

根据三角和角恒等式，把位置 $i$ 平移一个偏移 $\delta$，就会对每个频率对 $(2m, 2m+1)$ 施加一个只依赖于 $\delta$ 的 $2 \times 2$ 旋转：

$$
\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix}
\begin{bmatrix} p_{i, 2m} \\ p_{i, 2m+1} \end{bmatrix}
= \begin{bmatrix} \sin\left((i+\delta) \omega_m\right) \\ \cos\left((i+\delta) \omega_m\right) \end{bmatrix}
= \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}.
$$
:eqlabel:`eq_sinusoidal-rotation`

然而，由于 $\mathbf{p}_i$ 是*加*到 $\mathbf{x}_i$ 上的，取 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ 时，双线性（bilinear）注意力得分会展开成四项：

$$
\begin{aligned}
(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\, (\mathbf{x}_j + \mathbf{p}_j)
&= \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{content--content}}
+ \underbrace{\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{content--position}} \\
&\quad + \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{x}_j}_{\textrm{position--content}}
+ \underbrace{\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j}_{\textrm{position--position}}.
\end{aligned}
$$
:eqlabel:`eq_pos-four-terms`

这两个交叉项把内容与*绝对*位置耦合在一起（当 $i$ 与 $j$ 一起平移时，它们会变化）；即便是 $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$，也只有当 $\mathbf{A}$ 是由 $2 \times 2$ 缩放旋转块组成的块对角（block-diagonal）矩阵时，才纯粹依赖于 $j - i$（练习 :exref:`ex_positional-information-additive-codes`）。

## 旋转位置编码（Rotary Position Embeddings）
:label:`subsec_pos-rope`

旋转位置编码（RoPE） :cite:`Su.Lu.Pan.ea.2021` 把位置变换*乘性*地作用到查询和键上，使得每一个得分都只依赖于相对偏移（relative offset） $j - i$：

$$
(\mathbf{R}_i \mathbf{q})^\top (\mathbf{R}_j \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_i^\top \mathbf{R}_j \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{j-i} \mathbf{k} \quad \textrm{for all } i, j.
$$
:eqlabel:`eq_rope-goal`

要求 $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$，并且 $\mathbf{R}_0$ 满秩（full rank），由此可得：（1）$\mathbf{R}_0 = \mathbf{I}$（由 $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$ 推出）；（2）$\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{I}$，因此每个 $\mathbf{R}_i$ 都正交（orthogonal）且保范数（norm-preserving）；（3）$\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$，因此 $\mathbf{R}_i = \mathbf{R}_1^i$。在一组适当的标准正交基（orthonormal basis）中（可吸收进 $\mathbf{W}_q, \mathbf{W}_k$），任一正交矩阵 $\mathbf{R}_1$ 都能分解为若干 $2 \times 2$ 的平面旋转。RoPE 把每个查询和每个键的 $d_h$ 个坐标分成 $d_h/2$ 对，并在位置 $i$ 把第 $m$ 对旋转 $i\omega_m$，其中 $\omega_m = 10000^{-2m/d_h}$（:numref:`fig_rope-rotation`）：

$$
\begin{aligned}
\mathbf{R}_i &= \begin{bmatrix} R(i\omega_0) & & \\ & \ddots & \\ & & R(i\omega_{d_h/2-1}) \end{bmatrix}, \\
R(\alpha) &= \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}.
\end{aligned}
$$
:eqlabel:`eq_rope-def`

值并不旋转，因此该层的输出对全局位置平移保持不变。在现代的开放权重（open-weight）语言模型中，RoPE 是标准的位置编码（positional encoding）。

![旋转位置编码把查询和键的每一个二维特征（feature）对旋转一个与位置成正比的角度。两个位置平移同一个量，这里是 3，就会把两个向量一起旋转，并保持它们之间的夹角不变（两幅图中都是 $2\theta + \varphi$），注意力得分因此也不变。这里 $\theta = \omega_m$ 是第 $m$ 对每过一个位置所转的角度，$\varphi$ 是未旋转的查询与键之间的夹角。](../img/mdl-attention-rope-rotation.svg)
:label:`fig_rope-rotation`

```{.python .input #positional-information-rotary-position-embeddings-1}
%%tab pytorch
def rope_tables(n, d, offset=0, base=10000.0, scale=None,  #@save
                device=None):
    """Cosines and sines, each (n, d/2), of the angles of the positions
    offset, ..., offset + n - 1."""
    pos = torch.arange(n, dtype=torch.float32, device=device) + offset
    omega = base ** (-torch.arange(0, d, 2, device=device) / d)
    if scale is not None:  # One angle factor per pair, shape (d/2,)
        omega = omega * scale
    theta = pos[:, None] * omega[None, :]
    return torch.cos(theta), torch.sin(theta)

def rope(x, offset=0, base=10000.0, scale=None, tables=None):  #@save
    """Rotate feature pairs of x (..., num_steps, d) by position angles;
    tables from rope_tables take the place of offset, base, and scale."""
    if tables is None:
        tables = rope_tables(*x.shape[-2:], offset, base, scale, x.device)
    # Angles in fp32, tables in the dtype of x: bf16 queries stay bf16
    cos, sin = (u.to(x.dtype) for u in tables)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin,
                        x1 * sin + x2 * cos], -1).flatten(-2)
```

```{.python .input #positional-information-rotary-position-embeddings-1}
%%tab jax
def rope_tables(n, d, offset=0, base=10000.0, scale=None):  #@save
    """Cosines and sines, each (n, d/2), of the angles of the positions
    offset, ..., offset + n - 1."""
    pos = jnp.arange(n, dtype=jnp.float32) + offset
    omega = base ** (-jnp.arange(0, d, 2) / d)
    if scale is not None:  # One angle factor per pair, shape (d/2,)
        omega = omega * scale
    theta = pos[:, None] * omega[None, :]
    return jnp.cos(theta), jnp.sin(theta)

def rope(x, offset=0, base=10000.0, scale=None, tables=None):  #@save
    """Rotate feature pairs of x (..., num_steps, d) by position angles;
    tables from rope_tables take the place of offset, base, and scale."""
    if tables is None:
        tables = rope_tables(*x.shape[-2:], offset, base, scale)
    # Angles in fp32, tables in the dtype of x: bf16 queries stay bf16
    cos, sin = (u.astype(x.dtype) for u in tables)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return jnp.stack([x1 * cos - x2 * sin,
                      x1 * sin + x2 * cos], -1).reshape(x.shape)
```

把所有位置平移一个任意偏移后，RoPE 的得分在 float32 舍入的范围内保持相同，而加性正弦得分会因 :eqref:`eq_pos-four-terms` 的内容–位置交叉项改变 $O(1)$：

```{.python .input #positional-information-rotary-position-embeddings-2}
%%tab pytorch
T, d = 32, 64
q, k = torch.randn(T, d), torch.randn(T, d)

scores = lambda off: rope(q, off) @ rope(k, off).T / math.sqrt(d)
for off in (1, 17, 480):
    print(f'RoPE, all positions shifted by {off:>3}: max score change '
          f'{(scores(off) - scores(0)).abs().max():.1e}')

P = sinusoidal_encoding(600, d)
added = lambda off: (q + P[off:off+T]) @ (k + P[off:off+T]).T / math.sqrt(d)
print(f'additive sinusoidal, shifted by  17: max score change '
      f'{(added(17) - added(0)).abs().max():.1e}')
```

```{.python .input #positional-information-rotary-position-embeddings-2}
%%tab jax
T, d = 32, 64
key_q, key_k = jax.random.split(d2l.get_key())
q, k = jax.random.normal(key_q, (T, d)), jax.random.normal(key_k, (T, d))
# Full float32 matmuls: GPU default (TF32) round-off would hide the check
dot = lambda a, b: jnp.matmul(a, b.T, precision='highest') / math.sqrt(d)

scores = lambda off: dot(rope(q, off), rope(k, off))
for off in (1, 17, 480):
    print(f'RoPE, all positions shifted by {off:>3}: max score change '
          f'{jnp.abs(scores(off) - scores(0)).max():.1e}')

P = sinusoidal_encoding(600, d)
added = lambda off: dot(q + P[off:off+T], k + P[off:off+T])
print(f'additive sinusoidal, shifted by  17: max score change '
      f'{jnp.abs(added(17) - added(0)).max():.1e}')
```

## 距离惩罚与不编码（Distance Penalties and No Encoding）

另外两种方案不改动词元、查询和键的向量：

* **ALiBi**（:cite:`Press.Smith.Lewis.2022`）直接从注意力头 $h \in \{1, \ldots, H\}$ 的因果注意力得分中减去一项线性距离惩罚：

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  几何斜率 $m_h$（例如 $H = 4$ 时为 $1/4, 1/16, 1/64, 1/256$）给不同的注意力头配备不同的近因视野（recency horizon），并且不需要固定的表大小。
* **NoPE**（:cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`）完全不加入位置信号，只依靠因果掩码（它在位置 $i$ 处暴露出 $i + 1$ 个键）来打破置换对称性。

## 超出训练长度的外推（Extrapolation Beyond the Training Length）

为了比较这五种方案在分布内（in-distribution）以及外推到更长上下文时的表现，我们在长度 $L = 128$ 字节上训练，并在长度 $128$、$256$ 和 $512$ 上评估困惑度（perplexity）。

### 语言模型 TinyCharLM（The Language Model TinyCharLM）
:label:`subsec_tinycharlm`

`TinyCharLM` 把 256 种字节值嵌入宽度 $d = 128$，再施加两个因果自注意力块（$H = 4$ 个注意力头，宽度 $d_h = 32$；没有多层感知机，也没有归一化（normalization）层，因此位置只通过 `pos` 进入），并通过权重绑定（weight tying）的嵌入权重投影回字节 logit（softmax 之前的未归一化得分） :cite:`Press.Wolf.2017`。

```{.python .input #positional-information-an-attention-only-language-model}
%%tab pytorch
class TinyCharLM(nn.Module):  #@save
    """Attention-only language model."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                 pos='rope', max_len=512, bias=False):
        super().__init__()
        assert pos in ('learned', 'sinusoidal', 'rope', 'alibi', 'none')
        self.num_heads, self.pos = num_heads, pos
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if pos == 'learned':
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        if pos == 'sinusoidal':
            self.register_buffer('P', sinusoidal_encoding(max_len,
                                                          num_hiddens))
        if pos == 'rope':  # Base and per-pair angle factors of the rotation
            self.rope_base = 10000.0
            self.register_buffer('rope_scale',
                                 torch.ones(num_hiddens // num_heads // 2))
        self.blks = nn.ModuleList([nn.ModuleDict(dict(
            qkv=nn.Linear(num_hiddens, 3 * num_hiddens, bias=bias),
            proj=nn.Linear(num_hiddens, num_hiddens, bias=bias)))
            for _ in range(num_blks)])

    def stream(self, X, num_blks=None):
        """Residual stream after the first num_blks blocks (default: all),
        and the attention weights of those blocks."""
        H, maps = self.embed(X), []
        for blk in self.blks[:num_blks]:
            out, weights = self.attend(blk, H)
            H, maps = H + out, maps + [weights]
        return H, maps

    def forward(self, X):
        return F.linear(self.stream(X)[0], self.token_emb.weight)  # Tied

    def attention_weights(self, X):
        """Per-block attention maps, each (batch, num_heads, T, T)."""
        return self.stream(X)[1]
```

```{.python .input #positional-information-an-attention-only-language-model}
%%tab jax
class TinyCharLM(nnx.Module):  #@save
    """Attention-only language model."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                 pos='rope', max_len=512, bias=False, *, rngs):
        assert pos in ('learned', 'sinusoidal', 'rope', 'alibi', 'none')
        self.num_heads, self.pos = num_heads, pos
        init = nnx.initializers.normal(0.02)
        self.token_emb = d2l.Embed(vocab_size, num_hiddens,
                                   embedding_init=init, rngs=rngs)
        if pos == 'learned':
            self.pos_emb = nnx.Embed(max_len, num_hiddens,
                                     embedding_init=init, rngs=rngs)
        if pos == 'sinusoidal':
            self.P = nnx.Cache(sinusoidal_encoding(max_len, num_hiddens))
        if pos == 'rope':  # Base and per-pair angle factors of the rotation
            self.rope_base = 10000.0
            self.rope_scale = nnx.Cache(
                jnp.ones(num_hiddens // num_heads // 2))
        self.blks = nnx.List([nnx.Dict(
            qkv=d2l.Linear(num_hiddens, 3 * num_hiddens, use_bias=bias,
                           rngs=rngs),
            proj=d2l.Linear(num_hiddens, num_hiddens, use_bias=bias,
                            rngs=rngs))
            for _ in range(num_blks)])

    def stream(self, X, num_blks=None):
        """Residual stream after the first num_blks blocks (default: all),
        and the attention weights of those blocks."""
        H, maps = self.embed(X), []
        for blk in self.blks[:num_blks]:
            out, weights = self.attend(blk, H)
            H, maps = H + out, maps + [weights]
        return H, maps

    def __call__(self, X):
        return self.token_emb.attend(self.stream(X)[0])  # Tied output head

    def attention_weights(self, X):
        """Per-block attention maps, each (batch, num_heads, T, T)."""
        return self.stream(X)[1]
```

在 `embed` 中，正弦表被乘以 $1/\sqrt{d}$，使其各项的尺度与 $\mathcal{N}(0, 0.02^2)$ 的词元嵌入一致，同时不改变绑定的输出 logit：

```{.python .input #positional-information-an-attention-only-language-model-1}
%%tab pytorch
@d2l.add_to_class(TinyCharLM)  #@save
def embed(self, X):
    """Token embeddings plus the absolute position code, if any."""
    H = self.token_emb(X)
    if self.pos == 'learned':
        H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
    if self.pos == 'sinusoidal':  # Table scaled to the token embeddings
        H = H + self.P[:X.shape[1]] / math.sqrt(H.shape[-1])
    return H
```

```{.python .input #positional-information-an-attention-only-language-model-1}
%%tab jax
@d2l.add_to_class(TinyCharLM)  #@save
def embed(self, X):
    """Token embeddings plus the absolute position code, if any."""
    H = self.token_emb(X)
    if self.pos == 'learned':
        H = H + self.pos_emb(jnp.arange(X.shape[1]))
    if self.pos == 'sinusoidal':  # Table scaled to the token embeddings
        H = H + self.P[:X.shape[1]] / math.sqrt(H.shape[-1])
    return H
```

在 `attend` 中，RoPE 旋转查询和键，而 ALiBi 把距离偏置 $-m_h(i - j)$ 加到 softmax 之前的得分上：

```{.python .input #positional-information-an-attention-only-language-model-2}
%%tab pytorch
@d2l.add_to_class(TinyCharLM)  #@save
def alibi(self, T, device):
    """ALiBi bias -m_h (i - j) of every head, (num_heads, T, T)."""
    h = torch.arange(1, self.num_heads + 1, device=device)
    slopes = 2.0 ** (-8.0 * h / self.num_heads)
    pos = torch.arange(T, device=device, dtype=torch.float32)
    return slopes[:, None, None] * (pos[None, :] - pos[:, None])

@d2l.add_to_class(TinyCharLM)  #@save
def attend(self, blk, H):
    """Output of attention block blk on the stream H, and its weights."""
    B, T, D = H.shape
    q, k, v = blk['qkv'](H).chunk(3, -1)
    q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
               for u in (q, k, v))
    if self.pos == 'rope':
        q = rope(q, base=self.rope_base, scale=self.rope_scale)
        k = rope(k, base=self.rope_base, scale=self.rope_scale)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if self.pos == 'alibi':
        scores = scores + self.alibi(T, H.device)
    weights = d2l.masked_softmax(scores, d2l.causal_mask(T, device=H.device))
    out = (weights @ v).transpose(1, 2).reshape(B, T, D)
    return blk['proj'](out), weights
```

```{.python .input #positional-information-an-attention-only-language-model-2}
%%tab jax
@d2l.add_to_class(TinyCharLM)  #@save
def alibi(self, T):
    """ALiBi bias -m_h (i - j) of every head, (num_heads, T, T)."""
    h = jnp.arange(1, self.num_heads + 1)
    slopes = 2.0 ** (-8.0 * h / self.num_heads)
    pos = jnp.arange(T, dtype=jnp.float32)
    return slopes[:, None, None] * (pos[None, :] - pos[:, None])

@d2l.add_to_class(TinyCharLM)  #@save
def attend(self, blk, H):
    """Output of attention block blk on the stream H, and its weights."""
    B, T, D = H.shape
    q, k, v = jnp.split(blk['qkv'](H), 3, axis=-1)
    q, k, v = (u.reshape(B, T, self.num_heads, -1).swapaxes(1, 2)
               for u in (q, k, v))
    if self.pos == 'rope':
        q = rope(q, base=self.rope_base, scale=self.rope_scale[...])
        k = rope(k, base=self.rope_base, scale=self.rope_scale[...])
    scores = q @ k.swapaxes(-2, -1) / math.sqrt(q.shape[-1])
    if self.pos == 'alibi':
        scores = scores + self.alibi(T)
    weights = d2l.masked_softmax(scores, d2l.causal_mask(T))
    out = (weights @ v).swapaxes(1, 2).reshape(B, T, D)
    return blk['proj'](out), weights
```

### 实验（The Experiment）
:label:`subsec_pos-experiment`

我们在 `d2l.WikiText103`（:numref:`subsec_tinylm`）的 128 字节窗口上，用 AdamW 对每种方案的三个随机种子（seed）各训练 $3{,}000$ 步。

```{.python .input #positional-information-the-experiment-1}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=128)
schemes = ('learned', 'sinusoidal', 'rope', 'alibi', 'none')

def train_tiny(**kwargs):
    """A TinyCharLM after 3000 steps, and its final training loss."""
    model = TinyCharLM(len(data.vocab), **kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                  weight_decay=0.0)
    return model, d2l.final_loss(d2l.train_steps(model, data, optimizer,
                                                 3000))

runs = {}  # Three independently initialized models per scheme
for pos in schemes:
    trained = [train_tiny(pos=pos) for _ in range(3)]
    runs[pos] = [model for model, _ in trained]
    print(f'{pos:>10}: final training loss '
          + ', '.join(f'{loss:.2f}' for _, loss in trained))
models = {pos: ms[0] for pos, ms in runs.items()}  # The first run of each
```

```{.python .input #positional-information-the-experiment-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
schemes = ('learned', 'sinusoidal', 'rope', 'alibi', 'none')

def train_tiny(**kwargs):
    """A TinyCharLM after 3000 steps, and its final training loss."""
    model = TinyCharLM(len(data.vocab), **kwargs,
                       rngs=nnx.Rngs(d2l.get_key()))
    optimizer = nnx.Optimizer(model, optax.adamw(1e-3, weight_decay=0.0),
                              wrt=nnx.Param)
    return model, d2l.final_loss(d2l.train_steps(model, data, optimizer,
                                                 3000))

runs = {}  # Three independently initialized models per scheme
for pos in schemes:
    trained = [train_tiny(pos=pos) for _ in range(3)]
    runs[pos] = [model for model, _ in trained]
    print(f'{pos:>10}: final training loss '
          + ', '.join(f'{loss:.2f}' for _, loss in trained))
models = {pos: ms[0] for pos, ms in runs.items()}  # The first run of each
```

我们把同一批验证（validation）字节重新分成 $n \in \{128, 256, 512\}$ 的窗口，在其上评估验证困惑度，并与一个闭式（closed-form）的字节二元语法（bigram）基线（baseline）对照。

```{.python .input #positional-information-the-experiment-3}
%%tab pytorch, jax
train_len, batch = data.num_steps, 16
contexts = (train_len, 2 * train_len, 4 * train_len)
block = batch * max(contexts)  # Whole minibatches at every context
num_bytes = (len(data.val) - 1) // block * block
X, Y = data.windows(data.val, range(0, num_bytes, train_len))
eval_sets = {}
for n in contexts:  # The same bytes, regrouped into windows of n
    Xn, Yn = X.reshape(-1, n), Y.reshape(-1, n)
    eval_sets[n] = [(Xn[i:i + batch], Yn[i:i + batch])
                    for i in range(0, len(Xn), batch)]

def perplexities(model):
    return [d2l.lm_perplexity(model, eval_sets[n]) for n in contexts]

def mean_range(values):
    """Mean and (min-max) of the runs, one column of the table."""
    return f'{np.mean(values):5.1f} ({min(values):.1f}-{max(values):.1f})'

ppls = {pos: [perplexities(model) for model in ms] for pos, ms in runs.items()}
print(f'{num_bytes:,} validation bytes, mean (min-max) of three runs')
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for pos in schemes:  # zip(*...) turns runs x contexts into contexts x runs
    print(f'{pos:>10}: '
          + ''.join(f'{mean_range(col):>18}' for col in zip(*ppls[pos])))
```

为了锚定这些数字，我们根据训练语料上经拉普拉斯平滑（Laplace smoothing）的经验转移计数，在相同的验证窗口上计算精确的字节级二元语法困惑度：

```{.python .input #positional-information-byte-bigram-baseline}
%%tab pytorch, jax
V = len(data.vocab)
counts = np.ones((V, V))  # Byte pair counts, plus one for unseen pairs
for s in range(0, len(data.train) - 1, 10**7):  # Chunks of 10^7 bytes
    a = data.train[s:s + 10**7 + 1].astype(np.int64)
    counts += np.bincount(a[:-1] * V + a[1:], minlength=V * V).reshape(V, V)
bigram = counts / counts.sum(1, keepdims=True)  # P(next byte | this byte)
x, y = np.asarray(X).reshape(-1), np.asarray(Y).reshape(-1)
print(f'byte bigram: perplexity {np.exp(-np.log(bigram[x, y]).mean()):.1f}')
```

在训练长度（$n = 128$）上，RoPE 的困惑度最低（$7.3$），领先于可学习方案（$9.6$）、正弦方案（$9.7$--$9.8$）和 ALiBi（$9.9$--$10.0$），它们都优于字节二元语法基线（$11.6$）；在这个小型的两块模型中，NoPE 仍停留在二元语法的水平。

在 $n = 512$ 时，三种其表示会遇到超出范围数值的方案都急剧变差：可学习嵌入命中未经训练的行（$128$--$511$），正弦方案的慢列取到未见过的数值，RoPE 的低频对则旋转到训练中从未见过的角度。ALiBi 的困惑度保持平坦，仍为 $9.9$。为了看出原因，我们测量 ALiBi 的四个注意力头把多大比例的注意力权重放在距离 $\ge 128$ 的键上，并与把距离 $\ge 128$ 的键全部掩掉的情形比较：

```{.python .input #positional-information-alibi-weight-beyond-the-window}
%%tab pytorch
alibi_model, T = models['alibi'], max(contexts)
device = next(alibi_model.parameters()).device
X_eval = eval_sets[T][0][0].to(device)  # 16 windows of 512 bytes
i = torch.arange(T, device=device)
far = i[:, None] - i[None, :] >= train_len  # Offsets never trained on

def far_weight(weights):
    """Per head: mean weight on far keys, over queries from train_len on."""
    return (weights * far).sum(-1)[..., train_len:].mean((0, -1)).tolist()

with torch.inference_mode():
    maps = alibi_model.attention_weights(X_eval)
    bias_only = d2l.masked_softmax(alibi_model.alibi(T, device)[None],
                                   d2l.causal_mask(T, device=device))
print(f'{"head":>10}: ' + ''.join(f'{h:>9}' for h in range(1, 5)))
for name, weights in [('bias alone', bias_only)] + [
        (f'block {b}', w) for b, w in enumerate(maps, 1)]:
    print(f'{name:>10}: ' + ''.join(f'{w:9.3f}' for w in far_weight(weights)))
```

```{.python .input #positional-information-alibi-weight-beyond-the-window}
%%tab jax
alibi_model, T = models['alibi'], max(contexts)
X_eval = eval_sets[T][0][0]  # 16 windows of 512 bytes
i = jnp.arange(T)
far = i[:, None] - i[None, :] >= train_len  # Offsets never trained on

def far_weight(weights):
    """Per head: mean weight on far keys, over queries from train_len on."""
    return (weights * far).sum(-1)[..., train_len:].mean((0, -1)).tolist()

maps = alibi_model.attention_weights(X_eval)
bias_only = d2l.masked_softmax(alibi_model.alibi(T)[None], d2l.causal_mask(T))
print(f'{"head":>10}: ' + ''.join(f'{h:>9}' for h in range(1, 5)))
for name, weights in [('bias alone', bias_only)] + [
        (f'block {b}', w) for b, w in enumerate(maps, 1)]:
    print(f'{name:>10}: ' + ''.join(f'{w:9.3f}' for w in far_weight(weights)))
```

我们用 `WindowedALiBi`（加窗 ALiBi）直接确认这一点：它复制训练好的 ALiBi 权重，并在长度 $T = 512$ 上评估时，把距离 $\ge 128$ 的键全部硬掩掉（`window=train_len`）：

```{.python .input #positional-information-alibi-without-far-keys}
%%tab pytorch
class WindowedALiBi(TinyCharLM):
    """ALiBi whose queries see only the window most recent keys."""
    def __init__(self, *args, window, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = window

    def alibi(self, T, device):
        i = torch.arange(T, device=device)
        return super().alibi(T, device).masked_fill(
            i[:, None] - i[None, :] >= self.window, -math.inf)

full, windowed = [], []
for model in runs['alibi']:
    model_w = WindowedALiBi(len(data.vocab), pos='alibi',
                            window=train_len).to(device)
    model_w.load_state_dict(model.state_dict())  # Same trained weights
    full.append(d2l.lm_perplexity(model, eval_sets[T]))
    windowed.append(d2l.lm_perplexity(model_w, eval_sets[T]))
for name, ppl in ('all keys', full), (f'keys < {train_len} back', windowed):
    print(f'{name:>16}: perplexity at {T} {mean_range(ppl)}')
```

```{.python .input #positional-information-alibi-without-far-keys}
%%tab jax
class WindowedALiBi(TinyCharLM):
    """ALiBi whose queries see only the window most recent keys."""
    def __init__(self, *args, window, **kwargs):
        super().__init__(*args, **kwargs)
        self.window = window

    def alibi(self, T):
        i = jnp.arange(T)
        return jnp.where(i[:, None] - i[None, :] >= self.window, -jnp.inf,
                         super().alibi(T))

full, windowed = [], []
for model in runs['alibi']:
    model_w = WindowedALiBi(len(data.vocab), pos='alibi', window=train_len,
                            rngs=nnx.Rngs(d2l.get_key()))
    nnx.update(model_w, nnx.state(model))  # Same trained weights
    full.append(d2l.lm_perplexity(model, eval_sets[T]))
    windowed.append(d2l.lm_perplexity(model_w, eval_sets[T]))
for name, ppl in ('all keys', full), (f'keys < {train_len} back', windowed):
    print(f'{name:>16}: perplexity at {T} {mean_range(ppl)}')
```

去掉所有距离 $\ge 128$ 的键之后，ALiBi 的困惑度并不改变：它那些陡峭的注意力头本来就忽略远处的键，而那些平缓的注意力头计算的是一个很宽的、按近因加权的平均，从 128 以外的字节中一无所获。因此，一条平坦的外推曲线说明一种方案在远处的键上不会失效，并不必然说明它从这些键中提取了长程信息。

### 扩展已训练模型的上下文（Extending a Trained Model's Context）
:label:`subsec_pos-context-extension`

RoPE 为什么会在训练长度 $L = 128$ 之外失效，又该如何修复？对注意力头宽度 $d_h = 32$，这 $16$ 个坐标对的周期为 $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$。前 $6$ 个*快*对的周期 $\le 112 < 128$，在训练窗口内就已经转完一整圈；其余 $10$ 个*慢*对的周期从 $199$ 到 $35{,}000$，在 $n = 512$ 时会旋进未见过的角度区域。

*位置插值*（position interpolation） :cite:`Chen.Wong.Chen.ea.2023` 把所有角度缩放 $128 / 512 = 1/4$，从而把新的上下文范围映射回训练过的区间 $[0, 128)$。然而，若不做微调（fine-tuning）就缩放快对，会破坏用来区分相邻字节的局部相位差。保持快对不动、*只*缩放慢对——这是 *YaRN*（Yet another RoPE extensioN） :cite:`Peng.Quesnelle.Fan.ea.2024` 与 *NTK 感知缩放*（NTK-aware scaling）的核心思想，后者把基数按 $b \mapsto b\, s^{d_h/(d_h - 2)}$ 增大——便能在零训练代价下恢复大部分外推困惑度：

```{.python .input #positional-information-extending-a-trained-model-s-context}
%%tab pytorch
rope_model = models['rope']
d_head = 2 * rope_model.rope_scale.numel()
periods = (2 * math.pi
           * rope_model.rope_base ** (torch.arange(0, d_head, 2) / d_head))
slow = periods > train_len
print(f'{int(slow.sum())} of {d_head // 2} pairs have periods above '
      f'{train_len}')
ones = torch.ones(d_head // 2)
shrink = train_len / max(contexts)  # Longest context into the trained one
factors = {'unscaled': ones, 'all pairs': ones * shrink,
           'slow pairs': torch.where(slow, ones * shrink, ones)}
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for name, factor in factors.items():  # Each of the three trained RoPE runs
    ppl = []
    for rope_model in runs['rope']:
        rope_model.rope_scale.copy_(factor)
        ppl.append(perplexities(rope_model))
        rope_model.rope_scale.copy_(ones)
    print(f'{name:>10}: ' + ''.join(f'{mean_range(col):>18}'
                                    for col in zip(*ppl)))
```

```{.python .input #positional-information-extending-a-trained-model-s-context}
%%tab jax
rope_model = models['rope']
d_head = 2 * rope_model.rope_scale.shape[0]
periods = (2 * math.pi
           * rope_model.rope_base ** (jnp.arange(0, d_head, 2) / d_head))
slow = periods > train_len
print(f'{int(slow.sum())} of {d_head // 2} pairs have periods above '
      f'{train_len}')
ones = jnp.ones(d_head // 2)
shrink = train_len / max(contexts)  # Longest context into the trained one
factors = {'unscaled': ones, 'all pairs': ones * shrink,
           'slow pairs': jnp.where(slow, ones * shrink, ones)}
print(f'{"context":>10}: ' + ''.join(f'{n:>18}' for n in contexts))
for name, factor in factors.items():  # Each of the three trained RoPE runs
    ppl = []
    for rope_model in runs['rope']:
        rope_model.rope_scale[...] = factor
        ppl.append(perplexities(rope_model))
        rope_model.rope_scale[...] = ones
    print(f'{name:>10}: ' + ''.join(f'{mean_range(col):>18}'
                                    for col in zip(*ppl)))
```

只重新缩放慢对，就能在不更新任何一个权重的情况下，把长度 512 的困惑度从大约 $27$ 降到大约 $9$，而在目标长度上做一次简短的微调，就能消除剩余的差距（练习 :exref:`ex_positional-information-position-interpolation`）。

## 小结

未加掩码的自注意力是置换等变的，对每一种词元置换 $\boldsymbol{\Pi}$ 都满足 $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$。加性位置嵌入（可学习的或正弦的）在输入处打破这一对称性，但会引入绑在绝对下标上的内容–位置交叉项，并且一超出训练长度就变差。要求注意力得分只依赖于相对偏移 $j - i$，就会迫使查询和键上使用正交的平面旋转（*RoPE*），而 *ALiBi* 减去的是每个注意力头上的线性距离惩罚 $-m_h(i - j)$。超出训练窗口之后，RoPE 的变差具体发生在波长（wavelength）超过训练长度的低频坐标对上；有选择地插值这些慢对，同时让高频对保持原样，就能恢复长上下文上的表现。

## 练习

1. **不同的位置，不同的编码。** 设 $\mathbf{p}_i$ 是宽度为 $d$ 的正弦表 :eqref:`eq_sinusoidal-def` 的第 $i$ 行，频率为 $\omega_m = 1/10000^{2m/d}$。
    1. 证明
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       由此推出 $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$，并得出这两个量都只依赖于偏移 $\delta$。
    1. 得出：只有当对每一个 $m$，$(i - i')\,\omega_m$ 都是 $2\pi$ 的整数倍时，才有 $\mathbf{p}_i = \mathbf{p}_{i'}$；并且无论 `max_len` 取何值，任意两个不同的整数位置都不会共用同一行。
    1. 最快的一对周期为 $2\pi$，因此它在接近 $2\pi$ 整数倍的整数偏移处近乎重复。找出 $\delta < 512$ 中使其角度最接近 $2\pi$ 某个整数倍的那个偏移，并给出剩余角度。对 $d = 32$，比较该偏移处的 $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ 与 $\delta = 1$ 处的值，说明是哪些对把这次近乎重复的两个位置分开，并把答案与 :numref:`subsec_pos-sinusoidal` 的二进制计数联系起来。
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

1. **得分中的加性编码。** 采用 :numref:`subsec_pos-sinusoidal` 的加性编码时，第一层的注意力头用 :eqref:`eq_pos-four-terms` 的四项，对位置 $i$ 与 $j$ 处的输入打分，其中 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$。
    1. 设 $\mathbf{J}$ 是把平面旋转 $\pi/2$ 的旋转。利用 :eqref:`eq_sinusoidal-rotation` 证明：当 $\mathbf{A}$ 为块对角，且每个频率对对应一个 $2 \times 2$ 的块 $a_m \mathbf{I} + b_m \mathbf{J}$ 时，位置–位置项 $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ 只依赖于 $j - i$。练习 :exref:`ex_positional-information-distinct-positions-distinct-codes` 处理的是 $\mathbf{A} = \mathbf{I}$。然后证明，$\mathbf{A}$ 中只要有一个非零元把两个不同的频率对耦合起来，这一性质就被破坏。
    1. 确定在什么条件下，内容–位置项 $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ 对 $j$ 的每一次平移都保持不变。用这一结论解释 :numref:`subsec_pos-rope` 的平移测试中加性编码的得分变化，以及为什么 RoPE 没有内容–位置项。
   :exlabel:`ex_positional-information-additive-codes`

1. [code] **外推失败在何处。** :numref:`subsec_pos-experiment` 在上下文 512 处的困惑度，是对每条序列全部位置上的损失（loss）取平均。
    1. 用数值检验：在五个模型的每一个中，长度 512 的序列在位置 0 到 127 上的 logit，在浮点舍入的范围内，都与只用其前 128 个词元计算得到的结果一致。`TinyCharLM` 的哪两个性质保证了这一点对每一种方案都成立？
    1. 对这五个模型，计算长度 512 的序列在每一个位置上的验证损失，按 16 个位置的窗口取平均，并相对位置作图。对每种方案，曲线在何处离开它在位置 128 之下所保持的水平，损失是在位置 128 处跳变，还是逐渐增长？
    1. 在一个重写（override）了 `attend` 的子类中，给因果掩码加上带状约束（band constraint），把 `models['rope']` 的每个查询限制为最近的 128 个键（包括它自己），把训练好的权重复制进去，并重复这一测量。把位置 128 之后的加窗曲线与它之前的未加窗曲线比较。超过 127 的偏移能否解释 RoPE 在上下文 512 处的变差？
   :exlabel:`ex_positional-information-where-extrapolation-fails`

1. **保持该对称性的偏置。** ● 假设在证明里的 softmax 之前，把一个固定矩阵 $\mathbf{B} \in \mathbb{R}^{n \times n}$ 加到得分矩阵 $\mathbf{S}$ 上，使得自注意力层（:numref:`sec_multihead-attention`）计算的是 $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$。
    1. 证明：对每一个满足 $\boldsymbol{\Pi}^\top \mathbf{B} \boldsymbol{\Pi} = \mathbf{B}$ 的置换矩阵 $\boldsymbol{\Pi}$，该命题仍然成立。
    1. 找出对每一个置换都满足这一条件的全部矩阵 $\mathbf{B}$，并描述其中每一个如何改变注意力权重。
    1. 若没有因果掩码，:eqref:`eq_alibi-def` 的 ALiBi 偏置就对称地扩展为 $B_{ij} = -m_h\,|i - j|$。确定哪些置换保持这一矩阵，并说明这一结果对于接收该偏置、且没有其他位置信号的未加掩码层意味着什么。解释为什么 :eqref:`eq_alibi-def` 的因果 ALiBi 并不具有这一对称性。

1. **RoPE 中的偏移偏好。** ● 把查询 $\mathbf{q}$ 与键 $\mathbf{k}$ 拆成 :eqref:`eq_rope-def` 所作用的 $d_h/2$ 个二维对 $\mathbf{q}^{(m)}, \mathbf{k}^{(m)} \in \mathbb{R}^2$，并令 $\delta = j - i$ 为键位置 $j$ 相对查询位置 $i$ 的偏移。
    1. 证明 RoPE 得分 :eqref:`eq_rope-goal` 等于
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       其中 $\psi_m$ 是从 $\mathbf{k}^{(m)}$ 到 $\mathbf{q}^{(m)}$ 的角度（即 :numref:`fig_rope-rotation` 中的 $\varphi$，符号相反）。
    1. 选取角度 $\psi_m$，使得每一对都在偏移 $\delta = -1$（上一个词元）处贡献其最大值。若所有乘积 $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ 都等于 $c$，证明该得分作为 $\delta$ 的函数，是练习 :exref:`ex_positional-information-distinct-positions-distinct-codes` 中宽度为 $d_h$ 的正弦表的点积（dot-product） $\mathbf{p}_i^\top \mathbf{p}_{i+\delta}$ 的一个平移副本的 $c$ 倍。
    1. 取 $d_h = 32$，查询位于位置 127，它所关注的偏移为 $\delta = -127, \ldots, 0$。令注意力 logit 等于这些得分，并把因子 $1/\sqrt{d_h}$ 吸收进 $c$。找出使偏移 $-1$ 获得一半 softmax 权重的那个 $c$，并指出与它竞争最激烈的偏移。哪些坐标对决定了 $-1$ 处的得分与其相邻偏移处得分之间的差距？
   :exlabel:`ex_positional-information-offset-preference-rope`

1. [extended] **位置插值。** ● :numref:`subsec_pos-context-extension` 的最后一个单元格在不做任何训练的情况下，重新缩放已训练 RoPE 模型的角度。本题解释这一结果，补上 NTK 感知缩放的基数变换，并用一次微调完成整套做法。
    1. 证明：一个在训练偏移 0 到 127 之内就转完一整圈的坐标对，对于更长偏移所产生的每一个角度，都已经在模 $2\pi$、误差不超过 $\omega_m/2$ 的意义下遇到过。对 $d_h = 32$，计算练习 :exref:`ex_positional-information-offset-preference-rope` 中偏移 $-1$ 处的得分与其相邻偏移处得分的差距，分别在重新缩放之前、按 $128/512$ 做均匀重新缩放之后，以及只对周期超过 128 个位置的坐标对重新缩放之后。把这一结果与该单元格中上下文 128 处的困惑度联系起来。
    1. 证明基数 $b' = b\, s^{d_h/(d_h-2)}$ 使 $\omega_0$ 保持不变，并把 $\omega_{d_h/2-1}$ 除以 $s$。对 $s = 4$，把 `models['rope']` 的 `rope_base` 设成这个基数，在不做训练的情况下于 128、256 和 512 处评估，并与该单元格中的两种重新缩放比较。
    1. 在上下文 512 上，用 `d2l.WikiText103(batch_size=16, num_steps=512)`，对该单元格的两种重新缩放各做一次几百步的微调，每一次都从已训练 `models['rope']` 的一个副本出发。在 128、256 和 512 处重新评估，并与未缩放的模型以及 :numref:`subsec_pos-experiment` 实验中的 ALiBi 模型在相同长度上比较。
   :exlabel:`ex_positional-information-position-interpolation`

[讨论](https://d2l.discourse.group/t/36771)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.4]{.kicker}

位置信息：正弦位置编码、可学习位置、RoPE 与 ALiBi<br>**置换等变性 · 绝对位置嵌入 · 旋转位置编码（RoPE） · ALiBi 与 NoPE · 长度外推**
:::
:::

::: {.slide title="为什么只有自注意力时看不见词序"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **顺序盲（order blindness）：** 句子*“狗咬人”*与*“人咬狗”*含有相同的三个词；经过未加掩码的自注意力后，它们会在置换后的位置上产生完全相同的输出向量。
- **长度外推的挑战：** 像 GPT-2 small 这样的模型学习一张固定的查找表，其中有 $1{,}024$ 个位置向量——第 $1{,}025$ 个词元没有经过训练的表示。
- **我们的目标：** 注入位置信息，既保持相对距离，又能泛化（generalization）到训练上下文长度之外。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-order-blindness
:::
:::
:::

::: {.slide title="定理：未加掩码的自注意力是等变的"}
[置换对称]{.kicker}

::: {.cols .vc}
::: {.col}
- **置换等变性：** 对任意 $n \times n$ 的置换矩阵 $\boldsymbol{\Pi}$（$\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$）：
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$
- **四步机制：** 按行的投影与 $\boldsymbol{\Pi}$ 可交换，得分按 $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$ 变换，逐行 softmax 保持 $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$，再乘以 $\boldsymbol{\Pi}\mathbf{V}$ 时 $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$ 被抵消。
- **对深度不变：** 无论堆叠多少层未加掩码的注意力与多层感知机，置换等变性都保持。
:::

::: {.col .fig}
@fig:ch10-attn-pos-equivariance
:::
:::
:::

::: {.slide title="用代码验证置换等变性"}
[实证检验]{.kicker}

把 $8$ 个随机词元向量送入一个 $4$ 头的 `MultiHeadAttention` 层，在一次随机置换之前和之后各做一次，得到的输出在 `float32` 舍入范围内相同：

@positional-information-attention-ignores-order

::: {.d2l-note}
请注意，即便没有位置向量，**因果掩码**也会打破置换对称性（**NoPE**），因为查询 $i$ 是对 $i + 1$ 个前驱取平均。
:::
:::

::: {.slide title="绝对位置嵌入：可学习的表"}
[绝对编码]{.kicker}

::: {.cols .vc}
::: {.col}
- **在输入处打破对称性：** 把位置向量 $\mathbf{p}_i \in \mathbb{R}^d$（$\mathbf{P}$ 的第 $i$ 行）加到每个词元 $\mathbf{x}_i$ 上，等变性即被打破：
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$
- **可学习的位置表（BERT、GPT-2）：** 把 $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ 当作一个自由的参数矩阵。
- **零梯度的外推失败：** 在长度 $L = 128$ 上训练时，第 $128, \ldots, L_{\max}-1$ 行得到的梯度为零，并保持为随机噪声。
:::

::: {.col .fig}
@fig:ch10-attn-pos-learned-table
:::
:::
:::

::: {.slide title="跨频率的正弦位置编码"}
[确定性绝对编码]{.kicker}

::: {.cols .vc}
::: {.col}
- Vaswani 等人（2017）用 $d/2$ 个几何间隔的频率 $\omega_m = 10000^{-2m/d}$ 上的正弦与余弦填充 $\mathbf{P} \in \mathbb{R}^{n \times d}$ 的第 $i$ 行：
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$
- **几何波长：** 周期 $2\pi / \omega_m$ 从 $2\pi \approx 6.28$ 个词元（$m = 0$）延伸到 $2\pi \times 10^4$ 个词元（$d = 32$ 时，在 $m = d/2 - 1$ 处约为 $35{,}000$）。
:::

::: {.col .fig}
@!positional-information-sinusoidal-encodings-1
:::
:::
:::

::: {.slide title="正弦作为连续的二进制计数器"}
[多尺度几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续的二进制计数器：** 在二进制中，最低位每一步翻转一次，下一位每 $2$ 步一次，再下一位每 $4$ 步一次。正弦列对在单位圆上平滑地做同样的事。
- **只依赖偏移的点积：** 两个正弦行之间的点积只依赖于它们的相对偏移 $\delta$：
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$
:::

::: {.col .fig}
@!positional-information-sinusoidal-encodings-3
:::
:::
:::

::: {.slide title="位置平移即 2×2 平面旋转"}
[三角平移恒等式]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性偏移算子：** 根据和角恒等式，平移 $i \mapsto i + \delta$ 会施加一个*只*依赖于 $\delta$ 的 $2 \times 2$ 旋转：
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$
- **相对偏移就在 $\mathbf{P}$ 之中：** 对每一个频率对 $m$，$i + \delta$ 处的编码是 $i$ 处编码的一个固定线性旋转。
:::

::: {.col .fig}
@fig:ch10-attn-pos-planar-rotation
:::
:::
:::

::: {.slide title="为什么加上位置向量会污染得分"}
[四项展开]{.kicker}

::: {.cols .vc}
::: {.col}
- **把 $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ 展开**，其中 $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$，得到四个双线性项。
- **绝对交叉项的耦合：** 交叉项 $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ 与 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ 把词元内容直接与*绝对*位置向量耦合，只要 $i$ 与 $j$ 一起平移，它们就会变化。
- **跨频率混合：** 即便是 $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$，当 $\mathbf{A}$ 混合不同的频率对时也会失去平移不变性。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-four-terms
:::
:::
:::

::: {.slide title="由相对偏移不变性推出 RoPE"}
[旋转位置编码（RoPE）]{.kicker}

与其把 $\mathbf{p}_i$ 加到 $\mathbf{x}_i$ 上，**旋转位置编码**（Su 等人，2021）经由矩阵 $\mathbf{R}_i$ *乘性*地变换查询和键，使得每一个点积都只依赖于 $j - i$：

$$(\mathbf{R}_i \mathbf{q})^\top (\mathbf{R}_j \mathbf{k}) = \mathbf{q}^\top (\mathbf{R}_i^\top \mathbf{R}_j)\,\mathbf{k} = \mathbf{q}^\top \mathbf{R}_{j-i}\,\mathbf{k} \qquad \forall\, i, j$$

- **1. 零处的恒等（$i = j = 0$）：** $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$；要求满秩则迫使 $\mathbf{R}_0 = \mathbf{I}$。
- **2. 正交性（$i = j$）：** $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$，因此每个 $\mathbf{R}_i$ 都正交，并保持查询与键的范数。
- **3. 群同态（group homomorphism）：** $\mathbf{R}_{-i} = \mathbf{R}_i^\top$，且 $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$，这迫使 $\mathbf{R}_i = \mathbf{R}_1^i$（同一个正交生成元 $\mathbf{R}_1$ 的幂，并分解为 $2 \times 2$ 的平面旋转）。
:::

::: {.slide title="RoPE：块对角的 2×2 平面旋转"}
[RoPE 的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ 划分成 $d_h/2$ 个坐标对 $(2m, 2m+1)$，并在位置 $i$ 把第 $m$ 对旋转角度 $i\,\omega_m$，其中 $\omega_m = 10000^{-2m/d_h}$：
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$
- **平移不变：** 把两个位置都加上 $+3$，会把 $\mathbf{q}$ 与 $\mathbf{k}$ 旋转完全相同的角度 $3\omega_m$，它们之间的夹角（以及点积）保持不变。
- **值保持不旋转：** 只旋转查询和键，使值向量对平移保持不变。
:::

::: {.col .fig}
![RoPE 把每个二维特征对旋转一个与位置成正比的角度，从而在平移下保持相对角度。](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 RoPE 并检验平移不变性"}
[代码与验证]{.kicker}

::: {.cols .vc}
::: {.col}
- `rope` 拆开偶数（`0::2`）与奇数（`1::2`）坐标，用转换为 `x.dtype` 的 `float32` 角度施加 $2 \times 2$ 旋转，再把这些对交错拼回。
- 把全部 $32$ 个位置平移 $1$、$17$ 或 $480$，RoPE 得分只改变 `float32` 舍入那么多（$\sim 10^{-6}$ 到 $10^{-5}$），而加性正弦得分改变 $2.7$。
:::

::: {.col .fig}
@!positional-information-rotary-position-embeddings-2
:::
:::
:::

::: {.slide title="距离惩罚（ALiBi）与只用掩码（NoPE）"}
[其他方案]{.kicker}

::: {.cols .vc}
::: {.col}
- **ALiBi（Press 等人，2022）：** 从注意力头 $h$ 在 softmax 之前的因果得分中减去一项线性距离惩罚：
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$
- **多视野的斜率：** 陡峭的注意力头（$m_1 = 1/4$）关注局部，而平缓的注意力头（$m_4 = 1/256$）在更宽的范围上累积。
- **NoPE（Kazemnejad 等人，2023）：** 纯粹依靠因果掩码（在位置 $i$ 暴露出 $i + 1$ 个键）来打破对称性。
:::

::: {.col .fig}
@fig:ch10-attn-pos-alibi-slopes
:::
:::
:::

::: {.slide title="TinyCharLM 中的五种位置方案"}
[实验架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **基准模型（`TinyCharLM`）：** 两块、只含注意力的字节语言模型（$d = 128, H = 4, d_h = 32$，输出头做了权重绑定），在 WikiText-103 上以 $n = 128$ 训练。
- **输入侧方案（`learned`、`sinusoidal`）：** 在 `embed(X)` 内部把位置向量加一次。
- **注意力层方案（`rope`、`alibi`、`none`）：** 嵌入保持不动，作用发生在每个块的 `attend` 调用内部。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-five-schemes
:::
:::
:::

::: {.slide title="实现 embed、alibi 与 attend"}
[TinyCharLM 的实现]{.kicker}

RoPE 在每个块中旋转 `q` 和 `k`；ALiBi 把偏置 `-m_h * (i - j)` 加到得分上：

@positional-information-an-attention-only-language-model-2
:::

::: {.slide title="短训练（128），长测试（128、256、512）"}
[外推基准]{.kicker}

在上下文 $n = 128$ 上，把每种方案的 $3$ 个随机种子用 AdamW 各训练 $3{,}000$ 步之后，我们把同一批 WikiText-103 字节重新分成 $n \in \{128, 256, 512\}$ 的窗口，评估验证字节困惑度：

@!positional-information-the-experiment-3

@!positional-information-byte-bigram-baseline
:::

::: {.slide title="分析范围内与范围外的困惑度"}
[外推为何失败]{.kicker}

因为因果掩码保证位置 $0 \ldots 127$ 无论总窗口多长都算出相同的 logit，在 $n \in \{256, 512\}$ 处困惑度的每一次上升都来自位置 $\ge 128$：

- **RoPE 在范围内胜出（$n = 128$ 时为 $7.3$），但在 $512$ 处变差（$\approx 27$）：** 纯粹的偏移旋转在训练窗口内给出最强的归纳偏置（inductive bias），但在偏移 $> 127$ 时，低频对会旋进训练中从未见过的角度扇区。
- **可学习（$9.6 \to 20$–$25$）与正弦（$\approx 9.7 \to \approx 15.5$）：** 可学习嵌入会命中随机的、未经训练的行 $128 \ldots 511$；正弦方案的慢列取到新的组合，并与内容–位置交叉项冲突。
- **NoPE 停在字节二元语法基线（$11.6$）：** 没有显式的位置编码时，一个两块、只含注意力的模型几乎完全根据残差流（residual stream）中的当前字节来预测。
:::

::: {.slide title="陷阱：困惑度平坦就表示用上了长程信息吗？"}
[探测窗口之外的 ALiBi]{.kicker}

ALiBi 的困惑度从 $n = 128$ 到 $n = 512$ 始终完全平坦，保持在 $\approx 9.9$。ALiBi 究竟是从 $\ge 128$ 个位置之前的字节中提取了有用信息，还是干脆忽略了它们？

@!positional-information-alibi-weight-beyond-the-window

@!positional-information-alibi-without-far-keys

::: {.d2l-note .warn}
**诊断说明：** 把距离 $\ge 128$ 的键全部硬掩掉（`WindowedALiBi`）之后，ALiBi 在 $512$ 处的困惑度不变（$9.9$）。陡峭的注意力头（$1, 2$）在 $128$ 之外分配的权重为 $0.000$，而平缓的注意力头（$3, 4$）计算的是一个宽的近因平均。一条平坦的外推曲线说明，一种方案在远处的键上*避免失效*，而不是*从中取回*信息。
:::
:::

::: {.slide title="RoPE 为何失效：快频率对与慢频率对"}
[频率分解]{.kicker}

::: {.cols .vc}
::: {.col}
- **6 个快对（$m = 0 \ldots 5$，周期 $\le 112 < 128$）：** 在 $128$ 字节的训练窗口内转完完整的 $2\pi$；偏移 $400$ 处的每一个角度都已经在模 $2\pi$ 的意义下见过。
- **10 个慢对（$m = 6 \ldots 15$，周期从 $199$ 到 $35{,}000 > 128$）：** 在 $n = 512$ 时旋进未见过的角度区域，破坏查询与键的点积。
- **只缩放慢对：** 快对保持尺度 $1.0$（保留局部字节相位），只把慢对缩放 $128/512 = 0.25$。
:::

::: {.col .fig .big}
@fig:ch10-attn-pos-fast-slow-yarn
:::
:::
:::

::: {.slide title="只缩放慢对的零样本上下文扩展"}
[选择性插值]{.kicker}

保持 $6$ 个快对不动（`scale = 1.0`），*只*把 $10$ 个慢对乘以 $128/512 = 0.25$，就能把长度 $512$ 的困惑度从 $\approx 27$ 修到 $\approx 9$，而且**不更新任何一个模型权重**：

@!positional-information-extending-a-trained-model-s-context

::: {.d2l-note}
不加微调就把所有对统一缩放（`all pairs`），会在每一个上下文长度上毁掉局部的字节分辨率（困惑度 $\sim 40\text{--}41$，比二元语法还差），而只缩放慢对则会保留局部相位，只压缩分布外（out-of-distribution）的慢角度。
:::
:::

::: {.slide title="生产中的做法：YaRN 与 NTK 感知缩放"}
[长上下文语言模型工程]{.kicker}

现代的开放权重语言模型用两种紧密相关的频率缩放技术，把 RoPE 的上下文从 $4\text{K}$/$8\text{K}$ 扩展到 $128\text{K}+$：

- **NTK 感知的基数缩放：** 把 RoPE 的基数 $b = 10000$ 换成 $b' = b \cdot s^{d_h / (d_h - 2)}$，上下文扩展因子为 $s = L_{\textrm{new}} / L_{\textrm{train}}$。
  - 第 $m = 0$ 对保持频率 $\omega_0 = (b')^0 = 1$ 弧度/词元（局部分辨率得以保留）。
  - 最慢的一对 $m = (d_h - 2)/2$，其频率被 $(b'/b)^{(d_h-2)/d_h} = s$ 所除，从而把长了 $s$ 倍的上下文装进它训练过的角度弧。
- **YaRN（Peng 等人，2024）：** 快频率保持不变（$\text{scale} = 1$），慢频率做线性插值（$\text{scale} = 1/s$），中间频率用一段平滑过渡来混合，并施加一个 softmax 温度尺度，随后做一次简短的微调。
:::

::: {.slide title="概念检查：对称性、RoPE 与外推"}
[检查你的理解]{.kicker}

检验你对位置编码与上下文扩展的掌握：

1. **RoPE 中的相对角度：** 第 $m = 0$ 对每个词元旋转 $\omega_0 = 1\text{ rad/token}$。若查询与键在未旋转时的第 $0$ 对向量完全相同，当查询在 $i = 3$、键在 $j = 5$ 时，它们的第 $0$ 对向量之间相隔多大的角度？若 $i = 1{,}003$、$j = 1{,}005$ 呢？
2. **加性交叉项：** 在 $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$ 中，当我们把两个词元都平移 $+17$ 个位置（$i \mapsto i+17$，$j \mapsto j+17$）时，哪些项会改变？
3. **NTK 感知缩放的基数计算：** 要用 NTK 感知缩放，把宽度 $d_h = 64$ 的注意力头从 $4\text{K}$ 扩展到 $16\text{K}$ 个词元（$s = 4$），基数从 $b = 10{,}000$ 起，新基数 $b'$ 是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **两种情形都是 $2\text{ radians}$**（$(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$）。只有相对偏移 $j - i$ 影响角度和点积。
2. **内容–位置交叉项** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ 与 $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$（以及 $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$，除非 $\mathbf{A}$ 是由 $2 \times 2$ 缩放旋转组成的块对角矩阵）。
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**，它保持 $\omega_0 = 1$ 不变，同时把最慢的频率 $\omega_{31}$ 除以 $4$。
:::
:::

::: {.slide title="小结：注意力中的位置信息"}
[要点]{.kicker}

| 方案 | 注入规则 | 相对偏移不变？ | 范围内困惑度（$128$） | 外推困惑度（$512$） | 主要优势与局限 |
| :----- | :---------------- | :-------: | :-------: | :--------: | :--------------------- |
| **NoPE** | 仅因果掩码 $j \le i$ | 不适用 | $\approx 11.7$ | $\approx 11.8$ | 开销为零，但在浅模型中位置分辨率弱 |
| **可学习** | $\mathbf{x}_i + \mathbf{p}_i$（可训练的表） | 否 | $9.6$ | $20$–$25$ | 简单，范围内灵活；$\ge L_{\textrm{train}}$ 的行得到的梯度为零 |
| **正弦** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$（固定正弦） | 否（交叉项） | $\approx 9.7$ | $\approx 15.5$ | 无参数的计数器；加性交叉项在平移下失效 |
| **ALiBi** | $s_{ij} - m_h(i - j)$ | 是 | $\approx 10$ | **$9.9$** | 借助近因偏置得到平坦外推；会衰减远处的键 |
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **是（精确）** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | 范围内质量最好；$*$慢对 / YaRN 缩放可修复长上下文 |
:::
