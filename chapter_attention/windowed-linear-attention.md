# 窗口注意力与线性注意力（Windowed and Linear Attention）
:label:`sec_windowed-linear-attention`

融合计算核（kernel）（:numref:`sec_attention-at-scale`）消除了$O(n^2)$的中间得分（score）矩阵，然而其$\Theta(n^2 d)$浮点运算次数（FLOPs）与键值缓存（key–value cache, KV cache）仍随序列（sequence）长度$n$增长。不过，在处理一份100,000个词元（token）的文档时，大多数词元主要依赖局部上下文（context），只有偶尔的查找才需要长程检索。

有两种主要的架构策略，可以把注意力的计算代价降到$O(n)$：

1. **滑动窗口注意力（sliding-window attention）** :cite:`child2019generating,beltagy2020longformer`把每个查询（query）限制在它最近的$w$个键（key）上，把每层（layer）的工作量降到$O(nw)$，并把键值缓存限制在$w$个词元。
2. **线性注意力** :cite:`Katharopoulos.Vyas.Pappas.ea.2020`把softmax核（kernel）$\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$替换为可分解的核$\phi(\mathbf{q})^\top \phi(\mathbf{k})$，从而可以把键和值（value）累加进一个大小固定的$d_h \times d_v$循环状态矩阵。

这两种做法计算出来的函数都与稠密（dense）softmax注意力不同。本节分析滑动窗口如何以单跳（single-hop）可达范围换取分块（tile）的稀疏（sparse）性，推导线性注意力的并行形式、循环形式与组块（chunk）形式，并说明可分解的特征映射（feature map）为何缺少softmax的锐化温度（temperature）。

```{.python .input #windowed-linear-attention-windowed-and-linear-attention-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #windowed-linear-attention-windowed-and-linear-attention-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #windowed-linear-attention-windowed-and-linear-attention-2}
%%tab pytorch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
```

## 滑动窗口注意力

### 带状掩码（Band Mask）

在宽度为$w$的因果滑动窗口注意力中，查询$i$只有在$j \le i$且$i - j < w$时才关注键$j$。因果性与局部性的这一合取（conjunction），把由$n(n+1)/2$个活跃对组成的下三角，替换为至多$nw$个对的一条对角带：

```{.python .input #attention-at-scale-attention-through-a-window}
%%tab pytorch
def window_mask(n, w, device=None):
    """Causal band: query i may attend to keys i - w + 1, ..., i."""
    i = torch.arange(n, device=device)
    return d2l.causal_mask(n, device=device) & (i[:, None] - i[None, :] < w)
```

```{.python .input #attention-at-scale-attention-through-a-window}
%%tab jax
def window_mask(n, w):
    """Causal band: query i may attend to keys i - w + 1, ..., i."""
    i = jnp.arange(n)
    return d2l.causal_mask(n) & (i[:, None] - i[None, :] < w)
```

### 感受野随深度增长（Receptive Field Growth with Depth）
:label:`subsec_attn-receptive-field`

正如堆叠的卷积（convolution，:numref:`chap_cnn`）会随深度扩大感受野，把$L$个宽度为$w$的滑动窗口层叠起来后，信息每层可以向后传播$w - 1$步，从而得到理论感受野

$$1 + L(w - 1)$$

个词元。例如，Mistral 7B v0.1 :cite:`Jiang.Sablayrolles.Mensch.ea.2023`在$L = 32$层上使用$w = 4{,}096$，覆盖范围最多达到$131{,}041$个词元。然而，理论可达范围不同于直接检索：完整的自注意力（self-attention）能在单跳内连接任意两个词元，而窗口的堆叠要把一个事实传过距离$\Delta$，就需要跨层依次经过$\lceil \Delta / (w - 1) \rceil$跳。被中继的事实还会在每一跳被稀释。:numref:`fig_window-receptive-field`给出最小的情形：在均匀的窗口平均下（$w = 4$，$L = 4$），边界处$\Delta = 12$的词元沿着唯一一条四跳路径到达，注意力权重（attention weight）为$(1/4)^4 = 1/256$，而在单个全局（global）层中这一权重是$1/13$。

![堆叠的窗口对照单个全局层。左：四层宽度为$w = 4$的窗口层中，右上方的输出依赖于更早位置构成的一个锥，向后$\Delta = 12$个位置的输入沿着唯一一条四跳路径（蓝色）到达该输出，在均匀的注意力权重下权重为$(1/4)^4 = 1/256$。右：单个全局层用一跳连接同样两个位置，权重为$1/13$。](../img/mdl-attention-window-receptive-field.svg)
:label:`fig_window-receptive-field`

### 全局层

为了保住单跳的长程检索，同时保留局部窗口在内存与计算上的大部分节省，现代长上下文架构把$r$个窗口层与一个完整的（*全局*）注意力层交错。例如，Gemma 3对每个全局层使用$r = 5$个窗口层（$w = 1{,}024$）:cite:`Gemma.Team.2025`。因为窗口层在生成期间只缓存最近的$\min(n, w)$个键和值（:numref:`sec_kv-cache`），交错排列把键值缓存总量降到全部由全局层组成的堆叠的如下分数

$$
\frac{r \min(n, w) + n}{(r + 1)\, n} \;\xrightarrow{n \gg w}\; \frac{1}{r + 1}
$$

（$r = 5$、$w = 1{,}024$时，在$n = 8{,}192$处为$\approx 27\%$，渐近地为$1/6$）。

### 融合计算核中的分块

在稠密的$n \times n$矩阵乘法里套用`window_mask`（窗口掩码），仍然会算出全部$n^2$个得分。要达到$O(nw)$的时间与内存，实现必须只对活跃带求值，例如把查询分成大小为$w$的区块（block），并且只关注当前的键区块和紧邻的前一个键区块（得分合计$2nw$个）：

```{.python .input #attention-at-scale-a-linear-cost-implementation-1}
%%tab pytorch
def windowed_attention(Q, K, V, w):
    """Causal sliding-window attention in O(nw) time and memory."""
    n, d_h = Q.shape
    assert n % w == 0, 'blocks must tile the sequence exactly'
    Qb, Kb, Vb = (X.reshape(n // w, w, -1) for X in (Q, K, V))
    # Each query block attends to its own key block and the one before it
    prev = lambda X: torch.cat([torch.zeros_like(X[:1]), X[:-1]])
    Kb, Vb = torch.cat([prev(Kb), Kb], 1), torch.cat([prev(Vb), Vb], 1)
    i = torch.arange(w, device=Q.device)[:, None]      # Query in its block
    j = torch.arange(-w, w, device=Q.device)[None, :]  # Key offset from it
    first = torch.arange(n // w, device=Q.device)[:, None, None] == 0
    mask = (j <= i) & (i - j < w) & ~(first & (j < 0))  # No keys before 0
    scores = Qb @ Kb.transpose(-1, -2) / math.sqrt(d_h)
    return (d2l.masked_softmax(scores, mask) @ Vb).reshape(n, -1)
```

```{.python .input #attention-at-scale-a-linear-cost-implementation-1}
%%tab jax
def windowed_attention(Q, K, V, w):
    """Causal sliding-window attention in O(nw) time and memory."""
    n, d_h = Q.shape
    assert n % w == 0, 'blocks must tile the sequence exactly'
    Qb, Kb, Vb = (X.reshape(n // w, w, -1) for X in (Q, K, V))
    # Each query block attends to its own key block and the one before it
    prev = lambda X: jnp.concatenate([jnp.zeros_like(X[:1]), X[:-1]])
    Kb = jnp.concatenate([prev(Kb), Kb], 1)
    Vb = jnp.concatenate([prev(Vb), Vb], 1)
    i = jnp.arange(w)[:, None]                         # Query in its block
    j = jnp.arange(-w, w)[None, :]                     # Key offset from it
    first = jnp.arange(n // w)[:, None, None] == 0
    mask = (j <= i) & (i - j < w) & ~(first & (j < 0))  # No keys before 0
    scores = Qb @ Kb.swapaxes(-1, -2) / math.sqrt(d_h)
    return (d2l.masked_softmax(scores, mask) @ Vb).reshape(n, -1)
```

在FlashAttention或FlexAttention这类分块的GPU计算核中 :cite:`Dong.Feng.Guessous.ea.2025`，计算按$b \times b$的分块进行（FlexAttention中$b$默认为$128$），并且只有当一个分块的*全部*$b^2$个条目都被掩码排除时才跳过该分块。在$n = 2{,}048$且$b = w = 128$时，因果掩码（causal mask）访问$T^2$个分块中的$T(T+1)/2$个（$T = n/b = 16$时为$53.1\%$），而滑动窗口在每个分块行中只访问对角分块及其左邻（$2T - 1 = 31$个分块，即$12.1\%$；:numref:`fig_window-tiles`）：

```{.python .input #attention-at-scale-a-linear-cost-implementation-3}
%%tab pytorch
def tiles_visited(mask, b):
    """Fraction of b-by-b tiles of a mask that hold at least one True."""
    T = mask.shape[0] // b
    return mask.reshape(T, b, T, b).any(dim=(1, 3)).float().mean().item()

n, b, w = 2048, 128, 128
print(f'causal:  {tiles_visited(d2l.causal_mask(n), b):.1%} of tiles')
print(f'window:  {tiles_visited(window_mask(n, w), b):.1%} of tiles')
```

```{.python .input #attention-at-scale-a-linear-cost-implementation-3}
%%tab jax
def tiles_visited(mask, b):
    """Fraction of b-by-b tiles of a mask that hold at least one True."""
    T = mask.shape[0] // b
    return float(mask.reshape(T, b, T, b).any(axis=(1, 3)).mean())

n, b, w = 2048, 128, 128
print(f'causal:  {tiles_visited(d2l.causal_mask(n), b):.1%} of tiles')
print(f'window:  {tiles_visited(window_mask(n, w), b):.1%} of tiles')
```

![融合计算核所访问的分块，$T = 16$个分块行。实心条目是允许的得分，方块中较淡的剩余部分标出被掩码切到、但计算核仍必须访问的分块。因果掩码（左）访问$T(T+1)/2 = 136$个分块，并且只切到对角线上的那$16$个。宽度为$w = b$的窗口（右）在每一行访问对角分块及其左邻，共$2T - 1 = 31$个分块，并且它们每一个都被切到。](../img/mdl-attention-window-tiles.svg)
:label:`fig_window-tiles`

`windowed_attention`（窗口注意力）和框架自带的融合滑动窗口计算核都与稠密的带掩码定义一致，差别只在float32舍入之内：

:begin_tab:`pytorch`
融合计算核是带`create_block_mask`的`flex_attention`。
:end_tab:

:begin_tab:`jax`
融合计算核是`dot_product_attention`，并带有`local_window_size=(w - 1, 0)`。
:end_tab:

```{.python .input #attention-at-scale-a-linear-cost-implementation-2}
%%tab pytorch
n, w, d_h = 2048, 128, 64
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
reference = d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
                               window_mask(n, w, Q.device)) @ V
# create_block_mask evaluates the band at every position and records which
# tiles are empty, full or cut by it; compiled, the kernel skips the empty ones
band = lambda batch, head, q, k: (k <= q) & (q - k < w)
block_mask = create_block_mask(band, None, None, n, n, device=Q.device)
fused = torch.compile(flex_attention)(Q[None, None], K[None, None],
                                      V[None, None], block_mask=block_mask)
for name, O in (('blocked', windowed_attention(Q, K, V, w)),
                ('fused kernel', fused[0, 0])):
    print(f'{name:>12}: maximum deviation '
          f'{float((O - reference).abs().max()):.2e}')
```

```{.python .input #attention-at-scale-a-linear-cost-implementation-2}
%%tab jax
n, w, d_h = 2048, 128, 64
Q, K, V = (jax.random.normal(k, (n, d_h))
           for k in jax.random.split(d2l.get_key(), 3))
with jax.default_matmul_precision('highest'):
    reference = d2l.masked_softmax(Q @ K.T / math.sqrt(d_h),
                                   window_mask(n, w)) @ V
    # The window as an argument: w - 1 keys back, none ahead. The default
    # XLA implementation runs in float32; cuDNN's needs 16-bit inputs
    fused = jax.nn.dot_product_attention(
        Q[None, :, None], K[None, :, None], V[None, :, None],
        is_causal=True, local_window_size=(w - 1, 0))
    for name, O in (('blocked', windowed_attention(Q, K, V, w)),
                    ('fused kernel', fused[0, :, 0])):
        print(f'{name:>12}: maximum deviation '
              f'{float(jnp.abs(O - reference).max()):.2e}')
```

### 窗口计算核与稠密计算核的比较

在$T = n / 128$个分块行时，活跃因果分块与活跃窗口分块（$w = b = 128$）之比为$T(T + 1) / (2(2T - 1)) \approx T/4$，据此预测在$n = 32{,}768$（$T = 256$）处分块数理论上减少$64\times$。我们在同一个融合的bfloat16计算核里，对$n \in [512, 32{,}768]$（$H = 32$个注意力头（attention head），$d_h = 64$）的两种掩码做基准测试：

```{.python .input #attention-at-scale-the-price-of-attention-measured}
%%tab pytorch
flex = torch.compile(flex_attention)
w = b = 128  # Window width; tile size of the kernel
masks = {'dense causal': lambda batch, head, q, k: k <= q,
         f'window (w={w})': lambda batch, head, q, k: (k <= q) & (q - k < w)}
H, lengths = 32, [512, 1024, 2048, 4096, 8192, 16384, 32768]
times = {name: [] for name in masks}
for n in lengths:
    X = torch.randn(1, H, n, d_h, device=d2l.try_gpu(), dtype=torch.bfloat16)
    for name, rule in masks.items():
        block_mask = create_block_mask(rule, None, None, n, n, device=X.device)
        times[name].append(d2l.Benchmark(
            lambda: flex(X, X, X, block_mask=block_mask)).time * 1e3)
    T = n // b  # Rows of b x b tiles; causal T(T+1)/2, window 2T - 1
    dense, window = (t[-1] for t in times.values())
    print(f'n = {n:6,}: window {dense / window:4.1f}x faster, '
          f'tile count predicts {T * (T + 1) / 2 / (2 * T - 1):4.1f}x')
d2l.plot(lengths, list(times.values()), 'sequence length n', 'time (ms)',
         legend=list(times), xscale='log', yscale='log', figsize=(4.5, 3))
```

```{.python .input #attention-at-scale-the-price-of-attention-measured}
%%tab jax
# cuDNN takes (batch, length, heads, width); it skips the tiles outside the
# band only together with is_causal=True
w = b = 128  # Window width; tile size of the kernel
masks = {'dense causal': {},
         f'window (w={w})': {'local_window_size': (w - 1, 0)}}
kernels = {name: jax.jit(lambda X, kw=kw: jax.nn.dot_product_attention(
    X, X, X, is_causal=True, implementation='cudnn', **kw))
    for name, kw in masks.items()}
H, lengths = 32, [512, 1024, 2048, 4096, 8192, 16384, 32768]
times = {name: [] for name in masks}
for n in lengths:
    X = jax.random.normal(d2l.get_key(), (1, n, H, d_h), dtype=jnp.bfloat16)
    for name, f in kernels.items():
        times[name].append(d2l.Benchmark(lambda: f(X)).time * 1e3)
    T = n // b  # Rows of b x b tiles; causal T(T+1)/2, window 2T - 1
    dense, window = (t[-1] for t in times.values())
    print(f'n = {n:6,}: window {dense / window:4.1f}x faster, '
          f'tile count predicts {T * (T + 1) / 2 / (2 * T - 1):4.1f}x')
d2l.plot(lengths, list(times.values()), 'sequence length n', 'time (ms)',
         legend=list(times), xscale='log', yscale='log', figsize=(4.5, 3))
```

在$n \approx 2{,}048$之后，稠密因果的运行时间呈二次增长，窗口的运行时间呈线性增长，在$n = 32{,}768$处加速超过$30\times$。这相当于分块计数所预测的那$64\times$的一半到四分之三。该计数把每一个被访问的分块当成同样多的工作量，因此它是收益的上界，而不是对收益的估计。

:begin_tab:`pytorch`
在FlexAttention中，宽度为$b$的带上每一个被访问的分块都被掩码边界切开（:numref:`fig_window-tiles`），并要付出逐元素掩码的代价，而因果三角形内部的分块则不加掩码地运行。
:end_tab:

:begin_tab:`jax`
cuDNN并没有说明它如何为得分矩阵分块，因此这里的$b = 128$是我们的假设。
:end_tab:

## 线性注意力

### 得分的核化

*线性注意力* :cite:`Katharopoulos.Vyas.Pappas.ea.2020`并不限制哪些对被打分，而是用一个非负的逐元素特征映射$\phi: \mathbb{R}^{d_h} \to \mathbb{R}_+^{d_h}$，把指数相似度$\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$替换为可分解的核$K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$。由矩阵乘法的结合律（associativity），

$$
\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V}
= \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr),
$$

这样就避开了$n \times n$矩阵$\phi(\mathbf{Q})\phi(\mathbf{K})^\top$，改为使用一个$d_h \times d_v$的汇总矩阵。在因果掩码下（$s \le t$），把$\phi(\mathbf{q}_t)^\top$从分子与分母的求和中提出来，得到

$$
\begin{aligned}
\mathbf{o}_t^\top
&= \frac{\sum_{s \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)\,
        \mathbf{v}_s^\top}
       {\sum_{s \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}
= \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}
       {\phi(\mathbf{q}_t)^\top \mathbf{z}_t}, \\
\mathbf{S}_t &= \sum_{s \leq t} \phi(\mathbf{k}_s) \mathbf{v}_s^\top,
\qquad
\mathbf{z}_t = \sum_{s \leq t} \phi(\mathbf{k}_s).
\end{aligned}
$$
:eqlabel:`eq_linear-attn`

按照:citet:`Katharopoulos.Vyas.Pappas.ea.2020`，我们逐元素选取$\phi(x) = \mathrm{elu}(x) + 1 > 0$（在分母中放入一个很小的$\epsilon = 10^{-6}$，以防float32下溢）。前缀和$(\mathbf{S}_t, \mathbf{z}_t)$满足线性递推

$$
\begin{aligned}
\mathbf{S}_t &= \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\, \mathbf{v}_t^\top, \\
\mathbf{z}_t &= \mathbf{z}_{t-1} + \phi(\mathbf{k}_t),
\end{aligned}
$$
:eqlabel:`eq_linear-attn-recurrence`

于是因果注意力变成一个循环神经网络（recurrent neural network, RNN），其隐藏状态（hidden state）是一个$d_h \times d_v$的联想记忆（associative memory）矩阵，由外积（outer product）更新（即一个*快速权重编程器*（fast weight programmer），:cite:`Schlag.Irie.Schmidhuber.2021`）。我们可以用累积和（`cumsum`）并行地计算:eqref:`eq_linear-attn`，也可以以$O(d_h d_v)$的内存逐步循环计算：

```{.python .input #attention-at-scale-kernelizing-the-score-1}
%%tab pytorch
def phi(X):
    return F.elu(X) + 1

def linear_attention_parallel(Q, K, V, eps=1e-6):
    """Training form: all outputs at once via cumulative sums."""
    Qp, Kp = phi(Q), phi(K)
    S = torch.cumsum(Kp[:, :, None] * V[:, None, :], dim=0)  # (n, d_h, d_v)
    z = torch.cumsum(Kp, dim=0)                              # (n, d_h)
    den = (Qp * z).sum(-1, keepdim=True) + eps
    return (Qp[:, :, None] * S).sum(1) / den

def linear_attention_recurrent(Q, K, V, eps=1e-6):
    """Generation form: a (d_h, d_v) state, updated token by token."""
    Qp, Kp = phi(Q), phi(K)
    S = torch.zeros(Q.shape[-1], V.shape[-1], device=Q.device)
    z = torch.zeros(Q.shape[-1], device=Q.device)
    outputs = []
    for t in range(Q.shape[0]):
        S = S + Kp[t][:, None] * V[t][None, :]   # Outer-product write
        z = z + Kp[t]
        outputs.append(Qp[t] @ S / (Qp[t] @ z + eps))  # Query the memory
    return torch.stack(outputs)
```

```{.python .input #attention-at-scale-kernelizing-the-score-1}
%%tab jax
def phi(X):
    return jax.nn.elu(X) + 1

def linear_attention_parallel(Q, K, V, eps=1e-6):
    """Training form: all outputs at once via cumulative sums."""
    Qp, Kp = phi(Q), phi(K)
    S = jnp.cumsum(Kp[:, :, None] * V[:, None, :], axis=0)  # (n, d_h, d_v)
    z = jnp.cumsum(Kp, axis=0)                              # (n, d_h)
    den = (Qp * z).sum(-1, keepdims=True) + eps
    return (Qp[:, :, None] * S).sum(1) / den

def linear_attention_recurrent(Q, K, V, eps=1e-6):
    """Generation form: a (d_h, d_v) state, updated token by token."""
    Qp, Kp = phi(Q), phi(K)
    def step(carry, qkv):
        S, z = carry
        q, k, v = qkv
        S = S + k[:, None] * v[None, :]          # Outer-product write
        z = z + k
        return (S, z), q @ S / (q @ z + eps)     # Query the memory
    init = (jnp.zeros((Q.shape[-1], V.shape[-1])), jnp.zeros(Q.shape[-1]))
    _, outputs = jax.lax.scan(step, init, (Qp, Kp, V))
    return outputs
```

### 组块计算

在GPU上训练（training）时，把`linear_attention_parallel`（并行线性注意力）中全部$n$个中间矩阵$\mathbf{S}_t \in \mathbb{R}^{d_h \times d_v}$物化出来，会消耗$O(n d_h d_v)$内存（在$n = 16{,}384$、$d_h = d_v = 64$时，每个注意力头为256 MiB），而`linear_attention_recurrent`（循环线性注意力）执行$n$个顺序的向量步骤，未能充分利用GPU的矩阵核心（matrix core）。把序列划分成长度为$c$的组块 :cite:`Yang.Wang.Shen.ea.2024`，则把两者结合起来：对于从$t_0$开始、组块前状态为$(\mathbf{S}, \mathbf{z})$的一个组块，

$$
\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}
  + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\,
    \mathbf{v}_s^\top}
  {\phi(\mathbf{q}_t)^\top \mathbf{z}
  + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)},
$$
:eqlabel:`eq_linear-attn-chunked`

因此组块内注意力（$c \times c$）与组块间的状态传播都使用稠密矩阵乘法，浮点运算次数为$O(nc(d_h + d_v) + n d_h d_v)$，并且只存储$n/c$个组块状态：

```{.python .input #attention-at-scale-chunked-computation-1}
%%tab pytorch
def linear_attention_chunked(Q, K, V, c=64, eps=1e-6):
    """Training form in chunks: quadratic within, recurrent across."""
    n, d_h = Q.shape
    assert n % c == 0, 'chunks must tile the sequence exactly'
    Qp, Kp = phi(Q).reshape(n // c, c, d_h), phi(K).reshape(n // c, c, d_h)
    Vc = V.reshape(n // c, c, -1)
    # The state each chunk starts from: sums over all earlier chunks
    S = torch.cumsum(Kp.transpose(-1, -2) @ Vc, dim=0)   # (n/c, d_h, d_v)
    z = torch.cumsum(Kp.sum(1), dim=0)                   # (n/c, d_h)
    S = torch.cat([torch.zeros_like(S[:1]), S[:-1]])
    z = torch.cat([torch.zeros_like(z[:1]), z[:-1]])
    A = torch.tril(Qp @ Kp.transpose(-1, -2))            # (n/c, c, c)
    num = Qp @ S + A @ Vc                                # Past + this chunk
    den = Qp @ z[..., None] + A.sum(-1, keepdim=True) + eps
    return (num / den).reshape(n, -1)
```

```{.python .input #attention-at-scale-chunked-computation-1}
%%tab jax
def linear_attention_chunked(Q, K, V, c=64, eps=1e-6):
    """Training form in chunks: quadratic within, recurrent across."""
    n, d_h = Q.shape
    assert n % c == 0, 'chunks must tile the sequence exactly'
    Qp, Kp = phi(Q).reshape(n // c, c, d_h), phi(K).reshape(n // c, c, d_h)
    Vc = V.reshape(n // c, c, -1)
    # The state each chunk starts from: sums over all earlier chunks
    S = jnp.cumsum(Kp.swapaxes(-1, -2) @ Vc, axis=0)     # (n/c, d_h, d_v)
    z = jnp.cumsum(Kp.sum(1), axis=0)                    # (n/c, d_h)
    S = jnp.concatenate([jnp.zeros_like(S[:1]), S[:-1]])
    z = jnp.concatenate([jnp.zeros_like(z[:1]), z[:-1]])
    A = jnp.tril(Qp @ Kp.swapaxes(-1, -2))               # (n/c, c, c)
    num = Qp @ S + A @ Vc                                # Past + this chunk
    den = Qp @ z[..., None] + A.sum(-1, keepdims=True) + eps
    return (num / den).reshape(n, -1)
```

三种形式算出的输出完全相同，差别只在float32舍入，而且循环状态每个注意力头恒定占用16 KiB（$64 \times 64 + 64$个浮点数），与序列长度无关：

```{.python .input #attention-at-scale-kernelizing-the-score-2}
%%tab pytorch
n = 512
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
recurrent = linear_attention_recurrent(Q, K, V)
for name, f in (('parallel', linear_attention_parallel),
                ('chunked', linear_attention_chunked)):
    err = (f(Q, K, V) - recurrent).abs().max()
    print(f'{name:>8}: maximum deviation {float(err):.2e}')
print(f'recurrent state: {d_h}x{d_h} + {d_h} floats '
      f'= {(d_h * d_h + d_h) * 4 / 1024:.0f} KiB at any sequence length')
```

```{.python .input #attention-at-scale-kernelizing-the-score-2}
%%tab jax
n = 512
Q, K, V = (jax.random.normal(k, (n, d_h))
           for k in jax.random.split(d2l.get_key(), 3))
with jax.default_matmul_precision('highest'):
    recurrent = linear_attention_recurrent(Q, K, V)
    for name, f in (('parallel', linear_attention_parallel),
                    ('chunked', linear_attention_chunked)):
        err = jnp.abs(f(Q, K, V) - recurrent).max()
        print(f'{name:>8}: maximum deviation {float(err):.2e}')
print(f'recurrent state: {d_h}x{d_h} + {d_h} floats '
      f'= {(d_h * d_h + d_h) * 4 / 1024:.0f} KiB at any sequence length')
```

### 容量与锐度（Capacity and Sharpness）

把任意多个键值对（key–value pair）压缩进一个$d_h \times d_v$的状态矩阵，会带来两项根本的代价：

1. **有限的联想容量：**因为$\phi(\mathbf{k}_s) \in \mathbb{R}_+^{d_h}$是非负的，查询要在没有串扰（cross-talk）的情况下分离出单独一个已存储的值，只有当键的特征向量近乎正交、支撑（support）近乎不相交时才可能，这就把精确检索限制在至多$d_h$个键。
2. **缺少温度锐化：**在softmax注意力中，把查询乘以$\beta > 1$会把得分之差指数放大（$e^{\beta \Delta}$），当$\beta \to \infty$时分布趋向独热（one-hot）查找。在$\phi(x) = \mathrm{elu}(x) + 1$的线性注意力中，用很大的$\beta$缩放$\mathbf{q}$会得到$\phi(\beta \mathbf{q}) \approx \beta\, \mathrm{relu}(\mathbf{q})$，于是缩放因子$\beta$在分子与分母之间消去（练习 :exref:`ex_attention-at-scale-feature-map`）：

```{.python .input #windowed-linear-attention-sharpening}
%%tab pytorch
Q = torch.randn(1000, d_h, device=d2l.try_gpu())
K = torch.randn(8, d_h, device=d2l.try_gpu())
for beta in (1, 4, 16):  # Scale the queries up; 8 keys: uniform is 0.125
    soft = torch.softmax(beta * Q @ K.T / math.sqrt(d_h), dim=-1)
    lin = phi(beta * Q) @ phi(K).T
    lin = lin / lin.sum(-1, keepdim=True)
    print(f'queries x{beta:<2}: mean largest weight, softmax '
          f'{soft.amax(-1).mean():.2f}, elu+1 {lin.amax(-1).mean():.2f}')
```

```{.python .input #windowed-linear-attention-sharpening}
%%tab jax
kq, kk = jax.random.split(d2l.get_key())
Q, K = jax.random.normal(kq, (1000, d_h)), jax.random.normal(kk, (8, d_h))
for beta in (1, 4, 16):  # Scale the queries up; 8 keys: uniform is 0.125
    soft = jax.nn.softmax(beta * Q @ K.T / math.sqrt(d_h), axis=-1)
    lin = phi(beta * Q) @ phi(K).T
    lin = lin / lin.sum(-1, keepdims=True)
    print(f'queries x{beta:<2}: mean largest weight, softmax '
          f'{soft.max(-1).mean():.2f}, elu+1 {lin.max(-1).mean():.2f}')
```

### 各机制下的召回（Recall Under Each Mechanism）

这两项限制，以及窗口的限制，都会出现在我们所能提出的最简单查找里。我们存储$N$个宽度为$d_h = 64$的随机键值对，用其中一个已存储的键来查询，并且当输出与正确值的内积（inner product）大于它与任何其他已存储值的内积时，记为一次命中。有四种机制回答这个查询：稠密softmax注意力；只看得到最后$w = 16$个对的窗口；使用elu+1特征映射的线性注意力；以及*外积状态*$\mathbf{q}^\top \sum_i \mathbf{k}_i \mathbf{v}_i^\top$，也就是使用恒等特征映射、并且没有归一化（normalization）因子的线性注意力。最后一种把特征映射放到一边，因而它单独展示一个$d_h \times d_v$状态本身的容量：

```{.python .input #windowed-linear-attention-recall-under-each-mechanism}
%%tab pytorch
def recall(N, w=16, trials=1000):
    """Look up one of N stored pairs by its key; fraction of hits per rule."""
    K, V = (torch.randn(trials, N, d_h, device=d2l.try_gpu())
            for _ in range(2))
    target = torch.randint(0, N, (trials,), device=K.device)
    rows = torch.arange(trials, device=K.device)
    q = K[rows, target][:, None]                       # (trials, 1, d_h)
    scores = q @ K.transpose(1, 2) / math.sqrt(d_h)    # (trials, 1, N)
    recent = torch.arange(N, device=K.device) >= N - w  # The last w pairs
    lin = phi(q) @ phi(K).transpose(1, 2)
    outputs = {'softmax': torch.softmax(scores, -1) @ V,
               f'window (w={w})': d2l.masked_softmax(scores, recent) @ V,
               'elu+1': lin / lin.sum(-1, keepdim=True) @ V,
               'outer-product state': q @ (K.transpose(1, 2) @ V)}
    # A hit: of the N stored values, the target is nearest to the output
    return {name: float(((O @ V.transpose(1, 2)).argmax(-1)[:, 0] == target)
                        .float().mean()) for name, O in outputs.items()}

for N in (16, 64, 256, 1024):
    print(f'N = {N:4}: ' + ', '.join(f'{name} {hit:.2f}'
                                     for name, hit in recall(N).items()))
```

```{.python .input #windowed-linear-attention-recall-under-each-mechanism}
%%tab jax
def recall(N, w=16, trials=1000):
    """Look up one of N stored pairs by its key; fraction of hits per rule."""
    key_K, key_V, key_t = jax.random.split(d2l.get_key(), 3)
    K, V = (jax.random.normal(k, (trials, N, d_h)) for k in (key_K, key_V))
    target = jax.random.randint(key_t, (trials,), 0, N)
    q = K[jnp.arange(trials), target][:, None]         # (trials, 1, d_h)
    scores = q @ K.swapaxes(1, 2) / math.sqrt(d_h)     # (trials, 1, N)
    recent = jnp.arange(N) >= N - w                    # The last w pairs
    lin = phi(q) @ phi(K).swapaxes(1, 2)
    outputs = {'softmax': jax.nn.softmax(scores, axis=-1) @ V,
               f'window (w={w})': d2l.masked_softmax(scores, recent) @ V,
               'elu+1': lin / lin.sum(-1, keepdims=True) @ V,
               'outer-product state': q @ (K.swapaxes(1, 2) @ V)}
    # A hit: of the N stored values, the target is nearest to the output
    return {name: float(((O @ V.swapaxes(1, 2)).argmax(-1)[:, 0] == target)
                        .mean()) for name, O in outputs.items()}

for N in (16, 64, 256, 1024):
    print(f'N = {N:4}: ' + ', '.join(f'{name} {hit:.2f}'
                                     for name, hit in recall(N).items()))
```

softmax注意力在每一个$N$都能找到这一对。窗口只有当这一对位于最后的$w$个之中时才找得到，因此它的召回大约是$w/N$：在$N = 16$时完全召回，在$N = 64$时为四分之一，在$N = 1{,}024$时只有几个百分点。更突出的是elu+1线性注意力，它甚至在$N = 16$时就失败了，而此时状态的行数是待存储对的数量的四倍。它的权重无法锐化，所以输出接近全部已存储值的平均，正确的那个几乎显不出来。

外积状态好得多，而且它把容量限制展示得很清楚。对于查询$\mathbf{q} = \mathbf{k}_j$，其输出是$\|\mathbf{k}_j\|^2\, \mathbf{v}_j \approx d_h \mathbf{v}_j$，再加上来自其他对的串扰$\sum_{i \ne j} (\mathbf{k}_j^\top \mathbf{k}_i)\, \mathbf{v}_i$。每个串扰系数的大小约为$\sqrt{d_h}$，因此噪声相对于信号约为$\sqrt{(N - 1)/d_h}$。召回在$N \approx d_h$之前近乎完全，在$N = 4 d_h$时降到大约三分之二，在$N = 16 d_h$时已经崩溃。softmax注意力保留全部$N$个对，并且在每一个$N$都能召回；大小固定的状态只有当$N$停留在其宽度附近时才能召回。

## 机制的选择

* **精确的融合注意力**是短到中等长度上下文的默认选择，它以$O(n)$的工作内存提供精确的单跳检索。
* **交错的滑动窗口层与全局层**是长上下文Transformer的标准做法（例如Gemma 3），它削减局部层上的键值缓存内存和分块浮点运算次数，同时在周期性的全局层上保留单跳的全局路由（routing）。
* **线性注意力**需要数据相关（data-dependent）的衰减门（decay gate），这样旧条目才可以被遗忘（见练习 :exref:`ex_attention-at-scale-decaying-state`与:numref:`chap_modern_rnn`），并且要与完整的softmax层做混合（hybrid）交错（例如MiniMax-01，:cite:`MiniMax.2025`），才能处理精确的联想召回 :cite:`Arora.Eyuboglu.Zhang.ea.2024,Yang.Wang.Shen.ea.2024`。

## 小结

滑动窗口注意力把每个查询限制在最近的$w$个键上，把运算量降到$O(nw)$、把缓存内存降到$O(w)$，同时把有效感受野扩大到跨$L$层的$1 + L(w - 1)$个词元；现代长上下文模型把这些局部层与周期性的全局注意力层交错，以保留单跳检索。在GPU上，分块计算核通过跳过被完全掩码的$b \times b$得分分块来实现这一加速，剩下的代价是边界掩码的开销。线性注意力则走代数路线，用可分解的相似核$\phi(\mathbf{q})^\top \phi(\mathbf{k})$替换指数得分，把因果注意力折叠成固定$d_h \times d_v$矩阵状态上的$O(n)$递推，并且可以按组块并行训练。因为带有非负特征的固定大小状态，既不能靠缩放查询来锐化权重，也不能在没有串扰的情况下存储超过$O(d_h)$个正交键，实用的线性注意力架构会加入数据相关的衰减门和混合的softmax层。

## 练习

1. [code] **融合计算核的分块。**融合计算核在$b \times b$的得分分块上工作，并且只有当掩码把整个分块都排除时才跳过它。令$T = n/b$。
    1. 证明因果掩码留下$T^2$个分块中的$T(T+1)/2$个，并且对于整数$k < T$，宽度$w = kb$的窗口留下$T(k + 1) - k(k + 1)/2$个。用`tiles_visited`（被访问的分块数）检验这两个计数。当$w$不是$b$的倍数时，这个计数如何变化？
    1. 若干文档被打包进一条$n = 2048$个词元的序列，掩码把因果性与“同一文档”结合起来，如同:numref:`sec_attention-scoring-functions`中的掩码。用$b = 128$的`tiles_visited`，把四份各512个词元的文档，与长度分别为1,000、600、300和148个词元的文档作比较。解释为什么边界没有落在分块边界上的文档会花费更多分块。

1. [code] **特征映射。**`phi`中的特征映射$\phi(x) = \mathrm{elu}(x) + 1$只是众多选择之一。把它与$\phi(x) = \mathrm{relu}(x)$和$\phi(x) = \exp(x)$比较，二者都逐元素作用在$n = 512$个、宽度为`d_h`的随机查询和键上。
    1. 对每一种映射，计算因果线性注意力的权重矩阵，其条目为
       $$\frac{\phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_s)}{\sum_{s' \leq t} \phi(\mathbf{q}_t)^\top \phi(\mathbf{k}_{s'})}, \qquad s \leq t,$$
       并测量它与因果softmax权重矩阵`d2l.masked_softmax(Q @ K.T / math.sqrt(d_h), d2l.causal_mask(n))`的最大绝对差，以及它各行的平均熵（entropy）。
    1. 在$\mathbf{q}_t$与键$\mathbf{k}_1, \ldots, \mathbf{k}_t$的什么条件下，ReLU映射会产生一个未定义的行？当所有条目都是独立的标准正态时，推导第$t$行发生这一事件的概率，并在宽度$64$与宽度$4$下对$t = 1$求值。
    1. 本节把查询缩放为$\beta \in \{1, 4, 16\}$并观察最大的权重。对ReLU映射和指数映射做同样的事，改为测量平均行熵。对这三种映射分别推导归一化权重在$\beta \to \infty$时的极限，并解释为什么在softmax变成独热的地方，它们没有一个会变成独热。
   :exlabel:`ex_attention-at-scale-feature-map`

1. **一个精确的特征映射。** ● softmax核$K(\mathbf{q}, \mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k} / \sqrt{d_h})$同样可以分解，但只有用无穷多个特征时才行。
    1. 把$K$展开成它的泰勒（Taylor）级数，并证明$p$次项等于$\phi_p(\mathbf{q})^\top \phi_p(\mathbf{k})$，其中特征映射$\phi_p$的维数为$d_h^p$，由其自变量的$p$重张量积（tensor product）构成。
    1. 在2次之后截断该级数。证明截断后的核对每一对$\mathbf{q}$和$\mathbf{k}$都为正，因此:eqref:`eq_linear-attn`的归一化因子不可能为零，并给出把$\phi_0$、$\phi_1$和$\phi_2$拼接起来的特征映射的维数。对于$d_h = 64$且值的宽度为$64$，计算单精度下状态$(\mathbf{S}, \mathbf{z})$的大小，以及一个softmax注意力头的键值缓存达到同一大小时的长度$n$。Based的特征映射就是这样一种截断 :cite:`Arora.Eyuboglu.Zhang.ea.2024`。
    1. 已知条目为$K(\mathbf{x}_i, \mathbf{x}_j)$的$n \times n$矩阵，对互不相同的$\mathbf{x}_1, \ldots, \mathbf{x}_n$是正定（positive definite）的。证明当查询与键重合时，任何维数$D < n$的特征映射都不能在这些点上精确复现$K$。

1. [code] **一个衰减状态。** ● 给:eqref:`eq_linear-attn-recurrence`的状态一个标量衰减$\gamma \in (0, 1)$，
   $$\mathbf{S}_t = \gamma\, \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top, \qquad \mathbf{z}_t = \gamma\, \mathbf{z}_{t-1} + \phi(\mathbf{k}_t).$$
    1. 证明并行形式现在把位置$s$对$t$处输出的贡献乘以权重$\gamma^{t-s}$，并通过用$\gamma$的幂重新缩放`linear_attention_parallel`的累积和来实现它。
    1. 把衰减加到`linear_attention_recurrent`上，并验证两种形式在$n = 512$且$\gamma = 0.99$时彼此一致。
    1. 这种重新缩放在累积和之前把位置$s$乘以$\gamma^{-s}$。在$\gamma = 0.9$和$\gamma = 0.5$时，对哪个$n$这会溢出单精度？
    1. 把衰减加到`linear_attention_chunked`（组块线性注意力）上：相对每个位置所在组块的起点重新缩放该位置，并用带衰减的递推把状态从一个组块带到下一个组块。证明不会出现大于$\gamma^{-c}$的因子，对$\gamma = 0.5$、$n = 512$和$c = 64$运行该结果，并与循环形式比较。
    1. 计算权重$\gamma^{t-s}$降到$0.01$以下时的滞后，其中$\gamma = 0.99$。有一项任务需要召回$2000$个位置之前的一个词元，而中间的词元都是填充。解释为什么没有任何固定的$\gamma$能同时服务那个词元和这些填充，以及由每个词元自身的输入算出的衰减可以改做什么。
   :exlabel:`ex_attention-at-scale-decaying-state`

[讨论](https://d2l.discourse.group/t/36882)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.6]{.kicker}

窗口注意力、稀疏注意力与线性注意力<br>**滑动窗口掩码 · 多跳感受野 · 分块稀疏性 · 核化的线性注意力 · 循环形式与组块形式**
:::
:::

::: {.slide title="融合的精确注意力为何仍要花费O(n²)时间"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- FlashAttention消除了高带宽显存（high-bandwidth memory, HBM）中的$O(n^2)$得分矩阵，但在$n = 32{,}768$（$b = 128$的$T = 256$个分块行）时，它仍然访问$T(T+1)/2 = \mathbf{32{,}896}$个分块，并缓存全部$32{,}768$个键值词元。
- 要把运算量降到$\Theta(n^2 d)$以下并限制生成时的内存，我们必须或者**给更少的对打分**（窗口：$511$个分块），或者**分解相似核**（线性注意力：$d_h \times d_v$状态）。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-tile-wall
:::
:::
:::

::: {.slide title="通向O(n)注意力的两条架构路线"}
[设计权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **路线1——滑动窗口注意力：**把每个查询$i$限制在它最近的$w$个键上（$i - w < j \le i$），以$O(nw)$的代价在局部保留精确的softmax锐度。
- **路线2——线性注意力：**用非负特征映射的乘积$\phi(\mathbf{q})^\top\phi(\mathbf{k})$替换$\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，把过去的全部键和值塌缩进一个固定的$d_h \times d_v$状态矩阵。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-two-routes
:::
:::
:::

::: {.slide title="滑动窗口注意力：因果带状掩码"}
[局部注意力]{.kicker}

宽度为$w$的因果滑动窗口允许查询$i$关注键$j$，当且仅当$j \le i$（因果性）且$i - j < w$（局部性）：

@attention-at-scale-attention-through-a-window

- **布尔合取：**`window_mask(n, w)`是`d2l.causal_mask(n)`与偏移约束`i[:, None] - i[None, :] < w`的逻辑与（`&`）。
- **线性的对计数：**因果三角形保留$n(n+1)/2$个活跃对，而滑动带至多保留$nw$个对（在$n = 32{,}768, w = 128$时为$\approx 4.2 \times 10^6$，相比$5.4 \times 10^8$）。
:::

::: {.slide title="堆叠窗口层上感受野的增长"}
[多跳传播]{.kicker}

::: {.cols .vc}
::: {.col}
- 把$L$个宽度为$w$的滑动窗口层叠起来，每层最多向后走$w - 1$个位置：
  $$\textrm{Receptive Field}(L, w) = 1 + L(w - 1)$$
- **理论可达范围与有效衰减：**到达距离$\Delta$需要跨层$\lceil \Delta / (w - 1) \rceil$跳；在均匀的窗口权重下（$w = 4, L = 4$），边界词元$\Delta = 12$到达时的权重为$(1/4)^4 = 1/256$。
:::

::: {.col .fig}
@fig:ch10-attn-win-receptive-field
:::
:::
:::

::: {.slide title="交错窗口注意力层与全局注意力层"}
[混合的长上下文架构]{.kicker}

::: {.cols .vc}
::: {.col}
- 现代长上下文Transformer把$r$个窗口层与$1$个完整的全局层交错：
  $$\frac{\textrm{Hybrid Cache}}{\textrm{All-Global Cache}} = \frac{r \min(n, w) + n}{(r + 1)\,n} \;\xrightarrow{\;n \gg w\;}\; \frac{1}{r + 1}$$
- **Gemma 3（$r = 5, w = 1{,}024$）：**在$n = 128\text{K}$时把键值缓存缩到**$17.3\%$**，同时保证每第6层都有一条1跳的全局注意力路径。
:::

::: {.col .fig}
@fig:ch10-attn-win-hybrid-schedule
:::
:::
:::

::: {.slide title="用分块的带状求值实现O(nw)代价"}
[区块实现]{.kicker}

把`window_mask(n, w)`送进稠密的$n \times n$矩阵乘积，仍然会计算全部$n^2$个得分。要真正以$O(nw)$的时间和内存运行，`windowed_attention`把查询切成大小为$w$的区块，并且每个区块只对自己的键区块和前一个键区块打分（$2nw$个得分）：

@attention-at-scale-a-linear-cost-implementation-1
:::

::: {.slide title="融合计算核如何利用区块掩码的分块稀疏性"}
[硬件上的分块跳过]{.kicker}

::: {.cols .vc}
::: {.col}
- 分块的GPU计算核（FlashAttention、flex-attention风格的计算核、cuDNN）把$n \times n$得分矩阵划分成$b \times b$的分块（通常$b = 128$），并且**只有当一个分块的全部$b^2$个条目都被掩码排除时**才跳过它。
- 在$n = 2{,}048$且$b = w = 128$（$T = n/b = 16$个分块行）时：
  - **因果掩码：**访问$256$个分块中的$T(T+1)/2 = 136$个（**$53.1\%$**）。
  - **滑动窗口（$w = 128$）：**每行只访问对角分块及其紧邻的左邻：$2T - 1 = 31$个分块（**$12.1\%$**）。
:::

::: {.col .fig}
@!attention-at-scale-a-linear-cost-implementation-3

@!attention-at-scale-a-linear-cost-implementation-2
:::
:::
:::

::: {.slide title="窗口计算核与稠密因果计算核的基准测试" layout="tight"}
[直至32K的墙上时钟缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们在同一个编译好的`bfloat16`融合计算核（$H = 32, d_h = 64$）里，对从$n = 512$到$n = 32{,}768$的稠密因果注意力与滑动窗口（$w = 128$）注意力计时：
- **线性斜率与二次斜率：**在$n = 2{,}048$以上，$n$每加倍一次，稠密运行时间变为四倍，而窗口运行时间线性增长（每次加倍为$2\times$）。
- **在$32\text{K}$处加速$> 30\times$：**这是$64.4\times$分块比的一半到四分之三。分块计数把每一个被访问的分块当成同样的工作量，因此它是收益的上界。

@!attention-at-scale-the-price-of-attention-measured[out=1]
:::

::: {.col .fig .narrow}
@!attention-at-scale-the-price-of-attention-measured[out=2]
:::
:::
:::

::: {.slide title="线性注意力：分解相似核"}
[分解后的核]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性注意力**（Katharopoulos等人，2020）用$K(\mathbf{q}, \mathbf{k}) = \phi(\mathbf{q})^\top \phi(\mathbf{k})$替换$\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h})$，其中$\phi(x) = \mathrm{elu}(x) + 1 > 0$：
  $$\bigl(\phi(\mathbf{Q})\,\phi(\mathbf{K})^\top\bigr)\,\mathbf{V} \;=\; \phi(\mathbf{Q})\,\bigl(\phi(\mathbf{K})^\top \mathbf{V}\bigr)$$
- **结合律技巧：**先计算$\phi(\mathbf{K})^\top \mathbf{V} \in \mathbb{R}^{d_h \times d_v}$，把代价从$\Theta(n^2 d_h)$降到**$\Theta(n d_h d_v)$**，并且始终不形成$n \times n$矩阵。
:::

::: {.col .fig}
@fig:ch10-attn-win-associativity
:::
:::
:::

::: {.slide title="作为快速权重循环神经网络的因果线性注意力"}
[循环的矩阵状态]{.kicker}

::: {.cols .vc}
::: {.col}
- 在因果掩码下（$s \le t$），把$\phi(\mathbf{q}_t)^\top$从求和中提出来，因果线性注意力就变成一条精确的递推：
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}, \qquad \mathbf{S}_t = \mathbf{S}_{t-1} + \phi(\mathbf{k}_t)\,\mathbf{v}_t^\top$$
- **恒定的生成状态：**$(\mathbf{S}_t, \mathbf{z}_t)$的大小固定为$d_h d_v + d_h$（在$d_h = d_v = 64$的`float32`中为$16.25\text{ KiB}$），对任何序列长度$n$都一样。
:::

::: {.col .fig}
@fig:ch10-attn-win-fast-weight-rnn
:::
:::
:::

::: {.slide title="代码中的并行与循环线性注意力"}
[两种等价的求值]{.kicker}

因为状态递推$\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$是一个前缀和，我们可以用`cumsum`并行求值，也可以逐步顺序求值。并行（训练）形式：

@-attention-at-scale-kernelizing-the-score-1[1-10]
:::

::: {.slide title="代码中的并行与循环线性注意力（续）"}
[两种等价的求值]{.kicker}

循环（生成）形式携带一个$(d_h, d_v)$状态，并逐词元更新它：

@-attention-at-scale-kernelizing-the-score-1[12-]
:::

::: {.slide title="组块线性注意力：适合硬件的训练"}
[按组块的并行形式]{.kicker}

::: {.cols .vc}
::: {.col}
- **组块分解（Yang等人，2024）：**把序列分成$n/c$个长度为$c$的组块（$c = 64$）；对于从$t_0$开始、组块前状态为$(\mathbf{S}, \mathbf{z})$的组块：
  $$\mathbf{o}_t^\top = \frac{\phi(\mathbf{q}_t)^\top \mathbf{S} + \sum_{t_0 \le s \le t} \big(\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s)\big)\,\mathbf{v}_s^\top}{\phi(\mathbf{q}_t)^\top \mathbf{z} + \sum_{t_0 \le s \le t} \phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_s) + \epsilon}$$
- 把组块间项（$\mathbf{Q}_p \mathbf{S}$）和组块内项（$\mathrm{tril}(\mathbf{Q}_p \mathbf{K}_p^\top)\mathbf{V}_c$）都作为稠密的张量核心（Tensor Core）通用矩阵乘（GEMM）来运行，同时只存储$n/c$个组块状态。
:::

::: {.col .fig}
@fig:ch10-attn-win-chunked-gemm
:::
:::
:::

::: {.slide title="实现并验证组块线性注意力"}
[组块代码与等价性]{.kicker}

`linear_attention_chunked`与另外两种形式在`float32`精度下一致（$\sim 10^{-7}$）：

@attention-at-scale-chunked-computation-1

@!attention-at-scale-kernelizing-the-score-2
:::

::: {.slide title="线性注意力三种执行模式的对比"}
[系统比较]{.kicker}

::: {.cols .vc}
::: {.col}
- **并行（`cumsum`）：**把全部$n$个状态矩阵物化出来（在$n = 16\text{K}$时为$256\text{ MiB}$）；只对较短的调试序列有用。
- **循环步进：**状态恒为$16\text{ KiB}$（每步$O(1)$）；最适合逐词元生成。
- **组块（$c = 64$）：**把张量核心通用矩阵乘与缩小$64\times$的状态内存结合起来，用于快速的并行训练和预填充（prefill）。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-three-modes
:::
:::
:::

::: {.slide title="线性注意力的极限：容量与锐度"}
[根本限制]{.kicker}

用有限的特征映射$\phi$，把键值对的无界历史压缩进固定的$d_h \times d_v$矩阵，会带来两项根本的检索惩罚：

::: {.cols .vc}
::: {.col}
- **1. 有限的正交容量（至多$d_h$个键）：**因为$\mathbf{S}_t = \sum_{s \le t} \phi(\mathbf{k}_s)\mathbf{v}_s^\top$是在$\mathbb{R}^{d_h \times d_v}$里对外积求和，要不带串扰地取回$\mathbf{v}_s$，就需要$\phi(\mathbf{q}_t)$与所有$s' \neq s$的$\phi(\mathbf{k}_{s'})$正交，而这至多对$d_h$个键是可能的。
- **2. 没有温度锐化：**在softmax中，缩放$\mathbf{q} \mapsto \beta \mathbf{q}$会把得分差距指数放大（$e^{\beta\Delta} \to \infty$），从而收敛到独热查找。对于$\phi(x) = \mathrm{elu}(x) + 1$，很大的$\beta$给出$\phi(\beta \mathbf{q}) \approx \beta\,\mathrm{relu}(\mathbf{q})$，而$\beta$**在分子与分母之间消去**。
:::

::: {.col .fig}
@!windowed-linear-attention-sharpening
:::
:::
:::

::: {.slide title="工程指南：选择一种注意力机制"}
[架构决策指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **短或中等上下文（$n \le 32\text{K}$）：**精确的融合FlashAttention（时间$\Theta(n^2 d)$，完整的1跳召回）。
- **长上下文（$n = 128\text{K}\text{--}1\text{M}$）：**交错的滑动窗口加上周期性的全局层（例如Gemma 3的$5{:}1$排布把键值缓存降到$17\%$）。
- **恒定状态的流式处理：**带有依赖输入的衰减门$\gamma_t$的门控线性注意力（gated linear attention）或现代循环神经网络，再加上混合的softmax层。
:::

::: {.col .fig .big}
@fig:ch10-attn-win-decision-guide
:::
:::
:::

::: {.slide title="概念检查：分块、缓存与线性核"}
[检查你的理解]{.kicker}

1. **小于分块的窗口宽度：**在序列长度$n = 2{,}048$（$T = 16$个分块行）、分块大小$b = 128$的融合计算核中，宽度$w = 128$的因果窗口访问$2T - 1 = 31$个分块。如果把窗口缩小到$w = 32$，计算核会访问多少个$128 \times 128$的分块？
2. **ReLU特征映射的缩放：**如果在线性注意力中使用$\phi(x) = \mathrm{relu}(x)$，并把查询向量$\mathbf{q}_t$乘以$\beta = 16$（假设$\phi(\mathbf{q}_t)^\top \mathbf{z}_t > 0$），注意力权重会改变多少？
3. **二次泰勒特征映射（Based）：**把$\exp(\mathbf{q}^\top\mathbf{k}/\sqrt{d_h}) \approx 1 + \frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_h}} + \frac{(\mathbf{q}^\top\mathbf{k})^2}{2d_h}$展开后，可以分解成维数$D = 1 + d_h + d_h^2$的特征映射。对于$d_h = 64$，状态$\mathbf{S}_t \in \mathbb{R}^{D \times d_v}$（$d_v = 64$）有多大，以及在什么序列长度$n$上，softmax的键值缓存会超过它？
:::

::: {.slide title="概念检查：分块、缓存与线性核（答案）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **仍然是$31$个分块。**因为计算核只跳过完全为空的$128 \times 128$分块，任何$2 \le w \le 128$的窗口都会跨过边界进入左邻分块，并访问完全相同的$2T - 1 = 31$个分块。
2. **改变为零。**因为$\mathrm{relu}(16x) = 16\,\mathrm{relu}(x)$是一次正齐次（positively homogeneous of degree 1）的，因子$16$在分子与分母之间恒等地消去。
3. **$D = 1 + 64 + 4{,}096 = 4{,}161$**，因此$\mathbf{S}_t$持有$4{,}161 \times 64$个浮点数（fp32下为$1.02\text{ MiB}$），与softmax键值缓存（每个词元$2 \times 64$个浮点数）在**$n = 2{,}081$个词元**处大小相同。
:::
:::

::: {.slide title="小结：窗口注意力与线性注意力"}
[要点]{.kicker}

| 概念 / 变体 | 数学规则 | 时间与内存代价 | 关键权衡 / 工程教训 |
| :--- | :--- | :--- | :--- |
| **因果滑动窗口** | $j \le i$且$i - j < w$ | $\Theta(nwd)$次浮点运算，$O(wd)$缓存 | $L$层经由多跳中继到达$1 + L(w-1)$个词元 |
| **混合的窗口加全局** | 每$1$个全局层配$r$个窗口层 | 当$n \gg w$时，缓存比例$\to \dfrac{1}{r+1}$ | 以键值缓存的一个分数保留1跳的长程检索 |
| **分块级稀疏** | 当且仅当全部$b^2$个条目为`False`时才跳过$b \times b$分块 | 窗口$w=b$访问$2T-1$个分块，相比$T(T+1)/2$个 | 在$n=32\text{K}$处加速$> 30\times$；把$w$和打包的文档对齐到分块大小$b$ |
| **线性注意力** | $\mathbf{o}_t^\top = \dfrac{\phi(\mathbf{q}_t)^\top \mathbf{S}_t}{\phi(\mathbf{q}_t)^\top \mathbf{z}_t + \epsilon}$ | $\Theta(n d_h d_v)$次浮点运算，**$O(d_h d_v)$状态** | 结合律$(\phi(\mathbf{Q})\phi(\mathbf{K})^\top)\mathbf{V} = \phi(\mathbf{Q})(\phi(\mathbf{K})^\top\mathbf{V})$去掉了$n^2$ |
| **组块线性形式** | 组块内$c \times c$，再加上组块间$\mathbf{Q}_p\mathbf{S}$ | $\Theta(nc d_h + n d_h d_v)$次浮点运算 | 在GPU张量核心上运行，而不必存储$n$个完整的状态矩阵 |
| **容量与锐度** | $\operatorname{rank}(\mathbf{S}_t) \le d_h$；对$\mathrm{elu}+1$，$\beta$会消去 | 至多存储$d_h$个正交键 | 需要数据相关的衰减门$\gamma_t$，以及混合的softmax层 |
:::
