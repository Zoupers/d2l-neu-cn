# 注意力的代价（The Cost of Attention）
:label:`sec_attention-at-scale`

长上下文（context）语言模型（language model）一次要处理数万乃至数十万个词元（token）。因为稠密（dense）自注意力（self-attention）要对每一对位置计算一个得分（score），它的运算量和朴素实现的显存占用都随序列（sequence）长度 $n$ 平方增长。当 $n = 8{,}192$ 时，单个注意力头（attention head）要计算 $6.7 \times 10^7$ 个查询（query）–键（key）对（float32 下为 256 MiB）。

多年来，$O(n^2)$ 的显存被广泛认为是精确注意力无法避免的代价。随后 :citet:`Rabe.Staats.2021` 证明——此证明建立在 :citet:`Milakov.Gimelshein.2018` 的*在线 softmax（online softmax）*算法之上——精确注意力从不需要物化（materialize）$n \times n$ 的得分矩阵，而 *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` 把分块平铺（tiled）的在线 softmax 做成了 IO 感知（IO-aware）的 GPU 计算核（kernel），它既比朴素注意力更快，显存开销又是线性的。

本节统计稠密注意力的浮点运算次数（FLOPs）与显存，在 GPU 上测量这两项，推导按块（block）的在线 softmax，并把一种分块（chunked）实现以及融合的 FlashAttention 计算核，与朴素的矩阵物化作比较。

```{.python .input #attention-at-scale-the-cost-of-attention}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #attention-at-scale-the-cost-of-attention}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #attention-at-scale-the-cost-of-attention-1}
%%tab pytorch
from torch.nn.attention import SDPBackend, sdpa_kernel
```

## 平方的时间与显存（Quadratic Time and Memory）

### 统计浮点运算次数（Counting FLOPs）

一个宽度为 $d$ 的多头注意力（multi-head attention）层（layer）做的是自注意力，含 $H$ 个宽度 $d_h = d/H$ 的注意力头，覆盖 $n$ 个词元。把它的多头复杂度计数（:numref:`sec_multihead-attention`）与逐行 softmax 合在一起，得到

$$
\underbrace{8 n d^2}_{\textrm{projections}} \;+\;
\underbrace{4 n^2 d}_{\textrm{scores and mixing}} \;+\; O(Hn^2)
\quad \textrm{FLOPs}.
$$
:eqlabel:`eq_attn-layer-flops`

平方项 $4n^2 d$（在 $H$ 个注意力头上，$\mathbf{Q}\mathbf{K}^\top$ 占 $2n^2 d_h$，$\mathbf{A}\mathbf{V}$ 占 $2n^2 d_h$）一旦 $n > 2d$ 就超过线性的 $8nd^2$ 投影项。对于 GPT-2 small（$d = 768$，$n = 1{,}024$），投影仍然占主导；对于 $d = 4{,}096$、$n = 131{,}072$ 的模型，$n / (2d) = 16$，因此得分与混合所需的浮点运算次数是注意力投影的 $16\times$（一旦计入 :numref:`chap_transformers` 的前馈网络（feed-forward network, FFN），大约是整个 Transformer 块（Transformer block）的 $5\times$，该块的交叉点因此移到 $n \approx 6d$）。

### 统计显存（Counting Memory）
:label:`subsec_attn-counting-memory`

在长上下文中，显存往往比运算更早成为瓶颈。朴素实现会同时物化 $n \times n$ 的得分矩阵和它的 $n \times n$ softmax 权重矩阵，在 float32 下每个注意力头、每条序列消耗 $8n^2$ 字节（投影则只占 $O(nd)$）。对于 $n = 8{,}192$、宽度 $d_h = 64$ 的一个注意力头，$\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 合在一起只占 6 MiB，而两块 $n \times n$ 缓冲区要占 512 MiB；到了 $n = 131{,}072$，单独一块 float32 注意力矩阵就需要 64 GiB。训练（training）时，若把 GPT-2 small 在 $n = 8{,}192$ 下全部 12 层、12 个注意力头的注意力权重（attention weight）都存下来，每条序列需要 $144 \times 256\textrm{ MiB} = 36\textrm{ GiB}$。

我们用 `d2l.peak_memory`（:numref:`sec_use_gpu`）在一个 float32 注意力头（$d_h = 64$）上验证这一 $8n^2$ 字节的临时占用：

```{.python .input #attention-at-scale-counting-memory-1}
%%tab pytorch
def attention(Q, K, V):
    """softmax(Q K^T / sqrt(d_h)) V through the full score matrix."""
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    return torch.softmax(scores, dim=-1) @ V
```

```{.python .input #attention-at-scale-counting-memory-1}
%%tab jax
def attention(Q, K, V):
    """softmax(Q K^T / sqrt(d_h)) V through the full score matrix."""
    scores = Q @ K.swapaxes(-2, -1) / math.sqrt(Q.shape[-1])
    return jax.nn.softmax(scores, axis=-1) @ V
```

在序列长度 $n \in \{2048, 4096, 8192, 16384\}$ 上计算 `d2l.peak_memory(attention, Q, Q, Q)`，可以确认 $n$ 每翻一倍，临时显存分配就变为四倍，与 $8n^2$ 字节正好一致：

```{.python .input #attention-at-scale-counting-memory-3}
%%tab pytorch
d_h = 64
for n in [2048, 4096, 8192, 16384]:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    mem = d2l.peak_memory(attention, Q, Q, Q)  # Allocator high-water mark
    print(f'n = {n:5d}: measured {mem/2**20:7.1f}'
          f' MiB, predicted 8n^2 B = {8*n*n/2**20:7.1f} MiB')
```

```{.python .input #attention-at-scale-counting-memory-3}
%%tab jax
d_h = 64
for n in [2048, 4096, 8192, 16384]:
    Q = jax.random.normal(d2l.get_key(), (n, d_h))
    mem = d2l.peak_memory(attention, Q, Q, Q)  # XLA's compile-time scratch
    print(f'n = {n:5d}: XLA temp {mem/2**20:7.1f}'
          f' MiB, predicted 8n^2 B = {8*n*n/2**20:7.1f} MiB')
```

### 测量时间（Measuring Time）

用 `d2l.Benchmark`（:numref:`sec_use_gpu`）为同一次前向传播（forward pass）计时，可以确认：一旦 $n$ 大到足以摊销计算核的启动延迟（$n \ge 8{,}192$），运行时间就呈平方增长：

```{.python .input #attention-at-scale-counting-memory-2}
%%tab pytorch
for n in [2048, 4096, 8192, 16384]:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    print(d2l.Benchmark(lambda: attention(Q, Q, Q), desc=f'n = {n:5d}'))
```

```{.python .input #attention-at-scale-counting-memory-2}
%%tab jax
attention_jit = jax.jit(attention)
for n in [2048, 4096, 8192, 16384]:
    Q = jax.random.normal(d2l.get_key(), (n, d_h))
    print(d2l.Benchmark(lambda: attention_jit(Q, Q, Q), desc=f'n = {n:5d}'))
```

## 不物化矩阵的精确注意力（Exact Attention Without the Matrix）

### 分块在线 softmax（Blockwise Online Softmax）

乍看之下，softmax 的分母 $\sum_{j'} \exp(a_{j'})$ 以及为保证数值稳定而取的行最大值 $\max_{j'} a_{j'}$（:numref:`subsec_softmax-implementation-revisited`），似乎都必须先拿到全部 $n$ 个得分，然后才能给任何一个值（value）加权。*在线 softmax* :cite:`Milakov.Gimelshein.2018` 按大小为 $c$ 的块处理键，并为每个查询维护三个运行统计量，从而避开这种两遍要求：运行最大得分 $m$、运行分母和 $s = \sum_j e^{a_j - m}$，以及未归一化的输出累加器 $\mathbf{o} = \sum_j e^{a_j - m} \mathbf{v}_j$。

当新的一块得分 $\{a_j\}$ 与值 $\{\mathbf{v}_j\}$ 到来时，要把运行最大值更新为 $m' = \max(m, \max_j a_j)$，这就必须把此前累加的和 $s$ 与输出 $\mathbf{o}$ 乘以 $e^{m - m'}$：

$$
\begin{aligned}
m' &= \max\big(m, \max_j a_j\big), \\
s' &= s\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}, \\
\mathbf{o}' &= \mathbf{o}\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}\, \mathbf{v}_j.
\end{aligned}
$$
:eqlabel:`eq_online-softmax`

例如，若第 1 块的得分是 $(1, 3)$，则 $m = 3$，且 $s = e^{-2} + e^0 \approx 1.135$。若第 2 块的得分是 $(5, 2)$，新的最大值是 $m' = 5$，于是第 1 块的和要乘以 $e^{3 - 5} = e^{-2}$，再加上 $e^{5 - 5} + e^{2 - 5}$，得到 $s' = e^{-4} + e^{-2} + e^0 + e^{-3} \approx 1.203$——这与事先知道全局最大值 $5$ 时算出的标准 softmax 分母完全相同。最后一块处理完之后，$\mathbf{o} / s$ 在浮点舍入的意义下等于 $\mathrm{softmax}(\mathbf{a})\mathbf{V}$，而每次只在显存里保留一条 $n \times c$ 的得分条带（stripe）（:numref:`fig_online-softmax`，:cite:`Rabe.Staats.2021`）。

![在线 softmax 每次处理得分矩阵中的一个键块。所有得分里，只有当前这条 $n \times c$ 条带留在显存中，旁边是全体查询的运行最大值、和与输出 $\mathbf{m}, \mathbf{s}, \mathbf{O}$；完整的 $n \times n$ 矩阵从不存储。](../img/mdl-attention-online-softmax.svg)
:label:`fig_online-softmax`

### 一种分块实现（A Chunked Implementation）
:label:`subsec_attn-chunked`

我们比较全矩阵的 `causal_attention` 与 `chunked_attention`，后者使用 :eqref:`eq_online-softmax`，按宽度 `chunk_size=512` 逐步走过键–值块（用 `finfo(dtype).min` 初始化 $m$，并用它对未来位置做掩码（mask），以避免一整块都被因果掩码（causal mask）掩盖时出现 $-\infty - (-\infty) = \mathrm{NaN}$；见练习 :exref:`ex_attention-at-scale-running-maximum`d）。

```{.python .input #attention-at-scale-a-chunked-implementation-1}
%%tab pytorch
def causal_attention(Q, K, V):
    """Reference: causal attention with the full score matrix."""
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.shape[-1])
    mask = d2l.causal_mask(Q.shape[-2], device=Q.device)
    scores.masked_fill_(~mask, torch.finfo(Q.dtype).min)
    return torch.softmax(scores, dim=-1) @ V

def chunked_attention(Q, K, V, chunk_size=512):
    """Exact causal attention, one n-by-chunk_size block at a time."""
    n, d_h = Q.shape
    m = torch.full((n, 1), torch.finfo(Q.dtype).min, device=Q.device)
    s = torch.zeros(n, 1, device=Q.device)
    O = torch.zeros(n, V.shape[-1], device=Q.device)
    pos_q = torch.arange(n, device=Q.device)[:, None]
    for start in range(0, n, chunk_size):
        Kc, Vc = K[start:start + chunk_size], V[start:start + chunk_size]
        pos_k = torch.arange(start, start + Kc.shape[0], device=Q.device)
        scores = Q @ Kc.T / math.sqrt(d_h)
        scores.masked_fill_(pos_k[None, :] > pos_q, torch.finfo(Q.dtype).min)
        m_new = torch.maximum(m, scores.max(dim=-1, keepdim=True).values)
        scale = torch.exp(m - m_new)                  # Rescale the past
        P = torch.exp(scores - m_new)
        s = s * scale + P.sum(dim=-1, keepdim=True)
        O = O * scale + P @ Vc
        m = m_new
    return O / s
```

```{.python .input #attention-at-scale-a-chunked-implementation-1}
%%tab jax
def causal_attention(Q, K, V):
    """Reference: causal attention with the full score matrix."""
    scores = Q @ K.swapaxes(-2, -1) / math.sqrt(Q.shape[-1])
    mask = d2l.causal_mask(Q.shape[-2])
    scores = jnp.where(mask, scores, jnp.finfo(scores.dtype).min)
    return jax.nn.softmax(scores, axis=-1) @ V

def chunked_attention(Q, K, V, chunk_size=512):
    """Exact causal attention, one n-by-chunk_size block at a time."""
    (n, d_h), d_v = Q.shape, V.shape[-1]
    assert n % chunk_size == 0, 'lax.scan needs equal-sized blocks'
    pos_q = jnp.arange(n)[:, None]
    def block(carry, chunk):
        m, s, O = carry
        Kc, Vc, start = chunk
        pos_k = start + jnp.arange(chunk_size)
        scores = Q @ Kc.T / math.sqrt(d_h)
        scores = jnp.where(pos_k[None, :] > pos_q,
                           jnp.finfo(scores.dtype).min, scores)
        m_new = jnp.maximum(m, scores.max(axis=-1, keepdims=True))
        scale = jnp.exp(m - m_new)                    # Rescale the past
        P = jnp.exp(scores - m_new)
        s = s * scale + P.sum(axis=-1, keepdims=True)
        O = O * scale + P @ Vc
        return (m_new, s, O), None
    init = (jnp.full((n, 1), jnp.finfo(Q.dtype).min), jnp.zeros((n, 1)),
            jnp.zeros((n, d_v)))
    chunks = (K.reshape(-1, chunk_size, d_h), V.reshape(-1, chunk_size, d_v),
              jnp.arange(0, n, chunk_size))           # Blocks, their starts
    (m, s, O), _ = jax.lax.scan(block, init, chunks)
    return O / s
```

`chunked_attention` 与 `causal_attention` 在 float32 精度下一致（$\sim 10^{-6}$），同时把峰值显存从 $O(n^2)$ 降到 $O(nc)$：

```{.python .input #attention-at-scale-a-chunked-implementation-2}
%%tab pytorch
n, d_h = 2048, 64
Q, K, V = (torch.randn(n, d_h, device=d2l.try_gpu()) for _ in range(3))
err = (chunked_attention(Q, K, V) - causal_attention(Q, K, V)).abs().max()
print(f'maximum deviation: {float(err):.2e}')
```

```{.python .input #attention-at-scale-a-chunked-implementation-2}
%%tab jax
n, d_h = 2048, 64
Q, K, V = (jax.random.normal(k, (n, d_h))
           for k in jax.random.split(d2l.get_key(), 3))
# Full fp32 matrix products: the GPU default (TF32) would perturb the two
# computations differently, at the 1e-4 level
with jax.default_matmul_precision('highest'):
    err = jnp.abs(chunked_attention(Q, K, V)
                  - causal_attention(Q, K, V)).max()
print(f'maximum deviation: {float(err):.2e}')
```

在 $n \in \{2048, 4096, 8192, 16384\}$ 上比较 `d2l.peak_memory`，可以验证 `chunked_attention` 用线性的 $O(nc)$ 伸缩，替换了 `causal_attention` 那条平方的 $O(n^2)$ 显存曲线：

```{.python .input #attention-at-scale-a-chunked-implementation-3}
%%tab pytorch
lengths, mems = [2048, 4096, 8192, 16384], [[], []]
for n in lengths:
    Q = torch.randn(n, d_h, device=d2l.try_gpu())
    mems[0].append(d2l.peak_memory(causal_attention, Q, Q, Q) / 2**20)
    mems[1].append(d2l.peak_memory(chunked_attention, Q, Q, Q) / 2**20)
print(f'n = {n:,}: full matrix {mems[0][-1]:6.1f} MiB, '
      f'chunked {mems[1][-1]:6.1f} MiB')
d2l.plot(lengths, mems, 'sequence length n', 'peak memory (MiB)',
         legend=['full matrix', 'chunked'], xscale='log', yscale='log')
```

```{.python .input #attention-at-scale-a-chunked-implementation-3}
%%tab jax
lengths, mems = [2048, 4096, 8192, 16384], [[], []]
for n in lengths:
    Q = jax.random.normal(d2l.get_key(), (n, d_h))
    mems[0].append(d2l.peak_memory(causal_attention, Q, Q, Q) / 2**20)
    mems[1].append(d2l.peak_memory(chunked_attention, Q, Q, Q) / 2**20)
print(f'n = {n:,}: full matrix {mems[0][-1]:6.1f} MiB, '
      f'chunked {mems[1][-1]:6.1f} MiB')
d2l.plot(lengths, mems, 'sequence length n', 'XLA temp memory (MiB)',
         legend=['full matrix', 'chunked'], xscale='log', yscale='log')
```

### 访存量与融合计算核（Memory Traffic and Fused Kernels）

GPU 的计算单元做矩阵运算的速度，比片外设备显存搬运数据的速度快几个数量级（例如在 RTX 4090 上，float16 为 $\sim 165$ TFLOP/s，显存带宽为 $\sim 1$ TB/s；见 :numref:`chap_performance`）。数据中心加速卡用高带宽显存（high-bandwidth memory, HBM）构成这块显存，RTX 4090 则用 GDDR6X。我们跟随 FlashAttention 论文的写法，把这两种设备显存都记作 HBM。朴素注意力是*受显存带宽约束（memory-bandwidth bound）*的：它把 $n \times n$ 得分矩阵写入 HBM，再读回来做 softmax，把 $n \times n$ 权重写入 HBM，再读出来乘以 $\mathbf{V}$——共计 $4n^2$ 个浮点数穿过 HBM，算术强度（arithmetic intensity）很低（练习 :exref:`ex_attention-at-scale-arithmetic-intensity` 与 :exref:`ex_attention-at-scale-tiled-traffic`）。像 `chunked_attention` 这样的 Python 循环仍会分别启动 GPU 计算核，把每一条 $n \times c$ 条带都对 HBM 读一遍、写一遍，因此它降低了峰值显存分配，却没有减少总的 HBM 访存量。

*FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` 对查询和键都做分块平铺，使每一块得分及其运行统计量 $(m, s, \mathbf{o})$ 在整个循环中都完全驻留在快速的片上 SRAM 里，从不接触 HBM。对反向传播（backpropagation）来说，前向传播不再保存 $n \times n$ 的注意力权重，而只为每个查询存下标量对数归一化因子 $\ell = m + \log s$（显存为 $O(n)$），并在反向传播期间于片上重算得分瓦片（tile）。

我们在 $B = 2$ 条序列、$H = 8$ 个注意力头、$d_h = 64$、$n = 8{,}192$ 的 float16 设定下，把框架提供的融合 FlashAttention 计算核与 `causal_attention` 做对比。另加一次不加掩码的融合运行，可以把 $O(n^2)$ 的 HBM 访存加速，与跳过上三角因果瓦片所带来的约 $\sim 1.5\times$ 加速分开：

:begin_tab:`pytorch`
融合计算核是 `F.scaled_dot_product_attention`。
:end_tab:

:begin_tab:`jax`
融合计算核是 `jax.nn.dot_product_attention`，并设置 `implementation='cudnn'`。
:end_tab:

```{.python .input #attention-at-scale-the-bottleneck-is-memory-traffic}
%%tab pytorch
def fused_attention(Q, K, V, is_causal=True):
    """Attention in PyTorch's fused FlashAttention kernel."""
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)

B, H, n = 2, 8, 8192
X = torch.randn(B, H, n, d_h, device=d2l.try_gpu(), dtype=torch.float16)
# The unmasked kernel computes every tile: it shows what skipping saves
for name, f in [('naive', causal_attention), ('fused', fused_attention),
                ('fused, no mask',
                 lambda Q, K, V: fused_attention(Q, K, V, is_causal=False))]:
    t = d2l.Benchmark(lambda: f(X, X, X)).time
    mem = d2l.peak_memory(f, X, X, X)
    print(f'{name:>14}: {t*1e3:6.2f} ms, peak memory {mem/2**20:7.1f} MiB')
```

```{.python .input #attention-at-scale-the-bottleneck-is-memory-traffic}
%%tab jax
def fused_attention(Q, K, V, is_causal=True):
    """Attention in the fused cuDNN kernel."""
    # The kernel takes (batch, length, heads, width): swap axes 1 and 2
    Q, K, V = (A.swapaxes(1, 2) for A in (Q, K, V))
    O = jax.nn.dot_product_attention(Q, K, V, is_causal=is_causal,
                                     implementation='cudnn')
    return O.swapaxes(1, 2)

B, H, n = 2, 8, 8192
X = jax.random.normal(d2l.get_key(), (B, H, n, d_h), dtype=jnp.float16)
# The unmasked kernel computes every tile: it shows what skipping saves
for name, f in [('naive', causal_attention), ('fused', fused_attention),
                ('fused, no mask',
                 lambda Q, K, V: fused_attention(Q, K, V, is_causal=False))]:
    f_jit = jax.jit(f)
    t = d2l.Benchmark(lambda: f_jit(X, X, X)).time
    mem = d2l.peak_memory(f, X, X, X)
    print(f'{name:>14}: {t*1e3:6.2f} ms, XLA temp {mem/2**20:7.1f} MiB')
```

融合计算核把临时显存从 $\sim 4$ GiB（$16 \cdot 4n^2$ 字节）降到 16 MiB 输出的一个小倍数，并且快上数倍，接近 GPU 的峰值矩阵吞吐。然而即便有了融合计算核，精确注意力仍然要做 $\Theta(n^2 d)$ 次算术运算；要达到线性的时间复杂度，就必须改变注意力机制（attention mechanism）本身（:numref:`sec_windowed-linear-attention`）。

## 小结

稠密自注意力每层需要 $8nd^2 + 4n^2d$ 次浮点运算，因此一旦 $n > 2d$，其平方的得分与混合工作量就会超过线性投影。更严重的是，物化 $n \times n$ 的得分矩阵与权重矩阵会在 float32 下为每个注意力头分配 $8n^2$ 字节，并使朴素注意力在现代 GPU 上受显存带宽约束。在线 softmax 按块处理键，并维护运行最大值 $m$、归一化因子 $s$ 与值累加器 $\mathbf{o}$，只要 $m$ 增大，其部分和就乘以 $e^{m - m'}$ 重新缩放，从而不经任何近似就去掉了两块 $n \times n$ 缓冲区。FlashAttention 把这一分块平铺的递推融合进快速的片上 SRAM，把片外显存降到 $O(n)$，并在保持精确注意力及其 $\Theta(n^2 d)$ 运算量的同时，取得数倍的墙钟（wall-clock）加速。

## 练习

1. **手工计算在线 softmax。** 一个查询遇到四个键，分成两块，每块两个。它在第一块的得分是 $(0, 2)$，在第二块的得分是 $(1, 3)$；值在第一块是数 $1, 2$，在第二块是 $3, 4$。
    1. 从 $m = -\infty$、$s = 0$ 与 $o = 0$ 出发，逐块套用 :eqref:`eq_online-softmax`。记下每一块之后的 $m$、$s$ 与 $o$，再相除得到输出。
    1. 直接算出四个 softmax 权重，并检查它们给出同一个输出。
    1. 最后一块之后，构造 $\ell = m + \log s$，并只凭各自的得分把四个权重重算为 $e^{a_j - \ell}$。检查它们与上一问的权重一致且总和为 1，并解释为什么融合计算核的反向传播可以保留 $\ell$，而不保留 $m$ 与 $s$。

1. [code] **运行最大值。** 从 `chunked_attention` 中去掉运行最大值，使状态改为累加 $e^{a_j}$ 的普通和。在 float16 下运行修改后的结果，其中 $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$ 以及状态 $s$、$\mathbf{O}$ 都是 float16，并且把查询乘以 $10$。
    1. 运行之前，先算出 float16 中使 $e^x$ 仍为有限值的最大指数 $x$，并估计：当宽度为 $64$ 的查询与键的元素相互独立、服从标准正态分布时，放大后的得分超过该指数的比例。
    1. 运行修改后的函数，并报告第一个无穷大或未定义的值出现在哪一步运算。
    1. 解释为什么带着 $m$ 就能把每个指数限制为不超过零。小于 float16 最小正数的项 $e^{a_j - m'}$ 会舍入为零。对一行 $n$ 个键，给出这些项对 $s$ 的总贡献相对于最大得分那一项的上界。
    1. `chunked_attention` 用该数据类型最负的有限值初始化 $m$，并用同一个值给得分做掩码。取 $n = 2c$，每块有 $c$ 个键，并让循环按相反顺序访问这两个键块，使得对位于第一块的查询来说，最先被访问的那一块里每个得分都被掩掉。追踪该查询在两次迭代中的 $m$、$s$ 与 $\mathbf{O}$，并证明最终输出仍然精确。
   :exlabel:`ex_attention-at-scale-running-maximum`

1. **合并部分状态。** 固定一个查询，其得分为 $a_j$，值为 $\mathbf{v}_j$。对键的一个集合 $B$，把 :eqref:`eq_online-softmax` 仅由 $B$ 中的键产生的三元组 $(m_B, s_B, \mathbf{o}_B)$ 称为 $B$ 的部分状态，于是 $\mathbf{o}_B / s_B$ 就是限制在 $B$ 上的注意力输出。
    1. 由两个不相交集合 $B$ 与 $B'$ 的部分状态，推导 $B \cup B'$ 的部分状态，并证明 :eqref:`eq_online-softmax` 正是 $B'$ 为单个块时的特例。
    1. 证明这种合并既满足结合律也满足交换律。由此得出，键块可以按任意顺序处理，也可以并行处理，再在一棵深度为 $\lceil \log_2 (n/c) \rceil$ 的树上合并（每块 $c$ 个键）；并解释，当单个查询在生成期间要对一条很长的缓存做注意力时，为什么这一点重要。
    1. 用单个数 $\ell_B = m_B + \log s_B$ 代替数对 $(m_B, s_B)$，并把三元组换成 $(\ell_B, \bar{\mathbf{o}}_B)$，其中 $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$。用这些量表示合并后的 $\ell$ 与 $\bar{\mathbf{o}}$，并证明 $\bar{\mathbf{o}}$ 是 $\bar{\mathbf{o}}_B$ 与 $\bar{\mathbf{o}}_{B'}$ 的凸组合（convex combination），其权重只依赖于 $\ell_B$ 与 $\ell_{B'}$。

1. **注意力的算术强度。** 考虑一个注意力头，它有 $n$ 个宽度为 $d_h$ 的查询和键，以及宽度为 $d_v$ 的值。它的两个矩阵乘积，即 $\mathbf{Q}\mathbf{K}^\top$ 以及权重与 $\mathbf{V}$ 的乘积，分别花费 $2n^2 d_h$ 与 $2n^2 d_v$ 次浮点运算，而 softmax 对每个得分只花几次运算。
    1. 设得分矩阵被写入显存一次，并被 softmax 读取一次；其输出被写入一次，并被与值的乘积读取一次，全部为单精度。统计这四趟所搬移的字节数，以及读取 $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$ 并写出输出所搬移的字节数。
    1. 忽略 softmax 的运算，作运算次数与字节数之比，并在 $d_h$ 与 $d_v$ 固定时令 $n \to \infty$。证明极限为 $(d_h + d_v)/8$，并说明 softmax 的运算会如何改变它。
    1. 对 16 位格式的输入与得分重做这一极限。从 :numref:`tab_gpu_specs` 取出一块 H100 或一块 B200 的 16 位吞吐量与显存带宽，计算每字节运算次数之比，并判断 $d_h = d_v = 64$ 的注意力在该卡上是受运算限制，还是受访存量限制。
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

1. **分块平铺调度的访存量。** ● 由练习 :exref:`ex_attention-at-scale-arithmetic-intensity`a，朴素层在关于 $n$ 为线性的那些项之外，还要与主存来回搬移 $4n^2$ 个浮点数，因为得分矩阵与权重矩阵各自被写一次、读一次。忽略一切关于 $n$ 为线性的访存。
    1. 设 `chunked_attention` 一次只运行一个运算，每个运算都从主存读入其输入，再把输出写回。作为 $n$、$c$ 与 $d_h$ 的函数，统计得分条带所搬移的浮点数、$\mathbf{Q}$ 与累加器 $\mathbf{O}$ 所搬移的浮点数，以及所启动的运算个数。这些量里，哪些相对于朴素层被分块降低了？
    1. 融合计算核则在一块容量为 $M$ 个浮点数的快速存储器中，保存 $b$ 个查询组成的一块瓦片、它们的输出累加器，以及各一块含 $b$ 个键和 $b$ 个值的瓦片，因而 $4bd_h \leq M$；一块瓦片的得分以及运行中的 $m$ 与 $s$ 也同样留在快速存储器中。它把每块查询瓦片加载一次，让全部键瓦片与值瓦片从它旁边流过，并把每块输出瓦片写一次。证明它在线性项之外的访存量是 $2n^2 d_h / b$ 个浮点数，且最大的可容许瓦片给出 $\Theta(n^2 d_h^2 / M)$，这正是 :citet:`Dao.Fu.Ermon.ea.2022` 为 FlashAttention 所证明的界。
    1. 对 $d_h \in \{64, 128, 256\}$ 且 $M = 2^{16}$，计算融合访存量与朴素访存量之比，并说明注意力头的宽度如何限制分块平铺的收益。
   :exlabel:`ex_attention-at-scale-tiled-traffic`

[讨论](https://d2l.discourse.group/t/36772)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.5]{.kicker}

大规模注意力：显存带宽、在线 softmax 与 FlashAttention<br>**平方的浮点运算与显存伸缩 · 算术强度 · 分块在线 softmax · SRAM 分块平铺 · FlashAttention**
:::
:::

::: {.slide title="长上下文注意力为何撞上显存墙"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **平方的临时占用（FP32 下每个注意力头 $8n^2$ 字节）：** 物化 $n \times n$ 的得分矩阵与 softmax 权重矩阵，在 $n = 1{,}024$ 时消耗 $8\text{ MiB}$，在 $n = 8{,}192$ 时消耗 $512\text{ MiB}$，在 $n = 131{,}072$ 时**每个注意力头消耗 $128\text{ GiB}$**。
- **训练倍数：** 保存 GPT-2 small 在 $n = 8{,}192$ 下全部 $144$ 个注意力头的权重，每条序列需要 $36\text{ GiB}$。
- **突破：** 在线 softmax（Milakov 与 Gimelshein，2018；Rabe 与 Staats，2021）与 **FlashAttention**（Dao 等人，2022）以 **$O(n)$ 显存**计算*精确*的注意力。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-memory-wall
:::
:::
:::

::: {.slide title="统计浮点运算次数：得分何时超过投影"}
[运算伸缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **每层浮点运算的分解：**
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$
- **交叉比：** 用平方的得分与混合工作量（$4n^2d$）除以线性的投影工作量（$8nd^2$），得到 $n / (2d)$。
- **短上下文与长上下文：** 在 $d = 768, n = 1{,}024$ 时投影占主导（$n/2d = 0.67$）；在 $d = 4{,}096, n = 131{,}072$ 时，注意力的得分与混合所花的浮点运算次数是全部投影合计的 **$16\times$**。
:::

::: {.col .fig}
@fig:ch10-attn-scale-flop-crossover
:::
:::
:::

::: {.slide title="统计显存：8n² 字节的临时占用"}
[显存分配]{.kicker}

为什么朴素注意力会在 `float32` 下为每个注意力头分配 $8n^2$ 字节的临时显存？

::: {.cols .vc}
::: {.col}
- **两次 $n \times n$ 物化：** `scores = Q @ K.T / sqrt(d_h)` 分配 $4n^2$ 字节，`softmax(scores)` 在乘以 `V` 之前再为权重分配第二块 $4n^2$ 字节的缓冲区。
- **输入相形之下很小：** 在 $n = 8{,}192, d_h = 64$ 时，输入张量 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 只占 $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$，而两块 $n \times n$ 缓冲区消耗 **$512\text{ MiB}$**（大 $85\times$）。
:::

::: {.col .fig}
@attention-at-scale-counting-memory-1
:::
:::
:::

::: {.slide title="在 GPU 上测量平方的显存与运行时间"}
[实测基准]{.kicker}

在单个 `float32` 注意力头（$d_h = 64$）上测量峰值临时显存（`d2l.peak_memory`）与墙钟执行时间（`d2l.Benchmark`），可以确认正好是 $8n^2$ 字节的占用，并且一旦 $n \ge 8{,}192$，$n$ 每翻一倍，时间就变为 $4\times$：

@!attention-at-scale-counting-memory-3

@!attention-at-scale-counting-memory-2
:::

::: {.slide title="为什么朴素 softmax 看起来需要两遍"}
[两遍瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **需要两个全局统计量：** 标准的稳定 softmax 在给任何一个值 $\mathbf{v}_j$ 加权之前，需要全局行最大值 $m = \max_j a_j$ 与分母 $s = \sum_j \exp(a_j - m)$。
- **为什么必须保留 $m$？** 若不减去 $m$，$\exp(a_j)$ 会在 $a_j \approx 11.09$ 以上溢出 `float16`，在 $a_j \approx 88.7$ 以上溢出 `float32`。
- **在线做法的关键：** 按块处理键，并在新的一块含有更大的最大值 $m' > m$ 时*重新缩放*运行中的和。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-two-pass-vs-online
:::
:::
:::

::: {.slide title="推导分块在线 softmax"}
[在线 softmax 递推]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个查询的三个运行统计量：** 运行最大值 $m$、未归一化的和 $s = \sum_j e^{a_j - m}$，以及未归一化的输出 $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$。
- **块更新规则：**
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$
- **精确输出：** 全部块结束之后，$\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$。
:::

::: {.col .fig}
@fig:ch10-attn-scale-online-recurrence
:::
:::
:::

::: {.slide title="算例：跨两个块的在线 softmax"}
[逐步数值追踪]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 块（得分 $1, 3$）：** 令 $m_1 = 3$，且 $s_1 = e^{-2} + e^0 \approx 1.1353$。
- **第 2 块（得分 $5, 2$）：** 把最大值更新为 $m_2 = \max(3, 5) = 5$，把 $s_1$ 乘以 $e^{3-5} = e^{-2}$，再加上 $e^0 + e^{-3}$，得到 $s_2 \approx 1.2034$。
- **结合律与交换律：** 先处理第 2 块再处理第 1 块时，$m = 5$（$e^{m-m'} = 1$），得到完全相同的和 $1.2034$。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-online-trace
:::
:::
:::

::: {.slide title="可视化条带式在线 softmax 的显存"}
[线性工作显存]{.kicker}

::: {.cols .vc}
::: {.col}
- **一次一条条带：** 不再物化 $n \times n$ 得分矩阵，而只为当前这 $c$ 个键保存一条 $n \times c$ 得分条带。
- **查询的运行状态：** 条带旁边存放 $\mathbf{m} \in \mathbb{R}^{n \times 1}$、$\mathbf{s} \in \mathbb{R}^{n \times 1}$ 与 $\mathbf{O} \in \mathbb{R}^{n \times d_v}$（合计 $O(n d_v)$ 个浮点数）。
- **显存下降：** 峰值得分显存从 $O(n^2)$ 降到 $O(nc)$，在块大小 $c$ 固定时**关于 $n$ 是线性的**。
:::

::: {.col .fig}
![在线 softmax 沿各个键块扫过一条 n × c 条带，同时更新 m、s 与 O。](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现分块因果注意力"}
[代码实现]{.kicker}

参照实现 `causal_attention` 会物化完整的 $n \times n$ 得分矩阵；它是每个更快的计算核都必须对齐的基线（baseline）：

@-attention-at-scale-a-chunked-implementation-1[1-6]
:::

::: {.slide title="实现分块因果注意力（续）"}
[代码实现]{.kicker}

用 `finfo(dtype).min` 而不是 $-\infty$ 做掩码，可以让被完全掩掉的块不出现 $-\infty - (-\infty) = \mathrm{NaN}$：

@-attention-at-scale-a-chunked-implementation-1[8-]
:::

::: {.slide title="验证精确性与线性显存增长"}
[分块与全矩阵的对比]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确到机器精度：** 在 $n = 2{,}048, d_h = 64$ 时，`chunked_attention` 与 `causal_attention` 的差别在 $\sim 10^{-7}$ 以内（`float32` 舍入）：

@!attention-at-scale-a-chunked-implementation-2

- **平方 $\to$ 线性显存：** 在 $n = 16{,}384$ 时，全矩阵注意力消耗 $2{,}048\text{--}2{,}308\text{ MiB}$（$>2\text{ GiB}$），而 `chunked_attention`（$c = 512$）只用 $\approx 36\text{--}132\text{ MiB}$（少 $>17\times$）。
:::

::: {.col .fig}
@!attention-at-scale-a-chunked-implementation-3
:::
:::
:::

::: {.slide title="硬件瓶颈：GPU 的 HBM 与片上 SRAM"}
[GPU 显存层次]{.kicker}

::: {.cols .vc}
::: {.col}
- **张量核心（Tensor Core）与 HBM：** GPU 做 16 位矩阵运算的速度为 $\sim 165$–$1{,}000\text{ TFLOP/s}$，而片外设备显存只能传输 $\sim 1.0\text{ TB/s}$（GDDR6X，RTX 4090）到 $3.35\text{ TB/s}$（HBM，H100）：在 RTX 4090 上，每传输一字节对应 $\sim 164$ 次浮点运算。两种显存我们都记作 HBM。
- **片上 SRAM（数十 $\text{TB/s}$）：** 寄存器以及 L1／共享内存比设备显存快一个数量级，但总量只有 $\sim 0.1\text{ GB}$。
- **为什么 Python 分块仍然慢：** 启动单独的计算核时，每一条 $n \times c$ 条带都要对缓慢的 HBM 读一次、写一次。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-sram-hierarchy
:::
:::
:::

::: {.slide title="朴素注意力的算术强度"}
[屋顶线（roofline）分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **对 $n^2$ 个浮点数的四趟 HBM 访问：** 朴素注意力把 $\mathbf{S}$ 写入 HBM，为 softmax 读回 $\mathbf{S}$，把 $\mathbf{A}$ 写入 HBM，再读回 $\mathbf{A}$ 以乘上 $\mathbf{V}$。
- **算术强度很低：**
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$
- **受显存限制的区间：** 对 FP16 中的 $d_h = d_v = 64$，强度只有 $32\text{ FLOPs/byte}$——远低于 RTX 4090 约 $\sim 164\text{ FLOPs/byte}$ 的脊点（ridge point）。
:::

::: {.col .fig}
@fig:ch10-attn-scale-hbm-passes
:::
:::
:::

::: {.slide title="FlashAttention：在 SRAM 中平铺查询与键"}
[IO 感知的计算核融合]{.kicker}

::: {.cols .vc}
::: {.col}
- **得分的 HBM 访存为零：** FlashAttention 把查询瓦片 $\mathbf{Q}_i$ 与 $(m_i, s_i, \mathbf{O}_i)$ 载入片上 SRAM，从 HBM 流式读入 $(\mathbf{K}_j, \mathbf{V}_j)$ 瓦片，并且只把 $\mathbf{O}_i / s_i$ 写入 HBM 一次。
- **HBM 访存上界：** 选取最大瓦片大小 $b \propto M / d_h$，把平方的 HBM 访存从 $4n^2$ 降到 $\Theta(n^2 d_h^2 / M)$ 个浮点数。
- **$O(n)$ 的反向重计算：** 只保存 $\ell_i = m_i + \log s_i$（每个查询 $1$ 个浮点数），并在反向传播期间于片上重算 $\alpha_{ij} = \exp(a_{ij} - \ell_i)$。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-flash-tiling
:::
:::
:::

::: {.slide title="对比融合 FlashAttention 与朴素注意力" except="jax"}
[代码与墙钟加速]{.kicker}

我们在 $B = 2$ 条序列、$H = 8$ 个注意力头、$d_h = 64$、$n = 8{,}192$ 的 `float16` 下，把 `causal_attention` 与框架的融合 FlashAttention 计算核做对比：

@attention-at-scale-the-bottleneck-is-memory-traffic
:::

::: {.slide title="对比融合 FlashAttention 与朴素注意力" only="jax"}
[代码与墙钟加速]{.kicker}

我们把 `causal_attention` 与框架的融合 FlashAttention 计算核做对比。融合的 cuDNN 计算核期望的布局是（批量、长度、头数、宽度），因此包装器在进入和离开时交换轴：

@-attention-at-scale-the-bottleneck-is-memory-traffic[1-7]
:::

::: {.slide title="对比融合 FlashAttention 与朴素注意力（续）" only="jax"}
[代码与墙钟加速]{.kicker}

在 $B = 2$ 条序列、$H = 8$ 个注意力头、$d_h = 64$、$n = 8{,}192$ 的 `float16` 下为这三种做法计时：

@attention-at-scale-the-bottleneck-is-memory-traffic[9-]
:::

::: {.slide title="分析融合计算核的加速与因果跳过"}
[拆解基准测试]{.kicker}

比较 `naive`、`fused`（因果）与 `fused, no mask`，可以把两种不同的加速来源分开：

- **1. 去掉得分的 HBM 访存（`naive` $\to$ `fused, no mask`）：** 把峰值临时显存从 $\sim 4{,}096\text{ MiB}$（$16 \times 4n^2$ 字节）降到 $16\text{ MiB}$ 输出张量的一个小倍数（显存减少 $> 80\times$），并因运行在接近张量核心峰值吞吐之处而使执行快上数倍（$2.7 \times 10^{11}\text{ FLOPs}$）。
- **2. 跳过因果瓦片（`fused, no mask` $\to$ `fused`）：** 因果掩码把对角线以上的全部元素置零（$j > i$），分块平铺的计算核因此跳过整个由空瓦片组成的上三角，不去计算它们。
- **为什么因果跳过给出的是 $\sim 1.5\times$ 而不是 $2\times$：** 对角瓦片跨越 $j = i$，必须做逐元素掩码，而且变长因果行上的线程块调度会带来少量负载均衡（load balancing）开销。
:::

::: {.slide title="融合计算核解决了什么，以及什么仍然是 O(n²)"}
[结构视角]{.kicker}

::: {.cols .vc}
::: {.col}
- **FlashAttention 解决了什么：** 去掉 $\Theta(n^2)$ 的 HBM 得分矩阵与权重矩阵，把峰值临时显存降到 $\Theta(n d_h)$，把 HBM 访存降到 $\Theta(n^2 d_h^2 / M)$。
- **什么仍然是 $\Theta(n^2)$：** 总的算术浮点运算次数仍然按 $\Theta(n^2 d)$ 伸缩，自回归（autoregressive）的键值缓存（key–value cache, KV cache）仍然按 $O(n d)$ 增长——这促使人们采用**滑动窗口（sliding window）**与**线性注意力（linear attention）**（§{sec_windowed-linear-attention}）。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-solved-vs-open
:::
:::
:::

::: {.slide title="概念检查：在线 softmax 与访存量"}
[检查你的理解]{.kicker}

把下面三个系统与算法问题做一遍：

1. **对数-求和-指数（log-sum-exp）的反向重建：** 在线 softmax 的最后一块给出 $(m, s, \mathbf{o})$ 之后，反向传播怎样才能只凭键 $j$ 的得分 $a_j$ 与唯一存下的标量 $\ell = m + \log s$，恢复该键精确的 softmax 权重 $\alpha_j$？
2. **没有运行最大值时的 `float16` 溢出：** 在 `float16` 中（最大有限值为 $65{,}504 \approx e^{11.09}$），若某个缩放后的得分达到 $a_j = 12$，而你累加的是原始 $\sum_j e^{a_j}$、并不减去运行最大值 $m$，会发生什么？
3. **瓦片大小与头宽：** 用 FlashAttention 在片上 SRAM 大小为 $M$ 时的 HBM 访存上界 $\Theta(n^2 d_h^2 / M)$，把头宽从 $d_h = 64$ 加倍到 $d_h = 128$（总宽度 $d$ 固定），会如何影响最大瓦片大小 $b$ 与 HBM 访存？
:::

::: {.slide title="概念检查：在线 softmax 与访存量（答案）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **$\alpha_j = \exp(a_j - \ell)$**，因为 $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$，每个查询只需要 $1$ 个浮点数，而不是 $(m, s)$ 或全部 $n$ 个权重。
2. **立刻溢出为 `inf`**，随后在输出的归一化里出现 `inf / inf = NaN`。带着 $m$ 可以保证 $a_j - m' \le 0$，因此每个指数都落在 $(0, 1]$ 内。
3. **瓦片大小 $b \le M / (4d_h)$ 减半**，因此需要对 $\mathbf{K}, \mathbf{V}$ 做两倍次数的扫描，每个注意力头的平方 HBM 访存增至 $4\times$；在总宽度 $d$ 固定时头数减半，所以总访存加倍。
:::
:::

::: {.slide title="小结：注意力的计算代价"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **$O(n^2)$ 的 HBM 墙：** 朴素注意力每个注意力头分配 $8n^2$ 字节（$n = 128\text{K}$ 时为 $128\text{ GiB}$），并且严重受 HBM 带宽约束。
- **在线 softmax 递推：** 借助 $e^{m - m'}$ 重新缩放，在一次流式扫描中更新运行中的 $(m, s, \mathbf{o})$。
- **FlashAttention 分块平铺：** 在片上 SRAM 内融合 $\mathbf{Q}\mathbf{K}^\top$、softmax 与 $\mathbf{P}\mathbf{V}$，HBM 显存为 $\Theta(n)$，同时跳过空的上三角因果瓦片。
:::

::: {.col .fig .big}
@fig:ch10-attn-scale-summary
:::
:::
:::
