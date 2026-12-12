# 矩阵状态循环（Matrix-State Recurrences）
:label:`sec_matrix-state`

:numref:`sec_mamba` 的选择性状态空间模型（selective state space model）逐个词元（token）决定保留什么、保留多久，但我们还没有问过，一个固定大小的状态（fixed-size state）能够存储并取回多少种不同的关联。语言建模（language modeling）有很大一部分需要*联想回忆*（associative recall）——把一个键（key）绑定到一个值（value）（`rate = 0.05`，或 “Mira is the ship's engineer”），并在这个键再次出现时，于数百个词元之后取回那个值。Transformer 解决联想回忆的办法，是把每一个过去的键和值留在不断增长的键值缓存（key–value cache, KV cache）里，再拿查询（query）去和它们全部比较。大小固定的循环状态也能存储并取回键值对（key–value pair）吗？它的容量（capacity）又怎样随状态大小缩放？

可以——当状态是一个*矩阵*（matrix）$\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，用外积（outer product）$\mathbf{v}_t \mathbf{k}_t^\top$ 相加来更新，并用矩阵–向量乘法 $\mathbf{S}_t \mathbf{q}_t$ 来查询。这种结构我们已经见过两例：未归一化的线性注意力（linear attention）（:numref:`sec_windowed-linear-attention`），以及 Mamba 的 $H \times N$ 通道（channel）–状态矩阵（:numref:`sec_mamba`）。下面我们推导外积矩阵记忆精确的检索误差（retrieval error）与容量缩放定律（scaling law），加上一个依赖于输入的标量衰减（decay）以淡出过期的键值对，在带衰减的矩阵循环与带因果掩码（causal mask）的线性注意力之间建立*状态空间对偶*（state space duality, SSD），实现硬件高效的分块训练算法（`chunked_linear_attention`），并检验训练好的 `GatedLinearAttention` 层在多查询联想回忆上是否服从这条理论容量定律。

```{.python .input #matrix-state-matrix-state-recurrences}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #matrix-state-matrix-state-recurrences}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 联想记忆（An Associative Memory）

### 写入与读取键值对（Writing and Reading Pairs）

最简单的联想记忆（associative memory）把外积加起来，以此存储键值对。作为 $\mathbb{R}^2$ 里的一个小例子，把正交的单位键 $\mathbf{k}_1 = (1, 0)^\top$ 与 $\mathbf{k}_2 = (0, 1)^\top$ 绑定到标量值 $v_1 = 3$ 与 $v_2 = 5$，得到行向量 $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$。乘上其中任何一个键，都能无误差地取回它的值：$\mathbf{S}\mathbf{k}_1 = 3$，$\mathbf{S}\mathbf{k}_2 = 5$。可是一旦加上第三对 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$、$v_3 = 7$，$\mathbf{k}_3$ 就与 $\mathbf{k}_1$、$\mathbf{k}_2$ 重叠：$\mathbf{S}$ 变成 $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$，查询 $\mathbf{k}_1$ 得到的是 $7.95$ 而不是 $3$。两个键维度至多容纳两个没有串扰（cross-talk）的正交键。

一般地，键向量 $\mathbf{k}_t \in \mathbb{R}^{d_k}$，值向量 $\mathbf{v}_t \in \mathbb{R}^{d_v}$，查询向量 $\mathbf{q}_t \in \mathbb{R}^{d_k}$，状态是矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，每一步这样更新并读取：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top, \qquad
\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t.
$$
:eqlabel:`eq_ms-recurrence`

每一次写入加上一个秩一矩阵 $\mathbf{v}_t \mathbf{k}_t^\top$，把方向 $\mathbf{k}_t$ 映到 $\mathbf{v}_t$，其中 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ 是词元表示的学到的线性投影（projection）。

### 线性注意力（Linear Attention）

从 $\mathbf{S}_0 = \mathbf{0}$ 展开 :eqref:`eq_ms-recurrence`，可以看出一条加法的矩阵循环计算的正是未归一化的因果线性注意力（:numref:`sec_windowed-linear-attention`，:citet:`Katharopoulos.Vyas.Pappas.ea.2020`）：

$$\mathbf{y}_t = \Big(\sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top\Big)
\mathbf{q}_t = \sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\,
\mathbf{v}_s.$$

从右边求值，每个输出 $\mathbf{y}_t$ 以点积（dot-product）相似度 $\mathbf{k}_s^\top \mathbf{q}_t$ 为每一个过去的值 $\mathbf{v}_s$ 加权；从左边求值，外积之和被携带在固定大小的循环状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 里向前走。

### 干扰（Interference）

$\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ 在串扰淹没信号之前，能存下多少对？用一个已存储的单位键 $\mathbf{k}_j$（$\|\mathbf{k}_j\| = 1$）去查询，可以把目标值与其余 $n - 1$ 对的干扰（interference）分开：

$$
\mathbf{S}\mathbf{k}_j = \mathbf{v}_j + \sum_{i \neq j}
(\mathbf{k}_i^\top \mathbf{k}_j)\, \mathbf{v}_i.
$$
:eqlabel:`eq_ms-retrieval-error`

精确的零误差读出（readout）要求键彼此正交，而 $\mathbb{R}^{d_k}$ 至多容纳 $d_k$ 个这样的键。对于随机的单位键，期望干扰可以精确算出来。

**命题。** 设 $\mathbf{k}_1, \ldots, \mathbf{k}_n$ 在 $\mathbb{R}^{d_k}$ 的单位球面上独立且均匀分布，并设 $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ 是与这些键独立选取的单位向量。那么在每一个已存储的键上，期望的平方检索误差是：

$$
\mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 =
\frac{n - 1}{d_k}.
$$
:eqlabel:`eq_ms-capacity-law`

**证明。** 把 $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$ 的平方范数展开后，$i \neq l$ 的交叉项在期望中消失，因为在给定 $\mathbf{k}_j$ 的条件下，$\mathbf{k}_i^\top \mathbf{k}_j$ 与 $\mathbf{k}_l^\top \mathbf{k}_j$ 相互独立且均值为零。由于 $\|\mathbf{v}_i\|^2 = 1$，剩下 $n - 1$ 个对角项 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$。由 $\mathbb{R}^{d_k}$ 中单位球面的旋转对称性，$\mathbf{k}_i$ 的每一个坐标的期望平方都是 $1/d_k$，因此 $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$。对这 $n - 1$ 个产生干扰的对求和，得到 $(n - 1)/d_k$。$\blacksquare$

注意，检索误差取决于负载比 $(n - 1)/d_k$，而不取决于一对是*何时*写入的：加法记忆丢失键值对，靠的是拥挤，而不是老化。

为了在 NumPy 里经验地检验 :eqref:`eq_ms-capacity-law`，`matrix_memory` 把 $n$ 对单位键和码本（codebook）值写入 $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$（可选的共享方向相关为 $\rho$），并同时返回均方检索误差，以及在一个 256 个向量的单位码本上的最近邻回忆：

```{.python .input #matrix-state-interference-1}
%%tab pytorch, jax
def matrix_memory(d_k, nums, rho=0, num_values=256, trials=20, seed=0):
    """Read error and recall of S = sum_i v_i k_i^T over random unit keys."""
    rng = np.random.default_rng(seed)
    unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    codebook = unit(rng.standard_normal((num_values, d_k)))
    errors, recalls = [], []
    for n in nums:
        error = recall = 0
        for _ in range(trials):
            K = unit(rng.standard_normal((n, d_k)))  # Keys as rows
            shared = unit(rng.standard_normal(d_k))  # A common direction
            K = unit(np.sqrt(1 - rho**2) * K + rho * shared)
            ids = rng.integers(0, num_values, n)
            S = codebook[ids].T @ K  # Sum of v_i k_i^T
            reads = K @ S.T  # Row j is S k_j
            error += ((reads - codebook[ids]) ** 2).sum(1).mean() / trials
            recall += ((reads @ codebook.T).argmax(1) == ids).mean() / trials
        errors.append(error)
        recalls.append(recall)
    return errors, recalls
```

我们在键值对负载 $n \in \{8, 16, \ldots, 512\}$ 上评估 `matrix_memory`，包括独立的随机键（$d_k \in \{32, 64, 128\}$，$\rho = 0$）和相关的键（$d_k = 64$，$\rho = 0.5$），并把平方读出误差相对理论直线 $(n - 1)/d_k$ 画出来：

```{.python .input #matrix-state-interference-2}
%%tab pytorch, jax
nums = [8, 16, 32, 64, 128, 256, 512]
results = {f'dₖ = {d_k}': matrix_memory(d_k, nums) for d_k in (32, 64, 128)}
results['dₖ = 64, ρ = 0.5'] = matrix_memory(64, nums, rho=0.5)
predictions = [[(n - 1) / d_k for n in nums] for d_k in (32, 64, 128)]
d2l.plot(nums, [err for err, _ in results.values()] + predictions,
         'stored pairs n', 'squared read error',
         legend=list(results) + ['$(n-1)/d_k$'], xscale='log', yscale='log',
         fmts=('-o', '-o', '-o', '-s', 'k:', 'k:', 'k:'), figsize=(5, 3.5))
print('recall at n =    ', ' '.join(f'{n:4d}' for n in nums))
for name, (_, recalls) in results.items():
    print(f'{name:17s}', ' '.join(f'{r:4.2f}' for r in recalls))
```

从图和表里，有两条性质很突出：

1. **回忆随状态条目总数 $d_k d_v$ 缩放：** 平方误差曲线直接落在 $(n - 1)/d_k$ 上。然而在 $n = d_k = d_v = 64$ 处，总平方误差 $\approx 1$（与单位信号 $\|\mathbf{v}_j\|^2 = 1$ 一样大），最近邻回忆仍然是 $1.00$（$n = 128$ 时为 $96\%$）。为什么？因为干扰向量各向同性地（isotropically）铺在全部 $d_v$ 个值维度上，于是它投到任何一个候选码本向量上的方差约为 $n / (d_k d_v)$。当 $d_v = d_k$ 时，把 $d_k$ 加倍，状态条目 $d_k d_v$ 变为四倍，在固定准确率（accuracy）下能够回忆的对数也变为四倍（$d_k = 32$ 时在 $n = 32$ 达到 $96\%$，$d_k = 64$ 时在 $n = 128$ 达到 $96\%$；$d_k = 128$ 时在 $n = 512$ 为 $94\%$；练习 :exref:`ex_ms-value-width` 让 $d_k$ 与 $d_v$ 各自变化）。
2. **键的相关造成一个降不下去的误差地板：** 当键以权重 $\rho$ 共享一个方向时，成对的键重叠平均约为 $\rho^2$，对零均值的值，期望平方误差是：

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   （再加上有限码本的样本均值带来的、关于 $n$ 的二次项；见练习 :exref:`ex_ms-correlated-keys`）。因为 $\rho^4$ 不随 $d_k$ 缩小，相关的键（$\rho = 0.5$）把 $n = d_k = 64$ 处的回忆从 $1.00$ 降到 $0.49$。

## 衰减（Decay）

### 遗忘旧的键值对（Forgetting Old Pairs）

没有衰减时，曾经写入的每一对都以全部权重留在 $\mathbf{S}_t$ 里，于是干扰随序列（sequence）长度无界地增长。在每一次写入之前把状态乘上标量衰减 $a_t \in (0, 1)$，会让较旧的键值对淡下去：

$$
\mathbf{S}_t = a_t\, \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top,
\qquad a_t \in (0, 1).
$$
:eqlabel:`eq_ms-decay`

在常数衰减 $a$ 下，写于 $\ell$ 步之前的一对携带权重 $a^\ell$。这些权重求和为 $1/(1 - a)$（有效窗口是 $1/(1 - a)$ 对），而进入干扰方差的平方权重求和为 $1/(1 - a^2)$，从而把稳态的期望干扰界在 $1 / ((1 - a^2) d_k)$，与序列总长无关（练习 :exref:`ex_ms-sliding-window`）。由输入词元来计算 $a_t$，让每个注意力头（attention head）可以在一段跨度上保持自己的状态，并在话题或分句的边界把它清空。（相关变体有：RetNet 里每个头固定的衰减 :cite:`Sun.Dong.Huang.ea.2023`，Mamba-2 里每个头依赖于输入的标量衰减 :cite:`Dao.Gu.2024`，以及门控线性注意力（gated linear attention, GLA）里按键坐标的向量衰减 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ :cite:`Yang.Wang.Shen.ea.2024`；我们每个头用一个依赖于输入的标量衰减。）

### 作为矩阵记忆的选择性状态空间模型（Selective State Space Models as Matrix Memories）

把 Mamba 的选择性状态空间模型（:numref:`sec_mamba`，略去跳跃连接 $D_c x_{t,c}$）的 $H$ 个通道状态 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ 按行叠成矩阵 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$，可以看出 Mamba 已经是一条带衰减的矩阵状态循环：

$$
\begin{aligned}
\mathbf{S}_t &= \mathbf{E}_t \odot \mathbf{S}_{t-1} + (\boldsymbol{\Delta}_t
\odot \mathbf{x}_t)\, \mathbf{B}_t^\top, \\
\mathbf{y}_t &= \mathbf{S}_t \mathbf{C}_t, \qquad
\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
\boldsymbol{\Lambda}).
\end{aligned}
$$

与 :eqref:`eq_ms-decay` 逐项对照，值向量是 $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$，键向量是 $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$，查询向量是 $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$。唯一的差别是，Mamba 的衰减矩阵 $\mathbf{E}_t \in \mathbb{R}^{H \times N}$ 沿通道和沿状态都在变；把 $\mathbf{E}_t$ 限制成每个头一个标量 $a_t$，就得到 Mamba-2 :cite:`Dao.Gu.2024`（练习 :exref:`ex_ms-mamba`），并打开下面这种矩阵乘法的对偶形式（dual form）。

## 对偶形式（The Dual Form）

### 带衰减的展开（Unrolling with Decay）

从 $\mathbf{S}_0 = \mathbf{0}$ 展开 :eqref:`eq_ms-decay` 可以看出，写在第 $s$ 步的一对到达第 $t \ge s$ 步时，被累积衰减乘积 $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$ 衰减掉：

$$\mathbf{y}_t = \sum_{s \le t} L_{ts}\, (\mathbf{k}_s^\top \mathbf{q}_t)\,
\mathbf{v}_s, \qquad L_{ts} = a_{s+1} a_{s+2} \cdots a_t.$$

把 $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ 按行叠成 $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$，并对 $s > t$ 令 $L_{ts} = 0$，就得到*对偶形式*：

$$\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\, \mathbf{V}.$$
:eqlabel:`eq_ms-semiseparable`

:eqref:`eq_ms-semiseparable` 是带一份*学到的、依赖于输入的衰减掩码* $\mathbf{L}$ 的因果线性注意力——:citet:`Dao.Gu.2024` 把这一对应称为*状态空间对偶*。把 :eqref:`eq_ms-semiseparable` 当作逐步循环来求值，运算量是 $O(T d_v d_k)$，内存是 $O(d_v d_k)$；经由完整的 $T \times T$ 矩阵 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 来求值，则是并行的矩阵乘法，运算量 $O(T^2(d_k + d_v))$，内存 $O(T^2)$。我们把两种形式都明确写出来，先写顺序的逐步循环 `linear_attention_recurrent`：

```{.python .input #matrix-state-unrolling-with-decay-1}
%%tab pytorch
def linear_attention_recurrent(Q, K, V, a):
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, step by step."""
    S, outputs = Q.new_zeros(V.shape[-1], K.shape[-1]), []
    for q, k, v, a_t in zip(Q, K, V, a):
        S = a_t * S + torch.outer(v, k)
        outputs.append(S @ q)
    return torch.stack(outputs)
```

```{.python .input #matrix-state-unrolling-with-decay-1}
%%tab jax
def linear_attention_recurrent(Q, K, V, a):
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, step by step."""
    def step(S, inputs):
        q, k, v, a_t = inputs
        S = a_t * S + jnp.outer(v, k)
        return S, S @ q
    S0 = jnp.zeros((V.shape[-1], K.shape[-1]))
    return jax.lax.scan(step, S0, (Q, K, V, a))[1]
```

接下来，`decay_mask(log_a)` 用累积和构成下三角衰减矩阵 $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$，于是 `linear_attention_dual` 可以一次算出所有位置上的 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$：

```{.python .input #matrix-state-unrolling-with-decay-2}
%%tab pytorch
def decay_mask(log_a):  #@save
    """L[t, s] = a_{s+1} * ... * a_t for s <= t, and 0 for s > t."""
    cum = log_a.cumsum(-1)
    log_L = cum[..., :, None] - cum[..., None, :]  # Sum of log a over (s, t]
    causal = torch.ones(log_L.shape[-2:], dtype=torch.bool,
                        device=log_a.device).tril()
    return torch.exp(log_L.masked_fill(~causal, -torch.inf))

def linear_attention_dual(Q, K, V, a):
    """The same outputs as Y = (L * Q K^T) V, all positions at once."""
    return (decay_mask(torch.log(a)) * (Q @ K.T)) @ V
```

```{.python .input #matrix-state-unrolling-with-decay-2}
%%tab jax
def decay_mask(log_a):  #@save
    """L[t, s] = a_{s+1} * ... * a_t for s <= t, and 0 for s > t."""
    cum = log_a.cumsum(-1)
    log_L = cum[..., :, None] - cum[..., None, :]  # Sum of log a over (s, t]
    causal = jnp.tril(jnp.ones(log_L.shape[-2:], dtype=bool))
    return jnp.exp(jnp.where(causal, log_L, -jnp.inf))

def linear_attention_dual(Q, K, V, a):
    """The same outputs as Y = (L * Q K^T) V, all positions at once."""
    return (decay_mask(jnp.log(a)) * (Q @ K.T)) @ V
```

### 分块计算（Chunked Computation）

两种纯形式对 GPU 上的训练（training）都不理想：词元级的循环要跑 $T$ 个细小的顺序步骤，而完整的对偶形式会为每个头物化一个 $T \times T$ 矩阵。*分块*取两者之长，把序列划分成 $T / m$ 个长度为 $m$ 的块（:numref:`fig_ms-semiseparable`）。因为任何跨块衰减 $L_{ts}$ 都分解成（键衰减到它所在块的末尾）$\times$（中间各块的衰减）$\times$（查询从它所在块的开头算起的衰减），$\mathbf{L}$ 的每一个非对角块秩都是 $1$，而 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 的每一个非对角块秩至多是 $d_k$，并且被跨过块边界携带的那份 $d_v \times d_k$ 状态矩阵完整概括（练习 :exref:`ex_ms-rank-one`）。

![随机衰减下 :eqref:`eq_ms-semiseparable` 的掩码 $\mathbf{L}$，已经划分成块。对角块（蓝框）是并行算出的小型掩码注意力乘积。对角线以下的每一块（橙框）在 $\mathbf{L}$ 中秩为一，在 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 中秩至多为 $d_k$，并由一块传给下一块的状态计入（箭头）；阴影随着衰减一层层复合而变淡。](../img/mdl-modernrnn-semiseparable.svg)
:label:`fig_ms-semiseparable`

在每个块内把位置从 $1$ 编到 $m$，`chunked_linear_attention` 分三步成批进行：

1. **块内（对角块）：** 在每个长度为 $m$ 的块内，用它自己的 $m \times m$ 衰减掩码，并行地求对偶形式 :eqref:`eq_ms-semiseparable`。
2. **跨块（块边界上的状态）：** 令 $\gamma^{(c)} = a_1 \cdots a_m$ 为块 $c$ 的总衰减。块 $c$ 末尾的状态满足块这一级的线性循环

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   `d2l.linear_scan` 在全部 $T / m$ 个块上、用 $\lceil \log_2(T/m) \rceil$ 轮把它算完。
3. **过去状态的读出（非对角块）：** 把 $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$ 加到块 $c$ 里的每一个位置 $t$ 上。

于是几乎全部浮点运算（FLOP）都是稠密（dense）矩阵乘法，工作内存的峰值从 $O(T^2)$ 降到 $O(Tm + (T/m) d_v d_k)$。

```{.python .input #matrix-state-chunked-computation-1}
%%tab pytorch
def chunked_linear_attention(Q, K, V, log_a, chunk_size):  #@save
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v); log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    log_a = log_a.reshape(B, T // m, m)
    # 1. Within chunks: the dual form, one m x m mask per chunk
    Y = (decay_mask(log_a) * (Q @ K.mT)) @ V
    # 2. Across chunks: S^(c) = gamma^(c) S^(c-1) + sum_t L_mt v_t k_t^T
    cum = log_a.cumsum(-1).unsqueeze(-1)  # Log decay from the chunk's start
    writes = V.mT @ (K * torch.exp(cum[:, :, -1:] - cum))
    S = d2l.linear_scan(torch.exp(cum[:, :, -1:]), writes)  # At chunk ends
    S = torch.cat([torch.zeros_like(S[:, :1]), S[:, :-1]], 1)  # At the starts
    # 3. Every step reads the state at its chunk's start, decayed to it
    return (Y + (Q * torch.exp(cum)) @ S.mT).reshape(B, T, -1)
```

```{.python .input #matrix-state-chunked-computation-1}
%%tab jax
def chunked_linear_attention(Q, K, V, log_a, chunk_size):  #@save
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v); log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    log_a = log_a.reshape(B, T // m, m)
    # 1. Within chunks: the dual form, one m x m mask per chunk
    Y = (decay_mask(log_a) * (Q @ K.mT)) @ V
    # 2. Across chunks: S^(c) = gamma^(c) S^(c-1) + sum_t L_mt v_t k_t^T
    cum = log_a.cumsum(-1)[..., None]  # Log decay from the chunk's start
    writes = V.mT @ (K * jnp.exp(cum[:, :, -1:] - cum))
    S = d2l.linear_scan(jnp.exp(cum[:, :, -1:]), writes)  # At chunk ends
    S = jnp.concatenate([jnp.zeros_like(S[:, :1]), S[:, :-1]], 1)  # Starts
    # 3. Every step reads the state at its chunk's start, decayed to it
    return (Y + (Q * jnp.exp(cum)) @ S.mT).reshape(B, T, -1)
```

我们来核验：顺序循环、完整的对偶形式，以及块大小取 $m \in \{16, 64, 256\}$ 的分块算法，在长度 $T = 512$ 的序列上一致到 float32 精度。

```{.python .input #matrix-state-chunked-computation-2}
%%tab pytorch
gen = torch.Generator().manual_seed(0)  # Local: later training stays unseeded
T, d_k, d_v = 512, 64, 64
Q, K, V = (torch.randn(T, d, generator=gen) for d in (d_k, d_k, d_v))
a = 0.8 + 0.19 * torch.rand(T, generator=gen)  # Decays in (0.8, 0.99)
Y = linear_attention_recurrent(Q, K, V, a)
forms = {'dual form': linear_attention_dual(Q, K, V, a)}
for m in (16, 64, 256):
    forms[f'chunks of {m}'] = chunked_linear_attention(
        Q[None], K[None], V[None], torch.log(a)[None], m)[0]
for name, Y_form in forms.items():
    print(f'{name:13s} relative deviation from the recurrence: '
          f'{(Y_form - Y).abs().max() / Y.abs().max():.1e}')
```

```{.python .input #matrix-state-chunked-computation-2}
%%tab jax
T, d_k, d_v = 512, 64, 64
key_q, key_k, key_v, key_a = jax.random.split(jax.random.key(0), 4)
Q, K = jax.random.normal(key_q, (T, d_k)), jax.random.normal(key_k, (T, d_k))
V = jax.random.normal(key_v, (T, d_v))
a = 0.8 + 0.19 * jax.random.uniform(key_a, (T,))  # Decays in (0.8, 0.99)
with jax.default_matmul_precision('highest'):  # Full float32, not TF32
    Y = linear_attention_recurrent(Q, K, V, a)
    forms = {'dual form': linear_attention_dual(Q, K, V, a)}
    for m in (16, 64, 256):
        forms[f'chunks of {m}'] = chunked_linear_attention(
            Q[None], K[None], V[None], jnp.log(a)[None], m)[0]
for name, Y_form in forms.items():
    print(f'{name:13s} relative deviation from the recurrence: '
          f'{jnp.abs(Y_form - Y).max() / jnp.abs(Y).max():.1e}')
```

三种形式一致到相对误差 $\sim 10^{-6}$（练习 :exref:`ex_ms-operations` 分析最优的块大小 $m$）。

## 门控线性注意力层（A Gated Linear Attention Layer）

### 这一层（The Layer）

`GatedLinearAttention` 把多头的分块线性注意力包成一个序列混合器（sequence mixer）。对每个头 $h$，它计算依赖于输入的标量衰减 $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$，偏置（bias）经由 `init_decays` 初始化，使初始时间尺度（timescale）$\tau_h$（$a_{t,h} \approx e^{-1/\tau_h}$）在各头之间按对数均匀（log-uniform）分布，跨越 $[4, 256]$ 步。

```{.python .input #matrix-state-the-layer-1}
%%tab pytorch
class GatedLinearAttention(nn.Module):  #@save
    """Multi-head linear attention with one input-dependent decay per head."""
    def __init__(self, num_hiddens, num_heads, chunk_size=16, conv_width=4,
                 timescales=(4, 256)):
        super().__init__()
        d = num_hiddens
        self.num_heads, self.chunk_size = num_heads, chunk_size
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, conv_width, groups=3 * d,
                              padding=conv_width - 1)  # One filter per channel
        self.W_a = nn.Linear(d, num_heads)  # Decay gate, one per head
        self.W_g = nn.Linear(d, d)  # Output gate
        self.W_o = nn.Linear(d, d, bias=False)
        d2l.init_lecun(self)
        self.init_decays(*timescales)  # Memories of 4 to 256 steps by default

    def init_decays(self, tau_min, tau_max):
        """Start the decays at exp(-1/tau), tau log-uniform in range."""
        b = self.W_a.bias
        tau = torch.logspace(math.log10(tau_min), math.log10(tau_max), len(b))
        with torch.no_grad():  # log sigmoid(b) = -1 / tau
            b.copy_(-torch.log(torch.expm1(1 / tau)))
```

```{.python .input #matrix-state-the-layer-1}
%%tab jax
class GatedLinearAttention(nnx.Module):  #@save
    """Multi-head linear attention with one input-dependent decay per head."""
    def __init__(self, num_hiddens, num_heads, chunk_size=16, conv_width=4,
                 timescales=(4, 256), *, rngs):
        d = num_hiddens
        self.num_heads, self.chunk_size = num_heads, chunk_size
        self.W_qkv = nnx.Linear(d, 3 * d, use_bias=False, rngs=rngs)
        self.conv = nnx.Conv(3 * d, 3 * d, (conv_width,),  # Causal, one
                             feature_group_count=3 * d,  # filter per channel
                             padding=((conv_width - 1, 0),), rngs=rngs)
        self.W_a = nnx.Linear(d, num_heads, rngs=rngs)  # Decay, per head
        self.W_g = nnx.Linear(d, d, rngs=rngs)  # Output gate
        self.W_o = nnx.Linear(d, d, use_bias=False, rngs=rngs)
        self.init_decays(*timescales)  # Memories of 4 to 256 steps by default

    def init_decays(self, tau_min, tau_max):
        """Start the decays at exp(-1/tau), tau log-uniform in range."""
        b = self.W_a.bias
        tau = jnp.logspace(math.log10(tau_min), math.log10(tau_max), len(b))
        b[...] = -jnp.log(jnp.expm1(1 / tau))  # log sigmoid(b) = -1 / tau
```

我们把记忆更新单独放进 `memory` 方法，这样 :numref:`sec_deltanet` 可以子类化 `GatedLinearAttention`，换上 delta 规则（delta rule），而不必把这一块的其余部分再写一遍。`heads_to_batch` 与 `batch_to_heads` 把注意力头那一根轴折进批量（batch）轴，再展开回来。

```{.python .input #matrix-state-the-layer-3}
%%tab pytorch
def heads_to_batch(Z, num_heads):  #@save
    """(batch_size, T, num_heads * e) -> (batch_size * num_heads, T, e)."""
    B, T, _ = Z.shape
    return Z.reshape(B, T, num_heads, -1).transpose(1, 2).flatten(0, 1)

def batch_to_heads(Y, batch_size):  #@save
    """(batch_size * num_heads, T, e) -> (batch_size, T, num_heads * e)."""
    _, T, e = Y.shape
    return Y.reshape(batch_size, -1, T, e).transpose(1, 2).flatten(2)

@d2l.add_to_class(GatedLinearAttention)  #@save
def decays(self, X):
    """Log decays, (batch_size * num_heads, T)."""
    return heads_to_batch(F.logsigmoid(self.W_a(X)), self.num_heads)[..., 0]

@d2l.add_to_class(GatedLinearAttention)  #@save
def memory(self, X, Q, K, V, log_a):
    """Outputs of the decayed matrix memory of every head. X is unused here;
    the delta rule of the next section reads its write strengths from it."""
    return chunked_linear_attention(Q, K, V, log_a, self.chunk_size)
```

```{.python .input #matrix-state-the-layer-3}
%%tab jax
def heads_to_batch(Z, num_heads):  #@save
    """(batch_size, T, num_heads * e) -> (batch_size * num_heads, T, e)."""
    B, T, _ = Z.shape
    return Z.reshape(B, T, num_heads, -1).swapaxes(1, 2).reshape(
        B * num_heads, T, -1)

def batch_to_heads(Y, batch_size):  #@save
    """(batch_size * num_heads, T, e) -> (batch_size, T, num_heads * e)."""
    _, T, e = Y.shape
    return Y.reshape(batch_size, -1, T, e).swapaxes(1, 2).reshape(
        batch_size, T, -1)

@d2l.add_to_class(GatedLinearAttention)  #@save
def decays(self, X):
    """Log decays, (batch_size * num_heads, T)."""
    return heads_to_batch(jax.nn.log_sigmoid(self.W_a(X)),
                          self.num_heads)[..., 0]

@d2l.add_to_class(GatedLinearAttention)  #@save
def memory(self, X, Q, K, V, log_a):
    """Outputs of the decayed matrix memory of every head. X is unused here;
    the delta rule of the next section reads its write strengths from it."""
    return chunked_linear_attention(Q, K, V, log_a, self.chunk_size)
```

在前向传播（forward pass）里（:numref:`fig_ms-gla-layer`）：

1. 宽度为 4 的逐通道（depthwise）因果卷积（causal convolution）与 SiLU 把相邻词元混进 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$，于是位置 $t$ 的值词元可以在单独一层之内直接绑定到位置 $t - 1$ 的键词元（:numref:`sec_hybrids` 对这个卷积做消融（ablation））。
2. 查询和键做 $\ell_2$ 归一化（normalization），成为单位长度（与 :eqref:`eq_ms-capacity-law` 的设定一致）。
3. 每个头的读出做均方根归一化（root mean square normalization, RMSNorm），由 $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ 门控，再投影回宽度 $d$ :cite:`Yang.Wang.Shen.ea.2024`。

![门控线性注意力层。一次投影加上一次短的因果卷积，给出每个头的查询、键和值；另一次投影给出每个头的衰减 $a_t$。矩阵记忆按块计算。它的读出在每个头上做均方根归一化，乘上一个由输入算出的门，再投影回宽度 $d$。](../img/mdl-modernrnn-gla-layer.svg)
:label:`fig_ms-gla-layer`

```{.python .input #matrix-state-the-layer-2}
%%tab pytorch
@d2l.add_to_class(GatedLinearAttention)  #@save
def forward(self, X):  # X: (batch_size, num_steps, num_hiddens)
    B, T = X.shape[:2]
    QKV = self.conv(self.W_qkv(X).mT)[..., :T].mT  # Causal: drop the tail
    Q, K, V = (heads_to_batch(Z, self.num_heads)
               for Z in F.silu(QKV).chunk(3, -1))
    Q, K = F.normalize(Q, dim=-1), F.normalize(K, dim=-1)  # Unit length
    Y = self.memory(X, Q, K, V, self.decays(X))  # (B * num_heads, T, d / h)
    Y = F.rms_norm(Y, Y.shape[-1:], eps=1e-6)  # Unit RMS per head
    return self.W_o(batch_to_heads(Y, B) * F.silu(self.W_g(X)))
```

```{.python .input #matrix-state-the-layer-2}
%%tab jax
@d2l.add_to_class(GatedLinearAttention)  #@save
def __call__(self, X):  # X: (batch_size, num_steps, num_hiddens)
    QKV = jax.nn.silu(self.conv(self.W_qkv(X)))
    Q, K, V = (heads_to_batch(Z, self.num_heads)
               for Z in jnp.split(QKV, 3, -1))
    Q, K = (Z / jnp.maximum(jnp.linalg.norm(Z, axis=-1, keepdims=True), 1e-12)
            for Z in (Q, K))  # Unit length
    Y = self.memory(X, Q, K, V, self.decays(X))  # (B * num_heads, T, d / h)
    Y = Y / jnp.sqrt((Y ** 2).mean(-1, keepdims=True) + 1e-6)  # Unit RMS
    return self.W_o(batch_to_heads(Y, X.shape[0]) * jax.nn.silu(self.W_g(X)))
```

### 联想回忆（Associative Recall）

训练好的神经网络（neural network），是否按照为随机键导出的 $O(d_k d_v)$ 容量定律去填充它的矩阵状态？我们用合成的*多查询联想回忆*基准来检验这一点 :cite:`Arora.Eyuboglu.Timalsina.ea.2024`。每条序列先给出 $n$ 个键值对（一个互不相同的键词元，后面跟一个从 4 个类别（class）里抽取的值词元），可以再加填充词元，最后把全部 $n$ 个键以随机顺序再次作为查询。（选项 `num_rebound` 与 `gap` 用一个新值覆写一部分键，用在 :numref:`sec_deltanet` 里。）

```{.python .input #hybrids-associative-recall-1}
%%tab pytorch, jax
def associative_recall(rng, batch_size, num_pairs, num_keys=512,  #@save
                       num_values=4, num_steps=256, num_rebound=0, gap=None):
    """Key-value pairs, filler, then every key again as a query. The first
    num_rebound keys are written twice, the second time with a new value,
    at any later write or, given gap, gap writes after the first one.
    Returns the tokens (values, then keys, then the filler), the latest
    value of each query's key, and a mask of the queries for rebound keys."""
    n, r = num_pairs, num_rebound
    keys = np.argsort(rng.random((batch_size, num_keys)), 1)[:, :n]
    values = rng.integers(0, num_values, (batch_size, n + r))
    values[:, n:] = (values[:, :r] + rng.integers(  # A new value
        1, num_values, (batch_size, r))) % num_values
    if gap is None:  # Random write order, each second write after the first
        slots = np.argsort(rng.random((batch_size, n + r)), 1)
        slots[:, :r], slots[:, n:] = (np.minimum(slots[:, :r], slots[:, n:]),
                                      np.maximum(slots[:, :r], slots[:, n:]))
    else:  # First writes in random order, second ones gap first writes later
        first = np.argsort(rng.random((batch_size, n)), 1)
        times = np.concatenate([first, first[:, :r] + gap - 0.5], 1)
        slots = np.argsort(np.argsort(times, 1), 1)
    X = np.full((batch_size, num_steps), num_values + num_keys)  # Filler
    rows = np.arange(batch_size)[:, None]
    X[rows, 2 * slots] = num_values + np.concatenate([keys, keys[:, :r]], 1)
    X[rows, 2 * slots + 1] = values
    order = np.argsort(rng.random((batch_size, n)), 1)  # Queries
    X[:, -n:] = num_values + np.take_along_axis(keys, order, 1)
    latest = np.concatenate([values[:, n:], values[:, r:n]], 1)
    return X, np.take_along_axis(latest, order, 1), order < r
```

我们来看一条短序列，它有 4 对、以及 1 个重新绑定（rebinding）的键（词元 `0..3` 是值，`4..515` 是键，`516` 是填充）：

```{.python .input #matrix-state-associative-recall-1}
%%tab pytorch, jax
X, Y, rebound = associative_recall(np.random.default_rng(0), 1, 4,
                                   num_steps=16, num_rebound=1)
print('tokens: ', X[0])
print('answers:', Y[0], ' written twice:', rebound[0])
```

我们把训练套件（harness）`train_recall` 存下来。它用 AdamW 把模型训练 2,000 步（峰值学习率（learning rate）$0.01$，带余弦预热（cosine warmup）），在键值对负载 $n \in \{4, 8, 16, 32, 64\}$ 上循环，并在每个负载上用 1,024 条新序列评估回忆。

```{.python .input #hybrids-the-recall-sweep-1}
%%tab pytorch
def train_recall(model, pairs=(4, 8, 16, 32, 64), num_updates=2000,  #@save
                 **task):
    """Train on associative recall (task: options of associative_recall)
    with a cycling number of pairs, 256 sequences per update, AdamW at peak
    rate 0.01; return the accuracy per number of pairs."""
    rng = np.random.default_rng()
    length = lambda n: 32 * math.ceil(
        (3 * n + 2 * task.get('num_rebound', 0)) / 32)
    data = lambda n, size: associative_recall(
        rng, size, n, num_steps=length(n), **task)[:2]
    model.to(d2l.try_gpu())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2,
                                  weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: (
        d2l.cosine_warmup(t, num_updates, num_updates // 10)))
    d2l.train_queries(model, lambda step: data(pairs[step % len(pairs)],
                      256), num_updates, optimizer, scheduler)
    return {n: float(d2l.query_accuracy(model, *data(n, 1024)))
            for n in pairs}
```

```{.python .input #hybrids-the-recall-sweep-1}
%%tab jax
def train_recall(model, pairs=(4, 8, 16, 32, 64), num_updates=2000,  #@save
                 **task):
    """Train on associative recall (task: options of associative_recall)
    with a cycling number of pairs, 256 sequences per update, AdamW at peak
    rate 0.01; return the accuracy per number of pairs."""
    rng = np.random.default_rng()
    length = lambda n: 32 * math.ceil(
        (3 * n + 2 * task.get('num_rebound', 0)) / 32)
    data = lambda n, size: associative_recall(
        rng, size, n, num_steps=length(n), **task)[:2]
    schedule = lambda t: 1e-2 * d2l.cosine_warmup(t, num_updates,
                                                  num_updates // 10)
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, weight_decay=0.01)), wrt=nnx.Param)
    d2l.train_queries(model, lambda step: data(pairs[step % len(pairs)],
                      256), num_updates, optimizer)
    return {n: float(d2l.query_accuracy(model, *data(n, 1024)))
            for n in pairs}
```

为了在*不*改变模型宽度或参数（parameter）个数的前提下改变矩阵状态的容量，我们在 `memory_model(num_heads)` 里把一个两块的 `SeqLM` 固定在宽度 $d = 32$，再把宽度划分成 $h \in \{8, 4, 2\}$ 个头，维度 $e = d / h \in \{4, 8, 16\}$：

```{.python .input #matrix-state-associative-recall-2}
%%tab pytorch
def memory_model(num_heads, num_hiddens=32, vocab_size=4 + 128 + 1):
    """Two blocks of gated linear attention; tokens: values, keys, filler."""
    return d2l.SeqLM(vocab_size, num_hiddens, [GatedLinearAttention(
        num_hiddens, num_heads, timescales=(256, 2048)) for _ in range(2)])
```

```{.python .input #matrix-state-associative-recall-2}
%%tab jax
def memory_model(num_heads, num_hiddens=32, vocab_size=4 + 128 + 1):
    """Two blocks of gated linear attention; tokens: values, keys, filler."""
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    return d2l.SeqLM(vocab_size, num_hiddens, [GatedLinearAttention(
        num_hiddens, num_heads, timescales=(256, 2048), rngs=rngs)
        for _ in range(2)], rngs=rngs)
```

因为每个头维护一个 $e \times e$ 的状态矩阵，每层的状态条目总数按 $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$ 缩放，而参数总数几乎不变（约 $37{,}000$）。我们用 `train_recall` 把每种头配置训练两遍：

```{.python .input #matrix-state-associative-recall-3}
%%tab pytorch, jax
recall = {}
for num_heads in (8, 4, 2):
    d_h = 32 // num_heads
    name = f'{num_heads} heads of {d_h}, {num_heads * d_h ** 2} entries'
    models = [memory_model(num_heads) for _ in range(2)]
    recall[name] = [train_recall(model, num_keys=128) for model in models]
    print(f'{name:26s} {d2l.num_params(models[0]):,} parameters')
```

把平均的回忆准确率相对对数 $n \in \{4, 8, 16, 32, 64\}$ 画出来并列成表，可以看出检索容量怎样随状态条目总数缩放：

```{.python .input #matrix-state-associative-recall-4}
%%tab pytorch, jax
pairs = list(recall[name][0])
d2l.plot(pairs, [[np.mean([run[n] for run in runs]) for n in pairs]
                 for runs in recall.values()], 'pairs in the sequence',
         'recall, mean of two runs', legend=list(recall), xscale='log',
         ylim=(0.2, 1.02), fmts=('-o', '-s', '-^'), figsize=(4.5, 3))
d2l.plt.xticks(pairs, pairs)  # Ticks at the numbers of pairs
print(f'{"pairs":26s}', ''.join(f'{n:>11d}' for n in pairs))
for name, runs in recall.items():
    print(f'{name:26s}', ''.join(f'{runs[0][n]:6.2f}/{runs[1][n]:.2f}'
                                 for n in pairs))
```

三种配置都能解出 4 对（$\ge 98\%$）。随着对数负载增长，回忆直接随状态条目缩放：把状态容量从 128 个条目（$8 \times 4^2$）加倍到 256 个条目（$4 \times 8^2$），在给定准确率下能够回忆的对数大约加倍（64 对时从 $\sim 0.50$ 升到 $\sim 0.75$），而 512 个条目（$2 \times 16^2$）在所有 $\ge 16$ 的负载上都优于 128 个条目。

加法矩阵记忆还剩下一处结构性的缺陷：写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 只是*加*到 $\mathbf{k}_t$ 之下已经存着的那个值上。如果一个键第二次被绑定到一个新值，查询这个键得到的是旧值与新值的叠加（superposition）。教这份记忆去*覆写*一个键的值，是 :numref:`sec_deltanet` 的主题。

## 小结

取矩阵值的状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 以外积写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 存储键值对，并用线性查询 $\mathbf{S}_t \mathbf{q}_t$ 把它们取回来。展开之后，这条循环就是因果线性注意力——而 Mamba 的选择性状态空间模型是其中键为 $\mathbf{B}_t$、查询为 $\mathbf{C}_t$ 的一个实例。在随机单位键下，成对的串扰在 $n$ 次写入之后产生期望平方检索误差 $(n - 1)/d_k$，最近邻回忆的容量则随状态条目总数 $d_k d_v$ 缩放。每个头加上依赖于输入的标量衰减 $a_t \in (0, 1)$，旧的键值对会淡去，并与带因果掩码的线性注意力 $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ 构成*状态空间对偶*。把这个对偶形式按块求值，是把块内并行的矩阵乘法与块间的一次扫描（scan）合在一起，内存为 $O(T)$。在参数个数固定的多查询联想回忆上，把一层 `GatedLinearAttention` 的状态条目加倍，它能够回忆的对数大约也加倍；不过纯粹的加法写入仍然不能覆写一个先前已经绑定的键。

## 练习

1. **把 Mamba 看成一份矩阵记忆。** 在
   $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} +
   (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$
   这种形式下，其中
   $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
   \boldsymbol{\Lambda})$，衰减的对数是一张速率矩阵，它的第 $c$ 行被步长（step size）$\Delta_{t,c}$ 缩放。
    1. 在 $\boldsymbol{\Delta}_t$ 与速率 $\boldsymbol{\Lambda}$ 的什么条件下，$\mathbf{E}_t$ 是全 1 矩阵的标量倍，从而使更新具有 :eqref:`eq_ms-decay` 的形式？这些条件里，Mamba-2 施加了哪一些，又把什么保留为依赖于输入？
    1. 对本节的每一种衰减形式（RetNet、Mamba-2、门控线性注意力、Mamba），数一数：一个拥有 $d_v \times d_k$ 个条目的头，其衰减由每个词元的多少个依赖于输入的数决定。
   :exlabel:`ex_ms-mamba`

1. **秩一块。** 令 $p_t = a_1 a_2 \cdots a_t$ 为 :eqref:`eq_ms-semiseparable` 里那些衰减的乘积。
    1. 用这些 $p_t$ 表示 $L_{ts}$，并证明：$\mathbf{L}$ 的每一个子矩阵，只要它的行下标全都大于等于它的列下标，秩就是一。
    1. 由此推出，$\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 里每一个把某个块和更早的块耦合起来的块，秩至多是 $d_k$。指出 `chunked_linear_attention` 在什么地方施加这样一个块的查询侧衰减和键侧衰减。
    1. 若每个键坐标有自己的衰减，$\mathbf{S}_t = \mathbf{S}_{t-1} \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t \mathbf{k}_t^\top$，就不再有单独一张掩码 $\mathbf{L}$ 去乘 $\mathbf{Q}\mathbf{K}^\top$。写出查询 $t$ 与键 $s$ 的带衰减得分，并证明耦合两个块的那一块秩仍然至多是 $d_k$。
   :exlabel:`ex_ms-rank-one`

1. **清点运算。** 把一次乘加计为两次浮点运算，令 $d_k = d_v = d$，并只保留首项。
    1. 在长度 $T$、块大小 $m$ 下，清点循环形式、对偶形式和分块形式的运算量。把分块形式的计数拆成算法的三个部分。
    1. 证明：当 $m \le d$ 时，分块形式的代价至多是循环形式的一个小常数倍；并计算 $T = 4096$、$d = 64$、$m = 256$ 时分块运算量与对偶运算量之比。
    1. 把一份计算日程的运行时间写成它的运算量除以吞吐率 $P$，再加上每个顺序步骤的固定时间 $\tau$：循环形式有 $T$ 步，分块形式有 $T/m$ 步。求出使分块时间最小的块大小，并对 $T = 4096$、$d = 64$、每秒 $P = 10^{13}$ 次运算、$\tau = 5\,\mu\textrm{s}$ 算出它。这个模型预言，分块形式比循环形式快多少？
   :exlabel:`ex_ms-operations`

1. **相关的键。** ● 在 `matrix_memory` 里，$\rho > 0$ 的键是 $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\, \mathbf{c}$ 归一化之后的结果，其中 $\mathbf{g}_i$ 是独立的随机单位向量，$\mathbf{c}$ 是一个共享的单位向量。正文里的公式把两个不同键的重叠写成 $\rho^2 + \epsilon_{ij}$，其中 $\epsilon_{ij}$ 相互独立、均值为零、方差为 $(1-\rho^2)^2/d_k$，并假设值的均值为零。
    1. `matrix_memory` 的值来自一个有 256 个随机向量的码本，其均值 $\bar{\mathbf{v}}$ 并不恰好为零。证明：这会给期望平方误差加上一项，与 $(n-1)(n-2)\, \|\bar{\mathbf{v}}\|^2$ 成正比，并把你的完整预言和测到的误差比较。
    1. 把码本中心化（减去它的均值，再把每个条目重新归一化），并核验曲线向上弯的那一段消失了。
    1. 在 $d_k = 64$ 与 $d_k = 256$ 上，对 $\rho \in \{0, 0.25, 0.5, 0.75\}$ 测量误差和回忆。对哪些 $\rho$，更宽的键仍然有帮助？误差又在哪里接近 $(n-1)\rho^4$？
   :exlabel:`ex_ms-correlated-keys`

1. [code] **宽度不同的键和值。** ● 给 `matrix_memory` 一个它自己的值宽度 `d_v`，使码本里放的是 $\mathbb{R}^{d_v}$ 中 256 个随机单位向量。
    1. 保持 $n/(d_k d_v) = 1/32$，对 $(d_k, d_v) = (64, 64)$、$(256, 16)$ 和 $(16, 256)$ 测量回忆。回忆是否只取决于乘积 $d_k d_v$？
    1. 证明期望的平方读出误差不依赖于 $d_v$，因此它解释不了你测到的现象。
    1. 每一个码本条目大约被 $n/256$ 的键存着。证明：它们与被读取的那个键的重叠，会沿这个条目加上一个方差约为 $n/(256\, d_k)$ 的分量，并用它解释乘积定律在哪些形状上失效。
   :exlabel:`ex_ms-value-width`

1. [code] **把衰减看成滑动窗口。** ● 给 `matrix_memory` 加上常数衰减 $a$，使写在结尾之前 $\ell$ 步的那一对以权重 $a^\ell$ 进入最终的记忆。
    1. 在 $d_k = 64$、$n = 256$ 处，对 $a \in \{1, 0.99, 0.95, 0.9\}$，把最老的四分之一对和最新的四分之一对的回忆分开测量。衰减给了最新的那些对什么，又让最老的那些对付出什么代价？
    1. 仿照命题的证明，证明任意一个键上的期望平方干扰至多是 $1 / ((1-a^2)\, d_k)$。证明：平方信号 $a^{2\ell}$ 超过这个界的键值对，个数至多大约是 $d_k / e$，不论 $a < 1$ 取多少。
   :exlabel:`ex_ms-sliding-window`

[讨论](https://d2l.discourse.group/t/36783)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.6]{.kicker}

矩阵状态循环与门控线性注意力<br>**外积键值记忆 · 容量与干扰定律 · 状态空间对偶 · 分块训练**
:::
:::

::: {.slide title="从向量状态到联想的键值矩阵（From Vector States to Associative Key–Value Matrices）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$$

- **联想回忆：** 语言和代码不断地把一个键绑定到一个值（`rate = 0.05`），并在数百个词元之后把它取回来。
- **外积矩阵状态：** 把 $\mathbf{h}_t \in \mathbb{R}^d$ 升级为 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，写入按键寻址的秩 1 外积，并用 $\mathbf{S}_t \mathbf{q}_t$ 查询。
:::

::: {.col .fig}
@fig:ch12-mrnn-vector-vs-matrix-state
:::
:::
:::

::: {.slide title="外积写入与二维玩具里的串扰（Outer-Product Writes and Cross-Talk in Toy Dimension 2）"}
[几何直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S} = 3\,\mathbf{k}_1^\top + 5\,\mathbf{k}_2^\top \implies \mathbf{S}\mathbf{k}_1 = 3, \quad \mathbf{S}\mathbf{k}_2 = 5$$

- **直到 $d_k$ 个正交键都精确：** 在 $\mathbb{R}^2$ 里，正交的 $\mathbf{k}_1 = (1, 0)^\top$、$\mathbf{k}_2 = (0, 1)^\top$ 干扰为零（$\mathbf{k}_1^\top \mathbf{k}_2 = 0$）。
- **一旦 $n > d_k$ 就出现串扰：** 加上第三个键 $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$、$v_3 = 7$，会把 $7/\sqrt{2}$ 漏进 $\mathbf{S}\mathbf{k}_1 \approx 7.95$。
:::

::: {.col .fig}
@fig:ch12-mrnn-orthogonal-vs-crosstalk
:::
:::
:::

::: {.slide title="矩阵循环就是未归一化的线性注意力（Matrix Recurrence Is Unnormalized Linear Attention）"}
[左结合与右结合]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{y}_t = \Big(\sum_{s=1}^{t} \mathbf{v}_s \mathbf{k}_s^\top\Big)\mathbf{q}_t = \sum_{s=1}^{t} (\mathbf{k}_s^\top \mathbf{q}_t)\,\mathbf{v}_s$$

- **左结合（循环）：** 以每个词元 $O(d_v d_k)$ 的状态和 $O(d_v d_k)$ 的运算，累积 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$。
- **右结合（注意力）：** 跨块用并行的张量核心（Tensor Core）通用矩阵乘（GEMM）计算点积 $\mathbf{k}_s^\top \mathbf{q}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-left-vs-right-assoc
:::
:::
:::

::: {.slide title="随机单位键的精确检索误差定律（Exact Retrieval-Error Law for Random Unit Keys）"}
[信号与干扰]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}\mathbf{k}_j = \mathbf{v}_j + \sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\,\mathbf{v}_i, \qquad \mathbb{E}\,\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = \frac{n - 1}{d_k}$$

- **是拥挤，不是老化：** 对 $\mathbb{R}^{d_k}$ 中球面上的随机单位键，每一个已存储的对都承受期望平方误差 $(n - 1)/d_k$。
- **一维码本投影：** 沿任何一个错误的码本向量 $\mathbf{c} \in \mathbb{R}^{d_v}$，方差降到 $(n - 1)/(d_k d_v)$。
:::

::: {.col .fig}
@fig:ch12-mrnn-retrieval-error-law
:::
:::
:::

::: {.slide title="经验误差与码本回忆对对数负载 n（Empirical Error and Codebook Recall vs. Pair Load n）"}
[理论容量与测得容量]{.kicker}

测得的平方误差和最近邻回忆（256 个向量的码本），对照直线 $(n - 1)/d_k$：

@!matrix-state-interference-2
:::

::: {.slide title="为什么最近邻回忆随条目数 dk dv 缩放（Why Nearest-Neighbor Recall Scales with Entries dk dv）"}
[各向同性的误差投影]{.kicker}

看表里 $d_k = d_v = 64$ 那一行：在 $n = 64$ 对时，平方误差是 $(64-1)/64 \approx 1.0$（与单位信号 $\|\mathbf{v}_j\|^2 = 1$ 一样大），最近邻回忆却是 **$1.00$**（$n = 128$ 时为 $0.96$）。为什么？

- **在 $d_v$ 个值维度上各向同性地铺开：** 干扰向量的总平方范数 $\approx n / d_k$，但它在 $\mathbb{R}^{d_v}$ 里指向一个随机方向。
- **投到任何一个错误码本向量 $\mathbf{c} \in \mathbb{R}^{d_v}$ 上的一维投影：** 只有沿 $\mathbf{c}$ 的那个分量在和真值 $\mathbf{v}_j$ 竞争，而这一维投影的方差是：
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$
- **$O(d_k d_v)$ 的条目定律：** 当 $d_v = d_k$ 时，把 $d_k$ 加倍，状态条目 $d_k^2$ **变为四倍**，在大约 $95\%$ 的准确率下能够回忆的对数也**变为四倍**（$32 \to 128 \to 512$ 对）。
:::

::: {.slide title="陷阱：键的相关造成一个降不下去的地板（Pitfall: Key Correlation Creates an Irreducible Floor）"}
[各向异性的干扰]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)$$

- **重叠地板不会消失：** 当键以权重 $\rho > 0$ 共享一个公共方向 $\mathbf{c}$ 时，地板 $(n - 1)\rho^4$ 在 $d_k \to \infty$ 时也绝不缩小。
- **经验上的崩溃：** 在 $d_k = 64$、$\rho = 0.5$ 时，64 对的回忆从 $1.00$ 掉到 $0.49$。
:::

::: {.col .fig}
@fig:ch12-mrnn-correlated-key-cone
:::
:::
:::

::: {.slide title="用依赖于输入的衰减把干扰界住（Bounded-Interference Memory via Input-Dependent Decay）"}
[遗忘过期的键值对]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = a_t\, \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top, \qquad a_t \in (0, 1)$$

- **有效的滑动窗口：** 在常数衰减 $a$ 下，写于 $\ell$ 步之前的一对携带权重 $a^\ell$，求和为 $\frac{1}{1 - a}$（$a = 0.9$ 时是 $10$ 对；$a = 0.99$ 时是 $100$ 对）。
- **有界的稳态干扰：** 平方权重求和为 $\frac{1}{1 - a^2}$，于是在任何长度 $T$ 上，期望平方干扰都被 $\frac{1}{(1 - a^2)d_k}$ 界住。
:::

::: {.col .fig}
@fig:ch12-mrnn-sliding-window-decay
:::
:::
:::

::: {.slide title="把 Mamba 与 Mamba-2 看成带衰减的矩阵状态循环（Mamba and Mamba-2 as Decayed Matrix-State Recurrences）"}
[把状态空间模型与线性注意力统一起来]{.kicker}

把 Mamba 的选择性状态空间模型（§{sec_mamba}）的 $H$ 个通道状态 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ 按行叠成矩阵 $\mathbf{S}_t \in \mathbb{R}^{H \times N}$，露出的正是同一种外积记忆结构：

$$\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} + (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\,\mathbf{B}_t^\top, \qquad \mathbf{y}_t = \mathbf{S}_t \mathbf{C}_t$$

| 架构 | 值 $\mathbf{v}_t$ | 键 $\mathbf{k}_t$ 与查询 $\mathbf{q}_t$ | $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ 上的衰减结构 |
| :--- | :--- | :--- | :--- |
| **线性注意力** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 不衰减（$a_t = 1$） |
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 每个头一个固定标量 $a \in (0, 1)$ |
| **Mamba-2 / 标量门控线性注意力** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 每个头一个依赖于输入的标量 $a_t \in (0, 1)$ |
| **向量衰减的门控线性注意力** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | 按键坐标 $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$（$\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$） |
| **Mamba-1（§{sec_mamba}）** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | 逐元素的满矩阵 $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |
:::

::: {.slide title="状态空间对偶：循环对掩码对偶（State Space Duality (SSD): Recurrence vs. Masked Dual）"}
[原形式与对偶形式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{y}_t = \sum_{s=1}^{t} L_{ts}\,(\mathbf{k}_s^\top \mathbf{q}_t)\,\mathbf{v}_s \iff \mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\,\mathbf{V}$$

- **状态空间对偶（Dao 与 Gu，2024）：** $O(T d_v d_k)$ 的原始（primal）循环 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$，与 $O(T^2 d)$ 的带因果掩码的线性注意力对偶，算出完全相同的输出 $\mathbf{Y}$，其中 $L_{ts} = \prod_{r=s+1}^t a_r$。
:::

::: {.col .fig}
@fig:ch12-mrnn-ssd-duality
:::
:::
:::

::: {.slide title="块半可分结构与分块训练（Block-Semiseparable Structure and Chunked Training）"}
[硬件高效的分块]{.kicker}

::: {.cols .vc}
::: {.col}
把 $T$ 个词元划分成 $T/m$ 个长度为 $m$ 的块，就把张量核心的通用矩阵乘和线性缩放结合了起来：

1. **块内（蓝色对角的 $m \times m$ 块）：** 经由成批的矩阵乘法，在所有块上并行计算 $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$。
2. **块间扫描（橙色的非对角块）：** 因为 $L_{ts}$ 可以跨块边界分解，$\mathbf{L}$ 的每一个非对角块**秩为 $1$**（在 $\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$ 中秩 $\le d_k$）。在 $T/m$ 个块上扫描块末状态 $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$（大小 $d_v \times d_k$），需要 $\lceil\log_2(T/m)\rceil$ 轮。
3. **过去状态的读出：** 把 $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$ 加到块内的每个位置上。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-semiseparable.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="核验循环、对偶与分块三者等价（Verifying Equivalence of Recurrent, Dual, and Chunked）"}
[数值核验]{.kicker}

在 $T = 512$、$d_k = d_v = 64$ 上，比较顺序的 `linear_attention_recurrent`、完整的 $T \times T$ `linear_attention_dual`，以及 `chunked_linear_attention`（$m \in \{16, 64, 256\}$）：

@!matrix-state-chunked-computation-2

::: {.d2l-note}
三种算法一致到相对误差 $\sim 10^{-6}$，同时分块把工作内存的峰值从 $O(T^2)$ 降到 $O(Tm + (T/m)d_v d_k)$。
:::
:::

::: {.slide title="门控线性注意力（GLA）序列混合器（The Gated Linear Attention (GLA) Sequence Mixer）"}
[层的架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **宽度为 4 的因果卷积 + SiLU：** 在外积写入之前，把相邻的键词元和值词元 $(t-1, t)$ 绑在一起。
- **$\ell_2$ 归一化的 $\mathbf{Q}, \mathbf{K}$ 与对数均匀的衰减：** 强制键为单位范数，并使各头的初始视野 $\tau_h \in [4, 256]$。
- **逐头的 RMSNorm 与 SiLU 门：** 在输出投影 $\mathbf{W}_o$ 之前稳住读出的尺度。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-gla-block
:::
:::
:::

::: {.slide title="多查询联想回忆的基准设置（Multi-Query Associative Recall Benchmark Setup）"}
[合成压力测试]{.kicker}

训练好的神经网络是否服从为随机单位键导出的 $O(d_k d_v)$ 容量定律？我们在**多查询联想回忆**（Arora 等人，2024）上检验：

- **序列格式：** 先给出 $n$ 个键值对（键词元从 $128$ 个可能的键里取，互不相同，每个后面跟一个来自 $4$ 个类别的值词元），然后是填充词元，最后把全部 $n$ 个键以随机置换再次作为查询。

@!matrix-state-associative-recall-1
:::

::: {.slide title="在参数个数不变时改变状态条目（Varying State Entries at Constant Parameter Count）"}
[实验设计与结果]{.kicker}

我们把一个 2 块的 `SeqLM` 固定在宽度 $d = 32$（约 $37{,}000$ 个参数），并把宽度划分成 $h \in \{8, 4, 2\}$ 个头，维度 $d_h = 32/h \in \{4, 8, 16\}$。每个头持有一个 $d_h \times d_h$ 的矩阵，因此每层的状态条目总数按 $h \cdot d_h^2 \in \{128, 256, 512\}$ 缩放，而**参数个数几乎相同**：

@!matrix-state-associative-recall-4
:::

::: {.slide title="训练好的门控线性注意力服从矩阵容量定律——直到重新绑定（Trained GLA Obeys the Matrix Capacity Law—Until Rebound）"}
[解读回忆，以及下一步]{.kicker}

多查询回忆曲线证实了这条理论缩放定律，也露出还剩的一处缺陷：

- **容量随状态条目 $h \cdot d_h^2$ 缩放：** 在 $4$ 对时，三种头配置都达到 $\ge 98\%$ 的准确率。在 $64$ 对时，把状态条目从 $128$（$8 \times 4^2$）加倍到 $256$（$4 \times 8^2$），回忆从 $\sim 0.50$ 升到 $\sim 0.75$——在不增加任何一个可训练参数的情况下，固定准确率水平下能够回忆的对数大约加倍。
- **加法覆写的缺陷：** 因为 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 只是把外积*加*上去，把一个已有的键 $\mathbf{k}$ 绑定到新值 $\mathbf{v}^{\text{new}}$，取回的是旧值与新值的叠加。教矩阵状态**先读后写**，是 §{sec_deltanet} 的目标。
:::

::: {.slide title="概念检查：容量、分块内存与对偶（Concept Check: Capacity, Chunk Memory, and Duality）"}
[检查你的理解]{.kicker}

把下面三个问题算出来：

1. 在宽度 $d = 256$ 上，比较一个 8 头 `GatedLinearAttention` 层（$d_h = 32$）与一个 4 头的层（$d_h = 64$）每层的状态条目。哪一个存得下更多键值对，差几倍？
2. 对一个头，$T = 4{,}096$、$d_k = d_v = 64$、用 `float32`（$4$ 字节），完整的 $T \times T$ 对偶掩码 $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ 占多少内存，与块大小 $m = 64$ 的分块求值相比如何？
3. 在常数衰减 $a = 0.95$ 下，保留下来的过去键值对的有效个数 $1/(1 - a)$ 是多少？在 $d_k = 64$ 时，期望平方干扰的上界 $1/((1 - a^2)d_k)$ 又是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $32 \times 32$ 的 $8$ 个头持有 $8 \times 1{,}024 = \mathbf{8{,}192\text{ 个条目}}$；$64 \times 64$ 的 $4$ 个头持有 $4 \times 4{,}096 = \mathbf{16{,}384\text{ 个条目}}$——**状态条目是两倍，键值对容量约 $2\times$**，而 $W_{qkv}$ 的参数个数完全相同。
2. 完整的对偶矩阵：$4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$；分块（$64$ 个 $64 \times 64$ 的掩码块，加上 $64$ 个 $64 \times 64$ 的块状态）：$2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$（小 $32$ 倍，并随 $T$ 线性缩放）。
3. 有效窗口：$1/(1 - 0.95) = \mathbf{20\text{ 对}}$；稳态干扰上界：$1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$。
:::
:::

::: {.slide title="小结：矩阵状态循环与线性注意力（Summary: Matrix-State Recurrences and Linear Attention）"}
[要点]{.kicker}

| 性质 / 机制 | 数学形式 | 缩放与建模角色 |
| :--- | :--- | :--- |
| **外积记忆** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$，$\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | 与因果线性注意力 $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ 等价 |
| **随机键的干扰** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | 各向同性的误差投到码本上，方差为 $(n-1)/(d_k d_v)$ |
| **回忆容量的缩放** | 每个头 $n_{\max} \propto d_k d_v$（每层 $d^2 / h$） | 在参数相同的情况下，更少、更宽的头按比例存储更多的对 |
| **状态空间对偶（SSD）** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$，$L_{ts} = \prod_{r=s+1}^t a_r$ | 把带衰减的矩阵循环和带掩码的线性注意力统一起来 |
| **分块训练** | 长度为 $m$ 的对角通用矩阵乘，加上 $(T/m)$ 步的扫描 | 利用秩 1 的非对角衰减块，得到 $O(T)$ 内存和张量核心的速度 |
:::
