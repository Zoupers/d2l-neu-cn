# delta 规则（The Delta Rule）
:label:`sec_deltanet`

:numref:`sec_matrix-state` 的加法矩阵记忆存储每一对新的键值对时，是把 $\mathbf{v}_t \mathbf{k}_t^\top$ 加到 $\mathbf{S}_{t-1}$ 里已有的内容上。只要每个键（key）只被绑定一次，这就行。真实的文本和代码却经常*重新绑定*（rebinding）键：程序先赋值 `rate = 0.05`，后来又改成 `rate = 0.07`；故事把一个人物从巴黎搬到罗马。在加法写入之下，查询一个被写过两次的键，得到的是它的旧值与新值之和，反复更新还会把最新的值埋在过期的值下面。固定大小的矩阵记忆怎样才能覆写某个键之下存着的值？

办法是*先读后写*：算出记忆目前对 $\mathbf{k}_t$ 的预测（$\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$），并且只写入预测误差 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。这条 *delta 规则*（delta rule）:cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` 在前向传播（forward pass）期间，对平方回忆（recall）损失 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 做一步在线（online）的梯度下降（gradient descent）。下面我们推导 delta 规则的投影几何，在随机键与相关键上既测量它重新绑定的好处，也测量它侵蚀信号的代价，再把它和标量衰减（decay）合进门控 DeltaNet（Gated DeltaNet）:cite:`Yang.Kautz.Hatamizadeh.2024`，用一次分块的三角求解来求值 :cite:`Yang.Wang.Zhang.ea.2024`，最后把序列记忆统一地看成在线回归（regression）的求解器。

```{.python .input #deltanet-the-delta-rule}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #deltanet-the-delta-rule}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 加法写入（Additive Writes）

### 一个被写了两次的键（A Key Written Twice）

先量化一下：键被重新绑定时，加法写入如何失败。若一个单位键 $\mathbf{k}$ 带着值 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ 被写了 $R$ 次，加法记忆返回的是它们不加权的和：

$$
\mathbf{S}\mathbf{k} = \mathbf{v}^{(1)} + \mathbf{v}^{(2)} + \cdots +
\mathbf{v}^{(R)},
$$
:eqlabel:`eq_dn-superposition`

再加上跨键的干扰 $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$。标量衰减 $a_t \in (0, 1)$ 会让较旧的值相对较新的值变弱，但它对*所有*同龄的键一视同仁——只写过一次的事实，和重新绑定的键上那些过期的值，淡去得一样快（练习 :exref:`ex_dn-decay`）。

为了把重新绑定和跨键干扰分开，`overwrite_recall` 在 $\mathbb{R}^{64}$ 里用 8 个彼此标准正交（orthonormal）的键做测试：每个键写 $R \in \{1, 2, 4, 8\}$ 次，值从一份 32 个向量的单位码本（codebook）里抽取，再测量 $\mathbf{S}\mathbf{k}$ 的最近码本邻居有多经常等于最新的值 $\mathbf{v}^{(R)}$。

```{.python .input #deltanet-a-key-written-twice-1}
%%tab pytorch, jax
def overwrite_recall(write, num_writes, d=64, num_keys=8, num_values=32,
                     trials=200, seed=0):
    """Recall of the latest value after every key is written num_writes
    times."""
    rng = np.random.default_rng(seed)
    codebook = rng.standard_normal((num_values, d))
    codebook /= np.linalg.norm(codebook, axis=1, keepdims=True)
    recall = 0
    for _ in range(trials):
        keys = np.linalg.qr(rng.standard_normal((d, num_keys)))[0].T  # Rows
        S = np.zeros((d, d))
        for _ in range(num_writes):
            ids = rng.integers(0, num_values, num_keys)
            for k, v in zip(keys, codebook[ids]):
                S = write(S, k, v)
        reads = keys @ S.T  # Row j is S k_j
        recall += ((reads @ codebook.T).argmax(1) == ids).mean() / trials
    return recall

additive = lambda S, k, v: S + np.outer(v, k)
writes = [1, 2, 4, 8]
print('additive:', ' '.join(f'{overwrite_recall(additive, R):.2f}'
                            for R in writes))
```

即便 $\mathbb{R}^{64}$ 里这 8 个标准正交的键之间干扰为零，加法回忆也从 $R = 1$ 时的 $1.00$ 掉到 $R = 2$ 时的 $0.51$（在两个被加起来的值之间抛一次硬币），再到 $R = 8$ 时的 $0.21$（练习 :exref:`ex_dn-order`）。

## 把写入看成梯度步（Writes as Gradient Steps）

### delta 规则（The Delta Rule）

要想替换绑定在 $\mathbf{k}_t$ 上的值，又尽量少扰动其他方向，我们度量记忆在到来的这一对 $(\mathbf{k}_t, \mathbf{v}_t)$ 上的平方预测误差：

$$
\ell_t(\mathbf{S}) = \tfrac{1}{2}\, \|\mathbf{S}\mathbf{k}_t -
\mathbf{v}_t\|^2,
$$
:eqlabel:`eq_dn-recall-loss`

再以步长（step size）$\beta_t$——也就是*写入强度*（write strength）——做一步梯度下降 $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t -
\mathbf{v}_t)\mathbf{k}_t^\top.
$$
:eqlabel:`eq_dn-delta`

这就是 *delta 规则* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`：读出当前预测 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$，再加上秩一校正 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。注意，这个梯度步发生在*前向传播内部*，训练（training）和推理（inference）时每一个词元（token）都做。对单位键 $\|\mathbf{k}_t\| = 1$，紧接 :eqref:`eq_dn-delta` 之后查询 $\mathbf{k}_t$，得到 $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$——$\beta_t = 1$ 时是精确替换，$\beta_t \in (0, 1)$ 时是一次凸组合（convex combination）。（对照之下，加法写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 是在线性对齐 $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$ 上的一步梯度上升，它没有饱和点。）

### 转移（The Transition）

从 :eqref:`eq_dn-delta` 里把 $\mathbf{S}_{t-1}$ 提出来，就露出作用在已有记忆上的矩阵转移：

$$
\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t
\mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top.
$$
:eqlabel:`eq_dn-transition`

对单位键 $\mathbf{k}_t$，对称矩阵 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 固定每一个与 $\mathbf{k}_t$ 正交的子空间（特征值（eigenvalue）$1$），并把方向 $\mathbf{k}_t$ 按特征值 $1 - \beta_t$ 缩放（:numref:`fig_dn-geometry`）：

- $\beta_t = 0$：恒等（不写入）；
- $\beta_t \in (0, 1)$：沿 $\mathbf{k}_t$ 部分收缩；
- $\beta_t = 1$：正交投影 $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$，在写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 之前把 $\mathbf{k}_t$ 分量完全擦掉；
- $\beta_t = 2$：Householder 反射 $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$（特征值 $-1$），沿 $\mathbf{k}_t$ 把符号反过来。

![转移 $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ 作用在向量 $\mathbf{s}$ 上，平面由单位键 $\mathbf{k}$ 和一个正交方向张成。沿 $\mathbf{k}$ 的分量被乘上 $1 - \beta$：$\beta = 0$ 时保留，$\beta = 0.5$ 时减半，$\beta = 1$ 时去掉，$\beta = 2$ 时反向。正交分量不变。](../img/mdl-modernrnn-delta-geometry.svg)
:label:`fig_dn-geometry`

由特征值 $1 - \beta_t\|\mathbf{k}_t\|^2$ 得出两件事：

1. **单位范数的键防止不稳定：** 当 $\|\mathbf{k}_t\| = 1$ 且 $\beta_t \in [0, 2]$ 时，转移的全部特征值都落在 $[-1, 1]$ 里，因此齐次的记忆状态不会按几何级数爆掉。
2. **负特征值使模 2 计数（奇偶性）成为可能：** 当 $\beta_t \in [0, 1]$ 时，转移的特征值全都非负，这在有限精度下无法在任意序列长度上跟踪奇偶性（parity）:cite:`Grazzi.Siems.Franke.ea.2025`。把 $\beta_t$ 延伸到 $2$，就允许反射（特征值 $-1$），每数到一个词元就翻转所存的状态，从而在任何长度上算出精确的奇偶性。:numref:`subsec_dn-state-tracking` 检验训练好的一层是否找得到这个解。

### 校正的代价（The Cost of Correction）

在标准正交的键上，$\beta_t = 1$ 擦掉重新绑定的键上那些过期的值，而不碰任何其他键。当 $n > d_k$、或者键是随机单位向量，从而不同的键 $\mathbf{k}_i$ 与 $\mathbf{k}_t$ 有非零重叠 $\mathbf{k}_t^\top \mathbf{k}_i$ 时，会发生什么？沿 $\mathbf{k}_t$ 的随后每一次 delta 步都会把 $\mathbf{v}_i \mathbf{k}_i^\top$ 的 $\mathbf{k}_t$ 分量投影掉，使键 $i$ 所存的信号每步收缩 $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$——于是在后来的 $m$ 次写入之后，旧的一对只留下 $(1 - 1/d_k)^m \approx e^{-m/d_k}$ 的信号。

为了看清有针对性的擦除何时有帮助、何时有害，`delta_rule(beta)` 实现在线的 delta 写入，`correction_cost` 则在宽度 $d = 64$ 上、跨多轮写入和多种键相关，同时测量平方读出误差和最近邻回忆：

```{.python .input #deltanet-what-correction-costs-1}
%%tab pytorch, jax
def delta_rule(beta):
    """The memory after writing the pairs in order with the delta rule."""
    def fit(K, V):
        S = np.zeros((V.shape[1], K.shape[1]))
        for k, v in zip(K, V):
            S = S + beta * np.outer(v - S @ k, k)
        return S
    return fit

def correction_cost(memories, num_keys, writes=1, orthonormal=False, rho=0,
                    d=64, num_values=256, trials=20, seed=0):
    """Squared read error and recall of the latest value when each of
    num_keys keys is written `writes` times, for each memory."""
    rng = np.random.default_rng(seed)
    unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    codebook = unit(rng.standard_normal((num_values, d)))
    error, recall = dict.fromkeys(memories, 0), dict.fromkeys(memories, 0)
    for _ in range(trials):
        if orthonormal:
            keys = np.linalg.qr(rng.standard_normal((d, num_keys)))[0].T
        else:  # Random unit keys that share one direction with weight rho
            keys = unit(np.sqrt(1 - rho**2) * unit(rng.standard_normal(
                (num_keys, d))) + rho * unit(rng.standard_normal(d)))
        ids = rng.integers(0, num_values, (writes, num_keys))  # Row = round
        K, V = np.tile(keys, (writes, 1)), codebook[ids.ravel()]
        for name, fit in memories.items():
            reads = keys @ fit(K, V).T  # Row j is S k_j
            error[name] += ((reads - codebook[ids[-1]]) ** 2).sum(1).mean()
            recall[name] += ((reads @ codebook.T).argmax(1) == ids[-1]).mean()
    return ({name: e / trials for name, e in error.items()},
            {name: r / trials for name, r in recall.items()})
```

我们比较四条记忆规则（`additive`、`delta, β = 1`、`delta, β = 0.5`，以及离线的 `least squares`，其中 `np.linalg.lstsq` 对所有对同时最小化 $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$），分三种情形：（1）8 个标准正交的键各写 4 次，（2）$n \in \{32, 64, 128, 256\}$ 个独立的随机单位键各写一次，（3）64 个相关的键（$\rho = 0.5$）各写一次：

```{.python .input #deltanet-what-correction-costs-2}
%%tab pytorch, jax
memories = {'additive': lambda K, V: V.T @ K,  # Sum of the v k^T
            'delta, β = 1': delta_rule(1), 'delta, β = 0.5': delta_rule(0.5),
            'least squares': lambda K, V: np.linalg.lstsq(K, V)[0].T}
cases = {'8 orthonormal keys, 4 writes': dict(num_keys=8, writes=4,
                                              orthonormal=True),
         **{f'{n} keys': dict(num_keys=n) for n in (32, 64, 128, 256)},
         '64 keys, ρ = 0.5': dict(num_keys=64, rho=0.5)}
results = {case: correction_cost(memories, **args)
           for case, args in cases.items()}
for i, measure in enumerate(['squared read error', 'recall']):
    print(f'{measure:28s}', ''.join(f'{name:>15s}' for name in memories))
    for case, result in results.items():
        print(f'{case:28s}', ''.join(f'{result[i][name]:15.2f}'
                                     for name in memories))
```

这张表把在线投影的权衡摆了出来：

- **重新绑定（`8 orthonormal keys, 4 writes`）：** `delta` 在 $\beta = 1$ 和 $\beta = 0.5$ 时回忆都是 $1.00$（平方误差分别为 $0.00$ 和 $0.33$），而 `additive` 和不加权的 `least squares` 把绑在每个键上的 4 个值取平均，得分只有 $0.28$。
- **相关的键（`64 keys, ρ = 0.5`）：** 因为每个键都共享一个公共方向，`additive` 把每一个值都堆到那个共享分量上（平方误差 $5.82$，回忆 $0.54$），而 `delta` 在写入之前先减去沿共享方向的预测（$\beta = 1$ 时回忆 $0.77$，$\beta = 0.5$ 时 $0.89$）。
- **拥挤的独立键（`128 keys`、`256 keys`）：** 这里 `delta, β = 1` 的平方误差比 `additive` 更低（$n = 128$ 时 $1.06$ 对 $1.99$），最近邻回忆却*更低*（$0.53$ 对 $0.96$）。为什么？因为把旧的读出朝 $\mathbf{0}$ 收缩，会把它们的平方误差朝 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ 压低，同时相对后来的对侵蚀掉早先那些对的信号。用更温和的步长 $\beta = 0.5$，平方误差更低（$0.67$），回忆也高得多（$0.82$）。这就促使我们把 $\beta_t$ 做成一个依赖于输入的门（gate）：覆写一个重新绑定的键时用 $\beta_t \approx 1$，积累事实时用更小的 $\beta_t$。

## 门控 DeltaNet（Gated DeltaNet）

### 衰减与校正（Decay and Correction）

因为 delta 规则只沿当前键 $\mathbf{k}_t$ 修改 $\mathbf{S}_{t-1}$，与近期的键正交的那些方向自己永远不会衰减。*门控 DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024` 把一个依赖于输入的标量衰减 $a_t \in (0, 1)$（负责全局遗忘）和 delta 规则的秩一方向更新（负责有针对性地覆写键）合在一起：

$$
\mathbf{S}_t = a_t\, \mathbf{S}_{t-1}(\mathbf{I} - \beta_t
\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top.
$$
:eqlabel:`eq_dn-gated`

两道门做的是不同的事，合在一起让这一层有三种方式对待一对新的键值（:numref:`fig_dn-gate-modes`）。$a_t$ 接近零时，这一层把已经存下的一切都清空，只留下新的一对，这正是话题转换时该有的反应。$a_t \approx 1$ 且 $\beta_t = 1$ 时，它替换当前键之下的值，正交的键原样不动，就像上面的重新绑定测试。$a_t \approx 1$ 而 $\beta_t$ 很小时，它只把读出朝新值挪一段，于是相似键下的几次写入被平均，而不是最后一次获胜。

![门控 DeltaNet 在一份 $2 \times 2$ 记忆上的一步，三组门的设置。箭头是沿当前键 $\mathbf{k}_t$（蓝）和沿一个正交键（紫）的读出，步前为虚线，步后为实线。接近零的衰减 $a_t$ 把记忆清空，只留下新的一对。当 $a_t \approx 1$ 时，写入强度 $\beta_t = 1$ 用 $\mathbf{v}_t$ 替换 $\mathbf{k}_t$ 之下的值，另一个键不动；很小的 $\beta_t$ 则只把读出朝 $\mathbf{v}_t$ 挪一段。](../img/mdl-modernrnn-gated-delta-modes.svg)
:label:`fig_dn-gate-modes`

### 分块计算（Chunked Computation）

因为转移 $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ 是一个 $d_k \times d_k$ 的矩阵而不是一个标量，朴素的词元级扫描会以 $O(T d_k^3)$ 的代价去乘这些 $d_k \times d_k$ 矩阵。:citet:`Yang.Wang.Zhang.ea.2024` 说明了怎样用 *WY 表示*（WY representation），按大小为 $m$ 的块来求 :eqref:`eq_dn-gated`。把 :eqref:`eq_dn-gated` 改写成一条加法的带衰减更新 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$，其中*有效校正值*为 $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$。在一个长度为 $m$、从初始状态 $\mathbf{S}_0$ 出发的块内，展开 $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$（其中 $L_{ts} = \prod_{r=s+1}^t a_r$，$\gamma_t = \prod_{r=1}^t a_r$），就得到关于这个块的校正值 $\mathbf{u}_1, \ldots, \mathbf{u}_m$ 的一个严格下三角的 $m \times m$ 线性方程组：

$$
\mathbf{u}_t + \beta_t \sum_{s < t} L_{ts}\, (\mathbf{k}_s^\top
\mathbf{k}_t)\, \mathbf{u}_s = \beta_t\big(\mathbf{v}_t - \gamma_t
\mathbf{S}_0\mathbf{k}_t\big).
$$

因为右端关于 $\mathbf{S}_0$ 是仿射的（affine），`delta_rule_writes` 对单位下三角的 $m \times m$ 方程组 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$，在所有块和所有注意力头（attention head）上并行求解两个右端：$\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ 与 $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$，于是一旦知道 $\mathbf{S}_0$，就有 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$。

```{.python .input #deltanet-chunked-computation-1}
%%tab pytorch
def delta_rule_writes(K, V, beta, log_a):  #@save
    """W and Z with corrected values U = W - Z S_0^T, for every chunk.

    K: (..., m, d_k); V: (..., m, d_v); beta, log_a: (..., m)
    """
    L = d2l.decay_mask(log_a)  # Products of decays within the chunk
    gamma = torch.exp(log_a.cumsum(-1)).unsqueeze(-1)  # Decay since start
    beta = beta.unsqueeze(-1)
    M = torch.eye(K.shape[-2], device=K.device) + (
        beta * L.tril(-1) * (K @ K.mT))  # Lower triangular
    W = torch.linalg.solve_triangular(M, beta * V, upper=False)
    Z = torch.linalg.solve_triangular(M, beta * gamma * K, upper=False)
    return W, Z
```

```{.python .input #deltanet-chunked-computation-1}
%%tab jax
def delta_rule_writes(K, V, beta, log_a):  #@save
    """W and Z with corrected values U = W - Z S_0^T, for every chunk.

    K: (..., m, d_k); V: (..., m, d_v); beta, log_a: (..., m)
    """
    L = d2l.decay_mask(log_a)  # Products of decays within the chunk
    gamma = jnp.exp(log_a.cumsum(-1))[..., None]  # Decay since start
    beta = beta[..., None]
    M = jnp.eye(K.shape[-2]) + (
        beta * jnp.tril(L, -1) * (K @ K.mT))  # Lower triangular
    W = jax.scipy.linalg.solve_triangular(M, beta * V, lower=True)
    Z = jax.scipy.linalg.solve_triangular(M, beta * gamma * K, lower=True)
    return W, Z
```

把 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 代入块末状态 $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$（$\mathbf{D}$ 是衰减到块末的对角矩阵），就把块转移写成跨 $T / m$ 个块的一条仿射矩阵循环：

$$
\mathbf{S}_m = \mathbf{S}_0 \mathbf{A} + \mathbf{W}^\top \mathbf{D}
\mathbf{K}, \qquad \mathbf{A} = \gamma_m \mathbf{I} - \mathbf{Z}^\top
\mathbf{D} \mathbf{K}.
$$

在 $T / m$ 个块上扫描 $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ 只需要 $(T/m) d_k^3$ 次运算（当 $m \approx d_k$ 时，与块内 $O(T d_k^2)$ 的矩阵乘积相当），此后 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 和全部输出 $\mathbf{Y}$ 用一次成批的矩阵乘积即可得到。

```{.python .input #deltanet-chunked-computation-2}
%%tab pytorch
def chunked_delta_rule(Q, K, V, beta, log_a, chunk_size):  #@save
    """Outputs y_t = S_t q_t of the gated delta rule, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v);
    beta, log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    beta, log_a = beta.reshape(B, T // m, m), log_a.reshape(B, T // m, m)
    W, Z = delta_rule_writes(K, V, beta, log_a)
    L, cum = d2l.decay_mask(log_a), log_a.cumsum(-1)
    # Each chunk maps the memory S at its start to S A + W^T D K at its end
    to_end = torch.exp(cum[..., -1:] - cum).unsqueeze(-1)
    I = torch.eye(K.shape[-1], device=K.device)
    A = torch.exp(cum[..., -1, None, None]) * I - (Z * to_end).mT @ K
    def combine(earlier, later):  # A scan over chunks, with matrix products
        (A1, W1), (A2, W2) = earlier, later
        return A1 @ A2, W1 @ A2 + W2
    W_end = d2l.associative_scan(combine, (A, (W * to_end).mT @ K))[1]
    S = torch.cat([torch.zeros_like(W_end[:, :1]), W_end[:, :-1]], 1)
    U = W - Z @ S.mT  # Corrected values, with the memory at each start
    Y = torch.exp(cum).unsqueeze(-1) * (Q @ S.mT) + (L * (Q @ K.mT)) @ U
    return Y.reshape(B, T, -1)
```

```{.python .input #deltanet-chunked-computation-2}
%%tab jax
def chunked_delta_rule(Q, K, V, beta, log_a, chunk_size):  #@save
    """Outputs y_t = S_t q_t of the gated delta rule, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v);
    beta, log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    beta, log_a = beta.reshape(B, T // m, m), log_a.reshape(B, T // m, m)
    W, Z = delta_rule_writes(K, V, beta, log_a)
    L, cum = d2l.decay_mask(log_a), log_a.cumsum(-1)
    # Each chunk maps the memory S at its start to S A + W^T D K at its end
    to_end = jnp.exp(cum[..., -1:] - cum)[..., None]
    I = jnp.eye(K.shape[-1])
    A = jnp.exp(cum[..., -1, None, None]) * I - (Z * to_end).mT @ K
    def combine(earlier, later):  # A scan over chunks, with matrix products
        (A1, W1), (A2, W2) = earlier, later
        return A1 @ A2, W1 @ A2 + W2
    W_end = jax.lax.associative_scan(combine, (A, (W * to_end).mT @ K),
                                     axis=1)[1]
    S = jnp.concatenate([jnp.zeros_like(W_end[:, :1]), W_end[:, :-1]], 1)
    U = W - Z @ S.mT  # Corrected values, with the memory at each start
    Y = jnp.exp(cum)[..., None] * (Q @ S.mT) + (L * (Q @ K.mT)) @ U
    return Y.reshape(B, T, -1)
```

为了核验 `chunked_delta_rule`，我们先实现顺序的、逐词元的参照 `delta_rule_recurrent`：

```{.python .input #deltanet-chunked-computation-4}
%%tab pytorch
def delta_rule_recurrent(Q, K, V, beta, a):
    """The same outputs, one step at a time."""
    S, outputs = Q.new_zeros(V.shape[-1], K.shape[-1]), []
    for q, k, v, b, a_t in zip(Q, K, V, beta, a):
        S = a_t * S
        S = S + b * torch.outer(v - S @ k, k)
        outputs.append(S @ q)
    return torch.stack(outputs)
```

```{.python .input #deltanet-chunked-computation-4}
%%tab jax
def delta_rule_recurrent(Q, K, V, beta, a):
    """The same outputs, one step at a time."""
    def step(S, inputs):
        q, k, v, b, a_t = inputs
        S = a_t * S
        S = S + b * jnp.outer(v - S @ k, k)
        return S, S @ q
    S = jnp.zeros((V.shape[-1], K.shape[-1]))
    return jax.lax.scan(step, S, (Q, K, V, beta, a))[1]
```

现在把块大小 $m \in \{16, 64\}$ 的 `chunked_delta_rule` 与 `delta_rule_recurrent` 比较，用的是长度 $T = 256$、键已单位归一化的一条随机序列：

```{.python .input #deltanet-chunked-computation-3}
%%tab pytorch
gen = torch.Generator().manual_seed(0)  # Local: later training stays unseeded
T, d_k, d_v = 256, 32, 32
Q, V = torch.randn(T, d_k, generator=gen), torch.randn(T, d_v, generator=gen)
K = F.normalize(torch.randn(T, d_k, generator=gen), dim=-1)
beta = torch.rand(T, generator=gen)
a = 0.8 + 0.19 * torch.rand(T, generator=gen)
Y = delta_rule_recurrent(Q, K, V, beta, a)
for m in [16, 64]:
    Y_chunked = chunked_delta_rule(Q[None], K[None], V[None], beta[None],
                                   torch.log(a)[None], m)[0]
    print(f'chunk size {m}: relative deviation '
          f'{(Y_chunked - Y).abs().max() / Y.abs().max():.1e}')
```

```{.python .input #deltanet-chunked-computation-3}
%%tab jax
T, d_k, d_v = 256, 32, 32
keys = jax.random.split(jax.random.key(0), 5)
Q = jax.random.normal(keys[0], (T, d_k))
V = jax.random.normal(keys[1], (T, d_v))
K = jax.random.normal(keys[2], (T, d_k))
K = K / jnp.linalg.norm(K, axis=-1, keepdims=True)
beta = jax.random.uniform(keys[3], (T,))
a = 0.8 + 0.19 * jax.random.uniform(keys[4], (T,))
with jax.default_matmul_precision('highest'):  # Full float32, not TF32
    Y = delta_rule_recurrent(Q, K, V, beta, a)
    for m in [16, 64]:
        Y_chunked = chunked_delta_rule(Q[None], K[None], V[None], beta[None],
                                       jnp.log(a)[None], m)[0]
        print(f'chunk size {m}: relative deviation '
              f'{jnp.abs(Y_chunked - Y).max() / jnp.abs(Y).max():.1e}')
```

分块算法与词元级循环一致到相对误差 $\sim 10^{-7}$。

### 这一层（The Layer）

`GatedDeltaNet` 子类化 `d2l.GatedLinearAttention`（:numref:`sec_matrix-state`），只增加写入强度的投影 `W_beta`（每个头 $\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$），并重写 `memory` 去调用 `chunked_delta_rule`。其余每一个组件（宽度为 4 的因果卷积（causal convolution）、$\ell_2$ 归一化的查询（query）和键、每个头的标量衰减、头上的均方根归一化（root mean square normalization, RMSNorm），以及 SiLU 输出门）都相同。

```{.python .input #deltanet-the-layer}
%%tab pytorch
class GatedDeltaNet(d2l.GatedLinearAttention):  #@save
    """Gated linear attention whose memory is written by the delta rule."""
    def __init__(self, num_hiddens, num_heads, chunk_size=32, conv_width=4,
                 timescales=(4, 256)):
        super().__init__(num_hiddens, num_heads, chunk_size, conv_width,
                         timescales)
        self.W_beta = nn.Linear(num_hiddens, num_heads)  # Write strength
        d2l.init_lecun(self.W_beta)

    def memory(self, X, Q, K, V, log_a):
        beta = d2l.heads_to_batch(torch.sigmoid(self.W_beta(X)),
                                  self.num_heads).squeeze(-1)
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)
```

```{.python .input #deltanet-the-layer}
%%tab jax
class GatedDeltaNet(d2l.GatedLinearAttention):  #@save
    """Gated linear attention whose memory is written by the delta rule."""
    def __init__(self, num_hiddens, num_heads, chunk_size=32, conv_width=4,
                 timescales=(4, 256), *, rngs):
        super().__init__(num_hiddens, num_heads, chunk_size, conv_width,
                         timescales, rngs=rngs)
        self.W_beta = nnx.Linear(num_hiddens, num_heads, rngs=rngs)

    def memory(self, X, Q, K, V, log_a):
        beta = d2l.heads_to_batch(jax.nn.sigmoid(self.W_beta(X)),
                                  self.num_heads)[..., 0]
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)
```

### 重新绑定（Rebinding）

训练好的 `GatedDeltaNet` 层，能否在 `GatedLinearAttention` 吃力的地方覆写重新绑定的键？我们在 `d2l.associative_recall` 上测试一个单块的 `SeqLM`（$d = 64$，4 个头、维度 16，初始衰减的时间尺度（timescale）为 $[256, 2048]$）：从 128 个键里抽 16 个，值来自 16 个类别，其中 8 个键在初次绑定之后仅仅 2 次写入就被重新绑定到一个新值（`num_rebound=8, gap=2`）。把这个间隔留短，是为了让两次绑定的年龄几乎相同，这样基于年龄的全局衰减就无法轻易把新值从过期值里分开，而又不忘掉那些只写过一次的键。（我们只用一个块，是因为一个两块的加法模型可以跨深度近似一次 delta 步；见练习 :exref:`ex_dn-rebinding`。）

```{.python .input #deltanet-rebinding-1}
%%tab pytorch
def rebinding_model(layer, num_hiddens=64, num_heads=4,
                    vocab_size=16 + 128 + 1):
    """One block of `layer`; tokens: 16 values, 128 keys, the filler."""
    return d2l.SeqLM(vocab_size, num_hiddens, [layer(
        num_hiddens, num_heads, chunk_size=16, timescales=(256, 2048))])
```

```{.python .input #deltanet-rebinding-1}
%%tab jax
def rebinding_model(layer, num_hiddens=64, num_heads=4,
                    vocab_size=16 + 128 + 1):
    """One block of `layer`; tokens: 16 values, 128 keys, the filler."""
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    return d2l.SeqLM(vocab_size, num_hiddens, [layer(
        num_hiddens, num_heads, chunk_size=16, timescales=(256, 2048),
        rngs=rngs)], rngs=rngs)
```

用 `recall_by_kind` 把重新绑定的键（`rebound`）上的准确率（accuracy）和只写过一次的键（`~rebound`）分开，我们在这个 16 对的重新绑定任务上，把 `GatedLinearAttention` 和 `GatedDeltaNet` 各训练两个随机种子（seed）：

```{.python .input #deltanet-rebinding-2}
%%tab pytorch, jax
def recall_by_kind(model, X, Y, rebound):
    """Recall on the queries for keys written twice and for keys written
    once; a label of -1 matches no prediction."""
    accuracy = lambda mask: float(d2l.query_accuracy(
        model, X, np.where(mask, Y, -1))) / mask.mean()
    return accuracy(rebound), accuracy(~rebound)

task = dict(num_keys=128, num_values=16, num_rebound=8, gap=2)
test = d2l.associative_recall(np.random.default_rng(1), 2048, 16,
                              num_steps=64, **task)
print(f'{"":24s}{"parameters":>12s}{"written twice":>16s}'
      f'{"written once":>16s}')
for name, layer in (('gated linear attention', d2l.GatedLinearAttention),
                    ('Gated DeltaNet', d2l.GatedDeltaNet)):
    models = [rebinding_model(layer) for _ in range(2)]  # Two runs
    for model in models:
        d2l.train_recall(model, pairs=(16,), **task)
    twice, once = zip(*[recall_by_kind(model, *test) for model in models])
    print(f'{name:24s}{d2l.num_params(models[0]):12,d}'
          f'{twice[0]:11.3f} {twice[1]:.3f}{once[0]:11.3f} {once[1]:.3f}')
```

加上这个 260 个参数（parameter）的 `W_beta` 头，重新绑定的键上的回忆从大约 $0.9$（`gated linear attention`）升到 $0.96$ 或更高（Gated DeltaNet），使重新绑定的键与只写过一次的键相差大约 2 个百分点以内。

### 状态跟踪（State Tracking）
:label:`subsec_dn-state-tracking`

到目前为止的每一个实验，都是让一份记忆存下某样东西，以后再交出来。另一种要求是*跟踪*一个每个词元都可能改变的状态：一串交换之后球藏在哪只杯子下面，引号是否还开着，或者最简单的情形，迄今读到的 1 的个数是奇还是偶。奇偶性只需要一比特状态。遇到 1 就翻转，遇到 0 就不动。没有什么必须记很久，但一个也不能漏，因为漏掉一个比特，后面的每一个答案就都错了。

GRU 用程序会用的方式解决这个任务。它的门看得到前一个状态 $\mathbf{h}_{t-1}$，因此一步就能算出“若输入是 1 就翻转”。本章的线性循环（linear recurrence）为了并行训练放弃了这一点：它们的衰减和写入只依赖于输入（:numref:`sec_linear-recurrence`）。要把存着的一个比特翻转，这样的循环必须把状态的某个坐标乘上一个负数，而 minGRU 的衰减 $\mathbf{z}_t \in (0, 1)$ 可以缩小一个坐标，却永远不能改变它的符号。只要写入强度是一个 sigmoid，delta 规则就受到同样的限制，因为转移 :eqref:`eq_dn-transition` 沿键的特征值于是是 $1 - \beta_t \in (0, 1)$。当 $\beta_t \in (0, 2)$ 时，特征值可以达到 $-1$。若一层在每一个 1 上、以 $\beta_t = 2$ 把值 $\mathbf{v}$ 写到同一个固定的键 $\mathbf{k}$ 之下，在 0 上什么也不写，那么每遇到一个 1，它的读出就变成 $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$。从空的记忆出发，读出在 $2\mathbf{v}$ 与 $\mathbf{0}$ 之间交替，这就是奇偶性。

这个构造是存在的，可训练找得到它吗？我们训练一个两块、宽度 64 的 `d2l.SeqLM`，这是 :citet:`Grazzi.Siems.Franke.ea.2025` 在这个任务上用的深度，训练数据是 64 比特的随机串，每一步都要输出迄今为止这些比特的奇偶性。然后在 256 比特的串上测试，从而把学会了规则的模型，和只拟合了训练长度的模型分开。四种混合器（mixer）同场比较：GRU、minGRU、`GatedDeltaNet`，以及 `GatedDeltaNetReflect`，后者把写入强度的 sigmoid 加倍，其余与这一层相同。若上面的论证成立，GRU 和 $\beta_t \in (0, 2)$ 的那一层应当在每一个位置上都正确，包括训练长度之外的位置，而 minGRU 和 sigmoid 的 delta 规则应当失败，并且一旦串比训练时更长，就掉到 $0.5$ 的随机水平。

```{.python .input #deltanet-state-tracking-1}
%%tab pytorch
class GatedDeltaNetReflect(d2l.GatedDeltaNet):
    """Gated DeltaNet with write strengths in (0, 2), so that the transition
    can reflect the memory along the key."""
    def memory(self, X, Q, K, V, log_a):
        beta = 2 * d2l.heads_to_batch(torch.sigmoid(self.W_beta(X)),
                                      self.num_heads).squeeze(-1)
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)

def running_parity(rng, batch_size, num_steps):
    """Random bits and, at every step, the parity of the bits so far."""
    X = rng.integers(0, 2, (batch_size, num_steps))
    return X, np.cumsum(X, 1) % 2

def train_parity(model, num_updates=1000):
    """Train on strings of 64 bits; return the accuracy on positions 1-64
    and on positions 65-256 of new strings of 256 bits."""
    rng = np.random.default_rng()
    model.to(d2l.try_gpu())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2,
                                  weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: (
        d2l.cosine_warmup(t, num_updates, num_updates // 10)))
    d2l.train_queries(model, lambda step: running_parity(rng, 128, 64),
                      num_updates, optimizer, scheduler)
    X, Y = running_parity(np.random.default_rng(1), 1024, 256)
    return (float(d2l.query_accuracy(model, X[:, :64], Y[:, :64])),
            float(d2l.query_accuracy(model, X, Y[:, 64:])))

d = 64  # Width; the delta rules have 4 heads of size 16
parity_mixers = {
    'GRU': lambda: d2l.Recurrent(d2l.init_lecun(
        nn.GRU(d, d, batch_first=True))),
    'minGRU': lambda: d2l.MinGRU(d, d),
    'Gated DeltaNet': lambda: d2l.GatedDeltaNet(
        d, 4, chunk_size=32, timescales=(256, 2048)),
    'Gated DeltaNet, 2σ': lambda: GatedDeltaNetReflect(
        d, 4, chunk_size=32, timescales=(256, 2048))}

def parity_model(mixer):  # Tokens and outputs: the bits 0 and 1
    return d2l.SeqLM(2, d, [mixer(), mixer()])  # Two blocks
```

```{.python .input #deltanet-state-tracking-1}
%%tab jax
class GatedDeltaNetReflect(d2l.GatedDeltaNet):
    """Gated DeltaNet with write strengths in (0, 2), so that the transition
    can reflect the memory along the key."""
    def memory(self, X, Q, K, V, log_a):
        beta = 2 * d2l.heads_to_batch(jax.nn.sigmoid(self.W_beta(X)),
                                      self.num_heads)[..., 0]
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)

def running_parity(rng, batch_size, num_steps):
    """Random bits and, at every step, the parity of the bits so far."""
    X = rng.integers(0, 2, (batch_size, num_steps))
    return X, np.cumsum(X, 1) % 2

def train_parity(model, num_updates=1000):
    """Train on strings of 64 bits; return the accuracy on positions 1-64
    and on positions 65-256 of new strings of 256 bits."""
    rng = np.random.default_rng()
    schedule = lambda t: 1e-2 * d2l.cosine_warmup(t, num_updates,
                                                  num_updates // 10)
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, weight_decay=0.01)), wrt=nnx.Param)
    X, Y = running_parity(np.random.default_rng(1), 1024, 256)
    with jax.default_matmul_precision('highest'):  # Full float32, not TF32
        d2l.train_queries(model, lambda step: running_parity(rng, 128, 64),
                          num_updates, optimizer)
        return (float(d2l.query_accuracy(model, X[:, :64], Y[:, :64])),
                float(d2l.query_accuracy(model, X, Y[:, 64:])))

d = 64  # Width; the delta rules have 4 heads of size 16
lecun = nnx.initializers.lecun_normal()  # For the recurrent matrix
parity_mixers = {
    'GRU': lambda rngs: nnx.RNN(nnx.GRUCell(
        d, d, recurrent_kernel_init=lecun, rngs=rngs), unroll=8),
    'minGRU': lambda rngs: d2l.MinGRU(d, d, rngs=rngs),
    'Gated DeltaNet': lambda rngs: d2l.GatedDeltaNet(
        d, 4, chunk_size=32, timescales=(256, 2048), rngs=rngs),
    'Gated DeltaNet, 2σ': lambda rngs: GatedDeltaNetReflect(
        d, 4, chunk_size=32, timescales=(256, 2048), rngs=rngs)}

def parity_model(mixer):  # Tokens and outputs: the bits 0 and 1
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    return d2l.SeqLM(2, d, [mixer(rngs), mixer(rngs)],  # Two blocks
                     rngs=rngs)
```

每种混合器我们训练两遍，并报告位置 1–64（训练时见过的长度）以及位置 65–256 上的准确率：

```{.python .input #deltanet-state-tracking-2}
%%tab pytorch, jax
print(f'{"":24s}{"positions 1-64":>16s}{"65-256":>12s}')
for name, mixer in parity_mixers.items():
    (a, b), (c, e) = [train_parity(parity_model(mixer)) for _ in range(2)]
    print(f'{name:24s}{a:11.2f}/{c:.2f}{b:7.2f}/{e:.2f}')
```

GRU 在两次运行里、在每一个位置上都是对的，训练长度之内和之外都如此。minGRU 和 sigmoid 的 delta 规则则不是。在前 64 个位置上它们高于随机水平，minGRU 略高于 $0.5$，Gated DeltaNet 大约在 $0.75$ 到 $0.8$，但二者都没有学会这条规则：过了位置 64，两者都答在 $0.50$，等于抛硬币。把写入强度加倍就改变了这一点。`GatedDeltaNetReflect` 在训练长度上达到 $1.00$，并把这个准确率保持到 256 比特。这是典型的结果，不是碰巧的一对运行：另有大约五十次运行里，除一次之外都这样泛化（generalization）了，而那一次例外在位置 64 之后仍然大约是 $0.9$。于是，线性并不是障碍。线性循环放弃的，是一个依赖于状态的更新；一份矩阵记忆究竟还能不能跟踪状态，由它转移的特征值范围决定。minGRU 既没有负特征值，也没有一道看得到自己状态的门。第二个块补不上这个缺失的符号，模型就失败了。

不过反射很娇气。加倍的 sigmoid 只是逼近 $\beta_t = 2$，所以每一次翻转也会把存着的比特稍稍缩小，而停在不到 2 的一次运行会在长串上丢掉准确率（练习 :exref:`ex_dn-parity`）。更难的状态跟踪，例如跟着几只杯子走过它们的交换，每个词元需要的反射不止一次。

## 把记忆看成回归（Memory as Regression）

退一步看，本章的每一种矩阵记忆，以及 softmax 注意力（attention），都可以理解成：随着序列被读入，在飞行中把一个从键 $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ 到值 $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ 的回归预测器拟合出来 :cite:`Wang.Shi.Fox.2025`。$\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ 的精确线性最小二乘（least squares）极小化子是：

$$
\mathbf{S}_t^\star = \mathbf{V}_t^\top \mathbf{K}_t\,
(\mathbf{K}_t^\top \mathbf{K}_t)^{-1},
$$
:eqlabel:`eq_dn-least-squares`

当 $t < d_k$ 时，$(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ 换成伪逆。看 :eqref:`eq_dn-least-squares` 的两个因子（:numref:`tab_dn-regression`）：

- **线性注意力（linear attention）** 只保留第一个因子，即未归一化的交叉矩 $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$，省掉了给重叠的键去相关的 Gram 逆 $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$。
- **delta 规则** 对每个词元朝 :eqref:`eq_dn-least-squares` 走一步在线的随机梯度（stochastic gradient），而 **Gated DeltaNet** 在每一步之前加上权重衰减（weight decay）（$a_t < 1$）。把显式的梯度步换成近端隐式步 $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$，就得到 Longhorn 的归一化步长 $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ :cite:`Liu.Wang.Wu.ea.2024`（练习 :exref:`ex_dn-implicit`）；而显式携带 $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$，就得到递推最小二乘（练习 :exref:`ex_dn-rls`）。
- **Softmax 注意力** 在查询时，对所有已存储的对做*非参数*（nonparametric）的 Nadaraya–Watson 核回归（:numref:`sec_attention-pooling`），避免参数化的压缩，代价是一份 $O(t)$ 的键值缓存（key–value cache, KV cache）。

精确拟合也可以一对一对地保持最新。每一对把 $\mathbf{K}_t^\top \mathbf{K}_t$ 改变一个秩一项 $\mathbf{k}_t\mathbf{k}_t^\top$，因此 Sherman–Morrison 公式（:numref:`subsec_mdl-block-matrices`）更新逆矩阵时不必重新做矩阵求逆。这就是递推最小二乘。它在记忆旁边再携带一份大小为 $d_k \times d_k$ 的第二状态（练习 :exref:`ex_dn-rls`）。

:把记忆看成对迄今读到的那些对所做的回归。
:label:`tab_dn-regression`

| 记忆 | 它拟合什么 | 怎样拟合 | 状态 |
| :-- | :-- | :-- | :-- |
| Softmax 注意力 | 所有值的核加权平均 | 在查询时 | 全部的对 |
| 线性注意力 | $\mathbf{V}^\top\mathbf{K}$，没有键校正的最小二乘 | 每一对做一次加法 | $d_v \times d_k$ |
| 门控线性注意力（gated linear attention, GLA） | 同样的量，权重偏向近期的对 | 每一对做一次加法 | $d_v \times d_k$ |
| delta 规则 | 最小二乘，近似地 | 每一对做一步梯度 | $d_v \times d_k$ |
| Gated DeltaNet | 带权重衰减的最小二乘，近似地 | 每一对做一步梯度 | $d_v \times d_k$ |

在所有这些架构里，学习发生在两个时间尺度上：状态 $\mathbf{S}_t$ 的*快速权重*（fast weight）在前向传播期间拟合当前上下文（context）的键值关联，而网络的*慢速权重*（slow weight）（$\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$）则跨序列由反向传播（backpropagation）训练，以产生使这次在线拟合有效的键、值、查询和步长。然而即便写入规则最优，一个 $d_v \times d_k$ 的矩阵也只有有限的秩和有限的比特容量；:numref:`sec_hybrids` 测量这道硬界限，并说明把一小部分完整注意力层交错进去如何把它抬起来。

## 小结

因为加法矩阵记忆把对同一个键的每一次写入叠加（superposition）起来，查询一个重新绑定的键，得到的是它的旧值与新值之和。delta 规则在写入之前先读出当前预测 $\mathbf{S}_{t-1}\mathbf{k}_t$，并且只加上误差校正 $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$——这是在 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的一步在线梯度下降，其转移 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 有选择地沿 $\mathbf{k}_t$ 收缩记忆。每当键被重新绑定或彼此相关时，有针对性的擦除都优于加法写入；但猛烈的擦除（$\beta_t = 1$）在许多随机键重叠时，会侵蚀更早的信号。`GatedDeltaNet` 把依赖于输入的写入强度 $\beta_t$ 和每个头的标量衰减 $a_t$ 配在一起，并通过一次下三角求解（`delta_rule_writes`）和一次块一级的扫描（`chunked_delta_rule`）并行地按块求这条循环，在联想回忆上可靠地恢复重新绑定的键。

## 练习

1. **顺序无关紧要。** 证明：一串写入之后的加法记忆不依赖于写入的顺序。由此得出，无论读出规则多么聪明，都无法仅从一份加法记忆里恢复同一个键之下所写的 $R$ 个值中最新的那个；并计算当这 $R$ 个值互不相同时，最好的规则能达到的回忆。码本从 32 个值增长到 1,024 个值时，八次写入之后测到的回忆怎样变化，为什么？
   :exlabel:`ex_dn-order`

1. [code] **用衰减代替校正。** 给 `overwrite_recall` 的加法写入一个常数衰减，$\mathbf{S} \leftarrow a\mathbf{S} + \mathbf{v}\mathbf{k}^\top$。
    1. 对 $R = 2, 4, 8$，找出使最新的值至少在 95% 的时候被回忆起来的最大衰减 $a$。为什么答案依赖于同一个键的两次写入之间隔着多少次写入，为什么在这个测试里更小的衰减永远不会有害？
    1. 现在把标准正交的键换成宽度 64 里的 16 个随机单位键。像以前一样把其中 8 个重写 $R$ 次，另外 8 个在开头只写一次，并在末尾测量两类键的回忆。哪一条写入规则同时照顾到两类键？
   :exlabel:`ex_dn-decay`

1. **隐式步。** 证明
   $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 +
   \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$
   的极小化子是
   $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2}
   (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$。（提示：把梯度设为零，再把结果乘以 $\mathbf{k}$，先求出 $\mathbf{S}\mathbf{k}$。）给出它的转移的特征值，并证明这一步只在极限 $\beta \to \infty$ 下才精确回忆出新的一对。
   :exlabel:`ex_dn-implicit`

1. [code] **递推最小二乘。** 带正则的最小二乘拟合在 $\lambda \to 0$ 时趋近 :eqref:`eq_dn-least-squares`。若记忆同时还保留 $\mathbf{P}_t = (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$，就可以一对一对地更新它。
    1. 用 :numref:`subsec_mdl-block-matrices` 的 Sherman–Morrison 公式推导加入一对新的键值之后 $\mathbf{P}_t$ 与 $\mathbf{S}_t$ 的更新，并证明 $\mathbf{S}_t$ 的更新是一条 delta 规则，它沿 $\mathbf{P}_t\mathbf{k}_t$ 写入，而不是沿 $\mathbf{k}_t$。现在状态持有多少个数，相对于 delta 规则的 $d_v d_k$？
    1. 把它实现出来，并在覆写测试上与 delta 规则比较。为什么递推最小二乘——所有对的最佳拟合——对最新的值回忆得很差？怎样才能补上？
   :exlabel:`ex_dn-rls`

1. [code] **奇偶性。** ● `GatedDeltaNet` 的写入强度是一个 sigmoid，因此它的转移沿键的特征值 $1 - \beta_t$ 落在 $(0, 1)$ 里。若用 $2\sigma(\cdot)$ 代替 $\sigma(\cdot)$，它就落在 $(-1, 1)$ 里。
    1. 即便如此，训练好的一层也只能逼近 $\beta_t = 2$。在 :numref:`subsec_dn-state-tracking` 的奇偶性构造里，对每一个被数到的词元写 $\beta = 2 - \epsilon$，并证明在 $n$ 个被数到的词元之后，读出是 $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$。奇数次计数之后的读出与偶数次之后的读出，二者之差缩小得有多快？对 $\epsilon = 0.01$，多少个被数到的词元之后它低于 $\|\mathbf{v}\|$ 的 1%，这对有限精度的读出意味着什么？
    1. :numref:`subsec_dn-state-tracking` 在四倍于训练长度的串上测试了它的模型。把 `Gated DeltaNet, 2σ` 再训练一次，并在 1,024 比特和 4,096 比特的串上测试。准确率从什么长度开始下降，这个长度和你对第一问的答案一致吗？
   :exlabel:`ex_dn-parity`

1. [code] **重新绑定的其他途径。** 重新绑定实验固定了三个选择，使得只有写入规则能够校正一个值。一次放松一个，并解释每个结果。
    1. 关掉门控线性注意力的衰减：重写它的方法 `decays`（它返回 $\log a_t$），使它返回同样形状的零，从而每一个 $a_t = 1$，再重新训练。它在被改写的键上、以及在只写过一次的键上，回忆怎样变化？
    1. 恢复衰减，并让每一次改写发生在任意更后的位置（`task` 里 `gap=None`）。两层之间的差距缩小了吗？用两个值的年龄来解释。
    1. 两层都用两个块而不是一个块来训练。两个加法层合在一起怎样才能校正一个值？
   :exlabel:`ex_dn-rebinding`

[讨论](https://d2l.discourse.group/t/36784)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.7]{.kicker}

delta 规则与门控 DeltaNet<br>**先读后写的误差校正 · Householder 投影几何 · 分块的 WY 三角求解 · 记忆作为在线回归**
:::
:::

::: {.slide title="为什么加法矩阵记忆在重新绑定的键上失败（Why Additive Matrix Memories Fail on Rebound Keys）"}
[动机]{.kicker}

程序和叙事不断地更新状态（`rate = 0.05` $\to$ `rate = 0.07`，或一个人物从巴黎旅行到罗马）。当一个单位键 $\mathbf{k}$ 带着值 $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$ 被写了 $R$ 次，加法记忆返回它们不加权的叠加：

$$\mathbf{S}\mathbf{k} = \mathbf{v}^{(1)} + \mathbf{v}^{(2)} + \cdots + \mathbf{v}^{(R)}$$

在 $\mathbb{R}^{64}$ 里测试 $8$ 个彼此标准正交的键（跨键干扰为零），每个写 $R \in \{1, 2, 4, 8\}$ 次：

@!deltanet-a-key-written-twice-1

::: {.d2l-note .warn}
即便维度是键的个数的 $8$ 倍，对最新值的加法回忆在 $R = 2$ 时就塌成一次抛硬币（$0.51$），在 $R = 8$ 时是 $0.21$。全局衰减 $a_t < 1$ 只靠不加区分地让*所有*键变旧，来淡化旧值。
:::
:::

::: {.slide title="delta 规则：在回忆损失上的一步在线梯度（The Delta Rule: One Online Gradient Step on Recall Loss）"}
[先读后写]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell_t(\mathbf{S}) = \tfrac{1}{2}\,\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2 \implies \mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$$

- **先读后写：** 先读出预测 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$，再写入缩放后的误差残差 $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。
- **$\beta_t = 1$ 时精确替换：** 对 $\|\mathbf{k}_t\| = 1$，一步之内 $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-delta-read-before-write
:::
:::
:::

::: {.slide title="delta 转移矩阵的投影几何（Projection Geometry of the Delta Transition Matrix）"}
[有方向的擦除]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mathbf{S}_{t-1}$ 从 delta 更新里提出来，就露出右乘的状态转移矩阵：

$$\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$$

对单位键 $\|\mathbf{k}_t\| = 1$，$\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 在 $(d_k - 1)$ 维子空间 $\mathbf{k}_t^\perp$ 上的特征值是 **$1$**，沿 $\mathbf{k}_t$ 的特征值是 **$1 - \beta_t$**：

- **$\beta_t = 0$：** 恒等 $\mathbf{I}$（记忆原封不动）。
- **$\beta_t \in (0, 1)$：** 沿 $\mathbf{k}_t$ 部分收缩。
- **$\beta_t = 1$：** 正交投影 $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$（在写入 $\mathbf{v}_t \mathbf{k}_t^\top$ 之前把 $\mathbf{k}_t$ 完全擦掉）。
- **$\beta_t = 2$：** Householder 反射 $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$（特征值 $-1$，沿 $\mathbf{k}_t$ 把符号反过来）。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-delta-geometry.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="单位键的稳定性与 Householder 奇偶反射（Unit-Key Stability and Householder Parity Reflections）"}
[谱性质]{.kicker}

::: {.cols .vc}
::: {.col}
- **键的 $\ell_2$ 归一化是必须的：** 沿 $\mathbf{k}_t$，特征值 $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ 只有在 $\|\mathbf{k}_t\| = 1$ 时，才对 $\beta_t \in [0, 2]$ 留在 $[-1, 1]$ 里。
- **负特征值打开奇偶性：** 正的衰减 $a_t > 0$ 不能做模 $2$ 计数；在 $\beta_t = 2$ 时，Householder 反射（$\lambda_{\mathbf{k}} = -1$）把读出在 $\mathbf{0} \leftrightarrow 2\mathbf{v}$ 之间翻转。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-eigenvalue-parity
:::
:::
:::

::: {.slide title="校正的隐藏代价：信号侵蚀（The Hidden Cost of Correction: Signal Erosion）"}
[拥挤的随机键]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\mathbf{S}_t \mathbf{k}_i] = \Big(1 - \frac{1}{d_k}\Big)^m \mathbf{v}_i \approx e^{-m / d_k}\mathbf{v}_i$$

- **附带的收缩：** 后来的每一个随机单位键 $\mathbf{k}_s$ 与 $\mathbf{k}_i$ 的期望平方重叠是 $1/d_k$，每步把 $\mathbf{v}_i$ 缩小 $1 - 1/d_k$。
- **拥挤下的衰减：** 以 $\beta = 1$ 做 $m = 2d_k$ 次随机写入之后，早先的信号侵蚀到 $e^{-2} \approx 13.5\%$。
:::

::: {.col .fig}
@fig:ch12-mrnn-signal-erosion
:::
:::
:::

::: {.slide title="在三种情形下给四条写入规则做基准（Benchmarking Four Write Rules Across Three Regimes）" layout="code"}
[加法、delta 与最小二乘]{.kicker}

在宽度 $d = 64$ 上比较 `additive`、`delta, β = 1`、`delta, β = 0.5` 和离线的 `least squares`（$\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$，同时拟合所有的对）：

@!deltanet-what-correction-costs-2
:::

::: {.slide title="有针对性的擦除何时有帮助，以及为什么必须学习 βt（When Targeted Erasure Helps—and Why βt Must Be Learned）"}
[解读写入规则表]{.kicker}

这组基准露出三种不同的情形，促使我们去学习一个依赖于输入的门 $\beta_t \in (0, 1)$：

1. **键的重新绑定（`8 orthonormal keys, 4 writes`）：** `delta`（$\beta = 1$ 或 $0.5$）对最新的值达到 **$1.00$ 的回忆**，而 `additive` 和不加权的 `least squares` 把绑在每个键上的全部 $4$ 个值取平均（$0.28$）。
2. **相关的键（`64 keys, ρ = 0.5`）：** `additive` 把每一个值都堆到共享的键方向上（误差 $5.82$，回忆 $0.54$），而 `delta` 在写入之前先减去共享方向上的预测（$\beta = 0.5$ 时回忆 **$0.89$**）。
3. **拥挤的独立键（`128 keys`、`256 keys`）：** 在 $n = 128$ 时，`delta, β = 1` 的平方误差比 `additive` *更低*（$1.06$ 对 $1.99$），回忆却*更差*（$0.53$ 对 $0.96$），因为把旧的读出朝 $\mathbf{0}$ 收缩，把平方误差封在 $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ 附近，同时侵蚀早先的信号。把步长减半到 $\beta = 0.5$，恢复 **$0.82$ 的回忆**，平方误差为 **$0.67$**。
:::

::: {.slide title="门控 DeltaNet：全局衰减加上有针对性的覆写（Gated DeltaNet: Global Decay Plus Targeted Overwriting）"}
[门控 DeltaNet 的循环]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = a_t\,\mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$$

- **三种工作方式（Yang 等人，2024）：**
  1. **全局清空（$a_t \to 0$）：** 在话题边界把整个矩阵擦掉。
  2. **有针对性的键更新（$a_t \approx 1, \beta_t \to 1$）：** 覆写 $\mathbf{k}_t$，同时保住 $\mathbf{k}_t^\perp$。
  3. **温和的累积（$a_t \approx 1, \beta_t \approx 0.2$）：** 侵蚀很低的联想写入。
:::

::: {.col .fig}
@fig:ch12-mrnn-gated-deltanet-modes
:::
:::
:::

::: {.slide title="经由下三角求解的分块求值（WY 形式）（Chunked Evaluation via Lower-Triangular Solve (WY Form)）"}
[块内的三角方程组]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_t + \beta_t \sum_{s < t} L_{ts}\,(\mathbf{k}_s^\top \mathbf{k}_t)\,\mathbf{u}_s = \beta_t\big(\mathbf{v}_t - \gamma_t \mathbf{S}_0 \mathbf{k}_t\big)$$

- **WY 表示：** 把 delta 循环改写成 $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$，校正值为 $\mathbf{u}_t$。
- **并行的 $m \times m$ 三角求解：** 在所有块上并行求解 $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ 与 $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$，从而得到 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$。
:::

::: {.col .fig}
@fig:ch12-mrnn-wy-triangular-solve
:::
:::
:::

::: {.slide title="块间的矩阵扫描与数值核验（Inter-Chunk Matrix Scan and Numerical Verification）"}
[分块算法已核验]{.kicker}

把 $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ 代入块末状态，就得到跨 $T/m$ 个块的一条仿射矩阵循环：

$$\mathbf{S}_m = \mathbf{S}_0\,\underbrace{(\gamma_m \mathbf{I} - \mathbf{Z}^\top \mathbf{D}\mathbf{K})}_{\mathbf{A}^{(c)} \in \mathbb{R}^{d_k \times d_k}} + \mathbf{W}^\top \mathbf{D}\mathbf{K}$$

- **复杂度配平：** 在 $T/m$ 个块上复合 $\mathbf{A}^{(c)}$ 花费 $(T/m)d_k^3$ 次浮点运算——只要块大小 $m \approx d_k$，就与块内 $O(T d_k^2)$ 的通用矩阵乘相当。

@!deltanet-chunked-computation-3
:::

::: {.slide title="把 GatedDeltaNet 实现成可替换的门控线性注意力子类（Implementing GatedDeltaNet as a Drop-In GLA Subclass）"}
[干净的面向对象设计]{.kicker}

因为 `GatedLinearAttention`（§{sec_matrix-state}）把状态循环隔离在 `memory(X, Q, K, V, log_a)` 里，`GatedDeltaNet` 只增加一个线性投影 `W_beta`（$d \to h$），并重写 `memory`：

@-deltanet-the-layer

::: {.d2l-note}
其余每一个组件（宽度为 4 的因果卷积、$\ell_2$ 归一化的查询和键、对数均匀的头衰减初始化、逐头的 RMSNorm，以及 SiLU 输出门控）都原样继承。
:::
:::

::: {.slide title="键的重新绑定实验：短间隔的覆写（Key Rebinding Experiment: Short-Gap Overwrites）"}
[重新绑定的基准结果]{.kicker}

我们比较一个 1 块的 `GatedLinearAttention` 模型和一个 1 块的 `GatedDeltaNet` 模型（$d = 64$，$4$ 个 $16 \times 16$ 的头），任务是 $16$ 对的联想回忆，其中 $16$ 个键里有 $8$ 个在初次绑定之后仅仅 **`gap=2` 次写入**就被重新绑定到一个新值：

@!deltanet-rebinding-2

- **为什么 `gap=2` 把 delta 规则隔离出来：** 一个键在首次绑定之后仅仅 $2$ 对就被覆写时，两次绑定的年龄几乎相同——于是全局衰减 $a_t$ 无法淡化旧值，而又不擦掉在那一步之前只写过一次的键。
- **可靠的覆写：** 加上这个 $260$ 个参数的 `W_beta` 投影，把重新绑定的键的准确率在各次运行中抬到 **$0.96$ 或更高**，高于 `GatedLinearAttention`（大约 $0.9$），并与单次写入的准确率相差大约 2 个百分点以内。
:::

::: {.slide title="为什么我们测试 1 个块：深度可以近似一次 delta 步（Why We Tested 1 Block: Depth Approximates a Delta Step）"}
[多层的相互作用]{.kicker}

::: {.cols .vc}
::: {.col}
- **两个加法层模拟一次 delta 步：** 块 1（门控线性注意力）可以把 $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ 查询进残差流（residual stream），于是块 2 写入 $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$。
- **为什么层内的 delta 更胜一筹：** Gated DeltaNet 在*每一层内部*对任意多次重新绑定 $R$ 都做先读后写，把更深的层腾出来做推理。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-two-block-emulation
:::
:::
:::

::: {.slide title="隐式的近端 delta 步（Longhorn）（The Implicit Proximal Delta Step (Longhorn)）"}
[不必归一化键也无条件稳定]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{S}_t = \mathbf{S}_{t-1} + \frac{\beta_t}{1 + \beta_t \|\mathbf{k}_t\|^2}\,(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$$

- **隐式近端目标（Liu 等人，2024）：** 在*新*状态 $\mathbf{S}_t$ 上最小化 $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$。
- **无条件稳定：** 对任何 $\|\mathbf{k}_t\|$ 和 $\beta_t > 0$，方向特征值 $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$。
:::

::: {.col .fig}
@fig:ch12-mrnn-explicit-vs-implicit-step
:::
:::
:::

::: {.slide title="把序列混合器统一成在线回归求解器（Unifying Sequence Mixers as Online Regression Solvers）"}
[测试时回归的视角]{.kicker}

::: {.cols .vc}
::: {.col}
$$\min_{\mathbf{S} \in \mathbb{R}^{d_v \times d_k}} \sum_{s=1}^{t} \tfrac{1}{2}\,\|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$$

- **快速权重（$\mathbf{S}_t$）：** 在前向传播期间，跨词元 $1\ldots t$ 求解上下文中的线性回归 $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$。
- **慢速权重（$\theta$）：** 由外层的 AdamW 训练，以塑造 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$。
:::

::: {.col .fig}
@fig:ch12-mrnn-fast-slow-weights
:::
:::
:::

::: {.slide title="把序列记忆按回归算法分类（Taxonomy of Sequence Memories as Regression Algorithms）"}
[回归表]{.kicker}

| 序列记忆 | 上下文中的回归目标 / 估计量 | 对每一对词元 $(\mathbf{k}_t, \mathbf{v}_t)$ 的在线更新 | 携带的状态 |
| :--- | :--- | :--- | :---: |
| **线性注意力** | 未归一化的交叉矩 $\mathbf{V}_t^\top \mathbf{K}_t$（省掉 $(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$） | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **门控线性注意力** | 指数加权的交叉矩 | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **DeltaNet** | 在 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的在线 SGD | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **Gated DeltaNet** | 带权重衰减 $a_t \in (0, 1)$ 的在线 SGD | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |
| **Longhorn（隐式步）** | 近端步 $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | 步长归一化为 $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ 的 delta 规则 | $d_v \times d_k$ |
| **递推最小二乘** | 精确的岭回归 $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | 沿 $\mathbf{P}_t\mathbf{k}_t$ 的 Sherman–Morrison 更新 | $d_v d_k + d_k^2$ |
| **Softmax 注意力** | 非参数的 Nadaraya–Watson 核回归 | 把 $(\mathbf{k}_t, \mathbf{v}_t)$ 追加进缓存；在查询时求值 | $t \times (d_k + d_v)$ |
:::

::: {.slide title="概念检查：delta 转移与分块求解（Concept Check: Delta Transitions and Chunked Solves）"}
[检查你的理解]{.kicker}

用下面三个问题检验你对 delta 规则的掌握：

1. 设 $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$。若我们用单位键 $\|\mathbf{k}_t\| = 1$ 和写入强度 $\beta_t = 0.5$ 施加 delta 规则，立即的读出 $\mathbf{S}_t \mathbf{k}_t$ 返回什么？对任何 $\mathbf{q} \perp \mathbf{k}_t$，$\mathbf{S}_t \mathbf{q}$ 又怎样？
2. 为什么隐式的近端更新（Longhorn）用 $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ 替换 $\beta_t$，而一个隐式步为什么不能计算精确的奇偶性？
3. 在 `chunked_delta_rule` 里，为什么块内的系统矩阵 $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ 是单位下三角的？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$（走到一半的混合）；对 $\mathbf{q} \perp \mathbf{k}_t$，$\mathbf{k}_t^\top \mathbf{q} = 0$，因此 $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$（**完全不变**）。
2. 求解 $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$ 用的是*更新之后*的预测 $\mathbf{S}\mathbf{k}_t$，得到方向特征值 $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$，对一切 $\beta_t > 0$ 成立——不必归一化键也能防止越过头，但排除了奇偶反射所需要的负特征值（$\lambda = -1$）。
3. 因为因果性保证第 $t$ 步的校正值 $\mathbf{u}_t$ 只依赖于块内更早的写入 $s < t$（$\textrm{tril}_{-1}$ 在对角线上和对角线以上都是零，所以 $\mathbf{M}$ 的对角线是 $1$）。
:::
:::

::: {.slide title="小结：delta 规则与门控 DeltaNet（Summary: The Delta Rule and Gated DeltaNet）"}
[要点]{.kicker}

| 概念 / 组件 | 数学形式 | 关键能力与权衡 |
| :--- | :--- | :--- |
| **delta 规则** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | 在 $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ 上的在线梯度步；先读后写 |
| **转移几何** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$（$\|\mathbf{k}_t\| = 1$） | 在 $\mathbf{k}_t^\perp$ 上特征值为 $1$，沿 $\mathbf{k}_t$ 为 $1 - \beta_t$（$\beta=1$ 时为投影，$\beta=2$ 时为反射） |
| **信号侵蚀的代价** | $m$ 次随机写入之后 $(1 - 1/d_k)^m \approx e^{-m/d_k}$ | 猛烈的 $\beta_t = 1$ 侵蚀早先重叠的键；学到的 $\beta_t \in (0, 1)$ 两边都照顾 |
| **门控 DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | 把全局的头衰减 $a_t$ 和有针对性的键覆写 $\beta_t$ 合在一起（重新绑定上 $0.96+$） |
| **分块的 WY 算法** | 三角求解 $\mathbf{M}\mathbf{W}$、$\mathbf{M}\mathbf{Z}$，再加上块扫描 | 经由并行的张量核心通用矩阵乘，以 $O(T d_k^2)$ 的运算求 $d_k \times d_k$ 的矩阵转移 |
:::
