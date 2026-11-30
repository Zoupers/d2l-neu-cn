# Transformer 块（The Transformer Block）
:label:`sec_transformer-block`

自注意力（self-attention）（:numref:`chap_attention`）在序列（sequence）的各个位置之间混合信息：每个词元（token）的输出，是它所关注的那些位置上的值（value）向量的加权平均。然而，注意力（attention）层（layer）本身只在这个加权和的周围施加线性投影（$W_Q, W_K, W_V, W_O$）。若没有逐位置的非线性、残差连接（residual connection）和归一化（normalization），把注意力层堆叠起来，既无法构建层次化的逐词元特征，也无法在数十层之间可靠地传播信号。

**Transformer 块（Transformer block）** :cite:`Vaswani.Shazeer.Parmar.ea.2017` 把多头注意力（multi-head attention）与逐位置的**前馈网络（feed-forward network, FFN）**配对，用可加的**残差连接**包住每个子层 :cite:`He.Zhang.Ren.ea.2016`，并用**层归一化（layer normalization, LayerNorm）**稳定激活（:numref:`fig_transformer-block`）。三项设计升级把现代的块与 2017 年最初的 Transformer 区分开来：

1. **归一化的放置：**把归一化从残差流（residual stream）本身（**后置归一化（post-norm）**）移到每个子层的输入（**前置归一化（pre-norm）**），从而在深度上保留一条不被衰减的恒等路径。
2. **归一化的形式：**用均方根归一化（root mean square normalization, RMSNorm）（**`RMSNorm`**），以及可选的、逐注意力头（attention head）的**查询–键归一化（query–key normalization, QK-Norm）**（`QK-Norm`），替换以均值为中心的 `LayerNorm`，从而以更少的显存带宽开销约束激活与注意力 logit。
3. **门控前馈网络：**用门控的 **`SwiGLU`** 网络（$d_{\textrm{ff}} \approx \frac{8}{3}d$）替换双矩阵的 ReLU/GELU 多层感知机（multilayer perceptron, MLP）（$d_{\textrm{ff}} = 4d$），在完全相同的 $8d^2$ 参数（parameter）与浮点运算（FLOP）预算下提升表示质量。

```{.python .input #transformer-block-the-transformer-block}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #transformer-block-the-transformer-block}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Transformer 块的组成部分（Components of a Transformer Block）

Transformer 块作用在共享的**残差流** $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ 上（:numref:`sec_what-attention-computes`）。两个相继的子层并不覆盖 $\mathbf{X}$，而是从流中读取、计算一份更新，再把结果加回去：

- **多头注意力（词元混合）**是序列位置发生交互的唯一之处：每个词元查询（query）序列（:numref:`sec_multihead-attention`），并把取回的上下文（context）向量加到自己的流上。
- **逐位置前馈网络（通道（channel）混合）**对每个词元向量 $\mathbf{x}_i \in \mathbb{R}^d$ 独立地施加同一个多层感知机，变换注意力所累积的特征（feature）。一个稠密（dense）块大约三分之二的参数位于前馈网络之中。

在现代 Transformer 所用的**前置归一化**安排中（:numref:`fig_transformer-block`），每个子层在计算自己的更新之前，先归一化自己的输入：

$$
\begin{aligned}
\mathbf{H} &= \mathbf{X} + \textrm{Attn}\!\bigl(\textrm{Norm}(\mathbf{X})\bigr), \\
\mathbf{Y} &= \mathbf{H} + \textrm{FFN}\!\bigl(\textrm{Norm}(\mathbf{H})\bigr).
\end{aligned}
$$
:eqlabel:`eq_preln-block`

![Transformer 块：注意力与逐位置前馈网络从残差流读取，再把结果加回去。左侧是 2017 年的安排：归一化位于流本身之上，在每次相加之后。右侧是现代安排：归一化移到每个分支上，流从输入到输出不间断地贯通。](../img/mdl-transformers-block-anatomy.svg)
:label:`fig_transformer-block`

## 归一化（Normalization）

### 前置归一化与后置归一化（Pre-Norm vs. Post-Norm）

2017 年最初的 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017` 与 BERT :cite:`Devlin.Chang.Lee.ea.2018` 使用**后置归一化**，在每次相加之后把归一化放在*残差流本身*上：

$$
\begin{aligned}
\mathbf{H} &= \textrm{Norm}\!\bigl(\mathbf{X} + \textrm{Attn}(\mathbf{X})\bigr), \\
\mathbf{Y} &= \textrm{Norm}\!\bigl(\mathbf{H} + \textrm{FFN}(\mathbf{H})\bigr).
\end{aligned}
$$
:eqlabel:`eq_postln-block`

现代架构为何从 :eqref:`eq_postln-block` 切换到 :eqref:`eq_preln-block`？不必训练（training）哪怕一步，就能在初始化处直接看出差别。我们使用一个最小的块 `MiniBlock`，其标志 `pre_norm` 在两种安排之间切换：

```{.python .input #transformer-block-two-arrangements}
%%tab pytorch
class MiniBlock(nn.Module):
    """Attention + MLP on a residual stream; norm placement as a flag."""
    def __init__(self, num_hiddens, pre_norm):
        super().__init__()
        self.pre_norm = pre_norm
        self.attention = d2l.MultiHeadAttention(num_hiddens, 4)
        self.W_1 = nn.Linear(num_hiddens, 4 * num_hiddens)
        self.W_2 = nn.Linear(4 * num_hiddens, num_hiddens)
        self.norm1 = nn.LayerNorm(num_hiddens, eps=1e-5)
        self.norm2 = nn.LayerNorm(num_hiddens, eps=1e-5)

    def ffn(self, X):  # exact GELU
        return self.W_2(F.gelu(self.W_1(X)))

    def forward(self, X):
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.attention(Y, Y, Y)
            return X + self.ffn(self.norm2(X))
        X = self.norm1(X + self.attention(X, X, X))
        return self.norm2(X + self.ffn(X))
```

```{.python .input #transformer-block-two-arrangements}
%%tab jax
class MiniBlock(nnx.Module):
    """Attention + MLP on a residual stream; norm placement as a flag."""
    def __init__(self, num_hiddens, pre_norm, *, rngs):
        self.pre_norm = pre_norm
        self.attention = d2l.MultiHeadAttention(num_hiddens, 4, rngs=rngs)
        self.W_1 = d2l.Linear(num_hiddens, 4 * num_hiddens, rngs=rngs)
        self.W_2 = d2l.Linear(4 * num_hiddens, num_hiddens, rngs=rngs)
        self.norm1 = nnx.LayerNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm2 = nnx.LayerNorm(num_hiddens, epsilon=1e-5, rngs=rngs)

    def ffn(self, X):  # exact GELU
        return self.W_2(jax.nn.gelu(self.W_1(X), approximate=False))

    def __call__(self, X):
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.attention(Y, Y, Y)
            return X + self.ffn(self.norm2(X))
        X = self.norm1(X + self.attention(X, X, X))
        return self.norm2(X + self.ffn(X))
```

### 初始化时的信号传播与词元坍缩（Signal Propagation and Token Collapse at Initialization）
:label:`subsec_signal-propagation`

考虑把一个批量（batch）的、单位方差的随机词元向量 $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ 送过 $L = 32$ 个刚刚初始化的块。下面的函数 `signal_stats` 为栈中每一个权重（weight）矩阵重新抽样：要么像 2017 年的 Transformer 那样采用 Xavier 初始化，要么在给定 `std` 时让元素取自 $\mathcal{N}(0, \textrm{std}^2)$。在每个块 $\ell \in \{1, \dots, L\}$，我们跟踪三个量：

1. **流的标准差**，对 $\mathbf{X}^{(\ell)}$ 的全部元素计算；
2. **词元散布**，衡量为跨 $n$ 个序列位置的标准差（若全部 $n$ 个词元坍缩到同一个向量上，则该值为零）；
3. **查询的梯度（gradient）范数** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$，从栈顶的单位标量损失（loss）反向流回：

```{.python .input #transformer-block-signal-propagation-at-initialization-1}
%%tab pytorch
def signal_stats(pre_norm, std=None, num_blks=32, num_hiddens=256):
    """Token spread, stream RMS, and gradient norms of a fresh stack whose
    weight matrices are Xavier, or N(0, std^2) if std is given."""
    blks = nn.ModuleList([MiniBlock(num_hiddens, pre_norm)
                          for _ in range(num_blks)])
    init = (nn.init.xavier_uniform_ if std is None  # the 2017 initialization
            else lambda W: nn.init.normal_(W, std=std))
    for p in blks.parameters():
        if p.ndim == 2:
            init(p)
    norm = torch.linalg.vector_norm
    H = torch.randn(2, 64, num_hiddens)
    spread, rms = [], []
    for blk in blks:
        H = blk(H)
        spread.append(norm(H - H.mean(1, keepdim=True)) / norm(H))
        rms.append(H.pow(2).mean().sqrt())
    (H * torch.randn_like(H)).mean().backward()  # generic readout loss
    grad_q = [norm(blk.attention.W_q.weight.grad) for blk in blks]
    proj = {n: norm(getattr(blks[-1].attention, n).weight.grad).item()
            for n in ('W_q', 'W_k', 'W_v', 'W_o')}
    return {'spread': torch.stack(spread).tolist(),
            'rms': torch.stack(rms).tolist(),
            'grad_q': torch.stack(grad_q).tolist(), 'proj': proj}
```

```{.python .input #transformer-block-signal-propagation-at-initialization-1}
%%tab jax
def signal_stats(pre_norm, std=None, num_blks=32, num_hiddens=256):
    """Token spread, stream RMS, and gradient norms of a fresh stack whose
    weight matrices are Xavier, or N(0, std^2) if std is given."""
    rngs = nnx.Rngs(d2l.get_key())
    stack = nnx.Sequential(*[MiniBlock(num_hiddens, pre_norm, rngs=rngs)
                             for _ in range(num_blks)])
    init = (nnx.initializers.xavier_uniform() if std is None  # as in 2017
            else nnx.initializers.normal(std))
    for _, m in nnx.iter_graph(stack):
        if isinstance(m, nnx.Linear):
            m.kernel[...] = init(d2l.get_key(), m.kernel.shape)
    X = jax.random.normal(d2l.get_key(), (2, 64, num_hiddens))
    R = jax.random.normal(d2l.get_key(), X.shape)
    # Full fp32 products: on a GPU, JAX's default TF32 rounding (about 1e-3)
    # would swamp token differences of 1e-4
    with jax.default_matmul_precision('highest'):
        H, spread, rms = X, [], []
        for blk in stack.layers:
            H = blk(H)
            spread.append(jnp.linalg.norm(H - H.mean(1, keepdims=True))
                          / jnp.linalg.norm(H))
            rms.append(jnp.sqrt((H ** 2).mean()))
        g = nnx.grad(lambda m: (m(X) * R).mean())(stack)  # generic readout
    gnorm = lambda k, n: jnp.linalg.norm(
        g['layers'][k]['attention'][n]['kernel'][...])
    grad_q = [gnorm(k, 'W_q') for k in range(num_blks)]
    proj = {n: float(gnorm(num_blks - 1, n))
            for n in ('W_q', 'W_k', 'W_v', 'W_o')}
    return {'spread': jnp.stack(spread).tolist(),
            'rms': jnp.stack(rms).tolist(),
            'grad_q': jnp.stack(grad_q).tolist(), 'proj': proj}
```

后置归一化为何会随深度失去词元多样性？把每个词元分成所有词元共享的部分与它自己的部分，$\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$，其中 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 是 $n$ 个位置上的均值（:numref:`fig_mdl-transformers-token-collapse`）。初始化时注意力权重接近均匀，因此每个词元收到几乎相同的更新 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$：偏差被平均掉，只有均值被传递下去。两个投影各自把其输入的平方长度乘以 $g^2 = d\sigma^2$，其中 $\sigma^2$ 是一个权重元素的方差，而随机向量 $\mathbf{u}$ 与 $\boldsymbol{\mu}$ 近乎正交。于是共享部分的能量以因子 $1 + g^4$ 增长，偏差则保持原样。随后的归一化无法弥补这一点。它用同一个因子重新缩放每个词元，这恢复了流的长度，却恢复不了均值与偏差之间的平衡。

![单个后置归一化块中的词元坍缩。每个词元分成共享均值 $\boldsymbol{\mu}$ 与自身偏差 $\boldsymbol{\delta}_i$。近乎均匀的注意力给每个词元加上同一个更新 $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$，因此只有均值在增长。随后的归一化用一个因子重新缩放所有词元，从而缩小偏差。图按 Xavier 初始化（$g = 1$）绘制，此时 $\mathbf{u}$ 与 $\boldsymbol{\mu}$ 等长，该因子为 $1/\sqrt{2}$。](../img/mdl-transformers-token-collapse.svg)
:label:`fig_mdl-transformers-token-collapse`

令 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ 为共享能量与词元特有能量之比。每个块把 $\rho$ 乘以 $1 + g^4$。词元散布，即流的范数中落在偏差上的那一部分，为 $s = (1 + \rho)^{-1/2}$，而 $n$ 个独立的随机词元从 $\rho_0 = 1/(n-1)$ 出发。因此经过 $k$ 个块之后，我们预期

$$
s_k \approx \Bigl(1 + \frac{(1 + g^4)^k}{n - 1}\Bigr)^{-1/2}.
$$
:eqlabel:`eq_collapse-rate`

一旦均值占主导，散布就以每个块 $1/\sqrt{1 + g^4}$ 的因子收缩，在 Xavier 初始化（$g = 1$）下即为 $1/\sqrt{2}$。注意前馈网络并不出现在 :eqref:`eq_collapse-rate` 中。它分别作用于每个词元，分不清均值与偏差，因此几乎不改变二者之比（练习 :exref:`ex_transformer-block-ffn-width-rounding`）。

在前置归一化下（:eqref:`eq_preln-block`），残差流从不被归一化的分母所除：把 $L$ 个块展开，得到直接和 $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$。由于 $2L$ 个独立的子层输出向流中加入方差，未缩放的前置归一化流的均方根随深度按 $\sqrt{1 + 2\ell\sigma^2}$ 增长（为了使全部 $2L$ 个子层所存入的总方差在任意深度 $L$ 上都是 $O(1)$，GPT-2 :cite:`Radford.Wu.Child.ea.2019` 把每个块的残差输出投影 `W_o` 与 `W_2` 的初始化标准差缩放 $1/\sqrt{2L}$，我们在 :numref:`sec_gpt` 中实现这一点，并在练习 :exref:`ex_transformer-block-stream-variance` 中检验）。与此同时，在后置归一化中，BERT :cite:`Devlin.Chang.Lee.ea.2018` 用更小的标准差 $\sigma = 0.02$ 初始化全部线性权重，从而放慢 :eqref:`eq_collapse-rate` 的坍缩（因此在 $d = 256$ 时 $g^2 \approx 0.10$，且 $g^4 \approx 0.01$）。让我们在 32 个块上比较这三种配置（`post-norm`、`pre-norm` 与 `post-norm, std 0.02`）：

```{.python .input #transformer-block-signal-propagation-at-initialization}
%%tab pytorch, jax
arms = {'post-norm': (False, None), 'pre-norm': (True, None),
        'post-norm, std 0.02': (False, 0.02)}
stats, predicted = {}, {}
at = lambda xs, ks=(8, 16, 32): ' '.join(f'{xs[k - 1]:.1e}' for k in ks)
for name, (pre_norm, std) in arms.items():
    stats[name] = s = signal_stats(pre_norm, std)
    print(f'{name}: stream RMS at k=32 {s["rms"][-1]:.2f}')
    print(f'  token spread at k=8,16,32: {at(s["spread"])}')
    if not pre_norm:  # rho_0 = 1/63 for 64 random tokens; Xavier: g = 1
        g2 = 1 if std is None else 256 * std ** 2
        predicted[name] = [(1 + (1 + g2 ** 2) ** k / 63) ** -0.5
                           for k in range(1, 33)]
        print(f'  predicted:                 {at(predicted[name])}')
    print(f'  W_q grad norm at k=1,8,16,32: {at(s["grad_q"], (1, 8, 16, 32))}')
    print('  grad norms at k=32: ' + '  '.join(
        f'{n} {g:.1e}' for n, g in s['proj'].items()))
```

我们把测得的词元散布随块 $k = 1, \ldots, 32$ 的变化，与两条后置归一化分支的预测 :eqref:`eq_collapse-rate` 画在一起（虚线，$n = 64$）：

```{.python .input #transformer-block-signal-propagation-at-initialization-3}
%%tab pytorch, jax
d2l.plot(list(range(1, 33)), [s['spread'] for s in stats.values()]
         + list(predicted.values()), 'block index k', 'token spread',
         legend=list(arms) + ['predicted'], yscale='log', ylim=(1e-6, 2),
         fmts=('C0-', 'C1-', 'C2-', 'k:', 'k:'), figsize=(4.5, 3.3),
         legend_loc='lower left')
```

在标准的 Xavier 后置归一化（`post-norm`）下，词元散布到第 32 块时坍缩到近乎为零（$\sim 10^{-4}$），并紧贴预测 :eqref:`eq_collapse-rate`：序列中的所有词元都被挤成近乎相同的向量。实测曲线略低于虚线，这是前馈网络的微小贡献。缩小后置归一化的初始化（`post-norm, std 0.02`）把逐块收缩放慢到足以在 32 个块上保住词元散布。前置归一化（`pre-norm`）也并非免疫，因为它的注意力子层同样会加到共享均值上。但它的流随深度增长，因此每一次更新所占的比重都小于前一次，散布缓慢衰减：即便在 Xavier 尺度下，32 个块之后仍留下三分之一以上（与此同时，流的均方根按 $\sqrt{L}$ 增长，除非配上 $1/\sqrt{2L}$ 的输出投影缩放；练习 :exref:`ex_transformer-block-stream-variance`）。

### 初始化时的梯度（Gradients at Initialization）

词元坍缩是前向传播的一种性质，但它也决定哪些权重能够学习。我们绘制查询投影的梯度范数 $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ 随块下标 $\ell \in \{1, \dots, 32\}$ 的变化：

```{.python .input #transformer-block-signal-propagation-at-initialization-2}
%%tab pytorch, jax
d2l.plot(list(range(1, 33)), [s['grad_q'] for s in stats.values()],
         'block index k', 'query projection gradient norm',
         legend=list(arms), yscale='log', ylim=(1e-12, 1),
         fmts=('C0-', 'C1-', 'C2-'), figsize=(4.5, 3.3),
         legend_loc='lower left')
```

在 `post-norm` 中，查询梯度在第 1 块最大，约为 $10^{-2}$，到第 32 块降到约 $10^{-9}$。这与深层多层感知机的梯度消失相反：在后者中，离损失最远的层收到的梯度最少。梯度并不是在回传的路上丢失的。它之所以丢失，是因为深层的块在前向路上所看到的东西：一旦进入某个块的词元近乎重合，每个键（key）都得到相同的得分（score），每个值也相同，因此挪动查询不会改变输出中的任何东西。查询梯度因而随词元散布的平方缩小，一个因子是因为得分只通过偏差 $\boldsymbol{\delta}_i$ 而有所不同，另一个因子是因为值也如此；键的梯度也随之缩小。其他权重不受影响。在第 32 块，`W_v` 与 `W_o` 的梯度在 `post-norm` 与 `pre-norm` 中具有相同的数量级（上面每种配置所打印的最后一行）。

在 `pre-norm` 中，$\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ 里的恒等项 $I$ 把梯度从损失带到每一个块。它的查询梯度同样并不均匀：随着词元散布缓慢衰减，它在整栈上大约下降 30 倍。但它保持在 $10^{-3}$ 以上，而后置归一化则损失六个以上的数量级。:citet:`xiong2020layer` 分析了后置归一化 Transformer 在初始化时的另一种失衡，即靠近输出的参数有很大的梯度，并表明这就是后置归一化的训练依赖学习率（learning rate）预热、而前置归一化不需要预热就能训练的原因。

### RMSNorm
:label:`subsec_rmsnorm`

标准的层归一化（:numref:`sec_batch_norm`）用均值 $\mu = \frac{1}{d}\sum_j x_j$ 把每个词元向量 $\mathbf{x} \in \mathbb{R}^d$ 中心化，再按标准差缩放，并施加学到的增益 $\boldsymbol{\gamma}$ 与偏置（bias） $\boldsymbol{\beta}$。:citet:`Zhang.Sennrich.2019` 表明，均值中心化与加性偏置对训练稳定性贡献很小：要紧的是把均方根幅度归一化。丢掉 $\mu$ 与 $\boldsymbol{\beta}$，便得到 **RMSNorm**：

$$
\begin{aligned}
\textrm{RMSNorm}(\mathbf{x}) &= \frac{\mathbf{x}}{\textrm{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \\
\textrm{RMS}(\mathbf{x}) &= \sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon},
\end{aligned}
$$
:eqlabel:`eq_rmsnorm`

其中 $\boldsymbol{\gamma} \in \mathbb{R}^d$ 初始化为全 1，且 $\epsilon = 10^{-5}$。因为 RMSNorm 对每个词元只计算一次平方均值归约 $\frac{1}{d}\sum_j x_j^2$，而不是同时计算均值与方差，所以它执行的显存归约更少，同时准确率（accuracy）与层归一化相当：

```{.python .input #transformer-block-rmsnorm}
%%tab pytorch
def rms_norm(X, weight=1, eps=1e-5):
    return X / torch.sqrt((X * X).mean(-1, keepdim=True) + eps) * weight

x = torch.tensor([1.0, 2.0, 3.0, 6.0])
rmsnorm, layernorm = nn.RMSNorm(4, eps=1e-5), nn.LayerNorm(4, eps=1e-5)
show = lambda v: ' '.join(f'{a:5.2f}' for a in v.tolist())
print(f'ours vs. nn.RMSNorm: max deviation '
      f'{(rms_norm(x) - rmsnorm(x)).abs().max():.1e}')
for name, v in (('x', x), ('3x', 3 * x), ('x + 10', x + 10)):
    print(f'{name:>6}: RMSNorm {show(rms_norm(v))} | '
          f'LayerNorm {show(layernorm(v))}')
```

```{.python .input #transformer-block-rmsnorm}
%%tab jax
def rms_norm(X, weight=1, eps=1e-5):
    return X / jnp.sqrt((X * X).mean(-1, keepdims=True) + eps) * weight

x = jnp.array([1.0, 2.0, 3.0, 6.0])
rngs = nnx.Rngs(d2l.get_key())  # both start at unit gain and zero shift
rmsnorm = nnx.RMSNorm(4, epsilon=1e-5, rngs=rngs)
layernorm = nnx.LayerNorm(4, epsilon=1e-5, rngs=rngs)
show = lambda v: ' '.join(f'{a:5.2f}' for a in v.tolist())
print(f'ours vs. nnx.RMSNorm: max deviation '
      f'{jnp.abs(rms_norm(x) - rmsnorm(x)).max():.1e}')
for name, v in (('x', x), ('3x', 3 * x), ('x + 10', x + 10)):
    print(f'{name:>6}: RMSNorm {show(rms_norm(v))} | '
          f'LayerNorm {show(layernorm(v))}')
```

### 查询–键归一化（Query–Key Normalization (QK-Norm)）
:label:`subsec_qk-norm`

前置归一化所归一化的，是进入注意力子层的输入 $\mathbf{X}$，但在注意力内部，查询 $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ 与键 $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ 还要乘上学到的投影矩阵 $\mathbf{W}_q, \mathbf{W}_k$。若 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 的奇异值在训练过程中增长，缩放点积（scaled dot-product）logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 会随权重尺度二次增长，把 softmax 推进独热（one-hot）饱和，梯度在那里消失 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`。

**查询–键归一化**在计算注意力得分之前，立即对 $\mathbf{Q}$ 与 $\mathbf{K}$ 施加宽度为 $d_h$ 的逐头 `RMSNorm`。由柯西–施瓦茨（Cauchy–Schwarz）不等式，两个单位均方根向量的点积（dot-product）以 $d_h$ 为界，因此缩放后的 logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 的幅度以 $\sqrt{d_h}$ 为界（对随机方向则具有单位方差），不论 $\|\mathbf{W}_q\|$ 与 $\|\mathbf{W}_k\|$ 增长到多大：

```{.python .input #transformer-block-normalizing-queries-and-keys}
%%tab pytorch
def logit_stats(Q, K):
    """Std of the scaled logits; mean entropy of each query's weights."""
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    entropy = -(F.softmax(S, -1) * F.log_softmax(S, -1)).sum(-1).mean()
    return S.std(), entropy

d, d_h = 256, 64
X = torch.randn(64, d)                                # 64 random tokens
W_q, W_k = torch.randn(2, d, d_h) / math.sqrt(d)      # one head
for lam in (1, 4, 16):
    Q, K = X @ (lam * W_q), X @ (lam * W_k)
    s, h = logit_stats(Q, K)
    s_n, h_n = logit_stats(rms_norm(Q), rms_norm(K))
    print(f'lambda {lam:2d}: logit std {s:5.1f}, entropy {h:.2f} | '
          f'QK-norm: logit std {s_n:.2f}, entropy {h_n:.2f}')
```

```{.python .input #transformer-block-normalizing-queries-and-keys}
%%tab jax
def logit_stats(Q, K):
    """Std of the scaled logits; mean entropy of each query's weights."""
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    entropy = -(jax.nn.softmax(S) * jax.nn.log_softmax(S)).sum(-1).mean()
    return S.std(), entropy

d, d_h = 256, 64
X = jax.random.normal(d2l.get_key(), (64, d))         # 64 random tokens
W_q, W_k = jax.random.normal(d2l.get_key(), (2, d, d_h)) / math.sqrt(d)
for lam in (1, 4, 16):
    Q, K = X @ (lam * W_q), X @ (lam * W_k)
    s, h = logit_stats(Q, K)
    s_n, h_n = logit_stats(rms_norm(Q), rms_norm(K))
    print(f'lambda {lam:2d}: logit std {s:5.1f}, entropy {h:.2f} | '
          f'QK-norm: logit std {s_n:.2f}, entropy {h_n:.2f}')
```

当 $Q$ 与 $K$ 在没有查询–键归一化时被缩放 $\lambda = 4\times$ 与 $\lambda = 16\times$，logit 的标准差二次跃升（$\approx 16$ 与 $\approx 256$），softmax 熵向零坍缩；若对 $Q$ 与 $K$ 施加 `rms_norm`，logit 散布与注意力熵对权重尺度完全不变。

## 前馈网络：从 GELU 到 SwiGLU（The Feed-Forward Network: From GELU to SwiGLU）

最初的 Transformer 前馈网络是一个两层的多层感知机，把通道宽度从 $d$ 扩展到 $d_{\textrm{ff}} = 4d$，施加逐元素激活函数（activation function）（:citet:`Vaswani.Shazeer.Parmar.ea.2017` 中为 $\textrm{ReLU}$，GPT-2 与 BERT 中为 $\textrm{GELU}$），再投影回 $d$：

$$
\begin{aligned}
\textrm{FFN}_{\textrm{GELU}}(\mathbf{x}) &= \textrm{GELU}(\mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2, \\
\mathbf{W}_1 &\in \mathbb{R}^{d \times 4d}, \qquad \mathbf{W}_2 \in \mathbb{R}^{4d \times d},
\end{aligned}
$$
:eqlabel:`eq_ffn`

使用 $2 \cdot d \cdot 4d = 8d^2$ 个权重参数。

遵循 :citet:`Dauphin.Fan.Auli.ea.2017` 与 :citet:`Shazeer.2020`，现代 Transformer 用无偏置的 **SwiGLU** 门控线性单元替换 :eqref:`eq_ffn`。它取经 $\textrm{SiLU}$ 激活的门控投影 $\mathbf{x}\mathbf{W}_g$（$\textrm{SiLU}(z) = z \sigma(z)$）与线性升维投影 $\mathbf{x}\mathbf{W}_1$ 的逐元素积，再用 $\mathbf{W}_2$ 投影回 $\mathbb{R}^d$：

$$
\textrm{FFN}_{\textrm{SwiGLU}}(\mathbf{x}) = \bigl(\textrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2.
$$
:eqlabel:`eq_swiglu`

因为 `SwiGLU` 使用*三个*形状为 $d \times d_{\textrm{ff}}$（$\mathbf{W}_g, \mathbf{W}_1$）与 $d_{\textrm{ff}} \times d$（$\mathbf{W}_2$）的矩阵，取 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 便得到 $3 d d_{\textrm{ff}} \approx 8d^2$，与 $4d$ 的 GELU 多层感知机在参数量和浮点运算次数（FLOPs）上都相匹配：

```{.python .input #transformer-block-the-feed-forward-network-1}
%%tab pytorch
class FeedForward(nn.Module):  #@save
    """Position-wise FFN: GELU MLP or SwiGLU at matched parameter count."""
    def __init__(self, num_hiddens, act='swiglu', bias=False):
        super().__init__()
        assert act in ('swiglu', 'gelu'), f'unknown act: {act!r}'
        self.act = act
        if act == 'gelu':
            width = 4 * num_hiddens
        else:  # 'swiglu': three matrices; width 8d/3 matches the MLP budget
            width = round(8 * num_hiddens / 3)
            self.W_g = nn.Linear(num_hiddens, width, bias=bias)
        self.W_1 = nn.Linear(num_hiddens, width, bias=bias)
        self.W_2 = nn.Linear(width, num_hiddens, bias=bias)

    def forward(self, X):
        if self.act == 'gelu':  # The tanh approximation, as in GPT-2
            return self.W_2(F.gelu(self.W_1(X), approximate='tanh'))
        return self.W_2(F.silu(self.W_g(X)) * self.W_1(X))
```

```{.python .input #transformer-block-the-feed-forward-network-1}
%%tab jax
class FeedForward(nnx.Module):  #@save
    """Position-wise FFN: GELU MLP or SwiGLU at matched parameter count."""
    def __init__(self, num_hiddens, act='swiglu', bias=False, *, rngs):
        assert act in ('swiglu', 'gelu'), f'unknown act: {act!r}'
        self.act = act
        if act == 'gelu':
            width = 4 * num_hiddens
        else:  # 'swiglu': three matrices; width 8d/3 matches the MLP budget
            width = round(8 * num_hiddens / 3)
            self.W_g = d2l.Linear(num_hiddens, width, use_bias=bias,
                                  rngs=rngs)
        self.W_1 = d2l.Linear(num_hiddens, width, use_bias=bias, rngs=rngs)
        self.W_2 = d2l.Linear(width, num_hiddens, use_bias=bias, rngs=rngs)

    def __call__(self, X):
        if self.act == 'gelu':  # The tanh approximation, as in GPT-2
            return self.W_2(jax.nn.gelu(self.W_1(X), approximate=True))
        return self.W_2(jax.nn.silu(self.W_g(X)) * self.W_1(X))
```

## 可配置的 `TransformerBlock`（A Configurable `TransformerBlock`）

现在我们组装 `TransformerBlock`。它组合了前置归一化或后置归一化的放置（`pre_norm`）、`RMSNorm` 或 `LayerNorm`（`norm`）、`SwiGLU` 或 `GELU` 前馈网络（`act`）、偏置开关（`bias`），以及可插拔的 `attn_factory` 与 `ffn_factory` 钩子（后面的节因此可以在 :numref:`sec_gpt` 中换上因果旋转位置编码（rotary position embedding, RoPE）注意力，或在 :numref:`sec_moe` 中换上混合专家（mixture of experts, MoE）层，而无需重写这个块）：

```{.python .input #transformer-block-a-configurable-block}
%%tab pytorch
class TransformerBlock(nn.Module):  #@save
    """Configurable transformer block: attention + FFN on a residual
    stream."""
    def __init__(self, num_hiddens, num_heads, *, dropout=0, norm='rms',
                 act='swiglu', pre_norm=True, bias=False, attn_factory=None,
                 ffn_factory=None):
        super().__init__()
        assert norm in ('rms', 'layer'), f'unknown norm: {norm!r}'
        assert num_hiddens % num_heads == 0
        self.pre_norm = pre_norm
        make_norm = nn.RMSNorm if norm == 'rms' else nn.LayerNorm
        self.norm1 = make_norm(num_hiddens, eps=1e-5)
        self.norm2 = make_norm(num_hiddens, eps=1e-5)
        self.attention = (d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                 dropout, bias=bias)
                          if attn_factory is None else attn_factory())
        self.ffn = (FeedForward(num_hiddens, act, bias=bias)
                    if ffn_factory is None else ffn_factory())
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, mask=None, **attn_args):
        # attn_args go on to the attention, e.g. the RoPE tables of d2l.GPT
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.dropout(self.attention(Y, Y, Y, mask, **attn_args))
            return X + self.dropout(self.ffn(self.norm2(X)))
        X = self.norm1(X + self.dropout(self.attention(X, X, X, mask,
                                                       **attn_args)))
        return self.norm2(X + self.dropout(self.ffn(X)))
```

```{.python .input #transformer-block-a-configurable-block}
%%tab jax
class TransformerBlock(nnx.Module):  #@save
    """Configurable transformer block: attention + FFN on a residual
    stream."""
    def __init__(self, num_hiddens, num_heads, *, dropout=0, norm='rms',
                 act='swiglu', pre_norm=True, bias=False, attn_factory=None,
                 ffn_factory=None, rngs):
        assert norm in ('rms', 'layer'), f'unknown norm: {norm!r}'
        assert num_hiddens % num_heads == 0
        self.pre_norm = pre_norm
        make_norm = nnx.RMSNorm if norm == 'rms' else nnx.LayerNorm
        self.norm1 = make_norm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm2 = make_norm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.attention = (d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                 dropout, bias=bias,
                                                 rngs=rngs)
                          if attn_factory is None else attn_factory(rngs))
        self.ffn = (FeedForward(num_hiddens, act, bias=bias, rngs=rngs)
                    if ffn_factory is None else ffn_factory(rngs))
        self.dropout = nnx.Dropout(dropout, rngs=rngs)

    def __call__(self, X, mask=None, **attn_args):
        # attn_args go on to the attention, e.g. the RoPE tables of d2l.GPT
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.dropout(self.attention(Y, Y, Y, mask, **attn_args))
            return X + self.dropout(self.ffn(self.norm2(X)))
        X = self.norm1(X + self.dropout(self.attention(X, X, X, mask,
                                                       **attn_args)))
        return self.norm2(X + self.dropout(self.ffn(X)))
```

### 参数量（Parameter Count）

在 $d = 256, H = 8$ 下，把默认的现代块（`RMSNorm`、`SwiGLU`、`bias=False`）与 2017/GPT-2 变体（`GELU`、`LayerNorm`、`bias=True`）比较，可以确认每种配置都持有 $\approx 12 d^2 = 786{,}432$ 个参数（注意力中 $4d^2$，前馈网络中 $8d^2$）：

```{.python .input #transformer-block-shapes-and-parameters-1}
%%tab pytorch
blocks = {'default': TransformerBlock(256, 8),
          'GELU': TransformerBlock(256, 8, act='gelu'),
          '2017': TransformerBlock(256, 8, norm='layer', act='gelu',
                                   pre_norm=False, bias=True)}
for name, blk in blocks.items():
    attn, ffn, total = (d2l.num_params(m)
                        for m in (blk.attention, blk.ffn, blk))
    print(f'{name:>7}: attention {attn:,}, FFN {ffn:,}, total {total:,} '
          f'= {total / 256 ** 2:.2f} d^2')
```

```{.python .input #transformer-block-shapes-and-parameters-1}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
blocks = {'default': TransformerBlock(256, 8, rngs=rngs),
          'GELU': TransformerBlock(256, 8, act='gelu', rngs=rngs),
          '2017': TransformerBlock(256, 8, norm='layer', act='gelu',
                                   pre_norm=False, bias=True, rngs=rngs)}
for name, blk in blocks.items():
    attn, ffn, total = (d2l.num_params(m)
                        for m in (blk.attention, blk.ffn, blk))
    print(f'{name:>7}: attention {attn:,}, FFN {ffn:,}, total {total:,} '
          f'= {total / 256 ** 2:.2f} d^2')
```

## 小结

**Transformer 块**把**词元混合**（跨序列位置的多头注意力）与**通道混合**（跨 $d$ 个特征的逐位置前馈网络）分开，并把两份更新都加到共享的残差流上。**前置归一化**（:eqref:`eq_preln-block`）只归一化每个子层的输入，使残差流保持为一条不间断的恒等路径，而**后置归一化**（:eqref:`eq_postln-block`）归一化的是流本身；在 Xavier 尺度下，深层后置归一化栈以指数速度失去词元之间的差异（:eqref:`eq_collapse-rate`），并使其上层块的查询梯度与键梯度枯竭，而对每个块的残差输出投影（`W_o` 与 `W_2`）乘以 $1/\sqrt{2L}$，则使前置归一化的流方差在任意深度 $L$ 上保持 $O(1)$。现代的块把 **RMSNorm**（:eqref:`eq_rmsnorm`）与逐头的**查询–键归一化**配对：前者丢掉层归一化的均值减法与加性偏置，后者借助柯西–施瓦茨不等式约束注意力 logit，而不论投影权重如何增长。最后，**SwiGLU**（:eqref:`eq_swiglu`）用宽度为 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 的三矩阵门控乘积，替换双矩阵的 $4d$ 前馈网络，与标准前馈网络的 $8d^2$ 参数和浮点运算预算相匹配。

## 练习

1. **RMSNorm 的尺度不变性及其雅可比（Jacobian）。** 令 $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ 如 :eqref:`eq_rmsnorm` 那样作用，其中 $\epsilon = 0$、$\boldsymbol{\gamma} = \mathbf{1}$。
   1. 证明对每一个标量 $c > 0$，都有 $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$。
   2. 对 $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ 求导，证明雅可比为 $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$，并验证 $J(\mathbf{x})\mathbf{x} = \mathbf{0}$。为何任何平行于 $\mathbf{x}$ 的径向扰动都必须落在 $J(\mathbf{x})$ 的零空间之中？

2. **展开的残差流与梯度的恒等路径。** 把一个 $L$ 块前置归一化栈的 $2L$ 个子层编号为 $f_1, f_2, \dots, f_{2L}$，其中奇数下标是注意力子层，偶数下标是前馈网络子层。
   1. 展开 :eqref:`eq_preln-block`，把 $\mathbf{X}^{(L)}$ 显式写成 $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$。
   2. 用链式法则把 $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ 写成 $2L$ 个雅可比的乘积，展开前面的项，并把所得的恒等项 $\mathbf{I}$ 与后置归一化的乘积相对照：后者的每一个因子都被 $J_{\textrm{Norm}}$ 左乘。

3. **`TransformerBlock` 内部的查询–键归一化。** 编写一个 `attn_factory`，它包装 `d2l.MultiHeadAttention`，并在计算注意力得分之前，对每个头的查询与键施加宽度为 `d // h` 的 RMSNorm。在投影权重被乘以 $4\times$（或 $16\times$）的 16 块栈上，验证注意力熵保持远离零、有下界。

4. **跨深度的流方差预算。** 在前置归一化安排中，每个子层都向残差流添加一份更新。修改 `signal_stats`，使 `W_o` 与 `W_2` 以标准差 $0.02/\sqrt{2L}$ 抽取，其余所有矩阵以标准差 $0.02$ 抽取，并在 $L \in \{8, 16, 32, 64\}$ 上与全部矩阵均为标准差 $0.02$ 的情形比较。验证：若不加该缩放，最终流的均方根随 $L$ 增长；在 $1/\sqrt{2L}$ 规则下则保持接近常数。
   :exlabel:`ex_transformer-block-stream-variance`

5. **词元坍缩的速率。** 预测 :eqref:`eq_collapse-rate` 不含前馈网络的因子，其论据是：只有注意力子层跨词元混合，而前馈网络逐位置作用。
   1. 修改 `MiniBlock`，使注意力子层被跳过（$\mathbf{H} = \textrm{Norm}(\mathbf{X})$），只运行后置归一化的前馈网络，并重新运行 `signal_stats(pre_norm=False)`（删去其中的梯度行，因为不再使用任何注意力权重）。32 个块之后还剩下多少词元散布？
   2. 现在跳过前馈网络，保留注意力子层。在 $k = 8, 16, 32$ 处，测得的散布与 :eqref:`eq_collapse-rate` 有多接近？
   3. 仅含前馈网络的栈确实会略微收缩。GELU 的哪一性质，使一个逐位置的网络能够加上一个所有词元共享的小向量？
   :exlabel:`ex_transformer-block-ffn-width-rounding`

[讨论](https://d2l.discourse.group/t/36774)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.1]{.kicker}

Transformer 块：前置归一化、SwiGLU 与信号传播<br>**残差流 · 前置归一化与后置归一化 · 词元坍缩 · RMSNorm 与查询–键归一化 · SwiGLU · 12d² 普查**
:::
:::

::: {.slide title="为何只堆叠注意力会在深度上失败"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有逐词元非线性：**若注意力层之间没有逐位置前馈网络，线性投影会在每个词元的通道上坍缩成单个低秩映射。
- **词元坍缩与梯度枯竭：**用 Xavier 初始化堆叠 $L = 32$ 个后置归一化块，会把词元散布坍缩到 $\sim 10^{-4}$，并把第 32 块的查询梯度 $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$ 降到 $\sim 10^{-9}$。
:::

::: {.col .fig .big}
@fig:ch11-tf-blk-failure-modes
:::
:::
:::

::: {.slide title="残差流上的词元混合与通道混合"}
[块的结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **共享残差流 $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$：**各子层并不覆盖表示，而是从流中读取，在 $\mathbb{R}^{B \times n \times d}$ 中计算一份更新，再把它加回去。
- **多头注意力（词元混合）：**序列位置 $1, \dots, n$ 得以交流的*唯一*算子（$4d^2$ 个参数）。
- **逐位置前馈网络（通道混合）：**对每个词元向量 $\mathbf{x}_i \in \mathbb{R}^d$ 独立地施加同一个多层感知机，变换注意力所收集的上下文（$8d^2$ 个参数，约占该块的三分之二）。
:::

::: {.col .fig}
@fig:mdl-transformers-block-anatomy
:::
:::
:::

::: {.slide title="归一化的放置：后置归一化与前置归一化"}
[归一化的放置]{.kicker}

::: {.cols .vc}
::: {.col}
- **后置归一化（2017 / BERT）：**把归一化放在主残差流本身上：
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$
- **前置归一化（GPT-2 / Llama / Qwen）：**把归一化移到每个子层的输入分支上，使主流不间断地贯通：
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$
:::

::: {.col .fig}
@fig:ch11-tf-blk-post-vs-pre-eq
:::
:::
:::

::: {.slide title="后置归一化与前置归一化只差两行代码"}
[实现]{.kicker}

我们的诊断用 `MiniBlock` 对两种放置使用相同的权重，只切换 `norm1` 与 `norm2` 所包裹的是残差和，还是分支的输入：

```{.python #transformer-block-exercises-1}
def forward(self, X):
    if self.pre_norm:                      # Pre-norm: normalize each branch input
        Y = self.norm1(X)
        X = X + self.attention(Y, Y, Y)
        return X + self.ffn(self.norm2(X))
    X = self.norm1(X + self.attention(X, X, X))  # Post-norm: normalize the stream
    return self.norm2(X + self.ffn(X))
```

::: {.d2l-note}
因为未经训练的 $L$ 块栈是一个确定性的随机函数，我们可以在初始化（$t = 0$）时测量两种放置如何传播信号方差、词元间多样性与梯度。
:::
:::

::: {.slide title="后置归一化为何会随深度把词元挤到一起"}
[词元坍缩的机制]{.kicker}

::: {.cols .vc}
::: {.col}
- 把每个词元向量分解为 $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$，即序列均值 $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ 加上词元特有的偏差 $\boldsymbol{\delta}_i$。
- **随机注意力强化 $\boldsymbol{\mu}$：**均匀的初始权重给每个词元加上 $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$，而偏差 $\boldsymbol{\delta}_i$ 相互抵消。
- **后置归一化向下重新缩放：**用同一个因子去除每个词元，恢复了流的长度，但在每一层都使 $\boldsymbol{\delta}_i$ 相对于 $\boldsymbol{\mu}$ 变小（`LayerNorm` 中心化的是*通道*，而不是词元）。
:::

::: {.col .fig .big}
@fig:ch11-tf-blk-token-collapse
:::
:::
:::

::: {.slide title="预测词元坍缩的指数速率"}
[数学推导]{.kicker}

::: {.cols .vc}
::: {.col}
- 令 $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ 为共有词元能量与特有词元能量之比，于是相对词元散布为 $s = (1 + \rho)^{-1/2}$。
- 若每个投影的方差增益为 $g^2 = d\sigma^2$，则每个后置归一化块都按 $\rho \mapsto (1 + g^4)\rho$ 放大：
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$
:::

::: {.col .fig}
@fig:ch11-tf-blk-collapse-law
:::
:::
:::

::: {.slide title="测得的词元散布与解析定律相符"}
[实证检验]{.kicker}

::: {.cols .vc}
::: {.col}
- **后置归一化 + Xavier（`C0`）：**词元散布随深度指数衰减，到第 32 块降到 $\sim 10^{-4}$（略低于仅含注意力的虚线，因为 `GELU` 的正均值也会在前馈网络里加上一个小小的共享向量）。
- **后置归一化 + $\mathcal{N}(0, 0.02^2)$（`C2`）：**小权重使 $g^4 \approx 0.01$，在宽度 $d = 256$ 下，词元散布经过 32 层仍保持在 $0.97$。
- **前置归一化 + Xavier（`C1`）：**即便权重取较大的 Xavier 尺度（$g = 1$），前置归一化仍保住可观的词元多样性（$s_{32} \approx 0.37$），而不会指数坍缩。
:::

::: {.col .fig}
@!transformer-block-signal-propagation-at-initialization-3
:::
:::
:::

::: {.slide title="陷阱：固定的权重尺度 0.02 会随模型宽度增长"}
[宽度缩放的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- 对于元素方差固定为 $\sigma^2 = 0.02^2$ 的 $\mathbf{W} \in \mathbb{R}^{d \times d}$，每个投影的方差增益随宽度 $d$ 线性增长：
  $$g^2 = d \sigma^2 = 0.0004\,d$$
- 固定的 $\sigma = 0.02$ 只在 $d \ll 2{,}500$ 时才算小；在前沿宽度（$d = 4{,}096$）下，$g^2 = 1.64 > 1$，后置归一化栈坍缩得比 Xavier 还快。
:::

::: {.col .fig}
@fig:ch11-tf-blk-width-pitfall
:::
:::
:::

::: {.slide title="词元坍缩使查询与键的梯度枯竭"}
[反向信号传播]{.kicker}

::: {.cols .vc}
::: {.col}
- **顶部的 $\mathbf{W}_q, \mathbf{W}_k$ 梯度消失：**当第 32 块的输入词元 $\mathbf{x}_1, \dots, \mathbf{x}_n$ 近乎相同时，扰动 $\mathbf{W}_q$ 或 $\mathbf{W}_k$ 会等量移动全部得分，softmax 加权平均保持不变（$\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$）。
- **并非反向衰减：**后置归一化的 $\mathbf{W}_q$ 梯度在第 1 块最大（$\sim 10^{-2}$），并随词元散布的平方缩小；第 32 块的 $\mathbf{W}_v$ 与 $\mathbf{W}_o$ 梯度在数量级上与前置归一化相当。**前置归一化**（`C1`）在 32 个块上大约损失 30 倍，而不是六个以上的数量级。
:::

::: {.col .fig}
@!transformer-block-signal-propagation-at-initialization-2
:::
:::
:::

::: {.slide title="前置归一化的展开流与 1/√(2L) 残差缩放"}
[前置归一化的方差控制]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $L$ 个前置归一化块展开，便看到一条不间断的恒等高速公路：
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$
- **GPT-2 的 $1/\sqrt{2L}$ 缩放规则：**把每个块里两个残差写入矩阵（`W_o` 与 `W_2`）的初始标准差缩放 $1/\sqrt{2L}$，可使累积流方差在任意深度 $L$ 上满足 $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$。
:::

::: {.col .fig}
@fig:ch11-tf-blk-unrolled-highway
:::
:::
:::

::: {.slide title="RMSNorm：丢掉均值中心化以换取速度"}
[归一化形式]{.kicker}

Zhang 与 Sennrich（2019）表明，`LayerNorm` 的稳定性来自约束均方根幅度，而不是把通道均值 $\mu = \frac{1}{d}\sum_j x_j$ 中心化：

$$\mathrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\mathrm{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \qquad \mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}$$

@!transformer-block-rmsnorm

::: {.d2l-note}
**尺度不变与平移不变：**两种归一化对正的重新缩放都不变（$\mathbf{x} \mapsto 3\mathbf{x}$），而加上一个常数平移（$\mathbf{x} \mapsto \mathbf{x} + 10$）会改变 `RMSNorm`，却不改变 `LayerNorm`。丢掉 $\mu$ 与 $\boldsymbol{\beta}$，可以为每个词元省去一次在高带宽显存（high-bandwidth memory, HBM）上的归约。
:::
:::

::: {.slide title="查询–键归一化（QK-Norm）约束 logit"}
[注意力的稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
- **logit 的二次膨胀：**若 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 的谱范数在训练中增长到 $\lambda$ 倍，注意力 logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ 会按 **$\lambda^2$** 增长，使 softmax 饱和。
- **逐头 `QK-Norm`：**对查询与键施加宽度为 $d_h$ 的 `RMSNorm`，强制 $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$，从而给出硬的柯西–施瓦茨上界：
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$
:::

::: {.col .fig}
@fig:ch11-tf-blk-qknorm-bound
:::
:::
:::

::: {.slide title="QK-Norm 下 logit 与熵的经验不变性"}
[查询–键归一化的验证]{.kicker}

在 $n = 64$ 个随机词元（$d_h = 64$，均匀熵 $\ln 64 \approx 4.16$ 奈特）上，把 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 按 $\lambda \in \{1, 4, 16\}$ 缩放，可以展示 softmax 的坍缩以及 `QK-Norm` 的恢复：

@-transformer-block-normalizing-queries-and-keys
:::

::: {.slide title="QK-Norm 使 logit 散布与熵保持不变"}
[查询–键归一化的验证]{.kicker}

@!transformer-block-normalizing-queries-and-keys

::: {.d2l-note}
没有 `QK-Norm` 时，$16\times$ 的权重增长会使 logit 标准差膨胀 $16^2 = 256\times$，并把注意力熵坍缩到 $\approx 0.01\text{--}0.03$ 奈特（独热）；有 `QK-Norm` 时，logit 散布（$\approx 1.0$）与熵（$\approx 3.7$）完全保持不变。
:::
:::

::: {.slide title="作为键值记忆的前馈网络"}
[通道混合]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 $\mathbf{W}_1$ 的列 $\mathbf{w}_{1,j} \in \mathbb{R}^d$ 与 $\mathbf{W}_2$ 的行 $\mathbf{w}_{2,j} \in \mathbb{R}^d$ 来书写两层前馈网络，便看到一个内容寻址的记忆库（Geva et al., 2021）：
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$
- **占主导的参数份额：**两个 $d \times 4d$ 矩阵持有 $8d^2$ 个参数（GPT-2 Small 中每个块有 $3{,}072$ 个检测槽）。
:::

::: {.col .fig}
@fig:ch11-tf-blk-ffn-kv-memory
:::
:::
:::

::: {.slide title="从 GELU 多层感知机到门控 SwiGLU 网络"}
[门控前馈网络]{.kicker}

::: {.cols .vc}
::: {.col}
- 现代 Transformer 用无偏置的门控 **`SwiGLU`** 网络替换双矩阵的 `GELU` 多层感知机（Shazeer, 2020）：
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$
- **对齐 $8d^2$ 预算：**把隐藏宽度从 $4d$ 缩到 $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$，使三个矩阵的参数量保持为 $3 \times d \times \frac{8}{3}d = 8d^2$。
:::

::: {.col .fig}
@fig:ch11-tf-blk-gelu-vs-swiglu
:::
:::
:::

::: {.slide title="两种前馈网络放在同一个参数量匹配的类里"}
[前馈网络的实现]{.kicker}

我们的 `FeedForward` 模块在 $4d$ 的 `GELU` 多层感知机与 $\frac{8}{3}d$ 的 `SwiGLU` 网络之间干净地切换，参数量与浮点运算预算都恰好是 $8d^2$：

```{.python #transformer-block-exercises-2}
width = 4 * num_hiddens if act == 'gelu' else round(8 * num_hiddens / 3)

def forward(self, X):
    if self.act == 'gelu':                        # 2 matrices of width 4d -> 8d^2
        return self.W_2(F.gelu(self.W_1(X), approximate='tanh'))
    return self.W_2(F.silu(self.W_g(X)) * self.W_1(X))  # 3 matrices of width 8d/3 -> 8d^2
```

::: {.d2l-note}
在 $d = 256$ 时，`act='gelu'` 使用 $2 \times 256 \times 1024 = 524{,}288$ 个参数，而 `act='swiglu'` 使用 $3 \times 256 \times 683 = 524{,}544$ 个参数（由于把 $\frac{8}{3}\cdot 256 = 682.67 \to 683$ 舍入，相当于 $8.004\,d^2$）。
:::
:::

::: {.slide title="一个可配置的 TransformerBlock 与参数普查"}
[统一的块与参数普查]{.kicker}

`TransformerBlock` 把 `norm`（`'rms'` 或 `'layer'`）、`act`（`'swiglu'` 或 `'gelu'`）、`pre_norm`、`bias` 以及可插拔的 `attn_factory` / `ffn_factory` 钩子统一起来，参数量始终持有 $\approx 12d^2$：

@transformer-block-shapes-and-parameters-1

::: {.d2l-note .rule}
**$12d^2$ 的经验法则：**在每一个满足 $H_{\text{kv}} = H$ 的稠密块中，多头注意力持有 **$4d^2$** 个参数（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$），前馈网络持有 **$8d^2$** 个参数，每层合计 **$12d^2$**（在 GPT-2 的 $d = 768$ 下，每个块为 $7.08\text{M}$）。
:::
:::

::: {.slide title="概念检查：设计一个 Transformer 块"}
[检查你的理解]{.kicker}

请解答下面三个设计问题：

1. **不公平的消融（ablation）陷阱：**一位研究者把 $d = 768$ 处的 $4d$ `GELU` 前馈网络换成 `SwiGLU` 前馈网络，但忘了把隐藏宽度从 $4d = 3{,}072$ 改成 $\frac{8}{3}d = 2{,}048$。他们在每个块上意外多加了多少参数？
2. **`QK-Norm` 缩放：**没有 `QK-Norm` 时，把 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 乘以 $\lambda = 8$，注意力 logit 的标准差会放大多少倍？有 `QK-Norm` 时这个倍数是多少？
3. **深度缩放：**在一个 32 块的前置归一化模型中，GPT-2 把 $\mathbf{W}_o$ 与 $\mathbf{W}_2$ 的初始标准差缩放多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **每个块多出 $+4d^2 \approx 2.36\text{M}$ 个参数**（$12d^2 = 7.08\text{M}$ 对 $8d^2 = 4.72\text{M}$，前馈网络规模增加 $50\%$），从而把架构质量与模型容量混为一谈。
2. 没有 `QK-Norm` 时为 **$\lambda^2 = 64\times$**（把 softmax 推向独热）；有 `QK-Norm` 时为 **$1\times$（不变）**。
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**，使全部 $2L = 64$ 条残差分支的方差之和保持 $O(1)$。
:::
:::

::: {.slide title="小结：Transformer 块的结构与稳定性"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **词元混合（$4d^2$）+ 通道混合（$8d^2$）：**多头注意力与 `SwiGLU` 前馈网络（$d_{\text{ff}} = \frac{8}{3}d$）合计每个块 $12d^2$ 个参数。
- **前置归一化 + $1/\sqrt{2L}$ 输出缩放：**保住恒等梯度高速公路，同时使累积流方差在深度 $L$ 上保持 $O(1)$。
- **`RMSNorm` 与 `QK-Norm`：**快速的尺度归一化，以及柯西–施瓦茨 logit 上界（$\le \sqrt{d_h}$）。
:::

::: {.col .fig .big}
@fig:ch11-tf-blk-summary
:::
:::
:::
