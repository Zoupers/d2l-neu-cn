# 缩放定律（Scaling Laws）
:label:`sec_scaling-laws`

预训练（pretraining）一个 Transformer 语言模型（language model）（:numref:`sec_gpt`）时，有两个宏观量决定计算开销：$L$ 个 Transformer 块（Transformer block）中**嵌入（embedding）以外的参数（parameter）$N$**，以及流经优化器（optimizer）的**训练（training）词元（token）$D$**。因为每个词元对每个参数所需的浮点运算次数（FLOPs）是可预测的，固定的训练计算预算 $C$（以浮点运算次数计）就迫使模型大小 $N$ 与数据预算 $D$ 之间做直接权衡：应该用更少的步数训练更大的模型，还是在更多词元上训练更小的模型？

经验性的**神经缩放定律** :cite:`kaplan2020scaling`表明，验证交叉熵（cross-entropy）损失（loss）在 $N$ 与 $D$ 的多个数量级上遵循一张光滑的幂律（power law）曲面 $\mathcal{L}(N, D)$。:citet:`hoffmann2022training` 随后表明，在固定的预训练计算 $C \approx 6 N D$ 下最小化损失，需要让模型参数 $N^*(C)$ 与训练词元 $D^*(C)$ 按**相同比例**缩放（$N^* \propto C^{1/2}, D^* \propto C^{1/2}$，大约 $D^* / N^* \approx 20$ 个词元每参数，:numref:`fig_mdl-transformers-chinchilla`）。本节推导参数普查 $N \approx 12 L d^2$ 与浮点运算规则 $C \approx 6 N D$，用精确的算子计数器检验二者，在 WikiText-103 上跑一个 15 个模型的缩放网格，覆盖 5 种大小与 3 种词元预算，并解释为什么把**推理（inference）成本**计算在内，会推动现代开放模型把更小的模型训练到远远超过 Chinchilla 比例的程度。

```{.python .input #scaling-laws-scaling-laws-and-the-modern-recipe}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #scaling-laws-scaling-laws-and-the-modern-recipe}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #scaling-laws-1}
%%tab pytorch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
```

## 参数计数与浮点运算次数（Counting Parameters and FLOPs）（$N \approx 12 L d^2$，$C \approx 6 N D$）

### 块与嵌入（Blocks vs. Embeddings）

在一个稠密（dense）的、$L$ 块、隐藏宽度为 $d$ 的 `GPT` 中，使用标准多头注意力（multi-head attention）（$H_{\textrm{kv}} = H$），并且 `SwiGLU` 的宽度为 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$（:numref:`sec_transformer-block`）：

- 每个注意力子层（layer）有四个 $d \times d$ 的投影矩阵（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$）：**$4 d^2$** 个参数。
- 每个 `SwiGLU` 前馈网络（feed-forward network, FFN）有三个矩阵（$\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ 与 $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$）：**$8 d^2$** 个参数。
- 因此每个块有 **$12 d^2$** 个矩阵参数（外加 $2d$ 个 `RMSNorm` 增益，即均方根归一化（root mean square normalization, RMSNorm）），$L$ 个块共有

  $$N \;=\; 12 L d^2$$

  个非嵌入矩阵参数，而权重绑定（weight tying）的词元嵌入表再增加 $V d$ 个参数：

```{.python .input #scaling-laws-counting-parameters-1}
%%tab pytorch
gpt = d2l.GPT
```

```{.python .input #scaling-laws-counting-parameters-1}
%%tab jax
def gpt(*args, **kwargs):  # Fresh random weights for every model
    return d2l.GPT(*args, **kwargs, rngs=nnx.Rngs(d2l.get_key()))
```

我们验证，非嵌入参数数等于 $12 L d^2$（误差不超过可忽略的 $O(Ld)$ 归一化（normalization）增益与偏置（bias）），对我们这个 6 块的字节级（byte-level）`GPT` 和 12 块的 GPT-2 Small 都成立：

```{.python .input #scaling-laws-a-parameter-census}
%%tab pytorch, jax
def census(model):
    L, d = len(model.blks), model.num_hiddens
    emb = d2l.num_params(model.token_emb) + (
        d2l.num_params(model.pos_emb) if model.pos == 'learned' else 0)
    total = d2l.num_params(model)
    print(f'embedding {emb / 1e6:6.2f}M ({emb / total:5.1%}),  '
          f'blocks {(total - emb) / 1e6:6.2f}M '
          f'= {(total - emb) / (L * d ** 2):.2f} L d^2,  '
          f'total {total / 1e6:.2f}M')

census(gpt(256))
census(gpt(50257, num_hiddens=768, num_heads=12, num_blks=12,
           pos='learned', norm='layer', act='gelu', bias=True))
```

### 每个参数、每个词元六次浮点运算（Six FLOPs per Parameter and Token）（$C \approx 6 N D$）

为什么一个训练词元在 $N = 12 L d^2$ 个线性投影参数上大约消耗 $6 N$ 次浮点运算？

1. **前向传播（每个词元 $2 N$ 次浮点运算）：** 把词元向量 $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ 乘以权重矩阵 $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$，要做 $d_{\textrm{in}} d_{\textrm{out}}$ 次乘加，即 $= 2 P$ 次浮点运算（其中 $P = d_{\textrm{in}} d_{\textrm{out}}$ 是该矩阵的参数量）。对全部 $N$ 个矩阵参数、在 $D$ 个词元上求和，得到 $2 N D$ 次前向浮点运算。
2. **反向传播（backpropagation）（每个词元 $4 N$ 次浮点运算）：** 对 $\mathbf{Y} = \mathbf{X}\mathbf{W}$ 做反向传播，每个词元需要 *两* 次大小为 $P$ 的矩阵乘法：$\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$（$2P$ 次浮点运算）和 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$（$2P$ 次浮点运算），合计 $4 N D$ 次反向浮点运算。

把前向与反向相加，就得到基本的训练计算近似 :cite:`kaplan2020scaling`：

$$
C \;\approx\; 6 N D.
$$
:eqlabel:`eq_six_nd`

（把上下文（context）窗口长度 $T$ 上的 $Q K^\top$ 与 $A V$ 注意力得分（score）点积（dot-product）算进去，会增加 $12 L T d D$ 次浮点运算，相当于把 $6 N D$ 乘以 $1 + \frac{T}{6d}$；只要 $T \ll 6d$，这个因子就接近 $1$。若某个实现跳过因果（causal）注意力矩阵中被掩码（mask）的那一半，这项修正就减半。）

### 对照硬件计数器核验这套算术（Checking the Arithmetic Against Hardware Counters）
:label:`subsec_scaling-laws-checking`

我们可以在 `gpt(256, act='gelu')` 的单个训练步上，用框架的精确浮点运算计数直接验证 :eqref:`eq_six_nd`：

:begin_tab:`pytorch`
PyTorch 的 `FlopCounterMode` 统计每个算子的浮点运算次数。
:end_tab:

:begin_tab:`jax`
XLA 的代价分析统计已编译程序在 CPU 上的浮点运算次数。
:end_tab:

```{.python .input #scaling-laws-checking-the-arithmetic}
%%tab pytorch
model = gpt(256, act='gelu')
X = torch.randint(0, 256, (64, 128))
Y = torch.randint(0, 256, (64, 128))
N = sum(p.numel() for p in model.parameters() if p.ndim == 2)
with sdpa_kernel(SDPBackend.MATH):  # Attention as visible matrix products
    with FlopCounterMode(display=False) as fwd:
        loss = F.cross_entropy(model(X).flatten(0, 1), Y.flatten())
    with FlopCounterMode(display=False) as bwd:
        loss.backward()
f, b = fwd.get_total_flops(), bwd.get_total_flops()
print(f'forward {f:.3e} FLOPs, {f / (2 * N * X.numel()):.3f} x 2ND')
print(f'step    {f + b:.3e} FLOPs, {(f + b) / (6 * N * X.numel()):.3f} x 6ND')
print(f'backward / forward = {b / f:.2f}')
```

```{.python .input #scaling-laws-checking-the-arithmetic}
%%tab jax
model = gpt(256, act='gelu')
key_x, key_y = jax.random.split(d2l.get_key())
X = jax.random.randint(key_x, (64, 128), 0, 256)
Y = jax.random.randint(key_y, (64, 128), 0, 256)
graphdef, params, rest = nnx.split(model, nnx.Param, ...)
N = sum(p.size for p in jax.tree.leaves(params) if p.ndim == 2)
# Count on the CPU: on a GPU the count depends on the kernels XLA picks
params, rest, X, Y = jax.device_put((params, rest, X, Y), d2l.cpu())

def loss_fn(params, X, Y):
    logits = nnx.merge(graphdef, params, rest)(X)
    return optax.softmax_cross_entropy_with_integer_labels(
        logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)).mean()

f = jax.jit(loss_fn).lower(params, X, Y).compile().cost_analysis()['flops']
s = jax.jit(jax.value_and_grad(loss_fn)).lower(
    params, X, Y).compile().cost_analysis()['flops']
print(f'forward {f:.3e} FLOPs, {f / (2 * N * X.size):.3f} x 2ND')
print(f'step    {s:.3e} FLOPs, {s / (6 * N * X.size):.3f} x 6ND')
print(f'backward / forward = {(s - f) / f:.2f}')
```

测得的反向传播大约是前向传播的两倍（$2.0\text{--}2.1\times$），而 $6 N D$（把绑定的输出头以及注意力得分项 $12 L T d D$ 都算进去）与精确算子计数的差距在几个百分点以内。

## 在 WikiText-103 上的微型缩放研究（A Miniature Scaling Study on WikiText-103）

### 五种模型大小、三种数据预算（Five Model Sizes Across Three Data Budgets）
:label:`subsec_scaling-laws-five-sizes`

为了亲手观察缩放行为，我们在 WikiText-103 上训练一个 **15 个模型**的网格：五种架构，非嵌入参数覆盖 $N \in [0.3\textrm{M}, 14\textrm{M}]$（`(d, L, H)` 从 `(96, 3, 4)` 直到 `(384, 8, 8)`），与三种步数预算 $s \in \{500, 1000, 2000\}$ 步交叉（对应训练字节 $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$）：

```{.python .input #scaling-laws-a-corpus-bigger-than-a-novella}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
print(f'{len(data.train) / 1e6:.0f}M training bytes, '
      f'{len(data.val) / 1e6:.2f}M validation bytes, '
      f'vocabulary of {len(data.vocab)}')
```

语料载入之后，我们用按宽度缩放的峰值学习率（learning rate）$\eta = 2 \times 10^{-3} \cdot (256 / d)$ 训练全部 $5 \times 3 = 15$ 种 `(size, budget)` 配置，并记录每个模型的非嵌入参数数 `Ns` 与验证交叉熵 `val`：

```{.python .input #scaling-laws-five-sizes-one-diet-1}
%%tab pytorch, jax
sizes = ((96, 3, 4), (128, 3, 4), (192, 4, 6), (256, 6, 8), (384, 8, 8))
budgets = (500, 1000, 2000)  # Steps of 64 windows of 128 bytes
Ns, train, val = [], [], {num_steps: [] for num_steps in budgets}
for d, num_blks, num_heads in sizes:
    for num_steps in budgets:
        model = gpt(len(data.vocab), num_hiddens=d, num_heads=num_heads,
                    num_blks=num_blks)
        optimizer = d2l.LMOptimizer(model, lr=2e-3 * 256 / d,
                                    num_steps=num_steps,
                                    warmup=max(100, num_steps // 10))
        losses = d2l.train_steps(model, data, optimizer, num_steps)
        val[num_steps].append(
            math.log(d2l.lm_perplexity(model, data.val_dataloader())))
    # The size of the models just trained, and the training loss of the
    # longest of their runs
    Ns.append(d2l.num_params(model) - d2l.num_params(model.token_emb))
    train.append(sum(losses[-50:]) / 50)
    print(f'd = {d:3d}, {num_blks} blocks, N = {Ns[-1] / 1e6:5.2f}M: '
          'validation ' + ' / '.join(f'{val[s][-1]:.2f}' for s in budgets)
          + f', training {train[-1]:.2f}')
```

### 损失随模型大小、数据预算与计算量的变化（Loss Against Model Size, Data Budget, and Compute）

对每个词元预算 $D$，把验证交叉熵对非嵌入参数 $N$ 画在对数轴上，并再对总训练计算 $C = 6 N D$ 作图：

```{.python .input #scaling-laws-five-sizes-one-diet-2}
%%tab pytorch, jax
tokens = {s: s * 64 * 128 for s in budgets}  # Tokens read in s steps
d2l.plot(Ns, [val[s] for s in budgets], 'non-embedding parameters N',
         'validation loss (nats)',
         legend=[f'D = {tokens[s] / 1e6:.1f}M' for s in budgets],
         xscale='log', yscale='log', fmts=('C0o-', 'C1s-', 'C2^-'),
         legend_loc='outside')
```

把同样这 15 个验证损失重新对总训练计算 $C = 6 N D$ 作图（并打印三次计算量相近的运行，$C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$，彼此相差在 $2\times$ 以内），可以看出计算最优（compute-optimal）的模型大小如何随浮点运算预算的增长而上移：

```{.python .input #scaling-laws-equal-compute}
%%tab pytorch, jax
d2l.plot([[6 * N * tokens[s] for s in budgets] for N in Ns],
         [[val[s][i] for s in budgets] for i in range(len(Ns))],
         'training compute C = 6ND (FLOPs)', 'validation loss (nats)',
         legend=[f'N = {N / 1e6:.2f}M' for N in Ns], xscale='log',
         fmts=('C0o-', 'C1s-', 'C2^-', 'C3v-', 'C4D-'), legend_loc='outside')
for i, s in ((2, 2000), (3, 1000), (4, 500)):  # Larger N, fewer tokens
    print(f'N = {Ns[i] / 1e6:5.2f}M, D = {tokens[s] / 1e6:4.1f}M tokens: '
          f'C = {6 * Ns[i] * tokens[s]:.1e} FLOPs, '
          f'validation {val[s][i]:.2f}')
```

有两个现象很突出：

1. 在最大的词元预算（$2{,}000$ 步，$D = 16.4\textrm{M}$ 字节）下，验证损失随 $\log N$ 几乎线性下降，从小模型一直到中等模型都是如此，然后在最大的模型（$N = 14.16\textrm{M}$）处变平；这里 $2{,}000$ 步（$D/N \approx 1.2$ 字节每参数）相对于 $14\textrm{M}$ 个参数仍然缺少数据。
2. 把全部 15 次运行都对总训练浮点运算次数 $C = 6 N D$ 作图时，它们的下包络描出**帕累托最优计算前沿（Pareto-optimal compute frontier）**：计算量低时小模型胜出；计算量更高时，更大的模型一旦得到足够的步数就会超过它们。

## 计算最优分配（Compute-Optimal Allocation）（Chinchilla 缩放）

### Chinchilla 参数化定律（The Chinchilla Parametric Law）

:citet:`hoffmann2022training`（以及 :citet:`Besiroglu.Erdil.Barnett.ea.2024` 的重新拟合）把验证损失曲面 $\mathcal{L}(N, D)$ 建模为一个不可约的文本熵下限 $L_\infty$，加上 $N$ 与 $D$ 上的两个幂律惩罚：

$$
\mathcal{L}(N, D) \;=\; L_\infty \;+\; \frac{A}{N^\alpha} \;+\; \frac{B}{D^\beta}.
$$
:eqlabel:`eq_chinchilla_law`

### 计算最优划分（The Compute-Optimal Split）（$N^*(C)$ 与 $D^*(C)$）

在约束 $C = 6 N D$ 下对 :eqref:`eq_chinchilla_law` 关于 $N$ 和 $D$ 最小化（代入 $D = C / (6N)$ 并令 $\partial \mathcal{L} / \partial N = 0$），得到最优模型大小 $N^*(C)$ 与最优词元预算 $D^*(C)$ 的幂律缩放：

$$
N^*(C) \;=\; G \left(\frac{C}{6}\right)^a, \qquad D^*(C) \;=\; G^{-1} \left(\frac{C}{6}\right)^b,
$$
:eqlabel:`eq_chinchilla_optimum`

其中

$$
\begin{aligned}
a &\;=\; \frac{\beta}{\alpha + \beta}, \qquad b \;=\; \frac{\alpha}{\alpha + \beta}, \\
G &\;=\; \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}.
\end{aligned}
$$
:eqlabel:`eq_chinchilla_allocation`

![Chinchilla 定律的损失等高线，常数取下文介绍的 Besiroglu 等人（2024）重新拟合，横轴为参数、纵轴为训练词元。虚线：等计算量预算 $C = 6ND$；圆点：每个预算的计算最优模型；橙色：计算最优路径。Chinchilla 的方块落在其预算的最优点上，并盖住对应的圆点；Llama 3 8B 的预算与 Chinchilla 接近，却远离这条路径，大小只有最优大小的十分之一。](../img/mdl-transformers-chinchilla.svg)
:label:`fig_mdl-transformers-chinchilla`

因为 $\alpha \approx \beta \approx 0.34\text{--}0.37$，指数满足 $a \approx b \approx 0.5$：当训练计算 $C$ 增大 $100\times$ 时，模型大小 $N^*$ 与训练词元 $D^*$ 都增大 $\sim 10\times$，计算最优比例 $D^* / N^* \approx 20$ 个词元每参数大致保持不变。

这并不是该问题的第一个答案。两年前，:citet:`kaplan2020scaling` 拟合了同一类幂律，并得出结论：任何额外计算的大部分都应该给模型，即 $N^* \propto C^{0.73}$，于是留给数据的只有 $D^* \propto C^{0.27}$（:numref:`fig_mdl-transformers-kaplan-chinchilla`）。两项研究的分歧主要来自学习率调度。Kaplan 等人对所有运行使用同一套调度，并从小词元预算的中间检查点（checkpoint）读取损失，而那里的学习率尚未衰减。这使“在更少词元上训练”看起来比实际情况更差，于是数据显得不如实际上那么有帮助。他们的模型也较小，至多 $1.5\textrm{B}$ 个参数。Hoffmann 等人训练了最大达 $16\textrm{B}$ 个参数的模型，并把余弦调度匹配到每次运行的长度。我们上面的网格也是这样做的，因此它的 15 次运行各自有自己的余弦地平线（练习 :exref:`ex_scaling-laws-frozen-learning-rate` 度量不这样做时会发生什么）。

![在两个已发表指数下，计算最优模型大小随训练计算的变化，$0.73$（Kaplan 等人）与 $0.5$（Hoffmann 等人）。两条线都经过 $10^{18}$ 次浮点运算处的同一个模型，只有斜率来自论文。预算增大 $100\times$ 时，第一个指数要求模型增大 $29\times$，第二个指数要求增大 $10\times$。方块标记的是 Chinchilla。](../img/mdl-transformers-kaplan-chinchilla.svg)
:label:`fig_mdl-transformers-kaplan-chinchilla`

下面的函数 `optimum` 在 Chinchilla 的训练预算 $C = 5.76 \times 10^{23}$ 次浮点运算处计算 :eqref:`eq_chinchilla_optimum`，一次用 Hoffmann 等人发表的常数，一次用 Besiroglu 等人的重新拟合：

```{.python .input #scaling-laws-the-optimal-split}
%%tab pytorch, jax
fits = {'Hoffmann et al.': (1.69, 406.4, 410.7, 0.34, 0.28),
        'Besiroglu et al.': (1.82, 482.0, 2085.4, 0.348, 0.366)}

def optimum(C, L_inf, A, B, alpha, beta):
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

for name, fit in fits.items():
    N, D = optimum(5.76e23, *fit)
    print(f'{name:17s} N* = {N / 1e9:3.0f}B, D* = {D / 1e12:.2f}T, '
          f'{D / N:3.0f} tokens per parameter')
```

### 为了推理而训练到超过 Chinchilla 最优点（Training Past the Chinchilla Optimum for Inference）

为什么 Llama 3 8B（:numref:`fig_mdl-transformers-chinchilla`）要在 $15\textrm{T}$ 个词元上训练一个 8B 参数的模型（$D / N \approx 1{,}875$ 个词元每参数，几乎是 Chinchilla 比例的 $100\times$），而不是在相同的预训练计算 $C \approx 7 \times 10^{23}$ 次浮点运算下，在 $1.4\textrm{T}$ 个词元上训练一个 Chinchilla 最优的 $70\textrm{B}$ 模型？

因为 Chinchilla **只最小化预训练浮点运算次数 $6 N D$**，忽略了部署之后为服务该模型而花费的 $2 N D_{\textrm{inf}}$ 次推理浮点运算，以及键值缓存（key–value cache, KV cache）的显存 :cite:`Sardana.Portes.Doubov.ea.2024`。沿着等损失等高线 $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ 可以看出：一个在 $15\textrm{T}$ 个词元上过度训练的 8B 模型，损失接近一个按 Chinchilla 分配的 $30\textrm{B}\text{--}40\textrm{B}$ 模型，同时让此后每一个推理词元的服务成本便宜 $4\text{--}5\times$：

```{.python .input #scaling-laws-training-past-the-optimum}
%%tab pytorch, jax
L_inf, A, B, alpha, beta = fits['Besiroglu et al.']
loss = lambda N, D: L_inf + A / N ** alpha + B / D ** beta
reported = {'Chinchilla': (70e9, 1.4e12), 'Llama 3 8B': (8e9, 15e12),
            'Llama 3 405B': (405e9, 15.6e12), 'OLMo 2 7B': (7e9, 4.05e12),
            'Gemma 3 27B': (27e9, 14e12)}
for name, (N, D) in reported.items():
    N_opt, D_opt = optimum(6 * N * D, L_inf, A, B, alpha, beta)
    print(f'{name:12s} {D / N:5.0f} tokens per parameter, '
          f'{N / N_opt:4.2f} x optimal size, '
          f'loss +{loss(N, D) - loss(N_opt, D_opt):.3f}')
```

## 小结

宽度为 $d$、使用 SwiGLU（$d_{\textrm{ff}} \approx \frac{8}{3}d$）的稠密 $L$ 层 Transformer，含有 **$N \approx 12 L d^2$** 个非嵌入矩阵参数（注意力中 $4 L d^2$，前馈网络中 $8 L d^2$），并在 $D$ 个词元上消耗 **$C \approx 6 N D$** 次训练浮点运算（前向 $2 N D$，反向 $4 N D$，:eqref:`eq_six_nd`）。在**Chinchilla 缩放定律**$\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$（:eqref:`eq_chinchilla_law`）下，于固定预训练计算 $C = 6 N D$ 处最小化验证损失时，参数与词元的缩放指数为 $a = \beta/(\alpha+\beta) \approx 0.5$ 和 $b = \alpha/(\alpha+\beta) \approx 0.5$（:eqref:`eq_chinchilla_optimum`--:eqref:`eq_chinchilla_allocation`），大约给出 $D^* / N^* \approx 20$ 个词元每参数。把**生命周期中的推理计算**（$2 N D_{\textrm{inf}}$）与服务延迟计算在内，会把总计算的最优点沿着等损失等高线推向更小的模型 $N$，这些模型在每个参数上被过度训练到数百乃至数千个词元。

## 练习

1. **注意力得分的浮点运算修正（$1 + T / (6d)$）。** 方程 :eqref:`eq_six_nd` 省略了注意力得分与值（value）的乘积 $\mathbf{Q}\mathbf{K}^\top$ 和 $\mathbf{A}\mathbf{V}$，以及输出头 $\mathbf{H}^{(L)}\mathbf{E}^\top$。
   1. 证明：在宽度为 $d$、窗口长度为 $T$ 的 $L$ 块模型中，前向的注意力点积每个窗口做 $4 L T^2 d$ 次浮点运算（每个词元 $4 L T d$ 次），前向加反向的注意力点积每个词元做 $12 L T d$ 次浮点运算（若 FlashAttention 利用因果对称性，则为 $6 L T d$ 次）。
   2. 取 $6 L T d$ 与 $6 N = 72 L d^2$ 之比，证明因果注意力增加的相对浮点运算比例为 $T / (12 d)$（若不做因果分块跳过，则为 $T / (6 d)$）。在什么上下文长度 $T^*$ 上，注意力的浮点运算与 Llama 3 8B（$d = 4096$）的线性投影浮点运算相当？

2. **缩放网格中的总参数与非嵌入参数。** 我们这个五种大小的 WikiText-103 扫描里，每个模型都使用字节词表（vocabulary）（$V = 256$），其中 $V d$ 至多约为 $12 L d^2$ 的 $7\%$。如果同样五种 `(d, L, H)` 骨干（backbone）改为使用 $V = 128{,}256$ 个词元的 BPE 词表（Llama 3），请对它们重新计算 `census`。嵌入表在最小模型（`d=96, L=3`）与最大模型（`d=384, L=8`）中分别会占总参数的多少，以及为什么 :citet:`kaplan2020scaling` 对 $N_{\textrm{non-emb}} = 12 L d^2$ 而不是 $N_{\textrm{total}}$ 拟合幂律？
   :exlabel:`ex_scaling-laws-embedding-count`

3. **余弦衰减地平线与固定步数地平线。** 在我们的 15 次运行缩放研究中，每个预算 $s \in \{500, 1000, 2000\}$ 都运行自己的余弦调度，学习率在第 $s$ 步衰减到零（把调度匹配到运行长度，是 :citet:`hoffmann2022training` 对 :citet:`kaplan2020scaling` 的关键修正）。请对中等模型 `(192, 4, 6)` 用 `LMOptimizer` 内部单一固定的余弦地平线 `num_steps=2000` 重跑这三种预算，只在第 500、1000 和 2000 步读取验证损失。若未能在 $s = 500$ 和 $s = 1000$ 处把学习率衰减掉，短运行的损失会被高估多少？
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

4. **把 Chinchilla 定律拟合到我们的 15 点网格。** 用 `scipy.optimize.minimize`（或网格搜索加非线性最小二乘），把 :eqref:`eq_chinchilla_law` 的参数 $(L_\infty, A, B, \alpha, \beta)$ 拟合到 WikiText-103 扫描中测得的 15 个 `(N, D, val_loss)` 点。这个字节级的 15 点网格给出的缩放指数 $a = \beta/(\alpha+\beta)$ 和 $b = \alpha/(\alpha+\beta)$ 是多少？
   :exlabel:`ex_scaling-laws-fit-grid`

5. **带推理需求 $D_{\textrm{inf}}$ 的生命周期计算优化。** 一个大小为 $N$、在 $D$ 个词元上训练、部署后服务 $D_{\textrm{inf}}$ 个推理词元的模型，消耗的总生命周期浮点运算为 $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$。
   1. 对 $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$ 使用拉格朗日乘子，证明在生命周期计算的最小值 $(N^*, D^*)$ 处，边际比满足

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. 验证当 $D_{\textrm{inf}} = 0$ 时，这恢复了 Chinchilla 平衡 $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$，并在 $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ 且 $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ 个词元时，数值求解 $(N^*, D^*)$。
   :exlabel:`ex_scaling-laws-training-for-inference`

6. **激活检查点（activation checkpointing）与 $8 N D$ 规则。** 完整的块级激活检查点在前向传播中只保存每个块的输入 $\mathbf{X}^{(\ell-1)}$（$2 N D$ 次浮点运算），并在反向传播算出反向矩阵乘积（$4 N D$ 次浮点运算）之前，把每个块的前向传播重算一次。证明激活检查点把预训练计算公式从 $C \approx 6 N D$ 改成 $C \approx 8 N D$，并求出在固定浮点运算预算 $C$ 下，把 :eqref:`eq_chinchilla_optimum` 中的 $6$ 换成 $8$ 会如何缩放 $N^*(C)$ 与 $D^*(C)$。

[讨论](https://d2l.discourse.group/t/36780)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.6]{.kicker}

神经缩放定律与计算最优训练（Chinchilla）<br>**N ≈ 12Ld² 与 C ≈ 6ND · 15 个模型的缩放网格 · 等浮点运算（IsoFLOP）等高线 · Chinchilla 最优点 · 为推理而过度训练**
:::
:::

::: {.slide title="为什么一次 10²⁵ 次浮点运算的运行必须在开始之前就规划好"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- 预训练一个前沿语言模型，是一笔一次性的、不可重复的资本支出，要让数千块 GPU 运行数月（Llama 3 405B 为 $3.8 \times 10^{25}\text{ FLOPs}$）。
- **根本的分配问题：** 给定固定的训练计算预算 $C \approx 6 N D$，应当如何在模型参数 $N$ 与训练词元 $D$ 之间划分 $C$，才能最小化验证损失 $\mathcal{L}(N, D)$？
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-budget-tradeoff
:::
:::
:::

::: {.slide title="参数普查：块（12Ld²）与嵌入（Vd）"}
[参数记账]{.kicker}

在宽度为 $d$、$H_{\text{kv}} = H$、使用 `SwiGLU`（$d_{\text{ff}} \approx \frac{8}{3}d$）的 $L$ 块稠密 Transformer 中，每个块有 $4d^2$ 个注意力权重和 $8d^2$ 个前馈网络权重：

$$N_{\mathrm{blocks}} = 12 L d^2, \qquad N_{\mathrm{total}} = 12 L d^2 + V d + \text{norms/pos}$$

- **小词表（$V = 256$ 字节）：** 嵌入表只占我们这个 $4.79\text{M}$ 参数模型的 $1.4\%$（$N_{\text{blocks}} = 12.01\,L d^2$）。
- **大 BPE 词表（GPT-2 Small 中 $V = 50{,}257$）：** 嵌入表与位置表占 $124.4\text{M}$ 个参数中的 $39.4\text{M}$（$31.6\%$），而 12 个块占 $85.0\text{M}$（$12.02\,L d^2$）。
:::

::: {.slide title="实现参数普查"}
[参数记账]{.kicker}

@scaling-laws-a-parameter-census
:::

::: {.slide title="为什么训练对每个参数、每个词元花费六次浮点运算"}
[C ≈ 6ND 定律]{.kicker}

::: {.cols .vc}
::: {.col}
- 对每个线性投影 $\mathbf{Y} = \mathbf{X}\mathbf{W}$，参数量为 $P = d_{\text{in}} d_{\text{out}}$，跨越 $D$ 个词元：
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$
- **前向（每个词元 $2P$ 次浮点运算）：** $\mathbf{Y} = \mathbf{X}\mathbf{W}$。
- **反向（每个词元 $4P$ 次浮点运算）：** 激活的梯度（gradient）$\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$（$2P$）+ 权重梯度 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$（$2P$）。
:::

::: {.col .fig}
@fig:ch11-tf-scale-six-nd
:::
:::
:::

::: {.slide title="计入注意力得分的点积"}
[注意力的浮点运算项]{.kicker}

::: {.cols .vc}
::: {.col}
- 在每个块内部，注意力还计算 $\mathbf{Q}\mathbf{K}^\top$ 和 $\mathbf{A}\mathbf{V}$（每个词元前向 $4Td$ 次浮点运算，线性投影则为每个词元 $24d^2$ 次），相对修正为 $T / (6d)$（因果分块跳过时为 $T / (12d)$）。
- **短上下文（$T \ll 6d$）：** 在我们的字节级 GPT 中只有 $\approx +8\%$（$T = 128, d = 256$）。
- **长上下文的交叉点（$T \ge 6d$）：** 在 Llama 3 8B（$d = 4{,}096$）中，当 $T = 6d = 24{,}576$ 个词元时与投影的浮点运算相当。
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-attn-crossover
:::
:::
:::

::: {.slide title="用精确的硬件计数器验证 C ≈ 6ND" only="pytorch"}
[经验性的浮点运算审计]{.kicker}

在批量（batch）$(64, 128)$ 上（$D_{\text{step}} = 8{,}192$ 个词元），用 `FlopCounterMode` 测量 `gpt(256, act='gelu')` 的一次完整前向加反向，证实了这一解析推导：

@!scaling-laws-checking-the-arithmetic

::: {.d2l-note .rule}
精确的矩阵乘法浮点运算计数落在 **$1.082 \times 6 N D$**，与 $1 + \frac{4 L T d}{2 N} = 1.082$ 在小数点后三位上一致，反向与前向之比为 **$\mathbf{2.00}$**（$4 N D$ 对 $2 N D$）。
:::
:::

::: {.slide title="用精确的硬件计数器验证 C ≈ 6ND" only="jax"}
[经验性的浮点运算审计]{.kicker}

用编译后该步的 HLO `cost_analysis()`，在批量 $(64, 128)$ 上（$D_{\text{step}} = 8{,}192$ 个词元）测量 `gpt(256, act='gelu')` 的一次完整前向加反向，证实了这一解析推导：

@!scaling-laws-checking-the-arithmetic

::: {.d2l-note .rule}
HLO 代价分析给出 **$1.116 \times 6 N D$**，反向与前向之比为 **$2.06$**，比矩阵乘法的预测 $1 + \frac{4 L T d}{2 N} = 1.082$ 以及比值 $2$（$4 N D$ 对 $2 N D$）高出几个百分点。
:::
:::

::: {.slide title="WikiText-103 上 15 个模型的经验缩放研究"}
[缩放网格设计]{.kicker}

为了亲手观察神经缩放定律，我们训练一个 $5 \times 3$ 的网格，共 **15 个字节级 GPT**，非嵌入参数 $N$ 跨越 $43\times$，并有三种数据预算 $D$：

| 实验轴 | 这 15 次运行网格中的取值 | 范围与目的 |
| :--- | :--- | :--- |
| **5 种骨干大小 `(d, L, H)`** | `(96, 3, 4)`、`(128, 3, 4)`、`(192, 4, 6)`、`(256, 6, 8)`、`(384, 8, 8)` | 非嵌入参数 $N \in [0.33\text{M},\; 14.16\text{M}]$（跨度 $43\times$） |
| **3 种步数预算（$s$ 步）** | $500$、$1{,}000$、$2{,}000$ 步（每步 $8{,}192$ 字节） | 字节数 $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$（为 $270\text{M}$ 语料的 $\le 6\%$） |
| **按宽度缩放的峰值学习率** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | 最优 AdamW 学习率与宽度 $d$ 成反比 |
| **匹配的余弦地平线** | 预热（warmup）$\max(100, s/10)$，余弦在第 $s$ 步衰减到 $0$ | 每次运行都在它自己的退火（annealing）调度的末端被评估 |
:::

::: {.slide title="陷阱：固定地平线会扭曲缩放指数"}
[实验方法上的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **Hoffmann 等人（2022）对 Kaplan 等人（2020）的修正：** 在一份单一的 $2{,}000$ 步余弦调度中，第 $500$ 步的学习率仍接近峰值（$\eta_{500} \approx 0.9\,\eta_{\max}$）。
- **小预算上的系统性偏差：** 读取一份尚未退火的调度的中间检查点，会人为抬高短运行的损失，使额外的词元 $D$ 看起来不如额外的参数 $N$ 有价值。
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-cosine-horizon
:::
:::
:::

::: {.slide title="网格结果：只增大 N 会遇到收益递减"}
[经验缩放曲面]{.kicker}

::: {.cols .vc}
::: {.col}
- **在固定词元 $D$ 下增大 $N$：** 模型大小从 $0.59\text{M} \to 1.77\text{M}$ 变为三倍，损失下降 $0.05\text{--}0.09\text{ nats}$；而从 $4.72\text{M} \to 14.16\text{M}$ 变为三倍只获得 $0.02\text{--}0.04\text{ nats}$，因为 $500\text{--}2{,}000$ 步让 $14.16\text{M}$ 的模型缺少数据。
- **在固定大小 $N$ 下增大 $D$：** 词元变为四倍（$4.1\text{M} \to 16.4\text{M}$），每一种模型大小的验证损失都下降 **$0.20\text{--}0.27\text{ nats}$**。
:::

::: {.col .fig}
@!scaling-laws-five-sizes-one-diet-2
:::
:::
:::

::: {.slide title="等浮点运算的权衡：训练更久的较小模型胜出"}
[帕累托计算前沿]{.kicker}

::: {.cols .vc}
::: {.col}
- **把全部 15 次运行对总浮点运算次数 $C = 6 N D$ 作图：** 在计算量 $C$ 重叠的地方，**在更多词元上训练的较小模型**一致地得到更低的验证损失。
- **具体的等浮点运算比较：**
  - $N = 14.16\text{M}$ 配 $D = 4.1\text{M}$（$C = 3.5 \times 10^{14}$）：**$1.42\text{ nats}$**
  - $N = 4.72\text{M}$ 配 $D = 8.2\text{M}$（$C = 2.3 \times 10^{14}$）：**$1.34\text{ nats}$**
  - $N = 1.77\text{M}$ 配 $D = 16.4\text{M}$（$C = 1.7 \times 10^{14}$）：**$1.29\text{ nats}$**（浮点运算只有 *一半*，损失却最低）。
:::

::: {.col .fig}
@!scaling-laws-equal-compute
:::
:::
:::

::: {.slide title="Chinchilla 参数化缩放定律"}
[参数化损失曲面]{.kicker}

::: {.cols .vc}
::: {.col}
- Hoffmann 等人（2022）把验证损失 $\mathcal{L}(N, D)$ 分解为三个相加的项：
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$
- **熵下限（$L_\infty \approx 1.7\text{--}1.8$）：** 自然语言不可约的熵。
- **模型容量（$A / N^\alpha$）与数据样本（$B / D^\beta$）：** 幂律惩罚，$\alpha \approx 0.35, \beta \approx 0.37$。
:::

::: {.col .fig}
@fig:ch11-tf-scale-chinchilla-surface
:::
:::
:::

::: {.slide title="推导计算最优划分 N*(C) 与 D*(C)"}
[约束优化]{.kicker}

为了在固定计算预算 $C = 6 N D$ 下最小化 $\mathcal{L}(N, D)$，把 $D = C / (6N)$ 代入 $\mathcal{L}(N, C/(6N))$，并令关于 $N$ 的导数为零：

$$\frac{d}{dN}\left(L_\infty + A N^{-\alpha} + B (C/6)^{-\beta} N^\beta\right) = -\alpha A N^{-\alpha-1} + \beta B (C/6)^{-\beta} N^{\beta-1} = 0$$

- **令边际收益相等（$\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$）：** 在计算最优点，有限模型的惩罚与有限数据的惩罚以成比例的速率缩小：
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  其中 $a = \frac{\beta}{\alpha + \beta}$，$b = \frac{\alpha}{\alpha + \beta}$，$G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$。
- **等比例缩放（$a \approx b \approx 0.5$）：** 因为 $\alpha \approx \beta$，把计算 $C$ 缩放 $100\times$ 时，**$N^*$ 与 $D^*$ 都缩放 $\sim 10\times$**。
:::

::: {.slide title="等浮点运算等高线与计算最优路径"}
[几何直觉]{.kicker}

::: {.cols .vc}
::: {.col}
- **等浮点运算预算线（虚线，对数–对数坐标上斜率为 $-1$）：** 训练计算 $C = 6 N D$ 为常数的直线。
- **计算最优脊线（橙色线，斜率 $\approx +1$）：** 连接切点 $(N^*(C), D^*(C))$，也就是每条预算线与尽可能低的损失等高线相切之处。
- **每个参数 20 个词元的规则：** 沿橙色路径，$D^* / N^* \approx 20$ 个词元每参数（`Chinchilla` 70B，训练于 $1.4\text{T}$ 个词元）。
:::

::: {.col .fig}
@fig:mdl-transformers-chinchilla
:::
:::
:::

::: {.slide title="等浮点运算等高线与计算最优路径（续）"}
[几何直觉]{.kicker}

在 Chinchilla 的预算 $C = 5.76 \times 10^{23}$ 次浮点运算上，对两套已发表的拟合计算闭式最优 $N^*(C), D^*(C)$：

@scaling-laws-the-optimal-split
:::

::: {.slide title="调和 Kaplan（2020）与 Chinchilla（2022）"}
[指数为何改变]{.kicker}

::: {.cols .vc}
::: {.col}
- **Kaplan 等人（2020）：** 从未经退火的学习率调度中读取中间损失，并略去嵌入参数 $V d$，得到 $N^* \propto C^{0.73}, D^* \propto C^{0.27}$。
- **Chinchilla（2022）及其复现：** 把余弦衰减地平线匹配到每个预算 $s$，并计入总参数与总浮点运算，得到 $N^* \propto C^{0.50}, D^* \propto C^{0.50}$（$D^* / N^* \approx 20$）。
:::

::: {.col .fig .big}
@fig:ch11-tf-scale-kaplan-vs-chinchilla
:::
:::
:::

::: {.slide title="为什么部署的模型训练到远远超过 Chinchilla 比例"}
[顾及推理的缩放]{.kicker}

看看近期的开放权重模型，相对于它们的 Chinchilla 预训练最优点落在哪里：

@!scaling-laws-training-past-the-optimum

- **Chinchilla 只优化预训练成本（$6 N D$）：** 它对发布之后服务模型所花的推理浮点运算（每个生成词元 $2 N$ 次）和显存（VRAM）**赋以零成本**。
- **最优点附近平坦的损失等高线：** 把 `Llama 3 8B` 放在 $15\text{T}$ 个词元上训练（$1{,}875\text{ tokens/param}$，只是该预算下 Chinchilla 最优大小的 $0.10\times$），相对于一个 Chinchilla 最优的 $\sim 80\text{B}$ 模型只多付 $+0.054\text{ nats}$，同时让**每一个推理词元的生成便宜 $\sim 10\times$**。
:::

::: {.slide title="生命周期计算：平衡预训练与服务"}
[总拥有成本]{.kicker}

::: {.cols .vc}
::: {.col}
- 跨越 $D$ 个训练词元与 $D_{\text{inf}}$ 个生成出来的推理词元，总生命周期计算为：
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$
- **Llama 3 8B（$D = 15\text{T}$）相对一个等损失的 34B Chinchilla 模型的回本阈值：** 预先多花的 $5.9 \times 10^{23}$ 次训练浮点运算，使每个生成词元节省 $5.2 \times 10^{10}\text{ FLOPs}$，在 **$D_{\text{inf}} \approx 11.3\text{T}$ 个推理词元**之后回本。
:::

::: {.col .fig}
@fig:ch11-tf-scale-lifetime-tco
:::
:::
:::

::: {.slide title="概念检查：浮点运算记账与预算分配"}
[检查你的理解]{.kicker}

用三个计算来检验你对缩放定律的掌握：

1. **GPT-2 Small 的计算与注意力修正：** GPT-2 Small 共有 $N = 124\text{M}$ 个参数（$d = 768$），大约在 $D = 10\text{B}$ 个词元上、以上下文长度 $T = 1{,}024$ 训练。估计它的 $6ND$ 训练浮点运算，以及相对的注意力得分修正 $T / (6d)$。
2. **计算预算扩大 100×：** 如果一个实验室把预训练计算预算 $C$ 提高 $100\times$（从 $10^{23}$ 到 $10^{25}\text{ FLOPs}$），应当把模型参数 $N^*$ 和训练词元 $D^*$ 缩放多少倍，才能留在 Chinchilla 的计算最优路径上（$a \approx b \approx 0.5$）？
3. **激活检查点（$8ND$）：** 完整的块级激活检查点在反向传播（$4ND$）期间把前向传播（$2ND$）重算一次。这会怎样改变每个词元的训练成本公式？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**，注意力项在线性投影之上再增加 $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$。
2. $N^*$ 与 $D^*$ 都缩放 **$100^{0.5} = \mathbf{10\times}$**，比例 $D^* / N^* \approx 20$ 个词元每参数保持不变。
3. 总训练计算从 $C \approx 6 N D$ 增加 $33\%$，变为 **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**，以此换取每层 $O(1)$ 的激活显存。
:::
:::

::: {.slide title="小结：参数、浮点运算与 Chinchilla 缩放定律"}
[要点]{.kicker}

| 定律 / 量 | 公式 | 实际含义与经验法则 |
| :--- | :--- | :--- |
| **非嵌入参数** | $N \approx 12 L d^2$（$4 L d^2$ 次注意力 $+ 8 L d^2$ 前馈网络） | 对稠密模型精确到 $<1\%$；绑定嵌入再加 $V d$ |
| **训练浮点运算** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | 前向 $2ND$，反向 $+ 4ND$；只有当 $T \gtrsim 6d$ 时注意力才占主导 |
| **Chinchilla 损失曲面** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | 加性分解为熵下限、容量误差与数据误差 |
| **计算最优划分** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | $N$ 与 $D$ 随 $\sqrt{C}$ 等比例缩放；保持 $D^* / N^* \approx 20\text{ tokens/param}$ |
| **推理最优的偏移** | 沿 $\mathcal{L}(N,D)=\mathcal{L}_0$ 最小化 $6 N D + 2 N D_{\text{inf}}$ | 把更小的模型训练到 $200\text{--}2{,}000\text{ tokens/param}$，以削减服务成本 |
:::
