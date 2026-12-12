# 选择性状态空间模型（Selective State Space Models）
:label:`sec_mamba`

:numref:`sec_ssm` 的 S4D 层（layer）对滞后 $k$ 处的每一个词元（token）一视同仁：$k$ 步之前的输入以固定的卷积权重 $K_k$ 贡献到当前输出，不论那个输入是一段话里的关键名词，还是一个逗号。自然语言需要*基于内容的选择*（content-based selection）：大多数词元可以很快丢掉，而少数关键词元必须被用力写入，并在随句子而变的位置上保持数百步。状态空间模型（state space model）能否逐个词元地决定留下什么、留多久？

前面两节里的两个模型，各自拿着答案的一半：

- `MinGRU`（:numref:`sec_linear-recurrence`）的最小 GRU（minGRU）根据当前输入词元来计算衰减门（decay gate），因此可以留下一个词元、覆写下一个；但它的门从一步的半衰期（half-life）起步，而且每个通道（channel）只持有一个标量（scalar）状态（state）。
- `S4D`（:numref:`sec_ssm`）起步时，每个通道有 $N$ 个状态，半衰期从 $1$ 步跨越到约 $700$ 步，但它的动力学是时不变（time-invariant）的。

*选择性*（selective）状态空间模型由 :citet:`Gu.Dao.2023` 随 Mamba 架构一同提出，把两者合而为一：离散化（discretization）之后的状态空间模型，其步长（step size）$\Delta_t$，连同写入（write）向量 $\mathbf{B}_t$ 和读向量（read vector）$\mathbf{C}_t$，都变成当前输入 $\mathbf{x}_t$ 的函数。令 $\Delta_t \to 0$，就冻结状态，并忽略一个没有信息的填充词元（filler token）；把 $\Delta_t$ 取得大，就写入一个显著词元，并让状态此前持有的内容衰减。动力学既然随步而变，快速傅里叶变换（fast Fourier transform, FFT）卷积就不再适用，但 :numref:`sec_linear-recurrence` 的并行结合扫描（parallel associative scan）仍然能在 $O(\log_2 T)$ 轮里训练这一层。下面我们在选择性复制（selective copying）上给 `S4D` 和 `MinGRU` 做基准，说明单个状态的选择性状态空间模型在数学上等价于一个 minGRU 的门，用省内存的自定义伴随（adjoint）反向扫描 `adjoint_scan` 来构建 `SelectiveSSM` 和 `Mamba`，查看训练好的 Mamba 层如何填充自己的状态，并在字节级（byte-level）的 WikiText-103 上评估它。

```{.python .input #mamba-selective-state-space-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mamba-selective-state-space-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 选择性复制（Selective Copying）

:citet:`Gu.Dao.2023` 的合成*选择性复制*基准（benchmark）把依赖于内容的保留单独抽了出来（:numref:`fig_selective_copy`）。在我们的设置里，一条序列（sequence）由 $1{,}024$ 个填充词元（`0`）组成，其中在*随机*的位置插入 $4$ 个带标记的符号（symbol）（从词元 `2..9` 里均匀抽取），末尾再跟上 $4$ 个查询词元（query token）（`1`）。在第 $j$ 个查询词元上，模型必须按顺序输出第 $j$ 个带标记的符号（随机水平（chance）下的准确率（accuracy）是 $1/8 = 0.125$）。因为符号的位置从一条序列到另一条随机变化，任何一个只按滞后 $T - s$ 来给输入加权的时不变滤波器（filter）都必然失败。

![选择性复制任务。少数带标记的符号（带颜色）散落在填充词元（灰色）之中，位置逐条序列而变；到了查询词元，模型必须按顺序输出这些符号。](../img/mdl-modernrnn-selective-copy.svg)
:label:`fig_selective_copy`

```{.python .input #mamba-selective-copying-1}
%%tab pytorch
def copy_batch(batch_size, num_fillers=1024, num_marked=4, num_symbols=8,
               device=None):
    """Symbols at random positions among fillers, then query tokens."""
    X = torch.zeros(batch_size, num_fillers + num_marked, dtype=torch.long,
                    device=device)
    X[:, num_fillers:] = 1  # Query tokens
    Y = torch.randint(2, 2 + num_symbols, (batch_size, num_marked),
                      device=device)
    positions = torch.rand(batch_size, num_fillers, device=device).argsort(1)
    X.scatter_(1, positions[:, :num_marked].sort(1).values, Y)
    return X, Y

X, Y = copy_batch(2, num_fillers=12)
print(X, Y, sep='\n')
```

```{.python .input #mamba-selective-copying-1}
%%tab jax
def copy_batch(key, batch_size, num_fillers=1024, num_marked=4,
               num_symbols=8):
    """Symbols at random positions among fillers, then query tokens."""
    key_y, key_p = jax.random.split(key)
    Y = jax.random.randint(key_y, (batch_size, num_marked), 2, 2 + num_symbols)
    positions = jnp.argsort(
        jax.random.uniform(key_p, (batch_size, num_fillers)), 1)
    X = jnp.zeros((batch_size, num_fillers + num_marked), dtype=jnp.int32)
    X = X.at[:, num_fillers:].set(1)  # Query tokens
    rows = jnp.arange(batch_size)[:, None]
    X = X.at[rows, jnp.sort(positions[:, :num_marked], 1)].set(Y)
    return X, Y

X, Y = copy_batch(d2l.get_key(), 2, num_fillers=12)
print(X, Y, sep='\n')
```

要在选择性复制上评估模型，`train_copy` 用 Adam 把一个网络训练 1,500 步（`lr=3e-3`，批量（batch）大小 64），经由 `d2l.train_queries`，并在 1,024 条新的测试序列上评估查询准确率：

```{.python .input #mamba-selective-copying-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def train_copy(model):
    """Train for 1,500 steps on fresh batches of selective copying; return
    the test accuracy."""
    num_steps = 1500
    device = d2l.try_gpu()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    d2l.train_queries(model, lambda step: copy_batch(64, device=device),
                      num_steps, optimizer)
    X, Y = copy_batch(1024, device=device)
    return float(torch.stack([d2l.query_accuracy(model, X_i, Y_i)  # In parts
                              for X_i, Y_i in zip(X.split(128), Y.split(128))
                              ]).mean())
```

```{.python .input #mamba-selective-copying-2}
%%tab jax
def train_copy(model):
    """Train for 1,500 steps on fresh batches of selective copying; return
    the test accuracy."""
    num_steps = 1500
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(3e-3)), wrt=nnx.Param)
    key = d2l.get_key()  # New data every run
    d2l.train_queries(model, lambda step: copy_batch(
        jax.random.fold_in(key, step), 64), num_steps, optimizer)
    X, Y = copy_batch(jax.random.fold_in(key, num_steps), 1024)
    return float(jnp.stack([d2l.query_accuracy(model, X[i:i + 128],  # In parts
                                               Y[i:i + 128])
                            for i in range(0, 1024, 128)]).mean())
```

包装函数 `copy_runs` 把一种架构的 `num_runs=2` 个相互独立的随机种子（seed）训练起来，打印它的参数（parameter）个数和测试准确率，并返回这些训练好的模型：

```{.python .input #mamba-selective-copying-4}
%%tab pytorch, jax
def copy_runs(name, make_model, num_runs=2):
    """Train num_runs fresh models; print their accuracies; return them."""
    models = [make_model() for _ in range(num_runs)]
    accuracies = [train_copy(model) for model in models]
    print(f'{name:20s} {d2l.num_params(models[0]):6,} parameters, accuracy '
          + ', '.join(f'{acc:.2f}' for acc in accuracies))
    return models
```

我们先在宽度 $d = 48$ 的两块 `d2l.SeqLM` 上做基准，序列混合器（sequence mixer）分别取时不变的 `d2l.S4D`，以及依赖于输入、具有选择性的 `d2l.MinGRU`：

```{.python .input #mamba-selective-copying-3}
%%tab pytorch
models = {}
for name, mixer in (('S4D', lambda: d2l.S4D(48)),
                    ('minGRU', lambda: d2l.MinGRU(48, 48))):
    models[name] = copy_runs(name, lambda: d2l.SeqLM(
        10, 48, [mixer() for _ in range(2)]))
```

```{.python .input #mamba-selective-copying-3}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
models = {}
for name, mixer in (('S4D', lambda: d2l.S4D(48, rngs=rngs)),
                    ('minGRU', lambda: d2l.MinGRU(48, 48, rngs=rngs))):
    models[name] = copy_runs(name, lambda: d2l.SeqLM(
        10, 48, [mixer() for _ in range(2)], rngs=rngs))
```

正如所料，时不变的 `S4D` 停在随机水平附近（$\le 0.20$），而依赖于输入的选择性 minGRU 则到达大约 $0.75$ 到 $0.95$，视那一次运行而定。要注意 minGRU 为什么在这里成功，尽管它的门从一步的半衰期起步（这一点在 :numref:`sec_ssm` 的 1,000 步固定延迟回忆（delayed recall）上是失败的）：在选择性复制里，带标记的符号偶尔会落在离查询很近的地方，于是给出短视界的梯度（gradient），逐步把这些门教会，让它们把符号保持着穿过更长的填充段（练习 :exref:`ex_mamba-short-memories`）。

## 选择性动力学（Selective Dynamics）

### 依赖于输入的步长（Input-Dependent Step Sizes）
:label:`subsec_selective-dynamics`

我们分两步来构造选择性状态空间模型。首先考虑单个通道、单个状态（$N = 1$）、速率 $\lambda = -1$、在零阶保持（zero-order hold）之下的情形（:numref:`subsec_zoh`）：$h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$。不再把 $\Delta$ 当作固定的参数，而是从当前词元的一个线性投影（projection）$s_t = \mathbf{w}^\top \mathbf{x}_t + b$ 算出 $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$。把 $-\Delta_t$ 取指数，就得到一条精确的代数恒等式：

$$
e^{-\Delta_t} = e^{-\log(1 + e^{s_t})} = \frac{1}{1 + e^{s_t}} = \sigma(-s_t).
$$
:eqlabel:`eq_step-gate`

取 $z_t = \sigma(-s_t)$，零阶保持的更新就变成 $h_t = z_t h_{t-1} + (1 - z_t) x_t$，正是 minGRU 那种精确的凸组合（convex combination）（:numref:`subsec_mingru`，:citet:`Gu.Dao.2023` 的定理 1）。当一个填充词元给出 $s_t = -4.6$ 时，$\Delta_t \approx 0.01$、$z_t = 0.99$（保留状态的 $99\%$，半衰期 69 步）；当一个带标记的符号给出 $s_t = 2$ 时，$\Delta_t \approx 2.1$、$z_t \approx 0.12$（用这个新符号覆写状态）。经由 $\Delta_t = \textrm{softplus}(s_t)$ 来参数化这个门，也让 S4D 的多时间尺度（timescale）初始化变得直接：把偏置（bias）$b$ 选得使 $\textrm{softplus}(b) \in [0.001, 0.1]$，门就从半衰期 $7$ 步到 $693$ 步起步；而且关键在于，单个通道的步长 $\Delta_{t,c}$ 可以同时驱动速率各不相同的 $N$ 个状态 $\lambda_1, \ldots, \lambda_N$。

### 写入向量与读向量（Write and Read Vectors）

现在给这一层的 $H$ 个通道（在 Mamba 里 $H = 2d$）各配一个 $N$ 维状态向量 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$，速率 $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ 初始化为 $(-1, \ldots, -N)^\top$。从当前这个 $H$ 维输入 $\mathbf{x}_t$，这一层算出逐通道的步长 $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$，外加一个全体通道共享的写入方向 $\mathbf{B}_t \in \mathbb{R}^N$ 和读方向 $\mathbf{C}_t \in \mathbb{R}^N$：

$$
\begin{aligned}
\boldsymbol{\Delta}_t &= \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta), \\
\mathbf{B}_t &= \mathbf{W}_B \mathbf{x}_t, \qquad
\mathbf{C}_t = \mathbf{W}_C \mathbf{x}_t.
\end{aligned}
$$

每个通道 $c \in \{1, \ldots, H\}$ 接着更新自己的 $N$ 个状态，并读出输出：

$$
\begin{aligned}
\mathbf{h}_t^{(c)} &= e^{\Delta_{t,c} \boldsymbol{\lambda}} \odot
\mathbf{h}_{t-1}^{(c)} + \Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t, \\
y_{t,c} &= \mathbf{C}_t^\top \mathbf{h}_t^{(c)} + D_c\, x_{t,c}.
\end{aligned}
$$
:eqlabel:`eq_selective_ssm`

![选择性状态空间模型的一步。从 $H$ 个通道的输入 $\mathbf{x}_t$ 出发，三个投影算出步长 $\boldsymbol{\Delta}_t$（每个通道一个）、写入向量 $\mathbf{B}_t$ 和读向量 $\mathbf{C}_t$（长度都是 $N$）。$H \times N$ 状态矩阵的第 $c$ 行按 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ 衰减，并收到 $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$；输出 $y_{t,c}$ 用 $\mathbf{C}_t$ 去读这一行，再加上跳跃项 $D_c\, x_{t,c}$。](../img/mdl-modernrnn-selective-ssm.svg)
:label:`fig_selective_ssm`

:numref:`fig_selective_ssm` 标出这三个投影各自作用在哪里：$\boldsymbol{\Delta}_t$ 按行缩放状态，一行一个通道，而 $\mathbf{B}_t$ 和 $\mathbf{C}_t$ 沿列作用，并且为所有通道所共享。依照 :citet:`Gu.Dao.2023`，:eqref:`eq_selective_ssm` 保留精确的零阶保持衰减 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$，同时把零阶保持的输入权重 $(e^{\Delta\lambda} - 1)/\lambda$ 近似成一阶欧拉（Euler）权重 $\Delta_{t,c}$（二者在 $\Delta|\lambda| \ll 1$ 时是一致的，并且允许较大的步长 $\Delta_{t,c}$ 以超过 $1/|\lambda|$ 的权重来写入；见练习 :exref:`ex_mamba-approximate-write`）。:eqref:`eq_selective_ssm` 中各量的形状汇总如下：

| 量 | 形状 | 由什么算出 |
|---|---|---|
| 输入 $\mathbf{x}_t$ | $H$ | 该层在第 $t$ 步的输入 |
| 步长 $\boldsymbol{\Delta}_t$ | $H$，每个通道一个 | $\mathbf{x}_t$，经由秩为 $R$ 的分解 $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ |
| 写入向量与读向量 $\mathbf{B}_t$、$\mathbf{C}_t$ | 各为 $N$，全体通道共享 | $\mathbf{x}_t$，经由 $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ |
| 速率 $\boldsymbol{\lambda}$ | 每个通道 $N$ 个 | 学到的参数，初始化为 $-1, \ldots, -N$ |
| 状态 $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | 循环 :eqref:`eq_selective_ssm` |
| 输出 $\mathbf{y}_t$ | $H$ | 用 $\mathbf{C}_t$ 读出，再加上跳跃 $D_c x_{t,c}$ |

## Mamba 层（The Mamba Layer）

### 投影、卷积与门（Projections, Convolution, and Gate）

`Mamba` 块（block）:cite:`Gu.Dao.2023` 把选择性状态空间模型包在通道混合的投影、一个宽度为 4 的逐通道因果卷积（depthwise causal convolution），以及一个 SwiGLU 风格的乘性输出门里面（:numref:`fig_mamba_block`）：

1. 输入投影 $\mathbf{W}_\textrm{in}$ 把 $d$ 维输入展开成两条宽度 $H = 2d$ 的支路。
2. 第一条支路先经过宽度为 4 的逐通道因果卷积和 SiLU 激活（activation），再进入选择性状态空间模型——于是 $\boldsymbol{\Delta}_t$、$\mathbf{B}_t$、$\mathbf{C}_t$ 可以条件于一个 4 词元的局部窗口，而不是孤立的单个词元。
3. 状态空间模型的输出与第二条支路的 SiLU 逐元素（elementwise）相乘，再经由 $\mathbf{W}_\textrm{out}$ 投影回宽度 $d$。
4. 为了节省参数，$\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ 通过瓶颈（bottleneck）秩 $R = \lceil d / 16 \rceil$ 来分解。

![Mamba 层。输入被投影成两条宽度 $H = 2d$ 的支路；其中一条经过短的因果卷积、一次 SiLU，以及选择性状态空间模型，后者的步长、写入向量和读向量都由它自己的输入算出；另一条经过 SiLU，用来给这个结果做门控。最后一次投影回到宽度 $d$。](../img/mdl-modernrnn-mamba-block.svg)
:label:`fig_mamba_block`

### 用扫描来训练（Training with a Scan）

:eqref:`eq_selective_ssm` 在每一步的 $H \times N$ 状态上仍然是仿射循环（affine recurrence）$\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$，因此 `d2l.linear_scan` 可以并行求出全部 $T$ 个状态。可是把状态展开成每个词元 $H \times N$ 个数，会把激活内存乘上 $2N$：若朴素地穿过倍增扫描的 $\lceil \log_2 T \rceil$ 轮去求导，就要保留大约 $2\lceil \log_2 T \rceil$ 个形状为 $(B, T, H, N)$ 的张量（tensor）（在我们这个小型的复制模型里，每一层已经约 $2\textrm{ GB}$，到大语言模型的规模则是数百 GB）。

中间那些扫描轮次其实不必存下来。反向传播（backpropagation）得到的状态梯度 $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$ 满足一条逆时间的仿射循环：

$$\mathbf{g}_t = \frac{\partial \ell}{\partial \mathbf{h}_t}\Big|_\textrm{direct}
+ \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1},$$

参数梯度则是 $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ 与 $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$。因此反向传播不过是再调用一次 `linear_scan`，沿时间反向来跑，并且只需要前向的衰减 $\mathbf{a}$ 和状态 $\mathbf{h}$（两个张量，而不是约 20 个）。Mamba 的融合（fused）CUDA 计算核（kernel）还要再走一步：把 $\mathbf{h}$ 留在片上 SRAM 里，并在反向传播时重新计算它，正如 :numref:`sec_memory_precision` 所讨论的。下面实现带自定义反向传播的 `adjoint_scan`，并对照标准的自动微分（autograd）来核对。

```{.python .input #mamba-training-with-a-scan-1}
%%tab pytorch
class AdjointScan(torch.autograd.Function):  #@save
    """linear_scan whose backward pass is a second scan, run backward."""
    @staticmethod
    def forward(ctx, a, b):
        h = d2l.linear_scan(a, b)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        # g_t = grad_h_t + a_{t+1} g_{t+1}: a linear recurrence from the end
        a_next = torch.cat([a[:, 1:], torch.ones_like(a[:, :1])], 1)
        g = d2l.linear_scan(a_next.flip(1), grad_h.flip(1)).flip(1)
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        return g * h_prev, g

def adjoint_scan(a, b):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t, differentiated by a scan."""
    return AdjointScan.apply(a.expand_as(b), b)
```

```{.python .input #mamba-training-with-a-scan-1}
%%tab jax
@jax.custom_vjp  #@save
def _adjoint_scan(a, b):
    return d2l.linear_scan(a, b)

def _adjoint_scan_forward(a, b):  #@save
    """Forward pass: the states, and what the backward pass needs."""
    h = d2l.linear_scan(a, b)
    return h, (a, h)

def _adjoint_scan_backward(saved, grad_h):  #@save
    """Backward pass: gradients of a and b by a scan in reverse time."""
    a, h = saved
    # g_t = grad_h_t + a_{t+1} g_{t+1}: a linear recurrence from the end
    a_next = jnp.concatenate([a[:, 1:], jnp.ones_like(a[:, :1])], 1)
    g = d2l.linear_scan(a_next[:, ::-1], grad_h[:, ::-1])[:, ::-1]
    h_prev = jnp.concatenate([jnp.zeros_like(h[:, :1]), h[:, :-1]], 1)
    return g * h_prev, g

_adjoint_scan.defvjp(_adjoint_scan_forward, _adjoint_scan_backward)  #@save

def adjoint_scan(a, b):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t, differentiated by a scan."""
    return _adjoint_scan(jnp.broadcast_to(a, b.shape), b)
```

我们在长度 $T = 100$ 的随机序列上核对：对 `adjoint_scan` 求导，与穿过 `d2l.linear_scan` 的标准自动微分，在 float32 精度内是一致的：

```{.python .input #mamba-training-with-a-scan-2}
%%tab pytorch
a = torch.rand(2, 100, 8, requires_grad=True)
b = torch.randn(2, 100, 8, requires_grad=True)
w = torch.randn(2, 100, 8)  # A loss that weights every state
grads_scan = torch.autograd.grad((d2l.linear_scan(a, b) * w).sum(), (a, b))
grads_adjoint = torch.autograd.grad((adjoint_scan(a, b) * w).sum(), (a, b))
deviation = max(float((g1 - g2).abs().max())
                for g1, g2 in zip(grads_scan, grads_adjoint))
print(f'max deviation: {deviation:.1e}')
```

```{.python .input #mamba-training-with-a-scan-2}
%%tab jax
key_a, key_b, key_w = jax.random.split(d2l.get_key(), 3)
a = jax.random.uniform(key_a, (2, 100, 8))
b = jax.random.normal(key_b, (2, 100, 8))
w = jax.random.normal(key_w, (2, 100, 8))  # A loss that weights every state
grad = lambda scan: jax.grad(lambda a, b: (scan(a, b) * w).sum(), (0, 1))
deviation = max(float(jnp.abs(g1 - g2).max()) for g1, g2 in
                zip(grad(d2l.linear_scan)(a, b), grad(adjoint_scan)(a, b)))
print(f'max deviation: {deviation:.1e}')
```

这条自定义的逆时间扫描梯度与自动微分相符到 $\sim 10^{-6}$。

### 实现（Implementation）

`SelectiveSSM` 实现的是 :eqref:`eq_selective_ssm`。它把 `dt_bias` 初始化得使 $\textrm{softplus}(\textrm{dt\_bias})$ 在 $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$ 上按对数均匀（log-uniform）分布。传入 `selective=False`，就把 $\boldsymbol{\Delta}_t$、$\mathbf{B}_t$、$\mathbf{C}_t$ 换成每个通道学到的常数（仍是同一个 Mamba 块，只是里面放了一个线性时不变的对照）。

```{.python .input #mamba-the-layer-1}
%%tab pytorch
class SelectiveSSM(nn.Module):  #@save
    """A diagonal SSM with N states for each of num_channels channels. Its
    step sizes and write and read vectors depend on the input, or, with
    selective=False, are learned constants of each channel."""
    def __init__(self, num_channels, dt_rank, num_states=16, dt_min=1e-3,
                 dt_max=1e-1, selective=True):
        super().__init__()
        H, N, R = num_channels, num_states, dt_rank
        self.selective = selective
        self.log_neg_rate = nn.Parameter(  # Rates -1, ..., -N in every channel
            torch.log(torch.arange(1., N + 1)).repeat(H, 1))
        dt = dt_min * (dt_max / dt_min) ** torch.rand(H)
        dt_bias = dt + torch.log(-torch.expm1(-dt))  # softplus(dt_bias) = dt
        if selective:
            self.W_dt = nn.Sequential(  # Step size per channel, rank R
                nn.Linear(H, R, bias=False), nn.Linear(R, H))
            self.W_B = nn.Linear(H, N, bias=False)  # Write vector
            self.W_C = nn.Linear(H, N, bias=False)  # Read vector
            d2l.init_lecun(self)
            with torch.no_grad():  # Small up-projection, step sizes dt
                nn.init.uniform_(self.W_dt[1].weight, -R ** -0.5, R ** -0.5)
                self.W_dt[1].bias.copy_(dt_bias)
        else:  # Fixed dynamics: S4D with a learned write vector
            self.dt_bias = nn.Parameter(dt_bias)
            self.B = nn.Parameter(torch.ones(H, N))
            self.C = nn.Parameter(torch.randn(H, N) / math.sqrt(N))
        self.D = nn.Parameter(torch.ones(H))
```

```{.python .input #mamba-the-layer-1}
%%tab jax
class SelectiveSSM(nnx.Module):  #@save
    """A diagonal SSM with N states for each of num_channels channels. Its
    step sizes and write and read vectors depend on the input, or, with
    selective=False, are learned constants of each channel."""
    def __init__(self, num_channels, dt_rank, num_states=16, dt_min=1e-3,
                 dt_max=1e-1, selective=True, *, rngs):
        H, N, R = num_channels, num_states, dt_rank
        self.selective = selective
        self.log_neg_rate = nnx.Param(  # Rates -1, ..., -N in every channel
            jnp.tile(jnp.log(jnp.arange(1., N + 1)), (H, 1)))
        def dt_bias(key, shape, dtype=jnp.float32):  # softplus(bias) = dt
            dt = dt_min * (dt_max / dt_min) ** jax.random.uniform(key, shape)
            return (dt + jnp.log(-jnp.expm1(-dt))).astype(dtype)
        if selective:
            def small(key, shape, dtype=jnp.float32):  # U(-R^-1/2, R^-1/2)
                return jax.random.uniform(key, shape, dtype, -R ** -0.5,
                                          R ** -0.5)
            self.W_dt = nnx.Sequential(  # Step size per channel, rank R
                nnx.Linear(H, R, use_bias=False, rngs=rngs),
                nnx.Linear(R, H, kernel_init=small, bias_init=dt_bias,
                           rngs=rngs))
            self.W_B = nnx.Linear(H, N, use_bias=False, rngs=rngs)  # Write
            self.W_C = nnx.Linear(H, N, use_bias=False, rngs=rngs)  # Read
        else:  # Fixed dynamics: S4D with a learned write vector
            self.dt_bias = nnx.Param(dt_bias(rngs.params(), (H,)))
            self.B = nnx.Param(jnp.ones((H, N)))
            self.C = nnx.Param(rngs.params.normal((H, N)) / math.sqrt(N))
        self.D = nnx.Param(jnp.ones(H))
```

接下来加上 `log_coefficients`，用来计算每一步的对数衰减 $\Delta_{t,c}\boldsymbol{\lambda}$ 和写入 $\Delta_{t,c} u_{t,c}\mathbf{B}_t$，形状都是 `(batch_size, T, H, N)`；这一层的前向传播（forward pass）则运行 `adjoint_scan`，再把状态与 $\mathbf{C}_t$ 收缩到一起：

```{.python .input #mamba-the-layer-2}
%%tab pytorch
@d2l.add_to_class(SelectiveSSM)  #@save
def log_coefficients(self, U):
    """Log-decays and writes, each of shape (batch_size, T, H, N)."""
    if self.selective:  # Step sizes (batch_size, T, H), write vectors
        dt, B = F.softplus(self.W_dt(U)), self.W_B(U).unsqueeze(-2)
    else:  # One step size and one write vector per channel
        dt, B = F.softplus(self.dt_bias), self.B
    b = (dt * U).unsqueeze(-1) * B
    log_a = dt.unsqueeze(-1) * -torch.exp(self.log_neg_rate)
    return log_a.expand_as(b), b

@d2l.add_to_class(SelectiveSSM)  #@save
def forward(self, U):  # U: (batch_size, num_steps, num_channels)
    log_a, b = self.log_coefficients(U)
    H = adjoint_scan(torch.exp(log_a), b)  # States, (batch_size, T, H, N)
    C = self.W_C(U).unsqueeze(-2) if self.selective else self.C  # Read
    return torch.einsum('...n,...n->...', H, C) + self.D * U  # Sum over n
```

```{.python .input #mamba-the-layer-2}
%%tab jax
@d2l.add_to_class(SelectiveSSM)  #@save
def log_coefficients(self, U):
    """Log-decays and writes, each of shape (batch_size, T, H, N)."""
    if self.selective:  # Step sizes (batch_size, T, H), write vectors
        dt, B = jax.nn.softplus(self.W_dt(U)), self.W_B(U)[..., None, :]
    else:  # One step size and one write vector per channel
        dt, B = jax.nn.softplus(self.dt_bias[...]), self.B[...]
    b = (dt * U)[..., None] * B
    log_a = dt[..., None] * -jnp.exp(self.log_neg_rate[...])
    return jnp.broadcast_to(log_a, b.shape), b

@d2l.add_to_class(SelectiveSSM)  #@save
def __call__(self, U):  # U: (batch_size, num_steps, num_channels)
    log_a, b = self.log_coefficients(U)
    H = adjoint_scan(jnp.exp(log_a), b)  # States, (batch_size, T, H, N)
    C = self.W_C(U)[..., None, :] if self.selective else self.C[...]  # Read
    return jnp.einsum('...n,...n->...', H, C) + self.D[...] * U  # Sum over n
```

`Mamba` 模块按 :numref:`fig_mamba_block` 的双支路结构把 `SelectiveSSM` 包起来：经由 `W_in` 把宽度 $d$ 展开到 $2H = 4d$，在状态空间模型那条支路上做因果的逐通道 `conv` 和 SiLU，用 `silu(Z)` 做门控，再经由 `W_out` 投影回去：

```{.python .input #mamba-the-layer-3}
%%tab pytorch
class Mamba(nn.Module):  #@save
    """The Mamba layer: a gated selective SSM between two projections."""
    def __init__(self, num_hiddens, num_states=16, expand=2, conv_width=4,
                 **ssm_args):
        super().__init__()
        H = expand * num_hiddens
        self.W_in = nn.Linear(num_hiddens, 2 * H, bias=False)
        self.conv = nn.Conv1d(H, H, conv_width, groups=H,  # One per channel
                              padding=conv_width - 1)
        self.W_out = nn.Linear(H, num_hiddens, bias=False)
        d2l.init_lecun(self)  # The SSM, built next, has its own init
        self.ssm = SelectiveSSM(H, math.ceil(num_hiddens / 16), num_states,
                                **ssm_args)

    def ssm_input(self, X):
        """The input of the SSM and the gate branch."""
        U, Z = self.W_in(X).chunk(2, -1)
        U = self.conv(U.transpose(1, 2))[..., :X.shape[1]]  # Keep it causal
        return F.silu(U.transpose(1, 2)), Z

    def forward(self, X):  # X: (batch_size, num_steps, num_hiddens)
        U, Z = self.ssm_input(X)
        return self.W_out(self.ssm(U) * F.silu(Z))
```

```{.python .input #mamba-the-layer-3}
%%tab jax
class Mamba(nnx.Module):  #@save
    """The Mamba layer: a gated selective SSM between two projections."""
    def __init__(self, num_hiddens, num_states=16, expand=2, conv_width=4,
                 *, rngs, **ssm_args):
        H = expand * num_hiddens
        self.W_in = nnx.Linear(num_hiddens, 2 * H, use_bias=False, rngs=rngs)
        self.conv = nnx.Conv(H, H, (conv_width,), feature_group_count=H,
                             padding=((conv_width - 1, 0),),  # Causal
                             rngs=rngs)
        self.ssm = SelectiveSSM(H, math.ceil(num_hiddens / 16), num_states,
                                rngs=rngs, **ssm_args)
        self.W_out = nnx.Linear(H, num_hiddens, use_bias=False, rngs=rngs)

    def ssm_input(self, X):
        """The input of the SSM and the gate branch."""
        U, Z = jnp.split(self.W_in(X), 2, -1)
        return jax.nn.silu(self.conv(U)), Z

    def __call__(self, X):  # X: (batch_size, num_steps, num_hiddens)
        U, Z = self.ssm_input(X)
        return self.W_out(self.ssm(U) * jax.nn.silu(Z))
```

## 训练好的 Mamba 模型（Trained Mamba Models）

### 用 Mamba 做选择性复制（Selective Copying with Mamba）

现在训练 `Mamba`（每个通道 $N = 4$ 个状态），并把它的非选择性消融（ablation）`Mamba, not selective`（`selective=False`，投影、宽度为 4 的卷积和 SiLU 门都原样保留）一起放在选择性复制上：

```{.python .input #mamba-selective-copying-with-mamba}
%%tab pytorch
for name, selective in (('Mamba', True), ('Mamba, not selective', False)):
    # Compiled, since eagerly each round of the scan would be its own kernel
    models[name] = copy_runs(name, lambda: d2l.SeqLM(10, 48, [
        torch.compile(Mamba(48, num_states=4, selective=selective))
        for _ in range(2)]))
```

```{.python .input #mamba-selective-copying-with-mamba}
%%tab jax
for name, selective in (('Mamba', True), ('Mamba, not selective', False)):
    models[name] = copy_runs(name, lambda: d2l.SeqLM(10, 48, [
        Mamba(48, num_states=4, selective=selective, rngs=rngs)
        for _ in range(2)], rngs=rngs))
```

`Mamba` 几乎把每个符号都复制下来：准确率在 $95\%$ 或以上，通常接近 $100\%$，高于 minGRU。非选择性的对照掉了 30 个百分点以上，并且各次运行散得很开，这与 :citet:`Gu.Dao.2023` 所报告的消融相符。两个模型的投影、卷积和门都相同，因此差别只来自选择本身。练习 :exref:`ex_mamba-longer-sequences` 检验零样本（zero-shot）的长度外推（length extrapolation），一直到 $4{,}096$ 个填充。

### 对状态的贡献（Contributions to the State）

要看清 `Mamba` *怎样* 留住那四个带标记的符号、同时忽略填充，我们把第一个查询词元处的最终状态，分解成每个更早位置 $s \le T$ 的贡献。在展开后的循环 $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$ 里，位置 $s$ 那一项衰减之后的欧几里得范数（Euclidean norm）$\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$，度量的就是位置 $s$ 的写入有多少还留在第 $T$ 步的状态里。

```{.python .input #mamba-where-the-state-comes-from-1}
%%tab pytorch
def state_contributions(log_a, b):
    """Size of each position's term in the final state of h = a h + b."""
    cum = log_a.cumsum(1)
    terms = torch.exp(cum[:, -1:] - cum) * b  # Decayed to the last step
    return torch.linalg.vector_norm(terms.flatten(2), dim=-1)  # (batch, T)
```

```{.python .input #mamba-where-the-state-comes-from-1}
%%tab jax
def state_contributions(log_a, b):
    """Size of each position's term in the final state of h = a h + b."""
    cum = log_a.cumsum(1)
    terms = jnp.exp(cum[:, -1:] - cum) * b  # Decayed to the last step
    return jnp.linalg.norm(terms.reshape(*terms.shape[:2], -1), axis=-1)
```

给 `d2l.S4D` 加上 `log_coefficients`，就把它每一步的对数衰减和写入，暴露成与 `SelectiveSSM` 相同的 `(batch_size, T, d, N)` 格式：

```{.python .input #mamba-contributions-to-the-state-1}
%%tab pytorch
@d2l.add_to_class(d2l.S4D)
def log_coefficients(self, X):
    """Log-decays and writes of the recurrence, each (batch_size, T, d, N)."""
    rate = -torch.exp(self.log_neg_rate)
    log_a = torch.exp(self.log_dt) * rate  # log a_bar = dt * lambda
    b_bar = torch.expm1(log_a) / rate
    return log_a.expand(*X.shape, -1), b_bar * X.unsqueeze(-1)
```

```{.python .input #mamba-contributions-to-the-state-1}
%%tab jax
@d2l.add_to_class(d2l.S4D)
def log_coefficients(self, X):
    """Log-decays and writes of the recurrence, each (batch_size, T, d, N)."""
    rate = -jnp.exp(self.log_neg_rate[...])
    log_a = jnp.exp(self.log_dt[...]) * rate  # log a_bar = dt * lambda
    b_bar = jnp.expm1(log_a) / rate
    return (jnp.broadcast_to(log_a, (*X.shape, log_a.shape[-1])),
            b_bar * X[..., None])
```

两层之中该看哪一层？训练并没有告诉模型该在哪里做选择，所以两层我们都探。`layer_contributions` 先跑给定层下面的那些块，再在一条截到第一个查询词元为止的测试序列 `X`（`X[:, :-3]`）上取出该层的对数衰减和写入，然后计算 `state_contributions`。我们把它用到 `S4D` 的两层，以及两次都训练好了的 `Mamba` 运行的两层：

```{.python .input #mamba-contributions-to-the-state-2}
%%tab pytorch
def layer_contributions(model, X, layer):
    """Contributions to the state of a layer at the last step of X."""
    H = model.embedding(X)
    for i in range(layer):  # The blocks below it, as in the forward pass
        H = H + model.mixers[i](model.norms[i](H))
        H = H + model.mlps[i](H)
    mixer, X = model.mixers[layer], model.norms[layer](H)
    if isinstance(mixer, d2l.S4D):
        return state_contributions(*mixer.log_coefficients(X))
    U, _ = mixer.ssm_input(X)  # Mamba: what its selective SSM reads
    return state_contributions(*mixer.ssm.log_coefficients(U))

X, _ = copy_batch(1, device=d2l.try_gpu())
X = X[:, :-3]  # Up to the first query token
probed = {'S4D': models['S4D'][0], 'Mamba, run 1': models['Mamba'][0],
          'Mamba, run 2': models['Mamba'][1]}  # Both trained Mamba runs
with torch.inference_mode():  # Both layers of each model
    contributions = {(name, layer): layer_contributions(model, X, layer)[0]
                     for name, model in probed.items() for layer in (0, 1)}
```

```{.python .input #mamba-contributions-to-the-state-2}
%%tab jax
def layer_contributions(model, X, layer):
    """Contributions to the state of a layer at the last step of X."""
    H = model.embedding(X)
    for i in range(layer):  # The blocks below it, as in the forward pass
        H = H + model.mixers[i](model.norms[i](H))
        H = H + model.mlps[i](H)
    mixer, X = model.mixers[layer], model.norms[layer](H)
    if isinstance(mixer, d2l.S4D):
        return state_contributions(*mixer.log_coefficients(X))
    U, _ = mixer.ssm_input(X)  # Mamba: what its selective SSM reads
    return state_contributions(*mixer.ssm.log_coefficients(U))

X, _ = copy_batch(d2l.get_key(), 1)
X = X[:, :-3]  # Up to the first query token
probed = {'S4D': models['S4D'][0], 'Mamba, run 1': models['Mamba'][0],
          'Mamba, run 2': models['Mamba'][1]}  # Both trained Mamba runs
contributions = {(name, layer): layer_contributions(model, X, layer)[0]
                 for name, model in probed.items() for layer in (0, 1)}
```

宽度为 4 的因果卷积会把每个带标记的符号铺开到最多连续 4 个位置上，因此 `symbol_windows` 收集从每个符号起、长度为 4 的窗口（不超过整条序列的 $1.6\%$）。对每一层，我们打印最终状态里起源于这些窗口的份额。然后对每个模型，画出份额较大的那一层上全部 $1{,}025$ 个位置的贡献：

```{.python .input #mamba-where-the-state-comes-from-2}
%%tab pytorch
def symbol_windows(X, width=4):
    """Positions of each symbol and the width - 1 after it, without repeats."""
    starts = (X[0] > 1).nonzero().flatten()  # The four symbols
    offsets = torch.arange(width, device=X.device)
    windows = (starts[:, None] + offsets).flatten()
    windows = windows.unique()  # Windows of nearby symbols may overlap
    return windows[windows < X.shape[1]]  # A window may reach past the end

windows = symbol_windows(X)
print(f'symbol windows: {len(windows) / X.shape[1]:.1%} of the positions')
share = {key: float(c[windows].sum() / c.sum())
         for key, c in contributions.items()}
print('share of the state from them  layer 1  layer 2')
for name in probed:
    print(f'{name:28s}  {share[name, 0]:7.2f}  {share[name, 1]:7.2f}')
best = {name: max((0, 1), key=lambda layer: share[name, layer])
        for name in probed}  # The layer that selects more
curves = {f'{name}, layer {layer + 1}': contributions[name, layer]
          for name, layer in best.items()}
d2l.plot(torch.arange(X.shape[1]), [(c / c.max()).cpu() for c in
                                    curves.values()],
         'position', 'contribution to the state',
         legend=list(curves), yscale='log', figsize=(6, 3),
         legend_loc='outside')  # The curves fill the axes
```

```{.python .input #mamba-where-the-state-comes-from-2}
%%tab jax
def symbol_windows(X, width=4):
    """Positions of each symbol and the width - 1 after it, without repeats."""
    starts = jnp.nonzero(X[0] > 1)[0]  # The four symbols
    windows = (starts[:, None] + jnp.arange(width)).flatten()
    windows = jnp.unique(windows)  # Windows of nearby symbols may overlap
    return windows[windows < X.shape[1]]  # A window may reach past the end

windows = symbol_windows(X)
print(f'symbol windows: {len(windows) / X.shape[1]:.1%} of the positions')
share = {key: float(c[windows].sum() / c.sum())
         for key, c in contributions.items()}
print('share of the state from them  layer 1  layer 2')
for name in probed:
    print(f'{name:28s}  {share[name, 0]:7.2f}  {share[name, 1]:7.2f}')
best = {name: max((0, 1), key=lambda layer: share[name, layer])
        for name in probed}  # The layer that selects more
curves = {f'{name}, layer {layer + 1}': contributions[name, layer]
          for name, layer in best.items()}
d2l.plot(jnp.arange(X.shape[1]), [c / c.max() for c in curves.values()],
         'position', 'contribution to the state',
         legend=list(curves), yscale='log', figsize=(6, 3),
         legend_loc='outside')  # The curves fill the axes
```

这个份额取决于符号碰巧落在这一条序列的什么地方。一个局部的度量是*尖峰比*（spike ratio）：某个符号的 4 步窗口之内的最大贡献，除以紧挨在它前面的那个填充词元的贡献。我们在 64 条新测试序列的符号上取它的中位数，并且两层都算：

```{.python .input #mamba-contributions-to-the-state-3}
%%tab pytorch
X_test = copy_batch(64, device=X.device)[0][:, :-3]  # 64 new sequences
rows, starts = (X_test[:, 1:] > 1).nonzero(as_tuple=True)  # The symbols,
starts = starts + 1                                       # not at position 0
window = (starts[:, None] + torch.arange(4, device=X.device)).clamp(
    max=X_test.shape[1] - 1)  # A window may reach past the end
def spike_ratio(c):  # Median over the symbols
    return float((c[rows[:, None], window].amax(1) / c[rows, starts - 1])
                 .median())

print(f'spike ratio, median over {len(rows)} symbols   layer 1   layer 2')
with torch.inference_mode():
    for name, model in probed.items():
        spikes = [spike_ratio(layer_contributions(model, X_test, layer))
                  for layer in (0, 1)]
        print(f'{name:36s} {spikes[0]:9,.1f} {spikes[1]:9,.1f}')
```

```{.python .input #mamba-contributions-to-the-state-3}
%%tab jax
X_test = copy_batch(d2l.get_key(), 64)[0][:, :-3]  # 64 new sequences
rows, starts = jnp.nonzero(X_test[:, 1:] > 1)  # The symbols,
starts = starts + 1                            # not at position 0
window = jnp.minimum(starts[:, None] + jnp.arange(4),
                     X_test.shape[1] - 1)  # A window may reach past the end
def spike_ratio(c):  # Median over the symbols
    return float(jnp.median(c[rows[:, None], window].max(1)
                            / c[rows, starts - 1]))

print(f'spike ratio, median over {len(rows)} symbols   layer 1   layer 2')
for name, model in probed.items():
    spikes = [spike_ratio(layer_contributions(model, X_test, layer))
              for layer in (0, 1)]
    print(f'{name:36s} {spikes[0]:9,.1f} {spikes[1]:9,.1f}')
```

`S4D` 的剖面跟着新近程度（recency）走：它平滑地朝序列末尾升高，而符号窗口只供应状态的百分之几，并不比它们所占的位置比例高出多少。一个符号确实会从它前面的填充里凸出来，至多几十倍，因为一个固定的滤波器对某个词元的响应可以强于对另一个词元。它无法把那个词元保持得更久。在 `Mamba` 里，做选择的那一层把符号抬到相邻填充之上，倍数从几百直到几万，而这四个窗口供应了它状态的很大一部分，常常是大部分。训练并不事先决定承担这件事的是哪一层。有的运行里两层都在选择；有的运行里只有一层在选择，而且是哪一层并不固定，另一层的尖峰比就并不比 `S4D` 更大。正因为如此，表里把两层都列了出来，图上画的则是选择性更强的那一层。

一层是怎样造出这样的尖峰的？自然会猜：它在每个符号上走一大步，于是写入这个符号，并把此前的填充冲掉（flush）。训练好的模型的步长说明并不是这样。在 $H = 96$ 个通道上平均下来，符号上的那一步通常并不比填充上的步更大。选择是极少数通道在做的事：每个符号由其中的两个或三个通道来携带。在填充上，这些通道所取的步长 $\Delta_{t,c}$ 大约是 $10^{-5}$，于是它们既不衰减也不写入，状态被冻住。在符号上，同样这些通道的步长大约在 $0.1$ 到 $1.5$ 之间；由于写入 $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ 与步长成正比，符号以满强度进入状态。这样的一步也会衰减该通道此前持有的内容，但只衰减一个很小的因子，而抹掉前面的填充对这根尖峰帮助不大。这里的选择，是向少数被冻住的通道做一次强写入，而不是把状态冲掉。

### 语言建模（Language Modeling）
:label:`subsec_mamba-lm`

最后，我们在字节级的 WikiText-103 基准上比较 `Mamba`、minGRU 和 `attention`（`d2l.SeqLM`，宽度 $d = 256$ 的 4 个块，128 字节的窗口，1,000 步）。先载入 128 字节的 `WikiText103` 数据流：

```{.python .input #mamba-language-modeling-4}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

接下来定义 `text_model(mixer, d)`，并配好四个实验对照臂（arm），其中包含参数量与之匹配的 `minGRU, d=309`（$3.99\textrm{M}$ 个参数），用来对齐 `Mamba` 在通道展开之后的参数量：

```{.python .input #mamba-language-modeling-3}
%%tab pytorch
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return d2l.SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

mamba = lambda d: torch.compile(Mamba(d))  # Compiled, as in the copying
min_gru = lambda d: d2l.MinGRU(d, d)
attention = lambda d: d2l.AttentionMixer(d, num_heads=8)
arms = {'Mamba': (mamba, 256), 'minGRU': (min_gru, 256),
        'attention': (attention, 256),
        'minGRU, d=309': (min_gru, 309)}  # As many parameters as Mamba
```

```{.python .input #mamba-language-modeling-3}
%%tab jax
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.SeqLM(256, d, [mixer(d, rngs) for _ in range(4)], rngs=rngs)

mamba = lambda d, rngs: Mamba(d, rngs=rngs)
min_gru = lambda d, rngs: d2l.MinGRU(d, d, rngs=rngs)
attention = lambda d, rngs: d2l.AttentionMixer(d, num_heads=8, rngs=rngs)
arms = {'Mamba': (mamba, 256), 'minGRU': (min_gru, 256),
        'attention': (attention, 256),
        'minGRU, d=309': (min_gru, 309)}  # As many parameters as Mamba
```

调用 `d2l.text_table`，把每种架构的两个随机种子各训练 $1{,}000$ 步，按窗口中的位置分段列出验证损失（validation loss），并给出每步的延迟（latency）：

```{.python .input #mamba-language-modeling-2}
%%tab pytorch, jax
trained = d2l.text_table(text_model, arms, data)
```

`Mamba` 达到 $1.30$ 每字节奈特（nat）——与 :numref:`subsec_deep-rnn` 里完整的长短期记忆（long short-term memory, LSTM）和门控循环单元（gated recurrent unit, GRU）相当，同时是用并行扫描训练的；它比等宽的 minGRU 好 $0.05$ 每字节奈特，比参数量匹配的 `minGRU, d=309` 好 $0.03$ 每字节奈特。因为 `Mamba` 对每个词元扫描的状态有 $H \times N = 512 \times 16 = 8{,}192$ 个数（是 minGRU 那 256 个数的 $32\times$），它未融合的训练步要比 minGRU 长 $2\times$ 到 $4\times$；不过到了推理（inference）时，这份 $32d$ 个数的状态（再加上宽度为 4 的卷积缓冲区（buffer）的 $6d$ 个数）只相当于多头注意力（multi-head attention）19 个词元的键值缓存（key–value cache, KV cache）。再进一步，把 Mamba 的 $H \times N$ 状态看成一份外积（outer product）矩阵记忆 $\mathbf{S}_t$，由 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ 来更新、由 $\mathbf{C}_t$ 来查询，就直接通向 :numref:`sec_matrix-state` 里的矩阵状态循环，以及用分块（chunk）矩阵乘法来做的训练。

## 小结

时不变的状态空间模型纯粹按滞后给过去的输入加权，因此在选择性复制这类要按内容来挑选的任务上会失败。选择性状态空间模型从每个输入词元算出逐通道的步长 $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$，以及共享的写入向量和读向量 $\mathbf{B}_t, \mathbf{C}_t$。单个状态（$N = 1$）时，$e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ 恢复出 minGRU 的更新门（update gate）；当有 $N$ 个状态、速率初始化为 $-1, \ldots, -N$、再配上对数均匀的 $\Delta$ 偏置时，`Mamba` 就把按内容的选择和多时间尺度的记忆结合到了一起。用一次逆时间的扫描（`adjoint_scan`）来给并行扫描求导，就不必保存那 $O(\log_2 T)$ 个中间的倍增轮次。在选择性复制上，`Mamba` 达到 $95\%$ 或更高的准确率（把选择性关掉就掉 30 点以上），靠的是少数通道：它们在填充上保持冻结，并用一个大步长写入每一个符号；在字节级 WikiText-103 上，它与完整的 LSTM 和 GRU 相当，并比参数量匹配的 `MinGRU` 好 $0.03$ 每字节奈特。

## 练习

1. **近似的写入。** Mamba 保留零阶保持的衰减 $e^{\Delta\lambda}$，
   但写入所用的权重是 $\Delta$，而不是
   $(e^{\Delta\lambda} - 1)/\lambda$。
   :exlabel:`ex_mamba-approximate-write`
    1. 对 $\lambda = -1$，求使这两个权重相差不到 10% 的最大 $\Delta$。
    1. 考虑一个状态，$\lambda = -1$，写入向量为 1，并用精确的权重。
       证明从零起步的状态始终落在由零和它见过的那些输入所张成的区间之内。
       找一条取值在 $[-1, 1]$ 里的输入序列，使得用权重 $\Delta$ 的那个状态离开这个区间。
       是什么把训练好的 Mamba 模型的取值维持在范围之内？

1. **扫描所占的内存。** 对一个有 $H$ 个通道、$N$ 个状态的 Mamba 层，
   小批量（minibatch）含 $B$ 条长度为 $T$ 的序列，数都是 32 位的。
   数一数反向传播为这次扫描所存储的字节：（a）穿过倍增扫描的每一轮，
   （b）用伴随扫描，（c）用一个只存下该层输入、再把状态重算出来的计算核。
   对 $H = 4096$、$N = 16$、$B = 8$ 和 $T =
   8192$ 把三种都算出来，并与一块 GPU 的内存相比较。

1. [code] **更长的序列。** 把查询之前有
   1,024 个位置时训练好的那个 Mamba 模型，放到查询之前有 2,048 和 4,096
   个位置（`num_fillers`）的序列上去评估，不要重新训练。
   :exlabel:`ex_mamba-longer-sequences`
    1. 它还复制那些符号吗？与 minGRU 比较。
    1. 对选择性更强的那一层的每个通道，计算它最慢的状态在
       1,000 个填充词元上的衰减。有多少个通道能把一个符号带过
       4,096 个填充？

1. [code] **哪一部分必须是选择性的？** ●
    1. 在本节的两个 Mamba 模型之间，还夹着另外两个：
       步长依赖于输入，而写入向量和读向量
       $\mathbf{B}$ 与 $\mathbf{C}$ 固定；以及步长固定，而
       $\mathbf{B}_t$ 和 $\mathbf{C}_t$ 依赖于输入。两个都训练，
       各训练两遍。它们之中谁解得了这个任务？把结果与上面测得的
       尖峰比联系起来。
    1. 在训练好的 Mamba 模型里，把两层在从每个符号开始的那四个位置
       （也就是上面量过的窗口）上的步长，换成这些步长在填充位置上的中位数，
       使得没有任何一层还能用大步长去写入符号。准确率掉多少？
       再把其余所有位置上的步长换成它们在这些窗口上的中位数，
       使得没有任何一层还能跳过填充。然后一次只干预一层。
       结果与上面测得的份额一致吗？

1. [code] **生成（generation）。** 给 `SelectiveSSM` 和
   `Mamba` 各加一个方法 `step`：给定状态空间模型的状态，以及卷积的
   最近三个输入，它处理一个词元，并返回输出和新的状态。检查逐步走过
   一条序列，能够复现前向传播的输出。这一层从一个词元带到下一个词元，
   要携带多少个数？

1. [code] **很短的初始记忆。** minGRU 学会了复制，尽管它的门从大约
   一步的记忆起步。请检验这样一种解释：是最靠近查询的那些符号在教这些门。
   :exlabel:`ex_mamba-short-memories`
    1. 记录 minGRU 在填充词元上、训练之前和之后的门；对训练好的模型，
       再按符号与其查询之间的距离排序，分别报告每个查询上的准确率。
       它把哪些符号复制得最好？
    1. 用介于 0.5 和 1 之间的初始步长来训练 Mamba 模型
       （`dt_min=0.5, dt_max=1.0`），使得每个状态起步时的记忆至多两步。
       它在给定的训练预算之内学会复制这些符号了吗？如果学会了，
       画出第一层在填充词元上、训练之前和之后的步长。
    1. 两处都再做一遍：把查询之前的位置改成 4,096 个（这时靠近查询的符号更稀少），
       并把 minGRU 按 :numref:`sec_ssm` 的长程回忆实验那样来初始化。

[讨论](https://d2l.discourse.group/t/36782)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.5]{.kicker}

选择性状态空间模型（Mamba）（Selective State Space Models (Mamba)）<br>**选择性复制 · 依赖于输入的步长 · softplus 与 sigmoid 的对偶 · 逆扫描的伴随向量雅可比积 · 状态贡献**
:::
:::

::: {.slide title="为什么时不变的状态空间模型做不到按内容来选择（Why Time-Invariant SSMs Fail at Content Selection）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定滞后核的毛病：** 在 §{sec_ssm} 里，`S4D` 用固定的卷积系数 $K_k$ 给任何 $k$ 步之前的词元加权，不论那个词元是一个关键实体，还是没有信息的填充。
- **自然语言是按内容来选择的：** 读者必须把显著的名词用力写入记忆，让它们穿过长度可变的从句，同时忽略夹在中间的填充词元。
- **为什么任何线性时不变的卷积都解不了选择性复制：** 目标符号出现在随序列而变的随机位置上时，没有哪一个固定的滞后权重 $K_k$ 能跟这些目标对齐。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-selective-copy.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="把 minGRU 的选择性与 S4D 的多时间尺度合在一起（Combining minGRU Selectivity with S4D Multi-Timescales）"}
[两种范式合二为一]{.kicker}

::: {.cols .vc}
::: {.col}
- **`MinGRU`（§{sec_linear-recurrence}）有的是：** 依赖于输入的门 $\mathbf{z}_t(\mathbf{x}_t)$，但每个通道只有 $N = 1$ 个标量，并且从 $\tau_{1/2} = 1$ 起步。
- **`S4D`（§{sec_ssm}）有的是：** 每个通道 $N = 16$ 个衰减率 $-1, \ldots, -16$，通道步长按对数均匀抽取（各通道半衰期从 $0.4$ 到 $693$），但线性时不变的步长 $\Delta_c$ 是固定的。
- **`Mamba`（§{sec_mamba}）合在一起的是：** 在一份 $H \times N$ 的多时间尺度状态上，随词元而变的 $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$，用并行扫描加上伴随扫描来训练。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-mamba-unification
:::
:::
:::

::: {.slide title="选择性复制基准：符号的滞后是随机的（The Selective Copying Benchmark: Random Symbol Lags）"}
[合成的压力测试]{.kicker}

`copy_batch` 在 $1{,}028$ 个词元的视界上检验基于内容的选择：

- **序列怎么排：** $1{,}024$ 个填充词元（`0`），其中 $4$ 个带标记的符号（从词元 `2..9` 均匀抽取）散落在**随机位置**上，随后在第 $1{,}025$ 步到第 $1{,}028$ 步是 $4$ 个查询词元（`1`）。
- **要预测的是：** 在第 $j$ 个查询词元上，按顺序输出第 $j$ 个带标记的符号（随机水平的准确率 $= 1/8 = 0.125$）。

@!mamba-selective-copying-1
:::

::: {.slide title="基线测试：时不变的 S4D 对选择性的 minGRU（Baseline Test: Time-Invariant S4D vs. Selective minGRU）"}
[基线结果]{.kicker}

把一个 2 块的 `SeqLM`（$d = 48$）用 Adam 训练 $1{,}500$ 步（$\text{lr} = 3 \times 10^{-3}$，批量大小 $64$，各跑两次）：

@!mamba-selective-copying-3

- **`S4D` 停在随机水平附近（$\le 0.20$）：** 固定的滞后权重跟踪不了那些位置在序列之间随机挪动的符号。
- **为什么 minGRU 能成功（约 $0.75$–$0.95$），尽管初始的门只有 1 步：** 与固定的 $1{,}000$ 步延迟回忆（§{sec_ssm}）不同，随机放置偶尔会把带标记的符号放在查询前面只有几步的地方——这就提供了短程的梯度，逐步教会这些门在填充词元 `0` 上保持关闭。
:::

::: {.slide title="精确的对偶：softplus 步长就是 sigmoid 门（Exact Duality: Softplus Step Sizes Are Sigmoid Gates）"}
[定理 1（Gu 与 Dao，2023）]{.kicker}

::: {.cols .vc}
::: {.col}
$$e^{-\Delta_t} = e^{-\log(1 + e^{s_t})} = \frac{1}{1 + e^{s_t}} = \sigma(-s_t) = z_t$$

- **精确的一维等价（$N = 1$，$\lambda = -1$）：** 用步长 $\Delta_t = \textrm{softplus}(s_t)$ 去离散化 $h'(t) = -h(t) + x(t)$，得到 $h_t = z_t h_{t-1} + (1 - z_t)x_t$（`MinGRU`）。
- **时钟的调制：** 填充词元（$s_t = -4.6 \implies \Delta_t \approx 0.01$，$z_t \approx 0.99$）把状态冻住；带标记的符号（$s_t = +2.0 \implies \Delta_t \approx 2.13$，$z_t \approx 0.12$）把它覆写掉。
:::

::: {.col .fig}
@fig:ch12-mrnn-softplus-sigmoid-duality
:::
:::
:::

::: {.slide title="选择性状态空间模型的动力学：逐词元的 Δt、Bt 与 Ct（Selective SSM Dynamics: Per-Token Δt, Bt, and Ct）"}
[选择性状态空间模型的方程]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t, \quad y_{t,c} = \mathbf{C}_t^\top \mathbf{h}_t^{(c)} + D_c\, x_{t,c}$$

- **依赖于输入的投影：** 从 $\mathbf{x}_t \in \mathbb{R}^H$ 算出秩为 $R$ 的步长 $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$，以及共享的 $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$。
- **欧拉写入因子：** 保留精确的零阶保持衰减 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$，写入则用一阶的 $\Delta_{t,c} x_{t,c}\mathbf{B}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-selective-ssm-dataflow
:::
:::
:::

::: {.slide title="张量形状与低秩的步长投影（Tensor Shapes and Low-Rank Step-Size Projection）"}
[参数化的细节]{.kicker}

`SelectiveSSM` 里的每一个张量，在展开后的 $H = 2d$ 个通道和 $N$ 个状态维上，都有清楚的结构角色：

| 量 | 形状 | 怎样参数化 / 怎样算出 |
| :--- | :---: | :--- |
| **通道输入** $\mathbf{x}_t$ | $(H,)$ | 展开后的支路经过宽度为 4 的因果卷积再加 SiLU |
| **步长** $\boldsymbol{\Delta}_t$ | $(H,)$ | $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$，其中 $\mathbf{W}_\Delta$ 是秩为 $R$ 的瓶颈 $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$，$R = \lceil d/16 \rceil$ |
| **初始偏置** $\mathbf{b}_\Delta$ | $(H,)$ | 选得使 $\textrm{softplus}(\mathbf{b}_\Delta)$ 在 $[0.001, 0.1]$ 上对数均匀（`dt + log(-expm1(-dt))`） |
| **写入与读出** $\mathbf{B}_t, \mathbf{C}_t$ | 各为 $(N,)$ | 线性投影 $\mathbf{W}_B \mathbf{x}_t$ 与 $\mathbf{W}_C \mathbf{x}_t$，在全部 $H$ 个通道之间共享 |
| **衰减率** $\boldsymbol{\lambda}$ | $(H, N)$ | $-\exp(\text{log\_neg\_rate})$，每个通道都初始化为 $-1, -2, \ldots, -N$ |
| **循环状态** $\mathbf{h}_t$ | $(H, N)$ | 按逐元素衰减 $e^{\Delta_{t,c}\lambda_{c,n}}$ 更新，写入则是秩 1 的外积 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ |
:::

::: {.slide title="完整 Mamba 块的解剖（Anatomy of the Full Mamba Block）"}
[块的架构]{.kicker}

::: {.cols .vc}
::: {.col}
1. **输入展开（$\mathbf{W}_\textrm{in}$）：** 把宽度 $d$ 投影成两条支路 $(\mathbf{U}, \mathbf{Z})$，每条的展开宽度都是 $H = 2d$。
2. **短的因果卷积：** 宽度为 $4$ 的逐通道因果 `Conv1d`，后面接 $\textrm{SiLU}$，在算出 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ 之前把连续的 $4$ 个词元混在一起，使选择能够看到局部的上下文。
3. **选择性状态空间模型与 SwiGLU 风格的门：** 计算 $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$，再经由 $\mathbf{W}_\textrm{out}$ 投影回宽度 $d$。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-mamba-block.svg){.nostretch width=76%}
:::
:::
:::

::: {.slide title="陷阱：四维扫描里激活内存的爆炸（Pitfall: Activation Memory Explosion in 4D Scans）"}
[系统上的瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有 FFT 这条捷径：** 随时间变化的 $\boldsymbol{\Delta}_t$ 破坏了线性时不变的卷积，因此必须在 $(B, T, H, N)$ 上做一次四维的并行扫描。
- **状态扩大到 $32\times$（$H = 2d$，$N = 16$）：** 朴素的自动微分要存大约 20 个中间的倍增轮张量——小实验里每层约 $2\text{ GB}$，到大语言模型的规模则每层约 $190\text{ GB}$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-4d-scan-memory
:::
:::
:::

::: {.slide title="伴随扫描：用一次反向扫描来求导（The Adjoint Scan: Differentiating via a Reverse Scan）"}
[省内存的反向传播]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{g}_t = \frac{\partial \ell}{\partial \mathbf{h}_t}\Big|_\textrm{direct} + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}, \quad \frac{\partial \ell}{\partial \mathbf{b}_t} = \mathbf{g}_t, \quad \frac{\partial \ell}{\partial \mathbf{a}_t} = \mathbf{g}_t \odot \mathbf{h}_{t-1}$$

- **逆时间的线性循环：** 用对 `linear_scan` 的一次反向调用来求出 $\mathbf{g}_{T:1}$。
- **内存降为约 $1/10$（`adjoint_scan`）：** 只保存 $2$ 个张量 $(\mathbf{a}, \mathbf{h})$，而不是大约 $20$ 轮中间结果。
:::

::: {.col .fig}
@fig:ch12-mrnn-adjoint-reverse-scan
:::
:::
:::

::: {.slide title="用自动微分来核对自定义的向量雅可比积伴随扫描（Verifying Custom VJP Adjoint Scan Against Autograd）"}
[梯度核对]{.kicker}

在一个 $T = 100$ 的批量上，把 `adjoint_scan` 给出的梯度 $\partial \ell / \partial \mathbf{a}$ 和 $\partial \ell / \partial \mathbf{b}$，与穿过 `linear_scan` 的标准自动微分相比较：

@!mamba-training-with-a-scan-2

::: {.d2l-note}
逆时间的伴随扫描给出的梯度与自动微分相同，精度到 `float32`（$\sim 10^{-6}$），而激活内存只占一个零头。
:::
:::

::: {.slide title="选择性复制：Mamba 与非选择性消融（Selective Copying: Mamba vs. Non-Selective Ablation）"}
[有对照的消融]{.kicker}

我们训练 2 块的 `Mamba`（$N = 4$），并与 `Mamba, not selective` 对照（`selective=False`：输入、输出投影，宽度为 4 的因果卷积，以及 SiLU 输出门都保持原样，但把 $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ 固定成每个通道学到的常数）：

@!mamba-selective-copying-with-mamba

::: {.d2l-note .rule}
**起决定作用的机制是选择性：** `Mamba` 达到 **$0.95$ 或更高的准确率**，通常接近 $1.00$；而在同一个块里把 $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ 冻住，准确率会掉 **超过 30 个百分点**（各个随机种子之间散得很开）。
:::
:::

::: {.slide title="按词元位置分解最终状态（Decomposing the Final State by Token Position）"}
[机制可解释性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_T = \sum_{s=1}^{T} \exp\!\Big(\sum_{r=s+1}^{T} \log \mathbf{a}_r\Big) \odot \mathbf{b}_s$$

- **每个位置存活下来的范数：** `state_contributions` 度量的是位置 $s$ 的写入在衰减之后、留在 $\mathbf{h}_T$ 里的欧几里得范数。
- **宽度为 4 的卷积窗口：** 每个带标记的符号铺在 $\{s, \ldots, s+3\}$ 上（不超过 $1{,}025$ 个词元的 $1.6\%$）。
:::

::: {.col .fig}
@fig:ch12-mrnn-state-contribution-formula
:::
:::
:::

::: {.slide title="Mamba 在带标记的符号上形成尖峰，S4D 则跟着新近程度走（Mamba Spikes at Marked Symbols; S4D Tracks Recency）"}
[状态贡献的剖面]{.kicker}

最终状态里起源于符号窗口的那一份（这些窗口只占位置的 $1.6\%$），按层给出；以及每个模型里选择性更强的那一层上，全部 $1{,}025$ 个位置的贡献：

@!mamba-where-the-state-comes-from-2
:::

::: {.slide title="把选择定量：符号相对填充的尖峰比（Quantifying Selection: The Symbol-to-Filler Spike Ratio）"}
[少数通道上的大步]{.kicker}

**尖峰比**是一个符号的 4 个词元窗口之内的峰值贡献，除以紧挨其前的那个填充词元的贡献。在 $64$ 条测试序列的符号上取中位数，两层都算：

@!mamba-contributions-to-the-state-3

- **数量级上的放大：** 在做选择的那一层里，`Mamba` 的符号高出相邻填充**几百倍到几万倍**。`S4D` 至多几十倍：固定的滤波器对一个词元的响应可以强于对另一个，却不能把它保持得更久。两层可能都在选择，也可能只有一层，而且是哪一层随运行而变。
- **做门控的是少数通道：** 每个符号由 **$H = 96$ 个通道中的两个或三个**来携带。在填充上它们取 $\Delta_{t,c} \approx 10^{-5}$，于是状态被冻住，几乎什么也不写；在符号上它们取 $\Delta_{t,c}$ 大约从 $0.1$ 到 $1.5$，从而**用力写入**（$\Delta_{t,c} x_{t,c}\mathbf{B}_t$）。这一步只把更早的状态衰减掉一个小因子：尖峰是向被冻住的通道做的一次强写入，而不是一次冲刷。
:::

::: {.slide title="字节级 WikiText-103 上的 Mamba，对照 minGRU 与注意力（Mamba on Byte-Level WikiText-103 vs. minGRU & Attention）"}
[语言建模基准]{.kicker}

在 128 字节的 WikiText-103 窗口上，比较 4 块的 `Mamba`、minGRU、因果的 `attention`（$d = 256$），以及参数量与之匹配的 `minGRU, d=309`（$3.99\text{M}$ 个参数）：

@!mamba-language-modeling-2

::: {.d2l-note}
`Mamba` 达到 **$1.30$ 每字节奈特**——与 §{sec_lstm} 里完整的顺序 LSTM 和 GRU 相当，同时用并行扫描来训练，并且比参数量匹配的 `minGRU, d=309` 好 **$0.03$ 每字节奈特**。
:::
:::

::: {.slide title="概念检查：softplus 门、状态大小与伴随（Concept Check: Softplus Gates, State Size, and Adjoint）"}
[检验理解]{.kicker}

把下面三个问题算出来：

1. 在单个状态的选择性状态空间模型里（$N = 1$，$\lambda = -1$），怎样的步长预激活 $s_t$ 能给出离散的保留因子 $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$（半衰期约 $693$ 步）？
2. 对模型宽度 $d = 256$ 的 `Mamba` 层（$H = 2d = 512$，$N = 16$，宽度为 4 的因果卷积），自回归生成时这一层每条序列要携带多少个数，这相当于注意力键值缓存（每个词元 $2d$ 个数）的多少个词元？
3. 为什么 `adjoint_scan` 能把扫描的激活内存从 $O(B T H N \log_2 T)$ 降到 $O(B T H N)$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由 $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$，需要 $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$（$\Delta_t \approx 0.001$）。
2. 状态空间模型的状态有 $H \times N = 512 \times 16 = 8{,}192 = 32d$ 个数（相当于键值缓存的 $16$ 个词元），再加上宽度 $H = 2d$ 的最近 $3$ 个卷积输入（$3 \times 2d = 6d$ 个数，或键值缓存的 $3$ 个词元）：**一共 $38d = 9{,}728$ 个数，在任何序列长度上都只相当于注意力键值缓存的 $19$ 个词元**。
3. 标准的自动微分会保存每一次倍增轮的输出（共 $\lceil \log_2 T \rceil$ 轮），而 `adjoint_scan` 只保存前向最终的状态 $\mathbf{h}$ 和衰减 $\mathbf{a}$，并用一次反向扫描来计算 $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$。
:::
:::

::: {.slide title="小结：选择性状态空间模型（Mamba）（Summary: Selective State Space Models (Mamba)）"}
[要点]{.kicker}

| 部件 / 模型 | 数学机制 | 关键能力与实验上的结果 |
| :--- | :--- | :--- |
| **softplus 与门的恒等式** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | 把连续的步长 $\Delta_t$ 和 `MinGRU` 的更新门 $z_t$ 接了起来 |
| **选择性状态空间模型（`Mamba`）** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | 随词元而变的 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$，加上多时间尺度的速率 $\lambda_n = -n$ |
| **伴随扫描的向量雅可比积** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | 用逆时间的扫描来给扫描求导；保存 $2$ 个张量，而不是约 $20$ 个 |
| **选择性复制** | $1{,}024$ 个填充里有 $4$ 个位置随机的符号 | `Mamba` 得到 **$0.95$ 或更高**（`S4D` $\le 0.20$；非选择性的 Mamba 掉超过 30 点） |
| **WikiText-103 的字节** | 4 块的 `SeqLM`（$d = 256$，$128$ 字节） | `Mamba` 达到 **$1.30$ 每字节奈特**（与 LSTM、GRU 相当；比 `minGRU, d=309` 好 $0.03$） |
:::
