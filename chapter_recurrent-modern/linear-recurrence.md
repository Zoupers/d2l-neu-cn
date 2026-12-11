# 线性循环与并行扫描（Linear Recurrences and Parallel Scans）
:label:`sec_linear-recurrence`

:numref:`sec_lstm` 的门控网络（gated network）能把信息保留数百步，但它们仍然一个词元（token）接一个词元地处理序列（sequence），因为每一步的门（gate）和候选（candidate）都依赖于前一个状态（state）$\mathbf{h}_{t-1}$。在一条 $4{,}096$ 个词元的序列上，门控循环单元（gated recurrent unit, GRU）要执行 $4{,}096$ 次顺序（sequential）更新，训练（training）时 GPU 的大部分时间都闲着，而 Transformer 则通过大规模矩阵乘法（matrix multiplication）并行（parallel）处理所有位置。循环网络（recurrent network）能否在保留 $O(1)$ 状态的自回归（autoregressive）生成（generation）的同时，于训练中并行地跨越所有位置？

可以——只要门和候选只依赖于当前输入 $\mathbf{x}_t$，使循环（recurrence）对 $\mathbf{h}_{t-1}$ 成为*线性*（linear）的（更准确地说，是*仿射*（affine）的）。仿射更新可以像前缀和（prefix sum）一样结合地（associatively）复合 :cite:`Hillis.Steele.1986`，在 $\lceil \log_2 T \rceil$ 轮并行里求出全部 $T$ 个状态。下面我们从标量（scalar）衰减（decay）走到 :citet:`Feng.Tung.Ahmed.ea.2024` 的最小 GRU（minGRU）（`MinGRU`），实现并行结合扫描（parallel associative scan），在字节级（byte-level）WikiText-103 上评估 minGRU，并把墙钟（wall-clock）缩放（scaling）与顺序 GRU 以及直到 $16{,}384$ 个词元的因果注意力（causal attention）作对照。

```{.python .input #linear-recurrence-linear-recurrences-and-parallel-scans}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #linear-recurrence-linear-recurrences-and-parallel-scans}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 线性循环（Linear Recurrences）
:label:`subsec_linear-recurrences`

### 单个衰减的数（A Single Decaying Number）

从一个标量状态 $h_t$ 出发：它保留前一个值的固定比例 $a \in (0, 1)$，并加上输入 $x_t$：

$$h_t = a\, h_{t-1} + x_t, \qquad h_0 = 0.$$
:eqlabel:`eq_lr-scalar`

把 :eqref:`eq_lr-scalar` 展开（unrolling），就把 $h_t$ 直接写成过去输入的表达式：

$$h_t = \sum_{s=1}^{t} a^{t-s} x_s.$$
:eqlabel:`eq_lr-unrolled`

每一个 $h_t$ 都是过去输入的指数加权移动平均（exponentially weighted moving average），半衰期（half-life）为 $\ln 2 / \ln(1/a)$ 步（$a = 0.9$ 时约 $7$ 步；$a = 0.999$ 时约 $693$ 步），而梯度（gradient）$\partial h_t / \partial x_s = a^{t-s}$ 以完全相同的速率衰减。

### 依赖于输入的衰减（Input-Dependent Decay）

推广到向量（vector）状态 $\mathbf{h}_t \in \mathbb{R}^d$，带有依赖于输入的逐元素（elementwise）衰减 $\mathbf{a}_t \in (0, 1)^d$ 和*写入*（write）向量 $\mathbf{b}_t \in \mathbb{R}^d$，就得到仿射循环：

$$
\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t,
\qquad \mathbf{a}_t = \mathbf{a}(\mathbf{x}_t), \quad
\mathbf{b}_t = \mathbf{b}(\mathbf{x}_t).
$$
:eqlabel:`eq_affine_recurrence`

把 :eqref:`eq_affine_recurrence` 展开，幂 $a^{t-s}$ 就被中间各步衰减的累积乘积取代：

$$
\mathbf{h}_t = \sum_{s=1}^{t} \Big( \prod_{r=s+1}^{t} \mathbf{a}_r \Big)
\odot \mathbf{b}_s.
$$
:eqlabel:`eq_lr-unrolled-gated`

因为 $\mathbf{a}_t$ 和 $\mathbf{b}_t$ 只依赖于 $\mathbf{x}_t$，全部 $T$ 个衰减向量和写入向量都可以在循环开始之前，于整条序列上并行算出。又因为每个 $\mathbf{a}_r \in (0, 1)^d$，过去的写入可以被选择性地（selectively）保留（$\mathbf{a}_r \approx \mathbf{1}$）或清空（$\mathbf{a}_r \approx \mathbf{0}$），而永远不会爆炸。

### 最小 GRU（The Minimal GRU）
:label:`subsec_mingru`

看 :numref:`sec_gru` 的标准 GRU 里，前一个状态 $\mathbf{h}_{t-1}$ 进入的三处：

$$
\begin{aligned}
\mathbf{z}_t &= \sigma(\mathbf{W}_{\textrm{xz}} \mathbf{x}_t + \underbrace{\mathbf{W}_{\textrm{hz}} \mathbf{h}_{t-1}}_{\textrm{(1)}} + \mathbf{b}_\textrm{z}),\\
\mathbf{r}_t &= \sigma(\mathbf{W}_{\textrm{xr}} \mathbf{x}_t + \underbrace{\mathbf{W}_{\textrm{hr}} \mathbf{h}_{t-1}}_{\textrm{(2)}} + \mathbf{b}_\textrm{r}),\\
\tilde{\mathbf{h}}_t &= \tanh\big(\mathbf{W}_{\textrm{xh}} \mathbf{x}_t + \underbrace{\mathbf{W}_{\textrm{hh}} (\mathbf{r}_t \odot \mathbf{h}_{t-1})}_{\textrm{(3)}} + \mathbf{b}_\textrm{h}\big),
\end{aligned}
$$

随后是 $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$。丢掉这三处标出的循环依赖（这同时把重置门（reset gate）$\mathbf{r}_t$ 整个去掉），就得到 :citet:`Feng.Tung.Ahmed.ea.2024` 的 *minGRU*：

$$
\begin{aligned}
\mathbf{z}_t &= \sigma(\mathbf{W}_\textrm{z} \mathbf{x}_t + \mathbf{b}_\textrm{z}), \qquad
\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{h} \mathbf{x}_t + \mathbf{b}_\textrm{h}), \\
\mathbf{h}_t &= \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t.
\end{aligned}
$$
:eqlabel:`eq_mingru`

这就是衰减为 $\mathbf{a}_t = \mathbf{z}_t$、写入为 $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ 的仿射循环 :eqref:`eq_affine_recurrence`，把该层（layer）的参数（parameter）个数从 $6d^2$ 砍到 $2d^2$。单层 minGRU 不能让自己的门以 $\mathbf{h}_{t-1}$ 里已经有的内容为条件，但把多个 minGRU 块（block）与逐位置（positionwise）多层感知机（multilayer perceptron, MLP）堆叠起来，可以在不牺牲沿时间并行求值的前提下收回一部分这种能力：每一层的门都看得到下面一层的状态。这样一来，每一层有一轮依赖于状态的门控（gating），而 GRU 在每一步都有一轮。:numref:`subsec_dn-state-tracking` 测量固定的轮数做不到什么。

## 并行扫描（Parallel Scans）
:label:`subsec_parallel-scans`

### 复合仿射步（Composing Affine Steps）

若对所有 $t = 1, \ldots, T$ 朴素地求展开后的和 :eqref:`eq_lr-unrolled-gated`，运算量是 $O(T^2)$。我们改为利用函数复合的结合性。把第 $t$ 步的仿射映射 $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$ 表示成对 $(\mathbf{a}_t, \mathbf{b}_t)$。先做第 1 步再做第 2 步，得到 $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$，这仍是一个仿射映射，系数为：

$$
(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) =
(\mathbf{a}_1 \odot \mathbf{a}_2,\ \mathbf{a}_2 \odot \mathbf{b}_1 +
\mathbf{b}_2).
$$
:eqlabel:`eq_scan_combine`

因为函数复合是结合的，而且任意一段步骤的复合仍然是同样大小的单个 $(\mathbf{a}, \mathbf{b})$ 对，所以从 $\mathbf{h}_0 = \mathbf{0}$ 计算 $\mathbf{h}_1, \ldots, \mathbf{h}_T$，就化为 $\bullet$ 下的结合前缀*扫描*（$\mathbf{h}_t$ 从第 $t$ 个前缀的第二个分量读出）。

### 倍增日程（The Doubling Schedule）

:numref:`fig_scan_tree` 画出 :citet:`Hillis.Steele.1986` 在 $T = 8$ 步上的并行倍增日程。在第 $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ 轮，每个位置都与它身后跨度（stride）为 $2^r$ 的位置合并（combine）。经过 $\lceil \log_2 T \rceil$ 轮之后，每个位置都持有自己的完整前缀。

![八步上的并行扫描。每个方框标出它的值合并了哪些步，$(1{:}4)$ 表示第 1 步到第 4 步。每一轮里，每个位置都与身后固定跨度处的位置合并（蓝色箭头），跨度逐轮加倍；虚线箭头把一个值原样复制过去。青色方框持有完整前缀。经过 $\log_2 8 = 3$ 轮，每个位置都持有了。](../img/mdl-modernrnn-scan-tree.svg)
:label:`fig_scan_tree`

Hillis–Steele 倍增日程在 $\lceil \log_2 T \rceil$ 轮并行中做 $O(T \log_2 T)$ 次合并，而 :citet:`Blelloch.1990` 的*工作高效*（work-efficient）上扫/下扫（up-sweep/down-sweep）树日程则在 $2\lceil \log_2 T \rceil$ 轮逐渐缩短的轮次中做约 $2T$ 次合并。

:begin_tab:`pytorch`
我们把简洁的倍增日程写成 `associative_scan`。
:end_tab:

:begin_tab:`jax`
我们调用 XLA 内置的工作高效 `jax.lax.associative_scan`。
:end_tab:

### 实现（Implementation）

`linear_scan` 沿时间轴（第 1 轴）计算 :eqref:`eq_affine_recurrence` 的全部状态 $\mathbf{h}_1, \ldots, \mathbf{h}_T$，把可选的初始状态 $\mathbf{h}_0$ 折进第一次写入：$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$。

```{.python .input #ssm-implementation-1}
%%tab pytorch
def associative_scan(combine, elems):  #@save
    """All prefixes of elems under an associative combine; time is axis 1."""
    s = 1
    # Autograd keeps the tensors of every round for the backward pass
    while s < elems[0].shape[1]:  # Combine every position with the one s back
        earlier = tuple(x[:, :-s] for x in elems)
        later = tuple(x[:, s:] for x in elems)
        elems = tuple(torch.cat([x[:, :s], y], 1)
                      for x, y in zip(elems, combine(earlier, later)))
        s *= 2
    return elems

def linear_scan(a, b, h0=None):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t; time is the second axis."""
    a = a.expand_as(b)  # Decays may omit axes on which they do not vary
    if h0 is not None:  # Fold the initial state into the first step
        b = torch.cat([a[:, :1] * h0.unsqueeze(1) + b[:, :1], b[:, 1:]], 1)
    def combine(earlier, later):
        (a1, b1), (a2, b2) = earlier, later
        return a1 * a2, a2 * b1 + b2
    return associative_scan(combine, (a, b))[1]
```

```{.python .input #ssm-implementation-1}
%%tab jax
def linear_scan(a, b, h0=None):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t; time is the second axis."""
    a = jnp.broadcast_to(a, b.shape)  # Decays may omit axes; broadcast them
    if h0 is not None:  # Fold the initial state into the first step
        b = b.at[:, 0].add(a[:, 0] * h0)
    def combine(earlier, later):
        (a1, b1), (a2, b2) = earlier, later
        return a1 * a2, a2 * b1 + b2
    # Autograd keeps the intermediate results of the scan for the backward pass
    return jax.lax.associative_scan(combine, (a, b), axis=1)[1]
```

让我们在长度 $T = 100$（不是二的幂）上，用逐步的顺序循环核对 `linear_scan`。

```{.python .input #ssm-implementation-2}
%%tab pytorch
def sequential_scan(a, b):
    h, states = torch.zeros_like(b[:, 0]), []
    for a_t, b_t in zip(a.unbind(1), b.unbind(1)):
        h = a_t * h + b_t
        states.append(h)
    return torch.stack(states, 1)

a, b = torch.rand(4, 100, 8), torch.randn(4, 100, 8)
print(f'max deviation: '
      f'{(linear_scan(a, b) - sequential_scan(a, b)).abs().max():.1e}')
```

```{.python .input #ssm-implementation-2}
%%tab jax
def sequential_scan(a, b):
    def step(h, ab):
        h = ab[0] * h + ab[1]
        return h, h
    # lax.scan steps through the leading axis, so time goes first
    ab = (jnp.swapaxes(a, 0, 1), jnp.swapaxes(b, 0, 1))
    return jnp.swapaxes(jax.lax.scan(step, jnp.zeros_like(b[:, 0]), ab)[1], 0, 1)

key_a, key_b = jax.random.split(d2l.get_key())
a = jax.random.uniform(key_a, (4, 100, 8))
b = jax.random.normal(key_b, (4, 100, 8))
print(f'max deviation: '
      f'{jnp.abs(linear_scan(a, b) - sequential_scan(a, b)).max():.1e}')
```

并行扫描与顺序循环在 float32 的舍入容差内一致（$< 10^{-6}$）。

## 线性循环语言模型（A Linear Recurrent Language Model）

### 文本上的 minGRU（The minGRU on Text）

把 `linear_scan` 包在两个线性投影（projection）（$\mathbf{W}_\textrm{z}$ 与 $\mathbf{W}_\textrm{h}$）外面，就把 `MinGRU` :eqref:`eq_mingru` 实现成 `d2l.SeqLM` 里可直接替换的序列混合器（sequence mixer）。

```{.python .input #ssm-a-linear-recurrent-language-model-1}
%%tab pytorch
class MinGRU(nn.Module):  #@save
    """The minimal GRU: its gate and candidate read only the input."""
    def __init__(self, num_inputs, num_hiddens):
        super().__init__()
        self.W_z = nn.Linear(num_inputs, num_hiddens)  # Update gate (decay)
        self.W_h = nn.Linear(num_inputs, num_hiddens)  # Candidate state
        d2l.init_lecun(self)

    def coefficients(self, X):
        """Decays a_t and writes b_t of the linear recurrence."""
        Z = torch.sigmoid(self.W_z(X))
        return Z, (1 - Z) * torch.tanh(self.W_h(X))

    def forward(self, X):  # X: (batch_size, num_steps, num_inputs)
        return linear_scan(*self.coefficients(X))
```

```{.python .input #ssm-a-linear-recurrent-language-model-1}
%%tab jax
class MinGRU(nnx.Module):  #@save
    """The minimal GRU: its gate and candidate read only the input."""
    def __init__(self, num_inputs, num_hiddens, *, rngs):
        self.W_z = nnx.Linear(num_inputs, num_hiddens, rngs=rngs)  # Decay
        self.W_h = nnx.Linear(num_inputs, num_hiddens, rngs=rngs)

    def coefficients(self, X):
        """Decays a_t and writes b_t of the linear recurrence."""
        Z = jax.nn.sigmoid(self.W_z(X))
        return Z, (1 - Z) * jnp.tanh(self.W_h(X))

    def __call__(self, X):  # X: (batch_size, num_steps, num_inputs)
        return linear_scan(*self.coefficients(X))
```

从门里丢掉 $\mathbf{h}_{t-1}$，在字节级 WikiText-103 上要付出多少建模质量？沿用 :numref:`subsec_deep-rnn` 的原样设置（4 个 `d2l.SeqLM` 块、128 字节的窗口、1,000 步），我们先定义 `text_model` 和三个用于比较的对照臂（arm）：`GRU`（$d = 256$，$3.81\textrm{M}$ 个参数）、等宽的 minGRU（$d = 256$，$2.76\textrm{M}$ 个参数），以及加宽到参数量相等的 minGRU（`minGRU, d=302`，$3.81\textrm{M}$ 个参数）：

```{.python .input #linear-recurrence-a-linear-recurrent-language-model-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return d2l.SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

gru = lambda d: d2l.Recurrent(d2l.init_lecun(nn.GRU(d, d, batch_first=True)))
min_gru = lambda d: MinGRU(d, d)
arms = {'GRU': (gru, 256), 'minGRU': (min_gru, 256),
        'minGRU, d=302': (min_gru, 302)}  # As many parameters as the GRU
```

```{.python .input #linear-recurrence-a-linear-recurrent-language-model-1}
%%tab jax
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.SeqLM(256, d, [mixer(d, rngs) for _ in range(4)], rngs=rngs)

lecun = nnx.initializers.lecun_normal()  # For the recurrent matrices
gru = lambda d, rngs: nnx.RNN(
    nnx.GRUCell(d, d, recurrent_kernel_init=lecun, rngs=rngs), unroll=8)
min_gru = lambda d, rngs: MinGRU(d, d, rngs=rngs)
arms = {'GRU': (gru, 256), 'minGRU': (min_gru, 256),
        'minGRU, d=302': (min_gru, 302)}  # As many parameters as the GRU
```

我们载入 128 字节的 `WikiText103` 数据集（dataset），在全部三个对照臂上运行 `d2l.text_table`，并留下第一个训练好的 minGRU 模型供后面查看：

```{.python .input #linear-recurrence-a-linear-recurrent-language-model-2}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
trained = d2l.text_table(text_model, arms, data)
model = trained['minGRU'][0]  # The model we look inside below
```

等宽（$d = 256$）时，minGRU 比 `GRU` 落后约 $0.05$ 每字节奈特（nat）（$1.35$ 对 $1.30$）；参数量相等时（`minGRU, d=302`）它补上大约五分之二的差距（约 $1.33$），正好落在 :numref:`subsec_deep-rnn` 里普通 $\tanh$ 循环神经网络（recurrent neural network, RNN）旁边，同时胜过注意力（attention）基线（baseline）（$1.38$），并且经由并行扫描而不是顺序循环来训练。

### 训练好的模型内部（Inside the Trained Model）

为了检查 minGRU 在多大程度上依赖它的循环状态，我们在每一步之前把状态清零，来评估训练好的 $d = 256$ 模型（`StateReset`，于是 $\mathbf{h}_t = \mathbf{b}_t$ 只依赖于当前字节）。

```{.python .input #ssm-a-linear-recurrent-language-model-4}
%%tab pytorch
class StateReset(nn.Module):
    """A minGRU layer whose state is reset to zero before every step."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, X):
        return self.layer.coefficients(X)[1]

layers = model.mixers
loss = np.mean(d2l.loss_by_position(model, data))
model.mixers = nn.ModuleList([StateReset(layer) for layer in layers])
reset = np.mean(d2l.loss_by_position(model, data))
model.mixers = layers
print(f'validation loss: {loss:.3f} nats per byte, '
      f'with the state reset at every step: {reset:.3f}')
```

```{.python .input #ssm-a-linear-recurrent-language-model-4}
%%tab jax
class StateReset(nnx.Module):
    """A minGRU layer whose state is reset to zero before every step."""
    def __init__(self, layer):
        self.layer = layer

    def __call__(self, X):
        return self.layer.coefficients(X)[1]

layers = model.mixers
loss = np.mean(d2l.loss_by_position(model, data))
model.mixers = nnx.List([StateReset(layer) for layer in layers])
reset = np.mean(d2l.loss_by_position(model, data))
model.mixers = layers
print(f'validation loss: {loss:.3f} nats per byte, '
      f'with the state reset at every step: {reset:.3f}')
```

把状态清零，验证损失（validation loss）从 $1.35$ 升到 $2.48$ 每字节奈特（基本上就是 :numref:`sec_gpt` 里 $2.45$ 每字节奈特的经验字节二元语法（byte-bigram）基线），说明超过 $1.1$ 每字节奈特来自状态里携带的上下文（context）。

我们还可以查看第一块里更新门（update gate）衰减 $\mathbf{z}_t$ 在训练前后的分布。给 `d2l.SeqLM` 加上 `first_mixer_input`，就能取出送进第一个混合器的、归一化（normalization）之后的词元嵌入（embedding）。

```{.python .input #ssm-a-linear-recurrent-language-model-5}
%%tab pytorch, jax
@d2l.add_to_class(d2l.SeqLM)  #@save
def first_mixer_input(self, X):
    """What the first mixer reads: the normalized token embeddings."""
    return self.norms[0](self.embedding(X))
```

把一个验证小批量（minibatch）同时送过未训练的 minGRU 和我们训练好的 `model` 上的 `first_gates`，就列出超过 $0.5$、$0.9$ 和 $0.99$ 的更新门所占的比例：

```{.python .input #ssm-a-linear-recurrent-language-model-6}
%%tab pytorch
def first_gates(model, X):  # Gates of the first layer
    return model.mixers[0].coefficients(model.first_mixer_input(X))[0]

X, _ = next(iter(data.val_dataloader()))  # Validation text
X = X.to(next(model.parameters()).device)
with torch.inference_mode():
    Z_init = first_gates(text_model(min_gru, 256), X)  # Untrained
    Z = first_gates(model, X)
print('gate above  half-life in steps  share at initialization  trained')
for g in (0.5, 0.9, 0.99):
    print(f'{g:10}  {math.log(2) / -math.log(g):17.0f}  '
          f'{(Z_init > g).float().mean():23.1%}  '
          f'{(Z > g).float().mean():7.1%}')
```

```{.python .input #ssm-a-linear-recurrent-language-model-6}
%%tab jax
def first_gates(model, X):  # Gates of the first layer
    return model.mixers[0].coefficients(model.first_mixer_input(X))[0]

X = jnp.asarray(next(iter(data.val_dataloader()))[0])  # Validation text
Z_init = first_gates(text_model(min_gru, 256), X)  # Untrained
Z = first_gates(model, X)
print('gate above  half-life in steps  share at initialization  trained')
for g in (0.5, 0.9, 0.99):
    print(f'{g:10}  {math.log(2) / -math.log(g):17.0f}  '
          f'{(Z_init > g).mean():23.1%}  {(Z > g).mean():7.1%}')
```

训练把半衰期 $\ge 7$ 字节（$g > 0.9$）的门所占比例提高了十倍以上（从约 $1\%$ 到约 $18\%$），与 128 字节窗口上所需要的词级时间尺度（timescale）相符；而从零偏置（bias）初始化出发，几乎没有门达到 $g > 0.99$（半衰期 69 字节）。

## 相对注意力的代价（Cost against Attention）
:label:`subsec_linear-recurrence-cost`

### 工作量、深度与内存（Work, Depth, and Memory）

:numref:`tab_linear-recurrence-cost` 比较宽度为 $d$ 的一层在 $T$ 个词元上的渐近代价：训练工作量、顺序深度，以及自回归生成时的状态。

:宽度为 $d$ 的一层在 $T$ 个词元上的代价，至多差常数因子。
:label:`tab_linear-recurrence-cost`

| 层 | 训练工作量 | 连续步数 | 生成时的内存 |
| :-- | :-- | :-- | :-- |
| GRU，一次一步 | $T d^2$ | $T$ | $d$ |
| minGRU，倍增扫描 | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |
| minGRU，工作高效扫描 | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |
| 因果注意力 | $T d^2 + T^2 d$ | 几次矩阵乘积 | $2 T d$ |

`GRU` 与 minGRU 的投影工作量都是 $O(Td^2)$，解码（decoding）时都携带一个 $O(d)$ 的状态向量，但 minGRU 把顺序的训练深度从 $T$ 次矩阵–向量步降到 $O(\log_2 T)$ 轮逐元素扫描。因果注意力在训练时的顺序深度是 $O(1)$，但它的注意力得分（score）与混合工作量按 $O(T^2 d)$ 二次增长（大约在 $T \approx 4d$ 处越过它 $8Td^2$ 的投影浮点运算（FLOP）），而推理（inference）时的键值缓存（key–value cache, KV cache）按 $2Td$ 线性增长。

### 测得的代价（Measured Cost）

为了看这些缩放律在真实硬件上在哪里相交，我们在 float16 下、宽度 $d = 256$ 给一次前向加反向传播（forward-plus-backward pass）计时，每个批量（batch）的总词元数固定为 $B \times T = 65{,}536$，序列长度 $T$ 从 $512$ 扫到 $16{,}384$。总词元数固定时，代价严格对 $T$ 线性的层，曲线是平的；而由 $O(T)$ 个顺序步或 $O(T^2)$ 的成对工作量主导的层，会在 $T$ 每次加倍时把运行时间加倍。

```{.python .input #linear-recurrence-cost-against-attention-1}
%%tab pytorch
d, tokens = 256, 65536  # Width; tokens per call, in sequences of length T
device, half = d2l.try_gpu(), torch.float16  # 16-bit floats throughout
timed = {'GRU': d2l.Recurrent(nn.GRU(d, d, batch_first=True)),
         'minGRU': torch.compile(MinGRU(d, d)),
         'attention': d2l.CausalAttention(d, num_heads=4)}
for layer in timed.values():
    layer.to(device, half)

def time_call(layer, T):
    """Milliseconds for a forward and backward pass over tokens / T
    sequences of length T."""
    X = torch.randn(tokens // T, T, d, device=device, dtype=half,
                    requires_grad=True)
    return 1000 * d2l.Benchmark(lambda: layer(X).float().sum().backward(),
                                warmup=1, repeats=3).time
```

```{.python .input #linear-recurrence-cost-against-attention-1}
%%tab jax
class FusedAttention(d2l.CausalAttention):
    """Causal attention through cuDNN's fused kernel."""
    @staticmethod
    def attend(q, k, v):
        return jax.nn.dot_product_attention(q, k, v, is_causal=True,
                                            implementation='cudnn')

d, tokens = 256, 65536  # Width; tokens per call, in sequences of length T
half, rngs = jnp.float16, nnx.Rngs(d2l.get_key())  # 16-bit floats
timed = {'GRU': nnx.RNN(nnx.GRUCell(d, d, recurrent_kernel_init=lecun,
                                    param_dtype=half, rngs=rngs), unroll=8),
         'minGRU': MinGRU(d, d, rngs=rngs),
         'attention': FusedAttention(d, num_heads=4, rngs=rngs)}
for layer in timed.values():  # Every weight in 16 bits
    params = nnx.state(layer, nnx.Param)
    nnx.update(layer, jax.tree.map(lambda p: p.astype(half), params))

@nnx.jit
def forward_backward(layer, X):
    loss = lambda layer, X: layer(X).astype(jnp.float32).sum()
    return nnx.grad(loss, argnums=(0, 1))(layer, X)

def time_call(layer, T):
    """Milliseconds for a forward and backward pass over tokens / T
    sequences of length T."""
    X = jax.random.normal(d2l.get_key(), (tokens // T, T, d), half)
    return 1000 * d2l.Benchmark(lambda: forward_backward(layer, X),
                                warmup=1, repeats=3).time
```

在序列长度 $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$ 上扫描 `time_call`，就在双对数坐标上比较 `GRU`、minGRU 和 `attention` 的墙钟运行时间：

```{.python .input #linear-recurrence-cost-against-attention-2}
%%tab pytorch, jax
lengths = [512, 1024, 2048, 4096, 8192, 16384]
times = {name: [time_call(layer, T) for T in lengths]
         for name, layer in timed.items()}
print('T        ', *(f'{T:>7d}' for T in lengths))
for name, ms in times.items():
    print(f'{name:9s}', *(f'{t:7.1f}' for t in ms))
d2l.plot(lengths, list(times.values()), 'sequence length',
         'milliseconds per call', legend=list(times), xscale='log',
         yscale='log', figsize=(4.5, 3))
```

经验缩放曲线与 :numref:`tab_linear-recurrence-cost` 相符：

- **`GRU`：** 在每个长度上都最慢，从 $T = 512$ 到 $16{,}384$ 增长超过 $15\times$，因为它的 $T$ 个顺序步无法沿时间并行。
- **minGRU：** 在序列长度整整 32 倍的增长上几乎是平的。
- **`attention`：** 直到 $T \approx 2{,}048$ 几乎是平的，这一段由 $O(Td^2)$ 的投影和访存量（memory traffic）主导；一旦 $O(T^2 d)$ 的注意力项接手，曲线就朝每次加倍约 $2\times$ 向上弯。

:begin_tab:`pytorch`
minGRU 的倍增扫描增长不到 $50\%$；`attention` 在短长度上更快，在 $T = 4{,}096$ 附近越过它，到 $T = 16{,}384$ 时落后约 $2.5\times$。
:end_tab:

:begin_tab:`jax`
minGRU 的工作高效扫描保持平坦，并且在每个长度上都比 `attention` 更快，在 $T = 16{,}384$ 时约快 $14\times$。
:end_tab:

minGRU 仍然缺少的，是一种有结构地初始化并控制多时间尺度记忆的办法——这正是 :numref:`sec_ssm` 经由连续时间（continuous time）状态空间模型（state space model）要处理的问题。

## 小结

从循环层的门里去掉前一个状态 $\mathbf{h}_{t-1}$，就得到仿射循环 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$，其各步经由 $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ 结合地复合。结合扫描在训练时用 $O(\log_2 T)$ 轮并行求出全部 $T$ 个状态，同时在解码时保留 $O(1)$ 状态的顺序更新。用到 GRU 上，这一简化给出 `MinGRU`：它在字节级 WikiText-103 上与参数量相当的普通循环神经网络不相上下（比完整的 GRU 落后约 $0.03$ 每字节奈特），而训练时直到 $16{,}384$ 个词元，每个词元的时间几乎保持常数——比顺序 GRU 快一个数量级以上，在长上下文上比二次的注意力快数倍。

## 练习

1. **复合下的封闭（closure）。** 并行扫描需要的不止是结合性：任意一段连续步骤的复合，必须用与单步一样多的数来描述，这样每一次合并的代价都相同。
    1. 把 :eqref:`eq_scan_combine` 推广到循环
       $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$，其中
       $\mathbf{A}_t \in \mathbb{R}^{d \times d}$ 是稠密（dense）矩阵，并保持
       每个乘积中因子的先后顺序。数一次合并和一次顺序步的
       乘加（multiply-add）次数。把倍增扫描的总工作量（约
       $T \log_2 T$ 次合并）与 $T = 4096$、$d = 64$ 时那个循环的
       工作量比较。这一比较对稠密的转移矩阵说明了什么？
    1. 对标量步 $h \mapsto \tanh(w_t h + c_t)$，证明当
       $w_1, w_2 \neq 0$ 时，两步的复合对任何 $w$ 和 $c$ 都不是
       $h \mapsto \tanh(w h + c)$ 的形式。要表示 $k$ 步的复合，
       扫描必须存储什么？

1. [code] **直接的路线。** 对标量衰减，展开后的和
   :eqref:`eq_lr-unrolled-gated` 可以不用扫描来求，而由累积乘积
   $P_t = a_1 a_2 \cdots a_t$ 和一次累积和得到。
    1. 证明 $h_t = P_t \sum_{s=1}^{t} b_s / P_s$。用库里的
       `cumprod` 和 `cumsum` 实现它，并在抽自 0.9 附近的衰减上、
       用 32 位浮点数与 `linear_scan` 比较。它在多长时失败，
       为什么扫描在那里并不失败？
    1. :citet:`Feng.Tung.Ahmed.ea.2024` 改用衰减的对数和写入的对数来修补
       这个公式，把求和换成累积的对数求和指数（log-sum-exp）。
       实现这一修补。它对写入的符号有什么要求，作者又是怎样安排的？

1. [code] **候选的非线性（nonlinearity）。** `MinGRU` 在候选
   $\tilde{\mathbf{h}}_t$ 上保留 $\tanh$，而
   :citet:`Feng.Tung.Ahmed.ea.2024` 用的是线性候选。
    1. 从 $\mathbf{h}_0 = \mathbf{0}$ 出发，把 $\mathbf{h}_t$ 的每个坐标写成
       候选 $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$ 的加权和。
       证明这些权重非负，且和至多为 1，并推导一个在每个长度上都成立的
       $|\mathbf{h}_t|$ 的界，有 $\tanh$ 和没有 $\tanh$ 各给出一个。
    1. 去掉 $\tanh$，用 `d2l.train_text` 把本节的语言模型训练两遍，
       并把它的验证损失与 `MinGRU` 的两次运行比较。差别是否大于
       各次运行之间的散布？把你观察到的和你的界联系起来。

1. [code] **状态传递。** `linear_scan` 接受一个初始状态，因此一条长序列可以分段处理。
    1. 把长度为 $T$ 的序列分成长度为 $\tau$ 的块（chunk），每一块从上一块的
       最终状态出发做扫描，并检查拼起来的状态与在整条序列上的一次调用一致。
    1. 现在在每个块的边界处截断穿过所携带状态的梯度。状态本身并不改变。
       第 $t$ 步损失（loss）的梯度里，哪些贡献消失了？训练好的模型在生成文本时
       还能使用哪些依赖？与截断的通过时间的反向传播（truncated backpropagation through time）
       （:numref:`sec_bptt`）比较。

1. [code] **工作高效的扫描。** ● 递归日程做的工作比倍增日程少：先合并相邻的对，
   这把序列减半；再递归地扫描这条半长的序列，这给出每隔一个的前缀；
   然后用再一次合并得到其余的每个前缀。
    1. 对 $T = 2^k$，数每种日程的合并次数以及合并的轮数，并在
       $T = 16384$ 时与循环的 $T - 1$ 步比较。
    1. 用切片实现两种日程，都对照 `sequential_scan` 检查，并在
       :numref:`subsec_linear-recurrence-cost` 的那些测量长度上给它们计时。
       时间之比是否跟着合并次数之比走？解释为什么在短长度上可能不是这样。

[讨论](https://d2l.discourse.group/t/36885)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.3]{.kicker}

线性循环与并行结合扫描（Linear Recurrences and Parallel Associative Scans）<br>**仿射状态转移 · 最小 GRU（minGRU） · 结合前缀扫描 · 相对注意力的复杂度**
:::
:::

::: {.slide title="非线性循环的 GPU 并行瓶颈（The GPU Parallelism Bottleneck of Nonlinear Recurrence）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **顺序瓶颈：** 在 $T = 4{,}096$ 个词元上，非线性 GRU 要发起 $4{,}096$ 个串行（serial）步，因为第 $t$ 步在 $\tanh(\cdot)$ 里面等待 $\mathbf{h}_{t-1}$。
- **线性化的突破：** 从门里去掉 $\mathbf{h}_{t-1}$，转移就成为仿射的（$\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$）。
- **对数深度：** 仿射转移结合地复合，用 $\log_2 4{,}096 = 12$ 轮并行完成。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-seq-vs-parallel-gpu
:::
:::
:::

::: {.slide title="标量线性循环作为指数移动求和（Scalar Linear Recurrence as an Exponential Moving Sum）"}
[线性循环基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_t = a\, h_{t-1} + x_t = \sum_{s=1}^{t} a^{t-s} x_s$$

- **冲激响应（impulse response）：** $s=1$ 处的单位脉冲按 $a^{t-1}$ 几何衰减，半衰期 $\tau_{1/2} = \ln 2 / \ln(1/a)$。
- **前向–反向对称：** 反向灵敏度（sensitivity）$\partial h_t / \partial x_s = a^{t-s}$ 与前向的保留权重完全一致。
:::

::: {.col .fig}
@fig:ch12-mrnn-scalar-ema-impulse
:::
:::
:::

::: {.slide title="依赖于输入的仿射向量循环（Input-Dependent Affine Vector Recurrences）"}
[时变衰减]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_t = \mathbf{a}(\mathbf{x}_t) \odot \mathbf{h}_{t-1} + \mathbf{b}(\mathbf{x}_t)$$

- **并行预计算：** 因为 $\mathbf{a}_t, \mathbf{b}_t$ 只依赖于 $\mathbf{x}_t$，全部 $T$ 个门和写入都在一次成批的通用矩阵乘（GEMM）里算出。
- **选择性的时钟门控（clock gating）：** 显著（salient）词元把 $a_{t,i} \approx 0$，从而写入新的事实；填充词元（filler token）把 $a_{t,i} \approx 1$，从而冻结记忆、不再衰减。
:::

::: {.col .fig}
@fig:ch12-mrnn-affine-precompute
:::
:::
:::

::: {.slide title="从标准 GRU 导出最小 GRU（minGRU）（Deriving the Minimal GRU (minGRU) from the Standard GRU）"}
[minGRU 的架构]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z}), \quad \mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$

- **丢掉门的循环输入：** 从标准 GRU 去掉 $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$、$\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ 和 $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$（Feng 等人，2024）。
- **紧凑，且可以直接扫描：** 参数变为原来的 $1/3$（$6d^2 \to 2d^2$），并直接套进 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$。
:::

::: {.col .fig}
@fig:ch12-mrnn-gru-to-mingru
:::
:::
:::

::: {.slide title="一个线性层失去什么——深度又收回什么（What One Linear Layer Loses—and What Depth Recovers）"}
[表达能力的权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **单层的盲目：** 因为 $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ 看不到 $\mathbf{h}_{t-1}$，一层 `minGRU` 无法判断一个记忆槽（memory slot）是否已经满了，于是在后面的数字上覆写。
- **深度为每一层增加一轮以状态为条件的门控：** 在两块堆叠里，第 1 层的状态 $\mathbf{h}_t^{(1)}$ 概括了历史，于是第 2 层的门 $\mathbf{z}_t^{(2)}$ 可以在保持并行扫描训练的同时把这个槽锁住。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-depth-restores-gating
:::
:::
:::

::: {.slide title="仿射状态转移的结合复合（Associative Composition of Affine State Transitions）"}
[并行扫描的代数]{.kicker}

::: {.cols .vc}
::: {.col}
$$(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2,\; \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$$

- **复合下封闭：** 把两个仿射步复合成 $f_2(f_1(\mathbf{h}))$，得到宽度为 $d$ 的单个仿射对 $(\mathbf{A}, \mathbf{B})$，逐元素工作量为 $O(d)$。
- **结合，但不可交换（commutative）：** 怎样分组并不要紧，于是可以沿时间做并行的树归约（tree reduction）。
:::

::: {.col .fig}
@fig:ch12-mrnn-affine-combine-op
:::
:::
:::

::: {.slide title="Hillis–Steele 并行倍增扫描日程（The Hillis–Steele Parallel Doubling Scan Schedule）"}
[并行前缀扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- **倍增跨度日程（Hillis 与 Steele，1986）：** 在第 $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ 轮，每个满足 $t > 2^r$ 的位置都与位置 $t - 2^r$ 并行合并：
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$
- **倍增日程与工作高效的树：** Hillis–Steele 在 $\lceil \log_2 T \rceil$ 轮里做 $O(T \log_2 T)$ 次合并，而 Blelloch 的上扫/下扫树（Blelloch，1990）在 $2\lceil \log_2 T \rceil$ 轮里做约 $2T$ 次合并。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-scan-tree.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 associative_scan 与 linear_scan（Implementing associative_scan and linear_scan）" only="pytorch"}
[扫描的代码架构]{.kicker}

`associative_scan` 在倍增的跨度 $s = 1, 2, 4, \ldots$ 上切片 `earlier = x[:, :-s]` 与 `later = x[:, s:]`：

```{.python #linear-recurrence-exercises-1}
s = 1
while s < elems[0].shape[1]:  # Combine every position with the one s steps back
    earlier, later = tuple(x[:, :-s] for x in elems), tuple(x[:, s:] for x in elems)
    elems = tuple(torch.cat([x[:, :s], y], 1) for x, y in zip(elems, combine(earlier, later)))
    s *= 2
```

- **处理初始状态（`h0`）：** `linear_scan(a, b, h0)` 在启动前缀扫描之前，把非零的初始状态 $\mathbf{h}_0$ 折进第一步的写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），从而可以逐块传递状态。
:::

::: {.slide title="用 jax.lax.associative_scan 实现 linear_scan（Implementing linear_scan with jax.lax.associative_scan）" only="jax"}
[扫描的代码架构]{.kicker}

`linear_scan` 把仿射的 `combine` 交给 XLA 里工作高效的 `jax.lax.associative_scan`：

@-ssm-implementation-1

- **处理初始状态（`h0`）：** `linear_scan(a, b, h0)` 在启动前缀扫描之前，把非零的初始状态 $\mathbf{h}_0$ 折进第一步的写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），从而可以逐块传递状态。
:::

::: {.slide title="对照顺序步进来验证并行扫描（Verifying the Parallel Scan Against Sequential Stepping）"}
[扫描的实现]{.kicker}

`linear_scan(a, b, h0)` 把可选的初始状态 $\mathbf{h}_0$ 折进第一次写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），并沿时间轴做结合前缀扫描：

```{.python #linear-recurrence-exercises-2}
def combine(earlier, later):
    (a1, b1), (a2, b2) = earlier, later
    return a1 * a2, a2 * b1 + b2
```

@!ssm-implementation-2

::: {.d2l-note}
即便长度不是二的幂（$T = 100$），并行扫描与顺序循环也在 `float32` 的舍入误差内一致（$\sim 10^{-7}$）。
:::
:::

::: {.slide title="在字节级 WikiText-103 上评估 minGRU（Evaluating minGRU on Byte-Level WikiText-103）"}
[语言建模基准]{.kicker}

用我们这个 4 块的 `SeqLM` 基准（$128$ 字节窗口、$1{,}000$ 步 AdamW），比较 `GRU`（$d = 256$）、minGRU（$d = 256$），以及参数量匹配的 `minGRU, d=302`（$3.81\text{M}$ 个参数）：

@!linear-recurrence-a-linear-recurrent-language-model-2

::: {.d2l-note}
等宽时（$2.76\text{M}$ 对 $3.81\text{M}$ 个参数），minGRU 比 `GRU` 落后约 $0.05$ 每字节奈特（$1.35$ 对 $1.30$）；配平参数量（`minGRU, d=302`）把差距缩到约 $0.03$ 每字节奈特，同时胜过注意力基线（$1.38$）。
:::
:::

::: {.slide title="探测状态有多大用处：状态重置消融（Probing State Utility: The State-Reset Ablation）"}
[训练好的模型内部]{.kicker}

minGRU 的预测质量里，有多少来自 $\mathbf{h}_{t-1}$ 所携带的上下文，有多少来自残差流（residual stream）里当前词元的特征（feature）？我们在每一步都强制 $\mathbf{h}_{t-1} = \mathbf{0}$ 来评估训练好的模型（`StateReset`，于是 $\mathbf{h}_t = \mathbf{b}_t$）：

@!ssm-a-linear-recurrent-language-model-4

- **超过 1.1 每字节奈特来自循环记忆：** 把状态清零，验证损失从 **$1.35$** 变差到 **$2.48$ 每字节奈特**——一路退回到经验的字节二元语法基线（$2.45$ 每字节奈特）。
:::

::: {.slide title="训练如何挪动门半衰期的分布（How Training Shifts the Distribution of Gate Half-Lives）"}
[门的时间尺度分析]{.kicker}

在一个验证批量上，查看第一块 minGRU 于 $1{,}000$ 步训练之前和之后的更新门 $\mathbf{z}_t \in (0, 1)^d$：

@!ssm-a-linear-recurrent-language-model-6

- **词尺度记忆的出现：** 初始化时（$\mathbf{b}_\textrm{z} = \mathbf{0}$），只有 $1\%$–$2\%$ 的门超过 $0.9$（半衰期 $\ge 7$ 字节）；训练把这一比例提高十倍以上，到达约 $18\%$。
- **为什么几乎没有门超过 $0.99$（半衰期 $69$ 字节）：** 在 128 字节的窗口上，损失由局部的词和短语上下文主导，而零偏置初始化离 $0.99$–$0.999$ 这一档很远——这正是 §{sec_ssm} 直接处理的局限。
:::

::: {.slide title="渐近复杂度：GRU、扫描与注意力（Asymptotic Complexity: GRU vs. Scan vs. Attention）"}
[工作量、深度与内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **顺序的 `GRU`：** 在 $\Theta(T)$ 个串行步上做 $\Theta(T d^2)$ 次浮点运算，生成时的状态为 $\Theta(d)$。
- **并行的 minGRU 扫描：** 投影的浮点运算是 $\Theta(T d^2)$，深度是 $\Theta(\log_2 T)$，推理时的状态仍是 $\Theta(d)$。
- **因果注意力的交叉：** 成对的注意力得分（$2T^2 d$）在 $\mathbf{T > 4d}$ 之后超过投影（$8Td^2$）。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-complexity-crossover
:::
:::
:::

::: {.slide title="序列长度直到 16,384 的墙钟缩放（Wall-Clock Scaling Across Sequence Lengths to 16,384）"}
[硬件基准]{.kicker}

宽度 $d = 256$、`float16` 下的前向加反向运行时间（毫秒）；每个批量的总词元数保持 $B \times T = 65{,}536$，$T$ 从 $512$ 扫到 $16{,}384$：

@!linear-recurrence-cost-against-attention-2
:::

::: {.slide title="倍增扫描的访存量与二次注意力（Doubling Scan Memory Traffic vs. Quadratic Attention）" only="pytorch"}
[PyTorch 的缩放分析]{.kicker}

总批量词元固定在 $B \times T = 65{,}536$ 时，理想的线性时间层有一条完全水平的曲线：

- **顺序的 `GRU`（深度 $O(T)$）：** 每个长度上都最慢，从 $T = 512$ 到 $16{,}384$ 增长超过 $15\times$，因为把 $T$ 加倍就加倍了相互依赖的计算核（kernel）步数，同时把批量上的并行度 $B$ 减半。
- **编译（compile）过的 minGRU（倍增扫描）：** 做 $\lceil \log_2 T \rceil$ 遍访存（$T = 512$ 时 $9$ 轮，到 $T = 16{,}384$ 时 $14$ 轮），在序列长度 $32\times$ 的增长上上升不到 $50\%$。
- **因果的 `attention`（工作量 $O(T^2 d)$）：** 在投影和固定开销占主导时，直到 $T = 2{,}048$ 保持平坦，在 $T = 4{,}096$ 附近越过倍增扫描，并朝每次加倍 $2\times$ 爬升——在 **$T = 16{,}384$ 时落后 minGRU $2.5\times$**。
:::

::: {.slide title="工作高效的 XLA 扫描与融合的 cuDNN 注意力（Work-Efficient XLA Scan vs. Fused cuDNN Attention）" only="jax"}
[JAX 的缩放分析]{.kicker}

总批量词元固定在 $B \times T = 65{,}536$ 时，理想的线性时间层有一条完全水平的曲线：

- **顺序的 `GRU`（深度 $O(T)$）：** 每个长度上都最慢，从 $T = 512$ 到 $16{,}384$ 增长超过 $15\times$，因为把 $T$ 加倍就加倍了顺序扫描的步数，同时把批量大小 $B$ 减半。
- **工作高效的 minGRU（`jax.lax.associative_scan`）：** 不论 $T$ 如何，都做约 $2T$ 次逐元素合并，在序列长度 $32\times$ 的增长上保持**完全平坦（约 $1.2\text{ ms}$）**，并且在每个长度上都胜过注意力。
- **cuDNN 的 `FusedAttention`（工作量 $O(T^2 d)$）：** 直到 $T = 2{,}048$ 是平的，随后一旦二次的成对混合占主导，就朝每次加倍 $2\times$ 向上弯——在 **$T = 16{,}384$ 时落后 minGRU 约 $14\times$**。
:::

::: {.slide title="概念检查：扫描深度、封闭与交叉点（Concept Check: Scan Depth, Closure, and Crossover）"}
[检验理解]{.kicker}

回答关于线性循环和并行扫描的这三个问题：

1. 对长度 $T = 16{,}384$ 的序列，Hillis–Steele 倍增扫描要做多少轮并行，与顺序循环相比如何？$(0.5, 1) \bullet (0.5, 2)$ 的二元合并结果是什么？
2. 为什么稠密矩阵转移 $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$（$\mathbf{A}_t \in \mathbb{R}^{d \times d}$）在 $d = 256$ 时扫描起来贵得难以承受，即便矩阵复合是结合的？
3. 在我们这个词元总数恒定的基准里（$B \times T = 65{,}536$，$d = 256$），为什么 `GRU` 的运行时间在 $T$ 每次加倍时都加倍，尽管它的总浮点运算次数 $B T d^2$ 是常数？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\log_2 16{,}384 = \mathbf{14\text{ 轮}}$（对比 $16{,}383$ 个顺序步）；$(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$。
2. 复合两个稠密转移需要矩阵–矩阵乘积 $\mathbf{A}_2 \mathbf{A}_1$，代价是 $O(d^3)$ 次浮点运算，而不是 $O(d)$ 次逐元素乘法（每次合并的工作量多出 $d^2 = 65{,}536\times$）。
3. `GRU` 的每一步都要等待 $\mathbf{h}_{t-1}$，并付出固定的计算核与同步（synchronization）延迟，因此把 $T$ 加倍就把顺序关键路径（critical path）上的延迟加倍。
:::
:::

::: {.slide title="小结：线性循环与结合扫描（Summary: Linear Recurrences and Associative Scans）"}
[要点]{.kicker}

| 机制 / 模型 | 数学定义 | 关键的缩放与建模性质 |
| :--- | :--- | :--- |
| **仿射向量循环** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | 展开为 $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$；前向与梯度以同一速率衰减 |
| **最小 GRU（`MinGRU`）** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$，$\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | 从门里丢掉 $\mathbf{h}_{t-1}$（$2d^2$ 个参数）；等规模下比 GRU 落后 $0.03$ 每字节奈特 |
| **结合合并（$\bullet$）** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | 把任意一段步骤压成宽度为 $d$ 的一对，工作量 $O(d)$ |
| **倍增扫描与树扫描** | $\lceil \log_2 T \rceil$ 轮对 $2\lceil \log_2 T \rceil$ 轮并行 | $O(T \log T)$ 次对 $O(T)$ 次合并；直到 $T = 16{,}384$，墙钟时间保持平坦 |
| **注意力的交叉点** | 投影 $8Td^2$ 对注意力得分 $2T^2 d$ | 一旦 $T \gtrsim 4d$，二次的注意力代价就占主导，并且每个词元的代价随 $T$ 线性增长 |
:::
