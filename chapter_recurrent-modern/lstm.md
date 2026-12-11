# 门控循环网络（Gated Recurrent Networks）
:label:`sec_lstm`

:numref:`sec_rnn-scratch` 里的普通循环网络能生成认得出来的词和标点，可是一超过几个词，语法就散了。考虑在「the keys to the cabinet in the hall」之后预测动词：要选「are」而不是「is」，就得记得往回 30 个字符的「keys」是复数。普通循环神经网络（recurrent neural network, RNN）每一步都用同一个循环矩阵和 $\tanh$ 非线性（nonlinear），把整个状态覆写掉，于是前向信号和反向梯度（gradient）都会在几十步里迅速衰减（decay）。循环网络怎样才能把读过的东西保持过几百步？

1990 年代末的办法，是让网络按单元、按步自己决定状态留下多大一份，用的是一个*门*（gate）：由当前输入和前一个状态算出的、取值在 $(0, 1)$ 里的向量（vector）。门停在 $1$ 附近的单元，把存着的内容和反向梯度几乎原样地送过这一步。下面我们搭两种经典的门控架构，长短期记忆（long short-term memory, LSTM）和门控循环单元（gated recurrent unit, GRU），并在合成的延迟回忆（delayed recall）上，以及 :numref:`chap_transformers` 的字节级（byte-level）WikiText-103 基准（benchmark）上评估它们。门解决了长程保持，可它们仍依赖前一个状态，训练（training）还是只能一步一步地顺序进行；:numref:`sec_linear-recurrence` 去掉这个瓶颈（bottleneck）。

本章的方程都按单条序列（sequence）、用列向量来写；代码则用行向量处理序列的小批量（minibatch）。

```{.python .input #lstm-gated-recurrent-networks}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #lstm-gated-recurrent-networks}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 门（Gates）

### 梯度消失（Vanishing Gradients）

从 :numref:`subsec_bptt_analysis` 回忆一下，梯度怎样穿过隐藏状态（hidden state）为 $\mathbf{h}_t \in \mathbb{R}^d$ 的普通循环神经网络：

$$\mathbf{h}_t = \tanh(\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1} +
\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{b}_\textrm{h}).$$

对 $\mathbf{h}_{t-k}$ 的一处扰动传到 $\mathbf{h}_t$ 时，要乘上 $k$ 个单步雅可比矩阵（Jacobian）$\mathbf{J}_s = \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$ 连成的链：

$$
\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-k}} = \mathbf{J}_t
\mathbf{J}_{t-1} \cdots \mathbf{J}_{t-k+1}.
$$
:eqlabel:`eq_lstm-jacobian-product`

对单个标量单元，每个因子是 $w(1 - h_s^2)$，大小至多为 $|w|$。$|w| < 1$ 时，乘积至少按 $|w|^k$ 那样收缩（$w = 0.9$ 时，30 步后大约还剩 $4\%$，100 步后 $\le 0.003\%$）。

对矩阵 $\mathbf{W}_\textrm{hh}$，若它的最大奇异值（singular value）小于 $1$，每个因子都把每个向量收缩，乘积必定趋于零。步数一多，矩阵的幂按 $\rho^k$ 缩放，其中*谱半径*（spectral radius）$\rho$（最大特征值（eigenvalue）的模）满足 $\rho \le \|\mathbf{W}_\textrm{hh}\|_2$。若 $\rho \approx 1$，而且状态保持很小、使 $\tanh$ 近乎线性，沿主特征向量（eigenvector）的分量可以存活很多步——这是临界情形，下面的实验里会看到。一旦离开 $\rho \approx 1$，梯度要么爆炸（梯度裁剪（gradient clipping）可以封顶），要么消失（事后任何重新缩放都救不回来）。

### 加性记忆（An Additive Memory）

雅可比矩阵为 $1$ 的最简单递推（recurrence），是纯粹的累计和 $c_t = c_{t-1} + x_t$，对每一个滞后 $k$ 都有 $\partial c_t / \partial c_{t-k} = 1$。可是不加权的和永远不忘：过去每一个输入都以相等的权重叠在一起，状态的方差（variance）随序列长度增长。

### 作为学到的衰减的门（Gates as Learned Decay）

要留下有关的输入、丢掉无关的，我们让网络在每一步自选一个保留比例 $f_t \in (0, 1)$ 和一个输入比例 $i_t \in (0, 1)$，去乘新的候选（candidate）内容 $\tilde{c}_t$：

$$c_t = f_t\, c_{t-1} + i_t\, \tilde{c}_t.$$
:eqlabel:`eq_lstm-gated-sum`

沿直接的记忆路径，$k$ 步导数就是这些保留比例的乘积，$\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s$。保留比例 $f$ 恒定时，存下的值按 $f^k$ 衰减，*半衰期*（half-life）是 $\ln 2 / \ln(1/f)$ 步：$f = 0.9$ 时大约 7 步，$f = 0.99$ 时 69 步，$f = 0.999$ 时 693 步。令 $f_t \to 1$，一个值和它的梯度就被无限期地保住；令 $f_t \to 0$，这一步就把该单元清空。

在宽度为 $d$ 的一层（layer）里，记忆是向量 $\mathbf{c}_t \in \mathbb{R}^d$，旁边还有一个露在外面的隐藏状态 $\mathbf{h}_t \in \mathbb{R}^d$。每个*门*经由一个 sigmoid 层读入当前输入 $\mathbf{x}_t$ 和前一个输出 $\mathbf{h}_{t-1}$，算出 $(0, 1)^d$ 中的一个向量：

$$
\mathbf{f}_t = \sigma(\mathbf{W}_\textrm{xf} \mathbf{x}_t +
\mathbf{W}_\textrm{hf} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{f}).
$$
:eqlabel:`eq_gate`

普通循环神经网络每一步都把整个状态乘上稠密（dense）矩阵 $\mathbf{W}_\textrm{hh}$，再套上 $\tanh$。门控记忆则不同：每个坐标用自己学到的因子 $f_{t,j} \in (0, 1)$，做逐元素（elementwise）乘法来更新。因为 $f_{t,j} \le 1$，沿直接记忆路径的梯度不会爆炸；把 $f_{t,j}$ 保持在 $1$ 附近，它们也就不会消失。

还剩两个实际问题。第一，即便 $f_t \approx 1$，反复写入（write）仍可能让存着的值 $c_t$ 变大，所以 LSTM 在把 $\mathbf{c}_t$ 读出成 $\mathbf{h}_t$ 时套上 $\tanh$。第二，偏置（bias）初始化为零时，sigmoid 门从 $\sigma(0) = 1/2$ 附近起步（半衰期只有一步），因此门控网络能够表示长记忆，默认却并不从长记忆开始。

## 长短期记忆（Long Short-Term Memory）

### 记忆元（The Memory Cell）

:citet:`Hochreiter.Schmidhuber.1997` 的*长短期记忆*，加上 :citet:`Gers.Schmidhuber.Cummins.2000` 的遗忘门（forget gate），围绕 :eqref:`eq_lstm-gated-sum` 搭起一个循环层。它维持两个宽度为 $d$ 的向量：内部*记忆元*（memory cell）$\mathbf{c}_t$，只靠逐元素的门控和加法来演化；露在外面的*隐藏状态* $\mathbf{h}_t$，把 $\mathbf{c}_t$ 经过门控、再用 $\tanh$ 压缩之后的样子，交给后面的层，也交给下一步的门。

三个 sigmoid 门——*输入门*（input gate）$\mathbf{i}_t$、*遗忘门* $\mathbf{f}_t$ 和*输出门*（output gate）$\mathbf{o}_t$——控制对记忆元的访问：

$$
\begin{aligned}
\mathbf{i}_t &= \sigma(\mathbf{W}_\textrm{xi} \mathbf{x}_t + \mathbf{W}_\textrm{hi} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{i}),\\
\mathbf{f}_t &= \sigma(\mathbf{W}_\textrm{xf} \mathbf{x}_t + \mathbf{W}_\textrm{hf} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{f}),\\
\mathbf{o}_t &= \sigma(\mathbf{W}_\textrm{xo} \mathbf{x}_t + \mathbf{W}_\textrm{ho} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{o}).
\end{aligned}
$$
:eqlabel:`lstm_gates`

第四个带 $\tanh$ 激活（activation）的投影（projection），提出候选*输入节点*（input node）$\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc} \mathbf{x}_t + \mathbf{W}_\textrm{hc} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{c})$。记忆元和隐藏状态接着用逐元素乘法（$\odot$）更新：

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot
\tilde{\mathbf{c}}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot
\tanh(\mathbf{c}_t).
$$
:eqlabel:`lstm_update`

把 $\mathbf{c}_t$ 和 $\mathbf{h}_t$ 分开，一个单元就可以把信息静静留着，直到用得上：例如 $c_{t-1} = 0.8$，且 $f_t = 0.95$、$i_t = 0.1$、$\tilde{c}_t = -0.5$、$o_t = 0.2$ 时，记忆元停在 $c_t = 0.71$，露出来的只有 $h_t = 0.2\tanh(0.71) = 0.12$（:numref:`fig_lstm_cell`）。

![LSTM 的记忆元。前一个输出 $\mathbf{h}_{t-1}$ 和输入 $\mathbf{x}_t$ 送进四个层：三个 sigmoid 门，以及一个 $\tanh$ 输入节点。记忆元 $\mathbf{c}_t$ 按加法更新，并由遗忘门缩放；输出门控制网络的其余部分看见什么。](../img/mdl-modernrnn-lstm-cell.svg)
:label:`fig_lstm_cell`

把各门看成固定的，记忆元到记忆元的直接雅可比矩阵就是 $\textrm{diag}(\mathbf{f}_t)$（:numref:`fig_lstm_cell` 顶上的那条轨道）。完整导数还包括经由 $\mathbf{h}_{t-1}$ 和各门的间接项；可只要 $\mathbf{f}_t$ 停在 $1$ 附近，记忆元这条轨道就是一条不被衰减的高速通道。

### 实现（Implementation）

因为 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 和 $\mathbf{o}_t$ 都读 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，我们把它们的权重（weight）沿最后一轴叠成两个矩阵 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 与 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$，每个输入只做一次矩阵乘法，再把结果拆成四块（chunk）。

```{.python .input #lstm-implementation-1}
%%tab pytorch
class LSTMScratch(nn.Module):
    """An LSTM layer computed one time step at a time."""
    def __init__(self, num_inputs, num_hiddens):
        super().__init__()
        self.num_hiddens = num_hiddens
        # Weights of i, f, c_tilde, and o, stacked along the last axis, with
        # variance 1 / fan-in
        self.W_x = nn.Parameter(torch.randn(num_inputs, 4 * num_hiddens)
                                / math.sqrt(num_inputs))
        self.W_h = nn.Parameter(torch.randn(num_hiddens, 4 * num_hiddens)
                                / math.sqrt(num_hiddens))
        self.b = nn.Parameter(torch.zeros(4 * num_hiddens))

    def forward(self, X):  # X: (batch_size, num_steps, num_inputs)
        h = c = torch.zeros(X.shape[0], self.num_hiddens, device=X.device)
        outputs = []
        for x in X.unbind(1):  # One time step at a time
            i, f, c_tilde, o = (x @ self.W_x + h @ self.W_h + self.b).chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(c_tilde)
            h = torch.sigmoid(o) * torch.tanh(c)
            outputs.append(h)
        return torch.stack(outputs, 1)  # (batch_size, num_steps, num_hiddens)
```

```{.python .input #lstm-implementation-1}
%%tab jax
class LSTMScratch(nnx.Module):
    """An LSTM layer computed one time step at a time."""
    def __init__(self, num_inputs, num_hiddens, *, rngs):
        self.num_hiddens = num_hiddens
        # Weights of i, f, c_tilde, and o, stacked along the last axis, with
        # variance 1 / fan-in
        self.W_x = nnx.Param(rngs.params.normal((num_inputs, 4 * num_hiddens))
                             / math.sqrt(num_inputs))
        self.W_h = nnx.Param(rngs.params.normal((num_hiddens, 4 * num_hiddens))
                             / math.sqrt(num_hiddens))
        self.b = nnx.Param(jnp.zeros(4 * num_hiddens))

    def __call__(self, X):  # X: (batch_size, num_steps, num_inputs)
        def step(state, x):
            h, c = state
            i, f, c_tilde, o = jnp.split(
                x @ self.W_x[...] + h @ self.W_h[...] + self.b[...], 4, -1)
            c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(c_tilde)
            h = jax.nn.sigmoid(o) * jnp.tanh(c)
            return (h, c), h
        h = c = jnp.zeros((X.shape[0], self.num_hiddens))
        # lax.scan steps through the leading axis, so time goes first
        _, outputs = jax.lax.scan(step, (h, c), jnp.swapaxes(X, 0, 1))
        return jnp.swapaxes(outputs, 0, 1)  # (batch_size, num_steps, ...)
```

为了验证 `LSTMScratch` 算的递推与框架（framework）的 LSTM 层完全一致，我们把库里的权重复制进自己的类，并在一个随机批量（batch）上比较输出。

:begin_tab:`pytorch`
库里的层是融合（fused）的 `nn.LSTM`。
:end_tab:

:begin_tab:`jax`
库里的层是 `nnx.LSTMCell`。
:end_tab:

```{.python .input #lstm-implementation-2}
%%tab pytorch
lstm = nn.LSTM(16, 32, batch_first=True)  # Stacks its weights as i, f, c~, o
cell = LSTMScratch(16, 32)
with torch.no_grad():
    cell.W_x.copy_(lstm.weight_ih_l0.T)
    cell.W_h.copy_(lstm.weight_hh_l0.T)
    cell.b.copy_(lstm.bias_ih_l0 + lstm.bias_hh_l0)
X = torch.randn(4, 9, 16)  # (batch_size, num_steps, num_inputs)
print(f'max difference: {(cell(X) - lstm(X)[0]).abs().max():.1e}')
```

```{.python .input #lstm-implementation-2}
%%tab jax
lstm_cell = nnx.LSTMCell(16, 32, rngs=nnx.Rngs(0))  # A layer per gate
lstm = nnx.RNN(lstm_cell)
cell = LSTMScratch(16, 32, rngs=nnx.Rngs(1))
gates = [(lstm_cell.ii, lstm_cell.hi), (lstm_cell.if_, lstm_cell.hf),
         (lstm_cell.ig, lstm_cell.hg), (lstm_cell.io, lstm_cell.ho)]
cell.W_x[...] = jnp.concatenate([x.kernel[...] for x, _ in gates], 1)
cell.W_h[...] = jnp.concatenate([h.kernel[...] for _, h in gates], 1)
cell.b[...] = jnp.concatenate([h.bias[...] for _, h in gates])
X = jax.random.normal(jax.random.key(0), (4, 9, 16))
print(f'max difference: {jnp.abs(cell(X) - lstm(X)).max():.1e}')
```

输出一致到 float32 的舍入误差（$\sim 10^{-7}$），因此从这里起，我们改用更快的融合库层。

## 门控循环单元（Gated Recurrent Units）
:label:`sec_gru`

门控层真的需要两个状态向量、三个门吗？:citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` 的*门控循环单元*把记忆元和隐藏状态并成单个向量 $\mathbf{h}_t$，只由两个门来管（*重置门*（reset gate）$\mathbf{r}_t$ 和*更新门*（update gate）$\mathbf{z}_t$），在许多序列任务上仍与 LSTM 相当 :cite:`Chung.Gulcehre.Cho.ea.2014`：

$$
\mathbf{r}_t = \sigma(\mathbf{W}_\textrm{xr} \mathbf{x}_t +
\mathbf{W}_\textrm{hr} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{r}), \qquad
\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{xz} \mathbf{x}_t +
\mathbf{W}_\textrm{hz} \mathbf{h}_{t-1} + \mathbf{b}_\textrm{z}).
$$
:eqlabel:`gru_gates`

重置门决定有多少 $\mathbf{h}_{t-1}$ 进入所提出的*候选状态*：

$$
\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh} \mathbf{x}_t +
\mathbf{W}_\textrm{hh} (\mathbf{r}_t \odot \mathbf{h}_{t-1}) +
\mathbf{b}_\textrm{h}\big).
$$
:eqlabel:`gru_tilde_H`

更新门 $\mathbf{z}_t$ 再在旧状态和候选之间做凸组合（convex combination）：

$$
\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t)
\odot \tilde{\mathbf{h}}_t.
$$
:eqlabel:`gru_H`

:eqref:`gru_H` 就是门控求和 :eqref:`eq_lstm-gated-sum`，只是遗忘门和输入门耦合（coupled）在一起（$f_t = z_t$，$i_t = 1 - z_t$）。每个坐标都是 $[-1, 1]$ 里两个值的凸组合，所以 $\mathbf{h}_t$ 不用额外的输出 $\tanh$ 就落在 $[-1, 1]$ 里（:numref:`fig_gru_cell`）；一层 GRU 要 $6d^2$ 个循环/输入权重，一层 LSTM 要 $8d^2$。（融合的库 GRU 把 $\mathbf{r}_t$ 用在乘以 $\mathbf{W}_\textrm{hh}$ *之后*，于是所有循环矩阵乘积都能并成一次调用；见练习。）

![GRU 单元。重置门在候选 $\tilde{\mathbf{h}}_t$ 内部过滤前一个状态；更新门把旧状态和候选混合起来。](../img/mdl-modernrnn-gru-cell.svg)
:label:`fig_gru_cell`

## 训练门控网络（Training Gated Networks）
:label:`sec_gated-training`

### 延迟回忆（Delayed Recall）
:label:`subsec_delayed-recall`

门控方程*允许*长达几百步的记忆，可梯度下降（gradient descent）真的找得到它们吗？我们在合成的*延迟回忆*任务上直接测保持：序列以 8 个目标符号（0–7）之一开头，后面是从另外 8 个符号（8–15）里抽取的 $T - 1$ 个随机填充词元（filler token），模型必须在第 $T$ 步把开头那个符号分类出来（随机准确率（accuracy）$1/8 = 0.125$）。

```{.python .input #lstm-delayed-recall-1}
%%tab pytorch, jax
def delayed_recall(rng, batch_size, num_steps, num_symbols=8,  #@save
                   blank_fillers=False):
    """A symbol, then num_steps - 1 fillers; the target is the symbol."""
    Y = rng.integers(0, num_symbols, (batch_size, 1))  # One query, at the end
    X = rng.integers(num_symbols, 2 * num_symbols, (batch_size, num_steps))
    if blank_fillers:  # The same filler token at every step
        X[:] = num_symbols
    X[:, :1] = Y
    return X, Y

X, Y = delayed_recall(np.random.default_rng(0), 2, 6)
print(X, Y)
```

评估模型（`RecallModel`）把词元嵌入（embedding）到 32 维，过一个宽度为 64 的单循环层，并在最后一步接一个线性分类器（classifier）。本章里，所有线性层、卷积（convolution）层和循环层的权重矩阵，都用 LeCun 正态初始化（方差 $1 / n_\textrm{in}$），偏置为零（:numref:`sec_numerical_stability`）。

:begin_tab:`pytorch`
`init_lecun` 给线性、卷积和循环模块都放上 LeCun 正态权重和零偏置，`Recurrent` 则把 PyTorch 的循环模块包起来，使它只返回输出序列张量（tensor）。
:end_tab:

:begin_tab:`jax`
Flax 的线性层和循环输入投影默认已经是 LeCun 正态，循环权重（recurrent kernel）则默认是正交（orthogonal）矩阵；我们传入 `recurrent_kernel_init`，让那里也用 LeCun 正态。
:end_tab:

```{.python .input #lstm-delayed-recall-6}
%%tab pytorch
def init_lecun(module):  #@save
    """LeCun normal weights and zero biases for all linear, convolutional,
    and recurrent layers."""
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            fan_in = layer.weight[0].numel()  # Inputs of one output unit
            nn.init.normal_(layer.weight, std=fan_in ** -0.5)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.RNNBase):  # Input and recurrent matrices
            for name, param in layer.named_parameters():
                if name.startswith('weight'):
                    nn.init.normal_(param, std=param.shape[1] ** -0.5)
                else:
                    nn.init.zeros_(param)
    return module

class Recurrent(nn.Module):  #@save
    """A batch-first recurrent layer that returns only its outputs."""
    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, X):
        return self.rnn(X)[0]
```

我们比较六种循环配置，分成三对：

1. **普通循环神经网络：** 一个用 LeCun 正态循环权重（$\sigma = 1/\sqrt{64} = 1/8$），对照则把权重均匀取在 $[-1/8, 1/8]$ 上（方差是 LeCun 正态的 $1/3$）。
2. **默认的 LSTM 与 GRU：** 门偏置为零，因此所有门都从 $\sigma(0) = 1/2$ 附近起步（半衰期 1 步）。
3. **保持门（keep-gate）的 LSTM 与 GRU（`init_keep_gate`）：** LSTM 的遗忘门偏置和 GRU 的更新门偏置初始化为 $+5$（$\sigma(5) = 0.993$，半衰期 $\approx 100$ 步），LSTM 的输入门偏置设为 $-5$（$\sigma(-5) = 1 - \sigma(5) = 0.007$）。取 $b_\textrm{i} = -b_\textrm{f}$，就把 LSTM 记忆元的幅度限制在 $\sigma(-5)/(1 - \sigma(5)) = 1$，于是在长长的填充段上，输出的 $\tanh$ 不会饱和（saturation），与 GRU 内建的 $1 - \mathbf{z}_t$ 耦合一致（见 :citet:`Jozefowicz.Zaremba.Sutskever.2015`，以及 :citet:`Tallec.Ollivier.2018` 的*时序初始化*（chrono initialization））。

:begin_tab:`pytorch`
均匀对照与 PyTorch 默认的 `nn.RNN` 初始化一致。
:end_tab:

```{.python .input #lstm-delayed-recall-2}
%%tab pytorch
class RecallModel(nn.Module):  #@save
    """Embedding, a sequence layer, and a classifier at every position."""
    def __init__(self, layer, num_hiddens, vocab_size=16, num_inputs=32,
                 num_outputs=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, num_inputs)
        nn.init.normal_(self.embedding.weight, std=num_inputs ** -0.5)
        self.layer = layer
        self.head = init_lecun(nn.Linear(num_hiddens, num_outputs))

    def forward(self, X):  # Logits, (batch_size, num_steps, num_outputs)
        return self.head(self.layer(self.embedding(X)))

def init_keep_gate(rnn, bias=5.0):
    """Start an LSTM's forget gate, or a GRU's update gate, near one."""
    h = rnn.hidden_size
    with torch.no_grad():
        rnn.bias_ih_l0.zero_()  # Independent of the earlier initialization
        rnn.bias_hh_l0.zero_()
        rnn.bias_ih_l0[h:2 * h] = bias  # LSTM: i, f, c~, o; GRU: r, z, n
        if isinstance(rnn, nn.LSTM):
            rnn.bias_ih_l0[:h] = -bias  # Input gate near zero
    return rnn
```

```{.python .input #lstm-delayed-recall-2}
%%tab jax
class RecallModel(nnx.Module):  #@save
    """Embedding, a sequence layer, and a classifier at every position."""
    def __init__(self, layer, num_hiddens, vocab_size=16, num_inputs=32,
                 num_outputs=8, *, rngs):
        # d2l.Embed computes its gradient by a matrix product: no atomic adds
        # that wait on one another when a few filler tokens fill every row
        self.embedding = d2l.Embed(vocab_size, num_inputs, rngs=rngs,
            embedding_init=nnx.initializers.normal(num_inputs ** -0.5))
        self.layer = layer
        self.head = nnx.Linear(num_hiddens, num_outputs, rngs=rngs)

    def __call__(self, X):  # Logits, (batch_size, num_steps, num_outputs)
        return self.head(self.layer(self.embedding(X)))

def init_keep_gate(cell, bias=5.0):
    """Start an LSTM's forget gate, or a GRU's update gate, near one."""
    if isinstance(cell, nnx.LSTMCell):
        cell.hf.bias[...] = jnp.full_like(cell.hf.bias[...], bias)
        cell.hi.bias[...] = jnp.full_like(cell.hi.bias[...], -bias)  # Input
    else:  # GRUCell: input biases ordered r, z, n
        h = cell.dense_i.bias.shape[0] // 3
        cell.dense_i.bias[...] = cell.dense_i.bias[...].at[h:2 * h].set(bias)
    return cell
```

注意，简单的算术对默认的零偏置门控网络预言了什么：每个门都从 $1/2$ 起步时，第 $1$ 步与第 $T$ 步之间的直接路径，在两个方向上都衰减 $2^{-(T-1)}$——$T = 20$ 时大约 $10^{-6}$（float32 里仍分得清），$T = 50$ 时则是 $10^{-15}$。第 $T$ 步的状态把该符号的贡献加到最近几步的 $O(1)$ 贡献上，因此任何低于 float32 约 $10^{-7}$ 相对精度的量，在读出（readout）看见它之前就被舍入掉了；回到该符号嵌入的梯度也同样小。所以我们预期，默认的 LSTM/GRU 在 $T = 20$ 成功、到 $T = 50$ 失败，而保持门的变体应当在直到 $T = 200$ 的所有延迟上都成功。

我们把训练用的辅助函数 `train_queries`、`query_accuracy` 和 `train_delayed_recall` 存下来，本章后面所有合成回忆任务都复用它们。

```{.python .input #lstm-delayed-recall-4}
%%tab pytorch
def train_queries(model, batch, num_steps, optimizer,  #@save
                  scheduler=None):
    """Train on fresh batches; the queries are the last Y.shape[1] steps."""
    device = next(model.parameters()).device
    for step in range(num_steps):
        X, Y = (torch.as_tensor(A, device=device) for A in batch(step))
        logits = model(X)[:, -Y.shape[1]:]  # Predictions at the queries
        loss = F.cross_entropy(logits.flatten(0, 1), Y.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

def query_accuracy(model, X, Y):  #@save
    """Fraction of queries answered correctly."""
    device = next(model.parameters()).device
    X, Y = (torch.as_tensor(A, device=device) for A in (X, Y))
    with torch.inference_mode():
        return (model(X)[:, -Y.shape[1]:].argmax(-1) == Y).float().mean()

def train_delayed_recall(model, num_steps, blank_fillers=False):  #@save
    """Train with Adam at rate 0.003 on 1,500 fresh batches of 128 sequences
    of delayed recall; return the accuracy on 2,048 new sequences."""
    task = lambda rng, n: delayed_recall(rng, n, num_steps,
                                         blank_fillers=blank_fillers)
    rng = np.random.default_rng(0)
    model.to(d2l.try_gpu())
    train_queries(model, lambda step: task(rng, 128), 1500,
                  torch.optim.Adam(model.parameters(), lr=3e-3))
    return float(query_accuracy(model, *task(np.random.default_rng(1), 2048)))
```

```{.python .input #lstm-delayed-recall-4}
%%tab jax
@nnx.jit  #@save
def query_step(model, optimizer, X, Y):
    """One optimizer step on the cross-entropy at the last Y.shape[1] steps."""
    def loss_fn(model):
        logits = model(X)[:, -Y.shape[1]:]  # Predictions at the queries
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, Y).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_queries(model, batch, num_steps, optimizer):  #@save
    """Train on fresh batches; the queries are the last Y.shape[1] steps."""
    step = nnx.cached_partial(query_step, model, optimizer)  # Compile once
    for i in range(num_steps):
        step(*batch(i))

@nnx.jit  #@save
def query_accuracy(model, X, Y):
    """Fraction of queries answered correctly."""
    return (model(X)[:, -Y.shape[1]:].argmax(-1) == Y).mean()

def train_delayed_recall(model, num_steps, blank_fillers=False):  #@save
    """Train with Adam at rate 0.003 on 1,500 fresh batches of 128 sequences
    of delayed recall; return the accuracy on 2,048 new sequences."""
    task = lambda rng, n: delayed_recall(rng, n, num_steps,
                                         blank_fillers=blank_fillers)
    rng = np.random.default_rng(0)
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(3e-3)), wrt=nnx.Param)
    train_queries(model, lambda step: task(rng, 128), 1500, optimizer)
    return float(query_accuracy(model, *task(np.random.default_rng(1), 2048)))
```

训练之前，再看一看两个 $64 \times 64$ 普通循环神经网络初始化的谱半径和最大奇异值：

```{.python .input #lstm-delayed-recall-8}
%%tab pytorch, jax
rng, n = np.random.default_rng(0), 64  # n hidden units
for name, W in (('LeCun normal', rng.normal(0, n ** -0.5, (n, n))),
                ('default scale', rng.uniform(-n ** -0.5, n ** -0.5, (n, n)))):
    print(f'{name:>13}: spectral radius {np.abs(np.linalg.eigvals(W)).max():.2f},'
          f' largest singular value {np.linalg.norm(W, 2):.2f}')
```

LeCun 正态矩阵的谱半径是 $1.02$（正好落在 $\rho \approx 1$ 的临界上：状态很小时，沿主特征模态（eigenmode）既不消失也不爆炸），均匀的默认尺度矩阵谱半径是 $0.62$（每步把状态缩到 $\sim 0.6$ 倍）。现在我们对全部六个模型，在延迟 $T \in \{20, 50, 100, 200\}$ 上各训练两个随机种子（seed）。

```{.python .input #lstm-delayed-recall-5}
%%tab pytorch
def recurrent(layer, keep_gate=False):
    """A batch-first layer, 32 inputs to 64 hidden units, LeCun-initialized."""
    layer = init_lecun(layer(32, 64, batch_first=True))
    return init_keep_gate(layer) if keep_gate else layer

def rnn_default_scale():  # The recurrent matrix as nn.RNN draws it
    rnn = recurrent(nn.RNN)
    nn.init.uniform_(rnn.weight_hh_l0, -64 ** -0.5, 64 ** -0.5)
    return rnn

layers = {'RNN': lambda: recurrent(nn.RNN),
          'RNN, default scale': rnn_default_scale,
          'LSTM': lambda: recurrent(nn.LSTM), 'GRU': lambda: recurrent(nn.GRU),
          'LSTM, keep gate': lambda: recurrent(nn.LSTM, keep_gate=True),
          'GRU, keep gate': lambda: recurrent(nn.GRU, keep_gate=True)}
delays = [20, 50, 100, 200]
print(' ' * 18, ' '.join(f'{T:>9d}' for T in delays))
for name, layer in layers.items():
    runs = [[train_delayed_recall(RecallModel(Recurrent(layer()), 64), T)
             for _ in range(2)] for T in delays]
    print(f'{name:18s}', ' '.join(f'{a:.2f}/{b:.2f}' for a, b in runs))
```

```{.python .input #lstm-delayed-recall-5}
%%tab jax
lecun = {'recurrent_kernel_init': nnx.initializers.lecun_normal()}
default = {'recurrent_kernel_init': nnx.initializers.variance_scaling(
    1 / 3, 'fan_in', 'uniform')}  # Uniform on [-1/8, 1/8]
cells = {'RNN': lambda rngs: nnx.SimpleCell(32, 64, rngs=rngs, **lecun),
         'RNN, default scale':
             lambda rngs: nnx.SimpleCell(32, 64, rngs=rngs, **default),
         'LSTM': lambda rngs: nnx.LSTMCell(32, 64, rngs=rngs, **lecun),
         'GRU': lambda rngs: nnx.GRUCell(32, 64, rngs=rngs, **lecun),
         'LSTM, keep gate': lambda rngs: init_keep_gate(
             nnx.LSTMCell(32, 64, rngs=rngs, **lecun)),
         'GRU, keep gate': lambda rngs: init_keep_gate(
             nnx.GRUCell(32, 64, rngs=rngs, **lecun))}

def recall_model(cell):  # Fresh random weights for every model
    rngs = nnx.Rngs(d2l.get_key())
    return RecallModel(nnx.RNN(cell(rngs), unroll=8), 64, rngs=rngs)

delays = [20, 50, 100, 200]
print(' ' * 18, ' '.join(f'{T:>9d}' for T in delays))
for name, cell in cells.items():
    runs = [[train_delayed_recall(recall_model(cell), T) for _ in range(2)]
            for T in delays]
    print(f'{name:18s}', ' '.join(f'{a:.2f}/{b:.2f}' for a, b in runs))
```

结果在 GRU 上、以及在每一个 $T \ge 50$ 的延迟上证实了上述分析，并在 LSTM 上把它修正了：

- **默认对上保持门的 LSTM 与 GRU：** 门偏置为零时，GRU 在 $T = 20$ 成功，两种单元在 $T \ge 50$ 都掉到随机水平（$0.12$）。默认的 LSTM 在 $T = 20$ 就已经不可靠，而算术预言的是成功。那个估计只数了遗忘门。我们没有把原因分离出来，但较可能的是：LSTM 里的符号还必须经过半开的输入门进入记忆元，再经过半开的输出门和一层 $\tanh$ 离开，这把 $T = 20$ 放在训练还能挽回的边缘。加上 `init_keep_gate` 之后，两者在直到 $T = 200$ 的每一个延迟、每一次运行上都达到 $1.00$ 的准确率。
- **临界对上收缩的普通循环神经网络：** LeCun 正态循环神经网络以谱半径 $\rho \approx 1$ 起步，有些种子能把符号带得惊人地远（甚至到 $T = 100$），可是跨种子并不稳；$\rho \approx 0.62$ 的默认尺度循环神经网络直到 $T = 50$ 都时好时坏，从 $T = 100$ 起每个种子都失败。偏置初始化得当的门，把时好时坏的谱保持，变成可靠的、逐单元的记忆控制。

### 文本上的门控网络（Gated Networks on Text）
:label:`subsec_deep-rnn`

在 :numref:`subsec_gpt-rnn-baseline` 里，一个又宽、又只有一层的普通循环神经网络，在上下文（context）的前几个字节之后就落后于多块的 GPT，而且再也没有追上来。为了在同等条件下比较序列混合器（sequence mixer），而不把循环和残差（residual）深度、逐位置的多层感知机（multilayer perceptron, MLP）搅在一起，我们把本章的每一种混合器放进同一个前置归一化（pre-norm）残差骨干（backbone）`SeqLM`，与 :numref:`sec_transformer-block` 一致：词元嵌入，一叠块，每块先做 `H = H + mixer(norm(H))`，再做一个两层 GELU 多层感知机 `H = H + mlp(H)`，最后是层归一化（layer normalization）和线性输出头（:numref:`fig_seqlm_backbone`）。

![共用的骨干 `SeqLM`。一个块先把混合器的输出、再把多层感知机的输出加进残差流（residual stream），各自都在自己的层归一化之后。从本章的一个模型到下一个，变的只有混合器；这些语言模型（language model）叠 $L = 4$ 个块。](../img/mdl-modernrnn-seqlm-backbone.svg)
:label:`fig_seqlm_backbone`

```{.python .input #lstm-deep-recurrent-networks-1}
%%tab pytorch
class SeqLM(nn.Module):  #@save
    """A language model of residual blocks: a sequence mixer, then an MLP."""
    def __init__(self, vocab_size, num_hiddens, mixers):
        super().__init__()
        d = num_hiddens
        self.embedding = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.embedding.weight, std=d ** -0.5)  # Unit length
        self.mixers = nn.ModuleList(mixers)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in mixers])
        self.mlps = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
            nn.Linear(4 * d, d)) for _ in mixers])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
        for module in (self.mlps, self.head):  # Mixers initialize themselves
            init_lecun(module)

    def forward(self, X):
        H = self.embedding(X)  # (batch_size, num_steps, num_hiddens)
        for norm, mixer, mlp in zip(self.norms, self.mixers, self.mlps):
            H = H + mixer(norm(H))
            H = H + mlp(H)
        return self.head(self.norm(H))  # (batch_size, num_steps, vocab_size)
```

```{.python .input #lstm-deep-recurrent-networks-1}
%%tab jax
class SeqLM(nnx.Module):  #@save
    """A language model of residual blocks: a sequence mixer, then an MLP."""
    def __init__(self, vocab_size, num_hiddens, mixers, *, rngs):
        d = num_hiddens
        self.embedding = d2l.Embed(vocab_size, d, rngs=rngs,  # Unit length
            embedding_init=nnx.initializers.normal(d ** -0.5))
        self.mixers = nnx.List(mixers)
        norm = lambda: nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)
        self.norms = nnx.List([norm() for _ in mixers])
        self.mlps = nnx.List([nnx.Sequential(
            norm(), nnx.Linear(d, 4 * d, rngs=rngs),
            lambda x: nnx.gelu(x, approximate=False),  # Exact GELU
            nnx.Linear(4 * d, d, rngs=rngs)) for _ in mixers])
        self.norm = norm()
        self.head = nnx.Linear(d, vocab_size, rngs=rngs)

    def __call__(self, X):
        H = self.embedding(X)  # (batch_size, num_steps, num_hiddens)
        for norm, mixer, mlp in zip(self.norms, self.mixers, self.mlps):
            H = H + mixer(norm(H))
            H = H + mlp(H)
        return self.head(self.norm(H))  # (batch_size, num_steps, vocab_size)
```

`SeqLM` 里的注意力（attention）基线（baseline）是 `AttentionMixer`。它把带旋转位置编码（rotary position embedding, RoPE）的因果（causal）多头注意力（multi-head attention）包成序列混合器（:numref:`sec_gpt`，:numref:`sec_positional-information`），用 LeCun 正态初始化，并可以在 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ 上先做逐通道（depthwise）的因果卷积（后文 :numref:`sec_hybrids` 会用到）。

```{.python .input #lstm-gated-networks-on-text-1}
%%tab pytorch
class AttentionMixer(d2l.CausalAttention):  #@save
    """Causal multi-head attention, with rotary positions unless rope is
    False, as a sequence mixer; with conv_width, a causal convolution per
    channel first mixes each query, key, and value with those of the
    previous steps."""
    def __init__(self, num_hiddens, num_heads, conv_width=None, rope=True):
        super().__init__(num_hiddens, num_heads, rope=rope)
        d = 3 * num_hiddens  # Channels of q, k, and v; one filter each
        self.conv = None if conv_width is None else nn.Conv1d(
            d, d, conv_width, groups=d, padding=conv_width - 1)
        init_lecun(self)  # Like every mixer of the chapter

    def qkv(self, X, offset=0, tables=None):
        B, T, _ = X.shape
        QKV = self.W_qkv(X)
        if self.conv is not None:  # Causal: drop the last conv_width - 1 steps
            QKV = self.conv(QKV.mT)[..., :T].mT
        q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
                   for u in QKV.chunk(3, -1))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v  # Each (batch_size, num_heads, num_steps, head width)
```

```{.python .input #lstm-gated-networks-on-text-1}
%%tab jax
class AttentionMixer(d2l.CausalAttention):  #@save
    """Causal multi-head attention, with rotary positions unless rope is
    False, as a sequence mixer; with conv_width, a causal convolution per
    channel first mixes each query, key, and value with those of the
    previous steps."""
    def __init__(self, num_hiddens, num_heads, conv_width=None, rope=True,
                 *, rngs):
        super().__init__(num_hiddens, num_heads, rope=rope, rngs=rngs)
        lecun = nnx.initializers.lecun_normal()
        for layer in (self.W_qkv, self.W_o):  # Like every mixer of the chapter
            layer.kernel[...] = lecun(rngs.params(), layer.kernel.shape)
        d = 3 * num_hiddens  # Channels of q, k, and v; one filter each
        self.conv = None if conv_width is None else nnx.Conv(
            d, d, (conv_width,), feature_group_count=d,
            padding=((conv_width - 1, 0),), rngs=rngs)

    def qkv(self, X, offset=0, tables=None):
        B, T, _ = X.shape
        QKV = self.W_qkv(X)
        if self.conv is not None:  # Causal: padded on the left only
            QKV = self.conv(QKV)
        q, k, v = (u.reshape(B, T, self.num_heads, -1).swapaxes(1, 2)
                   for u in jnp.split(QKV, 3, -1))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v  # Each (batch_size, num_heads, num_steps, head width)
```

我们还存下三个本章共用的评估辅助函数。首先，`loss_by_position` 计算上下文窗口每个位置上、以奈特（nat）计的平均验证（validation）交叉熵（cross-entropy）：

```{.python .input #lstm-gated-networks-on-text-2}
%%tab pytorch
@torch.inference_mode()  #@save
def loss_by_position(model, data):
    """Mean validation loss in nats at each position of the window."""
    device = next(model.parameters()).device
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        logits = model(X.to(device))  # (batch, T, V)
        total += F.cross_entropy(logits.transpose(1, 2), Y.to(device),
                                 reduction='none').sum(0)
        count += len(X)
    return (total / count).tolist()
```

```{.python .input #lstm-gated-networks-on-text-2}
%%tab jax
@nnx.jit  #@save
def position_loss_sum(model, X, Y):
    """Loss in nats at each position, summed over the batch."""
    return optax.softmax_cross_entropy_with_integer_labels(model(X), Y).sum(0)

def loss_by_position(model, data):  #@save
    """Mean validation loss in nats at each position of the window."""
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        total += position_loss_sum(model, jnp.asarray(X), jnp.asarray(Y))
        count += len(X)
    return (total / count).tolist()
```

其次，`train_text` 用 AdamW 训练 1,000 步（100 步预热（warmup）到 $2 \times 10^{-3}$，接着余弦衰减（cosine decay）），`text_table` 则对每种配置跑两个随机种子，报告参数（parameter）个数、总体验证损失（loss），以及窗口位置区间（`0-15`、`16-63`、`64-127`）上的验证损失，还有每步的毫秒数：

```{.python .input #lstm-gated-networks-on-text-3}
%%tab pytorch, jax
def train_text(model, data, lr=2e-3, num_steps=1000):  #@save
    """Train a language model with LMOptimizer; return its validation loss
    in nats at each position and its milliseconds per training step."""
    optimizer = d2l.LMOptimizer(model, lr=lr, num_steps=num_steps, warmup=100)
    # One untimed call of 50 steps warms up (JAX compiles), the rest is timed
    bench = d2l.Benchmark(lambda: d2l.train_steps(model, data, optimizer, 50),
                          warmup=1, repeats=num_steps // 50 - 1)
    return loss_by_position(model, data), 1000 * bench.time / 50

def text_table(make_model, arms, data, num_runs=2, num_steps=1000):  #@save
    """Train num_runs fresh models make_model(*args) for each arm (a name
    and its args) for num_steps steps; print the parameters, the validation loss of every run,
    its losses at early, middle, and late positions of the window, and the
    milliseconds per step. Return the trained models of each arm."""
    T = data.num_steps
    bands = [(0, T // 8), (T // 8, T // 2), (T // 2, T)]
    width = max(len(name) for name in arms)
    header = ['validation'] + [f'{a}-{b - 1}' for a, b in bands]
    print(' ' * (width + 12), *(f'{h:>11}' for h in header), '  ms/step')
    trained = {}
    for name, args in arms.items():
        models = [make_model(*args) for _ in range(num_runs)]
        runs = [train_text(model, data, num_steps=num_steps)  # (losses, ms)
                for model in models]
        columns = [[np.mean(loss) for loss, _ in runs]] + [
            [np.mean(loss[a:b]) for loss, _ in runs] for a, b in bands]
        print(f'{name:{width}s} {d2l.num_params(models[0]):11,d}',
              *('/'.join(f'{v:.3f}' for v in column) for column in columns),
              '/'.join(f'{ms:.0f}' for _, ms in runs))
        trained[name] = models
    return trained
```

现在我们在字节级 WikiText-103（`d2l.WikiText103`，窗口 128 字节，批量大小 64）上，给循环混合器和注意力混合器做基准：

```{.python .input #lstm-gated-networks-on-text-4}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

每个 `text_model` 在宽度 $d = 256$ 上叠 4 个残差块，比较普通 `RNN`、`LSTM`、`GRU` 和 8 头因果 `attention`，外加一个参数量对齐的普通循环神经网络，加宽到 $d = 302$（$3.81\textrm{M}$ 个参数，与那一叠 GRU 相当）：

```{.python .input #lstm-gated-networks-on-text-5}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

rnn = lambda d: Recurrent(init_lecun(nn.RNN(d, d, batch_first=True)))
lstm = lambda d: Recurrent(init_lecun(nn.LSTM(d, d, batch_first=True)))
gru = lambda d: Recurrent(init_lecun(nn.GRU(d, d, batch_first=True)))
attention = lambda d: AttentionMixer(d, num_heads=8)
arms = {'RNN': (rnn, 256), 'LSTM': (lstm, 256), 'GRU': (gru, 256),
        'attention': (attention, 256),
        'RNN, d=302': (rnn, 302)}  # As many parameters as the GRU
```

```{.python .input #lstm-gated-networks-on-text-5}
%%tab jax
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    rngs = nnx.Rngs(d2l.get_key())
    return SeqLM(256, d, [mixer(d, rngs) for _ in range(4)], rngs=rngs)

rnn = lambda d, rngs: nnx.RNN(nnx.SimpleCell(d, d, rngs=rngs, **lecun),
                              unroll=8)
lstm = lambda d, rngs: nnx.RNN(nnx.LSTMCell(d, d, rngs=rngs, **lecun),
                               unroll=8)
gru = lambda d, rngs: nnx.RNN(nnx.GRUCell(d, d, rngs=rngs, **lecun),
                              unroll=8)
attention = lambda d, rngs: AttentionMixer(d, num_heads=8, rngs=rngs)
arms = {'RNN': (rnn, 256), 'LSTM': (lstm, 256), 'GRU': (gru, 256),
        'attention': (attention, 256),
        'RNN, d=302': (rnn, 302)}  # As many parameters as the GRU
```

调用 `text_table`，每种配置训练两次，并排印出比较：

```{.python .input #lstm-gated-networks-on-text-6}
%%tab pytorch, jax
trained = text_table(text_model, arms, data)
```

表里有三点特别醒目：

1. **残差堆叠加门控：** 只是把 4 个较窄的 $\tanh$ 循环神经网络层放进前置归一化残差加多层感知机的骨干，就达到约 $1.35$ 奈特/字节——已经与 :numref:`sec_gpt` 那个 6 块的 SwiGLU GPT 相当。把普通循环神经网络混合器换成 LSTM 或 GRU，验证损失再降 $0.05$ 奈特/字节（到约 $1.30$）；把普通循环神经网络加宽到与 GRU 的参数量相当（`RNN, d=302`），这个差距只能补上不到三分之一（约 $1.33$）。
2. **短上下文用得怎样：** 在这 1,000 步、128 字节的设定里，所有模型的损失都从区间 `0-15` 到 `16-63` 急剧下降，过了第 16 个字节，变化不到 $0.005$。这里门之所以领先，是因为它们把短程的字节上下文管得更有效，而不是因为带上了 100 步的记忆；注意力那一叠（约 $1.38$）在这个不大的训练预算下，前 16 个字节里就已经落后于循环混合器。
3. **每步的代价：** 尽管库里的循环是融合的，LSTM 和 GRU 每个训练步仍比普通循环神经网络慢 $1.4\times$–$3\times$。原因是每一步里面的工作：普通循环神经网络算一次乘积，它们要算三到四个门的乘积。并不是顺序求值本身——普通循环神经网络同样要等上一步的隐藏状态 $\mathbf{h}_{t-1}$。到 128 步，这种依赖还不是主导的代价，所以这张表看不出来。:numref:`subsec_linear-recurrence-cost` 的长度扫描把它单独隔开：那里 GRU 的每步时间，在 512 个词元和 16,384 个词元之间增长超过十五倍。

## 小结

在普通循环网络里，信号和梯度要穿过一串单步雅可比矩阵的乘积，这串乘积由一个共享的矩阵 $\mathbf{W}_\textrm{hh}$ 支配；只有它的谱半径靠近 $1$，信号才能在长视界上留下来。门控循环网络添上一条逐元素的加性记忆路径 $c_t = f_t c_{t-1} + i_t \tilde{c}_t$，由学到的 sigmoid 门来控制。LSTM 把内部记忆元 $\mathbf{c}_t$（由输入门、遗忘门和输出门把守）和露在外面的状态 $\mathbf{h}_t$ 分开；GRU 则把遗忘门和输入门耦在一起（$1 - \mathbf{z}_t$），并用重置门 $\mathbf{r}_t$ 在单个状态向量上过滤循环状态。在合成的延迟回忆上，把遗忘门或更新门初始化到 $1$ 附近（`init_keep_gate`）是决定性的：它把 $T \ge 50$ 时的随机准确率，变成 $T = 200$ 时的 $100\%$ 回忆。在残差骨干 `SeqLM` 里的字节级 WikiText-103 上，LSTM 和 GRU 混合器比等宽的、以及参数量对齐的普通循环神经网络都低 $0.03$–$0.05$ 奈特/字节；可门的内部仍依赖 $\mathbf{h}_{t-1}$，训练时还是得走 $T$ 个顺序的步。

## 练习

1. **保住一个值。** 设第 $s$ 步的字符决定很后面第 $t$ 步的预测，并且要由一个 LSTM 单元把它从 $s$ 带到 $t$。
    1. 写出该单元在 :eqref:`lstm_gates` 里的每个门，在第 $s$ 步、在严格介于 $s$ 和 $t$ 之间的那些步、以及在第 $t$ 步，各应取什么值。再对一个 GRU 单元在 :eqref:`gru_H` 里的更新门做同样的事。
    1. sigmoid 门永远到不了 1。设遗忘门的预激活（pre-activation）停在常数 $b$，于是它每一步的值都是 $\sigma(b)$。沿直接路径，存着的值走过 $k$ 步还剩多大比例？要让 $90\%$ 的值走过 1,000 步，$b$ 得有多大？
    1. 证明：遗忘门偏置取 $\log(T - 1)$，且权重为零时，初始遗忘门是 $1 - 1/T$，因此 $T$ 很大时，存着的值在 $T$ 步里大约衰减一个因子 $e$。:citet:`Tallec.Ollivier.2018` 的*时序初始化*把每个单元的遗忘门偏置取成 $\log u$，$u$ 在 $[1, T_\textrm{max} - 1]$ 上均匀，并令 $\mathbf{b}_\textrm{i} = -\mathbf{b}_\textrm{f}$。证明权重为零时这就给出 $\mathbf{f}_t + \mathbf{i}_t = 1$，并把得到的记忆元更新与 :eqref:`gru_H` 比较。

1. **输出上的压缩。** 输入节点 $\tilde{\mathbf{c}}_t$ 已经被一个 $\tanh$ 压扁，可 :eqref:`lstm_update` 在输出门之前，又对 $\mathbf{c}_t$ 套了一次 $\tanh$。
    1. 从 $\mathbf{c}_0 = \mathbf{0}$ 出发，证明 $\mathbf{c}_t$ 每一个分量的绝对值都小于 $t$。再证明：若每个遗忘门的值至多是 $f_\textrm{max} < 1$，每个输入门的值至多是 $i_\textrm{max}$，则不论 $t$ 多大，每个分量的绝对值都低于 $i_\textrm{max} / (1 - f_\textrm{max})$。
    1. 设输出改成 $\mathbf{h}_t = \mathbf{o}_t \odot \mathbf{c}_t$。积累了很多步之后，下一步各门的预激活会怎样？穿过这些门的梯度又会怎样？

1. **重置放在乘积前面，还是后面。** 深度学习（deep learning）框架里那些融合的 GRU 层，把重置门用在循环矩阵乘积之后。除了偏置项放在哪里，它们算出的候选是
    $$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_\textrm{xh} \mathbf{x}_t + \mathbf{r}_t \odot (\mathbf{W}_\textrm{hh} \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h})$$
    用来代替 :eqref:`gru_tilde_H`。
    1. 证明：两个候选对每一个 $\mathbf{r}_t$ 和每一个 $\mathbf{h}_{t-1}$ 都一致，当且仅当 $\mathbf{W}_\textrm{hh}$ 是对角的（diagonal）。对一般的 $\mathbf{W}_\textrm{hh}$，重置门取哪些值时它们仍然一致？
    1. 所有步的输入乘积 $\mathbf{W}_{\textrm{x}\cdot} \mathbf{x}_t$，都可以在递推开始之前作为一次大的乘积算完。候选的两种写法下，每一步必须挨个做完的、涉及前一状态的矩阵乘积有几次？融合的 GRU 计算核（kernel）为什么采用上面这种写法？

:begin_tab:`pytorch`
4. [code] **从零实现 GRU。** 改 `LSTMScratch`，写成类 `GRUScratch`：三个头，遵循 :eqref:`gru_gates` 与 :eqref:`gru_tilde_H`，更新用 :eqref:`gru_H`，状态里只有 $\mathbf{h}_t$。
    1. 像我们对 LSTM 所做的那样，把库里 GRU 层的权重复制进你的层，并比较输出。二者不会一致。用上一题，改你这一层的一行，使它们一致。（还要把 `bias_hh_l0` 的最后三分之一——候选的那份循环偏置——当作重置门内部单独的一个向量留着，或者在复制之前把它置零。）
    1. 令 $\mathbf{r}_t = \mathbf{1}$，从而去掉重置门；在另一层里令 $\mathbf{z}_t = \mathbf{0}$，从而去掉更新门。训练之前，根据 :eqref:`gru_H` 预言哪一种去掉对延迟回忆伤害更大。然后跑 :numref:`subsec_delayed-recall` 的实验，核对你的预言。
:end_tab:

:begin_tab:`jax`
4. [code] **从零实现 GRU。** 改 `LSTMScratch`，写成类 `GRUScratch`：三个头，遵循 :eqref:`gru_gates` 与 :eqref:`gru_tilde_H`，更新用 :eqref:`gru_H`，状态里只有 $\mathbf{h}_t$。
    1. 像我们对 LSTM 所做的那样，把库里 GRU 层的权重复制进你的层，并比较输出。二者不会一致。用上一题，改你这一层的一行，使它们一致。
    1. 令 $\mathbf{r}_t = \mathbf{1}$，从而去掉重置门；在另一层里令 $\mathbf{z}_t = \mathbf{0}$，从而去掉更新门。训练之前，根据 :eqref:`gru_H` 预言哪一种去掉对延迟回忆伤害更大。然后跑 :numref:`subsec_delayed-recall` 的实验，核对你的预言。
:end_tab:

5. [code] **记忆元的其他路径。** ● 考虑只有一个输入、一个隐藏单元（hidden unit）的 LSTM，于是 :eqref:`lstm_gates` 和 :eqref:`lstm_update` 里的每个量都是标量。把遗忘门、输入门和输入节点的循环权重记作 $w_\textrm{hf}$、$w_\textrm{hi}$ 和 $w_\textrm{hc}$。
    1. 输出门 $o_{t-1}$ 依赖 $h_{t-2}$，而不依赖 $c_{t-1}$。利用 $h_{t-1} = o_{t-1} \tanh(c_{t-1})$，推导全导数 $\textrm{d}c_t / \textrm{d}c_{t-1}$。把它写成直接路径上的值 $f_t$ 加上一项修正，并把这项修正分成来自第 $t$ 步的一部分，以及导数 $\textrm{d}h_{t-1} / \textrm{d}c_{t-1}$。
    1. 门、$\tilde{c}_t$ 和 $c_{t-1}$ 取哪些值时，这项修正为零？记忆元正存着一个值的时候，这些条件里有哪些是网络可以通过自己的门来设定的？
    1. 在一个它能够成功的延迟上，用延迟回忆训练 LSTM。对一条测试序列，用自动微分（automatic differentiation），对每一个 $k$ 计算损失关于记忆元 $\mathbf{c}_{T-k}$ 的梯度范数。再把它和只沿直接路径传来的梯度比较：后者把 $\mathbf{c}_T$ 处的梯度，逐元素乘上最近 $k$ 步遗忘门取值的乘积。两条曲线在哪里分开？哪一条更大？

1. [code] **双向泄漏。** ● 循环层也可以倒着读序列。*双向*（bidirectional）网络 :cite:`Schuster.Paliwal.1997` 让第二层从最后一步跑到第一步，再把两层的输出拼接起来，于是每个位置的表示都依赖整条序列。只要整个输入都已经给齐，这就有用，比如给一句里的词做标注，或为了翻译去编码一个句子。语言模型则是另一回事。
    1. 做一个双向混合器：让第二个 LSTM 在反转后的序列上跑，把它的输出再反转回来，与前向 LSTM 的输出拼接，并把结果投影回宽度 $d$。用这样的混合器替换 :numref:`subsec_deep-rnn` 里的 LSTM，用 `train_text` 训练 `SeqLM`，把它的验证损失和只向前的模型比较。解释你得到的数：反向层在位置 $t$ 读到的是哪个输入？生成的时候，后面的字节还不存在，这个模型又能做什么？
    1. 一个不泄漏的双向预测器在预测字节 $x_t$ 时，把第 $t-1$ 步之后的前向状态，和第 $t+1$ 步之后的反向状态合在一起，于是它建模的是：给定窗口里其余所有字节时，$x_t$ 的概率。用一条只有两个二元词元的序列说明，这些条件概率对 $t$ 的乘积，在全部序列上加起来不必等于 1。若用这个乘积给整条序列打分，或者报告困惑度（perplexity），这意味着什么？

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1057)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18016)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.1]{.kicker}

门控循环网络：LSTM 与 GRU（Gated Recurrent Networks: LSTM and GRU）<br>**梯度消失 · sigmoid 衰减门 · 记忆元 · 门偏置的初始化 · 残差序列混合器**
:::
:::

::: {.slide title="为什么普通循环神经网络留不住长程的语法上下文（Why Plain RNNs Lose Long-Range Grammatical Context）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}_t = \tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{b}_\textrm{h})$$

- **整份状态都被覆写：** 每一步都把 $\mathbf{h}_{t-1}$ 乘上 $\mathbf{W}_\textrm{hh}$，再通过 $\tanh$ 压扁。
- **信号按几何级数衰减：** $w = 0.9$ 时，扰动在 $30$ 步上缩到 $0.9^{30} \approx 4\%$，在 $100$ 步上缩到 $0.9^{100} \approx 0.003\%$。
:::

::: {.col .fig}
@fig:ch12-mrnn-grammar-decay
:::
:::
:::

::: {.slide title="雅可比乘积，以及谱半径的临界（Jacobian Products and the Spectral Radius Borderline）"}
[梯度消失与梯度爆炸]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-k}} = \prod_{s=t-k+1}^{t} \textrm{diag}(1 - \mathbf{h}_s^2)\,\mathbf{W}_\textrm{hh}$$

- **收缩与扩张：** 由于 $|1 - h_s^2| \le 1$，幂按 $\rho^k$ 缩放（$\rho = \max_i |\lambda_i(\mathbf{W}_\textrm{hh})|$）——$\rho < 1$ 时消失，$\rho > 1$ 时爆炸。
- **失败并不对称：** 裁剪能封住爆炸，却救不回已经下溢（underflow）的长滞后梯度。
:::

::: {.col .fig}
@fig:ch12-mrnn-jacobian-chain
:::
:::
:::

::: {.slide title="从无界的累计和，到学到的衰减门（From Unbounded Running Sums to Learned Decay Gates）"}
[门控原理]{.kicker}

::: {.cols .vc}
::: {.col}
$$c_t = f_t\, c_{t-1} + i_t\, \tilde{c}_t, \qquad \tau_{1/2} = \frac{\ln 2}{\ln(1/f)}$$

- **逐元素的梯度高速通道：** 沿直接的记忆轨道，$\partial c_t / \partial c_{t-k} = \prod_{s=t-k+1}^t f_s \le 1$，中间没有 $\mathbf{W}_\textrm{hh}$ 的矩阵乘积。
- **视界可以调：** 把 $f_t$ 保持在约 $0.99$–$0.999$，记忆的半衰期就从 $1$ 步拉到 $69$–$693$ 步。
:::

::: {.col .fig}
@fig:ch12-mrnn-gate-halflife
:::
:::
:::

::: {.slide title="长短期记忆（LSTM）的架构（The Long Short-Term Memory (LSTM) Architecture）"}
[LSTM 的机制]{.kicker}

LSTM（Hochreiter 与 Schmidhuber，1997；Gers 等人，2000）维持一个内部**记忆元** $\mathbf{c}_t \in \mathbb{R}^d$，以及一个露在外面的**隐藏状态** $\mathbf{h}_t \in \mathbb{R}^d$：

::: {.cols .vc}
::: {.col}
- **三个落在 $(0, 1)^d$ 里的 sigmoid 门：** 输入门 $\mathbf{i}_t$、遗忘门 $\mathbf{f}_t$ 和输出门 $\mathbf{o}_t$，各自计算 $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$。
- **候选输入节点：** $\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_\textrm{xc}\mathbf{x}_t + \mathbf{W}_\textrm{hc}\mathbf{h}_{t-1} + \mathbf{b}_\textrm{c}) \in (-1, 1)^d$。
- **加性的记忆元更新，以及带门的读出：**
  $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
  露在外面的状态是 $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-lstm-cell.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="把内部存储和露在外面的输出拆开（Decoupling Internal Storage from Exposed Output）"}
[静默保持与梯度高速通道]{.kicker}

::: {.cols .vc}
::: {.col}
- **需要之前先静静存着：** 取 $f_t = 0.95$、$i_t = 0.1$，就把 $c_t = 0.71$ 留住，而关小的输出门（$o_t = 0.2$）把下游各层挡住（$h_t = 0.12$）。
- **给记忆元的幅度封顶：** 读出时的 $\tanh(\mathbf{c}_t)$ 使 $\mathbf{h}_t \in (-1, 1)^d$，即便反复写入把 $|c_t|$ 推过 $1$。
- **记忆元的直接雅可比矩阵：** 沿顶上的记忆元轨道，$\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} = \textrm{diag}(\mathbf{f}_t)$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-silent-storage
:::
:::
:::

::: {.slide title="融合的四门矩阵投影与核对（Fused 4-Gate Matrix Projection and Verification）" only="pytorch"}
[LSTM 的实现]{.kicker}

因为 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 和 $\mathbf{o}_t$ 都读 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，把它们的权重叠进 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 和 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$，四个预激活就在每一步的一次成批矩阵乘积里算完：

```{.python #lstm-exercises-1}
i, f, c_tilde, o = (x @ self.W_x + h @ self.W_h + self.b).chunk(4, -1)
c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(c_tilde)
h = torch.sigmoid(o) * torch.tanh(c)
```

@!lstm-implementation-2

::: {.d2l-note}
我们从零写的循环与融合的 `nn.LSTM` 一致到 `float32` 的舍入误差（$\sim 10^{-7}$），因此训练时用融合的库计算核。
:::
:::

::: {.slide title="融合的四门矩阵投影与核对（Fused 4-Gate Matrix Projection and Verification）" only="jax"}
[LSTM 的实现]{.kicker}

因为 $\mathbf{i}_t$、$\mathbf{f}_t$、$\tilde{\mathbf{c}}_t$ 和 $\mathbf{o}_t$ 都读 $(\mathbf{x}_t, \mathbf{h}_{t-1})$，把它们的权重叠进 $\mathbf{W}_\textrm{x} \in \mathbb{R}^{d_\textrm{in} \times 4d}$ 和 $\mathbf{W}_\textrm{h} \in \mathbb{R}^{d \times 4d}$，四个预激活就在每一步的一次成批矩阵乘积里算完：

```{.python #lstm-exercises-2}
i, f, c_tilde, o = jnp.split(
    x @ self.W_x[...] + h @ self.W_h[...] + self.b[...], 4, -1)
c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(c_tilde)
h = jax.nn.sigmoid(o) * jnp.tanh(c)
```

@!lstm-implementation-2

::: {.d2l-note}
我们从零写的循环与 `nnx.LSTMCell` 一致到 `float32` 的舍入误差（$\sim 10^{-7}$），因此训练时用融合的库计算核。
:::
:::

::: {.slide title="门控循环单元（GRU）：耦合的重置与更新（Gated Recurrent Units (GRU): Coupled Reset and Update）"}
[GRU 的架构]{.kicker}

GRU（Cho 等人，2014）把记忆元和隐藏状态并成单个向量 $\mathbf{h}_t \in \mathbb{R}^d$，由两个门来管：

::: {.cols .vc}
::: {.col}
- **重置门 $\mathbf{r}_t$ 与更新门 $\mathbf{z}_t$：** 都由 $\sigma(\mathbf{W}_{\textrm{x}\cdot}\mathbf{x}_t + \mathbf{W}_{\textrm{h}\cdot}\mathbf{h}_{t-1} + \mathbf{b}_\cdot)$ 算出。
- **经重置门过滤的候选：** $\mathbf{r}_t$ 决定有多少过去的状态进入这个非线性提议：
  $$\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{W}_\textrm{xh}\mathbf{x}_t + \mathbf{W}_\textrm{hh}(\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_\textrm{h}\big)$$
- **凸组合插值（$i_t = 1 - f_t$）：**
  $$\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$$
:::

::: {.col .fig}
![](../img/mdl-modernrnn-gru-cell.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="LSTM 与 GRU：结构上和系统上的取舍（LSTM vs. GRU: Structural and Systems Trade-Offs）"}
[架构比较]{.kicker}

::: {.cols .vc}
::: {.col}
- **状态与门的个数：** LSTM 带两个向量 $(\mathbf{c}_t, \mathbf{h}_t)$，由 3 个彼此独立的门控制（$8d^2$ 个参数）；GRU 只带一个向量 $\mathbf{h}_t$，2 个门（$6d^2$ 个参数，小 $25\%$）。
- **怎样把值关在界内：** LSTM 靠读出时的 $\tanh(\mathbf{c}_t)$ 给 $\mathbf{h}_t$ 封顶；GRU 的凸组合 $\mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ 则自动把 $\mathbf{h}_t$ 留在 $[-1, 1]^d$ 里。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-lstm-vs-gru
:::
:::
:::

::: {.slide title="合成压力测试：延迟回忆基准（Synthetic Stress Test: The Delayed Recall Benchmark）"}
[实验设置]{.kicker}

门控方程*表示*得了长记忆，可梯度下降真的发现得了它们吗？我们在合成的**延迟回忆**上测保持：

- **任务的样子：** 第 $1$ 步给出一个从 $\{0, \ldots, 7\}$ 里抽的目标符号，后面是 $T - 1$ 个从 $\{8, \ldots, 15\}$ 里抽的随机填充词元。第 $T$ 步，网络必须把开头那个符号分类出来（随机准确率 $= 1/8 = 0.125$）。
- **架构（`RecallModel`）：** 词元嵌入（$d_\textrm{in} = 32$）$\to$ 单个循环层（$d = 64$，LeCun 正态权重）$\to$ 第 $T$ 步的线性分类器，用 Adam（自适应矩估计）训练 $1{,}500$ 步（$\text{lr} = 3 \times 10^{-3}$，批量大小 $128$）。

@!lstm-delayed-recall-1
:::

::: {.slide title="隐患：零偏置的门，一开始只有 1 步的记忆（Pitfall: Zero-Bias Gates Start with a 1-Step Memory）"}
[初始化的隐患]{.kicker}

::: {.cols .vc}
::: {.col}
- **初始半衰期只有一步：** $\mathbf{b}_\textrm{f} = \mathbf{0}$ 时，门从 $\sigma(0) = 1/2$ 起步，从第 $T$ 步回到第 $1$ 步的直接梯度被衰减 $2^{-(T-1)}$。
- **$T \ge 50$ 处的下溢墙：** $T=20$ 时 $2^{-19} \approx 1.9 \times 10^{-6}$ 在 `float32` 里还在，可 $T=50$ 时 $2^{-49} \approx 1.8 \times 10^{-15}$，一旦状态把它加到最近几步的 $O(1)$ 贡献上，就被舍入掉了。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-zero-bias-underflow
:::
:::
:::

::: {.slide title="保持门初始化，以及记忆元幅度的上界（Keep-Gate Initialization and Cell Magnitude Bounding）"}
[时序初始化与保持门偏置]{.kicker}

::: {.cols .vc}
::: {.col}
- **一开始就有 100 步的视界：** 取 $b_\textrm{f} = +5$，门从 $\sigma(5) \approx 0.9933$ 起步（$\tau_{1/2} \approx 103$ 步），$50$ 步上仍保留梯度的 $0.9933^{50} \approx 71\%$。
- **配对的输入偏置（$b_\textrm{i} = -5$）：** 若留着 $b_\textrm{i} = 0$，LSTM 的记忆元可以长到 $|c_t| \le 0.5 / 0.0067 \approx 75$；取 $b_\textrm{i} = -b_\textrm{f} = -5$，就把 $i_t = 1 - f_t$ 耦上，于是 $|c_t| \le 1$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-keep-gate-init
:::
:::
:::

::: {.slide title="普通循环神经网络的初始化：临界，对上收缩（Plain RNN Initialization: Borderline vs. Contracting）"}
[谱半径分析]{.kicker}

训练之前，我们也比较 $64 \times 64$ 普通循环神经网络的循环矩阵 $\mathbf{W}_\textrm{hh}$ 的两种初始化：

@!lstm-delayed-recall-8

- **LeCun 正态（$\mathcal{N}(0, 1/64)$）：** 按随机矩阵理论（random matrix theory）的圆律（circular law），特征值填满单位圆盘（$\rho \approx 1.02$），尽管最大奇异值约是 $2.0$。沿主特征模态的小状态，既不消失，也不爆炸。
- **默认的均匀分布（$\mathcal{U}[-1/8, 1/8]$）：** 方差是 LeCun 正态的 $1/3$，谱半径 $\rho \approx 0.62$，每个信号都按 $\sim 0.6^k$ 收缩。
:::

::: {.slide title="20 步到 200 步的延迟回忆结果（Delayed Recall Results Across 20 to 200 Time Steps）"}
[实证结果]{.kicker}

两个随机种子、延迟 $T \in \{20, 50, 100, 200\}$ 上的准确率（随机水平 $= 0.125$）：

@!lstm-delayed-recall-5

::: {.d2l-note}
把遗忘门或更新门的偏置初始化为 $+5$（`keep gate`），就把 $T \ge 50$ 时的彻底失败（$0.12$），变成直到 $T = 200$ 的每一个种子、每一个延迟上的 $1.00$ 准确率。
:::
:::

::: {.slide title="为什么门的初始化决定长程回忆（Why Gate Initialization Decides Long-Range Recall）"}
[解读这场回忆扫描]{.kicker}

拿延迟回忆表里的三对模型来比，就把架构和初始化分开了：

- **零偏置的 LSTM 与 GRU：** GRU 解得出 $T = 20$（$1.00$），LSTM 在那里不可靠（$0.2$–$1.00$）；两者在 $T \in \{50, 100, 200\}$ 都掉到随机水平（$0.12$–$0.14$），因为 $2^{-49}$ 这么小的贡献在 `float32` 里被舍入掉了。
- **保持门的 LSTM 与 GRU：** 架构和参数个数都一样，可是从 $\sigma(5) = 0.993$ 起步，就在从 $T = 20$ 到 $T = 200$ 的**每一次运行上都得到 $1.00$ 的准确率**。
- **临界对上收缩的普通循环神经网络：** $\rho \approx 1.02$ 的 LeCun 循环神经网络偶尔能把符号带到 $T = 100$（种子之间方差很大），而 $\rho \approx 0.62$ 的均匀初始化直到 $T = 50$ 都时好时坏，从 $T = 100$ 起失败。

::: {.d2l-note .rule}
门用**逐单元学到的衰减**，换掉了脆弱的、整块矩阵的特征值调节——前提是初始偏置把梯度的视界留开。
:::
:::

::: {.slide title="用共用的残差栈做公平的语言基准（Fair Language Benchmarks via a Shared Residual Stack）"}
[`SeqLM` 骨干]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{H} \leftarrow \mathbf{H} + \textrm{mixer}(\textrm{LN}(\mathbf{H})), \quad \mathbf{H} \leftarrow \mathbf{H} + \textrm{MLP}(\textrm{LN}(\mathbf{H}))$$

- **受控的架构：** 字节嵌入 $\to$ $4$ 个前置归一化残差块（$d = 256$，宽度 $4d$ 的 GELU 多层感知机）$\to$ 层归一化加输出头，窗口是 WikiText-103 上的 128 字节。
- **把混合器单独隔开：** 从 §§{sec_lstm} 到 §{num:sec_hybrids}，变的只有 `mixer(·)`。
:::

::: {.col .fig}
@fig:ch12-mrnn-seqlm-backbone
:::
:::
:::

::: {.slide title="字节级 WikiText-103：混合器正面比较（Byte-Level WikiText-103: Mixers Compared Head-to-Head）"}
[语言建模基准]{.kicker}

每种配置两次运行，报告参数个数、总体验证损失（奈特/字节）、按窗口位置区间（`0-15`、`16-63`、`64-127`）分的损失，以及训练步的时间：

@!lstm-gated-networks-on-text-6
:::

::: {.slide title="拆开 WikiText-103 的结果，以及每步延迟（Dissecting the WikiText-103 Results and Step Latency）"}
[质量与每步代价]{.kicker}

WikiText-103 这项基准里，有三条系统和建模上的结论：

1. **残差栈补上了普通循环神经网络的差距：** 只是把 $4$ 个较窄的 $\tanh$ 循环神经网络层放进 `SeqLM`，就达到约 $1.35$ 奈特/字节——与第 §{num:chap_transformers} 章那个 6 块的 SwiGLU GPT 相当，并在这 $1{,}000$ 步的预算下超过 4 块 GELU 的 `attention` 栈（$1.38$）。
2. **门控胜过单纯把参数加大：** 把普通循环神经网络换成 `LSTM` 或 `GRU`，损失降低 $0.05$ 奈特/字节，到约 $1.30$；把普通循环神经网络加宽到与 GRU 的 $3.81\text{M}$ 个参数相当（`RNN, d=302`），这个差距补上不到三分之一（约 $1.33$）。
3. **每步代价：** `LSTM` 和 `GRU` 每步比普通循环神经网络**长 $1.4\times$–$3\times$**，因为每一步要算三到四个门的乘积，而不是一个。三者都要等 $\mathbf{h}_{t-1}$；§{sec_linear-recurrence} 的长度扫描把那份代价单独隔开。
:::

::: {.slide title="概念检查：门的半衰期与饱和上界（Concept Check: Gate Half-Lives and Saturation Bounds）"}
[检查你的理解]{.kicker}

把下面三个设计问题算出来：

1. 若一个 LSTM 的遗忘门保持在 $f_t = 0.99$，它的记忆半衰期是多少步？直接的记忆元梯度走过 $k = 100$ 步还剩多大比例？
2. 为什么 `init_keep_gate` 在 $b_\textrm{f} = +5$ 之外，还把 LSTM 的输入门偏置设成 $b_\textrm{i} = -5$，而 GRU 只需要 $b_\textrm{z} = +5$？
3. 为什么梯度裁剪能稳住谱半径 $\rho = 1.3$ 的循环神经网络，却修不好一个零偏置 LSTM 在 $100$ 步延迟回忆上的失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 半衰期 $\tau_{1/2} = \ln 2 / \ln(1/0.99) \approx \mathbf{69\text{ steps}}$；$100$ 步之后，直接梯度还剩下 $0.99^{100} \approx \mathbf{36.6\%}$。
2. GRU 把自己的输入权重自动耦到 $1 - z_t = 1 - \sigma(5) = \sigma(-5)$；LSTM 里若留着 $b_\textrm{i} = 0$（$i_t = 0.5$），记忆元可以长到 $0.5 / (1 - 0.9933) \approx 75$，把 $\tanh(c_t)$ 推进饱和。
3. 裁剪是把过大的梯度按比例缩小；而 $2^{-99} \approx 1.6 \times 10^{-30}$ 在和最近的梯度相加时，会在 `float32` 里下溢成零——方向上的信息也就没了。
:::
:::

::: {.slide title="小结：普通循环架构与门控循环架构（Summary: Plain vs. Gated Recurrent Architectures）"}
[要点]{.kicker}

| 架构 / 设定 | 直接记忆路径 | 循环参数（$d_\textrm{in}=d$） | $T=200$ 的回忆准确率 | WikiText-103（奈特/字节） | 训练深度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **普通循环神经网络（均匀尺度）** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$，$\rho \approx 0.62$ | $2d^2$ | $0.12$（随机水平） | — | $T$ 个顺序步 |
| **普通循环神经网络（LeCun 正态）** | $\tanh(\mathbf{W}_\textrm{hh}\mathbf{h}_{t-1} + \cdots)$，$\rho \approx 1.02$ | $2d^2$ | $0.12$–$0.24$（$T=100$ 时可达 $1.00$） | $1.346$–$1.349$（$d=302$ 时为 $1.332$–$1.337$） | $T$ 个顺序步 |
| **LSTM（门偏置为零）** | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$，$f_0 = 0.5$ | $8d^2$ | $0.12$（$T \ge 50$ 时为随机水平） | **$1.292$–$1.296$** | $T$ 个顺序步 |
| **GRU（门偏置为零）** | $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t)\odot \tilde{\mathbf{h}}_t$ | $6d^2$ | $0.12$–$0.13$（$T \ge 50$ 时为随机水平） | **$1.297$–$1.300$** | $T$ 个顺序步 |
| **LSTM / GRU（保持门 $+5$）** | 初始门 $\sigma(5) = 0.993$（$\tau_{1/2} \approx 103$） | $8d^2$ / $6d^2$ | **$1.00$**（全部种子） | — | $T$ 个顺序步 |
:::

