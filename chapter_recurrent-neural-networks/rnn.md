# 循环神经网络（Recurrent Neural Networks）
:label:`sec_rnn`

:numref:`sec_language-model` 里基于计数的语言模型（language model）用紧邻的一小段前驱窗口（window）预测每一个词元（token）。三元语法（trigram）模型只以前面两个词元为条件；文档中更早的内容对预测没有影响。单纯把窗口加宽，很快就会碰到一堵墙：一张覆盖 20 个字节对编码（byte pair encoding, BPE）词元的计数表，必须跟踪 $1024^{20} \approx 10^{60}$ 个上下文（context）；即便神经网络（neural network）读入的是固定窗口里 $m$ 个拼接起来的词元嵌入（embedding）:cite:`Bengio.Ducharme.Vincent.ea.2003`，再往前 $m + 1$ 步的任何词元它仍然看不见，参数（parameter）个数却随 $m$ 线性增长。

在 :numref:`sec_sequence` 中，我们介绍过一种根本不同的做法：*潜变量*（latent）自回归（autoregressive）模型把全部历史压缩进一个固定大小的*隐藏状态*（hidden state）向量（vector）$\mathbf{h}_{t-1}$，再根据这份摘要预测下一个词元，

$$P(x_t \mid x_{<t}) \approx P(x_t \mid \mathbf{h}_{t-1}), \qquad \mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t).$$
:eqlabel:`eq_ht_xt`

在这种递推（recurrence）之下，无论前缀（prefix）变得多长，每一步的计算代价都保持不变。*循环神经网络*（recurrent neural network, RNN）用一个神经网络层（layer）来参数化转移函数 $g$，其权重（weight）在所有时间步（time step）之间共享 :cite:`elman1990finding`。（注意：跨时间步携带的*隐藏状态*，不同于单步之内、夹在输入和输出之间的前馈（feedforward）*隐藏层*（hidden layer）。）本节写出循环神经网络语言模型，清点它的参数与计算量，并在《时间机器》（*The Time Machine*）上既从零实现，也用高层框架（framework）的层来实现。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #rnn-implementation-implementing-rnn-language-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #rnn-implementation-implementing-rnns-1}
%%tab jax
import random
```

## 带隐藏状态的循环神经网络（Recurrent Neural Networks with Hidden States）
:label:`subsec_rnn_w_hidden_states`

理解循环神经网络，最容易的办法是从单隐藏层的多层感知机（multilayer perceptron, MLP）出发（:numref:`sec_mlp`），再添上一条循环连接。给定一个小批量（minibatch），其中有 $b$ 个样本（example），每个样本 $d$ 个特征（feature），$\mathbf{X} \in \mathbb{R}^{b \times d}$（本章始终用 $b$ 表示批量（batch）大小，因为 $n$ 表示 $n$ 元语法（$n$-gram）的阶），带激活函数（activation function）$\phi$ 的普通隐藏层计算

$$\mathbf{H} = \phi(\mathbf{X} \mathbf{W}_{\textrm{xh}} + \mathbf{b}_\textrm{h}),$$
:eqlabel:`rnn_h_without_state`

其中 $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$，$\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$，随后用输出投影（output projection）$\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} + \mathbf{b}_\textrm{q}$ 投到 $q$ 个 logit。

现在假设我们收到一串按时间步 $t$ 索引的小批量输入 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$。为了让隐藏表示记住更早的步，我们经由循环权重矩阵 $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$，把前一个隐藏状态 $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ 送回这一层：

$$
\begin{aligned}
\mathbf{H}_t &= \phi(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}), \\
\mathbf{O}_t &= \mathbf{H}_t \mathbf{W}_{\textrm{hq}} + \mathbf{b}_\textrm{q}.
\end{aligned}
$$
:eqlabel:`rnn_h_with_state`

同样的五个参数张量（tensor）（循环层中的 $\mathbf{W}_{\textrm{xh}}$、$\mathbf{W}_{\textrm{hh}}$、$\mathbf{b}_\textrm{h}$，以及输出层（output layer）中的 $\mathbf{W}_{\textrm{hq}}$、$\mathbf{b}_\textrm{q}$）在每一步都被重复使用（从 $\mathbf{H}_0 = \mathbf{0}$ 开始），因此参数量与序列（sequence）长度完全无关（:numref:`fig_rnn`）。从展开（unrolled）的形式看，在 $T$ 步上运行的循环神经网络，就是一个 $T$ 层的前馈网络，每一层都共享同一套权重。

![带隐藏状态的循环神经网络，沿相邻的三个时间步展开。同一些权重在每一步被重复使用。](../img/mdl-rnn-unfolded.svg)
:label:`fig_rnn`

注意，:eqref:`rnn_h_with_state` 中的两个矩阵（matrix）乘积，等于把水平拼接的输入与竖直堆叠的权重做一次乘积：

$$[\mathbf{X}_t, \mathbf{H}_{t-1}] \begin{bmatrix} \mathbf{W}_{\textrm{xh}} \\ \mathbf{W}_{\textrm{hh}} \end{bmatrix} = \mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}.$$

库仍然把这两个乘积分开，因为训练（training）时全部输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 事先已知，于是所有 $T$ 步的 $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ 都可以在按时间推进的循环之外成批算出（练习 :exref:`ex_rnn-input-product`）。

此外，循环状态能够解决*任何*固定窗口模型都不可能完成的任务，例如在每一步报告一条比特流中 1 的累计个数是偶数还是奇数（奇偶性（parity））：翻转任何一个比固定窗口 $m$ 更老的比特，会反转真正的奇偶性，最后 $m$ 个比特却保持不变；而两个单元的循环状态可以在任意长度上跟踪奇偶性。

### 每一步的常数内存（Constant Memory per Step）
:label:`subsec_rnn-constant-memory`

因为计算 $\mathbf{H}_t$ 只需要 $\mathbf{H}_{t-1}$ 和 $\mathbf{X}_t$，每一步的内存和计算都不随序列长度改变：若有 $h = 128$ 个 `float32` 隐藏单元（hidden unit），一条序列的状态无论模型读过十个词元还是一百万个，都只占 512 字节。这份常数占用同时也是一道固有的*有损*（lossy）瓶颈（bottleneck）——从前缀里记住的每一处细节，都必须穿过这 512 字节；这与*注意力*（attention）不同（:numref:`chap_attention`），注意力保留每一个过去词元的表示，代价随序列长度增长。

### 循环神经网络语言模型与教师强制（RNN Language Models and Teacher Forcing）
:label:`subsec_teacher-forcing`

循环神经网络语言模型每一步吃进一个词元编号，并在全部 $q = |\mathcal{V}|$ 个词表（vocabulary）条目上给出下一个词元的分布（:numref:`fig_rnn_train`）。在第 $t$ 步，小批量中的 $b$ 个词元编号到学到的嵌入表 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 里查出对应的行，形成 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$（在数学上等同于把一个 $b \times |\mathcal{V}|$ 的独热（one-hot）矩阵乘以 $\mathbf{E}$，却不必把那些零具体写出来，也不必拿它们去做乘法）。循环层更新 $\mathbf{H}_t$，而 $\textrm{softmax}(\mathbf{O}_t)$ 在链式法则（chain rule）分解 $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ 中定义 $P(x_{t+1} \mid x_{\leq t})$（:numref:`sec_language-model`）。

![在《时间机器》的 BPE 词元上，用教师强制（teacher forcing）训练的循环神经网络语言模型。目标序列是输入向前移一个词元，因此每一步都被训练去预测下一个词元。](../img/mdl-rnn-lm-shift.svg)
:label:`fig_rnn_train`

参数和浮点运算次数（FLOPs）落在哪里？对我们这个 $|\mathcal{V}| = 1{,}027$ 的 BPE 词表（1,024 个 BPE 词元加上三个特殊词元（special token））、嵌入宽度 $d = 64$、隐藏大小 $h = 128$：

| 部分 | 形状（shape） | 参数 |
|---|---|--:|
| 嵌入表 $\mathbf{E}$ | $1{,}027 \times 64$ | 65,728 |
| 输入权重 $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8,192 |
| 循环权重 $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16,384 |
| 隐藏偏置（bias）$\mathbf{b}_\textrm{h}$ | $128$ | 128 |
| 输出权重 $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131,456 |
| 输出偏置 $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1,027 |
| 合计 | | 222,915 |

循环层只占 24,704 个参数（模型的 11%），每个词元 $24{,}576$ 次乘加（multiply-add）；词表规模的嵌入层和输出层则持有 89% 的参数，仅输出投影一项就要 $128 \cdot 1{,}027 = 131{,}456$ 次乘加。

训练时，每一步的输入都是语料（corpus）中的*真实*（ground-truth）词元，与模型上一步预测了什么无关——这种做法称为*教师强制*。因为窗口里的全部真实输入事先已知，整个窗口的交叉熵（cross-entropy）损失（loss）（也就是困惑度（perplexity）的对数）可以在一次前向传播（forward pass）里算完。生成（generation）时则不同：每一个采样（sampling）得到的、或贪心（greedy）选出的词元，都会被送回去当作下一步的输入，于是这次推演（rollout）会暴露在它自己的错误之下，正如 :numref:`sec_sequence` 里我们那个多步正弦波预测。

## 从零开始的循环神经网络语言模型（An RNN Language Model from Scratch）
:label:`sec_rnn-scratch`

现在我们从零实现这个语言模型的三个部件：循环单元（recurrent cell）、嵌入查找，以及输出层。

### 循环单元（The Recurrent Cell）

`RNNScratch` 类存放 :eqref:`rnn_h_with_state` 的参数，其中 $\phi = \tanh$。我们从 $\mathcal{N}(0, \sigma^2)$ 抽取 $\mathbf{W}_{\textrm{xh}}$ 和 $\mathbf{W}_{\textrm{hh}}$，$\sigma = 0.01$，并把 $\mathbf{b}_\textrm{h}$ 初始化为零。在这个尺度上，$\mathbf{W}_{\textrm{hh}}$ 的谱半径（spectral radius）大约是 $\sigma\sqrt{h} \approx 0.11$，因此未训练的单元会迅速衰减过去的状态，把循环权重留到训练中、只在需要的地方长大。

:begin_tab:`tensorflow`
每个权重各有自己的初始化器对象。未设随机种子的 Keras 初始化器每次被调用都返回同样的值，因此若共用一个初始化器，$\mathbf{W}_{\textrm{hh}}$ 的前几行就会成为 $\mathbf{W}_{\textrm{xh}}$ 的一份拷贝。
:end_tab:

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab mxnet
class RNNScratch(d2l.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W_xh = gluon.Parameter('W_xh', shape=(num_inputs, num_hiddens),
                                    init=init.Normal(sigma))
        self.W_hh = gluon.Parameter('W_hh', shape=(num_hiddens, num_hiddens),
                                    init=init.Normal(sigma))
        self.b_h = gluon.Parameter('b_h', shape=(num_hiddens,),
                                   init=init.Zero())
        self.initialize()
```

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab pytorch
class RNNScratch(d2l.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W_xh = nn.Parameter(
            d2l.randn(num_inputs, num_hiddens) * sigma)
        self.W_hh = nn.Parameter(
            d2l.randn(num_hiddens, num_hiddens) * sigma)
        self.b_h = nn.Parameter(d2l.zeros(num_hiddens))
```

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab tensorflow
class RNNScratch(d2l.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W_xh = self.add_weight(  # One initializer per weight
            name='W_xh', shape=(num_inputs, num_hiddens),
            initializer=tf.keras.initializers.RandomNormal(stddev=sigma))
        self.W_hh = self.add_weight(
            name='W_hh', shape=(num_hiddens, num_hiddens),
            initializer=tf.keras.initializers.RandomNormal(stddev=sigma))
        self.b_h = self.add_weight(name='b_h', shape=(num_hiddens,),
                                   initializer='zeros')
```

```{.python .input #rnn-implementation-the-recurrent-cell-1}
%%tab jax
class RNNScratch(nnx.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01, rngs=None):
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        self.num_inputs, self.num_hiddens = num_inputs, num_hiddens
        self.sigma = sigma
        self.W_xh = nnx.Param(
            rngs.params.normal((num_inputs, num_hiddens)) * sigma)
        self.W_hh = nnx.Param(
            rngs.params.normal((num_hiddens, num_hiddens)) * sigma)
        self.b_h = nnx.Param(jnp.zeros(num_hiddens))
```

前向传播沿着 `inputs` 最前面的时间轴做循环，其形状为（`num_steps`, `batch_size`, `num_inputs`）；没有提供隐藏状态时把它初始化为零，并返回每一步隐藏状态组成的列表，以及最终状态。

:begin_tab:`mxnet`
MXNet 版用 `data()` 读取参数的值，这里以及下面的语言模型都是如此。
:end_tab:

:begin_tab:`jax`
训练步被编译时，Python 循环会展开成每个时间步一份单元，因此编译时间随步数增长。本节末尾的简洁实现使用 `nnx.RNN`，它在 `jax.lax.scan` 之下运行这个单元，因而只编译一次。
:end_tab:

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab mxnet
@d2l.add_to_class(RNNScratch)  #@save
def forward(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = d2l.zeros((inputs.shape[1], self.num_hiddens),
                          ctx=inputs.ctx)
    outputs = []
    for X in inputs:  # Shape of inputs: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh.data()) +
                         d2l.matmul(state, self.W_hh.data()) +
                         self.b_h.data())
        outputs.append(state)
    return outputs, state
```

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab pytorch
@d2l.add_to_class(RNNScratch)  #@save
def forward(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = d2l.zeros((inputs.shape[1], self.num_hiddens),
                          device=inputs.device)
    outputs = []
    for X in inputs:  # Shape of inputs: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh) +
                         d2l.matmul(state, self.W_hh) + self.b_h)
        outputs.append(state)
    return outputs, state
```

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab tensorflow
@d2l.add_to_class(RNNScratch)  #@save
def forward(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = tf.zeros((tf.shape(inputs)[1], self.num_hiddens))
    outputs = []
    for X in tf.unstack(inputs):  # Shape: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh) +
                         d2l.matmul(state, self.W_hh) + self.b_h)
        outputs.append(state)
    return outputs, state
```

```{.python .input #rnn-implementation-the-recurrent-cell-2}
%%tab jax
@d2l.add_to_class(RNNScratch)  #@save
def __call__(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = jnp.zeros((inputs.shape[1], self.num_hiddens))
    outputs = []
    for X in inputs:  # Shape of inputs: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh) +
                         d2l.matmul(state, self.W_hh) + self.b_h)
        outputs.append(state)
    return outputs, state
```

为了核验循环单元的各个维度，我们先让 `RNNScratch` 在一个形状为 `(num_steps, batch_size, num_inputs)` 的虚拟小批量 `X` 上做一次前向计算。

```{.python .input #rnn-implementation-the-recurrent-cell-3}
batch_size, num_inputs, num_hiddens, num_steps = 2, 16, 32, 100
rnn = RNNScratch(num_inputs, num_hiddens)
X = d2l.ones((num_steps, batch_size, num_inputs))
outputs, state = rnn(X)
```

现在定义辅助函数 `check_shape`（后面各章还会再用），用来确认把 `outputs` 堆叠起来得到 `(num_steps, batch_size, num_hiddens)`，并且 `state` 的形状是 `(batch_size, num_hiddens)`。

```{.python .input #rnn-implementation-the-recurrent-cell-4}
def check_shape(a, shape):  #@save
    """Check the shape of a tensor."""
    assert a.shape == shape, \
            f'tensor\'s shape {a.shape} != expected shape {shape}'

check_shape(d2l.stack(outputs, 0), (num_steps, batch_size, num_hiddens))
check_shape(state, (batch_size, num_hiddens))
```

### 嵌入层与输出层（The Embedding and Output Layers）

`RNNLMScratch` 用嵌入表 `E` 和输出投影（`W_hq`、`b_q`）包住循环单元 `rnn`，并可以在嵌入和隐藏状态上选用暂退法（dropout）。嵌入行从 $\mathcal{N}(0, 1)$ 初始化（与单位尺度的独热输入相配），输出权重的尺度是 $\sigma = 0.01$、偏置为零，因此未训练的模型给出接近零的 logit，初始困惑度接近 $|\mathcal{V}|$。子类化 `d2l.Classifier` 会提供平均交叉熵损失；重写 `validation_step` 则直接记录这份损失，于是它的指数就是验证（validation）困惑度。

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab mxnet
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0):
        super().__init__()
        self.save_hyperparameters()
        self.sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.init_params()

    def init_params(self):
        self.E = gluon.Parameter(
            'E', shape=(self.vocab_size, self.rnn.num_inputs),
            init=init.Normal(1))
        self.W_hq = gluon.Parameter(
            'W_hq', shape=(self.rnn.num_hiddens, self.vocab_size),
            init=init.Normal(self.sigma))
        self.b_q = gluon.Parameter('b_q', shape=(self.vocab_size,),
                                   init=init.Zero())
        for param in (self.E, self.W_hq, self.b_q):  # The cell has its own
            param.initialize()

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1]), batch[-1])
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab pytorch
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0):
        super().__init__()
        self.save_hyperparameters()
        self.sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.init_params()

    def init_params(self):
        self.E = nn.Parameter(
            d2l.randn(self.vocab_size, self.rnn.num_inputs))
        self.W_hq = nn.Parameter(
            d2l.randn(self.rnn.num_hiddens, self.vocab_size) * self.sigma)
        self.b_q = nn.Parameter(d2l.zeros(self.vocab_size))

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1]), batch[-1])
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab tensorflow
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0):
        super().__init__()
        self.save_hyperparameters()
        self.sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.init_params()

    def init_params(self):
        self.E = self.add_weight(
            name='E', shape=(self.vocab_size, self.rnn.num_inputs),
            initializer=tf.keras.initializers.RandomNormal(stddev=1))
        self.W_hq = self.add_weight(
            name='W_hq', shape=(self.rnn.num_hiddens, self.vocab_size),
            initializer=tf.keras.initializers.RandomNormal(stddev=self.sigma))
        self.b_q = self.add_weight(name='b_q', shape=(self.vocab_size,),
                                   initializer='zeros')

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1], training=False), batch[-1])
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-1}
%%tab jax
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rnn', 'rngs'])
        self.rnn = rnn
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.E = nnx.Param(rngs.params.normal((vocab_size, rnn.num_inputs)))
        self.W_hq = nnx.Param(rngs.params.normal(
            (rnn.num_hiddens, vocab_size)) * sigma)
        self.b_q = nnx.Param(jnp.zeros(vocab_size))
        self.drop = nnx.Dropout(dropout, rngs=rngs)
        self.emb_drop = nnx.Dropout(emb_dropout, rngs=rngs)

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1]), batch[-1])
```

数据加载器（data loader）给出的小批量形状是（`batch_size`, `num_steps`），因此 `embedding` 在用下标取 `E` 之前先转置词元编号，返回的张量形状为（`num_steps`, `batch_size`, `num_inputs`），最前面的轴是时间。

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab mxnet
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return self.E.data()[X.T]
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab pytorch
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return self.E[X.T]
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab tensorflow
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return tf.gather(self.E, tf.transpose(X))
```

```{.python .input #rnn-implementation-from-token-ids-to-embeddings-2}
%%tab jax
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return self.E[X.T]
```

`output_layer` 把每一步的状态堆叠成形状（`batch_size`, `num_steps`, `num_hiddens`），再用一次成批的矩阵乘积施加共享的输出投影；`forward` 则依次接上嵌入查找、暂退法、循环单元和输出投影。

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab mxnet
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq.data()) + self.b_q.data()

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    # npx.dropout is active only inside autograd.record, that is, in training
    embs = npx.dropout(self.embedding(X), p=self.emb_dropout)
    rnn_outputs, _ = self.rnn(embs, state)
    H = d2l.stack(list(rnn_outputs), 0)  # (num_steps, batch_size, num_hiddens)
    return self.output_layer(npx.dropout(H, p=self.dropout))
```

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab pytorch
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq) + self.b_q

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    embs = F.dropout(self.embedding(X), self.emb_dropout, self.training)
    rnn_outputs, _ = self.rnn(embs, state)
    H = d2l.stack(list(rnn_outputs), 0)  # (num_steps, batch_size, num_hiddens)
    return self.output_layer(F.dropout(H, self.dropout, self.training))
```

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab tensorflow
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq) + self.b_q

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    embs = self.embedding(X)
    if self.training:  # tf.nn.dropout is always active; apply it in training
        embs = tf.nn.dropout(embs, self.emb_dropout)
    rnn_outputs, _ = self.rnn(embs, state)
    if self.training:  # A list of per-step states (scratch) or one tensor
        rnn_outputs = tf.nest.map_structure(
            lambda H: tf.nn.dropout(H, self.dropout), rnn_outputs)
    return self.output_layer(rnn_outputs)
```

```{.python .input #rnn-implementation-the-output-layer-1}
%%tab jax
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq) + self.b_q

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    embs = self.emb_drop(self.embedding(X))
    rnn_outputs, _ = self.rnn(embs, state)
    H = d2l.stack(list(rnn_outputs), 0)  # (num_steps, batch_size, num_hiddens)
    return self.output_layer(self.drop(H))
```

把一个形状为 `(batch_size, num_steps)` 的词元下标虚拟小批量送过 `RNNLMScratch`，可以确认返回的 logit 张量 `outputs` 形状为 `(batch_size, num_steps, vocab_size)`。

```{.python .input #rnn-implementation-the-output-layer-2}
%%tab pytorch, mxnet, tensorflow
model = RNNLMScratch(rnn, vocab_size=1024)
outputs = model(d2l.ones((batch_size, num_steps), dtype=d2l.int64))
check_shape(outputs, (batch_size, num_steps, 1024))
```

```{.python .input #rnn-implementation-the-output-layer-2}
%%tab jax
model = RNNLMScratch(rnn, vocab_size=1024)
outputs = model(d2l.ones((batch_size, num_steps), dtype=d2l.int32))
check_shape(outputs, (batch_size, num_steps, 1024))
```

## 梯度裁剪（Gradient Clipping）

展开后的循环神经网络在 $T$ 步上施加同一个转移雅可比矩阵（Jacobian），梯度（gradient）因此会随 $T$ 指数级地缩小或增大（:numref:`sec_bptt`）。突然的梯度尖峰使参数移动欧氏（Euclidean）距离 $\eta\|\mathbf{g}\|$，冲出一阶泰勒近似（Taylor approximation）仍然成立的局部区域，一步就抵消掉几十次更新。与其把 $\eta$ 一律缩小，*梯度裁剪*（gradient clipping）把全局梯度范数（norm）（在模型的全部参数上联合算出）封顶在阈值（threshold）$\theta$：把 $\mathbf{g}$ 投影到半径为 $\theta$ 的球上，

$$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\|\mathbf{g}\|}\right) \mathbf{g}.$$
:eqlabel:`eq_grad_clipping`

长于 $\theta$ 的梯度被缩回长度 $\theta$，方向不变；更短的则原样留下（:numref:`fig_grad-clipping`）。

![梯度裁剪是向半径为 $\theta$ 的球做投影。较长的梯度 $\mathbf{g}$ 沿它自己的方向被重新缩放到长度 $\theta$，球内的梯度 $\mathbf{g}'$ 则保持不变。](../img/mdl-rnn-grad-clipping.svg)
:label:`fig_grad-clipping`

只要 `gradient_clip_val` 为正，`d2l.Trainer`（:numref:`sec_oo-design`）就在反向传播（backpropagation）之后、优化器（optimizer）迈步之前施加 :eqref:`eq_grad_clipping`。

:begin_tab:`mxnet, pytorch`
下面的方法把每个参数的梯度原地重新缩放。
:end_tab:

:begin_tab:`tensorflow`
下面的方法返回（可能已经重新缩放的）梯度，由编译后的训练步交给优化器。
:end_tab:

:begin_tab:`jax`
JAX 的训练器在编译后的训练步内部，用一个 optax 变换更新参数，因此裁剪也放在那里：`prepare_optimizer` 把 `clip_gradients` 变成一个 optax 变换，并把它接在模型优化器前面。
:end_tab:

```{.python .input #rnn-implementation-gradient-clipping}
%%tab mxnet
@d2l.add_to_class(d2l.Trainer)  #@save
def clip_gradients(self, grad_clip_val, model):
    params = [p.data() for p in model.collect_params().values()
              if p.grad_req != 'null']
    norm = mnp.sqrt(sum((p.grad ** 2).sum() for p in params))
    scale = mnp.minimum(grad_clip_val / norm, 1.0)  # no `if` on the host
    for param in params:
        param.grad[:] *= scale
```

```{.python .input #rnn-implementation-gradient-clipping}
%%tab pytorch
@d2l.add_to_class(d2l.Trainer)  #@save
def clip_gradients(self, grad_clip_val, model):
    params = [p for p in model.parameters() if p.requires_grad]
    norm = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in params))
    scale = torch.clamp(grad_clip_val / norm, max=1.0)  # no `if` on the host
    for param in params:
        param.grad.mul_(scale)
```

```{.python .input #rnn-implementation-gradient-clipping}
%%tab tensorflow
@d2l.add_to_class(d2l.Trainer)  #@save
def clip_gradients(self, grad_clip_val, grads):
    grad_clip_val = tf.constant(grad_clip_val, dtype=tf.float32)
    new_grads = [tf.convert_to_tensor(grad) if isinstance(
        grad, tf.IndexedSlices) else grad for grad in grads]
    norm = tf.math.sqrt(sum((tf.reduce_sum(grad ** 2)) for grad in new_grads))
    scale = tf.minimum(1.0, grad_clip_val / norm)
    return [grad * scale for grad in new_grads]
```

```{.python .input #rnn-implementation-gradient-clipping}
%%tab jax
def clip_gradients(grad_clip_val, grads):  #@save
    """Rescale the gradients to global norm at most grad_clip_val."""
    grad_leaves, _ = jax.tree_util.tree_flatten(grads)
    norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in grad_leaves))
    clip = lambda grad: jnp.where(norm < grad_clip_val,
                                  grad, grad * (grad_clip_val / norm))
    return jax.tree_util.tree_map(clip, grads)

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_optimizer(self, model):
    val = self.gradient_clip_val
    key = (jax.tree.structure(model), type(model).configure_optimizers, val)
    if key not in d2l.optimizer_cache:
        tx = model.configure_optimizers()
        if val > 0:  # The closure holds only val, not the trainer
            clip = lambda grads, params: clip_gradients(val, grads)
            tx = optax.chain(optax.stateless(clip), tx)
        d2l.optimizer_cache.clear()
        d2l.optimizer_cache[key] = tx
    self.optim = nnx.Optimizer(model, d2l.optimizer_cache[key],
                               wrt=nnx.Param)
```

## 训练与评估（Training and Evaluation）

`d2l.TimeMachine`（:numref:`sec_language-model`）把这部中篇小说的 65,741 个 BPE 词元编码起来，并给出 $T = 32$ 的重叠窗口小批量——训练 50,000 个，验证 5,000 个，中间隔着 32 个窗口的空隙，因此没有验证词元会成为训练目标。因为每个窗口都从 $\mathbf{H}_0 = \mathbf{0}$ 开始，反向传播被*截断*（truncated）到 32 步（:numref:`sec_bptt`）。

```{.python .input #rnn-implementation-training-1}
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

### 普通模型与裁剪的作用（A Plain Model and the Role of Clipping）

我们先实例化这个 222,915 个参数的基线（baseline）模型（$d = 64$，$h = 128$，不用暂退法），随机梯度下降（stochastic gradient descent, SGD）的学习率（learning rate）取 $\eta = 4$。

```{.python .input #rnn-implementation-training-2}
%%tab pytorch, mxnet, jax
rnn = RNNScratch(num_inputs=64, num_hiddens=128)
model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4)
```

```{.python .input #rnn-implementation-training-2}
%%tab tensorflow
with d2l.try_gpu():
    rnn = RNNScratch(num_inputs=64, num_hiddens=128)
    model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4)
```

训练开始之前，我们把随机初始的嵌入矩阵 `model.E` 拍成一份 NumPy 拷贝，存在 `E_init` 里，以便度量 SGD 把它移动了多远。

```{.python .input #rnn-implementation-a-plain-model-1}
%%tab mxnet
E_init = d2l.numpy(model.E.data()).copy()
```

```{.python .input #rnn-implementation-a-plain-model-1}
%%tab pytorch, tensorflow
E_init = d2l.numpy(model.E).copy()
```

```{.python .input #rnn-implementation-a-plain-model-1}
%%tab jax
E_init = d2l.numpy(model.E[...]).copy()
```

接下来先评估未训练模型的初始验证困惑度 `ppl_init`，再以 `gradient_clip_val=1` 的梯度裁剪把 `model` 训练 10 轮（epoch）。

```{.python .input #rnn-implementation-training-3}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
ppl_init = math.exp(trainer.evaluate(model, data)['loss'])
print(f'initial validation perplexity {ppl_init:.0f}')
trainer.fit(model, data)
```

把最终的验证交叉熵损失 `trainer.history['val_loss'][-1]` 取指数，就得到训练后基线的验证困惑度 `ppl_plain`。

```{.python .input #rnn-implementation-training-4}
ppl_plain = math.exp(trainer.history['val_loss'][-1])
print(f'validation perplexity {ppl_plain:.1f}')
```

初始验证困惑度靠近 $|\mathcal{V}| = 1{,}027$。十轮之后，裁剪过的模型达到大约 85 到 100 的验证困惑度，尽管第一轮里损失常常跳到远远高于起始值的地方（与此同时，训练困惑度降到该值的一半以下，因为这 222,915 个参数开始过拟合（overfitting）那 50,000 个训练词元）。

为了看清为什么在 $\eta = 4$ 时梯度裁剪必不可少，我们定义辅助函数 `unclipped_model()`，它构造一个全新的基线实例，架构和学习率都完全相同。

```{.python .input #rnn-implementation-a-plain-model-2}
%%tab pytorch, mxnet, jax
def unclipped_model():
    return RNNLMScratch(RNNScratch(num_inputs=64, num_hiddens=128),
                        vocab_size=len(data.vocab), lr=4)
```

```{.python .input #rnn-implementation-a-plain-model-2}
%%tab tensorflow
def unclipped_model():
    with d2l.try_gpu():
        return RNNLMScratch(RNNScratch(num_inputs=64, num_hiddens=128),
                            vocab_size=len(data.vocab), lr=4)
```

现在训练三个彼此独立、未设随机种子（unseeded）的实例，并且不做梯度裁剪。每次运行逐轮的验证困惑度记在 `ppl_runs` 里，并报告它的峰值和最终值。

```{.python .input #rnn-implementation-a-plain-model-3}
ppl_runs = []
for run in range(3):  # Three unseeded runs, no clipping
    trainer_unclipped = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer_unclipped.board.display = False  # One plot for all runs below
    trainer_unclipped.fit(unclipped_model(), data)
    ppls = [math.exp(loss) for loss in trainer_unclipped.history['val_loss']]
    ppl_runs.append(ppls)
    print(f'run {run + 1}: highest {max(ppls):.3g}, final {ppls[-1]:.3g}')
finals = [ppls[-1] for ppls in ppl_runs]
print(f'{sum(f > 2 * ppl_plain for f in finals)} of 3 runs end above twice '
      f'the clipped {ppl_plain:.3g}; finals from {min(finals):.3g} to '
      f'{max(finals):.3g}')
```

把 `ppl_runs` 里三条未裁剪的轨迹，与裁剪过的基线 `ppl_clipped` 画在对数轴上，不稳定性就一目了然。

```{.python .input #rnn-implementation-a-plain-model-4}
ppl_clipped = [math.exp(loss) for loss in trainer.history['val_loss']]
d2l.plot(list(range(1, 11)), [ppl_clipped] + ppl_runs, 'epoch',
         'validation perplexity', yscale='log',
         legend=['clipped', 'run 1', 'run 2', 'run 3'],
         legend_loc='outside', figsize=(5, 2.5))
```

不加裁剪时，梯度尖峰让验证困惑度剧烈跳动，有时远远高于未训练基线 1,027，而且大多数运行结束时超过裁剪模型困惑度的两倍。把裁剪后的验证困惑度换算成每字节比特（bits per byte, bpb）（:numref:`subsec_bits-per-byte`），就是用 $\log_2 \textrm{ppl}$ 除以每个 BPE 词元的平均 UTF-8 字节数（$\approx 2.8$）：

```{.python .input #rnn-implementation-training-5}
ids = d2l.numpy(data.X[data.num_train:data.num_train+data.num_val, 0]).tolist()
bytes_per_token = len(data.tokenizer.decode(ids).encode('utf-8')) / len(ids)
print(f'{bytes_per_token:.2f} bytes/token, '
      f'{math.log2(ppl_plain) / bytes_per_token:.2f} bits per byte')
```

### SGD 下的嵌入，以及更宽、带暂退法的模型（Embeddings under SGD and a Wider Model with Dropout）

看一看十轮 SGD 之后 $\mathbf{E}$ 的每一行移动了多远，就会暴露出第二个瓶颈。我们先把训练好的嵌入表取成 NumPy 数组 `E_final`。

```{.python .input #rnn-implementation-embeddings-under-sgd-1}
%%tab mxnet
E_final = d2l.numpy(model.E.data())
```

```{.python .input #rnn-implementation-embeddings-under-sgd-1}
%%tab pytorch, tensorflow
E_final = d2l.numpy(model.E)
```

```{.python .input #rnn-implementation-embeddings-under-sgd-1}
%%tab jax
E_final = d2l.numpy(model.E[...])
```

在全部词表行上计算 `E_final` 与 `E_init` 之间的相对欧氏位移 `change`，就可以看出每个词元向量移动得有多少。

```{.python .input #rnn-implementation-embeddings-under-sgd-2}
change = (((E_final - E_init) ** 2).sum(1) / (E_init ** 2).sum(1)) ** 0.5
print(f'mean change of an embedding row: {change.mean():.1%} of its length')
```

第 $i$ 行只在词元 $i$ 出现的位置上收到梯度，而损失是对一个小批量里全部 $1{,}024 \times 32 = 32{,}768$ 个词元取平均的，因此在统一的 SGD 学习率下，罕见或中等频率的词元只得到很小的梯度，$\mathbf{E}$ 几乎冻住。像 Adam 这样的自适应优化器（adaptive optimizer）（:numref:`sec_adam`）会重新缩放逐坐标的步长，把嵌入移动得远得多（练习里再探讨）；在 SGD 之内也可以直接处理这件事：把嵌入从 $d = 64$ 加宽到 $d = 512$，密集更新的输入矩阵 $\mathbf{W}_{\textrm{xh}}$ 就有丰富得多的随机特征基可用，再加上暂退法（嵌入上 0.1，隐藏状态上 0.5），过拟合就被压住。

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-1}
%%tab pytorch, mxnet, jax
rnn = RNNScratch(num_inputs=512, num_hiddens=128)
model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                     emb_dropout=0.1)
```

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-1}
%%tab tensorflow
with d2l.try_gpu():
    rnn = RNNScratch(num_inputs=512, num_hiddens=128)
    model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                         emb_dropout=0.1)
```

我们用同样的学习率 `lr=4` 和裁剪阈值 `gradient_clip_val=1`，把这个更宽的正则化（regularized）模型训练 10 轮。

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-2}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

由最终的验证损失，我们同时算出验证困惑度 `ppl_scratch`，以及对应的每字节比特压缩率。

```{.python .input #rnn-implementation-a-wider-embedding-with-dropout-3}
ppl_scratch = math.exp(trainer.history['val_loss'][-1])
print(f'validation perplexity {ppl_scratch:.1f}, '
      f'{math.log2(ppl_scratch) / bytes_per_token:.2f} bits per byte')
```

验证困惑度从 85–100 降到大约 60，每字节比特从 2.3–2.4 降到大约 2.1。

### 与 Kneser–Ney 的比较，以及有效上下文视界（Comparison with Kneser–Ney and Effective Context Horizon）

2.1 每字节比特，和插值 Kneser--Ney 平滑（:numref:`subsec_kneser-ney`）比起来怎么样？:numref:`sec_language-model` 里 Kneser--Ney 三元语法达到的 $1.9$ 每字节比特不能当作标尺：那个数是在全部小写、只留下字母和空格的文本上测的，而本节建模的是原始中篇小说，保留大写、标点和换行。因此我们在完全相同的 50,000 个 BPE 训练词元上拟合 Kneser--Ney $n$ 元语法（$n = 2, 3, 4$），并在 `val[32:]` 上评估：每个词元都作为它那个 32 词元验证窗口的最终目标来打分。

```{.python .input #rnn-implementation-training-6}
first_tokens = d2l.numpy(data.X[:, 0]).tolist()  # First token of each window
train = first_tokens[:data.num_train]
val = first_tokens[data.num_train:data.num_train + data.num_val]
lp_kns = {n: d2l.kneser_ney(train, val, len(data.vocab), n)[32:]
          for n in (2, 3, 4)}
for n, lp in lp_kns.items():
    bits = -sum(lp) / len(lp) / math.log(2)
    print(f'KN {n}-gram: {bits / bytes_per_token:.2f} bits per byte')
lp_kn = lp_kns[3]
```

要在完全相同的留出（held-out）词元 `val[32:]` 上给我们训练好的循环神经网络打分，我们选取验证窗口中的切片 `[start:stop]`，这些窗口的最终目标盖住 `val[32:]`。

```{.python .input #rnn-implementation-comparison-with-kneser-ney-1}
start, stop = data.num_train, data.num_train + data.num_val - 32  # val[32:]
```

让 `model` 在评估模式（evaluation mode）下跑过 `data.X[start:stop]`，每批 1,024 个窗口，就收集到矩阵 `logp`：它是全部 32 个窗口步上、每个位置的目标对数概率（log-probability）。

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab mxnet
X_val = data.X[start:stop].as_in_ctx(d2l.try_gpu())
Y_val = data.Y[start:stop].as_in_ctx(d2l.try_gpu())
logp = d2l.numpy(mnp.concatenate([  # Log-probability of every target
    npx.pick(npx.log_softmax(model(X_val[i:i + 1024])), Y_val[i:i + 1024])
    for i in range(0, len(X_val), 1024)]))
```

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab pytorch
model.eval()
with torch.inference_mode():  # Log-probability of every target
    logp = d2l.numpy(torch.cat([
        F.log_softmax(model(X.to(d2l.try_gpu())), -1).gather(
            -1, Y.to(d2l.try_gpu())[..., None])[..., 0]
        for X, Y in zip(data.X[start:stop].split(1024),
                        data.Y[start:stop].split(1024))]))
```

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab tensorflow
X_val, Y_val = data.X[start:stop], data.Y[start:stop]
logp = d2l.numpy(tf.concat([  # Log-probability of every target
    tf.gather(tf.nn.log_softmax(model(X_val[i:i + 1024], training=False)),
              Y_val[i:i + 1024], batch_dims=2)
    for i in range(0, len(X_val), 1024)], 0))
```

```{.python .input #rnn-implementation-comparison-with-kneser-ney-2}
%%tab jax
model_eval = nnx.view(model, deterministic=True, raise_if_not_found=False)
X_val, Y_val = data.X[start:stop], data.Y[start:stop]
logp = d2l.numpy(jnp.concatenate([  # Log-probability of every target
    jnp.take_along_axis(jax.nn.log_softmax(model_eval(X_val[i:i + 1024])),
                        Y_val[i:i + 1024, :, None], -1)[..., 0]
    for i in range(0, len(X_val), 1024)]))
```

循环神经网络和三元语法得到的平均值几乎相同。它们作出的预测也相同吗？`logp` 的最后一列和 `lp_kn` 给同样的词元 `val[32:]` 打分，因此可以把两个模型逐词元比较。我们也给他们的等权混合（mixture）$0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$ 打分，这是把神经语言模型和基于计数的语言模型合在一起的通常做法 :cite:`Mikolov.Kombrink.Burget.ea.2011`。

```{.python .input #rnn-comparison-with-kneser-ney-and-effective-context-horizon-1}
lp_rnn, lp_tri = logp[:, -1], np.array(lp_kn)
lp_mix = np.logaddexp(lp_rnn, lp_tri) + math.log(0.5)  # 0.5 P_RNN + 0.5 P_KN
for name, lp in [('RNN', lp_rnn), ('KN trigram', lp_tri), ('mixture', lp_mix)]:
    print(f'{name}: {-lp.mean() / math.log(2) / bytes_per_token:.2f} '
          'bits per byte')
print(f'RNN more confident on {np.mean(lp_rnn > lp_tri):.0%} of the tokens')
```

两个模型平均打成平手，但不是逐词元打成平手。循环神经网络在大约一半的词元上给出更高的概率，三元语法则在另一半上更高；混合比三元语法大约少 0.06 每字节比特，并且好过它的两个成员。

混合只有在成员意见不一致的地方才能有收获，因此两个模型关于这段文本学到的东西并不完全相同。这让这场平手更费解，而不是更理所当然。为什么一个读入 32 个词元历史的循环网络，会和只回看两个词元的 Kneser--Ney 三元语法一样，落在几乎相同的 $\approx 2.1$ 每字节比特上？为了看出训练好的循环神经网络实际上用了多少上下文，我们把它在每个窗口位置 $1, \ldots, 32$ 上的平均验证每字节比特，对着 Kneser--Ney 三元语法基线画出来。

```{.python .input #rnn-implementation-comparison-with-kneser-ney-4}
bits = -logp.mean(0) / math.log(2) / bytes_per_token  # One per position
kn_bits = -sum(lp_kn) / len(lp_kn) / math.log(2) / bytes_per_token
positions = np.arange(1, data.num_steps + 1)
d2l.plot(positions, [bits, [kn_bits] * data.num_steps],
         'tokens of context', 'bits per byte', legend=['RNN', 'KN trigram'],
         figsize=(4.5, 3))
print('bits per byte with 1, 2, 3, 4, 8, 32 tokens of context:',
      [round(float(bits[k - 1]), 2) for k in (1, 2, 3, 4, 8, 32)])
```

这条诊断曲线解释了那场平手。增益几乎全部来自第二个上下文词元，它把损失降低大约 0.15，从大约 2.3 每字节比特降到大约 2.14。第三个词元再降大约 0.01 或 0.02，从位置 4 一直到 32，曲线是平的。尽管在前向传播里隐藏状态*可以*依赖于全部 32 个词元，训练好的模型只用到最后两个或三个。

为什么这么少？一种解释是优化（optimization）：本可以教会单元去使用远处词元的梯度，在往回传的每一步上都在缩小，这一点我们在 :numref:`sec_bptt` 里测量。另一种解释是数据：50,000 个训练词元里，关于一个词元、能从它前面超过两个或三个位置上学到的东西，可能很少。上面打印出来的 Kneser--Ney 模型支持第二种解释。它们靠计数来拟合，没有任何会消失的梯度，却在同一个地方饱和（saturate）：三元语法比二元语法（bigram）好 0.15 每字节比特，四元语法比三元语法只改进 0.01。我们的实验无法把这两种解释区分开。干净的检验需要一个梯度能在很长的滞后（lag）上存活的模型，并且在同样的词元上训练；:numref:`chap_modern_rnn` 构造的就是这样的模型。

## 文本生成（Text Generation）

训练完成之后，我们的语言模型经由 `predict` 自回归地生成文本：它先在用户的前缀词元上预热（warm up）隐藏状态，再生成 `num_tokens` 个续写词元，把每一个选中的词元送回去作为下一步的输入（`temperature=0.0` 时取贪心 argmax，否则从按温度（temperature）缩放的 softmax 中采样；见 :numref:`sec_decoding`）。

```{.python .input #rnn-implementation-generating-text-1}
%%tab mxnet
@d2l.add_to_class(RNNLMScratch)  #@save
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]], ctx=device)
        _, state = self.rnn(self.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]], ctx=device)
        rnn_outputs, state = self.rnn(self.embedding(X), state)
        logits = self.output_layer(rnn_outputs)[0, 0]
        if temperature == 0:  # Greedy: the highest-scoring token
            token = logits.argmax()
        else:  # Sample from the softmax of logits / temperature
            token = npx.random.categorical(npx.softmax(logits / temperature))
        outputs.append(int(token))
    return tok.decode(outputs)
```

```{.python .input #rnn-implementation-generating-text-1}
%%tab pytorch
@d2l.add_to_class(RNNLMScratch)  #@save
@torch.inference_mode()  # Generation needs no autograd graph
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]], device=device)
        _, state = self.rnn(self.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]], device=device)
        rnn_outputs, state = self.rnn(self.embedding(X), state)
        logits = self.output_layer(rnn_outputs)[0, 0]
        if temperature == 0:  # Greedy: the highest-scoring token
            token = logits.argmax()
        else:  # Sample from the softmax of logits / temperature
            token = torch.distributions.Categorical(
                logits=logits / temperature).sample()
        outputs.append(int(token))
    return tok.decode(outputs)
```

```{.python .input #rnn-implementation-generating-text-1}
%%tab tensorflow
@d2l.add_to_class(RNNLMScratch)  #@save
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]])
        _, state = self.rnn(self.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]])
        rnn_outputs, state = self.rnn(self.embedding(X), state)
        logits = self.output_layer(rnn_outputs)[0]  # Shape: (1, vocab_size)
        if temperature == 0:  # Greedy: the highest-scoring token
            token = tf.argmax(logits[0])
        else:  # Sample from the softmax of logits / temperature
            token = tf.random.categorical(logits / temperature, 1)[0, 0]
        outputs.append(int(token))
    return tok.decode(outputs)
```

```{.python .input #rnn-implementation-generating-text-1}
%%tab jax
@d2l.add_to_class(RNNLMScratch)  #@save
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    model = nnx.view(self, deterministic=True, use_running_average=True,
                     raise_if_not_found=False)
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]])
        _, state = model.rnn(model.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]])
        rnn_outputs, state = model.rnn(model.embedding(X), state)
        logits = model.output_layer(rnn_outputs)[0, 0]
        if temperature == 0:  # Greedy: the highest-scoring token
            token = logits.argmax()
        else:  # Sample from the softmax of logits / temperature
            token = jax.random.categorical(d2l.get_key(), logits / temperature)
        outputs.append(int(token))
    return tok.decode(outputs)
```

用贪心解码（greedy decoding）（`temperature=0.0`）来测试 `model.predict`：从提示 `'The Time Traveller'` 生成 50 个词元的续写。

```{.python .input #rnn-implementation-generating-text-2}
%%tab mxnet, pytorch
d2l.print_wrapped(repr(model.predict('The Time Traveller', 50,
                                     data.tokenizer, d2l.try_gpu())))
```

```{.python .input #rnn-implementation-generating-text-2}
%%tab tensorflow, jax
d2l.print_wrapped(repr(model.predict('The Time Traveller', 50,
                                     data.tokenizer)))
```

因为贪心解码是确定性（deterministic）的，隐藏状态一旦重访最近出现过的某个短语，就会沿着那个环一直循环下去——这种失败模式我们在 :numref:`sec_decoding` 里研究并加以修正。

## 简洁实现（Concise Implementation）
:label:`sec_rnn-concise`

框架提供的循环层把循环步和时间上的循环融合成优化过的底层计算核（kernel）。下面的 `RNN` 模块与 `RNNScratch` 的接口（interface）和初始化（initialization）一致，`RNNLM` 则子类化 `RNNLMScratch`，换上内置的嵌入层和线性层。

:begin_tab:`mxnet`
Gluon 的循环层保留两个偏置向量，一个给输入项，一个给循环项。二者之和扮演 $\mathbf{b}_\textrm{h}$ 的角色，并且都从零开始。Gluon 默认的激活是修正线性单元（rectified linear unit, ReLU），因此我们改要 tanh。
:end_tab:

:begin_tab:`pytorch`
`nn.RNN` 保留两个偏置向量，一个给输入项，一个给循环项。二者之和扮演 $\mathbf{b}_\textrm{h}$ 的角色，并且都从零开始。
:end_tab:

:begin_tab:`tensorflow`
`SimpleRNN` 接受批量维在前（batch-major）的输入，因此 `forward` 在进去和出来时各做一次转置。和 `RNNScratch` 一样，每个权重各有自己的初始化器对象。
:end_tab:

:begin_tab:`jax`
Flax NNX 用 `SimpleCell` 表示一个普通的循环单元。它吃进一个时间步和显式的隐藏状态，`nnx.RNN` 再把它沿输入序列扫描。单元的输入投影带偏置，循环投影不带，因此这个单元只有一个偏置向量，和 `RNNScratch` 一样。
:end_tab:

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab mxnet
class RNN(d2l.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        # Gluon's default activation is ReLU; use the tanh of RNNScratch
        self.rnn = gluon.rnn.RNN(num_hiddens, activation='tanh')
        self.rnn.initialize(init.Normal(sigma))  # The biases start at zero

    def forward(self, inputs, H=None):
        if H is None:
            H, = self.rnn.begin_state(inputs.shape[1], ctx=inputs.ctx)
        outputs, (H, ) = self.rnn(inputs, (H, ))
        return outputs, H
```

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab pytorch
class RNN(d2l.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.rnn = nn.RNN(num_inputs, num_hiddens)
        for name, param in self.rnn.named_parameters():
            if name.startswith('weight'):
                nn.init.normal_(param, std=sigma)
            else:  # Both bias vectors start at zero
                nn.init.zeros_(param)

    def forward(self, inputs, H=None):
        return self.rnn(inputs, H)
```

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab tensorflow
class RNN(d2l.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal
        self.rnn = tf.keras.layers.SimpleRNN(
            num_hiddens, kernel_initializer=normal(stddev=sigma),
            recurrent_initializer=normal(stddev=sigma),
            return_sequences=True, return_state=True)

    # Keras builds the layer by calling `call` with named arguments, which
    # `Module.call(X, *args)` cannot pass on, so we name the state here
    def call(self, inputs, H=None, training=None):
        return self.forward(inputs, H)

    def forward(self, inputs, H=None):
        # The keras layer is batch-major: transpose in and out
        outputs, H = self.rnn(tf.transpose(inputs, perm=[1, 0, 2]), H)
        return tf.transpose(outputs, perm=[1, 0, 2]), H
```

```{.python .input #rnn-implementation-concise-implementation-1}
%%tab jax
class RNN(nnx.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01, rngs=None):
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        self.num_inputs, self.num_hiddens = num_inputs, num_hiddens
        self.sigma = sigma
        normal = nnx.initializers.normal(sigma)
        cell = nnx.SimpleCell(num_inputs, num_hiddens, kernel_init=normal,
                              recurrent_kernel_init=normal, rngs=rngs)
        self.rnn = nnx.RNN(cell, time_major=True, return_carry=True,
                           rngs=rngs)

    def __call__(self, inputs, H=None):
        H, outputs = self.rnn(inputs, initial_carry=H)
        return outputs, H
```

:begin_tab:`pytorch`
`nn.Embedding` 默认从 $\mathcal{N}(0, 1)$ 抽取各行；`nn.Linear` 的权重则被显式设置。
:end_tab:

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab mxnet
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def init_params(self):
        self.emb = nn.Embedding(self.vocab_size, self.rnn.num_inputs,
                                weight_initializer=init.Normal(1))
        self.linear = nn.Dense(self.vocab_size, flatten=False,
                               weight_initializer=init.Normal(self.sigma))
        # The recurrent layer initializes itself (d2l.RNN) or is initialized
        # by its owner; here we initialize only the layers defined here
        self.emb.initialize()
        self.linear.initialize()

    def embedding(self, X):
        return self.emb(X.T)

    def output_layer(self, hiddens):
        return d2l.swapaxes(self.linear(hiddens), 0, 1)
```

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab pytorch
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def init_params(self):
        self.emb = nn.Embedding(self.vocab_size, self.rnn.num_inputs)
        self.linear = nn.Linear(self.rnn.num_hiddens, self.vocab_size)
        nn.init.normal_(self.linear.weight, std=self.sigma)
        nn.init.zeros_(self.linear.bias)

    def embedding(self, X):
        return self.emb(X.T)

    def output_layer(self, hiddens):
        return d2l.swapaxes(self.linear(hiddens), 0, 1)
```

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab tensorflow
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def init_params(self):
        normal = tf.keras.initializers.RandomNormal
        self.emb = tf.keras.layers.Embedding(
            self.vocab_size, self.rnn.num_inputs,
            embeddings_initializer=normal(stddev=1))
        self.linear = tf.keras.layers.Dense(
            self.vocab_size, kernel_initializer=normal(stddev=self.sigma))

    def embedding(self, X):
        return self.emb(tf.transpose(X))

    def output_layer(self, hiddens):
        return d2l.transpose(self.linear(hiddens), (1, 0, 2))
```

```{.python .input #rnn-implementation-concise-implementation-2}
%%tab jax
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0,
                 rngs=None):
        d2l.Classifier.__init__(self)
        self.save_hyperparameters(ignore=['rnn', 'rngs'])
        self.rnn = rnn
        rngs = nnx.Rngs(random.getrandbits(32)) if rngs is None else rngs
        sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.emb = nnx.Embed(vocab_size, rnn.num_inputs,
                             embedding_init=nnx.initializers.normal(1.0),
                             rngs=rngs)
        self.linear = nnx.Linear(
            rnn.num_hiddens, vocab_size,
            kernel_init=nnx.initializers.normal(sigma), rngs=rngs)
        self.drop = nnx.Dropout(dropout, rngs=rngs)
        self.emb_drop = nnx.Dropout(emb_dropout, rngs=rngs)

    def embedding(self, X):
        return self.emb(X.T)

    def output_layer(self, hiddens):
        return d2l.swapaxes(self.linear(hiddens), 0, 1)
```

为了核验这个高层实现，我们用同一组超参数（hyperparameter）实例化 `RNN` 和 `RNNLM`（$d = 512$，$h = 128$，以及暂退法）。

```{.python .input #rnn-implementation-concise-implementation-3}
%%tab pytorch, mxnet, jax
rnn = RNN(num_inputs=512, num_hiddens=128)
model = RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
              emb_dropout=0.1)
```

```{.python .input #rnn-implementation-concise-implementation-3}
%%tab tensorflow
with d2l.try_gpu():
    rnn = RNN(num_inputs=512, num_hiddens=128)
    model = RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                  emb_dropout=0.1)
```

现在以 `gradient_clip_val=1` 把 `RNNLM` 训练 10 轮。融合后的循环计算核所用的墙钟时间（wall-clock time），只是从零实现的一个零头。

```{.python .input #rnn-implementation-concise-implementation-5}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

最后，我们报告简洁模型的验证困惑度 `ppl_concise`，以及从 `'The Time Traveller'` 出发的 30 个词元贪心续写。

```{.python .input #rnn-implementation-concise-implementation-6}
%%tab pytorch, mxnet
ppl_concise = math.exp(trainer.history['val_loss'][-1])
pred = model.predict('The Time Traveller', 30, data.tokenizer, d2l.try_gpu())
d2l.print_wrapped(f'perplexity {ppl_concise:.1f}, {pred!r}')
```

```{.python .input #rnn-implementation-concise-implementation-6}
%%tab tensorflow, jax
ppl_concise = math.exp(trainer.history['val_loss'][-1])
pred = model.predict('The Time Traveller', 30, data.tokenizer)
d2l.print_wrapped(f'perplexity {ppl_concise:.1f}, {pred!r}')
```

## 小结

循环神经网络用在所有时间步上共享的权重，由当前输入和前一个状态更新一个固定大小的隐藏状态。每一步的内存和计算因此保持常数，代价是把历史压缩进一个有损的状态向量。循环神经网络语言模型把一张嵌入表、一个 $\tanh$ 循环单元，以及词表规模的输出投影配在一起（我们这个基线 89% 的参数在这里），并用教师强制来训练，以最小化逐词元的交叉熵。全局梯度裁剪（:eqref:`eq_grad_clipping`）防止梯度爆炸（exploding gradient）的尖峰在很大学习率下把训练带离轨道。在《时间机器》上，更宽的嵌入加上暂退法，把 SGD 训练的循环神经网络带到 $\approx 2.1$ 每字节比特，与插值 Kneser--Ney 三元语法打成平手：训练好的普通（vanilla）循环神经网络实际上只用到上下文的最后两个或三个词元。:numref:`sec_bptt` 测量它的梯度能传到多远。

## 练习

1. **把输入乘积拆开。** 令 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ 与 $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ 为 :eqref:`rnn_h_with_state` 中的输入和状态。
    1. 训练时，一个窗口的输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 在算出第一个时间步之前就全部已知。两个乘积 $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$ 之中，哪一个可以对全部 $T$ 步用一次矩阵乘法算完？它的两个因子各是什么形状？哪一个必须留在按时间步推进的顺序循环里，为什么？
    1. 把留在循环里的每步运算量，与拼接形式 $[\mathbf{X}_t, \mathbf{H}_{t-1}]$ 的每步运算量比较。生成时，第 $t$ 步的输入是第 $t-1$ 步生成的词元。分开来写的这种优势，在生成时还在吗？
   :exlabel:`ex_rnn-input-product`

1. **曝光偏差（exposure bias）。** 教师强制（:numref:`subsec_teacher-forcing`）让训练的每一步都以真实前缀为条件，而生成时每一步以模型自己更早的输出为条件。由此产生的错位称为*曝光偏差* :cite:`Ranzato.Chopra.Auli.ea.2016`。
    1. 假设生成时每个词元都从模型的下一个词元分布中采样，并且只要前缀是对的，模型就给正确的下一个词元赋予概率 $1 - \epsilon$。$T$ 个生成词元里一个错误都没有的概率是多少？对 $\epsilon = 0.01$ 和 $T = 100$ 算出它。
    1. *计划采样*（scheduled sampling）:cite:`Bengio.Vinyals.Jaitly.ea.2015` 在训练期间就把模型暴露给它自己的输出：每一步都以某个概率，用从上一步的模型预测中采样得到的词元代替真实词元作为输入。这样做放弃了 :numref:`subsec_teacher-forcing` 所依赖的教师强制的哪一条性质？一个训练窗口的计算因此怎样改变？

1. **递推里面的一个窗口。** 神经 $n$ 元语法读入最后 $m$ 个输入嵌入构成的固定窗口。在 :eqref:`rnn_h_with_state` 中取 $\phi$ 为恒等（identity），$\mathbf{b}_\textrm{h} = \mathbf{0}$，并给状态 $h = md$ 个单元。
    1. 选取 $\mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{W}_{\textrm{hh}}$，使得从 $\mathbf{H}_0 = \mathbf{0}$ 出发，对每一个 $t \geq m$，状态都是拼接 $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$。
    1. 证明 $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$，并解释为什么这意味着早于 $m$ 步的任何输入都不影响 $\mathbf{H}_t$。
    1. 当 $d = 256$、$m = 20$ 时，这个构造需要多少个状态单元？解释一个状态只有 256 个单元的循环神经网络，必须改做什么，而不是把这个窗口存下来。

1. [code] **把嵌入查找写成乘积。** 令 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 为一张嵌入表，$\mathbf{x}$ 保存一个 $b$ 个词元的小批量的词元编号。
    1. 把输入算两遍：一遍按 $\mathbf{x}$ 的下标选取 $\mathbf{E}$ 的行，一遍把 $\mathbf{x}$ 的 $b \times |\mathcal{V}|$ 独热矩阵与 $\mathbf{E}$ 相乘，并检查二者一致。对 $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$、$d = b = 256$ 给两种算法计时，并说明每一种的运行时间怎样随 $|\mathcal{V}|$ 增长。
    1. 用自动微分（automatic differentiation）对 $\mathbf{E}$ 求被选中各行全部元素之和的导数。梯度的哪些行非零？某个词元在小批量里出现多次时，对应的那一行里是什么？对 $|\mathcal{V}| = 10^4$、均匀随机抽取的 $b = 256$ 个编号，估计收到非零梯度的行占多大比例。

1. **超出任何窗口的奇偶性。** ● 令 $x_1, x_2, \ldots$ 为一条比特序列，第 $t$ 步希望得到的输出是 $x_1 + \cdots + x_t$ 的奇偶性。
    1. 证明：无论有限的 $m$ 取多少，任何只读取最后 $m$ 个输入的模型，都无法在一条长于 $m$ 的序列的每一步上都给出正确输出。
    1. 令 $\phi$ 为阈值激活（threshold activation）。构造一个形如 :eqref:`rnn_h_with_state`、有两个隐藏单元的循环神经网络，使它的输出在任意序列长度的每一步都等于奇偶性。给出权重，并说明一个隐藏单元不够。
    1. 为了使此后所有步的输出都正确，隐藏状态必须保留关于 $x_1, \ldots, x_t$ 的多少比特信息？把这一点与 :numref:`subsec_rnn-constant-memory` 里把状态描述成一份有损的、固定大小的摘要联系起来。

1. [code] **梯度裁剪消融（ablation）。** 只要 `gradient_clip_val` 为正，`d2l.Trainer` 就施加投影 :eqref:`eq_grad_clipping`。
    1. 记录第一轮每一次更新在裁剪之前的梯度范数，并把它画出来。裁剪多久起一次作用，在什么时候起作用？
    1. 本节大多数未裁剪的运行在 `lr=4` 时发生了跳跃。把学习率减半，直到连续三次未裁剪的运行在训练中验证困惑度都不再跳跃。十轮之后，它们的验证困惑度与 `lr=4` 的那次裁剪运行相比如何？那么，裁剪使什么成为可能？
    1. 在 `RNNScratch` 里用 ReLU 替换 $\tanh$ 再训练，有裁剪和无裁剪各做一次。还需要裁剪吗？用隐藏状态的取值范围，解释它和 $\tanh$ 单元的差别。

1. [code] **用得上的历史。** 每个训练窗口都从零状态出发，因此模型从未被训练去使用超过 `num_steps` 个词元的上下文，而按位置画出的损失表明它用到的还要少得多。`predict` 则相反，它把状态带着穿过整个前缀和每一个生成的词元。用两种方式，在 512 个连续的验证词元上评估训练好的模型：像训练时那样每 32 个词元把状态重置为零，以及让状态穿过全部 512 个词元。比较二者的平均交叉熵。一直携带的状态是有帮助、有损害，还是没有差别？这个答案说明，模型在它的训练视界之外到达的是什么样的状态？

1. [code] **Adam。** 用 :numref:`sec_adam` 的 Adam 优化器代替 SGD，来训练带更宽嵌入的那个模型：子类化 `RNNLMScratch`，重写 `configure_optimizers`，使它返回学习率为 0.003 的 Adam，并把裁剪保持为 1。
    1. 取 `emb_dropout=0.2`，像上面的比较那样为词元 `val[32:]` 打分，并把它的每字节比特与 SGD 模型、Kneser–Ney 三元语法和四元语法，以及 $\lambda = 0.5$ 时循环神经网络与三元语法的混合相比较。
    1. 在 `emb_dropout=0.1` 和 0.2 两种设置下，记录每一轮之后的验证损失。它在哪一轮最低？那之后又发生什么？
    1. 再次测量训练期间嵌入行移动了多远。为什么 Adam 把它们移动得比 SGD 更远？

1. [code] **词表大小与每字节比特。** ● 用更宽的嵌入，在 `d2l.TimeMachine` 里对 `vocab_size` 为 512、1,024、2,048 和 4,096 重新训练模型。窗口的个数取决于词表大小，因此按比例来划分：每个数据集先构建一次，读出 `n = len(data.X)`，再用 `num_train=int(0.8 * n)` 和 `num_val=n - int(0.8 * n)` 重新构建。（若在事后设置 `data.num_train`，就会跳过那个使验证词元不进入训练目标的步骤。）于是每个模型都在大约同一段文本上训练和验证。它们的逐词元困惑度不可比，所以用每字节比特来比较。
    1. 哪个词表大小给出最低的每字节比特？
    1. 嵌入表和输出层的参数量，以及语料按词元计的长度，怎样随词表大小变化？这些效应里，哪一个最能解释你测到的趋势？

1. [code] **跨书泛化（cross-book generalization）。** ● 子类化 `d2l.TimeMachine` 并重写 `_download`，使它返回 H. G. Wells 另一部小说的文本，例如《世界大战》（*The War of the Worlds*）（古腾堡计划（Project Gutenberg）电子书 36）。在这部小说上训练分词器（tokenizer）和模型。
    1. 在这部小说自己的留出文本上，以及在《时间机器》上评估该模型，两处都用这部新小说的词元化器来编码。报告两者的困惑度和每字节比特。
    1. 记 $s = \log_2(\textrm{ppl})$ 为逐词元的惊异度（surprisal），$b$ 为被评估文本的每个词元字节数，于是每字节比特是 $s / b$。《时间机器》（TM）上的每字节比特，与这部新小说的留出文本（own）上的每字节比特之比，分解为
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       第一个因子反映模型的预测，第二个反映词元化器的压缩。把两个因子都测出来。哪一个离 1 更远？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/336)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/486)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1052)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18014)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.4]{.kicker}

循环神经网络<br>**隐藏状态递推 · 权重共享 · 常数内存 · 教师强制 · 梯度裁剪 · 与 Kneser–Ney 的比较 · 框架接口**
:::
:::

::: {.slide title="为什么固定窗口的神经模型会撞上视界之墙（Why Fixed-Window Neural Models Hit a Horizon Wall）"}
[动机与潜变量自回归状态]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_t \mid x_{<t}) \approx P(x_t \mid \mathbf{h}_{t-1}), \qquad \mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$

- **参数量线性增长，并且有硬截断：** 把 $m$ 个宽度为 $d$ 的嵌入拼接起来，每多一个滞后就增加 $d \times h$ 个权重（在 $d=64, h=128$ 时为 $+8{,}192$），对词元 $t - m - 1$ 却仍然看不见。
- **共享权重的循环状态：** **循环神经网络**把前缀压缩成固定大小的向量 $\mathbf{h}_t \in \mathbb{R}^h$，每一步用共享权重更新——在任何长度 $T$ 上，参数量和每步计算都保持 $O(1)$。
:::

::: {.col .fig}
@fig:ch08-rnn-window-vs-recurrent-params
:::
:::
:::

::: {.slide title="从多层感知机的隐藏层到循环状态（From an MLP Hidden Layer to a Recurrent State）"}
[循环层的公式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}
\mathbf{H}_t &= \phi(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \\
\mathbf{O}_t &= \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}
\end{aligned}$$

- **小批量的约定：** 批量大小 $b$，嵌入宽度 $d$，隐藏状态大小 $h$，词表大小 $q = |\mathcal{V}|$，非线性 $\phi = \tanh$。
- **五个共享的参数张量：** $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ 从 $\mathbf{H}_0 = \mathbf{0}$ 起，在每一个时间步上重复使用。
:::

::: {.col .fig}
@fig:ch08-rnn-cell-dimensions
:::
:::
:::

::: {.slide title="用共享权重把循环神经网络沿时间展开（Unrolling an RNN Across Time with Shared Weights）"}
[沿时间展开，以及状态的持续]{.kicker}

沿 $T$ 个时间步展开之后，循环神经网络就是一个 $T$ 层深的前馈网络，每一层都共享同一套权重 $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$：

::: {.cols .vc}
::: {.col}
- **一维标量脉冲的踪迹：** 考虑 $h_t = \tanh(x_t + 0.5\,h_{t-1})$，$h_0 = 0$，脉冲 $(x_1, x_2, x_3) = (1, 0, 0)$：
  - $t = 1$：$h_1 = \tanh(1 + 0) = 0.76$
  - $t = 2$：$h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$
  - $t = 3$：$h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$
- **循环记忆的持续：** 即便输入回到 $0$，最初的脉冲仍随时间留存，衰减速率由 $\mathbf{W}_{\textrm{hh}}$ 决定。
:::

::: {.col .fig}
![](../img/mdl-rnn-unfolded.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="拼接输入与成批的输入投影（Concatenated Inputs vs. Batched Input Projections）"}
[线性代数与系统上的优化]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{X}_t, \mathbf{H}_{t-1}] \begin{bmatrix} \mathbf{W}_{\textrm{xh}} \\ \mathbf{W}_{\textrm{hh}} \end{bmatrix} = \mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$$

- **为什么把两个乘积分开：** 教师强制的训练里，窗口的全部 $T$ 个输入 $\mathbf{X}_1, \ldots, \mathbf{X}_T$ 事先已知。
- **把 $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ 提到循环之外：** 框架把全部 $T$ 步的输入投影合成一次 $(Tb \times d) \times (d \times h)$ 的 GPU 通用矩阵乘（GEMM），按 $t$ 推进的顺序循环里只留下 $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$。
:::

::: {.col .fig}
@fig:ch08-rnn-batched-input-gemm
:::
:::
:::

::: {.slide title="表达能力与 512 字节的状态瓶颈（Expressive Power and the 512-Byte State Bottleneck）"}
[理论上的能力，对上系统上的瓶颈]{.kicker}

用递归的隐藏状态替换有限窗口，就在**无界的视界**和**有限的状态带宽**之间形成一种根本的权衡：

- **任何有限窗口 $m$ 都不可能完成的任务（奇偶性）：** 假设模型必须在每一步 $t$ 输出比特的累计和 $x_1 + \cdots + x_t$ 是偶数还是奇数。翻转比特 $x_{t-m}$ 会翻转第 $t$ 步的真实奇偶性，却不改变最后 $m$ 个比特 $(x_{t-m+1}, \ldots, x_t)$，因此*每一个* $m$ 窗口模型都会在长度 $T > m$ 的序列上失败。一个 2 单元的阈值循环神经网络则能对任意 $T$ 解决奇偶性。
- **512 字节的常数内存占用：** 因为 $\mathbf{H}_t$ 只依赖于 $(\mathbf{H}_{t-1}, \mathbf{X}_t)$，推理时更老的激活可以丢掉。$h = 128$ 个 `float32` 单元时，一条序列的全部状态占 **$128 \times 4 = 512$ 字节**，无论前缀是 10 个词元还是 $10^6$ 个词元。
- **有损压缩的瓶颈：** 从整个过去记住的每一处细节，都必须挤过这 512 字节——记下新信息，就不可避免地覆盖更老的状态维度（与注意力不同，后者的键值缓存（key–value cache, KV cache）按 $O(T)$ 增长）。
:::

::: {.slide title="循环神经网络语言模型的架构与教师强制（RNN Language Model Architecture & Teacher Forcing）"}
[端到端的语言模型流水线]{.kicker}

循环神经网络语言模型把循环单元夹在输入嵌入表 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 和词表规模的输出层 $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ 之间：

::: {.cols .vc}
::: {.col}
- **逐步的前向流水线：**
  1. **嵌入查找：** 词元编号 $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ 选出行 $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$（等价于独热乘法 $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$，在 $O(1)$ 时间内完成，不必去乘那些零）。
  2. **循环状态更新：** $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$。
  3. **下一个词元的分布：** $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$。
- **教师强制：** 训练时，第 $t$ 步收到的始终是语料里的**真实词元** $x_t$，因此一个窗口里全部 $T$ 个交叉熵损失可以一次算完。
:::

::: {.col .fig}
![](../img/mdl-rnn-lm-shift.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数和浮点运算究竟落在哪里（Where Do the Parameters and FLOPs Actually Live?）"}
[参数与计算量的账目]{.kicker}

::: {.cols .vc}
::: {.col}
- **基线模型（$|\mathcal{V}| = 1{,}027, d = 64, h = 128$）：** 共 $222{,}915$ 个参数，每个词元 $156{,}032$ 次乘加（MAC）。
- **循环单元很小（参数的 $11.1\%$）：** $\mathbf{W}_{\textrm{xh}}$（$8{,}192$）与 $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$（$16{,}512$）一共只有 $24{,}704$ 个参数，占计算量的 $15.8\%$。
- **词表层占主导（参数的 $88.9\%$）：** 嵌入 $\mathbf{E}$（$65{,}728$ 个参数，$O(1)$ 的收集）和输出投影 $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$（$132{,}483$ 个参数，占浮点运算次数的 $84.2\%$）主导了这笔账。
:::

::: {.col .fig .big}
@fig:ch08-rnn-param-flop-breakdown
:::
:::
:::

::: {.slide title="从零实现循环单元（Implementing the Recurrent Cell from Scratch）"}
[从零实现]{.kicker}

`RNNScratch` 把 $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}} \sim \mathcal{N}(0, \sigma^2)$ 按 $\sigma = 0.01$ 初始化（于是初始谱半径 $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$，保证一开始就稳定地衰减），并沿着形状为 `(num_steps, batch_size, num_inputs)` 的 `inputs` 最前面的时间轴做循环：

@-rnn-implementation-the-recurrent-cell-1
:::

::: {.slide title="从零实现循环单元（续）（Implementing the Recurrent Cell from Scratch (cont.)）"}
[从零实现]{.kicker}

@-rnn-implementation-the-recurrent-cell-2
:::

::: {.slide title="嵌入查找与成批的输出投影（Embedding Lookup and Batched Output Projection）"}
[从零开始的语言模型封装]{.kicker}

`RNNLMScratch` 把批量维在前、形状为 `(b, T)` 的词元编号 `X` 转置成时间维在前（time-major）的 `(T, b)`，再去取 `self.E`（$\mathcal{N}(0, 1)$），然后运行 `self.rnn`，并把堆叠起来的全部隐藏状态 `(b, T, h)` 用一次成批的矩阵乘积投影成 logit `(b, T, |V|)`：

@-rnn-implementation-from-token-ids-to-embeddings-2
:::

::: {.slide title="嵌入查找与成批的输出投影（续）（Embedding Lookup and Batched Output Projection (cont.)）"}
[从零开始的语言模型封装]{.kicker}

@-rnn-implementation-the-output-layer-1

::: {.d2l-note}
**核验初始困惑度：** 因为 $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$ 且 $\mathbf{b}_{\textrm{q}} = \mathbf{0}$，未训练的模型输出接近零的 logit，从而得到均匀概率 $1/|\mathcal{V}|$、交叉熵 $\approx \log(1{,}027) = 6.93$ 奈特（nat），初始困惑度 $\approx 1{,}027$。
:::
:::

::: {.slide title="全局梯度范数裁剪稳住更新（Global Gradient Norm Clipping Stabilizes Updates）"}
[优化上的保险]{.kicker}

::: {.cols .vc}
::: {.col}
@-rnn-implementation-gradient-clipping
:::

::: {.col .fig}
$$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\|\mathbf{g}\|}\right)\mathbf{g}$$

@fig:ch08-rnn-grad-clipping-ball

- **径向的球投影：** 把全局欧氏梯度范数 $\|\mathbf{g}\|$ 封顶在 $\theta$，而不扭曲更新方向，避免罕见的雅可比尖峰把权重抛出吸引盆（basin）。
:::
:::
:::

::: {.slide title="带裁剪地训练普通循环神经网络基线（Training the Plain RNN Baseline with Clipping）"}
[基线训练与每字节比特评估]{.kicker}

::: {.cols .vc}
::: {.col}
我们在 $50{,}000$ 个重叠的 32 词元窗口上训练这个 222,915 个参数的基线（$d = 64, h = 128$，不用暂退法，`batch_size = 1024`），SGD 共 10 轮，学习率 $\eta = 4$，全局梯度裁剪 $\theta = 1$：

@!rnn-implementation-training-4

@!rnn-implementation-training-5

- **截断的窗口状态：** 每个 32 词元的窗口都把 $\mathbf{H}_0 = \mathbf{0}$ 初始化，从而把反向传播封顶在 32 步。
- **收敛：** 颠簸的第一轮之后，验证困惑度从 $1{,}027$ 降到大约 $85$–$100$；困惑度 $95$ 对应 $\log_2(95) / 2.78 \approx 2.36$ 每字节比特（与此同时训练损失降得更快，因为这 223k 个参数在过拟合 50k 个词元）。
:::

::: {.col .fig}
@!rnn-implementation-training-3
:::
:::
:::

::: {.slide title="消融：不裁剪时的灾难性不稳定（Ablation: Catastrophic Instability Without Clipping）"}
[为什么梯度裁剪必不可少]{.kicker}

为了单独看梯度裁剪的作用，我们在 $\eta = 4$ 下训练三个全新的、未裁剪的同一模型实例，并把它们的验证困惑度轨迹对着裁剪过的基线画出来：

::: {.cols .vc}
::: {.col}
@!rnn-implementation-a-plain-model-3

- **剧烈的尖峰：** 没有 $\theta = 1$ 的裁剪时，爆炸的梯度步把参数抛出吸引盆，有些运行里验证困惑度会冲到远远超过未训练水平 $1{,}027$ 的地方。
- **最终收敛不可靠：** $\eta = 4$ 下大多数未裁剪的运行，结束时高于裁剪模型困惑度的两倍。
:::

::: {.col .fig}
@!rnn-implementation-a-plain-model-4
:::
:::
:::

::: {.slide title="为什么稀疏的嵌入行在 SGD 下几乎不动（Why Sparse Embedding Rows Barely Move Under SGD）"}
[诊断 SGD 的嵌入瓶颈]{.kicker}

SGD 十轮之后，在 $\mathbf{E}$ 全部 1,027 行上测量相对欧氏距离 $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$，就会暴露出一个醒目的优化瓶颈：

@!rnn-implementation-embeddings-under-sgd-2

- **稀疏与稠密的梯度累积：** 稠密权重 $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ 累积一个小批量里全部 $b \times T = 1{,}024 \times 32 = 32{,}768$ 个词元位置的梯度贡献，而嵌入行 $\mathbf{E}_i$ *只*从词元 $i$ 出现的那少数几个位置收到梯度。
- **为什么等步长的 SGD 在 $\mathbf{E}$ 上停住：** 除以 $32{,}768$ 之后，罕见和中等频率的词元行只得到很小的更新（十轮里平均一行大约移动其长度的 $4\%$），因此 $\mathbf{E}$ 大体上像一份冻住的随机投影（Adam 这类自适应优化器会重新缩放逐坐标的方差，从而迅速移动 $\mathbf{E}$）。
- **SGD 里的补救：** 把随机嵌入基从 $d = 64 \to 512$ 加宽，使 $\mathbf{W}_{\textrm{xh}}$ 读到的特征丰富 $8\times$，并加上暂退法（`emb_dropout = 0.1`，`dropout = 0.5`）来抑制过拟合。
:::

::: {.slide title="更宽的嵌入加上暂退法达到约 2.1 每字节比特（Wider Embeddings + Dropout Reach ~2.1 Bits/Byte）"}
[正则化后的更宽模型]{.kicker}

用 $d = 512$、$h = 128$、`emb_dropout = 0.1` 和 `dropout = 0.5`（$740{,}355$ 个参数），在完全相同的 SGD 日程（$\eta = 4, \theta = 1$，10 轮）下训练 `RNNLMScratch`，把验证困惑度削掉三分之一：

::: {.cols .vc}
::: {.col}
@!rnn-implementation-a-wider-embedding-with-dropout-3

- **过拟合被压住：** 与未正则化的 $d = 64$ 基线不同，暂退法让训练曲线和验证曲线靠在一起：10 轮之后两种损失大约相差 $0.3$ 奈特，而不是大约 $1$。
- **验证上的改进：** 验证困惑度从 $85\text{--}100$ 降到 $\sim 60$，每字节比特从 $2.3\text{--}2.4$ 降到 $\mathbf{\approx 2.1\text{ bpb}}$。
:::

::: {.col .fig}
@!rnn-implementation-a-wider-embedding-with-dropout-2
:::
:::
:::

::: {.slide title="用 Kneser–Ney 的 n 元语法给循环神经网络做基准（Benchmarking the RNN Against Kneser–Ney n-Grams）"}
[神经模型对上经典的计数基线]{.kicker}

我们训练好的循环神经网络（$\approx 2.1$ 每字节比特）与插值 Kneser–Ney $n$ 元语法（$n = 2, 3, 4$）相比如何？这些 $n$ 元语法在完全相同的 50,000 个 BPE 词元上训练，并在 `val[32:]` 上评估。

@!rnn-implementation-training-6

- **在 $\approx 2.1$ 每字节比特上实质上打成平手：** 32 词元窗口的循环神经网络，与只回看 2 或 3 个词元的 Kneser–Ney 三元语法（$2.09$ 每字节比特）和四元语法（$2.08$ 每字节比特）并排站在一起。
- **互补的错误（Mikolov 等人，2011）：** 即便总体的每字节比特几乎相等，循环神经网络（连续的语义表示）和 Kneser–Ney（精确的词汇特异性）各自在 $\approx 50\%$ 的验证词元上胜过对方；$50/50$ 的混合 $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$ 比单独的三元语法好 $\approx 0.06$ 每字节比特。
:::

::: {.slide title="诊断循环神经网络的有效上下文视界（Diagnosing the RNN's Effective Context Horizon）"}
[为什么循环神经网络与三元语法打成平手]{.kicker}

::: {.cols .vc}
::: {.col}
为了弄清为什么喂进 32 个词元历史的循环网络没能甩开三元语法，我们把验证每字节比特按窗口位置 $k \in \{1, \ldots, 32\}$ 分开来画（位置 $k$ 以 $k$ 个词元的上下文为条件）：

- **从 $k = 1 \to 2$ 陡降，然后走平：** 验证损失从 1 个词元上下文时的 $\approx 2.3$ 每字节比特降到 2 个词元时的 $\approx 2.14$ 每字节比特，在 3 个词元时再降 $0.01$–$0.02$，然后**从位置 4 到位置 32 一直停在 $\approx 2.12$ 每字节比特**。
- **两种候选原因，这里没有分开：** *优化*：梯度每往回一步就变弱（§{sec_bptt}）；*数据*：不用梯度的 Kneser–Ney 计数在同一个地方饱和（$n = 2, 3, 4$ 时为 $2.24 \to 2.09 \to 2.08$ 每字节比特），因此 50,000 个词元里可能没有多少更长程的信号。
:::

::: {.col .fig}
@!rnn-implementation-comparison-with-kneser-ney-4
:::
:::
:::

::: {.slide title="自回归文本生成与贪心循环（Autoregressive Text Generation and Greedy Loops）"}
[推理与推演时的行为]{.kicker}

`predict` 先跑一个**前缀预热循环**，把用户提示里的词元一个一个送进去以建立 $\mathbf{H}_t$，再跑一个**自回归生成循环**，把每一个新选出的词元送回去，作为下一步的输入：

@-rnn-implementation-generating-text-1
:::

::: {.slide title="自回归文本生成与贪心循环（续）（Autoregressive Text Generation and Greedy Loops (cont.)）"}
[推理与推演时的行为]{.kicker}

@!rnn-implementation-generating-text-2

::: {.d2l-note .warn}
**为什么贪心解码（`temperature=0.0`）会打转：** 循环更新和 $\operatorname*{argmax}_i o_i$ 都是确定性函数，因此隐藏状态 $\mathbf{H}_t$ 一旦重访靠近早先某个短语的状态，轨迹就会锁进一个无限的周期环（§{sec_decoding}）。
:::
:::

::: {.slide title="用框架的循环神经网络计算核做简洁实现（Concise Implementation with Framework RNN Kernels）"}
[高层框架 API]{.kicker}

框架内置的循环神经网络层，用一个融合的计算核替换我们那个 Python 的 `for X in inputs:` 循环：

@-rnn-implementation-concise-implementation-1
:::

::: {.slide title="用框架的循环神经网络计算核做简洁实现（续）（Concise Implementation with Framework RNN Kernels (cont.)）"}
[高层框架 API]{.kicker}

`RNNLM` 换上内置的嵌入层和稠密层：

@-rnn-implementation-concise-implementation-2
:::

::: {.slide title="核验简洁版 RNNLM 的训练与困惑度（Verifying Concise RNNLM Training & Perplexity）"}
[等价性与加速]{.kicker}

把权重初始化配齐（单元和输出权重为 $\mathcal{N}(0, 0.01^2)$，嵌入为 $\mathcal{N}(0, 1)$），就复现出验证困惑度（$\sim 60$）和打转的贪心推演，而运行时间只是 Python 循环的一个零头：

::: {.cols .vc}
::: {.col}
@-rnn-implementation-concise-implementation-3

@!rnn-implementation-concise-implementation-6
:::

::: {.col .fig}
@!rnn-implementation-concise-implementation-5
:::
:::
:::

::: {.slide title="概念检查：形状、缩放与上下文视界（Concept Check: Shapes, Scaling & Context Horizon）"}
[检验你的理解]{.kicker}

检验你对循环神经网络的参数缩放、成批投影和模型集成掌握得如何：

1. **把隐藏状态维数加倍（$h: 128 \to 256$）：** 若把 $h$ 从 $128$ 加倍到 $256$，同时保持 $d = 64$、$|\mathcal{V}| = 1{,}027$，那么 (a) $\mathbf{E}$、(b) $\mathbf{W}_{\textrm{xh}}$ 与 $\mathbf{W}_{\textrm{hq}}$、(c) $\mathbf{W}_{\textrm{hh}}$ 的参数量，各自按哪个确切的因子（$1\times, 2\times, 4\times$）缩放？
2. **训练与推理时的成批输入投影：** 在 $T = 32$ 步的窗口上做教师强制训练时，我们可以在时间循环之前，用一次矩阵乘积算出全部 32 步的 $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$。为什么这个优化在 32 步的自回归文本生成期间*不适用*？
3. **为什么 50/50 的概率混合能压住惊异度：** 假设在词元 $A$ 上，$P_{\textrm{RNN}}(A) = 0.50$、$P_{\textrm{KN}}(A) = 0.02$，而在词元 $B$ 上，$P_{\textrm{RNN}}(B) = 0.02$、$P_{\textrm{KN}}(B) = 0.50$。比较每个单独模型的总惊异度比特 $-\log_2 P(A) - \log_2 P(B)$，以及它们的线性混合 $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$。

:::

::: {.slide title="概念检查：形状、缩放与上下文视界（答案）（Concept Check: Shapes, Scaling & Context Horizon (Answers)）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **(a) $1\times$**（$\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 与 $h$ 无关）；**(b) $2\times$**（$\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ 与 $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ 随 $h$ 线性缩放）；**(c) $4\times$**（$\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$ 按 $h^2$ 二次缩放：$16{,}384 \to 65{,}536$）。
2. **顺序上的因果依赖：** 生成时，输入词元 $x_{t+1}$ 要等第 $t$ 步算完 $\mathbf{H}_t$、投影出 $\mathbf{O}_t$ 并采样出 $x_{t+1}$ 之后才知道。
3. **单独的模型：** 每个模型都是 $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ bits}$。**混合：** $P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$，代价为 $2 \times (-\log_2 0.26) \approx 3.89\text{ bits}$（省下 $2.75$ 比特，因为 $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$，相对更好的那个专家，付出的代价从不超过 $1$ 比特）。
:::
:::

::: {.slide title="小结：循环神经网络语言模型一览（Summary: RNN Language Models at a Glance）"}
[本节要点]{.kicker}

| 组件 / 机制 | 数学形式 | 形状（$b, T, d, h, \lvert\mathcal{V}\rvert$） | 系统与统计上的要点 |
|---|---|---|---|
| **嵌入查找** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$, $\mathbf{X}: (T, b, d)$ | $O(1)$ 的行收集；SGD 下梯度稀疏，罕见的行移动得很慢 |
| **循环状态更新** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$, $\mathbf{W}_{\textrm{hh}}: (h, h)$, $\mathbf{H}_t: (b, h)$ | 基线参数的 $11\%$；任意长度 $T$ 下每条序列的状态都是 $512$ 字节 |
| **输出投影** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$, $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$, $\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | 基线参数的 $59\%$，每个词元乘加的 $84\%$ 随 $\lvert\mathcal{V}\rvert$ 增长 |
| **全局梯度裁剪** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | 全部 $\Theta$ 上的全局范数 $\|\mathbf{g}\|$ | 防止爆炸的雅可比尖峰在 $\eta = 4$ 时毁掉权重 |
| **有效上下文视界** | 窗口位置 $k \in \{1, \ldots, 32\}$ 上的损失 | $k \ge 4$ 时停在 $\approx 2.12$ 每字节比特 | 普通 $\tanh$ 循环神经网络与 Kneser–Ney 三元语法打成平手：它只用最后 2–3 个词元（渐弱的梯度、有限的数据，或两者皆有） |
:::

