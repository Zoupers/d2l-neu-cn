# 处理序列（Working with Sequences）
:label:`sec_sequence`

电子邮件客户端一看到前缀（prefix） "Thank you for your"，就会自然地提议 "help" 或 "time" 这样的续写。同样，一个每小时记录一次气温的气象服务，要靠最近的读数来预测（forecasting）下一次的气温。在这两种情形里，好的预测不仅取决于先前出现了什么，还取决于它们出现的顺序：把词序打乱成 "your thank for you"，续写就完全变了；一段下降的气温曲线所要求的预测，也和一段上升的曲线大不一样。前面各章的模型（model）都不能直接刻画这种结构，因为它们把形状（shape）固定的单个输入——向量（vector） $\mathbf{x} \in \mathbb{R}^d$——映射成一个输出，并把每个样本（example）都看成与其余样本相互独立（independent）。一个句子、一段录音，或一串传感器测量，两条假设都不成立：长度从一个实例到下一个实例都会变，而且各项之间强烈地彼此依赖。

在本节里，我们把序列（sequence）建模改写成一个已经会做的问题：回归（regression）。我们用前面的各项来预测每一项，把越来越长的历史压成大小固定的输入：要么留下最近观测的一个窗口（window），要么维护一份持续更新的摘要，概括到目前为止看到的一切。为了在确切知道真值（ground truth）的设定里检验这些想法，我们在带噪声（noise）的正弦波（sine wave）上，用固定窗口去拟合一个线性的自回归（autoregressive）模型。我们将会看到，做单步预测（one-step-ahead）很直接，而要提前许多步、还得把模型自己的预测再送回去，就难得多。本章的其余部分把同样的原则用到文本上。

```{.python .input  n=6}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #sequence-working-with-sequences  n=7}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #sequence-working-with-sequences  n=8}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sequence-working-with-sequences  n=9}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sequence-working-with-sequences  n=9}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 序列数据（Sequential Data）

*序列*是一组有序的特征（feature）向量 $\mathbf{x}_1, \ldots, \mathbf{x}_T$；标量（scalar）情形下则是一串数值 $x_1, \ldots, x_T$。下标 $t \in \mathbb{Z}^+$ 表示*时间步*（time step），长度 $T$ 可以随序列而变。熟悉的例子很多：文本是字符、子词（subword）或词的序列；音频，无论语音还是音乐，是波形采样或频谱图帧的序列；股价、传感器读数、患者生命体征这类时间序列（time series），则一次送来一个测量。

我们仍然假设*整条*序列，例如完整的文档或一次完整的住院，是从序列上的同一个底层分布（distribution）里独立抽取的；但我们绝不能假设序列*内部*的各项相互独立。病人在住院第十天用的药，强烈依赖于前九天发生过什么。这种内部依赖并不是麻烦，它恰恰让过去带上了信息：倘若相邻各项彼此独立，那么以更早的观测为条件，对下一项就什么也说不出来。我们也无需假设序列的每个位置都有相同的边缘分布（marginal distribution）。一篇文档的收尾段落通常和开头的句子相去甚远，病人的状况也会在治疗过程中走向康复，或走向恶化。

序列上的预测任务有几种不同的形态。我们可能想给整条序列指定一个标签（label）（比如判断一篇影评的情感），从一个固定输入生成一条序列（比如给一张图像配上说明），或者把一条输入序列映射成一条输出序列（比如翻译一个句子，或把语音转写下来）。不过，在着手任何一种监督（supervised）目标之前，先对序列本身建模是有益的：去估计它的联合概率（joint probability） $P(x_1, \ldots, x_T)$。估计这个分布不需要外部标签，因为每一项都自然地充当它前面各项的目标。而且，一个能给序列赋予概率的模型，既可以生成新的序列，也可以给相互竞争的候选排序——例如，为同一段音频的两种转写，选出更合理的那一种。

## 自回归模型（Autoregressive Models）

考虑股价指数或逐小时气温记录这样的数值序列。预测者在决定如何应对下一次测量时，主要关心的是：在迄今见过的全部观测条件下，下一个值的条件分布（conditional distribution）

$$P(x_t \mid x_1, \ldots, x_{t-1}).$$

前缀 $x_1, \ldots, x_{t-1}$ 在本章里反复出现，我们把它简写成 $x_{<t}$。即便估计完整的条件分布很困难，它的条件期望（conditional expectation） $\mathbb{E}[x_t \mid x_{<t}]$ 已经是一份有用的摘要——我们可以试着用线性回归（linear regression）去拟合它（:numref:`sec_linear_regression`）。任何把一个信号对它自己的过去值做回归的模型，都称为*自回归模型*，因为特征和目标来自同一条序列。

不过这里立刻有一个障碍：$x_{<t}$ 里作为条件的输入个数随 $t$ 增长，也就是说每个时间步的特征个数都不同，不能直接送进一个输入大小固定的模型。两种一般的策略把历史压缩成大小固定的表示，从而消掉这个不匹配（:numref:`fig_ar-vs-latent`）。二者仍然都是自回归的，差别只在于它们保留了多少过去。

### 固定窗口（Fixed Windows）

第一种策略只以最近的 $m$ 个观测 $x_{t-m}, \ldots, x_{t-1}$ 为条件，更早的历史全部丢掉。对每个 $t > m$，每个训练（training）样本都恰好有 $m$ 个特征，因此任何输入大小固定的架构（architecture）——线性的或深层的——都可以直接用。这就是自回归的经典形式，$m$ 称为*窗口长度*（window length）。固定窗口容易实现，也容易在各个时间步上并行，因为每一次预测只依赖序列自己的那一段局部切片。它的缺点是一条硬的视界（horizon）：早于 $m$ 步的任何东西，对模型都完全不可见。

### 潜变量摘要（Latent Summaries）

第二种策略维护一个大小固定、持续更新的摘要 $\mathbf{h}_t$，用来概括全部观测 $x_1, \ldots, x_t$。每来一个新的值，就按 $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$ 递归地更新它，再由这份摘要预测下一项，$\hat{x}_{t+1} = f(\mathbf{h}_t)$。因为 $\mathbf{h}_t$ 从未被直接观测到，这样的模型称为*潜变量*（latent）自回归模型。状态（state）向量 $\mathbf{h}_t$ 所占的内存是固定的，不随序列变长而增加，于是模型可以在有界的空间里概括任意长的历史。循环神经网络（recurrent neural network, RNN）（:numref:`sec_rnn`）就是转移函数 $g$ 由学习得到的潜变量自回归模型；:numref:`chap_modern_rnn` 里的状态空间模型（state space model）也是。隐藏状态（hidden state）该记住什么、又该如何可靠地更新，是这些章节的核心设计问题。

![给序列模型一个大小固定的输入，有两种办法。（左）固定窗口只以最近的 $m$ 个观测为条件，其余的丢掉。（右）潜变量摘要携带状态 $\mathbf{h}_t$，用固定的大小概括全部过去。](../img/mdl-rnn-ar-vs-latent.svg)
:label:`fig_ar-vs-latent`

### 从条件分布到序列（From Conditionals to Sequences）

无论选哪一种表示，单步的条件分布都完整地确定了整条序列上的概率模型。按概率的*链式法则*（chain rule），任何一个联合分布都分解成条件分布的乘积：每个时间步一个因子，每个因子都以前面的全部项为条件，

$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t}).$$
:eqlabel:`eq_chain_rule`

当 $t = 1$ 时，前缀 $x_{<1}$ 是空的，第一个因子就是 $P(x_1)$。这个恒等式对序列上的每一个联合分布都精确成立，因此给下一项建模，在数学上就等价于给整条序列建模。例如一个三词短语，

$$P(\textrm{the}, \textrm{cat}, \textrm{sat}) =
P(\textrm{the})\, P(\textrm{cat} \mid \textrm{the})\,
P(\textrm{sat} \mid \textrm{the}, \textrm{cat}),$$

于是，如果模型给这三个因子的概率分别是 $0.05$、$0.01$ 和 $0.2$，这个句子的联合概率就是 $10^{-4}$。实践中，我们把各个条件概率的对数加起来给序列打分，而不是直接相乘，以免长序列出现数值下溢（underflow）。要生成一条新序列，就把这个过程反过来：先采样（sample） $x_1$，再采样 $x_2$（给定 $x_1$），然后不断把新抽到的值送进下一个条件分布。

注意，:eqref:`eq_chain_rule` 隐含地选了一种顺序：我们把序列从左到右分解。原则上，下标的任意置换（permutation）都给出一个数学上有效的分解。不过在因果（causal）领域里，正向通常容易建模得多，因为由因推果往往比把过程倒过来更简单 :cite:`Peters.Janzing.Scholkopf.2017`。既然由过去预测未来也正是实践中要做的事，本章始终从左到右分解序列。

当序列的各项是离散的词元（token）时，每个条件分布都是词表（vocabulary）上的一个分类器（classifier），而估计 $P(x_1, \ldots, x_T)$ 就称为*语言建模*（language modeling）（:numref:`sec_language-model`）。本节剩下的部分停留在连续值上，以便直接看清自回归预测是怎样运作的。

## 马尔可夫模型与平稳性（Markov Models and Stationarity）

使用固定窗口，是在隐含地假设更老的观测可以安全地忽略；在所有时间步上拟合同一个模型，则是在假设底层的预测规则不随时间漂移。这两个假设都是概率论和时间序列分析里的经典概念。

### 马尔可夫条件（The Markov Condition）
:label:`subsec_markov-models`

如果只以最近的 $m$ 步为条件，预测能力与以全部历史为条件时完全一样，我们就说序列满足*马尔可夫条件*（Markov condition）：给定最近的过去，未来与久远的过去条件独立（conditionally independent）。当 $m = 1$ 时，这个过程是*一阶*（first-order）马尔可夫模型（Markov model）；一般情形下，它是 $m^{\textrm{th}}$ 阶马尔可夫模型。在一阶条件下，:eqref:`eq_chain_rule` 里的每个因子都只依赖紧挨着的前一项，联合概率就简化成相邻配对上的乘积：

$$P(x_1, \ldots, x_T) = P(x_1) \prod_{t=2}^T P(x_t \mid x_{t-1}).$$

真实世界的序列很少严格满足马尔可夫条件。在自然语言里，把上下文（context）再延长，仍然会带来有用的信息，只不过每多一个词元，收益都在递减。即便如此，假定 $m^{\textrm{th}}$ 阶马尔可夫条件往往是实践上的必要：它让模型在计算上可处理，也能从有限的数据里估计出来；即便现代的大语言模型（large language model），也是在有界的上下文窗口上运算，而不是在无限的历史上。对离散序列，最简单的马尔可夫模型直接用计数来估计 $P(x_t \mid x_{t-1})$，也就是每一种后继紧跟每一种上下文的次数——这正是我们在 :numref:`sec_language-model` 里建立的 $n$ 元语法（n-gram）语言模型所依据的原则。

### 平稳性（Stationarity）
:label:`subsec_stationarity`

在所有时间步上拟合单独一个预测器，依赖第二条假设：由前面各项生成每一项的*动态*（dynamics）不随时间改变。动态不随时间变化的过程称为*时间齐次*（time-homogeneous）——或者，更宽松、也在机器学习（machine learning）里远为常用的说法，称为*平稳*（stationary）。观测值本身仍可以大幅起伏；保持不变的是条件分布 $P(x_t \mid x_{t-m}, \ldots, x_{t-1})$。要紧的是，固定的转移规则并不迫使各项同分布：文档的结尾和开头表现仍然不同，因为同一条规则是在不同的上下文上计算的。平稳性使得下面这件事站得住：沿着序列滑动窗口，把一条序列不同部位的样本，或许多条序列上的样本，汇成同一份训练集（training set）。

## 预测带噪声的正弦波（Forecasting a Noisy Sine Wave）

为了在确切知道真值的设定里看这些概念如何起作用，我们把一个简单的自回归模型拟合到合成数据上，并比较单步预测和多步滚动推演（rollout）。

### 数据与模型（Data and Model）

我们生成一条 $T = 1000$ 个时间步的序列，它来自带噪声的正弦波 $x_t = \sin(0.01\, t) + \epsilon_t$，其中加性噪声 $\epsilon_t \sim \mathcal{N}(0, 0.2^2)$ 在每一步独立抽取。按这个频率，一个完整周期跨越 $2\pi / 0.01 \approx 628$ 步。

```{.python .input #sequence-training-1  n=10}
%%tab mxnet, pytorch
class Data(d2l.DataModule):
    def __init__(self, batch_size=16, T=1000, num_train=600, m=4):
        self.save_hyperparameters()
        self.time = d2l.arange(1, T + 1, dtype=d2l.float32)
        self.x = d2l.sin(0.01 * self.time) + d2l.randn(T) * 0.2
```

```{.python .input #sequence-training-1  n=10}
%%tab tensorflow
class Data(d2l.DataModule):
    def __init__(self, batch_size=16, T=1000, num_train=600, m=4):
        self.save_hyperparameters()
        self.time = d2l.arange(1, T + 1, dtype=d2l.float32)
        self.x = d2l.sin(0.01 * self.time) + d2l.normal([T]) * 0.2
```

```{.python .input #sequence-training-1  n=10}
%%tab jax
class Data(d2l.DataModule):
    def __init__(self, batch_size=16, T=1000, num_train=600, m=4):
        self.save_hyperparameters()
        self.time = d2l.arange(1, T + 1, dtype=d2l.float32)
        noise = jax.random.normal(d2l.get_key(), (T,))
        self.x = d2l.sin(0.01 * self.time) + noise * 0.2
```

实例化 `Data` 并把 `data.x` 对 `data.time` 作图，可以看到大约一个半周期的带噪声振荡。

```{.python .input #sequence-training-2}
data = Data()
d2l.plot(data.time, data.x, 'time', 'x', xlim=[1, 1000], figsize=(6, 3))
```

要把这条序列变成有监督的训练样本，我们采用窗口长度为 $m$ 的固定窗口：每个样本把特征向量 $(x_{t-m}, \ldots, x_{t-1})$ 和目标标签 $y = x_t$ 配成一对。一共得到 $T - m$ 个样本，因为最前面的 $m$ 项没有足够的历史，就被直接丢掉。零填充（zero padding）是一种常见的替代。`lag_features` 一次建好整个特征矩阵，每个滞后（lag）占一列；数据加载器使用前 600 个样本做训练——刚好不到正弦波的一个完整周期。:numref:`fig_lag-matrix` 给出我们在 $m = 4$、$T = 1000$ 这一设定下得到的表。

![当 $m = 4$、$T = 1000$ 时的滞后特征与标签。第 $i$ 行把四个值 $(x_i, \ldots, x_{i+3})$ 与标签 $x_{i+4}$ 配成一对，因此这 996 行结束于 $x_{1000}$。前 600 行用于训练，其余 396 行用于验证（validation）。](../img/mdl-rnn-lag-matrix.svg)
:label:`fig_lag-matrix`

```{.python .input #sequence-training-3}
@d2l.add_to_class(Data)
def lag_features(self):
    """Features (x_{t-m}, ..., x_{t-1}) and labels x_t for t > m."""
    features = [self.x[i : self.T-self.m+i] for i in range(self.m)]
    return d2l.stack(features, 1), d2l.reshape(self.x[self.m:], (-1, 1))

@d2l.add_to_class(Data)
def get_dataloader(self, train):
    i = slice(0, self.num_train) if train else slice(self.num_train, None)
    return self.get_tensorloader(self.lag_features(), train, i)
```

作为预测器，我们用 $m = 4$ 个滞后特征上的普通线性回归——大概是能想到的最简单的自回归模型。

```{.python .input #sequence-training-4}
%%tab mxnet, pytorch, tensorflow
model = d2l.LinearRegression(lr=0.01)
trainer = d2l.Trainer(max_epochs=5)
trainer.fit(model, data)
```

```{.python .input #sequence-training-4}
%%tab jax
model = d2l.LinearRegression(num_inputs=data.m, lr=0.01)
trainer = d2l.Trainer(max_epochs=5)
trainer.fit(model, data)
```

### 单步预测（One-Step-Ahead Prediction）

我们从容易的情形开始：在每个时间步 $t > m$，用*观测到的*前 $m$ 个值来预测 $\hat{x}_t$。

```{.python .input #sequence-prediction-1}
%%tab mxnet, tensorflow, jax
features, labels = data.lag_features()
onestep_preds = d2l.numpy(model(features))
```

```{.python .input #sequence-prediction-1}
%%tab pytorch
features, labels = data.lag_features()
with torch.inference_mode():  # prediction only: record no gradients
    onestep_preds = d2l.numpy(model(features))
```

我们把单步预测 `onestep_preds` 叠在真值 `labels` 上，覆盖全部 $T - m = 996$ 个时间步。

```{.python .input #sequence-one-step-ahead-prediction-1}
d2l.plot(data.time[data.m:], [labels, onestep_preds], 'time', 'x',
         legend=['labels', '1-step preds'], figsize=(6, 3))
```

单步预测紧紧贴着底层的波，即便过了第 600 步也是如此；在那里，模型是在训练划分以外的数据上评估的。

### 多步滚动推演（Multistep Rollout）

向未来预测多个时间步，要难得多。假设观测停在时间步 $t$，而我们想预测 $\hat{x}_{t+5}$。不能直接使用单步预测器，因为 $x_{t+1}, \ldots, x_{t+4}$ 还没有被观测到。我们改为把模型自己的预测送回去，当作它们就是真实的观测，一次向前走一个时间步：

$$
\begin{aligned}
\hat{x}_{t+1} &= f(x_{t-3}, x_{t-2}, x_{t-1}, x_{t}), \\
\hat{x}_{t+2} &= f(x_{t-2}, x_{t-1}, x_{t}, \hat{x}_{t+1}), \\
\hat{x}_{t+3} &= f(x_{t-1}, x_{t}, \hat{x}_{t+1}, \hat{x}_{t+2}),\\
\hat{x}_{t+4} &= f(x_{t}, \hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}),\\
\hat{x}_{t+5} &= f(\hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}, \hat{x}_{t+4}).
\end{aligned}
$$

从第五步起，模型就完全依靠它自己此前的预测。我们把 $\hat{x}_{t+k}$ 称为 *$k$ 步预测*（k-step-ahead prediction），把单步预测向前串联起来的过程称为*滚动推演*。下面的代码让这个线性模型从 $t = 604$——训练划分用到的最后一个值——向前滚动推演，直到序列结束。

```{.python .input #sequence-prediction-2}
%%tab mxnet
multistep_preds = data.x.copy()
for i in range(data.num_train + data.m, data.T):
    multistep_preds[i] = model(multistep_preds[i-data.m : i].reshape(1, -1))
multistep_preds = d2l.numpy(multistep_preds)
```

```{.python .input #sequence-prediction-2}
%%tab pytorch
multistep_preds = data.x.clone()
with torch.inference_mode():
    for i in range(data.num_train + data.m, data.T):
        multistep_preds[i] = model(
            multistep_preds[i-data.m : i].reshape(1, -1))
multistep_preds = d2l.numpy(multistep_preds)
```

```{.python .input #sequence-prediction-2}
%%tab tensorflow
multistep_preds = tf.Variable(data.x)
for i in range(data.num_train + data.m, data.T):
    multistep_preds[i].assign(tf.reshape(model(
        tf.reshape(multistep_preds[i-data.m : i], (1, -1))), ()))
multistep_preds = d2l.numpy(multistep_preds)
```

```{.python .input #sequence-prediction-2}
%%tab jax
def rollout_step(window, _):
    pred = model(window[None])[0, 0]  # window: the last m values
    return jnp.append(window[1:], pred), pred

start = data.num_train + data.m
_, preds = jax.lax.scan(rollout_step, data.x[start-data.m : start],
                        length=data.T - start)
multistep_preds = d2l.numpy(data.x.at[start:].set(preds))
```

:begin_tab:`jax`
在 JAX 里，沿时间步的循环写成一次 `jax.lax.scan`：它把窗口从一步带到下一步，并把各步的预测堆叠起来。
:end_tab:

```{.python .input #sequence-prediction-3}
start = data.num_train + data.m
d2l.plot([data.time, data.time[start:]], [data.x, multistep_preds[start:]],
         'time', 'x', figsize=(6, 3))
ax = d2l.plt.gca()
ax.lines[0].set(color='0.6', linewidth=0.8)  # The series: thin and grey
ax.legend(['observed', 'rollout']);
```

滚动推演完全跟不上这段振荡：它从最后一个观测窗口的水平附近出发，逐渐漂向一个常数，而真实的波仍在起起落落。单步误差这么低的模型，怎么会失败得这么彻底？看一看学到的权重（weight），原因马上就清楚了。

```{.python .input #sequence-multistep-rollout-1}
w, b = model.get_w_b()
print(f'weights on x[t-{data.m}], ..., x[t-1]:',
      d2l.numpy(d2l.reshape(w, -1)).round(3))
```

四个权重都接近 $1/4$，也就是说，模型只不过学会了用前四个观测的平均来预测下一个观测。就单步预测而言，这是个合理的办法：正弦波每一步至多移动 $0.01$，而加性噪声的标准差（standard deviation）是 $0.2$。把四个带噪声的测量加以平均，噪声方差（variance）降为四分之一（从 $0.04$ 降到 $0.01$），而让缓慢变化的曲线滞后一两步，带来的偏差小到可以忽略。可是一旦吃进自己的输出，移动平均（moving average）就只能把当前的水平维持下去——又因为权重之和略小于 1，这个水平会慢慢衰减到滚动推演的不动点（fixed point） $b / (1 - \sum_i w_i)$，其中 $b$ 是偏置（bias）（这是两个很小的数之比，所以确切的渐近值每次运行都会不一样）。模型从来没有学到正弦波的曲率，因为单步目标几乎不为此给奖励；放到长视界上，这一处遗漏就主导了误差。这里要强调的是，线性本身并不是问题所在。没有噪声时，正弦波满足精确的二阶递推（recurrence） $x_t = 2\cos(0.01)\, x_{t-1} - x_{t-2}$，因此只要两个滞后、权重接近 $2$ 和 $-1$，就能把振荡一直再现下去。然而一旦有噪声，这些权重会把噪声方差放大到五倍，于是最小化单步平方误差会把拟合推向平均，而不是推向这条递推（习题 :exref:`ex_sequence-window-length`）。

### 误差随视界的增长（Error Growth with the Horizon）
:label:`subsec_error-accumulation`

为了度量预测随视界 $k$ 变长而变差有多快，我们同时从序列的每一个有效位置出发，计算 $k$ 步预测。辅助函数 `k_step_pred` 维护一个由列组成的列表，每一列里每个起始下标占一个条目：它先放入 $m$ 个观测到的滞后，再把由最近的 $m$ 列算出来的每一轮预测追加进去；返回的列表中，第 $(j-1)^{\textrm{th}}$ 个元素装的是提前 $j$ 步的预测。

```{.python .input #sequence-prediction-4}
def k_step_pred(model, x, m, k):
    """Predictions 1, 2, ..., k steps ahead from every start position."""
    n = len(x) - m - k + 1                       # number of start positions
    columns = [x[i : i + n] for i in range(m)]   # observed lags
    for j in range(k):
        preds = model(d2l.stack(columns[j : j + m], 1))
        columns.append(d2l.reshape(preds, -1))
    return columns[m:]                           # entry j-1: j steps ahead
```

用 `k_step_pred`，我们从 `data.x` 的每一个有效起始窗口出发，把训练好的模型向前滚动推演，最远到 $k = 64$ 步。

```{.python .input #sequence-prediction-5}
%%tab mxnet, tensorflow, jax
steps = (1, 4, 16, 64)
preds = k_step_pred(model, data.x, data.m, steps[-1])
```

```{.python .input #sequence-prediction-5}
%%tab pytorch
steps = (1, 4, 16, 64)
with torch.inference_mode():
    preds = k_step_pred(model, data.x, data.m, steps[-1])
```

现在我们从 `preds` 画出视界 $k \in \{1, 4, 16, 64\}$ 上的预测曲线，看误差如何随视界变长而累积。

```{.python .input #sequence-error-accumulation-1}
d2l.plot([data.time[data.m+k-1 : data.T-steps[-1]+k] for k in steps],
         [d2l.numpy(preds[k-1]) for k in steps], 'time', 'x',
         legend=[f'{k}-step preds' for k in steps], figsize=(6, 3))
```

1 步和 4 步的预测紧紧跟随着序列，16 步的预测则明显落后，64 步的预测看上去像是把波形大约平移了 64 步、并且振幅明显变小之后的一份拷贝（变小多少，取决于权重之和比 1 低多少）。我们可以用相对于观测值的均方误差（mean squared error）来量化这种变差，并以序列的方差作为基线（baseline）——那正是一个只预测均值的平凡常数预测所具有的误差。

```{.python .input #sequence-error-accumulation-2}
x = d2l.numpy(data.x)
for k in steps:
    err = d2l.numpy(preds[k-1]) - x[data.m+k-1 : data.T-steps[-1]+k]
    print(f'{k:2d} steps ahead: mean squared error {(err**2).mean():.3f}')
print(f'variance of the series: {x.var():.3f}')
```

提前一步时，均方误差在 $0.05$ 附近：不可约的噪声方差 $0.2^2 = 0.04$，再加上四个观测之平均里剩下的 $0.01$ 噪声方差。其后随 $k$ 的增长，几乎完全可以由相位滞后（phase lag）来解释。因为 $k$ 步预测大致再现的是序列在 $k$ 步之前的水平，多出来的误差就等于正弦波在 $k$ 步之内移动了多少。对波的相位 $a$ 取平均，这个平方变化量是

$$\frac{1}{2\pi}\int_0^{2\pi} \bigl(\sin(a + 0.01\,k) - \sin a\bigr)^2 \, da
= 1 - \cos(0.01\,k),$$

$k = 4$ 时它等于 $0.001$，$k = 16$ 时等于 $0.013$，$k = 64$ 时等于 $0.20$。加上 $0.05$ 这一基线底部，得到的预测误差大约是 $0.05$、$0.05$、$0.065$ 和 $0.25$——与我们的测量密切相符。到了提前 64 步，误差是单步误差的四到六倍，并且已经大约是整条序列方差的一半。

请注意一个重要的微妙之处：这些误差并不是失控累积出来的。因为平均模型会阻尼（damping）任何反馈进去的东西，它的滚动推演平滑地衰减向一个常数，而不是发散；$k$ 步预测没有打中目标，是因为真实的波已经继续往前走了，而不是因为小误差在按指数复合。更广地说，严格按单步目标训练的模型，只学到对提前一步有帮助的东西。当它在许多步上做滚动推演时，表现取决于是否抓住了真实的底层动态，而很低的单步损失（loss）并不能保证这些动态已经被学到。

多步滚动推演还有第二种、也更出名的失败方式，而这个受到阻尼的线性模型并不表现出来：每一次预测误差都会成为其后所有步的输入的一部分，于是一个放大扰动、而不是阻尼扰动的模型，会逐步漂得离数据分布越来越远。在语言建模里，少数几个不走运的采样词元，就能把生成器带进训练中从未见过的不自然说法，让它离题，或掉进重复的循环；学到的物理模拟器在长轨迹上失去稳定，原因也大体相同。有两大类办法可以帮助缓解这种错配。训练时，可以让模型在真值历史之外也见到自己的预测，这样不完美的前缀就不再落在分布之外。推理（inference）时，把每个预测分布变成具体输出的解码（decoding）规则，可以设计成去抑制那些会让滚动推演脱轨的低概率选择——文本上的这个题目，我们在 :numref:`sec_decoding` 再回来。不过在那之前，先得把原始文本变成序列模型能够处理的表示。

## 小结

自回归模型把序列建模写成监督预测：由前面的各项来估计每一项。要么用最近 $m$ 个观测构成的固定窗口（$n$ 元语法背后的原则），要么用大小有界、概括全部过去的潜变量状态（循环网络背后的原则）。按概率的链式法则，把单步条件分布乘起来，就得到序列的一个完整概率模型，既能打分，也能生成。在所有时间步上拟合单独一个模型，依赖的是平稳性——即假设由历史生成每一项的条件规则不随时间改变。最后，很强的单步准确率（accuracy）并不能保证很强的多步预测，因为单步训练只奖励短程的特征：在我们这条带噪声的正弦波上，一个做平均的线性模型可以接近单步的噪声下限，但提前 64 步的误差仍然要大到四到六倍；这还没有把另一类模型算进去，那些模型的误差会在滚动推演中被放大，从而带上复合漂移。

## 练习

1. [code] **窗口长度。** `Data` 提供 `m=4` 个滞后特征，`d2l.LinearRegression` 去拟合它们。
    1. 增大 `m` 并重新训练。需要多少个过去的观测，验证误差才不再改善？
    1. 去掉 `Data` 里的噪声项，拟合 `m=2`。把两个权重与 $2\cos(0.01)$ 和 $-1$ 比较，再把模型滚动推演下去。然后把噪声加回来，标准差取在 $0.001$ 和 $0.2$ 之间。权重在什么噪声水平上放弃曲率、转而去做平均？
   :exlabel:`ex_sequence-window-length`

1. [code] **非线性自回归。** 用同样四个滞后特征上的一个小型多层感知机（multilayer perceptron, MLP）替换 `d2l.LinearRegression` 并重新训练，可以多训练几轮（epoch）。单步预测和多步预测会怎样变化？

1. [code] **误差随视界的增长。** 对每个 $k$，`k_step_pred(model, data.x, data.m, k)` 返回的列表中，最后一项装着对 `data.x[data.m+k-1:]` 的 $k$ 步预测。
    1. 对 $k \in \{1, 2, 4, \ldots, 256\}$，在对数轴上画出均方的 $k$ 步误差对 $k$ 的曲线。曲线在哪里开始向上弯，这个弯折与 16 步和 64 步预测的阻尼有什么关系？
    1. 找出使均方 $k$ 步误差超过序列方差的最小 $k$。超过这个视界的预测，相对于常数预测还能提供什么？

1. [code] **空洞滞后（dilated lag）与平均滞后。** ● 仍然给 `d2l.LinearRegression` 四个特征，但让它们伸到更远的过去：一次用滞后 $x_{t-1}, x_{t-2}, x_{t-4}, x_{t-8}$，一次用四段块平均 $\frac{1}{4}\sum_{i=0}^{3} x_{t-4j+i}$，$j = 1, \ldots, 4$。把它们的验证误差与 $m = 4$ 和 $m = 16$ 的情形比较。哪一种构造有帮助，为什么？

1. [code] **区制切换。** ● 把 `Data` 里的单条正弦换成一条序列，让它在 $\sin(0.01\,t)$ 和 $\sin(0.05\,t)$ 之间每 200 个时间步交替一次，并保留加性噪声。于是两种区制（regime）既出现在训练样本里，也出现在验证样本里。这条会切换的序列违反了 :numref:`subsec_stationarity` 的平稳性假设。尽管如此，$m = 4$ 的一个线性模型能否同时拟合两种区制，为什么？请分别报告每种区制的训练误差和验证误差，并标出沿序列拟合最差的位置。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/113)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/114)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1048)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18010)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.1]{.kicker}

处理序列<br>**自回归 · 固定窗口与潜变量状态 · 链式法则 · 马尔可夫模型 · 平稳性 · 多步滚动推演误差**
:::
:::

::: {.slide title="为什么序列数据打破了独立同分布假设（Why Sequence Data Breaks the i.i.d. Assumption）"}
[动机与核心心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **长度可变，而且时间顺序严格：** 一篇文档、一段语音波形，或一条生命体征流，长度 $T$ 随样本而变；把顺序置换一下（*"Thank you for your"* $\to$ *"your thank for you"*）就会毁掉它的含义。
- **序列内部的统计依赖：** 分开的各条轨迹可以独立抽取，但一条序列*内部*连续的项 $x_t$ 强烈依赖于前缀 $x_{<t} = (x_1, \ldots, x_{t-1})$，因而不满足独立同分布（independent and identically distributed, i.i.d.）。
- **多步预测的缺口：** 在 $x_t = \sin(0.01t) + \epsilon_t$ 上，用过去 4 个值做的线性模型，1 步均方误差接近最优（$\approx 0.05$），但向前滚动推演 64 步就会失败（均方误差 $\approx 0.25$）。
:::

::: {.col .fig}
@fig:ch08-rnn-iid-vs-temporal
:::
:::
:::

::: {.slide title="序列学习问题的分类（Taxonomy of Sequence Learning Problems）"}
[问题表述]{.kicker}

::: {.cols .vc}
::: {.col}
- **有监督的序列映射：** 任务可以把一条可变长序列映射到单个类别（class），也就是**序列到标签**（Sequence-to-Label）；把一个固定输入展开成一条序列，也就是**固定到序列**（Fixed-to-Sequence）；或把输入序列 $\mathbf{x}_{1:T}$ 转换成一条未对齐的目标序列 $\mathbf{y}_{1:T'}$，也就是**序列到序列**（Sequence-to-Sequence）。
- **无监督（unsupervised）的密度估计（density estimation）：** 对联合概率 $P(x_1, \ldots, x_T)$ 建模**不需要任何外部标签**，因为每一项 $x_t$ 都充当它自己的前缀 $x_{<t}$ 的监督目标。
- **双重用途：** 序列的联合分布既可以给候选的似然排序（例如自动语音识别（automatic speech recognition, ASR）的重打分），也可以做祖先生成（ancestral generation）。
:::

::: {.col .fig .big}
@fig:ch08-rnn-task-taxonomy
:::
:::
:::

::: {.slide title="自回归预测与不断变长的前缀（Autoregressive Forecasting and Growing Prefixes）"}
[自回归模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_t \mid x_1, \ldots, x_{t-1}) = P(x_t \mid x_{<t}), \qquad \hat{x}_t = \mathbb{E}[x_t \mid x_{<t}]$$

- **为什么叫“自回归”：** 作为条件的特征 $x_{<t}$ 和回归目标 $x_t$ 来自*完全同一条*底层序列。
- **维数会变这一障碍：** 在 $t = 2$ 时，$x_{<2}$ 有 1 个特征；在 $t = 500$ 时，$x_{<500}$ 有 499 个特征。输入大小固定的预测器要求特征维数（dimension）恒定。
- **两种压缩策略：** 要么把 $x_{<t}$ **截断**成最近 $m$ 步的固定窗口，要么更新一个**递归的潜变量状态** $\mathbf{h}_{t-1}$。
:::

::: {.col .fig}
@fig:ch08-rnn-growing-prefix
:::
:::
:::

::: {.slide title="固定窗口与潜变量自回归状态（Fixed Windows vs. Latent Autoregressive State）"}
[两种压缩策略]{.kicker}

两种策略都把序列预测写成输入大小固定的预测，差别在于它们如何给记忆加上界：

::: {.cols .vc}
::: {.col}
- **策略 1——固定的 $m$ 步窗口：** 严格只以最近的 $m$ 个观测 $(x_{t-m}, \ldots, x_{t-1})$ 为条件，丢掉 $x_{\le t-m-1}$：
  $$\hat{x}_t = f(x_{t-m}, \ldots, x_{t-1})$$
  对所有的 $t$ 都简单，也可以并行，但强制了一条 $m$ 步的**硬记忆视界**（$n$ 元语法模型的基础）。
- **策略 2——潜变量自回归摘要：** 维护一个维数固定的向量 $\mathbf{h}_t \in \mathbb{R}^h$，每一步递归更新：
  $$\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$
  预测由 $\hat{x}_{t+1} = f(\mathbf{h}_t)$ 读出，用 $O(1)$ 的空间概括任意长的历史（循环神经网络与状态空间模型的基础）。
:::

::: {.col .fig}
![](../img/mdl-rnn-ar-vs-latent.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="链式法则把序列的联合概率分解开来（The Chain Rule Factors Joint Sequence Probabilities）"}
[概率基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

- **精确的等价：** 对单步条件 $P(x_t \mid x_{<t})$ 建模，就完整地确定了整条序列上的联合概率。
- **在对数域里打分：** 把几百个落在 $(0, 1)$ 里的概率乘起来，会让 `float32` 下溢成 $0.0$；我们改为把对数概率加起来，$\sum_{t=1}^T \log P(x_t \mid x_{<t})$。
- **因果的从左到右：** 沿时间正向分解，与物理上的因果一致，也使逐步的祖先采样（ancestral sampling）成为可能。
:::

::: {.col .fig}
@fig:ch08-rnn-chain-rule
:::
:::
:::

::: {.slide title="马尔可夫条件：有界的记忆视界（The Markov Condition: Bounded Memory Horizons）"}
[统计假设]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_t \mid x_1, \ldots, x_{t-1}) = P(x_t \mid x_{t-m}, \ldots, x_{t-1})$$

- **$m^\textrm{th}$ 阶马尔可夫条件：** 给定最近的 $m$ 个观测，未来的 $x_t$ 与久远的过去 $x_{\le t-m-1}$ 条件独立。
- **一阶情形（$m = 1$）：** 每一项只依赖紧挨着的前一项，$P(x_{1:T}) = P(x_1)\prod_{t=2}^T P(x_t \mid x_{t-1})$。
- **近似与可处理性：** 自然语言从不是真正的马尔可夫过程，但有界窗口让计数表和有限上下文的模型变得可处理。
:::

::: {.col .fig}
@fig:ch08-rnn-markov-horizon
:::
:::
:::

::: {.slide title="平稳性：时间齐次的转移动态（Stationarity: Time-Homogeneous Transition Dynamics）"}
[统计假设]{.kicker}

::: {.cols .vc}
::: {.col}
- **不随时间变化的条件规律：** 在所有步 $t \in \{m+1, \ldots, T\}$ 上拟合*同一个*共享的预测器 $f$，是在假设转移分布 $P(x_t \mid x_{t-m:t-1})$ 不随 $t$ 漂移。
- **平稳的动态与仍在变化的取值：** 固定的转移规则*并不*迫使边缘分布 $P(x_t)$ 保持不变——一部小说的结尾段落和开头一句不同，是因为同一条规则作用在不同的上下文上。
- **把滑动窗口汇集起来：** 平稳性使得从一条长度为 $T$ 的轨迹中抽出 $T - m$ 个训练配对是合理的。
:::

::: {.col .fig .big}
@fig:ch08-rnn-stationarity-pooling
:::
:::
:::

::: {.slide title="合成基准：带噪声的正弦波（Synthetic Benchmark: A Noisy Sine Wave）"}
[真值已知的受控实验]{.kicker}

为了在真实动态可以解析知道的地方检验固定窗口自回归，我们生成 $T = 1000$ 步带噪声的正弦波，周期为 $2\pi / 0.01 \approx 628$ 步：

::: {.cols .vc}
::: {.col}
- **数据生成过程：**
  $$x_t = \sin(0.01\,t) + \epsilon_t, \qquad \epsilon_t \stackrel{\textrm{i.i.d.}}{\sim} \mathcal{N}(0, 0.2^2)$$
- **信号相对噪声的尺度：** 无噪声的波每一步至多变化 $0.01$（$|\cos(0.01t)| \cdot 0.01 \le 0.01$），而加性白噪声（white noise）的标准差 $\sigma = 0.2$（比单步的信号增量大 $20\times$），不可约方差 $\sigma^2 = 0.04$。
- **训练 / 验证划分：** 前 `num_train = 600` 个窗口（大约 1 个完整周期）构成训练集；其余窗口用来检验样本外（out-of-sample）的预测。
:::

::: {.col .fig}
@!sequence-training-2
:::
:::
:::

::: {.slide title="把时间序列变成滑动的滞后窗口（Turning a Time Series into Sliding Lag Windows）"}
[有监督的特征构造]{.kicker}

::: {.cols .vc}
::: {.col}
@-sequence-training-3

- **向量化的滞后堆叠：** 把 `self.x` 切成四段错开的视图，就得到 $(T - m) \times m = 996 \times 4$ 的特征矩阵，与目标列 $\mathbf{y} \in \mathbb{R}^{996 \times 1}$ 配对。
- **按时间先后划分：** 第 $1\text{--}600$ 行（$t = 5\text{--}604$）用来训练模型；第 $601\text{--}996$ 行（$t = 605\text{--}1000$）用来评估样本外的预测。
:::

::: {.col .fig}
@fig:ch08-rnn-lag-matrix
:::
:::
:::

::: {.slide title="在四个滞后上训练线性自回归（Training a Linear Autoregressor on Four Lags）"}
[模型与单步评估的设置]{.kicker}

我们拟合普通的线性回归 $\hat{x}_t = w_1 x_{t-4} + w_2 x_{t-3} + w_3 x_{t-2} + w_4 x_{t-1} + b$，用小批量（minibatch）随机梯度下降（stochastic gradient descent, SGD）最小化 1 步均方误差，共 5 轮（$\eta = 0.01$，批量（batch）大小 $16$）：

@-sequence-training-4

@-sequence-prediction-1

::: {.d2l-note}
**单步评估协议：** 在 `onestep_preds = model(features)` 里，每一次预测 $\hat{x}_t$，哪怕落在验证区域 $t > 604$，都以数据集（dataset）里四个**真实观测到的**值 $(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1})$ 为条件。
:::
:::

::: {.slide title="单步预测紧跟真值（One-Step-Ahead Forecasts Track the Ground Truth）"}
[单步预测的结果]{.kicker}

在每一步都以四个真实的前序测量为条件时，这个线性模型在训练划分和验证划分上都干净地跟上了底层的正弦波：

::: {.cols .vc}
::: {.col}
- **接近最优的 1 步去噪：** 在整条轨迹 $t \in [5, 1000]$ 上，1 步预测（品红虚线）抹平了 $\sigma = 0.2$ 的高斯（Gaussian）波动，并跟上真实波的相位。
- **$t = 604$ 之后的泛化（generalization）：** 因为正弦波的转移动态是平稳的，在前 600 步上拟合的线性规则，只要给出的是真值滞后窗口，就能顺当地用到第 $605\text{--}1000$ 步。
:::

::: {.col .fig .big}
@!sequence-one-step-ahead-prediction-1
:::
:::
:::

::: {.slide title="多步滚动推演：把预测送回去（Multistep Rollout: Feeding Predictions Back In）"}
[自回归滚动推演的机制]{.kicker}

当真实观测在 $t = 604$ 停止时，要预测 $\hat{x}_{605}, \ldots, \hat{x}_{1000}$，就需要一次自回归的**滚动推演**：把每个预测值 $\hat{x}_{t+k}$ 代进其后所有步的输入窗口：

::: {.cols .vc}
::: {.col}
$$\begin{aligned}
\hat{x}_{t+1} &= f(x_{t-3}, x_{t-2}, x_{t-1}, x_t) \\
\hat{x}_{t+2} &= f(x_{t-2}, x_{t-1}, x_t, \hat{x}_{t+1}) \\
\hat{x}_{t+3} &= f(x_{t-1}, x_t, \hat{x}_{t+1}, \hat{x}_{t+2}) \\
\hat{x}_{t+4} &= f(x_t, \hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}) \\
\hat{x}_{t+5} &= f(\hat{x}_{t+1}, \hat{x}_{t+2}, \hat{x}_{t+3}, \hat{x}_{t+4})
\end{aligned}$$

- **自条件的视界：** 到第 $t + m + 1$ 步（$m = 4$ 时 $k = 5$），窗口里已经没有真实观测；模型完全在自己的输出上运行。
:::

::: {.col .fig}
@-sequence-prediction-2
:::
:::
:::

::: {.slide title="第 604 步之后滚动推演灾难性地失败（Catastrophic Rollout Failure Beyond Step 604）"}
[多步滚动推演的结果]{.kicker}

尽管 1 步验证误差很低，把同一个线性模型从 $t = 604$ 起、在没有新观测的情况下向前滚动，却完全无法重现正弦波：

::: {.cols .vc}
::: {.col}
- **没有振荡：** 从最后那个观测窗口 $(x_{601}, x_{602}, x_{603}, x_{604})$ 的水平出发，滚动推演曲线（品红）从不随着波向上或向下转折。
- **缓慢地指数衰减到一个不动点：** 它并不以周期 $628$ 振荡，而是立刻变平，并单调地漂向一条常数渐近线，与此同时真实序列又走完了半个周期。
:::

::: {.col .fig .big}
@!sequence-prediction-3
:::
:::
:::

::: {.slide title="为什么一步均方误差学到的是移动平均（Why One-Step MSE Learns a Moving Average）"}
[这次失败的统计诊断]{.kicker}

::: {.cols .vc}
::: {.col}
@sequence-multistep-rollout-1

- **1 步均方误差奖励对噪声做平均：** 权重 $w_i \approx 0.25$ 把白噪声方差切成四分之一（$\sigma^2/4 = 0.01$），而 1 步的相位偏差可以忽略（$\sim 10^{-4}$）。
- **为什么 1 步均方误差拒绝真实的振荡关系：** 无噪声时的精确递推 $x_t = 2\cos(0.01)x_{t-1} - x_{t-2}$ 会把噪声方差放大 $5\times$（$5\sigma^2 = 0.20$）。
- **滚动推演塌向不动点：** 吃进自己的输出之后，移动平均无法振荡，并衰减向 $x^* = b / (1 - \sum w_i)$。
:::

::: {.col .fig}
@fig:ch08-rnn-averaging-vs-oscillator
:::
:::
:::

::: {.slide title="在所有起点上向量化的 k 步滚动推演（Vectorized k-Step-Ahead Rollout Across All Starts）"}
[度量各个视界上的变差]{.kicker}

为了把预测质量写成前瞻视界 $k \in \{1, 4, 16, 64\}$ 的函数，`k_step_pred` 从序列中每一个有效起始下标同时向前滚动 $k$ 步：

::: {.cols .vc}
::: {.col}
@-sequence-prediction-4

- **相位延迟与振幅阻尼：** 在 $k = 1$ 和 $k = 4$ 时，预测贴着波走；到了 $k = 16$ 和 $k = 64$，预测是序列的一份明显衰减的拷贝，延迟 $\approx k$ 个时间步。
:::

::: {.col .fig}
@!sequence-error-accumulation-1
:::
:::
:::

::: {.slide title="视界 k 上相位滞后误差的解析增长（Analytical Phase-Lag Error Growth with Horizon k）"}
[视界的定量分析]{.kicker}

因为 4 个滞后的移动平均大致预测的是序列在 $k$ 步之前的水平（$\hat{x}_{t+k} \approx \sin(0.01\,t)$），它的 $k$ 步均方误差等于 1 步的噪声底（$0.05$）加上正弦波在 $k$ 步内走过的均方距离：

$$\textrm{MSE}(k) \approx 0.05 + \frac{1}{2\pi}\int_0^{2\pi} \bigl(\sin(a + 0.01\,k) - \sin a\bigr)^2\,da = 0.05 + 1 - \cos(0.01\,k)$$

::: {.cols .vc}
::: {.col}
@sequence-error-accumulation-2
:::

::: {.col}
::: {.d2l-note .warn}
**两种不同的滚动推演失败模式：**

1. **短视界上的目标不匹配（这里看到的）：** 平均模型*阻尼*扰动（$\sum w_i < 1$），所以误差不会爆炸；1 步训练从未奖励去学习 $k = 64$ 所需要的曲率。
2. **滚动推演的复合漂移，即暴露偏差（exposure bias）：** 在*放大*扰动的模型里（例如自回归的文本生成器或物理模拟器），每一步的预测误差都会挪动第 $t+1$ 步的输入分布，使误差在长滚动推演上迅速复合。
:::
:::
:::
:::

::: {.slide title="概念检查：自回归与滚动推演的动态（Concept Check: Autoregression & Rollout Dynamics）"}
[检验你的理解]{.kicker}

做完下面三道计算，用来确认你掌握了自回归分解和滚动推演的行为：

1. **链式法则与马尔可夫分解：** 写出 $P(x_1, x_2, x_3, x_4)$ 在 (a) 一般链式法则和 (b) $2^\textrm{nd}$ 阶马尔可夫模型（$m = 2$）下的精确 4 步分解。哪一个因子变了？
2. **移动平均滚动推演的精确极限：** 设一个 4 滞后线性模型的权重精确为 $w_1 = w_2 = w_3 = w_4 = 1/4$，偏置 $b = 0$，最后 4 个观测值是 $(0.2, 0.4, 0.6, 0.8)$。1 步预测 $\hat{x}_{t+1}$ 是多少，无限长的滚动推演收敛到哪个确切的常数？
3. **噪声与曲率的权衡：** 如果把噪声标准差从 $\sigma = 0.2$ 降到 $\sigma = 0$，并拟合 $m = 2$ 个滞后，线性回归会在 $(x_{t-2}, x_{t-1})$ 上学到什么权重 $(w_1, w_2)$，它的 400 步滚动推演会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **(a)** $P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\,P(x_4 \mid x_1, x_2, x_3)$。**(b)** 只有第四个因子变了，丢掉 $x_1$，成为 $P(x_4 \mid x_2, x_3)$。
2. **$\hat{x}_{t+1} = 0.5$**（立刻把上升趋势反转过来）。因为在 $\hat{x}_t = \frac{1}{4}\sum_{i=1}^4 x_{t-i}$ 之下，$x_{t-3} + 2x_{t-2} + 3x_{t-1} + 4\hat{x}_t$ 是一个守恒量，滚动推演收敛到 $(1(0.2) + 2(0.4) + 3(0.6) + 4(0.8)) / 10 = 6.0 / 10 = 0.60$。
3. **精确的振荡器权重：** 当 $\sigma = 0$ 时，$w_1 = -1$（在 $x_{t-2}$ 上），$w_2 = 2\cos(0.01) \approx 1.9999$（在 $x_{t-1}$ 上），1 步误差为零，并且在滚动推演中永远完美地振荡。
:::
:::

::: {.slide title="小结：序列建模的关键概念（Summary: Key Concepts in Sequence Modeling）"}
[本节要点]{.kicker}

| 概念 | 数学形式 | 关键性质 / 复杂度 | 实践中的陷阱 |
|---|---|---|---|
| **链式法则分解** | $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$ | 对任何联合分布都精确成立；用 $\sum_t \log P(x_t \mid x_{<t})$ 打分 | 直接的乘积 $\prod_t P(x_t \mid x_{<t})$ 在长序列上会让 `float32` 下溢 |
| **固定窗口的马尔可夫自回归** | $P(x_t \mid x_{<t}) = P(x_t \mid x_{t-m:t-1})$ | 输入宽度固定为 $m$；在全部 $T - m$ 个窗口上可并行 | 对任何超过 $m$ 步的过去依赖完全看不见 |
| **潜变量自回归状态** | $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$, $\hat{x}_{t+1} = f(\mathbf{h}_t)$ | $O(1)$ 的状态维数 $h$ 概括无界前缀 $x_{\le t}$ | 跨 $t$ 的更新必须按顺序进行；状态瓶颈（bottleneck）是有损的 |
| **平稳性（时间齐次）** | $P(x_t \mid x_{t-m:t-1})$ 与 $t$ 无关 | 使得把所有 $t$ 上的滑动窗口汇集成一个数据集是合理的 | 若转移动态随时间漂移，在区制变化下会失效 |
| **1 步与 $k$ 步滚动推演** | $\hat{x}_{t+k} = f(\hat{x}_{t+k-m}, \ldots, \hat{x}_{t+k-1})$ | 在 $k > m$ 步之后，预测器完全跑在自己生成的输入上 | 很低的 1 步损失奖励的是局部的噪声平滑，而不是长程动态 |
:::
