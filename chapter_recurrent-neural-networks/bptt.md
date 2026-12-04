# 通过时间的反向传播（Backpropagation Through Time）
:label:`sec_bptt`

在 :numref:`sec_rnn-scratch` 中，我们对循环神经网络（recurrent neural network, RNN）语言模型（language model）所做的实验，留下了两个醒目的经验发现：不用梯度裁剪（gradient clipping），大多数训练（training）都会失稳；加上裁剪，训练便能可靠地收敛，但学到的网络只用了 32 个词元（token）的上下文（context）窗口（window）里最后几个词元。这两种现象有着完全相同的数学根源。循环网络在每一个时间步（time step）都施加同一个权重（weight）矩阵（matrix），因此任何一个沿序列（sequence）反向传回的梯度（gradient），都会在每一步乘上一个状态雅可比（state Jacobian）。跨过许多步，这些因子像复利一样复合，使梯度按几何级数增大或缩小。

即便标量（scalar）递推 $h_t = w_\textrm{h} h_{t-1} + x_t$ 也能说明原因：展开（unrolling）得到 $h_t = \sum_{s \leq t} w_\textrm{h}^{t-s} x_s$，于是 $\partial h_t / \partial h_{t-k} = w_\textrm{h}^k$。跨过四十步，$w_\textrm{h} = 0.9$ 把梯度缩小到 $0.9^{40} \approx 0.015$，而 $w_\textrm{h} = 1.1$ 把它放大到 $1.1^{40} \approx 45$。梯度爆炸（exploding gradient）立刻使优化失稳，迫使我们裁剪更新；梯度消失（vanishing gradient）则更安静，也更隐蔽，它削弱来自远处词元的误差信号，直到模型（model）无法学习长程依赖（long-range dependency）。

在循环神经网络中计算梯度，并不需要新的微分算法：我们把递推沿时间展开成一个权重共享（weight sharing）的深层前馈网络（feed-forward network），再施加标准的反向传播（backpropagation）（:numref:`sec_backprop`），这一过程称为*通过时间的反向传播*（backpropagation through time, BPTT） :cite:`Werbos.1990`。下面，我们直接以矩阵形式推导反向递推（backward recursion），测量 :numref:`sec_rnn-scratch` 里已经训练好的循环神经网络中梯度实际上能传多远，并考察截断的通过时间的反向传播（truncated backpropagation through time）。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #bptt-backpropagation-through-time}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bptt-backpropagation-through-time}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bptt-backpropagation-through-time}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bptt-backpropagation-through-time}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 梯度消失与梯度爆炸（Vanishing and Exploding Gradients）
:label:`subsec_bptt_analysis`

考虑一个沿 $T$ 步展开的循环神经网络，循环参数（parameter）共享，序列损失（loss）的平均为 $L = \frac{1}{T}\sum_{t=1}^T l(\mathbf{y}_t, \mathbf{o}_t)$。反向传播处理权重共享的办法，是把权重矩阵每一次出现所在时间步的局部梯度贡献加总。为了把反向传播（backward pass）的结构看得清楚，取 :numref:`sec_rnn` 的循环神经网络，暂时省去偏置（bias）和 $\tanh$ 非线性（nonlinearity）（紧接着就把 $\tanh$ 加回来）。对一个含 $b$ 条序列的小批量（minibatch），逐步输入为 $\mathbf{X}_t \in \mathbb{R}^{b\times d}$，线性循环神经网络计算

$$
\begin{aligned}
\mathbf{H}_t &= \mathbf{X}_t \mathbf{W}_\textrm{xh} + \mathbf{H}_{t-1}\mathbf{W}_\textrm{hh}, \\
\mathbf{O}_t &= \mathbf{H}_t \mathbf{W}_\textrm{hq},
\end{aligned}
$$
:eqlabel:`eq_bptt_linear_rnn`

其中 $\mathbf{W}_\textrm{xh}\in\mathbb{R}^{d\times h}$、$\mathbf{W}_\textrm{hh}\in\mathbb{R}^{h\times h}$、$\mathbf{W}_\textrm{hq}\in\mathbb{R}^{h\times q}$。:numref:`fig_rnn_bptt` 画出该网络展开后的三个时间步，前向传播（forward pass）为灰色，反向传播为红色。

![线性循环神经网络沿三个时间步展开后的前向传播（灰色）与反向传播（红色）。除最后一个之外，到达每个隐藏状态（hidden state）的梯度是两条红色箭头之和：一条来自它自己的输出，经过 $\mathbf{W}_\textrm{hq}^\top$；一条来自下一个状态，经过 $\mathbf{W}_\textrm{hh}^\top$。](../img/mdl-rnn-bptt.svg)
:label:`fig_rnn_bptt`

记 $\mathbf{G}_t = \partial L/\partial \mathbf{H}_t$ 为总损失关于 $\mathbf{H}_t$ 的梯度。因为 $\mathbf{H}_t$ 同时送入紧接的输出 $\mathbf{O}_t$ 和下一个隐藏状态 $\mathbf{H}_{t+1}$，而穿过右乘做反向传播时要乘以转置后的权重矩阵（:numref:`sec_backprop`），$\mathbf{G}_t$ 服从反向递推

$$
\begin{aligned}
\mathbf{G}_t &= \frac{\partial L}{\partial \mathbf{O}_t}\mathbf{W}_\textrm{hq}^\top + \mathbf{G}_{t+1}\mathbf{W}_\textrm{hh}^\top, \\
\mathbf{G}_{T+1} &= \mathbf{0},
\end{aligned}
$$
:eqlabel:`eq_bptt_partial_L_ht_recur`

这对应于 :numref:`fig_rnn_bptt` 里每个隐藏状态处两条流入的红色箭头。把 :eqref:`eq_bptt_partial_L_ht_recur` 从 $\mathbf{G}_T$ 向后展开到 $\mathbf{G}_t$，得到

$$
\mathbf{G}_t = \sum_{j=t}^{T} \frac{\partial L}{\partial \mathbf{O}_j}\,
\mathbf{W}_\textrm{hq}^\top\big(\mathbf{W}_\textrm{hh}^\top\big)^{j-t}.
$$
:eqlabel:`eq_bptt_partial_L_ht`

因此，未来第 $j$ 步的损失，经由 $\mathbf{W}_\textrm{hh}^\top$ 的 $k^\textrm{th}$ 次幂，传回 $k = j - t$ 步之前的状态（对一般的非线性转移 $\mathbf{H}_t = g(\mathbf{H}_{t-1}, \mathbf{X}_t, \mathbf{W}_\textrm{hh})$，这个矩阵幂换成 $j - t$ 个中间状态雅可比的乘积 $\prod_{i=t+1}^j \partial \mathbf{H}_i / \partial \mathbf{H}_{i-1}$）。一旦在单次反向扫描（backward sweep）中算出 $\mathbf{G}_1, \ldots, \mathbf{G}_T$，参数梯度就是每步一个外积（outer product）之和：

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{W}_\textrm{hh}} &= \sum_{t=1}^{T} \mathbf{H}_{t-1}^\top \mathbf{G}_t, \\
\frac{\partial L}{\partial \mathbf{W}_\textrm{xh}} &= \sum_{t=1}^{T} \mathbf{X}_t^\top \mathbf{G}_t.
\end{aligned}
$$
:eqlabel:`eq_bptt_param_grads`

正如 :numref:`subsec_lin-alg-eigenvalues` 与 :numref:`sec_numerical_stability` 所见，把矩阵升到 $k^\textrm{th}$ 次幂，会把每个特征向量（eigenvector）缩放 $\lambda^k$。记 $\rho$ 为 $\mathbf{W}_\textrm{hh}$ 的*谱半径*（spectral radius）（最大的 $|\lambda|$），$(\mathbf{W}_\textrm{hh}^\top)^k$ 的范数（norm）渐近地按 $\rho^k$ 缩放：当 $\rho < 1$ 时，来自远处步骤的贡献指数式消失；当 $\rho > 1$ 时，它们指数式爆炸。把 $\tanh$ 激活（activation）加回来，会在乘以 $\mathbf{W}_\textrm{hh}^\top$ 之前，把每一步的反向梯度逐元乘上其局部导数（derivative）$1 - \mathbf{H}_t^2 \in (0, 1]$。因为 $1 - h^2 \leq 1$，$\tanh$ 从不放大梯度，并且只要隐藏单元（hidden unit）在 $\pm 1$ 附近饱和，就会强烈地把梯度推向消失；若 $\mathbf{W}_\textrm{hh}$ 很大、而激活停留在零附近，爆炸仍然可能发生。

让我们测量 :numref:`sec_rnn-scratch` 里已经训练好的语言模型内部实际发生了什么。我们先加载窗口为 32 个词元的 `TimeMachine` 数据集（dataset）。

```{.python .input #bptt-vanishing-and-exploding-gradients-1}
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

接下来，我们实例化从零开始的循环语言模型 `RNNLMScratch`，嵌入（embedding）维数为 $d = 512$，隐藏大小为 $h = 128$，并使用暂退法（dropout）。

```{.python .input #bptt-vanishing-and-exploding-gradients-2}
%%tab pytorch, mxnet, jax
rnn = d2l.RNNScratch(num_inputs=512, num_hiddens=128)
model = d2l.RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                         emb_dropout=0.1)
```

```{.python .input #bptt-vanishing-and-exploding-gradients-2}
%%tab tensorflow
with d2l.try_gpu():
    rnn = d2l.RNNScratch(num_inputs=512, num_hiddens=128)
    model = d2l.RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4,
                             dropout=0.5, emb_dropout=0.1)
```

我们以学习率（learning rate）`lr=4`、全局梯度裁剪 `gradient_clip_val=1`，把 `model` 训练 10 轮（epoch）。

```{.python .input #bptt-vanishing-and-exploding-gradients-3}
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

为了在更长的视野（horizon）上探测梯度如何流动，我们抽取 256 段长度为 $L = 64$（训练窗口的两倍）的随机验证（validation）片段（segment）`seqs`，以及紧随其后的词元 `targets`。

```{.python .input #bptt-vanishing-and-exploding-gradients-4}
L = 64
val = d2l.numpy(data.X[data.num_train:data.num_train + data.num_val, 0])
starts = np.random.default_rng().choice(len(val) - L, 256, replace=False)
seqs = np.stack([val[s:s + L] for s in starts])  # (256, L) token ids
targets = val[starts + L]                        # The token after each stretch
```

现在让 `model.rnn` 在 `seqs` 上做前向计算，把全部 64 个逐步隐藏状态收集到 `H` 中，并取出最后一步的 `logits`，以及权重矩阵 `W_hh` 与 `W_hq`。

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab mxnet
states, _ = model.rnn(model.embedding(
    d2l.tensor(seqs, dtype=d2l.int32, ctx=d2l.try_gpu())))
logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(d2l.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh.data()), d2l.numpy(model.W_hq.data())
```

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab pytorch
with torch.inference_mode():
    states, _ = model.rnn(model.embedding(
        d2l.tensor(seqs, device=d2l.try_gpu())))
    logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(d2l.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh), d2l.numpy(model.W_hq)
```

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab tensorflow
states, _ = model.rnn(model.embedding(tf.constant(seqs)))
logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(tf.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh), d2l.numpy(model.W_hq)
```

```{.python .input #bptt-vanishing-and-exploding-gradients-5}
%%tab jax
states, _ = model.rnn(model.embedding(jnp.array(seqs)))
logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(jnp.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh[...]), d2l.numpy(model.W_hq[...])
```

从最后一步的损失梯度 $\partial L_L / \partial \mathbf{O}_L = \textrm{softmax}(\mathbf{O}_L) - \mathbf{Y}_L$ 出发，我们经由 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_\textrm{hh}^\top$ 沿时间反向步进，并把相对梯度范数 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 的几何平均（geometric mean）画成滞后（lag）$k$ 的函数。

```{.python .input #bptt-vanishing-and-exploding-gradients-6}
P = np.exp(logits - logits.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
P[np.arange(len(targets)), targets] -= 1  # dL/dO: softmax minus one-hot
G = (P @ W_hq.T).astype(np.float64)       # dL/dH at the last step
norms = []
for t in range(L - 1, -1, -1):            # Backward through time
    norms.append(np.linalg.norm(G, axis=1))
    G = (G * (1 - H[t] ** 2)) @ W_hh.T    # Through the tanh, then W_hh
rel = np.exp(np.log(np.array(norms) / norms[0]).mean(1))
print(f'spectral radius of W_hh: {np.abs(np.linalg.eigvals(W_hh)).max():.2f}; '
      f'mean tanh derivative: {(1 - H ** 2).mean():.2f}')
print('relative gradient norm at lags 1, 2, 4, 8, 16, 32:',
      [float(f'{rel[k]:.2g}') for k in (1, 2, 4, 8, 16, 32)])
d2l.plot(np.arange(L), rel, 'lag $k$', 'relative gradient norm',
         yscale='log', figsize=(4.5, 3))
```

尽管训练得到的 $\mathbf{W}_\textrm{hh}$ 谱半径接近 $1.8$，这在纯线性递推中会爆炸，实际的梯度却迅速消失：大约八步之内就降到初始范数的 1% 以下，跨过 32 个词元则缩到几个十亿分之一。每一个反向步都保留略多于一半的梯度范数（滞后 8 处打印出的值给出 $0.008^{1/8} \approx 0.55$），接近把谱半径乘以平均 $\tanh$ 导数所得的粗略估计 $1.8 \times 0.27 \approx 0.5$。这一衰减与 :numref:`sec_rnn-scratch` 中的发现相符：按位置的验证损失在两三个词元的上下文之后便趋于平坦，但这并不能证明梯度消失就是原因。在滞后 2 与 4 处，梯度仍大约有原来的三分之一和十分之一，随机梯度下降（stochastic gradient descent, SGD）平常仍能在这一衰减下完成学习；而且 :numref:`sec_rnn-scratch` 的 Kneser--Ney 计数完全不用梯度，也在同样的上下文长度上饱和。这一衰减所排除的，是从更远得多的词元去学习，无论数据里究竟有什么。

### 梯度爆炸与梯度消失的补救（Remedies for Exploding and Vanishing Gradients）
:label:`subsec_bptt-gradient-pathologies`

梯度爆炸与梯度消失需要根本不同的补救。因为爆炸的梯度可能在一次过大的更新里损坏参数，全局梯度裁剪（:numref:`sec_rnn`）提供了一种简单的防护——然而把整个梯度和 :eqref:`eq_bptt_partial_L_ht` 乘上一个标量，永远不会改变远处滞后与近处滞后的*相对*权重。因此，要克服梯度消失，就必须改变递推本身，使状态雅可比沿记忆方向保持在 1 附近：或者经由*门控*（gated）循环单元（recurrent cell）（例如 LSTM 与 GRU），造出一条由学到的门（gate）控制的加性记忆通路；或者经由*结构化线性递推*（structured linear recurrence）与状态空间模型（state space model），去掉状态的非线性，并把特征值（eigenvalue）约束在单位圆附近。这两个家族都在 :numref:`chap_modern_rnn` 中展开。

## 截断的通过时间的反向传播（Truncated Backpropagation Through Time）

在整篇含 $T$ 个词元的语料上计算 :eqref:`eq_bptt_partial_L_ht_recur`，需要把全部 $T$ 个前向隐藏状态留在内存（memory）里，并且为了一次参数更新走完所有 $T$ 步。*截断的通过时间的反向传播*为每次更新的内存和计算都设了上限：把长序列流切成长度为 $T_0$ 的固定片段，并在每个片段边界停止反向传播（:numref:`fig_truncated_bptt`）。

![词元序列上完整的与截断的通过时间的反向传播。两者运行同一条前向传播（灰色）。完整的反向传播把梯度（红色）沿整条序列送回。截断把序列切成每段四个词元，并在每个边界处分离（detach）状态：状态的值进入下一段，但没有梯度跨过边界流回。](../img/mdl-rnn-truncated-bptt.svg)
:label:`fig_truncated_bptt`

无论每个窗口把 $\mathbf{H}_0 = \mathbf{0}$ 重置（如 :numref:`sec_rnn-scratch`），还是把上一段的最终状态向前携带，同时把它从计算图（computational graph）上*分离*（如 :numref:`fig_truncated_bptt`），都没有任何梯度跨过片段边界，从而规定了一条至多 $T_0$ 步的硬性学习视野 :cite:`Jaeger.2002`。然而在普通循环神经网络里，梯度消失在大约八步之后就已经掐断了反向信号，这远在我们 32 个词元的窗口之内，因此单靠加长窗口并不能延长模型的有效记忆。

## 小结

通过时间的反向传播把通常的反向传播用到展开后的循环神经网络上，经由 :eqref:`eq_bptt_partial_L_ht_recur` 把损失敏感度（sensitivity）反向传回，并跨时间步把参数梯度加总（:eqref:`eq_bptt_param_grads`）。往回走 $k$ 步的梯度要乘上 $k$ 个状态雅可比，在线性循环神经网络中这归结为 $(\mathbf{W}_\textrm{hh}^\top)^k \sim \rho^k$，因此 $\rho > 1$ 时梯度爆炸，$\rho < 1$ 时梯度消失。加上 $\tanh$，每一步再乘以 $1 - \mathbf{H}_t^2 \in (0, 1]$，于是我们训练好的循环神经网络里的梯度尽管 $\rho \approx 1.8$，仍在大约八步之内降到 1% 以下。梯度裁剪压住爆炸的尖峰，截断的通过时间的反向传播限制每次更新的内存与计算，而要在长视野上保住梯度，还需要架构上的创新（:numref:`chap_modern_rnn`）。

## 练习

1. **手算反向传播（Backward Pass by Hand）。** `RNNScratch`（:numref:`sec_rnn-scratch`）的一步计算
   $$\mathbf{H}_t = \tanh(\mathbf{X}_t \mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}} + \mathbf{b}_\textrm{h}).$$
   设 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 为从后面的步骤以及第 $t$ 步的输出到达的梯度。
    1. 推导这一步对
       $\partial L / \partial \mathbf{W}_{\textrm{xh}}$、
       $\partial L / \partial \mathbf{W}_{\textrm{hh}}$、
       $\partial L / \partial \mathbf{b}_\textrm{h}$ 与
       $\partial L / \partial \mathbf{H}_{t-1}$ 的贡献，把它们写成
       $\mathbf{G}_t$、$\mathbf{X}_t$、$\mathbf{H}_t$、$\mathbf{H}_{t-1}$
       与 $\mathbf{W}_{\textrm{hh}}$ 的函数。
    1. 把第 $t-1$ 步的输出贡献加到对 $\partial L / \partial \mathbf{H}_{t-1}$ 的贡献上，就得到 $\mathbf{G}_{t-1}$ 的一个递推。证明去掉 $\tanh$ 和偏置之后，它归结为
       :eqref:`eq_bptt_partial_L_ht_recur`，并指出 $\tanh$ 在每一步添上的那个因子。
       再解释参数梯度如何在一个窗口的 $T$ 步上累积，并与 :eqref:`eq_bptt_param_grads` 比较。

    *改编自 CMU 11-785，
    [作业 3 第 1 部分](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)。*
   :exlabel:`ex_bptt-backward-pass-hand`

1. **幂迭代与对齐（Power Iteration and Alignment）。** 设
   $\mathbf{M} \in \mathbb{R}^{h \times h}$ 为对称（symmetric）矩阵，特征值为
   $\lambda_i$，特征向量为 $\mathbf{v}_i$，$i = 1, \ldots, h$，
   并按 $|\lambda_i| \geq |\lambda_{i+1}|$ 排序。
    1. 证明 $\mathbf{M}^k$ 的特征值为 $\lambda_i^k$，特征向量与原来相同。
    1. 证明：对条目为相互独立的标准正态（standard normal）的随机向量（vector）
       $\mathbf{x} \in \mathbb{R}^h$，随着 $k$ 增大，$\mathbf{M}^k \mathbf{x}$
       会与 $\mathbf{v}_1$ 对齐。说明这要求特征值满足什么条件，以及对齐在何种意义下成立。
    1. 这对循环神经网络的梯度 :eqref:`eq_bptt_partial_L_ht`
       还有什么含义，除了它的范数变化之外？

1. [code] **用代码做反向传播（Backward Pass in Code）。** ● 像 :numref:`sec_rnn-scratch` 那样，在
   `d2l.TimeMachine` 上训练 `d2l.RNNLMScratch`。利用单步梯度以及习题 :exref:`ex_bptt-backward-pass-hand` 的递推，只用张量（tensor）运算实现其 `RNNScratch` 单元在整个窗口上的反向传播，起点是损失关于
   logit 的梯度（:numref:`subsec_softmax_and_derivatives`）。在一个训练小批量上运行，并把你得到的 `W_xh`、`W_hh` 与 `b_h` 的梯度，与自动微分（automatic differentiation）算出的结果相比较。

    *改编自 CMU 11-785，
    [作业 3 第 1 部分](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf)。*

1. [code] **非线性雅可比（Nonlinear Jacobians）。** ● 抽取一个随机的对称
   $100 \times 100$ 矩阵，把它重新缩放到谱半径
   $\rho \in \{0.9, 1.0, 1.1\}$，并在对数坐标轴（logarithmic axis）上把它的 $k^\textrm{th}$ 次幂的范数 $\|\mathbf{J}^k\|$ 对 $k$ 作图：会得到三条直线，正如特征值所预言的那样。然后离开对称的线性情形。
    1. 把对称矩阵换成一般的、非对称（nonsymmetric）的
       $\mathbf{W}_\textrm{hh}$，分别缩放到每一个半径，并画出
       $\|\mathbf{J}^k\|$ 对 $k$ 的图。报告 $\rho = 0.9$ 时
       $\|\mathbf{J}^k\|$ 的最大值，以及它出现的滞后。
       解释为什么比值 $\|\mathbf{J}^k\| / \rho^k$ 可以大于 1，
       以及为什么它在 $k$ 增大时仍然有界（随机矩阵以概率（probability） 1 可对角化（diagonalizable））。
    1. 回到对称的 $\mathbf{W}_\textrm{hh}$，对单条序列（$\mathbf{H}_t \in \mathbb{R}^{1 \times h}$）运行
       $\tanh$ 循环神经网络
       $$\mathbf{H}_t = \tanh(\mathbf{H}_{t-1}\mathbf{W}_\textrm{hh} + \mathbf{X}_t), \qquad \mathbf{H}_0 = \mathbf{0},$$
       输入 $\mathbf{X}_t$ 的条目相互独立地抽自 $\mathcal{N}(0, s^2)$。
       对 $s = 0.1$ 与 $s = 1$，画出沿轨迹的雅可比乘积
       $\partial \mathbf{H}_j / \partial \mathbf{H}_{j-1}$ 的范数。非线性与输入尺度怎样改变范数的增长，为什么？
    1. 解释为什么 $\mathbf{W}_\textrm{hh}$ 的最大奇异值（singular value）小于 1 就足以使该乘积缩小，而最大奇异值大于 1 是它增长的必要但不充分条件 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`。
       把这一论证与你在 $\rho = 0.9$ 和
       $\rho = 1.1$ 处的 $\tanh$ 曲线联系起来。

1. [code] **窗口长度与记忆视野（Window Length and Memory Horizon）。** ● 在 :numref:`subsec_bptt_analysis` 的模型里，最后一项损失的梯度在大约八步之内就降到其大小的 1% 以下，远在 32 个词元的训练窗口之内。
    1. 在运行任何东西之前：若用 `num_steps=128` 重新训练该模型，你预期这个视野会移动吗？请根据
       :eqref:`eq_bptt_partial_L_ht` 中状态雅可比的乘积来论证。
    1. 把 `num_steps` 设为 128 重新训练，在长度为 256 个验证词元的片段上测量梯度随滞后的变化，并与你的预测比较。
    1. 对重新训练的模型，重复 :numref:`sec_rnn-scratch` 中按位置测量损失的做法。损失现在还会在上下文的第三个词元之后继续改善吗？

[讨论](https://d2l.discourse.group/t/334)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.5]{.kicker}

通过时间的反向传播（Backpropagation Through Time）<br>**展开的计算图 · 雅可比乘积 · 矩阵幂与谱半径 · 梯度消失与梯度爆炸 · 截断的通过时间的反向传播**
:::
:::

::: {.slide title="两个经验之谜，同一个数学根源（Two Empirical Mysteries with One Mathematical Root）"}
[动机与标量直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial h_t}{\partial h_{t-k}} = w_{\textrm{h}}^k$$

- **沿时间的复合乘法：** 在一维线性递推 $h_t = w_{\textrm{h}} h_{t-1} + x_t$ 中，跨滞后 $k$ 的敏感度按 $w_{\textrm{h}}^k$ 几何缩放。
- **四十步的刀刃：** 当 $w_{\textrm{h}} = 0.9$ 时，往回走 40 步的梯度缩小到 $0.9^{40} \approx 0.015$（**消失**）；当 $w_{\textrm{h}} = 1.1$ 时，它放大到 $1.1^{40} \approx 45.3$（**爆炸**）。
- **通过时间的反向传播：** 把递推沿 $T$ 步展开，并施加反向模式（reverse mode）自动微分，就能用矩阵形式解释这两种现象。
:::

::: {.col .fig}
@fig:ch08-rnn-scalar-bptt-powers
:::
:::
:::

::: {.slide title="把递推展开成权重共享的图（Unrolling a Recurrence into a Shared-Weight Graph）"}
[计算图的结构]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial w_{\textrm{h}}} = \frac{1}{T}\sum_{t=1}^T \frac{\partial l(y_t, o_t)}{\partial o_t}\,\frac{\partial o_t}{\partial h_t}\,\frac{\partial h_t}{\partial w_{\textrm{h}}}$$

- **沿深度的权重绑定（weight tying）：** 沿 $T$ 步展开得到一个深度为 $T$ 的网络，其中 $w_{\textrm{h}}$ 在每一步 $t \in \{1, \ldots, T\}$ 共享。
- **权重共享下的全导数（total derivative）：** 由多元链式法则（chain rule），$w_{\textrm{h}}$ 累积全部 $T$ 步上局部梯度路径的**和**。
- **递推的敏感度：** 改变 $w_{\textrm{h}}$ 会改变 $h_t = g(h_{t-1}, x_t, w_{\textrm{h}})$，既在第 $t$ 步直接起作用，也经由 $h_{t-1}$ 间接起作用。
:::

::: {.col .fig}
@fig:ch08-rnn-shared-weight-accumulation
:::
:::
:::

::: {.slide title="沿时间的链式法则：前向敏感度递推（Chain Rule Over Time: Forward Sensitivity Recursion）"}
[雅可比乘积的展开]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial h_t}{\partial w_{\textrm{h}}} = \frac{\partial g_t}{\partial w_{\textrm{h}}} + \sum_{i=1}^{t-1}\left(\prod_{j=i+1}^t \frac{\partial g_j}{\partial h_{j-1}}\right)\frac{\partial g_i}{\partial w_{\textrm{h}}}$$

- **一阶敏感度递推：** 应用链式法则得到 $\frac{\partial h_t}{\partial w_{\textrm{h}}} = u_t + c_t \frac{\partial h_{t-1}}{\partial w_{\textrm{h}}}$，即时效应为 $u_t = \partial g_t / \partial w_{\textrm{h}}$，步雅可比为 $c_t = \partial g_t / \partial h_{t-1}$。
- **为什么反向模式的通过时间的反向传播更优：** 对每一对 $(i, t)$ 分别计算 $\prod_{j=i+1}^t c_j$，要花费 $O(T^2)$ 次雅可比乘积；反向模式自动微分把这个和向后分解，只需单次 $O(T)$ 扫描。
:::

::: {.col .fig}
@fig:ch08-rnn-forward-vs-reverse-bptt
:::
:::
:::

::: {.slide title="展开的线性循环神经网络中的前向流与反向流（Forward and Backward Flows in an Unrolled Linear RNN）"}
[矩阵形式的通过时间的反向传播]{.kicker}

为看清反向扫描确切的矩阵结构，考虑一个小批量线性循环神经网络（$\phi = \textrm{id}$，偏置为零），输入 $\mathbf{X}_t \in \mathbb{R}^{b \times d}$，状态 $\mathbf{H}_t \in \mathbb{R}^{b \times h}$，输出 $\mathbf{O}_t \in \mathbb{R}^{b \times q}$：

::: {.cols .vc}
::: {.col}
- **前向方程（灰色箭头）：**
  $$\mathbf{H}_t = \mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$$
  $$\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}}$$
- **每个隐藏状态有两个外出的子节点：** 在展开的图中，每个状态 $\mathbf{H}_t$（$t < T$）送入两个下游节点：紧接的输出 $\mathbf{O}_t$（经由 $\mathbf{W}_{\textrm{hq}}$）与下一个状态 $\mathbf{H}_{t+1}$（经由 $\mathbf{W}_{\textrm{hh}}$）。
- **反向流（红色箭头）：** 由反向模式微分，伴随量（adjoint）$\mathbf{G}_t = \partial L / \partial \mathbf{H}_t$ 是节点 $\mathbf{H}_t$ 处两条流入的红色箭头之和。
:::

::: {.col .fig}
![](../img/mdl-rnn-bptt.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="隐藏状态梯度的反向递推（The Backward Recursion for Hidden-State Gradients）"}
[反向模式的动态规划]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_t = \frac{\partial L}{\partial \mathbf{O}_t}\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$$

- **$\mathbf{H}_t$ 处的两条流入路径：** 因为 $\mathbf{H}_t$ 同时送入 $\mathbf{O}_t$ 与 $\mathbf{H}_{t+1}$，它的伴随量 $\mathbf{G}_t = \partial L / \partial \mathbf{H}_t \in \mathbb{R}^{b \times h}$ 把局部输出敏感度与反向传回的未来伴随量相加（且 $\mathbf{G}_{T+1} = \mathbf{0}$）。
- **单次 $O(T)$ 反向扫描：** 从 $t = T$ 降到 $1$ 的每一步，只需要一次用 $\mathbf{W}_{\textrm{hh}}^\top$ 做的 $(b \times h) \times (h \times h)$ 通用矩阵乘法（general matrix multiplication, GEMM）。
:::

::: {.col .fig}
@fig:ch08-rnn-adjoint-node-recursion
:::
:::
:::

::: {.slide title="展开 G_t：跨时间滞后的矩阵幂（Unrolling G_t: Matrix Powers Across Time Lags）"}
[显式的矩阵幂展开]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_t = \sum_{j=t}^T \frac{\partial L}{\partial \mathbf{O}_j}\,\mathbf{W}_{\textrm{hq}}^\top \big(\mathbf{W}_{\textrm{hh}}^\top\big)^{j-t}$$

$$\frac{\partial L}{\partial \mathbf{W}_{\textrm{hh}}} = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t, \quad \frac{\partial L}{\partial \mathbf{W}_{\textrm{xh}}} = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$$

- **滞后 $k$ 的算子：** 第 $j$ 步的损失信号穿过 $k^\textrm{th}$ 次矩阵幂 $(\mathbf{W}_{\textrm{hh}}^\top)^k$（$k = j - t$）到达 $\mathbf{H}_t$。
- **外积的累积：** 一旦算出 $\mathbf{G}_{1:T}$，权重梯度就是每步一个外积之和。
:::

::: {.col .fig}
@fig:ch08-rnn-lag-matrix-powers
:::
:::
:::

::: {.slide title="谱半径支配矩阵幂的增长（Spectral Radius Governs Matrix Power Growth）"}
[特征值与奇异值分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **渐近的指数缩放（$\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho^k$）：** 记 $\rho = \max_i |\lambda_i(\mathbf{W}_{\textrm{hh}})|$ 为**谱半径**，把 $\mathbf{W}_{\textrm{hh}}^\top$ 升到 $k^\textrm{th}$ 次幂，会把每个特征向量缩放 $\lambda_i^k$：
  - **消失（$\rho < 1$）：** $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \to 0$，按指数速率。
  - **爆炸（$\rho > 1$）：** 主导特征空间（eigenspace）按 $\rho^k \to \infty$ 增长。
  - **临界边界（$\rho = 1$）：** 只有 $|\lambda_i| = 1$ 能在长视野上保持范数。
- **短暂的非正规（non-normal）增长：** 若 $\mathbf{W}_{\textrm{hh}}$ 非对称，且 $\sigma_{\max}(\mathbf{W}_{\textrm{hh}}) > 1 > \rho$，范数可以在小滞后处先鼓起，然后 $\rho^k$ 才衰减。
:::

::: {.col .fig}
@fig:ch08-rnn-spectral-radius-regimes
:::
:::
:::

::: {.slide title="tanh 非线性如何不同于线性的通过时间的反向传播（How the tanh Nonlinearity Contrasts with Linear BPTT）"}
[非线性状态雅可比]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_{t-1} = \frac{\partial L}{\partial \mathbf{O}_{t-1}}\mathbf{W}_{\textrm{hq}}^\top + \Big(\mathbf{G}_t \odot \big(1 - \mathbf{H}_t^2\big)\Big)\mathbf{W}_{\textrm{hh}}^\top$$

- **严格的局部收缩（contraction）：** 因为 $H_{t,i} \in (-1, 1)$，$\tanh'(z) = 1 - \mathbf{H}_t^2$ 的每一个条目都落在 $(0, 1]$ 内，从不放大梯度。
- **饱和加速消失：** 只要某个隐藏单元在 $\pm 1$ 附近饱和，$1 - H_{t,i}^2 \approx 0$ 就会掐断反向的梯度流。
- **有效的逐步乘数：** 即便 $\rho(\mathbf{W}_{\textrm{hh}}) > 1$，净的逐步因子 $\overline{(1 - H^2)} \cdot \rho(\mathbf{W}_{\textrm{hh}})$ 仍可能远小于 $1$。
:::

::: {.col .fig}
@fig:ch08-rnn-tanh-contraction
:::
:::
:::

::: {.slide title="梯度视野实验的设置（L = 64）（Setting Up the Gradient Horizon Experiment (L = 64)）"}
[对我们训练好的循环神经网络做经验探测]{.kicker}

为测量梯度在来自 §{sec_rnn} 的、已经训练好的语言模型里实际能传多远（$d = 512, h = 128$，暂退法 $0.5$，裁剪于 $\theta = 1$），我们让训练好的网络在 256 段长度为 $L = 64$ 个词元的验证片段上做前向计算：

@-bptt-vanishing-and-exploding-gradients-4

@-bptt-vanishing-and-exploding-gradients-5

- **分离出滞后 $k$ 的敏感度：** 我们取最终位置 $t = L$ 处的交叉熵（cross-entropy）损失，并经由 $\mathbf{G}_{t-1} = (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ 把 $\mathbf{G}_t$ 反向传播 64 步，不加入中间各步的输出损失。
:::

::: {.slide title="训练好的循环神经网络内部测得的梯度衰减（Measured Gradient Decay Inside the Trained RNN）"}
[经验探测的结果]{.kicker}

::: {.cols .vc}
::: {.col}
把几何平均的相对梯度范数 $\|\mathbf{G}_{L-k}\| / \|\mathbf{G}_L\|$ 对滞后 $k \in \{0, \ldots, 63\}$ 作图，就解释了来自 §{sec_rnn} 的短视野：

- **权重大，消失快：** 尽管 $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$，$\tanh$ 饱和把平均导数降到 $\overline{1 - H^2} \approx 0.27$。
- **$\approx 0.55\times$ 每步：** 梯度每步缩小将近一半（$1.80 \times 0.27 \approx 0.49$），到滞后 $k = 8$ **降到 $1\%$ 以下**，到滞后 32 则到 $\sim 10^{-9}$。
- **有效记忆很短：** 滞后 2–4 保留信号的 $10\text{--}35\%$（Kneser–Ney 也在这里饱和）；超过滞后 8，几乎没有梯度到达 $\mathbf{W}_{\textrm{hh}}$。
:::

::: {.col .fig}
@!bptt-vanishing-and-exploding-gradients-6
:::
:::
:::

::: {.slide title="为什么梯度裁剪治得了爆炸，治不了消失（Why Gradient Clipping Fixes Explosion, Not Vanishing）"}
[两种梯度病态的不对称]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{G}_t = \sum_{j=t}^T \frac{\partial L}{\partial \mathbf{O}_j}\mathbf{W}_{\textrm{hq}}^\top \prod_{i=t+1}^j \mathbf{J}_i$$

- **裁剪治得了什么（爆炸的尖峰）：** 当一条未饱和的轨迹使 $\|\mathbf{g}\| \gg \theta$ 时，按 $\theta/\|\mathbf{g}\|$ 重新缩放，把步长封顶在 $\eta\theta$，参数就不能发散。
- **裁剪治不了什么（消失的比值）：** 把整个梯度和 $\mathbf{g}$ 乘上单独一个标量，对滞后 $0$ 与滞后 $20$ 的项一视同仁——短程信号与长程信号之间 $1 : 10^{-6}$ 的比值保持不变。
:::

::: {.col .fig}
@fig:ch08-rnn-clipping-lag-ratios
:::
:::
:::

::: {.slide title="架构上的补救：门与线性递推（Architectural Remedies: Gates and Linear Recurrences）"}
[状态空间模型一章的预告]{.kicker}

要克服梯度消失，就得重新设计循环状态转移 $g$，使逐步雅可比 $\mathbf{J}_t = \partial \mathbf{H}_t / \partial \mathbf{H}_{t-1}$ 沿记忆方向的特征值接近 $1$：

| 架构家族 | 核心的状态转移机制 | 状态雅可比为何保持在单位阵附近（$\mathbf{J}_t \approx \mathbf{I}$） |
|---|---|---|
| **普通 $\tanh$ 循环神经网络（§{sec_rnn}）** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{J}_t = \textrm{diag}(1 - \mathbf{H}_t^2)\mathbf{W}_{\textrm{hh}}^\top$，只要单元饱和就每步收缩 $\sim 0.5\times$ |
| **门控循环神经网络（LSTM、GRU — 门控循环网络一节）** | 加性细胞状态（cell state）$\mathbf{C}_t = \mathbf{F}_t \odot \mathbf{C}_{t-1} + \mathbf{I}_t \odot \tilde{\mathbf{C}}_t$，带学到的 sigmoid 门 $\mathbf{F}_t \in (0, 1)^h$ | 当遗忘门（forget gate）$\mathbf{F}_t \approx \mathbf{1}$ 时，$\partial \mathbf{C}_t / \partial \mathbf{C}_{t-1} = \textrm{diag}(\mathbf{F}_t) \approx \mathbf{I}$，形成一条不衰减的梯度高速通路（gradient highway） |
| **结构化状态空间模型（SSM / 线性循环神经网络 — 线性递推与状态空间模型两节）** | 线性状态递推 $\mathbf{h}_t = \mathbf{A}\mathbf{h}_{t-1} + \mathbf{B}\mathbf{x}_t$，带非线性读出层（readout layer） | 彻底去掉循环 $\tanh$ 的饱和，并把 $\mathbf{A}$ 的特征值约束在单位圆盘（unit disk）附近（$|\lambda_i| \le 1$） |
:::

::: {.slide title="全序列通过时间的反向传播的内存与计算代价（The Memory and Compute Cost of Full-Sequence BPTT）"}
[长序列上的系统瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **激活内存随 $T$ 线性增长（$O(Tbh)$）：** 在第 $t$ 步计算反向传播，既需要 $\mathbf{H}_t$（用于 $1 - \mathbf{H}_t^2$），也需要 $\mathbf{H}_{t-1}$（用于 $\mathbf{H}_{t-1}^\top \mathbf{G}_t$）。反向模式自动微分必须把全部 $T$ 个状态留在显存（VRAM）里，直到反向扫描结束。
- **更新延迟（latency）按 $O(T)$ 缩放：** 在《时间机器》（*The Time Machine*）上做完整的通过时间的反向传播（$T = 65{,}741$ 个词元），会为**一次权重更新**运行 $65{,}741$ 步前向和 $65{,}741$ 步反向。
:::

::: {.col .fig .big}
@fig:ch08-rnn-full-bptt-memory-wall
:::
:::
:::

::: {.slide title="截断的通过时间的反向传播：跨片段分离状态（Truncated BPTT: Detaching State Across Segments）"}
[限制每次更新的内存与计算]{.kicker}

**截断的通过时间的反向传播（TBPTT）**把长序列切成固定长度 $T_0$ 的片段（例如 $T_0 = 32$ 个词元），并在每个片段边界停止反向传播：

::: {.cols .vc}
::: {.col}
- **前向状态继续传递，反向梯度停止：** 在连续片段上串流时，最终状态 $\mathbf{H}_{T_0}$ 在从自动微分（autograd）图上**分离**之后，作为下一段的初始状态传入（停止它的梯度）。
- **$O(T_0 bh)$ 的内存与更频繁的更新：** 自动微分在每次更新之后立即释放该片段的计算图，把内存限制在 $T_0$ 个状态。
:::

::: {.col .fig .big}
![](../img/mdl-rnn-truncated-bptt.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="截断视野的统计权衡（Statistical Trade-Offs of Truncation Horizons）"}
[截断牺牲了什么]{.kicker}

把反向传播截断到长度为 $T_0$ 的窗口，是用有界的内存和可并行的小批量打乱，换掉长程梯度的信用分配（credit assignment）：

- **$T_0$ 步的硬性信用分配视野：** 在长度 $T_0 = 32$ 的片段内，位置 $j \in \{1, \ldots, 32\}$ 处的损失在该片段内反向传播 $j - 1$ 步（至多 $31$ 步，平均 $15.5$ 步），并且**从不把梯度送过被分离的边界**进入前一段。
- **零状态窗口与分离后的流式传递：** 在 §{sec_rnn} 中，`d2l.TimeMachine` 抽取从 $\mathbf{H}_0 = \mathbf{0}$ 开始的、打乱后的 32 词元窗口，使小批量对随机梯度下降是独立同分布（independent and identically distributed, i.i.d.）的；有状态的流式传递把 $\mathbf{H}_{T_0}$ 跨片段带过去，作为推理（inference）时的上下文，但仍在 $T_0$ 处阻断梯度。
- **哪一个视野先成为约束？** 在我们的普通 $\tanh$ 循环神经网络里，梯度在滞后 $k = 8 \ll T_0 = 32$ 时就已经消失到 $1\%$ 以下——所以起作用的瓶颈是这个单元的雅可比衰减，而不是 32 个词元的窗口。
:::

::: {.slide title="概念检查：通过时间的反向传播中的雅可比、裁剪与分离（Concept Check: BPTT Jacobians, Clipping & Detach）"}
[检查你的理解]{.kicker}

检验你对矩阵幂、图的分离和梯度视野的掌握：

1. **跨过 32 个词元窗口的敏感度：** 在 $T_0 = 32$ 个词元的窗口上，线性循环神经网络里有多少个步雅可比把 $t = 32$ 处的最终损失与初始状态 $\mathbf{H}_1$ 隔开？若 $\rho(\mathbf{W}_{\textrm{hh}}) = 0.9$ 与 $\rho(\mathbf{W}_{\textrm{hh}}) = 1.1$，该敏感度分别按什么因子缩放？
2. **漏掉分离的错误：** 假设在 GPU 上用连续的 1,000 个 32 词元片段训练循环神经网络，把 `state` 从片段 $s$ 带入片段 $s+1$，却忘记在每段结束时分离 `state`（停止它的梯度）。当片段 $s = 1, 2, 3, \ldots$ 时，GPU 内存和反向运行时间会怎样？
3. **加宽普通循环神经网络的窗口：** 如果把 §{sec_rnn} 里我们的普通 $\tanh$ 循环神经网络用 `num_steps = 128` 而不是 `num_steps = 32` 重新训练，它按位置的验证损失曲线还会在第 3 个词元之后继续改善吗？为什么？

:::

::: {.slide title="概念检查：通过时间的反向传播中的雅可比、裁剪与分离（答案）（Concept Check: BPTT Jacobians, Clipping & Detach (Answers)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **$31$ 个雅可比：** 当 $\rho = 0.9$ 时，$0.9^{31} \approx 0.038$（损失了 $96\%$）；当 $\rho = 1.1$ 时，$1.1^{31} \approx 19.2$。把 $\rho$ 在 $1.0$ 附近移动 $\pm 10\%$，32 步的梯度范数改变 **$500\times$**。
2. **图的无界增长：** 没有分离，片段 $s$ 就与此前所有片段 $1, \ldots, s-1$ 的计算图保持相连。反向运行时间与 GPU 内存在每一步按 $O(s \cdot T_0)$ 线性增长，直到反向传播内存耗尽（out of memory, OOM）。
3. **不会：** 测得的衰减为每步 $\approx 0.55$，因此梯度在 8 步之内降到 $1\%$ 以下，与窗口长度无关，于是把 $T_0$ 从 $32 \to 128$ 并不会增加任何可用的长程梯度信号。
:::
:::

::: {.slide title="小结：通过时间的反向传播（BPTT）（Summary: Backpropagation Through Time (BPTT)）"}
[本节要点]{.kicker}

| 概念 / 机制 | 数学表达式 | 缩放 / 渐近 | 实际后果 |
|---|---|---|---|
| **线性反向递推** | $\mathbf{G}_t = \nabla_{\mathbf{O}_t} L\,\mathbf{W}_{\textrm{hq}}^\top + \mathbf{G}_{t+1}\mathbf{W}_{\textrm{hh}}^\top$ | 一次 $O(T)$ 反向扫描（每步 $1$ 次通用矩阵乘法） | 展开图上精确的反向模式自动微分 |
| **展开的滞后 $k$** | $\mathbf{G}_t = \sum_{j=t}^T \nabla_{\mathbf{O}_j} L\,\mathbf{W}_{\textrm{hq}}^\top (\mathbf{W}_{\textrm{hh}}^\top)^{j-t}$ | $\|(\mathbf{W}_{\textrm{hh}}^\top)^k\| \sim \rho(\mathbf{W}_{\textrm{hh}})^k$ | $\rho < 1 \implies$ 消失；$\rho > 1 \implies$ 爆炸 |
| **非线性 $\tanh$ 的通过时间的反向传播** | $\mathbf{G}_{t-1} = \nabla_{\mathbf{O}_{t-1}} L\,\mathbf{W}_{\textrm{hq}}^\top + (\mathbf{G}_t \odot (1 - \mathbf{H}_t^2))\mathbf{W}_{\textrm{hh}}^\top$ | 测得的衰减为每步 $\approx 0.55$（粗略估计 $\overline{(1 - H^2)}\,\rho \approx 0.49$） | 尽管 $\rho \approx 1.8$，梯度范数仍在 $\sim 8$ 步内降到 $1\%$ 以下 |
| **共享的参数梯度** | $\nabla_{\mathbf{W}_{\textrm{hh}}} L = \sum_{t=1}^T \mathbf{H}_{t-1}^\top \mathbf{G}_t$, $\nabla_{\mathbf{W}_{\textrm{xh}}} L = \sum_{t=1}^T \mathbf{X}_t^\top \mathbf{G}_t$ | $T$ 个外积之和；需要存储 $\mathbf{H}_{1:T}$ | 梯度消失时由小滞后项（$j - t \le 3$）主导 |
| **全局梯度裁剪** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | 整个和 $\mathbf{g}$ 上统一的标量因子 | 治好爆炸的更新尖峰；不能改变近处与远处滞后之比 |
| **截断的通过时间的反向传播（`detach`）** | 在长度为 $T_0$ 的片段边界处停止梯度 | 每次更新的内存限于 $O(T_0 bh)$ | 信用分配视野封顶为 $k < T_0$；长序列上必须如此 |
:::

