```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 反向传播（Backpropagation）
:label:`sec_backprop`

在 :numref:`sec_mlp-implementation` 中，我们训练了 Fashion-MNIST 多层感知机（multilayer perceptron, MLP）的全部 $203{,}530$ 个参数（parameter），一个导数（derivative）都不用手写：自动微分（automatic differentiation）替我们算出了每一个梯度（gradient）。在 :numref:`sec_autograd` 中，我们看到了一般原理——反向模式（reverse mode）自动微分把前向传播（forward pass）记录成一张计算图（computational graph），再从标量（scalar）损失（loss）出发，反向运用链式法则（chain rule）。

在本节里，我们为多层感知机打开这个黑盒。整个多层感知机只需要**三条局部的矩阵微积分（matrix calculus）法则**：矩阵乘法、广播（broadcast）的偏置（bias）加法，以及逐元激活（elementwise activation）。把它们走通，就能回答三个关键的工程问题：

1. 单次反向传播（backward pass）如何算出数十万个偏导数（partial derivative），而算术代价不超过一次前向传播的大约 $2\times$？
2. 为什么训练（training）消耗的 GPU 内存（memory）远多于推理（inference），而且这份内存随小批量（minibatch）大小 $n$ 与深度 $K$ 线性增长？
3. 死亡 ReLU 单元，以及梯度消失（vanishing gradient）与梯度爆炸（exploding gradient），如何从反向递推（backward recurrence）的机制中产生？

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #backprop-forward-propagation-backward-propagation-and-computational-graphs}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 计算图（Computational Graphs）

### 一张小图（A Small Graph）

为了以最简的形式回顾反向模式微分，考虑三个标量的表达式 $e = (a + b)\,c$，取 $a = 2, b = 1, c = -3$（:numref:`fig_mdl-mlp-backprop-small`）。*前向传播*（从左到右）算出 $u = a + b = 3$ 与 $e = u\,c = -9$。*反向传播*（从右到左）以 $\partial e / \partial e = 1$ 为种子，并在每个节点上施加一个局部导数：

- 在乘法节点 $e = u\,c$ 处：$\partial e / \partial u = c = -3$，且 $\partial e / \partial c = u = 3$。
- 在加法节点 $u = a + b$ 处：$\partial u / \partial a = \partial u / \partial b = 1$，因此 $\partial e / \partial a = \partial e / \partial b = -3$。

![$a = 2, b = 1, c = -3$ 时 $e = (a + b)\,c$ 的计算图，标出前向的值（黑色）与反向模式导数 $\partial e / \partial (\cdot)$（红色）。](../img/mdl-mlp-backprop-small.svg)
:label:`fig_mdl-mlp-backprop-small`

这里已经能看到两条普遍法则：（i）加法节点把流入的梯度原样复制给每一个加数，乘法节点则把流入的梯度乘以*另一个*因子（因此前向传播必须缓存（cache）$u$ 与 $c$）；（ii）反向传播按*逆拓扑序*（reverse topological order）遍历这张图。

### 多层感知机的图（The Graph of an MLP）

现在考虑我们这个单隐藏层（hidden layer）的多层感知机（:numref:`fig_forward`）。小批量为 $\mathbf{X} \in \mathbb{R}^{n \times d}$，参数为 $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$、$\mathbf{b}^{(1)} \in \mathbb{R}^h$、$\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$、$\mathbf{b}^{(2)} \in \mathbb{R}^q$，并带有 $\ell_2$ 权重衰减（weight decay）惩罚 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$：

$$
\begin{aligned}
\mathbf{Z} &= \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}, \\
\mathbf{H} &= \phi(\mathbf{Z}), \\
\mathbf{O} &= \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}, \\
J &= L(\mathbf{O}, \mathbf{Y}) + s,
\end{aligned}
$$
:eqlabel:`eq_backprop-forward`

其中 $L$ 是小批量上的平均交叉熵损失（cross-entropy loss），$\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ 是平方弗罗贝尼乌斯范数（Frobenius norm）。

![带权重衰减的单隐藏层多层感知机，其前向传播的计算图（$d = 784, h = 256, q = 10$）。参数节点加了阴影；每个权重矩阵同时送入它所在的仿射层（affine layer）与正则化（regularization）惩罚 $s$。](../img/mdl-mlp-forward-graph.svg)
:label:`fig_forward`

## 穿过多层感知机的反向传播（Backpropagation through an MLP）

### 矩阵的局部法则（Local Rules for Matrices）

对任意矩阵 $\mathbf{A}$，我们用 $\partial J / \partial \mathbf{A}$ 表示由偏导数 $(\partial J / \partial a_{ij})$ 排成的、与 $\mathbf{A}$ *形状完全相同*的矩阵。三条局部的向量–雅可比（vector–Jacobian）法则（:numref:`subsec_mdl-layer-vjp`）覆盖多层感知机的每一层：

1. **矩阵乘法（$\mathbf{A} = \mathbf{X}\mathbf{W}$，其中 $\mathbf{X} \in \mathbb{R}^{n \times d}$、$\mathbf{W} \in \mathbb{R}^{d \times h}$）：** 给定上游梯度（upstream gradient）$\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$。由于 $a_{ij} = \sum_r x_{ir} w_{rj}$，链式法则给出 $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ 与 $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$，写成矩阵就是：
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   请注意形状如何恰好对上：$\mathbf{X}^\top\mathbf{G}$ 是 $(d \times n)(n \times h) = d \times h$（与 $\mathbf{W}$ 一致），$\mathbf{G}\mathbf{W}^\top$ 是 $(n \times h)(h \times d) = n \times d$（与 $\mathbf{X}$ 一致）。和标量乘法一样，计算 $\partial J / \partial \mathbf{W}$ 需要缓存的输入 $\mathbf{X}$，而计算 $\partial J / \partial \mathbf{X}$ 则把误差信号（error signal）经由 $\mathbf{W}^\top$ 反向传回去。
2. **广播的偏置加法（$\mathbf{Z} = \mathbf{A} + \mathbf{b}$，$\mathbf{b} \in \mathbb{R}^h$）：** 由于 $b_j$ 被加到第 $j$ 列的每一行 $i$ 上，$\partial J / \partial \mathbf{A} = \mathbf{G}$ 原样直接通过，而 $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$ 则把 $\mathbf{G}$ 对 $n$ 个样本（各行）求和。
3. **逐元激活（$\mathbf{H} = \phi(\mathbf{Z})$）：** 由于 $h_{ij} = \phi(z_{ij})$ 只依赖于条目 $(i, j)$，上游梯度被局部激活斜率逐项门控（阿达马积（Hadamard product）$\odot$）：
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

### 反向传播（The Backward Pass）

从 $\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ 出发（:numref:`subsec_softmax_and_derivatives`，其中 $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$，$\mathbf{Y} \in \{0, 1\}^{n \times q}$ 是独热（one-hot）标签（label）矩阵），并且 $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$。把这三条法则按逆拓扑序从输出用到输入，就得到完整的多层感知机反向传播：

$$
\begin{aligned}
\frac{\partial J}{\partial \mathbf{O}} &= \frac{1}{n}\bigl(\hat{\mathbf{Y}} - \mathbf{Y}\bigr), \\
\frac{\partial J}{\partial \mathbf{W}^{(2)}} &= \mathbf{H}^\top \frac{\partial J}{\partial \mathbf{O}} + \lambda \mathbf{W}^{(2)}, \qquad
\frac{\partial J}{\partial \mathbf{b}^{(2)}} = \Bigl(\frac{\partial J}{\partial \mathbf{O}}\Bigr)^\top \mathbf{1}, \\
\frac{\partial J}{\partial \mathbf{H}} &= \frac{\partial J}{\partial \mathbf{O}}\, \mathbf{W}^{(2)\top}, \\
\frac{\partial J}{\partial \mathbf{Z}} &= \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}), \\
\frac{\partial J}{\partial \mathbf{W}^{(1)}} &= \mathbf{X}^\top \frac{\partial J}{\partial \mathbf{Z}} + \lambda \mathbf{W}^{(1)}, \qquad
\frac{\partial J}{\partial \mathbf{b}^{(1)}} = \Bigl(\frac{\partial J}{\partial \mathbf{Z}}\Bigr)^\top \mathbf{1}.
\end{aligned}
$$
:eqlabel:`eq_backprop-mlp`

对于一般的 $K$ 层多层感知机（$\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$），每一层 $k = K-1, \ldots, 1$ 执行的都是完全相同的两步模块：

$$
\begin{aligned}
\frac{\partial J}{\partial \mathbf{Z}^{(k)}} &= \Bigl(\frac{\partial J}{\partial \mathbf{Z}^{(k+1)}}\, \mathbf{W}^{(k+1)\top}\Bigr) \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr), \\
\frac{\partial J}{\partial \mathbf{W}^{(k)}} &= \mathbf{H}^{(k-1)\top} \frac{\partial J}{\partial \mathbf{Z}^{(k)}} + \lambda \mathbf{W}^{(k)}.
\end{aligned}
$$

### 手算例子（A Worked Example）

让我们在一个很小的网络上手算 :eqref:`eq_backprop-mlp`（$n = 1, d = h = 2, q = 1$，ReLU 激活，偏置为零，$\lambda = 0$，平方损失（squared loss）$L = \frac{1}{2}(o - y)^2$）：

$$
\mathbf{X} = \begin{bmatrix} 1 & 2 \end{bmatrix},\quad
\mathbf{W}^{(1)} = \begin{bmatrix} \phantom{-}1 & 0 \\ -1 & 1 \end{bmatrix},\quad
\mathbf{W}^{(2)} = \begin{bmatrix} \phantom{-}2 \\ -1 \end{bmatrix},\quad
y = 0.
$$
:eqlabel:`eq_backprop-example`

在前向传播中（:numref:`fig_mdl-mlp-backprop-graph`），$\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$，$\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$（单元 1 没有激活），$o = \mathbf{H}\mathbf{W}^{(2)} = -2$，且 $L = \frac{1}{2}(-2)^2 = 2$。在反向传播中，$\partial L / \partial o = o - y = -2$，并且

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{W}^{(2)}} &= \mathbf{H}^\top \frac{\partial L}{\partial o} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}(-2) = \begin{bmatrix} \phantom{-}0 \\ -4 \end{bmatrix}, \\
\frac{\partial L}{\partial \mathbf{H}} &= \frac{\partial L}{\partial o}\,\mathbf{W}^{(2)\top} = \begin{bmatrix} -4 & 2 \end{bmatrix}, \\
\frac{\partial L}{\partial \mathbf{Z}} &= \begin{bmatrix} -4 & 2 \end{bmatrix} \odot \begin{bmatrix} 0 & 1 \end{bmatrix} = \begin{bmatrix} 0 & 2 \end{bmatrix}, \\
\frac{\partial L}{\partial \mathbf{W}^{(1)}} &= \mathbf{X}^\top \frac{\partial L}{\partial \mathbf{Z}} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}\begin{bmatrix} 0 & 2 \end{bmatrix} = \begin{bmatrix} 0 & 2 \\ 0 & 4 \end{bmatrix}.
\end{aligned}
$$

请注意 $\partial L / \partial \mathbf{W}^{(1)}$ 的第一列全部为零：因为 $z_1 = -1 < 0$，$\phi'(z_1) = 0$ 挡住了上游梯度 $\partial L / \partial h_1 = -4$，使它到不了任何馈入单元 1 的权重。

![手算例子 :eqref:`eq_backprop-example` 的前向值（黑色）与反向梯度（红色）。因为 $z_1 = -1 < 0$，ReLU 这道门把 $\partial L / \partial z_1$ 以及 $\partial L / \partial \mathbf{W}^{(1)}$ 的第一列置零。](../img/mdl-mlp-backprop-graph.svg)
:label:`fig_mdl-mlp-backprop-graph`

### 在小批量上检验反向传播（Checking the Backward Pass on a Minibatch）

让我们把 :eqref:`eq_backprop-mlp` 实现为 `mlp_backward`，并在一个随机的 $256 \times 784$ 小批量（$h = 256, q = 10, \lambda = 10^{-3}$）上，用 64 位浮点数（64-bit floating point）对照每个框架（framework）的自动微分来核验：

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab mxnet
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = npx.relu(Z)
    Y_hat = npx.softmax(H @ W2 + b2, axis=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2, db2 = H.T @ G_O + lambd * W2, G_O.sum(axis=0)
    G_Z = (G_O @ W2.T) * (Z > 0)  # dJ/dH, then dJ/dZ
    dW1, db1 = X.T @ G_Z + lambd * W1, G_Z.sum(axis=0)
    return dW1, db1, dW2, db2
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab pytorch
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = torch.relu(Z)
    Y_hat = torch.softmax(H @ W2 + b2, dim=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2, db2 = H.T @ G_O + lambd * W2, G_O.sum(dim=0)
    G_Z = (G_O @ W2.T) * (Z > 0)  # dJ/dH, then dJ/dZ
    dW1, db1 = X.T @ G_Z + lambd * W1, G_Z.sum(dim=0)
    return dW1, db1, dW2, db2
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab tensorflow
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = tf.nn.relu(Z)
    Y_hat = tf.nn.softmax(H @ W2 + b2, axis=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2 = tf.matmul(H, G_O, transpose_a=True) + lambd * W2
    G_Z = tf.matmul(G_O, W2, transpose_b=True) * tf.cast(Z > 0, Z.dtype)
    dW1 = tf.matmul(X, G_Z, transpose_a=True) + lambd * W1
    return dW1, tf.reduce_sum(G_Z, 0), dW2, tf.reduce_sum(G_O, 0)
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-1}
%%tab jax
def mlp_backward(X, Y, W1, b1, W2, b2, lambd):
    """Gradients of J = cross-entropy + weight decay, by backprop."""
    Z = X @ W1 + b1  # forward pass, keeping X, Z, H, and Y_hat
    H = jax.nn.relu(Z)
    Y_hat = jax.nn.softmax(H @ W2 + b2, axis=1)
    G_O = (Y_hat - Y) / X.shape[0]  # dJ/dO
    dW2, db2 = H.T @ G_O + lambd * W2, G_O.sum(axis=0)
    G_Z = (G_O @ W2.T) * (Z > 0)  # dJ/dH, then dJ/dZ
    dW1, db1 = X.T @ G_Z + lambd * W1, G_Z.sum(axis=0)
    return dW1, db1, dW2, db2
```

让我们生成一个随机的、含 256 个样本的小批量，其维度（dimension）与初始化（initialization）都与 :numref:`sec_mlp-implementation` 完全一致，并加上
$\lambda = 10^{-3}$，再把 `mlp_backward` 与每个框架内置的自动微分相比较。依照梯度检验（gradient check）的最佳实践，我们在
64 位浮点数中运行（其约 $10^{-16}$ 的舍入下限能干净地抓住哪怕极小的代数错误），并报告每个
参数张量（tensor）的最大相对偏差。

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab mxnet
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = 'float64'  # 64-bit floating point throughout the check
X = mnp.random.normal(size=(n, d), dtype=f64)
y = mnp.random.randint(0, q, (n,))
params = [mnp.random.normal(0, 0.01, (d, h), dtype=f64), mnp.zeros(h, f64),
          mnp.random.normal(0, 0.01, (h, q), dtype=f64), mnp.zeros(q, f64)]
for p in params:
    p.attach_grad()
W1, b1, W2, b2 = params
with autograd.record():
    O = npx.relu(X @ W1 + b1) @ W2 + b2
    J = (-npx.pick(npx.log_softmax(O), y).mean()
         + lambd / 2 * ((W1 ** 2).sum() + (W2 ** 2).sum()))
J.backward()  # automatic differentiation
grads = mlp_backward(X, npx.one_hot(y, q, dtype=f64), *params, lambd)
for name, p, g in zip(['W1', 'b1', 'W2', 'b2'], params, grads):
    rel = mnp.abs(p.grad - g).max() / mnp.abs(p.grad).max()
    print(f'{name}: relative difference {float(rel):.1e}')
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab pytorch
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = torch.float64  # 64-bit floating point throughout the check
X, y = torch.randn(n, d, dtype=f64), torch.randint(0, q, (n,))
params = [torch.randn(d, h, dtype=f64) * 0.01, torch.zeros(h, dtype=f64),
          torch.randn(h, q, dtype=f64) * 0.01, torch.zeros(q, dtype=f64)]
for p in params:
    p.requires_grad_(True)
W1, b1, W2, b2 = params
J = (F.cross_entropy(torch.relu(X @ W1 + b1) @ W2 + b2, y)
     + lambd / 2 * ((W1 ** 2).sum() + (W2 ** 2).sum()))
J.backward()  # automatic differentiation
with torch.no_grad():
    grads = mlp_backward(X, F.one_hot(y, q).to(f64), *params, lambd)
for name, p, g in zip(['W1', 'b1', 'W2', 'b2'], params, grads):
    rel = (p.grad - g).abs().max() / p.grad.abs().max()
    print(f'{name}: relative difference {float(rel):.1e}')
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab tensorflow
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = tf.float64  # 64-bit floating point throughout the check
X = tf.random.normal((n, d), dtype=f64)
y = tf.random.uniform((n,), 0, q, dtype=tf.int32)
params = [tf.Variable(tf.random.normal((d, h), stddev=0.01, dtype=f64)),
          tf.Variable(tf.zeros(h, f64)),
          tf.Variable(tf.random.normal((h, q), stddev=0.01, dtype=f64)),
          tf.Variable(tf.zeros(q, f64))]
W1, b1, W2, b2 = params
with tf.GradientTape() as tape:
    O = tf.nn.relu(X @ W1 + b1) @ W2 + b2
    J = (tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(y, O))
         + lambd / 2 * (tf.reduce_sum(W1 ** 2) + tf.reduce_sum(W2 ** 2)))
auto = tape.gradient(J, params)  # automatic differentiation
grads = mlp_backward(X, tf.one_hot(y, q, dtype=f64), *params, lambd)
for name, a, g in zip(['W1', 'b1', 'W2', 'b2'], auto, grads):
    rel = tf.reduce_max(tf.abs(a - g)) / tf.reduce_max(tf.abs(a))
    print(f'{name}: relative difference {float(rel):.1e}')
```

```{.python .input #backprop-checking-the-backward-pass-on-a-minibatch-2}
%%tab jax
jax.config.update('jax_enable_x64', True)  # 64-bit is off by default
n, d, h, q, lambd = 256, 784, 256, 10, 1e-3
f64 = jnp.float64  # 64-bit floating point throughout the check
keys = jax.random.split(d2l.get_key(), 4)
X = jax.random.normal(keys[0], (n, d), f64)
y = jax.random.randint(keys[1], (n,), 0, q)
params = [jax.random.normal(keys[2], (d, h), f64) * 0.01, jnp.zeros(h, f64),
          jax.random.normal(keys[3], (h, q), f64) * 0.01, jnp.zeros(q, f64)]

def objective(params):
    W1, b1, W2, b2 = params
    O = jax.nn.relu(X @ W1 + b1) @ W2 + b2
    return (optax.softmax_cross_entropy_with_integer_labels(O, y).mean()
            + lambd / 2 * ((W1 ** 2).sum() + (W2 ** 2).sum()))

auto = jax.grad(objective)(params)  # automatic differentiation
grads = mlp_backward(X, jax.nn.one_hot(y, q, dtype=f64), *params, lambd)
for name, a, g in zip(['W1', 'b1', 'W2', 'b2'], auto, grads):
    rel = jnp.abs(a - g).max() / jnp.abs(a).max()
    print(f'{name}: relative difference {float(rel):.1e}')
```


每个参数梯度都与自动微分一致，相对误差（relative error）在 $10^{-15}$ 以内，只是双精度机器精度（machine epsilon）$2.2 \times 10^{-16}$ 的几个单位。

## 内存与计算（Memory and Computation）

### 存下的激活值与参数内存（Stored Activations vs. Parameter Memory）

对照 :eqref:`eq_backprop-mlp` 可以看到，要在反向传播中计算 $\partial J / \partial \mathbf{W}^{(2)}$ 与 $\partial J / \partial \mathbf{W}^{(1)}$，前向传播就得留下 $\mathbf{X}$、$\mathbf{H}$（对 ReLU 而言，它同时也编码掩码（mask）$\mathbf{Z} > 0$）以及 $\hat{\mathbf{Y}}$。在我们的 Fashion-MNIST 多层感知机上（$d = 784, h = 256, q = 10$），小批量大小 $n = 256$ 时，这些缓存张量一共是

$$256 \times 784 + 256 \times 256 + 256 \times 10 = 268{,}800\textrm{ floats} \approx 1.1\textrm{ MB},$$

已经超过那 $203{,}530$ 个参数（$\approx 0.8\textrm{ MB}$）。在 $K$ 层网络中，激活值所占的内存随批量（batch）大小 $n$ *和*深度 $K$ *同时*线性增长，而推理可以在算出下一层之后立刻丢掉每一层的激活值。

### 算术代价（Arithmetic Cost）

在前向传播中，每个样本做 $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ 次乘加（multiply-add）。在反向传播中，每一个内部的矩阵乘 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 都会派生出*两个*同样大小的反向矩阵乘（权重用 $\mathbf{H}^{(k-1)\top}\mathbf{G}$，下方激活值用 $\mathbf{G}\mathbf{W}^{(k)\top}$），而第一层只需要 $\mathbf{X}^\top\mathbf{G}_Z$（因为不需要 $\partial J / \partial \mathbf{X}$）。因此对我们这个两层多层感知机，反向传播做 $d h + 2 h q = 205{,}824$ 次乘加，与前向传播大致相同：工作量几乎全在第一层，而它只需要一次反向乘积。在深度网络（deep network）中几乎每一层都是内部层，因此反向传播的代价是前向传播的 $\sim 2\times$，完整的一步训练大约是前向推理的 $3\times$。无论哪一种，全部 $203{,}530$ 个导数只多花一到两次前向传播，而单侧有限差分（finite difference）却要把多出来的一次前向传播花在*单独一个*标量参数上。

## 小结

穿过多层感知机的反向传播，归结为按逆拓扑序应用的三条局部矩阵法则：对矩阵乘积 $\mathbf{A} = \mathbf{X}\mathbf{W}$，有 $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ 与 $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$；对广播的偏置，有按行求和 $\mathbf{G}^\top\mathbf{1}$；对激活，有逐元门控 $\mathbf{G} \odot \phi'(\mathbf{Z})$。一个参数只要同时送入数据损失与权重衰减，就把流入的梯度相加。因为 $\mathbf{X}^\top\mathbf{G}$ 依赖于每一层的前向输入，训练必须在前向扫描（forward sweep）中缓存中间激活值，从而需要随批量大小与深度线性增长的 $O(nKh)$ 内存。作为回报，单次反向扫描（backward sweep）至多花费一次前向传播大约两倍的浮点运算次数（FLOPs），就算出全部参数梯度。

## 练习

1. **一层的雅可比矩阵（Jacobian of a Layer）。** 标量 $J$ 关于
   $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 的梯度，形状与
   $\mathbf{W}^{(2)}$ 相同。矩阵
   $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$
   关于 $\mathbf{W}^{(2)}$ 的导数是一个更大的对象，四个下标的每一种组合都对应一个条目
   $\partial o_{ij} / \partial w_{rt}$。
    1. $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$
       有多少个条目？其中有多少个可以非零？
    1. 计算链式法则
       $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$，
       由此恢复 $\mathbf{H}^\top \partial J / \partial \mathbf{O}$。
    1. 对 :numref:`sec_mlp-implementation` 中的多层感知机，取 $n = 256$ 时，
       $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$
       用 32 位浮点数要占多少内存？解释为什么反向传播从不把它具体构造出来。

1. **更深网络的内存（Memory of a Deeper Network）。** 考虑一个多层感知机，有 $d$ 个输入、$q$ 个输出和 $K$ 层，其中 $K - 1$ 个隐藏层是宽度为 $h$ 的 ReLU 层，在含 $n$ 个样本的小批量上训练。
    1. 利用正文中 $K$ 层的那一步，列出反向传播所读取的值并计数。再数一数参数。
    1. 预测可以在下一层用完某个值之后立刻丢掉它。数一数预测在任一时刻所持有的值的最大个数。
    1. 对 $d = 784$、$h = 256$ 与 $q = 10$，分别就 $K = 2$ 与 $K = 11$，求出存下的值开始多于参数的最小小批量大小。
1. [code] **梯度检验（Gradient Checking）。** 在自动微分之前，手写的反向传播要对照有限差分来检验。
    1. 选取 $\mathbf{W}^{(1)}$ 的一个条目 $w$，把它来自
       `mlp_backward` 的梯度与中心差分（central difference）
       $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ 相比较，其中
       $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$，32 位浮点数做一次，
       64 位浮点数再做一次。在对数坐标轴（logarithmic axis）上画出相对误差对 $\epsilon$ 的关系。
    1. 解释这些曲线的形状。哪一种误差随 $\epsilon$ 减小，哪一种增大，它们在每种精度下在何处达到平衡？
    1. 当某个预激活（pre-activation）落在距离零不超过 $\epsilon$ 的范围内时，即便梯度正确，检验也可能失败。解释原因，以及如何避免。
1. **前向模式（Forward Mode）。** 反向传播在输出处以 $\partial J / \partial J = 1$ 为种子，并反向扫过这张图。前向模式微分则在一个选定的标量参数 $w$ 处以 $\partial w / \partial w = 1$ 为种子并向前扫描：每个节点根据其输入的导数，计算自身的值关于 $w$ 的导数。
    1. 用前向模式重算 :eqref:`eq_backprop-example` 中那个网络的 $\partial L / \partial \mathbf{W}^{(1)}$，
       $\mathbf{W}^{(1)}$ 的每个条目各做一次扫描。
    1. 每种模式需要多少次扫描，才能得到这个网络全部六个权重梯度？哪些乘积是前向模式每次扫描都要重算、而反向模式只算一次的？

    *改编自 Simon Prince，
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/)，
    习题 7.12 与 7.13。*

1. [extended] **自动微分引擎（Autograd Engine）。** ● 构建一个微型自动微分引擎，并用它重算 :eqref:`eq_backprop-example` 中那个网络的梯度。
    1. 写一个标量 `Value` 类。对每个结果，它记录其输入以及产生该结果的运算（也就是计算图），并支持 `+`、`*` 与 `relu`。（*提示：*实现 `__add__` 与 `__mul__`，使每一个都返回一个新的 `Value`，其中保存指向父节点的引用，以及一个把梯度传播一步的小函数。）
    1. 实现 `backward()`：对图做拓扑排序（topological sort），把输出的梯度播种为 $1$，再按逆序访问节点，让每个节点把梯度传给它的父节点。当一个值被使用不止一次时，务必让梯度*累加*（`+=`，而不是 `=`）。
    1. 用你的引擎重算 :numref:`fig_mdl-mlp-backprop-small` 的图，以及手算例子 :eqref:`eq_backprop-example`（把矩阵乘积展开成标量），并把梯度与本节推导的结果相比较。
    1. 考虑这样一条链：标量输入 $x$ 对 $i = 1, 2, 3$ 产生
       $v_i = f_i(x)$，中间值
       $m = v_1 + v_2 + v_3$，对 $j = 1, 2, 3$ 有 $p_j = g_j(m)$，
       损失 $L = p_1 + p_2 + p_3$。记 $\alpha_i = f_i'(x)$ 与
       $\beta_j = g_j'(m)$。把链式法则写成对路径求和，会枚举从 $x$ 到 $L$ 的
       $3 \times 3 = 9$ 条路径，每条贡献乘积
       $\alpha_i \beta_j$。证明你的引擎计算的却是
       $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$，做法是在 $m$ 处把梯度累加一次，并解释为什么这种共享让反向传播在深度网络中仍然负担得起。

    *改编自 Andrej Karpathy，
    [micrograd](https://github.com/karpathy/micrograd)，
    `micrograd/engine.py`。*
   :exlabel:`ex_backprop-autograd-engine`

[讨论](https://d2l.discourse.group/t/102)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.3]{.kicker}

反向传播与多层感知机中的计算图<br>**反向模式有向无环图（directed acyclic graph, DAG） · 局部矩阵法则 · 五行多层感知机反向传播 · 激活内存与浮点运算代价**
:::
:::

::: {.slide title="一次反向传播为何算出全部 203,530 个梯度"}
[打开黑盒]{.kicker}

::: {.cols .vc}
::: {.col}
- **有限差分与反向模式：** 对每个标量权重做 $w \pm \epsilon$ 的扰动，每一步就要 $203{,}530$ 次前向传播；反向模式微分用**至多一次前向传播 $\sim 2\times$ 的浮点运算次数**算出*全部*参数梯度。
- **共享的中间层误差：** 反向传播自上而下把每一层的上游敏感度（upstream sensitivity）$\partial J / \partial \mathbf{Z}^{(k)}$ *算且只算一次*，再用单独一次矩阵乘读出 $\partial J / \partial \mathbf{W}^{(k)}$。
- **训练的内存代价：** 构造 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ 需要把每个隐藏层的前向激活缓存在 $O(nKh)$ 的 GPU 内存中。
:::

::: {.col .fig .big}
@fig:ch04-mlp-backprop-efficiency
:::
:::
:::

::: {.slide title="三节点计算图：前向与反向"}
[计算图 · 标量结构]{.kicker}

为了看到反向模式微分最简的形式，追踪 $e = (a + b)\,c$，取 $a = 2, b = 1, c = -3$：

::: {.cols .vc}
::: {.col}
- **前向传播（从左到右）：** 求值并缓存中间值：$u = a + b = 3$，然后 $e = u\,c = -9$。
- **反向传播（从右到左）：** 以 $\partial e / \partial e = 1$ 为种子，并按逆拓扑序在每个节点上施加一个局部导数：
  - **乘法节点（$e = u\,c$）：** 对调，并按*另一个*已缓存的输入缩放：$\partial e / \partial u = c = -3$，且 $\partial e / \partial c = u = 3$。
  - **加法节点（$u = a + b$）：** 把流入的梯度原样送到两条分支：$\partial e / \partial a = \partial e / \partial b = -3$。
:::

::: {.col .fig}
![](../img/mdl-mlp-backprop-small.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="带正则化的多层感知机的计算图"}
[计算图 · 矩阵有向无环图]{.kicker}

对于小批量 $\mathbf{X} \in \mathbb{R}^{n \times d}$，带 $\ell_2$ 权重衰减 $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ 的单隐藏层多层感知机构成一张有向无环图：

::: {.cols .vc}
::: {.col}
- **前向传播链：** $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$：
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$
- **会分支的参数节点（加阴影）：** 每个权重矩阵 $\mathbf{W}^{(k)}$ 送入*两个*子节点——它所在的仿射层，以及弗罗贝尼乌斯惩罚 $s$。
- **分支处的多元链式法则：** 一个节点只要送入多条下游路径，它的反向梯度就是沿全部出边返回的梯度之**和**（`+=`）。
:::

::: {.col .fig}
![](../img/mdl-mlp-forward-graph.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="局部法则 1：矩阵乘法 A = XW"}
[局部矩阵微积分]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}\frac{\partial J}{\partial \mathbf{W}} &= \mathbf{X}^\top\mathbf{G} \in \mathbb{R}^{d \times h}, \\ \frac{\partial J}{\partial \mathbf{X}} &= \mathbf{G}\mathbf{W}^\top \in \mathbb{R}^{n \times d}\end{aligned}$$

- **坐标展开：** 条目 $w_{rj}$ 影响第 $j$ 列中的每一个样本 $i$（$\sum_i x_{ir} g_{ij}$），而条目 $x_{ir}$ 影响第 $i$ 行中的每一个输出单元 $j$（$\sum_j g_{ij} w_{rj}$）。
- **形状锁定核对：** 把 $(n \times d)$ 与 $(n \times h)$ 乘成 $(d \times h)$，*只有* $\mathbf{X}^\top\mathbf{G}$ 这一条路——因此需要缓存的前向输入 $\mathbf{X}$。
:::

::: {.col .fig}
@fig:ch04-mlp-local-matmul-rule
:::
:::
:::

::: {.slide title="局部法则 2 与 3：广播的偏置与激活"}
[局部矩阵微积分]{.kicker}

::: {.cols .vc}
::: {.col}
$$\begin{aligned}\frac{\partial J}{\partial \mathbf{b}} &= \mathbf{G}^\top\mathbf{1}_n, \\ \frac{\partial J}{\partial \mathbf{Z}} &= \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z})\end{aligned}$$

- **广播的偏置（$\mathbf{Z} = \mathbf{A} + \mathbf{b}$）：** 把 $\mathbf{G}$ 原样复制给 $\mathbf{A}$，并沿批量轴求和（`G.sum(axis=0)`）。
- **逐元激活（$\mathbf{H} = \phi(\mathbf{Z})$）：** 用局部斜率 $\phi'(z_{ij})$ 对上游梯度逐项做门控（阿达马积 $\odot$）。
:::

::: {.col .fig}
@fig:ch04-mlp-local-bias-act-rules
:::
:::
:::

::: {.slide title="多层感知机完整的五行反向传播"}
[把反向扫描装起来]{.kicker}

::: {.cols .vc}
::: {.col}
- **自顶向下的信用分配（credit assignment）：** 在 softmax 的 logit 处播种 $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$，并读出 $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$。
- **隐藏误差的回传：** 把 $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ 投影回隐藏单元（hidden unit），用 $\odot\,\phi'(\mathbf{Z})$ 做门控，并得到 $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$。
:::

::: {.col .fig .big}
@fig:ch04-mlp-five-line-sweep
:::
:::
:::

::: {.slide title="推广到 K 层：反向递推"}
[深度多层感知机的递推]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial J}{\partial \mathbf{Z}^{(k)}} = \Bigl(\frac{\partial J}{\partial \mathbf{Z}^{(k+1)}}\, \mathbf{W}^{(k+1)\top}\Bigr) \odot \phi'\bigl(\mathbf{Z}^{(k)}\bigr)$$

- **两步的层模块：** 每个隐藏层 $k = K - 1, \ldots, 1$ 都把上游误差经 $\mathbf{W}^{(k+1)\top}$ 投影回来，用 $\odot\,\phi'(\mathbf{Z}^{(k)})$ 做门控，并读出 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$。
- **沿深度的乘积链：** 反复乘以 $\mathbf{W}^{(k)\top}$ 与 $\phi'(\mathbf{Z}^{(k)})$，正说明梯度为何会在深度网络中消失或爆炸。
:::

::: {.col .fig}
@fig:ch04-mlp-k-layer-recurrence
:::
:::
:::

::: {.slide title="手算数值例子：前向与反向"}
[手算例子 · 数值]{.kicker}

::: {.cols .vc}
::: {.col}
- **设定（$2 \to 2 \to 1$ 的 ReLU）：** $\mathbf{X} = [1, 2]$，$\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$，$\mathbf{W}^{(2)} = [2, -1]^\top$，$y = 0$，$L = \frac{1}{2}(o - y)^2$。
- **前向：** $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$。
- **反向：** $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$，从而把 $\nabla\mathbf{W}^{(1)}$ 的第 1 列置零。
:::

::: {.col .fig .big}
@fig:ch04-mlp-worked-numbers
:::
:::
:::

::: {.slide title="在反向图中看见死亡 ReLU 门"}
[手算例子 · 图]{.kicker}

在计算图上检视前向的值（黑色）与反向模式的导数（红色），就能从机制上说明**死亡 ReLU 单元**如何让学习停住：

::: {.cols .vc}
::: {.col}
- **被置零的进入列：** 尽管单元 1 的上游敏感度高达 $\partial L / \partial h_1 = -4$，它为负的预激活 $z_1 = -1 < 0$ 仍把 ReLU 的斜率设为 $\phi'(z_1) = 0$。
- **若在整个数据集（dataset）上都不活跃，就会永久停住：** 门控使 $\partial L / \partial z_1 = 0$，于是把 $\partial L / \partial \mathbf{W}^{(1)}$ 的整个第一列（$\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$）置零，因此 $\mathbf{W}^{(1)}$ 的第 1 列永远不会更新。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-backprop-graph.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用代码实现五行反向传播"}
[对照自动微分核验反向传播]{.kicker}

我们把这五个矩阵方程直接写成 `mlp_backward(X, Y, W1, b1, W2, b2, lambd)`：

@-backprop-checking-the-backward-pass-on-a-minibatch-1

::: {.d2l-note}
请注意，对 ReLU 而言，存下 $\mathbf{H}$（或 $\mathbf{Z}$）就足以在 `G_Z = (G_O @ W2.T) * (Z > 0)` 这一行求值二元掩码 `(Z > 0)`。
:::
:::

::: {.slide title="Float64 梯度检验：与自动微分吻合到 10⁻¹⁵"}
[对照自动微分核验反向传播]{.kicker}

在一个随机的 $256 \times 784$ 小批量上，用 64 位浮点数（`float64`，机器精度 $\approx 2.2 \times 10^{-16}$）同时运行 `mlp_backward` 与框架的自动微分（autograd），可以把我们的推导核验到 $10^{-15}$ 以内的相对误差：

@!backprop-checking-the-backward-pass-on-a-minibatch-2
:::

::: {.slide title="为何训练比推理更占内存"}
[系统代价 · 激活内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **推理（内存 $O(nh)$）：** 下一层一算完，就覆写每一层的激活缓冲区。
- **训练（内存 $O(nKh)$）：** 必须缓存 $\mathbf{X}$（$0.80\textrm{ MB}$）、$\mathbf{H}$（$0.26\textrm{ MB}$）与 $\hat{\mathbf{Y}}$（$0.01\textrm{ MB}$），直到反向传播构造出 $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$。
- **随批量放大：** 即便是 $n = 256$ 的单隐藏层多层感知机，缓存的激活值（$1.08\textrm{ MB}$）也已经超过模型参数（$0.81\textrm{ MB}$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-activation-memory
:::
:::
:::

::: {.slide title="算术代价：深度网络中反向为何约为前向的 2 倍"}
[系统代价 · 浮点运算次数]{.kicker}

::: {.cols .vc}
::: {.col}
- **前向传播（每张图像 $203{,}264$ 次乘加）：** 每一层计算一次矩阵乘（$\mathbf{X}\mathbf{W}^{(1)}$ 与 $\mathbf{H}\mathbf{W}^{(2)}$）。
- **反向传播（每张图像 $205{,}824$ 次乘加）：** 每一个内部的前向矩阵乘 $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ 都会派生出**两个**浮点运算次数相同的反向矩阵乘（$\mathbf{H}^{(k-1)\top}\mathbf{G}$ 与 $\mathbf{G}\mathbf{W}^{(k)\top}$）。
- **$3\times$ 经验法则：** 在我们这个两层多层感知机中，反向 ≈ 前向（第一层省去了 $\partial J/\partial \mathbf{X}$）；在深层堆叠里几乎每一层都是内部层，因此反向的浮点运算次数 ≈ $2\times$ 前向，完整一步训练的浮点运算次数 ≈ $3\times$ 推理。
:::

::: {.col .fig .big}
@fig:ch04-mlp-flop-ratio
:::
:::
:::

::: {.slide title="反向模式、前向模式与有限差分"}
[系统代价 · 算法比较]{.kicker}

对标量损失 $J: \mathbb{R}^P \to \mathbb{R}$（$P = 203{,}530$），深度学习（deep learning）为什么依靠反向模式的反向传播，而不是前向模式微分或数值有限差分？

| 微分方法 | 一次扫描算出什么 | 得到 $\nabla J \in \mathbb{R}^P$ 所需的扫描次数 | 激活内存 | 每步总浮点运算次数（$P = 203{,}530$） |
|:--|:--|--:|:--|--:|
| **有限差分** $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$ | $1$ 个标量方向导数（directional derivative） | $P$（中心差分则为 $2P$） | $O(nh)$（无缓存） | $\sim 203{,}530 \times$ 前向（$\sim 4 \times 10^{10}$） |
| **前向模式**（播种 $\dot{w}_i = 1$） | 一个权重的切向量（tangent）$\partial (\cdot) / \partial w_i$ | $P$ 次前向扫描 | $O(nh)$（无缓存） | $\sim 203{,}530 \times$ 前向 |
| **反向模式（反向传播）**（播种 $\bar{J} = 1$） | **全部**权重的伴随量（adjoint）$\partial J / \partial (\cdot)$ | **$1$ 次反向扫描** | **缓存的 $O(nKh)$** | **$\sim 3 \times$ 前向（$\sim 6 \times 10^5$）** |

::: {.d2l-note}
反向模式对输入很多（$P \gg 1$）的标量输出只需 $O(1)$ 次扫描，而前向模式要到输出多于输入（$q \gg P$）时才更合适。
:::
:::

::: {.slide title="概念检查：形状、内存规模与雅可比矩阵"}
[检查]{.kicker}

检验你对反向传播机制和系统规模的掌握：

1. **外积（outer product）之和：** 在批量大小 $n = 256$ 的 Fashion-MNIST 多层感知机中，$\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ 的形状是 $(784, 256) \times (256, 256) = (784, 256)$。写成对样本 $i = 1, \ldots, 256$ 求和时，每个样本贡献的是什么秩 1（rank-1）矩阵？
2. **10 层的激活内存：** 若把多层感知机加深到 $10$ 个宽度为 $256$ 的隐藏层（$n = 256$），训练每个小批量必须缓存多少兆字节的 `float32` 激活值？与参数内存相比又如何？
3. **为什么不构造完整的雅可比矩阵？** 若把形状为 $(n, q, h, q) = (256, 10, 256, 10)$ 的完整四维张量 $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ 显式物化出来，要占多少 `float32` 内存？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **外积之和：** $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$，其中 $\mathbf{x}_i \in \mathbb{R}^{784}$ 是样本 $i$ 的输入，$\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ 是它的预激活梯度。
2. **深度 10 处的内存：** $\mathbf{X}$（$200{,}704$）+ $10 \times \mathbf{H}^{(k)}$（$10 \times 65{,}536$）+ $\hat{\mathbf{Y}}$（$2{,}560$）$= 858{,}624$ 个浮点数 $\approx 3.43\textrm{ MB}$（超过 $795{,}658$ 个参数 $\approx 3.18\textrm{ MB}$）。
3. **完整雅可比矩阵的膨胀：** 仅仅这一层小小的输出就要 $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$。向量–雅可比积把 $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ 直接收缩成 $256 \times 10$（$10\textrm{ KB}$）。
:::
:::

::: {.slide title="小结：多层感知机中的反向传播"}
[要点]{.kicker}

| 前向运算 | 缓存的张量 | 参数的反向梯度 | 输入的反向梯度 | 浮点运算 / 内存规模 |
|:--|:--|:--|:--|:--|
| **线性 $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$、$\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | 反向乘加 $2 \times n d h$ 次 |
| **广播偏置 $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | 无 | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$（按行求和） | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | $O(nh)$ 次求和；无额外缓存 |
| **激活 $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$（ReLU 也可以用 $\mathbf{H}$） | 无 | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | $O(nh)$ 次逐元运算；若 $\phi' = 0$ 则死亡 |
| **权重衰减 $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | 把 $+\lambda\mathbf{W}$ 加到 $\frac{\partial J}{\partial \mathbf{W}}$ 上 | — | 有向无环图中的分支把流入梯度相加 |
| **完整的 $K$ 层多层感知机扫描** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | 一次反向传播中的全部 $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ | 传播 $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ | 约 $\sim 2\times$ 的前向浮点运算次数；内存 $O(nKh)$ |
:::
