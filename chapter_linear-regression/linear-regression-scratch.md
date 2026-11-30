```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 从零开始实现线性回归（Linear Regression Implementation from Scratch）
:label:`sec_linear_scratch`

既然我们已经有了线性回归的理论（:numref:`sec_linear_regression`），以及一个真实参数（ground-truth parameter）已知的合成数据集（synthetic dataset）（:numref:`sec_synthetic-regression-data`），就可以把这两者都写成代码。本节从零开始搭建训练（training）流水线的每一个组件——参数初始化（initialization）、线性前向传播（forward pass）、平方损失（squared loss）、自动微分（automatic differentiation）、小批量（minibatch）迭代器（iterator），以及随机梯度下降（stochastic gradient descent, SGD）的更新循环——只依靠基本的张量（tensor）运算和自动微分。亲手写下每一步，是为了剥掉隐藏起来的机制，从而看清梯度（gradient）如何流动，以及学习率（learning rate）这类超参数（hyperparameter）如何塑造收敛（convergence）。一旦每个环节都清楚了，:numref:`sec_oo-design` 就把这些组件组织成可复用的类（`Module`、`DataModule` 与 `Trainer`），而 :numref:`sec_linear_concise` 则用框架（framework）的层（layer）、内置的损失函数（loss function）和优化器（optimizer），以寥寥几行重新表达同一个模型（model）。

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=2}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=3}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=4}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #linear-regression-scratch-linear-regression-implementation-from-scratch  n=5}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 模型、损失与梯度（Model, Loss, and Gradient）

我们先生成 $2{,}000$ 个合成样例（example），$1{,}000$ 个用于训练，$1{,}000$ 个用于验证（validation），真实参数为 $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$，噪声（noise）为 $\sigma = 0.01$：

```{.python .input #linear-regression-scratch-model-loss-and-gradient}
%%tab pytorch, tensorflow, mxnet
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = d2l.synthetic_data(w_star, b_star, noise, 2000)
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

```{.python .input #linear-regression-scratch-model-loss-and-gradient}
%%tab jax
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = d2l.synthetic_data(w_star, b_star, noise, 2000, d2l.get_key())
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

### 参数（The Parameters）

我们的模型有一个权重（weight）向量（vector）$\mathbf{w} \in \mathbb{R}^2$，以及一个标量（scalar）偏置（bias）$b \in \mathbb{R}$。权重用来自 $\mathcal{N}(0, 0.01^2)$ 的很小的随机数初始化，偏置则设为 $0$（对线性回归而言，从全零出发同样可行——见练习 :exref:`ex_linear-regression-scratch-initialization`——不过一旦在 :numref:`chap_perceptrons` 中堆叠隐藏层（hidden layer），用随机权重打破对称性（symmetry）就变得必不可少）。

:begin_tab:`pytorch`
我们把两个张量都设为 `requires_grad=True`，这样 PyTorch 的自动微分（autograd）引擎就会记录每一次涉及它们的运算。
:end_tab:

:begin_tab:`mxnet`
我们对两个参数都调用 `attach_grad()`，以便分配梯度缓冲区（gradient buffer），并让 MXNet 在 `autograd.record()` 内部追踪运算。
:end_tab:

:begin_tab:`tensorflow`
我们把两个张量都包进 `tf.Variable`，TensorFlow 的 `GradientTape` 会自动监视它们。
:end_tab:

:begin_tab:`jax`
JAX 的数组（array）是不可变的值；`jax.grad` 直接对纯函数（pure function）关于其自变量求导，而不去改动数组上的标记。
:end_tab:

```{.python .input #linear-regression-scratch-the-parameters}
%%tab pytorch
def init_params(sigma=0.01):
    w = torch.normal(0, sigma, (2, 1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    return w, b
```

```{.python .input #linear-regression-scratch-the-parameters}
%%tab mxnet
def init_params(sigma=0.01):
    w, b = mnp.random.normal(0, sigma, (2, 1)), mnp.zeros(1)
    w.attach_grad()
    b.attach_grad()
    return w, b
```

```{.python .input #linear-regression-scratch-the-parameters}
%%tab tensorflow
def init_params(sigma=0.01):
    w = tf.Variable(tf.random.normal((2, 1), stddev=sigma))
    b = tf.Variable(tf.zeros(1))
    return w, b
```

```{.python .input #linear-regression-scratch-the-parameters}
%%tab jax
def init_params(sigma=0.01):
    return jax.random.normal(d2l.get_key(), (2, 1)) * sigma, jnp.zeros(1)
```

### 前向传播（The Forward Pass）

给定小批量的设计矩阵（design matrix）$\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$、参数 $\mathbf{w} \in \mathbb{R}^{d \times 1}$ 和标量偏置 $b$，线性预测（prediction）$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ 就是一次矩阵（matrix）–向量积，再加上一次广播（broadcast）的加法：

```{.python .input #linear-regression-scratch-the-forward-pass}
def linreg(X, w, b):
    """The linear regression model."""
    return d2l.matmul(X, w) + b
```

### 损失（The Loss）

接下来我们实现均方误差（mean squared error）$L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$。我们把 `y` 重塑（reshape）成列向量 `(-1, 1)`，以便与 `y_hat` 的形状（shape）一致：如果一个张量的形状是 `(n, 1)`，另一个是 `(n,)`，两者相减就会静默地广播成一个 `(n, n)` 矩阵，里面是全部成对的差值。这个错误之所以棘手，是因为训练并不会失败。全部 $n^2$ 个平方差的平均，在每一个预测都等于标签（label）的平均值时达到最小，于是随机梯度下降把 $\mathbf{w}$ 推向 $\mathbf{0}$、把 $b$ 推向 $\bar{y}$，损失则平滑地降到标签方差（variance）的一半；对我们这份数据，那就是 $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$。因此，一条正在下降的损失曲线，并不是代码正确的有力证据。本节后面会把损失与它应当达到的值相对照，并把参数与真实值相对照。

```{.python .input #linear-regression-scratch-the-loss}
def squared_loss(y_hat, y):
    """Half the squared error, averaged over the minibatch."""
    return d2l.reduce_mean((y_hat - d2l.reshape(y, (-1, 1))) ** 2 / 2)
```

### 梯度（The Gradient）

在让自动微分接手之前，我们先在一个含 32 个样例的小批量上核对：自动微分给出的梯度，与 :numref:`subsec_linear-regression-minibatch-sgd` 里手推的公式相同：

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{|\mathcal{B}|} \mathbf{X}^\top (\hat{\mathbf{y}} - \mathbf{y}), \qquad \frac{\partial L}{\partial b} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)}).$$
:eqlabel:`eq_linreg_grad_by_hand`

我们切出前 32 个训练样例 `(Xb, yb)`，并把解析梯度（analytical gradient）与自动微分加以比较：

```{.python .input #linear-regression-scratch-the-gradient-1}
Xb, yb = X_train[:32], y_train[:32]
w, b = init_params()
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab pytorch
squared_loss(linreg(Xb, w, b), yb).backward()
with torch.no_grad():
    r = linreg(Xb, w, b) - yb                # One error per example
    by_hand = torch.cat([Xb.T @ r, r.sum(0, keepdim=True)]) / len(yb)
    by_autograd = torch.cat([w.grad, b.grad[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab mxnet
with autograd.record():
    loss = squared_loss(linreg(Xb, w, b), yb)
loss.backward()
r = linreg(Xb, w, b) - yb                    # One error per example
by_hand = mnp.concatenate([Xb.T @ r, r.sum(0, keepdims=True)]) / len(yb)
by_autograd = mnp.concatenate([w.grad, b.grad[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab tensorflow
with tf.GradientTape() as tape:
    loss = squared_loss(linreg(Xb, w, b), yb)
grad_w, grad_b = tape.gradient(loss, [w, b])
r = linreg(Xb, w, b) - yb                    # One error per example
by_hand = tf.concat([tf.transpose(Xb) @ r,
                     tf.reduce_sum(r, 0, keepdims=True)], 0) / len(yb)
by_autograd = tf.concat([grad_w, grad_b[None]], 0)
difference = tf.reduce_max(abs(by_hand - by_autograd))
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(difference):.1g}')
```

```{.python .input #linear-regression-scratch-the-gradient-2}
%%tab jax
loss_wb = lambda w, b: squared_loss(linreg(Xb, w, b), yb)
grad_w, grad_b = jax.grad(loss_wb, argnums=(0, 1))(w, b)
r = linreg(Xb, w, b) - yb                    # One error per example
by_hand = jnp.concatenate([Xb.T @ r, r.sum(0, keepdims=True)]) / len(yb)
by_autograd = jnp.concatenate([grad_w, grad_b[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

逐元素的最大偏差为零（或至多 $\sim 10^{-7}$，即 `float32` 的舍入精度），这证实自动微分算出的正是我们所期望的小批量梯度。此后，我们让框架自动对前向传播和损失求导。

## 从零开始训练（Training from Scratch）

### 更新（The Update）

每一步，我们都沿梯度的反方向更新参数，$(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$，并留心不要把参数更新本身记录进计算图（computational graph）。

### 小批量（Minibatches）

为了用大小为 $|\mathcal{B}|$ 的随机小批量扫过数据集，生成器（generator）`minibatches` 在每一轮（epoch）开始时，对下标 $0, \ldots, n - 1$ 抽取一个新的随机排列（permutation），并依次产出长度为 `batch_size` 的切片（练习 :exref:`ex_linear-regression-scratch-why-reshuffle`）：

```{.python .input #linear-regression-scratch-minibatches-1}
%%tab pytorch, mxnet, jax
def minibatches(X, y, batch_size):
    """Minibatches of (X, y), in a new random order on every call."""
    indices = np.random.permutation(len(X))
    for i in range(0, len(indices), batch_size):
        batch = indices[i : i + batch_size]
        yield X[batch], y[batch]
```

```{.python .input #linear-regression-scratch-minibatches-1}
%%tab tensorflow
def minibatches(X, y, batch_size):
    """Minibatches of (X, y), in a new random order on every call."""
    indices = np.random.permutation(len(X))
    for i in range(0, len(indices), batch_size):
        batch = indices[i : i + batch_size]
        yield tf.gather(X, batch), tf.gather(y, batch)
```

有 $1{,}000$ 个训练样例且 `batch_size=32` 时，一轮产出 $\lceil 1000 / 32 \rceil = 32$ 个小批量：$31$ 个各含 $32$ 个样例的完整批量（batch），再加上一个含 $8$ 个样例的剩余批量。我们来看生成器上的一次遍历，并看看如果不小心对*同一个*生成器再做一次迭代（iteration），会发生什么。

```{.python .input #synthetic-regression-data-reading-the-data-in-minibatches-1}
loader = minibatches(X_train, y_train, 32)
sizes = [len(y) for X, y in loader]
print(f'{len(sizes)} minibatches, the last of size {sizes[-1]}')
print(f'second pass: {len([y for X, y in loader])} minibatches')
```

每一对产出的 `(Xb, yb)` 形状分别为 `(32, 2)` 和 `(32, 1)`。第一次遍历（一*轮*）如预期产出全部 $32$ 个小批量，第二次遍历则产出零个。Python 生成器只能使用一次，一旦消费完就静默地耗尽，因此训练循环在每一轮开始时都会重新调用 `minibatches(...)`。

### 训练循环（The Training Loop）

现在我们把完整的训练循环组装进 `train(lr, num_epochs, batch_size)`。每一轮里，我们遍历 `minibatches(X, y, batch_size)`，计算小批量损失，就 `w` 和 `b` 对它求导，并执行随机梯度下降的一步：

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab pytorch
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            loss = squared_loss(linreg(Xb, w, b), yb)  # forward pass, loss
            loss.backward()                            # backward pass
            with torch.no_grad():                      # not recorded:
                for param in (w, b):
                    param -= lr * param.grad           # update
                    param.grad.zero_()                 # clear
        with torch.no_grad():
            val_losses.append(squared_loss(linreg(X_val, w, b), y_val).item())
    return w, b, val_losses
```

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab mxnet
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            with autograd.record():                    # forward pass, loss
                loss = squared_loss(linreg(Xb, w, b), yb)
            loss.backward()                            # backward pass
            for param in (w, b):
                param -= lr * param.grad               # update
        val_losses.append(float(squared_loss(linreg(X_val, w, b), y_val)))
    return w, b, val_losses
```

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab tensorflow
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            with tf.GradientTape() as tape:            # forward pass, loss
                loss = squared_loss(linreg(Xb, w, b), yb)
            grads = tape.gradient(loss, [w, b])        # backward pass
            for param, grad in zip((w, b), grads):
                param.assign_sub(lr * grad)            # update
        val_losses.append(float(squared_loss(linreg(X_val, w, b), y_val)))
    return w, b, val_losses
```

```{.python .input #linear-regression-scratch-the-training-loop}
%%tab jax
@jax.jit
def sgd_step(w, b, X, y, lr):
    loss_wb = lambda w, b: squared_loss(linreg(X, w, b), y)  # forward, loss
    grad_w, grad_b = jax.grad(loss_wb, argnums=(0, 1))(w, b)  # backward
    return w - lr * grad_w, b - lr * grad_b                   # update

def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            w, b = sgd_step(w, b, Xb, yb, lr)
        val_losses.append(float(squared_loss(linreg(X_val, w, b), y_val)))
    return w, b, val_losses
```

:begin_tab:`pytorch`
循环最后会清掉每一个梯度，因为 PyTorch 是把新梯度加进已经存着的梯度，而不是替换它（:numref:`sec_autograd`）。
:end_tab:

请注意，核心的训练循环只有十几行代码，而同样这四步（前向传播 $\rightarrow$ 损失 $\rightarrow$ 反向传播（backward pass） $\rightarrow$ 参数更新，画在 :numref:`fig_linreg_sgd_cycle` 里）训练了本书其余部分的每一个深度网络（deep network）。

![小批量随机梯度下降的一步。前向传播计算一个小批量上的预测，损失把这些预测收成一个数，反向传播就这个数对参数求导，更新则让参数逆着梯度移动。这个循环接着对下一个小批量重复。](../img/mdl-linreg-sgd-cycle.svg)
:label:`fig_linreg_sgd_cycle`

## 检验实现（Checking the Implementation）

### 期望损失（The Expected Loss）

训练成功时，损失应当小到什么程度？即便在真实参数 $(\mathbf{w}^*, b^*)$ 处，残差（residual）也等于高斯噪声（Gaussian noise）$\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$，因此期望（expectation）损失就是*不可约噪声底（noise floor）*：

$$\mathbb{E}\left[L(\mathbf{w}^*, b^*)\right] = \frac{1}{2}\,\mathbb{E}\left[\epsilon^2\right] = \frac{1}{2}\sigma^2 = \frac{1}{2}(0.01)^2 = 0.00005.$$

初始化时（$\mathbf{w} \approx \mathbf{0}$，$b = 0$）则不然：残差是 $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$，其均值（mean）为 $-b^* = -4.2$，方差为 $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$。因此期望的初始损失为

$$\mathbb{E}\left[L(\mathbf{0}, 0)\right] = \frac{1}{2}\left((b^*)^2 + \|\mathbf{w}^*\|_2^2 + \sigma^2\right) = \frac{1}{2}(17.64 + 15.5601) \approx 16.6.$$

因此在整个训练过程中，我们预期损失会骤降五个数量级，从大约 $16.6$ 降到噪声底 $0.00005$。

同一计算还预言损失应当下降得有*多快*。在任意参数处，残差为 $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$。因为两个特征（feature）是相互独立（independent）的标准正态（standard normal）变量，而且噪声与二者都独立，每一个交叉项（cross term）的期望都是零，于是

$$\mathbb{E}\left[L(\mathbf{w}, b)\right] = \tfrac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \tfrac{1}{2}(b - b^*)^2 + \tfrac{1}{2}\sigma^2.$$
:eqlabel:`eq_linreg-scratch-expected-loss`

这个期望损失关于 $(\mathbf{w}, b)$ 的梯度就是*参数误差（parameter error）* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$，因此大小为 $\eta$ 的梯度步会把参数误差乘以 $1 - \eta$，并把高出噪声底的*超额损失（excess loss）*乘以 $(1 - \eta)^2$。小批量梯度只在平均意义上与期望梯度一致，所以这里给出的是一条近似轨迹（trajectory），而不是一个精确的恒等式（identity）。取 $\eta = 0.03$ 时，一轮中的 $32$ 次小批量更新应当把超额损失缩小到大约原来的 $1/7$，也就是 $1 / (1 - 0.03)^{64} \approx 7$。

### 训练运行（The Training Run）

我们以学习率 $\eta = 0.03$、小批量大小 $|\mathcal{B}| = 32$ 把 `train` 运行 10 轮，并在每一轮之后把验证损失画在对数刻度上：

```{.python .input #linear-regression-scratch-training-3  n=20}
w, b, val_losses = train(lr=0.03)
d2l.plot(list(range(1, 11)), val_losses, xlabel='epoch',
         ylabel='validation loss', yscale='log')
```

果然，验证损失沿着一条直线骤降，大约每一轮下降 $7\times$，并在第 7 轮或第 8 轮附近、于预言的噪声底 $5 \times 10^{-5}$ 处变平。下面就把前七轮测得的超额损失与我们的闭式（closed form）预言逐轮比较。

```{.python .input #linear-regression-scratch-the-training-run-1}
floor = noise ** 2 / 2                              # sigma^2 / 2
excess = (float(d2l.reduce_sum(w_star ** 2)) + b_star ** 2) / 2  # 16.6
for epoch, loss in enumerate(val_losses[:7], start=1):
    excess *= (1 - 0.03) ** (2 * 32)                # 32 steps per epoch
    print(f'epoch {epoch}: measured {loss - floor:.1e}, '
          f'predicted {excess:.1e}')
```

测得的超额损失与预言的超额损失在最初几轮贴得很紧，然后逐渐分开，到第 7 轮最多相差一个不大的 3 到 4 倍。为什么会有这点偏离？我们的理想化预言假定样本协方差矩阵（sample covariance matrix）$\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$（见练习 :exref:`ex_linear-regression-scratch-stability`）恰好等于单位矩阵（identity matrix）。在 $1{,}000$ 个样例的有限样本（sample）上，它的特征值（eigenvalue）大约落在 $1$ 的 $10\%$ 以内，而这些小偏差会在若干轮里复合起来，于是实际运行会略微领先或落后于理想化的预言。衰减率（decay rate）和噪声底都与理论相符。

### 恢复出的参数（Recovered Parameters）

因为我们的数据集是合成的，还可以把学到的 $(\mathbf{w}, b)$ 直接与真实的 $\mathbf{w}^* = (2, -3.4)^\top$ 和 $b^* = 4.2$ 比较：

```{.python .input #linear-regression-scratch-training-4  n=21}
w_error = d2l.numpy(d2l.reshape(w, w_star.shape) - w_star)
b_error = d2l.numpy(b - b_star)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

权重和偏置都被恢复到千分之一以内，与我们在 :numref:`sec_synthetic-regression-data` 中用最小二乘（least squares）求解器得到的统计（statistical）估计底 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 相符。

### 学习率（The Learning Rate）

如果学习率选得很差，会发生什么？我们用完全相同的 10 轮循环，跑四个跨越三个数量级的学习率 $\eta \in \{0.003, 0.03, 0.3, 3\}$，并打印每一次运行的最终验证损失（练习 :exref:`ex_linear-regression-scratch-stability`）：

```{.python .input #linear-regression-scratch-the-learning-rate}
for lr in [0.003, 0.03, 0.3, 3]:
    val_loss = train(lr)[2][-1]
    print(f'lr = {lr:<6} validation loss: {val_loss:.1e}')
```

结果处处与我们的理论相符。$\eta = 0.003$ 时，误差每一步只乘以 $0.997$，十轮之后损失仍在 $2$ 到 $3$ 左右（几乎就是 $16.6 \times 0.997^{640} \approx 2.4$）。$\eta = 0.3$ 时，模型在第一轮之内就直降到噪声底。$\eta = 3$ 时，每一次更新都让误差大约翻倍并且符号交替，很快就溢出成 `nan`。要记住，等于 $2$ 的这个稳定上限是我们这种*数据缩放（data scaling）*的性质，并不是随机梯度下降的普适常数：它之所以出现，是因为我们的特征具有单位方差。把一个特征缩放 $s > 1$ 倍，会把损失沿该权重的曲率（curvature）增大为 $s^2$ 倍，并把最大的稳定学习率缩小到大约 $2 / s^2$。这正是训练之前要把输入特征标准化（standardize）的一个主要实际原因（:numref:`sec_pandas`）。

接下来，:numref:`sec_oo-design` 把我们刚刚搭好的训练机制封装成可复用的面向对象（object-oriented）类（`Module`、`DataModule` 与 `Trainer`），而 :numref:`sec_linear_concise` 展示如何用现成的框架组件，换掉我们手写的张量、损失和更新器（updater）。

## 小结

一条完整的训练循环只需要四个基本原语（primitive）：带参数的前向传播 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$、标量损失 $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$、反向模式（reverse mode）的自动微分，以及在梯度记录之外运行的小批量随机梯度下降更新。仅仅一条下降的损失曲线并不能证明代码没有错误（形状上的静默错配仍然可以把损失降向标签方差的一半），因此我们在合成数据上定量检验这一实现：验证损失按预言的速率以每轮 $(1 - \eta)^{64}$ 指数（exponential）衰减，直到噪声底 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$，而且学到的参数在 $O(\sigma/\sqrt{n})$ 以内与 $(\mathbf{w}^*, b^*)$ 相符。换用不同的学习率时，过小的步长（step size）爬行缓慢，适中的步长很快到达噪声底，而超过 $2/\mu_{\max}$ 的步长会冲出二次碗（quadratic bowl）并发散（diverge）。

## 练习

1. [code] **极端情形下的初始化。** `init_params` 抽取权重所用的标准差（standard deviation）为 `sigma=0.01`。请预测：当权重被初始化为恰好为零时，以及当 `sigma=1000` 时，训练能否到达噪声底。用 :eqref:`eq_linreg-scratch-expected-loss` 估计第二种情形在学习率 0.03 下还要多出多少轮，然后检验你的估计。
   :exlabel:`ex_linear-regression-scratch-initialization`

:begin_tab:`pytorch`
2. [code] **二阶导数（second derivative）。** 手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 黑塞矩阵（Hessian），并说明它依赖于哪些量。然后用自动微分，经由 `torch.func.hessian`（:numref:`sec_autograd`），对合成数据的一个固定小批量计算它，一次在初始化时，一次在训练之后。把两个结果与你的公式比较，并与 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

:begin_tab:`jax`
2. [code] **二阶导数。** 手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 黑塞矩阵，并说明它依赖于哪些量。然后用自动微分，经由 `jax.hessian`（或 `jax.jacrev(jax.grad(...))`，:numref:`sec_autograd`），对合成数据的一个固定小批量计算它，一次在初始化时，一次在训练之后。把两个结果与你的公式比较，并与 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

:begin_tab:`tensorflow`
2. [code] **二阶导数。** 手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 黑塞矩阵，并说明它依赖于哪些量。然后用自动微分来计算它：在外层的 `tf.GradientTape` 内记录梯度并调用 `jacobian`（:numref:`sec_autograd`），对合成数据的一个固定小批量各算一次，一次在初始化时，一次在训练之后。把两个结果与你的公式比较，并与 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

:begin_tab:`mxnet`
2. [code] **二阶导数。** 手算小批量损失关于 $\boldsymbol{\theta} = (\mathbf{w}, b)$ 的 $3 \times 3$ 黑塞矩阵，并说明它依赖于哪些量。因为 MXNet 的 `autograd` 支持一阶反向模式微分（:numref:`sec_autograd`），请对合成数据的一个固定小批量，用自动微分梯度的中心差分（central difference）$(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$ 组装黑塞矩阵的三列，一次在初始化时，一次在训练之后。把两个结果与你的公式比较，并与 :eqref:`eq_linreg-scratch-expected-loss` 的曲率比较。
:end_tab:

1. [code] **稳定性与小批量大小。** ● 期望损失预言，沿其梯度迈出的步在 $\eta > 2$ 时发散。令 $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ 为在末尾添上一个 $1$、用来对应偏置的输入。
    1. 对全批量梯度下降（gradient descent），证明每一步都把参数与最小二乘解之差乘以矩阵 $\mathbf{I} - \eta \mathbf{H}$，其中 $\mathbf{H}$ 是 $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ 在训练集（training set）上的平均。计算 $\mathbf{H}$ 的特征值，并预言最大的稳定学习率。
    1. 分别用 1,000、32 和 1 个样例的小批量训练，并让每次运行的更新次数相同，例如 320 次。对每一种小批量大小，在你自选的网格（grid）上，找出最终训练损失低于 $10^{-3}$ 的最大学习率。
    1. 证明：在单个样例上走一步，会把参数误差沿 $\tilde{\mathbf{x}}$ 的分量乘以 $1 - \eta \|\tilde{\mathbf{x}}\|^2$，并用 $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ 解释你对单个样例的小批量所找到的限度。
   :exlabel:`ex_linear-regression-scratch-stability`

1. **为何重新打乱。** `minibatches` 在每一轮都抽取一个新的随机顺序。请解释这保留了小批量梯度的哪一种性质。然后为训练集构造一种固定的顺序，例如按标签排序；在这种顺序下，不做重新打乱（reshuffle）的小批量随机梯度下降表现不同。请描述 $(\mathbf{w}, b)$ 在一轮之内以及跨过各轮时的轨迹。
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

1. [code] **稳健损失。** ● 把 `squared_loss` 换成平均绝对误差（mean absolute error）`d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`。
    1. 在合成数据上训练，并把恢复出的参数和损失曲线与平方损失的结果相比较。
    1. 把一个训练标签设为 $y^{(5)} = 10{,}000$，即 :numref:`subsec_linear-regression-loss-function` 中所用的污染（corruption），并用两种损失分别训练。每一次小批量更新之后都记录 $b$，把两次运行的 $b$ 对迭代次数作图，并解释平方损失曲线的形态，包括是什么决定了它的最终值。
    1. 在被污染的数据上，把损失换成 Huber 损失（Huber loss）的小批量平均

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        它的二次部分与本节的平方损失相符。对 $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$ 训练，并在对数坐标轴上画出学到的偏置与生成偏置 $b^* = 4.2$ 的距离 $|\hat{b} - b^*|$ 对 $\delta$ 的图。从 $l_\delta$ 关于 $y'$ 的导数解释这条曲线的形状，并把结果与 :numref:`fig_linreg-loss-menu` 的惩罚曲线联系起来。
   :exlabel:`ex_linear-regression-scratch-robust-losses`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/42)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/43)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/201)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17976)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.3]{.kicker}

从零开始实现线性回归<br>
**张量参数 · 广播防护 · 自动微分核对 · 小批量随机梯度下降循环 · 收敛底**
:::
:::

::: {.slide title="下降的损失曲线为何永远证明不了正确性"}
[系统调试中的隐患]{.kicker}

::: {.cols .vc}
::: {.col}
- **静默的广播错误：**从形状为 `(32, 1)` 的 `y_hat` 中减去形状为 `(32,)` 的一维标签张量 `y`，会广播成一个 `(32, 32)` 矩阵，其中是全部 $1{,}024$ 个成对差值。
- **有欺骗性的损失曲线：**最小化这个 $32 \times 32$ 的平均值会把预测拉向 $\bar{y}$，于是损失平滑下降，同时 $\mathbf{w} \to \mathbf{0}$，而不是 $\mathbf{w}^* = (2, -3.4)^\top$。
- **双重核对：**始终同时检查验证损失的噪声底（$\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$）和参数的恢复（$\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$）。
:::

::: {.col .fig .big}
@fig:ch02-lr-broadcast-trap
:::
:::
:::

::: {.slide title="带梯度追踪地初始化参数"}
[从零开始的搭建]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-parameters

- **梯度追踪（gradient tracking）：**参数在创建时就使框架能够就它们对损失求导。
:::

::: {.col .fig}
@fig:ch02-lr-param-init
:::
:::
:::

::: {.slide title="前向传播与平方损失中的防御性重塑"}
[模型与损失的基本构件]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-forward-pass

@linear-regression-scratch-the-loss

- **防御性的形状对齐：**`squared_loss` 在相减之前调用 `d2l.reshape(y, (-1, 1))`，从而保证残差是逐元素的 `(32, 1)` 向量。
:::

::: {.col .fig}
@fig:ch02-lr-defensive-reshape
:::
:::
:::

::: {.slide title="用解析梯度核对自动微分"}
[梯度核对]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-gradient-2

- **精确吻合：**把反向模式的自动微分与 $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$ 以及 $\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ 对照，确认二者一致到 `float32` 的机器精度（machine epsilon）（$\sim 10^{-7}$）。
:::

::: {.col .fig}
@fig:ch02-lr-grad-verify
:::
:::
:::

::: {.slide title="为何每一轮重新打乱对随机梯度下降必不可少"}
[随机抽样的不变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏性（unbiasedness）要求随机抽样：**均匀抽到的小批量满足 $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$，批量均值 $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$ 让 $b$ 稳步上升，趋向 $b^* = 4.2$。
- **排序数据的病态：**如果样例按标签排序，第 1 个批量装着 32 个最负的标签（$\bar{y}_{\mathcal{B}} \approx -4.6$），会把 $b$ 向下推、*远离* $4.2$，并让参数每一轮都剧烈地循环。
:::

::: {.col .fig .big}
@fig:ch02-lr-reshuffle-bias
:::
:::
:::

::: {.slide title="小批量生成器与一次遍历后的耗尽"}
[数据迭代的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-minibatches-1

@synthetic-regression-data-reading-the-data-in-minibatches-1

- **一次性生成器的耗尽：**Python 生成器对象在一次遍历之后就用尽，第二次 `for` 循环产出 $0$ 个批量；要在每一轮内部重新调用 `minibatches(...)`。
:::

::: {.col .fig}
@fig:ch02-lr-gen-exhaustion
:::
:::
:::

::: {.slide title="四步更新与十几行的训练循环"}
[完整的从零开始循环]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-training-loop

- **自动微分防护：**参数更新在梯度记录之外运行，而且每一步只用当前小批量的梯度。
:::

::: {.col .fig}
@fig:ch02-lr-four-step-loop
:::
:::
:::

::: {.slide title="在运行代码之前预言收敛速率"}
[损失曲线的定量理论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[L(\mathbf{w}, b)\bigr] = \frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}(b - b^*)^2 + \frac{1}{2}\sigma^2$$

- **初始超额损失：**从 $(\mathbf{0}, 0)$ 附近出发，初始损失是 $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$，比噪声底 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ 高出 $5$ 个数量级以上。
- **每轮收缩（$\eta = 0.03$ 时 $32$ 步）：**每一步把参数误差乘以 $(1 - \eta) = 0.97$，把超额损失乘以 $0.97^2$，因此一轮把超额损失缩到 $0.97^{64} \approx 1/7$（**每轮 $7\times$**）。
:::

::: {.col .fig}
@fig:ch02-lr-contraction-rate
:::
:::
:::

::: {.slide title="训练运行：指数衰减到噪声底"}
[经验核对]{.kicker}

以 `train(lr=0.03)` 运行 10 轮，既确认了每轮 $7\times$ 的指数斜率，也确认了停在理论噪声底上的平台：

::: {.cols .vc}
::: {.col}
@!linear-regression-scratch-the-training-run-1
:::

::: {.col .fig}
@!linear-regression-scratch-training-3
:::
:::

::: {.d2l-note}
在对数刻度的图上，指数收敛 $(1 - \eta)^{64k}$ 在前 7 轮表现为一条向下的直线，直到超额损失降到不可约噪声底 $\sigma^2/2 = 5 \times 10^{-5}$ 以下。
:::
:::

::: {.slide title="核对参数恢复到 (2, −3.4) 与 4.2"}
[参数精度核对]{.kicker}

::: {.cols .vc}
::: {.col}
@!linear-regression-scratch-training-4

- **统计误差（statistical error）与数值误差（numerical error）：**学到的权重在 $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$ 以内与 $(\mathbf{w}^*, b^*)$ 相符。
- **为何只看损失就看不出 $10^{-3}$ 的漂移：**$5 \times 10^{-4}$ 的参数漂移只把验证损失抬高约 $4 \times 10^{-7}$（不到 $5 \times 10^{-5}$ 这一噪声底的 $1\%$）。
:::

::: {.col .fig}
@fig:ch02-lr-param-recovery
:::
:::
:::

::: {.slide title="学习率的稳定性：爬行与发散"}
[步长的限度]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-the-learning-rate

- **稳定边界（$0 < \eta < 2/\mu_{\max}$）：**$\eta = 0.003$ 在爬行（损失约 $2$–$3$）；$\eta \in \{0.03, 0.3\}$ 到达 $5 \times 10^{-5}$ 的噪声底；$\eta = 3 > 2$ 每一步把误差乘以 $1 - 3 = -2$，并溢出成 `nan`。
:::

::: {.col .fig}
@fig:ch02-lr-lr-regimes
:::
:::
:::

::: {.slide title="概念检查：梯度、损失缩放与稳定性" only="pytorch"}
[检验你的理解]{.kicker}

用下面三种情形，检验你对训练循环机制的理解：

1. **忘记了 `zero_grad()`：**如果在训练循环里省去 `param.grad.zero_()`，第 $t$ 步从 `param` 中减去的是哪个向量，这些迭代在二次碗上会如何表现？
2. **求和损失与平均损失：**假设某个损失函数计算的是小批量 $|\mathcal{B}| = 32$ 上的*和* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$，而没有除以 $2|\mathcal{B}|$。哪个学习率 $\eta$ 能复现我们从零开始的更新步在 $\eta_{\textrm{scratch}} = 0.03$ 时的效果？
3. **特征重缩放后的稳定性：**如果你把特征 $x_1$ 乘以 $10$（于是它的方差变成 $100$ 而不是 $1$），最大稳定学习率 $\eta_{\max}$ 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 如果不清除，第 $t$ 步减去的是 $\eta \sum_{s=1}^t \mathbf{g}_s$（以往所有梯度的滚动和），其作用如同没有折扣的动量（momentum），会冲过最小值，并振荡而不收敛。
2. 求和损失是我们从零开始的损失的 $2|\mathcal{B}| = 64$ 倍，因此它的梯度是 $64\mathbf{g}$；必须把学习率除以 $64$，得到 $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$。
3. 把 $x_1$ 缩放 $10$ 倍，会使黑塞矩阵 $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的最大特征值增大 $10^2 = 100$ 倍，从而把稳定上限 $\eta_{\max} = 2 / \mu_{\max}$ 缩小 $100\times$（从 $\approx 2$ 降到 $\approx 0.02$）。
:::
:::

::: {.slide title="概念检查：梯度、损失缩放与稳定性" except="pytorch"}
[检验你的理解]{.kicker}

用下面两种情形，检验你对训练循环机制的理解：

1. **求和损失与平均损失：**假设某个损失函数计算的是小批量 $|\mathcal{B}| = 32$ 上的*和* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$，而没有除以 $2|\mathcal{B}|$。哪个学习率 $\eta$ 能复现我们从零开始的更新步在 $\eta_{\textrm{scratch}} = 0.03$ 时的效果？
2. **特征重缩放后的稳定性：**如果你把特征 $x_1$ 乘以 $10$（于是它的方差变成 $100$ 而不是 $1$），最大稳定学习率 $\eta_{\max}$ 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 求和损失是我们从零开始的损失的 $2|\mathcal{B}| = 64$ 倍，因此它的梯度是 $64\mathbf{g}$；必须把学习率除以 $64$，得到 $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$。
2. 把 $x_1$ 缩放 $10$ 倍，会使黑塞矩阵 $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的最大特征值增大 $10^2 = 100$ 倍，从而把稳定上限 $\eta_{\max} = 2 / \mu_{\max}$ 缩小 $100\times$（从 $\approx 2$ 降到 $\approx 0.02$）。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 训练阶段 | 数学运算 | 系统与实现上的防护 | 定量核对（$\sigma = 0.01, n = 1000$） |
|---|---|---|---|
| **1. 前向与损失** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, $L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | 把 `y` 重塑为 `(-1, 1)`，以防止 `(B,) - (B, 1) -> (B, B)` 的广播 | 初始损失 $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |
| **2. 反向传播** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | 在 1 个批量上用手工公式核对 `autograd` | 最大偏差 $\lesssim 10^{-7}$（`float32` 的机器精度） |
| **3. 随机梯度下降更新** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | 在自动微分的记录带之外执行更新；只用当前梯度 | 对 $0 < \eta < 2/\mu_{\max}$ 稳定；$\eta=0.03$ 使损失每轮下降 $7\times$ |
| **4. 每轮重新打乱** | $\{0, \ldots, n-1\}$ 的均匀排列 | 每一轮重新创建生成器，以免它在第 1 轮之后耗尽 | 损失在 $\sigma^2/2 = 5 \times 10^{-5}$ 处进入平台；$\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

::: {.d2l-note}
**接下来（面向对象设计与简洁实现）：**我们先把这个裸循环封装成可复用的 `Module`、`DataModule` 和 `Trainer` 类（`LinearRegressionScratch`），然后再换上高层的框架层、均方误差损失和优化器（`LinearRegression`）。
:::
:::
