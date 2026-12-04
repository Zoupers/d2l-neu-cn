```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 归一化层（Normalization Layers）
:label:`sec_batch_norm`

在 :numref:`sec_lenet` 里训练 LeNet 时，那个对多层感知机（multilayer perceptron, MLP）很合适的学习率（learning rate）却失效了：取 0.1 的时候，验证准确率（validation accuracy）会在随机水平（chance）附近徘徊好几轮（epoch），十轮之后也只有大约 73%。我们只好把学习率提高二十倍，到 2.0，并训练 30 轮，才达到约 89%。:numref:`sec_blocks` 里是同一种脆弱：峰值学习率 0.1 能让 VGG 顺利地训练，却让 NiN 和 GoogLeNet 停滞，或者发散（diverge）。一个五层（layer）的网络，本来不该对步长（step size）敏感成这样。能用的学习率为什么会这么精细地取决于架构（architecture）？能不能在网络里面加一个层，把这种脆弱去掉？

根本原因是，信号（signal）和梯度（gradient）的尺度（scale）会在沿着深度（depth）传开的时候漂移（drift）。LeNet 的四个 sigmoid 层，每一层都把反向传播（backpropagation）送回去的梯度至少按 $1/4$ 的因子缩小，靠前的层得到的更新（update）比靠后的层小得多，于是没有哪一个学习率能配上整个网络。深度再往上加，问题就叠得更重，因为每一层都在重新缩放进入下一层的激活（activation）。修正线性单元（rectified linear unit, ReLU）配上谨慎的初始化（initialization）（:numref:`subsec_he_init`），可以在第 0 步把激活的方差（variance）配平；可是梯度更新一旦开始移动权重（weight），就再也没有东西把这些尺度维持在彼此对齐的状态。

*批量归一化（batch normalization, BatchNorm）* :cite:`Ioffe.Szegedy.2015` 在整个训练（training）过程中动态地解决这个问题。把它放在一层的非线性（nonlinearity）之前，它用当前小批量（minibatch）的均值（mean）和方差把每个特征（feature）标准化（standardize），再乘上可学习的尺度、加上可学习的偏移（shift）。这个简单的变换既稳住前向的激活，也稳住反向的梯度，并且让每一个被归一化的层对权重的重新缩放保持不变（invariant）。下面会看到，加上批量归一化之后，LeNet 不只是能在多层感知机的那个学习率上顺利训练，而是在跨了 300 倍的步长范围里都能顺利训练。再配上下一节的残差连接（residual connection），批量归一化让超过一百层的网络变得可以训练——尽管它在经验上的全部效力究竟来自哪些机制（mechanism），研究者仍在争论。不过批量归一化会把同一个小批量里的样本（example）耦合（couple）在一起，所以小批量非常小的时候它会变差。本节的后半部分介绍*层归一化（layer normalization, LayerNorm）*和*组归一化（group normalization, GroupNorm）*，它们各自在单个样本内部做归一化。

```{.python .input #batch-norm-batch-normalization}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #batch-norm-batch-normalization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #batch-norm-batch-normalization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #batch-norm-batch-normalization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 批量归一化（Batch Normalization）

### 在小批量上做标准化（Standardizing over a Minibatch）

考虑全连接层（fully connected layer）在一个有 $m$ 个样本的小批量 $\mathcal{B}$ 上算出的某一个预激活（pre-activation）特征，得到标量（scalar）$x_1, \ldots, x_m$。批量归一化先算它们在这个小批量上的样本均值和样本方差，

$$
\begin{aligned}
\hat{\mu}_\mathcal{B} &= \frac{1}{m} \sum_{i=1}^m x_i, \\
\hat{\sigma}^2_\mathcal{B} &= \frac{1}{m} \sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2,
\end{aligned}
$$

再把每个值变成

$$
\textrm{BN}(x_i) = \gamma \, \frac{x_i - \hat{\mu}_\mathcal{B}}
{\sqrt{\hat{\sigma}^2_\mathcal{B} + \epsilon}} + \beta.
$$
:eqlabel:`eq_batchnorm`

这个分式把该特征在小批量上标准化成均值 0、方差 $\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} + \epsilon)$，只比 1 略小一点。极小的常数 $\epsilon > 0$（通常取 $10^{-5}$）用来避免小批量里所有取值都相同、因而除以零。一层里若有多个特征，每个特征用它自己的小批量均值和方差独立归一化。

拿四个数具体核一下。$(2, 4, 6, 8)$ 的均值是 5，方差是 $(9 + 1 + 1 + 9)/4 = 5$，标准化之后（不计 $\epsilon$）是 $(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$。注意 $(20, 40, 60, 80)$ 和 $(102, 104, 106, 108)$ 会映到完全相同的四个数：标准化把输入特征任意的尺度和偏移都剥掉了。

不过，零均值和单位方差对后面的每一种激活函数（activation function）都不一定理想——例如 sigmoid，在单位方差的输入上几乎是线性的。为了把表示上的自由全部还回来，:eqref:`eq_batchnorm` 给每个特征引入可学习的*尺度* $\gamma$ 和*偏移* $\beta$，初始化为 $\gamma = 1$、$\beta = 0$，并与网络的权重一起训练。因为只要把 $\gamma$ 和 $\beta$ 设成数据集真实的标准差（standard deviation）和均值，就能把原来未经归一化的特征恢复出来（只差小批量抽样的波动），批量归一化并不会降低网络的表达能力（expressive power）。

### 尺度不变性（Scale Invariance）

把特征的尺度剥掉，会给优化带来两个很强的效应。第一个马上就能看见，也正好说明批量归一化如何把 LeNet 救回来：只要一个特征在小批量上几乎不怎么变化（例如穿过那些挤在 $1/2$ 附近、已经饱和的 sigmoid 之后），除以它极小的标准差 $\hat{\sigma}_\mathcal{B}$，就会在前向传播里把单位方差恢复回来，并按链式法则（chain rule）把反向传播的梯度放大同一个因子 $1/\hat{\sigma}_\mathcal{B}$。正在消失的信号和梯度消失（vanishing gradient）都会被自动重新缩放。

第二个效应更细，它作用在这一层的权重本身上。把样本 $i$ 的预激活写成 $x_i = \mathbf{w}^\top \mathbf{h}_i + b$。把 $\mathbf{w}$ 和 $b$ 乘上任意正常数 $a > 0$，每个 $x_i$、它们的均值和它们的标准差都会乘上 $a$，归一化之后的输出却不变（$\epsilon$ 忽略不计）：

$$\textrm{BN}(a \mathbf{w}^\top \mathbf{h}_i + a b) =
\textrm{BN}(\mathbf{w}^\top \mathbf{h}_i + b).$$

因此损失（loss）只依赖于 $\mathbf{w}$ 的*方向*，欧氏范数（Euclidean norm）不进入损失。两边对 $\mathbf{w}$ 求导便得到：$a \mathbf{w}$ 处的梯度等于 $\mathbf{w}$ 处梯度的 $1/a$ :cite:`Ioffe.Szegedy.2015`：权重小，得到的梯度就大；权重大，得到的梯度就小。

再看学习率 $\eta$ 选得过于激进时会怎样。损失沿 $\mathbf{w}$ 的径向射线是常数，梯度 $\mathbf{g}$ 就与 $\mathbf{w}$ 正交（orthogonal），于是每一次随机梯度下降（stochastic gradient descent, SGD）都严格增大权重的范数：
$\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$.
步子过大时，$\|\mathbf{w}\|$ 会迅速胀大，这又把随后所有的梯度按同一个因子缩小——于是对很大的学习率，形成一条内建的、自我稳定的反馈回路（feedback loop） :cite:`Arora.Li.Lyu.2019`。

这个分析的前提要记在心里。严格地说，它假设的是不带权重衰减（weight decay）的普通 SGD（有权重衰减时，权重范数会到达一个均衡（equilibrium），向外的梯度增长与向内的衰减相平衡）；它只适用于后面紧挨着归一化的那些层（分类器（classifier）的最终输出层不算）；而且在权重范数长大之前的最初几步，它也不能阻止发散。即便带着这些前提，尺度不变性（scale invariance）仍然是最清楚的解释：为什么做了归一化的网络能容忍宽得多的学习率范围。

### 全连接层与卷积层（Fully Connected and Convolutional Layers）

对于权重为 $\mathbf{W}$、偏置（bias）为 $\mathbf{b}$、非线性为 $\phi$ 的全连接层，批量归一化放在仿射变换（affine transformation）和激活函数之间，正如 :citet:`Ioffe.Szegedy.2015` 所提出的：

$$\mathbf{h} = \phi(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b})).$$

这里每一个输出单元（unit）都是一个单独的特征，有自己的小批量均值、方差、$\gamma_j$ 和 $\beta_j$。

对于卷积层（convolutional layer），批量归一化要保住平移等变性（translation equivariance），做法是把每一个输出通道（channel）当作一个特征，在 $m$ 个小批量样本*以及*全部 $p \times q$ 个空间位置上计算同一个均值和同一个方差（每个通道 $m \cdot p \cdot q$ 个数）。在 LeNet 的第一个卷积层里（6 个通道，每个 $28 \times 28$，批量（batch）大小 128），每个通道的统计量是在 $128 \cdot 28 \cdot 28 = 100{,}352$ 个数上做池化（pooling）得到的——比稠密层（dense layer）里每个单元只有 128 个数稳得多。每个通道也在全部空间坐标上共用单独一个标量 $\gamma$ 和 $\beta$，于是归一化之后的这一层仍然平移等变。

### 训练与预测（Training and Prediction）

到了推理（inference）时，部署出去的模型往往一次只给一张图像打分，而且它对给定输入的预测（prediction）必须是确定性的（deterministic），不能取决于刚好和它分在同一个小批量里的其他图像。因此批量归一化以两种不同的模式运行。在*训练模式*下，它按 :eqref:`eq_batchnorm` 用当前小批量的统计量做归一化，并在每一步之后更新指数移动平均（exponential moving average）$\hat{\mu}$ 和 $\hat{\sigma}^2$（分别初始化为 0 和 1）：

$$
\begin{aligned}
\hat{\mu} &\leftarrow \rho \, \hat{\mu} + (1 - \rho) \, \hat{\mu}_\mathcal{B}, \\
\hat{\sigma}^2 &\leftarrow \rho \, \hat{\sigma}^2 + (1 - \rho) \, \hat{\sigma}^2_\mathcal{B}.
\end{aligned}
$$
:eqlabel:`eq_bn_running`

*衰减*（decay）$\rho$ 决定这些运行统计量（running statistics）的有效窗口：来自 $k$ 步之前的那个小批量，权重是 $(1 - \rho)\rho^k$。$\rho = 0.9$ 时，权重大约每七步减半，大致就是对最近的 $1/(1 - \rho) = 10$ 个小批量取平均（Fashion-MNIST 每一轮有 469 个大小为 128 的小批量）。在*预测模式*下，这一层冻结这些运行估计（running estimate），并用它们归一化每一个输入，批量归一化就退化成一个固定的、确定的仿射变换。和暂退法（dropout）（:numref:`sec_dropout`）一样，批量归一化在训练和评估（evaluation）时的行为并不相同。

各家库有一个出了名的 API 不一致，需要留神：有的框架（framework）把参数（parameter）$\rho$ 叫做 `momentum`，有的却把 $1 - \rho$ 叫做 `momentum`——两者都和优化里的动量（momentum）无关。这一章我们统一取 $\rho = 0.9$ 和 $\epsilon = 10^{-5}$，只要某个框架的默认值与此不同，就把它们显式传进去。

## 从零实现（Implementation from Scratch）

下面的 `batch_norm` 同时实现了 :eqref:`eq_batchnorm` 和 :eqref:`eq_bn_running`，训练与预测两种模式、全连接输入（二维）和卷积输入（四维）都包括在内。

:begin_tab:`mxnet, pytorch`
图像按（样本，通道，高，宽）存放，所以通道所在的轴（axis）是 1。
:end_tab:

:begin_tab:`tensorflow, jax`
图像按（样本，高，宽，通道）存放，所以通道轴是最后一维。
:end_tab:

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab mxnet
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum):
    if not autograd.is_training():
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean) / mnp.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        # Fully connected: average over examples. Convolutional: over
        # examples and positions, one mean and variance per channel
        axes = 0 if len(X.shape) == 2 else (0, 2, 3)
        mean = X.mean(axis=axes, keepdims=True)
        var = ((X - mean) ** 2).mean(axis=axes, keepdims=True)
        X_hat = (X - mean) / mnp.sqrt(var + eps)
        # Update the running estimates; `momentum` is the decay rho
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    Y = gamma * X_hat + beta  # Scale and shift
    return Y, moving_mean, moving_var
```

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab pytorch
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum,
               training):
    if not training:
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean) / torch.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        # Fully connected: average over examples. Convolutional: over
        # examples and positions, one mean and variance per channel
        dims = 0 if len(X.shape) == 2 else (0, 2, 3)
        mean = X.mean(dim=dims, keepdim=True)
        var = ((X - mean) ** 2).mean(dim=dims, keepdim=True)
        X_hat = (X - mean) / torch.sqrt(var + eps)
        # Update the running estimates; `momentum` is the decay rho
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    Y = gamma * X_hat + beta  # Scale and shift
    return Y, moving_mean.detach(), moving_var.detach()
```

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab tensorflow
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum,
               training):
    if not training:
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean) / tf.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        # Channels last: average over every axis except the last one
        axes = list(range(len(X.shape) - 1))
        mean = tf.reduce_mean(X, axes)
        var = tf.reduce_mean((X - mean) ** 2, axes)
        X_hat = (X - mean) / tf.sqrt(var + eps)
        # Update the running estimates in place; `momentum` is the decay rho
        moving_mean.assign(momentum * moving_mean + (1.0 - momentum) * mean)
        moving_var.assign(momentum * moving_var + (1.0 - momentum) * var)
    return gamma * X_hat + beta  # Scale and shift
```

```{.python .input #batch-norm-implementation-from-scratch-1}
%%tab jax
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum,
               training):
    if not training:
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean[...]) / jnp.sqrt(moving_var[...] + eps)
    else:
        assert X.ndim in (2, 4)
        # Channels last: average over every axis except the last one
        axes = tuple(range(X.ndim - 1))
        mean = X.mean(axis=axes, keepdims=True)
        var = ((X - mean) ** 2).mean(axis=axes, keepdims=True)
        X_hat = (X - mean) / jnp.sqrt(var + eps)
        # Update the running estimates in place; `momentum` is the decay rho
        moving_mean[...] = momentum * moving_mean[...] + (1.0 - momentum) * mean
        moving_var[...] = momentum * moving_var[...] + (1.0 - momentum) * var
    return gamma * X_hat + beta  # Scale and shift
```

把 `batch_norm` 包进 `BatchNorm` 层，需要跟踪两种不同的状态（state）：由优化器（optimizer）更新的可学习参数（`gamma` 和 `beta`），以及优化器忽略的、不可训练的缓冲区（buffer）（`moving_mean` 和 `moving_var`）。模块（module）仍会把这些缓冲区和权重一起存到磁盘上，并一起送到 GPU 上。

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab mxnet
class BatchNorm(nn.Block):
    # `num_features`: outputs of a fully connected layer or channels of a
    # convolutional layer. `num_dims`: 2 or 4, the number of input axes
    def __init__(self, num_features, num_dims):
        super().__init__()
        shape = (1, num_features) if num_dims == 2 else (1, num_features, 1, 1)
        # Scale and shift, learned, start at 1 and 0
        self.gamma = gluon.Parameter('gamma', shape=shape, init=init.One())
        self.beta = gluon.Parameter('beta', shape=shape, init=init.Zero())
        # Running estimates, not learned (no gradient), start at 0 and 1
        self.moving_mean = gluon.Parameter('moving_mean', shape=shape,
                                           init=init.Zero(), grad_req='null')
        self.moving_var = gluon.Parameter('moving_var', shape=shape,
                                          init=init.One(), grad_req='null')

    def forward(self, X):
        Y, moving_mean, moving_var = batch_norm(
            X, self.gamma.data(), self.beta.data(), self.moving_mean.data(),
            self.moving_var.data(), eps=1e-5, momentum=0.9)
        self.moving_mean.set_data(moving_mean)
        self.moving_var.set_data(moving_var)
        return Y
```

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab pytorch
class BatchNorm(nn.Module):
    # `num_features`: outputs of a fully connected layer or channels of a
    # convolutional layer. `num_dims`: 2 or 4, the number of input axes
    def __init__(self, num_features, num_dims):
        super().__init__()
        shape = (1, num_features) if num_dims == 2 else (1, num_features, 1, 1)
        # Scale and shift, learned, start at 1 and 0
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        # Running estimates, not learned, start at 0 and 1
        self.register_buffer('moving_mean', torch.zeros(shape))
        self.register_buffer('moving_var', torch.ones(shape))

    def forward(self, X):
        Y, moving_mean, moving_var = batch_norm(
            X, self.gamma, self.beta, self.moving_mean, self.moving_var,
            eps=1e-5, momentum=0.9, training=self.training)
        self.moving_mean.copy_(moving_mean)
        self.moving_var.copy_(moving_var)
        return Y
```

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab tensorflow
class BatchNorm(tf.keras.layers.Layer):
    def build(self, input_shape):
        shape = [input_shape[-1]]  # One entry per feature or channel
        # Scale and shift, learned, start at 1 and 0
        self.gamma = self.add_weight(name='gamma', shape=shape,
                                     initializer='ones')
        self.beta = self.add_weight(name='beta', shape=shape,
                                    initializer='zeros')
        # Running estimates, not learned, start at 0 and 1
        self.moving_mean = self.add_weight(name='moving_mean', shape=shape,
            initializer='zeros', trainable=False)
        self.moving_var = self.add_weight(name='moving_var', shape=shape,
            initializer='ones', trainable=False)

    def call(self, X, training=False):
        return batch_norm(X, self.gamma, self.beta, self.moving_mean,
                          self.moving_var, eps=1e-5, momentum=0.9,
                          training=training)
```

```{.python .input #batch-norm-implementation-from-scratch-2}
%%tab jax
class BatchNorm(nnx.Module):
    # `num_features`: outputs of a fully connected layer or channels of a
    # convolutional layer. `num_dims`: 2 or 4, the number of input axes
    def __init__(self, num_features, num_dims, deterministic=False):
        self.deterministic = deterministic  # True in prediction mode
        shape = (1, num_features) if num_dims == 2 else (1, 1, 1, num_features)
        # Scale and shift, learned, start at 1 and 0
        self.gamma = nnx.Param(jnp.ones(shape))
        self.beta = nnx.Param(jnp.zeros(shape))
        # Running estimates, not learned, start at 0 and 1
        self.moving_mean = nnx.BatchStat(jnp.zeros(shape))
        self.moving_var = nnx.BatchStat(jnp.ones(shape))

    def set_view(self, *, deterministic):
        self.deterministic = deterministic

    def __call__(self, X):
        return batch_norm(X, self.gamma, self.beta, self.moving_mean,
                          self.moving_var, eps=1e-5, momentum=0.9,
                          training=not self.deterministic)
```

:begin_tab:`mxnet`
`autograd.is_training()` 在 `autograd.record()` 内部为真（Trainer 会记录每一个训练步），所以这个模式不需要自己的标志。运行估计是带 `grad_req='null'` 的参数，它们不接收梯度。
:end_tab:

:begin_tab:`pytorch`
`register_buffer` 登记一个张量（tensor）：`model.to(device)` 会移动它，`state_dict()` 会保存它，但 `parameters()` 不会返回它。属性 `self.training` 由 `model.train()` 和 `model.eval()` 设置，Trainer 在训练之前和验证之前调用这两个方法。
:end_tab:

:begin_tab:`tensorflow`
`add_weight(..., trainable=False)` 创建的变量由该层保存，但优化器会忽略。Keras 在训练步里把 `training=True` 传给 `call`。
:end_tab:

:begin_tab:`jax`
NNX 把运行估计放在 `BatchStat` 变量里，优化器会忽略它们，因为它只更新 `Param`。Trainer 创建模型的一个训练视图，`deterministic=False`，以及一个预测视图，`deterministic=True`；`set_view` 接收的就是这个标志。
:end_tab:

为了核验从零写的实现，我们在同一个小批量上同时运行 `BatchNorm` 和框架自带的层（两者都取 $\rho = 0.9$ 和 $\epsilon = 10^{-5}$）。这个小批量有 128 张六个通道的 $28 \times 28$ 特征图（feature map），按均值 2、标准差 3 抽取。下面检查：每个输出通道的均值是否为 0、方差是否为 1，我们的输出是否与框架自带的层一致，以及一步之后运行均值是否按规定更新。

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab mxnet
X = mnp.random.normal(2, 3, size=(128, 6, 28, 28))
bn, bn_ref = BatchNorm(6, num_dims=4), nn.BatchNorm()  # rho 0.9, eps 1e-5
bn.initialize()
bn_ref.initialize()
with autograd.record():  # Training mode
    Y, Y_ref = bn(X), bn_ref(X)
{'largest channel mean': float(mnp.abs(Y.mean(axis=(0, 2, 3))).max()),
 'average channel variance': float(Y.var(axis=(0, 2, 3)).mean()),
 'largest difference': float(mnp.abs(Y - Y_ref).max()),
 'running means': bn.moving_mean.data().reshape(-1)}
```

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab pytorch
X = 2 + 3 * torch.randn(128, 6, 28, 28)
bn, bn_ref = BatchNorm(6, num_dims=4), nn.BatchNorm2d(6)  # rho 0.9, eps 1e-5
with torch.no_grad():
    Y, Y_ref = bn(X), bn_ref(X)  # New layers are in training mode
{'largest channel mean': float(Y.mean(dim=(0, 2, 3)).abs().max()),
 'average channel variance': float(Y.var(dim=(0, 2, 3),
                                         unbiased=False).mean()),
 'largest difference': float((Y - Y_ref).abs().max()),
 'running means': bn.moving_mean.reshape(-1)}
```

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab tensorflow
X = 2 + 3 * tf.random.normal((128, 28, 28, 6))
bn = BatchNorm()
bn_ref = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
Y, Y_ref = bn(X, training=True), bn_ref(X, training=True)
{'largest channel mean': float(
     tf.reduce_max(tf.abs(tf.reduce_mean(Y, axis=(0, 1, 2))))),
 'average channel variance': float(
     tf.reduce_mean(tf.math.reduce_variance(Y, axis=(0, 1, 2)))),
 'largest difference': float(tf.reduce_max(tf.abs(Y - Y_ref))),
 'running means': bn.moving_mean.numpy()}
```

```{.python .input #batch-norm-implementation-from-scratch-3}
%%tab jax
X = 2 + 3 * jax.random.normal(d2l.get_key(), (128, 28, 28, 6))
bn = BatchNorm(6, num_dims=4)  # Training mode
bn_ref = nnx.BatchNorm(6, momentum=0.9, epsilon=1e-5, use_fast_variance=False,
                       use_running_average=False,
                       rngs=nnx.Rngs(d2l.get_key()))
Y, Y_ref = bn(X), bn_ref(X)
{'largest channel mean': float(jnp.abs(Y.mean(axis=(0, 1, 2))).max()),
 'average channel variance': float(Y.var(axis=(0, 1, 2)).mean()),
 'largest difference': float(jnp.abs(Y - Y_ref).max()),
 'running means': bn.moving_mean[...].reshape(-1)}
```

现在每个通道的均值都是 0、方差都是 1，差别只在单精度（single precision）舍入这个量级；我们的实现与内置层的差别不超过 $10^{-6}$。经过单独一个小批量之后，运行均值已经从 0 朝着小批量均值 2 走过了 $1 - \rho = 0.1$ 这一段。

:begin_tab:`pytorch`
`nn.BatchNorm2d(6)` 使用 PyTorch 的默认 `momentum=0.1`，也就是我们的 $\rho = 0.9$。
:end_tab:

## 带批量归一化的 LeNet（LeNet with Batch Normalization）

现在回到 LeNet（:numref:`sec_lenet`），把批量归一化拿来检验。`BNLeNet` 保持完全相同的 Xavier 初始化（Xavier initialization），在 LeNet 四个隐藏层（hidden layer）的每一个后面、每个 sigmoid 激活的紧前面，插入一个内置的批量归一化层（6 个通道和 16 个通道的卷积（convolution），以及 120 个单元和 84 个单元的稠密层）。注意我们关掉这四层的偏置：减去小批量均值，会把紧挨在批量归一化之前的任何加性偏置完全抵消，而 $\beta$ 接过它的角色。在全部 $6 + 16 + 120 + 84 = 226$ 个被归一化的特征上，用 226 对 $(\gamma, \beta)$ 换下 226 个偏置，给 LeNet 的 61,706 个参数只增加了 226 个可训练参数。

```{.python .input #batch-norm-concise-implementation-1}
%%tab mxnet
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(  # No biases before batch normalization
            nn.Conv2D(6, kernel_size=5, padding=2, use_bias=False),
            nn.BatchNorm(), nn.Activation('sigmoid'),
            nn.AvgPool2D(pool_size=2, strides=2),
            nn.Conv2D(16, kernel_size=5, use_bias=False), nn.BatchNorm(),
            nn.Activation('sigmoid'), nn.AvgPool2D(pool_size=2, strides=2),
            nn.Flatten(),
            nn.Dense(120, use_bias=False), nn.BatchNorm(),
            nn.Activation('sigmoid'),
            nn.Dense(84, use_bias=False), nn.BatchNorm(),
            nn.Activation('sigmoid'),
            nn.Dense(num_classes))
        self.net.initialize(init.Xavier())
        self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #batch-norm-concise-implementation-1}
%%tab pytorch
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(  # No biases before batch normalization
            nn.LazyConv2d(6, kernel_size=5, padding=2, bias=False),
            nn.LazyBatchNorm2d(), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5, bias=False),
            nn.LazyBatchNorm2d(), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120, bias=False), nn.LazyBatchNorm1d(), nn.Sigmoid(),
            nn.LazyLinear(84, bias=False), nn.LazyBatchNorm1d(), nn.Sigmoid(),
            nn.LazyLinear(num_classes))

    weight_init = d2l.LeNet.weight_init  # Xavier weights, zero biases
```

```{.python .input #batch-norm-concise-implementation-1}
%%tab tensorflow
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = tf.keras.layers
        def bn():  # rho = 0.9 and epsilon = 1e-5
            return layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
        self.net = tf.keras.models.Sequential([  # No biases before BN
            layers.Conv2D(6, kernel_size=5, padding='same', use_bias=False),
            bn(), layers.Activation('sigmoid'), layers.AvgPool2D(2, strides=2),
            layers.Conv2D(16, kernel_size=5, use_bias=False), bn(),
            layers.Activation('sigmoid'), layers.AvgPool2D(2, strides=2),
            layers.Flatten(),
            layers.Dense(120, use_bias=False), bn(),
            layers.Activation('sigmoid'),
            layers.Dense(84, use_bias=False), bn(),
            layers.Activation('sigmoid'),
            layers.Dense(num_classes)])
```

```{.python .input #batch-norm-concise-implementation-1}
%%tab jax
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        init = dict(kernel_init=nnx.initializers.xavier_uniform(), rngs=rngs)
        bn = lambda n: nnx.BatchNorm(n, momentum=0.9,  # rho = 0.9
                                     use_fast_variance=False, rngs=rngs)
        nb = dict(use_bias=False, **init)  # No biases before BN

        def avg_pool(x):  # 2x2 windows, stride 2
            return nnx.avg_pool(x, window_shape=(2, 2), strides=(2, 2))

        def flatten(x):  # One vector per example
            return x.reshape((x.shape[0], -1))

        self.net = nnx.Sequential(
            nnx.Conv(1, 6, kernel_size=(5, 5), padding=2, **nb), bn(6),
            nnx.sigmoid, avg_pool,
            nnx.Conv(6, 16, kernel_size=(5, 5), padding='VALID', **nb),
            bn(16), nnx.sigmoid, avg_pool, flatten,
            nnx.Linear(400, 120, **nb), bn(120), nnx.sigmoid,
            nnx.Linear(120, 84, **nb), bn(84), nnx.sigmoid,
            nnx.Linear(84, num_classes, **init))
```

:begin_tab:`mxnet`
Gluon 的 `BatchNorm` 默认 `momentum=0.9`，这个值就是 $\rho$，并且 `epsilon=1e-5`。`init.Xavier()` 从 Xavier 的均匀分布（uniform distribution）中抽取卷积层和稠密层的权重，并把每个批量归一化层的尺度和偏移留在 1 和 0。
:end_tab:

:begin_tab:`pytorch`
`LazyBatchNorm2d` 归一化四轴输入的每一个通道，`LazyBatchNorm1d` 归一化两轴输入的每一个特征。它们的默认值 `momentum=0.1` 和 `eps=1e-5`，就是我们的 $\rho = 0.9$ 和 $\epsilon$。`BNLeNet` 复用 LeNet 的 `weight_init`；只有输出层带有偏置，会被它设为 0。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `BatchNormalization` 默认 `momentum=0.99` 和 `epsilon=1e-3`，所以我们传入 $\rho = 0.9$ 和 $\epsilon = 10^{-5}$。它的 `momentum` 就是 $\rho$，与我们的实现相同。Xavier 初始化（`glorot_uniform`）以及输出层的零偏置，是 Keras 的默认设置。
:end_tab:

:begin_tab:`jax`
Flax 的 `nnx.BatchNorm` 默认 `momentum=0.99`，所以我们传入 $\rho = 0.9$；它的 `epsilon` 默认是 $10^{-5}$。默认情况下，它还把方差算成平方的均值减去均值的平方；当均值相对标准差较大时，这样做会丢掉数值精度（numerical precision）。`use_fast_variance=False` 改成先减去均值再平方，与我们的实现一致。Flax 默认填充（padding）到 `'SAME'`，所以第二个卷积要求 `'VALID'`，展平（flatten）之后的输出有 $16 \cdot 5 \cdot 5 = 400$ 项。
:end_tab:

开始训练之前，先注意预测模式和学习率之间一个细微的相互作用。运行平均大约滞后十个小批量，因此只要网络权重还在迅速变化，这些平均描述的就是网络一个稍微过时的快照（snapshot）。这并不只是理论上的：在恒定学习率 0.1 下，`BNLeNet` 预测模式的验证准确率可能在个别轮上突然下降 10 个百分点或更多，最后一轮也包括在内。把学习率平滑地衰减到 0，就能把这个问题干净地解决：步长缩小之后，权重安定下来，运行平均也就锁定到最终的网络上。因此我们复用 :numref:`sec_alexnet` 里那种预热（warmup）加余弦（cosine）的调度（schedule）（:numref:`chap_optimization` 还会进一步讨论），在 `num_steps` 的前十分之一上预热，并把 `d2l.LeNet` 包进子类（subclass）`CosineLeNet`，让两个模型共用完全相同的调度。

```{.python .input #batch-norm-cosine-sgd}
%%tab mxnet
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts from 1
        t - 1, self.num_steps, self.num_steps // 10)
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule})

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(lr, num_classes)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

```{.python .input #batch-norm-cosine-sgd}
%%tab pytorch
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(lr, num_classes)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

```{.python .input #batch-norm-cosine-sgd}
%%tab tensorflow
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    schedule = lambda: self.lr * d2l.cosine_warmup(
        optim.iterations, self.num_steps, self.num_steps // 10)
    optim = tf.keras.optimizers.SGD(schedule)
    return optim

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(lr, num_classes)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

```{.python .input #batch-norm-cosine-sgd}
%%tab jax
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    return optax.sgd(lambda t: self.lr * d2l.cosine_warmup(
        t, self.num_steps, self.num_steps // 10))

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, rngs=None):
        super().__init__(lr, num_classes, rngs=rngs)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

下面在完全相同的设置下训练 `CosineLeNet` 和 `BNLeNet`（峰值学习率 0.1，批量大小 128，10 轮），并逐轮记录验证准确率。

```{.python .input #batch-norm-concise-implementation-2}
data = d2l.FashionMNIST(batch_size=128)
num_steps = 10 * len(data.train_dataloader())
curves = {}
for model in (CosineLeNet(0.1, num_steps), BNLeNet(0.1, num_steps)):
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False  # We plot the accuracies ourselves
    trainer.fit(model, data)
    curves[type(model).__name__] = trainer.history['val_acc']
```

把存在 `curves` 里的逐轮验证准确率轨迹画出来，就可以直接比较 `CosineLeNet` 和 `BNLeNet` 的收敛（convergence）速度。

```{.python .input #batch-norm-lenet-with-batch-normalization-5}
d2l.plot(list(range(1, 11)), list(curves.values()), 'epoch',
         'validation accuracy', legend=list(curves))
```

我们也打印 `curves` 里两个模型 10 轮结束时的验证准确率 `acc[-1]`，用来比较它们的终点表现。

```{.python .input #batch-norm-lenet-with-batch-normalization-6}
{name: round(acc[-1], 3) for name, acc in curves.items()}  # After 10 epochs
```

不加批量归一化时，LeNet 会在开头的两到五轮里停在随机水平（10%），十轮之后也只有大约 60%（低于 :numref:`sec_lenet` 里的 73%，多半是因为余弦衰减把平均步长减半了）。加上批量归一化之后，完全相同的架构在第一轮就超过 70%，十轮之后爬到约 88%——已经接近未归一化的 LeNet 要用二十倍的学习率、三倍的轮数才能达到的 88%--90%。还可以注意到，随着学习率退火（anneal）到 0，曲线在最后几轮里多么平滑地趋于平坦。只增加 226 个参数，并没有扩大网络的表示容量（capacity）；它只是把每一层的激活和梯度带到了健康的尺度上。

不过，只在一个学习率上比较，还留着一个重要的问题：批量归一化只是把好用的步长挪到了另一个值，还是真的拓宽了能用的学习率范围？为了弄清楚，我们在从 0.03 到 10、跨度为 300 倍的范围上扫描峰值学习率，并画出两个模型 10 轮结束时的验证准确率。

```{.python .input #batch-norm-lenet-with-batch-normalization-7}
lrs = (0.03, 0.1, 0.3, 1, 3, 10)
final = {'CosineLeNet': [], 'BNLeNet': []}
for lr in lrs:
    for cls in (CosineLeNet, BNLeNet):
        trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
        trainer.board.display = False
        trainer.fit(cls(lr, num_steps), data)
        final[cls.__name__].append(trainer.history['val_acc'][-1])
d2l.plot(list(lrs), list(final.values()), 'peak learning rate',
         'validation accuracy', legend=list(final), xscale='log')
```

这次扫描给出了明确的答案。普通的 LeNet 只在 1 到 3 附近的一条窄带里成功（达到 84%--87%）：低于这个窗口，它在 10 轮里学得太慢；到了 10，它变得不稳定，有时会停在随机水平。相比之下，`BNLeNet` 在从 0.03 到 10 的*每一个*学习率上都超过约 85%，并且在 1 及以上的学习率上达到约 91%（比学习率为 0.1 时整整高出 3 个百分点）。未归一化的网络必须在 3 倍的范围里把学习率调准，归一化之后的网络则在 300 倍的范围里都运行得很顺——正如尺度不变性的分析所料（不过这个上限不可能一直延伸下去，因为最后的输出层仍然没有归一化）。

为什么批量归一化对深层网络的帮助如此之大，并不是内部协变量偏移（internal covariate shift）就能解释完的 :cite:`Ioffe.Szegedy.2015`：随后的研究表明，它平滑了损失曲面（loss landscape）和梯度 :cite:`Santurkar.Tsipras.Ilyas.ea.2018`，让激活和梯度的尺度沿深度保持平衡，使隐藏权重具有尺度不变性，于是很大的学习率能够自己稳住，并且注入轻度的小批量噪声，像暂退法一样起到正则化（regularize）的作用 :cite:`Luo.Wang.Shao.ea.2018,brock2021nfnet`。

## 不用批量统计量的归一化（Normalization without Batch Statistics）
:label:`subsec_beyond_bn`

把一个样本的输出和它所在小批量里的其他样本耦合在一起，对神经网络（neural network）的一层来说是少见的性质，也会带来两个实际的弱点。第一，批量变小时，小批量统计量会变差。极端情形是全连接层的小批量里只有一个样本：每一个分量都等于它自己的均值，于是每一个标准化之后的激活都变成 0，这一层就不管输入是什么都输出常数 $\beta$。目标检测（object detection）和语义分割（semantic segmentation）这类很占内存的任务，一张 GPU 上往往只放得下一张或两张高分辨率（high-resolution）图像，而那里恰恰是批量统计量噪声最大的地方。第二，批量归一化在训练模式和预测模式下计算的是两个不同的函数；一旦运行估计与测试时的输入脱了节（例如跨域（domain）微调（fine-tuning）之后），准确率可能悄无声息地变差，而且这种问题出了名地难调试（debug）。

只要归一化统计量是*在每个样本内部独立*算出来的，这两个限制就都消失了。:numref:`fig_norm_axes` 在一个带批量轴 $N$、通道轴 $C$ 和空间轴 $H \cdot W$ 的卷积激活张量上，比较由此得到的这一族归一化层：每一种用的都是完全相同的标准化公式，差别只在于哪些元素被分到一组、从而共用一个均值和一个方差。

![激活的归一化方法，样本为 $N$，通道为 $C$，空间位置为 $H\cdot W$。涂了阴影的数字共用一个均值和一个方差。批量归一化对每个通道在小批量和全部位置上取平均；层归一化对每个样本在全部通道和全部位置上取平均；组归一化在一组通道和全部位置上取平均；实例归一化（instance normalization）在单个通道上取平均。Transformer 和 ConvNeXt 的层归一化，是在一个位置上对通道取平均。](../img/arch-norm-axes.svg)
:label:`fig_norm_axes`

### 层归一化（Layer Normalization）
:label:`subsec_layer-normalization-in-bn`

*层归一化* :cite:`Ba.Kiros.Hinton.2016` 对单个样本的全部 $n$ 个特征 $\mathbf{x} = (x_1, \ldots, x_n)$ 独立做标准化：

$$
\begin{aligned}
\textrm{LN}(\mathbf{x})_j &= \gamma_j \, \frac{x_j - \hat{\mu}}{\sqrt{\hat{\sigma}^2 + \epsilon}} + \beta_j, \\
\textrm{with} \quad \hat{\mu} &= \frac{1}{n} \sum_{j=1}^n x_j \quad \textrm{and} \quad \hat{\sigma}^2 = \frac{1}{n} \sum_{j=1}^n (x_j - \hat{\mu})^2.
\end{aligned}
$$

这是把 :eqref:`eq_batchnorm` 的平均方向对调：不再对一个特征跨样本取平均，而是对一个样本跨它的各个特征取平均，同时每个特征仍保留可学习的尺度 $\gamma_j$ 和偏移 $\beta_j$。因为计算里不进入任何其他样本，层归一化在任何批量大小下、在训练和预测两种模式下都完全一样，也完全不需要运行统计量。要注意，实践中「层归一化」究竟沿哪些轴做池化，取决于架构：在卷积张量上，它可能把一个样本的全部通道和全部空间位置池化在一起（:numref:`fig_norm_axes` 的第二幅）；而 Transformer 对每个词元（token）的特征向量独立做归一化，ConvNeXt（:numref:`sec_convnext`）也类似，在每一个像素（pixel）上归一化通道向量，并不跨空间做池化（最右边的一幅）。

### 组归一化与实例归一化（Group and Instance Normalization）

专门为卷积层设计的*组归一化* :cite:`wu2018groupnorm` 把 $c$ 个通道分成 $G$ 组，每组 $c/G$ 个通道，再对每个样本、每一组的 $(c/G) \cdot p \cdot q$ 个元素做标准化，然后接上每个通道自己的可学习尺度和偏移。它在两个极端之间平滑地过渡：$G = 1$ 时在全部通道和全部位置上做池化（:numref:`fig_norm_axes` 里的空间层归一化），而 $G = c$ 时每个样本的每个通道各自归一化，这就是*实例归一化*。中间的选择（通常 $G = 32$）让每一组有足够多的元素，统计量才可靠，又不必强迫互不相关的特征通道共用一个均值和一个方差。下面在一批 32 个张量（16 个通道、4 组）上核验：每一个 `(example, group)` 切片都被标准化到均值 0、方差 1，并且只归一化第一个样本，得到的输出与它留在整个批量里被归一化时完全相同。

```{.python .input #batch-norm-group-normalization}
%%tab mxnet
X = mnp.random.normal(size=(32, 16, 8, 8))
gn = nn.GroupNorm(num_groups=4)  # 4 groups of 4 channels each
gn.initialize()
Y = gn(X)
G = Y.reshape(32, 4, -1)  # Collect each (example, group) pair's numbers
(mnp.abs(G.mean(axis=2)).max(), G.var(axis=2).mean(),
 mnp.abs(gn(X[:1]) - Y[:1]).max())
```

```{.python .input #batch-norm-group-normalization}
%%tab pytorch
X = torch.randn(32, 16, 8, 8)
gn = nn.GroupNorm(4, 16).requires_grad_(False)  # 4 groups of 4 channels
Y = gn(X)
G = Y.reshape(32, 4, -1)  # Collect each (example, group) pair's numbers
(G.mean(dim=2).abs().max(), G.var(dim=2, unbiased=False).mean(),
 (gn(X[:1]) - Y[:1]).abs().max())
```

```{.python .input #batch-norm-group-normalization}
%%tab tensorflow
X = tf.random.normal((32, 8, 8, 16))  # Channels last, as Keras expects
gn = tf.keras.layers.GroupNormalization(groups=4, epsilon=1e-5)
Y = gn(X)
# Collect each (example, group) pair's numbers
G = tf.reshape(tf.transpose(Y, (0, 3, 1, 2)), (32, 4, -1))
(tf.reduce_max(tf.abs(tf.reduce_mean(G, axis=2))),
 tf.reduce_mean(tf.math.reduce_variance(G, axis=2)),
 tf.reduce_max(tf.abs(gn(X[:1]) - Y[:1])))
```

```{.python .input #batch-norm-group-normalization}
%%tab jax
X = jax.random.normal(d2l.get_key(), (32, 8, 8, 16))  # Channels last
gn = nnx.GroupNorm(16, num_groups=4, epsilon=1e-5,
                   rngs=nnx.Rngs(d2l.get_key()))
Y = gn(X)
# Collect each (example, group) pair's numbers
G = jnp.transpose(Y, (0, 3, 1, 2)).reshape(32, 4, -1)
(jnp.abs(G.mean(axis=2)).max(), G.var(axis=2).mean(),
 jnp.abs(gn(X[:1]) - Y[:1]).max())
```

正如所料，每一组都达到均值 0、方差 1，只差舍入；第一个样本的输出严格独立于批量里的其余样本。这种独立性要在准确率上付出代价吗？批量很大的时候，只有很小的一点：在 ImageNet 上，ResNet-50、每张 GPU 32 张图像，:citet:`wu2018groupnorm` 报告批量归一化的 top-1 错误率（top-1 error）为 23.6%，组归一化为 24.1%。然而一旦降到每张 GPU 2 张图像，批量归一化的错误率就飙到 34.7%，组归一化则稳在 24.1%——因此，对以很小的每 GPU 批量训练的检测和分割模型来说，组归一化成了标准选择。

### 无归一化器网络（Normalizer-Free Networks）

在激活上做归一化，并不是让深层卷积神经网络（convolutional neural network, CNN）里的信号尺度保持良好的唯一办法。*无归一化器（normalizer-free）*网络（NFNets） :cite:`brock2021nfnet` 一个归一化层都不用，就把深层的 ResNet 式架构训练到了 ImageNet 上的领先准确率（只比较那些仅用 ImageNet 训练的模型）。NFNets 并不归一化激活，而是直接标准化每个卷积核（kernel）的权重，使初始化（:numref:`subsec_he_init`）只在第 0 步建立的方差平衡在整个训练过程中一直保持，并配上相对于每个权重张量范数的自适应梯度裁剪（adaptive gradient clipping）。这里并不实现 NFNets，但它们的成功给出了很有启发的证据：信号尺度改由权重而不是激活来控制时，深层卷积网络照样能训练得一样好。这有力地支持了这样一个看法——尺度控制才是归一化层的核心职责。

## 小结

批量归一化用当前小批量的均值和方差，对稠密层的每个特征、或卷积层的每个通道做标准化，再接上可学习的尺度和偏移。它让前向信号和反向梯度保持恰当的尺度，并使被归一化的层不随权重范数改变，因此 LeNet 能在从 0.03 到 10 的峰值学习率上顺利训练（区间有 300 倍宽，而不用它时只有 3 倍），尽管它给深层网络带来的好处，完整的理论解释仍然没有定论。推理时，批量归一化改用已经冻结的、训练统计量的指数移动平均。因为跨样本的耦合在极小的批量上会失效，层归一化和组归一化严格在每个样本内部计算统计量，既去掉了对批量大小的敏感，也去掉了训练与测试两种模式的分裂。下一节里，我们把批量归一化与残差连接合在一起，把网络深度推进到一百层以上。

## 练习

1. **批量归一化之前的偏置。** `BNLeNet` 的四个被归一化的层在构造时没有偏置。由 :eqref:`eq_batchnorm` 说明：在批量归一化之前加上偏置 $\mathbf{b}$，既不改变训练模式的输出，也不改变权重的梯度，并且 $\partial L / \partial \mathbf{b} = \mathbf{0}$。这样的偏置在预测模式下会怎样？

1. [code] **学习率上限。** 在本节的扫描里，`BNLeNet` 在直到 10 的每一个峰值学习率上都能顺利训练。
    1. 把 `BNLeNet` 的扫描扩展到峰值学习率 30、100 和 300。训练在哪里崩溃？
    1. 输出线性层是唯一后面不接批量归一化的权重层。把输出层的学习率固定在 0.1，同时把被归一化各层的峰值学习率在 30、100 和 300 上扫描，检验是不是它决定了这个上限。
    1. 把 `CosineLeNet` 和 `BNLeNet` 里的 sigmoid 都换成 ReLU（使用 He 初始化（He initialization）），并重复学习率扫描。未归一化网络的可用区间如何改变，为什么？

1. [code] **运行平均与重新计算的统计量。** :eqref:`eq_bn_running` 里的衰减 $\rho$ 决定运行统计量是对最近多少个小批量取的平均。
    1. 对于 $\rho = 0.9$ 和 $\rho = 0.99$，一个小批量在运行均值里的权重，要经过多少步才会降到最新一个小批量的权重的 1% 以下？把两个时间跨度与 Fashion-MNIST 一轮的 469 步比较。
    1. 用恒定学习率 0.1 把 `BNLeNet` 训练 10 轮（`d2l.Classifier.configure_optimizers`）。每一轮之后把模型评估两次：一次在预测模式下使用它的运行平均，一次在权重冻结之后，用 100 个训练小批量重新计算一套新的统计量。把这两条验证曲线和余弦调度的曲线画在一起，并解释其间的差距。

1. [code] **小批量耦合。** 因为批量归一化会把一个小批量里的样本耦合在一起，请用三种方式在验证集（validation set）上评估训练好的 `BNLeNet`（先测预测模式，这样训练模式的那些遍才不会把运行统计量覆盖掉）：(i) 预测模式，(ii) 训练模式且验证批量大小为 128，(iii) 训练模式且验证批量大小为 2（或 1）。解释得到的三个准确率。

1. [code] **小批量训练：BatchNorm 对组归一化与层归一化。** ● 做一个 `BNLeNet` 的变体，在两个卷积层之后用组归一化（2 组）替换 `BatchNorm`，在两个隐藏稠密层之后用层归一化（:numref:`subsec_layer-normalization-in-bn`）。把 `BNLeNet` 和这个变体都在批量大小 4 和批量大小 128 下训练 2 轮。批量大小从 128 降到 4 时，每个模型的验证准确率如何变化，为什么？

1. [code] **批量归一化的反向传播。** ● 因为 :eqref:`eq_batchnorm` 里的 $\hat{\mu}_\mathcal{B}$ 和 $\hat{\sigma}^2_\mathcal{B}$ 依赖于小批量的每一个元素，批量归一化的反向传播把全部 $m$ 个样本耦合在一起。
    1. 手工推导标量损失 $L$ 关于一维批量归一化层每个输入 $x_i$ 的梯度 $\partial L / \partial x_i$，并由你的公式说明 $\sum_{i=1}^m \partial L / \partial x_i = 0$ 恒成立。
    1. 实现你的反向公式，并验证它与自动微分（automatic differentiation）在机器精度（machine precision）内一致。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/83)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/84)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/330)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18005)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.3]{.kicker}

归一化层（Normalization Layers）<br>**小批量上的标准化 · 尺度不变性与自稳定的学习率 · 训练模式与评估模式 · LayerNorm 与 GroupNorm**
:::
:::

::: {.slide title="未归一化的网络为什么学习率很脆弱（Why Unnormalized Networks Have Fragile Learning Rates）"}
[动机与尺度漂移]{.kicker}

::: {.cols .vc}
::: {.col}
- **Sigmoid 与 ReLU 的尺度漂移：** LeNet 在 $\eta = 0.1$ 时停滞（$\approx 60\%$），并且只在一条狭窄的 $3\times$ 区间里才能训练成功（$\eta_0 \in [1, 3]$）；NiN 和 GoogLeNet 在 $\eta_0 = 0.1$ 时发散。
- **初始化只在第 0 步成立：** 梯度步一开始更新权重，各层激活的尺度和梯度的尺度就会彼此漂开，除非主动做归一化。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-unnormalized-scale-drift
:::
:::
:::

::: {.slide title="批量归一化：在小批量上做标准化（Batch Normalization: Standardizing Over a Minibatch）"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{BN}(x_i) = \gamma \, \frac{x_i - \hat{\mu}_\mathcal{B}}{\sqrt{\hat{\sigma}^2_\mathcal{B} + \epsilon}} + \beta$$

- **小批量的矩（moment）：** $\hat{\mu}_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m x_i$，$\hat{\sigma}^2_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2$（$\epsilon = 10^{-5}$）。
- **用仿射把表示能力还回来（$\gamma, \beta$）：** 每个特征有可学习的尺度（初值 $1$）和偏移（初值 $0$），表达能力因此还在。
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-forward-pipeline
:::
:::
:::

::: {.slide title="具体的标准化，以及批量归一化之前的偏置为什么会消失（Concrete Standardization & Why Pre-BN Biases Vanish）"}
[对仿射偏移的不变性]{.kicker}

::: {.cols .vc}
::: {.col}
- **偏移与尺度上的不变：** $(2, 4, 6, 8)$、$(20, 40, 60, 80)$ 和 $(102, 104, 106, 108)$ 都会标准化成 $(-1.34, -0.45, 0.45, 1.34)$。
- **为什么在批量归一化之前设 `bias=False`：** 在 $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ 里，偏置 $b$ 把 $\hat{\mu}_\mathcal{B}$ 平移了 $+b$，并在 $x_i - \hat{\mu}_\mathcal{B}$ 里恰好抵消（$\partial L / \partial b = 0$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-bn-bias-cancellation
:::
:::
:::

::: {.slide title="尺度不变性与自稳定的学习率（Scale Invariance and Self-Stabilizing Learning Rates）"}
[优化理论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{BN}(a\mathbf{w}^\top \mathbf{h}_i) = \textrm{BN}(\mathbf{w}^\top \mathbf{h}_i) \implies \nabla_{\mathbf{w}} L(a\mathbf{w}) = \frac{1}{a} \nabla_{\mathbf{w}} L(\mathbf{w})$$

- **正交的梯度（$\mathbf{w}^\top \mathbf{g} = 0$）：** 由勾股定理（Pythagorean theorem），$\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$。
- **自稳定的学习率：** 很大的 $\eta$ 会让 $\|\mathbf{w}\|$ 变大，随后的梯度就自动按 $1/\|\mathbf{w}\|$ 被压小。
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-orthogonal-gradient
:::
:::
:::

::: {.slide title="全连接层与卷积层里的批量归一化（Batch Normalization in Dense vs. Convolutional Layers）"}
[空间等变性]{.kicker}

::: {.cols .vc}
::: {.col}
- **全连接层（$m \times d$）：** 沿轴 `0` 做池化（每个特征 $m$ 个样本，形状 $1 \times d$）。
- **卷积层（$m$ 个样本，$c$ 个通道，$p \times q$ 个像素）：** 在批量维和两个空间轴上做池化（每个通道 $m \cdot p \cdot q$ 个数，每个通道一个统计量），以保持空间上的平移等变性（LeNet 的 Conv1 里每个通道 $100{,}352$ 个数）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-bn-dense-vs-conv
:::
:::
:::

::: {.slide title="训练模式与预测模式，以及运行平均（Training Mode vs. Prediction Mode & Running Averages）"}
[两种执行模式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\mu} \leftarrow \rho\,\hat{\mu} + (1 - \rho)\,\hat{\mu}_\mathcal{B}, \qquad \hat{\sigma}^2 \leftarrow \rho\,\hat{\sigma}^2 + (1 - \rho)\,\hat{\sigma}^2_\mathcal{B}$$

- **训练与评估分开：** 训练使用当场的小批量统计量 $(\hat{\mu}_\mathcal{B}, \hat{\sigma}^2_\mathcal{B})$，并更新运行中的缓冲区；评估则冻结 $(\hat{\mu}, \hat{\sigma}^2)$，以便在 $N=1$ 时给出确定的分数。
- **陷阱：** 框架里的 BatchNorm 层把混合权重叫做 `momentum`，但有的把它定义成 $1-\rho$（例如 $0.1$），有的定义成 $\rho$（例如 $0.9$）。因此只要默认值不同，我们就显式传入数值。
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-train-vs-eval-mode
:::
:::
:::

::: {.slide title="从零实现批量归一化（Implementing Batch Normalization from Scratch）"}
[从零实现]{.kicker}

我们的 `batch_norm` 函数按 `training` 分支：全连接层沿轴 `0` 做池化，卷积层沿轴 `(0, 2, 3)` 做池化（通道在后（channels-last）时则为 `(0, 1, 2)`）：

@batch-norm-implementation-from-scratch-1
:::

::: {.slide title="实现有状态的 BatchNorm 层（Implementing the Stateful BatchNorm Layer）"}
[可训练参数与运行缓冲区]{.kicker}

`BatchNorm` 把可学习的 `gamma`、`beta` 和运行缓冲区 `moving_mean`、`moving_var` 分开：

@batch-norm-implementation-from-scratch-2
:::

::: {.slide title="对照框架自带的层做核验（Verifying Against the Framework's Built-In Layer）"}
[数值核验]{.kicker}

::: {.cols .vc}
::: {.col}
@batch-norm-implementation-from-scratch-3
:::

::: {.col .fig}
@fig:ch07-mcnn-bn-distribution-shift
:::
:::
:::

::: {.slide title="给 LeNet 加上批量归一化（Adding Batch Normalization to LeNet (BNLeNet)）"}
[简洁实现]{.kicker}

在 LeNet 的四个隐藏 sigmoid 之前加上 BatchNorm，只在 $61{,}706$ 个参数之上增加 $226$ 个：

@batch-norm-concise-implementation-1
:::

::: {.slide title="为什么余弦衰减能稳住运行统计量（Why Cosine Decay Stabilizes Running Statistics）"}
[调度与运行统计量的相互作用]{.kicker}

在峰值学习率 $\eta_0 = 0.1$ 下把 `CosineLeNet` 和 `BNLeNet` 比 10 轮，既能看到收敛更快，也能看到为什么学习率衰减对批量归一化是必要的：

::: {.cols .vc}
::: {.col}
- **在 $\eta_0 = 0.1$ 下马上就开始收敛：** 普通 LeNet 会在随机水平（10%）上停滞好几轮，结束时接近 $\approx 60\%$，而 `BNLeNet` 在第 1 轮就超过 $70\%$，并达到 **$\approx 88\%$**。
- **去掉运行统计量的滞后：** 在恒定的 $\eta = 0.1$ 下，权重一直在跳，运行平均却滞后约 $\sim 10$ 步，验证准确率会出现 10 个百分点的下跌。把 $\eta_t$ 退火到 0，权重才能安定，$(\hat{\mu}, \hat{\sigma}^2)$ 于是锁定到最终的网络。
:::

::: {.col .fig}
@!batch-norm-lenet-with-batch-normalization-5
:::
:::
:::

::: {.slide title="300 倍宽的可用学习率区间（A 300-Fold Usable Learning-Rate Band）"}
[尺度不变性的实证]{.kicker}

把峰值学习率 $\eta_0 \in \{0.03, 0.1, 0.3, 1, 3, 10\}$ 做 10 轮的扫描，证实了自稳定的尺度不变性这一预测：

::: {.cols .vc}
::: {.col}
- **未归一化的 LeNet（$3\times$ 区间）：** 只在 $\eta_0 \in [1, 3]$ 附近的窄窗口里成功（$84\text{--}87\%$）；低于 $1$ 时梯度太弱，到 $10$ 时运行变得不稳定，或者停滞在随机水平。
- **归一化后的 `BNLeNet`（$300\times$ 区间）：** 从 $0.03$ 到 $10$ 的**每一个**峰值学习率都超过 $\approx 85\%$，在 $\eta_0 \ge 1$ 时达到 $\approx 91\%$（再往上会碰到上限，只是因为最后的线性输出层没有归一化）。
:::

::: {.col .fig}
@!batch-norm-lenet-with-batch-normalization-7
:::
:::
:::

::: {.slide title="批量统计量何时失效：小批量与序列（When Batch Stats Fail: Small Batches & Sequences）"}
[小批量耦合的限度]{.kicker}

::: {.cols .vc}
::: {.col}
- **微批量（micro-batch）崩溃（$m \le 2$）：** 全连接层在 $m=1$ 时，$x_1 = \hat{\mu}_\mathcal{B} \implies \textrm{BN}(x_1) \equiv \beta$（梯度为零）。ImageNet 上每张 GPU 2 张图像时，带 BatchNorm 的 ResNet-50 错误率从 $23.6\%$ 升到 **$34.7\%$**。
- **训练–测试漂移与序列：** 跨域微调时运行统计量会漂移，而因果（causal）的自回归（autoregressive）序列（sequence）不能跨词元或跨样本做池化。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-bn-small-batch-collapse
:::
:::
:::

::: {.slide title="层归一化、组归一化与实例归一化（Layer, Group, and Instance Normalization）"}
[单样本的归一化器]{.kicker}

每一种替代的归一化器都使用完全相同的公式 $\gamma (x - \hat{\mu})/\sqrt{\hat{\sigma}^2 + \epsilon} + \beta$，但 $(\hat{\mu}, \hat{\sigma}^2)$ *严格在每一个单独的样本内部*计算（$N$ 轴不做池化）：

::: {.cols .vc}
::: {.col}
- **层归一化（LN）：** 在一个样本内部、跨全部通道或特征做归一化（在 Transformer 和 ConvNeXt 里，是在每个词元或像素位置上跨 $C$ 个通道）。
- **组归一化（GN）：** 把 $C$ 个通道分成 $G$ 组（通常 $G=32$），对每个样本在 $(C/G) \times H \times W$ 上做池化。
- **实例归一化（IN）：** $G = C$ 这一端，对每一张单独的 $(N, C)$ 空间图在 $H \times W$ 上做归一化。
:::

::: {.col .fig}
![](../img/arch-norm-axes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="每张 GPU 两张图像时，组归一化依然稳住（Group Normalization Holds Steady at 2 Images per GPU）"}
[与批量大小无关]{.kicker}

在代码里和在 ImageNet 上核验 `GroupNorm`，可以看出为什么单样本的归一化器不需要运行平均，也从不因为批量变小而变差：

::: {.cols .vc}
::: {.col}
- **严格的单样本不变性：** 计算 `gn(X[:1])` 得到的张量与 `gn(X)[:1]` 完全相同（训练和评估没有分裂）。
- **ResNet-50 在 ImageNet 上的 top-1 错误率（Wu 与 He，2018）：**
  - **每张 GPU 32 张图像：** BatchNorm $23.6\%$，组归一化 $24.1\%$（BatchNorm 的小批量噪声占了 $0.5\%$ 的优势）。
  - **每张 GPU 2 张图像：** BatchNorm 升到 **$34.7\%$**，组归一化则保持 **$24.1\%$** 不变。
:::

::: {.col .fig}
@batch-norm-group-normalization
:::
:::
:::

::: {.slide title="无归一化器网络与直接的权重缩放（Normalizer-Free Networks & Direct Weight Scaling）"}
[另一种尺度控制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{W}_{o,i,k} = \gamma \cdot \frac{W_{o,i,k} - \mu_{W_o}}{\sqrt{N_{\text{in}}}\,\sigma_{W_o} + \epsilon}$$

- **NFNets（Brock 等人，2021）：** 直接标准化滤波器（filter）的权重，并施加自适应梯度裁剪（$\|\mathbf{G}_l\|_F / \|\mathbf{W}_l\|_F \le \lambda$）。
- **要点：** 这证实，让信号尺度在深度上保持住，才是归一化的核心作用。
:::

::: {.col .fig}
@fig:ch07-mcnn-nfnet-weight-std
:::
:::
:::

::: {.slide title="概念检查：归一化的轴、缓冲区与评估中的错误（Concept Check: Normalization Axes, Buffers & Eval Bugs）"}
[概念检查]{.kicker}

请解答下面三个具体的归一化问题：

1. **每个均值平均了多少元素：** 一个卷积层有 $N = 16$ 个样本，$C = 64$ 个通道，空间位置 $H \times W = 32 \times 32$。计算单个均值 $\hat{\mu}$ 时，(a) 二维批量归一化、(b) 组归一化（$G = 16$）、(c) 逐像素的通道层归一化（如 ConvNeXt）各自平均多少个标量激活？
2. **可训练参数与缓冲区：** 一个 64 通道的二维批量归一化层，会增加多少可训练参数，多少不可训练的运行缓冲区？
3. **$N=1$ 时的训练模式：** 如果不小心在训练模式下、用批量大小 $N=1$ 去评估一个做了一维稠密批量归一化的网络，会发生什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **(a) 批量归一化：** 在 $(N, H, W)$ 上做池化 $\implies 16 \cdot 32 \cdot 32 = 16{,}384$ 个元素。**(b) 组归一化（$G=16$）：** 在 $(C/G, H, W) = (4, 32, 32)$ 上做池化 $\implies 4{,}096$ 个元素。**(c) 逐像素的层归一化：** 在 $C$ 上做池化 $\implies 64$ 个元素。
2. **128 个可训练参数**（$\gamma, \beta \in \mathbb{R}^{64}$）和 **128 个不可训练的缓冲区**（`moving_mean`、`moving_var` $\in \mathbb{R}^{64}$）。
3. 每个特征都等于它自己的均值（$x_1 - \hat{\mu}_\mathcal{B} = 0$），因此每一个被归一化的层都不管输入图像是什么，都输出常数 $\beta$（或者抛出框架的 `ValueError`）。
:::
:::

::: {.slide title="小结：归一化层的要点（Summary: Key Takeaways on Normalization Layers）"}
[小结]{.kicker}

::: {.cols .vc}
::: {.col}
- **BatchNorm（BN）：** 对每个通道 $C$ 在 $(N, H, W)$ 上做池化；评估时使用运行统计量 $(\hat{\mu}, \hat{\sigma}^2)$，并可折进卷积权重（$N \ge 16$）。
- **GroupNorm（GN，$G=32$）：** 对每个样本 $N$ 在 $(C/G, H, W)$ 上做池化；与批量大小无关，用于检测和分割（$N=1\text{--}2$）。
- **逐像素的层归一化与实例归一化：** 层归一化对每个词元或像素在 $(C,)$ 上做池化（视觉 Transformer（Vision Transformer, ViT）、ConvNeXt）；实例归一化对每个通道在 $(H, W)$ 上做池化（风格迁移（style transfer））。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-normalizer-decision-tree
:::
:::
:::
