```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 自定义层与函数（Custom Layers and Functions）
:label:`sec_custom_layer`

深度学习（deep learning）框架（framework）自带的库，覆盖的是昨天人人都需要的那些标准层（layer）：线性投影（linear projection）、激活函数（activation function）和暂退法（dropout）。然而研究走得比发布周期更快，一个新提出的层可能要过上好几年才会出现在官方库里。*均方根归一化*（root mean square normalization, RMSNorm）就是一例。这种归一化（normalization）层把每个激活（activation）向量重缩放到单位均方根幅度；它于 2019 年发表 :cite:`Zhang.Sennrich.2019`，却花了数年才进入标准的层库。在那之前，凡是想用均方根归一化的代码库，要么自己动手实现，要么引入一个第三方版本。我们写的自定义层若要表现得像一等的内置层，就必须无缝接入框架：它的参数（parameter）必须能到达优化器（optimizer），它的状态（state）必须能序列化进检查点（checkpoint）并迁移到图形处理器（graphics processing unit, GPU）上，而且它必须能和内置层一起放进顺序（sequential）容器与自定义容器。

有时障碍根本不在前向运算，而在它的导数（derivative）。为了把一个 80 亿参数的模型（:numref:`sec_model_construction`）塞进紧缺的内存（memory），实践者常常把权重（weight）量化（quantization）成 4 位整数，把存储量砍到只有 4 GB，即 16 位浮点（floating point）的四分之一。量化一个已经训练完成的模型并不需要梯度（gradient）。在前向传播（forward pass）中*训练*（training）量化后的权重则需要梯度，而舍入（rounding）挡在那里：它几乎处处导数为零，于是任何在前向传播内部被量化的权重都收到零梯度，学习就此停止。

本节同时构造这两类扩展。框架的每一种操作，无论是优化（optimization）、保存检查点，还是设备（device）迁移，都会遍历模块（module）树中已经注册的状态（:numref:`sec_model_construction`）。因此，只要子类化基模块并注册我们的张量（tensor），自定义层就会自动参与这些操作。我们依次做四个具体例子：一个无状态（stateless）的层，一个带可学习参数的 `RMSNorm`，一个持有固定、不可训练缓冲（buffer）的随机特征（random features）层，以及一种自定义的反向传播（backward pass），也就是*直通估计器*（straight-through estimator, STE），让梯度穿过舍入。

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #custom-layers-custom-layers-and-functions}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #custom-layers-custom-layers-and-functions-1}
%%tab mxnet
import os
import tempfile
```

```{.python .input #custom-layers-custom-layers-and-functions-1}
%%tab jax
from flax import serialization
from jax.test_util import check_grads
```

## 无参数的层（Layers without Parameters）

我们从尽可能简单的自定义层开始：它完全不持有状态。`CenteredLayer` 从输入张量中减去全局均值（mean）。要构造它，我们子类化框架的基模块，并且只实现前向传播。

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab mxnet
class CenteredLayer(nn.Block):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()
```

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab pytorch
class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X):
        return X - X.mean()
```

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab tensorflow
class CenteredLayer(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()

    def call(self, X):
        return X - tf.reduce_mean(X)
```

```{.python .input #custom-layers-layers-without-parameters-1}
%%tab jax
class CenteredLayer(nnx.Module):
    def __call__(self, X):
        return X - X.mean()
```

向量 `[1, 2, 3, 4, 5]` 的均值为 3，因此 `CenteredLayer` 把它平移到从 $-2$ 到 $2$：

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab mxnet
layer = CenteredLayer()
layer(mnp.array([1.0, 2, 3, 4, 5]))
```

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab pytorch
layer = CenteredLayer()
layer(torch.tensor([1.0, 2, 3, 4, 5]))
```

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab tensorflow
layer = CenteredLayer()
layer(tf.constant([1.0, 2, 3, 4, 5]))
```

```{.python .input #custom-layers-layers-without-parameters-2}
%%tab jax
layer = CenteredLayer()
layer(jnp.array([1.0, 2, 3, 4, 5]))
```

因为 `CenteredLayer` 与内置层共享完全相同的模块接口（interface），我们可以把它直接放进顺序容器，接在一个线性层之后，用来居中该层的输出。所得的均值应当消失；在浮点算术里，看到 $10^{-8}$ 左右或更小的微小残差（residual），是寻常的舍入误差，而不是缺陷。

:begin_tab:`mxnet`
旁边的 `Dense` 层带有参数，因此容器在第一次调用之前需要 `initialize()`。
:end_tab:

:begin_tab:`jax`
NNX 在构造函数里创建 `Linear` 的参数，因此我们在那里同时给出两个宽度。
:end_tab:

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(128, in_units=8), CenteredLayer())
net.initialize()
Y = net(mnp.random.uniform(size=(4, 8)))
Y.mean()
```

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab pytorch
net = nn.Sequential(nn.Linear(8, 128), CenteredLayer())
Y = net(torch.rand(4, 8))
Y.mean()
```

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(128), CenteredLayer()])
Y = net(tf.random.uniform((4, 8)))
tf.reduce_mean(Y)
```

```{.python .input #custom-layers-layers-without-parameters-3}
%%tab jax
net = nnx.Sequential(nnx.Linear(8, 128, rngs=nnx.Rngs(d2l.get_key())),
                     CenteredLayer())
Y = net(jax.random.uniform(d2l.get_key(), (4, 8)))
Y.mean()
```

## 带参数的层（Layers with Parameters）

在 :numref:`sec_numerical_stability` 中，我们看到激活的尺度（scale）会随深度漂移，具体取决于各层的权重。*归一化层*把每个激活向量重缩放到受控的幅度，并交给网络一个可学习的尺度参数去调节它，从而去掉这种敏感性。我们从 :numref:`sec_batch_norm` 起深入讨论这一族；这里实现其中最干净的成员，*均方根归一化*。

### 均方根归一化（RMSNorm）

给定输入向量 $\mathbf{x} \in \mathbb{R}^d$，其均方根为 $\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$。均方根归一化先把 $\mathbf{x}$ 除以它的均方根，再逐元（elementwise）乘上一个可学习的*增益*（gain）向量 $\mathbf{g} \in \mathbb{R}^d$：

$$
\textrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}.
$$

一个很小的常数 $\epsilon$（例如 $10^{-6}$）用来防止除以零。当 $\mathbf{g}$ 初始化为 $\mathbf{1}$ 时，无论输入的尺度如何，输出的均方根都接近 1。例如，对 $\mathbf{x} = (3, 4)$，均方是 $(9 + 16)/2 = 12.5$，均方根是 $3.536$，得到 $(0.849, 1.131)$；把输入重缩放到 $(300, 400)$，得到的输出完全相同。从几何上看（:numref:`fig_bg_rmsnorm`），均方根归一化保持 $\mathbf{x}$ 的方向，同时把它投影到半径为 $\sqrt{d}$ 的球面上，随后 $\mathbf{g}$ 再拉伸各个坐标轴。

![二维情形下的均方根归一化。左图：增益为 1 时，每个输入（蓝色）都沿着从原点出发的射线，移动到半径为 $\sqrt{2}$ 的圆上（橙色）；同一条射线上、长度分别为 0.6 与 2.9 的两个输入落到同一点。右图：增益 $\mathbf{g} = (1.5, 0.5)$ 把这个圆拉伸成半轴分别为 $1.5\sqrt{2}$ 与 $0.5\sqrt{2}$ 的椭圆。](../img/bg-rmsnorm.svg)
:label:`fig_bg_rmsnorm`

均方根归一化精简了*层归一化*（layer normalization, LayerNorm） :cite:`Ba.Kiros.Hinton.2016`。层归一化还会减去每个样例（example）的均值（就像逐行做一次 `CenteredLayer`），并在重缩放之后加上一个可学习的偏置（bias）。Zhang 与 Sennrich 表明，去掉均值中心化很少损害性能，同时减少了计算，因此许多现代语言模型（language model），包括 Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024`（:numref:`sec_model_construction`），通篇采用均方根归一化。

因为 $\mathbf{g}$ 必须接受训练，这一层把它注册为参数（:numref:`sec_parameters`）；实现的其余部分直接照着公式来写。

:begin_tab:`mxnet`
在 Gluon 里，把一个 `gluon.Parameter` 赋给属性就会注册它。参数在声明时带有名称、形状（shape）和初始化器（initializer）；它的数组在 `initialize()` 运行时创建，前向传播再用 `data(X.device)` 取出输入所在设备上的那一份。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，把包在 `nn.Parameter` 中的张量赋给属性就会注册它。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 里，`add_weight` 创建并注册一个变量（variable）。我们在方法 `build` 中调用它；该方法在第一次调用、输入形状已知之后才运行，因此我们的层不必事先被告知宽度。
:end_tab:

:begin_tab:`jax`
在 NNX 里，把包在 `nnx.Param` 中的数组赋给属性，就使它成为该模块的一个参数。
:end_tab:

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab mxnet
class RMSNorm(nn.Block):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain = gluon.Parameter('gain', shape=(d,), init=init.One())
        self.eps = eps

    def forward(self, X):
        rms = mnp.sqrt((X ** 2).mean(-1, keepdims=True) + self.eps)
        return self.gain.data(X.device) * X / rms
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab pytorch
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, X):
        rms = X.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return self.gain * X / rms
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab tensorflow
class RMSNorm(tf.keras.layers.Layer):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def build(self, X_shape):
        self.gain = self.add_weight(name='gain', shape=[X_shape[-1]],
                                    initializer='ones')

    def call(self, X):
        rms = tf.sqrt(
            tf.reduce_mean(X ** 2, axis=-1, keepdims=True) + self.eps)
        return self.gain * X / rms
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-1}
%%tab jax
class RMSNorm(nnx.Module):
    def __init__(self, d, eps=1e-6):
        self.gain = nnx.Param(jnp.ones(d))
        self.eps = eps

    def __call__(self, X):
        rms = jnp.sqrt((X ** 2).mean(-1, keepdims=True) + self.eps)
        return self.gain * X / rms
```

我们在 $(3, 4)$ 上，以及在放大 100 倍后的向量 $(300, 400)$ 上测试 `RMSNorm`；两行都应当映射到 $(0.849, 1.131)$：

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab mxnet
norm = RMSNorm(2)
norm.initialize()
norm(mnp.array([[3.0, 4.0], [300.0, 400.0]]))
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab pytorch
norm = RMSNorm(2)
norm(torch.tensor([[3.0, 4.0], [300.0, 400.0]]))
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab tensorflow
norm = RMSNorm()
norm(tf.constant([[3.0, 4.0], [300.0, 400.0]]))
```

```{.python .input #custom-layers-layers-with-parameters-rmsnorm-2}
%%tab jax
norm = RMSNorm(2)
norm(jnp.array([[3.0, 4.0], [300.0, 400.0]]))
```

### 注册（Registration）

为什么要把均方根归一化包进一个模块子类，而不是拿着单独的增益张量去调用一个普通函数？因为模块注册会自动赋予自定义层内置层的全部四项能力：优化器能够发现参数、在容器中具备可组合性（composability）、检查点能够序列化，以及能够在设备之间迁移（:numref:`sec_model_construction`、:numref:`sec_parameters`）。我们做一次端到端（end-to-end）的验证：把 `RMSNorm` 夹在两个线性层之间，走一步梯度，让增益离开全为 1 的初值，再把完整状态复制进一个重新初始化的克隆。此后两个模型应当给出相同的输出（:numref:`sec_read_write` 把这一点扩展到磁盘上的检查点）。

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(8, in_units=20), RMSNorm(8), nn.Dense(2, in_units=8))
net.initialize()
X = mnp.random.randn(4, 20)
trainer = gluon.Trainer(net.collect_params(), 'sgd', {'learning_rate': 0.1})
with autograd.record():
    loss = (net(X) ** 2).sum()
loss.backward()
trainer.step(1)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, 'net.params')
    net.save_parameters(path)
    clone = nn.Sequential()
    clone.add(nn.Dense(8, in_units=20), RMSNorm(8), nn.Dense(2, in_units=8))
    clone.load_parameters(path)
net[1].gain.data(), bool((net(X) == clone(X)).all())
```

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab pytorch
net = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
X = torch.randn(4, 20)
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
net(X).pow(2).sum().backward()
optimizer.step()
clone = nn.Sequential(nn.Linear(20, 8), RMSNorm(8), nn.Linear(8, 2))
clone.load_state_dict(net.state_dict())
net[1].gain.data, torch.equal(net(X), clone(X))
```

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(8), RMSNorm(),
                           tf.keras.layers.Dense(2)])
X = tf.random.normal((4, 20))
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(net(X) ** 2)
grads = tape.gradient(loss, net.trainable_variables)
tf.keras.optimizers.SGD(0.1).apply_gradients(
    zip(grads, net.trainable_variables))
clone = tf.keras.Sequential([tf.keras.layers.Dense(8), RMSNorm(),
                             tf.keras.layers.Dense(2)])
clone(X)  # A first call builds the clone so its weights exist
clone.set_weights(net.get_weights())
net.layers[1].gain.numpy(), bool(tf.reduce_all(net(X) == clone(X)))
```

```{.python .input #custom-layers-the-composability-guarantee-3}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 8, rngs=rngs), RMSNorm(8),
                     nnx.Linear(8, 2, rngs=rngs))
X = jax.random.normal(d2l.get_key(), (4, 20))
optimizer = nnx.Optimizer(net, optax.sgd(0.1), wrt=nnx.Param)
optimizer.update(net, nnx.grad(lambda net: (net(X) ** 2).sum())(net))
raw = serialization.to_bytes(nnx.to_pure_dict(nnx.state(net)))
clone = nnx.Sequential(nnx.Linear(20, 8, rngs=rngs), RMSNorm(8),
                       nnx.Linear(8, 2, rngs=rngs))
state = nnx.state(clone)
nnx.replace_by_pure_dict(
    state, serialization.from_bytes(nnx.to_pure_dict(state), raw))
nnx.update(clone, state)
net.layers[1].gain[...], bool(jnp.array_equal(net(X), clone(X)))
```

果然，增益从全 1 被更新开去，克隆与训练后的模型逐位一致，而 `RMSNorm` 内部除了注册 `self.gain` 之外，没有任何样板代码。

### 与框架实现的比较（Comparison with Framework Implementations）

通过这些集成检查，只说明我们的层正确地接进了框架，并不说明它的数学没有缺陷。只要库里有对应的原生实现，就用非平凡的权重把自定义实现和它对一下，这能立刻给出一次数值上的健全性检查（sanity check）。

:begin_tab:`mxnet`
Gluon 提供 `nn.LayerNorm`，但没有内置的均方根归一化，因此应当使用我们自定义的 `RMSNorm`。
:end_tab:

:begin_tab:`pytorch`
我们在自定义的 `RMSNorm` 和原生的 `nn.RMSNorm` 上都设置一个非平凡的增益（`linspace(0.5, 1.5, 8)`），并验证它们的输出一致：
:end_tab:

:begin_tab:`tensorflow`
我们在自定义的 `RMSNorm` 和原生的 `tf.keras.layers.RMSNormalization` 上都设置一个非平凡的增益（`linspace(0.5, 1.5, 8)`），并验证它们的输出一致：
:end_tab:

:begin_tab:`jax`
我们在自定义的 `RMSNorm` 和原生的 `nnx.RMSNorm` 上都设置一个非平凡的增益（`linspace(0.5, 1.5, 8)`），并验证它们的输出一致：
:end_tab:
```{.python .input #custom-layers-checking-against-the-built-in}
%%tab pytorch
ours, native = RMSNorm(8), nn.RMSNorm(8, eps=1e-6)
with torch.no_grad():
    ours.gain.copy_(torch.linspace(0.5, 1.5, 8))
    native.weight.copy_(ours.gain)
X = torch.randn(16, 8)
torch.allclose(ours(X), native(X))
```

```{.python .input #custom-layers-checking-against-the-built-in}
%%tab tensorflow
ours, native = RMSNorm(), tf.keras.layers.RMSNormalization(epsilon=1e-6)
X = tf.random.normal((16, 8))
ours(X)  # Build both so the weights exist
native.build(X.shape)
ours.gain.assign(tf.linspace(0.5, 1.5, 8))
native.set_weights(ours.get_weights())
bool(tf.experimental.numpy.allclose(ours(X), native(X)))
```

```{.python .input #custom-layers-checking-against-the-built-in}
%%tab jax
ours = RMSNorm(8)
native = nnx.RMSNorm(8, epsilon=1e-6, rngs=nnx.Rngs(d2l.get_key()))
gain = jnp.linspace(0.5, 1.5, 8)
X = jax.random.normal(d2l.get_key(), (16, 8))
ours.gain[...] = gain
native.scale[...] = gain
bool(jnp.allclose(ours(X), native(X)))
```

只要内置库里的层符合你的规格，生产代码里就优先用它，既便于维护，又能得到融合计算核（fused kernel）的速度；库里没有的新运算或改动，再写成自定义层。

## 带固定状态的层（Layers with Fixed State）

有些层依赖这样的数组：它们既不靠梯度下降（gradient descent）来学习，也不在每次调用时从头重算。它们在构造时生成一次，并且必须在模型的整个生命期内保持固定。一个经典例子是*随机特征*层 :cite:`Rahimi.Recht.2007`。它把小批量（minibatch）$\mathbf{X}$ 用一个固定的标准正态（standard normal）矩阵 $\mathbf{W} \in \mathbb{R}^{d \times D}$ 做投影，再加上从 $[0, 2\pi]$ 上均匀抽取的随机相位 $\mathbf{b} \in \mathbb{R}^D$，然后逐元取余弦：

$$\mathbf{Z} = \sqrt{2/D}\, \cos(\mathbf{X}\mathbf{W} + \mathbf{b}).$$

$\mathbf{Z}$ 的每一行给出 $D$ 个固定的非线性（nonlinear）特征。值得注意的是，即便从不更新 $\mathbf{W}$ 或 $\mathbf{b}$，只要在上面放一个可训练的线性层，就能逼近很丰富的非线性函数。

正如 `Standardizer` 中的运行统计量（running statistics）（:numref:`subsec_params_buffers`）那样，$\mathbf{W}$ 与 $\mathbf{b}$ 在优化期间必须保持固定，却又要随模型一起进入检查点，并在设备之间迁移。因此我们把它们注册为缓冲：
```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab mxnet
class RandomFeatures(nn.Block):
    def __init__(self, d, num_features):
        super().__init__()
        self.W = gluon.Constant(mnp.random.normal(size=(d, num_features)))
        self.b = gluon.Constant(
            2 * math.pi * mnp.random.uniform(size=num_features))

    def forward(self, X):
        W, b = self.W.data(X.device), self.b.data(X.device)
        return math.sqrt(2 / b.shape[0]) * mnp.cos(X @ W + b)
```

```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab pytorch
class RandomFeatures(nn.Module):
    def __init__(self, d, num_features):
        super().__init__()
        self.register_buffer('W', torch.randn(d, num_features))
        self.register_buffer('b', 2 * torch.pi * torch.rand(num_features))

    def forward(self, X):
        return (2 / self.b.numel()) ** 0.5 * torch.cos(X @ self.W + self.b)
```

```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab tensorflow
class RandomFeatures(tf.keras.layers.Layer):
    def __init__(self, d, num_features):
        super().__init__()
        normal = tf.keras.initializers.RandomNormal(stddev=1.0)
        uniform = tf.keras.initializers.RandomUniform(0, 2 * math.pi)
        self.W = self.add_weight(name='W', shape=(d, num_features),
                                 initializer=normal, trainable=False)
        self.b = self.add_weight(name='b', shape=(num_features,),
                                 initializer=uniform, trainable=False)

    def call(self, X):
        return math.sqrt(2 / self.b.shape[0]) * tf.cos(X @ self.W + self.b)
```

```{.python .input #custom-layers-precomputed-state-buffers-1}
%%tab jax
class Buffer(nnx.Variable):
    pass

class RandomFeatures(nnx.Module):
    def __init__(self, d, num_features, *, rngs):
        self.W = Buffer(jax.random.normal(rngs.params(), (d, num_features)))
        self.b = Buffer(
            2 * jnp.pi * jax.random.uniform(rngs.params(), (num_features,)))

    def __call__(self, X):
        return jnp.sqrt(2 / self.b.shape[0]) * jnp.cos(X @ self.W + self.b)
```

现在让 `RandomFeatures` 真正去拟合一个函数：在 $[-2, 2]$ 上等间距取 100 个点，拟合 $y = \sin(3x)$，用 500 个随机特征送进一个线性层，并用 Adam 训练。因为 $\mathbf{W}$ 与 $\mathbf{b}$ 注册成了缓冲而不是参数，把整个模型交给优化器时，更新的只有线性头（linear head）：

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab mxnet
x = mnp.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), mnp.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

net = nn.Sequential()
net.add(RandomFeatures(1, 500), nn.Dense(1, in_units=500))
net.initialize()
trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': 0.05})
for _ in range(500):
    with autograd.record():
        loss = mse(net, X, y)
    loss.backward()
    trainer.step(1)
print(f'mean squared error {float(mse(net, X, y)):.2g}')
d2l.plot(x.asnumpy(), [y.asnumpy(), net(X)[:, 0].asnumpy()], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab pytorch
x = torch.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), torch.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

net = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
for _ in range(500):
    optimizer.zero_grad()
    mse(net, X, y).backward()
    optimizer.step()
print(f'mean squared error {mse(net, X, y):.2g}')
d2l.plot(x, [y, net(X)[:, 0].detach()], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab tensorflow
x = tf.linspace(-2.0, 2.0, 100)
X, y = tf.reshape(x, (-1, 1)), tf.sin(3 * x)

def mse(net, X, y):
    return tf.reduce_mean((net(X)[:, 0] - y) ** 2)

net = tf.keras.Sequential([RandomFeatures(1, 500), tf.keras.layers.Dense(1)])
optimizer = tf.keras.optimizers.Adam(0.05)
for _ in range(500):
    with tf.GradientTape() as tape:
        loss = mse(net, X, y)
    grads = tape.gradient(loss, net.trainable_variables)
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
print(f'mean squared error {float(mse(net, X, y)):.2g}')
d2l.plot(x, [y, net(X)[:, 0]], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

```{.python .input #custom-layers-layers-with-fixed-state-1}
%%tab jax
x = jnp.linspace(-2, 2, 100)
X, y = x.reshape(-1, 1), jnp.sin(3 * x)

def mse(net, X, y):
    return ((net(X)[:, 0] - y) ** 2).mean()

@nnx.jit
def train_step(net, optimizer, X, y):
    optimizer.update(net, nnx.grad(mse)(net, X, y))

rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(RandomFeatures(1, 500, rngs=rngs),
                     nnx.Linear(500, 1, rngs=rngs))
optimizer = nnx.Optimizer(net, optax.adam(0.05), wrt=nnx.Param)
for _ in range(500):
    train_step(net, optimizer, X, y)
print(f'mean squared error {mse(net, X, y):.2g}')
d2l.plot(x, [y, net(X)[:, 0]], 'x', 'y',
         legend=['sin(3x)', 'fit'], figsize=(4.5, 2.5))
```

学到的组合紧贴着 $\sin(3x)$，把均方误差（mean squared error）压到 0.01 以下（恒等于零的基线（baseline）则是 0.5）。

现在看另一种情形：检查点如果只保存训练好的线性头，重新实例化的模型会抽到完全不同的 $\mathbf{W}$ 与 $\mathbf{b}$，送给线性层的是它从未见过的特征。下面比较只恢复线性头，以及恢复包含缓冲在内的完整状态：

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab mxnet
fresh = nn.Sequential()
fresh.add(RandomFeatures(1, 500), nn.Dense(1, in_units=500))
fresh.initialize()
with tempfile.TemporaryDirectory() as tmp:
    net[1].save_parameters(os.path.join(tmp, 'linear.params'))
    net.save_parameters(os.path.join(tmp, 'net.params'))
    fresh[1].load_parameters(os.path.join(tmp, 'linear.params'))
    print(f'linear layer only: mean squared error '
          f'{float(mse(fresh, X, y)):.2g}')
    fresh.load_parameters(os.path.join(tmp, 'net.params'))
    print(f'full state:        mean squared error '
          f'{float(mse(fresh, X, y)):.2g}')
```

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab pytorch
fresh = nn.Sequential(RandomFeatures(1, 500), nn.Linear(500, 1))
fresh[1].load_state_dict(net[1].state_dict())
print(f'linear layer only: mean squared error {mse(fresh, X, y):.2g}')
fresh.load_state_dict(net.state_dict())
print(f'full state:        mean squared error {mse(fresh, X, y):.2g}')
```

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab tensorflow
fresh = tf.keras.Sequential([RandomFeatures(1, 500),
                             tf.keras.layers.Dense(1)])
fresh(X)  # A first call builds the linear layer so its weights exist
fresh.layers[1].set_weights(net.layers[1].get_weights())
print(f'linear layer only: mean squared error '
      f'{float(mse(fresh, X, y)):.2g}')
fresh.set_weights(net.get_weights())
print(f'full state:        mean squared error '
      f'{float(mse(fresh, X, y)):.2g}')
```

```{.python .input #custom-layers-precomputed-state-buffers-2}
%%tab jax
fresh = nnx.Sequential(RandomFeatures(1, 500, rngs=rngs),
                       nnx.Linear(500, 1, rngs=rngs))
nnx.update(fresh.layers[1], nnx.state(net.layers[1]))
print(f'linear layer only: mean squared error {mse(fresh, X, y):.2g}')
nnx.update(fresh, nnx.state(net))
print(f'full state:        mean squared error {mse(fresh, X, y):.2g}')
```

只加载线性权重，会使均方误差暴涨两个数量级以上（并不比预测零更好）；恢复包含缓冲在内的完整状态，则精确找回训练好的拟合。

后面各章里那些不可训练的表和运行统计量，用的正是这同一套缓冲机制，例如批量归一化（batch normalization）的运行均值与运行方差（:numref:`sec_batch_norm`）。

## 带自定义梯度的函数（Functions with Custom Gradients）

到目前为止，我们写的是前向传播，并信任自动微分（automatic differentiation）去提供反向传播。自动微分（autograd）对每一个运算都忠实地求导，而这偶尔恰恰是碍事的地方。回到开头那个 4 位量化的例子：在前向传播里把权重舍入到整数，得到的是分段常数（piecewise constant）函数，因此它真正的导数几乎处处为零，落在舍入步骤后面的每一个权重都得到零梯度：

```{.python .input #custom-layers-custom-gradients-1}
%%tab mxnet
w = mnp.array([0.9, 1.4, 2.6])
w.attach_grad()
with autograd.record():
    y = mnp.round(w).sum()
y.backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-1}
%%tab pytorch
w = torch.tensor([0.9, 1.4, 2.6], requires_grad=True)
w.round().sum().backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-1}
%%tab tensorflow
w = tf.Variable([0.9, 1.4, 2.6])
with tf.GradientTape() as tape:
    y = tf.reduce_sum(tf.round(w))
tape.gradient(y, w, unconnected_gradients=tf.UnconnectedGradients.ZERO)
```

```{.python .input #custom-layers-custom-gradients-1}
%%tab jax
w = jnp.array([0.9, 1.4, 2.6])
jax.grad(lambda w: jnp.round(w).sum())(w)
```

:begin_tab:`tensorflow`
TensorFlow 把舍入声明为不可微，因此如果没有参数 `unconnected_gradients`，磁带会返回 `None`；加上这个参数，要的就是微积分所给出的那些零。
:end_tab:

从数学上说，零梯度是精确的；从实践上说，它让学习当场停住。*直通估计器* :cite:`Bengio.Leonard.Courville.2013` 把两个方向拆开，从而绕过这一点：前向传播仍然舍入到整数，反向传播则假装舍入就是恒等函数（identity），把上游梯度原样传过去（导数为 1）。它刻意*不是*真正的导数，但实践中效果很好，因为阶梯 $\textrm{round}(x)$ 与恒等函数的偏差从不超过 $1/2$（:numref:`fig_bg_ste`）。自动微分无法凭空发明一个与前向函数不同的替代导数（surrogate derivative），所以我们显式写出反向规则。

![直通估计器。前向：阶梯函数 round(x) 始终贴近恒等函数（虚线）。反向：舍入的真实导数几乎处处为零；估计器改用恒等函数的导数，也就是 1。](../img/bg-ste.svg)
:label:`fig_bg_ste`

:begin_tab:`mxnet`
在 Gluon 里，这个工具是 `autograd.Function` 的子类，两个方向都写成方法：
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，这个工具是 `torch.autograd.Function` 的子类，两个方向都写成静态方法：
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 里，这个工具是装饰器 `@tf.custom_gradient`：被装饰的函数把自己的输出和反向规则一起返回：
:end_tab:

:begin_tab:`jax`
在 JAX 里，这个工具是 `jax.custom_vjp`。它把一条手写的反向规则，也就是一个向量–雅可比积（vector-Jacobian product），附加到一个普通函数上：
:end_tab:

```{.python .input #custom-layers-custom-gradients-2}
%%tab mxnet
class RoundSTE(autograd.Function):
    def forward(self, X):
        return mnp.round(X)

    def backward(self, grad_output):
        # Treat the forward pass as the identity: pass the gradient on
        return grad_output
```

```{.python .input #custom-layers-custom-gradients-2}
%%tab pytorch
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X):
        return X.round()

    @staticmethod
    def backward(ctx, grad_output):
        # Treat the forward pass as the identity: pass the gradient on
        return grad_output
```

```{.python .input #custom-layers-custom-gradients-2}
%%tab tensorflow
@tf.custom_gradient
def round_ste(X):
    def grad(upstream):
        # Treat the forward pass as the identity: pass the gradient on
        return upstream
    return tf.round(X), grad
```

```{.python .input #custom-layers-custom-gradients-2}
%%tab jax
@jax.custom_vjp
def round_ste(X):
    return jnp.round(X)

def round_ste_fwd(X):
    return jnp.round(X), None  # (output, residuals); we need no residuals

def round_ste_bwd(residuals, grad_output):
    # Treat the forward pass as the identity: pass the gradient on
    return (grad_output,)

round_ste.defvjp(round_ste_fwd, round_ste_bwd)
```

:begin_tab:`mxnet`
每次调用都新建一个 `RoundSTE()`（一个 `Function` 实例只能用一次）；如果 `backward` 需要前向张量，用 `self.save_for_backward` 把它们存下来。
:end_tab:

:begin_tab:`pytorch`
始终调用 `RoundSTE.apply(X)`（直接调用 `forward` 会绕过自动微分的注册）；如果 `backward` 需要前向张量，经由 `ctx.save_for_backward` 把它们存下来。
:end_tab:

:begin_tab:`tensorflow`
`@tf.custom_gradient` 返回 `(output, grad_fn)`，其中内部闭包 `grad(upstream)` 可以捕获外围作用域里的任何前向张量。
:end_tab:

:begin_tab:`jax`
`round_ste_fwd` 返回 `(output, residuals)`（不需要前向值时为 `None`），而 `round_ste_bwd(residuals, grad_output)` 返回只含一个元素的元组 `(grad_output,)`，与输入参数一一对应。
:end_tab:
我们检验这条自定义反向规则：把舍入后的权重乘以 $(1, 2, 3)$ 再求和。直通估计器应当直接给出关于 $\mathbf{w}$ 的梯度 $(1, 2, 3)$：

```{.python .input #custom-layers-custom-gradients-3}
%%tab mxnet
with autograd.record():
    y = (RoundSTE()(w) * mnp.array([1.0, 2.0, 3.0])).sum()
y.backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-3}
%%tab pytorch
w.grad = None
y = (RoundSTE.apply(w) * torch.tensor([1.0, 2.0, 3.0])).sum()
y.backward()
w.grad
```

```{.python .input #custom-layers-custom-gradients-3}
%%tab tensorflow
with tf.GradientTape() as tape:
    y = tf.reduce_sum(round_ste(w) * tf.constant([1.0, 2.0, 3.0]))
tape.gradient(y, w)
```

```{.python .input #custom-layers-custom-gradients-3}
%%tab jax
jax.grad(lambda w: (round_ste(w) * jnp.array([1.0, 2.0, 3.0])).sum())(w)
```

梯度径直传回 $\mathbf{w}$，仿佛舍入就是恒等函数，而前向传播仍然作用在已经舍入成整数的权重上。梯度下降真能透过这个替代梯度来学习吗？下面拟合一个有八个权重的线性模型：前向传播时把权重舍入成整数，合成数据则由从 $[-7, 7]$ 上均匀抽取的权重生成（这是 4 位有符号范围 $[-8, 7]$ 里对称的那一段）。从 $\mathbf{w} = \mathbf{0}$ 出发，我们比较普通舍入和直通估计器，并一并给出初始损失（loss），以及把真实权重舍入之后的损失，当作一个参照点（把每个权重各自舍入，并不是最好的整数拟合）：

```{.python .input #custom-layers-custom-gradients-5}
%%tab mxnet
X = mnp.random.normal(size=(256, 8))
w_true = mnp.random.uniform(-7, 7, size=8)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = mnp.zeros(8)
    w.attach_grad()
    for _ in range(num_steps):
        with autograd.record():
            loss = ((X @ rnd(w) - y) ** 2).mean()
        loss.backward()
        w -= lr * w.grad
    return float(loss)

print(f'start {float((y ** 2).mean()):.3g}, '
      f'rounding {fit(mnp.round, X, y):.3g}, '
      f'straight-through {fit(lambda w: RoundSTE()(w), X, y):.3g}, '
      f'rounded target {float(((X @ mnp.round(w_true) - y) ** 2).mean()):.3g}')
```

```{.python .input #custom-layers-custom-gradients-5}
%%tab pytorch
X = torch.randn(256, 8)
w_true = torch.empty(8).uniform_(-7, 7)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = torch.zeros(8, requires_grad=True)
    optimizer = torch.optim.SGD([w], lr=lr)
    for _ in range(num_steps):
        loss = ((X @ rnd(w) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()

print(f'start {(y ** 2).mean():.3g}, '
      f'rounding {fit(torch.round, X, y):.3g}, '
      f'straight-through {fit(RoundSTE.apply, X, y):.3g}, '
      f'rounded target {((X @ w_true.round() - y) ** 2).mean():.3g}')
```

```{.python .input #custom-layers-custom-gradients-5}
%%tab tensorflow
X = tf.random.normal((256, 8))
w_true = tf.random.uniform((8,), -7, 7)
y = tf.linalg.matvec(X, w_true)

def fit(rnd, X, y, num_steps=100, lr=0.05):
    w = tf.Variable(tf.zeros(8))
    for _ in range(num_steps):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((tf.linalg.matvec(X, rnd(w)) - y) ** 2)
        w.assign_sub(lr * tape.gradient(
            loss, w, unconnected_gradients=tf.UnconnectedGradients.ZERO))
    return float(loss)

rounded_loss = tf.reduce_mean((tf.linalg.matvec(X, tf.round(w_true)) - y) ** 2)
print(f'start {float(tf.reduce_mean(y ** 2)):.3g}, '
      f'rounding {fit(tf.round, X, y):.3g}, '
      f'straight-through {fit(round_ste, X, y):.3g}, '
      f'rounded target {float(rounded_loss):.3g}')
```

```{.python .input #custom-layers-custom-gradients-5}
%%tab jax
key_X, key_w = jax.random.split(d2l.get_key())
X = jax.random.normal(key_X, (256, 8))
w_true = jax.random.uniform(key_w, (8,), minval=-7, maxval=7)
y = X @ w_true

def fit(rnd, X, y, num_steps=100, lr=0.05):
    loss = lambda w: ((X @ rnd(w) - y) ** 2).mean()
    step = lambda _, w: w - lr * jax.grad(loss)(w)
    return loss(jax.lax.fori_loop(0, num_steps, step, jnp.zeros(8)))

print(f'start {(y ** 2).mean():.3g}, '
      f'rounding {fit(jnp.round, X, y):.3g}, '
      f'straight-through {fit(round_ste, X, y):.3g}, '
      f'rounded target {((X @ jnp.round(w_true) - y) ** 2).mean():.3g}')
```

用普通舍入时，每个梯度都是零，损失始终停在出发点。用直通估计器时，损失从几十或几百降到 1 或 2，与舍入后真实权重的损失只差一个不大的倍数。一条刻意取近似的替代梯度，成功地训练出了一个量化模型。

恒等只是一种可能的替代。完整的 4 位量化器还会把输入钳制（clamp）到 $[-8, 7]$，因此实用的实现常常只在可表示的范围之内传递梯度，到了饱和的外侧就把梯度清零（见练习）。选哪一种替代，是针对它所逼近的那个运算作出的建模决定。

当替代*就是*恒等时，有一个精巧的一行写法，完全不必再写自定义的自动微分函数，而这也是生产代码里最常见的形式。利用*停止梯度*（stop-gradient）算子（前向传播中它是恒等，反向传播中导数为零），式子 $X + \textrm{stop}(\textrm{round}(X) - X)$ 在前向求出的是 $\textrm{round}(X)$，反向则只沿着最前面的那个 $X$ 求导。像截断量化器这样的非恒等替代，仍然需要完整的自定义反向机制；但对普通的直通舍入，两种定义在数值和梯度上都完全一致：

:begin_tab:`mxnet`
在 MXNet 里，停止梯度运算是 `npx.stop_gradient`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，停止梯度运算是方法 `detach()`：它返回一个数值相同的张量，而自动微分把它当作常数。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 里，停止梯度运算是 `tf.stop_gradient`。
:end_tab:

:begin_tab:`jax`
在 JAX 里，停止梯度运算是 `jax.lax.stop_gradient`。
:end_tab:

```{.python .input #custom-layers-custom-gradients-4}
%%tab mxnet
def round_ste2(X):
    return X + npx.stop_gradient(mnp.round(X) - X)

def grad_of(f):
    with autograd.record():
        y = (f(w) * mnp.array([1.0, 2.0, 3.0])).sum()
    y.backward()
    return w.grad.copy()

def close(a, b):  # mnp.allclose would fall back to NumPy with a warning
    return bool(mnp.abs(a - b).max() < 1e-6)

(close(RoundSTE()(w), round_ste2(w)),
 close(grad_of(lambda X: RoundSTE()(X)), grad_of(round_ste2)))
```

```{.python .input #custom-layers-custom-gradients-4}
%%tab pytorch
def round_ste2(X):
    return X + (X.round() - X).detach()

def grad_of(f):
    w.grad = None
    (f(w) * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    return w.grad

(torch.allclose(RoundSTE.apply(w), round_ste2(w)),
 torch.allclose(grad_of(RoundSTE.apply), grad_of(round_ste2)))
```

```{.python .input #custom-layers-custom-gradients-4}
%%tab tensorflow
def round_ste2(X):
    return X + tf.stop_gradient(tf.round(X) - X)

def grad_of(f):
    with tf.GradientTape() as tape:
        y = tf.reduce_sum(f(w) * tf.constant([1.0, 2.0, 3.0]))
    return tape.gradient(y, w)

allclose = tf.experimental.numpy.allclose
(bool(allclose(round_ste(w), round_ste2(w))),
 bool(allclose(grad_of(round_ste), grad_of(round_ste2))))
```

```{.python .input #custom-layers-custom-gradients-4}
%%tab jax
def round_ste2(X):
    return X + jax.lax.stop_gradient(jnp.round(X) - X)

def loss(f, w):
    return (f(w) * jnp.array([1.0, 2.0, 3.0])).sum()

(bool(jnp.allclose(round_ste(w), round_ste2(w))),
 bool(jnp.allclose(jax.grad(loss, 1)(round_ste, w),
                   jax.grad(loss, 1)(round_ste2, w))))
```

手写的反向规则可能写错，而前向传播里什么也看不出来。标准的检验是*梯度检验*（gradient check）：把每个输入扰动一点点，量出输出变了多少，再把这条有限差分（finite-difference）斜率与规则返回的梯度比较。下面我们对一个光滑的内置函数和我们的直通规则做这个检验：

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab mxnet
def check(f, eps=1e-6):  # f must act elementwise
    x = mnp.array([0.9, 1.4, 2.6], dtype='float64')
    x.attach_grad()
    with autograd.record():
        y = f(x).sum()
    y.backward()
    numeric = (f(x + eps) - f(x - eps)) / (2 * eps)
    return bool(mnp.abs(x.grad - numeric).max() < 1e-6)

check(mnp.tanh), check(lambda X: RoundSTE()(X))
```

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab pytorch
def check(f):
    x = torch.tensor([0.9, 1.4, 2.6], dtype=torch.float64, requires_grad=True)
    return torch.autograd.gradcheck(f, (x,), raise_exception=False)

check(torch.tanh), check(RoundSTE.apply)
```

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab tensorflow
def check(f):
    x = tf.constant([0.9, 1.4, 2.6], tf.float64)
    analytic, numeric = tf.test.compute_gradient(f, [x])
    return bool(np.allclose(analytic[0], numeric[0]))

check(tf.tanh), check(round_ste)
```

```{.python .input #custom-layers-functions-with-custom-gradients-1}
%%tab jax
def check(f):
    try:
        check_grads(f, (jnp.array([0.9, 1.4, 2.6]),), order=1, modes=['rev'])
        return True
    except AssertionError:
        return False

check(jnp.tanh), check(round_ste)
```

内置函数通过了检验，直通估计器没有通过。这次失败是有意为之。前向传播是一座阶梯，凡是有限差分量得到的地方，斜率都是零，而我们的反向规则报告的斜率是一。因此，梯度检验告诉我们的是一条规则是不是它前向传播的导数，而不是这条规则有没有用。凡是意图精确的规则，都应当跑一遍这个检验，例如练习里的钳制。

还要记住：自定义梯度覆盖的，是由已有张量原语（primitive）搭成的表达式的导数。从零编写自定义的图形处理器计算核，是另一门系统方面的学问，不在本节范围内；:numref:`chap_performance` 讨论的是如何用框架已经提供的原语把速度提到最高。

关于 `RMSNorm` 这样的层，还剩一个要紧的问题：它们的浮点算术真的安全吗？把激活平方再求和，在 16 位格式里很容易溢出（overflow）。在 :numref:`sec_numerics` 中，我们直接考察数值格式（numerical format）和混合精度（mixed precision）训练。

## 小结

自定义层就是框架基模块的一个子类，它实现一次前向传播；把它的张量注册进去，优化、容器、检查点和设备放置就都会自动处理好。可学习的权重注册为参数（如同 `RMSNorm` 的增益），固定的不可训练张量（例如 `RandomFeatures` 里的随机投影）注册为缓冲，这样检查点会把它们保留下来，又不会把它们暴露给优化器。当一个运算的真实导数不提供信息，例如舍入，像直通估计器（或者它的停止梯度捷径）这样的自定义反向规则就能让训练继续下去。只要内置库里的层符合你的规格，就优先使用它，以便维护，并获得融合计算核的速度。

## 练习

1. [code] **均方根归一化的尺度不变性。** ● 令 $\epsilon = 0$。
    1. 证明对每一个 $c > 0$，都有 $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$。
    1. 在 $c = 1$ 处对两边关于 $c$ 求导，并得出：均方根归一化在 $\mathbf{x}$ 处的雅可比矩阵 $\mathbf{J}$ 满足 $\mathbf{J}\mathbf{x} = \mathbf{0}$。
    1. 由此得出：任何损失关于均方根归一化的输入 $\mathbf{x}$ 的梯度都与 $\mathbf{x}$ 正交（orthogonal）。用自动微分对一个随机的 $\mathbf{x}$ 和一项随机的线性损失检验这一点。一个小的梯度步会对 $\mathbf{x}$ 的长度做什么？

:begin_tab:`mxnet`
2. [code] **均方根归一化的偏置。** 给 `RMSNorm` 加上一个可选的可学习偏置 $\mathbf{b}$（加在增益之后的一次平移，把层归一化里的一部分功能补回来），并验证：对含有它的模型，`save_parameters` 写出的文件会按预期多出这一项。然后把该层直接放在权重为 $\mathbf{W}$、偏置为 $\mathbf{c}$ 的线性层之前，证明可以把 $\mathbf{b}$ 并入 $\mathbf{c}$ 而不改变输出。并入之后的偏置是什么？
:end_tab:

:begin_tab:`pytorch`
2. [code] **均方根归一化的偏置。** 给 `RMSNorm` 加上一个可选的可学习偏置 $\mathbf{b}$（加在增益之后的一次平移，把层归一化里的一部分功能补回来），并验证：含有它的模型，其状态字典会按预期多出这一项。然后把该层直接放在权重为 $\mathbf{W}$、偏置为 $\mathbf{c}$ 的线性层之前，证明可以把 $\mathbf{b}$ 并入 $\mathbf{c}$ 而不改变输出。并入之后的偏置是什么？
:end_tab:

:begin_tab:`tensorflow`
2. [code] **均方根归一化的偏置。** 给 `RMSNorm` 加上一个可选的可学习偏置 $\mathbf{b}$（加在增益之后的一次平移，把层归一化里的一部分功能补回来），并验证：对含有它的模型调用 `get_weights`，结果会按预期多出这一项。然后把该层直接放在权重为 $\mathbf{W}$、偏置为 $\mathbf{c}$ 的线性层之前，证明可以把 $\mathbf{b}$ 并入 $\mathbf{c}$ 而不改变输出。并入之后的偏置是什么？
:end_tab:

:begin_tab:`jax`
2. [code] **均方根归一化的偏置。** 给 `RMSNorm` 加上一个可选的可学习偏置 $\mathbf{b}$（加在增益之后的一次平移，把层归一化里的一部分功能补回来），并验证：含有它的模型，其参数状态会按预期多出这一项。然后把该层直接放在权重为 $\mathbf{W}$、偏置为 $\mathbf{c}$ 的线性层之前，证明可以把 $\mathbf{b}$ 并入 $\mathbf{c}$ 而不改变输出。并入之后的偏置是什么？
:end_tab:

3. [code] **随机特征逼近一个核（kernel）。** 设 $\mathbf{w}$ 的各个分量独立且服从标准正态，$b$ 在 $[0, 2\pi]$ 上均匀分布。
    1. 利用
       $\cos\alpha\cos\beta = \frac{1}{2}(\cos(\alpha - \beta) + \cos(\alpha + \beta))$
       与 $\mathbb{E}[\cos(\mathbf{w}^\top\mathbf{u})] = \exp(-\|\mathbf{u}\|^2/2)$，
       证明 `RandomFeatures` 的特征 $\mathbf{z}(\mathbf{x})$ 对任意特征个数 $D$ 都满足
       $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\|\mathbf{x} - \mathbf{x}'\|^2/2)$。
    1. 对距离为 1 的两个输入做数值检验，取 $D = 10$、$100$、$1{,}000$ 和 $10{,}000$，并对每个 $D$ 在若干个层上把误差平均。误差如何随着 $D$ 增大而缩小？
    1. 用 $D = 5$ 和 $D = 50$ 个特征，重做本节对 $\sin(3x)$ 的拟合；再改用只含 $x$ 本身的线性模型，代替随机特征。每种做法达到的误差是多少，为什么？

    *改编自 :cite:`Rahimi.Recht.2007`。*

:begin_tab:`mxnet`
4. [code] **带自定义梯度的钳制。** 实现一个 `autograd.Function`，其前向为 `mnp.clip(X, lo, hi)`，反向只在输入严格落在钳制范围内部时传递梯度；`forward` 必须用 `save_for_backward` 保存 `X`。把它的梯度与原生 `mnp.clip` 比较，输入分别取在范围内部、外部，以及恰好在边界上。原生运算在边界上采用的是哪种约定？

    *改编自 PyTorch 教程
    [通过示例学习 PyTorch](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [自定义导数规则](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:

:begin_tab:`pytorch`
4. [code] **带自定义梯度的钳制。** 实现一个 `autograd.Function`，其前向为 `X.clamp(lo, hi)`，反向只在输入严格落在钳制范围内部时传递梯度。把它的梯度与原生 `torch.clamp` 比较，输入分别取在范围内部、外部，以及恰好在边界上。原生运算在边界上采用的是哪种约定？

    *改编自 PyTorch 教程
    [通过示例学习 PyTorch](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [自定义导数规则](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:

:begin_tab:`tensorflow`
4. [code] **带自定义梯度的钳制。** 实现一个 `@tf.custom_gradient` 函数，其前向为 `tf.clip_by_value(X, lo, hi)`，反向只在输入严格落在钳制范围内部时传递梯度；梯度闭包必须捕获 `X`。把它的梯度与原生 `tf.clip_by_value` 比较，输入分别取在范围内部、外部，以及恰好在边界上。原生运算在边界上采用的是哪种约定？

    *改编自 PyTorch 教程
    [通过示例学习 PyTorch](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [自定义导数规则](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:

:begin_tab:`jax`
4. [code] **带自定义梯度的钳制。** 实现一个 `custom_vjp` 函数，其前向为 `jnp.clip(X, lo, hi)`，反向只在输入严格落在钳制范围内部时传递梯度；前向规则必须把 `X` 存成残差。把它的梯度与原生 `jnp.clip` 比较，输入分别取在范围内部、外部，以及恰好在边界上。原生运算在边界上采用的是哪种约定？

    *改编自 PyTorch 教程
    [通过示例学习 PyTorch](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
    与 JAX 笔记本
    [自定义导数规则](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html)。*
:end_tab:


[讨论](https://d2l.discourse.group/t/36755)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.4]{.kicker}

自定义层与函数<br>**无状态模块 · 均方根归一化 · 固定缓冲的随机特征 · 自定义反向传播与直通估计器**
:::
:::

::: {.slide title="为何每位实践者都必须扩展库（Why Every Practitioner Must Extend the Library）"}
[内置原语之外]{.kicker}

::: {.cols .vc}
::: {.col}
- **研究与库之间的滞后：** *均方根归一化*于 2019 年发表，并贯穿 Llama 与 Gopher 使用，却在数年之后才进入某些主要的库。
- **一等的可组合性：** 自定义层必须把可学习的权重暴露给优化器，把缓冲序列化进检查点，并自动在设备之间移动。
- **不可微的前向运算：** 4 位权重量化 $\text{round}(w)$ 几乎处处导数为零，因此需要一条自定义的替代反向传播。
:::

::: {.col .fig .big}
@fig:ch05-bg-custom-layer-needs
:::
:::
:::

::: {.slide title="无状态的自定义层：子类化基模块（Stateless Custom Layers: Subclassing the Base Module）"}
[无参数的层]{.kicker}

::: {.cols .vc}
::: {.col}
- 没有持久状态的层（`CenteredLayer`）只需要子类化基模块，并定义它的前向传播：

@custom-layers-layers-without-parameters-1

@custom-layers-layers-without-parameters-2
:::

::: {.col .fig}
@fig:ch05-bg-stateless-centered
:::
:::
:::

::: {.slide title="无状态层在顺序容器中组合（Stateless Layers Compose Inside Sequential Containers）"}
[接入容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为 `CenteredLayer` 继承了模块接口，它可以直接放进顺序流水线（`|output.mean()| ≲ 10⁻⁸`）：

@custom-layers-layers-without-parameters-3
:::

::: {.col .fig}
@fig:ch05-bg-stateless-centered
:::
:::
:::

::: {.slide title="均方根归一化：按均方根做层归一化（RMSNorm: Root-Mean-Square Layer Normalization）"}
[带参数的自定义层]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}$$

- **尺度不变：** 当 $\mathbf{g} = \mathbf{1}$ 时，$(3, 4)$ 与 $(300, 400)$ 都映射到 $(0.849, 1.131)$。
- **精简的层归一化：** 在 Llama 3 8B 全部 65 处归一化位置上，省去均值中心化和偏置平移。
:::

::: {.col .fig}
@fig:ch05-bg-rmsnorm-formula
:::
:::
:::

::: {.slide title="二维中均方根归一化的几何图景（Geometric View of RMSNorm in Two Dimensions）"}
[保持方向，并沿坐标轴缩放]{.kicker}

![](../img/bg-rmsnorm.svg){.nostretch width=80%}

- **投影到球面：** 除以 $\text{RMS}(\mathbf{x}) = \|\mathbf{x}\|_2 / \sqrt{d}$，把从原点出发的每一条射线都投影到半径为 $\sqrt{d}$ 的球面上（左图），随后 $\mathbf{g}$ 把球面拉伸成一个轴对齐的椭球（右图）。
:::

::: {.slide title="注册增益参数来实现均方根归一化（Implementing RMSNorm by Registering the Gain Parameter）"}
[代码中的均方根归一化]{.kicker}

::: {.cols .vc}
::: {.col}
@custom-layers-layers-with-parameters-rmsnorm-1

@custom-layers-layers-with-parameters-rmsnorm-2
:::

::: {.col .fig}
@fig:ch05-bg-rmsnorm-composable
:::
:::
:::

::: {.slide title="注册保证端到端可组合（Registration Guarantees End-to-End Composability）"}
[检验优化与序列化]{.kicker}

::: {.cols .vc}
::: {.col}
@-custom-layers-the-composability-guarantee-3
:::

::: {.col .narrow}
- 一步随机梯度下降（stochastic gradient descent, SGD）让 `gain` 离开全 1；从保存的状态载入的克隆逐位复现输出：

@!custom-layers-the-composability-guarantee-3
:::
:::
:::

::: {.slide title="对照原生实现检验自定义层（Verifying a Custom Layer Against a Native Implementation）" except="mxnet"}
[数值健全性检查]{.kicker}

::: {.cols .vc}
::: {.col}
- 用非平凡的权重（`linspace(0.5, 1.5, 8)`），把自定义层与框架的原生版本对照：

@custom-layers-checking-against-the-built-in
:::

::: {.col .fig}
@fig:ch05-bg-custom-layer-checks
:::
:::
:::

::: {.slide title="没有原生等价物时如何检验自定义层（Testing Custom Layers When No Native Equivalent Exists）" only="mxnet"}
[数值健全性检查]{.kicker}

::: {.cols .vc}
::: {.col}
- **任何新层都要做的三项检验：**
  1. **解析手算：** 在单位增益下检验尺度不变性，$(3, 4)$ 与 $(300, 400) \mapsto (0.849, 1.131)$。
  2. **梯度是否流动：** 确认优化器走 1 步之后，每一个已注册参数都离开了初始化。
  3. **序列化往返：** 保存后再载入一个全新的克隆，并验证输出严格相等。
:::

::: {.col .fig .big}
@fig:ch05-bg-custom-layer-checks
:::
:::
:::

::: {.slide title="带固定状态的层：随机傅里叶特征（Layers With Fixed State: Random Fourier Features）"}
[自定义层中的不可训练缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{Z} = \sqrt{\frac{2}{D}}\, \cos(\mathbf{X}\mathbf{W} + \mathbf{b})$$

- **核近似（Rahimi 与 Recht，2007）：** 固定的 $\mathbf{W} \sim \mathcal{N}(0, 1)$ 与 $\mathbf{b} \sim \mathcal{U}(0, 2\pi)$ 逼近高斯径向基函数（radial basis function, RBF）核，于是一个线性头就能拟合非线性目标。
- **为何 $\mathbf{W}, \mathbf{b}$ 必须是缓冲：** 优化器绝不能改动它们，但检查点必须把它们存下来。
:::

::: {.col .fig}
@fig:ch05-bg-random-fourier-features
:::
:::
:::

::: {.slide title="用已注册的缓冲实现随机特征（Implementing RandomFeatures With Registered Buffers）"}
[代码中的缓冲]{.kicker}

我们把 `W` 和 `b` 注册为不可训练的缓冲：

@custom-layers-precomputed-state-buffers-1
:::

::: {.slide title="用 500 个固定随机特征拟合正弦（Fitting sin(3x) With 500 Fixed Random Features）"}
[非线性特征上的线性回归]{.kicker}

在 `RandomFeatures(1, 500)` 之上叠一个可训练的线性层（`500 -> 1`），就能把 $y = \sin(3x)$ 拟合到均方误差低于 $0.01$，同时 Adam 不会碰那些随机投影缓冲：

@!custom-layers-layers-with-fixed-state-1
:::

::: {.slide title="陷阱：只保存线性头会毁掉拟合（Pitfall: Saving Only the Linear Head Destroys the Fit）"}
[缓冲为何必须进入检查点]{.kicker}

::: {.cols .vc}
::: {.col}
- 只把线性头载入一个新的 `RandomFeatures` 层（其随机的 $\mathbf{W}', \mathbf{b}'$ 已经不同），误差会差上 $100\times$ 以上；载入完整状态则恢复训练好的拟合：

@custom-layers-precomputed-state-buffers-2
:::

::: {.col .fig}
@fig:ch05-bg-missing-buffer-disaster
:::
:::
:::

::: {.slide title="当真导数失效：量化与舍入（When True Derivatives Fail: Quantization and Rounding）"}
[零梯度这一障碍]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为 $\text{round}(w)$ 是阶梯函数，除了在半整数处，它的真实导数处处为零，舍入后面的权重就此冻住：

@custom-layers-custom-gradients-1
:::

::: {.col .fig}
@fig:ch05-bg-quantization-zero-grad
:::
:::
:::

::: {.slide title="直通估计器（The Straight-Through Estimator (STE)）"}
[替代的反向传播]{.kicker}

**直通估计器**（Bengio 等人，2013）把前向传播和反向传播拆开：

::: {.cols .vc}
::: {.col}
- **前向传播（离散）：** 计算精确的量化阶梯 $y = \text{round}(x)$。
- **反向传播（恒等替代）：** 用恒等映射的导数（$\frac{\partial y}{\partial x} \gets 1$）替换那个零导数，把上游梯度原样传过：
  $$\nabla_{\mathbf{x}} L \gets \nabla_{\mathbf{y}} L$$
:::

::: {.col .fig}
![](../img/bg-ste.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定义自定义的反向函数（Defining a Custom Backward Function）"}
[自定义的自动微分原语]{.kicker}

当反向规则不同于前向传播的导数时，我们把两个方向都显式定义出来：

@custom-layers-custom-gradients-2

@custom-layers-custom-gradients-3
:::

::: {.slide title="用直通估计器训练量化权重（Training Quantized Weights With the STE）"}
[感知量化的优化]{.kicker}

拟合一个八权重的线性模型，每次前向传播都把权重舍入成整数（`w_true` 在 $[-7, 7]$ 上均匀）。直通估计器把损失压到接近舍入后真实权重的损失，而普通舍入从第 0 步起就停住不动：

@!custom-layers-custom-gradients-5

- **停止梯度的一行写法：** 若替代是恒等，写成 `X + stop_gradient(round(X) - X)`，前向得到的是 `round(X)`，反向则穿过 `X` 求导，不必再写一个自定义类。
:::

::: {.slide title="恒等替代的停止梯度捷径（The Stop-Gradient Shortcut for Identity Surrogates）"}
[一行实现直通估计器]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们验证 `X + stop_gradient(round(X) - X)` 与自定义的 `RoundSTE` 在前向输出和反向梯度上都一致：

@custom-layers-custom-gradients-4
:::

::: {.col .fig}
@fig:ch05-bg-stop-gradient-trick
:::
:::
:::

::: {.slide title="概念检查：自定义层与替代梯度（Concept Check: Custom Layers & Surrogate Gradients）"}
[概念检查]{.kicker}

回答下面三个设计问题：

1. Llama 3 8B 有 32 个块，隐藏宽度 $d = 4096$。每个块有两个 `RMSNorm` 层，输出头之前还有一个最终的 `RMSNorm`。`RMSNorm` 的增益一共有多少参数，它们占这个 80 亿参数模型的多大比例？
2. 如果你把随机矩阵 `W` 当成 `RandomFeatures` 上的普通属性，而不是注册成缓冲，那么在保存检查点并把模型移到图形处理器时，会出现哪两种失败？
3. 在直通舍入 `round_ste` 下，$L(\mathbf{w}) = \sum_i (\text{round\_ste}(w_i))^2$ 在 $\mathbf{w} = (0.9, 1.4, 2.6)$ 处的梯度是什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$65 \times 4096 = 266{,}240$ 个参数（$\approx 0.0033\%$ 的 80 亿）：** 内存占用极小，但对稳住每一个残差分支都至关重要。
2. **检查点损坏，以及图形处理器上崩溃：** `W` 不会进入保存的状态（重新载入的模型抽到的是另一组基），而且当模型移到图形处理器时，它仍留在 CPU 上。
3. **$\nabla_{\mathbf{w}} L = 2\,\text{round}(\mathbf{w}) = (2, 2, 6)$：** 外层的平方用的是前向舍入值 $(1, 1, 3)$，而直通估计器把 $\text{round}'(w_i) = 0$ 换成了 $1$。
:::
:::

::: {.slide title="小结：自定义层与函数（Summary: Custom Layers and Functions）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **无状态的层与带参数的层：** 子类化 `Module`（`CenteredLayer`），并把可学习的权重注册为 `Parameter`（`RMSNorm`）。
- **固定状态的缓冲：** 把不可训练的张量注册为缓冲（`RandomFeatures`），这样它们会进检查点，也会移到图形处理器上。
- **替代梯度：** 实现自定义的向量–雅可比积（`RoundSTE`），或者用一行 `X + stop_gradient(f(X) - X)`，以便穿过离散运算来训练。
:::

::: {.col .fig .big}
@fig:ch05-bg-custom-layers-summary
:::
:::
:::
