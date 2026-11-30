```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 暂退法（Dropout）
:label:`sec_dropout`

当一个过参数化（overparameterized）的网络在稀缺或含噪的数据上训练（training）许多轮（epoch）之后，它终将记住训练中的偶然癖性和被污染的标签（label）（:numref:`sec_generalization_deep`）。权重衰减（weight decay）（:numref:`sec_weight_decay`）惩罚过大的权重（weight），早停（early stopping）（:numref:`subsec_early_stopping`）则在后期记忆（memorization）之前停止训练；与之相对，*暂退法（dropout）* :cite:`Hinton.Srivastava.Krizhevsky.ea.2012,Srivastava.Hinton.Krizhevsky.ea.2014` 在训练期间把乘性噪声（multiplicative noise）直接注入隐藏层（hidden layer），从而对网络加以正则化（regularization）：每一次前向传播（forward pass），每个隐藏单元（hidden unit）都以概率（probability）$p$ 被独立地置零，迫使每个单元学习不依赖特定搭档单元也能可靠工作的特征（feature），以免共适应（co-adaptation）。到了测试时，暂退法被关闭，完整网络确定性地运行。

本节先给出倒置暂退（inverted dropout）的掩码（mask）与重缩放，再在 Fashion-MNIST 上，对一个有两个隐藏层的多层感知机（multilayer perceptron, MLP）分别做从零开始（from scratch）的实现和简洁实现，并在标签被严重污染的实验里展示：暂退法如何减慢记忆，以及它挽回了多少验证（validation）准确率（accuracy）。

```{.python .input #dropout}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #dropout}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dropout}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #dropout}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 隐藏层中的噪声（Noise in Hidden Layers）

### 掩码与重缩放（Masking and Rescaling (Inverted Dropout)）

在训练时向输入注入随机噪声，会鼓励函数变得光滑、经得起扰动 :cite:`Bishop.1995`。事实上，对平方误差（squared error）下的线性模型（linear model）$\mathbf{w}^\top\mathbf{x} + b$ 而言，给输入加上零均值、方差（variance）为 $s^2$ 的独立噪声，会使期望（expectation）损失（loss）增加 $s^2\|\mathbf{w}\|_2^2$，这正是 $\ell_2$ 权重衰减。暂退法借助随机的二元掩码，把噪声注入推广到隐藏层。

对于隐藏激活（activation）$h_j$ 以及*暂退概率* $p \in [0, 1)$，每个训练步我们抽取一个独立的伯努利（Bernoulli）掩码 $\xi_j \in \{0, 1\}$，使 $P(\xi_j = 0) = p$、$P(\xi_j = 1) = 1 - p$，并用下面的量替换 $h_j$：

$$
h_j' = \frac{\xi_j h_j}{1 - p} =
\begin{cases}
0 & \textrm{with probability } p,\\
\dfrac{h_j}{1 - p} & \textrm{with probability } 1 - p.
\end{cases}
$$
:eqlabel:`eq_dropout`

训练期间把存活的激活除以 $1 - p$（*倒置暂退*），期望便保持无偏（unbiased）：

$$\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\,\frac{h_j}{1 - p} = h_j, \qquad \mathrm{Var}[h_j'] = \frac{p}{1 - p}\,h_j^2.$$

因为训练中保持了 $\mathbb{E}[h_j'] = h_j$，**推理（inference）时只需关闭暂退法（$h_j' = h_j$），不必对权重做任何重缩放**。（对带输入暂退的线性回归（linear regression）模型，方差公式 $\mathrm{Var}[x_j'] = \frac{p}{1-p}x_j^2$ 会给平方损失加上自适应的岭惩罚（ridge penalty）$\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum_j x_j^2 w_j^2$；在深度非线性（nonlinear）网络里，由于 $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$，确定性的测试时网络是 $2^h$ 个抽稀子网络（thinned subnetwork）所组成的集成（ensemble）的有效近似——见练习 :exref:`ex_dropout-monte-carlo-dropout` 与 :exref:`ex_dropout-geometric-mean`。）

## 实现（Implementation）

### 暂退层（The Dropout Layer）

从零开始的 `dropout_layer(X, dropout)` 在 $[0, 1)$ 中抽取一个均匀分布的张量（tensor），保留那些 $\geq$ `dropout` 的元素，再除以 `1.0 - dropout`（当 `dropout == 1` 时返回全零）：

```{.python .input #dropout-implementation-from-scratch-1}
%%tab mxnet
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return mnp.zeros_like(X)
    mask = mnp.random.uniform(0, 1, X.shape, device=X.device) >= dropout
    return mask.astype(X.dtype) * X / (1.0 - dropout)
```

```{.python .input #dropout-implementation-from-scratch-1}
%%tab pytorch
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return torch.zeros_like(X)
    mask = torch.rand_like(X) >= dropout
    return mask.to(X.dtype) * X / (1.0 - dropout)
```

```{.python .input #dropout-implementation-from-scratch-1}
%%tab tensorflow
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return tf.zeros_like(X)
    mask = tf.random.uniform(tf.shape(X)) >= dropout
    return tf.cast(mask, X.dtype) * X / (1.0 - dropout)
```

```{.python .input #dropout-implementation-from-scratch-1}
%%tab jax
def dropout_layer(X, dropout, key):
    assert 0 <= dropout <= 1
    if dropout == 1: return jnp.zeros_like(X)
    mask = jax.random.uniform(key, X.shape) >= dropout
    return mask.astype(X.dtype) * X / (1.0 - dropout)
```

我们在一个 $2 \times 8$ 的张量上，以暂退概率 $0$、$0.5$ 和 $1$ 测试 `dropout_layer`。再把 $p = 0.2$ 作用到由一百万个 1 组成的向量（vector）上，核验其经验均值与方差是否分别等于理论值 $1$ 和 $p/(1 - p) = 0.25$。

```{.python .input #dropout-implementation-from-scratch-2}
%%tab pytorch, tensorflow, mxnet
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (2, 8))
for p in (0, 0.5, 1):
    print(f'p = {p}:', dropout_layer(X, p))
Y = dropout_layer(d2l.ones(10**6), 0.2)
print(f'mean {float(d2l.reduce_mean(Y)):.3f}, '
      f'variance {float(d2l.reduce_mean((Y - 1) ** 2)):.3f}')
```

```{.python .input #dropout-implementation-from-scratch-2}
%%tab jax
X = jnp.arange(16, dtype=jnp.float32).reshape(2, 8)
for p in (0, 0.5, 1):
    print(f'p = {p}:', dropout_layer(X, p, d2l.get_key()))
Y = dropout_layer(jnp.ones(10**6), 0.2, d2l.get_key())
print(f'mean {float(Y.mean()):.3f}, '
      f'variance {float(((Y - 1) ** 2).mean()):.3f}')
```


### 从零开始定义并训练模型（Defining and Training the Model from Scratch）

我们把暂退法用在每个隐藏层紧接修正线性单元（rectified linear unit, ReLU）激活之后的输出上（:numref:`fig_dropout2`）——*只*在训练期间生效。下面定义采用 He 初始化（He initialization）的两隐藏层分类器（classifier）`DropoutMLPScratch`（$784 \to 256 \to 256 \to 10$），两层的暂退概率分别是 `dropout_1` 与 `dropout_2`：

![暂退法在每个训练步上随机静默一部分隐藏单元（图中为 $h_2$ 与 $h_5$）以及与它们相连的连接。](../img/dropout2.svg)
:label:`fig_dropout2`

:begin_tab:`mxnet`
这些层检查 `autograd.is_training()`，它只在 `autograd.record()` 内部为真。
:end_tab:

:begin_tab:`pytorch`
这些层检查 `self.training`，训练器的 `model.eval()` 会把它设为 `False`。
:end_tab:

:begin_tab:`tensorflow`
这些层检查 `self.training`，我们的 `Module.call` 根据 Keras 传入的 `training` 参数来设置它。
:end_tab:

:begin_tab:`jax`
这些层检查 `self.deterministic`，训练器的评估视图会把它设为 `True`。
:end_tab:

```{.python .input #dropout-defining-the-model}
%%tab mxnet
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784):
        super().__init__()
        self.save_hyperparameters()
        he = lambda name, n_in, n_out: gluon.Parameter(  # Variance 2 / n_in
            name, shape=(n_in, n_out), init=init.Normal((2 / n_in) ** 0.5))
        zero = lambda name, n: gluon.Parameter(name, shape=(n,),
                                               init=init.Zero())
        self.W1 = he('W1', num_inputs, num_hiddens_1)
        self.W2 = he('W2', num_hiddens_1, num_hiddens_2)
        self.W3 = he('W3', num_hiddens_2, num_outputs)
        self.b1 = zero('b1', num_hiddens_1)
        self.b2 = zero('b2', num_hiddens_2)
        self.b3 = zero('b3', num_outputs)
        self.initialize()

    def forward(self, X):
        X = X.reshape(-1, self.num_inputs)
        H1 = npx.relu(mnp.dot(X, self.W1.data()) + self.b1.data())
        if autograd.is_training():
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = npx.relu(mnp.dot(H1, self.W2.data()) + self.b2.data())
        if autograd.is_training():
            H2 = dropout_layer(H2, self.dropout_2)
        return mnp.dot(H2, self.W3.data()) + self.b3.data()
```

```{.python .input #dropout-defining-the-model}
%%tab pytorch
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784):
        super().__init__()
        self.save_hyperparameters()
        he = lambda n_in, n_out: nn.Parameter(  # Variance 2 / n_in
            d2l.normal(0, (2 / n_in) ** 0.5, (n_in, n_out)))
        self.W1 = he(num_inputs, num_hiddens_1)
        self.W2 = he(num_hiddens_1, num_hiddens_2)
        self.W3 = he(num_hiddens_2, num_outputs)
        self.b1 = nn.Parameter(d2l.zeros(num_hiddens_1))
        self.b2 = nn.Parameter(d2l.zeros(num_hiddens_2))
        self.b3 = nn.Parameter(d2l.zeros(num_outputs))

    def forward(self, X):
        X = X.reshape(-1, self.num_inputs)
        H1 = torch.relu(X @ self.W1 + self.b1)
        if self.training:
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = torch.relu(H1 @ self.W2 + self.b2)
        if self.training:
            H2 = dropout_layer(H2, self.dropout_2)
        return H2 @ self.W3 + self.b3
```

```{.python .input #dropout-defining-the-model}
%%tab tensorflow
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784):
        super().__init__()
        self.save_hyperparameters()
        def he(name, n_in, n_out):  # Normal weights with variance 2 / n_in
            normal = tf.random_normal_initializer(stddev=(2 / n_in) ** 0.5)
            return self.add_weight(name=name, shape=(n_in, n_out),
                                   initializer=normal)
        zero = lambda name, n: self.add_weight(name=name, shape=(n,),
                                               initializer='zeros')
        self.W1 = he('W1', num_inputs, num_hiddens_1)
        self.W2 = he('W2', num_hiddens_1, num_hiddens_2)
        self.W3 = he('W3', num_hiddens_2, num_outputs)
        self.b1 = zero('b1', num_hiddens_1)
        self.b2 = zero('b2', num_hiddens_2)
        self.b3 = zero('b3', num_outputs)

    def forward(self, X):
        X = tf.reshape(X, (-1, self.num_inputs))
        H1 = tf.nn.relu(X @ self.W1 + self.b1)
        if self.training:
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = tf.nn.relu(H1 @ self.W2 + self.b2)
        if self.training:
            H2 = dropout_layer(H2, self.dropout_2)
        return H2 @ self.W3 + self.b3
```

```{.python .input #dropout-defining-the-model}
%%tab jax
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        self.rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = lambda n_in, n_out: nnx.Param(  # Variance 2 / n_in
            self.rngs.params.normal((n_in, n_out)) * (2 / n_in) ** 0.5)
        self.W1 = he(num_inputs, num_hiddens_1)
        self.W2 = he(num_hiddens_1, num_hiddens_2)
        self.W3 = he(num_hiddens_2, num_outputs)
        self.b1 = nnx.Param(jnp.zeros(num_hiddens_1))
        self.b2 = nnx.Param(jnp.zeros(num_hiddens_2))
        self.b3 = nnx.Param(jnp.zeros(num_outputs))
        self.deterministic = False

    def set_view(self, *, deterministic):
        self.deterministic = deterministic

    def forward(self, X):
        X = X.reshape(-1, self.num_inputs)
        H1 = nnx.relu(X @ self.W1 + self.b1)
        if not self.deterministic:
            H1 = dropout_layer(H1, self.dropout_1, self.rngs.dropout())
        H2 = nnx.relu(H1 @ self.W2 + self.b2)
        if not self.deterministic:
            H2 = dropout_layer(H2, self.dropout_2, self.rngs.dropout())
        return H2 @ self.W3 + self.b3
```

现在实例化 `DropoutMLPScratch`：第一个隐藏层之后取 `dropout_1 = 0.2`，第二个隐藏层之后取 `dropout_2 = 0.5`，学习率（learning rate）为 `lr = 0.1`（把这些超参数（hyperparameter）收进 `hparams`，供下文复用），并在 Fashion-MNIST 上训练 $20$ 轮：

```{.python .input #dropout-training}
hparams = {'num_outputs': 10, 'num_hiddens_1': 256, 'num_hiddens_2': 256,
           'dropout_1': 0.2, 'dropout_2': 0.5, 'lr': 0.1}
model = DropoutMLPScratch(**hparams)
data = d2l.FashionMNIST(batch_size=256)
trainer = d2l.Trainer(max_epochs=20, num_gpus=1)
trainer.fit(model, data)
```


请注意，在最初的几轮里，训练损失*高于*验证损失，因为训练损失是在带噪的暂退掩码开启时评估的，而验证损失运行的是完整的确定性网络。

### 简洁实现（Concise Implementation）

把框架（framework）的 `Dropout` 层放进 `Sequential`，同样的两隐藏层架构用几行就能写出来：

```{.python .input #dropout-concise-implementation-1}
%%tab mxnet
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens_1, activation='relu'),
                     nn.Dropout(dropout_1),
                     nn.Dense(num_hiddens_2, activation='relu'),
                     nn.Dropout(dropout_2),
                     nn.Dense(num_outputs))
        self.net.initialize(init.Xavier(rnd_type='gaussian', factor_type='in',
                                        magnitude=2))
```

```{.python .input #dropout-concise-implementation-1}
%%tab pytorch
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.Flatten(), nn.LazyLinear(num_hiddens_1), nn.ReLU(),
            nn.Dropout(dropout_1), nn.LazyLinear(num_hiddens_2), nn.ReLU(),
            nn.Dropout(dropout_2), nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #dropout-concise-implementation-1}
%%tab tensorflow
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        # One initializer per layer: an instance repeats its random values
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(num_hiddens_1, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dropout(dropout_1),
            tf.keras.layers.Dense(num_hiddens_2, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dropout(dropout_2),
            tf.keras.layers.Dense(num_outputs, kernel_initializer=he())])
```

```{.python .input #dropout-concise-implementation-1}
%%tab jax
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens_1, kernel_init=he, rngs=rngs),
            nnx.relu, nnx.Dropout(dropout_1, rngs=rngs),
            nnx.Linear(num_hiddens_1, num_hiddens_2, kernel_init=he,
                       rngs=rngs),
            nnx.relu, nnx.Dropout(dropout_2, rngs=rngs),
            nnx.Linear(num_hiddens_2, num_outputs, kernel_init=he, rngs=rngs))

    def forward(self, X):
        return self.net(X.reshape((X.shape[0], -1)))  # Flatten each image
```


## 标签噪声下的暂退效果（Effects of Dropout under Label Noise）

在全部 $60{,}000$ 张图像的 Fashion-MNIST 数据集（dataset）上训练 20 轮，未经正则化的多层感知机几乎不过拟合（overfitting），暂退法很少有用武之地。为了观察暂退法如何对抗严重的记忆，我们回到 :numref:`subsec_early_stopping` 中 $1{,}000$ 张图像的噪声标签基准（benchmark），用 `d2l.corrupt` 随机污染 $40\%$ 的训练标签（$\sim 36\%$ 的标签是错的，由布尔掩码 `wrong = labels != y` 索引）：

```{.python .input #dropout-noisy-labels-1}
images = d2l.FashionMNIST(batch_size=2000)
X, y = (d2l.numpy(a) for a in next(iter(images.train_dataloader())))
X_val, y_val = (d2l.numpy(a) for a in next(iter(images.val_dataloader())))
X, y, X_val = X[:1000].reshape(1000, -1), y[:1000], X_val.reshape(2000, -1)
labels = d2l.corrupt(y, 0.4, np.random.default_rng())
wrong = labels != y  # The training labels that are now wrong
```

现在在 `(X, labels)` 上把 `DropoutMLP` 训练 $200$ 轮：两个隐藏层的暂退概率同取 `p = 0`（无暂退法），与同取 `p = 0.5`，各训练一次，并用 `d2l.Tracker` 同时记录被污染训练子集 `X[wrong]` 上的准确率，以及留出的 `X_val` 上的验证准确率：

```{.python .input #dropout-noisy-labels-2}
acc = {}
for p in (0, 0.5):
    trainer = d2l.Tracker(max_epochs=200, datasets={
        'wrong labels': d2l.ArrayData(X[wrong], labels[wrong], 1000),
        'validation': d2l.ArrayData(X_val, y_val, 1000)})
    trainer.fit(DropoutMLP(**{**hparams, 'dropout_1': p, 'dropout_2': p}),
                d2l.ArrayData(X, labels))
    acc[p] = trainer.accuracy
    print(f'dropout {p}: wrong labels reproduced '
          f'{acc[p]["wrong labels"][-1]:.2f}, validation accuracy over the '
          f'last 10 epochs {np.mean(acc[p]["validation"][-10:]):.3f}')
d2l.plot(list(range(1, 201)), [acc[0]['wrong labels'], acc[0.5]['wrong labels'],
                               acc[0]['validation'], acc[0.5]['validation']],
         'epoch', 'accuracy', fmts=('C0--', 'C1--', 'C0-', 'C1-'),
         legend=['wrong labels, p = 0', 'wrong labels, p = 0.5',
                 'validation, p = 0', 'validation, p = 0.5'],
         legend_loc='outside', figsize=(4.5, 3))
```


看这两条轨迹：

- **无暂退法（$p = 0$）：** 到第 100 轮，多层感知机记住了被污染训练标签的 $100\%$，验证准确率相对其早期峰值下降了 $\sim 10$ 个百分点。
- **有暂退法（$p = 0.5$）：** 对错误标签的记忆变慢。到第 200 轮，多层感知机复现其中大约 $70$–$85\%$，而不是全部；最后 10 轮的验证准确率比未经正则化的网络**高出 3 到 6 个百分点**。不过错误标签的曲线仍在上升：暂退法推迟损害，而不是消除它，因此要与早停一起使用。

实践中，暂退法恰恰在参数（parameter）个数远超数据集规模、且训练要持续许多轮时最有价值（例如 2010 年代初的视觉分类器，如 :numref:`sec_alexnet` 中的 AlexNet）；在基础模型（foundation model）的单遍预训练（pretraining）中，或者直接放在批量归一化（batch normalization）层之前（:numref:`sec_batch_norm`，那里暂退法的 $1/(1-p)$ 训练方差膨胀会造成训练与测试之间的方差偏移 :cite:`Li.Chen.Hu.ea.2019`），暂退法通常被减小或省去。

## 小结

倒置暂退在训练时以概率 $p$ 把每个隐藏激活独立置零，并把存活激活按 $1/(1 - p)$ 重缩放。因为这一重缩放在注入方差 $\frac{p}{1 - p}h_j^2$ 的同时保持了 $\mathbb{E}[h_j'] = h_j$，测试时未加掩码的完整网络确定性地运行，无需任何权重重缩放。在参数个数远超样本（sample）量的小型或含噪数据集上，暂退法抑制隐藏单元之间脆弱的共适应，减慢对被污染标签的记忆，并把留出准确率提高几个百分点。因为它推迟而不是阻止最终的记忆，暂退法与早停、权重衰减配合时效果最好。

## 练习

1. [code] **暂退概率。** 本节的模型在第一个隐藏层之后以概率 0.2 丢弃单元，在第二个隐藏层之后以概率 0.5 丢弃。
    1. 把两个概率对调、都设为 0.5，以及都设为 0.8，各训练一次。对每次运行报告最佳验证准确率。哪一层能容忍更高的概率？
    1. `Trainer` 绘图所用的训练损失是在掩码开启时计算的。训练结束后，在掩码关闭的情况下评估训练图像上的损失，并比较有暂退法与无暂退法的网络在训练损失和验证损失之间的差距。
1. **暂退法与 He 初始化。** :numref:`subsec_he_init` 的 He 初始化选择权重的方差，使预激活（pre-activation）的均方（mean square）从一层到下一层保持不变。
    1. 训练期间，概率为 $p$ 的暂退法把下一层预激活的均方改变多少倍？给出本节模型两个暂退层各自的倍数。
    1. 若网络有 $K - 1$ 个隐藏层，每个后面都以概率 $p$ 做暂退，这个倍数如何随 $K$ 增长？考虑到测试时网络并不使用暂退法，初始化是否应当对此做出修正？把你的答案与暂退法放在批量归一化层之前所造成的训练与测试失配联系起来。

1. [code] **蒙特卡洛暂退（Monte Carlo dropout）。** 测试时不要关闭暂退法，而是在训练好的 `DropoutMLPScratch` 中保持它开启，对每张验证图像做 $T = 20$ 次前向传播，再对 softmax 输出取平均 :cite:`Gal.Ghahramani.2016`。把准确率与校准（calibration）（最大 softmax 概率的均值相对于准确率）同完整网络的单次前向传播相比较。当 $T$ 从 1 增长到 20 时，准确率如何变化？
   :exlabel:`ex_dropout-monte-carlo-dropout`
1. [code] **暂退法与权重衰减。** 权重衰减与暂退法都以不同的机制正则化本节的模型。每次运行以其最佳验证准确率，以及训练损失与验证损失之差来衡量；两种损失都在掩码关闭时计算。
    1. 把两个暂退概率都设为零，并按 :numref:`sec_weight_decay` 加入强度为 $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$ 的权重衰减。将这些运行与本节有暂退法和无暂退法的运行相比较。
    1. 保持暂退概率为 0.2 与 0.5，并加入同样强度的权重衰减。两种正则化方法的效果是相加、呈现收益递减，还是相互抵消？
1. **测试时的暂退法。** ● 把 `dropout_1` 设为零，从而只对第二个隐藏层做掩码，并让 $\boldsymbol{\xi}$ 遍历这些掩码。令 $\mathbf{o}(\boldsymbol{\xi})$ 与 $\hat{\mathbf{y}}(\boldsymbol{\xi})$ 分别为掩码 $\boldsymbol{\xi}$ 下的 logit 与 softmax 输出，该掩码以概率 $P(\boldsymbol{\xi})$ 出现。证明完整网络的 logit 等于 $\sum_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\, \mathbf{o}(\boldsymbol{\xi})$。进一步证明，其 softmax 输出等于归一化的加权几何平均（geometric mean）

    $$\tilde{y}_j = \frac{\prod_{\boldsymbol{\xi}} \hat{y}_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum_k \prod_{\boldsymbol{\xi}} \hat{y}_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$$

    解释一旦 `dropout_1` 不为零，这两个等式为何一般不再成立。
   :exlabel:`ex_dropout-geometric-mean`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/100)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/101)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/261)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17987)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.6]{.kicker}

暂退法：借隐藏层中的乘性噪声做正则化<br>**共适应 · 倒置暂退 $1/(1-p)$ · 训练与测试的语义 · 减慢噪声标签的记忆**
:::
:::

::: {.slide title="为何向隐藏单元注入随机噪声？"}
[动机与共适应]{.kicker}

::: {.cols .vc}
::: {.col}
- **三种互补的正则化方法：** 权重衰减惩罚大的权重范数（norm）$\|\mathbf{W}\|_{\textrm{F}}^2$；早停在后期的噪声记忆之前停下；**暂退法**（Srivastava 等人，2014）在每个训练步上以概率 $p$ 随机把每个隐藏单元置零。
- **防止隐藏单元共适应：** 当这些单元总是同时在场时，成组的神经元（neuron）会合力修补孤立的训练误差。随机掩码迫使每个单元提取出与随机一部分搭档放在一起仍然有用的特征。
:::

::: {.col .fig .big}
@fig:ch04-mlp-coadaptation
:::
:::
:::

::: {.slide title="热身：输入噪声等价于 ℓ₂ 权重衰减"}
[噪声即正则化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\boldsymbol{\epsilon}}\!\left[\bigl(\mathbf{w}^\top(\mathbf{x} + \boldsymbol{\epsilon}) + b - y\bigr)^2\right] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + s^2\|\mathbf{w}\|_2^2$$

- **Bishop 的等价（1995）：** 用方差为 $s^2$ 的零均值噪声 $\boldsymbol{\epsilon}$ 扰动输入，交叉项为零（$\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$），并精确地加上 $\ell_2$ 岭惩罚 $s^2\|\mathbf{w}\|_2^2$。
- **从加性（additive）噪声到乘性噪声：** 暂退法把噪声注入推广为每一个隐藏层上的二元乘性掩码。
:::

::: {.col .fig}
@fig:ch04-mlp-input-noise-ridge
:::
:::
:::

::: {.slide title="倒置暂退：掩码与 1/(1 − p) 重缩放"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_j' = \frac{\xi_j\, h_j}{1 - p}, \qquad \xi_j \sim \mathrm{Bernoulli}(1 - p)$$

- **无偏的训练期望（$\mathbb{E}[h_j'] = h_j$）：** 训练期间把存活单元除以 $1 - p$，即可保证 $\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\frac{h_j}{1 - p} = h_j$。
- **测试时没有额外开销：** 推理时只需关闭暂退法（$h_j' = h_j$），无需重缩放权重。
:::

::: {.col .fig}
@fig:ch04-mlp-inverted-dropout
:::
:::
:::

::: {.slide title="倒置暂退下的方差膨胀"}
[二阶矩（second moment）缩放]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[(h_j')^2\bigr] = \frac{h_j^2}{1 - p}, \qquad \mathrm{Var}[h_j'] = \frac{p}{1 - p}\,h_j^2$$

- **乘性噪声的尺度：** 当 $p = 0.5$ 时，存活激活变为原来的两倍（$2\times$），注入的标准差（standard deviation）等于 $|h_j|$ 的 $100\%$；当 $p = 0.8$ 时，存活激活放大为 $5\times$（$\textrm{std} = 2|h_j|$）。
- **二阶矩偏移：** 因为训练把 $\mathbb{E}[(h_j')^2]$ 放大了 $\frac{1}{1-p}$ 倍，把暂退法直接放在批量归一化之前，会使其运行方差在训练与推理之间发生偏移。
:::

::: {.col .fig}
@fig:ch04-mlp-dropout-variance
:::
:::
:::

::: {.slide title="自适应岭惩罚与非线性的测试时失配"}
[线性情形的精确性与 ReLU 近似]{.kicker}

确定性的测试时网络（$h_j' = h_j$）与训练期间抽到的 $2^h$ 个随机子网络之间是什么关系？

::: {.cols}
::: {.col}
**1. 线性层上精确的自适应岭惩罚：**

$$\mathbb{E}_{\boldsymbol{\xi}}\!\left[(\mathbf{w}^\top\mathbf{x}' + b - y)^2\right] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1 - p}\sum_{j=1}^d x_j^2 w_j^2$$

- 每个权重 $w_j^2$ 按其特征能量（feature energy）$x_j^2$ 的比例受罚（出现频繁的特征受到更强的正则化）。
:::

::: {.col}
**2. 非线性的期望失配（$\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$）：**

| $p = 0.5$ 时的 $(h_1', h_2')$ | $(0, 0)$ | $(2, 0)$ | $(0, 2)$ | $(2, 2)$ |
|:--|--:|--:|--:|--:|
| 预激活 $z = h_1' - h_2'$ | $0$ | $+2$ | $-2$ | $0$ |
| $\mathrm{ReLU}(z) = \max(z, 0)$ | $0$ | $2$ | $0$ | $0$ |

- 各抽稀 ReLU 的平均为 $\mathbb{E}[\mathrm{ReLU}(z)] = 0.5$，而确定性的测试网络给出 $\mathrm{ReLU}(\mathbb{E}[z]) = \mathrm{ReLU}(0) = 0$。
:::
:::
:::

::: {.slide title="用三行代码实现倒置暂退"}
[从零开始的层]{.kicker}

我们的 `dropout_layer(X, dropout)` 在 $[0, 1)$ 上抽取均匀随机数，保留 $\ge p$ 的元素，并按 $1 / (1 - p)$ 重缩放：

@dropout-implementation-from-scratch-1

@!dropout-implementation-from-scratch-2
:::

::: {.slide title="暂退法在多层感知机中的位置"}
[架构与模式切换]{.kicker}

我们把暂退法紧接在每个隐藏层的 ReLU 激活之后——**仅在训练期间**生效，验证与推理时则被旁路：

::: {.cols .vc}
::: {.col}
- **两隐藏层的 Fashion-MNIST 多层感知机：** $784 \to 256 \to 256 \to 10$（$269{,}322$ 个参数，He 初始化）。
- **逐层的暂退安排：** 靠近输入处暂退更弱（`dropout_1 = 0.2`），以保留原始特征信号；更深处更强（`dropout_2 = 0.5`），共适应的风险在那里最高。
- **反向传播（backward pass）自动带上掩码：** 由于 $h_j' = \frac{\xi_j}{1 - p}h_j$，自动微分（autograd）把流经被丢弃单元的梯度（gradient）乘以 $0$，把流经存活单元的梯度乘以 $\frac{1}{1 - p}$。
:::

::: {.col .fig .big}
![](../img/dropout2.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定义并训练 DropoutMLPScratch"}
[从零开始的模型]{.kicker}

在 `DropoutMLPScratch` 中，每一次 `dropout_layer` 调用都由框架的训练模式标志来控制：

@dropout-defining-the-model
:::

::: {.slide title="完整 Fashion-MNIST 上的 20 轮训练曲线"}
[全数据集基准]{.kicker}

在全部 $60{,}000$ 张图像上把 `DropoutMLPScratch` 训练 $20$ 轮，验证准确率达到 $\sim 87\%$：

::: {.cols .vc}
::: {.col}
- **为何训练损失一开始*高于*验证损失：** `train_loss` 是在带噪的抽稀网络上评估的（$p_1 = 0.2, p_2 = 0.5$），而 `val_loss` 使用的是干净、未加掩码的集成近似。
- **在 $60{,}000$ 张干净图像上几乎不过拟合：** 经过 $20$ 轮，即便未经正则化的多层感知机也几乎不过拟合整个数据集——要看到暂退法真正的效力，下一步就在标签噪声下检验。
:::

::: {.col .fig .big}
@!dropout-training
:::
:::
:::

::: {.slide title="用框架的 Dropout 层做简洁实现"}
[高层 API]{.kicker}

框架的 `Sequential` 容器在每个 `ReLU` 之后放入 `Dropout(p)` 模块，并在 `Trainer` 内于 `train` 与 `eval` 模式之间自动切换掩码：

@dropout-concise-implementation-1
:::

::: {.slide title="在 40% 标签污染下对抗记忆"}
[标签噪声压力测试]{.kicker}

在 $1{,}000$ 张图像的基准上，有 $40\%$ 的标签被重新抽取（$\sim 36\%$ 是错的）。我们以 $p = 0$ 与 $p = 0.5$ 把 `DropoutMLP` 训练 $200$ 轮：

::: {.cols .vc}
::: {.col}
- **无暂退法（$p = 0$，蓝色）：** 到第 100 轮记住错误标签的 $100\%$（`C0--`），并把验证准确率（`C0-`）从早期峰值拉低 $\sim 10$ 个点。
- **有暂退法（$p = 0.5$，橙色）：** 减慢对错误标签的记忆（`C1--`，到第 200 轮复现 $70$–$85\%$，且仍在上升），验证准确率（`C1-`）最终**高出 3 到 6 个百分点**。
:::

::: {.col .fig .big}
@!dropout-noisy-labels-2
:::
:::
:::

::: {.slide title="暂退法的三种互补解释"}
[理论视角]{.kicker}

::: {.cols .vc}
::: {.col}
- **自适应的噪声正则化：** 注入乘性方差 $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$，并按 $\propto \frac{p}{1-p}x_j^2 w_j^2$ 惩罚高能量的特征权重。
- **对抗共适应（Hinton 等人）：** 任意一对单元同时出现的概率为 $(1 - p)^2$（$p = 0.5$ 时为 $25\%$），从而拆散噪声标签上脆弱的多单元合谋。
- **隐式的子网络集成：** 在 $2^h$ 个抽稀子网络之间共享权重（我们这个两层多层感知机中有 $2^{512} \approx 10^{154}$ 个掩码）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-dropout-three-views
:::
:::
:::

::: {.slide title="何时使用暂退法，何时避开它"}
[现代工程准则]{.kicker}

::: {.cols .vc}
::: {.col}
- **小规模或含噪数据上的稠密层（dense layer）（$p \in [0.2, 0.5]$）：** 许多轮上很高的 $p/n$ 比值会带来强烈的共适应风险。
- **多轮的 Transformer（$p \approx 0.1$）对照单轮的大语言模型（large language model, LLM）（$p = 0.0$）：** 在数万亿词元（token）上做单遍预训练时，每一步看到的都是新数据，按轮积累的记忆无从建立。
- **避免直接放在批量归一化之前（$p = 0.0$）：** 训练时的二阶矩膨胀 $\frac{1}{1-p}$ 会使批量归一化的运行统计在训练与测试之间产生方差偏移（Li 等人，2019）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-dropout-guidelines
:::
:::
:::

::: {.slide title="概念检查：倒置暂退、搭档与方差"}
[检查]{.kicker}

检验你对暂退法的数学与系统行为掌握得如何：

1. **极端暂退（$p = 0.8$）：** 若某个隐藏单元的激活为 $h_j = 1.0$，并使用 $p = 0.8$ 的倒置暂退，存活单元取值多少，$\mathbb{E}[h_j']$ 与 $\mathrm{Var}[h_j']$ 又是多少？
2. **成对共适应的概率：** 在有 256 个单元、$p = 0.5$ 的隐藏层里，每个样例平均存活多少个单元？三个特定搭档单元 $(j_1, j_2, j_3)$ 在训练步的多大比例上*全部*同时活跃？
3. **忘记在测试时关闭暂退法：** 若验证时不小心把模型留在训练模式，会出现哪些症状？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **当 $p = 0.8$ 时：** 存活激活被缩放到 $1 / (1 - 0.8) = 5.0$（出现的时间占 $20\%$）。均值为 $\mathbb{E}[h_j'] = 0.2 \times 5.0 = 1.0$，方差为 $\mathrm{Var}[h_j'] = \frac{0.8}{0.2}(1.0)^2 = 4.0$（标准差为 $2.0 = 2|h_j|$）。
2. **搭档的存活：** 平均存活 $256 \times 0.5 = 128$ 个单元，任意三元组 $(j_1, j_2, j_3)$ 只在 $(1 - 0.5)^3 = 1/8 = 12.5\%$ 的步上同时出现。
3. **测试时的缺陷：** 验证预测在不同次调用之间不再确定，单次前向的准确率也会更低（除非对 $T \ge 20$ 次蒙特卡洛前向取平均）。
:::
:::

::: {.slide title="小结：暂退法正则化"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏的倒置掩码：** $h_j' = \frac{\xi_j h_j}{1 - p}$ 使训练期间保持 $\mathbb{E}[h_j'] = h_j$，因此测试时网络完全不做缩放地运行（$h_j' = h_j$）。
- **自适应正则化：** 注入乘性方差 $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$，在线性层上相当于按能量加权的 $\ell_2$ 惩罚。
- **经验上的影响：** 在 $40\%$ 的标签被污染的 Fashion-MNIST（$n = 1{,}000$）上，$p = 0.5$ 减慢对错误标签的记忆，并把验证准确率提高 $3$–$6$ 个百分点。
:::

::: {.col .fig .big}
@fig:ch04-mlp-dropout-summary
:::
:::
:::
