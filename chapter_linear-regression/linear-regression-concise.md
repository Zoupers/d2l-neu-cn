```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 线性回归的简洁实现（Concise Implementation of Linear Regression）
:label:`sec_linear_concise`

在 :numref:`sec_linear_scratch` 中，我们用原始张量（tensor）搭起线性回归（linear regression）的每一块：参数（parameter）的分配、仿射前向传播（affine forward pass）、平方损失（squared loss）、反向模式微分（reverse-mode differentiation）、小批量（minibatch）生成器，以及随机梯度下降（stochastic gradient descent, SGD）的更新步骤。在 :numref:`sec_oo-design` 中，我们把这些组件组织成可复用的基类（base class）`d2l.Module`、`d2l.DataModule` 和 `d2l.Trainer`，并验证了经由 `trainer.fit(model, data)` 训练（training）的 `LinearRegressionScratch` 复现了我们的基准（benchmark）结果。

亲手编写并测试原始的参数张量与更新规则，对一个只有 3 个参数的线性模型（linear model）来说十分直接；但 ResNet-50（:numref:`sec_resnet`）或 GPT（:numref:`sec_gpt`）这类现代架构（architecture），要在几十个层（layer）里管理从数百万到数十亿个参数，并用有状态的自适应优化器（stateful adaptive optimizer）来训练。因此，深度学习（deep learning）框架（framework）——PyTorch :cite:`Paszke.Gross.Massa.ea.2019`、JAX :cite:`Frostig.Johnson.Leary.2018`（连同 Flax 与 Optax）、TensorFlow :cite:`Abadi.Barham.Chen.ea.2016`，以及 MXNet :cite:`Chen.Li.Li.ea.2015`——开箱即提供针对硬件调优（hardware-tuned）的层、经过数值检验的损失原语（primitive），以及标准的优化器。本节要看的是，把这些高层构件（building block）接进 `d2l.Module` 和 `d2l.Trainer` 之后，线性回归可以表达得有多么简洁。

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #linear-regression-concise-concise-implementation-of-linear-regression}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 全连接层（The Fully Connected Layer）

在我们的简洁实现（concise implementation）里，子类 `LinearRegression(d2l.Module)` 包住一个内置的全连接层（fully connected layer），它只有一个输出单元（output unit），权重（weight）从 $\mathcal{N}(0, 0.01^2)$ 初始化，偏置（bias）则置为零。

:begin_tab:`pytorch`
PyTorch 的 `nn.LazyLinear(1)` 在构造时只需要输出维度，并在第一次前向传播时自动推断输入特征（feature）的个数 $d$。
:end_tab:

:begin_tab:`mxnet`
Gluon 的 `nn.Dense(1)` 同样在第一个小批量通过时，延迟（lazy）推断其输入维度。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `layers.Dense(1)` 也在第一次调用时延迟推断其输入宽度。
:end_tab:

:begin_tab:`jax`
Flax NNX 的层在构造时就急切（eager）分配参数，因此 `nnx.Linear` 同时接收输入维度（`num_inputs`，我们设为 `2`）和输出维度（`1`）。
:end_tab:

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab pytorch
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.LazyLinear(1)

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)
```

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab mxnet
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Dense(1)
        self.net.initialize(init.Normal(sigma=0.01))
```

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab tensorflow
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()
        init = tf.initializers.RandomNormal(stddev=0.01)
        self.net = tf.keras.layers.Dense(1, kernel_initializer=init)
```

```{.python .input #linear-regression-concise-defining-the-model-1}
%%tab jax
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, num_inputs, lr, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = nnx.Linear(
            num_inputs, 1, kernel_init=nnx.initializers.normal(0.01),
            rngs=rngs)
```

注意，`LinearRegression` 甚至不必定义 `forward`：它继承 :numref:`sec_oo-design` 中的 `Module.forward`，而该方法直接委托给 `self.net(X)`。

## 损失函数（The Loss Function）

我们不再手写 $(\hat{y} - y)^2 / 2$，而是把 `loss` 委托给框架内置的均方误差（mean squared error, MSE）原语。标准均方误差省去了我们从零开始（from scratch）的损失里的 $\frac{1}{2}$ 因子，因此它是从零开始那个值的两倍，并在 $\sigma^2 = 10^{-4}$ 而不是 $\sigma^2 / 2$ 处趋于平稳。

:begin_tab:`mxnet`
MXNet 的 `gluon.loss.L2Loss` 已经包含 $\frac{1}{2}$ 因子，因此我们把它乘以 $2$，使之与标准均方误差一致。
:end_tab:

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab pytorch
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    fn = nn.MSELoss()
    return fn(y_hat, y)
```

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab mxnet
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    fn = gluon.loss.L2Loss()
    return 2 * fn(y_hat, y).mean()  # L2Loss includes the 1/2
```

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab tensorflow
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    fn = tf.keras.losses.MeanSquaredError()
    return fn(y, y_hat)
```

```{.python .input #linear-regression-concise-defining-the-loss-function}
%%tab jax
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    return optax.squared_error(y_hat, y).mean()
```

## 优化器（The Optimizer）

类似地，`configure_optimizers` 返回框架内置的小批量随机梯度下降优化器，并把它接到模块（module）已注册的参数与学习率（learning rate）`self.lr` 上：

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab pytorch
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return torch.optim.SGD(self.parameters(), self.lr)
```

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab tensorflow
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return tf.keras.optimizers.SGD(self.lr)
```

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab jax
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return optax.sgd(self.lr)
```

```{.python .input #linear-regression-concise-defining-the-optimization-algorithm}
%%tab mxnet
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return gluon.Trainer(self.collect_params(),
                         'sgd', {'learning_rate': self.lr})
```

## 用框架组件训练（Training with Framework Components）

定义好 `LinearRegression` 之后，训练就简化为实例化数据模块和模型，以及 `d2l.Trainer(max_epochs=10)`，然后调用 `trainer.fit(model, data)`。模型的学习率取 $\eta = 0.015$，即把我们从零开始时的学习率 $\eta = 0.03$ 减半，用以补偿加倍后的均方误差梯度（gradient）：

```{.python .input #linear-regression-concise-training-1}
%%tab pytorch
data = d2l.SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
model = LinearRegression(lr=0.015)
model(data.X[:1])  # Creates the parameters of the lazy layer
model.net.apply(model.weight_init)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

```{.python .input #linear-regression-concise-training-1}
%%tab mxnet, tensorflow
data = d2l.SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
model = LinearRegression(lr=0.015)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

```{.python .input #linear-regression-concise-training-1}
%%tab jax
data = d2l.SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
model = LinearRegression(2, lr=0.015)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

```{.python .input #linear-regression-concise-training-4}
print(f"validation loss: {trainer.history['val_loss'][-1]:.2e}")
```

最终的验证损失（validation loss）与理论噪声下限（noise floor）$\sigma^2 = 10^{-4}$ 的相对差距大约在 $3\%$ 以内，与我们从零开始的实现一致。我们再加一个小的辅助方法 `get_w_b`，从框架的层中取出学到的权重张量与偏置，并把它们同 $(\mathbf{w}^*, b^*)$ 比较：

```{.python .input #linear-regression-concise-training-2}
%%tab pytorch
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.weight.detach(), self.net.bias.detach()
```

```{.python .input #linear-regression-concise-training-2}
%%tab mxnet
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.weight.data(), self.net.bias.data()
```

```{.python .input #linear-regression-concise-training-2}
%%tab tensorflow
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.kernel, self.net.bias
```

```{.python .input #linear-regression-concise-training-2}
%%tab jax
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.kernel[...], self.net.bias[...]
```

```{.python .input #linear-regression-concise-training-3}
w, b = model.get_w_b()
w_error = d2l.numpy(d2l.reshape(w, data.w.shape) - data.w)
b_error = d2l.numpy(b - data.b)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

$\hat{\mathbf{w}}$ 与 $\hat{b}$ 的误差再次保持在大约千分之一以内，与从零开始的那次运行相符。占主导的误差来源是相同的，不论这层出自谁的手笔：一是散布在 $1{,}000$ 个样例（example）上的标签（label）噪声，二是 $10$ 轮（epoch）之后剩余的距离。

前三节里我们所核对的一切，都倚仗知道真值（ground truth）参数；在真实的数据集（dataset）上，我们从来没有这种奢侈。在 :numref:`sec_generalization_basics` 中，我们转而讨论如何严格依据留出数据（held-out data）来评判模型。

## 小结

使用高层框架的应用程序接口（API），线性回归就归结为 `d2l.Module` 子类里的单个稠密层（dense layer）：这个子类把 `loss` 委托给内置的均方误差，把 `configure_optimizers` 委托给内置的随机梯度下降。由于标准均方误差省去了我们从零开始的目标（objective）里的 $\frac{1}{2}$ 因子，损失（在 $\sigma^2 = 10^{-4}$ 处进入平台）及其梯度都会加倍，因此把学习率减半为 $\eta = 0.015$，就能复现从零开始的实现中的参数更新。由于 `LinearRegression` 满足 `d2l.Module` 的约定（contract），`d2l.Trainer` 拟合它时，无须对数据流水线（data pipeline）或训练循环（training loop）做任何改动。

## 练习

1. [code] **没有偏置的层。** 用一个没有偏置的层来构建 `LinearRegression`（每个框架的稠密层都有一个用来关闭偏置的参数），并按本节的做法训练它。
    1. 训练之前，利用 :numref:`sec_linear_scratch` 中的期望平方误差（expected squared error）公式（计入均方误差里的因子 $2$），预测验证损失趋于平稳的取值，然后核对自己的预测。
    1. 预测权重会收敛（convergence）到什么值，以及它们最终距 $\mathbf{w}^*$ 有多远。由于这些特征的均值为零，缺失的偏置作用在权重上时，就像标准差（standard deviation）为 $b^* = 4.2$ 的标签噪声；它既进入 :numref:`subsec_synthetic-regression-data-recovery` 的估计误差（estimation error），也进入小批量随机梯度下降（:numref:`sec_linear_regression`）的噪声球（noise ball）。把你的预测与训练所得权重的误差相比较。
   :exlabel:`ex_linear-regression-concise-no-bias`

1. [code] **多个输出。** 把 `LinearRegression` 里该层的输出宽度从 1 改为 2。构造 `data` 之后，给 `data.y` 追加第二列标签 $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$，这一列由 `data.X` 按你选定的生成参数、以及同样大小的噪声计算得到。
    1. 证明：对两个输出求和的平方损失可以拆成两个彼此独立的线性回归，每个输出对应一个。由此得出，为一个输出学到的参数并不依赖于另一个输出的标签。
    1. 框架的损失会对一个小批量 $\mathcal{B}$ 的 $|\mathcal{B}| \times 2$ 误差矩阵中的每一个元素取平均，而不是只对其中的样例取平均。请指出每个输出的参数梯度相对于单输出模型会缩小到几分之一，以及哪一个学习率能够复现单输出的训练过程。用相同的初始参数、在相同的小批量上训练两个模型，以此确认。

1. [code] **特征尺度（feature scale）与步长（step size）。** 构造 `data` 之后把 `data.X` 的第一列乘以 100，并保持 `data.y` 不变，使该特征的生成权重变为 $0.02$。回忆练习 :exref:`ex_linear-regression-scratch-stability`：一旦 $\eta$ 超过 $2/\mu_{\max}$，梯度下降（gradient descent）就会发散（diverge），其中 $\mu_{\max}$ 是损失的黑塞矩阵（Hessian）$\mathbf{H}$ 的最大特征值（eigenvalue）。
    1. 对 `LinearRegression.loss` 计算 $\mathbf{H}$，并估计重新缩放（rescaling）前后它的特征值。
    1. 预测重新缩放前后、能使训练不发散的最大学习率，并在这些学习率附近训练，以核验两个预测。
    1. 在略低于新上限的学习率处，预测第二个权重需要多少次更新才能把误差降为原来的百分之一，并把预测与实测相比较。然后像 :numref:`sec_pandas` 中那样把重新缩放后的特征标准化（standardize），并说明 `lr=0.015` 再次有效。

1. [code] **优化误差（optimization error）与估计误差。** ● 在 `SyntheticRegressionData` 上以 `lr=0.015`、`max_epochs=10` 训练 `LinearRegression`，`num_train` 依次取 $5, 50, 500, 5{,}000$，且 `batch_size=min(32, num_train)`。对每一次运行，比较训练所得权重到生成权重 $\mathbf{w}^*$（保存在 `data.w` 中）的距离 $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$，与同一份训练数据上最小二乘（least squares）解的同一距离；该最小二乘解按恢复小节（:numref:`subsec_synthetic-regression-data-recovery`）中的方式计算。
    1. 数出每次运行里的参数更新次数，并解释每一个 `num_train` 下这两种误差之比。
    1. 找出经过多少轮之后，`num_train=5` 的那次运行会落到其最小二乘误差的两倍以内。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/44)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/45)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/204)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17977)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.5]{.kicker}

线性回归的简洁实现<br>
**框架层 · 延迟形状推断（lazy shape inference） · 均方误差的损失缩放（loss scaling） · 内置优化器 · Trainer 的复用**
:::
:::

::: {.slide title="为何把从零开始的代码换成简洁的框架 API"}
[扩展到深度网络（deep network）]{.kicker}

::: {.cols .vc}
::: {.col}
- **针对硬件调优的层：** 用框架的单个稠密层，取代手工分配的 `w, b` 以及 `matmul(X, w) + b`。
- **经过检验的损失与优化器：** 用框架内置的均方误差和 `SGD`，取代手工的 `squared_loss` 与参数循环。
- **Trainer 零改动：** 复用面向对象设计（object-oriented design）那一节里完全相同的 `SyntheticRegressionData` 和 `d2l.Trainer`。
:::

::: {.col .fig .big}
@fig:ch02-lr-scratch-to-concise
:::
:::
:::

::: {.slide title="简洁模型：单个全连接层" except="jax"}
[框架层 API]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-defining-the-model-1

- **继承来的 `forward` 与延迟形状推断：** `d2l.Module.forward(X)` 直接委托给 `self.net(X)`；框架的稠密层在第一个小批量上自动推断输入维度 $d = 2$。
:::

::: {.col .fig}
@fig:ch02-lr-lazy-linear
:::
:::
:::

::: {.slide title="简洁模型：单个全连接层" only="jax"}
[框架层 API]{.kicker}

@linear-regression-concise-defining-the-model-1

- **继承来的 `forward` 与急切的形状：** `d2l.Module.forward(X)` 直接委托给 `self.net(X)`；`nnx.Linear` 在构造时分配参数，因此我们把输入维度 $d = 2$ 显式传进去。
:::

::: {.slide title="参数初始化：小的高斯（Gaussian）权重、零偏置" only="pytorch"}
[权重与偏置的初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **延迟层（`LazyLinear`）：** 先用一次哑调用（dummy call）`model(data.X[:1])` 物化（materialize）形状，再对权重施加 `normal_(0, 0.01)`，对偏置施加 `zeros_`。

@-linear-regression-concise-training-1
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@pytorch
:::
:::
:::

::: {.slide title="参数初始化：小的高斯权重、零偏置" only="tensorflow"}
[权重与偏置的初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **延迟初始化器（deferred initializer，`Dense`）：** 在构造时挂上 `RandomNormal(stddev=0.01)`；权重在第一个小批量上物化，偏置从零开始。
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@tensorflow
:::
:::
:::

::: {.slide title="参数初始化：小的高斯权重、零偏置" only="mxnet"}
[权重与偏置的初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **延迟初始化器（`Dense`）：** 在构造时挂上 `init.Normal(0.01)`；权重在第一个小批量上物化，偏置从零开始。
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@mxnet
:::
:::
:::

::: {.slide title="参数初始化：小的高斯权重、零偏置" only="jax"}
[权重与偏置的初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **急切层（`nnx.Linear`）：** 在构造时用 `num_inputs=2`、`kernel_init=normal(0.01)` 和 `rngs` 分配数组；偏置从零开始。
:::

::: {.col .fig .big}
@fig:ch02-lr-lazy-vs-eager@jax
:::
:::
:::

::: {.slide title="框架的均方误差损失，以及把学习率减半"}
[损失缩放与超参数（hyperparameter）的耦合]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-defining-the-loss-function

- **为何把 $\eta$ 从 $0.03$ 减半到 $0.015$：** 框架的标准均方误差省去了我们的 $\frac{1}{2}$ 因子，于是损失值（下限为 $\sigma^2 = 10^{-4}$）及其梯度（$2\mathbf{g}$）都加倍；把学习率取为 $\eta = 0.015$ 之后，$-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ 就与我们从零开始的那一步完全相同。
:::

::: {.col .fig}
@fig:ch02-lr-mse-halving
:::
:::
:::

::: {.slide title="配置内置的框架优化器"}
[优化器抽象]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-defining-the-optimization-algorithm

- **参数的自动发现：** 框架通过遍历模块树（module tree）收集每一个已注册的参数，因此优化器不需要一份手工编制的张量清单。
:::

::: {.col .fig}
@fig:ch02-lr-param-discovery
:::
:::
:::

::: {.slide title="用框架部件训练并恢复参数"}
[端到端（end-to-end）的简洁执行]{.kicker}

用 `d2l.Trainer(max_epochs=10)` 拟合 `LinearRegression(lr=0.015)`，复现了每一轮恰好 $7\times$ 的收敛，以及大约 $10^{-3}$ 以内的参数恢复（parameter recovery）：

::: {.cols .vc}
::: {.col}
@-linear-regression-concise-training-1

@!linear-regression-concise-training-4

- **下限在 $\sigma^2 = 10^{-4}$：** 因为框架均方误差省去了 $\frac{1}{2}$ 因子，损失稳定在 $\sigma^2 = 10^{-4}$。其平方根 $\sqrt{10^{-4}} = 0.01 = \sigma$ 就是以标签为单位的均方根（root-mean-square）预测误差。
:::

::: {.col .fig}
@!linear-regression-concise-training-1
:::
:::
:::

::: {.slide title="取出并核验学到的层参数"}
[查看框架层的权重]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-concise-training-2

@!linear-regression-concise-training-3

- **与真值相符：** 权重和偏置都在几个 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 以内与 $(\mathbf{w}^*, b^*)$ 相符。
:::

::: {.col .fig}
@fig:ch02-lr-get-wb
:::
:::
:::

::: {.slide title="三层抽象：从零开始 → 面向对象的从零开始 → 简洁实现"}
[本章的教学递进]{.kicker}

::: {.cols .vc}
::: {.col}
- **裸函数：** 原始张量 `w, b`，手工的 `linreg` 与 `squared_loss`，一次手工的反向传播（backpropagation），以及单遍的 `minibatches` 生成器。
- **面向对象的从零开始（`LinearRegressionScratch`）：** 把原始张量和自定义的 `SGD(lr=0.03)` 包进 `d2l.Module`，经由 `SyntheticRegressionData` 和 `d2l.Trainer` 来训练。
- **简洁实现（`LinearRegression`）：** 换上框架的稠密层、内置均方误差和内置的 `SGD(lr=0.015)`，同时原样复用 `DataModule` 与 `Trainer`。
:::

::: {.col .fig .big}
@fig:ch02-lr-three-tiers
:::
:::
:::

::: {.slide title="概念检查：损失缩放、缺失的偏置与多输出"}
[检验你的理解]{.kicker}

用下面三个问题，检验你对框架的层与损失约定的理解：

1. **为何简洁实现的损失平台要高出一倍：** 为什么我们的简洁实现会在 $10^{-4}$ 附近进入平台，而从零开始的运行在完全相同的合成（synthetic）生成器上却在 $5 \times 10^{-5}$ 附近进入平台？
2. **省去偏置（`bias=False`）：** 如果在我们的数据集上关闭 `LinearRegression` 的偏置，其中 $b^* = 4.2$，特征为零均值（zero-mean）且 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$，验证均方误差会在什么数值进入平台？
3. **双输出均方误差的缩放：** 如果 `LinearRegression` 预测 $2$ 个输出而不是 $1$ 个，框架均方误差会对残差（residual）矩阵的全部 $2|\mathcal{B}|$ 个元素取平均。这会如何影响每个输出的梯度，以及等价的学习率？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 框架均方误差计算的是 $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$，其中不含我们的 $\frac{1}{2}$ 因子，因此在真实参数处，其期望值是 $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$，而不是 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$。
2. 因为 $\mathbb{E}[\mathbf{x}] = \mathbf{0}$，权重仍会收敛到 $\mathbf{w}^* = (2, -3.4)^\top$ 附近，而未被建模的截距（intercept）$b^* = 4.2$ 留在每一个残差里，把均方误差的下限抬到 $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$。
3. 除以 $2|\mathcal{B}|$ 而不是 $|\mathcal{B}|$，会使关于每个输出的参数的梯度减半，因此把学习率加倍到 $\eta = 0.03$ 就能恢复单输出的步长。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 组件 | 从零开始 | 简洁框架 | 关键不变性 / 要点 |
|---|---|---|---|
| **模型与参数** | `LinearRegressionScratch`（`self.w`、`self.b`） | `LinearRegression`（框架的稠密层） | 继承 `Module.forward(X) -> self.net(X)` |
| **损失函数** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | 内置均方误差 | 省去 $1/2 \implies$ 损失与梯度均为 $2\times$ |
| **优化器与步长** | 自定义的 `SGD`，$\eta = 0.03$ | 内置的 `SGD`，$\eta = 0.015$ | 把 $\eta$ 减半，参数更新 $-\eta\nabla L$ 保持不变 |
| **噪声下限与恢复** | 下限 $\sigma^2/2 = 5 \times 10^{-5}$ | 下限 $\sigma^2 = 10^{-4}$（$\sqrt{\text{MSE}} = \sigma = 0.01$） | 两者都在 $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ 以内恢复 $(\mathbf{w}^*, b^*)$ |
:::
