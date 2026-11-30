```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 面向对象设计的实现（Object-Oriented Design for Implementation）
:label:`sec_oo-design`

在 :numref:`sec_linear_scratch` 中，我们用原始张量（tensor）实现了线性回归（linear regression），并用一个独立的十二行 `train` 函数训练（training）它，该函数直接接到一个模型（model）和一个数据集（dataset）上。继续走向多层感知机（multilayer perceptron）、卷积神经网络（convolutional neural network）、循环神经网络（recurrent neural network）和 Transformer 时，若在每一节都重写数据加载器（data loader）、轮（epoch）循环、指标（metric）平均器和实时绘图（live plot），新想法就会被重复的底层杂务埋没。

为了把重点放在建模上，同时让训练脚手架（training harness）的每一行都保持透明、可修改，我们围绕三个清晰的面向对象（object-oriented）抽象来组织 `d2l` 库（:numref:`fig_oo_design`），其灵感来自 PyTorch Lightning 这类框架（framework） :cite:`Falcon.ea.2019`：

1. **`Module`（模型）：**保存可训练的参数（parameter），定义前向传播（forward pass）`forward`，用 `loss` 计算损失（loss），指定 `training_step` 与 `validation_step`，并通过 `configure_optimizers` 返回其优化器（optimizer）。
2. **`DataModule`（数据）：**封装数据集的下载、预处理（preprocessing）与划分（split），并暴露可迭代对象（iterable）`train_dataloader()` 与 `val_dataloader()`。
3. **`Trainer`（训练循环）：**把任意 `Module` 接到任意 `DataModule` 上，逐轮运行小批量（minibatch）的训练与验证（validation），跨批量（batch）对指标取平均，并在进度板（progress board）`ProgressBoard` 上绘制实时学习曲线（learning curve）。

![`d2l` 训练脚手架的三个核心类（class）：`DataModule` 提供训练与验证小批量，`Module` 定义模型、损失和优化器，`Trainer` 驱动训练循环与验证循环。](../img/mdl-linreg-oo-classes.svg)
:label:`fig_oo_design`

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #oo-design-object-oriented-design-for-implementation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #oo-design-object-oriented-design-for-implementation-1}
import collections
```

## 工具（Utilities）
:label:`oo-design-utilities`

在构建三个核心类之前，我们引入两个小的 Python 工具，让笔记本（notebook）里的定义保持可读、自包含：

1. **`@add_to_class(Class)`：**在教科书或笔记本里，把一个 60 行的类放进一个巨大的代码块，就很难在每个方法（method）出现时加以解释。装饰器（decorator）`@add_to_class(Class)` 让我们先定义类的骨架，再在后面的代码单元格（code cell）里逐步挂上新方法。
2. **`HyperParameters`（`save_hyperparameters()`）：**在每个 `__init__` 方法开头写 `self.a = a; self.b = b; ...` 纯属样板代码（boilerplate）。继承 `HyperParameters` 并调用 `self.save_hyperparameters()`，会检查调用方的栈帧（stack frame），并自动把每个 `__init__` 参数（除 `ignore` 中列出的以外）绑定为 `self` 上的属性（attribute）。

```{.python .input #oo-design-utilities-1}
def add_to_class(Class):  #@save
    """Register functions as methods in created class."""
    def wrapper(obj):
        setattr(Class, obj.__name__, obj)
        return obj
    return wrapper
```

让我们在一个玩具类 `A` 和一个已经实例化的对象（object）`a` 上试一试：

```{.python .input #oo-design-utilities-2}
class A:
    def __init__(self):
        self.b = 1

a = A()
```

现在我们在另一个单元格里挂上新方法 `do`。因为 Python 在调用时才到类上解析方法，已有的实例（instance）`a` 立刻就能使用 `do`：

```{.python .input #oo-design-utilities-3}
@add_to_class(A)
def do(self):
    print('Instance attribute "b" is', self.b)

a.do()
```

第二个辅助工具去掉构造函数（constructor）里的样板代码，否则构造函数会被 `self.lr = lr` 和 `self.batch_size = batch_size` 这类重复赋值占满。因为深度学习（deep learning）里的大多数构造函数参数都是超参数（hyperparameter），我们继承 `d2l.HyperParameters` 并调用 `self.save_hyperparameters()`，它会自动把每个构造函数参数（除 `ignore` 中列出的以外）绑定为 `self` 上的属性。其内部使用 Python 的 `inspect` 模块检查调用栈帧；实现位于 :numref:`sec_utils`。

```{.python .input #oo-design-utilities-5}
class B(d2l.HyperParameters):
    def __init__(self, a, b, c):
        self.save_hyperparameters(ignore=['c'])
        print('self.a =', self.a, 'self.b =', self.b)
        print('self.c exists:', hasattr(self, 'c'))

b = B(a=1, b=2, c=3)
```

本节余下部分构建的每个类都继承 `HyperParameters`。

## 模型（Models）
:label:`subsec_oo-design-models`

`Module` 类是我们实现的每个模型的基类（base class）。它同时继承框架原生的神经网络（neural network）容器以及 `d2l.HyperParameters`。默认情况下：

- 调用 `model(X)` 会调用 `model.forward(X)`。
- `training_step(batch)` 把特征（feature）`batch[:-1]` 送入模型，将预测（prediction）与标签（label）`batch[-1]` 比较，并返回该小批量的平均损失；后面的模型可以改为返回包含 `'loss'` 的指标字典（dictionary）。
- `validation_step(batch)` 在验证数据的一个小批量上计算同一损失（在 :numref:`sec_softmax_scratch` 中，`Classifier` 会重写 `validation_step`，同时报告 `'loss'` 与 `'acc'`）。
- 辅助函数 `as_metrics` 把任意单个标量（scalar）或字典返回值规范成指标字典，以便 `Trainer` 统一记录任意具名的量。

:begin_tab:`mxnet`
在 MXNet 中，该容器是 `nn.Block`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，该容器是 `nn.Module`。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 中，该容器是 `tf.keras.Model`。
:end_tab:

:begin_tab:`jax`
在 JAX 中，该容器是 Flax 的 `nnx.Module`。
:end_tab:

```{.python .input #oo-design-models}
%%tab pytorch
class Module(nn.Module, d2l.HyperParameters):  #@save
    """The base class of models."""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

```{.python .input #oo-design-models}
%%tab mxnet
class Module(nn.Block, d2l.HyperParameters):  #@save
    """The base class of models."""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

```{.python .input #oo-design-models}
%%tab tensorflow
class Module(tf.keras.Model, d2l.HyperParameters):  #@save
    """The base class of models."""
    def __init__(self):
        super().__init__()
        self.training = None
        self.__dict__.pop('loss', None)

    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def call(self, X, *args, training=None, **kwargs):
        if training is not None:
            self.training = training
        return self.forward(X, *args, **kwargs)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1], training=True), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1], training=False), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

```{.python .input #oo-design-models}
%%tab jax
class Module(nnx.Module, d2l.HyperParameters):  #@save
    """The base class of models."""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X, *args, **kwargs):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X, *args, **kwargs)

    def __call__(self, X, *args, **kwargs):
        return self.forward(X, *args, **kwargs)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

按照约定（convention），每个小批量都是一个元组（tuple），其最后一个元素是标签张量，前面的元素是模型输入。`training_step` 与 `validation_step` 都把 `*batch[:-1]` 解包送入 `self(...)`，对照 `batch[-1]` 计算损失，然后只*返回*结果——自己不做打印、绘图或日志（logging）。让模型完全不感知训练器（trainer），是有意的设计：任何自定义循环都可以训练或评估（evaluation）一个 `Module`，而不会有隐藏的副作用（side effect）。

在本章中，每一步返回单个标量，即小批量平均损失。从 :numref:`sec_softmax_scratch` 起，步骤也可以返回一个把指标名映射到小批量均值的字典（始终包含 `'loss'`，以及 `'acc'` 这类量）。小小的辅助函数 `as_metrics` 把裸标量损失规范成 `{'loss': out}`，使训练器对两种返回统一处理。

```{.python .input #oo-design-models-1}
def as_metrics(out):  #@save
    """A step returns a loss or a dict of metrics; return a dict."""
    return out if isinstance(out, dict) else {'loss': out}
```

### 作为 Module 的线性回归（Linear Regression as a Module）

为了在使用框架内置层（layer）之前看清 `Module` 如何工作，我们把从零开始（from scratch）的线性回归参数 $(\mathbf{w}, b)$、前向传播、平方损失（squared loss），以及从零开始的随机梯度下降（stochastic gradient descent, SGD）更新器，包装进 `LinearRegressionScratch(d2l.Module)`：

```{.python .input #linear-regression-scratch-defining-the-model-1  n=6}
%%tab pytorch
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.w = nn.Parameter(d2l.normal(0, sigma, (num_inputs, 1)))
        self.b = nn.Parameter(d2l.zeros(1))
```

```{.python .input #linear-regression-scratch-defining-the-model-1  n=6}
%%tab mxnet
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.w = gluon.Parameter('w', shape=(num_inputs, 1),
                                 init=init.Normal(sigma))
        self.b = gluon.Parameter('b', shape=(1,), init=init.Zero())
        self.initialize()
```

```{.python .input #linear-regression-scratch-defining-the-model-1  n=6}
%%tab tensorflow
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal(mean=0, stddev=sigma)
        self.w = self.add_weight(name='w', shape=(num_inputs, 1),
                                 initializer=normal)
        self.b = self.add_weight(name='b', shape=(1,), initializer='zeros')
```

```{.python .input #linear-regression-scratch-defining-the-model-1  n=7}
%%tab jax
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.w = nnx.Param(
            rngs.params.normal((num_inputs, 1)) * sigma)
        self.b = nnx.Param(jnp.zeros(1))
```

接下来我们挂上 `forward` 与 `loss`——与 :numref:`sec_linear_scratch` 中的 `linreg` 和 `squared_loss` 相同，只是从模型实例上读取 `self.w` 和 `self.b`。

```{.python .input #linear-regression-scratch-defining-the-model-2  n=8}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(LinearRegressionScratch)  #@save
def forward(self, X):
    return d2l.matmul(X, self.w) + self.b
```

```{.python .input #linear-regression-scratch-defining-the-model-2}
%%tab mxnet
@d2l.add_to_class(LinearRegressionScratch)  #@save
def forward(self, X):
    return d2l.matmul(X, self.w.data()) + self.b.data()
```

```{.python .input #linear-regression-scratch-defining-the-loss-function  n=9}
@d2l.add_to_class(LinearRegressionScratch)  #@save
def loss(self, y_hat, y):
    l = (y_hat - d2l.reshape(y, (-1, 1))) ** 2 / 2
    return d2l.reduce_mean(l)
```

接下来，我们把从零开始的小批量随机梯度下降更新规则包装成可复用的 `SGD(d2l.HyperParameters)` 类，并由 `LinearRegressionScratch.configure_optimizers` 返回它：

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=11}
%%tab mxnet
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    def __init__(self, params, lr):
        self.save_hyperparameters()

    def step(self, _):
        for param in self.params:
            param -= self.lr * param.grad
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=11}
%%tab pytorch
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    def __init__(self, params, lr):
        self.save_hyperparameters()

    def step(self):
        for param in self.params:
            param -= self.lr * param.grad

    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=12}
%%tab tensorflow
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    def __init__(self, lr):
        self.save_hyperparameters()

    def apply_gradients(self, grads_and_vars):
        for grad, param in grads_and_vars:
            param.assign_sub(self.lr * grad)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-1  n=13}
%%tab jax
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    # An optax optimizer is a pair of pure functions: `init` creates the
    # optimizer state, and `update` turns gradients into parameter updates.
    def __init__(self, lr):
        self.save_hyperparameters()

    def init(self, params):
        del params  # SGD keeps no state
        return optax.EmptyState()

    def update(self, updates, state, params=None):
        del params
        updates = jax.tree_util.tree_map(lambda g: -self.lr * g, updates)
        return updates, state
```

最后，`configure_optimizers` 把模型接到我们的 `SGD` 优化器上：

:begin_tab:`mxnet`
我们把 `.data()` 返回的底层数组（array）传给 `SGD`，反向传播（backpropagation）期间梯度（gradient）会写入这些数组的 `.grad` 属性。
:end_tab:

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab pytorch
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD([self.w, self.b], self.lr)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab tensorflow
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD(self.lr)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab jax
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD(self.lr)
```

```{.python .input #linear-regression-scratch-defining-the-optimization-algorithm-2  n=14}
%%tab mxnet
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD([self.w.data(), self.b.data()], self.lr)
```

## 数据（Data）
:label:`oo-design-data`

`DataModule` 基类是 `Module` 在数据集一侧的对应物。每个具体的数据集子类（subclass）实现 `train_dataloader()` 与 `val_dataloader()`（通常两者都委托给 `get_dataloader(train=True/False)`）：

```{.python .input #oo-design-data}
class DataModule(d2l.HyperParameters):  #@save
    """The base class of data."""
    def __init__(self, root='../data', num_workers=4):
        self.save_hyperparameters()

    def get_dataloader(self, train):
        raise NotImplementedError

    def train_dataloader(self):
        return self.get_dataloader(train=True)

    def val_dataloader(self):
        return self.get_dataloader(train=False)
```

我们把 :numref:`sec_synthetic-regression-data` 中的合成（synthetic）回归生成器（generator）包装成 `SyntheticRegressionData(d2l.DataModule)`。它预先生成 `num_train + num_val` 个样本（example），默认是 1,000 个训练样本和 1,000 个验证样本，以便 `Trainer` 在每一轮之后同时跟踪训练损失和留出（held-out）验证损失：

```{.python .input #synthetic-regression-data-generating-the-dataset-1}
%%tab pytorch, tensorflow, mxnet
class SyntheticRegressionData(d2l.DataModule):  #@save
    """Synthetic data for linear regression."""
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000,
                 batch_size=32):
        super().__init__()
        self.save_hyperparameters()
        self.X, self.y = d2l.synthetic_data(w, b, noise, num_train + num_val)
```

```{.python .input #synthetic-regression-data-generating-the-dataset-1}
%%tab jax
class SyntheticRegressionData(d2l.DataModule):  #@save
    """Synthetic data for linear regression."""
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000,
                 batch_size=32, key=None):
        super().__init__()
        self.save_hyperparameters()
        key = d2l.get_key() if key is None else key  # A new dataset per run
        self.X, self.y = d2l.synthetic_data(w, b, noise, num_train + num_val,
                                            key)
```

### 每一轮一个加载器（A Loader for Every Epoch）

在 `get_dataloader` 内部，我们需要一个每一轮可以迭代一次的对象——在每一轮开始时重新打乱（reshuffle）训练划分，同时按确定性（deterministic）顺序读取验证划分。`get_tensorloader` 方法用该划分的张量来构建它。

:begin_tab:`jax, mxnet`
我们把这个对象从零写成 `ArrayLoader` 类，包装 :numref:`sec_linear_scratch` 中逐切片（slice）的下标置换（permutation）逻辑：
:end_tab:

```{.python .input #synthetic-regression-data-reusable-data-loaders-1}
%%tab jax
class ArrayLoader:  #@save
    """Minibatches of in-memory arrays, reshuffled each pass if shuffle."""
    def __init__(self, arrays, batch_size, shuffle=False, drop_last=False,
                 key=None):
        self.arrays = tuple(np.asarray(a) for a in arrays)  # On the host
        self.batch_size, self.shuffle = batch_size, shuffle
        self.drop_last = drop_last
        if shuffle and key is None:  # A new order on each run
            key = d2l.get_key()
        self.key = key

    def __len__(self):
        n = len(self.arrays[0])
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.arrays[0])
        if self.shuffle:  # A new key, and hence a new order, on every pass
            self.key, key = jax.random.split(self.key)
            order = np.asarray(jax.random.permutation(key, n))
        else:
            order = np.arange(n)
        for i in range(len(self)):
            start = i * self.batch_size
            batch_indices = order[start : start + self.batch_size]
            yield tuple(a[batch_indices] for a in self.arrays)
```

```{.python .input #synthetic-regression-data-reusable-data-loaders-1}
%%tab mxnet
class ArrayLoader:  #@save
    """Minibatches of in-memory arrays, reshuffled each pass if shuffle."""
    def __init__(self, arrays, batch_size, shuffle=False, drop_last=False):
        self.arrays = tuple(arrays)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.drop_last = drop_last

    def __len__(self):
        n = len(self.arrays[0])
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = mnp.arange(len(self.arrays[0]), dtype='int32')
        if self.shuffle:  # A new random order on every pass
            mnp.random.shuffle(order)
        for i in range(len(self)):
            start = i * self.batch_size
            batch_indices = order[start : start + self.batch_size]
            yield tuple(a[batch_indices] for a in self.arrays)
```

:begin_tab:`pytorch`
`TensorDataset` 沿最前面的那条样本轴对齐张量，`DataLoader` 把它们切成小批量，并在 `shuffle=True` 时于每一次遍历自动重新打乱。
:end_tab:

:begin_tab:`tensorflow`
`from_tensor_slices` 跨张量配对样本，`shuffle` 从一个缓冲区（buffer）中抽样（训练时用整个划分的大小做均匀打乱，用 `1` 保持验证顺序），`batch` 再把它们组成小批量。
:end_tab:

:begin_tab:`jax`
`get_tensorloader` 切出所需划分，并把张量包进 `ArrayLoader`。
:end_tab:

:begin_tab:`mxnet`
`get_tensorloader` 切出所需划分，并把张量包进 `ArrayLoader`。与 Gluon 的 `DataLoader` 不同，后者逐样本拼装小批量；`ArrayLoader` 对每个张量用一次向量化（vectorized）切片取回整个批量。
:end_tab:

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab pytorch
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    dataset = torch.utils.data.TensorDataset(*tensors)
    return torch.utils.data.DataLoader(dataset, self.batch_size,
                                       shuffle=train)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab tensorflow
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    shuffle_buffer = tensors[0].shape[0] if train else 1
    return tf.data.Dataset.from_tensor_slices(tensors).shuffle(
        buffer_size=shuffle_buffer).batch(self.batch_size)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab jax
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    return ArrayLoader(tensors, self.batch_size, shuffle=train)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-1}
%%tab mxnet
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    return ArrayLoader(tensors, self.batch_size, shuffle=train)
```

现在 `SyntheticRegressionData.get_dataloader` 只有两行——切出训练划分或验证划分，再委托给 `get_tensorloader`：

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-2}
@d2l.add_to_class(SyntheticRegressionData)  #@save
def get_dataloader(self, train):
    i = slice(0, self.num_train) if train else slice(self.num_train, None)
    return self.get_tensorloader((self.X, self.y), train, i)
```

让我们实例化合成数据集，并重复先前难住朴素生成器的那次两遍测试：

```{.python .input #oo-design-a-loader-for-every-epoch-1}
data = SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
```

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-3  n=4}
loader = data.train_dataloader()
sizes = [len(y) for X, y in loader]
print(f'{len(sizes)} minibatches, the last of size {sizes[-1]}')
print(f'second pass: {len([y for X, y in loader])} minibatches')
for _ in range(2):  # Each new pass starts in a new random order
    X, y = next(iter(loader))
    print('a new pass starts with labels', d2l.numpy(y[:3, 0]).round(2))
```

这一次，两遍都给出全部 $32$ 个小批量（以 $8$ 个样本的余数结尾），并且每一遍都从新的随机顺序开始。更好的是，我们可以直接查询 `len(loader)`，而不必遍历数据集：

```{.python .input #synthetic-regression-data-concise-implementation-of-the-data-loader-4}
len(loader)
```

## 训练（Training）
:label:`oo-design-training`

### 训练循环与历史（The Training Loop and the History）

现在我们构建 `Trainer`，它是把 `Module` 与 `DataModule` 接到一起的引擎。调用 `trainer.fit(model, data)` 会准备数据加载器，挂上模型及其优化器，并运行 `max_epochs` 遍。在每一轮中，`fit_epoch` 扫过训练小批量（更新参数并平均训练指标），然后对验证小批量调用 `validate`，把该轮平均值记入 `self.history`，并更新实时的 `ProgressBoard` 图：

```{.python .input #oo-design-training}
class Trainer(d2l.HyperParameters):  #@save
    """Fit a Module to a DataModule, keeping a per-epoch history."""
    def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
        self.save_hyperparameters()
        self.board = ProgressBoard(xlabel='epoch', ylabel='loss')

    def prepare_data(self, data):
        self.train_dataloader = data.train_dataloader()
        self.val_dataloader = data.val_dataloader()

    def prepare_model(self, model):
        self.model = model

    def prepare_optimizer(self, model):
        self.optim = model.configure_optimizers()
```

:begin_tab:`pytorch`
为了支持 :numref:`sec_scheduler` 中的学习率调度（learning rate schedule），当 `configure_optimizers` 返回可选的 `(optimizer, scheduler)` 元组时，`prepare_optimizer` 也会把它解包。
:end_tab:

:begin_tab:`jax`
`prepare_model` 创建模型的两个参数共享视图——一个用于训练，一个用于评估——使暂退法（dropout）和批量归一化（batch normalization）这类层在每种模式下行为正确。`prepare_optimizer` 把 Optax 的梯度变换包进 `nnx.Optimizer`，并缓存该变换的结构，以便重复拟合时复用已编译的 JIT 计算核（kernel）。
:end_tab:

```{.python .input #oo-design-training-3}
%%tab pytorch
@d2l.add_to_class(Trainer)  #@save
def prepare_optimizer(self, model):
    """`configure_optimizers` may also return a learning-rate scheduler."""
    # PyTorch steps a schedule with a separate object (sec_scheduler)
    optim = model.configure_optimizers()
    self.optim, self.scheduler = (optim if isinstance(optim, tuple)
                                  else (optim, None))
```

```{.python .input #oo-design-training-3}
%%tab jax
@d2l.add_to_class(Trainer)  #@save
def prepare_model(self, model):
    # Two views that share the parameters: layers such as dropout behave
    # differently in training and in evaluation
    self.model = model
    self.train_model = nnx.view(model, deterministic=False,
                                use_running_average=False,
                                raise_if_not_found=False)
    self.val_model = nnx.view(model, deterministic=True,
                              use_running_average=True,
                              raise_if_not_found=False)

#@save
optimizer_cache = {}  # The most recent optax transformation, by its key

# Reusing the transformation lets a later fit of a model with the same
# structure reuse the compiled training step

@d2l.add_to_class(Trainer)  #@save
def prepare_optimizer(self, model):
    key = (jax.tree.structure(model), type(model).configure_optimizers)
    if key not in optimizer_cache:
        optimizer_cache.clear()  # One entry: it may refer to a model
        optimizer_cache[key] = model.configure_optimizers()
    self.optim = nnx.Optimizer(model, optimizer_cache[key], wrt=nnx.Param)
```

`fit(model, data)` 方法实现与 :numref:`sec_linear_scratch` 中 `train` 函数相同的外层循环。运行完三个准备钩子（hook）之后，它在 `max_epochs` 轮上循环：每一轮里，`fit_epoch()` 扫过训练加载器并返回平均训练指标，`validate()` 评估验证加载器（若存在），`record()` 则记录并绘制两者。

```{.python .input #oo-design-training-1}
@d2l.add_to_class(Trainer)  #@save
def fit(self, model, data):
    self.prepare_data(data)
    self.prepare_model(model)
    self.prepare_optimizer(model)
    self.history = collections.defaultdict(list)
    self.board.clear()
    self.board.xlim = [0, self.max_epochs]
    for self.epoch in range(self.max_epochs):
        # The training mean averages over the epoch, so it sits mid-epoch
        self.record('train', self.fit_epoch(), x=self.epoch + 0.5)
        if self.val_dataloader is not None:
            self.record('val', self.validate(), x=self.epoch + 1)
        self.board.show(final=False)
    self.board.show()

@d2l.add_to_class(Trainer)  #@save
def record(self, split, metrics, x):
    for name in sorted(metrics, key=lambda name: (name != 'loss', name)):
        self.history[f'{split}_{name}'].append(metrics[name])
        self.board.draw(x, metrics[name], f'{split}_{name}')
```

注意，`fit` 把当前轮次暴露在 `self.epoch` 上，并且不直接返回任何东西——每条被记录的曲线都位于 `trainer.history` 中，这是一个以划分和指标名为键的列表字典（`'train_loss'`、`'val_loss'`，以及稍后的 `'val_acc'`）。因此 `trainer.history['val_loss'][-1]` 立刻取回最终的验证损失。把 `'loss'` 排在前面，是为了让进度板上各模型的曲线颜色保持一致。

两条曲线并不画在相同的位置上，:numref:`fig_oo_epoch_timeline` 说明了原因。第 $e$ 轮的训练损失是该轮所有小批量步骤的均值，而每一步的参数都不同，因此 `fit` 把它画在该轮中点，即 $e + \frac{1}{2}$。验证损失只计算一次，用的是该轮结束时的参数，并画在 $e + 1$。

![进度板上的一轮。各个小批量的损失（灰色）随着参数改善而下降；它们的均值是训练损失，画在 $e + \frac{1}{2}$。验证损失用该轮结束时的参数计算，画在 $e + 1$。](../img/mdl-linreg-epoch-timeline.svg)
:label:`fig_oo_epoch_timeline`

### 轮均值（Epoch Means）

因为一轮的最后一个小批量常常小于批量大小（batch size）`batch_size`（例如 $1{,}000 = 31 \times 32 + 8$），若对逐批量的平均损失做不加权平均，最后一批里的 8 个样本就会和此前每一批的 32 个样本拥有完全相同的一票。辅助工具 `Averager` 按批量大小 `n` 对每个批量的指标加权累加，因此 `avg.mean()` 始终返回整个划分上精确的逐样本平均：

```{.python .input #linear-regression-scratch-training-5}
class Averager:  #@save
    """Example-weighted means of batch metrics, summed on the device."""
    def __init__(self):
        self.sums, self.n = {}, 0

    def add(self, metrics, n):
        for name, value in metrics.items():
            self.sums[name] = self.sums.get(name, 0) + value * n
        self.n += n

    def mean(self):
        """One host synchronization per metric; the loss comes first."""
        names = sorted(self.sums, key=lambda name: (name != 'loss', name))
        return {name: float(self.sums[name]) / self.n for name in names}
```

### 训练遍与验证遍（Training and Validation Passes）

接下来，`validate` 与 `fit_epoch` 在四个框架上执行逐批量的验证循环与训练循环；可选的梯度裁剪（gradient clipping）`gradient_clip_val` 是为 :numref:`chap_rnn` 中的循环神经网络预留的：

```{.python .input #linear-regression-scratch-training-1  n=15}
@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    return batch
```

因为这同一个训练器将贯穿本书其余部分、运行每一个模型，它比线性回归本身所需要的略长——然而它的算法核心仍然是 :numref:`fig_linreg_sgd_cycle` 中精确的四步随机梯度下降循环（前向传播、损失、反向传播与参数更新），并为后面各章留了几处前瞻性钩子，在这里保持休眠。

:begin_tab:`pytorch`
两段 `if` 是梯度裁剪与学习率调度器（learning rate scheduler）的钩子。在把指标传给 `Averager` 之前调用 `.detach()`，以免不断累加的损失之和在内存中留住每一个小批量的计算图（computational graph）；一旦我们引入暂退法和批量归一化，`model.train()` / `model.eval()` 就会切换这类层。
:end_tab:

:begin_tab:`mxnet`
`self.optim.step(1)` 传入批量大小 `1`，因为我们的损失已经是小批量均值。对上一批量的损失调用 `wait_to_read()`，使 Python 最多只比 MXNet 的异步（asynchronous）后端超前一个小批量，从而限制内存占用。
:end_tab:

:begin_tab:`tensorflow`
因为从 Python 里逐个即时执行（eager execution）TensorFlow 运算开销很大，这一 `prepare_model` 重写会先跑一次虚拟前向传播，以便 Keras 具体化（materialize）全部层变量，再用 `tf.function` 包住 `train_step` 与 `val_step`，把它们编译（compile）成快速的融合图（fused graph）。
:end_tab:

:begin_tab:`jax`
用 `@nnx.jit` 装饰 `_trainer_train_step` 与 `_trainer_validation_step`，会把前向传播、损失、梯度与优化器更新编译成一次融合的 XLA 计算。传入 `has_aux=True` 让 `nnx.grad` 对 `out['loss']` 求导，同时在梯度之外返回完整的指标字典。
:end_tab:

```{.python .input #linear-regression-scratch-training-2  n=16}
%%tab pytorch
@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    self.model.train()
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.train_dataloader):
        out = d2l.as_metrics(self.model.training_step(batch))
        self.optim.zero_grad()
        out['loss'].backward()
        if self.gradient_clip_val > 0:  # To be discussed later
            self.clip_gradients(self.gradient_clip_val, self.model)
        with torch.no_grad():
            self.optim.step()
        if self.scheduler is not None:
            self.scheduler.step()
        metrics.add({k: v.detach() for k, v in out.items()}, len(batch[-1]))
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    self.model.eval()
    metrics = d2l.Averager()
    with torch.no_grad():
        for batch in map(self.prepare_batch, self.val_dataloader):
            metrics.add(d2l.as_metrics(self.model.validation_step(batch)),
                        len(batch[-1]))
    return metrics.mean()
```

```{.python .input #linear-regression-scratch-training-2  n=17}
%%tab mxnet
@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    metrics, previous = d2l.Averager(), None
    for batch in map(self.prepare_batch, self.train_dataloader):
        with autograd.record():
            out = d2l.as_metrics(self.model.training_step(batch))
        out['loss'].backward()
        if self.gradient_clip_val > 0:
            self.clip_gradients(self.gradient_clip_val, self.model)
        self.optim.step(1)
        metrics.add(out, len(batch[-1]))
        if previous is not None:  # Python stays one step ahead at most
            previous.wait_to_read()
        previous = out['loss']
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.val_dataloader):
        metrics.add(d2l.as_metrics(self.model.validation_step(batch)),
                    len(batch[-1]))
    return metrics.mean()
```

```{.python .input #linear-regression-scratch-training-2  n=18}
%%tab tensorflow
@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_model(self, model):
    self.model = model
    loader = (self.train_dataloader if self.train_dataloader is not None
              else self.val_dataloader)  # `evaluate` has no training data
    batch = self.prepare_batch(next(iter(loader)))
    model(*batch[:-1], training=False)  # Keras creates the variables here
    self._train_step = tf.function(self.train_step, reduce_retracing=True)
    self._val_step = tf.function(self.val_step, reduce_retracing=True)

@d2l.add_to_class(d2l.Trainer)  #@save
def train_step(self, batch):
    with tf.GradientTape() as tape:
        out = d2l.as_metrics(self.model.training_step(batch))
    params = self.model.trainable_variables
    grads = tape.gradient(out['loss'], params)
    if self.gradient_clip_val > 0:
        grads = self.clip_gradients(self.gradient_clip_val, grads)
    self.optim.apply_gradients(zip(grads, params))
    return out

@d2l.add_to_class(d2l.Trainer)  #@save
def val_step(self, batch):
    return d2l.as_metrics(self.model.validation_step(batch))

@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.train_dataloader):
        metrics.add(self._train_step(batch), len(batch[-1]))
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.val_dataloader):
        metrics.add(self._val_step(batch), len(batch[-1]))
    return metrics.mean()
```

```{.python .input #linear-regression-scratch-training-2  n=19}
%%tab jax
@nnx.jit  #@save
def _trainer_train_step(model, optimizer, batch):
    def loss_fn(model):
        out = d2l.as_metrics(model.training_step(batch))
        return out['loss'], out
    grads, out = nnx.grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    return out

@nnx.jit  #@save
def _trainer_validation_step(model, batch):
    return d2l.as_metrics(model.validation_step(batch))

@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.train_dataloader):
        metrics.add(_trainer_train_step(self.train_model, self.optim, batch),
                    len(batch[-1]))
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.val_dataloader):
        metrics.add(_trainer_validation_step(self.val_model, batch),
                    len(batch[-1]))
    return metrics.mean()
```

### 进度板（The Progress Board）

最后，`ProgressBoard` 在笔记本执行期间绘制逐轮的实时学习曲线。需要做静默扫描（sweep）时，可通过 `trainer.board.display = False` 关掉显示：

```{.python .input #oo-design-utilities-6}
class ProgressBoard(d2l.HyperParameters):  #@save
    """Curves that grow during training; `show` redraws them."""
    def __init__(self, xlabel=None, ylabel=None, xlim=None, ylim=None,
                 xscale='linear', yscale='linear', figsize=(3.5, 2.5),
                 display=True):
        self.save_hyperparameters()
        self.clear()

    def clear(self):
        """Forget all curves; the next `show` starts a new figure."""
        self.data, self.handle = {}, None

    def draw(self, x, y, label):
        """Append the point (x, y) to the curve called `label`."""
        xs, ys = self.data.setdefault(label, ([], []))
        xs.append(x)
        ys.append(y)

    def show(self, final=True):
        raise NotImplementedError
```

## 再次训练线性回归（Training Linear Regression Again）

让我们把新组装的 `Module`、`DataModule` 与 `Trainer` 类做一次端到端（end-to-end）测试：在 `SyntheticRegressionData` 上把 `LinearRegressionScratch` 训练 10 轮，并检查恢复出的参数：

```{.python .input #oo-design-training-linear-regression-again-1}
model = LinearRegressionScratch(2, lr=0.03)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

验证损失走出与 :numref:`sec_linear_scratch` 完全相同的轨迹，每一轮大约下降 $7\times$，直到触及 $5 \times 10^{-5}$ 附近的噪声底（noise floor）；训练曲线几乎贴在它上面（只有 $3$ 个参数和 $1{,}000$ 个样本，模型几乎记不住任何标签噪声）。让我们从数值上核对最终验证损失和参数恢复（parameter recovery）误差：

```{.python .input #oo-design-training-linear-regression-again-2}
%%tab pytorch, tensorflow
w_error = d2l.numpy(d2l.reshape(model.w, data.w.shape) - data.w)
b_error = d2l.numpy(model.b - data.b)
print(f"validation loss: {trainer.history['val_loss'][-1]:.1e}")
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

```{.python .input #oo-design-training-linear-regression-again-2}
%%tab mxnet
w_error = d2l.numpy(d2l.reshape(model.w.data(), data.w.shape) - data.w)
b_error = d2l.numpy(model.b.data() - data.b)
print(f"validation loss: {trainer.history['val_loss'][-1]:.1e}")
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

```{.python .input #oo-design-training-linear-regression-again-2}
%%tab jax
w_error = d2l.numpy(d2l.reshape(model.w[...], data.w.shape) - data.w)
b_error = d2l.numpy(model.b[...] - data.b)
print(f"validation loss: {trainer.history['val_loss'][-1]:.1e}")
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

训练损失与验证损失都平滑下降到 $0.00005$ 的噪声底，恢复出的参数与 $(\mathbf{w}^*, b^*)$ 的差距大约在千分之一以内，说明面向对象的训练脚手架复现了独立的从零循环，又让后面的章节摆脱样板代码。在 :numref:`sec_linear_concise` 中，我们下一步用各框架的内置层、损失和优化器，替换手写的张量、平方损失和 `SGD` 类。

## 小结

为了让后面的章节专注于建模而不是重复的训练样板代码，`d2l` 库把模型（`Module`）、数据集（`DataModule`）和优化循环（`Trainer`）分开，并由 `@add_to_class`、`HyperParameters`、`Averager` 和 `ProgressBoard` 支撑。`DataModule` 返回多轮加载器，每一遍都重新打乱训练样本，而不会在一轮之后耗尽；`Averager` 按样本数对每个小批量指标加权，使不完整的最后一批（partial minibatch）永远不会歪曲轮级均值。因为 `Module` 暴露了清晰的返回值约定，即 `training_step`、`validation_step` 与 `configure_optimizers`，任何模型——无论像 `LinearRegressionScratch` 那样由原始张量建成，还是由框架的层建成——都通过同一次 `trainer.fit(model, data)` 调用完成训练和验证。

## 练习

1. **阅读训练曲线。**训练器把每一轮的平均训练损失画在该轮中点，把验证损失画在该轮结束处。
    1. 训练早期，训练曲线常常位于验证曲线之上，尽管两组样本来自同一分布（distribution）。请根据这两种均值的计算方式解释原因。
    1. 假设 `fit` 像计算验证损失那样计算训练损失，使用每一轮结束时的参数。这在每一轮会付出什么代价，两条曲线之间的差距随后度量的又是什么？

1. [code] **早停（early stopping）。**固定轮数的训练可能停得太早或太晚。写一个 `d2l.Trainer` 的子类，其 `fit` 在验证损失连续 `patience` 轮没有下降时结束训练，并且只依据 `self.history` 做判断。解释为什么模型和数据集类都不必修改。用很大的 `max_epochs` 在合成回归数据上测试你的训练器。

1. [code] **普朗克定律（Planck's law）。** ● 同一套 `Module` 与 `Trainer` 可以拟合（fit）任何损失可微（differentiable）的模型，而不只是线性模型。利用[普朗克定律](https://en.wikipedia.org/wiki/Planck%27s_law)，由若干波长（wavelength）上的光谱辐射亮度（spectral radiance）测量来确定黑体（black body）的温度（temperature）。光谱辐射亮度为

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    其中 $\lambda$ 是波长，$T$ 是温度，$c$ 是光速（speed of light），$h$ 是普朗克常数（Planck's constant），$k$ 是玻尔兹曼常数（Boltzmann constant）。在已知的 $T$ 上生成测量，然后写一个 `d2l.Module` 子类，其 `forward` 以 $T$ 为唯一参数计算 $B(\lambda, T)$，并用 `d2l.Trainer` 拟合它。拟合之前，选择使 $B$ 与 $T$ 都在一的量级上的单位。

:begin_tab:`mxnet`
1. **不完整的最后一个小批量。**每个划分有 1,000 个样本且 `batch_size=32` 时，每个加载器在一遍结束时都带一个 8 个样本的不完整小批量。给定 `drop_last=True` 时，`ArrayLoader` 会丢掉它。训练加载器每一轮都重新打乱，验证加载器则按固定顺序读取。对每个加载器，说明在许多轮里，被丢掉的不完整小批量会漏掉哪些样本，并判断对哪个加载器来说丢弃是可以接受的。
:end_tab:

:begin_tab:`pytorch`
1. **不完整的最后一个小批量。**每个划分有 1,000 个样本且 `batch_size=32` 时，每个加载器在一遍结束时都带一个 8 个样本的不完整小批量。给定 `drop_last=True` 时，`DataLoader` 会丢掉它。训练加载器每一轮都重新打乱，验证加载器则按固定顺序读取。对每个加载器，说明在许多轮里，被丢掉的不完整小批量会漏掉哪些样本，并判断对哪个加载器来说丢弃是可以接受的。
:end_tab:

:begin_tab:`tensorflow`
1. **不完整的最后一个小批量。**每个划分有 1,000 个样本且 `batch_size=32` 时，每个加载器在一遍结束时都带一个 8 个样本的不完整小批量。给定 `drop_remainder=True` 时，`Dataset.batch` 会丢掉它。训练加载器每一轮都重新打乱，验证加载器则按固定顺序读取。对每个加载器，说明在许多轮里，被丢掉的不完整小批量会漏掉哪些样本，并判断对哪个加载器来说丢弃是可以接受的。
:end_tab:

:begin_tab:`jax`
1. **不完整的最后一个小批量。**每个划分有 1,000 个样本且 `batch_size=32` 时，每个加载器在一遍结束时都带一个 8 个样本的不完整小批量。给定 `drop_last=True` 时，`ArrayLoader` 会丢掉它。
    1. 训练加载器每一轮都重新打乱，验证加载器则按固定顺序读取。对每个加载器，说明在许多轮里，被丢掉的不完整小批量会漏掉哪些样本，并判断对哪个加载器来说丢弃是可以接受的。
    1. 编译后的步骤会对每一种新的输入形状（input shape）编译一次。数一数保留不完整小批量时，训练步骤与验证步骤在十轮里各编译多少次，并与每一轮丢掉 8 个样本的代价相比较。
:end_tab:

1. [code] **即时生成（on-the-fly generation）。**写一个 `DataModule` 子类，它不存储 $\mathbf{X}$ 或 $\mathbf{y}$。它的训练加载器改为在小批量被请求时，从数据生成过程（data-generating process）中新抽每一个小批量。
    1. 源源不断的新小批量没有自然的终点，但 `Trainer` 只有在对训练加载器的一遍结束时才结束一轮。确定一轮产生多少个小批量，让每一遍都在那里停下，并让 `len` 返回这个数。
    1. 决定验证加载器是否也应在每一遍抽取新样本，并实现你的选择。用验证损失的用途来说明理由。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/6645)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/6646)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/6647)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17974)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.4]{.kicker}

深度学习的面向对象设计<br>**Module · DataModule · Trainer · 可复用的数据加载器 · 按大小加权的轮均值**
:::
:::

::: {.slide title="为何把模型、数据集与训练循环解耦？"}
[软件架构的动机]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #oo-design-exercises-3}
for epoch in range(num_epochs):
    for X, y in train_data:                     # owned by DataModule
        loss = loss_fn(net(X), y)               # owned by Module
        update(params, gradient(loss, params))  # owned by Module + Trainer
    val_loss = mean_loss(net, val_data)         # owned by Module + DataModule
    record(epoch, val_loss)                     # owned by Trainer
```

- **关注点分离（separation of concerns）：**把每次实验拆成 `DataModule`、`Module` 和 `Trainer`，用一套可复用的脚手架取代 $N \times M$ 份重复的循环。
:::

::: {.col .fig}
@fig:ch02-lr-oo-decouple
:::
:::
:::

::: {.slide title="d2l 脚手架的三个核心抽象"}
[类的职责与接口]{.kicker}

::: {.cols .vc}
::: {.col}
- **`DataModule`（数据）：**拥有原始数组或文件以及划分下标，并暴露 `train_dataloader()` 与 `val_dataloader()`。
- **`Module`（模型）：**拥有可训练参数和层，定义 `forward(X)`、`loss(y_hat, y)`、`training_step(batch)` 与 `configure_optimizers()`。
- **`Trainer`（训练循环）：**通过 `fit(model, data)` 把任意 `Module` 接到任意 `DataModule`，驱动 `fit_epoch()`、`validate()` 与 `ProgressBoard`。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-oo-classes.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="笔记本工具：add_to_class 与 HyperParameters"}
[清晰的文学式代码]{.kicker}

::: {.cols .vc}
::: {.col}
@oo-design-utilities-2

@oo-design-utilities-3

- **增量方法与自动绑定：**`@add_to_class(Class)` 跨笔记本单元格挂上方法，而 `self.save_hyperparameters()` 自动把 `__init__` 的参数绑定到 `self` 上。
:::

::: {.col .fig}
@fig:ch02-lr-oo-utilities
:::
:::
:::

::: {.slide title="Module 基类的约定"}
[模型抽象]{.kicker}

::: {.cols .vc}
::: {.col}
- **前向传播与损失（`forward`、`loss`）：**默认情况下 `forward(X)` 委托给 `self.net(X)`；`loss(y_hat, y)` 计算每个小批量的标量目标。
- **步骤钩子（`training_step`、`validation_step`）：**解包 `*batch[:-1]` 与 `batch[-1]`，并返回标量损失或指标字典（经由 `as_metrics` 规范化）。
- **与训练器零耦合：**模型从不直接打印、绘图或改写训练器状态。
:::

::: {.col .fig .big}
@fig:ch02-lr-module-contract
:::
:::
:::

::: {.slide title="把从零开始的线性回归包装成 Module"}
[LinearRegressionScratch]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-defining-the-model-1

@linear-regression-scratch-defining-the-model-2

- **参数注册：**把原始张量注册为模块参数，使它们能被梯度发现，并能在设备（device）之间迁移。
:::

::: {.col .fig}
@fig:ch02-lr-scratch-module
:::
:::
:::

::: {.slide title="把从零开始的随机梯度下降更新包装成优化器"}
[优化器接口]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-defining-the-optimization-algorithm-1

@linear-regression-scratch-defining-the-optimization-algorithm-2
:::

::: {.col .fig}
@fig:ch02-lr-sgd-class
:::
:::
:::

::: {.slide title="DataModule 与可复用的多轮数据加载器"}
[数据流水线抽象]{.kicker}

::: {.cols .vc}
::: {.col}
@synthetic-regression-data-concise-implementation-of-the-data-loader-2

- **为何可复用加载器胜过裸生成器：**Python 的 `yield` 生成器在第 1 轮之后就耗尽，而 `get_tensorloader` 返回的加载器在每一轮都创建新的、重新打乱的迭代器（iterator），并在 $O(1)$ 时间内支持 `len(loader)`。
:::

::: {.col .fig}
@fig:ch02-lr-reusable-loader
:::
:::
:::

::: {.slide title="在合成数据上验证多轮重新打乱"}
[加载器行为]{.kicker}

调用 `data.train_dataloader()` 会返回一个可复用加载器，它在每一遍都产生 $32$ 个小批量（以 $8$ 个样本的余数结尾），并且每一轮都从新的随机置换开始：

@!synthetic-regression-data-concise-implementation-of-the-data-loader-3

@synthetic-regression-data-concise-implementation-of-the-data-loader-4
:::

::: {.slide title="陷阱：不加权的批量平均会歪曲轮均值"}
[按大小加权的轮均值]{.kicker}

::: {.cols .vc}
::: {.col}
@linear-regression-scratch-training-5

- **精确的样本加权：**由于 $1{,}000 = 31 \times 32 + 8$，不加权均值把最后 8 个样本的权重（weight）放大到 $4\times$；`Averager` 按每个批量的大小 $n_b$ 加权。
:::

::: {.col .fig}
@fig:ch02-lr-averager-weights
:::
:::
:::

::: {.slide title="Trainer 的外层循环与逐轮历史"}
[驱动训练循环]{.kicker}

@oo-design-training-1
:::

::: {.slide title="训练点与验证点落在何处"}
[驱动训练循环]{.kicker}

::: {.cols .vc}
::: {.col}
- **轮中与轮末坐标：**`fit_epoch()` 对更新过程中的训练损失取平均，并画在 $x = \text{epoch} + 0.5$；`validate()` 则在 $x = \text{epoch} + 1.0$ 处评估轮末的权重。
:::

::: {.col .fig}
@fig:ch02-lr-trainer-timeline
:::
:::
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="pytorch"}
[逐小批量执行]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #oo-design-exercises-1}
for batch in map(self.prepare_batch, self.train_dataloader):
    out = d2l.as_metrics(self.model.training_step(batch))
    self.optim.zero_grad()
    out['loss'].backward()
    with torch.no_grad():
        self.optim.step()
    metrics.add({k: v.detach() for k, v in out.items()}, len(batch[-1]))
return metrics.mean()
```

- **计算图分离：**对所记录的指标调用 `.detach()`，会立刻释放每个批量的 autograd 计算图。
:::

::: {.col .fig}
@fig:ch02-lr-detach-graph
:::
:::
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="tensorflow"}
[逐小批量执行]{.kicker}

- **编译后的步骤：**`train_step` 在 `tf.GradientTape` 下记录前向传播、计算梯度并应用它们；`prepare_model` 用 `tf.function` 把它包起来，于是整个步骤作为一张编译好的图运行。
- **薄的外层循环：**`fit_epoch` 只把小批量送进编译后的步骤，并把每个返回的指标加进按大小加权的 `Averager`。
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="jax"}
[逐小批量执行]{.kicker}

- **编译后的步骤：**`_trainer_train_step` 用 `nnx.grad(..., has_aux=True)` 计算损失与梯度并更新优化器，全部位于一次 `@nnx.jit` 编译的 XLA 计算之中。
- **薄的外层循环：**`fit_epoch` 只把小批量送进编译后的步骤，并把每个返回的指标加进按大小加权的 `Averager`。
:::

::: {.slide title="fit_epoch 与 validate 内部：四步核心" only="mxnet"}
[逐小批量执行]{.kicker}

- **每个小批量四步：**`fit_epoch` 在 `autograd.record()` 下记录前向传播与损失，调用 `backward()`，并应用 `self.optim.step(1)`（我们的损失已经是小批量均值）。
- **有界的异步：**等待上一批量的损失（`wait_to_read()`），使 Python 最多只比 MXNet 的异步后端超前一个小批量。
:::

::: {.slide title="ProgressBoard 的实时绘图接口"}
[可视化训练进度]{.kicker}

`ProgressBoard` 就地重绘实时的训练曲线与验证曲线：

@oo-design-utilities-6
:::

::: {.slide title="ProgressBoard：绘图坐标与无界面模式"}
[可视化训练进度]{.kicker}

- **轮中训练与轮末验证：**把 `'train_loss'` 画在 $x = \text{epoch} + 0.5$、把 `'val_loss'` 画在 $x = \text{epoch} + 1.0$，使每条曲线对齐到其参数被评估的平均时刻。
- **无界面（headless）/ 扫描模式：**设置 `trainer.board.display = False` 会关闭图形绘制，同时仍然填充 `trainer.history`，以供超参数扫描使用。
:::

::: {.slide title="端到端检查：训练 LinearRegressionScratch"}
[复现从零开始的基准（benchmark）]{.kicker}

在 `LinearRegressionScratch(2, lr=0.03)` 上，`Trainer(max_epochs=10)` 复现每一轮 $7\times$ 的收敛（convergence），并把参数恢复到大约 $10^{-3}$ 以内：

::: {.cols .vc}
::: {.col}
@-oo-design-training-linear-regression-again-1

@!oo-design-training-linear-regression-again-2

- **重叠的训练曲线与验证曲线：**只有 $3$ 个参数和 $1{,}000$ 个样本，记忆（memorization）不可能发生，验证损失紧随训练损失下降到 $\sigma^2/2 = 5 \times 10^{-5}$。
- **为简洁实现（concise implementation）做好准备：**下一节换入内置的层、损失和优化器，而不改动 `SyntheticRegressionData` 或 `Trainer`。
:::

::: {.col .fig}
@!oo-design-training-linear-regression-again-1
:::
:::
:::

::: {.slide title="概念检查：Averager 的计算、曲线时机与设计"}
[检验你的理解]{.kicker}

用下面三个问题检验你对面向对象训练脚手架的掌握：

1. **按大小加权的 `Averager` 计算：**在 $1{,}000$ 个验证样本上，小批量为 $32$（$31$ 个大小为 $32$ 的批量，外加 $1$ 个大小为 $8$ 的批量）。设这 $31$ 个完整批量的平均损失都是 $0.010$，最后那个 $8$ 个样本的批量平均损失是 $0.050$。`Averager` 报告的轮均值是多少？对这 $32$ 个批量均值做不加权平均又会报告多少？
2. **为何训练损失在早期高于验证损失：**在第 1 轮，即使两个划分来自完全相同的分布，画出的训练损失为何常常*高于*验证损失？
3. **在何处扩展：**要 (a) 在损失之外报告分类（classification）准确率（accuracy），(b) 从随机梯度下降换成 Adam，或 (c) 在验证损失进入平台（plateau）时加入早停，你该修改哪个类的哪个方法？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. `Averager` 报告 $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$。不加权的批量平均报告 $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$——高估 $9\%$，因为这 $8$ 个带噪声的样本得到了其真实权重的 $4\times$。
2. `fit_epoch()` 对整轮过程中的训练损失取平均（从第 1 步很高的初始损失开始，画在 $x = 0.5$），而 `validate()` 是在该轮全部 $32$ 步梯度更新已经降低损失*之后*评估模型（画在 $x = 1.0$）。
3. (a) 重写 `Module.validation_step`，使其返回 `{'loss': ..., 'acc': ...}`；(b) 修改 `Module.configure_optimizers`；(c) 把 `Trainer.fit` 子类化一次，检查 `self.history['val_loss']`——模型类和数据集类都不必修改。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 类 / 工具 | 核心职责 | 所防止的关键陷阱 | 与本书其余部分的约定 |
|---|---|---|---|
| **`@add_to_class` 与 `HyperParameters`** | 增量的方法绑定；自动完成 `self.<arg>` 赋值 | 去掉 60 行的单体单元格和构造函数样板代码 | 被每个 `Module`、`DataModule` 和 `Trainer` 继承 |
| **`d2l.Module`** | 保存参数、`forward`、`loss`、`training_step` 与优化器 | 纯粹的返回约定（`as_metrics`）使模型与日志解耦 | 书中所有神经网络的基类 |
| **`d2l.DataModule`** | 封装划分，并返回可复用的多轮加载器 | 防止一轮之后静默的单遍生成器耗尽 | 合成、表格（tabular）、视觉（vision）与序列（sequence）数据集的基类 |
| **`d2l.Averager`** | 在设备上累加 $\sum_b n_b \bar{L}_b / \sum_b n_b$ | 防止不完整的最后一小批量（$n_B < |\mathcal{B}|$）歪曲轮均值 | 在所有任务的 `fit_epoch` 与 `validate` 内部使用 |
| **`d2l.Trainer`** | 运行轮循环，记录 `history` 与 `ProgressBoard` | 避免被记录的指标持有每个批量的梯度图 | 通过 `trainer.fit(model, data)` 把任意 `Module` 拟合到任意 `DataModule` |
:::
