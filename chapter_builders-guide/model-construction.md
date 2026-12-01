```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 模块与模型构造（Modules and Model Construction）
:label:`sec_model_construction`

:numref:`sec_mlp-implementation` 里的多层感知机（multilayer perceptron）只有四个参数（parameter）数组，小到可以手工管理。真实世界的架构（architecture）要复杂得多。用于计算机视觉（computer vision）的现代残差网络（residual network）会堆叠几十层（layer）乃至几百层，而 Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 这样的语言模型（language model）在 32 个相同的 Transformer 块（Transformer block）里持有 80 亿个参数，把权重（weight）分散在 291 个分开的数组中。其中每一个数组都必须送到优化器（optimizer），写入检查点（checkpoint），并搬到 GPU 上。更糟的是，漏掉一个数组并不会引发语法错误：它只是静默地待在原地，既得不到训练（training），也不会被保存。

深度学习（deep learning）框架（framework）用一种递归的抽象来解决这个簿记问题：*模块*（module）。一个模块可以表示单独的一层、一组层，或整个模型（model）。它拥有参数，拥有子模块，并定义把输入映射到输出的前向计算。因为模块可以嵌套在其他模块之内，任何架构都形成一棵模块树（:numref:`fig_blocks`）。每个框架都通过遍历这棵树来发现全部参数，前提是每个子模块都正确地向其父模块*注册*（register）。

本节以动手为主。已经写过自定义模块的读者可以略读基础部分。不过不要跳过注册如何工作、又如何静默失败，因为这个缺陷非常容易碰上。我们还会说明如何编写自定义的前向计算（例如残差连接（residual connection）），延迟初始化（lazy initialization）如何随数据推断形状（shape），以及如何把架构超参数（hyperparameter）收进一个紧凑的配置（configuration）对象。后文各节复用同一种树遍历，用来计数参数（:numref:`sec_parameters`）、初始化权重（:numref:`sec_init_param`）、保存检查点（:numref:`sec_read_write`），以及把模型放到 GPU 上（:numref:`sec_use_gpu`）。

![本节末尾要构造的残差多层感知机的模块树。每条边带有父模块注册子模块时所用的名称，从根到某个参数的名称路径就是该参数的名字，这里是 `1.body.0.weight`。块 2 到块 4 重复块 1。](../img/bg-module-names.svg)
:label:`fig_blocks`

```{.python .input #model-construction-modules-and-model-construction}
%%tab mxnet
from dataclasses import dataclass
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
npx.set_np()
```

```{.python .input #model-construction-modules-and-model-construction}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #model-construction-modules-and-model-construction}
%%tab tensorflow
from dataclasses import dataclass
import tensorflow as tf
```

```{.python .input #model-construction-modules-and-model-construction}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #model-construction-modules-and-model-construction-1}
%%tab pytorch, jax
from dataclasses import dataclass
```

## 模块抽象（The Module Abstraction）

### 顺序容器与注册表（Sequential Containers and the Registry）

自 :numref:`sec_oo-design` 以来，我们写过的每个模型都是一个模块：`d2l.Module` 子类化各框架的基类模块。把一层层组装成流水线的最快办法，是*顺序容器*（sequential container），它把子模块一个接一个地串起来。下面我们构造一个多层感知机：隐藏层（hidden layer）有 256 个修正线性单元（rectified linear unit, ReLU），输出有 10 个，与 :numref:`sec_mlp-implementation` 一致，并送入一个小批量（minibatch），其中有两个样例（example），每个样例 20 个特征（feature）。

:begin_tab:`mxnet`
在 Gluon 里，基类是 `nn.Block`，`nn.Sequential` 通过 `add` 添加层，`initialize()` 在第一次调用之前准备参数（:numref:`sec_lazy_init`）。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，基类是 `nn.Module`，`nn.Sequential` 把传入的层依次串起来。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 里，基类是 `tf.keras.layers.Layer`（训练方法在 `tf.keras.Model` 上），`tf.keras.Sequential` 把一个层的列表串起来。
:end_tab:

:begin_tab:`jax`
在 Flax NNX 里，基类是 `nnx.Module`，`nnx.Sequential` 把传入的各项依次串起来，层在构造时用 `rngs` 分配参数。
:end_tab:
```{.python .input #model-construction-the-module-abstraction-1}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(256, activation='relu', in_units=20))
net.add(nn.Dense(10, in_units=256))
net.initialize()

X = mnp.random.uniform(size=(2, 20))
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-1}
%%tab pytorch
net = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))

X = torch.rand(2, 20)
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-1}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(256, activation='relu'),
                           tf.keras.layers.Dense(10)])

X = tf.random.uniform((2, 20))
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-1}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 256, rngs=rngs), nnx.relu,
                     nnx.Linear(256, 10, rngs=rngs))

X = jax.random.uniform(d2l.get_key(), (2, 20))
net(X).shape
```

在内部，容器用一张有序的*注册表*（registry）按名称存放子模块，前向传播（forward pass）再按插入顺序遍历这张表。

:begin_tab:`mxnet`
打印该块时，会按索引（`0`、`1`）显示它的子模块。
:end_tab:

:begin_tab:`pytorch`
`named_children` 产生 `(name, module)` 对（`'0'`、`'1'`、`'2'`）。
:end_tab:

:begin_tab:`tensorflow`
Keras 把子模块存在 `net.layers` 里，名称自动生成。
:end_tab:

:begin_tab:`jax`
`nnx.state(net, nnx.Param)` 按穿过 `layers` 的路径列出每一个参数。
:end_tab:
```{.python .input #model-construction-the-module-abstraction-2}
%%tab mxnet
net
```

```{.python .input #model-construction-the-module-abstraction-2}
%%tab pytorch
dict(net.named_children())
```

```{.python .input #model-construction-the-module-abstraction-2}
%%tab tensorflow
net.layers
```

```{.python .input #model-construction-the-module-abstraction-2}
%%tab jax
[(path, value.shape)
 for path, value in nnx.state(net, nnx.Param).flat_state()]
```

对模型的每一次树遍历都从这张注册表开始。为优化器收集参数、把权重序列化（serialize）到磁盘，以及把张量（tensor）搬到 GPU，都会递归经过已注册的子模块，直到每一个叶参数。对这些操作而言，未注册的层就如同不存在。

### 模块类的子类（Subclasses of the Module Class）

顺序容器能把线性的链处理得很整齐，但许多架构会分支、合并或复用组件。一旦超出直链，我们就子类化框架的基类模块，并实现两个方法：一个创建子模块的构造函数，以及一个说明数据如何流过它们的前向方法。

:begin_tab:`mxnet`
在 Gluon 里，前向方法是 `forward`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，前向方法是 `forward`。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 里，前向方法是 `call`。
:end_tab:

:begin_tab:`jax`
在 Flax NNX 里，前向方法是 `__call__`。
:end_tab:

下面再次给出同一个多层感知机：

```{.python .input #model-construction-the-module-abstraction-3}
%%tab mxnet
class MLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Dense(256, activation='relu', in_units=20)
        self.out = nn.Dense(10, in_units=256)

    def forward(self, X):
        return self.out(self.hidden(X))
```

```{.python .input #model-construction-the-module-abstraction-3}
%%tab pytorch
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(20, 256)
        self.out = nn.Linear(256, 10)

    def forward(self, X):
        return self.out(F.relu(self.hidden(X)))
```

```{.python .input #model-construction-the-module-abstraction-3}
%%tab tensorflow
class MLP(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.hidden = tf.keras.layers.Dense(256, activation='relu')
        self.out = tf.keras.layers.Dense(10)

    def call(self, X):
        return self.out(self.hidden(X))
```

```{.python .input #model-construction-the-module-abstraction-3}
%%tab jax
class MLP(nnx.Module):
    def __init__(self, rngs):
        self.hidden = nnx.Linear(20, 256, rngs=rngs)
        self.out = nnx.Linear(256, 10, rngs=rngs)

    def __call__(self, X):
        return self.out(nnx.relu(self.hidden(X)))
```

实例化 `MLP` 并调用 `net(X)`，就会分派到我们自定义的前向方法，并把 $2 \times 20$ 的输入批量 `X` 映射为形状是 `(2, 10)` 的输出张量：

:begin_tab:`mxnet`
在 MXNet 里，`net.initialize()` 会先创建参数。
:end_tab:

:begin_tab:`jax`
在 JAX 里，构造函数接受一个显式的 `nnx.Rngs`。
:end_tab:

```{.python .input #model-construction-the-module-abstraction-4}
%%tab mxnet
net = MLP()
net.initialize()
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-4}
%%tab pytorch
net = MLP()
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-4}
%%tab tensorflow
net = MLP()
net(X).shape
```

```{.python .input #model-construction-the-module-abstraction-4}
%%tab jax
net = MLP(nnx.Rngs(d2l.get_key()))
net(X).shape
```

幕后有两种机制承担主要工作。第一，赋值 `self.hidden = ...` 并不是普通的 Python 属性存储：基类模块通过 `__setattr__` 拦截赋值，发现这个值是一个模块，并把它注册在属性名之下（`hidden` 与 `out`）。有了这种自动注册，两层的参数就都能到达优化器。第二，我们不必编写反向方法：自动微分（automatic differentiation）（:numref:`sec_autograd`）直接从前向传播期间执行的运算推导出梯度（gradient）。

始终以 `net(X)` 的方式调用模块。

:begin_tab:`mxnet, pytorch`
直接调用 `forward` 会跳过 `__call__` 所运行的钩子（hook）（:numref:`sec_repro`）。
:end_tab:

:begin_tab:`tensorflow`
直接调用 `call` 会跳过 `__call__`，而 `__call__` 会在第一次调用时构建延迟变量（:numref:`sec_lazy_init`）。
:end_tab:

## 模块容器（Module Containers）
:label:`subsec_model-construction-sequential`

### 编写一个容器（Writing a Container）

顺序容器只有两项职责：在每个子模块被加入时注册它，并按顺序把输入传过它们。我们自己实现一个最小版本，正好能说清注册如何工作——以及它会在哪里出错。

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab mxnet
class MySequential(nn.Block):
    def __init__(self):
        super().__init__()
        self._layers = []  # The registry holds weak references

    def add(self, block):
        self._layers.append(block)
        self.register_child(block)

    def forward(self, X):
        for block in self._layers:
            X = block(X)
        return X
```

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab pytorch
class MySequential(nn.Module):
    def __init__(self, *args):
        super().__init__()
        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def forward(self, X):
        for module in self.children():
            X = module(X)
        return X
```

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab tensorflow
class MySequential(tf.keras.Model):
    def __init__(self, *args):
        super().__init__()
        self.modules = args

    def call(self, X):
        for module in self.modules:
            X = module(X)
        return X
```

```{.python .input #model-construction-sequential-and-friends-containers-1}
%%tab jax
class MySequential(nnx.Module):
    def __init__(self, *modules):
        self.modules = nnx.List(modules)

    def __call__(self, X):
        for module in self.modules:
            X = module(X)
        return X
```

:begin_tab:`mxnet`
`register_child` 把块加入注册表（注册表保存的是弱引用（weak reference），因此要靠 `self._layers` 让这些块保持存活）。
:end_tab:

:begin_tab:`pytorch`
`add_module` 按字符串索引注册每个子模块，`children()` 按插入顺序遍历注册表。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `__setattr__` 会自动扫描 Python 的列表、元组（tuple）和字典（dict），并跟踪 `self.modules` 里的每一层。
:end_tab:

:begin_tab:`jax`
`nnx.List` 把一列模块包成位于 `modules` 之下、由图跟踪的容器。
:end_tab:
我们自定义的 `MySequential` 表现得和内置容器一样：

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab mxnet
net = MySequential()
net.add(nn.Dense(256, activation='relu', in_units=20))
net.add(nn.Dense(10, in_units=256))
net.initialize()
net(X).shape
```

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab pytorch
net = MySequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
net(X).shape
```

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab tensorflow
net = MySequential(tf.keras.layers.Dense(256, activation='relu'),
                   tf.keras.layers.Dense(10))
net(X).shape
```

```{.python .input #model-construction-sequential-and-friends-containers-2}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = MySequential(nnx.Linear(20, 256, rngs=rngs), nnx.relu,
                   nnx.Linear(256, 10, rngs=rngs))
net(X).shape
```

### 普通列表里的层（Layers in a Plain List）

如果像不熟悉模块注册的人自然会做的那样，把层存在普通的 Python `list` 里，会发生什么？前向传播仍然可以循环这个列表，但普通的 `list` 并不是模块。框架还能发现它里面的层吗？

:begin_tab:`mxnet`
下面这个块把层放在普通列表里。`net.initialize()` 遍历注册表时到不了它们，因此我们手工初始化每一层，前向传播才得以进行：
:end_tab:

:begin_tab:`tensorflow`
在 Keras 里，普通列表正是保存一叠层的通常做法，因为属性扫描会查看列表内部：
:end_tab:

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab mxnet
class PlainListMLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Dense(256, activation='relu', in_units=20),
                       nn.Dense(10, in_units=256)]
        for layer in self.layers:
            layer.initialize()  # By hand: net.initialize() cannot see them

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X

net = PlainListMLP()
net(X).shape, len(net.collect_params())
```

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab pytorch
class PlainListMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10)]

    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X

net = PlainListMLP()
net(X).shape, sum(p.numel() for p in net.parameters())
```

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab tensorflow
class ListMLP(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.blocks = [tf.keras.layers.Dense(256, activation='relu'),
                       tf.keras.layers.Dense(10)]

    def call(self, X):
        for block in self.blocks:
            X = block(X)
        return X

net = ListMLP()
net(X).shape, sum(int(tf.size(v)) for v in net.trainable_variables)
```

```{.python .input #model-construction-sequential-and-friends-containers-3}
%%tab jax
class PlainListMLP(nnx.Module):
    def __init__(self, rngs):
        self.layers = [nnx.Linear(20, 256, rngs=rngs),
                       nnx.Linear(256, 10, rngs=rngs)]  # Plain list

    def __call__(self, X):
        return self.layers[1](nnx.relu(self.layers[0](X)))

try:
    net = PlainListMLP(nnx.Rngs(d2l.get_key()))
except ValueError as e:
    print(str(e).split(' of Pytree')[0])  # The rest lists the repairs
```

:begin_tab:`mxnet`
前向传播成功了，但 `collect_params()` 是空的。参数字典完全为空时，`Trainer` 会立刻失败；*部分*注册的模型（外层是属性，内层放在普通列表里）却会在训练中静默失败。我们在这样的模型上走一步随机梯度下降（stochastic gradient descent, SGD），并检查哪些权重发生了变化：
:end_tab:

:begin_tab:`pytorch`
前向传播成功了，但 `net.parameters()` 是空的，因为 `__setattr__` 把普通的 Python `list` 当成普通属性，而不是模块容器。比完全空的模型（`torch.optim.SGD` 会拒绝它）更糟的，是*部分*注册的模型：外层是属性，内层放在普通列表里。我们走一步 SGD，并检查哪些权重发生了变化：
:end_tab:

:begin_tab:`tensorflow`
因为 Keras 会扫描赋给属性的 Python 列表，全部 7,946 个参数（$20 \cdot 256 + 256 + 256 \cdot 10 + 10$）都会被自动跟踪。Keras 所禁止的结构缺陷，反而是在模型*已经构建之后*再挂接新的一层：
:end_tab:

:begin_tab:`jax`
当普通 Python 列表持有模块时，NNX 在构造时立刻抛出 `ValueError`，并指出修复办法是 `nnx.List`，因此部分注册的模型绝不可能被静默地构造出来：
:end_tab:
```{.python .input #model-construction-layers-in-a-plain-list-1}
%%tab mxnet
class PartlyRegisteredMLP(nn.Block):
    def __init__(self):
        super().__init__()
        self.first = nn.Dense(256, activation='relu', in_units=20)
        self.blocks = [nn.Dense(256, activation='relu', in_units=256)
                       for _ in range(2)]  # Plain list
        for block in self.blocks:
            block.initialize()  # By hand, as before
        self.last = nn.Dense(10, in_units=256)

    def forward(self, X):
        X = self.first(X)
        for block in self.blocks:
            X = block(X)
        return self.last(X)
```

```{.python .input #model-construction-layers-in-a-plain-list-1}
%%tab pytorch
class PartlyRegisteredMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(20, 256)
        self.blocks = [nn.Linear(256, 256), nn.Linear(256, 256)]  # Plain list
        self.last = nn.Linear(256, 10)

    def forward(self, X):
        X = F.relu(self.first(X))
        for block in self.blocks:
            X = F.relu(block(X))
        return self.last(X)
```

:begin_tab:`mxnet, pytorch`
为了看出训练时哪些层真的在动，我们把 `PartlyRegisteredMLP` 的四个权重矩阵（matrix）都快照到 `before` 里，对 `net(X).sum()` 做一次反向传播（backward pass），再走一步 SGD，然后把每一层的权重与 `before` 比较：
:end_tab:

```{.python .input #model-construction-layers-in-a-plain-list-2}
%%tab mxnet
net = PartlyRegisteredMLP()
net.initialize()
layers = [net.first, *net.blocks, net.last]
before = [layer.weight.data().copy() for layer in layers]
trainer = gluon.Trainer(net.collect_params(), 'sgd', {'learning_rate': 0.1})
with autograd.record():
    loss = net(X).sum()
loss.backward()
trainer.step(batch_size=1)
[bool((b != layer.weight.data()).any()) for b, layer in zip(before, layers)]
```

```{.python .input #model-construction-layers-in-a-plain-list-2}
%%tab pytorch
net = PartlyRegisteredMLP()
layers = [net.first, *net.blocks, net.last]
before = [layer.weight.clone() for layer in layers]
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
net(X).sum().backward()
optimizer.step()
[not torch.equal(b, layer.weight) for b, layer in zip(before, layers)]
```

:begin_tab:`mxnet`
只有外层的权重更新了。反向传播穿过 `self.blocks` 到达 `self.first`，但 `Trainer` 从未收到列表里的参数（尽管 `collect_params()` 确实打印了一条警告）。通过 `register_child` 注册每个子模块即可修复这个缺陷：
:end_tab:

:begin_tab:`pytorch`
只有外层的权重更新了，而且没有任何警告或错误。反向传播穿过 `self.blocks` 到达 `self.first`，但优化器从未看见中间那些层。把列表包进 `nn.ModuleList`（字典则用 `nn.ModuleDict`）就能正确地注册每一个子模块：
:end_tab:
```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab mxnet
class RegisteredListMLP(PlainListMLP):
    def __init__(self):
        super().__init__()
        for layer in self.layers:
            self.register_child(layer)

net = RegisteredListMLP()
net(X).shape, sum(p.data().size for p in net.collect_params().values())
```

```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab pytorch
class ModuleListMLP(PlainListMLP):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(self.layers)

net = ModuleListMLP()
net(X).shape, sum(p.numel() for p in net.parameters())
```

```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab tensorflow
try:
    net.head = tf.keras.layers.Dense(2)  # net is built: too late
except ValueError as e:
    print(str(e)[:70].rsplit(' ', 1)[0], '...')
```

```{.python .input #model-construction-sequential-and-friends-containers-4}
%%tab jax
class ListMLP(PlainListMLP):
    def __init__(self, rngs):
        self.layers = nnx.List([nnx.Linear(20, 256, rngs=rngs),
                                nnx.Linear(256, 10, rngs=rngs)])

net = ListMLP(nnx.Rngs(d2l.get_key()))
state = nnx.state(net, nnx.Param)
net(X).shape, sum(x.size for _, x in state.flat_state())
```

:begin_tab:`mxnet`
现在 7,946 个参数都已注册。在 Gluon 里，通过属性赋值、`nn.Sequential` 或 `register_child` 来注册子模块。
:end_tab:

:begin_tab:`pytorch`
现在 7,946 个参数都已注册。直链用 `nn.Sequential`；只要 `forward` 方法要手工循环或索引子模块，就用 `nn.ModuleList` 或 `nn.ModuleDict`。
:end_tab:

:begin_tab:`tensorflow`
Keras 要求所有层都在 `__init__` 或 `build` 里挂接；从某个属性能够到达的任何层（包括列表或字典内部）都会被自动跟踪。
:end_tab:

:begin_tab:`jax`
用 `nnx.List`（映射则用 `nnx.Dict`），7,946 个参数都会被干净地注册。
:end_tab:
## 前向计算（Forward Computation）

因为模块的前向方法就是 Python，它可以调用任意的张量运算、循环、条件与跳跃路径。我们用这种灵活性来实现残差连接，然后再看框架编译训练步时会出现哪些约束。

### 残差连接（Residual Connections）

广泛使用而又不是直链的最简单架构，是*残差连接*：它把块的输入直接加到输出上 :cite:`He.Zhang.Ren.ea.2016*1`。用 $f$ 表示块的*主体*（body），这里是两层全连接层（fully connected layer），中间夹一个 ReLU，该块计算

$$\mathbf{y} = \mathbf{x} + f(\mathbf{x}).$$

只要 $f(\mathbf{x}) = \mathbf{0}$，这个块就退化为恒等映射（identity map），信号便能干净地穿过很深的堆叠，而每个块只学习一个修正量 $f(\mathbf{x})$，不必从零重建表示（representation）。:numref:`sec_resnet` 里的 ResNet 架构就依赖这个模式。没有哪个框架需要为残差连接准备特殊的内置层：在自定义模块里，它只是一行，`X + self.body(X)`：

```{.python .input #model-construction-forward-is-just-python-1}
%%tab mxnet
class ResidualBlock(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(nn.Dense(num_hiddens, activation='relu',
                               in_units=num_hiddens),
                      nn.Dense(num_hiddens, in_units=num_hiddens))

    def forward(self, X):
        return X + self.body(X)
```

```{.python .input #model-construction-forward-is-just-python-1}
%%tab pytorch
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)
```

```{.python .input #model-construction-forward-is-just-python-1}
%%tab tensorflow
class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu'),
            tf.keras.layers.Dense(num_hiddens)])

    def call(self, X):
        return X + self.body(X)
```

```{.python .input #model-construction-forward-is-just-python-1}
%%tab jax
class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs), nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)
```

![一个残差块。输入分成主体（Linear、ReLU、Linear）与恒等路径两路，再通过加法重新汇合。](../img/bg-residual-block.svg)
:label:`fig_bg_residual-block`

:numref:`fig_bg_residual-block` 画出了这条连线。把 $\mathbf{x}$ 与 $f(\mathbf{x})$ 相加，要求它们的形状一致，因此残差块只接受单一的隐藏宽度（width） `num_hiddens`。

:begin_tab:`tensorflow`
Keras 在层被构建时推断输入宽度，因此约束落在调用方：输入的列数不是 `num_hiddens` 时，加法就会失败。
:end_tab:

```{.python .input #model-construction-forward-is-just-python-2}
%%tab mxnet
block = ResidualBlock(24)
block.initialize()
block(mnp.random.normal(size=(2, 24))).shape
```

```{.python .input #model-construction-forward-is-just-python-2}
%%tab pytorch
block = ResidualBlock(24)
block(torch.randn(2, 24)).shape
```

```{.python .input #model-construction-forward-is-just-python-2}
%%tab tensorflow
block = ResidualBlock(24)
block(tf.random.normal((2, 24))).shape
```

```{.python .input #model-construction-forward-is-just-python-2}
%%tab jax
block = ResidualBlock(24, rngs=nnx.Rngs(d2l.get_key()))
X24 = jax.random.normal(d2l.get_key(), (2, 24))
block(X24).shape
```

前向方法也可以依赖既非输入、也非可训练参数的值。标量（scalar）常数可以放在普通的 Python 属性里；而从数据跟踪来的张量（例如输入的运行统计量）必须写入检查点，并随模型一起在设备（device）之间移动，同时不被优化器更新。如何注册这种不可训练的*缓冲区*（buffer），见 :numref:`subsec_params_buffers`。

### 即时执行与编译执行（Eager and Compiled Execution）

到目前为止，我们的前向传播都像普通 Python 一样，一次执行一个运算。然而，为了去掉 Python 的开销（overhead）并融合运算，框架可以追踪一次计算，再在以后的调用中重放编译好的计算图（computational graph）。这种加速是有代价的：编译执行会限制前向传播内部依赖于数据的 Python 控制流（control flow）。

:begin_tab:`mxnet, pytorch`
Gluon 的 `Block` 与 PyTorch 的 `nn.Module` 默认都*即时*执行（eager execution），逐条执行 Python 语句，因此依赖于数据的控制流就像 NumPy 一样（图编译见 :numref:`chap_performance`）。
:end_tab:

:begin_tab:`tensorflow`
直接调用是即时执行的，但 `d2l.Trainer` 会用 `tf.function` 编译训练步：在没有具体值的符号张量（symbolic tensor）上把 `call` 追踪一次。因为 Keras 不在 `Layer.call` 内部应用 AutoGraph，以张量的值为条件的 Python `while` 循环会在追踪时失败：
:end_tab:

:begin_tab:`jax`
直接调用是即时执行的，但 `d2l.Trainer` 会用 `nnx.jit` 编译训练步：在抽象*追踪器*（tracer）上把 `__call__` 追踪一次，这些追踪器带有形状和数据类型（dtype），但没有值。在 Python `while` 循环里对追踪器做分支会抛出错误：
:end_tab:
```{.python .input #model-construction-forward-is-just-python-4}
%%tab tensorflow
class HalvingNet(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.proj = tf.keras.layers.Dense(24)

    def call(self, X):
        X = self.proj(X)
        while tf.reduce_sum(tf.abs(X)) > 1:  # Depends on the values of X
            X = X / 2
        return tf.reduce_sum(X)

net = HalvingNet()
print(net(X))
try:
    tf.function(net)(X)
except tf.errors.OperatorNotAllowedInGraphError as e:
    print(type(e).__name__)
```

```{.python .input #model-construction-forward-is-just-python-4}
%%tab jax
class HalvingNet(nnx.Module):
    def __init__(self, rngs):
        self.proj = nnx.Linear(20, 24, rngs=rngs)

    def __call__(self, X):
        X = self.proj(X)
        while jnp.abs(X).sum() > 1:  # Depends on the values of X
            X = X / 2
        return X.sum()

net = HalvingNet(nnx.Rngs(d2l.get_key()))
print(net(X))
try:
    nnx.jit(lambda net, X: net(X))(net, X)
except jax.errors.TracerBoolConversionError as e:
    print(type(e).__name__)
```

:begin_tab:`tensorflow, jax`
即时执行会跑那个依赖于数据的循环，而追踪则拒绝把符号张量或追踪器转换成 Python 的 `bool`（这时要用 `tf.while_loop` 或 `jax.lax.while_loop`）。遍历静态模型结构的循环，例如迭代 `self.modules`，会在追踪时干净地展开。
:end_tab:
## 延迟初始化（Lazy Initialization）
:label:`sec_lazy_init`

### 由数据得到形状（Shapes from Data）

许多层的库允许一层在构造时只指定输出维度，再从第一个小批量推断输入宽度。

:begin_tab:`mxnet`
第一次前向传播之前，`nn.Dense(256)` 会创建输入维度未知、为 `-1` 的参数占位符（placeholder）：
:end_tab:

:begin_tab:`pytorch`
第一次前向传播之前，`nn.LazyLinear(256)` 持有一个没有形状的 `UninitializedParameter`：
:end_tab:

:begin_tab:`tensorflow`
第一次调用之前，`Dense(256)` 还完全没有分配任何变量：
:end_tab:

:begin_tab:`jax`
NNX 的层要求显式的输入宽度和输出宽度，并在 `__init__` 里立刻分配参数。
:end_tab:
```{.python .input #model-construction-lazy-initialization-shapes-from-data-1}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(256, activation='relu'))
net.add(nn.Dense(10))
{name: p.shape for name, p in net.collect_params().items()}
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-1}
%%tab pytorch
net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))
net[0].weight
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-1}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(256, activation='relu'),
                           tf.keras.layers.Dense(10)])
net.weights
```

:begin_tab:`mxnet, pytorch, tensorflow`
把第一个小批量 `X` 送进网络，形状便逐层传递，每个权重张量都被具体化：
:end_tab:
```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab mxnet
net.initialize()
net(X)
{name: p.shape for name, p in net.collect_params().items()}
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab pytorch
net(X)
net[0].weight.shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab tensorflow
net(X)
[w.shape for w in net.weights]
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-2}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 256, rngs=rngs), nnx.relu,
                     nnx.Linear(256, 10, rngs=rngs))
[(path, value.shape)
 for path, value in nnx.state(net, nnx.Param).flat_state()]
```

### 空跑之后再初始化（Initialization after a Dry Run）

延迟层让我们不必手工把输入维度从一层传到下一层，这件事在深层模型里很快就会出错。代价是，在数据流过网络之前，参数并不存在：那第一次传播之前，我们既不能查看参数数量，也不能运行依赖于形状的初始化器（initializer），例如 Xavier 初始化（Xavier initialization）（:numref:`subsec_xavier`）。因此延迟模型的初始化器要么事先记录下来，要么在一次*空跑*（dry run）之后再应用。空跑就是在一个虚拟小批量上做一次前向传播并丢弃输出，从而把每个形状都具体化。

:begin_tab:`mxnet`
`net.initialize(init.Xavier())` 事先记录初始化器，并在第一次前向传播时自动应用它。
:end_tab:

:begin_tab:`pytorch`
`d2l.Module.apply_init` 做一次不跟踪梯度的前向传播，以具体化延迟的形状，再通过 `self.apply` 在整棵模块树上应用一个初始化器回调（callback）：
:end_tab:

:begin_tab:`tensorflow`
Keras 的层在构造时接受 `kernel_initializer`，并在 `build` 运行时应用它（要么在第一次数据调用时，要么通过 `net.build((None, 20))`）。
:end_tab:

:begin_tab:`jax`
`nnx.Linear` 接受 `kernel_init`，并在构造函数里立刻抽取权重。
:end_tab:
```{.python .input #model-construction-lazy-initialization-shapes-from-data-3}
%%tab pytorch
@d2l.add_to_class(d2l.Module)  #@save
def apply_init(self, inputs, init=None):
    """Run a dry pass to fix lazy shapes, then apply `init`."""
    with torch.no_grad():
        self(*inputs)
    if init is not None:
        self.apply(init)
```

:begin_tab:`pytorch`
`nn.Module.apply(fn)` 对树上的每个模块调用 `fn`，而且先子后父：这又是一次对树的遍历。下面是带有 Xavier 均匀（uniform）初始化器的 `apply_init`：
:end_tab:

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(256, activation='relu'))
net.add(nn.Dense(10))
net.initialize(init.Xavier())
net(X)
net[0].weight.data().shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab pytorch
class TinyMLP(d2l.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(),
                                 nn.LazyLinear(10))

def init_xavier(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)

model = TinyMLP()
model.apply_init([X], init_xavier)
model.net[0].weight.shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab tensorflow
net = tf.keras.Sequential([
    tf.keras.layers.Dense(
        256, activation='relu',
        kernel_initializer=tf.keras.initializers.GlorotUniform()),
    tf.keras.layers.Dense(10)])
net.build((None, 20))
net.layers[0].kernel.shape
```

```{.python .input #model-construction-lazy-initialization-shapes-from-data-4}
%%tab jax
class TinyMLP(d2l.Module):
    def __init__(self, rngs):
        super().__init__()
        self.net = nnx.Sequential(
            nnx.Linear(20, 256,
                       kernel_init=nnx.initializers.xavier_uniform(),
                       rngs=rngs), nnx.relu,
            nnx.Linear(256, 10, rngs=rngs))

model = TinyMLP(nnx.Rngs(d2l.get_key()))
[(path, value.shape)
 for path, value in nnx.state(model, nnx.Param).flat_state()]
```

什么时候用延迟层，什么时候用显式维度？在不熟悉的数据集（dataset）上做快速原型时，延迟层很方便。对于生产模型，若我们要计数参数、用程序做初始化，或在没有虚拟数据的情况下从配置文件实例化，那么显式声明输入宽度和输出宽度更干净。本章其余部分采用的就是这个约定。

## 由配置构造模型（Models from a Config）

### 配置与构造器（Configs and Builders）

能否只凭保存下来的权重张量重建一个训练好的模型？并不能完全做到。训练好的模型同时包含数值数组，以及解释这些数组的代码。我们前面写下的每一个宽度和深度（depth），都直接硬编码在构造函数的调用里；权重文件只是间接反映这些选择（张量形状暴露了层的宽度，但数组里没有任何东西能暴露无参数的选择，例如 ReLU 还是 tanh）。

因此，随实验变化的架构超参数应当放进一个专门的*配置*对象（*config*）里，它可以与指标（metric）一起记录，并保存在检查点旁边；而拓扑（topology）本身（每个块计算什么、块与块如何连线）留在代码里。下面，一个 Python `dataclass` 记下四个架构字段，工厂函数（factory function） `build` 把任意配置变成一棵完整的模块树：

```{.python .input #model-construction-building-from-a-config-1}
%%tab mxnet
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig) -> nn.Block:
    net = nn.Sequential()
    net.add(nn.Dense(cfg.num_hiddens, in_units=cfg.num_inputs))
    for _ in range(cfg.num_blocks):
        net.add(ResidualBlock(cfg.num_hiddens))
    net.add(nn.Dense(cfg.num_outputs, in_units=cfg.num_hiddens))
    return net
```

```{.python .input #model-construction-building-from-a-config-1}
%%tab pytorch
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig) -> nn.Module:
    blocks = [ResidualBlock(cfg.num_hiddens) for _ in range(cfg.num_blocks)]
    return nn.Sequential(nn.Linear(cfg.num_inputs, cfg.num_hiddens),
                         *blocks, nn.Linear(cfg.num_hiddens, cfg.num_outputs))
```

```{.python .input #model-construction-building-from-a-config-1}
%%tab tensorflow
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig) -> tf.keras.Model:
    blocks = [ResidualBlock(cfg.num_hiddens) for _ in range(cfg.num_blocks)]
    return tf.keras.Sequential([tf.keras.Input((cfg.num_inputs,)),
                                tf.keras.layers.Dense(cfg.num_hiddens),
                                *blocks,
                                tf.keras.layers.Dense(cfg.num_outputs)])
```

```{.python .input #model-construction-building-from-a-config-1}
%%tab jax
@dataclass
class MLPConfig:
    num_inputs: int = 784
    num_hiddens: int = 256
    num_blocks: int = 4
    num_outputs: int = 10

def build(cfg: MLPConfig, rngs=None) -> nnx.Module:
    rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
    blocks = [ResidualBlock(cfg.num_hiddens, rngs=rngs)
              for _ in range(cfg.num_blocks)]
    return nnx.Sequential(
        nnx.Linear(cfg.num_inputs, cfg.num_hiddens, rngs=rngs), *blocks,
        nnx.Linear(cfg.num_hiddens, cfg.num_outputs, rngs=rngs))
```

单独一份配置就完全指定了该架构的一个实例：从 `num_inputs` 到 `num_hiddens` 的输入投影（projection），`num_blocks` 个残差块，以及一个输出头（output head）。注意 `blocks` 一开始是一个临时的 Python 列表，这里完全安全，因为它被解包进顺序容器时，每个块都会立刻注册。因为每一层都同时指定了输入宽度和输出宽度，我们可以马上查看并计数参数，而不需要空跑。

```{.python .input #model-construction-building-from-a-config-2}
%%tab mxnet
net = build(MLPConfig())
net.initialize()
[(name, p.shape) for name, p in net.collect_params().items()][:4]
```

```{.python .input #model-construction-building-from-a-config-2}
%%tab pytorch
net = build(MLPConfig())
[(name, tuple(p.shape)) for name, p in net.named_parameters()][:4]
```

```{.python .input #model-construction-building-from-a-config-2}
%%tab tensorflow
net = build(MLPConfig())
[(w.path, tuple(w.shape)) for w in net.weights][:4]
```

```{.python .input #model-construction-building-from-a-config-2}
%%tab jax
net = build(MLPConfig())
[(path, value.shape)
 for path, value in nnx.state(net, nnx.Param).flat_state()][:4]
```

得到的模型把一个由 784 维向量（vector）组成的小批量（例如展平的 Fashion-MNIST 图像）映射到 10 个输出 logit：

```{.python .input #model-construction-building-from-a-config-3}
%%tab mxnet
net(mnp.random.uniform(size=(2, 784))).shape
```

```{.python .input #model-construction-building-from-a-config-3}
%%tab pytorch
net(torch.rand(2, 784)).shape
```

```{.python .input #model-construction-building-from-a-config-3}
%%tab tensorflow
net(tf.random.uniform((2, 784))).shape
```

```{.python .input #model-construction-building-from-a-config-3}
%%tab jax
net(jax.random.uniform(d2l.get_key(), (2, 784))).shape
```

### 计数参数（Counting Parameters）

配置还让我们在分配任何内存之前，就能在纸面上算出模型精确的参数数量。输入投影有 $784 \cdot 256 + 256 = 200{,}960$ 个参数，每个残差块含两个稠密层（dense layer），合计 $2 \cdot (256 \cdot 256 + 256) = 131{,}584$ 个参数，输出层再增加 $256 \cdot 10 + 10 = 2{,}570$ 个，因此

$$200{,}960 + 4 \cdot 131{,}584 + 2{,}570 = 729{,}866$$

总共这些参数——由残差块主导。现在放大模型只需改配置里的两个字段，而不必编辑模型代码；遍历参数树即可核验我们的计算：

```{.python .input #model-construction-building-from-a-config-4}
%%tab mxnet
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    net = build(cfg)
    net.initialize()
    n = sum(p.data().size for p in net.collect_params().values())
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{n:,} parameters')
```

```{.python .input #model-construction-building-from-a-config-4}
%%tab pytorch
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    n = sum(p.numel() for p in build(cfg).parameters())
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{n:,} parameters')
```

```{.python .input #model-construction-building-from-a-config-4}
%%tab tensorflow
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{build(cfg).count_params():,} parameters')
```

```{.python .input #model-construction-building-from-a-config-4}
%%tab jax
for cfg in (MLPConfig(), MLPConfig(num_hiddens=512, num_blocks=8)):
    n = sum(x.size for _, x in nnx.state(build(cfg), nnx.Param).flat_state())
    print(f'num_hiddens={cfg.num_hiddens}, num_blocks={cfg.num_blocks}: '
          f'{n:,} parameters')
```

把隐藏宽度加倍，每个块内部的参数数量就变为四倍；再把块的数量加倍，这个总数再变为两倍，因此更大的那份配置所含的参数是原来的六倍以上。真实世界的基础模型（foundation model）遵循完全相同的模式：我们的 8B 语言模型由一份紧凑的配置（例如 32 个块、隐藏宽度 4,096）配上把模块树具体化的构造代码来指定。

要记住，配置保存的是超参数，不是实现代码。从检查点恢复一个模型需要三样东西：权重、配置，以及匹配的 `build` 函数和块的定义。在 :numref:`sec_read_write` 里，我们把权重和配置一起保存，代码则交给版本控制（version control）。

到目前为止，我们只是定位并计数了参数，还没有查看它们里面是什么。在 :numref:`sec_parameters` 里，我们打开模型所拥有的张量，核算训练消耗多少内存，并看看如何共享或冻结权重。

## 小结

模型构造由三个核心想法支撑。第一，每个神经网络（neural network）都是一棵模块树，每个参数都由它从根出发的路径唯一寻址。第二，优化器、检查点与设备转移都通过遍历已注册的子模块来工作，因此把层藏进未注册的容器，就会静默地把它们排除在训练和保存之外。第三，把会变化的维度分解进一份轻量的配置，再配上 `build` 函数，架构就容易记录、缩放和复现。在这些基本原理之上，自定义的前向方法给我们完整的 Python 灵活性（在编译执行下要受追踪约束），而延迟层为快速实验提供方便，代价是把形状的创建推迟到一次空跑。

## 练习

:begin_tab:`mxnet`
1. [code] **未注册的模块。** `PlainListMLP` 里的普通列表把它的层排除在 `collect_params()`、`initialize()` 和 `save_parameters` 之外，而且 `collect_params()` 会对此发出警告。预测，然后验证，另外两项操作会对模型做什么。
    1. 把一个批量（batch）送进一个新的 `PlainListMLP`，调用 `net.cast('float64')`，检查 `net.layers[0].weight.data()` 的数据类型，再把一个 `float64` 批量送进模型。
    1. 方法 `load_parameters` 是 `save_parameters` 的逆操作：它把保存的参数文件读进一个模型。对一个 `RegisteredListMLP` 做一次前向传播，用 `save_parameters` 保存它，再用 `load_parameters` 把文件载入一个新的 `PlainListMLP`。
    1. 这些失败里哪些是静默的，哪些会抛出错误？用同一种缺失的注册来解释两者。
:end_tab:

:begin_tab:`pytorch`
1. [code] **未注册的模块。** `PlainListMLP` 里的普通列表把它的层排除在 `net.parameters()`、`net.to(device)` 和 `net.state_dict()` 之外。预测，然后验证，另外三项操作会对模型做什么。
    1. 调用 `net.apply(init_xavier)`，并检查 `net.layers[0]` 的权重是否改变。
    1. 在列表里的 `nn.ReLU()` 之后加入 `nn.Dropout(0.5)`，调用 `net.eval()`，再把同一个输入送进模型两次。
    1. 方法 `load_state_dict` 是 `state_dict` 的逆操作：它把保存下来的张量字典复制进一个模型。调用 `net.load_state_dict(ModuleListMLP().state_dict())`。
    1. 这些失败里哪些是静默的，哪些会抛出错误？用同一种缺失的注册来解释这三者。
:end_tab:

:begin_tab:`tensorflow`
1. [code] **未注册的模块。** Keras 会跟踪构造函数赋给某个属性的层，但不会跟踪在 `call` *内部*创建的 `Dense` 层。这样的模型运行时不会抱怨。写一个出来，调用之后检查 `len(net.trainable_variables)`，解释优化器会训练什么，并解释这一层的权重在两次调用之间会发生什么。
:end_tab:

:begin_tab:`jax`
1. [code] **未注册的容器。** NNX 拒绝持有模块的普通 Python 列表，并指出修复办法是 `nnx.List` 和 `nnx.data`。
    1. 把 `ListMLP` 重写两遍：一遍把它的两层放进以 `'hidden'` 和 `'out'` 为键的 `nnx.Dict`，一遍把普通列表包进 `nnx.data`。验证两个版本里，全部 7,946 个参数都出现在 `nnx.state(net, nnx.Param)` 中。
    1. 把两个版本的参数路径与 `ListMLP` 的路径比较。检查点把状态存成从路径到数组的映射。两种重写里，哪一种能够恢复从 `ListMLP` 保存的检查点，为什么？
:end_tab:

2. **加宽残差块。** `ResidualBlock` 要求它的输入宽度和输出宽度一致。假设一个块把宽度 $d$ 映射到更大的宽度 $d'$，因此它的主体以一个宽度为 $d'$ 的层结束，跳跃路径也必须产生宽度 $d'$。给出一种带参数的办法来构造这条跳跃路径，以及一种不带参数的办法。对每一种，计数额外的参数，并说明哪些输出坐标仍然接收到恒等路径。

3. [code] **从零开始的模块。** ● 只用纯 Python 和 NumPy，不使用任何框架基类，写一个包装数组的 `Parameter` 类，以及一个最小的 `Module` 类，它的 `__setattr__` 会注册每一个被赋值的 `Parameter` 或 `Module`。给 `Module` 一个 `parameters()` 方法，递归进入已注册的子模块。写一个 `Module` 的子类 `Linear`，它持有一个权重和一个偏置（bias），用它的两个实例搭一个两层多层感知机，并验证 `parameters()` 返回全部四个数组。然后把这两层放进一个普通列表，检查 `parameters()` 返回什么，并扩展 `Module`，使列表版本也能找到全部四个数组。

    *改编自 CMU 10-714 的
    [作业 2](https://github.com/dlsyscourse/hw2) 第 2 题。*

:begin_tab:`mxnet`
4. [code] **延迟的输入宽度。** 构造一个 `nn.Sequential`，放入 `nn.Dense(256, activation='relu')` 和 `nn.Dense(10)`，调用 `initialize()`，先送入一个有 20 个特征的批量，再送入一个有 30 个特征的批量。根据第一次前向传播对每一层做了什么来解释结果。然后描述一个模型，它接受两种宽度的输入，同时共享第一层之后的每一层。
:end_tab:

:begin_tab:`pytorch`
4. [code] **延迟的输入宽度。** 构造 `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))`，先送入一个有 20 个特征的批量，再送入一个有 30 个特征的批量。根据第一次前向传播对每一层做了什么来解释结果。然后描述一个模型，它接受两种宽度的输入，同时共享第一层之后的每一层。
:end_tab:

:begin_tab:`tensorflow`
4. [code] **延迟的输入宽度。** 构造一个 `tf.keras.Sequential`，放入 `tf.keras.layers.Dense(256, activation='relu')` 和 `tf.keras.layers.Dense(10)`，先送入一个有 20 个特征的批量，再送入一个有 30 个特征的批量。根据第一次前向传播对每一层做了什么来解释结果。然后描述一个模型，它接受两种宽度的输入，同时共享第一层之后的每一层。
:end_tab:

:begin_tab:`jax`
4. [code] **共享的子模块。** 在多处复用同一个子模块，会把 :numref:`fig_blocks` 的模块树变成一张图。构造一个在两处使用同一个子模块的小网络。预测，然后验证：这个共享子模块的参数集合在 `nnx.state(net, nnx.Param)` 里出现一次还是两次？函数 `nnx.split(net)` 把模块分成静态的图定义和它的状态，`nnx.merge` 再由这两者重建模块。这样来回一次之后，这两处是否仍是同一个对象，用 `is` 来检查？
:end_tab:

[讨论](https://d2l.discourse.group/t/36752)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.1]{.kicker}

模块与模型构造<br>**模块树 · 子模块注册 · 容器 · 残差块 · 延迟形状 · 配置**
:::
:::

::: {.slide title="模型为何需要递归的簿记抽象（Why Models Need a Recursive Bookkeeping Abstraction）"}
[动机与规模]{.kicker}

::: {.cols .vc}
::: {.col}
- **分散的权重张量有几百个：** Llama 3 8B 堆叠 32 个 Transformer 块，每块 9 个参数数组，再加 3 个外层数组，合计 $32 \times 9 + 3 = 291$ 个不同的张量。
- **缺一不可的生命周期：** 每个张量都必须被优化器发现、序列化进检查点、完成初始化，并转移到 GPU 显存。
- **静默失败的危险：** 从模块注册表里漏掉一个权重数组，在 CPU 上的前向传播期间不会报错——那些权重只是停在初始化时的值上，保持冻结。
:::

::: {.col .fig .big}
@fig:ch05-bg-scale-bookkeeping
:::
:::
:::

::: {.slide title="模型是一棵按路径寻址的模块树（A Model Is a Tree of Modules Addressed by Path）"}
[模块树]{.kicker}

::: {.cols .vc}
::: {.col}
- **一路都是模块：** 每一层、复合块和完整网络都是一个**模块**：它拥有参数，注册子模块，并定义前向传播。
- **层次化的路径：** 每条边带有父模块注册子模块时所用的属性名或索引名，因此每个叶参数都由它从根出发的路径唯一命名（例如块 1、层 0、权重）。
:::

::: {.col .fig}
![](../img/bg-module-names.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="顺序容器把已注册的子模块串起来（Sequential Containers Chain Registered Children）"}
[模块抽象]{.kicker}

当层形成一条笔直的流水线时，顺序容器按整数索引注册每个子模块，并按插入顺序把激活值（activation）传过它们：

@model-construction-the-module-abstraction-1

@!model-construction-the-module-abstraction-2
:::

::: {.slide title="自定义模块子类会注册属性（Custom Module Subclasses Register Attributes）"}
[子类化基类模块]{.kicker}

::: {.cols .vc}
::: {.col}
@-model-construction-the-module-abstraction-3

@model-construction-the-module-abstraction-4

- **经由 `__setattr__` 的自动注册：** 赋值 `self.hidden = ...` 会把子模块插入模块的子注册表；始终调用 `net(X)`，以便运行钩子和构建器。
:::

::: {.col .fig}
@fig:ch05-bg-setattr-registry
:::
:::
:::

::: {.slide title="面向整个模型的操作都遍历模块注册表（Every Whole-Model Operation Walks the Module Registry）"}
[注册为何重要]{.kicker}

::: {.cols .vc}
::: {.col}
- **五次递归的树遍历：** 设置优化器、保存检查点、转移设备、初始化，以及切换模式和钩子，全都遍历已注册的子模块。
- **未注册的层的后果：** 它的权重从不更新，会被检查点漏掉，模型搬到 GPU 时留在原地，并且在评估（evaluation）期间仍保持训练模式的暂退法（dropout）与批量归一化（batch normalization, BatchNorm）。
:::

::: {.col .fig .big}
@fig:ch05-bg-tree-walk-ops
:::
:::
:::

::: {.slide title="顺序容器内部：注册加循环（Inside a Sequential Container: Registration + Loop）" except="mxnet"}
[编写容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 顺序容器只在 `__init__` 里注册子模块，并在 `forward` 里循环遍历它们：

@-model-construction-sequential-and-friends-containers-1

@model-construction-sequential-and-friends-containers-2
:::

::: {.col .fig}
@fig:ch05-bg-sequential-loop
:::
:::
:::

::: {.slide title="顺序容器内部：注册加循环（Inside a Sequential Container: Registration + Loop）" only="mxnet"}
[编写容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 顺序容器只在 `add` 里注册子模块，并在 `forward` 里循环遍历它们。
:::

::: {.col .fig}
@fig:ch05-bg-sequential-loop
:::
:::
:::

::: {.slide title="代码里的顺序容器（A Sequential Container in Code）" only="mxnet"}
[编写容器]{.kicker}

@-model-construction-sequential-and-friends-containers-1

@model-construction-sequential-and-friends-containers-2
:::

::: {.slide title="陷阱：普通 Python 列表对 PyTorch 隐藏层（Pitfall: Plain Python Lists Hide Layers from PyTorch）" only="pytorch"}
[普通列表陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- 把层存在普通的 Python `list` 里（`self.layers = [...]`），`forward` 仍能运行，但 `net.parameters()` 是空的（参数是 `0` 个，而不是 `7,946` 个）：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@pytorch
:::
:::
:::

::: {.slide title="陷阱：普通 Python 列表对 Gluon 隐藏层（Pitfall: Plain Python Lists Hide Layers from Gluon）" only="mxnet"}
[普通列表陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- 普通 Python `list` 里的层对 `net.initialize()` 和 `net.collect_params()` 是隐藏的（参数是 `0` 个，不是 `7,946` 个）：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@mxnet
:::
:::
:::

::: {.slide title="部分注册的模型会静默冻住内层（A Partly Registered Model Silently Freezes Inner Layers）" only="pytorch,mxnet"}
[静默的训练缺陷]{.kicker}

外层作为属性，中间层放在普通列表里：优化器会静默地接受这个模型。

@-model-construction-layers-in-a-plain-list-1

@!model-construction-layers-in-a-plain-list-2

- **梯度在流动，权重却保持冻结：** `self.first` 会更新（`True`），但优化器从未收到 `self.blocks`，因此它们的权重从不改变（`False, False`）。
:::

::: {.slide title="Keras 会扫描赋给属性的 Python 列表（Keras Scans Python Lists Assigned to Attributes）" only="tensorflow"}
[Keras 中的容器注册]{.kicker}

::: {.cols .vc}
::: {.col}
- Keras 的 `__setattr__` 会自动检查赋给模型属性的 Python 列表、元组和字典，从而跟踪全部 $7{,}946$ 个参数：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@tensorflow
:::
:::
:::

::: {.slide title="Flax NNX 在构造时拒绝模块的普通列表（Flax NNX Rejects Plain Lists of Modules at Construction）" only="jax"}
[NNX 中的容器注册]{.kicker}

::: {.cols .vc}
::: {.col}
- Flax NNX 在 `__init__` 期间扫描属性，如果普通 Python 列表里含有 `nnx.Module`，就立刻抛出 `ValueError`：

@model-construction-sequential-and-friends-containers-3
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@jax
:::
:::
:::

::: {.slide title="用模块容器修复列表注册（Fixing List Registration with Module Containers）" only="pytorch"}
[已注册的集合容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 把动态的层集合包进 `nn.ModuleList`（或 `nn.ModuleDict`），这样全部 $7{,}946$ 个参数都会在模块树里注册：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@pytorch
:::
:::
:::

::: {.slide title="用 register_child 修复列表注册（Fixing List Registration with register_child）" only="mxnet"}
[已注册的集合容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 通过 `self.register_child(layer)` 注册 Python 列表里的每个块，这样全部 $7{,}946$ 个参数都会出现在 `net.collect_params()` 里：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@mxnet
:::
:::
:::

::: {.slide title="Keras 禁止在构建之后再挂接层（Keras Forbids Attaching Layers After Build）" only="tensorflow"}
[Keras 中的结构完整性]{.kicker}

::: {.cols .vc}
::: {.col}
- 变量一旦构建，Keras 就锁住模块树——之后再挂接新的一层会立刻抛出 `ValueError`：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@tensorflow
:::
:::
:::

::: {.slide title="用 nnx.List 修复列表注册（Fixing List Registration with nnx.List）" only="jax"}
[已注册的集合容器]{.kicker}

::: {.cols .vc}
::: {.col}
- 把这一列层包进 `nnx.List`（或 `nnx.Dict`），就会把每个子模块注册进 `nnx.state(net, nnx.Param)`：

@model-construction-sequential-and-friends-containers-4
:::

::: {.col .fig}
@fig:ch05-bg-plain-list-trap@jax
:::
:::
:::

::: {.slide title="自定义前向传播：残差连接（Custom Forward Passes: The Residual Connection）"}
[非顺序的连线]{.kicker}

模块的前向方法可以表达任意的分支和跳跃路径，例如一个**残差块**，它把输入直接加到两层变换 $f(\mathbf{x})$ 上：

::: {.cols .vc}
::: {.col}
$$\mathbf{y} = \mathbf{x} + f(\mathbf{x})$$

- **恒等基线（baseline）：** 当 $f(\mathbf{x}) = \mathbf{0}$ 时，该块充当恒等映射 $\mathbf{y} = \mathbf{x}$，让很深的堆叠去学习逐步的修正。
- **形状不变量：** 逐元素（elementwise）加法要求 $\mathbf{x}$ 与 $f(\mathbf{x})$ 共享完全相同的特征宽度 `num_hiddens`。
:::

::: {.col .fig}
![](../img/bg-residual-block.svg){.nostretch width=60%}
:::
:::
:::

::: {.slide title="实现可复用的 ResidualBlock 模块（Implementing a Reusable ResidualBlock Module）"}
[前向传播就是 Python]{.kicker}

跳跃连接（skip connection）不需要特殊的框架原语——前向方法直接返回 `X + self.body(X)`：

@model-construction-forward-is-just-python-1

@model-construction-forward-is-just-python-2
:::

::: {.slide title="即时执行与编译执行：追踪的约束（Eager vs. Compiled Execution: Tracing Constraints）" only="tensorflow,jax"}
[图编译的限制]{.kicker}

::: {.cols .vc}
::: {.col}
- `d2l.Trainer` 在符号张量上把 `forward` 追踪一次，从而编译训练步：

@model-construction-forward-is-just-python-4
:::

::: {.col .fig}
@fig:ch05-bg-eager-vs-trace
:::
:::
:::

::: {.slide title="即时执行与图追踪（Eager Execution vs. Graph Tracing）" only="pytorch,mxnet"}
[前向执行模式]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时执行（默认）：** 在具体值上逐行运行，因此依赖于数据的 `if`/`while` 循环和 `print` 调试都能直接工作。
- **编译图的追踪：** 对已注册模块的静态循环（`for block in self.blocks:`）会干净地展开，而依赖于数据的分支则需要符号控制流。
:::

::: {.col .fig .big}
@fig:ch05-bg-eager-vs-trace
:::
:::
:::

::: {.slide title="延迟层在第一批数据上推断输入形状（Lazy Layers Infer Input Shapes on the First Batch）" except="jax"}
[推迟的形状推断]{.kicker}

::: {.cols .vc}
::: {.col}
- 延迟层在构造时只指定输出宽度，并在第一次前向传播时具体化权重矩阵：

@model-construction-lazy-initialization-shapes-from-data-1

@model-construction-lazy-initialization-shapes-from-data-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-dry-run
:::
:::
:::

::: {.slide title="Flax NNX 在构造时分配显式形状（Flax NNX Allocates Explicit Shapes at Construction）" only="jax"}
[即时的参数分配]{.kicker}

::: {.cols .vc}
::: {.col}
- Flax NNX 的层同时要求输入宽度和输出宽度（`nnx.Linear(20, 256, rngs=rngs)`），并在 `__init__` 里立刻分配权重：

@model-construction-lazy-initialization-shapes-from-data-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-dry-run@jax
:::
:::
:::

::: {.slide title="空跑之后再初始化延迟模型（Initializing Lazy Models After a Dry Run）" except="jax"}
[训练前先具体化形状]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为方差缩放（variance scaling）的初始化器依赖于 $n_{\text{in}}$ 与 $n_{\text{out}}$，延迟层必须在自定义初始化之前先做一次虚拟的前向传播（**空跑**）：

@model-construction-lazy-initialization-shapes-from-data-4
:::

::: {.col .fig}
@fig:ch05-bg-lazy-dry-run
:::
:::
:::

::: {.slide title="把架构配置与构造代码分开（Separating Architecture Configs from Builder Code）"}
[数据类配置]{.kicker}

::: {.cols .vc}
::: {.col}
- 生产代码把超参数分解进一个可序列化的 `@dataclass`，并配上一个 `build` 函数。
:::

::: {.col .fig}
@fig:ch05-bg-config-builder
:::
:::
:::

::: {.slide title="由配置构造模型（Building a Model from a Config）"}
[数据类配置]{.kicker}

::: {.cols .vc}
::: {.col}
@-model-construction-building-from-a-config-1
:::

::: {.col}
@model-construction-building-from-a-config-2
:::
:::
:::

::: {.slide title="由配置精确核算参数（Exact Parameter Accounting From the Config）"}
[解析计数与树遍历计数]{.kicker}

有了 `MLPConfig(num_inputs=784, num_hiddens=256, num_blocks=4, num_outputs=10)` 里的显式宽度，我们就能在纸面上算出精确的参数数量，并在模块树上核验：

| 模块组件 | 形状公式（$W + b$） | 参数数量 |
|:---|:---|---:|
| **输入投影（`0`）** | $784 \times 256 + 256$ | $200{,}960$ |
| **4 个残差块（`1..4`）** | $4 \times 2 \times (256 \times 256 + 256)$ | $526{,}336$ |
| **输出头（`5`）** | $256 \times 10 + 10$ | $2{,}570$ |
| **整个网络** | **10 个 Linear 层（20 个参数张量）** | **$729{,}866$** |

@!model-construction-building-from-a-config-4
:::

::: {.slide title="概念检查：模块树与参数缩放（Concept Check: Module Trees & Parameter Scaling）"}
[概念检查]{.kicker}

根据 `MLPConfig` 的架构（$d_{\text{in}}=784$，$K$ 个宽度为 $d$ 的残差块，$d_{\text{out}}=10$）把两个问题都算出来：

1. 假设程序员把 4 个残差块（`d = 256`）放进一个普通的 Python `list`（在一个不扫描列表的框架里），同时把输入层和输出层赋给 `self.first` 和 `self.last`。优化器会收到多少参数，在 GPU 上又会发生什么？
2. 为什么把 `num_hiddens`（$256 \to 512$）和 `num_blocks`（$4 \to 8$）都加倍，总参数数量的增长会超过 $6\times$（$729{,}866 \to 4{,}609{,}546$）？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **只有 $200{,}960 + 2{,}570 = 203{,}530$ 个参数**能到达优化器；那 $526{,}336$ 个块参数保持冻结。调用 `.to(gpu)` 只会移动外层，第一次前向传播会因 CPU/GPU 设备不一致而崩溃。
2. 每个残差块的权重随宽度**二次**增长（$2 d^2$），随深度线性增长（$K$），于是块参数乘上 $2^2 \times 2 = 8\times$（$526{,}336 \to 4{,}202{,}496$）。
:::
:::

::: {.slide title="小结：模块与模型构造（Summary: Modules and Model Construction）"}
[要点]{.kicker}

| 概念 | 机制 / 规则 | 实际的系统含义 |
|:---|:---|:---|
| **模块树** | 层与块的递归层次；叶子持有参数 | 每个参数都由从根到叶的点分路径唯一寻址 |
| **注册** | `__setattr__` 与已注册的模块容器 | 未注册的普通列表对优化器、检查点和 GPU 隐藏层 |
| **自定义 `forward`** | 任意的 Python 张量代码（例如 $\mathbf{x} + f(\mathbf{x})$）；通过 `net(X)` 调用 | 编译后的步禁止对张量的值做分支 |
| **延迟层** | 在第一个小批量上推断 $n_{\text{in}}$；空跑之后再初始化 | 适合快速原型；生产环境更偏好显式宽度 |
| **配置 + 构造器** | 可序列化的 `@dataclass` 超参数 + `build(cfg)` 工厂 | 重建模型需要权重 + 配置 + 构造代码 |
:::
