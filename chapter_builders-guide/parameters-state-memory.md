```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 参数、状态与内存（Parameters, State, and Memory）
:label:`sec_parameters`

在上一节里，我们把模型（model）组织成模块（module）树，使框架（framework）能自动找到每一个参数（parameter）。到目前为止，我们可以让框架在幕后管理这些张量（tensor），而不必追问模型还持有别的什么、训练（training）又需要多少内存（memory）。规模小时，这些细节很少成为问题。规模一大，它们就主导每一项工程决策。考虑一个 80 亿参数的模型，例如 :numref:`sec_model_construction` 中的 Llama 3。把它的权重（weight）存成 32 位浮点数要占 32 GB，然而*训练*它、哪怕还没处理单个样本，就要四倍于此（128 GB）：每个参数都需要一份对应的梯度（gradient），而 Adam 优化器（optimizer，:numref:`sec_adam`）还要再维护两个同样大小的张量，分别存放梯度及其平方的运行平均。这已经超过一块 80 GB 图形处理器（graphics processing unit, GPU）的内存。

要准确算出这样的预算，必须知道模型拥有的每一个张量，以及各自扮演的角色。日常工作流依赖的正是同一份清单：检查点（checkpoint）必须捕获前向传播（forward pass）所依赖的每一个持久张量，向 GPU 的传输必须把它们一起搬走，微调（fine-tuning）则必须干净地指明优化器可以更新哪些张量。

框架通过*注册*（registration）（:numref:`sec_model_construction`）把这些操作统一起来：每一层（layer）都把张量以结构化的名字注册进模块树，于是优化器、保存检查点的程序和设备（device）转移例程都可以遍历这一棵树。本节分三部分审视这棵状态（state）树。首先，区分可训练（trainable）的*参数*与不可训练的*缓冲*（buffer）。其次，按每个参数的字节数核算训练内存，并说明如何在不分配存储的情况下清点参数。第三，介绍两种反复出现的参数模式，权重绑定（weight tying）与冻结（freeze），它们贯穿语言建模（language modeling）与迁移学习（transfer learning）。

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab mxnet
import math
import os
from mxnet import autograd, gluon, np as mnp, npx
from mxnet.gluon import nn
npx.set_np()
```

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab pytorch
import torch
from torch import nn
```

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #parameters-state-memory-parameters-state-and-memory}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 状态树（The State Tree）

### 按路径访问（Access by Path）
:label:`subsec_param-access`

贯穿本节的例子是一个紧凑的残差（residual）多层感知机（multilayer perceptron, MLP）：输入层把 20 个特征（feature）投影到 64 个隐藏单元（hidden unit），接着是两个宽度为 64 的残差块，以及一个 10 单元的输出层。这里重新定义 :numref:`sec_model_construction` 中的 `ResidualBlock`，好让这份笔记本（notebook）可以独立成立：每个块都把两层 *body* 的输出直接加到自己的输入上。

```{.python .input #parameters-state-memory-accessing-parameters-1}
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

net = nn.Sequential()
net.add(nn.Dense(64), ResidualBlock(64), ResidualBlock(64), nn.Dense(10))
net.initialize()
X = mnp.random.normal(size=(2, 20))
net(X).shape
```

```{.python .input #parameters-state-memory-accessing-parameters-1}
%%tab pytorch
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))

    def forward(self, X):
        return X + self.body(X)

net = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                    ResidualBlock(64), nn.Linear(64, 10))
X = torch.randn(2, 20)
net(X).shape
```

```{.python .input #parameters-state-memory-accessing-parameters-1}
%%tab tensorflow
class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu'),
            tf.keras.layers.Dense(num_hiddens)])

    def call(self, X):
        return X + self.body(X)

net = tf.keras.Sequential([tf.keras.layers.Dense(64), ResidualBlock(64),
                           ResidualBlock(64), tf.keras.layers.Dense(10)])
X = tf.random.normal((2, 20))
net(X).shape
```

```{.python .input #parameters-state-memory-accessing-parameters-1}
%%tab jax
class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs), nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)

rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(nnx.Linear(20, 64, rngs=rngs),
                     ResidualBlock(64, rngs=rngs),
                     ResidualBlock(64, rngs=rngs),
                     nnx.Linear(64, 10, rngs=rngs))
X = jax.random.normal(rngs(), (2, 20))
net(X).shape
```

参数位于模块树的叶子上。通向任一叶子的点分路径（:numref:`fig_blocks`）与我们在 Python 里索引它的方式一致，调试单个层时很方便。然而优化器和检查点写入程序需要*同时*拿到*每一片*叶子，因此每个框架都提供一次整树遍历，连同路径一起给出全部参数。

:begin_tab:`mxnet`
在 Gluon 里，它是 `collect_params()`，一个以路径为键的字典。每个值都是一个 `Parameter`，把数组 `.data()` 和它的梯度 `.grad()` 捆在一起；在反向传播（backpropagation）写入之前，梯度一直是零。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，它是 `named_parameters()`。每个参数都是一个 `nn.Parameter`，也就是向模块系统把自己注册为可训练的张量，其梯度 `.grad` 在反向传播填入之前保持为 `None`。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 里，它是 `net.weights`，一份各自携带路径的变量列表。变量本身不存放梯度：`tf.GradientTape` 把梯度作为与变量平行的第二份列表返回。
:end_tab:

:begin_tab:`jax`
在 NNX 里，它是 `nnx.state(net, nnx.Param)`，其展平视图给出每个数组及其路径。参数本身不存放梯度：`nnx.grad` 把梯度作为另一棵路径相同的状态树返回。
:end_tab:

这个残差多层感知机一共含有 12 个参数张量。下面我们查看总数，以及属于第一个残差块的四个张量：

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab mxnet
named = list(net.collect_params().items())
len(named), [(name, p.shape) for name, p in named[2:6]]
```

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab pytorch
named = list(net.named_parameters())
len(named), [(name, p.shape) for name, p in named[2:6]]
```

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab tensorflow
len(net.weights), [(v.path, v.shape) for v in net.weights[2:6]]
```

```{.python .input #parameters-state-memory-accessing-parameters-5}
%%tab jax
params = nnx.state(net, nnx.Param)
flat = list(params.flat_state())
len(flat), [(path, leaf.shape) for path, leaf in flat[2:6]]
```

:begin_tab:`mxnet, pytorch`
像 `1.body.0.weight` 这样的名字，从 `net` 的子模块 `1`（第一个残差块）出发，经过 `body` 及其第一层 `0`，直到 `weight`（`net[1].body[0].weight`）。在 Gluon 中，`grad_req == 'write'` 标出可训练参数；在 PyTorch 中，只要模型没有缓冲，`state_dict()` 的键就与 `named_parameters()` 一致：
:end_tab:

:begin_tab:`tensorflow`
像 `sequential_2/residual_block/sequential/dense_1/kernel` 这样的路径，沿层名一直追到 `kernel`（`net.layers[1].body.layers[0].kernel`）。默认层名带有创建计数器，因此当路径必须在不同脚本之间对上时，要显式传入 `name=`。没有缓冲时，`net.weights` 等于 `net.trainable_weights`：
:end_tab:

:begin_tab:`jax`
像 `('layers', 1, 'body', 'layers', 0, 'kernel')` 这样的路径元组，对应 `net.layers[1].body.layers[0].kernel`。当只有可训练参数时，`nnx.state(net)` 与 `nnx.state(net, nnx.Param)` 一致：
:end_tab:
```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab mxnet
params = net.collect_params()
[name for name, p in params.items() if p.grad_req == 'write'] == list(params)
```

```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab pytorch
list(net.state_dict()) == [name for name, _ in net.named_parameters()]
```

```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab tensorflow
[v.path for v in net.weights] == [v.path for v in net.trainable_weights]
```

```{.python .input #parameters-state-memory-accessing-parameters-6}
%%tab jax
([path for path, _ in nnx.state(net).flat_state()]
 == [path for path, _ in params.flat_state()])
```

每个框架工具都沿着这些路径遍历同一棵状态树。上面的等式之所以成立，只是因为这个残差多层感知机里的每个张量恰好都可训练，并非所有层都如此。

### 参数与缓冲（Parameters and Buffers）
:label:`subsec_params_buffers`

假设一个模型用训练集（training set）上一次性算出的、按特征的均值和标准差（standard deviation）来标准化输入。这些统计量必须存进检查点（没有它们，推理（inference）时的预测就会出错），并与权重一起搬到 GPU 上，然而优化器*绝不能*用梯度下降（gradient descent）去更新它们，因为它们是数据的统计量，而不是学出来的权重。把它们存成普通的 Python 属性是不行的，因为模块遍历会忽略普通属性（:numref:`sec_model_construction`）。批量归一化（batch normalization）（:numref:`sec_batch_norm`，:cite:`Ioffe.Szegedy.2015`）依赖的正是同一类状态：运行均值与方差在训练的前向传播中更新，并在推理时使用。

这类持久的、不可训练的张量通常称为*缓冲*，每个框架都允许我们注册它们，使检查点和设备转移把它们包括进去，而优化器则跳过它们。于是层内的每个张量都有一条简单的三路规则：若优化器应当更新它，就注册为*参数*；若检查点和设备转移需要它、但不需要梯度，就注册为*缓冲*；若它只在一次前向或反向传播中存在（例如 :numref:`sec_backprop` 里反向传播缓存的中间激活（activation）），就保持为普通的局部变量。层宽之类的结构常量仍然是普通的 Python 属性。:numref:`tab_bg_tensor_kinds` 把这些规则收在一处，供以后查阅。

:层中的四类值，以及优化器、检查点和设备转移分别如何对待它们。
:label:`tab_bg_tensor_kinds`

| 种类 | 例子 | 优化器是否更新 | 是否写入检查点 | 是否随模型移动 |
|---|---|---|---|---|
| 参数 | 权重、偏置（bias） | 是 | 是 | 是 |
| 缓冲 | 输入统计量、批量归一化的运行均值 | 否 | 是 | 是 |
| 普通属性 | 层宽 | 否 | 否 | 否 |
| 局部变量 | 中间激活 | 否 | 否 | 否 |

为了说明，我们构造一个 `Standardizer` 模块：它先用预先算好的、逐特征的均值和标准差把输入标准化，再施加一个线性层。

:begin_tab:`mxnet`
`gluon.Constant` 注册一个 `grad_req='null'` 的 `Parameter`。
:end_tab:

:begin_tab:`pytorch`
`self.register_buffer(name, tensor)` 注册一个不可训练的缓冲。
:end_tab:

:begin_tab:`tensorflow`
`self.add_weight(..., trainable=False)` 注册一个不可训练的变量。
:end_tab:

:begin_tab:`jax`
子类化 `nnx.Variable`（这里是 `class Buffer(nnx.Variable)`）把缓冲与 `nnx.Param` 区分开。
:end_tab:
```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab mxnet
class Standardizer(nn.Block):
    def __init__(self, mean, std):
        super().__init__()
        self.mean = gluon.Constant(mean)
        self.std = gluon.Constant(std)
        self.out = nn.Dense(2)

    def forward(self, X):
        return self.out((X - self.mean.data()) / self.std.data())

sample = mnp.random.normal(0, 1, (100, 4)) * mnp.arange(1., 5.)
standardizer = Standardizer(sample.mean(axis=0), sample.std(axis=0))
standardizer.initialize()
standardizer(sample[:2])   # build the deferred Dense layer
list(standardizer.collect_params())
```

```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab pytorch
class Standardizer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)
        self.out = nn.Linear(4, 2)

    def forward(self, X):
        return self.out((X - self.mean) / self.std)

sample = torch.randn(100, 4) * torch.arange(1., 5.)
standardizer = Standardizer(sample.mean(0), sample.std(0, correction=0))
list(standardizer.state_dict())
```

```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab tensorflow
class Standardizer(tf.keras.layers.Layer):
    def __init__(self, mean, std, **kwargs):
        super().__init__(**kwargs)
        self.mean = self.add_weight(
            shape=mean.shape, trainable=False, name='mean',
            initializer=tf.keras.initializers.Constant(mean))
        self.std = self.add_weight(
            shape=std.shape, trainable=False, name='std',
            initializer=tf.keras.initializers.Constant(std))
        self.out = tf.keras.layers.Dense(2)

    def call(self, X):
        return self.out((X - self.mean) / self.std)

sample = tf.random.normal((100, 4)) * tf.range(1., 5.)
standardizer = Standardizer(tf.reduce_mean(sample, 0),
                            tf.math.reduce_std(sample, 0))
_ = standardizer(sample[:2])   # build the Dense layer
[v.path for v in standardizer.weights]
```

```{.python .input #parameters-state-memory-parameters-and-buffers-1}
%%tab jax
class Buffer(nnx.Variable):
    pass

class Standardizer(nnx.Module):
    def __init__(self, mean, std, *, rngs):
        self.mean = Buffer(mean)
        self.std = Buffer(std)
        self.out = nnx.Linear(4, 2, rngs=rngs)

    def __call__(self, X):
        return self.out((X - self.mean) / self.std)

sample = jax.random.normal(rngs(), (100, 4)) * jnp.arange(1., 5.)
standardizer = Standardizer(sample.mean(0), sample.std(0), rngs=rngs)
[(path, value.shape) for path, value in nnx.state(standardizer).flat_state()]
```

检视可训练与不可训练的状态可以确认：检查点看得到全部四个张量，而优化器只看得到线性层的权重和偏置：
```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab mxnet
{name: p.grad_req for name, p in standardizer.collect_params().items()}
```

```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab pytorch
[name for name, _ in standardizer.named_parameters()]
```

```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab tensorflow
([v.path for v in standardizer.trainable_weights],
 [v.path for v in standardizer.non_trainable_weights])
```

```{.python .input #parameters-state-memory-parameters-and-buffers-2}
%%tab jax
{'params': list(nnx.state(standardizer, nnx.Param)),
 'buffers': list(nnx.state(standardizer, Buffer))}
```


注册所管的远不止保存检查点与优化：像数据类型（dtype）转换（:numref:`sec_numerics`）和向 GPU 的传输（:numref:`sec_use_gpu`）这样的整模型操作，遍历的正是同一棵状态树，参数和缓冲一并搬走，未注册的普通属性则留在原地。

## 训练内存（Training Memory）

### 每个参数的字节数（Bytes per Parameter）

训练我们这个残差多层感知机要多少内存？只看模型和优化器状态，内存随三项逐参数的成分增长：参数本身、它的梯度，以及任何逐参数的优化器状态。普通的小批量（minibatch）随机梯度下降（stochastic gradient descent, SGD）不保存状态，因此在 32 位浮点（fp32，每个数 4 字节）下，每个参数消耗 8 字节。Adam 为每个参数再增加两个 fp32 张量：梯度的指数移动平均，以及梯度平方的指数移动平均。由于几乎所有大规模训练都使用 Adam 或其相近变体，这 16 字节就是实际的基线（baseline）：

| 训练状态 | 精度 | 每个参数的字节数 |
|---|---|---|
| 权重 | fp32 | 4 |
| 梯度 | fp32 | 4 |
| Adam 对梯度的平均 | fp32 | 4 |
| Adam 对其平方的平均 | fp32 | 4 |
| 合计 | | 16 |

这每个参数 16 字节是一个严格下界。它不含前向传播中为反向传播保存的中间*激活*（它们随批量（batch）大小和序列（sequence）长度增长）、临时的计算核（kernel）工作区，以及分配器碎片；这些我们都在 :numref:`sec_use_gpu` 里直接在 GPU 上测量。对我们这个残差多层感知机，这条基线算出来是：

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab mxnet
params = net.collect_params()
n = sum(p.data().size for p in params.values())
weights = sum(p.data().size * p.data().dtype.itemsize
              for p in params.values())   # fp32: 4 bytes
grads, adam_state = weights, 2 * weights
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab pytorch
n = sum(p.numel() for p in net.parameters())
weights, grads, adam_state = 4 * n, 4 * n, 8 * n   # bytes, all fp32
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab tensorflow
n = net.count_params()
weights = sum(int(tf.size(v)) * tf.as_dtype(v.dtype).size
              for v in net.weights)   # fp32: 4 bytes
grads, adam_state = weights, 2 * weights
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-1}
%%tab jax
leaves = jax.tree_util.tree_leaves(nnx.state(net, nnx.Param))
n = sum(x.size for x in leaves)
weights = sum(x.size * x.dtype.itemsize for x in leaves)   # fp32: 4 bytes
grads, adam_state = weights, 2 * weights
print(f'{n} parameters: {(weights + grads + adam_state) / 2**20:.2f} MiB '
      'for weights + gradients + Adam state')
```

我们可以用手算复核这个数目：输入层贡献 $20 \times 64 + 64 = 1344$ 个参数，每个残差块贡献 $2 \times (64 \times 64 + 64) = 8320$ 个，输出层再加 $64 \times 10 + 10 = 650$ 个，合计 18,634 个参数。Adam 的优化器状态不只是表里的一行理论数字：它是逐张量分配的真实内存，等于再添上整整两份模型：

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab mxnet
trainer = gluon.Trainer(net.collect_params(), 'adam')
with autograd.record():
    loss = net(X).sum()
loss.backward()
trainer.step(batch_size=1)   # the updater allocates the moments here
trainer.save_states('adam.states')
state_bytes = os.path.getsize('adam.states')
os.remove('adam.states')
state_bytes, 8 * n
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab pytorch
adam = torch.optim.Adam(net.parameters())
net(X).sum().backward()
adam.step()
moments = sum(t.numel() for state in adam.state.values()
              for t in state.values() if t.ndim > 0)
moments == 2 * n
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab tensorflow
adam = tf.keras.optimizers.Adam()
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(net(X))
grads = tape.gradient(loss, net.trainable_weights)
# the first step allocates the moments
adam.apply_gradients(zip(grads, net.trainable_weights))
moments = sum(int(tf.size(v)) for v in adam.variables
              if v.ndim > 0)   # skip step count and learning rate
moments == 2 * n
```

```{.python .input #parameters-state-memory-counting-parameters-counting-bytes-2}
%%tab jax
optimizer = nnx.Optimizer(net, optax.adam(1e-3), wrt=nnx.Param)
grads = nnx.grad(lambda model: model(X).sum())(net)
optimizer.update(net, grads)
moments = sum(x.size for x in jax.tree.leaves(optimizer.opt_state)
              if hasattr(x, 'ndim') and x.ndim > 0)
moments == 2 * n
```

:begin_tab:`mxnet`
Gluon 的 `Trainer` 持有这份状态，却不提供公开的遍历：每个参数第一次更新时，它的更新器会创建两个与权重同形状的零数组。它确实提供 `save_states`，把这份状态序列化出去，因此除去少量包装，文件里装的就是 Adam 的两份运行平均：每个参数 8 字节，也就是再多两份模型。
:end_tab:

:begin_tab:`pytorch`
`Adam` 在第一次 `step()` 时为每个参数分配两个矩（moment）。
:end_tab:

:begin_tab:`tensorflow`
Keras 的 `Adam` 在第一次调用 `apply_gradients` 时为每个权重分配两个矩。
:end_tab:

:begin_tab:`jax`
`nnx.Optimizer` 在构造时、任何更新之前，就把两个矩都分配好。
:end_tab:

对我们这个很小的多层感知机，这条基线不过是可以忽略的 0.28 MiB，所以前面几章几乎没想起内存。可是把同一套算术放大到 80 亿参数的模型，不论批量多大，都会立刻撞上 128 GB。你也许希望 16 位的*混合精度*（mixed precision）训练（:numref:`sec_numerics`）能把这个静态下限砍掉一半。出人意料的是，并不会：混合精度保留权重的 fp32 主副本和 Adam 的 fp32 矩，免得微小的更新在舍入之下消失 :cite:`Micikevicius.Narang.Alben.ea.2018`，而前向传播使用的 16 位数值是从它们转换来的。

### 不分配存储地计数（Counting Without Allocating）
:label:`subsec_count_without_alloc`

上面每一次参数计数，检查的都是已经分配好的张量。对一个 8B 模型，这个顺序反了：检查 32 GB 的权重能否放进内存，不应当先分配出 32 GB。好在清点参数只需要形状（shape）和数据类型，而这两者完全由构造函数收到的量决定。考虑 Llama 3 8B 的输出投影：它把 4,096 维的隐藏状态（hidden state）映射到 128,256 个词表（vocabulary）*词元*（token）上的 logit。它的权重矩阵有 $4096 \times 128{,}256 = 525{,}336{,}576$ 个条目（fp32 下为 2.1 GB）。下面我们实例化并清点这一层，而不分配它的存储。

:begin_tab:`mxnet`
用 `in_units` 构造的 `Dense` 层会立刻记下参数的形状，但在 `initialize()` 运行之前不分配内存：
:end_tab:

:begin_tab:`pytorch`
在 `with torch.device('meta'):` 里构造模块，会创建携带形状和数据类型、却不分配存储的*元*（meta）张量：
:end_tab:

:begin_tab:`tensorflow`
尚未构建的 `Dense` 层不分配变量；其 `kernel` 的形状 `(inputs, units)` 直接由输入宽度和 `head.units` 得出：
:end_tab:

:begin_tab:`jax`
`nnx.eval_shape` 抽象地追踪构造函数，返回带有形状和数据类型、但一个数组都没有分配的 `jax.ShapeDtypeStruct` 叶子：
:end_tab:
```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab mxnet
head = nn.Dense(128256, in_units=4096, use_bias=False)   # not initialized
n_head = sum(math.prod(p.shape) for p in head.collect_params().values())
print(head.weight, f'{n_head:,} parameters, '
      f'{4 * n_head / 1e9:.1f} GB in fp32')
```

```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab pytorch
with torch.device('meta'):
    head = nn.Linear(4096, 128256, bias=False)   # shapes, no data
n_head = sum(p.numel() for p in head.parameters())
print(head.weight.device, f'{n_head:,} parameters, '
      f'{4 * n_head / 1e9:.1f} GB in fp32')
```

```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab tensorflow
head = tf.keras.layers.Dense(128256, use_bias=False)   # not built
n_head = 4096 * head.units   # kernel shape: (inputs, units)
print(head.weights, f'{n_head:,} parameters, '
      f'{4 * n_head / 1e9:.1f} GB in fp32')
```

```{.python .input #parameters-state-memory-counting-without-allocating-1}
%%tab jax
key = d2l.get_key()   # drawn outside the abstract trace
head = nnx.eval_shape(lambda: nnx.Linear(
    4096, 128256, use_bias=False, rngs=nnx.Rngs(key)))
leaves = jax.tree.leaves(nnx.state(head, nnx.Param))
n_head = sum(x.size for x in leaves)
print(leaves, f'{n_head:,} params, {4 * n_head / 1e9:.1f} GB in fp32')
```

:begin_tab:`pytorch`
要在加载检查点之前把元设备上的模型物化出来，又不把时间浪费在随机初始化上，先调用 `to_empty(device=...)`，再调用 `load_state_dict`：
:end_tab:
```{.python .input #parameters-state-memory-counting-without-allocating-2}
%%tab pytorch
with torch.device('meta'):
    clone = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                          ResidualBlock(64), nn.Linear(64, 10))
clone = clone.to_empty(device='cpu')   # memory, no values yet
clone.load_state_dict(net.state_dict())
torch.equal(clone(X), net(X))
```

对一个 8B 模型的每一层做同样的抽象检查，就能得到精确的 80 亿参数个数，以及 128 GB 的训练下限，而不分配哪怕一个字节的张量内存。

## 共享参数与冻结参数（Shared and Frozen Parameters）

### 共享参数（Tied Parameters）

单个参数张量可以在网络里扮演多个角色。经典的例子来自语言建模（:numref:`sec_language-model`）：模型从词表 $V$ 中读入词元，并预测下一个词元。它的输入*嵌入*（embedding）是一张 $|V| \times d$ 的查找表，第 $v^\textrm{th}$ 行是词元 $v$ 的 $d$ 维表示；输出头则把 $d$ 维隐藏状态投影回 $|V|$ 个词元 logit，那是另一张几何与语义都完全相同的 $|V| \times d$ 表。把两层*绑定*到同一份共享权重（tied weights）上，就省去 $|V| \times d$ 个参数，并且常常改善泛化（generalization） :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`：作为输入时可以互换的词元，作为输出时自然也该得到相近的得分（score），而权重绑定强制使用单一、统一的词元几何。省下的内存可以非常可观：在 GPT-2 small 中 :cite:`Radford.Wu.Child.ea.2019`，这张共享的 $50257 \times 768$ 表大约占模型 1.24 亿个参数里的 3860 万，将近整个网络的三分之一。

![同一个权重矩阵 W，两处调用：嵌入按词元编号查出一行，输出头乘以它的转置以产生 logit。共享意味着两者指向同一个张量，于是两处使用产生的梯度累加到同一处。](../img/bg-weight-tying.svg)
:label:`fig_bg_weight-tying`

:numref:`fig_bg_weight-tying` 画出了这两处调用。我们在一个微型语言模型（language model）`ToyLM` 上验证这个机制，词表有 100 个词元，隐藏宽度为 $d = 16$。

:begin_tab:`mxnet`
因为 Gluon 把 `Dense` 的权重存成 `(outputs, inputs)`，`head` 与 `emb` 的形状都恰好是 $(|V|, d)$，而 `share_parameters` 把它们做成同一个 `Parameter` 的别名：
:end_tab:

:begin_tab:`pytorch`
赋值 `self.head.weight = self.emb.weight` 把两层做成同一个 `nn.Parameter` 张量的别名：
:end_tab:

:begin_tab:`tensorflow`
一个轻量的 `TiedHead` 层用 `tf.transpose(self.emb.embeddings)` 去乘隐藏状态，而不创建第二个变量：
:end_tab:

:begin_tab:`jax`
`nnx.Embed.attend(h)` 直接用 `self.emb` 嵌入表的转置来投影隐藏状态：
:end_tab:
```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab mxnet
class ToyLM(nn.Block):
    def __init__(self, vocab_size, d):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.body = nn.Dense(d, flatten=False)
        self.head = nn.Dense(vocab_size, use_bias=False, flatten=False)

    def forward(self, tokens):
        return self.head(npx.relu(self.body(self.emb(tokens))))

lm = ToyLM(vocab_size=100, d=16)
lm.initialize()
lm.head.share_parameters(lm.emb.collect_params())   # one tensor, two roles
tokens = mnp.random.randint(0, 100, (2, 8))
lm(tokens)
lm.head.weight is lm.emb.weight
```

```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab pytorch
class ToyLM(nn.Module):
    def __init__(self, vocab_size, d, tied=True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.body = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        if tied:
            self.head.weight = self.emb.weight   # one tensor, two roles

    def forward(self, tokens):
        return self.head(torch.relu(self.body(self.emb(tokens))))

lm = ToyLM(vocab_size=100, d=16)
lm.head.weight is lm.emb.weight
```

```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab tensorflow
class TiedHead(tf.keras.layers.Layer):
    def __init__(self, emb, **kwargs):
        super().__init__(**kwargs)
        self.emb = emb   # reuse the embedding layer; create nothing

    def call(self, h):
        return tf.matmul(h, self.emb.embeddings, transpose_b=True)

class ToyLM(tf.keras.Model):
    def __init__(self, vocab_size, d, tied=True, **kwargs):
        super().__init__(**kwargs)
        self.emb = tf.keras.layers.Embedding(vocab_size, d)
        self.body = tf.keras.layers.Dense(d)
        self.head = (TiedHead(self.emb) if tied else
                     tf.keras.layers.Dense(vocab_size, use_bias=False))

    def call(self, tokens):
        return self.head(tf.nn.relu(self.body(self.emb(tokens))))

lm = ToyLM(vocab_size=100, d=16)
tokens = tf.random.uniform((2, 8), 0, 100, dtype=tf.int32)
_ = lm(tokens)   # build
[(v.path, tuple(v.shape)) for v in lm.weights]
```

```{.python .input #parameters-state-memory-tied-parameters-1}
%%tab jax
class ToyLM(nnx.Module):
    def __init__(self, vocab_size, d, tied=True, *, rngs):
        self.tied = tied
        self.emb = nnx.Embed(vocab_size, d, rngs=rngs)
        self.body = nnx.Linear(d, d, rngs=rngs)
        self.head = None if tied else nnx.Linear(
            d, vocab_size, use_bias=False, rngs=rngs)

    def __call__(self, tokens):
        h = nnx.relu(self.body(self.emb(tokens)))
        if self.tied:
            return self.emb.attend(h)   # the embedding table, used as the head
        return self.head(h)

lm = ToyLM(vocab_size=100, d=16, rngs=rngs)
tokens = jax.random.randint(rngs(), (2, 8), 0, 100)
[(path, value.shape)
 for path, value in nnx.state(lm, nnx.Param).flat_state()]
```

共享矩阵会被计数一次还是两次？我们把共享的模型与一份未共享的对照相比较。

:begin_tab:`mxnet`
`collect_params()` 会列出指向同一个 `Parameter` 对象的两个名字，因此按 `id(p)` 去重（`Trainer` 内部就是这么做的）只会把这张表计数一次：
:end_tab:
```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab mxnet
untied = ToyLM(vocab_size=100, d=16)   # no share_parameters: its own head
untied.initialize()
untied(tokens)

def n_unique(net):
    unique = {id(p): p for p in net.collect_params().values()}
    return sum(p.data().size for p in unique.values())

(n_unique(lm), n_unique(untied))
```

```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab pytorch
untied = ToyLM(vocab_size=100, d=16, tied=False)
(sum(p.numel() for p in lm.parameters()),
 sum(p.numel() for p in untied.parameters()))
```

```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab tensorflow
untied = ToyLM(vocab_size=100, d=16, tied=False)
_ = untied(tokens)
(lm.count_params(), untied.count_params())
```

```{.python .input #parameters-state-memory-tied-parameters-2}
%%tab jax
untied = ToyLM(vocab_size=100, d=16, tied=False, rngs=rngs)
(sum(x.size for x in jax.tree.leaves(nnx.state(lm, nnx.Param))),
 sum(x.size for x in jax.tree.leaves(nnx.state(untied, nnx.Param))))
```

共享模型含有 $1600 + 272 = 1872$ 个参数（一张嵌入表加上 `body` 层），而未共享的版本再加第二张 $100 \times 16$ 的表，合计 3472 个参数。

:begin_tab:`mxnet, pytorch`
`collect_params()` 和 `state_dict()` 都保留指向同一份存储的两个键（`emb.weight` 与 `head.weight`）（下面印出的 PyTorch `named_parameters()` 只把共享张量列出一次）：
:end_tab:
```{.python .input #parameters-state-memory-tied-parameters-3}
%%tab mxnet
cp = lm.collect_params()
(cp['emb.weight'] is cp['head.weight'], list(cp))
```

```{.python .input #parameters-state-memory-tied-parameters-3}
%%tab pytorch
sd = lm.state_dict()
(sd['emb.weight'].data_ptr() == sd['head.weight'].data_ptr(),
 [name for name, _ in lm.named_parameters()])
```

一个张量被使用两次时，反向传播会发生什么？按照多元链式法则（chain rule），每一处调用都贡献自己的梯度项，两份贡献相加，成为共享张量的梯度。把未共享模型的两张表写成 $\mathbf{W}_\textrm{emb}$ 和 $\mathbf{W}_\textrm{head}$，并将它们初始化成与共享矩阵 $\mathbf{W}$ 相同的值，于是两个模型计算的函数完全相同，并且满足

$$\frac{\partial L}{\partial \mathbf{W}} =
\frac{\partial L}{\partial \mathbf{W}_\textrm{emb}} +
\frac{\partial L}{\partial \mathbf{W}_\textrm{head}}.$$

我们把共享权重复制进未共享模型，并在同一批量上比较梯度，从数值上验证这个恒等式：

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab mxnet
up = untied.collect_params()
for name, p in lm.collect_params().items():
    up[name].set_data(p.data())   # same values, separate tensors
with autograd.record():
    lm(tokens).sum().backward()
with autograd.record():
    untied(tokens).sum().backward()
bool(mnp.abs(lm.emb.weight.grad()
             - (untied.emb.weight.grad()
                + untied.head.weight.grad())).max() < 1e-6)
```

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab pytorch
untied.load_state_dict(lm.state_dict())   # same values, separate tensors
tokens = torch.randint(0, 100, (2, 8))
lm(tokens).sum().backward()
untied(tokens).sum().backward()
torch.allclose(lm.emb.weight.grad,
               untied.emb.weight.grad + untied.head.weight.grad)
```

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab tensorflow
untied.set_weights(lm.get_weights()   # tied values, head kernel materialized
                   + [tf.transpose(lm.emb.embeddings)])
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(lm(tokens))
g_tied = tape.gradient(loss, lm.emb.embeddings)
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(untied(tokens))
g_emb, g_head = tape.gradient(
    loss, [untied.emb.embeddings, untied.head.kernel])
g_emb = tf.convert_to_tensor(g_emb)   # densify the embedding-lookup gradient
bool(tf.reduce_max(tf.abs(g_tied - (g_emb + tf.transpose(g_head)))) < 1e-5)
```

```{.python .input #parameters-state-memory-tied-parameters-4}
%%tab jax
untied.emb.embedding[...] = lm.emb.embedding
untied.body.kernel[...] = lm.body.kernel
untied.body.bias[...] = lm.body.bias
untied.head.kernel[...] = lm.emb.embedding.T
g_tied = nnx.grad(lambda model: model(tokens).sum())(lm)
g_untied = nnx.grad(lambda model: model(tokens).sum())(untied)
jnp.allclose(g_tied['emb']['embedding'],
             g_untied['emb']['embedding'] + g_untied['head']['kernel'].T)
```

### 冻结的参数（Frozen Parameters）
:label:`subsec_freezing`

在新任务上微调预训练（pretrained）网络时（:numref:`sec_fine_tuning`），常见的做法是保持预训练骨干（backbone）不动，只训练一个全新的输出头，从而大幅削减对数据的需求和优化器占用的内存。把参数锁住、不让梯度更新，称为*冻结*。下面我们冻结一个全新残差多层感知机中除输出头以外的每一层，于是 18,634 个参数里只留下 650 个可训练。

:begin_tab:`mxnet`
`finetune[:-1].setattr('grad_req', 'null')` 关掉骨干子树上的梯度计算：
:end_tab:

:begin_tab:`pytorch`
对骨干的参数设置 `p.requires_grad = False`，就把它们排除在梯度累积之外：
:end_tab:

:begin_tab:`tensorflow`
设置 `layer.trainable = False`，会把该层的变量从 `trainable_weights` 移到 `non_trainable_weights`：
:end_tab:

:begin_tab:`jax`
在 NNX 中，一个 `trainable` 过滤器选出输出头（`layers[3]`），并同时传给 `nnx.grad` 和 `nnx.Optimizer(..., wrt=trainable)`：
:end_tab:
```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab mxnet
finetune = nn.Sequential()
finetune.add(nn.Dense(64), ResidualBlock(64),
             ResidualBlock(64), nn.Dense(10))
finetune.initialize()
finetune(X)
finetune[:-1].setattr('grad_req', 'null')

(sum(p.data().size for p in finetune.collect_params().values()
     if p.grad_req == 'write'),
 sum(p.data().size for p in finetune.collect_params().values()))
```

```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab pytorch
finetune = nn.Sequential(nn.Linear(20, 64), ResidualBlock(64),
                         ResidualBlock(64), nn.Linear(64, 10))
for p in finetune[:-1].parameters():
    p.requires_grad = False

(sum(p.numel() for p in finetune.parameters() if p.requires_grad),
 sum(p.numel() for p in finetune.parameters()))
```

```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab tensorflow
finetune = tf.keras.Sequential([tf.keras.layers.Dense(64), ResidualBlock(64),
                                ResidualBlock(64), tf.keras.layers.Dense(10)])
_ = finetune(X)   # build
for layer in finetune.layers[:-1]:
    layer.trainable = False

(sum(int(tf.size(v)) for v in finetune.trainable_weights),
 finetune.count_params())
```

```{.python .input #parameters-state-memory-freezing-parameters-1}
%%tab jax
finetune = nnx.Sequential(nnx.Linear(20, 64, rngs=rngs),
                          ResidualBlock(64, rngs=rngs),
                          ResidualBlock(64, rngs=rngs),
                          nnx.Linear(64, 10, rngs=rngs))

trainable = nnx.All(nnx.Param, lambda path, _: path[:2] == ('layers', 3))

def count(state):
    return sum(x.size for x in jax.tree.leaves(state))

n_train = count(nnx.state(finetune, trainable))
(n_train, count(nnx.state(finetune, nnx.Param)))
```

现在走一步 Adam，应当只更新输出头，更早的各层全部不动。我们在这一步之前和之后检查每一个参数。

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab mxnet
head_trainer = gluon.Trainer(finetune.collect_params(), 'adam',
                             {'learning_rate': 0.1})
before = {name: p.data().copy()
          for name, p in finetune.collect_params().items()}
with autograd.record():
    loss = finetune(X).sum()
loss.backward()
head_trainer.step(batch_size=1)
{name: bool((p.data() != before[name]).any())
 for name, p in finetune.collect_params().items()}
```

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab pytorch
head_opt = torch.optim.Adam(
    (p for p in finetune.parameters() if p.requires_grad), lr=0.1)
before = [p.clone() for p in finetune.parameters()]
finetune(X).sum().backward()
head_opt.step()
[not torch.equal(b, p) for b, p in zip(before, finetune.parameters())]
```

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab tensorflow
head_opt = tf.keras.optimizers.Adam(learning_rate=0.1)
before = [tf.identity(v) for v in finetune.weights]
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(finetune(X))
head_opt.apply_gradients(zip(tape.gradient(loss, finetune.trainable_weights),
                             finetune.trainable_weights))
[not bool(tf.reduce_all(b == v)) for b, v in zip(before, finetune.weights)]
```

```{.python .input #parameters-state-memory-freezing-parameters-2}
%%tab jax
head_opt = nnx.Optimizer(finetune, optax.adam(0.1), wrt=trainable)
before = nnx.to_pure_dict(nnx.state(finetune, nnx.Param))
grads = nnx.grad(lambda model: model(X).sum(),
                 argnums=nnx.DiffState(0, trainable))(finetune)
head_opt.update(finetune, grads)
stepped = nnx.to_pure_dict(nnx.state(finetune, nnx.Param))
jax.tree_util.tree_map(lambda a, b: bool((a != b).any()), before, stepped)
```

只有输出头的权重和偏置变了，优化器也只为这 650 个可训练参数分配了 Adam 的矩。
冻结有两个不易察觉的陷阱，哪一个都不会报错。
第一，冻结一个参数*并不会*收回已经分配的优化器状态。如果 Adam 优化器是在全部参数上构造的，并且已经走过一步，那么即便是后来才冻结的层，它仍然为每个参数持有 8 字节的运行矩：对 18,634 个参数无伤大雅，但在 80 亿参数的规模上代价高昂（练习里会探讨）。

第二个陷阱更容易漏掉：冻结挡住的是梯度，然而有些层的状态*不经*梯度也会改变。具体而言，只要层处于训练模式，批量归一化（:numref:`sec_batch_norm`）就在*前向传播*中更新运行均值和方差，完全绕过优化器。因此，冻结一个批量归一化层的可训练权重，是否也锁住它的运行统计量，取决于框架。下面我们让一个平移过的批量，在训练模式下穿过一个已冻结的批量归一化层，完全不走优化器步骤，再检查它的运行均值是否漂移。

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab mxnet
bn = nn.BatchNorm()
bn.initialize()
bn(mnp.zeros((8, 4)))           # the first call builds the deferred shapes
bn.gamma.grad_req = 'null'
bn.beta.grad_req = 'null'
before = bn.running_mean.data().copy()
x = mnp.random.normal(0, 1, (8, 4)) + 3
x.attach_grad()   # autograd needs a leaf; all Parameters are frozen
with autograd.record():
    bn(x).sum().backward()      # training mode: the statistics update
bool((bn.running_mean.data() == before).all())
```

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab pytorch
bn = nn.BatchNorm1d(4)
for p in bn.parameters():
    p.requires_grad = False
before = bn.running_mean.clone()
bn(torch.randn(8, 4) + 3)          # training mode: the statistics update
torch.allclose(bn.running_mean, before)
```

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab tensorflow
bn = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
_ = bn(tf.zeros((8, 4)), training=True)   # build, then freeze
bn.trainable = False
before = tf.identity(bn.moving_mean)
_ = bn(tf.random.normal((8, 4)) + 3, training=True)
bool(tf.reduce_all(bn.moving_mean == before))
```

```{.python .input #parameters-state-memory-freezing-parameters-4}
%%tab jax
bn = nnx.BatchNorm(4, use_running_average=False, momentum=0.9,
                   use_fast_variance=False, rngs=rngs)
before = bn.mean[...]
bn(jax.random.normal(rngs(), (8, 4)) + 3)   # training mode
bool(jnp.allclose(bn.mean, before))
```

:begin_tab:`mxnet`
运行均值移动了。冻结参数梯度（`grad_req='null'`）与把层切换到评估模式（evaluation mode）（`use_global_stats=True`）是两回事。微调时要锁住批量归一化层，两者都得设置。
:end_tab:

:begin_tab:`pytorch`
运行均值移动了。冻结参数梯度（`requires_grad=False`）与把层切换到评估模式（`bn.eval()`）是两回事。微调时要锁住批量归一化层，两者都得设置。
:end_tab:

:begin_tab:`jax`
运行均值移动了。冻结参数梯度（用一个 `nnx.Param` 过滤器）与把层切换到评估模式（`use_running_average=True`）是两回事。微调时要锁住批量归一化层，两者都得设置。
:end_tab:

:begin_tab:`tensorflow`
Keras 把 `BatchNormalization` 当成特例：`bn.trainable = False` 也会迫使它的运行统计量进入推理模式；不过对其他带状态的层（例如暂退法（dropout）），`trainable` 与 `training=False` 仍然是彼此独立的开关。
:end_tab:
本节检视过的每一个参数，无论共享、冻结还是取过平均，一开始都来自框架给出的初始值。下一节我们考察这些初始值如何选取，以及如何在整棵模块树上控制初始化（initialization）。

## 小结

模型的持久状态是一棵由具名张量组成的树，而注册决定框架的哪些操作看得到每个张量：优化器更新*参数*，检查点和设备转移还会纳入*缓冲*（没有梯度的持久张量，例如运行统计量），未注册的属性则被静默跳过。用 fp32 和 Adam 训练时，在计入激活之前，基线是每个参数 16 字节（权重、梯度，以及 Adam 的两个矩；对 8B 模型就是 128 GB），而抽象的形状检查让我们不必分配内存就能算出这样的预算。权重绑定让一个张量在多个角色上成为别名，因此只计数一次，并收到所有调用处的梯度之和；冻结会停住梯度更新，但不会释放已有的优化器状态，也不一定会阻止前向传播去更新批量归一化的运行统计量。

## 练习

1. [code] **运行统计量（Running Statistics）。** 本题只需要 :numref:`sec_batch_norm` 里批量归一化层的一个事实，也就是下面这条更新。在训练模式下，该层用小批量均值 $\hat{\boldsymbol{\mu}}_\mathcal{B}$ 和方差做归一化，而每一步训练都按下式更新运行均值 $\bar{\boldsymbol{\mu}}$：

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\, \bar{\boldsymbol{\mu}} + (1 - \rho)\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. 全新的层从 $\bar{\boldsymbol{\mu}} = \mathbf{0}$ 出发。预测该层在训练模式下处理 $k$ 个批量之后的 $\bar{\boldsymbol{\mu}}$，其中每个批量在每个特征上的小批量均值都是 3。在一个全新的、含 4 个特征的层上，对 $k = 1, 5, 20$ 检验这个预测，不要做任何优化器步骤，并读出该层默认使用的 $\rho$。
    1. 假设你把 $\bar{\boldsymbol{\mu}}$ 注册为可训练参数，并去掉上面的更新。训练损失（loss）会把什么梯度传给 $\bar{\boldsymbol{\mu}}$？这时的训练损失和评估准确率（accuracy），与未改动的模型相比如何？
    1. 找出一个只含 $\bar{\boldsymbol{\mu}}$ 的损失，使得每个小批量上、学习率（learning rate）为 $\eta$ 的梯度步能复现被去掉的那次更新，并给出与 $\rho$ 相符的 $\eta$。

2. [code] **内存占用（Memory Footprint）。** 写一个辅助函数，对 `net` 的每个顶层块报告其状态条目的个数，以及在每个参数都参与训练的 fp32 Adam 下所占的字节。
    1. 哪一个块占主导？输出宽度到多少时，输出层会超过一个残差块？
    1. 在两个残差块之间，对 64 个隐藏特征插入一个批量归一化层。扩展这个辅助函数，使它正确计入该层运行统计量的开销，并报告每个块的每条目字节数。哪些块占总字节的份额大于占总条目的份额，哪些块则更小？两个方向都加以解释。

:begin_tab:`mxnet`
3. [code] **绑定与冻结（Tying and Freezing）。** 考虑本节里已经共享的 `ToyLM`。
    1. 设置 `lm.emb.weight.grad_req = 'null'`。头发生了什么，还剩多少可训练参数？这说明绑定与冻结如何相互作用？
    1. 从 `lm` 的取值出发，构造一个嵌入保持固定、而头会适应的模型，并在一步优化器更新之后核验这两点。它存储多少参数、训练多少参数，与一个完全可训练的 `lm` 相比如何？
:end_tab:

:begin_tab:`pytorch`
3. [code] **绑定与冻结（Tying and Freezing）。** 考虑本节里已经共享的 `ToyLM`。
    1. 冻结 `lm.emb.weight`，但不要动 `lm.head`。还剩多少可训练参数，这说明绑定与冻结如何相互作用？
    1. 从 `lm` 的取值出发，构造一个嵌入保持固定、而头会适应的模型，并在一步优化器更新之后核验这两点。它存储多少参数、训练多少参数，与一个完全可训练的 `lm` 相比如何？
:end_tab:

:begin_tab:`tensorflow`
3. [code] **绑定与冻结（Tying and Freezing）。** 考虑本节里已经共享的 `ToyLM`。
    1. 设置 `lm.emb.trainable = False`，但不要动 `lm.head`。还剩多少可训练参数，头还能适应吗？这说明绑定与冻结如何相互作用？
    1. 从 `lm` 的取值出发，构造一个嵌入保持固定、而头会适应的模型，并在一步优化器更新之后核验这两点。它存储多少参数、训练多少参数，与一个完全可训练的 `lm` 相比如何？
:end_tab:

:begin_tab:`jax`
3. [code] **绑定与冻结（Tying and Freezing）。** 考虑本节里已经共享的 `ToyLM`。
    1. 把嵌入表排除在可训练过滤器之外，例如用 `nnx.All(nnx.Param, nnx.Not(nnx.PathContains('emb')))`，并把这个过滤器传给 `nnx.grad` 和 `nnx.Optimizer`。有多少参数得到训练，头还能适应吗？这说明绑定与冻结如何相互作用？
    1. 从 `lm` 的取值出发，构造一个嵌入保持固定、而头会适应的模型，并在一次更新之后核验这两点。它存储多少参数、训练多少参数，与一个完全可训练的 `lm` 相比如何？
:end_tab:

4. **微调的内存（Fine-Tuning Memory）。** 一个语言模型有 80 亿个参数。它的输出层是一个 $4096 \times 128{,}256$ 的矩阵，并不与嵌入共享。全部状态都是 fp32，优化器是 Adam。
    1. 当每个参数都参与训练时，权重、梯度以及 Adam 的运行平均占多少字节？仅这份状态就要填满多少块 80 GB 的 GPU？
    1. 除输出层以外全部冻结，并且只在输出层上构造优化器。现在的持久状态占多少字节，一块 80 GB 的 GPU 放得下吗？
    1. 反过来假设：在全部参数上构造的优化器，在冻结之前已经走过一步，并且之后仍然保留。还分配着多少字节，这份状态还放得下吗？

[讨论](https://d2l.discourse.group/t/36753)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.2]{.kicker}

参数、状态与内存<br>**状态树 · 可训练参数与缓冲 · 每参数 16 字节的 Adam 下限 · 权重绑定 · 冻结**
:::
:::

::: {.slide title="为何 8B 模型在批量大小为 1 之前就要 128 GB（Why an 8B Model Needs 128 GB Before Batch Size 1）"}
[系统内存预算]{.kicker}

::: {.cols .vc}
::: {.col}
- **四份全精度副本（$16\text{ B/param}$）：** `fp32` 的 Adam 存储权重 $\mathbf{w}$（$4\text{ B}$）、梯度 $\mathbf{g}$（$4\text{ B}$）、一阶矩 $\mathbf{m}$（$4\text{ B}$）和二阶矩 $\mathbf{v}$（$4\text{ B}$）。
- **80 亿参数的静态下限：** $8 \times 10^9 \times 16\text{ B} = 128\text{ GB}$，在载入任何一个输入批量之前，就已经超过一块 `80 GB` 的 GPU。
- **为何要读懂状态树：** 预算内存、保存检查点、冻结层，都要求跟踪状态树里的每一个张量。
:::

::: {.col .fig .big}
@fig:ch05-bg-adam-16b-floor
:::
:::
:::

::: {.slide title="贯穿本节的例子：两块残差的多层感知机（Running Example: A Two-Block Residual MLP）"}
[构造状态树]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们在一个紧凑的残差多层感知机上检视状态遍历（$20 \to 64 \to \text{ two } 64\text{-wide residual blocks } \to 10$），它含有 6 个线性层和 12 个参数张量：

@-parameters-state-memory-accessing-parameters-1
:::

::: {.col .fig}
@fig:ch05-bg-state-tree-paths
:::
:::
:::

::: {.slide title="按状态树中的路径访问参数（Accessing Parameters by Their Path in the State Tree）" except="tensorflow"}
[遍历这棵树]{.kicker}

::: {.cols .vc}
::: {.col}
- 一次整树迭代会给出每一片叶子，以及它在树中的路径：

@parameters-state-memory-accessing-parameters-5

@parameters-state-memory-accessing-parameters-6
:::

::: {.col .fig}
@fig:ch05-bg-state-tree-paths
:::
:::
:::

::: {.slide title="按状态树中的路径访问参数（Accessing Parameters by Their Path in the State Tree）" only="tensorflow"}
[遍历这棵树]{.kicker}

- 一次整树迭代会给出每一片叶子，以及它在树中的路径：

@parameters-state-memory-accessing-parameters-5

::: {.cols .vc}
::: {.col}
@parameters-state-memory-accessing-parameters-6
:::

::: {.col .fig}
@fig:ch05-bg-state-tree-paths
:::
:::
:::

::: {.slide title="层内张量的三路划分（The Three-Way Classification of Tensors in a Layer）"}
[参数与缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数：** 由优化器更新，写入检查点，并移到 GPU（$\mathbf{W}, \mathbf{b}, \mathbf{g}$）。
- **已注册的缓冲：** 优化器跳过，但写入检查点，并随模型移动或做类型转换（特征 $\boldsymbol{\mu}, \boldsymbol{\sigma}$，以及批量归一化的运行统计量）。
- **普通属性：** 检查点和设备转移都看不见它们；绝不要把持久张量存成普通的 Python 属性。
:::

::: {.col .fig .big}
@fig:ch05-bg-four-tensor-kinds
:::
:::
:::

::: {.slide title="在标准化模块中注册不可训练的缓冲（Registering Non-Trainable Buffers in a Standardizer）"}
[代码里的缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
- `Standardizer` 层把训练集的统计量 $\boldsymbol{\mu}$ 和 $\boldsymbol{\sigma}$ 注册为不可训练的缓冲。
:::

::: {.col .fig}
@fig:ch05-bg-standardizer-buffer
:::
:::
:::

::: {.slide title="带两个缓冲的标准化层（A Standardizer Layer with Two Buffers）"}
[代码里的缓冲]{.kicker}

::: {.cols .vc}
::: {.col}
@-parameters-state-memory-parameters-and-buffers-1
:::

::: {.col .narrow}
@!parameters-state-memory-parameters-and-buffers-1
:::
:::
:::

::: {.slide title="检查点纳入缓冲，优化器则跳过它们（Checkpoints Include Buffers; Optimizers Skip Them）"}
[过滤状态树]{.kicker}

::: {.cols .vc}
::: {.col}
- 把完整状态树与可训练参数相比较，可以确认 `mean` 和 `std` 会去到磁盘和 GPU，而优化器只更新 `weight` 和 `bias`：

@parameters-state-memory-parameters-and-buffers-2
:::

::: {.col .fig}
@fig:ch05-bg-standardizer-buffer
:::
:::
:::

::: {.slide title="核算残差多层感知机的参数与字节（Accounting for Parameters and Bytes in the Residual MLP）"}
[内存算术]{.kicker}

我们可以解析地核对残差多层感知机的参数个数，并按每个参数 16 字节的 `fp32` Adam 规则换算成字节：

| 层组 | 参数公式（$W + b$） | 参数个数 | `fp32` 的 Adam 状态（$16\text{ B/param}$） |
|:---|:---|---:|---:|
| **输入层（`0`）** | $20 \times 64 + 64$ | $1{,}344$ | $21{,}504\text{ B}$ |
| **残差块（`1`、`2`）** | $2 \times [2 \times (64 \times 64 + 64)]$ | $16{,}640$ | $266{,}240\text{ B}$ |
| **输出头（`3`）** | $64 \times 10 + 10$ | $650$ | $10{,}400\text{ B}$ |
| **整个网络** | **12 个参数张量** | **$18{,}634$** | **$298{,}144\text{ B}$（$0.28\text{ MiB}$）** |

@!parameters-state-memory-counting-parameters-counting-bytes-1
:::

::: {.slide title="验证 Adam 会分配整整两份模型（Verifying That Adam Allocates Two Full Model Copies）" except="jax"}
[优化器状态的分配]{.kicker}

::: {.cols .vc}
::: {.col}
- Adam 为每个参数保存运行中的一阶矩和二阶矩（$\mathbf{m}$ 与 $\mathbf{v}$），再增加 $2 \times 18{,}634 = 37{,}268$ 个浮点数（$8\text{ B/param}$）：

@parameters-state-memory-counting-parameters-counting-bytes-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-adam-moments
:::
:::
:::

::: {.slide title="验证 Adam 会分配整整两份模型（Verifying That Adam Allocates Two Full Model Copies）" only="jax"}
[优化器状态的分配]{.kicker}

::: {.cols .vc}
::: {.col}
- Adam 为每个参数保存运行中的一阶矩和二阶矩（$\mathbf{m}$ 与 $\mathbf{v}$），再增加 $2 \times 18{,}634 = 37{,}268$ 个浮点数（$8\text{ B/param}$）：

@parameters-state-memory-counting-parameters-counting-bytes-2
:::

::: {.col .fig}
@fig:ch05-bg-lazy-adam-moments@jax
:::
:::
:::

::: {.slide title="抽象地清点参数，而不分配内存（Counting Parameters Abstractly Without Allocating RAM）"}
[元设备与形状追踪]{.kicker}

::: {.cols .vc}
::: {.col}
- 框架只用形状和数据类型抽象地追踪构造函数。审计 Llama 3 8B 那个 $525.3\text{M}$ 参数（`2.1 GB`）的输出头时，分配的字节数为**零**：

@parameters-state-memory-counting-without-allocating-1
:::

::: {.col .fig}
@fig:ch05-bg-meta-shape-trace
:::
:::
:::

::: {.slide title="在目标硬件上物化元设备模型（Materializing a Meta-Device Model on Target Hardware）" only="pytorch"}
[不浪费的检查点加载]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `torch.device('meta')` 上构造，并在 `load_state_dict` 之前调用 `to_empty(device=...)`，就能跳过白白浪费的 CPU 随机初始化：

@parameters-state-memory-counting-without-allocating-2
:::

::: {.col .fig}
@fig:ch05-bg-meta-shape-trace
:::
:::
:::

::: {.slide title="权重绑定：一个参数张量，多个角色（Weight Tying: One Parameter Tensor in Multiple Roles）"}
[共享参数]{.kicker}

语言模型用一张 $|V| \times d$ 的嵌入表把输入词元编号映射成 $d$ 维向量，再用一张 $|V| \times d$ 的输出头把最终的 $d$ 维向量投影回 $|V|$ 个词元 logit：

::: {.cols .vc}
::: {.col}
- **共享的语义几何：** 把两层绑定到**完全相同**的 $|V| \times d$ 张量上，就强制使用统一的词元表示，并省去 $|V| \times d$ 个参数。
- **巨大的内存节省：** 在 GPT-2 small（$|V|=50{,}257, d=768$）中，这张共享表占 $124\text{M}$ 个参数中的 $38.6\text{M}$（整个网络的 $31\%$）。
:::

::: {.col .fig}
![](../img/bg-weight-tying.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在微型语言模型里实现权重绑定（Implementing Weight Tying in a Miniature Language Model）"}
[代码里的绑定]{.kicker}

::: {.cols .vc}
::: {.col}
@-parameters-state-memory-tied-parameters-1
:::

::: {.col .narrow}
- 在 `ToyLM`（$|V| = 100, d = 16$）中，输出投影是输入嵌入表的别名，因此这张表只存一次：

@!parameters-state-memory-tied-parameters-1
:::
:::
:::

::: {.slide title="共享张量会去重，并且只计数一次（Tied Tensors Are Deduplicated and Counted Once）"}
[参数去重]{.kicker}

::: {.cols .vc}
::: {.col}
- 遍历树时会对共享存储去重，因此 $100 \times 16 = 1{,}600$ 的嵌入表只计数一次（共享为 $1{,}872$，未共享为 $3{,}472$）：

@parameters-state-memory-tied-parameters-2
:::

::: {.col .fig}
@fig:ch05-bg-tied-dedup-grad
:::
:::
:::

::: {.slide title="各调用处的梯度累加进共享张量（Gradients from All Call Sites Sum Into a Tied Tensor）"}
[多元链式法则]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial \mathbf{W}} = \frac{\partial L}{\partial \mathbf{W}_{\text{emb}}} + \frac{\partial L}{\partial \mathbf{W}_{\text{head}}}$$

@parameters-state-memory-tied-parameters-4
:::

::: {.col .fig}
@fig:ch05-bg-tied-dedup-grad
:::
:::
:::

::: {.slide title="为迁移学习冻结参数（Freezing Parameters for Transfer Learning）"}
[选择性优化]{.kicker}

在小数据集（dataset）上微调预训练骨干时，我们**冻结**骨干的权重，只训练输出头（在我们的残差多层感知机里，是 $18{,}634$ 个参数中的 $650$ 个）：

@parameters-state-memory-freezing-parameters-1
:::

::: {.slide title="冻结之后，只有头在训练（After Freezing, Only the Head Trains）" layout="tall-output"}
[选择性优化]{.kicker}

::: {.cols .vc}
::: {.col}
@-parameters-state-memory-freezing-parameters-2
:::

::: {.col .narrow}
@!parameters-state-memory-freezing-parameters-2
:::
:::
:::

::: {.slide title="冻结参数的两个无声陷阱（Two Silent Pitfalls of Freezing Parameters）"}
[冻结带来的系统隐患]{.kicker}

::: {.cols .vc}
::: {.col}
@parameters-state-memory-freezing-parameters-4

- **陷阱 1：** 除非优化器只覆盖未冻结的参数，否则 Adam 的矩（$8\text{ B/param}$）会留在内存里。
- **陷阱 2：** 在训练模式下，除非切换到评估模式，否则批量归一化层仍可能在前向传播中更新运行均值和方差这些缓冲。
:::

::: {.col .fig}
@fig:ch05-bg-freezing-pitfalls
:::
:::
:::

::: {.slide title="概念检查：内存预算与参数共享（Concept Check: Memory Budgets & Parameter Sharing）"}
[概念检查]{.kicker}

在这个 80 亿参数的语言模型上检验你的理解（`fp32`、Adam，输出头有 $4096 \times 128{,}256 \approx 525\text{M}$ 个参数）：

1. 假设你冻结整个 80 亿参数的骨干，只留下 $525\text{M}$ 参数的输出头，并且只在头上构造 Adam。`fp32` 下需要多少持久状态内存，一块 `80 GB` 的 GPU 放得下吗？
2. 如果反过来，你在全部 80 亿参数上构造 Adam，跑了 1 步热身，*然后*才冻结骨干，并且不重建优化器，又会怎样？
3. 如果两层共享权重矩阵 $\mathbf{W}$，而你经由嵌入层冻结了 $\mathbf{W}$，`self.head` 还能适应吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$\approx 38.3\text{ GB}$（放得进一块 80 GB 的 GPU）：** 全部 80 亿个权重需要 $32\text{ GB}$，而 $525\text{M}$ 个头的梯度与 Adam 矩只需要 $12 \times 0.525\text{B} = 6.3\text{ GB}$。
2. **$\approx 98.1\text{ GB}$（在 80 GB 上会耗尽内存）：** Adam 在第 1 步就保留已分配的 $64\text{ GB}$ 矩（$32\text{ GB weights} + 64\text{ GB moments} + 2.1\text{ GB head grad}$）。
3. **不能：** 因为 `self.emb.weight` 与 `self.head.weight` 是同一个参数张量的别名，冻结其中一个就冻结了两个角色。
:::
:::

::: {.slide title="小结：参数、状态与内存（Summary: Parameters, State, and Memory）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数与缓冲：** 两者都会进入检查点和 GPU，而优化器只更新可训练参数。
- **静态内存与元设备计数：** `fp32` 的 Adam 花费 $16\text{ B/param}$（8B 为 `128 GB`）；元设备能在零物理分配下审计精确的字节预算。
- **权重绑定与冻结：** 共享张量只计数一次，并把各调用处的梯度相加；冻结时要过滤优化器，并把批量归一化切换到评估模式。
:::

::: {.col .fig .big}
@fig:ch05-bg-state-summary
:::
:::
:::
