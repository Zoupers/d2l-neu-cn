```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 实现（Implementation）
:label:`sec_mlp-implementation`

在 :numref:`sec_mlp` 里，我们手工设定权重（weight），用一个含两个修正线性单元（rectified linear unit, ReLU）的网络解出了异或（XOR）。现在让小批量（minibatch）随机梯度下降（stochastic gradient descent, SGD）直接从 Fashion-MNIST 图像中学习隐藏的特征（feature）。插入一个含 $h = 256$ 个 ReLU 单元的隐藏层（hidden layer），放在 $d = 784$ 个输入像素（pixel）和 $q = 10$ 个类别（class）logit 之间，会把参数（parameter）数量和每张图像的浮点运算次数（FLOPs）都增加到 26 倍（$203{,}530$ 个参数，softmax 回归（softmax regression）则是 $7{,}850$ 个）。

在本节中，我们实现这个两层的多层感知机（multilayer perceptron, MLP）：既从零开始写出 `MLPScratch`，也用框架（framework）的 `Sequential` 容器写出简洁实现 `MLP`。再用三项快速的训练（training）前健全性检查（sanity check）核验未经训练的网络，把它的学习曲线（learning curve）和 GPU 上每轮（epoch）的耗时与 softmax 回归对照，并查看隐藏单元（hidden unit）在 $\mathbf{W}^{(1)}$ 中学到的权重模式。

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mlp-implementation-implementation-of-multilayer-perceptrons}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mlp-implementation-implementation-1}
import time
```

## 从零开始实现（Implementation from Scratch）

### 参数与前向传播（The Parameters and Forward Pass）

把每张 $28 \times 28$ 的图像展平为 $d = 784$ 个特征。一个有 $h = 256$ 个隐藏单元、$q = 10$ 个输出的单隐藏层多层感知机（:numref:`fig_mdl-mlp-arch`）会分配四个参数张量（tensor）：

$$\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}, \quad \mathbf{b}^{(1)} \in \mathbb{R}^{256}, \quad \mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}, \quad \mathbf{b}^{(2)} \in \mathbb{R}^{10}.$$

![Fashion-MNIST 上这个多层感知机的架构（architecture）：含 $n$ 张图像的小批量被展平成 $n \times 784$，经过仿射层（affine layer）和 ReLU，成为 $n \times 256$ 的隐藏表示（representation）$\mathbf{H}$，再投影为 $n \times 10$ 的类别 logit $\mathbf{O}$。](../img/mdl-mlp-arch.svg)
:label:`fig_mdl-mlp-arch`

为了让与 softmax 回归的对照保持受控，我们把两个权重矩阵（matrix）都从 $\mathcal{N}(0, 0.01^2)$ 做初始化（initialization），两个偏置（bias）都设为 $0$（在 :numref:`sec_numerical_stability` 里会看到，为什么必须用随机初始化来打破隐藏单元之间的对称性（symmetry），以及 He 初始化（He initialization）如何改进 `std=0.01`）：

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab mxnet
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal, zero = init.Normal(std), init.Zero()
        self.W1 = gluon.Parameter('W1', shape=(num_inputs, num_hiddens),
                                  init=normal)
        self.b1 = gluon.Parameter('b1', shape=(num_hiddens,), init=zero)
        self.W2 = gluon.Parameter('W2', shape=(num_hiddens, num_outputs),
                                  init=normal)
        self.b2 = gluon.Parameter('b2', shape=(num_outputs,), init=zero)
        self.initialize()
```

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab pytorch
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W1 = nn.Parameter(d2l.normal(0, std, (num_inputs, num_hiddens)))
        self.b1 = nn.Parameter(d2l.zeros(num_hiddens))
        self.W2 = nn.Parameter(d2l.normal(0, std, (num_hiddens, num_outputs)))
        self.b2 = nn.Parameter(d2l.zeros(num_outputs))
```

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab tensorflow
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W1 = self.add_weight(name='W1', shape=(num_inputs, num_hiddens),
                                  initializer=self.normal())
        self.b1 = self.add_weight(name='b1', shape=(num_hiddens,),
                                  initializer='zeros')
        self.W2 = self.add_weight(name='W2', shape=(num_hiddens, num_outputs),
                                  initializer=self.normal())
        self.b2 = self.add_weight(name='b2', shape=(num_outputs,),
                                  initializer='zeros')

    def normal(self):
        # A new initializer for each weight matrix: one initializer object
        # returns the same values every time it is called
        return tf.keras.initializers.RandomNormal(stddev=self.std)
```

```{.python .input #mlp-implementation-initializing-model-parameters}
%%tab jax
class MLPScratch(d2l.Classifier):
    """An MLP with one hidden layer, implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, num_hiddens, lr, std=0.01,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.W1 = nnx.Param(
            rngs.params.normal((num_inputs, num_hiddens)) * std)
        self.b1 = nnx.Param(jnp.zeros(num_hiddens))
        self.W2 = nnx.Param(
            rngs.params.normal((num_hiddens, num_outputs)) * std)
        self.b2 = nnx.Param(jnp.zeros(num_outputs))
```

接下来从零开始实现逐元素（elementwise）激活函数（activation function）`relu(X)`：把 `X` 乘以布尔（Boolean）掩码（mask）`X > 0`，正的元素原样通过，负的元素变为零：

:begin_tab:`tensorflow`
TensorFlow 不会把浮点（floating-point）张量与布尔张量相乘，所以要先把掩码转换成 `X.dtype`。
:end_tab:

```{.python .input #mlp-implementation-model-1}
%%tab mxnet
def relu(X):
    return X * (X > 0)
```

```{.python .input #mlp-implementation-model-1}
%%tab pytorch
def relu(X):
    return X * (X > 0)
```

```{.python .input #mlp-implementation-model-1}
%%tab tensorflow
def relu(X):
    return X * tf.cast(X > 0, X.dtype)
```

```{.python .input #mlp-implementation-model-1}
%%tab jax
def relu(X):
    return X * (X > 0)
```

然后把隐藏层写成 `hidden(self, X)`：它把每个图像小批量展平为 `(-1, self.num_inputs)`，并计算 $\mathbf{H} = \mathrm{relu}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$，因此 `forward(self, X)` 只返回原始的类别 logit $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$（直接交给 `Classifier.loss`）：

```{.python .input #mlp-implementation-model-2}
%%tab mxnet
@d2l.add_to_class(MLPScratch)
def hidden(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return relu(d2l.matmul(X, self.W1.data()) + self.b1.data())

@d2l.add_to_class(MLPScratch)
def forward(self, X):
    return d2l.matmul(self.hidden(X), self.W2.data()) + self.b2.data()
```

```{.python .input #mlp-implementation-model-2}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(MLPScratch)
def hidden(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return relu(d2l.matmul(X, self.W1) + self.b1)

@d2l.add_to_class(MLPScratch)
def forward(self, X):
    return d2l.matmul(self.hidden(X), self.W2) + self.b2  # The logits
```


### 训练前检查（Checks before Training）

启动长时间的训练之前，把一个只有 8 张图像的切片送进*未经训练*的网络，就能在几毫秒内核验三条不变量（invariant）：

1. **形状（shape）：** `H` 的形状是 `(8, 256)`，`O` 的形状是 `(8, 10)`。
2. **初始损失（loss）：** 接近零的权重产生接近零的 logit（$\hat{y}_j \approx 1/10$），因此初始交叉熵（cross-entropy）损失就紧靠在 $\log 10 \approx 2.303$ 附近。
3. **处于激活的 ReLU 比例：** 偏置为零、权重对称时，隐藏预激活（pre-activation）里大约有 $50\%$ 为正。

```{.python .input #mlp-implementation-checks-before-training}
data = d2l.FashionMNIST(batch_size=256)
model = MLPScratch(num_inputs=784, num_outputs=10, num_hiddens=256, lr=0.1)
X, y = next(iter(data.train_dataloader()))
X, y = X[:8], y[:8]  # Eight images suffice for the checks
H, O = model.hidden(X), model(X)
active = d2l.reduce_mean(d2l.astype(H > 0, d2l.float32))
print('H:', H.shape, 'O:', O.shape)
print(f'loss {d2l.numpy(model.loss(O, y)):.3f}, '
      f'fraction of active units {d2l.numpy(active):.2f}')
```

### 训练（Training）

现在在 Fashion-MNIST 上训练 `MLPScratch`，共 $30$ 轮，小批量大小为 $256$，学习率（learning rate）为 $\eta = 0.1$（传入 `num_gpus=1`，这样只要有 GPU，`Trainer` 就会使用它）：

```{.python .input #mlp-implementation-training}
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
trainer.fit(model, data)
```

## 简洁实现（Concise Implementation）

用各框架的 `Sequential` 容器以及内置的线性层（linear layer）和 ReLU 层，同样的架构可以写成短短几行，不必手工准备参数数组。权重按 $\mathcal{N}(0, 0.01^2)$ 来靠近 `MLPScratch`：PyTorch 在 `weight_init` 里把 `weight` 设成这个正态、把 `bias` 设为 $0$；TensorFlow 的 `kernel_initializer` 与 JAX 的 `kernel_init` 设成这个正态，偏置留在默认的 $0$；MXNet 则对整个网络调用 `initialize(init.Normal(sigma=0.01))`：

```{.python .input #mlp-implementation-model-2-2}
%%tab mxnet
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu'),
                     nn.Dense(num_outputs))
        self.net.initialize(init.Normal(sigma=0.01))
```

```{.python .input #mlp-implementation-model-2-2}
%%tab pytorch
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.Flatten(), nn.LazyLinear(num_hiddens),
                                 nn.ReLU(), nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        # The Trainer calls this once the lazy layers know their shapes
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)
```

```{.python .input #mlp-implementation-model-2-2}
%%tab tensorflow
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=normal(stddev=0.01)),
            tf.keras.layers.Dense(num_outputs,
                                  kernel_initializer=normal(stddev=0.01))])
```

```{.python .input #mlp-implementation-model-2-2}
%%tab jax
class MLP(d2l.Classifier):
    """An MLP with one hidden layer, built from framework layers."""
    def __init__(self, num_outputs, num_hiddens, lr, num_inputs=784,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        normal = nnx.initializers.normal(0.01)
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens, kernel_init=normal,
                       rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, num_outputs, kernel_init=normal,
                       rngs=rngs))

    def forward(self, X):
        return self.net(X.reshape((X.shape[0], -1)))  # Flatten each image
```


## 与 softmax 回归的比较（Comparison with Softmax Regression）

### 准确率（Accuracy）

在同一个 `Trainer` 上再训练 $30$ 轮。`curves` 先放入已经训好的从零开始模型的 `trainer.history['val_acc']`，再训练简洁实现的 `MLP(num_outputs=10, num_hiddens=256, lr=0.1)` 和 `d2l.SoftmaxRegression(num_outputs=10, lr=0.1)`。这两个模型（model）的验证（validation）准确率（accuracy）写入 `curves`，用 `time.perf_counter` 量得的每轮平均挂钟时间（wall-clock time）写入 `seconds`；从零开始的模型不在这次计时里：

```{.python .input #mlp-implementation-accuracy-1}
curves, seconds = {'MLP from scratch': trainer.history['val_acc']}, {}
trainer.board.display = False
models = {'concise MLP': MLP(num_outputs=10, num_hiddens=256, lr=0.1),
          'softmax regression': d2l.SoftmaxRegression(num_outputs=10, lr=0.1)}
for name, net in models.items():
    start = time.perf_counter()
    trainer.fit(net, data)
    seconds[name] = (time.perf_counter() - start) / trainer.max_epochs
    curves[name] = trainer.history['val_acc']
```

把 `curves` 里第 1 轮到第 30 轮的三条验证准确率历史画出来，就可以把从零开始的多层感知机和简洁实现的多层感知机，直接与线性 softmax 基线（baseline）比较：

```{.python .input #mlp-implementation-accuracy-2}
d2l.plot(list(range(1, trainer.max_epochs + 1)), list(curves.values()),
         'epoch', 'validation accuracy', legend=list(curves))
```

为了抹平单轮验证的起伏，我们打印每个模型最后五轮的平均验证准确率（`acc[-5:]`），并同时给出 `MLPScratch` 的训练集（training set）准确率：

```{.python .input #mlp-implementation-accuracy-3}
print('validation accuracy averaged over the last 5 epochs')
for name, acc in curves.items():  # A single epoch can land a few points low
    print(f'  {name}: {sum(acc[-5:]) / 5:.3f}')
train_acc = trainer.evaluate(model, data, train=True)['acc']
print(f'training accuracy of the MLP from scratch: {train_acc:.3f}')
```

学习曲线里有两个值得注意的现象：

1. **来自 `std=0.01` 的缓慢预热（warmup）：** 到第 1 轮，两个多层感知机实际上都落后于 softmax 回归。因为 $\mathbf{W}^{(1)}$ 和 $\mathbf{W}^{(2)}$ 的元素一开始都在 $0.01$ 附近，隐藏激活 $\mathbf{H}$ 以及反向传播（backpropagation）进 $\mathbf{W}^{(1)}$ 的梯度（gradient）都会被压低一个 $0.01$ 的因子，直到 $\mathbf{W}^{(2)}$ 长大；这个瓶颈要到 :numref:`sec_numerical_stability` 里用 He 初始化才能去掉。
2. **削去五分之一的分类（classification）错误：** 到第 26–30 轮，softmax 回归的验证准确率停滞在 $84\%$ 左右（错误率（error rate）为 $16\%$），两个多层感知机则达到 $\sim 87\%$ 的验证准确率（错误率 $\sim 13\%$，训练准确率为 $87$–$90\%$），大约消除了 softmax 回归那些错误中的 $20\%$。

还剩下哪些错误？在 :numref:`sec_fashion_mnist` 里我们看到，四件上身服装（T-shirt、pullover、coat 和 shirt）长得很像，因此它们最可疑。对刚刚训练的两个模型，我们统计验证错误的数量，以及其中把一件上身服装错认成另一件的数量：

```{.python .input #mlp-implementation-accuracy-4}
tops = [0, 2, 4, 6]  # T-shirt/top, pullover, coat, shirt
for name, net in models.items():
    errors = among_tops = 0
    for batch in data.val_dataloader():
        X, y = trainer.prepare_batch(batch)
        pred, y = d2l.numpy(net(X)).argmax(axis=1), d2l.numpy(y)
        errors += (pred != y).sum()
        among_tops += ((pred != y) & np.isin(y, tops) & np.isin(pred, tops)).sum()
    print(f'{name}: {errors} errors, {among_tops} of them between two tops')
```

对这两个模型，全部错误里有一半以上是把两件上身服装弄混。多层感知机的这类错误比 softmax 回归少，但这几件上身服装仍然是 Fashion-MNIST 最难的部分。

### 学到的特征（The Learned Features）

在 :numref:`sec_softmax_scratch` 里，softmax 回归的权重矩阵 $\mathbf{W}$ 有 10 列（column），每一列都得充当整件服装的模板（template）。为了看看我们这个多层感知机的 256 个隐藏单元学到的是什么，把它训练好的权重矩阵 $\mathbf{W}^{(1)}$ 和 $\mathbf{W}^{(2)}$ 提取成 NumPy 数组：

```{.python .input #mlp-implementation-what-the-hidden-units-compute-1}
%%tab pytorch, tensorflow
W1, W2 = d2l.numpy(model.W1), d2l.numpy(model.W2)
```

```{.python .input #mlp-implementation-what-the-hidden-units-compute-1}
%%tab mxnet
W1, W2 = d2l.numpy(model.W1.data()), d2l.numpy(model.W2.data())
```

```{.python .input #mlp-implementation-what-the-hidden-units-compute-1}
%%tab jax
W1, W2 = d2l.numpy(model.W1[...]), d2l.numpy(model.W2[...])
```

我们把欧几里得范数（Euclidean norm）最大的 10 个隐藏单元显示成 $28 \times 28$ 的图像。标题来自 `W2[units].argmax(1)`：每个单元用它指向各类别的权重里最大的那一个所对应的服装类别来标注：

```{.python .input #mlp-implementation-what-the-hidden-units-compute-2}
names = data.text_labels(range(10))
units = np.argsort(np.linalg.norm(W1, axis=0))[::-1][:10]  # Largest weights
images = W1[:, units].T.reshape(10, 28, 28)
images /= np.abs(images).max(axis=(1, 2), keepdims=True)  # Own color scale
d2l.show_images(images, 2, 5, titles=[names[k] for k in W2[units].argmax(1)],
                cmap='RdBu_r', vmin=-1, vmax=1);
```


这些图像看上去并不像整件服装的模板。每个高范数的隐藏单元都把图像的某些区域赋为正（红色），把相邻区域赋为负（蓝色），因此它响应的是一种**对比（contrast）**：一块区域里的亮像素，加上紧挨着的暗像素，例如沿着肩部，或沿着躯干两侧向下。这些模式大多仍然铺在服装的很大一部分上，所以不应把它们读成细小的边缘检测器（edge detector）。输出层（output layer）把 $256$ 个这样的对比组合起来，形成它的十个得分（score）。

### 参数、计算与时间（Parameters, Computation, and Time）

| 模型 | 参数 | 每张图像的乘加（multiply-add）次数 | 验证准确率（第 26–30 轮） |
|:--|--:|--:|--:|
| softmax 回归 | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |
| 多层感知机（$h = 256$ 个 ReLU 单元） | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

尽管我们的多层感知机对每张图像所做的乘加次数是 softmax 回归的 26 倍，还是来比较它们每轮的挂钟时间：

```{.python .input #mlp-implementation-parameters-computation-and-time}
for name, s in seconds.items():
    print(f'{name}: {s:.1f} s per epoch')
```

在现代硬件（hardware）上（尤其是 GPU），两个模型每轮的挂钟时间几乎相同。宽度（width）为 $h = 256$ 时，数据加载以及 Python 或计算核（kernel）启动的开销（overhead）主导了运行时间，因此稠密（dense）矩阵运算增加到 26 倍，带来的挂钟时间成本却几乎为零（练习 :exref:`ex_mlp-implementation-width` 要探讨的，是矩阵运算终于超过数据加载开销时的那个宽度）。

## 小结

启动训练之前，在一个小批量上做一次前向传播（forward pass），就可以核验中间张量与输出张量的形状，确认初始交叉熵损失位于 $\log q \approx 2.30$ 附近，并检查大约一半的 ReLU 隐藏单元处于激活。在 Fashion-MNIST 上，插入一个 256 单元的 ReLU 隐藏层，把验证准确率从 $\sim 84\%$ 提升到 $\sim 87\%$，错误率削减了将近五分之一，而每轮的 GPU 挂钟时间几乎一样。隐藏单元学到的是对比模式：相邻区域带有相反的符号（sign），再由输出层组合起来；它们形成的并不是模糊的整件服装模板。

## 练习

1. [code] **没有激活函数的隐藏层。** 在 `MLPScratch` 里把 `relu` 换成恒等函数（identity），并按本节的方式训练得到的模型。
    1. 把它在 30 轮之后的验证准确率，与多层感知机以及 softmax 回归比较。
    1. 训练之后计算 $\mathbf{W} = \mathbf{W}^{(1)}\mathbf{W}^{(2)}$ 和 $\mathbf{b} = \mathbf{W}^{(2)\top}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$，并在一个小批量上验证 $\mathbf{X}\mathbf{W} + \mathbf{b}$ 能复现该模型的 logit。
    1. 练习 :exref:`ex_mlp-linear-networks` 已经表明，这样的网络计算的恰好是那些仿射映射（affine map）：其权重矩阵的秩（rank）至多等于隐藏层宽度。解释为什么这个限制在这里没有代价，并指出隐藏层宽度低于多少时，它会减少模型在 Fashion-MNIST 上能够表示的内容。

1. [code] **单个隐藏单元。** 在 `MLPScratch` 里设 `num_hiddens=1`，使隐藏层只有一个 ReLU 单元，权重为 $\mathbf{w}^{(1)} \in \mathbb{R}^{784 \times 1}$，偏置为 $b^{(1)} \in \mathbb{R}$。每个输入 $\mathbf{x} \in \mathbb{R}^{1 \times 784}$ 于是被约成标量（scalar）$t = \operatorname{ReLU}(\mathbf{x}\mathbf{w}^{(1)} + b^{(1)}) \geq 0$，logit 为 $\mathbf{o} = t\, \mathbf{w}^{(2)} + \mathbf{b}^{(2)}$，其中 $\mathbf{w}^{(2)} \in \mathbb{R}^{1 \times 10}$，$\mathbf{b}^{(2)} \in \mathbb{R}^{10}$。
    1. 证明每个类别至多在 $t$ 的一个区间（interval）上被预测到，而且这些区间沿 $t$ 轴的顺序由 $\mathbf{w}^{(2)}$ 的各个元素固定。描述模型划给各类别的输入空间（input space）区域，并说明这对分开 Fashion-MNIST 的十个类别意味着什么。
    1. 假设某次更新之后，对每一个训练样例（example）都有 $\mathbf{x}\mathbf{w}^{(1)} + b^{(1)} < 0$。此后哪些参数会收到非零梯度，网络又会预测什么？为什么同样的事情落在本节 256 个隐藏单元中的一个上时，几乎没有害处？
    1. 把模型训练五次。对每次运行，报告验证准确率，以及验证样例中 $t > 0$ 的比例。`model.hidden` 返回的是 $t$，这个比例要由那些输出来算。把该比例为零的任何一次运行，与你对 (b) 的回答相比较。
1. [code] **宽度。** 按本节的方式训练 `MLP`，共 30 轮，学习率为 0.1，隐藏层宽度取 $h \in \{16, 64, 256, 1024, 4096\}$，并记录最终的验证准确率和每轮时间。
    1. 把这两者都对 $h$ 画在对数轴（logarithmic axis）上。超过哪个宽度之后，准确率的提升就不再大于它从一轮到下一轮的起伏？
    1. 乘加次数与 $h$ 成比例增长。对训练数据计时一遍，这一遍只读取小批量、不带任何模型，用它解释时间曲线里不随 $h$ 增长的那一部分。从哪个宽度开始，运算在你的硬件上占主导？
    1. 在宽度 64 和 1024 上，用学习率 $\{0.03, 0.1, 0.3\}$ 重复训练。最佳学习率是否依赖于宽度？
   :exlabel:`ex_mlp-implementation-width`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/92)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/93)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/227)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17985)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.2]{.kicker}

在 Fashion-MNIST 上实现多层感知机<br>**参数注册 · 训练前检查 · 框架 Sequential · 准确率与学到的特征**
:::
:::

::: {.slide title="从手工设定的异或到学到的图像特征"}
[经验上的问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性基线：** softmax 回归使用 $784 \times 10 + 10 = 7{,}850$ 个参数，验证准确率停滞在 $84\%$ 左右，并把轮廓相近的上身服装弄混。
- **256 个单元的 ReLU 多层感知机：** 插入一个宽度为 $h = 256$ 的隐藏层，把容量（capacity）提高到 $203{,}530$ 个参数（大了 $26\times$），并把分类错误削减 $\sim 20\%$（准确率 $\sim 87\%$）。
- **四个工程目标：** 从零开始并用 `Sequential` 实现，核验训练前的不变量，测定 GPU 速度，并可视化 $\mathbf{W}^{(1)}$ 中学到的滤波器（filter）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-impl-goals
:::
:::
:::

::: {.slide title="我们这个多层感知机的架构与参数预算"}
[架构]{.kicker}

把小批量中每张 $28 \times 28$ 的图像展成一行（row）。小批量大小为 $n$，这些行组成 $\mathbf{X} \in \mathbb{R}^{n \times 784}$。我们的两层多层感知机分配四个参数张量：

::: {.cols .vc}
::: {.col}
- **隐藏层（$d = 784 \to h = 256$）：** $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$（$200{,}704$ 个权重）和 $\mathbf{b}^{(1)} \in \mathbb{R}^{256}$，占全部参数的 $98.7\%$。
- **输出层（$h = 256 \to q = 10$）：** $\mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}$（$2{,}560$ 个权重）和 $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$。
- **总数：** $785 \times 256 + 257 \times 10 = 203{,}530$ 个可训练浮点数（`float32` 下为 $\approx 0.81\textrm{ MB}$）。
:::

::: {.col .fig}
![](../img/mdl-mlp-arch.svg){.nostretch width=62%}
:::
:::
:::

::: {.slide title="为何权重必须从小的随机值出发"}
[初始化的不变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **打破对称性需要随机性（randomness）：** 如果 $\mathbf{W}^{(1)}$ 的各列一开始都相等，每个隐藏单元就会永远算出完全相同的激活，并收到完全相同的梯度，于是 $256$ 个单元塌缩成 $1$ 个。
- **较小的初始尺度（$\sigma = 0.01$）：** 让初始 logit 保持在 $0$ 附近，于是 softmax 从接近均匀的概率（probability）出发（$\hat{y}_j \approx 1/10$，损失 $\approx \log 10 \approx 2.303$）。
- **各自重新抽样：** 每一层的权重都要有自己的一次抽样，各层才不会重放同一组随机数。
:::

::: {.col .fig .big}
@fig:ch04-mlp-symmetry-breaking
:::
:::
:::

::: {.slide title="从零开始分配并注册参数"}
[从零开始的实现]{.kicker}

把每个数组包进框架的参数类，就完成了注册，于是 `Trainer` 的 SGD 优化器（optimizer）会自动发现并更新全部四个张量：

@mlp-implementation-initializing-model-parameters
:::

::: {.slide title="逐元素 ReLU 与两行前向传播"}
[前向传播]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们用布尔掩码 `X * (X > 0)` 实现 `relu(X)`，并返回原始的类别 logit $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$。

@mlp-implementation-model-1

@mlp-implementation-model-2
:::

::: {.col .fig}
@fig:ch04-mlp-forward-dataflow
:::
:::
:::

::: {.slide title="八张图像上的三项训练前健全性检查"}
[训练前的核验]{.kicker}

启动长达数分钟的训练之前，把 $8$ 张图像组成的切片送进*未经训练*的网络，就能在几毫秒内核验三条不变量：

@!mlp-implementation-checks-before-training

1. **张量形状：** `H` 的形状是 `(8, 256)`，`O` 的形状是 `(8, 10)`。权重矩阵被转置（transpose），或者漏了 `hidden` 里的 `reshape`，都会立刻露出来。
2. **初始损失接近 $\log 10 \approx 2.303$：** 确认 logit 从 $0$ 附近出发，而且交叉熵损失收到的是未经归一化（normalization）的 logit，而不是概率。
3. **处于激活的 ReLU 比例接近 $0.50$：** 偏置为零、权重为对称的高斯（Gaussian）分布时，隐藏预激活 $z_{ij}$ 在第 $0$ 步大约一半为正。
:::

::: {.slide title="在 Fashion-MNIST 上把 MLPScratch 训练 30 轮"}
[训练曲线]{.kicker}

把 `MLPScratch` 训练 $30$ 轮，小批量大小为 $n = 256$，学习率为 $\eta = 0.1$：

::: {.cols .vc}
::: {.col}
- **平滑的收敛（convergence）：** 训练损失从 $2.30$ 稳步降到 $0.35$ 以下，训练准确率爬升到 $87\text{--}90\%$。
- **验证上的平台：** 留出准确率达到 $\sim 87\%$（softmax 回归约为 $\sim 84\%$），不过单独一轮仍可能偏低几个点。
:::

::: {.col .fig .big}
@!mlp-implementation-training
:::
:::
:::

::: {.slide title="用框架的 Sequential 层做简洁实现"}
[高层 API]{.kicker}

用各框架的 `Sequential` 容器以及内置的线性层和 ReLU 层，同样的架构可以写成短短几行，不必手工准备参数数组：

@mlp-implementation-model-2-2
:::

::: {.slide title="覆盖默认的权重初始化"}
[框架默认与显式初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **内置默认：** 框架的稠密层默认抽取按扇入（fan-in）缩放的均匀（uniform）或正态权重，这里 $\sigma \approx 0.02$–$0.04$。
- **受控的比较：** PyTorch 的 `weight_init` 把权重设为 $\mathcal{N}(0, 0.01^2)$、偏置设为 $0$；TensorFlow 的 `kernel_initializer` 与 JAX 的 `kernel_init` 设成同一正态，偏置保持默认的 $0$；MXNet 的 `initialize(init.Normal(sigma=0.01))` 作用在整个网络上。前三种因此和 `MLPScratch` 的零偏置一致。
- **数值稳定性（numerical stability）的预告：** 对于深层的 ReLU 堆叠，我们将把 $\sigma = 0.01$ 换成保持方差（variance）的 He 初始化（$\sigma = \sqrt{2/n_{\textrm{in}}}$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-framework-inits
:::
:::
:::

::: {.slide title="准确率的正面比较：多层感知机与 softmax 回归"}
[经验比较]{.kicker}

在完全相同的设置下，把两个多层感知机和 softmax 回归都训练 $30$ 轮：

::: {.cols .vc}
::: {.col}
- **第 1 轮因 $\sigma = 0.01$ 而落后：** 到第 1 轮，两个多层感知机都落后于 softmax 回归（训练损失 $\sim 1.04$，对比 $\sim 0.79$），因为反向传播进 $\mathbf{W}^{(1)}$ 的梯度要乘上 $\mathbf{W}^{(2)} \sim 0.01$，直到 $\mathbf{W}^{(2)}$ 长大。
- **到第 30 轮削去 $20\%$ 的错误：** 两个多层感知机都收敛到 $\sim 87\%$ 的验证准确率，softmax 回归为 $\sim 84\%$，几乎削去了全部分类错误的五分之一。
:::

::: {.col .fig .big}
@!mlp-implementation-accuracy-2
:::
:::
:::

::: {.slide title="最后五轮的平均验证准确率"}
[定量小结]{.kicker}

把第 26–30 轮的验证准确率取平均，可以抹平单轮 SGD 的起伏，并确认从零开始的实现与简洁实现彼此吻合：

@!mlp-implementation-accuracy-3

::: {.d2l-note}
训练准确率为 $87\text{--}90\%$，验证准确率约为 $\sim 87\%$，图像共 $60{,}000$ 张。我们这个有 $203{,}530$ 个参数的多层感知机，在 $30$ 轮之后的泛化（generalization）差距只有几个点。
:::
:::

::: {.slide title="浮点运算次数增加 26 倍，GPU 每轮时间却几乎不增加"}
[系统性能]{.kicker}

比较参数数量、每张图像的乘加次数，以及测得的每轮挂钟秒数，就能看出一条关键的硬件教训：

| 模型 | 参数 | 每张图像的乘加次数 | 验证准确率（第 26–30 轮） |
|:--|--:|--:|--:|
| softmax 回归（$784 \to 10$） | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |
| 多层感知机（$784 \to 256 \to 10$） | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

@!mlp-implementation-parameters-computation-and-time

::: {.d2l-note}
为什么多出 $26\times$ 的矩阵运算，在 GPU 上几乎不增加挂钟时间？宽度为 $h = 256$ 时，小批量的数据加载、Python 的迭代（iteration），以及 CUDA 计算核的启动延迟（latency）主导了执行；GPU 的张量核心（tensor core）在微秒之内就能算完 $(256 \times 784) \times (784 \times 256)$ 这次矩阵乘法。
:::
:::

::: {.slide title="学到的特征：对比模式"}
[可视化第一层权重]{.kicker}

在 softmax 回归里，$10$ 个权重列不得不充当模糊的整件服装模板。把范数最高的 $10$ 列，即 $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ 中的这些列，重排成 $28 \times 28$ 的图像，就能看到隐藏单元如何协作：

@!mlp-implementation-what-the-hidden-units-compute-2

- **对比模式：** 相邻的红色（正的、兴奋性（excitatory））区域和蓝色（负的、抑制性（inhibitory））区域，使一个单元在一处要亮、紧邻处要暗时才响应，例如沿着肩部，或沿着躯干两侧。
- **在输出层里组合：** 许多高范数隐藏单元指向四件长相接近的上身服装（shirt、T-shirt、pullover、coat）；输出层把 $256$ 个这样的对比组合成它的十个得分。
:::

::: {.slide title="概念检查：训练前诊断与缩放"}
[检查]{.kicker}

检验你对多层感知机的实现和诊断的理解：

1. **初始化坏了时的诊断：** 假设在 $8$ 张图像上的训练前检查给出的初始交叉熵损失是 $14.8$，而不是 $2.30$，处于激活的 ReLU 比例为 $0.50$。你最先应该怀疑哪一个缺陷？
2. **死层的诊断：** 如果初始损失是 $2.30$，但整个批量上处于激活的 ReLU 比例是 $0.00$，又说明什么？
3. **缩放到 $h = 1{,}024$：** 若在 Fashion-MNIST 上把隐藏层从 $256$ 个单元加宽到 $1{,}024$ 个，这个多层感知机有多少参数，每张图像又有多少次乘加？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **初始权重的尺度 $\sigma$ 太大**（或者传入的是落在 $[0, 255]$ 里、尚未缩放的 `uint8` 像素，而不是 $[0, 1]$ 里的浮点数），于是初始 logit 很大，分给真实类别的概率接近于零。
2. **初始偏置为负**（例如 $\mathbf{b}^{(1)}$ 被初始化为 $-5$ 而不是 $0$），把每个预激活都推到 $z_{ij} < 0$，因此从第 $0$ 步起所有 ReLU 单元全都死亡。
3. **放大到 4 倍：** 参数有 $785 \times 1024 + 1025 \times 10 = 814{,}090$ 个，乘加有 $784 \times 1024 + 1024 \times 10 = 813{,}056$ 次（是 256 单元多层感知机的 $4\times$，是 softmax 回归的 $\sim 104\times$）。
:::
:::

::: {.slide title="小结：实现多层感知机"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **从零开始与简洁 API：** 注册 $\mathbf{W}^{(k)} \sim \mathcal{N}(0, 0.01^2)$ 和 $\mathbf{b}^{(k)} = \mathbf{0}$，既能打破隐藏单元的对称性，又与 `Sequential(Flatten, Linear(256), ReLU, Linear(10))` 一致。
- **训练前的核验：** 检查形状 `(8, 256)` 和 `(8, 10)`、$\text{loss} \approx \log 10 \approx 2.303$，以及 $50\%$ 的 ReLU 在 $8$ 张图像上处于激活，就能在 $<1\textrm{ ms}$ 内抓住缺陷。
- **性能与特征：** 浮点运算次数多出 $26\times$，GPU 每轮时间仍约为 $\sim 1\times$；$\mathbf{W}^{(1)}$ 里学到的对比模式把准确率从 $84\%$ 抬到 $87\%$。
:::

::: {.col .fig .big}
@fig:ch04-mlp-impl-summary
:::
:::
:::
