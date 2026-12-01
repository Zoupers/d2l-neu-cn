```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 数值格式（Numerical Formats）
:label:`sec_numerics`

到目前为止，模型（model）里的每一个张量（tensor）用的都是 32 位浮点（floating point），也就是 fp32，我们并没有追问神经网络（neural network）是否真的需要这么多位。把位宽砍掉一半，内存（memory）和吞吐量（throughput）立刻都能受益：贯穿本章的那个 80 亿参数（parameter）模型，权重（weight）在 32 位精度（precision）下占 32 GB，在 16 位下只占 16 GB，而现代图形处理器（graphics processing unit, GPU）执行 16 位矩阵乘法（matrix multiplication）的速度至少是 32 位的两倍。我们能不能用 16 位来训练（training），并且仍然得到同一个模型？

不能天真地这么做。16 位格式明显更粗，会打开两种不报运行时错误的静默失败。在 fp16 里，$300^2$ 已经溢出（overflow）成 `inf`，训练里随即灌满 `inf` 和 NaN。在 bf16 里，把 $0.001$ 加到值为 $1$ 的权重上，舍入（rounding）之后仍是 $1$，学习在梯度（gradient）看起来还健康的时候就悄悄停住。

本节说明如何在避开这两个陷阱的同时，可靠地用 16 位训练。每个张量都带着一种*数据类型*（dtype），也就是它的数值格式（numerical format）；每一种格式都在*动态范围*（dynamic range）（可表示的数能有多大、多小）和*精度*（相邻的数隔得有多细）之间做取舍。*混合精度*（mixed precision）训练保留一份 fp32 *主权重*（master weight），使微小的梯度更新能够忠实地累积，同时把昂贵的矩阵乘法和激活（activation）的存储放在 16 位里执行；使用 fp16 时再配上*损失缩放*（loss scaling），以免小梯度下溢（underflow）成零。:numref:`sec_parameters` 数的是每个参数占多少字节，这里我们控制的是每个数占多少字节。第二小节（数据类型提升（dtype promotion）与模型类型转换（casting））是可以快速略读的实用参考。所有例子在 CPU 或图形处理器上都能跑；真正的 16 位加速需要图形处理器的矩阵单元，我们在 :numref:`sec_use_gpu` 里测量。

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #numerics-numerics-dtypes-and-mixed-precision}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #numerics-numerical-formats-1}
%%tab mxnet, pytorch
import random
```

```{.python .input #numerics-numerical-formats-1}
%%tab tensorflow
import ml_dtypes
import random
```

## 浮点格式（Floating-Point Formats）

### 范围与精度（Range and Precision）

只要在两种 16 位格式里把 300 平方，就能看出低精度伤人的两种不同方式（300 在神经网络里一点也不罕见：一个未经归一化（normalization）的 logit，或者方差的中间求和，都很容易达到这个大小）：

```{.python .input #numerics-the-dtype-zoo-1}
%%tab mxnet
x = mnp.array(300.0)
x.astype('float16')**2
```

```{.python .input #numerics-the-dtype-zoo-1}
%%tab pytorch
x = torch.tensor(300.0)
x.to(torch.float16)**2, x.to(torch.bfloat16)**2
```

```{.python .input #numerics-the-dtype-zoo-1}
%%tab tensorflow
x = tf.constant(300.0)
tf.cast(x, tf.float16)**2, tf.cast(x, tf.bfloat16)**2
```

```{.python .input #numerics-the-dtype-zoo-1}
%%tab jax
x = jnp.array(300.0)
x.astype(jnp.float16)**2, x.astype(jnp.bfloat16)**2
```

:begin_tab:`mxnet`
MXNet 只部分支持 bf16，也不能训练 bf16 权重，因此这里我们只用 fp16，并且只在 fp16 里把 300 平方。在 bf16 里，结果会是 90112。
:end_tab:

在 fp16（*半精度*（half precision））里，$300^2$ 直接溢出成 `inf`，因为它最大的有限值只有 65504。在 bf16（*脑浮点*（brain floating point））里，结果保持有限（90112，而不是 90000），但第三位有效数字（significant digit）上已经出现舍入误差。两种格式都装进 16 位；它们只是把这些位分得不一样。任何一个正规（normal）浮点数都存放一个符号位（sign bit）$s$、一个指数（exponent）$e$，以及一个 $t$ 位的尾数（mantissa），尾数编码分数 $f \in [0, 1)$，表示

$$x = (-1)^s \cdot 2^{e} \cdot (1 + f).$$

指数位管动态范围（该格式能表示的最大与最小幅度 $|x|$），尾数位管相对精度：介于 $1$ 与 $2$ 之间的相邻数相距 $2^{-t}$，介于 $2^e$ 与 $2^{e+1}$ 之间的相邻数相距 $2^{e-t}$，于是相对间距在各个尺度上都均匀。我们用到的三种格式这样分配它们的位：

| 格式 | 符号 | 指数 | 尾数 |
|:-------|-----:|---------:|---------:|
| fp32   | 1    | 8        | 23       |
| bf16   | 1    | 8        | 7        |
| fp16   | 1    | 5        | 10       |

取舍立刻就能看出来。bf16 保留 fp32 全部 8 个指数位，把尾数削到 7 位，于是以更粗的分辨率得到 fp32 的完整动态范围。fp16 正好相反，保留 10 个尾数位，但只有 5 个指数位：局部步长更细，范围却窄得多。上面两个结果都可以手算核对：5 个指数位时，$e$ 的范围是 $[-14, 15]$，fp16 的上限是 $2^{15}(2 - 2^{-10}) = 65504$。7 个尾数位时，bf16 在 $2^{16}$ 与 $2^{17}$ 之间的间距是 $2^9 = 512$，因此 90000 落在 $175 \cdot 512 = 89600$ 与 $176 \cdot 512 = 90112$ 之间，并舍入到更近的那个值 90112。

:numref:`fig_bg_float-formats` 把这些位预算并排画出来（IEEE 浮点算术的更深入讨论见 :numref:`sec_mdl-numerical-stability-conditioning`）。

![表中各格式的位布局，在符号位处对齐，因此更长的条意味着更多的位：bf16 保留 fp32 的 8 位指数，而 fp16 与 bf16 以相反的方式分割同样的 16 位。](../img/bg-float-formats.svg)
:label:`fig_bg_float-formats`

每种格式的确切数值极限都可以通过 `finfo` 查询。我们关注三个字段：`max`（最大的有限值）、`tiny`（最小的正*正规*值）和 `eps`（紧挨在 1 上方的间隙 $2^{-t}$）。在 `tiny` 以下，指数已经触底，格式经由均匀间隔的*次正规*（subnormal）数优雅地退化到零：fp16 里这些数是 $2^{-24}$ 的倍数，因此 $3 \times 10^{-5}$ 附近的值仍保留 9 位有效位，而 $10^{-7}$ 附近的值只剩 1 位。

```{.python .input #numerics-the-dtype-zoo-2}
%%tab mxnet
for dtype in ('float32', 'float16'):
    fi = mnp.finfo(dtype)
    print(f'{dtype:10} max {fi.max:10.3e}  tiny {fi.smallest_normal:9.3e}'
          f'  eps {fi.eps:8.3e}')
```

```{.python .input #numerics-the-dtype-zoo-2}
%%tab pytorch
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    fi = torch.finfo(dtype)
    print(f'{str(dtype):15} max {fi.max:10.3e}  tiny {fi.tiny:9.3e}'
          f'  eps {fi.eps:8.3e}')
```

```{.python .input #numerics-the-dtype-zoo-2}
%%tab tensorflow
for dtype in (tf.float32, tf.bfloat16, tf.float16):
    fi = ml_dtypes.finfo(dtype.as_numpy_dtype)
    print(f'{dtype.name:10} max {float(fi.max):10.3e}'
          f'  tiny {float(fi.tiny):9.3e}  eps {float(fi.eps):8.3e}')
```

```{.python .input #numerics-the-dtype-zoo-2}
%%tab jax
for dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
    fi = jnp.finfo(dtype)
    print(f'{fi.dtype.name:10} max {float(fi.max):10.3e}'
          f'  tiny {float(fi.tiny):9.3e}  eps {float(fi.eps):8.3e}')
```

:begin_tab:`mxnet`
`mnp.finfo` 把最小的正规值叫做 `smallest_normal`，而不是 `tiny`。该单元没有列出 bf16，它的三个数是 `max` $3.39 \times 10^{38}$、`tiny` $1.18 \times 10^{-38}$，以及 `eps` $2^{-7} \approx 0.0078$。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 自己没有针对 bf16 的 `finfo`。这些数来自 `ml_dtypes`，也就是定义 TensorFlow 所用 bf16 类型的那个小包。
:end_tab:

因为 bf16 与 fp32 共用 8 位指数，它的 `tiny` 与 fp32 相同，`max` 也几乎相同，而它的 `eps` 为 $0.0078$，只给出两到三位十进制精度。fp16 能分辨三到四位十进制数字，但超过 65504 就会溢出，低于 $6.1 \times 10^{-5}$ 就滑入次正规数，并且不能表示任何低于 $2^{-24} \approx 6.0 \times 10^{-8}$ 的正值。哪一种短缺对深度学习（deep learning）伤害更大？激活和梯度经常横跨许多个数量级；范围用尽会灾难性地把数变成 `inf` 或零，而稍粗一点的精度只是引入温和的舍入噪声。正因为如此，bf16 已经成为现代硬件上默认的 16 位训练格式，fp16 则主要留给较旧的图形处理器和推理（inference）。

### 小更新的舍入（Rounding of Small Updates）

bf16 粗糙的间距*确实*造成伤害的地方，是参数更新。梯度下降（gradient descent）的一步把权重移动 $\eta g$，其大小常常只有权重幅度的 $10^{-3}$ 或更小。在就近舍入（round-to-nearest）下，任何小于局部间距一半的步都会完全消失。下面我们在每种格式里，把 $10^{-3}$ 和 $10^{-4}$ 加到值为 $1$ 的权重上：

```{.python .input #numerics-rounding-of-small-updates}
%%tab mxnet
w = mnp.array(1.0)
for dtype in ('float32', 'float16'):
    print(f'{dtype:8}: {float(w.astype(dtype) + 1e-3):.7f}, '
          f'{float(w.astype(dtype) + 1e-4):.7f}')
```

```{.python .input #numerics-rounding-of-small-updates}
%%tab pytorch
w = torch.tensor(1.0)
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    print(f'{str(dtype):14}: {float(w.to(dtype) + 1e-3):.7f}, '
          f'{float(w.to(dtype) + 1e-4):.7f}')
```

```{.python .input #numerics-rounding-of-small-updates}
%%tab tensorflow
w = tf.constant(1.0)
for dtype in (tf.float32, tf.bfloat16, tf.float16):
    print(f'{dtype.name:8}: {float(tf.cast(w, dtype) + 1e-3):.7f}, '
          f'{float(tf.cast(w, dtype) + 1e-4):.7f}')
```

```{.python .input #numerics-rounding-of-small-updates}
%%tab jax
w = jnp.array(1.0)
for dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
    print(f'{jnp.dtype(dtype).name:8}: {float(w.astype(dtype) + 1e-3):.7f}, '
          f'{float(w.astype(dtype) + 1e-4):.7f}')
```

:begin_tab:`mxnet`
该单元没有列出 bf16，两个和都得到 `1.0000000`。
:end_tab:

在 fp32 里，两份增量都干净地记了下来。在 bf16 里，1 附近的间距是 $2^{-7} \approx 0.0078$，两份增量都直接舍入回 1，权重完全冻住。在 fp16 里（间距 $2^{-10} \approx 0.00098$），$10^{-3}$ 这一步活了下来（舍入到一个网格步），而 $10^{-4}$ 消失了。:numref:`fig_bg_update-swamping` 把两套网格画在同一尺度上：一次更新只有把权重推出超过半个网格间距，才会被记下来。因此，直接用 16 位存放权重，即使每个梯度都准确，优化也可能停住，这就是训练要把主权重留在 fp32 的原因。

![权重 1 附近的 bf16 网格（上）与 fp16 网格（下），画在同一尺度上。阴影区间里的值都会舍入回 1；它向两侧各伸出半个网格间距，而且 1 以下的间距是 1 以上间距的一半。在 bf16 中，更新 $1 + 10^{-3}$ 落在区间内部，因而丢失。在 fp16 中，它落在区间外部，并舍入到下一个网格点 $1 + 2^{-10}$。](../img/bg-update-swamping.svg)
:label:`fig_bg_update-swamping`

## 数据类型提升与模型类型转换（Dtype Promotion and Model Casting）

### 提升（Promotion）

一个表达式把类型不匹配的操作数合在一起时，得到的数据类型是什么？我们试着把一个 fp16 张量加到一个 fp32 张量、一个 Python 浮点数，以及一个整数张量上：

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab mxnet
x16 = mnp.ones(3, dtype='float16')
x32 = mnp.ones(3, dtype='float32')
((x16 + x32).dtype, (x16 + 1.0).dtype,
 mnp.result_type(x16, mnp.ones(3, dtype='int32')))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab pytorch
x16 = torch.ones(3, dtype=torch.float16)
x32 = torch.ones(3, dtype=torch.float32)
(x16 + x32).dtype, (x16 + 1.0).dtype, (x16 + torch.arange(3)).dtype
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab tensorflow
x16 = tf.ones(3, dtype=tf.float16)
x32 = tf.ones(3, dtype=tf.float32)
try:
    x16 + x32
except tf.errors.InvalidArgumentError as e:
    print(e.message.split(' but ')[0])
(x16 + 1.0).dtype
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-1}
%%tab jax
x16 = jnp.ones(3, dtype=jnp.float16)
x32 = jnp.ones(3, dtype=jnp.float32)
(x16 + x32).dtype, (x16 + 1.0).dtype, (x16 + jnp.arange(3)).dtype
```

:begin_tab:`mxnet, pytorch, jax`
两个浮点张量相加会提升到更宽的格式（fp16 加 bf16 会提升到 fp32），因此一个落单的 fp32 张量会悄悄把下游整段 16 位计算提升成 fp32。Python 的浮点字面量和整数张量不会提升浮点张量。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 从不在张量的数据类型之间做提升：把 fp16 和 fp32 合在一起会抛出 `InvalidArgumentError`，除非用 `tf.cast` 显式转换。
:end_tab:
### 转换一个模型（Casting a Model）

参数既然就是张量，我们就可以把整个模型转换成 16 位。本节始终使用 :numref:`sec_mlp-implementation` 里的 Fashion-MNIST 多层感知机（multilayer perceptron, MLP）：784 个输入、一个 256 单元的 ReLU 隐藏层（hidden layer），以及 10 个输出，权重取 $\mathcal{N}(0, 0.01^2)$，偏置（bias）为零（203,530 个参数，在 fp32 下占 814,120 字节）。

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab mxnet
def mlp():
    net = nn.Sequential()
    net.add(nn.Dense(256, activation='relu', in_units=784),
            nn.Dense(10, in_units=256))
    net.initialize(init.Normal(sigma=0.01))
    return net

def param_bytes(net):
    return sum(p.data().size * p.data().dtype.itemsize
               for p in net.collect_params().values())

net = mlp()
param_bytes(net)
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab pytorch
def mlp():
    net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                        nn.Linear(256, 10))
    for layer in net[1], net[3]:
        nn.init.normal_(layer.weight, std=0.01)
        nn.init.zeros_(layer.bias)
    return net

def param_bytes(net):
    return sum(p.numel() * p.element_size() for p in net.parameters())

net = mlp()
param_bytes(net)
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab tensorflow
def mlp(dtype=None):
    normal = tf.keras.initializers.RandomNormal  # one instance per layer
    return tf.keras.Sequential([
        tf.keras.layers.Flatten(dtype=dtype),
        tf.keras.layers.Dense(256, activation='relu', dtype=dtype,
                              kernel_initializer=normal(stddev=0.01)),
        tf.keras.layers.Dense(10, dtype=dtype,
                              kernel_initializer=normal(stddev=0.01))])

def param_bytes(net):
    return sum(w.shape.num_elements() * tf.as_dtype(w.dtype).size
               for w in net.weights)

net = mlp()
net(tf.zeros((1, 28, 28, 1)))  # The first call creates the weights
param_bytes(net)
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-2}
%%tab jax
def mlp(rngs, dtype=None):
    normal = nnx.initializers.normal(0.01)
    return nnx.Sequential(
        lambda x: x.reshape((x.shape[0], -1)),
        nnx.Linear(784, 256, kernel_init=normal, dtype=dtype, rngs=rngs),
        nnx.relu,
        nnx.Linear(256, 10, kernel_init=normal, dtype=dtype, rngs=rngs))

def param_bytes(model):
    return sum(p.size * p.dtype.itemsize
               for _, p in nnx.state(model, nnx.Param).flat_state())

net = mlp(nnx.Rngs(d2l.get_key()))
param_bytes(net)
```

:begin_tab:`mxnet`
`net.cast('float16')` 转换块树里的全部参数；输入必须转换成与之匹配。
:end_tab:

:begin_tab:`pytorch`
`net.to(dtype)`（或 `net.bfloat16()`）转换全部参数和缓冲（buffer）；若输入的数据类型与权重不符，层会拒绝它。
:end_tab:

:begin_tab:`tensorflow`
构造时传入 `dtype='bfloat16'`，会在每个 Keras 层上同时设置 `variable_dtype` 和 `compute_dtype`，并在调用时自动转换输入。
:end_tab:

:begin_tab:`jax`
Flax NNX 的层把存储（`param_dtype`，默认 fp32）和计算（`dtype`）分开。对 `nnx.Param` 做 `.astype(jnp.bfloat16)` 会转换存下来的权重。
:end_tab:
```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab mxnet
net.cast('float16')
X = mnp.random.normal(size=(8, 1, 28, 28))
print(net(X.astype('float16')).dtype, param_bytes(net))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab pytorch
net = net.bfloat16()
X = torch.randn(8, 1, 28, 28)
try:
    net(X)
except RuntimeError as e:
    print(e)
print(net(X.bfloat16()).dtype, param_bytes(net))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab tensorflow
net16 = mlp(dtype='bfloat16')
X = tf.random.normal((8, 28, 28, 1))
print(net16(X).dtype, param_bytes(net16))
```

```{.python .input #numerics-dtype-rules-promotion-parameters-and-casts-3}
%%tab jax
def cast(model, dtype):
    """Return the model with its parameters stored in dtype."""
    graph, params = nnx.split(model, nnx.Param)
    return nnx.merge(graph, jax.tree.map(lambda p: p.astype(dtype), params))

net16 = cast(net, jnp.bfloat16)
X = jax.random.normal(d2l.get_key(), (8, 28, 28, 1))
print(net16(X).dtype, param_bytes(net16))
print(net16(X.astype(jnp.bfloat16)).dtype)
```

类型转换立刻把参数内存减半，不过各框架并不一样：一个 16 位模型遇到 fp32 输入时，有的会自动转换，有的会因数据类型不匹配而拒绝。

对*推理*而言，把训练好的模型转换成 16 位，立刻把权重占用减半（前提是任务准确率（accuracy）仍然站得住）。对*训练*而言，纯 16 位权重会一头撞上我们刚看到的小更新舍入陷阱，下面用实验确认这一点。

## 混合精度训练（Mixed-Precision Training）

### 主权重与 16 位计算（Master Weights and 16-Bit Compute）

我们似乎面临一个两难：可靠的权重更新要求 32 位存储，而硬件加速却活在 16 位算术里。*混合精度训练* :cite:`Micikevicius.Narang.Alben.ea.2018` 把参数的存储和计算拆开，从而解开这个张力。我们保留 fp32 主权重，使每一次小更新都能干净地累积；把它们转换成 16 位，用于前向传播（forward pass）和反向传播（backward pass）里那些计算沉重的矩阵乘法与激活；并把损失（loss）这类敏感的归约（reduction）留在 fp32。:numref:`fig_bg_amp-loop` 概括了单独的一个训练步。

![混合精度训练的一步：fp32 主权重被转换成 bf16 以做前向传播，并产生 bf16 激活；损失在 fp32 中计算；反向传播产生梯度，优化器把它们作用到 fp32 主权重上。若使用 fp16，损失还会在反向传播之前被放大，梯度则在更新之前被缩回去。](../img/bg-amp-loop.svg)
:label:`fig_bg_amp-loop`

:begin_tab:`mxnet`
我们把网络转换成 fp16（`net.cast('float16')`），并向优化器（optimizer）传入 `multi_precision=True`，让它在内部维护 fp32 主权重。
:end_tab:

:begin_tab:`pytorch`
`torch.autocast` 把参数留在 fp32，并自动把符合条件的运算（矩阵乘法、卷积（convolution））转换成 16 位，同时把归约和损失留在 fp32。
:end_tab:

:begin_tab:`tensorflow`
在全局策略 `'mixed_bfloat16'` 下构造模型，会使每一层的 `variable_dtype` 为 fp32、`compute_dtype` 为 bf16。
:end_tab:

:begin_tab:`jax`
用 `dtype=jnp.bfloat16` 构造 NNX 层（`param_dtype` 保持默认的 fp32），存放的是 fp32 主权重，前向传播则在 bf16 中计算。
:end_tab:
```{.python .input #numerics-mixed-precision-training-1}
%%tab mxnet
net = mlp()
net.cast('float16')
trainer = gluon.Trainer(net.collect_params(), 'sgd',
                        {'learning_rate': 0.1, 'multi_precision': True})
loss = gluon.loss.SoftmaxCrossEntropyLoss()
with autograd.record():
    l = loss(net(X.astype('float16')), mnp.zeros(8)).mean()
l.backward()
trainer.step(1)
master = trainer._updaters[0].states[0][0]  # The fp32 master copy
net[0].weight.data().dtype, master.dtype
```

```{.python .input #numerics-mixed-precision-training-1}
%%tab pytorch
net = mlp()
with torch.autocast('cpu', dtype=torch.bfloat16):
    Y = net(X)
Y.dtype, net[1].weight.dtype
```

```{.python .input #numerics-mixed-precision-training-1}
%%tab tensorflow
tf.keras.mixed_precision.set_global_policy('mixed_bfloat16')
net = mlp()
tf.keras.mixed_precision.set_global_policy('float32')
Y = net(X)
Y.dtype, net.layers[1].kernel.dtype
```

```{.python .input #numerics-mixed-precision-training-1}
%%tab jax
net = mlp(nnx.Rngs(d2l.get_key()), dtype=jnp.bfloat16)
net(X).dtype, jax.tree.leaves(nnx.state(net, nnx.Param))[0].dtype
```

### 在 fp32 与 16 位中训练（Training in fp32 and in 16 Bits）

16 位算术对优化影响有多大，丢掉 fp32 主副本后又会出什么错？下面我们用普通的随机梯度下降（stochastic gradient descent, SGD），在 Fashion-MNIST 上把这个多层感知机训练三遍，小批量（minibatch）为 256 张图像：完整的 fp32、纯 bf16 权重（没有 fp32 主副本），以及混合精度。三次运行都从相同的随机权重出发，并且按相同的顺序消耗完全相同的小批量。

注意学习率（learning rate）：我们取 $\eta = 0.01$（:numref:`sec_mlp-implementation` 里所用速率的十分之一），并跑 1000 步（大约四轮（epoch））。舍入分析说明了 $\eta$ 为何如此关键：更新 $\eta g$ 只要落到局部 bf16 网格间距的一半以下就会消失，因此更小的学习率会丢掉更多更新。小学习率并不是人为的设定。每一次真实的训练，一旦学习率衰减下去，都会到达这样一个速率。训练开始之前，我们会测量两种速率各自丢掉了多少。

```{.python .input #numerics-mixed-precision-training-2}
%%tab mxnet
data = d2l.FashionMNIST(batch_size=256)
batches = list(gluon.data.DataLoader(data.train, batch_size=256,
                                     last_batch='discard'))  # One epoch
val_batch = next(iter(gluon.data.DataLoader(data.val, batch_size=1024)))
```

```{.python .input #numerics-mixed-precision-training-2}
%%tab pytorch
data = d2l.FashionMNIST(batch_size=256)
batches = list(torch.utils.data.DataLoader(data.train, batch_size=256,
                                           drop_last=True))  # One epoch
val_batch = next(iter(torch.utils.data.DataLoader(data.val, batch_size=1024)))
```

```{.python .input #numerics-mixed-precision-training-2}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=256)
images, labels = data.train
batches = [(tf.constant(images[k:k+256, :, :, None], tf.float32) / 255,
            tf.constant(labels[k:k+256], tf.int32))
           for k in range(0, len(images) - 255, 256)]  # One epoch
val_images, val_labels = data.val
val_batch = (tf.constant(val_images[:1024, :, :, None], tf.float32) / 255,
             tf.constant(val_labels[:1024], tf.int32))
```

```{.python .input #numerics-mixed-precision-training-2}
%%tab jax
data = d2l.FashionMNIST(batch_size=256)
images, labels = data.train
batches = [(jnp.asarray(images[k:k+256], jnp.float32) / 255,
            jnp.asarray(labels[k:k+256], jnp.int32))
           for k in range(0, len(images) - 255, 256)]  # One epoch
val_images, val_labels = data.val
val_batch = (jnp.asarray(val_images[:1024, :, :, None], jnp.float32) / 255,
             jnp.asarray(val_labels[:1024], jnp.int32))
```

训练用的小批量和一片 1,024 张图像的验证（validation）切片都预先载入内存之后，`train` 以 $\eta = 0.01$ 跑 $1{,}000$ 步 SGD，并返回逐步损失以及最终的验证准确率：

```{.python .input #numerics-mixed-precision-training-3}
%%tab mxnet
def bf16_round(w):
    """Round to the 8 significant bits of bf16, computed in NumPy."""
    m, e = np.frexp(w.asnumpy())  # w = m * 2**e with 1/2 <= |m| < 1
    return mnp.array(np.ldexp(np.round(m * 2**8) / 2**8, e))

def train(net, store=None, num_steps=1000):
    dtype = net[0].weight.data().dtype
    trainer = gluon.Trainer(net.collect_params(), 'sgd', {
        'learning_rate': 0.01, 'multi_precision': dtype == np.float16})
    loss = gluon.loss.SoftmaxCrossEntropyLoss()
    losses = []
    for step in range(num_steps):
        X, y = batches[step % len(batches)]
        with autograd.record():
            logits = net(X.astype(dtype)).astype('float32')
            l = loss(logits, y).mean()
        l.backward()
        trainer.step(1)
        if store:  # Round every updated weight to the storage format
            for p in net.collect_params().values():
                p.set_data(store(p.data()))
        losses.append(l)
    Xv, yv = val_batch
    accuracy = float((net(Xv.astype(dtype)).argmax(axis=1) == yv).mean())
    return [float(l) for l in losses], accuracy
```

```{.python .input #numerics-mixed-precision-training-3}
%%tab pytorch
def train(net, mixed=False, num_steps=1000):
    dtype = next(net.parameters()).dtype  # The inputs follow the weights
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    losses = []
    for step in range(num_steps):
        X, y = batches[step % len(batches)]
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=mixed):
            loss = F.cross_entropy(net(X.to(dtype)).float(), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    Xv, yv = val_batch
    with torch.no_grad():
        accuracy = (net(Xv.to(dtype)).argmax(1) == yv).float().mean().item()
    return torch.stack(losses).tolist(), accuracy
```

```{.python .input #numerics-mixed-precision-training-3}
%%tab tensorflow
def train(net, num_steps=1000):
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)
    losses = []
    for step in range(num_steps):
        X, y = batches[step % len(batches)]
        with tf.GradientTape() as tape:
            logits = tf.cast(net(X), tf.float32)
            loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    y, logits, from_logits=True))
        grads = tape.gradient(loss, net.trainable_variables)
        optimizer.apply_gradients(zip(grads, net.trainable_variables))
        losses.append(loss)
    Xv, yv = val_batch
    y_hat = tf.argmax(net(Xv), axis=1, output_type=yv.dtype)
    accuracy = float(tf.reduce_mean(tf.cast(y_hat == yv, tf.float32)))
    return [float(l) for l in losses], accuracy
```

```{.python .input #numerics-mixed-precision-training-3}
%%tab jax
@nnx.jit
def train_step(model, optimizer, X, y):
    def loss_fn(model):
        logits = model(X).astype(jnp.float32)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, y).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train(net, num_steps=1000):
    optimizer = nnx.Optimizer(net, optax.sgd(0.01), wrt=nnx.Param)
    losses = [train_step(net, optimizer, *batches[step % len(batches)])
              for step in range(num_steps)]
    Xv, yv = val_batch
    accuracy = float((net(Xv).argmax(1) == yv).mean())
    return [float(l) for l in losses], accuracy
```

`train` 里有一处实现细节，是与精度无关的好习惯：循环期间把逐步的损失张量留在设备（device）上，最后再一次性转成 Python 浮点数，从而避免每一步都在 CPU 与图形处理器之间同步（synchronization）停顿（:numref:`sec_use_gpu`）。

:begin_tab:`mxnet`
因为 MXNet 不能直接训练 bf16 权重，`bf16_round` 在每一步之后把 fp32 权重舍入到 bf16 的 7 位尾数，而混合精度那一次运行使用的是带 `multi_precision=True` 的 fp16。
:end_tab:

训练之前，我们在第一个小批量上核对舍入这个论点。初始化时，第一层那些非零更新 $\eta g$ 之中，在 $\eta = 0.01$ 和 $\eta = 0.1$ 下分别有多大比例会被 bf16 存储舍掉，被舍掉的更新又占更新总幅度的多少？

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab mxnet
net = mlp()
X, y = batches[0]
with autograd.record():
    l = gluon.loss.SoftmaxCrossEntropyLoss()(net(X), y).mean()
l.backward()
w, g = net[0].weight.data(), net[0].weight.grad()
w16, moved = bf16_round(w), g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    lost = (bf16_round(w16 - lr * g) == w16) & moved
    share = float(lost.sum() / moved.sum())
    mass = float(mnp.abs(g[lost]).sum() / mnp.abs(g).sum())
    print(f'lr {lr}: {share:.0%} of updates rounded away, '
          f'{mass:.0%} of the update mass')
```

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab pytorch
net = mlp()
X, y = batches[0]
F.cross_entropy(net(X), y).backward()
w, g = net[1].weight.detach(), net[1].weight.grad
w16, moved = w.bfloat16(), g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    lost = ((w16.float() - lr * g).bfloat16() == w16) & moved
    share = lost.sum() / moved.sum()
    mass = g[lost].abs().sum() / g.abs().sum()
    print(f'lr {lr}: {share:.0%} of updates rounded away, '
          f'{mass:.0%} of the update mass')
```

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab tensorflow
net = mlp()
X, y = batches[0]
with tf.GradientTape() as tape:
    loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
        y, net(X), from_logits=True))
g = tape.gradient(loss, net.layers[1].kernel)
w16 = tf.cast(net.layers[1].kernel, tf.bfloat16)
moved = g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    new = tf.cast(tf.cast(w16, tf.float32) - lr * g, tf.bfloat16)
    lost = (new == w16) & moved
    share = tf.reduce_sum(tf.cast(lost, tf.float32)) / tf.reduce_sum(
        tf.cast(moved, tf.float32))
    mass = tf.reduce_sum(tf.abs(g[lost])) / tf.reduce_sum(tf.abs(g))
    print(f'lr {lr}: {float(share):.0%} of updates rounded away, '
          f'{float(mass):.0%} of the update mass')
```

```{.python .input #numerics-training-in-fp32-and-in-16-bits-1}
%%tab jax
net = mlp(nnx.Rngs(d2l.get_key()))
X, y = batches[0]
def loss_fn(model):
    return optax.softmax_cross_entropy_with_integer_labels(
        model(X), y).mean()
g = nnx.grad(loss_fn)(net)['layers'][1]['kernel'][...]
w16 = net.layers[1].kernel[...].astype(jnp.bfloat16)
moved = g != 0  # Count only the nonzero updates
for lr in (0.01, 0.1):
    new = (w16.astype(jnp.float32) - lr * g).astype(jnp.bfloat16)
    lost = (new == w16) & moved
    share = float(lost.sum() / moved.sum())
    mass = float(jnp.abs(g[lost]).sum() / jnp.abs(g).sum())
    print(f'lr {lr}: {share:.0%} of updates rounded away, '
          f'{mass:.0%} of the update mass')
```

在 $\eta = 0.01$ 时，大约十次更新里有九次被舍掉，而且它们带走了更新总幅度的大约五分之四（打印输出里的「mass」）：梯度步的大部分根本到不了权重。在 $\eta = 0.1$ 时，大约一半的更新仍然丢失，但丢掉的是小的那些，只占总幅度的大约 15%。这一步的大部分于是能够落地，而失败要一直藏到学习率衰减之后才暴露。现在我们在 $\eta = 0.01$ 下训练全部三种变体。

```{.python .input #numerics-mixed-precision-training-4}
%%tab mxnet
def seeded_mlp(seed):
    npx.random.seed(seed)  # The same seed gives the same initial weights
    return mlp()

seed = random.randrange(2**31)  # One random draw, shared by all runs
loss32, acc32 = train(seeded_mlp(seed))
loss_bf16, acc_bf16 = train(seeded_mlp(seed), store=bf16_round)
net = seeded_mlp(seed)
net.cast('float16')
loss_mixed, acc_mixed = train(net)
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

```{.python .input #numerics-mixed-precision-training-4}
%%tab pytorch
def seeded_mlp(seed):
    torch.manual_seed(seed)  # The same seed gives the same initial weights
    return mlp()

seed = random.randrange(2**31)  # One random draw, shared by all runs
loss32, acc32 = train(seeded_mlp(seed))
loss_bf16, acc_bf16 = train(seeded_mlp(seed).bfloat16())
loss_mixed, acc_mixed = train(seeded_mlp(seed), mixed=True)
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

```{.python .input #numerics-mixed-precision-training-4}
%%tab tensorflow
def seeded_mlp(seed, policy):
    tf.keras.utils.set_random_seed(seed)  # The same initial weights
    tf.keras.mixed_precision.set_global_policy(policy)
    net = mlp()
    tf.keras.mixed_precision.set_global_policy('float32')
    return net

seed = random.randrange(2**31)  # One random draw, shared by all runs
loss32, acc32 = train(seeded_mlp(seed, 'float32'))
loss_bf16, acc_bf16 = train(seeded_mlp(seed, 'bfloat16'))
loss_mixed, acc_mixed = train(seeded_mlp(seed, 'mixed_bfloat16'))
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

```{.python .input #numerics-mixed-precision-training-4}
%%tab jax
key = d2l.get_key()  # One random key, shared by all runs
loss32, acc32 = train(mlp(nnx.Rngs(key)))
loss_bf16, acc_bf16 = train(cast(mlp(nnx.Rngs(key), jnp.bfloat16),
                                 jnp.bfloat16))
loss_mixed, acc_mixed = train(mlp(nnx.Rngs(key), jnp.bfloat16))
print(f'validation accuracy: fp32 {acc32:.3f}, bf16 weights {acc_bf16:.3f}, '
      f'mixed {acc_mixed:.3f}')
d2l.plot(list(range(1, 1001)), [loss32, loss_bf16, loss_mixed], 'step',
         'loss', legend=['fp32', 'bf16 weights', 'mixed precision'])
```

fp32 与混合精度的损失曲线几乎叠在一起，验证准确率的差别大约在一个百分点以内。纯 bf16 权重则在前一百步里就落在后面：1000 步之后，它的损失只到大约 1.15，对照大约 0.85，验证准确率大约 64%，对照大约 68%。正如那个标量实验所预言的，直接用 bf16 存放权重会把第一层的大部分更新舍掉，而混合精度把它们干净地作用到 fp32 主权重上。三次运行都没有训练到收敛（convergence）；要紧的是在相同的数据和相同的步数上做对等比较。

关于混合精度买到了什么、没有买到什么，有两条重要的保留。第一，在一个很小的 CPU 多层感知机上看不到墙上时钟（wall-clock）加速；16 位的加速来自专用的图形处理器张量核心（Tensor Core），它们处理的是大型矩阵乘法，我们在 :numref:`subsec_async_dispatch` 里做基准测试。第二，混合精度*并不*降低 :numref:`sec_parameters` 里每个参数的静态内存下限，因为主权重和优化器的矩（moment）仍然留在 fp32。开头那个 16 GB 的占用，对应的是为*推理*而转换的 80 亿参数模型；在*训练*期间，混合精度省下的是激活内存（把存下来的 16 位激活减半）和矩阵乘法的时间。

:begin_tab:`mxnet`
在 MXNet 里，上面的混合精度运行算的是 fp16 而不是 bf16，并且训练时没有做损失缩放。下一小节测量 fp16 对这个网络的梯度做了什么，并说明什么时候需要缩放。
:end_tab:

### fp16 的损失缩放（Loss Scaling for fp16）
:label:`subsec_loss_scaling`

有了 bf16，主权重就把这套做法补全了。可是 fp16 的指数范围很窄，在小的那一端又造出第二种危险：小梯度会*下溢*。幅度低于 $2^{-14} \approx 6.1 \times 10^{-5}$ 就掉进次正规数，并丢掉有效位；任何低于最小次正规数一半的值（$\approx 3 \times 10^{-8}$）都直接舍入成零。$10^{-8}$ 的梯度在 fp16 里消失，但乘上 $2^{16}$ 就能把它安全地抬进正规范围：

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab mxnet
g = mnp.array(1e-8)
g.astype('float16'), (g * 2**16).astype('float16')
```

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab pytorch
g = torch.tensor(1e-8)
g.half(), (g * 2**16).half()
```

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab tensorflow
g = tf.constant(1e-8)
tf.cast(g, tf.float16), tf.cast(g * 2**16, tf.float16)
```

```{.python .input #numerics-loss-scaling-for-fp16-1}
%%tab jax
g = jnp.array(1e-8)
g.astype(jnp.float16), (g * 2**16).astype(jnp.float16)
```

实践中，极小的梯度有多常见？下面我们在第一个小批量上计算这个多层感知机第一层的 fp32 梯度，并测量非零元素里有多大比例落进 fp16 的次正规区间或零区间，既看未缩放的，也看乘以 $2^{16}$ 之后的：

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab mxnet
net = mlp()
X, y = batches[0]
with autograd.record():
    l = gluon.loss.SoftmaxCrossEntropyLoss()(net(X), y).mean()
l.backward()
g = net[0].weight.grad().reshape(-1)
g = g[g != 0]
for scale in (1, 2**16):
    print(f'scale {scale:5}: '
          f'{float((mnp.abs(g * scale) < 2**-14).mean()):.1%} subnormal, '
          f'{float(((g * scale).astype("float16") == 0).mean()):.2%} zero')
```

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab pytorch
net = mlp()
X, y = batches[0]
F.cross_entropy(net(X), y).backward()
g = net[1].weight.grad.flatten()
g = g[g != 0]
for scale in (1, 2**16):
    print(f'scale {scale:5}: '
          f'{((g * scale).abs() < 2**-14).float().mean():.1%} subnormal, '
          f'{((g * scale).half() == 0).float().mean():.2%} zero')
```

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab tensorflow
net = mlp()
X, y = batches[0]
with tf.GradientTape() as tape:
    loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
        y, net(X), from_logits=True))
g = tf.reshape(tape.gradient(loss, net.layers[1].kernel), -1)
g = g[g != 0]
for scale in (1, 2**16):
    subnormal = tf.reduce_mean(tf.cast(tf.abs(g * scale) < 2**-14, tf.float32))
    zero = tf.reduce_mean(tf.cast(tf.cast(g * scale, tf.float16) == 0,
                                  tf.float32))
    print(f'scale {scale:5}: {float(subnormal):.1%} subnormal, '
          f'{float(zero):.2%} zero')
```

```{.python .input #numerics-loss-scaling-for-fp16-3}
%%tab jax
net = mlp(nnx.Rngs(d2l.get_key()))
X, y = batches[0]
def loss_fn(model):
    return optax.softmax_cross_entropy_with_integer_labels(
        model(X), y).mean()
g = nnx.grad(loss_fn)(net)['layers'][1]['kernel'][...].reshape(-1)
g = g[g != 0]
for scale in (1, 2**16):
    print(f'scale {scale:5}: '
          f'{float((jnp.abs(g * scale) < 2**-14).mean()):.1%} subnormal, '
          f'{float(((g * scale).astype(jnp.float16) == 0).mean()):.2%} zero')
```

非零的第一层梯度里，大约三分之一落在 fp16 的次正规范围内，大约千分之二一直下溢到零。在这个小多层感知机上，影响是温和的，因为只有最微小的那些元素会消失；事实上，很难构造一个玩具模型，让 fp16 彻底失败、而损失缩放又能把它救回来。严重的下溢出现在大型深层模型里：损失在许多词元（token）或像素（pixel）上取平均，梯度又穿过几十层而衰减。:citet:`Micikevicius.Narang.Alben.ea.2018` 发现，若干 ImageNet 分类器（classifier）在未缩放的 fp16 里训练得很好，但一个目标检测器（object detector）会发散，一个大型的循环（recurrent）语言模型只有在打开损失缩放之后，准确率才与 fp32 相当。

把梯度乘以 $2^{16}$，可以消掉每一个次正规元素，同时仍然舒适地低于 fp16 的溢出上限 65504。这就是*损失缩放*的要旨：在反向传播之前，把标量损失乘上一个大常数 $S$。由微分的线性，反向传播期间每一个中间梯度都上移 $S$ 倍。在优化器迈步之前，再于 fp32 里把梯度除回 $S$。fp32 能忠实地表示那些微小的值，于是数学上的参数更新完全不变，而中间的 fp16 梯度被留在下溢区之外。

静态地选取 $S$ 很脆：太小则梯度下溢，太大则大梯度溢出成 `inf`。*动态损失缩放*（dynamic loss scaling）把这个选择自动化：从一个大的 $S$ 开始，每一步都检查梯度，一旦出现 `inf` 或 NaN，就跳过优化器更新并把 $S$ 减半；经过一连串干净的步之后，把 $S$ 加倍，以便贴着 fp16 范围的顶部走。:numref:`fig_bg_loss-scaling` 画出这个循环的一步。

![动态损失缩放的一步。损失乘以 $S$，反向传播在 fp16 中运行，梯度在 fp32 中除以 $S$。如果它们全部有限，优化器就走这一步，并且在一连串这样的步之后把 $S$ 加倍。如果其中任何一个是 `inf` 或 NaN，就跳过这一步，并把 $S$ 减半。](../img/bg-loss-scaling.svg)
:label:`fig_bg_loss-scaling`

:begin_tab:`mxnet`
Gluon 的 `Trainer` 不提供自动的损失缩放器；如果用 fp16 训练，就在反向传播之前把损失乘以 $S$，并在优化器更新之前把梯度除以 $S$。
:end_tab:

:begin_tab:`jax`
Optax 不提供自动的损失缩放器（JAX 主要面向带有原生 bf16 的 TPU 和现代图形处理器）；如果用 fp16 训练，就在反向传播之前把损失乘以 $S$，并在优化器更新之前把梯度除以 $S$。
:end_tab:

:begin_tab:`pytorch`
`torch.amp.GradScaler` 与 fp16 的 `autocast` 一起，把动态损失缩放自动化：
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.mixed_precision.LossScaleOptimizer` 包住一个优化器，在 `'mixed_float16'` 下缩放损失，并做反缩放与梯度检查：
:end_tab:
```{.python .input #numerics-loss-scaling-for-fp16-2}
%%tab pytorch
net = mlp()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
scaler = torch.amp.GradScaler('cpu')
for X, y in batches[:20]:
    with torch.autocast('cpu', dtype=torch.float16):
        loss = F.cross_entropy(net(X), y)
    optimizer.zero_grad()
    scaler.scale(loss).backward()  # Gradients of S * loss
    scaler.step(optimizer)         # Divide by S, skip the step on inf/NaN
    scaler.update()                # Adjust S
print(f'loss {loss.item():.3f}, loss scale {scaler.get_scale():.0f}')
```

```{.python .input #numerics-loss-scaling-for-fp16-2}
%%tab tensorflow
tf.keras.mixed_precision.set_global_policy('mixed_float16')
net = mlp()
tf.keras.mixed_precision.set_global_policy('float32')
optimizer = tf.keras.mixed_precision.LossScaleOptimizer(
    tf.keras.optimizers.SGD(learning_rate=0.1))
for X, y in batches[:20]:
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
            y, tf.cast(net(X), tf.float32), from_logits=True))
        scaled_loss = optimizer.scale_loss(loss)  # S * loss
    grads = tape.gradient(scaled_loss, net.trainable_variables)
    # Divide by S, skip the step on inf/NaN, adjust S
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
print(f'loss {float(loss):.3f}, '
      f'loss scale {float(optimizer.dynamic_scale):.0f}')
```

因此，在原生支持 bf16 的现代硬件上（较新的图形处理器、TPU，以及服务器 CPU），不加损失缩放的 bf16 混合精度就是标准做法；在较旧的图形处理器上，带动态损失缩放的 fp16 仍然必不可少。

还有最后一项硬件特性，它加速 fp32 模型，却完全不改变任何张量的数据类型。从 NVIDIA 的 Ampere 架构开始，fp32 矩阵乘法可以在张量核心上以 *tf32* 模式运行：输入被截断到 fp16 的 10 位尾数，同时保留 fp32 的 8 位指数，内积则在完整的 fp32 里累积，从而在与严格 fp32 吻合到三到四位有效数字的同时，带来可观的加速。

:begin_tab:`mxnet`
MXNet 在受支持的图形处理器上默认启用 tf32（由 `NVIDIA_TF32_OVERRIDE=0` 控制）。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 在受支持的图形处理器上默认启用 tf32（由 `tf.config.experimental.enable_tensor_float_32_execution(False)` 控制）。
:end_tab:

:begin_tab:`jax`
JAX 在受支持的图形处理器上默认启用 tf32（由 `jax.default_matmul_precision('float32')` 控制）。
:end_tab:

:begin_tab:`pytorch`
PyTorch 默认做严格的 fp32 矩阵乘法；`torch.set_float32_matmul_precision('high')`（:numref:`sec_use_gpu`）启用 tf32。
:end_tab:
## 数值上的失效模式（Numerical Failure Modes）

三种具体的危险解释了 16 位代码里绝大多数数值缺陷：上游的一次溢出，到下游才以 NaN 的面貌出现；一次没有平移的指数运算，在最后的对数还来得及把它缩小之前就爆掉；以及一次很长的归约，一旦单个项落到累加器的舍入阈值以下，总和就不再增长。

### 从溢出到 NaN（From Overflow to NaN）

损失变成 NaN 很少是根因：它通常是更早一次溢出成 `inf` 的余波，因为 `inf - inf` 或 `inf / inf` 这种不定算术会产生 NaN：

```{.python .input #numerics-when-numerics-bite-1}
%%tab mxnet
s = mnp.array(60000., dtype='float16') * 2  # Overflows
s, s - s
```

```{.python .input #numerics-when-numerics-bite-1}
%%tab pytorch
s = torch.tensor(60000., dtype=torch.float16) * 2  # Overflows
s, s - s
```

```{.python .input #numerics-when-numerics-bite-1}
%%tab tensorflow
s = tf.constant(60000., dtype=tf.float16) * 2  # Overflows
s, s - s
```

```{.python .input #numerics-when-numerics-bite-1}
%%tab jax
s = jnp.array(60000., dtype=jnp.float16) * 2  # Overflows
s, s - s
```

那一次最初的溢出可能发生在上游若干层，NaN 要过一会儿才到达损失；而一旦某一次参数更新带上了 NaN，之后的每一步都被污染。每当损失变成 NaN，先检查数值范围（是不是有运算在 fp16 里贴近它的上限 65504？），再去怪学习率或架构。

:begin_tab:`tensorflow`
调试时若要在第一个产生 `inf` 或 NaN 的运算上立即停下，启用 `tf.debugging.enable_check_numerics()`。
:end_tab:

:begin_tab:`jax`
调试时若要在第一个产生 `inf` 或 NaN 的运算上立即停下，启用 `jax.config.update('jax_debug_nans', True)`。
:end_tab:
### 对数求和指数（Log-Sum-Exp）

softmax 交叉熵（cross-entropy）需要计算 $\log \sum_i \exp(x_i)$。按字面求这个表达式，即使最终答案很小，在 fp16 里也会溢出：

```{.python .input #numerics-when-numerics-bite-2}
%%tab mxnet
x = mnp.array([12.0, 11.0, 10.0], dtype='float16')
m = x.max()
mnp.log(mnp.exp(x).sum()), m + mnp.log(mnp.exp(x - m).sum())
```

```{.python .input #numerics-when-numerics-bite-2}
%%tab pytorch
x = torch.tensor([12.0, 11.0, 10.0], dtype=torch.float16)
x.exp().sum().log(), torch.logsumexp(x, dim=0)
```

```{.python .input #numerics-when-numerics-bite-2}
%%tab tensorflow
x = tf.constant([12.0, 11.0, 10.0], dtype=tf.float16)
tf.math.log(tf.reduce_sum(tf.exp(x))), tf.math.reduce_logsumexp(x)
```

```{.python .input #numerics-when-numerics-bite-2}
%%tab jax
x = jnp.array([12.0, 11.0, 10.0], dtype=jnp.float16)
jnp.log(jnp.exp(x).sum()), jax.scipy.special.logsumexp(x)
```

真实答案不过是不大的 12.4，可中间项 $e^{12} \approx 163{,}000$ 轻易就越过 fp16 的上限 65504。补救就是我们在 :numref:`subsec_softmax-implementation-revisited` 里引入的那次精确平移：在取指数之前减去最大的那一项 $m = \max_i x_i$，之后再加回 $m$，

$$\log \sum_i \exp(x_i) = m + \log \sum_i \exp(x_i - m).$$

右边的每一个指数都非正，溢出成为不可能，而最大的一项恰好是 $e^0 = 1$，也就防止了下溢到 $\log 0$。实践中你很少需要自己写这次平移：内置的 log-softmax 和交叉熵例程会自动做这件事。

### 在 fp32 中累加（Accumulation in fp32）

在 16 位里累加的长求和会悄悄停住：一旦运行中的总和变得足够大，每一个小的加数都落到局部网格间距的一半以下，并舍入成零。下面我们把 $2^{-10}$（在 fp16 里可以*精确*表示）加 4096 次，分别加进一个 fp16 累加器和一个 fp32 累加器：

```{.python .input #numerics-when-numerics-bite-3}
total16, total32 = np.float16(0), np.float32(0)
term = np.float16(2**-10)
for _ in range(4096):
    total16 += term  # fp16 accumulator
    total32 += term  # fp32 accumulator, same fp16 terms
total16, total32
```

精确的总和是 4，fp32 累加器分毫不差地打中它。fp16 累加器在 2048 步之后冻在 2：在 2 与 4 之间，相邻的 fp16 值相距 $2^{-9}$，因此 $2 + 2^{-10}$ 正好落在中点上，就近舍入到偶数（round-to-nearest-even）把它永远弹回 2。批量平均、按轮累计的损失，以及归一化层里的方差计算，都有这个危险，所以混合精度的策略把归约和归一化留在 fp32，而任何对 16 位张量做的自定义归约都应当在 fp32 里累加。

这三种失效都回到同一个根上：某个中间量超出了 16 位格式的范围或精度，即便最终答案放得下也一样。还要记住，混合精度和 tf32 按设计就会改动算术的最低几位，因此它们永远不会与纯 fp32 逐位一致。运行在什么时候*可以*做成逐位可重复，以及如何做到，是 :numref:`sec_repro` 的主题。

## 小结

浮点格式用动态范围（指数位）交换精度（尾数位）：fp16 给出更细的局部步长，但范围很窄（超过 65504 就溢出，微小的梯度会下溢），而 bf16 保留 fp32 完整的 8 位指数，精度只有两到三位十进制数字。直接用 16 位存放权重会把小的梯度更新舍掉，训练因而停住，所以混合精度训练保留 fp32 主权重，同时把矩阵乘法和激活的存储放在 16 位里，在我们的 Fashion-MNIST 多层感知机上与 fp32 的准确率相符，而纯 bf16 权重会落后。对 fp16，动态损失缩放在反向传播期间把梯度抬出次正规与下溢区；bf16 则完全省掉这一步。最后，用平移后的对数求和指数运算，以及给长归约和归一化使用 fp32 累加器，来挡住由溢出引起的 NaN。

## 练习

1. **混合精度的内存。** 用 Adam 在 fp32 中训练时，每个参数存放 16 字节（:numref:`sec_parameters`）。假设 `train` 用的是 Adam 而不是 SGD。
    1. 在步与步之间，你所用框架的混合精度做法把权重、梯度，以及 Adam 的运行平均，存在哪一种数据类型里？混合精度会减少每个参数的字节数吗？
    1. 把每个线性层的输入和 logit 算作存下来的激活。对 `train` 里的多层感知机，把每个样例（example）的个数换成字节：一次用 fp32，一次用 `train` 所用的 16 位格式。激活上省下的量，在多大的批量（batch）下，等于这个多层感知机持久存放的训练状态？

2. **溢出时的损失缩放。** 在动态损失缩放（:numref:`subsec_loss_scaling`）下，未缩放梯度里含有 `inf` 或 NaN 的一步会被跳过，缩放因子减半。连续 $N$ 步都干净之后，缩放因子加倍。
    1. 被跳过的一步必须让 Adam 的运行平均原封不动。如果这一步改用那个非有限的梯度去更新它们，会出什么错？如果把非有限的元素换成零再去更新，又会出什么错？
    1. 说明为什么在一连串干净的步之后，缩放因子必须重新变大，而不能只减不增。
    1. 假设缩放因子高于某个固定阈值时每一步都溢出，低于该阈值时没有一步溢出。缩放因子稳定之后，被跳过的步占多大比例，把它写成 $N$ 的函数。如果不再假设阈值固定，更大的 $N$ 要付出什么代价？

3. [code] **fp16 中的归一化。** 混合精度的做法把归一化层放在 fp32 里运行。为了看清原因，考虑增益设为 1 的均方根归一化（root mean square normalization, RMSNorm）（:numref:`sec_custom_layer` 把它实现成一个模块（module））。它按宽度为 $d$ 的输入行 $\mathbf{x}$ 的均方根来重缩放，

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   其中小常数 $\epsilon$ 防止除以零。对一批 64 行、宽度 $d = 1024$、元素标准差（standard deviation）大约为 100 的输入，完全在 fp16 里计算它。
    1. 哪一个中间量最先变成 `inf`，该层对受影响的那些行返回什么？
    1. 把平方看成精确的。输入的标准差多大时，它们的均值超过 fp16 的最大值？标准差多大时，它们在 $d$ 个元素上的和超过这个最大值？

:begin_tab:`mxnet`
4. **e4m3fn 格式。** ● fp8 格式 `float8_e4m3fn` 有 1 个符号位、4 个偏置为 7 的指数位，以及 3 个尾数位。推导它的 `tiny` 和 `eps`，并与 fp16、bf16 的相比较。解释名称 `e4m3fn`。若一种位布局相同的格式遵循 IEEE 约定，就会把全 1 的指数留给 `inf` 和 NaN。算出那种格式最大的有限值，并说明 `float8_e4m3fn` 如何把最大有限值做到 448。
:end_tab:

:begin_tab:`pytorch`
4. [code] **e4m3fn 格式。** ● 打印 `torch.finfo(torch.float8_e4m3fn)`，把它的 `max`、`tiny` 和 `eps` 与 fp16、bf16 的相比较。解释名称 `e4m3fn`。若一种有 4 位指数、3 位尾数的格式遵循 IEEE 约定，就会把全 1 的指数留给 `inf` 和 NaN。算出那种格式最大的有限值，并说明 `e4m3fn` 如何把 `max` 做到 448。
:end_tab:

:begin_tab:`tensorflow`
4. [code] **e4m3fn 格式。** ● 打印 `ml_dtypes.finfo(ml_dtypes.float8_e4m3fn)`，把它的 `max`、`tiny` 和 `eps` 与 fp16、bf16 的相比较。解释名称 `e4m3fn`。若一种有 4 位指数、3 位尾数的格式遵循 IEEE 约定，就会把全 1 的指数留给 `inf` 和 NaN。算出那种格式最大的有限值，并说明 `e4m3fn` 如何把 `max` 做到 448。
:end_tab:

:begin_tab:`jax`
4. [code] **e4m3fn 格式。** ● 打印 `jnp.finfo(jnp.float8_e4m3fn)`，把它的 `max`、`tiny` 和 `eps` 与 fp16、bf16 的相比较。解释名称 `e4m3fn`。若一种有 4 位指数、3 位尾数的格式遵循 IEEE 约定，就会把全 1 的指数留给 `inf` 和 NaN。算出那种格式最大的有限值，并说明 `e4m3fn` 如何把 `max` 做到 448。
:end_tab:


[讨论](https://d2l.discourse.group/t/36756)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.5]{.kicker}

数值精度与混合精度训练<br>**fp32、bf16 与 fp16 · 更新的舍入 · fp32 主权重 · 动态损失缩放 · 数值危险**
:::
:::

::: {.slide title="16 位格式把内存减半，却带来两种危险（16-Bit Formats Halve Memory but Bring Two Hazards）"}
[低精度的取舍]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-the-dtype-zoo-1

- **`fp16` 的范围溢出：** 把 $300.0$ 平方会溢出成 `inf`（$\max = 65{,}504$）。
- **`bf16` 的精度舍入：** `bf16` 让 $300^2$ 保持有限（$90{,}112$），但 $1.0 + 10^{-3}$ 会舍入回 $1.0$，直接做的 16 位权重更新就此冻住。
:::

::: {.col .fig}
@fig:ch05-bg-16bit-two-hazards
:::
:::
:::

::: {.slide title="浮点数的解剖：范围对照精度（Anatomy of a Floating-Point Number: Range vs. Precision）"}
[指数位对照尾数位]{.kicker}

::: {.cols .vc}
::: {.col}
$$x = (-1)^s \cdot 2^e \cdot (1 + f)$$

- **指数位管动态范围：** 8 个指数位让 `fp32` 与 `bf16` 有相同的 $\sim 10^{\pm 38}$ 范围，而 5 个指数位把 `fp16` 封在 $65{,}504$。
- **尾数位（$t$）管相对精度：** 在任一倍频程 $[2^e, 2^{e+1})$ 内，相邻的数相距 $2^{e-t}$（$\text{eps} = 2^{-t}$）。
:::

::: {.col .fig}
@fig:ch05-bg-range-vs-precision
:::
:::
:::

::: {.slide title="fp32、bf16 与 fp16 的位布局比较（Bit Layouts of fp32, bf16, and fp16 Compared）"}
[两种相反的 16 位切分]{.kicker}

![](../img/bg-float-formats.svg){.nostretch width=84%}

- **`bf16` 是截断后的 `fp32`：** 保留全部 8 个指数位，使 `bf16` 拥有与 `fp32` 完全相同的动态范围，溢出和下溢几乎与 32 位训练一样少见。
- **`fp16` 把尾数放在范围之前：** 它的 10 个尾数位分辨的步长比 `bf16` 细 $8\times$，但 5 位指数在 $65{,}504$ 以上溢出，并在 $6.1 \times 10^{-5}$ 以下掉进次正规数。
:::

::: {.slide title="用 finfo 查询机器极限（Querying Machine Limits with finfo）"}
[格式的精确边界]{.kicker}

我们可以在代码里直接查看 `max`（最大的有限值）、`tiny`（最小的正正规数）和 `eps`（间隙 $2^{-t}$，就在 $1.0$ 上方）：

@numerics-the-dtype-zoo-2

- **为何深度学习里范围比精度更要紧：** 激活和梯度跨层跨越许多个数量级；范围用尽会把值变成 `inf` 或 $0$，而更粗的尾数只是加上温和的量化噪声。
:::

::: {.slide title="为何 16 位权重让训练停住：小更新的舍入（Why 16-Bit Weights Stall Training: Small-Update Rounding）"}
[参数更新被淹没的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-rounding-of-small-updates

- **主权重这条规则：** 在 $w = 1.0$ 附近，`bf16` 在 1 以上的间距是 $2^{-7} \approx 0.0078$（1 以下是它的一半），因此任何小于 $0.0039$ 的增量（小于 $0.0020$ 的减量）都会弹回 $1.0$，除非在 `fp32` 里累积。
:::

::: {.col .fig}
@fig:ch05-bg-update-swamping
:::
:::
:::

::: {.slide title="混合操作数的数据类型提升规则（Dtype Promotion Rules for Mixed Operands）" except="tensorflow"}
[混合操作数的算术]{.kicker}

::: {.cols .vc}
::: {.col}
- 不同的浮点宽度合在一起时，提升到更宽的格式（`fp16 + fp32 -> fp32`，`fp16 + bf16 -> fp32`），因此一个落单的 `fp32` 缓冲会污染整段 16 位计算：

@numerics-dtype-rules-promotion-parameters-and-casts-1
:::

::: {.col .fig}
@fig:ch05-bg-dtype-promotion
:::
:::
:::

::: {.slide title="TensorFlow 中显式的数据类型检查（Explicit Dtype Checking in TensorFlow）" only="tensorflow"}
[混合操作数的算术]{.kicker}

::: {.cols .vc}
::: {.col}
- TensorFlow 拒绝隐式的跨数据类型提升（`InvalidArgumentError`），必须显式使用 `tf.cast`：

@numerics-dtype-rules-promotion-parameters-and-casts-1
:::

::: {.col .fig}
@fig:ch05-bg-dtype-promotion@tensorflow
:::
:::
:::

::: {.slide title="把模型转换成 16 位，推理内存减半（Casting a Model to 16 Bits Halves Inference Memory）"}
[整个模型的数据类型转换]{.kicker}

::: {.cols .vc}
::: {.col}
- 遍历状态树、把参数转换成 16 位，权重内存就砍掉一半（`814,120 B -> 407,060 B`）。
:::

::: {.col .fig}
@fig:ch05-bg-model-cast-halving
:::
:::
:::

::: {.slide title="把每一个参数都转换成 16 位（Casting Every Parameter to 16 Bits）"}
[整个模型的数据类型转换]{.kicker}

::: {.cols .vc}
::: {.col}
@-numerics-dtype-rules-promotion-parameters-and-casts-2
:::

::: {.col}
@numerics-dtype-rules-promotion-parameters-and-casts-3
:::
:::
:::

::: {.slide title="混合精度：fp32 主权重加 16 位计算（Mixed Precision: fp32 Master Weights + 16-Bit Compute）"}
[自动混合精度的训练循环]{.kicker}

**混合精度训练**（Micikevicius 等人，2018）把计算精度和存储精度拆开：

![](../img/bg-amp-loop.svg){.nostretch width=82%}

1. **为计算而转换：** 把 `fp32` 主权重转换成 `bf16`（或 `fp16`），用于前向与反向的矩阵乘法，以及激活的存储。
2. **在 `fp32` 中归约：** 损失函数、softmax 和层归一化都在 `fp32` 中计算。
3. **在 `fp32` 中更新：** 把梯度（以及 Adam 的 `fp32` 矩 $\mathbf{m}, \mathbf{v}$）直接作用到 `fp32` 主权重上。
:::

::: {.slide title="四行代码打开混合精度（Enabling Mixed Precision in Four Lines of Code）"}
[框架的自动转换与策略]{.kicker}

一条精度策略或一个上下文管理器把权重留在 `fp32`，同时输出 16 位激活：

@numerics-mixed-precision-training-1
:::

::: {.slide title="纯 bf16 权重会停住，混合精度则与 fp32 相符（Pure bf16 Weights Stall; Mixed Precision Matches fp32）"}
[Fashion-MNIST 上的训练比较]{.kicker}

把相同的 Fashion-MNIST 多层感知机在三种精度模式下各训练 $1{,}000$ 步 SGD、$\eta = 0.01$，就能看出 `fp32` 主权重为何不可商量：

@!numerics-mixed-precision-training-4

- **`bf16` 的更新有 90% 消失：** 纯 `bf16` 权重下，第一层更新大约有 $90\%$ 落到局部 `bf16` 间距的一半以下，于是 $1{,}000$ 步之后损失停在 $\sim 1.15$，而混合精度几乎与 `fp32`（$\sim 0.85$）叠在一起。
:::

::: {.slide title="为何混合精度仍守着 128 GB 的静态下限（Why Mixed Precision Keeps the 128 GB Static Floor）"}
[训练内存对照推理内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **训练的静态下限仍是 `128 GB`：** 混合精度必须保留 `fp32` 主权重（`32 GB`）、`fp32` 梯度（`32 GB`）和 `fp32` 的 Adam 矩 $\mathbf{m}, \mathbf{v}$（`64 GB`）；前向传播里的 16 位值是从它们转换来的。
- **混合精度赢在哪里：** 它把动态的**前向激活内存**减半，并把张量核心上矩阵乘法的吞吐加倍。
:::

::: {.col .fig .big}
@fig:ch05-bg-amp-memory-audit
:::
:::
:::

::: {.slide title="测量 fp16 中的梯度下溢（Measuring Gradient Underflow in fp16）"}
[为何 fp16 需要损失缩放]{.kicker}

@-numerics-loss-scaling-for-fp16-3
:::

::: {.slide title="fp16 中的梯度下溢与动态损失缩放（Gradient Underflow in fp16 and Dynamic Loss Scaling）"}
[为何 fp16 需要损失缩放]{.kicker}

::: {.cols .vc}
::: {.col}
@!numerics-loss-scaling-for-fp16-3

- **三分之一的梯度掉进次正规数：** 未缩放时（`scale 1`），非零的第一层梯度大约有三分之一低于 $2^{-14}$，并有 $\sim 0.1\text{--}0.2\%$ 舍入成零。
- **损失缩放（$S = 2^{16}$）：** 在反向传播之前把损失乘以 $S$，就把它们全部安全地抬进正规的 `fp16` 范围。
:::

::: {.col .fig}
@fig:ch05-bg-fp16-loss-scaling
:::
:::
:::

::: {.slide title="实践中的自动动态损失缩放（Automatic Dynamic Loss Scaling in Practice）" only="pytorch,tensorflow"}
[GradScaler 与 LossScaleOptimizer]{.kicker}

::: {.cols .vc}
::: {.col}
@-numerics-loss-scaling-for-fp16-2
:::

::: {.col .narrow}
- **动态损失缩放**从一个大的缩放因子 $S$ 开始，一旦出现 `inf` 或 `NaN` 梯度就跳过优化器这一步并把 $S$ 减半，在一连串干净的步之后再把 $S$ 加倍：

@!numerics-loss-scaling-for-fp16-2
:::
:::
:::

::: {.slide title="何时用 bf16、fp16 或 TF32（When to Use bf16 vs. fp16 vs. TF32）"}
[按硬件选择精度]{.kicker}

::: {.cols .vc}
::: {.col}
- **`bfloat16` 混合精度（Ampere、Hopper、TPU 上的默认）：** `fp32` 主权重加 `bf16` 计算，**不需要损失缩放**。
- **`float16` 混合精度加 `GradScaler`（Volta、Turing 图形处理器）：** 防止 5 位指数造成的梯度下溢。
- **TensorFloat-32（`TF32`）数学模式：** 作用在 `fp32` 张量上，同时把内部矩阵乘法的输入舍入到 10 个尾数位。
:::

::: {.col .fig .big}
@fig:ch05-bg-precision-selector
:::
:::
:::

::: {.slide title="数值危险：溢出成 NaN，以及对数求和指数（Numerical Hazards: Overflow to NaN and Log-Sum-Exp）"}
[守住 16 位的范围]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-when-numerics-bite-1

@numerics-when-numerics-bite-2

- **平移后的对数求和指数：** 在取指数之前减去 $m = \max_i x_i$，就能防止 $e^{12} \approx 163{,}000 > 65{,}504$ 溢出成 `inf` 和 `NaN`。
:::

::: {.col .fig}
@fig:ch05-bg-logsumexp-and-sums
:::
:::
:::

::: {.slide title="数值危险：运行求和在 16 位里停住（Numerical Hazard: Running Sums Stall in 16 Bits）"}
[在 fp32 中累加归约]{.kicker}

::: {.cols .vc}
::: {.col}
@numerics-when-numerics-bite-3

- 在 $2$ 与 $4$ 之间，相邻的 `fp16` 数相距 $2^{-9}$，因此 $2 + 2^{-10}$ 永远舍入回 $2.0$；求和与归一化始终要在 `fp32` 里累加。
:::

::: {.col .fig}
@fig:ch05-bg-logsumexp-and-sums
:::
:::
:::

::: {.slide title="概念检查：浮点格式与混合精度（Concept Check: Floating-Point Formats & Mixed Precision）"}
[概念检查]{.kicker}

请手算下面三个数值精度问题：

1. 在 `bfloat16`（7 个尾数位）里，区间 $[512, 1024)$ 上相邻可表示数的网格间距是多少，`bf16(1000.0) + bf16(1.0)` 求出来是什么？
2. 一个梯度元素的幅度为 $g = 2 \times 10^{-6}$。在未缩放的 `fp16` 里（`tiny` $= 6.1 \times 10^{-5}$，最小次正规数 $= 6.0 \times 10^{-8}$），$g$ 是正规、次正规，还是零？乘以 $S = 2^{16}$ 之后又如何？
3. 动态损失缩放在第 $t$ 步遇到 `inf` 梯度时，为什么必须跳过对 Adam 的矩 $\mathbf{m}$ 与 $\mathbf{v}$ 的更新，而不能把那个 `inf` 元素清成零？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **间距是 $2^{9 - 7} = 4.0$，因此 $1000.0 + 1.0 = 1000.0$：** 因为 $512 = 2^9$，相邻的 `bf16` 值相距 $4$；增量为 $1$，小于半个网格步（$2.0$），于是消失。
2. **未缩放时为次正规（还剩 $\sim 5$ 位精度）；缩放之后为正规：** $S \cdot g = 65{,}536 \times 2 \times 10^{-6} \approx 0.131$，恢复完整的 10 位 `fp16` 精度。
3. **用 `inf` 去更新 $\mathbf{m}, \mathbf{v}$ 会用 `NaN` 永久污染 Adam**，而把 `inf` 换成 $0$ 则会破坏梯度最大的那些参数的运行矩历史。
:::
:::

::: {.slide title="小结：数值格式与混合精度（Summary: Numerical Formats and Mixed Precision）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **格式的取舍：** `fp32`（$1+8+23$）存放主权重、Adam 的矩和归约；`bf16`（$1+8+7$）在不做损失缩放的情况下匹配 `fp32` 的范围；`fp16`（$1+5+10$）需要动态损失缩放 $S \cdot L$。
- **混合精度（automatic mixed precision, AMP）：** 把 `fp32` 主权重转换成 16 位来做矩阵乘法和激活，在把激活内存减半的同时，收敛与 `fp32` 相符。
- **稳定的归约：** 用平移后的 `logsumexp` 和 `fp32` 累加器，防止溢出和运行求和停滞。
:::

::: {.col .fig .big}
@fig:ch05-bg-numerics-summary
:::
:::
:::
