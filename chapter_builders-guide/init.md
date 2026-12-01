```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 初始化（Initialization）
:label:`sec_init_param`

到目前为止，我们训练（training）过的每一个神经网络（neural network），都从随机的权重（weight）出发，通常由框架（framework）的默认初始化器（initializer）抽取。然而 :numref:`sec_numerical_stability` 已经表明，这个起点可以多么不留情面：如果每一层（layer）都把激活（activation）略微放大或衰减，深层堆叠就会把这个因子指数式地复合起来，让训练还没开始就停顿下来。

那一节也为单个层推导了补救办法：以标准差（standard deviation）$g/\sqrt{n_\textrm{in}}$ 抽取权重，其中 $n_\textrm{in}$ 是该层的输入宽度，*增益*（gain）$g$ 用来补偿随后的激活函数（activation function）。在修正线性单元（rectified linear unit, ReLU）之前取 $g = \sqrt{2}$（这就是 He 初始化（He initialization），:numref:`subsec_he_init`），对线性输出取 $g = 1$。在这条规则下，每一层都保持其输入的均方（mean square）。

你也许会以为，把这条规则用到每一层，初始化就一劳永逸了。出人意料的是，并非如此。在残差（residual）网络里，哪怕每一个单独的层都服从 He 初始化，激活仍会随深度爆炸。每个残差块（residual block）都把它的主体（body）$f$（:numref:`sec_model_construction`）的输出加到自己的输入上。如果主体保持输入的均方，并且产生的输出与输入不相关，它们之和的均方就是原来的*两倍*。跨过 32 个残差块，激活的标准差会在走出哪怕一个梯度（gradient）步之前，膨胀 $2^{16} \approx 65{,}000$ 倍。

因此，可靠的初始化取决于架构（architecture）的*连线方式*，而不只取决于单个层的类型；我们还需要干净的机制，以便在整棵模块（module）树上应用自定义规则。本节的前半部分讲这些机制：在整棵模块树上应用初始化器，用截断正态（truncated normal）限制极端的抽取，编写自定义初始化器，以及就地编辑权重。后半部分请放慢速度：我们分析方差（variance）如何跨残差块增长，并通过缩小或置零每个块的输出投影（output projection）来把它修好。

```{.python .input #init-initialization}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #init-initialization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #init-initialization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #init-initialization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 应用初始化器（Applying Initializers）

正如 :numref:`sec_numerical_stability` 所见，默认的线性层初始化器并不使用 He 初始化（:numref:`subsec_he_init`）。要把 He 初始化（或者我们马上要推导的、随深度变化的残差缩放（residual scaling））应用到整个模型（model）上，我们遍历模块树（:numref:`sec_model_construction`）。下面，我们在一个宽度为 256、不带偏置（bias）的 10 层 ReLU 堆叠上，比较默认初始化与 He 初始化；喂入的是 1,024 个标准正态输入。

:begin_tab:`mxnet`
Gluon 的默认值从 $U(-0.07, 0.07)$ 中抽取。`net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)` 在整棵块树上应用 He 初始化（$g = \sqrt{2}$），并覆盖已有的权重：
:end_tab:

:begin_tab:`pytorch`
PyTorch 的默认值从 $U(-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}})$ 中抽取（方差是 He 的六分之一）。`net.apply(init_he)` 对每一个子模块调用 `init_he`，使用就地的 `nn.init.kaiming_normal_`（名字末尾带下划线），因此已有的 `nn.Parameter` 引用保持不变：
:end_tab:

:begin_tab:`tensorflow`
Keras 默认使用 Glorot 均匀分布。要重新初始化一个已有的 Keras 模型，我们遍历 `model.layers`，并就地 `assign` 一次新的抽取——每一层都实例化一个新的 `initializer_class()`，因为未设置随机种子（seed）的 Keras 初始化器实例一旦复用，就会重放同一组数：
:end_tab:

:begin_tab:`jax`
NNX 默认使用 LeCun 正态（方差是 He 的一半）。我们遍历 `nnx.iter_modules(model)`，为每一个 `nnx.Linear` 层拆出一个新的随机键（key），并用 `nnx.initializers.he_normal()` 就地更新 `layer.kernel[...]`：
:end_tab:
```{.python .input #init-applying-initializers-1}
%%tab mxnet
net = nn.Sequential()
for _ in range(10):
    net.add(nn.Dense(256, activation='relu', use_bias=False, in_units=256))
net.initialize()
X = mnp.random.normal(size=(1024, 256))
print(f'default: mean square of the output {float((net(X) ** 2).mean()):.2g}')

net.initialize(init.MSRAPrelu(factor_type='in', slope=0), force_reinit=True)
print(f'He:      mean square of the output {float((net(X) ** 2).mean()):.2g}')
```

```{.python .input #init-applying-initializers-1}
%%tab pytorch
net = nn.Sequential(*[module for _ in range(10) for module in
                      (nn.Linear(256, 256, bias=False), nn.ReLU())])
X = torch.randn(1024, 256)
print(f'default: mean square of the output {net(X).pow(2).mean():.2g}')

def init_he(module):
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')

net.apply(init_he)
print(f'He:      mean square of the output {net(X).pow(2).mean():.2g}')
```

```{.python .input #init-applying-initializers-1}
%%tab tensorflow
net = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation='relu', use_bias=False)
    for _ in range(10)])
X = tf.random.normal((1024, 256))
print(f'default: mean square of the output '
      f'{float(tf.reduce_mean(net(X) ** 2)):.2g}')

def reinit(model, initializer_class):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dense):
            init = initializer_class()   # one object per layer
            layer.kernel.assign(init(layer.kernel.shape))

reinit(net, tf.keras.initializers.HeNormal)
print(f'He:      mean square of the output '
      f'{float(tf.reduce_mean(net(X) ** 2)):.2g}')
```

```{.python .input #init-applying-initializers-1}
%%tab jax
rngs = nnx.Rngs(d2l.get_key())
net = nnx.Sequential(*[module for _ in range(10) for module in
                       (nnx.Linear(256, 256, use_bias=False, rngs=rngs),
                        nnx.relu)])
X = jax.random.normal(d2l.get_key(), (1024, 256))
print(f'default: mean square of the output {(net(X) ** 2).mean():.2g}')

def reinit(model, key, init_fn):
    layers = [m for _, m in nnx.iter_modules(model)
              if isinstance(m, nnx.Linear)]
    for layer, subkey in zip(layers, jax.random.split(key, len(layers))):
        layer.kernel[...] = init_fn(
            subkey, layer.kernel.shape, layer.kernel.dtype)

reinit(net, d2l.get_key(), nnx.initializers.he_normal())
print(f'He:      mean square of the output {(net(X) ** 2).mean():.2g}')
```

在默认初始化器下，输出的均方会塌缩几个数量级，因为每一层都把方差乘以一个严格小于 1 的因子。换成 He 初始化，输出均方就回到 1（也就是输入的均方）的大约两倍以内；剩下的散布，只是有限宽度上的随机涨落跨十层复合的结果。

:begin_tab:`pytorch`
这就是接口（interface）的全部。后面的章节把它打包成辅助函数，例如用于卷积神经网络（convolutional neural network）的 `init_cnn`，但每一个都是像 `init_he` 这样交给 `apply` 的函数。
:end_tab:

### 截断正态（Truncated Normals）
:label:`subsec_truncated_normals`

标准高斯（Gaussian）把方差设对了，但它的尾部一直延伸到无穷。对一个很小的层，这很少有影响；可是在一个大模型的 $10^8$ 个权重里，几乎可以肯定有几十个元素会落到五个标准差之外。为了避免极端的初始离群值（outlier），BERT 与视觉 Transformer（Vision Transformer, ViT）这类现代的语言模型（language model）和视觉模型，从*截断正态*中抽取：它拒绝并重抽落在 $\sigma$ 的某个固定倍数之外的样本 :cite:`Devlin.Chang.Lee.ea.2018,Dosovitskiy.Beyer.Kolesnikov.ea.2021`。截去尾部也会把方差略微削掉一点；有的框架实现用重新缩放来补偿，有的则保持原样。

:begin_tab:`mxnet`
因为 `mxnet.init` 没有内置的截断正态，我们在循环里重抽任何落在 $\pm 2\sigma$ 之外的元素：
:end_tab:

:begin_tab:`pytorch`
`nn.init.trunc_normal_` 接受*绝对*的截断点 `a` 与 `b`（默认是 $\pm 2$），因此当 `std=0.02` 时要在 $\pm 2\sigma$ 处截断，就必须传入 `a=-0.04, b=0.04`：
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.initializers.TruncatedNormal` 在 $\pm 2\sigma$ 处截断，并且不重新缩放（而 `HeNormal` 既截断又重新缩放，以命中目标方差）：
:end_tab:

:begin_tab:`jax`
`nnx.initializers.truncated_normal` 以 $\sigma$ 的倍数给出截断点（默认 `lower=-2.0, upper=2.0`）：
:end_tab:
```{.python .input #init-truncated-normals}
%%tab mxnet
def trunc_normal(sigma, shape):
    w = mnp.random.normal(0, sigma, shape)
    tails = mnp.abs(w) > 2 * sigma
    while bool(tails.any()):
        w = mnp.where(tails, mnp.random.normal(0, sigma, shape), w)
        tails = mnp.abs(w) > 2 * sigma
    return w

w = mnp.random.normal(0, 0.02, (1000, 1000))
print(f'normal:    std {float(w.std()):.4f}, '
      f'max weight {float(mnp.abs(w).max()):.4f}')
w = trunc_normal(0.02, (1000, 1000))
print(f'truncated: std {float(w.std()):.4f}, '
      f'max weight {float(mnp.abs(w).max()):.4f}')
```

```{.python .input #init-truncated-normals}
%%tab pytorch
w = torch.empty(1000, 1000)
nn.init.normal_(w, std=0.02)
print(f'normal:    std {w.std():.4f}, max weight {w.abs().max():.4f}')
nn.init.trunc_normal_(w, std=0.02, a=-0.04, b=0.04)
print(f'truncated: std {w.std():.4f}, max weight {w.abs().max():.4f}')
```

```{.python .input #init-truncated-normals}
%%tab tensorflow
w = tf.keras.initializers.RandomNormal(stddev=0.02)((1000, 1000)).numpy()
print(f'normal:    std {w.std():.4f}, max weight {abs(w).max():.4f}')
w = tf.keras.initializers.TruncatedNormal(stddev=0.02)((1000, 1000)).numpy()
print(f'truncated: std {w.std():.4f}, max weight {abs(w).max():.4f}')
```

```{.python .input #init-truncated-normals}
%%tab jax
w = nnx.initializers.normal(stddev=0.02)(d2l.get_key(), (1000, 1000))
print(f'normal:    std {w.std():.4f}, max weight {jnp.abs(w).max():.4f}')
w = nnx.initializers.truncated_normal(stddev=0.02)(d2l.get_key(), (1000, 1000))
print(f'truncated: std {w.std():.4f}, max weight {jnp.abs(w).max():.4f}')
```

在 $\sigma = 0.02$ 的一百万次标准正态抽取里，极端权重接近 $5\sigma = 0.1$，而截断正态保证 $|w| \leq 0.04$。截去尾部使经验标准差从 $0.02$ 降到大约 $0.0176$。BERT 这类固定 $\sigma$ 的配方干脆接受这点微小的下降，而保方差（variance-preserving）的方案会在截断之后重新缩放，以命中确切的目标方差。

## 自定义初始化器与直接编辑（Custom Initializers and Direct Edits）

每当内置初始化器不符合某篇论文或某种架构的要求，我们就可以自己编写初始化器，或者直接编辑参数（parameter）张量（tensor）。二者都建立在各个框架的初始化器接口之上：

:begin_tab:`mxnet`
在 Gluon 里，初始化器是 `init.Initializer` 的子类，它的 `_init_weight` 方法就地填满交给它的数组。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，初始化器是一个就地覆写参数的函数。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 里，初始化器是把 `(shape, dtype)` 映射成张量的对象：子类化 `tf.keras.initializers.Initializer` 并实现 `__call__`。层随后通过自己的初始化器参数接受一个实例。
:end_tab:

:begin_tab:`jax`
在 NNX 里，初始化器是任何签名为 `(key, shape, dtype)
-> array` 的函数。
:end_tab:

### 增益由我们选定的一条规则（A Rule with a Gain of Our Choice）

现在我们来实现引言里那条由增益参数化的正态规则：以标准差 $g/\sqrt{n_\textrm{in}}$ 抽取权重，增益 $g$ 可以任选。He 初始化对应于 $g = \sqrt{2}$，而下面的残差网络实验还会在每个块的输出投影上测试 $g = 1$、$g = 1/\sqrt{N}$（$N$ 是块的个数）以及 $g = 0$。写一个可复用的初始化器，就能干净地覆盖全部四种情形。

:begin_tab:`mxnet`
子类保存这个增益。Gluon 的权重形状是 $(n_\textrm{out}, n_\textrm{in})$：
:end_tab:

:begin_tab:`pytorch`
这个函数遵循 `torch.nn.init` 的约定：它覆写交给它的张量，并且名字以一个下划线结尾。PyTorch 的权重形状是 $(n_\textrm{out}, n_\textrm{in})$：
:end_tab:

:begin_tab:`tensorflow`
子类保存这个增益。Keras 的核（kernel）形状是 $(n_\textrm{in}, n_\textrm{out})$：
:end_tab:

:begin_tab:`jax`
把增益做成一个函数，由它返回初始化器。NNX 的核形状是 $(n_\textrm{in}, n_\textrm{out})$：
:end_tab:

```{.python .input #init-custom-initializers-1}
%%tab mxnet
class ScaledNormal(init.Initializer):
    def __init__(self, gain):
        super().__init__()
        self.gain = gain

    def _init_weight(self, name, data):
        std = self.gain / math.sqrt(data.shape[1])
        data[:] = std * mnp.random.normal(size=data.shape)
```

```{.python .input #init-custom-initializers-1}
%%tab pytorch
def scaled_normal_(weight, gain):
    nn.init.normal_(weight, std=gain / math.sqrt(weight.shape[1]))
```

```{.python .input #init-custom-initializers-1}
%%tab tensorflow
class ScaledNormal(tf.keras.initializers.Initializer):
    def __init__(self, gain):
        self.gain = gain

    def __call__(self, shape, dtype=None):
        std = self.gain / math.sqrt(shape[0])
        return std * tf.random.normal(shape, dtype=dtype or tf.float32)
```

```{.python .input #init-custom-initializers-1}
%%tab jax
def scaled_normal(gain):
    def init(key, shape, dtype=jnp.float32):
        std = gain / math.sqrt(shape[0])
        return std * jax.random.normal(key, shape, dtype)
    return init
```

### 直接编辑（Direct Edits）

有时我们想直接修改参数的值，或者紧接在初始化之后，或者在加载权重之后。因为 ReLU 是正齐次的（positively homogeneous），把这个十层堆叠里最后一层的权重减半，就会把每一个输出激活减半，因此应当把输出均方缩小到四分之一。

:begin_tab:`mxnet`
`weight.data()[:] *= 0.5` 在 `autograd.record()` 之外就地编辑底层数组。
:end_tab:

:begin_tab:`pytorch`
把对叶子 `nn.Parameter` 张量的就地编辑包进 `with torch.no_grad():`，自动微分（autograd）才不会拒绝它们。
:end_tab:

:begin_tab:`tensorflow`
`w.assign(0.5 * w)` 在任何 `GradientTape` 之外就地更新这个 `tf.Variable`。
:end_tab:

:begin_tab:`jax`
`kernel[...] *= 0.5` 改写被跟踪的 `nnx.Param` 变量内部的数组。
:end_tab:
```{.python .input #init-custom-initializers-2}
%%tab mxnet
before = float((net(X) ** 2).mean())
net[-1].weight.data()[:] *= 0.5
print(f'{before:.2g} before, {float((net(X) ** 2).mean()):.2g} after')
```

```{.python .input #init-custom-initializers-2}
%%tab pytorch
before = net(X).pow(2).mean()
with torch.no_grad():
    net[-2].weight *= 0.5
print(f'{before:.2g} before, {net(X).pow(2).mean():.2g} after')
```

```{.python .input #init-custom-initializers-2}
%%tab tensorflow
before = float(tf.reduce_mean(net(X) ** 2))
w = net.layers[-1].kernel
w.assign(0.5 * w)
print(f'{before:.2g} before, {float(tf.reduce_mean(net(X) ** 2)):.2g} after')
```

```{.python .input #init-custom-initializers-2}
%%tab jax
before = (net(X) ** 2).mean()
net.layers[-2].kernel[...] *= 0.5
print(f'{before:.2g} before, {(net(X) ** 2).mean():.2g} after')
```

果然，输出均方恰好降到之前的四分之一。

## 残差网络的初始化（Initialization of Residual Networks）

### 跨块的方差增长（Variance Growth across Blocks）

前面我们说过，哪怕每一个单独的层都遵循 He 的规则，深层的残差堆叠在初始化时仍会爆炸。为了证明这一点，注意一个残差块计算的是 $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$。取 :numref:`sec_model_construction` 里的两层主体，并像许多现代残差块和 Transformer 那样，在中间把宽度扩大到四倍：一个从宽度 $d$ 到 $4d$ 的线性层，一个 ReLU，以及一个从 $4d$ 回到 $d$ 的线性*输出投影*。所有偏置都从零开始。第一层使用 He 初始化（$g = \sqrt{2}$），因为后面紧跟着 ReLU；输出投影使用标准差 $g/\sqrt{4d}$，增益 $g$ 留作自由参数（$g = 1$ 就是 :numref:`sec_numerical_stability` 里标准线性层的规则）。

![一个残差块里信号（signal）在各点的均方。He 层把 $m_k$ 加倍，ReLU 再把它减半，输出投影把它乘上 $g^2$。恒等路径（identity path）带着 $m_k$ 从主体旁边绕过，两个均方在求和处相加。](../img/bg-res-variance.svg)
:label:`fig_bg_res-variance`

设 $m_k$ 表示 $\mathbf{x}_k$ 各个元素的均方；:numref:`fig_bg_res-variance` 跟踪它穿过这个块。穿过第一个线性层会把 $m_k$ 加倍，ReLU 再把它减半，回到 $m_k$（:numref:`subsec_he_init`）。输出投影随后把均方乘以 $4d \cdot g^2/(4d) = g^2$，因此主体的输出 $f_k(\mathbf{x}_k)$ 具有均方 $g^2 m_k$。关键的一步在这里：因为输出投影的权重均值为零，并且独立于 $\mathbf{x}_k$，主体输出 $f_k(\mathbf{x}_k)$ 与跳跃连接（skip connection）上的信号 $\mathbf{x}_k$ 不相关。于是它们的均方相加：

$$m_{k+1} = m_k + g^2 m_k = (1 + g^2)\, m_k.$$

每一个块都把激活的均方乘以 $1 + g^2 > 1$，只要 $g \neq 0$。当 $g = 1$ 时，每个块把方差加倍，因此跨过 $N$ 个块，激活的标准差增长 $2^{N/2}$ 倍：2 个块之后是 $2\times$，8 个块之后是 $16\times$，32 个块之后是 $65{,}536\times$。每一层都遵守了单层的方差规则，整个网络却爆炸了，因为那条局部规则看不见跳跃连接在每一个块上都把输入加了回去。

### 缩小输出投影（Scaling Down the Output Projection）

跨过 $N$ 个块，逐块的因子复合为 $(1 + g^2)^N$。因此，要在任意深度上让激活保持良好的尺度，就必须缩小 $g$，并随着 $N$ 增大缩得更小。取 $g^2 = 1/N$，也就是把每个主体的输出投影缩放 $1/\sqrt{N}$，就能干净地给这种复合加上界：

$$m_N = \left(1 + \frac{1}{N}\right)^N m_0 \leq e\, m_0,$$

因为 $(1 + 1/N)^N$ 单调递增到 $e$。现在，无论深度如何，激活标准差的增长至多是 $\sqrt{e} \approx 1.65$（2 个块之后是 $1.5$，8 个之后是 $1.60$，32 个之后是 $1.64$）。同一种 $1/\sqrt{N}$ 缩放在实践中广泛使用：例如 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 把每一个残差*分支*（branch）的输出投影的初始标准差都缩小 $1/\sqrt{N}$，其中 $N$ 是网络里残差分支的总数。它的块会归一化（normalization）自己的输入，因此增长是相加的，而不是相乘的（见练习），同一种缩放让这个和保持有界。Fixup :cite:`Zhang.Dauphin.Ma.2019` 为完全没有归一化层的残差网络，推导了这样一种随深度变化的缩放。

### 零输出投影（Zero Output Projections）

如果把这个想法推到尽头，设 $g = 0$，会怎样？乍一看，零初始化听起来很危险：把*每一个*权重都置零，会让所有隐藏单元（hidden unit）永远陷在完全相同的对称性（symmetry）里（:numref:`sec_numerical_stability`）。*只*把每个残差主体的输出投影置零，则完全不同。在第 0 步，每个主体的输出都是零，因此每个块都是精确的恒等映射（identity map），整个网络从一开始就表现良好，而深度要到训练过程中才逐渐起作用。对称性永远不会把学习冻住，因为主体的第一层保留着随机权重：第一次反向传播（backward pass）时，输出投影收到非零梯度（它的 ReLU 输入不是零），立刻离开零；从第二步起，梯度也自由地流进第一层。:numref:`fig_bg_zero-out-proj` 摆出这三个阶段，并与全零的陷阱相对照。

![只把残差主体的输出投影 $W_{\mathrm{out}}$ 置零。第一次前向传播（forward pass）里，主体输出 $f = 0$，因此这个块是恒等映射，但隐藏激活 $\mathbf{h}$ 并不是零。于是第一次反向传播给 $W_{\mathrm{out}}$ 一个非零梯度 $\boldsymbol{\delta}\mathbf{h}^\top$，其中 $\boldsymbol{\delta}$ 是到达主体输出的梯度，而 $W_{\mathrm{in}}$ 什么也得不到。从下一步起，两层都在训练。最下面一行：两层都置零时，$\mathbf{h} = 0$，于是两层永远都得不到梯度。](../img/bg-zero-out-proj.svg)
:label:`fig_bg_zero-out-proj`

零初始化的分支有一条清楚的来历。:citet:`Goyal.Dollar.Girshick.ea.2017` 把每个残差块最后的缩放因子（scale factor）置零，从而用很大的小批量（minibatch）训练 ResNet。Fixup 把零输出投影和它那种随深度变化的缩放合在一起。后来的工作用每个分支一个、从零起步的可学习标量（scalar），来替换这块零矩阵（matrix） :cite:`De.Smith.2020,Bachlechner.Majumder.Mao.ea.2021`。

### 沿深度测量方差（Measuring Variance across Depth）
:label:`subsec_variance_across_depth`

现在我们用实验检验全部三个预测。`WideResidualBlock` 用我们自定义的、按增益缩放的正态初始化器，实现 $d \to 4d \to d$ 的残差块：展开层（expansion layer）上的增益是 $\sqrt{2}$，输出投影上的 `out_gain` 可以配置：

```{.python .input #init-watching-the-variance-compound-1}
%%tab mxnet
class WideResidualBlock(nn.Block):
    def __init__(self, d, out_gain):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(
            nn.Dense(4 * d, activation='relu',
                     weight_initializer=ScaledNormal(math.sqrt(2))),
            nn.Dense(d, weight_initializer=ScaledNormal(out_gain)))

    def forward(self, X):
        return X + self.body(X)
```

```{.python .input #init-watching-the-variance-compound-1}
%%tab pytorch
class WideResidualBlock(nn.Module):
    def __init__(self, d, out_gain):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(),
                                  nn.Linear(4 * d, d))
        for layer, gain in ((self.body[0], math.sqrt(2)),
                            (self.body[2], out_gain)):
            scaled_normal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)

    def forward(self, X):
        return X + self.body(X)
```

```{.python .input #init-watching-the-variance-compound-1}
%%tab tensorflow
class WideResidualBlock(tf.keras.layers.Layer):
    def __init__(self, d, out_gain, **kwargs):
        super().__init__(**kwargs)
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(
                4 * d, activation='relu',
                kernel_initializer=ScaledNormal(math.sqrt(2))),
            tf.keras.layers.Dense(
                d, kernel_initializer=ScaledNormal(out_gain))])

    def call(self, X):
        return X + self.body(X)
```

```{.python .input #init-watching-the-variance-compound-1}
%%tab jax
class WideResidualBlock(nnx.Module):
    def __init__(self, d, out_gain, *, rngs):
        self.body = nnx.Sequential(
            nnx.Linear(d, 4 * d, kernel_init=scaled_normal(math.sqrt(2)),
                       rngs=rngs),
            nnx.relu,
            nnx.Linear(4 * d, d, kernel_init=scaled_normal(out_gain),
                       rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)
```

接下来，`std_across_depth` 堆叠 `num_blocks` 个宽度为 64 的块，喂入 256 个 $\mathcal{N}(0, 1)$ 输入，并在输入处以及每一个块之后跟踪激活的标准差：

```{.python .input #init-watching-the-variance-compound-2}
%%tab mxnet
def std_across_depth(num_blocks, out_gain):
    net = nn.Sequential()
    net.add(*[WideResidualBlock(64, out_gain) for _ in range(num_blocks)])
    net.initialize()  # deferred: the draws happen at the forward pass
    X = mnp.random.normal(0, 1, (256, 64))
    stds = [float(X.std())]
    for block in net:
        X = block(X)
        stds.append(float(X.std()))
    return stds
```

```{.python .input #init-watching-the-variance-compound-2}
%%tab pytorch
def std_across_depth(num_blocks, out_gain):
    net = nn.Sequential(*[WideResidualBlock(64, out_gain)
                          for _ in range(num_blocks)])
    X = torch.randn(256, 64)
    stds = [X.std().item()]
    with torch.no_grad():
        for block in net:
            X = block(X)
            stds.append(X.std().item())
    return stds
```

```{.python .input #init-watching-the-variance-compound-2}
%%tab tensorflow
def std_across_depth(num_blocks, out_gain):
    net = tf.keras.Sequential([WideResidualBlock(64, out_gain)
                               for _ in range(num_blocks)])
    X = tf.random.normal((256, 64))
    stds = [float(tf.math.reduce_std(X))]
    for block in net.layers:
        X = block(X)
        stds.append(float(tf.math.reduce_std(X)))
    return stds
```

```{.python .input #init-watching-the-variance-compound-2}
%%tab jax
def std_across_depth(num_blocks, out_gain):
    rngs = nnx.Rngs(d2l.get_key())
    net = nnx.Sequential(*[WideResidualBlock(64, out_gain, rngs=rngs)
                           for _ in range(num_blocks)])
    X = jax.random.normal(rngs(), (256, 64))
    stds = [float(X.std())]
    for block in net.layers:
        X = block(X)
        stds.append(float(X.std()))
    return stds
```

我们比较全部三种增益方案：未缩放（$g = 1$）、缩放（$g = 1/\sqrt{N}$）与零（$g = 0$），打印 $N = 2, 8, 32$ 时的最终标准差，并画出 $N = 32$ 的完整深度剖面：

```{.python .input #init-watching-the-variance-compound-3}
gains = {'unscaled': lambda n: 1.0, 'scaled': lambda n: n ** -0.5,
         'zero': lambda n: 0.0}
profiles = {n: [std_across_depth(n, gain(n)) for gain in gains.values()]
            for n in (2, 8, 32)}
print(f'{"N":>3}' + ''.join(f'{name:>10}' for name in gains))
for n, stds in profiles.items():
    print(f'{n:>3}' + ''.join(f'{s[-1]:>10.3g}' for s in stds))
d2l.plot(list(range(33)), profiles[32], 'blocks', 'std of activations',
         legend=list(gains), yscale='log', figsize=(4.5, 3))
```

经验曲线证实了我们的分析。未缩放的堆叠大约每个块增长 $\sqrt{2}$（在对数尺度上是一条直线），32 个块之后会落到大约 20,000 到 200,000 之间的某处（大多数单次运行略低于理论上的 $\sqrt{\mathbb{E}[m_{32}]} = 65{,}536$，因为把随机的正因子乘在一起，会产生一个右偏的分布（distribution），它的中位数（median）低于其均值（mean）的平方根）。初始激活已经到了数万，再去尝试训练这个未缩放的堆叠，就没什么意义了。与之相对，按 $1/\sqrt{N}$ 缩放的堆叠在每一个深度上都稳稳地落在 1.4 与 1.9 之间，与我们 1.5–1.65 的预测相符；而把输出投影置零，则让标准差在全部 32 个块上保持为 1。

像这样跑一次快速的前向传播诊断，能在把图形处理器（graphics processing unit, GPU）的时间浪费到训练上之前，立刻抓住有问题的初始化。不过要注意，它无法告诉你，一旦训练开始，$1/\sqrt{N}$ 缩放和零初始化哪一个优化得更快：二者都在第 0 步保持信号的尺度，差别只在于残差分支是一开始就活跃，还是在最初的几次更新里才醒过来。

最后要记住，初始化只控制第 0 步。随着梯度步更新权重，单靠初始化并不能保证激活一直处在良好的尺度上，这时就该归一化层出场了（:numref:`sec_batch_norm`）。

## 小结

框架的默认初始化器并不使用 He 初始化，因此没有归一化层的深层网络需要显式的初始化（通过构造函数的参数、遍及整棵树的回调（callback），或直接的就地编辑来施加），截断正态则防止大模型里罕见的极端离群值。关键在于，逐层的方差规则（:numref:`sec_numerical_stability`）对残差架构是不够的：把每个块的主体加回它的输入，会把激活均方乘以 $1 + g^2$，于是 $g = 1$ 时每个块都放大 $\sqrt{2}$ 倍。把每个块的输出投影缩放 $1/\sqrt{N}$，能把激活的增长限制在 $\sqrt{e}$，对任何深度 $N$ 都是如此；而把输出投影置零，则让每个块从恒等映射开始，又不会把网络困在对称性里。

## 练习

1. **截断正态。** 对于在 $\pm 2\sigma$ 处截断的正态分布：这次截断丢掉了多大比例的抽取，又把标准差缩小了多少？这两个量都没有初等的闭式；请用标准正态的密度和分布函数把二者表示出来，并用查表得到的值算出它们。对照 :numref:`subsec_truncated_normals` 里那次演示所打印的输出来核验标准差，并清点其中那次普通正态抽取里落在 $\pm 2\sigma$ 之外的元素，以核验丢掉的比例。
2. [code] **归一化的输入。** 许多残差网络会归一化每个主体的输入：主体读到的是 $\mathbf{x}_k / r_k$，其中 $r_k$ 是每个样本里 $\mathbf{x}_k$ 各元素的均方根（root mean square），而不是 $\mathbf{x}_k$。
    1. 证明此时主体输出的均方是 $g^2$，无论 $\mathbf{x}_k$ 的尺度如何；并且当 $m_0 = 1$ 时，$N$ 个块之后的均方是 $1 + N g^2$。这种随深度的增长，与本节里未做归一化的块相比如何？
    1. 哪一个增益能使堆叠末端的均方对每一个 $N$ 都等于 2？把它与 GPT-2 的缩放比较。
    1. 把归一化加进 `WideResidualBlock`，对 $g = 1$ 与 $g = 1/\sqrt{N}$、在 $N = 32$ 时测量沿深度的标准差，并与你的预测以及 :numref:`subsec_variance_across_depth` 里测得的图比较。
3. [code] **Kaiming 初始化。** 实现 :numref:`subsec_he_init` 中的 Kaiming（He）初始化器，均匀与正态两种，并带一个显式的 `nonlinearity` 参数，用来在 `'relu'` 与 `'linear'` 之间切换增益。
    1. 在一个有 512 个输入、256 个输出的层的权重上，用均值、标准差和范围来检查二者：把正态初始化器对照本节的缩放正态初始化器，把均匀初始化器对照它所预测的界和标准差。解释范围上的任何差别。
    1. 把你的正态初始化器应用到 :numref:`subsec_variance_across_depth` 的堆叠上，每个块的两层都用 `'relu'` 增益。预测每个块把均方乘上的因子，并对照加到 :numref:`subsec_variance_across_depth` 那张图上的一条实测曲线来检查。

    *改编自 CMU 10-714 的 [Homework 2](https://github.com/dlsyscourse/hw2)
    与 [Homework 4](https://github.com/dlsyscourse/hw4)。*
4. [code] **沿深度的梯度。** ● 穿过一个块的反向传播，把梯度乘以 $\mathbf{x} \mapsto \mathbf{x} + f(\mathbf{x})$ 的转置雅可比（Jacobian）。
    1. 把本节的论证对反向传播再做一遍。证明主体把梯度的均方乘以 $g^2$；尽管反向传播是对每一层的输出求和，而不是对它的输入求和，每个块仍再次把它乘以 $1 + g^2$。
    1. 在 $N = 32$ 时，对三种增益选择核验这一预测：计算堆叠的输出之和关于其输入的梯度，并把它的均方与输出处那个梯度的均方比较。
5. [code] **由数据驱动的校准。** ● 用未缩放的那种增益选择，初始化 :numref:`subsec_variance_across_depth` 的堆叠，然后在一个单位方差输入的小批量上，逐块校准（calibration）它。依次对每个块，把这个小批量前向传到该块，测量其主体输出 $f_k(\mathbf{x}_k)$ 的标准差，并重新缩放该块的输出投影，使这个标准差变成 $1/\sqrt{N}$。这是把 :citet:`Mishkin.Matas.2016` 的逐层序贯单位方差初始化（layer-sequential unit-variance initialization），改造到残差堆叠上。
    1. 解释为什么这些块必须按顺序校准，而不能靠一次前向传播把所有块一次校准完。
    1. 解释为什么校准的目标是主体的输出，而不是块的输出 $\mathbf{x}_k + f_k(\mathbf{x}_k)$。
    1. 预测校准之后堆叠末端的标准差。把校准后的深度对标准差的曲线，画在按缩放增益得到的那条曲线旁边，并解释二者的差别。


[讨论](https://d2l.discourse.group/t/36754)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.3]{.kicker}

参数初始化（Parameter Initialization）<br>**框架默认值 · 全树初始化器 · 截断正态 · 残差方差 $(1 + g^2)^N$ · $1/\sqrt{N}$ 与置零缩放**
:::
:::

::: {.slide title="为何逐层的 He 初始化在 ResNet 里仍然爆炸（Why Per-Layer He Init Still Explodes in ResNets）"}
[残差初始化的悖论]{.kicker}

::: {.cols .vc}
::: {.col}
- **加法的跳跃连接：** 每个残差块计算 $\mathbf{x}_{k+1} = \mathbf{x}_k + f_k(\mathbf{x}_k)$。
- **不相关的方差相加：** 当 $\mathbf{x}_k$ 与 $f_k(\mathbf{x}_k)$ 的均方都是 1，且二者不相关时，它们的和的均方是原来的**两倍**（每个块的方差为 $2\times$）。
- **随深度的指数爆炸：** 跨过 $N = 32$ 个残差块，激活标准差复合为 $2^{32/2} = 2^{16} = 65{,}536\times$，这发生在第 $0$ 步。
:::

::: {.col .fig .big}
@fig:ch05-bg-res-explosion
:::
:::
:::

::: {.slide title="默认初始化器并不使用 He 初始化（Default Initializers Do Not Use He Initialization）" only="pytorch"}
[为何默认值让深层 ReLU 堆叠塌缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘数（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `nn.Linear` 抽取 $U(\pm 1/\sqrt{n_{\text{in}}})$，因此 $\sigma^2 = \frac{1}{3n_{\text{in}}}$，每一层把均方乘以 $\frac{1}{6}$（10 层之后为 $6^{-10} \approx 1.7 \times 10^{-8}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘数精确地保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="默认初始化器并不使用 He 初始化（Default Initializers Do Not Use He Initialization）" only="tensorflow"}
[为何默认值让深层 ReLU 堆叠塌缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘数（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `Dense` 使用 Glorot 均匀分布；在 $n_{\text{in}} = n_{\text{out}}$ 时，这给出 $\sigma^2 = \frac{1}{n_{\text{in}}}$，乘数为 $\frac{1}{2}$（10 层之后为 $2^{-10} \approx 9.8 \times 10^{-4}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘数精确地保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="默认初始化器并不使用 He 初始化（Default Initializers Do Not Use He Initialization）" only="jax"}
[为何默认值让深层 ReLU 堆叠塌缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘数（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `nnx.Linear` 使用 LeCun 正态，$\sigma^2 = \frac{1}{n_{\text{in}}}$，因此每一层把均方乘以 $\frac{1}{2}$（10 层之后为 $2^{-10} \approx 9.8 \times 10^{-4}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘数精确地保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="默认初始化器并不使用 He 初始化（Default Initializers Do Not Use He Initialization）" only="mxnet"}
[为何默认值让深层 ReLU 堆叠塌缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个 ReLU 层的默认方差乘数（$\frac{1}{2}n_{\text{in}}\sigma^2$）：** `nn.Dense` 抽取 $U(-0.07, 0.07)$，乘数为 $0.21$，此时宽度是 $256$（10 层之后为 $\approx 1.6 \times 10^{-7}$）。
- **He 初始化**（$\sigma^2 = 2/n_{\text{in}}$）把乘数精确地保持在 $1$。
:::

::: {.col .fig .big}
@fig:ch05-bg-default-init-decay
:::
:::
:::

::: {.slide title="在 10 层的模块树上应用 He 初始化（Applying He Initialization Across a 10-Layer Module Tree）"}
[全树初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- 遍历模块树来应用 He 初始化（$\sigma = \sqrt{2 / n_{\text{in}}}$），把 10 层 ReLU 堆叠的输出均方恢复到 1 这个量级。
:::

::: {.col .fig}
@fig:ch05-bg-tree-apply-init
:::
:::
:::

::: {.slide title="遍历模块树以应用 He 初始化（Walking the Tree to Apply He Initialization）"}
[全树初始化]{.kicker}

@init-applying-initializers-1
:::

::: {.slide title="截断正态消除极端的初始离群值（Truncated Normals Eliminate Extreme Initial Outliers）"}
[在大规模下约束尾部抽取]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $10^8$ 个权重里，高斯会产生几十个 $>5\sigma$ 的离群值。BERT 与 ViT 使用**截断正态**，它重抽落在 $\pm 2\sigma$ 之外的样本（标准差 $\approx 0.88\times$）：

@init-truncated-normals
:::

::: {.col .fig}
@fig:ch05-bg-truncated-normal
:::
:::
:::

::: {.slide title="编写由增益参数化的自定义初始化器（Writing a Gain-Parameterized Custom Initializer）" only="pytorch,mxnet"}
[自定义初始化器的接口]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们实现一个可复用的正态初始化器，标准差为 $\sigma = g / \sqrt{n_{\text{in}}}$（权重存成 `(n_out, n_in)`）：

@init-custom-initializers-1
:::

::: {.col .fig}
@fig:ch05-bg-weight-shape-conventions
:::
:::
:::

::: {.slide title="编写由增益参数化的自定义初始化器（Writing a Gain-Parameterized Custom Initializer）" only="tensorflow,jax"}
[自定义初始化器的接口]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们实现一个可复用的正态初始化器，标准差为 $\sigma = g / \sqrt{n_{\text{in}}}$（核存成 `(n_in, n_out)`）：

@init-custom-initializers-1
:::

::: {.col .fig}
@fig:ch05-bg-weight-shape-conventions-in-out
:::
:::
:::

::: {.slide title="就地直接编辑参数张量（Editing Parameter Tensors Directly in Place）"}
[直接操作权重]{.kicker}

我们也可以就地重新缩放或编辑参数张量。因为 ReLU 是正齐次的，把最后一层的权重减半，会使输出均方变成四分之一：

@init-custom-initializers-2
:::

::: {.slide title="推导一个残差块上的方差增长（Deriving Variance Growth Across a Residual Block）"}
[残差块的方差分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$m_{k+1} = m_k + g^2 m_k = (1 + g^2)\, m_k$$

1. **展开加 ReLU 保持输入尺度：** $d \to 4d$ 的 He 层（$\text{Var} = 2/d$）把均方加倍到 $2m_k$，ReLU 再把它减半，回到 $m_k$。
1. **输出投影按 $g^2$ 缩放：** $4d \to d$ 的投影（$\text{Var} = g^2/(4d)$）给出主体的均方 $g^2 m_k$。
1. **不相关的跳跃与主体相加：** $\mathbb{E}[\mathbf{x}_k^\top f_k(\mathbf{x}_k)] = 0 \implies m_N = (1 + g^2)^N m_0$。
:::

::: {.col .fig}
@fig:ch05-bg-res-variance-derivation
:::
:::
:::

::: {.slide title="深度为 N 的残差堆叠的三种增益方案（Three Gain Schedules for Depth-N Residual Stacks）"}
[控制沿深度的复合]{.kicker}

::: {.cols .vc}
::: {.col}
- **未缩放（$g = 1$）：** 每个块把方差加倍（$m_N = 2^N m_0$），把激活标准差放大 $2^{16} = 65{,}536\times$，此时 $N = 32$。
- **按深度缩放（$g = 1/\sqrt{N}$，GPT-2）：** 每个块把方差乘以 $1 + 1/N$，从而把 $m_N \le e\,m_0$ 界住（$\text{std} \le \sqrt{e} \approx 1.65\times$）。
- **零初始化（$g = 0$，Fixup）：** 让每个残差块从精确的恒等映射开始（$m_N = m_0$，$\text{std} = 1.00\times$）。
:::

::: {.col .fig .big}
@fig:ch05-bg-three-gain-schedules
:::
:::
:::

::: {.slide title="为何按 1/√N 缩放能把任意深度的增长限制在 √e（Why Scaling by 1/√N Caps Growth at √e for Any Depth）"}
[GPT-2 的残差缩放规则]{.kicker}

::: {.cols .vc}
::: {.col}
$$m_N = \left(1 + \frac{1}{N}\right)^N m_0 \le e \, m_0 \approx 2.718 \, m_0$$

- **与深度无关的界：** 由于 $(1 + 1/N)^N \nearrow e$，激活标准差永远不会超过输入尺度的 $\sqrt{e} \approx 1.65\times$，无论模型有 8 个、32 个还是 1,000 个块。
- **实践中的用法：** GPT-2 把每个残差分支的输出投影的初始标准差缩小 $1/\sqrt{N}$。
:::

::: {.col .fig}
@fig:ch05-bg-gpt2-sqrt-n-bound
:::
:::
:::

::: {.slide title="为何把输出投影置零能避开对称性陷阱（Why Zeroing Output Projections Avoids the Symmetry Trap）"}
[零输出投影]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 0 步（恒等网络）：** *只*把输出投影置零（$\mathbf{W}_{\text{out}} = \mathbf{0}$），就使 $f_k(\mathbf{x}_k) = \mathbf{0}$，于是 $\mathbf{x}_{k+1} = \mathbf{x}_k$，方差为 1。
- **第 1 步的反向传播（离开零）：** 因为展开层（$d \to 4d$）有随机的 He 权重，它在 ReLU 之后的激活 $\mathbf{h}_k$ 非零，而且彼此不同。
- **立刻醒来：** $\nabla_{\mathbf{W}_{\text{out}}} L = (\nabla_{\mathbf{x}_{k+1}} L)\mathbf{h}_k^\top \neq \mathbf{0}$ 在第 1 步更新 $\mathbf{W}_{\text{out}}$，因此从第 2 步起梯度流入主体。
:::

::: {.col .fig .big}
@fig:ch05-bg-zero-out-proj-wakeup
:::
:::
:::

::: {.slide title="带可配置输出增益的 WideResidualBlock（WideResidualBlock With Configurable Output Gain）"}
[实验设置]{.kicker}

我们在 $d \to 4d \to d$ 的残差块（`WideResidualBlock`，宽度 $d = 64$）上检验全部三种方案：展开层用 He 初始化（$g = \sqrt{2}$），输出投影用 `out_gain`：

@init-watching-the-variance-compound-1
:::

::: {.slide title="沿深度测量激活的标准差（Measuring Activation Standard Deviation Across Depth）"}
[前向传播诊断]{.kicker}

`std_across_depth` 堆叠 `num_blocks` 个宽度为 $d = 64$ 的块，喂入由 256 个 $\mathcal{N}(0, 1)$ 向量组成的小批量，并在每个块之后记录经验标准差：

@init-watching-the-variance-compound-2
:::

::: {.slide title="跨 32 个残差块的经验核验（Empirical Verification Across 32 Residual Blocks）"}
[理论遇见测量]{.kicker}

测量 $g = 1$、$1/\sqrt{N}$ 与 $0$，块数为 $N \in \{2, 8, 32\}$，从而证实 $(1+g^2)^N$：

@!init-watching-the-variance-compound-3

- **始终做一次第 0 步的前向检查：** 让一个单位方差的批量（batch）穿过新架构，能在毫秒之内抓住方差爆炸。
:::

::: {.slide title="概念检查：初始化与残差缩放（Concept Check: Initialization & Residual Scaling）"}
[概念检查]{.kicker}

请算出下面三种初始化情形的方差乘数：

1. 一个 10 层的 ReLU 多层感知机（multilayer perceptron, MLP）（$256 \to 256$，没有偏置）使用 $\mathcal{U}(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$ 初始化器。每一层把激活均方乘以什么因子？10 层之后会怎样？
1. 一个初始化器从 $\mathcal{N}(0, \sigma^2)$ 抽取，在 $\pm 2\sigma$ 处截断（这把标准差乘以 $0.88$），再重新缩放，使最终的标准差为 $\sigma = 0.02$。重新缩放之后，$|w|$ 最大可能是多少？
1. 输出投影的增益 $g$ 最大可以是多少，才能使 $N = 100$ 个残差块之后的均方保持在输入均方的 $3\times$ 以内？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **每层 $\frac{1}{6}$（10 层之后为 $6^{-10} \approx 1.7 \times 10^{-8}$）：** $\text{Var}(w) = \frac{1}{3 n_{\text{in}}}$ 把方差乘以 $\frac{1}{3}$，ReLU 再把它减半为 $\frac{1}{6}$。
1. **$|w|_{\max} = \frac{2\sigma}{0.88} \approx 2.27\sigma = 0.0455$：** 重新缩放把 $\pm 0.04$ 这个截断点除以 $0.88$。
1. **$g \le \sqrt{3^{1/100} - 1} \approx \sqrt{\ln(3)/100} \approx 0.105$**（接近 $1/\sqrt{100} = 0.10$，后者给出 $1.01^{100} \approx 2.70$）。
:::
:::

::: {.slide title="小结：参数初始化（Summary: Parameter Initialization）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **单层与全树的初始化：** 在模块树上应用 $\sigma = g/\sqrt{n_{\text{in}}}$（对 ReLU 取 $g = \sqrt{2}$），防止深层的信号衰减；截断正态削去 $>2\sigma$ 的离群值。
- **残差方差的复合：** $m_{k+1} = (1 + g^2)m_k \implies m_N = (1 + g^2)^N m_0$ 会按 $2^N$ 爆炸，此时 $g = 1$。
- **残差分支的缩放：** 把输出投影的增益设为 $g = 1/\sqrt{N}$，把标准差的增长限制在 $\sqrt{e} \approx 1.65\times$；而 $g = 0$ 则从精确的恒等映射开始。
:::

::: {.col .fig .big}
@fig:ch05-bg-init-summary
:::
:::
:::
