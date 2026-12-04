```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# ConvNeXt：逐步现代化一个 ResNet（Modernizing a ResNet Step by Step）
:label:`sec_convnext`

本章到目前为止，每一种架构（architecture）都由卷积构成；直到 2020 年，卷积神经网络（convolutional neural network, CNN）一直占据各大图像分类（image classification）排行榜的首位。随后，完全围绕*注意力*（attention）搭建、连一次重叠的空间卷积（convolution）都没有的架构取得了领先。第一个视觉 Transformer（Vision Transformer）在 2020 年末就做到了这一点，靠的是远大于 ImageNet 的预训练（pretraining）集。2021 年的 *Swin Transformer* :cite:`liu2021swin` 则不需要这种帮助：只在 ImageNet 上训练（training），它就达到 81.3% 的 top-1 准确率（accuracy），规模相近的 ResNet-50 则是 76.1%。这五个点的跃升，是注意力本身造成的吗？如果是，卷积网络是不是已经过时？

这里对视觉 Transformer 作一个简短勾勒就够了（完整的展开见 :numref:`chap_transformers`）。*视觉 Transformer* :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` 把图像划分成图像块（patch）网格，把每个图像块嵌入（embedding）成一个特征（feature）向量（vector），再让这个序列（sequence）穿过一叠相同的块（block）。每个块有两个子层（sublayer）：一个做注意力的层（layer），让每个图像块去计算其他图像块的、依赖数据的加权平均；随后一个逐点（pointwise）多层感知机（multilayer perceptron, MLP），独立地作用在每个图像块向量上。Swin 在局部的 $7 \times 7$ 窗口里计算注意力，并在阶段（stage）之间下采样（downsampling），从而恢复卷积网络的层次结构（hierarchical structure）。

读过 :numref:`sec_training_recipes` 之后，就应当立刻怀疑：这五个点的差距，能否只记在注意力名下。除了注意力，Swin 与 2015 年的 ResNet 至少还有十二处不同：它用 300 轮（epoch）的现代训练配方（training recipe）来训练，用图像块茎（stem）把图像切开，在各个阶段上以不同方式分配深度（depth），并采用不同的激活函数（activation function）和归一化（normalization）。为了把这些因素拆开，:citet:`liu2022convnet` 做了一项里程碑式的对照实验（controlled experiment）：从标准的 ResNet-50 出发，一次引入一项受 Swin 启发的现代化改动，每改一处就测量 ImageNet 的 top-1 准确率，始终不加入注意力。得到的纯卷积网络 *ConvNeXt* 达到 82.0%，略微超过 Swin-T；用到的都是本章已经搭好的基本构件：现代训练配方（:numref:`sec_training_recipes`）、逐通道卷积（depthwise convolution）与倒置瓶颈（inverted bottleneck）（:numref:`sec_efficient_cnns`），以及层归一化（layer normalization, LayerNorm）（:numref:`sec_batch_norm`）。他们的消融（ablation）每一行都要完整跑一次 ImageNet，因此我们按他们发表的路线图（roadmap）逐步走一遍，从头实现 ConvNeXt，再在 Fashion-MNIST 上、从一个参数（parameter）量与之匹配的 ResNet-18 出发，做我们自己的紧凑三步现代化路线图。

```{.python .input #convnext-imports}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #convnext-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #convnext-imports}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #convnext-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #convnext-convnext-a-convnet-for-the-2020s-1}
%%tab mxnet
import mxnet as mx
```

## 现代化路线图（The Modernization Roadmap）

:numref:`tab_convnext_roadmap` 按 :citet:`liu2022convnet` 实际检验过的次序，逐步走过每一项改动。每一行都累加它上面的全部修改，同时把计算量锚在 Swin-T 的预算附近，大约每张图像 45 亿次乘加（multiply-add）。论文把这个量报告为 4.5 GFLOPs，也就是以十亿计的浮点运算次数（FLOPs）。

:ConvNeXt 的现代化路线图 :cite:`liu2022convnet`。设计改动逐步累加时，ResNet-50 的 ImageNet top-1 准确率；每一行都包含它上面的所有行，代价大致保持不变。计算代价相近的 Transformer Swin-T 达到 81.3%。
:label:`tab_convnext_roadmap`

| 改动 | 含义 | Top-1 |
|:--|:--|:--|
| （起点） | 沿用其 2015 年配方的 ResNet-50 | 76.1% |
| 现代训练配方 | 300 轮，AdamW，Mixup，标签平滑（label smoothing），随机深度（stochastic depth）（:numref:`sec_training_recipes`） | 78.8% |
| 阶段配比 | 各阶段的块数 $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | 79.4% |
| 切块（patchify）茎 | $7 \times 7$、步幅（stride）为 2 的卷积再加池化（pooling） $\to$ 一个 $4 \times 4$、步幅为 4 的卷积 | 79.5% |
| 逐通道卷积 | $3 \times 3$ 卷积改为逐通道；宽度（width）从 64 个通道（channel）增至 96 个 | 80.5% |
| 倒置瓶颈 | 在块内扩张 $4\times$，而不是先压缩 | 80.6% |
| 大卷积核（kernel） | 逐通道卷积移到最前，并扩大到 $7 \times 7$ | 80.6% |
| 修正线性单元（rectified linear unit, ReLU）$\to$ GELU | 一种平滑激活，与 Transformer 中相同 | 80.6% |
| 更少的激活 | 每个块一次激活，而不是三次 | 81.3% |
| 更少的归一化 | 每个块一次归一化，而不是三次 | 81.4% |
| 批量归一化（batch normalization, BN）$\to$ 层归一化（LN） | 在每个位置上、跨通道做归一化 | 81.5% |
| 单独的下采样 | 阶段之间先做一次层归一化，再加 $2 \times 2$、步幅为 2 的卷积 | 82.0% |

最大的一次跃升立刻出现在第一行，而且网络里的任何一层都没有改动。与 :numref:`sec_training_recipes` 相呼应，只升级训练配方，就把原封不动的 ResNet-50 提高了 2.7 个百分点。从 2015 年的 ResNet-50 到 ConvNeXt，总增益是 5.9 个点；按这一次序，其中 2.7 个点来自训练，3.2 个点来自架构。这说明，拿一个现代 Transformer 去对阵采用 2015 年配方的 ResNet，是把配方和架构混为一谈了。

### 宏观设计（Macro Design）

接下来的两行重塑网络的宏观结构。Swin-T 把块按 $1{:}1{:}3{:}1$ 的比例分进四个阶段，把深度集中在阶段 3：那里的特征图（feature map）更紧凑，计算也更便宜；把 ResNet-50 的 $(3, 4, 6, 3)$ 布局改成 $(3, 3, 9, 3)$，增加 0.6 个点。接下来是茎。ResNet 以一个有重叠的 $7 \times 7$、步幅为 2 的卷积开头，再接最大池化（max-pooling），从而做四倍下采样；视觉 Transformer 则把图像切成互不重叠的图像块，并用一个共享的线性层（linear layer）投影（projection）每一个图像块——这在代数上等同于一个不重叠的 $4 \times 4$、步幅为 4 的卷积（:numref:`sec_padding`）。换上这种*切块*茎，准确率保持在 79.5%，同时像 Transformer 一样，每个 $4 \times 4$ 图像块给出一个词元（token）向量。

### 逐通道卷积与倒置瓶颈（Depthwise Convolutions and the Inverted Bottleneck）

Transformer 块把计算干净地分成两步：注意力在*空间位置之间*混合信息，多层感知机则在每个位置上*跨通道*混合信息。正如 :numref:`sec_depthwise_separable` 所示，卷积网络可以做完全相同的分解：*逐通道*卷积在每个通道内部跨空间混合，一乘一卷积（1×1 convolution）则在每个像素（pixel）上跨通道混合。把 ResNet 瓶颈（bottleneck）里稠密（dense）的 $3 \times 3$ 层换成逐通道卷积，计算量削减到足以把阶段 1 从 64 个通道加宽到 96 个（与 Swin-T 一致），准确率跃至 80.5%。

一旦空间卷积是逐通道的而不是稠密的，它的代价就随宽度线性增长，而不再随宽度二次增长，于是在滤波之前先压缩通道的理由就不复存在。因此 ConvNeXt 采用 MobileNetV2 的*倒置瓶颈*（:numref:`sec_efficient_cnns`），保持一条较窄的残差流（residual stream），并在块内扩张 $4\times$（与 Transformer 多层感知机相同的 $1\times \to 4\times \to 1\times$ 几何），把准确率轻轻推到 80.6%。

空间滤波既然已经变轻，卷积核的尺寸也就容易加大。先把逐通道卷积移到块的最前面，使它作用在 $c$ 个通道上而不是 $4c$ 个，准确率下降 0.7 个点（降到 79.9%，这是路线图上唯一的一次下降）；再把它的卷积核从 $3 \times 3$ 扩大到 $7 \times 7$，立刻把这 0.7 个点补回来。一个 $7 \times 7$ 滤波器（filter）与三层堆叠的 $3 \times 3$ 有相同的感受野（receptive field）（:numref:`sec_padding`）。既然两者覆盖同一个窗口，为什么单个大卷积核会有帮助？堆叠对窗口的覆盖并不均匀：从中心像素通向输出的路径，远多于从边缘像素出发的路径，因此堆叠的*有效*感受野大致呈高斯（Gaussian）形，而且比名义上的感受野小得多 :cite:`Luo.Li.Urtasun.ea.2016`。单个 $7 \times 7$ 卷积核可以在一层之内，给窗口里的每个位置它所学到的任意权重（weight）。回到 VGG（:numref:`sec_vgg`），稠密的 $7 \times 7$ 卷积核贵得难以承受（$k^2 c_\textrm{i} c_\textrm{o}$）；对逐通道卷积核（$k^2 c$）而言，从 $3 \times 3$ 增到 $7 \times 7$ 只是把块计算量中很小的一部分放大 $49/9 \approx 5$ 倍。准确率恰好在 $7 \times 7$ 处饱和，与 Swin 局部注意力的窗口大小分毫不差。

### 微观设计（Micro Design）

最后一组改动打磨块内部的各个层。把 ReLU 换成 *GELU* :cite:`Hendrycks.Gimpel.2016`，也就是 Transformer 所偏爱的平滑激活，这一步本身并不改变准确率（仍是 80.6%）。真正让准确率发生变化的，是削减激活与归一化的*个数*。经典的 ResNet 瓶颈在三次卷积之后各放一个归一化和一个激活，而 Transformer 块只在多层感知机内部使用一次激活，归一化也更少。去掉三个 GELU 里的两个，只保留两个 $1 \times 1$ 层之间的那一个，准确率跃升 0.7 个点，这是表上微观设计最大的一笔增益。（为什么去掉两个非线性（nonlinearity）会提高准确率，至今仍没有一条清晰的理论证明；最好把它看作一条干净的经验发现。）把三次归一化减到一次，增加 0.1 个点；再把剩下的那一次从批量归一化换成逐位置、跨通道的*层归一化*（:numref:`subsec_layer-normalization-in-bn`），又增加 0.1 个点（81.5%）。:numref:`fig_resnet_vs_convnext_block` 把原来的 ResNet 瓶颈与由此得到的 ConvNeXt 块放在一起比较（其中包括下面要说的、可学习的逐通道层缩放（layer scale）$\boldsymbol{\gamma}$）。

![路线图把 ResNet-50 的瓶颈块变成的那个 ConvNeXt 块。三次归一化和三次激活各剩一次；先压缩、再处理、再扩张的瓶颈，变成由 $7 \times 7$ 逐通道卷积领头的倒置瓶颈，可学习的逐通道层缩放 $\boldsymbol{\gamma}$ 在相加之前乘上这条分支。](../img/arch-resnet-vs-convnext-block.svg)
:label:`fig_resnet_vs_convnext_block`

最后，ResNet 在每个阶段开头的块里用步幅为 2 的卷积做下采样，Swin 则在阶段之间插入专门的图像块合并（patch merging）层。采用单独的下采样层（阶段之间先做层归一化，再接 $2 \times 2$、步幅为 2 的卷积；茎之后、线性头（linear head）之前也做归一化，以便稳定训练），路线图在 82.0% 处完成。:numref:`fig_convnext` 画出组装好的 ConvNeXt-T 主干（backbone），在经典的茎—主体（body）—头布局里堆叠块数 $(3, 3, 9, 3)$、宽度 $(96, 192, 384, 768)$（:numref:`sec_googlenet`）。

![ConvNeXt-T。切块茎取代了卷积加池化；块数为 3、3、9、3 的各个阶段，由单独的层归一化加 $2 \times 2$、步幅为 2 的下采样层衔接；主体中任何地方都没有池化。](../img/arch-convnext.svg)
:label:`fig_convnext`

在匹配的计算量下，ConvNeXt-T 超过了 Swin-T，而且没有使用任何一层注意力。由此得到的结论并不是卷积天生优于注意力，而是 2021 年的准确率差距来自训练配方和架构设计的整洁，并不只来自注意力；在匹配的调参下，两种范式随规模扩大时的表现大体相当。

## 实现（Implementation）

现代化路线图拆掉的层比加进来的多，因此 ConvNeXt 块实现起来异常干净。

### ConvNeXt 块（The ConvNeXt Block）

每个块依次做 $7 \times 7$ 逐通道卷积、逐位置的层归一化、$1 \times 1$ 扩张（$c \to 4c$）、GELU 和 $1 \times 1$ 投影（$4c \to c$），然后加上残差输入。论文里还有两件稳定训练的手段与这个块相伴。*层缩放* :cite:`touvron2021cait` 把残差分支（residual branch）乘上一个可学习的逐通道向量 $\boldsymbol{\gamma}$，初始化为 $10^{-6}$（与批量归一化的缩放不是一回事），使每个块一开始都几乎是恒等映射（identity），深层优化从而平稳起步。层缩放对使用层归一化的块所起的作用，正如把残差分支最后一个批量归一化的缩放初始化为零，对 ResNet 所起的作用（:numref:`subsec_residual-blks`）。*随机深度*在训练时经由 `d2l.drop_path` 随机丢掉整条残差分支（:numref:`sec_training_recipes`）。

层归一化在每个空间位置上对通道向量做运算。因此在通道在后（channels-last）的张量（tensor） `(batch, height, width, channels)` 里，它就是对最后一轴做的标准 `LayerNorm`，而两个 $1 \times 1$ 卷积就是同一轴上的普通线性层。沿用 :citet:`liu2022convnet`，我们把全部卷积权重和线性权重从 $\mathcal{N}(0, 0.02^2)$ 初始化（initialization），偏置（bias）为零。

:begin_tab:`mxnet`
图像按通道在前（channels-first）存放，因此这个块沿 `axis=1` 做归一化，并把 $1 \times 1$ 卷积仍保留为卷积。
:end_tab:

:begin_tab:`pytorch`
图像按通道在前存放，因此 `LayerNorm2d` 先换成通道在后以便归一化，再换回来；这个块在它的两个线性层两侧做同样的换轴。
:end_tab:

:begin_tab:`tensorflow, jax`
图像按通道在后存放，因此这个块直接使用库里的层归一化和稠密层。
:end_tab:

```{.python .input #convnext-block}
%%tab mxnet
def gelu(X):  # MXNet's GPU GELU gradient is NaN at 0, smolix/mxnet#103
    return 0.5 * X * (1 + npx.erf(X / math.sqrt(2)))

def layer_norm():  # Over the channel axis of an NCHW tensor
    return nn.LayerNorm(axis=1, epsilon=1e-6)

class ConvNeXtBlock(nn.HybridBlock):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6,
                 norm=layer_norm):
        super().__init__()
        self.dwconv = nn.Conv2D(dim, kernel_size=7, padding=3, groups=dim)
        self.norm = norm()
        self.pwconv1 = nn.Conv2D(4 * dim, kernel_size=1)
        self.pwconv2 = nn.Conv2D(dim, kernel_size=1)
        self.gamma = gluon.Parameter('gamma', shape=(1, dim, 1, 1),
                                     init=init.Constant(layer_scale))
        self.drop_prob = drop_prob

    def forward(self, X):
        Y = self.pwconv2(gelu(self.pwconv1(self.norm(self.dwconv(X)))))
        return X + d2l.drop_path(self.gamma.data() * Y, self.drop_prob)
```

```{.python .input #convnext-block}
%%tab pytorch
class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channel axis of an NCHW tensor."""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__(num_channels, eps=eps)

    def forward(self, X):
        return super().forward(X.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class ConvNeXtBlock(nn.Module):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6,
                 norm=LayerNorm2d):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3,
                                groups=dim)
        self.norm = norm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # 1x1 conv in channels-last
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))
        self.drop_prob = drop_prob

    def forward(self, X):
        Y = self.norm(self.dwconv(X)).permute(0, 2, 3, 1)  # to channels-last
        Y = self.pwconv2(F.gelu(self.pwconv1(Y)))
        Y = (self.gamma * Y).permute(0, 3, 1, 2)  # back to channels-first
        return X + d2l.drop_path(Y, self.drop_prob, self.training)
```

```{.python .input #convnext-block}
%%tab tensorflow
def normal_002():  # Keras needs a fresh initializer object per layer
    return tf.keras.initializers.RandomNormal(stddev=0.02)

def layer_norm():
    return tf.keras.layers.LayerNormalization(epsilon=1e-6)

class ConvNeXtBlock(tf.keras.layers.Layer):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6,
                 norm=layer_norm):
        super().__init__()
        self.dwconv = tf.keras.layers.DepthwiseConv2D(
            kernel_size=7, padding='same',
            depthwise_initializer=normal_002())
        self.norm = norm()
        self.pwconv1 = tf.keras.layers.Dense(
            4 * dim, kernel_initializer=normal_002())
        self.pwconv2 = tf.keras.layers.Dense(
            dim, kernel_initializer=normal_002())
        self.gamma = self.add_weight(
            shape=(dim,),
            initializer=tf.keras.initializers.Constant(layer_scale))
        self.drop_prob = drop_prob

    def call(self, X, training=False):
        Y = self.norm(self.dwconv(X), training=training)
        Y = self.pwconv2(tf.keras.activations.gelu(self.pwconv1(Y)))
        return X + d2l.drop_path(self.gamma * Y, self.drop_prob, training)
```

```{.python .input #convnext-block}
%%tab jax
def layer_norm(dim, rngs):
    return nnx.LayerNorm(dim, epsilon=1e-6, rngs=rngs)

class ConvNeXtBlock(nnx.Module):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6, norm=layer_norm,
                 rngs=None):
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        w_init = nnx.initializers.normal(0.02)
        self.dwconv = nnx.Conv(dim, dim, kernel_size=(7, 7), padding='same',
                               feature_group_count=dim, kernel_init=w_init,
                               rngs=rngs)
        self.norm = norm(dim, rngs)
        self.pwconv1 = nnx.Linear(dim, 4 * dim, kernel_init=w_init,
                                  rngs=rngs)
        self.pwconv2 = nnx.Linear(4 * dim, dim, kernel_init=w_init,
                                  rngs=rngs)
        self.gamma = nnx.Param(layer_scale * jnp.ones(dim))
        self.drop_prob, self.rngs = drop_prob, rngs
        self.deterministic = False

    def set_view(self, *, deterministic):
        self.deterministic = deterministic

    def __call__(self, X):
        Y = self.norm(self.dwconv(X))
        Y = self.pwconv2(nnx.gelu(self.pwconv1(Y), approximate=False))
        return X + d2l.drop_path(self.rngs.dropout(), self.gamma * Y,
                                 self.drop_prob, not self.deterministic)
```

### 完整的网络（The Full Network）

和 VGG 一样（:numref:`sec_vgg`），完整的架构在一组 `(depth, channels)` 阶段规格上迭代：以切块茎加层归一化开头，在阶段之间插入专门的下采样层，主体里任何地方都不做空间池化。随机深度的丢弃概率从第一个块的 0 线性升到最后一个块的 `drop_path_max`。对 Fashion-MNIST，我们采用紧凑的 *ConvNeXt-atto* 配置，宽度为 $(40, 80, 160, 320)$，阶段深度为 $(2, 2, 6, 2)$，并且像 ConvNeXt-T 一样让第三阶段最深。把 `norm` 暴露为参数、把 `stem` 写成方法，下面的消融里替换它们就毫不费事。

```{.python .input #convnext-model}
%%tab mxnet
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1,
                 norm=layer_norm):
        super().__init__()
        self.save_hyperparameters()
        depths = [d for d, c in arch]
        rates = mnp.linspace(0, drop_path_max, sum(depths)).tolist()
        self.net = nn.HybridSequential()
        self.net.add(*self.stem(arch[0][1], norm))
        b = 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                self.net.add(norm(), nn.Conv2D(c, kernel_size=2, strides=2))
            for _ in range(depth):
                self.net.add(ConvNeXtBlock(c, rates[b], norm=norm))
                b += 1
        self.net.add(nn.GlobalAvgPool2D(), norm(), nn.Flatten(),
                     nn.Dense(num_classes))
        self.net.initialize(init.Normal(0.02))

    def stem(self, c, norm):  # Patchify: a 4x4 convolution with stride 4
        return [nn.Conv2D(c, kernel_size=4, strides=4), norm()]
```

```{.python .input #convnext-model}
%%tab pytorch
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1,
                 norm=LayerNorm2d):
        super().__init__()
        self.save_hyperparameters()
        depths = [d for d, c in arch]
        rates = torch.linspace(0, drop_path_max, sum(depths)).tolist()
        layers = self.stem(arch[0][1], norm)
        c_prev, b = arch[0][1], 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                layers += [norm(c_prev),
                           nn.Conv2d(c_prev, c, kernel_size=2, stride=2)]
            for _ in range(depth):
                layers.append(ConvNeXtBlock(c, rates[b], norm=norm))
                b += 1
            c_prev = c
        layers += [nn.AdaptiveAvgPool2d((1, 1)), norm(c_prev), nn.Flatten(),
                   nn.Linear(c_prev, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(self.weight_init)

    def stem(self, c, norm):  # Patchify: a 4x4 convolution with stride 4
        return [nn.Conv2d(1, c, kernel_size=4, stride=4), norm(c)]

    def weight_init(self, module):
        if type(module) in (nn.Conv2d, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
```

```{.python .input #convnext-model}
%%tab tensorflow
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1,
                 norm=layer_norm):
        super().__init__()
        self.save_hyperparameters()
        depths = [d for d, c in arch]
        rates = tf.linspace(0.0, drop_path_max, sum(depths)).numpy().tolist()
        self.net = tf.keras.models.Sequential(self.stem(arch[0][1], norm))
        b = 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                self.net.add(norm())
                self.net.add(tf.keras.layers.Conv2D(
                    c, kernel_size=2, strides=2,
                    kernel_initializer=normal_002()))
            for _ in range(depth):
                self.net.add(ConvNeXtBlock(c, rates[b], norm=norm))
                b += 1
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(norm())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=normal_002()))

    def stem(self, c, norm):  # Patchify: a 4x4 convolution with stride 4
        return [tf.keras.layers.Conv2D(c, kernel_size=4, strides=4,
                                       kernel_initializer=normal_002()),
                norm()]
```

```{.python .input #convnext-model}
%%tab jax
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1, norm=layer_norm,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key(),
                         mixup=d2l.get_key()) if rngs is None else rngs)
        self.rngs = rngs
        w_init = nnx.initializers.normal(0.02)
        depths = [d for d, c in arch]
        rates = jnp.linspace(0, drop_path_max, sum(depths)).tolist()
        layers = self.stem(arch[0][1], norm, rngs)
        c_prev, b = arch[0][1], 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                layers += [norm(c_prev, rngs),
                           nnx.Conv(c_prev, c, kernel_size=(2, 2),
                                    strides=(2, 2), kernel_init=w_init,
                                    rngs=rngs)]
            for _ in range(depth):
                layers.append(ConvNeXtBlock(c, rates[b], norm=norm, rngs=rngs))
                b += 1
            c_prev = c
        layers += [global_avg_pool, norm(c_prev, rngs),
                   nnx.Linear(c_prev, num_classes, kernel_init=w_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def stem(self, c, norm, rngs):  # Patchify: a 4x4 convolution, stride 4
        return [nnx.Conv(1, c, kernel_size=(4, 4), strides=(4, 4),
                         kernel_init=nnx.initializers.normal(0.02),
                         rngs=rngs),
                norm(c, rngs)]

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

在 $64 \times 64$ 的 Fashion-MNIST 输入上，切块茎产生 $16 \times 16$ 的网格，三个下采样层再把分辨率（resolution）依次降到 $8 \times 8$、$4 \times 4$ 和 $2 \times 2$，然后才是全局平均池化（global average pooling）。下面核对输出形状，并清点可训练参数。

```{.python .input #convnext-params}
%%tab mxnet
model = ConvNeXt()
assert model(mnp.random.normal(size=(1, 1, 64, 64))).shape == (1, 10)
d2l.num_params(model)
```

```{.python .input #convnext-params}
%%tab pytorch
model = ConvNeXt()
assert model(torch.randn(1, 1, 64, 64)).shape == (1, 10)
d2l.num_params(model)
```

```{.python .input #convnext-params}
%%tab tensorflow
model = ConvNeXt()
assert model(tf.random.normal((1, 64, 64, 1))).shape == (1, 10)
d2l.num_params(model)
```

```{.python .input #convnext-params}
%%tab jax
model = ConvNeXt()
assert model(jnp.zeros((1, 64, 64, 1))).shape == (1, 10)
d2l.num_params(model)
```

我们的 ConvNeXt-atto 模型（model）恰好有 3,376,450 个参数，大约是 ResNet-18 那 11.2 百万个参数的三分之一（:numref:`sec_resnet`）。宽度或卷积核大小只要配错，这个精确数字就会立刻改变，因此参数量能够对上，对任何重新实现都是一次可靠的健全性检查（sanity check）。

## 在 Fashion-MNIST 上的小型路线图（A Small Roadmap on Fashion-MNIST）

:numref:`tab_convnext_roadmap` 里的每一项选择，都是在 130 万张 $224 \times 224$ 的 ImageNet 照片上验证的。同样的架构决定，能不能搬到小小的 $64 \times 64$ 灰度（grayscale）服装上？为了弄清楚，我们做一张自己的、紧凑的累积路线图：起点是一个参数量匹配的对照，也就是把基础宽度从 64 收窄到 35 个通道的 ResNet-18（3.35M 个参数），再以三个累积步骤施加 ConvNeXt 的改动。每个模型都在完整的 Fashion-MNIST 上、用来自 :numref:`sec_training_recipes` 的紧凑现代配方训练 20 轮（带解耦权重衰减（weight decay）的 AdamW、10% 的线性预热（linear warmup）加余弦衰减（cosine decay）、标签平滑和 Mixup；:numref:`chap_optimization` 详细讲 AdamW）。为了把架构本身干净地分离出来，我们把 ConvNeXt 的随机深度比率设为 0，于是两族模型共享完全相同的正则化（regularization）。

把训练过程包装成 `ModernRecipe` 混入类（mixin），路线图上的每个模型就继承完全相同的优化器（optimizer）、学习率调度（schedule）和混合后的训练步，同时验证时的损失（loss）仍是普通的交叉熵（cross-entropy）。

```{.python .input #convnext-recipe}
%%tab mxnet
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = self.num_steps // 10
        schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts
            t - 1, self.num_steps, warmup)  # updates from 1
        return gluon.Trainer(self.collect_params(), 'adamw', {
            'learning_rate': None, 'lr_scheduler': schedule, 'wd': 0.05,
            'epsilon': 1e-8})

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        n, label_smoothing = Y_hat.shape[1], 0.1
        smooth = lambda y: ((1 - label_smoothing) * npx.one_hot(y, n)
                            + label_smoothing / n)
        loss = gluon.loss.SoftmaxCrossEntropyLoss(sparse_label=False)
        return (lam * loss(Y_hat, smooth(y_a))
                + (1 - lam) * loss(Y_hat, smooth(y_b))).mean()

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=layer_norm):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
        # Compile into one graph here, not in ConvNeXt: a hybridized net with
        # its own Parameter breaks after a CPU run (smolix/mxnet#104)
        self.net.hybridize()
```

```{.python .input #convnext-recipe}
%%tab pytorch
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        optim = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                  weight_decay=0.05)
        warmup = self.num_steps // 10
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))
        return optim, schedule  # The Trainer steps it after every minibatch

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        loss = lambda y: F.cross_entropy(Y_hat, y, label_smoothing=0.1)
        return lam * loss(y_a) + (1 - lam) * loss(y_b)

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=LayerNorm2d):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
```

```{.python .input #convnext-recipe}
%%tab tensorflow
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = self.num_steps // 10
        schedule = lambda: self.lr * d2l.cosine_warmup(
            optim.iterations, self.num_steps, warmup)
        optim = tf.keras.optimizers.AdamW(schedule, weight_decay=0.05,
                                          epsilon=1e-8)
        return optim

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(*batch, alpha=0.2)
        Y_hat = self(X, training=True)
        loss = tf.keras.losses.CategoricalCrossentropy(
            from_logits=True, label_smoothing=0.1)
        one_hot = lambda y: tf.one_hot(y, Y_hat.shape[1])
        return (lam * loss(one_hot(y_a), Y_hat)
                + (1 - lam) * loss(one_hot(y_b), Y_hat))

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=layer_norm):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
```

```{.python .input #convnext-recipe}
%%tab jax
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = self.num_steps // 10
        schedule = lambda t: self.lr * d2l.cosine_warmup(t, self.num_steps,
                                                         warmup)
        return optax.adamw(schedule, weight_decay=0.05)

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(self.rngs.mixup(), *batch, alpha=0.2)
        Y_hat = self(X)
        smooth = lambda y: optax.smooth_labels(
            jax.nn.one_hot(y, Y_hat.shape[1]), 0.1)
        loss = lambda y: optax.softmax_cross_entropy(Y_hat, smooth(y)).mean()
        return lam * loss(y_a) + (1 - lam) * loss(y_b)

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=layer_norm):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
```

我们的基线（baseline） `CompactResNet18` 在 ResNet 标准的 $7 \times 7$、步幅为 2 的茎和最大池化之后，按宽度 35、70、140 和 280 堆叠 `d2l.Residual` 残差块（residual block）（:numref:`sec_resnet`）。

```{.python .input #convnext-recipe-2}
%%tab mxnet
class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(base, kernel_size=7, strides=2, padding=3,
                               use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'),
                     nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
        self.net.hybridize()
```

```{.python .input #convnext-recipe-2}
%%tab pytorch
class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.LazyConv2d(base, kernel_size=7, stride=2, padding=3,
                                bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU(),
                  nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(c, use_1x1conv=down,
                                           strides=2 if down else 1))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Conv2d, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

```{.python .input #convnext-recipe-2}
%%tab tensorflow
def he_init():  # He initialization; Keras needs one instance per layer
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(base, kernel_size=7, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.ZeroPadding2D(1),  # Inputs are >= 0 after ReLU
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))
```

```{.python .input #convnext-recipe-2}
%%tab jax
class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), mixup=d2l.get_key())
                if rngs is None else rngs)
        self.rngs = rngs
        w_init = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        layers = [nnx.Conv(1, base, (7, 7), strides=(2, 2), padding=3,
                           use_bias=False, kernel_init=w_init, rngs=rngs),
                  nnx.BatchNorm(base, momentum=0.9, use_fast_variance=False,
                                rngs=rngs), nnx.relu, max_pool]
        c_prev = base
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(
                    c, use_1x1conv=down, strides=(2, 2) if down else (1, 1),
                    in_channels=c_prev, rngs=rngs))
                c_prev = c
        layers += [global_avg_pool,
                   nnx.Linear(c_prev, num_classes, kernel_init=w_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

def max_pool(X):  # 3x3 windows, stride 2, padding 1
    return nnx.max_pool(X, (3, 3), (2, 2), padding=((1, 1), (1, 1)))
```

我们按架构部位，把论文中的改动收成干净的三步：(1) 用 ConvNeXt 的 $7 \times 7$ 倒置瓶颈、$(2, 2, 6, 2)$ 的阶段配比、单个 GELU 与单次归一化、层缩放和单独的下采样，替换 ResNet 的块与阶段，同时保留 ResNet 的茎和批量归一化（覆盖 :numref:`tab_convnext_roadmap` 的八行）；(2) 把批量归一化换成层归一化；(3) 用 $4 \times 4$ 的切块茎替换 ResNet 的茎，得到完整的 ConvNeXt。（尽管原论文更早换掉了茎，最终架构与这些改动的次序无关；即便如此，各步单独归因的点数仍可能略有差别。）在 `ResNetStemConvNeXt` 里覆盖 `stem`，并切换 `norm`，四个模型就都得以干净地实现。

```{.python .input #convnext-roadmap-1}
%%tab mxnet
class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm):  # 7x7 convolution with stride 2, max-pooling
        return [nn.Conv2D(c, kernel_size=7, strides=2, padding=3), norm(),
                nn.Activation('relu'),
                nn.MaxPool2D(pool_size=3, strides=2, padding=1)]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=nn.BatchNorm)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

```{.python .input #convnext-roadmap-1}
%%tab pytorch
class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm):  # 7x7 convolution with stride 2, max-pooling
        return [nn.Conv2d(1, c, kernel_size=7, stride=2, padding=3), norm(c),
                nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=nn.BatchNorm2d)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

```{.python .input #convnext-roadmap-1}
%%tab tensorflow
def batch_norm():  # Decay 0.9 and epsilon 1e-5, as in the ResNet
    return tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)

class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm):  # 7x7 convolution with stride 2, max-pooling
        return [tf.keras.layers.ZeroPadding2D(3),  # Pad every side
                tf.keras.layers.Conv2D(c, kernel_size=7, strides=2,
                                       kernel_initializer=normal_002()),
                norm(), tf.keras.layers.Activation('relu'),
                tf.keras.layers.ZeroPadding2D(1),  # Inputs >= 0 after ReLU
                tf.keras.layers.MaxPool2D(pool_size=3, strides=2)]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=batch_norm)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

```{.python .input #convnext-roadmap-1}
%%tab jax
def batch_norm(dim, rngs):  # Decay 0.9 and a two-pass variance, as in ResNet
    return nnx.BatchNorm(dim, momentum=0.9, use_fast_variance=False,
                         rngs=rngs)

class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm, rngs):  # 7x7 convolution, stride 2, max-pooling
        return [nnx.Conv(1, c, kernel_size=(7, 7), strides=(2, 2), padding=3,
                         kernel_init=nnx.initializers.normal(0.02),
                         rngs=rngs),
                norm(c, rngs), nnx.relu, max_pool]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=batch_norm)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

按顺序训练全部四个模型，并记下它们的参数量和最终验证准确率。

```{.python .input #convnext-train}
%%tab mxnet, pytorch, jax
data = d2l.FashionMNIST(batch_size=128, resize=(64, 64))
num_steps = 20 * len(data.train_dataloader())
results = {}
for name, make_model in roadmap.items():
    model = make_model(num_steps)
    trainer = d2l.Trainer(max_epochs=20, num_gpus=1)
    trainer.board.display = False  # Four runs; we tabulate the results
    trainer.fit(model, data)
    results[name] = (d2l.num_params(model), trainer.history['val_acc'][-1])
```

```{.python .input #convnext-train}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=128, resize=(64, 64))
num_steps = 20 * len(data.train_dataloader())
results = {}
for name, make_model in roadmap.items():
    trainer = d2l.Trainer(max_epochs=20)
    trainer.board.display = False  # Four runs; we tabulate the results
    with d2l.try_gpu():
        model = make_model(num_steps)
        trainer.fit(model, data)
    results[name] = (d2l.num_params(model), trainer.history['val_acc'][-1])
```

现在遍历 `results`，显示 `roadmap` 上每一步的参数量，以及 20 轮之后的验证准确率。

```{.python .input #convnext-eval}
for name, (params, accuracy) in results.items():
    print(f'{name:34s} {params:>9,} parameters, '
          f'validation accuracy {accuracy:.3f}')
```

:我们在 Fashion-MNIST 上的路线图，与论文的路线图并列。最后一列是现代配方在 $64 \times 64$ 上训练 20 轮之后的验证准确率，按重复运行所能稳定到的精度做了舍入；论文那一列，是把每一步所覆盖的 :numref:`tab_convnext_roadmap` 各行在 ImageNet top-1 上的增益加总。
:label:`tab_convnext_local`

| 步骤 | 论文中的行 | ImageNet 上的增益 | 参数 | 验证准确率 |
|:--|:--|--:|--:|--:|
| 紧凑的 ResNet-18 | （采用现代配方的 ResNet-50） | | 3.35M | ≈ 94% |
| ConvNeXt 的块与阶段，BN | 从阶段配比一直到更少的归一化，以及单独的下采样 | +3.0 | 3.38M | ≈ 94% |
| BN $\to$ LN | BN $\to$ LN | +0.1 | 3.38M | ≈ 94% |
| 切块茎（我们的 ConvNeXt） | 切块茎 | +0.1 | 3.38M | ≈ 92% |

:numref:`tab_convnext_local` 的结果点明了，哪些东西能迁移到 $64 \times 64$ 的 Fashion-MNIST，哪些不能。保留 ResNet 那个有重叠的茎，再配上 ConvNeXt 现代化之后的块、阶段配比和层归一化，就与我们参数量匹配的 `CompactResNet18` 打成平手（约 94%，每张图像的乘加大约在 43--46M 以内）。大约 2 个点、一直降到约 92% 的全部跌幅，都来自在 $224 \times 224$ 的 ImageNet 上呈中性的那唯一的一步：不重叠的 $4 \times 4$、步幅为 4 的切块茎。它用一次线性投影就直接跳到粗糙的 $16 \times 16$ 网格。在 ImageNet 分辨率上调好的架构选择，不会盲目地迁移到低分辨率的域（domain）；累积消融会立刻指出该调整哪一个部分。

## 限度与未解问题（Limits and Open Problems）

ConvNeXt 表明，在配方匹配的条件下，纯卷积网络在有监督分类（supervised classification）里可以比得上层次化的视觉 Transformer；仍有两条活跃的前沿：

1. **掩码自监督预训练（masked self-supervised pretraining）：** 像掩码自编码器（masked autoencoder, MAE） :cite:`he2022masked` 那样随机丢掉图像块，对一串图像块词元来说很自然，而稠密的滑动卷积会渗进被掩掉的空洞。*ConvNeXt V2* :cite:`woo2023convnextv2` 用稀疏卷积（sparse convolution）和全局响应归一化（Global Response Normalization, GRN）补上这道缺口（练习 :exref:`ex_convnext-global-response-normalization`）。
2. **全局上下文（global context）：** 即便 $7 \times 7$ 的逐通道滤波器仍是局部的，超大的逐通道卷积核 :cite:`ding2022replknet`、可变形卷积（deformable convolution），以及卷积与注意力的混合堆叠，在前沿规模上如何比较，仍然是开放的。

## 小结

从标准的 ResNet-50 出发，ConvNeXt 一次施加一项受 Swin 启发的升级：300 轮的现代配方（+2.7 个点）、$1{:}1{:}3{:}1$ 的阶段配比、$4 \times 4$ 步幅为 4 的切块茎、由 $7 \times 7$ 逐通道卷积领头的 $4\times$ 倒置瓶颈、每个块一次 GELU 和一次层归一化、层缩放，以及单独的 $2 \times 2$、步幅为 2 的下采样层。这些改动合在一起，在不使用注意力的情况下于 ImageNet 上达到 82.0%。在 $64 \times 64$ 的 Fashion-MNIST 上，ConvNeXt 的主体和层归一化与参数量匹配的 ResNet-18 相当（约 94%），而粗糙的 $4 \times 4$ 切块茎大约要付出 2 个点。

## 练习

1. **逐通道挪位与卷积核放大的算术。** 在 :numref:`tab_convnext_roadmap` 里、紧挨在「大卷积核」那一行之前，每个块用 $1 \times 1$ 卷积把 $c$ 扩张到 $4c$，用 $3 \times 3$ 逐通道卷积对这 $4c$ 个通道做滤波，再用第二个 $1 \times 1$ 卷积把 $4c$ 投影回 $c$。「大卷积核」这一步先把逐通道卷积移到块的*最前面*（于是它作用在 $c$ 个通道上，而不是 $4c$ 个），再把卷积核放大到 $7 \times 7$。
    1. 计算逐通道层在每个空间像素上的乘加：挪位之前（在 $4c$ 上做 $3 \times 3$）、挪位之后（在 $c$ 上做 $3 \times 3$），以及在 $c$ 上放大到 $7 \times 7$ 之后。把这一净变化，与*就地*把 $4c$ 个通道上的卷积核放大到 $7 \times 7$ 所要付出的代价相比较。
    1. 在 $c = 96$ 和 $c = 384$ 时，$7 \times 7$ 逐通道卷积占整个 `ConvNeXtBlock` 每个像素乘加（$49c + 8c^2$）的多大比例？

1. **ConvNeXt 里的参数待在哪里。**
    1. 对本书这一节的 `ConvNeXt` 模型（$3{,}376{,}450$ 个参数），计算以下各部分参数的精确比例：(i) $7 \times 7$ 逐通道卷积，(ii) $1 \times 1$ 的扩张层与投影层，(iii) 块内的归一化向量与层缩放向量，(iv) 下采样层，(v) 茎与头。
    1. 把一个 `ConvNeXtBlock` 和一个两层的 `Residual` 块（:numref:`sec_resnet`，没有 $1 \times 1$ 捷径（shortcut））的参数量写成宽度 $c$ 的函数。当 $c$ 很大时，`ConvNeXtBlock` 在参数上更省的渐近倍数是多少，这个倍数来自哪一项设计？

1. [code] **层缩放与随机深度。** 在 :numref:`tab_convnext_local` 的路线图配方下，分别用层缩放初始化 $\gamma_0 = 10^{-6}$（默认）、$\gamma_0 = 1$，以及完全去掉层缩放，训练 `ConvNeXt`，并比较它们的训练曲线。$10^{-6}$ 的层缩放和随机深度（:numref:`sec_training_recipes`）都会让深层网络在训练开始时等效地更浅：对照每种机制如何起作用、在训练的哪一段生效，以及它会不会改变评估时的网络。

1. [code] **全局响应归一化（ConvNeXt V2）。** ConvNeXt V2 :cite:`woo2023convnextv2` 去掉层缩放，并在每个块内部、紧接 GELU 之后插入全局响应归一化。对有 $C$ 个通道的特征图 $\mathbf{X}$，令 $g_c = \|\mathbf{X}_c\|_2$ 为通道 $c$ 的空间 $\ell_2$ 范数（norm），$\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$。GRN 用可学习的仿射（affine）变换和残差，按相对响应重缩放每个通道：
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   其中 $\epsilon = 10^{-6}$，$\boldsymbol{\gamma}, \boldsymbol{\beta}$ 初始化为零，使 GRN 一开始是恒等映射。用几行代码实现 GRN，把它放进 `ConvNeXtBlock` 以取代层缩放，并在 :numref:`tab_convnext_local` 的路线图配方下比较验证准确率。
   :exlabel:`ex_convnext-global-response-normalization`

1. [code] **逐通道卷积核大小的扫描。** ● 在 :numref:`tab_convnext_local` 的配方下，用 $3 \times 3$、$7 \times 7$ 和 $11 \times 11$ 的逐通道卷积核（填充（padding）分别为 1、3 和 5）训练 `ConvNeXt`，并比较参数量、乘加、每轮的墙钟时间（wall-clock time）和验证准确率。为什么每轮的墙钟时间从 $7 \times 7$ 到 $11 \times 11$ 的增长，比总乘加次数所暗示的要快得多？

1. [code] **架构与配方的 2×2 消融。** ● :numref:`tab_convnext_local` 的第一行和最后一行，比较的是现代 AdamW/Mixup/标签平滑配方下的 `CompactResNet18` 和 `ModernConvNeXt`。把两种架构都放到 :numref:`sec_training_recipes` 的配方 A 下训练（动量（momentum）随机梯度下降（stochastic gradient descent, SGD）、阶梯衰减（step decay）、不用 Mixup 也不做标签平滑，并重新调节峰值学习率（learning rate）），把这个 $2 \times 2$ 的消融方阵补全。现代训练配方对两种架构的提升是否一样大？

[讨论](https://d2l.discourse.group/t/36762)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.7]{.kicker}

ConvNeXt：逐步现代化一个 ResNet<br>**对照消融对上 Swin-T · $7\times 7$ 逐通道 + $4\times$ 倒置瓶颈 · 单次 GELU/层归一化 · 切块茎的陷阱**
:::
:::

::: {.slide title="2021 年的自注意力是否让卷积网络过时？（Did Self-Attention Make Convnets Obsolete in 2021?）"}
[动机与 Swin-T 的挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **2021 年 Swin-T 的挑战：** Swin-T（$4.5\textrm{G}$ 次乘加）的 ImageNet top-1 达到 **$81.3\%$**，2015 年的 ResNet-50 是 **$76.1\%$**。
- **混杂的变量：** Swin-T 还改了 300 轮的 AdamW 配方、阶段配比、茎、瓶颈的几何，以及归一化方式。
- **ConvNeXt（Liu 等人，2022）：** 逐步现代化 ResNet-50，在*一层注意力都没有*的情况下达到 **$82.0\%$**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-resnet-vs-swin-gap
:::
:::
:::

::: {.slide title="ConvNeXt 的十一步现代化路线图（The Eleven-Step ConvNeXt Modernization Roadmap）"}
[ImageNet 上的累积消融]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 步——300 轮的现代配方（+2.7%）：** 把原封不动的 ResNet-50 从 $76.1\% \to 78.8\%$（占总增益的 46%）。
- **第 2–6 步——宏观与 $7 \times 7$ 倒置瓶颈（+1.8%）：** $(3,3,9,3)$ 的阶段、$4 \times 4_{s4}$ 的切块茎、位于 $4\times$ 倒置瓶颈最前面的逐通道 $7 \times 7$（$80.6\%$）。
- **第 7–11 步——微观整洁（+1.4%）：** 1 次 GELU、1 次层归一化、层缩放，以及单独的 $2 \times 2_{s2}$ 下采样（**$82.0\%$**）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-convnext-waterfall
:::
:::
:::

::: {.slide title="宏观设计：配方、1:1:3:1 的阶段与切块茎（Macro Design: Recipe, 1:1:3:1 Stages & Patchify Stem）"}
[第 1–3 步：宏观结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶段配比 $(3,4,6,3) \to (3,3,9,3)$（+0.6%）：** 把 50% 的块集中在阶段 3（分辨率 $14 \times 14$）。
- **切块茎（在 $224^2$ 上 +0.1%）：** 用一个不重叠的 $4 \times 4$、步幅为 4 的卷积，取代有重叠的 $7 \times 7_{s2}$ 加最大池化（与视觉 Transformer 的图像块嵌入相同，但对 $64 \times 64$ 的缩略图来说太粗）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-resnet-vs-patchify-stem
:::
:::
:::

::: {.slide title="块的几何：逐通道加 1×1，对应 Transformer（Block Geometry: Depthwise + 1×1 Mirrors Transformers）"}
[第 4–6 步：分解与 7×7 卷积核]{.kicker}

::: {.cols .vc}
::: {.col}
- **把逐通道卷积移到最前面：** 把 $\textrm{DWConv}_{7\times 7}$ 放在 $c \to 4c$ 扩张*之前*，滤波的是 $c$ 个通道而不是 $4c$ 个（每个像素 $49c$ 对 $196c$ 次乘加）。
- **大空间卷积核只占块乘加的 $<6\%$：** 每个像素的块计算量是 $49c + 8c^2$；在 $c=96$ 时，$7 \times 7$ 空间滤波器只占块乘加的 **$6.0\%$**（$c=384$ 时为 $1.6\%$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-convnext-block-reorder
:::
:::
:::

::: {.slide title="微观设计：为什么更少的激活和归一化会赢（Micro Design: Why Fewer Activations and Norms Win）"}
[第 7–11 步：块的整洁]{.kicker}

把 ResNet-50 的瓶颈与得到的 ConvNeXt 块对照，可以看出：拆掉多余的激活和归一化，把准确率提高了 $+1.4$ 个点：

::: {.cols .vc}
::: {.col}
- **每个块一次 GELU（$+0.7\%$）：** 经典 ResNet 在每次卷积之后都放 ReLU（每块 3 次）。只在两个 $1\times 1$ 层之间保留*一次* GELU（正如 Transformer 的多层感知机），这是路线图上微观设计最大的一跳。
- **每个块一次层归一化（$+0.2\%$）：** 在 $7\times 7$ 逐通道卷积之后，只保留一次逐像素的通道 `LayerNorm`。
- **层缩放 $\boldsymbol{\gamma} \in \mathbb{R}^c$（初始化 $10^{-6}$）：** 在相加之前乘上残差分支，使深层的块从接近恒等映射处起步。
:::

::: {.col .fig}
![](../img/arch-resnet-vs-convnext-block.svg){.nostretch width=84%}
:::
:::
:::

::: {.slide title="单独的下采样层与完整的 ConvNeXt-T（Separate Downsampling Layers and the Full ConvNeXt-T）"}
[完整主干的拓扑]{.kicker}

ResNet 在每个阶段的第一个残差块*内部*用步幅为 2 的卷积做下采样，ConvNeXt 则把专门的 $\textrm{LayerNorm} + 2\times 2\text{ stride-2 conv}$ 图像块合并层放在阶段*之间*（$+0.5\%$）：

::: {.cols .vc}
::: {.col}
- **主体里没有池化：** 下采样完全由不重叠的步幅 4（$4\times 4$ 茎）和步幅 2（阶段之间的 $2\times 2$）卷积承担。
- **用来稳住训练的归一化：** 在每次 $2\times 2$、步幅为 2 的下采样卷积之前、在茎之后、在全局平均池化之后加上 `LayerNorm`，以免空间词元合并时激活尺度出现尖峰。
- **最终的 ImageNet 成绩：** **82.0%**（调好的指数移动平均（exponential moving average, EMA）下为 82.1%），在相同的浮点运算次数、更高的吞吐（throughput）下超过 Swin-T 的 81.3%。
:::

::: {.col .fig}
![](../img/arch-convnext.svg){.nostretch width=60%}
:::
:::
:::

::: {.slide title="实现 ConvNeXt 块（Implementing the ConvNeXt Block）"}
[代码实现]{.kicker}

::: {.cols .vc}
::: {.col}
@convnext-block
:::

::: {.col .fig}
@fig:ch07-mcnn-convnext-block-dataflow
:::
:::
:::

::: {.slide title="组装完整的 ConvNeXt 类（Assembling the Full ConvNeXt Class）"}
[主干的实现]{.kicker}

`ConvNeXt` 在阶段之间下采样，并让路径丢弃率在各个块上线性上升：

@convnext-model
:::

::: {.slide title="核对 ConvNeXt-Atto 的形状与参数量（Verifying ConvNeXt-Atto Shapes and Parameter Count）"}
[健全性检查：3,376,450 个参数]{.kicker}

::: {.cols .vc}
::: {.col}
@convnext-params

- **紧凑的 Atto 金字塔（pyramid）：** 深度 $(2, 2, 6, 2)$、宽度 $(40, 80, 160, 320)$，合计 $3.38\textrm{M}$ 个参数（ResNet-18 的 $1/3$）。
:::

::: {.col .fig}
@fig:ch07-mcnn-convnext-atto-pyramid
:::
:::
:::

::: {.slide title="为公平消融而共享的 ModernRecipe 混入类（The Shared ModernRecipe Mixin for Fair Ablation）"}
[受控的训练规程]{.kicker}

`ModernRecipe` 为路线图的每一步固定优化器和正则化：

@convnext-recipe
:::

::: {.slide title="在 64×64 的 Fashion-MNIST 上做受控的三步消融（Controlled Three-Step Ablation on 64×64 Fashion-MNIST）"}
[局部的现代化路线图]{.kicker}

`ModernRecipe` 固定之后，三步把参数量匹配的 `CompactResNet18` 变成 `ConvNeXt`：

@convnext-roadmap-1
:::

::: {.slide title="ImageNet 的设计选择何时伤害小图像任务（When ImageNet Design Choices Hurt Small-Image Tasks）"}
[消融结果与分辨率陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
@!convnext-eval

- **主体加层归一化在 $\approx 94.0\%$ 打成平手：** 保留有重叠的茎时，与 `CompactResNet18` 相当。
- **切块陷阱（$\approx -2$ 个点）：** 不重叠的 $4 \times 4_{s4}$ 茎在 $64 \times 64$ 的缩略图上太粗。
:::

::: {.col .fig}
@fig:ch07-mcnn-local-ablation-steps
:::
:::
:::

::: {.slide title="前沿：掩码预训练与全局响应归一化（Frontiers: Masked Pretraining & Global Response Norm）"}
[ConvNeXt V2 与未解问题]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon}\mathbf{X}_c + \beta_c + \mathbf{X}_c$$

- **稀疏的掩码自编码器预训练：** 子流形稀疏卷积（submanifold sparse convolution）防止被掩掉的零值向外渗。
- **全局响应归一化：** 把通道的 L2 范数 $g_c = \|\mathbf{X}_c\|_2$ 相对层内均值 $\bar{g}$ 做归一化，以免通道死亡或坍缩。
:::

::: {.col .fig}
@fig:ch07-mcnn-convnextv2-grn
:::
:::
:::

::: {.slide title="概念检查：块的浮点运算、参数与层缩放（Concept Check: Block FLOPs, Parameters & Layer Scale）"}
[概念检查]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 块的乘加拆分（$c=96$）：** $7 \times 7$ 逐通道花费 $49c = 4{,}704$ 次乘加/像素（**只占 6.0%**），两个 $1 \times 1$ 层则是 $8c^2 = 73{,}728$。
- **2. 为什么把逐通道卷积移到前面：** 滤波 $c$ 个通道而不是 $4c$ 个，省下 $4\times$（$49c$ 对 $196c$）。
- **3. 层缩放与路径丢弃（DropPath）：** 层缩放（$\gamma_0 = 10^{-6}$）是评估时仍然保留的确定性乘数；路径丢弃是随机门，评估时关掉（$b \equiv 1$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-layerscale-vs-droppath
:::
:::
:::

::: {.slide title="小结：ConvNeXt 的要点（Summary: Key Takeaways from ConvNeXt）"}
[小结]{.kicker}

| 设计维度 | 经典 ResNet-50（2015） | 现代化的 ConvNeXt-T（2022） | ImageNet 上的影响与原则 |
|:--|:--|:--|:--|
| **训练配方** | 90 轮，SGD + 阶梯衰减，裁剪/翻转 | 300 轮，AdamW，Mixup/CutMix，标签平滑，EMA | **$+2.7\%$**（$76.1\% \to 78.8\%$）；将近一半的视觉 Transformer 差距来自这里 |
| **阶段配比与茎** | $(3, 4, 6, 3)$ 个阶段；$7\times 7_{s2}$ + 最大池化 | $(3, 3, 9, 3)$ 个阶段；$4\times 4_{s4}$ 切块卷积 | 在 $224^2$ 的 ImageNet 上 **$+0.7\%$**（但 $4\times 4_{s4}$ 在 $64^2$ 的缩略图上损失 $\approx 2\%$） |
| **空间混合与通道混合** | $4\times$ 压缩瓶颈内部的稠密 $3\times 3$ | 最前面的 $7\times 7$ 逐通道卷积 + $4\times$ 倒置瓶颈 | **$+1.1\%$**；在 $c=96$ 时，$49c$ 的逐通道代价大约是块的 $49c + 8c^2$ 次乘加的 $\approx 6\%$ |
| **激活与归一化** | 每块 3 个 ReLU 和 3 个批量归一化 | 每块 **1 次 GELU** 和 **1 次逐像素层归一化** | **$+0.9\%$**；每块去掉 2 个非线性，单独就给出 $+0.7\%$ |
| **下采样与缩放** | 阶段第 1 块内部的步幅 2 卷积 | 单独的 $\textrm{LN} + 2\times 2_{s2}$ 卷积；层缩放 $\boldsymbol{\gamma}=10^{-6}$ | **$+0.5\%$**（达到 **$82.0\%$**，相对 Swin-T 的 $81.3\%$，且没有注意力） |
:::

