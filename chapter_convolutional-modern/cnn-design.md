```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 卷积神经网络设计空间（Convolutional Network Design Spaces）
:label:`sec_cnn-design`

本章里我们搭建的网络，大多数是手工设计的：每一个阶段（stage）只固定一小套结构上的超参数（hyperparameter），也就是要堆多少个块（block）、每个阶段发出多少个通道（channel），以及采用哪一种块的拓扑（topology）。这些数字从哪来？有没有一般的原则在支配它们？回头看我们这些模型（model），能得到的指引少得惊人：ResNet-18 每个阶段用 $(2, 2, 2, 2)$ 个块，ResNet-50 用 $(3, 4, 6, 3)$，ConvNeXt-T 用 $(3, 3, 9, 3)$——后一个借自 Swin，而且只验证过一次。更糟的是，这些参数（parameter）彼此扣得很紧：计算预算（compute budget）一旦固定，把一个阶段加深，就迫使它变窄；分组卷积（grouped convolution）则能省出计算量，用来把通道加宽。穷举搜索无从谈起。四个阶段、每个阶段四个数，即便每个数只有两种取法，也会得到 $2^{16} = 65{,}536$ 个互不相同的网络，每一个都要单独做一次训练（training）。即便蛮力真挖出一个胜出的网络，单个点估计（point estimate）也说不出*是哪些*设计选择起了作用，更说不出怎样把它们改到一份新的计算预算上，或换到一种新的构建块上。

*神经架构搜索*（neural architecture search, NAS） :cite:`zoph2016neural,liu2018darts` 产出了 EfficientNet（:numref:`sec_efficient_cnns`）。它把挑选单个模型这件事自动化了，然而和手工设计一样，返回的是一个单点解（point solution），而不是可复用的科学规则。:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 走了根本不同的一条路：比较整个*设计空间*（design space），也就是由同一套模板（template）和一小套约束（constraint）生成的网络群体（population）。从设计空间里采样（sampling）网络，做短暂的训练，再检查一条拟议的约束会不会改善整个群体的*错误率分布*（error distribution），他们由此提炼出简单、可推广的设计规则，这些规则定义了 *RegNet* 家族。下面我们实现他们的 AnyNet 模板，走过他们的 ImageNet 群体证据（每个设计空间 500 个模型），在两个小小的 Fashion-MNIST 群体上亲自检验最强的那条规则，并让一个紧凑的 RegNet 与 ResNet-18 正面比较。

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #cnn-design-designing-convolutional-network-architectures}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## AnyNet 设计空间（The AnyNet Design Space）
:label:`subsec_the-anynet-design-space`

纵观本章，现代的卷积网络（convnet）收敛到了 :numref:`sec_googlenet` 引入的三段式模板：茎（stem）–主体（body）–头（head）。茎用一次或少数几次卷积（convolution）处理原始像素（pixel），并且通常立刻下采样（downsampling）；主体承担绝大部分计算，靠的是一串阶段，每个阶段在固定的分辨率（resolution）上重复同一个块，并在每个阶段的边界把空间尺寸减半、把通道加宽；头则经由全局平均池化（global average pooling）和一个线性层（linear layer），把最后的特征张量（feature tensor）映射成类别（class）logit。ResNet 的四个阶段在输入分辨率的 $1/4$、$1/8$、$1/16$ 和 $1/32$ 处发出特征——一座多尺度金字塔（multi-scale pyramid），它一直延续到 ConvNeXt，很大程度上是因为下游的目标检测器（object detector）和分割头（segmentation head）会同时取用全部四个尺度（:numref:`sec_multiscale-object-detection`）。

### 手工设计网络的阶段参数（Stage Parameters of Hand-Designed Networks）

:numref:`tab_hand_designed_stages` 把本章四座里程碑式的架构（architecture）并排放在一起。注意：每一行的通道宽度（width）都干净地逐阶段翻倍，阶段深度（depth）却看不出明显的规则。

:四个手工设计网络的阶段深度与宽度（ImageNet 版本）。
:label:`tab_hand_designed_stages`

| 网络 | 每阶段的块数 | 每阶段的输出通道 | 块 |
|:--|:--|:--|:--|
| ResNet-18（:numref:`sec_resnet`） | 2, 2, 2, 2 | 64, 128, 256, 512 | 两个 $3 \times 3$ 卷积 |
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | $1 \times 1$、$3 \times 3$、$1 \times 1$ 瓶颈（bottleneck） |
| ResNeXt-50（:numref:`subsec_resnext`） | 3, 4, 6, 3 | 256, 512, 1024, 2048 | 含 32 个组（group）的瓶颈 |
| ConvNeXt-T（:numref:`sec_convnext`） | 3, 3, 9, 3 | 96, 192, 384, 768 | $7 \times 7$ 逐通道卷积（depthwise convolution）、倒置瓶颈（inverted bottleneck） |

:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 的 *AnyNet* 设计空间锁住这套宏观模板，同时让阶段的超参数保持自由（:numref:`fig_anynet_full`）。它的茎是单个步幅（stride）为 2 的 $3 \times 3$ 卷积，发出 $c_0 = 32$ 个通道，随后是批量归一化（batch normalization）和修正线性单元（rectified linear unit, ReLU）。在 ImageNet 上它读 RGB 图像，在 Fashion-MNIST 上读单个灰度（grayscale）通道。它的主体有四个阶段。阶段 $i$ 堆叠 $d_i$ 个 ResNeXt 块（:numref:`fig_resnext_block`）：一个 $1 \times 1$ 卷积把 $c_i$ 个通道投影（projection）到 $c_i / b_i$，一个分组的 $3 \times 3$ 卷积处理每组 $g_i$ 个通道，第二个 $1 \times 1$ 卷积把通道数恢复为 $c_i$；每一次卷积之后都做批量归一化，并有一条残差捷径（residual shortcut）。（注意论文的记号：$b_i$ 是*瓶颈比*（bottleneck ratio），所以 :numref:`subsec_resnext` 里记作 $b$ 的瓶颈宽度，在这里是 $c_i / b_i$。）每个阶段的第一块用步幅 2 把空间分辨率减半，并用一个步幅为 2 的 $1 \times 1$ 卷积来投影这条捷径。全局平均池化和一个线性分类器（classifier）构成头。

![AnyNet 设计空间：一个茎、一个由四个阶段组成的主体，以及一个头。阶段 $\mathit{i}$ 把一个 ResNeXt 块重复 $\mathit{d_i}$ 次；每个阶段的第一块把分辨率减半。标注给出 $\mathit{r} \times \mathit{r}$ 输入经过每一部分之后的通道数和分辨率；头输出 $\mathit{n}$ 个类别得分。每个阶段可以自由选择的是深度 $\mathit{d_i}$、宽度 $\mathit{c_i}$、组宽（group width）$\mathit{g_i}$ 和瓶颈比 $\mathit{b_i}$。](../img/arch-anynet.svg)
:label:`fig_anynet_full`

因此每个阶段有四个自由度（degree of freedom）：深度 $d_i$、输出宽度 $c_i$、瓶颈比 $b_i \geq 1$，以及*组宽* $g_i$（每组的通道数；不要把它和 :numref:`subsec_resnext` 里的*组数*（group count）$g$ 搞混，后者仍是 `d2l.ResNeXtBlock` 里参数 `groups` 的含义）。四个阶段合起来，这 16 个自由的数——深度采样到 16，宽度以 8 为一步采样到 1024，瓶颈比取 $\{1, 2, 4\}$，组宽取不超过 32 的二的幂——张成大约 $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ 个候选架构：无法枚举，随机采样却轻而易举。在 $224 \times 224$ 的 ImageNet 输入上，茎和四个阶段一共做五次空间减半，最后停在 $224 / 2^5 = 7 \times 7$。

### 实现 AnyNet（Implementing AnyNet）

要在代码里探索这个空间，我们做一个通用的 `AnyNet` 构造器，由阶段的元组（tuple）驱动，先从它那三层的茎写起。

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab mxnet
class AnyNet(d2l.Classifier):
    def stem(self, num_channels):
        net = nn.HybridSequential()
        net.add(nn.Conv2D(num_channels, kernel_size=3, padding=1, strides=2,
                          use_bias=False),
                nn.BatchNorm(), nn.Activation('relu'))
        return net
```

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab pytorch
class AnyNet(d2l.Classifier):
    def stem(self, num_channels):
        return nn.Sequential(
            nn.LazyConv2d(num_channels, kernel_size=3, stride=2, padding=1,
                          bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU())
```

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab tensorflow
def he_init():  # He initialization; Keras needs one instance per layer
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

class AnyNet(d2l.Classifier):
    def stem(self, num_channels):
        return tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(1),  # Pad every side
            tf.keras.layers.Conv2D(num_channels, kernel_size=3, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu')])
```

```{.python .input #cnn-design-the-anynet-design-space-1}
%%tab jax
he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')

class AnyNet(d2l.Classifier):
    def __init__(self, arch, stem_channels, lr=0.1, num_classes=10,
                 in_channels=1, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = self.create_net(in_channels, rngs)

    def stem(self, in_channels, num_channels, rngs):
        return nnx.Sequential(
            nnx.Conv(in_channels, num_channels, kernel_size=(3, 3),
                     strides=(2, 2), padding=(1, 1), use_bias=False,
                     kernel_init=he, rngs=rngs),
            nnx.BatchNorm(num_channels, momentum=0.9,
                          use_fast_variance=False, rngs=rngs), nnx.relu)
```

每个阶段堆叠 `depth` 个 `d2l.ResNeXtBlock`（:numref:`subsec_resnext`），参数是输出宽度 $c_i$、组数，以及 `bot_mul` $= 1/b_i$（于是组宽等于 $(c_i/b_i)/\text{groups}$）；步幅 2 只加在开头那一块上。

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab mxnet
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul):
    net = nn.HybridSequential()
    for i in range(depth):
        if i == 0:
            net.add(d2l.ResNeXtBlock(
                num_channels, groups, bot_mul, use_1x1conv=True, strides=2))
        else:
            net.add(d2l.ResNeXtBlock(
                num_channels, groups, bot_mul))
    return net
```

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab pytorch
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul):
    blk = []
    for i in range(depth):
        if i == 0:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                use_1x1conv=True, strides=2))
        else:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul))
    return nn.Sequential(*blk)
```

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab tensorflow
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul):
    net = tf.keras.models.Sequential()
    for i in range(depth):
        if i == 0:
            net.add(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                use_1x1conv=True, strides=2))
        else:
            net.add(d2l.ResNeXtBlock(num_channels, groups, bot_mul))
    return net
```

```{.python .input #cnn-design-the-anynet-design-space-2}
%%tab jax
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul, in_channels, rngs):
    blk = []
    for i in range(depth):
        if i == 0:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                use_1x1conv=True, strides=(2, 2), in_channels=in_channels,
                rngs=rngs))
        else:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                                        in_channels=num_channels, rngs=rngs))
    return nnx.Sequential(*blk)
```

把茎、`arch` 中每个 `(depth, num_channels, groups, bot_mul)` 条目对应的一个阶段，以及做全局池化的头组装起来，`AnyNet` 就完整了。和 :numref:`sec_resnet` 一样，全部卷积权重（weight）与线性权重都用 He 初始化（He initialization）（:numref:`subsec_he_init`），卷积在批量归一化之前不加偏置（bias）。

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab mxnet
@d2l.add_to_class(AnyNet)
def __init__(self, arch, stem_channels, lr=0.1, num_classes=10):
    super(AnyNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.HybridSequential()
    self.net.add(self.stem(stem_channels))
    for s in arch:
        self.net.add(self.stage(*s))
    self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
    self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab pytorch
@d2l.add_to_class(AnyNet)
def __init__(self, arch, stem_channels, lr=0.1, num_classes=10):
    super(AnyNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.Sequential(self.stem(stem_channels))
    for i, s in enumerate(arch):
        self.net.add_module(f'stage{i+1}', self.stage(*s))
    self.net.add_module('head', nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        nn.LazyLinear(num_classes)))

@d2l.add_to_class(AnyNet)
def weight_init(self, module):
    # The Trainer calls this after the first minibatch fixed the shapes
    if type(module) in (nn.Linear, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab tensorflow
@d2l.add_to_class(AnyNet)
def __init__(self, arch, stem_channels, lr=0.1, num_classes=10):
    super(AnyNet, self).__init__()
    self.save_hyperparameters()
    self.net = tf.keras.models.Sequential([self.stem(stem_channels)])
    for s in arch:
        self.net.add(self.stage(*s))
    self.net.add(tf.keras.models.Sequential([
        tf.keras.layers.GlobalAvgPool2D(),
        tf.keras.layers.Dense(num_classes, kernel_initializer=he_init())]))
```

```{.python .input #cnn-design-the-anynet-design-space-3}
%%tab jax
@d2l.add_to_class(AnyNet)
def create_net(self, in_channels, rngs):
    layers = [self.stem(in_channels, self.stem_channels, rngs)]
    stage_channels = self.stem_channels
    for s in self.arch:
        layers.append(self.stage(*s, stage_channels, rngs))
        stage_channels = s[1]
    layers.append(nnx.Sequential(
        global_avg_pool,
        nnx.Linear(stage_channels, self.num_classes, kernel_init=he,
                   rngs=rngs)))
    return nnx.Sequential(*layers)

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

因为设计空间里每一个采样出来的模型，都必须在完全相同的训练方案（training protocol）下接受评判，我们把优化器（optimizer）直接配在 `AnyNet` 上——与 :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 所用的方案一致（也与 :numref:`sec_training_recipes` 里的配方 A（Recipe A）一致）：动量（momentum）为 0.9 的随机梯度下降（stochastic gradient descent, SGD）（:numref:`sec_efficient_cnns`，:numref:`chap_optimization`）、耦合权重衰减（coupled weight decay）（:numref:`sec_weight_decay`），以及本章统一的 `d2l.cosine_warmup` 调度（schedule）（:numref:`sec_alexnet`：在 `num_steps` 的前 10% 预热（warmup）到 `lr`，再沿半个余弦衰减到零）。论文对 100 轮（epoch）的 ImageNet 把权重衰减设为 $5 \times 10^{-5}$；我们更短的 Fashion-MNIST 训练用 $10^{-3}$。这个值是为 `RegNetX32`（:numref:`subsec_regnet`）调得最好的，用在 `ResNet18` 上同样好。

```{.python .input #cnn-design-training-1}
%%tab mxnet
@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    warmup = self.num_steps // 10
    schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts
        t - 1, self.num_steps, warmup)  # updates from 1
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule,
        'momentum': 0.9, 'wd': 1e-3})  # wd: weight decay in the gradient
```

```{.python .input #cnn-design-training-1}
%%tab pytorch
@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9,
                            weight_decay=1e-3)  # Decay added to the gradient
    warmup = self.num_steps // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))
    return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #cnn-design-training-1}
%%tab tensorflow
class CoupledSGD(tf.keras.optimizers.SGD):
    """SGD that adds weight decay to the gradient (L2 regularization)."""
    def __init__(self, weight_decay, **kwargs):
        super().__init__(**kwargs)
        self.l2 = weight_decay

    def apply_gradients(self, grads_and_vars):
        return super().apply_gradients(
            [(g + self.l2 * v, v) for g, v in grads_and_vars])

@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    warmup = self.num_steps // 10
    schedule = lambda: self.lr * d2l.cosine_warmup(
        optim.iterations, self.num_steps, warmup)
    optim = CoupledSGD(1e-3, learning_rate=schedule, momentum=0.9)
    return optim
```

```{.python .input #cnn-design-training-1}
%%tab jax
@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    warmup = self.num_steps // 10
    schedule = lambda t: self.lr * d2l.cosine_warmup(
        t, self.num_steps, warmup)
    return optax.chain(optax.add_decayed_weights(1e-3),  # In the gradient
                       optax.sgd(schedule, momentum=0.9))
```

:begin_tab:`tensorflow`
Keras 优化器的 `weight_decay` 参数直接缩小权重，位置在动量缓冲区（buffer）之外。`CoupledSGD` 则像 :numref:`sec_training_recipes` 里那样，把衰减加到梯度（gradient）上。
:end_tab:

## 比较设计空间（Comparing Design Spaces）
:label:`subsec_design_space_distributions`

怎样比较两个庞大的设计空间，而始终不必找出其中任何一个里单独最好的那一个架构？:citet:`radosavovic2019network` 依赖四条工作假设（working assumption），好让一组规模适中、只经过短暂训练的模型样本，能够忠实地代表整个空间：

1. **好的原则大量存在。** 许多满足合理设计规则的网络都表现好（干草堆里好针不少），因此在架构上优化一个*分布*（distribution）是有意义的。
1. **短程排序可以迁移（transfer）。** 短暂训练之后的验证准确率（validation accuracy），与最终收敛（convergence）时的准确率相关得很好（因此论文里可以用 10 轮的 ImageNet，下面可以用 1 轮的 Fashion-MNIST）。
1. **小规模上的发现可以外推（extrapolate）。** 在低计算预算下发现的规则，放大到大模型时仍然成立（最后在规模上做了核验）。
1. **设计因素大致解耦（decouple）。** 单独的结构约束可以逐一评估，而不会有严重的隐藏交互。

这四条假设没有一条有先验（a priori）的保证（第二条和第三条尤其强），下面的练习在小规模上直接检验它们。

接受这些假设之后，我们从一个空间抽取 $n$ 个随机网络，各自短暂训练，记下它们的验证错误率 $e_1, \ldots, e_n$。*经验累积分布函数*（cumulative distribution function, CDF）给出，在每一个错误率阈值（threshold）$e$ 处，错误率至多为 $e$ 的采样模型所占的比例：

$$\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \leq e).$$
:eqlabel:`eq_edf`

一条 CDF 曲线升得越高、越靠左，这个空间里准确的网络就越丰富。当一个空间的 CDF 处处位于另一个之上，从第一个空间随机抽出的模型，就以更高的概率胜过任意一个错误率阈值——即便两个空间里那个单一最好的模型碰巧是同一个。

从这个角度看，:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 在每个空间、约 4 亿次乘加（multiply-add）（400 MFLOPs，即四亿次浮点运算（FLOP））处采样 500 个网络，各自在 ImageNet 上训练 10 轮，并把得到的 CDF 画在 :numref:`fig_regnet-fig` 里，从不受约束的 AnyNetX$_A$ 空间出发，一次收紧一条规则。四个阶段共享同一个瓶颈比 $b$（AnyNetX$_B$），然后再共享同一个组宽 $g$（AnyNetX$_C$），错误率分布原封不动（平均错误率约 49%）——这本身就是一大收获：16 个自由超参数去掉 6 个，准确率却没有损失。真正戏剧性的突破来自约束*阶段宽度*：要求宽度非递减（$c_{i+1} \geq c_i$），把群体的平均错误率整整削掉六个点，到约 43%；宽度不变或变窄，则把平均错误率恶化到 56% 和 63%。要求深度非递减（$d_{i+1} \geq d_i$）再削去半个点，深度不变或变浅则落在后面。

![设计空间的错误率 CDF，复现自 :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`：每个空间采样 500 个网络，各自在 ImageNet 上、以约 4 亿次乘加训练 10 轮。图例给出最小的和平均的 top-1 错误率，单位是百分比；$w_i$ 是论文里宽度 $c_i$ 所用的符号。上图：所有阶段共用一个瓶颈比（AnyNetX$_B$），对照完全不共用（AnyNetX$_A$），然后再把组宽也共用起来（AnyNetX$_C$）。下图：宽度跨阶段递增、保持相等，或递减；然后在宽度递增的那个空间（AnyNetX$_D$）里，深度做同样的三种变化。](../img/regnet-fig.png)
:label:`fig_regnet-fig`

经验规则取决于数据集（dataset）、计算预算和块的类型，因此把完全一样的群体方法用到 Fashion-MNIST 上、只看最强的那一条规则，是有教益的：宽度递增，对照宽度递减。我们用 32 通道的茎和 ResNeXt 块（$b = 1$，组宽 16）定义两个两阶段的空间，抽取阶段深度 $d_i \in \{1, \ldots, 8\}$ 和宽度 $c_i \in \{16, 32, \ldots, 256\}$，一个空间要求 $c_1 < c_2$，另一个要求 $c_1 > c_2$。和论文里一样，我们把茎、每一个块，以及全部投影捷径（projection shortcut）上的乘加加总，用来配平计算预算（:numref:`sec_alexnet`）。

```{.python .input #cnn-design-comparing-design-spaces-1}
def mult_adds(arch, r, stem_channels=32, group_width=16, num_classes=10):
    """Multiply-adds of an AnyNet with k = 1 for one r x r image; arch holds
    (depth, width) for each stage."""
    r //= 2  # The stem halves the resolution
    total, c_in = r * r * 9 * stem_channels, stem_channels  # Grayscale input
    for d, c in arch:
        total += r * r * c_in * c  # First 1 x 1 convolution, before the stride
        r //= 2
        total += r * r * c_in * c  # 1 x 1 convolution of the shortcut
        total += r * r * c * c * (2 * d - 1)  # The other 1 x 1 convolutions
        total += r * r * 9 * group_width * c * d  # Grouped 3 x 3 convolutions
        c_in = c
    return total + c_in * num_classes  # Linear head
```

要抽一个候选模型，我们采样两个深度和两个不相同的宽度，按该空间的约束给宽度排序，只有乘加落在每张 $96 \times 96$ 图像 112M 这一预算的 20% 以内，才接受这次抽取（与 :numref:`subsec_regnet` 里要训练的 `RegNetX32` 相符）。

```{.python .input #cnn-design-comparing-design-spaces-2}
def sample_arch(rng, increasing, r=96, budget=112e6):
    """Depths and widths of two stages at about `budget` multiply-adds."""
    while True:
        depths = rng.integers(1, 9, size=2).tolist()
        widths = sorted(rng.choice(np.arange(16, 257, 16), 2, replace=False)
                        .tolist(), reverse=not increasing)
        arch = tuple(zip(depths, widths))
        if abs(mult_adds(arch, r) / budget - 1) <= 0.2:
            return arch

rng = np.random.default_rng()
for increasing in (True, False):
    arch = sample_arch(rng, increasing)
    print(arch, f'{mult_adds(arch, 96) / 1e6:.0f} million multiply-adds')
```

计算量配平之后，宽度递减的模型把通道用在分辨率高的早期特征图（feature map）上，到顶部再收窄。下面用 `AnyNet` 的优化器，把每个采样到的架构训练一轮（是 :numref:`subsec_regnet` 里完整训练的十分之一），并记下它的验证错误率。

```{.python .input #cnn-design-comparing-design-spaces-3}
%%tab mxnet, pytorch, jax
def population_errors(rng, increasing, data, n, num_epochs=1):
    """Validation errors of n networks sampled from one design space."""
    errors = []
    for _ in range(n):
        arch = sample_arch(rng, increasing)
        model = AnyNet(tuple((d, c, c // 16, 1) for d, c in arch), 32)
        model.num_steps = num_epochs * len(data.train_dataloader())
        trainer = d2l.Trainer(max_epochs=num_epochs, num_gpus=1)
        trainer.board.display = False  # We plot the errors ourselves
        trainer.fit(model, data)
        errors.append(1 - float(trainer.history['val_acc'][-1]))
    return np.array(errors)
```

```{.python .input #cnn-design-comparing-design-spaces-3}
%%tab tensorflow
def population_errors(rng, increasing, data, n, num_epochs=1):
    """Validation errors of n networks sampled from one design space."""
    errors = []
    for _ in range(n):
        arch = sample_arch(rng, increasing)
        trainer = d2l.Trainer(max_epochs=num_epochs)
        trainer.board.display = False  # We plot the errors ourselves
        with d2l.try_gpu():
            model = AnyNet(tuple((d, c, c // 16, 1) for d, c in arch), 32)
            model.num_steps = num_epochs * len(data.train_dataloader())
            trainer.fit(model, data)
        errors.append(1 - float(trainer.history['val_acc'][-1]))
    return np.array(errors)
```

每个空间抽取并训练 12 个模型（一共 24 次单轮训练）。

```{.python .input #cnn-design-comparing-design-spaces-4}
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
spaces = {'increasing widths': True, 'decreasing widths': False}
errors = {name: population_errors(rng, increasing, data, 12)
          for name, increasing in spaces.items()}
```

把经验 CDF :eqref:`eq_edf` 画出来，得到一个阶梯函数（step function）：它在每一个排好序的验证错误率处跳升 $1/n$。

```{.python .input #cnn-design-comparing-design-spaces-5}
def ecdf(e):
    """Corners of the step function of the empirical CDF of e."""
    e = np.sort(e)
    return np.repeat(e, 2), np.repeat(np.arange(len(e) + 1) / len(e), 2)[1:-1]

X, Y = zip(*(ecdf(e) for e in errors.values()))
d2l.plot(list(X), list(Y), xlabel='validation error',
         ylabel='fraction of networks', legend=list(errors),
         legend_loc='outside', figsize=(5, 2.5))
for name, e in errors.items():
    print(f'{name}: mean error {e.mean():.3f}, minimum {e.min():.3f}')
```

这里，两条 CDF 大体重叠：反复抽取之下，平均错误率在 12% 附近徘徊，相差不到一个百分点（通常略微偏向宽度递增的一边），而两个空间里最好的模型都落在 11% 左右。一条在 ImageNet 上值整整二十个百分点平均错误率的约束，到 Fashion-MNIST 上缩到不到一个百分点——小到每个空间 12 个样本无法干净地分开。这个发现既让人清醒，也把问题说清楚了：在一个容易的十类数据集上，几乎任何一个还算合理的卷积网络，单单训练一轮就能到约 88%，架构上的约束几乎没有余地把这些群体分开。设计规则从来不是普遍定律；它们的幅度，直接取决于发现它们的那个任务有多复杂。

## RegNet
:label:`subsec_regnet`

### 设计原则（Design Principles）

把 ImageNet 上留存下来的约束合到一起，就定义了紧凑的 AnyNetX$_E$ 设计空间：

* 所有阶段共享同一个瓶颈比 $b$；
* 所有阶段共享同一个组宽 $g$；
* 阶段宽度非递减，$c_{i} \leq c_{i+1}$；
* 阶段深度非递减，$d_{i} \leq d_{i+1}$。

再看 AnyNetX$_E$ 内部表现最好的那些网络，还会露出进一步的一个醒目模式。把块从底到顶依次编成 $j = 0, 1, \ldots$，最优的块宽度遵循一条简单的线性斜坡（linear ramp），

$$u_j = u_0 + a j,$$

由初始宽度 $u_0$ 和斜率（slope）$a > 0$ 来参数化。因为一个阶段内部的每个块共用一个宽度，RegNet 把每个 $u_j$ 量化（quantization）到一张几何网格（geometric grid）上，很像 :numref:`tab_hand_designed_stages` 里手工网络那种逐阶段翻倍的宽度：连续的块若落到同一个量化后的宽度，就归成一个阶段，形成干净的阶梯（staircase）。:numref:`fig_regnet_staircase` 画出某一个 RegNet 的阶梯，习题 :exref:`ex_cnn-design-quantized-widths` 请你再算另一个。令人惊讶的是，作者还发现 $b = 1$（内部完全没有瓶颈压缩）一贯地优于 ResNet-50 和 ResNeXt-50 那种 $b = 4$ 的瓶颈。把量化后的线性宽度与 $b = 1$ 合在一起，就定义了 *RegNetX* 家族，把 16 个任意的阶段数字塌缩成每个计算预算下仅仅几个可解释的参数。

![RegNetX-200MF 的量化线性宽度，这是一个有 13 个块的网络。线性斜坡 $u_j = u_0 + a j$ 上每个块的宽度（圆点）落到几何网格 $u_0, u_0 m, u_0 m^2, \ldots$（虚线）最近的一档，同一档上连续的块形成一个阶段。取 $u_0 = 24$、$a = 36.44$、$m = 2.49$，得到深度为 1、1、4、7 的四个阶段，宽度在舍入到 8 的倍数之后为 24、56、152 和 368 个通道。](../img/arch-regnet-staircase.svg)
:label:`fig_regnet_staircase`

### Fashion-MNIST 上的 RegNetX32（RegNetX32 on Fashion-MNIST）

现在我们来构造一个遵守这些规则、风格如同 RegNet 的紧凑网络，并把它与 ResNet-18 直接比较。上采样（upsampling）得到的 $96 \times 96$ Fashion-MNIST 图像，本来是 $28 \times 28$ 的缩略图（thumbnail）。若跑四个阶段（五次减半），最后的阶段会缩成细小的 $6 \times 6$ 和 $3 \times 3$ 网格；因此我们用两个阶段，分别在 $24 \times 24$ 和 $12 \times 12$ 上运算（习题 :exref:`ex_cnn-design-four-stages` 检验四个阶段）。在 32 通道的茎后面，我们手工选定递增的深度和宽度（阶段 1 为 $d_1 = 4$、$c_1 = 64$，阶段 2 为 $d_2 = 6$、$c_2 = 160$），再加上 $b = 1$ 和共享的组宽 $g = 16$（于是有 $64/16 = 4$ 个组和 $160/16 = 10$ 个组）。一次茎上的卷积、十个三层的块，再加一个线性分类器，一共 32 层，这就是 `RegNetX32`。

```{.python .input #cnn-design-regnet-1}
%%tab mxnet, pytorch, tensorflow
class RegNetX32(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        stem_channels, group_width, bot_mul = 32, 16, 1
        depths, channels = (4, 6), (64, 160)
        super().__init__(  # The number of groups is c_i / g
            tuple((d, c, c // group_width, bot_mul)
                  for d, c in zip(depths, channels)),
            stem_channels, lr, num_classes)
        self.num_steps = num_steps  # Length of the learning-rate schedule
```

```{.python .input #cnn-design-regnet-1}
%%tab jax
class RegNetX32(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None,
                 in_channels=1, rngs=None):
        stem_channels, group_width, bot_mul = 32, 16, 1
        depths, channels = (4, 6), (64, 160)
        super().__init__(  # The number of groups is c_i / g
            tuple((d, c, c // group_width, bot_mul)
                  for d, c in zip(depths, channels)),
            stem_channels, lr, num_classes, in_channels, rngs)
        self.num_steps = num_steps  # Length of the learning-rate schedule
```

查看 `layer_summary` 可以确认：随着通道数变多，空间分辨率干净地沿 $96 \to 48 \to 24 \to 12$ 逐级下降。

```{.python .input #cnn-design-regnet-2}
%%tab mxnet, pytorch
RegNetX32().layer_summary((1, 1, 96, 96))
```

```{.python .input #cnn-design-regnet-2}
%%tab tensorflow
RegNetX32().layer_summary((1, 96, 96, 1))
```

```{.python .input #cnn-design-regnet-2}
%%tab jax
RegNetX32().layer_summary((1, 96, 96, 1))
```

按 :numref:`sec_alexnet` 的办法合计算术量，`RegNetX32` 对每张 $96 \times 96$ 图像做 112M 次乘加——将近只有 ResNet-18 那 319M 次的三分之一。

我们用 `AnyNet` 的动量随机梯度下降优化器，以峰值学习率（learning rate）0.1（其中有一轮用于预热），批量（batch）大小取 128，在 $96 \times 96$ 的 Fashion-MNIST 上把 `RegNetX32` 训练 10 轮。

```{.python .input #cnn-design-training}
%%tab mxnet, pytorch, jax
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = RegNetX32(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

```{.python .input #cnn-design-training}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
trainer = d2l.Trainer(max_epochs=10)
with d2l.try_gpu():
    model = RegNetX32(lr=0.1, num_steps=10 * len(data.train_dataloader()))
    trainer.fit(model, data)
```

10 轮训练跑完之后，我们调用 `d2l.num_params(model)`，一并报告 `RegNetX32` 的参数总数，以及它最终的验证准确率 `trainer.history["val_acc"][-1]`。

```{.python .input #cnn-design-training-2}
print(f'{d2l.num_params(model):,} parameters, validation accuracy '
      f'{trainer.history["val_acc"][-1]:.3f}')
```

为了让比较严格受控，我们在完全相同的 `AnyNet` 优化器下训练 ResNet-18。ResNet-18 用的是同一套茎–主体–头结构，因此我们直接子类化（subclass）`AnyNet`，并用 `d2l.Residual`（:numref:`sec_resnet`）覆盖 `stem` 和 `stage`，每个阶段传入 `(depth, width, stride)`。

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab mxnet
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes)
        self.num_steps = num_steps

    def stem(self, num_channels):
        net = nn.HybridSequential()
        net.add(nn.Conv2D(num_channels, kernel_size=7, strides=2, padding=3,
                          use_bias=False),
                nn.BatchNorm(), nn.Activation('relu'),
                nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        return net

    def stage(self, depth, num_channels, stride):
        net = nn.HybridSequential()
        net.add(d2l.Residual(num_channels, use_1x1conv=stride > 1,
                             strides=stride))
        for _ in range(depth - 1):
            net.add(d2l.Residual(num_channels))
        return net
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab pytorch
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes)
        self.num_steps = num_steps

    def stem(self, num_channels):
        return nn.Sequential(
            nn.LazyConv2d(num_channels, kernel_size=7, stride=2, padding=3,
                          bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    def stage(self, depth, num_channels, stride):
        blk = [d2l.Residual(num_channels, use_1x1conv=stride > 1,
                            strides=stride)]
        blk += [d2l.Residual(num_channels) for _ in range(depth - 1)]
        return nn.Sequential(*blk)
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab tensorflow
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes)
        self.num_steps = num_steps

    def stem(self, num_channels):
        return tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(num_channels, kernel_size=7, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.ZeroPadding2D(1),  # Zeros are safe after a ReLU
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])

    def stage(self, depth, num_channels, stride):
        net = tf.keras.models.Sequential()
        net.add(d2l.Residual(num_channels, use_1x1conv=stride > 1,
                             strides=stride))
        for _ in range(depth - 1):
            net.add(d2l.Residual(num_channels))
        return net
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-1}
%%tab jax
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None,
                 in_channels=1, rngs=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes, in_channels, rngs)
        self.num_steps = num_steps

    def stem(self, in_channels, num_channels, rngs):
        return nnx.Sequential(
            nnx.Conv(in_channels, num_channels, kernel_size=(7, 7),
                     strides=(2, 2), padding=3, use_bias=False,
                     kernel_init=he, rngs=rngs),
            nnx.BatchNorm(num_channels, momentum=0.9,
                          use_fast_variance=False, rngs=rngs), nnx.relu,
            max_pool)

    def stage(self, depth, num_channels, stride, in_channels, rngs):
        blk = [d2l.Residual(num_channels, use_1x1conv=stride > 1,
                            strides=(stride, stride), in_channels=in_channels,
                            rngs=rngs)]
        blk += [d2l.Residual(num_channels, in_channels=num_channels,
                             rngs=rngs) for _ in range(depth - 1)]
        return nnx.Sequential(*blk)

def max_pool(X):  # 3x3 windows, stride 2, padding 1 on every side
    return nnx.max_pool(X, window_shape=(3, 3), strides=(2, 2),
                        padding=((1, 1), (1, 1)))
```

现在我们在完全相同的数据上把 `ResNet18` 训练 10 轮。

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-2}
%%tab mxnet, pytorch, jax
model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-2}
%%tab tensorflow
trainer = d2l.Trainer(max_epochs=10)
with d2l.try_gpu():
    model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
    trainer.fit(model, data)
```

和前面一样，我们打印 `d2l.num_params(model)` 和最终的验证准确率 `trainer.history["val_acc"][-1]`，以便把 `ResNet18` 与 `RegNetX32` 直接比较。

```{.python .input #cnn-design-regnetx32-on-fashion-mnist-3}
print(f'{d2l.num_params(model):,} parameters, validation accuracy '
      f'{trainer.history["val_acc"][-1]:.3f}')
```

两种架构的验证准确率都停在 94% 附近（各次运行落在 93.7%--94.2%），然而 `RegNetX32` 只用 519,658 个参数，ResNet-18 则用 11,175,370 个——权重不到 5%，乘加也只有三分之一（112M 对 319M）。有三个细微之处把这个结果框住：

1. **架构与优化器相耦合：** 在不带动量、也不带权重衰减的普通随机梯度下降下（:numref:`sec_resnet`），`RegNetX32` 掉到约 91%，ResNet-18 则到约 93%。`RegNetX32` 只在那套带动量、又带权重衰减的方案下才追平，而 RegNet 这个设计空间正是按这套方案标定的。
1. **数据集有天花板：** 放大到四阶段的 RegNet（RegNetX-400MF、-800MF、-1.6GF；参数量为 4.8M--8.3M）时，在 Fashion-MNIST 上仍停在同样的 93%--94% 这一天花板。
1. **算术量与 GPU 延迟（latency）：** `RegNetX32` 的一轮，大约要花 ResNet-18 一轮的 $1.5\times$ 那么长时间，尽管乘加只有三分之一。乘加量的是算术，不是时间（:numref:`sec_efficient_cnns`）：`RegNetX32` 的层数将近是两倍，而且它那些又窄、又做了分组的层，每张图像写出的激活（activation）大约是 $2.5\times$，于是定下快慢的是访存量（memory traffic），而不是算术量。RegNet 的作者在 ImageNet 上看到了同一件事 :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`：GPU 的运行时间跟激活贴得比跟乘加更近；激活数相当的 RegNetX 模型，训练和运行起来大约和 ResNet 一样快；在乘加相近的时候，RegNet 比 EfficientNet 快至多 $5\times$，而 EfficientNet 的激活是随乘加线性增长的。

## 小结

比较*设计空间*，是把架构分析从单个点估计，转到从一个参数化模板（`AnyNet`）采样而来的群体的错误率分布上。每个空间各有 500 个经过短暂训练的 ImageNet 样本：跨阶段绑上单一的瓶颈比 $b$ 和组宽 $g$，并不损失准确率；而强制阶段宽度非递减（$u_j = u_0 + a j$，再量化成阶梯）以及深度非递减，把群体的平均错误率从 49% 削到 43%，由此得到 RegNetX 家族。在 Fashion-MNIST 上，`RegNetX32` 达到与 ResNet-18 相当的约 94% 准确率，用到的参数不到它的 5%，乘加只有三分之一。整章看下来，一小簇结构上的基本件——可重复的块、激活归一化，以及残差捷径——再加上把架构上的收益和训练配方（training recipe）上的收益分开来的那份纪律，构成了现代视觉骨干（backbone）的基础。

## 练习

1. [code] **预算配平下的四个阶段。** `RegNetX32` 在 $96 \times 96$ 的 Fashion-MNIST 上用两个阶段。把它扩展成 :numref:`fig_anynet_full` 里的四个阶段，保持宽度和深度跨阶段非递减，并且参数总数落在 `RegNetX32` 的 10% 以内。把验证准确率和每轮所用的时间与 `RegNetX32` 比较，并写明四个阶段各自运算时所在的空间特征图分辨率。
   :exlabel:`ex_cnn-design-four-stages`

1. **量化后的线性宽度。** :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 用 :numref:`subsec_regnet` 的线性斜坡 $u_j = u_0 + a\, j$（$j = 0, \ldots, d-1$）来参数化一个有 $d$ 个块的网络的块宽度，再把每个块吸附到公比为 $m$ 的几何网格上：
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   把 $\tilde{u}_j$ 相等的块归进同一个阶段。
    1. :numref:`fig_regnet_staircase` 给出了 RegNetX-200MF 的结果。对 RegNetX-400MF 把这番计算重做一遍。它有 $d = 22$、$u_0 = 24$、$a = 24.48$、$m = 2.54$（也就是论文里的 $w_0, w_a, w_m$）：算出阶段的数目、每个阶段的深度 $d_i$，以及舍入到最接近的 8 的倍数之后的阶段宽度。
    1. 当 $m \to 1$ 时，以及当 $m$ 变得很大时，阶段的数目和阶梯近似 $\tilde{u}_j \approx u_j$ 各自怎样变化？
    1. 你在 (a) 里舍入得到的阶段宽度，哪些不能被共享的组宽 $g = 16$ 整除？它们应当怎样调整？
   :exlabel:`ex_cnn-design-quantized-widths`

1. [code] **RegNetY（加上挤压–激励）。** RegNetY 把挤压–激励（squeeze-and-excitation）门 `SE`（:numref:`subsec_se`，缩减比（reduction ratio）$r = 4$）插进每一个 `ResNeXtBlock`，位置紧接在它的分组 $3 \times 3$ 卷积之后 :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`。
    1. 用 `RegNetX32` 的阶段配置来构造 `RegNetY32`。用 $2c^2/r$ 这个公式预测增加的参数量，再对照 `d2l.num_params` 核验。
    1. 在 $96 \times 96$ 的 Fashion-MNIST 上训练 `RegNetY32`，把它的验证准确率和每轮时间与 `RegNetX32` 比较。为什么 `SE` 增加的乘加几乎为零，却仍然增加了测得到的墙钟时间（wall-clock time）？
   :exlabel:`ex_cnn-design-regnety`

1. [code] **打破 RegNet 的规则。** ● 在参数量大致配平的前提下，实现 `RegNetX32` 的三个变体，每一个违反 AnyNetX$_E$ 的一条规则（:numref:`subsec_regnet`）：(i) 阶段深度递减（$d_1 > d_2$），(ii) 各阶段的组宽互不相等，(iii) 跨阶段并不相同的瓶颈压缩 $b_i > 1$。每个变体在 Fashion-MNIST 上训练三次，与 `RegNetX32` 比较，再把你的发现与 :numref:`fig_regnet-fig` 中的群体 CDF 对照。为什么每一种违反只去检验一个手工选定的网络，给出的证据会弱于比较两条经验 CDF？
   :exlabel:`ex_cnn-design-vionet`

1. [extended] **一个 ConvNeXt 设计空间。** ● 用 `ConvNeXtBlock`（:numref:`sec_convnext`，把扩张比（expansion ratio）$t \in \{2, 4\}$ 加进去作为一个参数），连同 `ConvNeXt` 的茎和下采样层，构造一个两阶段的 AnyNet 设计空间，阶段深度在 $d_i \in \{1, 2, 4\}$ 中采样，宽度在 $c_i \in \{32, 64, 128\}$ 中采样。
    1. AnyNet 每个阶段的四个自由度（$d_i, c_i, g_i, b_i$）里，哪些在 `ConvNeXtBlock` 中有直接的对应物，哪些被逐通道可分性（depthwise separability）固定住了？
    1. 从不受约束的空间采样 16 个网络，从共享扩张比 $t_1 = t_2$ 的空间采样 16 个，再从强制 $c_1 \le c_2$ 且 $d_1 \le d_2$ 的空间采样 16 个。每个网络在 $96 \times 96$ 的 Fashion-MNIST 上训练 2 轮，画出三条经验错误率的 CDF :eqref:`eq_edf`，并检查哪些 RegNet 的原则能够迁到 ConvNeXt 块上。
   :exlabel:`ex_cnn-design-convnext-space`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/7462)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/7463)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/8738)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18009)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.8]{.kicker}

卷积神经网络设计空间（RegNet）<br>**AnyNet 模板 · 群体错误率的 CDF · 设计空间的逐步收紧 · 量化线性宽度 · RegNetX32**
:::
:::

::: {.slide title="从手工模型到群体设计空间（From Hand-Crafted Models to Population Design Spaces）"}
[单模型搜索的动机与限度]{.kicker}

::: {.cols .vc}
::: {.col}
- **点搜索的限度：** 手工调参和 NAS 在一个 $1.8 \times 10^{18}$ 那么大的干草堆里，为一个计算预算寻找单个模型，得到的是不透明的阶段深度，例如 $(3,4,6,3)$ 或 $(3,3,9,3)$。
- **设计空间的提炼（RegNet，Radosavovic 等人，2020）：** 每个参数化的空间采样 $n=500$ 个模型，比较经验错误率的 CDF $\hat{F}(e)$，从而找出在所有浮点运算量级上都成立的简单结构规则。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-point-search-vs-design-space
:::
:::
:::

::: {.slide title="AnyNet 设计空间：16 个自由度（The AnyNet Design Space: 16 Degrees of Freedom）"}
[不受约束的模板]{.kicker}

*AnyNet* 模板固定了茎–主体–头这一宏观布局，同时在它的四个阶段 $(i = 1, 2, 3, 4)$ 里，各留下四个超参数自由：

::: {.cols .vc}
::: {.col}
- **固定的茎与头：** 步幅为 2 的 $3\times 3$ 茎（$c_0 = 32$ 个通道，批量归一化，ReLU），以及全局平均池化加一个线性头。
- **每个阶段四个自由的数（$d_i, c_i, b_i, g_i$）：** 阶段 $i$ 堆叠 $d_i$ 个 ResNeXt 块（§{sec_resnet}），输出通道为 $c_i$，瓶颈压缩比 $b_i \in \{1, 2, 4\}$（于是瓶颈宽度是 $c_i / b_i$），*组宽* $g_i \in \{1, 2, \ldots, 32\}$（于是组数是 $(c_i / b_i)/g_i$）。
- **$1.8 \times 10^{18}$ 个候选模型：** 采样 $d_i \le 16$、$c_i \le 1024$（取 8 的倍数），得到 $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ 个互不相同的架构。
:::

::: {.col .fig}
![](../img/arch-anynet.svg){.nostretch width=58%}
:::
:::
:::

::: {.slide title="实现参数化的 AnyNet 骨干（Implementing the Parameterized AnyNet Backbone）"}
[模块化的代码模板]{.kicker}

在 `AnyNet` 里，每个阶段由一个四元组 `(depth, num_channels, groups, bot_mul)` 指定，其中 `bot_mul` $= 1/b_i$，每个阶段开头的那一块用 `strides=2` 做下采样：

@cnn-design-the-anynet-design-space-2
:::

::: {.slide title="用经验错误率的 CDF 比较设计空间（Comparing Design Spaces via Empirical Error CDFs）"}
[统计方法]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{F}(e) = \frac{1}{n} \sum_{j=1}^n \mathbf{1}(e_j \le e)$$

- **随机占优（stochastic dominance）：** 若 $\hat{F}_1(e)$ 位于 $\hat{F}_2(e)$ 的上方和左方，从空间 1 随机抽出的网络就以更高的概率胜过任意错误率阈值 $e$。
- **群体的看法：** 评估的是全部有效架构所成的分布，而不是嘈杂的单点最优。
:::

::: {.col .fig}
@fig:ch07-mcnn-empirical-cdf-dominance
:::
:::
:::

::: {.slide title="设计空间的逐步收紧：从 AnyNetXA 到 AnyNetXE（Design-Space Refinement: AnyNetXA to AnyNetXE）"}
[ImageNet 上的群体证据]{.kicker}

在 $\approx 400\text{M}$ 次乘加的预算上，每个空间采样 $n = 500$ 个模型（ImageNet 上训练 10 轮），从中提炼出四条结构规则：

::: {.cols .vc}
::: {.col}
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$（共享 $b_i = b$）：** 跨阶段绑上同一个瓶颈比，CDF 保持不变（平均错误率 $49.0\% \to 49.2\%$），去掉 3 个旋钮。
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$（共享 $g_i = g$）：** 跨阶段绑上同一个组宽，CDF 同样保持不变（$49.4\%$，再去掉 3 个旋钮）。
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$（宽度递增，$c_{i+1} \ge c_i$）：** 把平均错误率**削掉 6 个点，到 $43.2\%$**（宽度递减，$c_{i+1} < c_i$，则恶化到 $63.2\%$）。
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$（深度递增，$d_{i+1} \ge d_i$）：** 把平均错误率削到 **$42.7\%$**（受约束的阶段旋钮 $16 \to 10$）。
:::

::: {.col .fig .narrow}
![](../img/regnet-fig.png){.nostretch width=100%}
:::
:::
:::

::: {.slide title="合计一个 AnyNet 实例上的乘加（Tallying Multiply-Adds Across an AnyNet Instance）"}
[浮点运算预算的记账]{.kicker}

::: {.cols .vc}
::: {.col}
@cnn-design-comparing-design-spaces-1

- **分组 $3 \times 3$ 的线性代价：** 当 $b=1$、组宽为 $g$ 时，组数 $= c/g$，因此每个块的分组 $3 \times 3$ 乘加 $= 9 r^2 g c$。
:::

::: {.col .fig}
@fig:ch07-mcnn-anynet-stage-mac-breakdown
:::
:::
:::

::: {.slide title="采样计算量配平的候选架构（Sampling Compute-Matched Candidate Architectures）"}
[112M 次乘加处的拒绝采样]{.kicker}

`sample_arch` 做拒绝采样（rejection sampling）：抽取随机深度 $d_i \in \{1,\ldots,8\}$ 和互不相同的宽度 $c_i \in \{16, 32, \ldots, 256\}$，把宽度排序，以强制 $c_1 < c_2$（`increasing=True`）或 $c_1 > c_2$（`increasing=False`），并接受落在 $112\text{M}$ 这一乘加预算的 $\pm 20\%$ 以内的模型：

@cnn-design-comparing-design-spaces-2
:::

::: {.slide title="在 Fashion-MNIST 上检验宽度递增与宽度递减（Testing Growing vs. Shrinking Widths on Fashion-MNIST）"}
[小规模的群体实验]{.kicker}

我们采样 $n = 12$ 个宽度递增（$c_1 < c_2$）的两阶段网络，以及 $12$ 个宽度递减（$c_1 > c_2$）的网络，乘加落在 $112\text{M} \pm 20\%$ 以内，每个网络在 $96\times 96$ 的 Fashion-MNIST 上训练 1 轮：

::: {.cols .vc}
::: {.col}
- **对任务的复杂度敏感：** $c_{i+1} \ge c_i$ 在 ImageNet 上把两个群体的平均错误率分开了 **20 个百分点**（$43\%$ 对 $63\%$）；在 10 个类别的 Fashion-MNIST 上，两条 CDF 相差**不到 1 个百分点**（平均错误率 $\approx 12\%$，最好的约 $\approx 11\%$）。
- **科学上的收获：** 在一个简单的灰度数据集上，几乎任何一个还算合理的卷积网络，一轮就能到 $\approx 88\%$。早期那些分辨率高的阶段，并不会让顶部阶段的语义容量（semantic capacity）陷于匮乏。设计规则从来不是与数据集无关的定律。
:::

::: {.col .fig}
@!cnn-design-comparing-design-spaces-5
:::
:::
:::

::: {.slide title="RegNetX 家族：量化的线性宽度阶梯（The RegNetX Family: Quantized Linear Width Staircases）"}
[从 AnyNetXE 到 RegNetX]{.kicker}

::: {.cols .vc}
::: {.col}
$$u_j = u_0 + a \cdot j \implies \tilde{u}_j = u_0\,m^{s_j}$$

- **量化的线性阶梯：** 块的宽度遵循线性斜坡 $(u_0, a)$，再落到几何阶段 $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$ 上。
- **没有瓶颈（$b = 1$）：** 把 16 个阶段超参数塌缩成 $(d, u_0, a, m, g)$。
:::

::: {.col .fig}
@fig:ch07-mcnn-regnet-linear-staircase
:::
:::
:::

::: {.slide title="为 Fashion-MNIST 构造 RegNetX32（Constructing RegNetX32 for Fashion-MNIST）"}
[RegNetX32 的实现]{.kicker}

遵循 RegNetX 的规则（$b = 1$，共享组宽 $g = 16$，深度递增 $d_1 < d_2$，宽度递增 $c_1 < c_2$），我们搭建一个 32 层、两个阶段的 `RegNetX32`（$1\text{ stem} + (4 + 6) \times 3\text{ block convs} + 1\text{ head} = 32\text{ layers}$）：

::: {.cols}
::: {.col}
@cnn-design-regnet-1
:::

::: {.col .fig}
@!cnn-design-regnet-2
:::
:::
:::

::: {.slide title="受控的基准：RegNetX32 对上 ResNet-18（Controlled Benchmark: RegNetX32 vs. ResNet-18）"}
[实验证据]{.kicker}

我们在 $96\times 96$ 的 Fashion-MNIST 上，用完全相同的 `AnyNet` 优化器（动量为 $0.9$ 的随机梯度下降、耦合的权重衰减 $10^{-3}$、1 轮线性预热到 $\eta_0 = 0.1$，随后余弦衰减），把 `RegNetX32` 和 `ResNet18` 都训练 10 轮：

::: {.cols .vc}
::: {.col}
| 模型（$96^2$，10 轮） | 参数 | 乘加 | 验证准确率 |
|:--|--:|--:|--:|
| **ResNet-18**（4 个阶段） | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |
| **RegNetX32**（2 个阶段） | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

- **权重少 $21\times$，乘加少 $3\times$：** `RegNetX32` 达到与 ResNet-18 相当的 $\approx 94\%$ 准确率，参数量是后者的 $<5\%$。
:::

::: {.col .fig}
@!cnn-design-training
:::
:::
:::

::: {.slide title="子类化 AnyNet，以便公平地比较 ResNet-18（Subclassing AnyNet to Compare ResNet-18 Fairly）"}
[方案配平之后的基线]{.kicker}

因为 ResNet-18 共用茎–主体–头这一模板，我们子类化 `AnyNet`，并用 `d2l.Residual` 覆盖 `stem` 和 `stage`，于是两个模型继承完全相同的、带动量的随机梯度下降加权重衰减这一优化器：

@!cnn-design-training-2

@!cnn-design-regnetx32-on-fashion-mnist-3
:::

::: {.slide title="三个细微之处：优化器的耦合、天花板与延迟（Three Nuances: Optimizer Coupling, Ceiling & Latency）"}
[系统与实验中的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 架构与优化器相耦合：** 没有动量、也没有权重衰减时，`RegNetX32` 掉到 $\approx 91\%$，ResNet-18 则是 $\approx 93\%$。
- **2. 数据集的天花板：** 更大的四阶段 RegNet，停在同样的、约 $\approx 94\%$ 的 Fashion-MNIST 天花板上。
- **3. GPU 延迟：** `RegNetX32`（32 层，分组）每轮大约是 ResNet-18（18 层，稠密（dense））的 $1.5\times$ 那么长，乘加却只有三分之一：运行时间跟着激活走，不跟着浮点运算次数（FLOPs）走。在浮点运算次数相近时，RegNet 比 EfficientNet **快至多 $5\times$**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-regnet-vs-resnet-tradeoffs
:::
:::
:::

::: {.slide title="概念检查：量化阶梯、组数与经验分布函数（Concept Check: Quantized Staircases, Group Counts & EDFs）"}
[概念检查]{.kicker}

检验一下你对设计空间和 RegNet 参数化的理解：

1. **组数与组宽：** 在 `RegNetX32` 里，阶段 1 的宽度是 $c_1 = 64$，阶段 2 的宽度是 $c_2 = 160$，两者的瓶颈比都是 $b = 1$，并共享*组宽* $g = 16$。阶段 1 和阶段 2 的 $3\times 3$ 卷积各用多少个组（`groups = (c_i / b) // g`）？
2. **量化的线性阶梯：** 设某个 RegNet 的初始宽度 $u_0 = 24$，斜率 $a = 36$，几何公比 $m = 2.5$。对块 $j = 2$，未量化的线性宽度 $u_2$ 是多少？它落到的阶段下标 $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ 是多少？$\tilde{u}_2 = u_0 m^{s_2}$ 又是多少？
3. **读经验 CDF：** 设空间 $\mathcal{A}$ 有一个离群（outlier）模型，错误率是 $18\%$，但平均错误率是 $52\%$；空间 $\mathcal{B}$ 的最小错误率是 $19\%$，平均错误率是 $42\%$，并且对所有 $e > 20\%$ 都有 $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$。为什么设计空间的方法更倾向于 $\mathcal{B}$？

:::

::: {.slide title="概念检查：量化阶梯、组数与经验分布函数（答案）（Concept Check: Quantized Staircases, Group Counts & EDFs (Answers)）"}
[概念检查]{.kicker}

::: {.d2l-note}
**答案：**

1. **阶段 1：** $64 / 16 = \mathbf{4\text{ groups}}$。**阶段 2：** $160 / 16 = \mathbf{10\text{ groups}}$。把组宽 $g = 16$ 保持不变，会迫使并行组的数目（基数（cardinality））随阶段宽度成比例地增长。
2. $u_2 = 24 + 36(2) = 96$。由于 $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$，舍入得到阶段下标 $s_2 = \mathbf{2}$，量化宽度 $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$（再作为 8 的倍数舍入为 $152$）。
3. 单个碰巧走运的点样本是嘈杂的，也不能跨着计算预算去迁移；一致的随机占优（$\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$）表明，这条结构约束是在系统地让整个有效网络的分布变得更丰富。
:::
:::

::: {.slide title="小结：网络设计空间的要点（Summary: Key Takeaways on Network Design Spaces）"}
[小结]{.kicker}

| 设计空间 / 概念 | 约束 / 数学规则 | 群体上的效应与要点 |
|:--|:--|:--|
| **AnyNet（$\text{AnyNetX}_A$）** | 4 个阶段 $\times$ 每阶段 4 个自由的数 $(d_i, c_i, b_i, g_i) \implies 16$ 个旋钮 | 跨越 $\sim 1.8 \times 10^{18}$ 个 ResNeXt 风格的网络；ImageNet 上训练 10 轮的平均错误率是 $49.0\%$ |
| **经验错误率的 CDF** | 对 $n=500$ 个按浮点运算次数配平的模型，$\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$ | 评估的是整个架构分布，而不是嘈杂的、单个模型的点最优 |
| **共享的 $b$ 与 $g$（$\text{AnyNetX}_C$）** | 全部 4 个阶段上 $b_i = b$ 且 $g_i = g$（旋钮 $16 \to 10$） | **准确率上没有损失**（平均错误率 $49.4\%$）；把超参数搜索的复杂度减半 |
| **单调的阶段（$\text{AnyNetX}_E$）** | 宽度非递减 $c_{i+1} \ge c_i$，深度非递减 $d_{i+1} \ge d_i$ | 把 ImageNet 的平均错误率削掉**大约 6 个点**（$49\% \to 43\%$）；在容易的 Fashion-MNIST 上所值 $<1$ 个点 |
| **RegNetX 家族** | $b = 1$（没有瓶颈），再加上量化的线性斜坡 $u_j = u_0 + a j$ | 把 16 个阶段数字塌缩成 $(d, u_0, a, m, g)$；`RegNetX32` 以少 $21\times$ 的权重，达到与 ResNet-18 相当的水平（$\approx 94\%$） |
:::
