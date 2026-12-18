# 多尺度目标检测（Multiscale Object Detection）
:label:`sec_multiscale-object-detection`

在 :numref:`sec_anchor` 里，我们以输入图像的每个像素为中心，生成了多个锚框（anchor box）。这些锚框本质上是图像不同区域的样本（sample）。然而，如果对*每一个*像素都生成锚框，需要计算的锚框就可能太多。设想一张 $561 \times 728$ 的输入图像。若以每个像素为中心生成五个形状各异的锚框，这张图像上就有超过两百万个锚框（$561 \times 728 \times 5$）需要标注和预测。

## 多尺度锚框（Multiscale Anchor Boxes）
:label:`subsec_multiscale-anchor-boxes`

你也许会意识到，减少一张图像上的锚框并不难。例如，我们可以只从输入图像里均匀采样一小部分像素，再以它们为中心生成锚框。此外，在不同的尺度（scale）上，我们可以生成不同数量、不同大小的锚框。直观上，较小的物体比更大的物体更可能出现在一张图像上。举个例子，$1 \times 1$、$1 \times 2$ 和 $2 \times 2$ 的物体，在一张 $2 \times 2$ 的图像上分别可以有 4 种、2 种和 1 种放置方式。因此，用较小的锚框去检测较小的物体时，我们可以采样更多的区域；而对较大的物体，可以采样更少的区域。

为了演示如何在多个尺度上生成锚框，我们来读入一张图像。它的高和宽分别是 561 和 728 像素（pixel）。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-6}
#@tab mxnet
from mxnet import image
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-7}
#@tab mxnet
img = image.imread('../img/catdog.jpg')
h, w = img.shape[:2]
h, w
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-7}
#@tab pytorch, jax, tensorflow
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]
h, w
```

回忆 :numref:`sec_conv_layer`：我们把卷积层（convolutional layer）输出的二维数组称为特征图（feature map）。通过定义特征图的形状（shape），我们就能确定在任意图像上均匀采样的锚框的中心。

下面定义函数 `display_anchors`。我们在特征图（`fmap`）上生成锚框（`anchors`），以每个单元（unit）（像素）作为锚框的中心。由于锚框（`anchors`）里的 $(x, y)$ 轴坐标值已经除以了特征图（`fmap`）的宽和高，这些值介于 0 和 1 之间，表示锚框在特征图中的相对位置。

由于锚框（`anchors`）的中心散布在特征图（`fmap`）的全部单元上，就相对空间位置而言，这些中心在任何输入图像上都必定是*均匀*分布的。更具体地说，给定特征图的宽和高 `fmap_w` 与 `fmap_h`，下面的函数会在任何输入图像上，按 `fmap_h` 行、`fmap_w` 列*均匀*地采样像素。以这些均匀采样的像素为中心，将生成尺度为 `s`（假定列表 `s` 的长度为 1）、宽高比（aspect ratio）各不相同（`ratios`）的锚框。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab mxnet
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = mnp.zeros((1, 10, fmap_h, fmap_w))
    anchors = npx.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = mnp.array((w, h, w, h))
    d2l.show_bboxes(d2l.plt.imshow(img.asnumpy()).axes,
                    anchors[0] * bbox_scale)
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab pytorch
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = d2l.zeros((1, 10, fmap_h, fmap_w))
    anchors = d2l.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = d2l.tensor((w, h, w, h))
    d2l.show_bboxes(d2l.plt.imshow(img).axes,
                    anchors[0] * bbox_scale)
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab jax
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = jnp.zeros((1, 10, fmap_h, fmap_w))
    anchors = d2l.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = jnp.array((w, h, w, h))
    d2l.show_bboxes(d2l.plt.imshow(img).axes,
                    anchors[0] * bbox_scale)
```

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-2}
#@tab tensorflow
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = tf.zeros((1, 10, fmap_h, fmap_w))
    anchors = d2l.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = tf.constant((w, h, w, h), dtype=tf.float32)
    d2l.show_bboxes(d2l.plt.imshow(img).axes,
                    anchors[0] * bbox_scale)
```

首先考虑小物体的检测。为了显示时更容易区分，这里中心不同的锚框互不重叠：锚框尺度设为 0.15，特征图的高和宽都设为 4。可以看到，图像上 4 行 4 列锚框的中心是均匀分布的。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-3}
display_anchors(fmap_w=4, fmap_h=4, s=[0.15])
```

接下来，我们把特征图的高和宽各减半，并用更大的锚框来检测更大的物体。尺度设为 0.4 时，有些锚框会彼此重叠。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-4}
display_anchors(fmap_w=2, fmap_h=2, s=[0.4])
```

最后，我们再把特征图的高和宽各减半，并把锚框尺度提高到 0.8。现在锚框的中心就是图像的中心。

```{.python .input #multiscale-object-detection-multiscale-anchor-boxes-5}
display_anchors(fmap_w=1, fmap_h=1, s=[0.8])
```

## 多尺度检测（Multiscale Detection）

既然已经生成了多尺度锚框，我们就用它们在不同尺度上检测各种大小的物体。下面介绍一种基于卷积神经网络（convolutional neural network, CNN）的多尺度目标检测（object detection）方法，我们将在 :numref:`sec_ssd` 里实现它。

在某个尺度上，设我们有 $c$ 张形状为 $h \times w$ 的特征图。用 :numref:`subsec_multiscale-anchor-boxes` 里的方法，我们生成 $hw$ 组锚框，其中每一组有 $a$ 个中心相同的锚框。例如，在 :numref:`subsec_multiscale-anchor-boxes` 实验的第一个尺度上，给定十张（通道（channel）数）$4 \times 4$ 的特征图，我们生成了 16 组锚框，每组包含 3 个中心相同的锚框。接下来，每个锚框都根据真实边界框（ground-truth bounding box）标注上类别（class）和偏移量（offset）。在当前尺度上，目标检测模型（model）需要预测输入图像上 $hw$ 组锚框的类别和偏移量，不同的组有不同的中心。

假定这里的 $c$ 张特征图，是 CNN 根据输入图像做前向传播（forward propagation）得到的中间输出。由于每张特征图上有 $hw$ 个不同的空间位置，同一个空间位置可以看成有 $c$ 个单元。按照 :numref:`sec_conv_layer` 里感受野（receptive field）的定义，特征图上处于同一空间位置的这 $c$ 个单元，在输入图像上有相同的感受野：它们表示的是同一感受野里的输入图像信息。因此，我们可以把特征图在同一空间位置上的 $c$ 个单元，变换成利用这个空间位置生成的 $a$ 个锚框的类别和偏移量。本质上，我们是用输入图像在某个感受野里的信息，去预测输入图像上靠近该感受野的那些锚框的类别和偏移量。

当不同层的特征图在输入图像上有大小不同的感受野时，它们就可以用来检测不同大小的物体。例如，我们可以设计一个神经网络（neural network），使更靠近输出层的特征图单元有更宽的感受野，从而能从输入图像里检测出更大的物体。

简而言之，我们可以利用深度神经网络（deep neural network）在多个层次上对图像的逐层表征（layerwise representation），来做多尺度目标检测。我们将在 :numref:`sec_ssd` 里用一个具体例子说明这是怎样工作的。

## 小结

* 在多个尺度上，我们可以生成不同大小的锚框，以检测不同大小的物体。
* 通过定义特征图的形状，我们可以确定在任意图像上均匀采样的锚框的中心。
* 我们用输入图像在某个感受野里的信息，去预测输入图像上靠近该感受野的那些锚框的类别和偏移量。
* 通过深度学习（deep learning），我们可以利用它在多个层次上对图像的逐层表征，来做多尺度目标检测。


## 练习

1. 按照 :numref:`sec_alexnet` 里的讨论，深度神经网络为图像学到的是抽象（abstraction）层次逐级升高的层次化特征（feature）。在多尺度目标检测里，不同尺度上的特征图是否对应不同的抽象层次？为什么？
1. 在 :numref:`subsec_multiscale-anchor-boxes` 实验的第一个尺度（`fmap_w=4, fmap_h=4`）上，生成可能互相重叠的、均匀分布的锚框。
1. 给定一个形状为 $1 \times c \times h \times w$ 的特征图变量，其中 $c$、$h$ 和 $w$ 分别是特征图的通道数、高和宽。怎样把这个变量变换成锚框的类别和偏移量？输出的形状是什么？
1. 粗网格上的锚框，即使大小与物体相符，也可能漏掉物体。考虑归一化坐标下边长为 $s$ 的正方形锚框，中心落在 `display_anchors` 为宽高比 1 所生成的 $f \times f$ 网格上，以及一个边长相同、中心可以落在任意位置的正方形物体。
    1. 证明：物体与离它最近的锚框之间可能达到的最小交并比（intersection over union, IoU）是 $u^2/(2 - u^2)$，其中 $u = \max(0, 1 - 1/(2fs))$。
    1. 对 :numref:`subsec_multiscale-anchor-boxes` 的三种设定 $(f, s) = (4, 0.15)$、$(2, 0.4)$ 和 $(1, 0.8)$ 计算这个值。对 $f = 1$，利用物体必须落在图像内部这一事实。
    1. $fs$ 是以网格步数来量的锚框边长。它必须多大，才能使每一个这样的物体都有一个交并比至少为 0.5 的锚框？0.5 是 `assign_anchor_to_bbox` 的阈值（threshold）。
1. 把 :numref:`sec_bbox` 里的 `dog_bbox` 和 `cat_bbox` 按图像的宽和高做归一化（normalization）。对本节与 `display_anchors` 一起使用的三种设定，用 `d2l.box_iou` 计算每只动物与这些锚框之间的最大交并比，并把这六个值列成一张表报告。哪一种设定最适合每只动物？然后把三种设定全部 63 个锚框合在一起，用 `d2l.multibox_target` 给它们做标注。每只动物得到多少个正类锚框，它们又是由 :numref:`subsec_labeling-anchor-boxes` 里指派算法的哪一步产生的？


:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/371)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1607)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1607)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1607)
:end_tab:

<!-- slides -->

::: {.slide title="多尺度检测（Multiscale Detection）"}
单张特征图无法检测所有尺度上的物体——小物体在深层特征图上变得极小，大物体又放不进靠前那些层的感受野。办法是：在**多张特征图**上生成锚框，每一张都针对一个不同的大小范围。

单发多框检测（single shot multibox detection, SSD）和特征金字塔网络（feature pyramid network, FPN）所用的做法是：

- 靠前的特征图（分辨率高）→ 小锚框，用来检测小物体。
- 中间的特征图 → 中等锚框。
- 深层特征图（分辨率低，感受野大）→ 大锚框。

每张特征图有自己的分类（classification）头（head）和回归（regression）头。所有特征图的预测拼在一起，再由非极大值抑制（non-maximum suppression, NMS）修剪结果。
:::

::: {.slide title="准备（Setup）"}
@multiscale-object-detection-multiscale-anchor-boxes-1
@multiscale-object-detection-multiscale-anchor-boxes-7
:::

::: {.slide title="特征图上的锚框（Anchors on a feature map）"}
特征图的每个像素上铺 $n + m - 1$ 个锚框。像素位置被反投影到图像坐标，因此更小的特征图意味着更少的候选中心，但感受野更大：

@multiscale-object-detection-multiscale-anchor-boxes-2
:::

::: {.slide title="细特征图上的小物体（Small objects on a fine map）"}
$4 \times 4$ 的特征图，配上较小的锚框尺度，就会把图像上的小区域盖得很密。注意锚框中心有很多：小物体需要的正是这种密度。

@multiscale-object-detection-multiscale-anchor-boxes-3
:::

::: {.slide title="较粗特征图上的中等物体（Medium objects on a coarser map）"}
$2 \times 2$ 的特征图，锚框尺度更大——锚框更少，每一个覆盖的面积更大：

@multiscale-object-detection-multiscale-anchor-boxes-4
:::

::: {.slide title="最粗特征图上的大物体（Large objects on the coarsest map）"}
$1 \times 1$ 的特征图，锚框尺度 0.8——整张图像就是一个锚框，再配上几种宽高比。这一层无法定位细小的细节，但它对占据图像大部分的物体是匹配的。

@multiscale-object-detection-multiscale-anchor-boxes-5
:::

::: {.slide title="回顾（Recap）"}
- 多尺度，就是在若干不同分辨率的特征图上生成锚框。
- 每张特征图负责自己的大小范围；锚框总数随尺度的个数线性增长。
- 这是 SSD 金字塔的基础；FPN 用自顶向下的特征合并改进了这一点。
- 现代检测器（RetinaNet、FCOS、DETR）都依赖某种多尺度先验。
:::
