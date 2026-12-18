# 目标检测与边界框（Object Detection and Bounding Boxes）
:label:`sec_bbox`

在前面的各节里（例如 :numref:`sec_alexnet`--:numref:`sec_googlenet`），我们介绍了各种用于图像分类（image classification）的模型（model）。在图像分类任务中，我们假定图像里只有*一个*主要物体，并且只关心如何识别它的类别（category）。然而，我们感兴趣的图像里常常有*多个*物体。我们不仅想知道它们的类别，还想知道它们在图像中的具体位置。在计算机视觉（computer vision）里，这样的任务称为*目标检测*（object detection）（或*目标识别*（object recognition））。

目标检测已经广泛用在许多领域。例如，自动驾驶需要检测所拍摄的视频图像里车辆、行人、道路和障碍物的位置，据此规划行驶路线。此外，机器人在一个环境里导航时，也可以用这项技术检测并定位感兴趣的物体。还有，安防系统可能需要检测异常物体，例如闯入者或炸弹。

在接下来的几节里，我们将介绍若干用于目标检测的深度学习（deep learning）方法。我们先从物体的*位置*（position）（或*所在之处*（location））讲起。

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-3}
#@tab mxnet
from mxnet import image
```

我们将加载本节要用的示例图像。可以看到，图像左侧是一只狗，右侧是一只猫。它们是这张图像里的两个主要物体。

```{.python .input #bounding-box-object-detection-and-bounding-boxes-2}
#@tab mxnet
d2l.set_figsize()
img = image.imread('../img/catdog.jpg').asnumpy()
d2l.plt.imshow(img);
```

```{.python .input #bounding-box-object-detection-and-bounding-boxes-2}
#@tab pytorch, tensorflow, jax
d2l.set_figsize()
img = d2l.plt.imread('../img/catdog.jpg')
d2l.plt.imshow(img);
```

## 边界框（Bounding Boxes）

在目标检测里，我们通常用一个*边界框*（bounding box）来描述物体的空间位置。边界框是矩形的，由矩形左上角的 $x$ 与 $y$ 坐标，以及右下角的同样坐标共同确定。另一种常用的边界框表示，是边界框中心的 $(x, y)$ 轴坐标，再加上框的宽和高。

这里定义两个函数，用来在这两种表示之间转换：`box_corner_to_center` 把两角表示转换成中心–宽–高表示，`box_center_to_corner` 则做相反的转换。输入参数 `boxes` 应当是一个形状（shape）为（$n$，4）的二维张量（tensor），其中 $n$ 是边界框的个数。

```{.python .input #bounding-box-bounding-boxes-1}
#@save
def box_corner_to_center(boxes):
    """Convert from (upper-left, lower-right) to (center, width, height)."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    boxes = d2l.stack((cx, cy, w, h), axis=-1)
    return boxes

#@save
def box_center_to_corner(boxes):
    """Convert from (center, width, height) to (upper-left, lower-right)."""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    boxes = d2l.stack((x1, y1, x2, y2), axis=-1)
    return boxes
```

我们将根据坐标信息，定义图像中狗和猫的边界框。图像坐标的原点是图像的左上角，向右、向下分别是 $x$ 轴和 $y$ 轴的正方向。

```{.python .input #bounding-box-bounding-boxes-2}
# Here `bbox` is the abbreviation for bounding box
dog_bbox, cat_bbox = [60.0, 45.0, 378.0, 516.0], [400.0, 112.0, 655.0, 493.0]
```

把边界框转换两次，就可以检验这两个转换函数是否正确。

```{.python .input #bounding-box-bounding-boxes-3}
boxes = d2l.tensor((dog_bbox, cat_bbox))
box_center_to_corner(box_corner_to_center(boxes)) == boxes
```

我们把边界框画到图像上，检查它们是否准确。画图之前，先定义一个辅助函数 `bbox_to_rect`。它用 `matplotlib` 包的边界框格式来表示边界框。

```{.python .input #bounding-box-bounding-boxes-4}
#@save
def bbox_to_rect(bbox, color):
    """Convert bounding box to matplotlib format."""
    # Convert the bounding box (upper-left x, upper-left y, lower-right x,
    # lower-right y) format to the matplotlib format: ((upper-left x,
    # upper-left y), width, height)
    return d2l.plt.Rectangle(
        xy=(bbox[0], bbox[1]), width=bbox[2]-bbox[0], height=bbox[3]-bbox[1],
        fill=False, edgecolor=color, linewidth=2)
```

在图像上加上边界框之后可以看到，两个物体的主要轮廓基本上都落在这两个框里。

```{.python .input #bounding-box-bounding-boxes-5}
fig = d2l.plt.imshow(img)
fig.axes.add_patch(bbox_to_rect(dog_bbox, 'blue'))
fig.axes.add_patch(bbox_to_rect(cat_bbox, 'red'));
```

## 小结

* 目标检测不仅要识别图像中所有感兴趣的物体，还要识别它们的位置。位置通常表示为一个矩形边界框。
* 我们可以在两种常用的边界框表示之间互相转换。


## 练习

1. 另找一张图像，试着标出一个包含物体的边界框。比较给边界框做标注和给类别做标注：哪一种通常更花时间？
1. 为什么 `box_corner_to_center` 和 `box_center_to_corner` 的输入参数 `boxes`，其最里面的那一维总是 4？
1. 目标检测的数据增广（data augmentation）必须把边界框和图像一起变换。设图像的宽为 $W$、高为 $H$。
    1. 证明：把图像左右翻转，会把框 $(x_1, y_1, x_2, y_2)$ 映到 $(W - x_2, y_1, W - x_1, y_2)$；把它逆时针旋转 90 度，会把框映到一张宽为 $H$、高为 $W$ 的图像中的 $(y_1, W - x_2, y_2, W - x_1)$。为什么这些角点必须重新排序？
    1. 对一个形状为（$n$，4）的张量 `boxes` 实现这两种映射。把它们用到 `dog_bbox` 和 `cat_bbox` 上，并用 `bbox_to_rect` 把结果画在翻转后的图像 `img[:, ::-1]` 以及旋转后的图像 `img.transpose(1, 0, 2)[::-1]` 上，以此来检验。
1. 假设一位标注员（annotator）为四个角点坐标 $x_1, y_1, x_2, y_2$ 各自加上标准差为 $\sigma$ 个像素的独立误差。把 `box_corner_to_center` 写成作用在 $(x_1, y_1, x_2, y_2)^\top$ 上的一个 $4 \times 4$ 矩阵，并用它证明：中心坐标的标准差是 $\sigma/\sqrt{2}$，宽和高的标准差是 $\sqrt{2}\sigma$，而且中心与宽、高都不相关。对猫的框，取 $\sigma = 5$ 个像素，到一阶为止估计框面积的相对标准差。
1. 轴对齐的框只能松散地描述一个旋转之后的物体。证明：宽为 $a$、高为 $b$ 的矩形物体，旋转一个角度 $\theta \in [0, \pi/2]$ 之后，其边界框的宽为 $a\cos\theta + b\sin\theta$、高为 $a\sin\theta + b\cos\theta$。证明：物体覆盖框面积的比例在 $\theta = \pi/4$ 时最小，此时等于 $2ab/(a+b)^2$。对一支笔这样的细长物体，取 $a = 4b$，计算这个比例：它的框里有多大一部分是背景？


:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/369)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1527)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1527)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1527)
:end_tab:

<!-- slides -->

::: {.slide title="边界框（Bounding Boxes）"}
图像分类回答“图像里有什么”。**目标检测**回答“图像里有什么，以及*在哪里*”——定位一个或多个物体，并同时返回类别标签（label）和边界框。

**边界框**是一个矩形。两种等价的参数化（parameterization）：

- **角点**：$(x_1, y_1, x_2, y_2)$——左上角和右下角。
- **中心**：$(c_x, c_y, w, h)$——中心，再加上宽和高。

模型预测其中的一种；我们需要用来转换的辅助函数。这一组幻灯片先把这些基本工具备好；后面各节在此之上搭建单发多框检测（single shot multibox detection, SSD）和区域卷积神经网络（region-based CNN, R-CNN）。
:::

::: {.slide title="一张示例图像（A sample image）"}
一张图像里有一只狗和一只猫；我们把两者都标出来：

@bounding-box-object-detection-and-bounding-boxes-1

. . .

@bounding-box-object-detection-and-bounding-boxes-2
:::

::: {.slide title="框格式的转换（Box format conversion）"}
`box_corner_to_center` 和 `box_center_to_corner` 互为逆运算。它们之所以有用，是因为有的损失函数（loss function）更喜欢中心坐标，有的交并比（intersection over union, IoU）代码更喜欢角点坐标：

$$
c_x=\frac{x_1+x_2}{2},\quad
c_y=\frac{y_1+y_2}{2},\quad
w=x_2-x_1,\quad h=y_2-y_1.
$$

@-bounding-box-bounding-boxes-1[1-10]
:::

::: {.slide title="框格式的转换（续）（Box format conversion (cont.)）"}
从中心坐标回到角点坐标的逆映射：

@-bounding-box-bounding-boxes-1[13-21]
:::

::: {.slide title="为图像做标注（Annotating an image）"}
用手工挑出的框给狗和猫做标注，并验证这种转换来回一次之后严格相等。目视检查能抓住最常见的错误：把宽和高对调，或者把 x 坐标和 y 坐标对调。

@bounding-box-bounding-boxes-2

. . .

@bounding-box-bounding-boxes-3
:::

::: {.slide title="绘制边界框（Drawing boxes）"}
一个小的辅助函数，用来在 matplotlib 的坐标轴上画出一组 `(x1, y1, x2, y2)` 框。本章后面会反复用到它：

@bounding-box-bounding-boxes-4
:::

::: {.slide title="绘制边界框（续）（Drawing boxes (cont.)）"}
两个框都画在图像上；它们应当紧紧框住这只狗和这只猫：

@bounding-box-bounding-boxes-5
:::

::: {.slide title="回顾（Recap）"}
- 边界框：一个矩形，用来钉住物体在哪里。
- 两种参数化——角点和中心；两者的转换是一个四行的仿射变换。
- 检测的真实（ground truth）等于每个物体一对（类别，框）。
- 这里建立的绘制辅助函数，会在本章后面生成锚框（anchor box）、做非极大值抑制（non-maximum suppression, NMS）的可视化，以及 SSD 的演示时反复使用。
:::
