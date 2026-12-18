# 锚框（Anchor Boxes）
:label:`sec_anchor`

目标检测（object detection）算法通常会在输入图像里采样大量区域，判断这些区域是否包含感兴趣的物体，并调整区域的边界，从而更准确地预测物体的*真实边界框*（ground-truth bounding box）。不同的模型（model）可以采用不同的区域采样方案。这里介绍其中一种：它以每个像素（pixel）为中心，生成多个尺度和宽高比各不相同的边界框（bounding box）。这些边界框称为*锚框*（anchor box）。我们将在 :numref:`sec_ssd` 里设计一个基于锚框的目标检测模型。

首先改一下打印精度，只为了让输出更简洁。

```{.python .input #anchor-anchor-boxes}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #anchor-anchor-boxes}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #anchor-anchor-boxes}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #anchor-anchor-boxes}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #anchor-anchor-boxes-2}
#@tab mxnet
from mxnet import image
```

```{.python .input #anchor-anchor-boxes-1}
#@tab mxnet, jax, tensorflow
np.set_printoptions(2)  # Simplify printing accuracy
```

```{.python .input #anchor-anchor-boxes-1}
#@tab pytorch
torch.set_printoptions(2)  # Simplify printing accuracy
```

## 生成多个锚框（Generating Multiple Anchor Boxes）

设输入图像的高为 $h$、宽为 $w$。我们以图像的每个像素为中心，生成不同形状的锚框。设*尺度*（scale）为 $s\in (0, 1]$，*宽高比*（aspect ratio）（宽与高之比）为 $r > 0$。那么锚框的宽和高分别是 $ws\sqrt{r}$ 和 $hs/\sqrt{r}$。注意，中心位置一旦给定，宽和高已知的锚框就确定了。

要生成多种形状的锚框，我们取一系列尺度 $s_1,\ldots, s_n$，以及一系列宽高比 $r_1,\ldots, r_m$。若以每个像素为中心，用上这些尺度和宽高比的全部组合，输入图像上一共会有 $whnm$ 个锚框。这些锚框虽然可能盖住全部真实边界框，计算复杂度却很容易变得过高。实践中，我们只考虑那些包含 $s_1$ 或 $r_1$ 的组合：

$$(s_1, r_1), (s_1, r_2), \ldots, (s_1, r_m), (s_2, r_1), (s_3, r_1), \ldots, (s_n, r_1).$$

也就是说，以同一个像素为中心的锚框个数是 $n+m-1$。对整张输入图像，我们将一共生成 $wh(n+m-1)$ 个锚框。

上面这种生成锚框的方法，实现在下面的函数 `multibox_prior` 里。指定输入图像、一个尺度列表和一个宽高比列表，这个函数就会返回全部锚框。

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab mxnet
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    device, num_sizes, num_ratios = data.device, len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = d2l.tensor(sizes, device=device)
    ratio_tensor = d2l.tensor(ratios, device=device)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y-axis
    steps_w = 1.0 / in_width  # Scaled steps in x-axis

    # Generate all center points for the anchor boxes
    center_h = (d2l.arange(in_height, device=device) + offset_h) * steps_h
    center_w = (d2l.arange(in_width, device=device) + offset_w) * steps_w
    shift_x, shift_y = d2l.meshgrid(center_w, center_h)
    shift_x, shift_y = shift_x.reshape(-1), shift_y.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = mnp.concatenate((size_tensor * mnp.sqrt(ratio_tensor[0]),
                         sizes[0] * mnp.sqrt(ratio_tensor[1:]))) \
                         * in_height / in_width  # Handle rectangular inputs
    h = mnp.concatenate((size_tensor / mnp.sqrt(ratio_tensor[0]),
                         sizes[0] / mnp.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = mnp.tile(mnp.stack((-w, -h, w, h)).T,
                                    (in_height * in_width, 1)) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = d2l.stack([shift_x, shift_y, shift_x, shift_y],
                         axis=1).repeat(boxes_per_pixel, axis=0)
    output = out_grid + anchor_manipulations
    return mnp.expand_dims(output, axis=0)
```

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab pytorch
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    device, num_sizes, num_ratios = data.device, len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = d2l.tensor(sizes, device=device)
    ratio_tensor = d2l.tensor(ratios, device=device)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y axis
    steps_w = 1.0 / in_width  # Scaled steps in x axis

    # Generate all center points for the anchor boxes
    center_h = (torch.arange(in_height, device=device) + offset_h) * steps_h
    center_w = (torch.arange(in_width, device=device) + offset_w) * steps_w
    shift_y, shift_x = torch.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = torch.cat((size_tensor * torch.sqrt(ratio_tensor[0]),
                   sizes[0] * torch.sqrt(ratio_tensor[1:])))\
                   * in_height / in_width  # Handle rectangular inputs
    h = torch.cat((size_tensor / torch.sqrt(ratio_tensor[0]),
                   sizes[0] / torch.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = torch.stack((-w, -h, w, h)).T.repeat(
                                        in_height * in_width, 1) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = torch.stack([shift_x, shift_y, shift_x, shift_y],
                dim=1).repeat_interleave(boxes_per_pixel, dim=0)
    output = out_grid + anchor_manipulations
    return output.unsqueeze(0)
```

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab jax
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    num_sizes, num_ratios = len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = jnp.array(sizes)
    ratio_tensor = jnp.array(ratios)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y axis
    steps_w = 1.0 / in_width  # Scaled steps in x axis

    # Generate all center points for the anchor boxes
    center_h = (jnp.arange(in_height) + offset_h) * steps_h
    center_w = (jnp.arange(in_width) + offset_w) * steps_w
    shift_y, shift_x = jnp.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = jnp.concatenate((size_tensor * jnp.sqrt(ratio_tensor[0]),
                         sizes[0] * jnp.sqrt(ratio_tensor[1:])))\
                         * in_height / in_width  # Handle rectangular inputs
    h = jnp.concatenate((size_tensor / jnp.sqrt(ratio_tensor[0]),
                         sizes[0] / jnp.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = jnp.tile(jnp.stack((-w, -h, w, h)).T,
                                    (in_height * in_width, 1)) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = jnp.repeat(jnp.stack([shift_x, shift_y, shift_x, shift_y],
                          axis=1), boxes_per_pixel, axis=0)
    output = out_grid + anchor_manipulations
    return jnp.expand_dims(output, axis=0)
```

```{.python .input #anchor-generating-multiple-anchor-boxes-1}
#@tab tensorflow
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    num_sizes, num_ratios = len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = np.array(sizes, dtype=np.float32)
    ratio_tensor = np.array(ratios, dtype=np.float32)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y axis
    steps_w = 1.0 / in_width  # Scaled steps in x axis

    # Generate all center points for the anchor boxes
    center_h = (np.arange(in_height) + offset_h) * steps_h
    center_w = (np.arange(in_width) + offset_w) * steps_w
    shift_y, shift_x = np.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = np.concatenate((size_tensor * np.sqrt(ratio_tensor[0]),
                        sizes[0] * np.sqrt(ratio_tensor[1:])))\
                        * in_height / in_width  # Handle rectangular inputs
    h = np.concatenate((size_tensor / np.sqrt(ratio_tensor[0]),
                        sizes[0] / np.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = np.tile(np.stack((-w, -h, w, h)).T,
                                   (in_height * in_width, 1)) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = np.repeat(np.stack([shift_x, shift_y, shift_x, shift_y],
                         axis=1), boxes_per_pixel, axis=0)
    output = tf.constant(out_grid + anchor_manipulations, dtype=tf.float32)
    return tf.expand_dims(output, axis=0)
```

可以看到，返回的锚框变量 `Y` 的形状（shape）是（批量大小（batch size），锚框个数，4）。

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab mxnet
img = image.imread('../img/catdog.jpg').asnumpy()
h, w = img.shape[:2]

print(h, w)
X = mnp.random.uniform(size=(1, 3, h, w))  # Construct input data
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab pytorch
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = torch.rand(size=(1, 3, h, w))  # Construct input data
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab jax
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = jax.random.uniform(jax.random.PRNGKey(0), shape=(1, 3, h, w))
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

```{.python .input #anchor-generating-multiple-anchor-boxes-2}
#@tab tensorflow
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = tf.random.uniform(shape=(1, 3, h, w))
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

把锚框变量 `Y` 的形状改成（图像高，图像宽，以同一像素为中心的锚框个数，4）之后，我们就能取出以某个指定像素位置为中心的全部锚框。下面我们访问以 (250, 250) 为中心的第一个锚框。它有四个元素：锚框左上角的 $(x, y)$ 轴坐标，以及右下角的 $(x, y)$ 轴坐标。两个轴上的坐标值，分别除以了图像的宽和高。

```{.python .input #anchor-generating-multiple-anchor-boxes-3}
#@tab pytorch, mxnet, jax
boxes = Y.reshape(h, w, 5, 4)
boxes[250, 250, 0, :]
```

```{.python .input #anchor-generating-multiple-anchor-boxes-3}
#@tab tensorflow
boxes = tf.reshape(Y, (h, w, 5, 4))
boxes[250, 250, 0, :]
```

为了把以图像中某一个像素为中心的全部锚框都显示出来，我们定义下面的函数 `show_bboxes`，用来在图像上画出多个边界框。

```{.python .input #anchor-generating-multiple-anchor-boxes-4}
#@save
def show_bboxes(axes, bboxes, labels=None, colors=None):
    """Show bounding boxes."""

    def make_list(obj, default_values=None):
        if obj is None:
            obj = default_values
        elif not isinstance(obj, (list, tuple)):
            obj = [obj]
        return obj

    labels = make_list(labels)
    colors = make_list(colors, ['b', 'g', 'r', 'm', 'c'])
    for i, bbox in enumerate(bboxes):
        color = colors[i % len(colors)]
        rect = d2l.bbox_to_rect(d2l.numpy(bbox), color)
        axes.add_patch(rect)
        if labels and len(labels) > i:
            text_color = 'k' if color == 'w' else 'w'
            axes.text(rect.xy[0], rect.xy[1], labels[i],
                      va='center', ha='center', fontsize=9, color=text_color,
                      bbox=dict(facecolor=color, lw=0))
```

正如刚才所见，变量 `boxes` 里 $x$ 轴和 $y$ 轴的坐标值，已经分别除以了图像的宽和高。画锚框的时候，需要把它们还原成原来的坐标值，因此下面定义变量 `bbox_scale`。现在可以把图像上以 (250, 250) 为中心的全部锚框画出来。可以看到，尺度为 0.75、宽高比为 1 的那个蓝色锚框，很好地围住了图像里的狗。

```{.python .input #anchor-generating-multiple-anchor-boxes-5}
#@tab pytorch, mxnet, jax
d2l.set_figsize()
bbox_scale = d2l.tensor((w, h, w, h))
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, boxes[250, 250, :, :] * bbox_scale,
            ['s=0.75, r=1', 's=0.5, r=1', 's=0.25, r=1', 's=0.75, r=2',
             's=0.75, r=0.5'])
```

```{.python .input #anchor-generating-multiple-anchor-boxes-5}
#@tab tensorflow
d2l.set_figsize()
bbox_scale = tf.constant((w, h, w, h), dtype=tf.float32)
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, boxes[250, 250, :, :] * bbox_scale,
            ['s=0.75, r=1', 's=0.5, r=1', 's=0.25, r=1', 's=0.75, r=2',
             's=0.75, r=0.5'])
```

## 交并比（Intersection over Union (IoU)）

刚才我们说，有一个锚框“很好地”围住了图像里的狗。如果物体的真实边界框是已知的，这里的“很好”该怎样量化？直观上，我们可以度量锚框和真实边界框之间的相似度。我们知道，*Jaccard 指数*（Jaccard index）可以度量两个集合的相似度。给定集合 $\mathcal{A}$ 和 $\mathcal{B}$，它们的 Jaccard 指数是交集的大小除以并集的大小：

$$J(\mathcal{A},\mathcal{B}) = \frac{\left|\mathcal{A} \cap \mathcal{B}\right|}{\left| \mathcal{A} \cup \mathcal{B}\right|}.$$

事实上，任何一个边界框的像素面积都可以看成一个像素集合。这样，两个边界框的相似度就可以用它们像素集合的 Jaccard 指数来度量。对两个边界框，我们通常把它们的 Jaccard 指数称为*交并比*（intersection over union, IoU），也就是相交面积与相并面积之比，如 :numref:`fig_iou` 所示。交并比的取值在 0 和 1 之间：0 表示两个边界框完全不重叠，1 表示两个边界框相等。

![交并比是两个边界框的相交面积与相并面积之比。](../img/iou.svg)
:label:`fig_iou`

本节余下的部分，我们将用交并比来度量锚框与真实边界框之间、以及不同锚框之间的相似度。给定两列锚框或边界框，下面的 `box_iou` 计算这两列之间两两的交并比。

```{.python .input #anchor-intersection-over-union-iou}
#@tab mxnet
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = mnp.maximum(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = mnp.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = (inter_lowerrights - inter_upperlefts).clip(min=0)
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

```{.python .input #anchor-intersection-over-union-iou}
#@tab pytorch
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = (inter_lowerrights - inter_upperlefts).clamp(min=0)
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

```{.python .input #anchor-intersection-over-union-iou}
#@tab jax
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = jnp.maximum(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = jnp.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = jnp.clip(inter_lowerrights - inter_upperlefts, 0)
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

```{.python .input #anchor-intersection-over-union-iou}
#@tab tensorflow
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = tf.maximum(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = tf.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = tf.clip_by_value(inter_lowerrights - inter_upperlefts, 0,
                              float('inf'))
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

## 在训练数据里标注锚框（Labeling Anchor Boxes in Training Data）
:label:`subsec_labeling-anchor-boxes`

在一个训练数据集（training dataset）里，我们把每个锚框都看作一个训练样本（training example）。为了训练目标检测模型，每个锚框都需要*类别*（class）和*偏移量*（offset）两种标签（label）：前者是与该锚框相关的物体的类别，后者是真实边界框相对于该锚框的偏移量。预测时，对每张图像我们生成多个锚框，为所有锚框预测类别和偏移量，再按预测的偏移量调整它们的位置，得到预测的边界框，最后只输出那些满足一定条件的预测边界框。

我们知道，目标检测的训练集（training set）带有*真实边界框*位置的标签，以及这些框所围物体的类别。要给任何一个生成出来的*锚框*做标注，我们参照指派给它的、离它最近的那个真实边界框上已经标好的位置和类别。下面描述一个算法，用来把最近的真实边界框指派给锚框。

### 把真实边界框指派给锚框（Assigning Ground-Truth Bounding Boxes to Anchor Boxes）

给定一张图像，设锚框为 $A_1, A_2, \ldots, A_{n_a}$，真实边界框为 $B_1, B_2, \ldots, B_{n_b}$，其中 $n_a \geq n_b$。定义矩阵 $\mathbf{X} \in \mathbb{R}^{n_a \times n_b}$，它位于第 $i^\textrm{th}$ 行、第 $j^\textrm{th}$ 列的元素 $x_{ij}$，是锚框 $A_i$ 与真实边界框 $B_j$ 的交并比。算法分为以下几步：

1. 找出矩阵 $\mathbf{X}$ 中最大的元素，把它的行指标和列指标分别记为 $i_1$ 和 $j_1$。然后把真实边界框 $B_{j_1}$ 指派给锚框 $A_{i_1}$。这很直观，因为在锚框与真实边界框的所有配对里，$A_{i_1}$ 和 $B_{j_1}$ 是最接近的一对。第一次指派之后，丢掉矩阵 $\mathbf{X}$ 里第 ${i_1}^\textrm{th}$ 行和第 ${j_1}^\textrm{th}$ 列的全部元素。
1. 找出矩阵 $\mathbf{X}$ 中剩余元素里最大的那个，把它的行指标和列指标分别记为 $i_2$ 和 $j_2$。我们把真实边界框 $B_{j_2}$ 指派给锚框 $A_{i_2}$，并丢掉矩阵 $\mathbf{X}$ 里第 ${i_2}^\textrm{th}$ 行和第 ${j_2}^\textrm{th}$ 列的全部元素。
1. 至此，矩阵 $\mathbf{X}$ 里已经有两行两列的元素被丢掉。我们继续做下去，直到矩阵 $\mathbf{X}$ 里 $n_b$ 列的元素全部被丢掉。这时，我们已经给 $n_b$ 个锚框各指派了一个真实边界框。
1. 只遍历剩下的 $n_a - n_b$ 个锚框。例如，对任意锚框 $A_i$，在矩阵 $\mathbf{X}$ 的第 $i^\textrm{th}$ 行里，找出与 $A_i$ 交并比最大的真实边界框 $B_j$，并且只有当这个交并比大于一个预先设定的阈值（threshold）时，才把 $B_j$ 指派给 $A_i$。

我们用一个具体例子来说明上面的算法。如 :numref:`fig_anchor_label`（左）所示，假设矩阵 $\mathbf{X}$ 中的最大值是 $x_{23}$，我们把真实边界框 $B_3$ 指派给锚框 $A_2$。然后丢掉矩阵第 2 行和第 3 列的全部元素，在剩余元素（阴影区域）里找出最大的 $x_{71}$，并把真实边界框 $B_1$ 指派给锚框 $A_7$。接下来，如 :numref:`fig_anchor_label`（中）所示，丢掉矩阵第 7 行和第 1 列的全部元素，在剩余元素（阴影区域）里找出最大的 $x_{54}$，并把真实边界框 $B_4$ 指派给锚框 $A_5$。最后，如 :numref:`fig_anchor_label`（右）所示，丢掉矩阵第 5 行和第 4 列的全部元素，在剩余元素（阴影区域）里找出最大的 $x_{92}$，并把真实边界框 $B_2$ 指派给锚框 $A_9$。此后，我们只需要遍历剩下的锚框 $A_1, A_3, A_4, A_6, A_8$，再按阈值决定要不要给它们指派真实边界框。

![把真实边界框指派给锚框。](../img/anchor-label.svg)
:label:`fig_anchor_label`

这个算法实现在下面的函数 `assign_anchor_to_bbox` 里。请注意，这个例程和下面的函数 `nms` 写成了显式的、逐框的 Python 循环，是为了教学时逐步对照算法；正式代码应当改用向量化的库例程，因为循环里每一次 `argmax` 都会在每次迭代时迫使一次从设备到主机的同步。

:begin_tab:`mxnet`
MXNet 把非极大值抑制（non-maximum suppression, NMS）的这样一个例程提供为 `npx.box_nms`。
:end_tab:

:begin_tab:`pytorch`
PyTorch 把非极大值抑制的这样一个例程提供为 `torchvision.ops.batched_nms`。
:end_tab:

:begin_tab:`jax`
JAX 没有内置的非极大值抑制例程。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 把非极大值抑制的这样一个例程提供为 `tf.image.non_max_suppression`。
:end_tab:

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab mxnet
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # Element x_ij in the i-th row and j-th column is the IoU of the anchor
    # box i and the ground-truth bounding box j
    jaccard = box_iou(anchors, ground_truth)
    # Initialize the tensor to hold the assigned ground-truth bounding box for
    # each anchor
    anchors_bbox_map = mnp.full((num_anchors,), -1, dtype=mnp.int32, device=device)
    # Assign ground-truth bounding boxes according to the threshold
    max_ious, indices = mnp.max(jaccard, axis=1), mnp.argmax(jaccard, axis=1)
    anc_i = mnp.nonzero(max_ious >= iou_threshold)[0]
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    col_discard = mnp.full((num_anchors,), -1)
    row_discard = mnp.full((num_gt_boxes,), -1)
    for _ in range(num_gt_boxes):
        max_idx = int(mnp.argmax(jaccard).item())  # Find the largest IoU
        box_idx = max_idx % num_gt_boxes
        anc_idx = max_idx // num_gt_boxes
        anchors_bbox_map[anc_idx] = box_idx
        jaccard[:, box_idx] = col_discard
        jaccard[anc_idx, :] = row_discard
    return anchors_bbox_map
```

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab pytorch
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # Element x_ij in the i-th row and j-th column is the IoU of the anchor
    # box i and the ground-truth bounding box j
    jaccard = box_iou(anchors, ground_truth)
    # Initialize the tensor to hold the assigned ground-truth bounding box for
    # each anchor
    anchors_bbox_map = torch.full((num_anchors,), -1, dtype=torch.long,
                                  device=device)
    # Assign ground-truth bounding boxes according to the threshold
    max_ious, indices = torch.max(jaccard, dim=1)
    anc_i = torch.nonzero(max_ious >= iou_threshold).reshape(-1)
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    col_discard = torch.full((num_anchors,), -1)
    row_discard = torch.full((num_gt_boxes,), -1)
    for _ in range(num_gt_boxes):
        max_idx = torch.argmax(jaccard)  # Find the largest IoU
        box_idx = (max_idx % num_gt_boxes).long()
        anc_idx = torch.div(max_idx, num_gt_boxes, rounding_mode='floor')
        anchors_bbox_map[anc_idx] = box_idx
        jaccard[:, box_idx] = col_discard
        jaccard[anc_idx, :] = row_discard
    return anchors_bbox_map
```

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab jax
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    jaccard = box_iou(anchors, ground_truth)
    anchors_bbox_map = jnp.full((num_anchors,), -1, dtype=jnp.int32)
    max_ious = jnp.max(jaccard, axis=1)
    indices = jnp.argmax(jaccard, axis=1)
    mask = max_ious >= iou_threshold
    anchors_bbox_map = jnp.where(mask, indices, anchors_bbox_map)
    col_discard = jnp.full((num_anchors,), -1.0)
    row_discard = jnp.full((num_gt_boxes,), -1.0)

    # Use lax.fori_loop so JIT does not unroll (and re-trace) per gt box
    def body(_, carry):
        jaccard, anchors_bbox_map = carry
        max_idx = jnp.argmax(jaccard)
        box_idx = max_idx % num_gt_boxes
        anc_idx = max_idx // num_gt_boxes
        anchors_bbox_map = anchors_bbox_map.at[anc_idx].set(box_idx)
        jaccard = jaccard.at[:, box_idx].set(col_discard)
        jaccard = jaccard.at[anc_idx, :].set(row_discard)
        return (jaccard, anchors_bbox_map)

    _, anchors_bbox_map = jax.lax.fori_loop(
        0, num_gt_boxes, body, (jaccard, anchors_bbox_map))
    return anchors_bbox_map
```

```{.python .input #anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes}
#@tab tensorflow
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # Element x_ij in the i-th row and j-th column is the IoU of the anchor
    # box i and the ground-truth bounding box j
    jaccard = box_iou(anchors, ground_truth)
    # Initialize the tensor to hold the assigned ground-truth bounding box for
    # each anchor
    anchors_bbox_map = np.full((num_anchors,), -1, dtype=np.int32)
    # Assign ground-truth bounding boxes according to the threshold
    max_ious = tf.reduce_max(jaccard, axis=1).numpy()
    indices = tf.argmax(jaccard, axis=1).numpy()
    anc_i = np.nonzero(max_ious >= iou_threshold)[0]
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    # Use a plain Python loop — this runs once per sample, not in training
    col_discard = np.full((num_anchors,), -1.0)
    row_discard = np.full((num_gt_boxes,), -1.0)
    jaccard_np = jaccard.numpy()
    for _ in range(num_gt_boxes):
        max_idx = int(np.argmax(jaccard_np))
        box_idx = max_idx % num_gt_boxes
        anc_idx = max_idx // num_gt_boxes
        anchors_bbox_map[anc_idx] = box_idx
        jaccard_np[:, box_idx] = col_discard
        jaccard_np[anc_idx, :] = row_discard
    return tf.constant(anchors_bbox_map, dtype=tf.int32)
```

### 标注类别与偏移量（Labeling Classes and Offsets）

现在我们可以为每个锚框标注类别和偏移量。设锚框 $A$ 被指派了一个真实边界框 $B$。一方面，锚框 $A$ 的类别将标成 $B$ 的类别。另一方面，锚框 $A$ 的偏移量，将按照 $B$ 与 $A$ 的中心坐标之间的相对位置，以及这两个框之间的相对大小来标注。数据集里不同的框位置和大小各不相同，我们可以对那些相对位置和相对大小做变换，使得到的偏移量分布得更均匀，从而更容易拟合。这里描述一种常用的变换。给定 $A$ 和 $B$ 的中心坐标分别为 $(x_a, y_a)$ 和 $(x_b, y_b)$，它们的宽分别为 $w_a$ 和 $w_b$，高分别为 $h_a$ 和 $h_b$。我们可以把 $A$ 的偏移量标成

$$\left( \frac{ \frac{x_b - x_a}{w_a} - \mu_x }{\sigma_x},
\frac{ \frac{y_b - y_a}{h_a} - \mu_y }{\sigma_y},
\frac{ \log \frac{w_b}{w_a} - \mu_w }{\sigma_w},
\frac{ \log \frac{h_b}{h_a} - \mu_h }{\sigma_h}\right),$$

其中这些常数的默认值是 $\mu_x = \mu_y = \mu_w = \mu_h = 0, \sigma_x=\sigma_y=0.1$，以及 $\sigma_w=\sigma_h=0.2$。这个变换实现在下面的函数 `offset_boxes` 里。

```{.python .input #anchor-labeling-classes-and-offsets-1}
#@save
def offset_boxes(anchors, assigned_bb, eps=1e-6):
    """Transform for anchor box offsets."""
    c_anc = d2l.box_corner_to_center(anchors)
    c_assigned_bb = d2l.box_corner_to_center(assigned_bb)
    offset_xy = 10 * (c_assigned_bb[:, :2] - c_anc[:, :2]) / c_anc[:, 2:]
    offset_wh = 5 * d2l.log(eps + c_assigned_bb[:, 2:] / c_anc[:, 2:])
    offset = d2l.concat([offset_xy, offset_wh], axis=1)
    return offset
```

如果一个锚框没有被指派真实边界框，我们就把它的类别标成“背景”。类别为背景的锚框通常称为*负类*（negative）锚框，其余的称为*正类*（positive）锚框。我们实现下面的函数 `multibox_target`，用真实边界框（参数 `labels`）来给锚框（参数 `anchors`）标注类别和偏移量。这个函数把背景类别设为 0，并把一个新类别的整数下标加 1。

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab mxnet
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    batch_size, anchors = labels.shape[0], anchors.squeeze(0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    device, num_anchors = anchors.device, anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, device)
        bbox_mask = mnp.tile((mnp.expand_dims((anchors_bbox_map >= 0),
                                              axis=-1)), (1, 4)).astype('int32')
        # Initialize class labels and assigned bounding box coordinates with
        # zeros
        class_labels = d2l.zeros(num_anchors, dtype=mnp.int32, device=device)
        assigned_bb = d2l.zeros((num_anchors, 4), dtype=mnp.float32,
                                device=device)
        # Label classes of anchor boxes using their assigned ground-truth
        # bounding boxes. If an anchor box is not assigned any, we label its
        # class as background (the value remains zero)
        indices_true = mnp.nonzero(anchors_bbox_map >= 0)[0]
        bb_idx = anchors_bbox_map[indices_true]
        class_labels[indices_true] = label[bb_idx, 0].astype('int32') + 1
        assigned_bb[indices_true] = label[bb_idx, 1:]
        # Offset transformation
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(offset.reshape(-1))
        batch_mask.append(bbox_mask.reshape(-1))
        batch_class_labels.append(class_labels)
    bbox_offset = d2l.stack(batch_offset)
    bbox_mask = d2l.stack(batch_mask)
    class_labels = d2l.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab pytorch
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    batch_size, anchors = labels.shape[0], anchors.squeeze(0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    device, num_anchors = anchors.device, anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, device)
        bbox_mask = ((anchors_bbox_map >= 0).float().unsqueeze(-1)).repeat(
            1, 4)
        # Initialize class labels and assigned bounding box coordinates with
        # zeros
        class_labels = torch.zeros(num_anchors, dtype=torch.long,
                                   device=device)
        assigned_bb = torch.zeros((num_anchors, 4), dtype=torch.float32,
                                  device=device)
        # Label classes of anchor boxes using their assigned ground-truth
        # bounding boxes. If an anchor box is not assigned any, we label its
        # class as background (the value remains zero)
        indices_true = torch.nonzero(anchors_bbox_map >= 0)
        bb_idx = anchors_bbox_map[indices_true]
        class_labels[indices_true] = label[bb_idx, 0].long() + 1
        assigned_bb[indices_true] = label[bb_idx, 1:]
        # Offset transformation
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(offset.reshape(-1))
        batch_mask.append(bbox_mask.reshape(-1))
        batch_class_labels.append(class_labels)
    bbox_offset = torch.stack(batch_offset)
    bbox_mask = torch.stack(batch_mask)
    class_labels = torch.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab jax
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    anchors = anchors.squeeze(axis=0)
    num_anchors = anchors.shape[0]

    def per_image(label):
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, None)
        bbox_mask = jnp.tile(
            jnp.expand_dims((anchors_bbox_map >= 0).astype(jnp.float32),
                            axis=-1), (1, 4))
        valid = anchors_bbox_map >= 0
        safe_idx = jnp.maximum(anchors_bbox_map, 0)
        class_labels = jnp.where(
            valid, label[safe_idx, 0].astype(jnp.int32) + 1,
            jnp.zeros(num_anchors, dtype=jnp.int32))
        assigned_bb = jnp.where(
            valid[:, None], label[safe_idx, 1:],
            jnp.zeros((num_anchors, 4), dtype=jnp.float32))
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        return offset.reshape(-1), bbox_mask.reshape(-1), class_labels

    # vmap over batch instead of Python for loop: one compiled kernel
    # is reused for every image instead of unrolling 32x
    bbox_offset, bbox_mask, class_labels = jax.vmap(per_image)(labels)
    return (bbox_offset, bbox_mask, class_labels)
```

```{.python .input #anchor-labeling-classes-and-offsets-2}
#@tab tensorflow
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    batch_size, anchors = labels.shape[0], tf.squeeze(anchors, axis=0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    num_anchors = anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, None)
        bbox_mask = tf.tile(
            tf.expand_dims(
                tf.cast(anchors_bbox_map >= 0, dtype=tf.float32), axis=-1),
            [1, 4])
        # Initialize class labels and assigned bounding box coordinates with
        # zeros
        class_labels = tf.zeros(num_anchors, dtype=tf.int32)
        assigned_bb = tf.zeros((num_anchors, 4), dtype=tf.float32)
        # Label classes of anchor boxes using their assigned ground-truth
        # bounding boxes. If an anchor box is not assigned any, we label its
        # class as background (the value remains zero)
        indices_true = tf.cast(
            tf.squeeze(tf.where(anchors_bbox_map >= 0), axis=1), tf.int32)
        bb_idx = tf.gather(anchors_bbox_map, indices_true)
        class_labels = tf.tensor_scatter_nd_update(
            class_labels, tf.expand_dims(indices_true, 1),
            tf.cast(tf.gather(label[:, 0], bb_idx), tf.int32) + 1)
        assigned_bb = tf.tensor_scatter_nd_update(
            assigned_bb, tf.expand_dims(indices_true, 1),
            tf.gather(label[:, 1:], bb_idx))
        # Offset transformation
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(tf.reshape(offset, [-1]))
        batch_mask.append(tf.reshape(bbox_mask, [-1]))
        batch_class_labels.append(class_labels)
    bbox_offset = tf.stack(batch_offset)
    bbox_mask = tf.stack(batch_mask)
    class_labels = tf.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

### 一个例子（An Example）

我们用一个具体例子来说明锚框的标注。我们为已加载图像里的狗和猫定义真实边界框，其中第一个元素是类别（0 表示狗，1 表示猫），其余四个元素是左上角和右下角的 $(x, y)$ 轴坐标（范围在 0 和 1 之间）。我们还构造五个待标注的锚框，用的是左上角和右下角的坐标：$A_0, \ldots, A_4$（下标从 0 开始）。然后把这些真实边界框和锚框画在图像上。

```{.python .input #anchor-an-example-1}
ground_truth = d2l.tensor([[0, 0.1, 0.08, 0.52, 0.92],
                         [1, 0.55, 0.2, 0.9, 0.88]])
anchors = d2l.tensor([[0, 0.1, 0.2, 0.3], [0.15, 0.2, 0.4, 0.4],
                    [0.63, 0.05, 0.88, 0.98], [0.66, 0.45, 0.8, 0.8],
                    [0.57, 0.3, 0.92, 0.9]])

fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, ground_truth[:, 1:] * bbox_scale, ['dog', 'cat'], 'k')
show_bboxes(fig.axes, anchors * bbox_scale, ['0', '1', '2', '3', '4']);
```

使用上面定义的函数 `multibox_target`，我们可以根据狗和猫的真实边界框，给这些锚框标注类别和偏移量。在这个例子里，背景、狗和猫这三个类别的下标分别是 0、1 和 2。下面我们为锚框和真实边界框的样本各增加一个维度。

```{.python .input #anchor-an-example-2}
#@tab mxnet
labels = multibox_target(mnp.expand_dims(anchors, axis=0),
                         mnp.expand_dims(ground_truth, axis=0))
```

```{.python .input #anchor-an-example-2}
#@tab pytorch
labels = multibox_target(anchors.unsqueeze(dim=0),
                         ground_truth.unsqueeze(dim=0))
```

```{.python .input #anchor-an-example-2}
#@tab jax
labels = multibox_target(jnp.expand_dims(anchors, axis=0),
                         jnp.expand_dims(ground_truth, axis=0))
```

```{.python .input #anchor-an-example-2}
#@tab tensorflow
labels = multibox_target(tf.expand_dims(anchors, axis=0),
                         tf.expand_dims(ground_truth, axis=0))
```

返回结果里有三项，全都是张量（tensor）格式。第三项包含输入锚框被标注的类别。

下面我们根据图像里锚框和真实边界框的位置，分析返回的类别标签。首先，在锚框与真实边界框的所有配对里，锚框 $A_4$ 和猫的真实边界框的交并比最大。因此 $A_4$ 的类别被标成猫。去掉包含 $A_4$ 或猫的真实边界框的那些配对之后，在剩下的配对里，锚框 $A_1$ 和狗的真实边界框这一对的交并比最大。所以 $A_1$ 的类别被标成狗。接下来要遍历剩下的三个尚未标注的锚框：$A_0$、$A_2$ 和 $A_3$。对 $A_0$，交并比最大的真实边界框属于狗，但交并比低于预先设定的阈值（0.5），所以类别被标成背景；对 $A_2$，交并比最大的真实边界框属于猫，而且交并比超过了阈值，所以类别被标成猫；对 $A_3$，交并比最大的真实边界框属于猫，但数值低于阈值，所以类别被标成背景。

```{.python .input #anchor-an-example-3}
labels[2]
```

返回的第二项是一个掩码（mask）变量，形状为（批量大小，锚框个数的四倍）。掩码变量里每四个元素，对应每个锚框的四个偏移量。既然我们不关心背景的检测，这个负类的偏移量就不应当影响目标函数（objective function）。通过逐元素（elementwise）乘法，掩码变量里的零会在计算目标函数之前滤掉负类的偏移量。

```{.python .input #anchor-an-example-4}
labels[1]
```

返回的第一项包含为每个锚框标注的四个偏移量。注意，负类锚框的偏移量被标成零。

```{.python .input #anchor-an-example-5}
labels[0]
```

## 使用非极大值抑制预测边界框（Predicting Bounding Boxes with Non-Maximum Suppression）
:label:`subsec_predicting-bounding-boxes-nms`

预测时，我们为图像生成多个锚框，并为每个锚框预测类别和偏移量。于是，一个*预测边界框*（predicted bounding box）就由一个锚框及其预测偏移量得到。下面我们实现函数 `offset_inverse`，它以锚框和偏移量预测为输入，施加偏移量的逆变换，返回预测边界框的坐标。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-1}
#@save
def offset_inverse(anchors, offset_preds):
    """Predict bounding boxes based on anchor boxes with predicted offsets."""
    anc = d2l.box_corner_to_center(anchors)
    pred_bbox_xy = (offset_preds[:, :2] * anc[:, 2:] / 10) + anc[:, :2]
    pred_bbox_wh = d2l.exp(offset_preds[:, 2:] / 5) * anc[:, 2:]
    pred_bbox = d2l.concat((pred_bbox_xy, pred_bbox_wh), axis=1)
    predicted_bbox = d2l.box_center_to_corner(pred_bbox)
    return predicted_bbox
```

锚框很多的时候，围绕同一个物体，可能会输出许多相似的（有明显重叠的）预测边界框。为了简化输出，我们可以用*非极大值抑制*把属于同一个物体的相似预测边界框合并起来。

非极大值抑制是这样工作的。对一个预测边界框 $B$，目标检测模型为每个类别计算预测的似然（likelihood）。把最大的那个预测似然记为 $p$，与这个概率对应的类别就是 $B$ 的预测类别。具体地说，我们把 $p$ 称为预测边界框 $B$ 的*置信度*（confidence）（即得分（score））。在同一张图像上，所有预测为非背景的边界框按置信度从高到低排序，生成一个列表 $L$。然后我们按下面的步骤处理这个排好序的列表 $L$：

1. 从 $L$ 里选出置信度最高的预测边界框 $B_1$ 作为基准，并把 $L$ 里所有与 $B_1$ 的交并比超过预先设定阈值 $\epsilon$ 的、非基准的预测边界框去掉。此时 $L$ 保留了置信度最高的那个预测边界框，但丢掉了与它过于相似的其他框。简而言之，置信度得分*并非最大*的那些被*抑制*了。
1. 从 $L$ 里选出置信度次高的预测边界框 $B_2$ 作为另一个基准，并把 $L$ 里所有与 $B_2$ 的交并比超过 $\epsilon$ 的、非基准的预测边界框去掉。
1. 重复上面的过程，直到 $L$ 里的所有预测边界框都做过基准。这时，$L$ 里任意一对预测边界框的交并比都低于阈值 $\epsilon$，因此没有任何一对彼此过于相似。
1. 输出列表 $L$ 里的全部预测边界框。

下面的函数 `nms` 把置信度得分按降序排序，并返回它们的下标。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab mxnet
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    B = scores.argsort()[::-1]
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.size > 0:
        i = B[0]
        keep.append(i)
        if B.size == 1: break
        iou = box_iou(boxes[i, :].reshape(-1, 4),
                      boxes[B[1:], :].reshape(-1, 4)).reshape(-1)
        inds = mnp.nonzero(iou <= iou_threshold)[0]
        B = B[inds + 1]
    return mnp.array(keep, dtype=mnp.int32, device=boxes.device)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab pytorch
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    B = torch.argsort(scores, dim=-1, descending=True)
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.numel() > 0:
        i = B[0]
        keep.append(i)
        if B.numel() == 1: break
        iou = box_iou(boxes[i, :].reshape(-1, 4),
                      boxes[B[1:], :].reshape(-1, 4)).reshape(-1)
        inds = torch.nonzero(iou <= iou_threshold).reshape(-1)
        B = B[inds + 1]
    return d2l.tensor(keep, device=boxes.device)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab jax
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    # Work in NumPy so the Python while-loop isn't forcing a host/device
    # sync every iteration.
    boxes_np = np.asarray(boxes)
    B = np.argsort(-np.asarray(scores))
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.size > 0:
        i = int(B[0])
        keep.append(i)
        if B.size == 1: break
        rest = B[1:]
        # Pairwise IoU between box i and every remaining box, in NumPy
        box_i, rest_boxes = boxes_np[i], boxes_np[rest]
        lt = np.maximum(box_i[:2], rest_boxes[:, :2])
        rb = np.minimum(box_i[2:], rest_boxes[:, 2:])
        inter = np.clip(rb - lt, 0, None).prod(axis=1)
        area_i = (box_i[2:] - box_i[:2]).prod()
        area_rest = (rest_boxes[:, 2:] - rest_boxes[:, :2]).prod(axis=1)
        iou = inter / (area_i + area_rest - inter)
        B = rest[iou <= iou_threshold]
    return jnp.array(keep, dtype=jnp.int32)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-2}
#@tab tensorflow
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    # Work in NumPy so the Python while-loop isn't forcing a host/device
    # sync every iteration.
    boxes_np = np.asarray(boxes)
    B = np.argsort(-np.asarray(scores))
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.size > 0:
        i = int(B[0])
        keep.append(i)
        if B.size == 1: break
        rest = B[1:]
        # Pairwise IoU between box i and every remaining box, in NumPy
        box_i, rest_boxes = boxes_np[i], boxes_np[rest]
        lt = np.maximum(box_i[:2], rest_boxes[:, :2])
        rb = np.minimum(box_i[2:], rest_boxes[:, 2:])
        inter = np.clip(rb - lt, 0, None).prod(axis=1)
        area_i = (box_i[2:] - box_i[:2]).prod()
        area_rest = (rest_boxes[:, 2:] - rest_boxes[:, :2]).prod(axis=1)
        iou = inter / (area_i + area_rest - inter)
        B = rest[iou <= iou_threshold]
    return tf.constant(keep, dtype=tf.int32)
```

我们定义下面的 `multibox_detection`，把非极大值抑制用到预测边界框上。如果觉得这个实现有点复杂，不必担心：实现之后，我们马上用一个具体例子说明它是怎样工作的。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab mxnet
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    device, batch_size = cls_probs.device, cls_probs.shape[0]
    anchors = mnp.squeeze(anchors, axis=0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = mnp.max(cls_prob[1:], 0), mnp.argmax(cls_prob[1:], 0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = mnp.arange(num_anchors, dtype=mnp.int32, device=device)
        combined = d2l.concat((keep, all_idx))
        unique, counts = mnp.unique(combined, return_counts=True)
        non_keep = unique[counts == 1]
        all_id_sorted = d2l.concat((keep, non_keep))
        class_id[non_keep] = -1
        class_id = class_id[all_id_sorted].astype('float32')
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = (conf < pos_threshold)
        class_id[below_min_idx] = -1
        conf[below_min_idx] = 1 - conf[below_min_idx]
        pred_info = d2l.concat((mnp.expand_dims(class_id, axis=1),
                                mnp.expand_dims(conf, axis=1),
                                predicted_bb), axis=1)
        out.append(pred_info)
    return d2l.stack(out)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab pytorch
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    device, batch_size = cls_probs.device, cls_probs.shape[0]
    anchors = anchors.squeeze(0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = torch.max(cls_prob[1:], 0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = torch.arange(num_anchors, dtype=torch.long, device=device)
        combined = torch.cat((keep, all_idx))
        uniques, counts = combined.unique(return_counts=True)
        non_keep = uniques[counts == 1]
        all_id_sorted = torch.cat((keep, non_keep))
        class_id[non_keep] = -1
        class_id = class_id[all_id_sorted]
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = (conf < pos_threshold)
        class_id[below_min_idx] = -1
        conf[below_min_idx] = 1 - conf[below_min_idx]
        pred_info = torch.cat((class_id.unsqueeze(1),
                               conf.unsqueeze(1),
                               predicted_bb), dim=1)
        out.append(pred_info)
    return d2l.stack(out)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab jax
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    batch_size = cls_probs.shape[0]
    anchors = anchors.squeeze(axis=0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = jnp.max(cls_prob[1:], axis=0), jnp.argmax(
            cls_prob[1:], axis=0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = jnp.arange(num_anchors, dtype=jnp.int32)
        combined = jnp.concatenate((keep, all_idx))
        unique, counts = jnp.unique(combined, return_counts=True)
        non_keep = unique[counts == 1]
        all_id_sorted = jnp.concatenate((keep, non_keep))
        class_id = class_id.at[non_keep].set(-1)
        class_id = class_id[all_id_sorted].astype(jnp.float32)
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = (conf < pos_threshold)
        class_id = jnp.where(below_min_idx, -1, class_id)
        conf = jnp.where(below_min_idx, 1 - conf, conf)
        pred_info = jnp.concatenate((jnp.expand_dims(class_id, axis=1),
                                     jnp.expand_dims(conf, axis=1),
                                     predicted_bb), axis=1)
        out.append(pred_info)
    return jnp.stack(out)
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-3}
#@tab tensorflow
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    batch_size = cls_probs.shape[0]
    anchors = tf.squeeze(anchors, axis=0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob = cls_probs[i]
        offset_pred = tf.reshape(offset_preds[i], (-1, 4))
        conf = tf.reduce_max(cls_prob[1:], axis=0)
        class_id = tf.cast(tf.argmax(cls_prob[1:], axis=0), tf.int32)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = tf.cast(tf.range(num_anchors), tf.int32)
        combined = tf.concat((keep, all_idx), axis=0)
        unique, _, counts = tf.unique_with_counts(combined)
        non_keep = tf.boolean_mask(unique, counts == 1)
        all_id_sorted = tf.concat((keep, non_keep), axis=0)
        # Set non-kept boxes' class to -1
        updates = tf.fill([tf.shape(non_keep)[0]], -1)
        class_id = tf.tensor_scatter_nd_update(
            class_id, tf.expand_dims(non_keep, 1), updates)
        class_id = tf.cast(tf.gather(class_id, all_id_sorted), tf.float32)
        conf = tf.gather(conf, all_id_sorted)
        predicted_bb = tf.gather(predicted_bb, all_id_sorted)
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = conf < pos_threshold
        class_id = tf.where(below_min_idx, tf.fill(tf.shape(class_id), -1.0),
                            class_id)
        conf = tf.where(below_min_idx, 1 - conf, conf)
        pred_info = tf.concat((tf.expand_dims(class_id, axis=1),
                               tf.expand_dims(conf, axis=1),
                               predicted_bb), axis=1)
        out.append(pred_info)
    return tf.stack(out)
```

现在把上面的实现用到一个有四个锚框的具体例子上。为简单起见，我们假设预测的偏移量全都是零。这意味着预测边界框就是锚框。对背景、狗和猫中的每一个类别，我们也定义它的预测似然。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-4}
#@tab pytorch, mxnet, jax
anchors = d2l.tensor([[0.1, 0.08, 0.52, 0.92], [0.08, 0.2, 0.56, 0.95],
                      [0.15, 0.3, 0.62, 0.91], [0.55, 0.2, 0.9, 0.88]])
offset_preds = d2l.tensor([0] * d2l.size(anchors))
cls_probs = d2l.tensor([[0] * 4,  # Predicted background likelihood 
                      [0.9, 0.8, 0.7, 0.1],  # Predicted dog likelihood 
                      [0.1, 0.2, 0.3, 0.9]])  # Predicted cat likelihood
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-4}
#@tab tensorflow
anchors = d2l.tensor([[0.1, 0.08, 0.52, 0.92], [0.08, 0.2, 0.56, 0.95],
                      [0.15, 0.3, 0.62, 0.91], [0.55, 0.2, 0.9, 0.88]])
# Use float zeros so offset_inverse arithmetic stays in float32
offset_preds = tf.zeros(d2l.size(anchors), dtype=tf.float32)
cls_probs = d2l.tensor([[0] * 4,  # Predicted background likelihood 
                      [0.9, 0.8, 0.7, 0.1],  # Predicted dog likelihood 
                      [0.1, 0.2, 0.3, 0.9]])  # Predicted cat likelihood
```

我们可以把这些预测边界框连同它们的置信度画在图像上。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-5}
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, anchors * bbox_scale,
            ['dog=0.9', 'dog=0.8', 'dog=0.7', 'cat=0.9'])
```

现在可以调用函数 `multibox_detection` 来执行非极大值抑制，阈值设为 0.5。注意，我们在张量输入里为样本增加了一个维度。

可以看到，返回结果的形状是（批量大小，锚框个数，6）。最里面那一维的六个元素，给出同一个预测边界框的输出信息。第一个元素是预测的类别下标，从 0 开始（0 是狗，1 是猫）。值 -1 表示背景，或者在非极大值抑制中被移除。第二个元素是预测边界框的置信度。其余四个元素分别是预测边界框左上角和右下角的 $(x, y)$ 轴坐标（范围在 0 和 1 之间）。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab mxnet
output = multibox_detection(mnp.expand_dims(cls_probs, axis=0),
                            mnp.expand_dims(offset_preds, axis=0),
                            mnp.expand_dims(anchors, axis=0),
                            nms_threshold=0.5)
output
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab pytorch
output = multibox_detection(cls_probs.unsqueeze(dim=0),
                            offset_preds.unsqueeze(dim=0),
                            anchors.unsqueeze(dim=0),
                            nms_threshold=0.5)
output
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab jax
output = multibox_detection(jnp.expand_dims(cls_probs, axis=0),
                            jnp.expand_dims(offset_preds, axis=0),
                            jnp.expand_dims(anchors, axis=0),
                            nms_threshold=0.5)
output
```

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-6}
#@tab tensorflow
output = multibox_detection(tf.expand_dims(cls_probs, axis=0),
                            tf.expand_dims(offset_preds, axis=0),
                            tf.expand_dims(anchors, axis=0),
                            nms_threshold=0.5)
output
```

去掉类别为 -1 的那些预测边界框之后，我们就可以输出非极大值抑制所保留的最终预测边界框。

```{.python .input #anchor-predicting-bounding-boxes-with-non-maximum-suppression-7}
fig = d2l.plt.imshow(img)
for i in d2l.numpy(output[0]):
    if i[0] == -1:
        continue
    label = ('dog=', 'cat=')[int(i[0])] + str(i[1])
    show_bboxes(fig.axes, [d2l.tensor(i[2:]) * bbox_scale], label)
```

实践中，甚至可以在做非极大值抑制之前，就去掉置信度较低的预测边界框，从而减少这个算法里的计算。我们也可以对非极大值抑制的输出再做后处理，例如在最终输出里只保留置信度较高的结果。

## 小结

* 我们以图像的每个像素为中心，生成不同形状的锚框。
* 交并比，也称 Jaccard 指数，度量两个边界框的相似度。它是相交面积与相并面积之比。
* 在训练集里，每个锚框需要两种标签。一种是与该锚框相关的物体的类别，另一种是真实边界框相对于该锚框的偏移量。
* 预测时，我们可以用非极大值抑制去掉相似的预测边界框，从而简化输出。


## 练习

1. 改变函数 `multibox_prior` 里 `sizes` 和 `ratios` 的值。生成的锚框有什么变化？
1. 构造并可视化两个交并比为 0.5 的边界框。它们彼此怎样重叠？
1. 修改 :numref:`subsec_labeling-anchor-boxes` 和 :numref:`subsec_predicting-bounding-boxes-nms` 里的变量 `anchors`。结果会怎样变化？
1. 非极大值抑制是一种贪心（greedy）算法，它通过*去掉*预测边界框来抑制它们。这些被去掉的框里，有没有可能其实是有用的？怎样修改这个算法，才能*软*地抑制？可以参考 Soft-NMS :cite:`Bodla.Singh.Chellappa.ea.2017`。
1. 非极大值抑制能不能改成学出来的，而不是手工设计的？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/370)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1603)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1603)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1603)
:end_tab:

<!-- slides -->

::: {.slide title="锚框（Anchor Boxes）"}
一个稠密检测器不应当在每个位置都从头回归任意的框。**锚框**把这个问题变成围绕结构化候选框的残差（residual）回归。

1. 把锚框安放到空间位置上，通常是特征图（feature map）的格子，再映射回图像坐标。
2. 对每个锚框，预测**类别**和框的**偏移量**。
3. 前向传播（forward pass）之后，**非极大值抑制**剪掉互相重叠的高置信度预测。

这是 SSD、RetinaNet，以及 Faster R-CNN 里候选区域（region proposal）网络的核心。有些现代检测器是无锚框（anchor-free）的，但同样的想法——稠密分类（classification）、定位（localization）和非极大值抑制——仍然处于中心位置。
:::

::: {.slide title="准备（Setup）"}
@anchor-anchor-boxes
:::

::: {.slide title="坐标与特征图（Coordinates and feature maps）"}
把三种坐标系分开：

- **图像坐标：** 以像素度量的框的角点或中心；
- **特征图格子：** 卷积神经网络（convolutional neural network, CNN）下采样（downsampling）之后的位置，每一个都在图像里有一个感受野（receptive field）；
- **归一化的锚框：** 相对于图像宽高，或者相对于特征图步幅（stride）来参数化的候选框。

在示意代码里，我们为了看得清楚，在图像像素上生成锚框。在实际的检测器里，锚框通常绑在特征图的位置上，这样每一次预测都用到局部的感受野。
:::

::: {.slide title="生成锚框（Generating anchors）"}
在每个像素中心，为 $n$ 个尺度和 $m$ 个宽高比生成框——但只保留那些用到最小尺度或最小宽高比的组合，于是每个像素得到 $n + m - 1$ 个框（而不是 $nm$ 个）：

$$\text{anchor width} = w s\sqrt{r}, \quad \text{anchor height} = h s / \sqrt{r}.$$

@-anchor-generating-multiple-anchor-boxes-1[1-13]
:::

::: {.slide title="生成锚框：中心与大小（Generating anchors: centers and sizes）"}
锚框的中心落在归一化坐标下的像素中心；宽和高遵循上面的公式：

@-anchor-generating-multiple-anchor-boxes-1[15-27]
:::

::: {.slide title="生成锚框：角点（Generating anchors: corners）"}
把每个中心和它的 $n + m - 1$ 组半宽、半高配对；相加得到的就是角点 $(x_1, y_1, x_2, y_2)$：

@-anchor-generating-multiple-anchor-boxes-1[28-37]
:::

::: {.slide title="锚框张量的形状（Anchor tensor shape）"}
对一张 $h \times w$ 的特征图，锚框总数为 $hw(n+m-1)$。存成形状为 `(1, num_anchors, 4)` 的张量：

@anchor-generating-multiple-anchor-boxes-2

. . .

@anchor-generating-multiple-anchor-boxes-3
:::

::: {.slide title="绘制边界框（Drawing boxes）"}
`show_bboxes` 在 matplotlib 的坐标轴上画出一列框，标签可选：

@-anchor-generating-multiple-anchor-boxes-4
:::

::: {.slide title="一个像素上的锚框（Anchors at one pixel）"}
把以单个像素为中心的 $n + m - 1$ 个锚框画出来——尺度和宽高比各不相同：

@anchor-generating-multiple-anchor-boxes-5
:::

::: {.slide title="交并比（Intersection over Union）"}
我们需要一个两个框之间的相似度，才知道哪个锚框对应哪一个真实框。

$$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}.$$

![交并比 = 相交面积 / 相并面积。](../img/iou.svg){width=42%}
:::

::: {.slide title="交并比（续）（Intersection over Union (cont.)）"}
`box_iou` 一次算出两列框之间全部的两两交并比，结果是一个 $(n_1, n_2)$ 矩阵：

@anchor-intersection-over-union-iou
:::

::: {.slide title="把锚框匹配到真实框（Matching anchors to ground truth）"}
对每个锚框，决定它应当学习去预测哪一个真实框（如果有的话）。常用规则：按最高交并比做贪心指派，并用一个阈值（例如 0.5）来判定“正”匹配：

![按交并比把锚框指派给真实框。](../img/anchor-label.svg){width=58%}
:::

::: {.slide title="把锚框匹配到真实框（续）（Matching anchors to ground truth (cont.)）"}
@anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes
:::

::: {.slide title="标签与偏移量（Labels and offsets）"}
一个匹配上的锚框要学习：

- **类别** = 真实类别。
- **偏移量** = 锚框与真实框之间经过参数化的残差，并按每个分量的均值和标准差做归一化（normalization）：

$$\Big(\frac{(x_b{-}x_a)/w_a - \mu_x}{\sigma_x},\; \frac{(y_b{-}y_a)/h_a - \mu_y}{\sigma_y},\; \frac{\log(w_b/w_a) - \mu_w}{\sigma_w},\; \frac{\log(h_b/h_a) - \mu_h}{\sigma_h}\Big).$$

宽和高上的对数尺度，让小框和大框的梯度（gradient）都保持稳定。

@anchor-labeling-classes-and-offsets-1
:::

::: {.slide title="标注的实现（Labeling implementation）"}
@anchor-labeling-classes-and-offsets-2
:::

::: {.slide title="一个算例（Worked example）"}
手工指定真实框（狗、猫）和几个锚框，再把它们画出来：

@anchor-an-example-1
:::

::: {.slide title="算例：运行标注程序（Worked example: run the labeler）"}
运行标注程序。它返回偏移量、一个偏移量掩码和类别标签；类别标签 0 表示背景，正类标签则都加了 1：

@anchor-an-example-2

. . .

@anchor-an-example-3
:::

::: {.slide title="算例：掩码与偏移量（Worked example: masks and offsets）"}
偏移量掩码把那些不应当计入定位损失（loss）的锚框清成零；背景锚框的偏移量为零。

@anchor-an-example-4

. . .

@anchor-an-example-5
:::

::: {.slide title="反过来：偏移量到预测框（Inverse: offset → predicted box）"}
推理（inference）时，网络吐出类别得分和偏移量的增量；把偏移量反过来，就恢复出预测框：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-1
:::

::: {.slide title="非极大值抑制（Non-maximum suppression (NMS)）"}
单个物体会生成许多高置信度的锚框。非极大值抑制留下得分最高的那一个，并抑制任何与它满足 $\text{IoU} > \tau$ 的框：

1. 按置信度给框排序。
2. 留下当前最靠前的框。
3. 去掉与它的交并比超过 $\tau$ 的、得分更低的框。
4. 重复，直到没有候选剩下。
:::

::: {.slide title="代码里的非极大值抑制（NMS in code）"}
`nms` 返回被留下的框的下标，得分最高的在最前面：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-2
:::

::: {.slide title="带非极大值抑制的检测（Detection with NMS）"}
`multibox_detection`：把偏移量反过来，运行非极大值抑制，并把被丢掉的框标成 $-1$：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-3
:::

::: {.slide title="非极大值抑制的演示（NMS demo）"}
四个互相重叠的预测。同一个物体上得分较低的框应当消失；另一个物体上的框则留下来：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-4
:::

::: {.slide title="非极大值抑制的演示（续）（NMS demo (cont.)）"}
非极大值抑制之前的全部四个预测：三个狗的框，一个猫的框。

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-5
:::

::: {.slide title="端到端的输出（End-to-end output）"}
输出的每一行是 `(class_id, confidence, x1, y1, x2, y2)`。类别为 `-1` 的行已经被抑制或滤掉；剩下的行就是检测器最终的框。

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-6
:::

::: {.slide title="端到端的输出（续）（End-to-end output (cont.)）"}
只画那些留下来的框，每个物体就剩下一个框：

@anchor-predicting-bounding-boxes-with-non-maximum-suppression-7
:::

::: {.slide title="回顾（Recap）"}
- 锚框，就是密铺的候选矩形；网络对每个锚框预测类别和偏移量。
- 交并比驱动真实框的指派。
- 偏移量的参数化（中心位移按宽度归一化，大小用对数尺度）使回归（regression）保持稳定。
- 推理时的非极大值抑制，把多余的高分预测修剪成每个物体一个框。
- 整条流水线（pipeline）是 SSD（下一组幻灯片）以及 Faster R-CNN 内部区域候选网络的基底。
:::
