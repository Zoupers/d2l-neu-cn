# 区域卷积神经网络（Region-based CNNs (R-CNNs)）
:label:`sec_rcnn`

除了 :numref:`sec_ssd` 里描述的单发多框检测（single shot multibox detection, SSD），区域卷积神经网络（region-based CNN, R-CNN），也称带 CNN 特征的区域（regions with CNN features），也是把深度学习（deep learning）用于目标检测（object detection）的许多开创性方法之一 :cite:`Girshick.Donahue.Darrell.ea.2014`。本节将介绍 R-CNN 及其一系列改进：快速 R-CNN（fast R-CNN） :cite:`Girshick.2015`、更快的 R-CNN（faster R-CNN） :cite:`Ren.He.Girshick.ea.2015`，以及掩码 R-CNN（mask R-CNN） :cite:`He.Gkioxari.Dollar.ea.2017`。由于篇幅有限，我们只关注这些模型（model）的设计。

## R-CNN

*区域卷积神经网络*先从输入图像里提取许多（例如 2000 个）*候选区域*（region proposal）（例如锚框（anchor box）也可以看成候选区域），并标注它们的类别（class）和边界框（bounding box）（例如偏移量（offset）） :cite:`Girshick.Donahue.Darrell.ea.2014`。然后用一个卷积神经网络（convolutional neural network, CNN）对每个候选区域做前向传播（forward propagation），以提取它的特征（feature）。接下来，每个候选区域的特征被用来预测这个候选区域的类别和边界框。

![R-CNN 模型。](../img/r-cnn.svg)
:label:`fig_r-cnn`

:numref:`fig_r-cnn` 画出了 R-CNN 模型。更具体地说，R-CNN 由下面四步组成：

1. 在输入图像上做*选择性搜索*（selective search），提取多个高质量的候选区域 :cite:`Uijlings.Van-De-Sande.Gevers.ea.2013`。这些被提出的区域通常在多个尺度上选出，形状和大小各不相同。每个候选区域都会被标上一个类别和一个真实边界框（ground-truth bounding box）。
1. 选一个预训练（pretrained）的 CNN，并在输出层之前把它截断。把每个候选区域缩放到网络所要求的输入大小，再通过前向传播输出为该候选区域提取的特征。
1. 把每个候选区域提取出的特征和标注的类别当作一个样本。训练多个支持向量机（support vector machine）来对物体分类，其中每个支持向量机单独判断该样本是否含有某一个特定类别。
1. 把每个候选区域提取出的特征和标注的边界框当作一个样本。训练一个线性回归（linear regression）模型来预测真实边界框。

尽管 R-CNN 模型用预训练的 CNN 有效地提取了图像特征，它却很慢。想象一下，我们从一张输入图像里选出数以千计的候选区域：这就需要数千次 CNN 前向传播才能完成目标检测。如此巨大的计算量，使 R-CNN 无法在实际应用里被广泛使用。

## 快速 R-CNN（Fast R-CNN）

R-CNN 的主要性能瓶颈在于：每个候选区域都要单独做一次 CNN 前向传播，计算并不共享。由于这些区域通常互相重叠，各自提取特征会带来大量重复计算。*快速 R-CNN* 相对 R-CNN 的一项主要改进是：CNN 的前向传播只在整张图像上做一次 :cite:`Girshick.2015`。

![快速 R-CNN 模型。](../img/fast-rcnn.svg)
:label:`fig_fast_r-cnn`

:numref:`fig_fast_r-cnn` 描述了快速 R-CNN 模型。它的主要计算如下：

1. 与 R-CNN 相比，快速 R-CNN 里用于提取特征的 CNN，输入是整张图像，而不是一个个候选区域。而且这个 CNN 是可训练的。给定一张输入图像，设 CNN 输出的形状（shape）为 $1 \times c \times h_1 \times w_1$。
1. 设选择性搜索生成 $n$ 个候选区域。这些形状各异的候选区域，在 CNN 的输出上标出形状各异的感兴趣区域（region of interest）。然后这些感兴趣区域再进一步提取相同形状的特征（比如说，指定高为 $h_2$、宽为 $w_2$），以便于拼接。为此，快速 R-CNN 引入了*感兴趣区域池化*（region of interest pooling, RoI pooling）层：把 CNN 的输出和候选区域输入这一层，输出为所有候选区域进一步提取、并拼接起来的形状为 $n \times c \times h_2 \times w_2$ 的特征。
1. 用一个全连接层（fully connected layer），把拼接后的特征变换成形状为 $n \times d$ 的输出，其中 $d$ 取决于模型的设计。
1. 为 $n$ 个候选区域中的每一个预测类别和边界框。更具体地说，在类别预测和边界框预测里，分别把全连接层的输出变换成形状为 $n \times q$ 的输出（$q$ 是类别数）和形状为 $n \times 4$ 的输出。类别预测使用 softmax 回归（softmax regression）。

快速 R-CNN 提出的感兴趣区域池化层，不同于 :numref:`sec_pooling` 里介绍的池化层（pooling layer）。在池化层里，我们通过指定池化窗口的大小、填充（padding）和步幅（stride）来间接控制输出形状。相反，在感兴趣区域池化层里，我们可以直接指定输出形状。

例如，我们把每个区域的输出高和宽分别指定为 $h_2$ 和 $w_2$。对任意一个形状为 $h \times w$ 的感兴趣区域窗口，这个窗口被划分成 $h_2 \times w_2$ 的子窗口网格，其中每个子窗口的形状大约是 $(h/h_2) \times (w/w_2)$。实践中，任何子窗口的高和宽都要向上取整，并把最大的元素当作该子窗口的输出。因此，即使感兴趣区域的形状不同，感兴趣区域池化层也能提取出相同形状的特征。

作为一个说明性的例子，在 :numref:`fig_roi` 里，左上角的 $3\times 3$ 感兴趣区域被选在一张 $4 \times 4$ 的输入上。对这个感兴趣区域，我们用一个 $2\times 2$ 的感兴趣区域池化层得到 $2\times 2$ 的输出。注意，划分出的四个子窗口分别含有元素 0、1、4 和 5（5 是最大的）；2 和 6（6 是最大的）；8 和 9（9 是最大的）；以及 10。

![一张 $2\times 2$ 的感兴趣区域池化层。](../img/roi.svg)
:label:`fig_roi`

下面我们演示感兴趣区域池化层的计算。设 CNN 提取出的特征 `X` 的高和宽都是 4，并且只有一个通道（channel）。

```{.python .input #rcnn-fast-r-cnn-1}
#@tab mxnet
from mxnet import np, npx

npx.set_np()

X = np.arange(16).reshape(1, 1, 4, 4)
X
```

```{.python .input #rcnn-fast-r-cnn-1}
#@tab pytorch
import torch
import torchvision

X = torch.arange(16.).reshape(1, 1, 4, 4)
X
```

```{.python .input #rcnn-fast-r-cnn-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #rcnn-fast-r-cnn-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #rcnn-fast-r-cnn-4}
#@tab jax
X = jnp.arange(16.).reshape(1, 1, 4, 4)
X
```

```{.python .input #rcnn-fast-r-cnn-4}
#@tab tensorflow
# TF uses NHWC; we store the 4x4 feature map as (1, 4, 4, 1)
X = tf.cast(tf.reshape(tf.range(16), (1, 4, 4, 1)), tf.float32)
X
```

再设输入图像的高和宽都是 40 个像素，并且选择性搜索在这张图像上生成两个候选区域。每个候选区域表示成五个元素：它的物体类别，后面跟着左上角和右下角的 $(x, y)$ 坐标。

```{.python .input #rcnn-fast-r-cnn-2}
#@tab mxnet
rois = np.array([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]])
```

```{.python .input #rcnn-fast-r-cnn-2}
#@tab pytorch
rois = torch.Tensor([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]])
```

```{.python .input #rcnn-fast-r-cnn-2}
#@tab jax
rois = jnp.array([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]])
```

```{.python .input #rcnn-fast-r-cnn-2}
#@tab tensorflow
rois = np.array([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]], dtype=np.float32)
```

因为 `X` 的高和宽是输入图像高和宽的 $1/10$，这两个候选区域的坐标按指定的参数 `spatial_scale` 乘以 0.1。然后这两个感兴趣区域在 `X` 上分别标成 `X[:, :, 0:3, 0:3]` 和 `X[:, :, 1:4, 0:4]`。最后，在 $2\times 2$ 的感兴趣区域池化里，每个感兴趣区域被划分成子窗口的网格，以进一步提取相同形状 $2\times 2$ 的特征。

:begin_tab:`tensorflow`
TensorFlow 以 NHWC 布局存储 `X`，因此这些区域是 `X[:, 0:3, 0:3, :]` 和 `X[:, 1:4, 0:4, :]`。
:end_tab:

```{.python .input #rcnn-fast-r-cnn-3}
#@tab mxnet
npx.roi_pooling(X, rois, pooled_size=(2, 2), spatial_scale=0.1)
```

```{.python .input #rcnn-fast-r-cnn-3}
#@tab pytorch
torchvision.ops.roi_pool(X, rois, output_size=(2, 2), spatial_scale=0.1)
```

```{.python .input #rcnn-fast-r-cnn-3}
#@tab jax
# JAX does not have a built-in ROI pooling operator, so we implement it
def roi_pool(X, rois, pooled_size, spatial_scale):
    c, height, width = X.shape[1:]
    ph, pw = pooled_size
    outputs = []
    for roi in np.asarray(rois):
        batch_idx = int(roi[0])
        # Round the scaled corners; both corners belong to the region
        x1, y1, x2, y2 = [int(math.floor(v * spatial_scale + 0.5))
                          for v in roi[1:]]
        bin_h = max(y2 - y1 + 1, 1) / ph
        bin_w = max(x2 - x1 + 1, 1) / pw
        pooled = jnp.zeros((c, ph, pw))
        for pi in range(ph):
            # A subwindow starts at the floor and ends at the ceiling
            hs = min(max(y1 + math.floor(pi * bin_h), 0), height)
            he = min(max(y1 + math.ceil((pi + 1) * bin_h), 0), height)
            for pj in range(pw):
                ws = min(max(x1 + math.floor(pj * bin_w), 0), width)
                we = min(max(x1 + math.ceil((pj + 1) * bin_w), 0), width)
                if hs < he and ws < we:  # empty subwindows output 0
                    sub = X[batch_idx, :, hs:he, ws:we]
                    pooled = pooled.at[:, pi, pj].set(sub.max(axis=(1, 2)))
        outputs.append(pooled)
    return jnp.stack(outputs, axis=0)

roi_pool(X, rois, pooled_size=(2, 2), spatial_scale=0.1)
```

```{.python .input #rcnn-fast-r-cnn-3}
#@tab tensorflow
# TensorFlow does not ship a built-in RoI pooling op in the public API,
# so we implement max-RoI pooling manually.  X is NHWC here.
def roi_pool(X, rois, pooled_size, spatial_scale):
    """RoI max-pooling for NHWC tensors."""
    height, width, c = X.shape[1:]
    ph, pw = pooled_size
    outputs = []
    for roi in np.asarray(rois):
        batch_idx = int(roi[0])
        # Round the scaled corners; both corners belong to the region
        x1, y1, x2, y2 = [int(math.floor(v * spatial_scale + 0.5))
                          for v in roi[1:]]
        bin_h = max(y2 - y1 + 1, 1) / ph
        bin_w = max(x2 - x1 + 1, 1) / pw
        rows = []
        for pi in range(ph):
            # A subwindow starts at the floor and ends at the ceiling
            hs = min(max(y1 + math.floor(pi * bin_h), 0), height)
            he = min(max(y1 + math.ceil((pi + 1) * bin_h), 0), height)
            row = []
            for pj in range(pw):
                ws = min(max(x1 + math.floor(pj * bin_w), 0), width)
                we = min(max(x1 + math.ceil((pj + 1) * bin_w), 0), width)
                if hs < he and ws < we:
                    sub = X[batch_idx, hs:he, ws:we, :]
                    row.append(tf.reduce_max(sub, axis=[0, 1]))
                else:  # empty subwindows output 0
                    row.append(tf.zeros((c,), X.dtype))
            rows.append(tf.stack(row, axis=0))  # (pw, C)
        outputs.append(tf.stack(rows, axis=0))  # (ph, pw, C)
    # (num_rois, ph, pw, C)
    return tf.stack(outputs, axis=0)

roi_pool(X, rois, pooled_size=(2, 2), spatial_scale=0.1)
```

## 更快的 R-CNN（Faster R-CNN）

为了让目标检测更准确，快速 R-CNN 模型通常必须在选择性搜索里生成大量候选区域。为了在不损失准确率（accuracy）的前提下减少候选区域，*更快的 R-CNN* 提出用一个*候选区域网络*（region proposal network）来替换选择性搜索 :cite:`Ren.He.Girshick.ea.2015`。

![更快的 R-CNN 模型。](../img/faster-rcnn.svg)
:label:`fig_faster_r-cnn`

:numref:`fig_faster_r-cnn` 画出了更快的 R-CNN 模型。与快速 R-CNN 相比，更快的 R-CNN 只把产生候选区域的方法从选择性搜索改成了候选区域网络。模型的其余部分保持不变。候选区域网络按下面的步骤工作：

1. 用一个填充为 1 的 $3\times 3$ 卷积层，把 CNN 的输出变换成通道数为 $c$ 的新输出。这样，CNN 所提取的特征图（feature map）沿空间维度的每个单元都得到一个长度为 $c$ 的新特征向量。
1. 以特征图的每个像素为中心，生成多个不同尺度和宽高比（aspect ratio）的锚框，并给它们打上标签（label）。
1. 用每个锚框中心处长度为 $c$ 的特征向量，预测这个锚框的二元类别（背景或物体）和边界框。
1. 考虑那些预测类别为物体的预测边界框。用非极大值抑制（non-maximum suppression）去掉重叠的结果。剩下的、针对物体的预测边界框，就是感兴趣区域池化层所需要的候选区域。

值得注意的是，作为更快的 R-CNN 模型的一部分，候选区域网络与模型的其余部分联合训练。换句话说，更快的 R-CNN 的目标函数（objective function）不仅包括目标检测里的类别预测和边界框预测，还包括候选区域网络里锚框的二元类别预测和边界框预测。作为端到端（end-to-end）训练的结果，候选区域网络学会了如何生成高质量的候选区域，从而能用从数据里学到的、数量更少的候选区域，在目标检测上保持准确。

## 掩码 R-CNN（Mask R-CNN）

在训练数据集（training dataset）里，如果图像上还标注了物体的像素级位置，*掩码 R-CNN* 就能有效地利用这些细致的标签，进一步提高目标检测的准确率 :cite:`He.Gkioxari.Dollar.ea.2017`。

![掩码 R-CNN 模型。](../img/mask-rcnn.svg)
:label:`fig_mask_r-cnn`

如 :numref:`fig_mask_r-cnn` 所示，掩码 R-CNN 是在更快的 R-CNN 的基础上修改而来的。具体地说，掩码 R-CNN 把感兴趣区域池化层换成了*感兴趣区域对齐*（region of interest alignment, RoI alignment）层。这个感兴趣区域对齐层用双线性插值（bilinear interpolation）来保留特征图上的空间信息，因而更适合像素级的预测。这一层的输出为所有感兴趣区域包含形状相同的特征图。它们不仅用来预测每个感兴趣区域的类别和边界框，还通过一个额外的全卷积网络（fully convolutional network, FCN）来预测物体的像素级位置。关于用全卷积网络预测图像像素级语义的更多细节，将在本章后面的几节里给出。

## 小结

* R-CNN 从输入图像里提取许多候选区域，用一个 CNN 对每个候选区域做前向传播以提取它的特征，再用这些特征来预测这个候选区域的类别和边界框。
* 快速 R-CNN 相对 R-CNN 的一项主要改进是：CNN 的前向传播只在整张图像上做一次。它还引入了感兴趣区域池化层，从而能为形状不同的感兴趣区域进一步提取相同形状的特征。
* 更快的 R-CNN 用一个联合训练的候选区域网络，替换了快速 R-CNN 里使用的选择性搜索，从而能用数量更少的候选区域在目标检测上保持准确。
* 在更快的 R-CNN 的基础上，掩码 R-CNN 另外引入了一个全卷积网络，以便利用像素级标签进一步提高目标检测的准确率。

## 练习

1. 用手把感兴趣区域池化做一遍，区域是正文里点名的 `X[:, :, 0:3, 0:3]` 和 `X[:, :, 1:4, 0:4]`。
    1. 按子窗口的高和宽向上取整这条规则，列出每个区域四个子窗口的元素，并写下两个 $2\times 2$ 的输出。把它们与本节代码的输出比较。
    1. 设 $L$ 是八个池化值之和。列出 `X` 中偏导数 $\partial L/\partial x_{ij}$ 不为零的那些元素，并给出这些导数的值。解释为什么有一个元素得到的导数是 2，并用自动微分（automatic differentiation）核对自己的答案。
1. 估计 R-CNN 这一族在一张有 2000 个候选区域的 $600\times 1000$ 图像上的代价。假设骨干网络（backbone）CNN 对每个输入像素大约花费 300 次乘加，与图像大小无关（大致是 VGG-16 的代价）；R-CNN 在对每个候选区域运行骨干网络之前，都把它缩放到 $224\times 224$；快速 R-CNN 把每个区域池化成一个 $512\times 7\times 7$ 的特征，然后接两个各有 4096 个输出的全连接层，如同 :numref:`sec_vgg` 里的 VGG 网络。
    1. 计算 R-CNN 的骨干网络代价与快速 R-CNN 的骨干网络代价之比。
    1. 数一数这两个全连接层对一个区域、以及对全部 2000 个区域的乘加次数，并把总和与快速 R-CNN 的骨干网络代价比较。
    1. 更快的 R-CNN 从它的候选区域网络里大约保留 300 个候选区域。在同样的假设下计算它的总代价，并说明候选区域变少所减少的是计算的哪一部分。
1. 我们能把目标检测写成单个回归问题吗，比如预测边界框和类别概率？可以参考 YOLO 模型的设计 :cite:`Redmon.Divvala.Girshick.ea.2016`。
1. 把单发多框检测与本节介绍的方法比较。它们的主要差别是什么？可以参考 :citet:`Zhao.Zheng.Xu.ea.2019` 的图 2。
1. 掩码 R-CNN 的感兴趣区域对齐层不对坐标取整。实现一个函数 `roi_align(X, rois, pooled_size, spatial_scale)`，它把每个区域缩放到特征图上的实值坐标，再分成由相等子窗口组成的网格，并输出 `X` 在每个子窗口中心处的双线性插值，把 `X[0, 0, i, j]` 当作点 $(x, y) = (j, i)$ 处的值。
    1. 把它用到本节的 `X` 和 `rois` 上，并报告两个 $2\times 2$ 的输出。`X` 的元素满足 $x_{ij} = 4i + j$；验证每个输出都等于 $4y + x$，而这个值取在其子窗口的中心 $(x, y)$，并解释为什么双线性插值恰好给出这个值。
    1. 把第一个候选区域在输入图像上向右平移 2、4、6 和 8 个像素，也就是 `X` 的 0.2 到 0.8 个格子。对每一次平移，把感兴趣区域池化和你的 `roi_align` 的输出列成表。指出二者之中哪一个随平移连续变化，并解释为什么这对预测像素级掩码（mask）很重要。

:begin_tab:`tensorflow`
在 TensorFlow 里，`X` 是 NHWC：把区域 `X[:, :, 0:3, 0:3]` 和 `X[:, :, 1:4, 0:4]` 读成 `X[:, 0:3, 0:3, :]` 和 `X[:, 1:4, 0:4, :]`，并把 `X[0, 0, i, j]` 读成 `X[0, i, j, 0]`。
:end_tab:

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/374)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1409)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1409)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1409)
:end_tab:

<!-- slides -->

::: {.slide title="R-CNN 一族（The R-CNN Family）"}
SSD 在一次前向传播里做完所有的事。**R-CNN 一族**采取另一种做法：先提出感兴趣区域，再对每一个做分类和修正。每张图像更慢，但在历史上更准确，也更容易扩展（掩码、关键点（keypoint））。

这一脉是：

- **R-CNN**（2014）——选择性搜索，加上每个区域一个 CNN。
- **快速 R-CNN**（2015）——一次 CNN 前向传播，每个区域做感兴趣区域池化。大约快 100 倍。
- **更快的 R-CNN**（2016）——候选区域也学出来。
- **掩码 R-CNN**（2017）——为每个感兴趣区域加上一个分割头（head）。
:::

::: {.slide title="R-CNN"}
对大约 2 千个选择性搜索的候选区域，每一个都变形到固定大小，跑一个 CNN，用一个支持向量机分类，再回归出一个修正过的框。概念上清楚，计算上可怕——每张图像 2 千次前向传播：

![R-CNN：每个候选区域一次前向传播。](../img/r-cnn.svg){width=72%}
:::

::: {.slide title="快速 R-CNN（Fast R-CNN）"}
对整张图像做一次前向传播。候选区域仍来自同样的选择性搜索，但它们通过**感兴趣区域池化**索引到*共享的*特征图里。感兴趣区域池化把一个大小可变的矩形裁剪并缩放到固定大小的特征：

![快速 R-CNN：共享的骨干网络，加上每个候选区域的感兴趣区域池化。](../img/fast-rcnn.svg){width=72%}
:::

::: {.slide title="感兴趣区域池化（RoI pooling）" only="pytorch,mxnet"}
特征空间里大小可变的矩形 → 固定的网格（例如 $2 \times 2$）。每个输出格子是该矩形相应子区域上的最大值。可微、很快、可以成批：

![$2 \times 2$ 的感兴趣区域池化：把候选区域的每个子区域最大池化成固定大小的输出。](../img/roi.svg){width=58%}

@rcnn-fast-r-cnn-1
:::

::: {.slide title="感兴趣区域池化（RoI pooling）" only="jax"}
特征空间里大小可变的矩形 → 固定的网格（例如 $2 \times 2$）。每个输出格子是该矩形相应子区域上的最大值。可微、很快、可以成批：

![$2 \times 2$ 的感兴趣区域池化：把候选区域的每个子区域最大池化成固定大小的输出。](../img/roi.svg){width=58%}

@rcnn-fast-r-cnn-4
:::

::: {.slide title="感兴趣区域池化（RoI pooling）" only="tensorflow" layout="code"}
特征空间里大小可变的矩形 → 固定的网格（例如 $2 \times 2$）。每个输出格子是该矩形相应子区域上的最大值。可微、很快、可以成批：

![$2 \times 2$ 的感兴趣区域池化：把候选区域的每个子区域最大池化成固定大小的输出。](../img/roi.svg){width=58%}

@rcnn-fast-r-cnn-1
@rcnn-fast-r-cnn-4
:::

::: {.slide title="感兴趣区域的坐标（RoI coordinates）"}
每一行感兴趣区域存的是输入图像坐标下的 `(batch_id, x1, y1, x2, y2)`。`spatial_scale` 在池化之前把这些坐标映射到共享的特征图上：

@rcnn-fast-r-cnn-2
:::

::: {.slide title="感兴趣区域池化的输出（RoI pooling output）" except="jax,tensorflow"}
无论候选区域有多大，结果的形状都是固定的 `(num_rois, channels, pooled_h, pooled_w)`。正是这个固定大小的张量（tensor），让快速 R-CNN 能把所有区域的头放在一个批量里：

@rcnn-fast-r-cnn-3
:::

::: {.slide title="从零实现感兴趣区域池化（RoI pooling from scratch）" only="jax"}
这里没有内置的感兴趣区域池化算子，所以我们自己写一个：把每个感兴趣区域映射到特征图上，再把它分成若干格子：

@-rcnn-fast-r-cnn-3[1-13]
:::

::: {.slide title="从零实现感兴趣区域池化（续）（RoI pooling from scratch (cont.)）" only="jax"}
每个格子对自己的子窗口做最大池化；空的子窗口输出 0：

@-rcnn-fast-r-cnn-3[14-25]
:::

::: {.slide title="从零实现感兴趣区域池化（RoI pooling from scratch）" only="tensorflow"}
这里没有内置的感兴趣区域池化算子，所以我们自己写一个：把每个感兴趣区域映射到特征图上，再把它分成若干格子：

@-rcnn-fast-r-cnn-3[1-15]
:::

::: {.slide title="从零实现感兴趣区域池化（续）（RoI pooling from scratch (cont.)）" only="tensorflow"}
每个格子对自己的子窗口做最大池化；空的子窗口输出 0：

@-rcnn-fast-r-cnn-3[16-32]
:::

::: {.slide title="感兴趣区域池化的输出（RoI pooling output）" only="jax"}
无论候选区域有多大，结果的形状都是固定的 `(num_rois, channels, pooled_h, pooled_w)`。正是这个固定大小的张量，让快速 R-CNN 能把所有区域的头放在一个批量里：

@rcnn-fast-r-cnn-3[27]
:::

::: {.slide title="感兴趣区域池化的输出（RoI pooling output）" only="tensorflow" layout="code"}
无论候选区域有多大，结果的形状都是固定的 `(num_rois, channels, pooled_h, pooled_w)`。正是这个固定大小的张量，让快速 R-CNN 能把所有区域的头放在一个批量里：

@rcnn-fast-r-cnn-3[34]
:::

::: {.slide title="更快的 R-CNN（Faster R-CNN）"}
用一个可学习的**候选区域网络**替换选择性搜索。候选区域网络是一个小型 CNN 头，与第二阶段共享同一个骨干网络——它提出锚框，再由第二阶段的头来分类和修正。可以端到端训练：

![更快的 R-CNN：候选区域网络替换了选择性搜索；一个网络做完两个阶段。](../img/faster-rcnn.svg){width=72%}
:::

::: {.slide title="掩码 R-CNN（Mask R-CNN）"}
为每个感兴趣区域加上第三个头——一个小型全卷积网络，产生一张二值掩码。从感兴趣区域池化改成**感兴趣区域对齐**（不做量化取整）至关重要，这样才能让掩码锐利到有用：

![掩码 R-CNN：更快的 R-CNN，加上每个感兴趣区域的掩码全卷积网络。](../img/mask-rcnn.svg){width=72%}
:::

::: {.slide title="回顾（Recap）"}
- 两阶段检测器：先提出区域，再对每一个分类和修正。
- 快速 R-CNN 的贡献：共享的骨干网络，加上感兴趣区域池化，比 R-CNN 快 $\sim$100×。
- 更快的 R-CNN 的贡献：候选区域也学出来——可以端到端训练。
- 掩码 R-CNN 的贡献：每个感兴趣区域一个掩码头，加上感兴趣区域对齐——实例分割（instance segmentation）只是一个小小的扩展。
- 单阶段（SSD）赢在速度；两阶段常常赢在准确率。二者都是主流的生产模式。
:::
