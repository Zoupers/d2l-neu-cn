# 目标检测数据集（The Object Detection Dataset）
:label:`sec_object-detection-dataset`

目标检测（object detection）领域里没有 MNIST、Fashion-MNIST 这样的小型数据集（dataset）。为了快速演示目标检测模型（model），我们收集并标注了一个小数据集。首先，我们拍摄了办公室里那些香蕉的照片，并生成了 1000 张旋转角度和大小各不相同的香蕉图像。然后，把每张香蕉图像放在某张背景图像的一个随机位置上。最后，我们为图像上的这些香蕉标出了边界框（bounding box）。

## 下载数据集（Downloading the Dataset）

包含全部图像和 csv 标签（label）文件的香蕉检测数据集，可以直接从互联网下载。

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #object-detection-dataset-downloading-the-dataset-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #object-detection-dataset-downloading-the-dataset-3}
#@tab mxnet
import os
import pandas as pd
from mxnet import image
```

```{.python .input #object-detection-dataset-downloading-the-dataset-3}
#@tab pytorch
import os
import pandas as pd
import torchvision
```

```{.python .input #object-detection-dataset-downloading-the-dataset-3}
#@tab jax, tensorflow
import os
import pandas as pd
from PIL import Image
```

```{.python .input #object-detection-dataset-downloading-the-dataset-2}
#@save
d2l.DATA_HUB['banana-detection'] = (
    d2l.DATA_URL + 'banana-detection.zip',
    '5de26c8fce5ccdea9f91267273464dc968d20d72')
```

## 读取数据集（Reading the Dataset）

我们将在下面的函数 `read_data_bananas` 里读取香蕉检测数据集。这个数据集包含一个 csv 文件，里面是物体的类别（class）标签，以及真实边界框（ground-truth bounding box）左上角和右下角的坐标。

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab mxnet
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(image.imread(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}')))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, mnp.expand_dims(mnp.array(targets), 1) / 256
```

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab pytorch
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(torchvision.io.read_image(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}')))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, torch.tensor(targets).unsqueeze(1) / 256
```

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab jax
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    from PIL import Image
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        img = Image.open(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}'))
        images.append(jnp.array(img).transpose(2, 0, 1))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, jnp.expand_dims(jnp.array(targets), axis=1) / 256
```

```{.python .input #object-detection-dataset-reading-the-dataset-1}
#@tab tensorflow
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    from PIL import Image
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        img = Image.open(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}'))
        images.append(tf.constant(np.array(img), dtype=tf.float32))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, tf.expand_dims(tf.constant(targets, dtype=tf.float32),
                                  axis=1) / 256
```

用函数 `read_data_bananas` 读取图像和标签之后，下面的 `BananasDataset` 类让我们能够创建一个自定义的数据集类，用来加载香蕉检测数据集。

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab mxnet
#@save
class BananasDataset(gluon.data.Dataset):
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].astype('float32').transpose(2, 0, 1),
                self.labels[idx])

    def __len__(self):
        return len(self.features)
```

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab pytorch
#@save
class BananasDataset(torch.utils.data.Dataset):
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].float(), self.labels[idx])

    def __len__(self):
        return len(self.features)
```

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab jax
#@save
class BananasDataset:
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].astype(jnp.float32), self.labels[idx])

    def __len__(self):
        return len(self.features)
```

```{.python .input #object-detection-dataset-reading-the-dataset-2}
#@tab tensorflow
#@save
class BananasDataset:
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx], self.labels[idx])

    def __len__(self):
        return len(self.features)
```

最后，我们定义函数 `load_data_bananas`，它返回训练集（training set）和测试集（test set）的两个数据迭代器（data iterator）实例。对测试数据集，不需要按随机顺序读取。

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab mxnet
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_iter = gluon.data.DataLoader(BananasDataset(is_train=True),
                                       batch_size, shuffle=True)
    val_iter = gluon.data.DataLoader(BananasDataset(is_train=False),
                                     batch_size)
    return train_iter, val_iter
```

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab pytorch
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_iter = torch.utils.data.DataLoader(BananasDataset(is_train=True),
                                             batch_size, shuffle=True)
    val_iter = torch.utils.data.DataLoader(BananasDataset(is_train=False),
                                           batch_size)
    return train_iter, val_iter
```

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab jax
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_dataset = BananasDataset(is_train=True)
    val_dataset = BananasDataset(is_train=False)
    train_iter = d2l.ArrayDataLoader(
        jnp.stack(train_dataset.features), train_dataset.labels,
        batch_size=batch_size, shuffle=True)
    val_iter = d2l.ArrayDataLoader(
        jnp.stack(val_dataset.features), val_dataset.labels,
        batch_size=batch_size)
    return train_iter, val_iter
```

```{.python .input #object-detection-dataset-reading-the-dataset-3}
#@tab tensorflow
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_dataset = BananasDataset(is_train=True)
    val_dataset = BananasDataset(is_train=False)
    # Stack images: result shape is (N, H, W, C) — NHWC for TF
    train_images = tf.stack(train_dataset.features)
    val_images = tf.stack(val_dataset.features)
    train_iter = tf.data.Dataset.from_tensor_slices(
        (train_images, train_dataset.labels))
    # `drop_remainder=True` keeps every training minibatch the same
    # shape so the SSD `train_step` (`@tf.function`-wrapped at the call
    # site in :numref:`sec_ssd`) traces once per epoch shape instead of
    # retracing for the smaller last batch.
    train_iter = train_iter.shuffle(len(train_dataset.features)).batch(
        batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    val_iter = tf.data.Dataset.from_tensor_slices(
        (val_images, val_dataset.labels))
    val_iter = val_iter.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_iter, val_iter
```

我们来读取一个小批量（minibatch），并打印这个小批量里图像和标签的形状（shape）。图像小批量的形状看起来很熟悉：它和我们早先的图像分类（image classification）任务里一样。标签小批量的形状是（批量大小（batch size），$m$，5），其中 $m$ 是数据集里任何一张图像所拥有的边界框个数的最大可能值。

:begin_tab:`mxnet`
图像小批量的形状是（批量大小，通道（channel）数，高，宽）。
:end_tab:

:begin_tab:`pytorch`
图像小批量的形状是（批量大小，通道数，高，宽）。
:end_tab:

:begin_tab:`jax`
图像小批量的形状是（批量大小，通道数，高，宽）。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 把通道放在最后，因此图像小批量的形状是（批量大小，高，宽，通道数）。
:end_tab:

尽管按小批量计算更高效，它却要求所有的图像样本都包含相同个数的边界框，才能通过拼接（concatenation）组成一个小批量。一般而言，图像拥有的边界框个数可以不同；因此，边界框少于 $m$ 个的图像，会用非法边界框填充（padding），直到达到 $m$。然后，每个边界框的标签表示为一个长度为 5 的数组。数组的第一个元素是边界框中物体的类别，其中 -1 表示用于填充的非法边界框。数组其余四个元素，是边界框左上角和右下角的（$x$，$y$）坐标值（范围在 0 和 1 之间）。对香蕉数据集，由于每张图像上只有一个边界框，我们有 $m=1$。

```{.python .input #object-detection-dataset-reading-the-dataset-4}
batch_size, edge_size = 32, 256
train_iter, _ = load_data_bananas(batch_size)
batch = next(iter(train_iter))
batch[0].shape, batch[1].shape
```

## 演示（Demonstration）

我们来演示十张图像以及它们标注好的真实边界框。可以看到，在所有这些图像里，香蕉的旋转、大小和位置各不相同。当然，这只是一个简单的人造数据集。实践中，真实世界的数据集通常要复杂得多。

```{.python .input #object-detection-dataset-demonstration}
#@tab mxnet
imgs = (batch[0][:10].transpose(0, 2, 3, 1)) / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][:10]):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

```{.python .input #object-detection-dataset-demonstration}
#@tab pytorch
imgs = (batch[0][:10].permute(0, 2, 3, 1)) / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][:10]):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

```{.python .input #object-detection-dataset-demonstration}
#@tab jax
imgs = jnp.transpose(batch[0][:10], (0, 2, 3, 1)) / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, np.array(batch[1][:10])):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

```{.python .input #object-detection-dataset-demonstration}
#@tab tensorflow
# Images are already NHWC (H, W, C) in TF; normalize to [0, 1]
imgs = batch[0][:10] / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][:10]):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

## 小结

* 我们收集的香蕉检测数据集可以用来演示目标检测模型。
* 目标检测的数据加载与图像分类相似。不过在目标检测里，标签还包含真实边界框的信息，而图像分类里没有这些信息。


## 练习

1. 演示香蕉检测数据集里带有真实边界框的其他图像。就边界框和物体而言，它们有什么不同？
1. 假设我们想把数据增广（data augmentation），例如随机裁剪（crop），用到目标检测上。它与图像分类里的数据增广会有什么不同？提示：如果裁剪出来的图像只包含物体的一小部分，会怎样？
1. 计算 `read_data_bananas` 返回的每一个训练框的宽、高、宽高比（aspect ratio）（宽除以高）和面积，单位取图像的大小。画出它们的直方图（histogram），并报告每一项的最小值、中位数和最大值。然后用 `d2l.multibox_prior`，在大小为 $4 \times 4$、$8 \times 8$、$16 \times 16$ 和 $32 \times 32$ 的特征图（feature map）上，每个位置生成一个锚框（anchor box）（大小 0.2，宽高比 1），并用 `d2l.box_iou` 报告：对每一种特征图，最佳锚框的交并比（intersection over union, IoU）至少为 0.5 的训练框所占的比例。哪一种最粗的特征图能覆盖至少 99% 的框？在 $8 \times 8$ 的特征图上，加上你所选择的大小和宽高比，与把网格步长减半相比，这个比例能提高多少？
1. 为香蕉数据集实现第 2 题的随机裁剪：从每张 $256 \times 256$ 的训练图像上裁剪一个随机的 $192 \times 192$ 窗口，把窗口缩放回 $256 \times 256$，并相应地平移、截断和重新缩放框标签。画出几张增广后的图像及其框，以检查标签。报告香蕉面积有不到一半留在窗口内的训练图像所占的比例。你会给这样的图像什么标签？
1. 框的个数少于 $m$ 的图像，用类别为 $-1$ 的非法框来填充。检查 :numref:`sec_anchor` 里 `multibox_target` 的实现对这样的框做了什么：把行 `[-1, 0, 0, 0, 0]` 追加到 :numref:`subsec_labeling-anchor-boxes` 那个例子的狗和猫标签上，并比较有它和没有它时返回的类别标签、掩码（mask）和偏移量（offset）。
    1. `assign_anchor_to_bbox` 里的循环把哪个锚框指派给了这个填充框，为什么是那一个？
    1. 那个锚框得到的类别标签、掩码和偏移量标签是什么，它们又会怎样影响一个在这些标签上训练的检测器的损失（loss）？
    1. 修改 `multibox_target`，使它忽略填充框，并检查这时它的输出与未填充的情形一致。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/372)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1608)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1608)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1608)
:end_tab:

<!-- slides -->

::: {.slide title="检测数据集（Detection Datasets）"}
经典的检测基准（benchmark）（PASCAL VOC、COCO）都很大——大到不适合做教学演示。这一节改用**香蕉检测数据集**：1000 张图像，每张图像一根香蕉，大小固定，三个随机参数（位置、尺度（scale）、旋转）。

目的不是去推高检测准确率（accuracy），而是走一遍每个检测器都需要的数据流水线（pipeline）：

- 读取图像，以及每张图像的 $(class, x_1, y_1, x_2, y_2)$ 列表。
- 把每张图像的标签列表填充到固定长度，以便放进一个张量（tensor）。
- 产出 `(images, labels)` 小批量。标签的形状是 `(batch, max_objects, 5)`。
:::

::: {.slide title="下载（Download）"}
这个小小的香蕉数据集故意做得很简单：一个类别，每张图像一个物体，框坐标已经归一化（normalization）。这样，在单发多框检测（single shot multibox detection, SSD）加上锚框匹配之前，加载器本身仍然看得清楚。

@object-detection-dataset-downloading-the-dataset-1

. . .

@object-detection-dataset-downloading-the-dataset-2
:::

::: {.slide title="读取数据集（Reading the dataset）"}
读入全部图像，解析 CSV 式的标注文件，返回对齐好的图像数组和标签张量：

@object-detection-dataset-reading-the-dataset-1
:::

::: {.slide title="自定义的数据集类（Custom Dataset class）"}
把加载器包进框架（framework）的数据集抽象里，这样我们就得到一个标准的分批加载器：

@object-detection-dataset-reading-the-dataset-2
:::

::: {.slide title="训练与验证加载器（Train + val loaders）"}
`load_data_bananas` 把两个划分都包进框架的分批加载器：

@object-detection-dataset-reading-the-dataset-3
:::

::: {.slide title="训练与验证加载器（续）（Train + val loaders (cont.)）"}
批量形状的检查应当说明，检测标签为什么需要额外的物体维度：图像用的是框架通常的排布，而标签是 `(batch, max_objects, 5)`。

@object-detection-dataset-reading-the-dataset-4
:::

::: {.slide title="带标注的一个批量（A batch with annotations）"}
每个标签行是 `(class, x1, y1, x2, y2)`，角点已经归一化。在这个数据集里 `max_objects = 1`，但同样的排布可以通过填充来支持物体个数可变。

@object-detection-dataset-demonstration
:::

::: {.slide title="回顾（Recap）"}
- 检测的小批量 = 图像，加上每张图像一条长度可变的 $(class, x_1, y_1, x_2, y_2)$ 列表。
- 标准的处理：把每条列表填充到固定的 `max_objects`，用类别 $-1$ 表示忽略。
- 这里学到的流水线会被 SSD 复用；真实的数据集（COCO、OpenImages）只是类别更多，每张图像上的物体也更多。
:::
