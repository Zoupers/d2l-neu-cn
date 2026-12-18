# 语义分割与数据集（Semantic Segmentation and the Dataset）
:label:`sec_semantic_segmentation`

在 :numref:`sec_bbox`--:numref:`sec_rcnn` 讨论目标检测（object detection）任务时，用矩形的边界框（bounding box）来标注并预测图像里的物体。本节讨论*语义分割*（semantic segmentation）问题，它关注如何把一幅图像划分成属于不同语义类别的区域。与目标检测不同，语义分割在像素（pixel）级别上识别并理解图像里有什么：它对语义区域的标注和预测都是像素级的。:numref:`fig_segmentation` 展示了这幅图像在语义分割里的狗、猫和背景的标签（label）。与目标检测相比，语义分割所标注的像素级边界显然更细。

![语义分割中这幅图像的狗、猫和背景的标签。](../img/segmentation.svg)
:label:`fig_segmentation`

## 图像分割与实例分割（Image Segmentation and Instance Segmentation）

计算机视觉（computer vision）领域里还有两项与语义分割相似的重要任务，即图像分割和实例分割。下面我们把它们与语义分割简要区分开。

* *图像分割*（image segmentation）把一幅图像分成若干组成区域。这类问题的方法通常利用图像中像素之间的相关性。训练时它不需要关于图像像素的标签信息，预测时也不能保证分割出的区域具有我们希望得到的语义。以 :numref:`fig_segmentation` 里的图像为输入，图像分割可能把狗分成两个区域：一个覆盖主要是黑色的嘴和眼睛，另一个覆盖主要是黄色的身体其余部分。
* *实例分割*（instance segmentation）也称*同时检测与分割*（simultaneous detection and segmentation）。它研究如何识别图像中每个物体实例的像素级区域。与语义分割不同，实例分割不仅要区分语义，还要区分不同的物体实例。例如，如果图像里有两条狗，实例分割需要区分一个像素属于这两条狗中的哪一条。

## Pascal VOC2012 语义分割数据集（The Pascal VOC2012 Semantic Segmentation Dataset）

最重要的语义分割数据集之一是 [Pascal VOC2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/)。下面我们来看一看这个数据集（dataset）。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8}
#@tab mxnet
import os
from mxnet import image
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8}
#@tab pytorch
import os
import torchvision
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8}
#@tab jax, tensorflow
import os
```

数据集的 tar 文件大约 2 GB，因此下载可能要花一点时间。解压后的数据集位于 `../data/VOCdevkit/VOC2012`。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-2}
#@save
d2l.DATA_HUB['voc2012'] = (d2l.DATA_URL + 'VOCtrainval_11-May-2012.tar',
                           '4e443f8a2eca6b1dac8a6c57641b67dd40621a49')

voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
```

进入路径 `../data/VOCdevkit/VOC2012` 之后，我们可以看到数据集的各个组成部分。路径 `ImageSets/Segmentation` 含有指定训练样本和测试样本的文本文件，而路径 `JPEGImages` 和 `SegmentationClass` 分别存放每个样本的输入图像和标签。这里的标签也是图像格式，大小与它所标注的输入图像相同。此外，任何标签图像里颜色相同的像素都属于同一个语义类别。下面定义函数 `read_voc_images`，把全部输入图像和标签读进内存。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab mxnet
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(image.imread(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))
        labels.append(image.imread(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png')))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab pytorch
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    mode = torchvision.io.image.ImageReadMode.RGB
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))
        labels.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'SegmentationClass' ,f'{fname}.png'), mode))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab jax
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    from PIL import Image
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(np.array(Image.open(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg'))))
        labels.append(np.array(Image.open(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png')).convert('RGB')))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3}
#@tab tensorflow
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    from PIL import Image
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(np.array(Image.open(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg'))))
        labels.append(np.array(Image.open(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png')).convert('RGB')))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

我们画出前五张输入图像及其标签。在标签图像里，白色和黑色分别表示边界和背景，其他颜色对应不同的类别（class）。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab mxnet
n = 5
imgs = train_features[:n] + train_labels[:n]
d2l.show_images(imgs, 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab pytorch
n = 5
imgs = train_features[:n] + train_labels[:n]
imgs = [img.permute(1,2,0) for img in imgs]
d2l.show_images(imgs, 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab jax
n = 5
imgs = train_features[:n] + train_labels[:n]
d2l.show_images(imgs, 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4}
#@tab tensorflow
n = 5
imgs = train_features[:n] + train_labels[:n]
d2l.show_images(imgs, 2, n);
```

接下来，我们列举这个数据集里所有标签的 RGB 颜色值和类别名称。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-5}
#@save
VOC_COLORMAP = [[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
                [0, 64, 128]]

#@save
VOC_CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat',
               'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
               'diningtable', 'dog', 'horse', 'motorbike', 'person',
               'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor']
```

有了上面定义的两个常量，我们就可以方便地找出标签中每个像素的类别索引。我们定义函数 `voc_colormap2label`，建立从上述 RGB 颜色值到类别索引的映射，并定义函数 `voc_label_indices`，把任意 RGB 值映射到它在这个 Pascal VOC2012 数据集里的类别索引。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab mxnet
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = mnp.zeros(256 ** 3)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.astype(mnp.int32)
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab pytorch
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = torch.zeros(256 ** 3, dtype=torch.long)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.permute(1, 2, 0).numpy().astype('int32')
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab jax
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = np.zeros(256 ** 3, dtype=np.int32)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.astype(np.int32)
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6}
#@tab tensorflow
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = np.zeros(256 ** 3, dtype=np.int32)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.astype(np.int32)
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

例如，在第一个样本图像里，飞机前部的类别索引是 1，而背景索引是 0。

```{.python .input #semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-7}
y = voc_label_indices(train_labels[0], voc_colormap2label())
y[105:115, 130:140], VOC_CLASSES[1]
```

### 数据预处理（Data Preprocessing）

在 :numref:`sec_alexnet`--:numref:`sec_googlenet` 这样的先前实验里，图像被重新缩放，以符合模型（model）所要求的输入形状（shape）。然而在语义分割里，这样做就需要把预测出的像素类别重新缩放回输入图像的原始形状。这种重新缩放可能不准确，尤其是对被分成不同类别的区域。为了避免这个问题，我们把图像裁剪成一个*固定*的形状，而不是重新缩放。具体地说，我们使用图像增广（image augmentation）里的随机裁剪，对输入图像和标签裁剪同一块区域。

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab mxnet
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    feature, rect = image.random_crop(feature, (width, height))
    label = image.fixed_crop(label, *rect)
    return feature, label
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab pytorch
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    rect = torchvision.transforms.RandomCrop.get_params(
        feature, (height, width))
    feature = torchvision.transforms.functional.crop(feature, *rect)
    label = torchvision.transforms.functional.crop(label, *rect)
    return feature, label
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab jax
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    # feature and label are HWC numpy arrays
    h, w = feature.shape[0], feature.shape[1]
    top = np.random.randint(0, h - height + 1)
    left = np.random.randint(0, w - width + 1)
    feature = feature[top:top+height, left:left+width, :]
    label = label[top:top+height, left:left+width, :]
    return feature, label
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-1}
#@tab tensorflow
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    # Use NumPy for the random crop so this is safe to run from worker
    # threads (tf.image.random_crop holds graph-side state that breaks
    # under tf.data parallel py_function calls).
    H, W = feature.shape[0], feature.shape[1]
    top = int(np.random.randint(0, H - height + 1))
    left = int(np.random.randint(0, W - width + 1))
    feat = feature[top:top + height, left:left + width, :]
    lab = label[top:top + height, left:left + width, :]
    return feat, lab
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab mxnet
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab pytorch
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)

imgs = [img.permute(1, 2, 0) for img in imgs]
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab jax
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```{.python .input #semantic-segmentation-and-dataset-data-preprocessing-2}
#@tab tensorflow
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

### 自定义语义分割数据集类（Custom Semantic Segmentation Dataset Class）

我们通过继承高级 API 提供的 `Dataset` 类，定义一个自定义的语义分割数据集类 `VOCSegDataset`。通过实现函数 `__getitem__`，我们可以任意访问数据集里下标为 `idx` 的输入图像，以及这幅图像中每个像素的类别索引。由于数据集里有些图像比随机裁剪的输出尺寸更小，这些样本被一个自定义的函数 `filter` 滤掉。此外，我们还定义函数 `normalize_image`，对输入图像三个 RGB 通道（channel）的值做标准化（standardization）。

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab mxnet
#@save
class VOCSegDataset(gluon.data.Dataset):
    """A customized dataset to load the VOC dataset."""
    def __init__(self, is_train, crop_size, voc_dir):
        self.rgb_mean = mnp.array([0.485, 0.456, 0.406])
        self.rgb_std = mnp.array([0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return (img.astype('float32') / 255 - self.rgb_mean) / self.rgb_std

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[0] >= self.crop_size[0] and
            img.shape[1] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (feature.transpose(2, 0, 1),
                voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab pytorch
#@save
class VOCSegDataset(torch.utils.data.Dataset):
    """A customized dataset to load the VOC dataset."""

    def __init__(self, is_train, crop_size, voc_dir):
        self.transform = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return self.transform(img.float() / 255)

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[1] >= self.crop_size[0] and
            img.shape[2] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (feature, voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab jax
#@save
class VOCSegDataset:
    """A customized dataset to load the VOC dataset."""

    def __init__(self, is_train, crop_size, voc_dir):
        self.rgb_mean = np.array([0.485, 0.456, 0.406])
        self.rgb_std = np.array([0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return (img.astype(np.float32) / 255 - self.rgb_mean) / self.rgb_std

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[0] >= self.crop_size[0] and
            img.shape[1] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (jnp.array(feature.transpose(2, 0, 1)),
                jnp.array(voc_label_indices(label, self.colormap2label)))

    def __len__(self):
        return len(self.features)
```

```{.python .input #semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class}
#@tab tensorflow
#@save
class VOCSegDataset:
    """A customized dataset to load the VOC dataset."""

    def __init__(self, is_train, crop_size, voc_dir):
        self.rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return (img.astype(np.float32) / 255 - self.rgb_mean) / self.rgb_std

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[0] >= self.crop_size[0] and
            img.shape[1] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        # feature: HWC float32; label: HWC uint8 RGB -> class indices HW int32
        label_idx = voc_label_indices(label, self.colormap2label)
        return (feature.astype(np.float32),
                label_idx.astype(np.int32))

    def __len__(self):
        return len(self.features)
```

### 读取数据集（Reading the Dataset）

我们用自定义的类 `VOCSegDataset` 分别创建训练集（training set）和测试集（test set）的实例。设我们指定随机裁剪图像的输出形状为 $320\times 480$。下面可以查看训练集和测试集里保留下来的样本个数。

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-1}
crop_size = (320, 480)
voc_train = VOCSegDataset(True, crop_size, voc_dir)
voc_test = VOCSegDataset(False, crop_size, voc_dir)
```

把批量大小（batch size）设为 64，我们定义训练集的数据迭代器（data iterator）。让我们打印第一个小批量（minibatch）的形状。与图像分类（image classification）或目标检测不同，这里的标签是三维张量（tensor）。

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab mxnet
batch_size = 64
train_iter = gluon.data.DataLoader(voc_train, batch_size, shuffle=True,
                                   last_batch='discard',
                                   num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab pytorch
batch_size = 64
train_iter = torch.utils.data.DataLoader(voc_train, batch_size, shuffle=True,
                                    drop_last=True,
                                    num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab jax
batch_size = 64
num_examples = len(voc_train) // batch_size * batch_size
indices = np.random.permutation(len(voc_train))[:num_examples]
batch = [voc_train[i] for i in indices[:batch_size]]
X = jnp.stack([b[0] for b in batch])
Y = jnp.stack([b[1] for b in batch])
print(X.shape)
print(Y.shape)
```

```{.python .input #semantic-segmentation-and-dataset-reading-the-dataset-2}
#@tab tensorflow
batch_size = 64
indices = np.random.permutation(len(voc_train))
batch = [voc_train[i] for i in indices[:batch_size]]
X = tf.stack([b[0] for b in batch])
Y = tf.stack([b[1] for b in batch])
print(X.shape)
print(Y.shape)
```

### 汇总（Putting It All Together）

最后，我们定义下面的函数 `load_data_voc`，用来下载并读取 Pascal VOC2012 语义分割数据集。它返回训练数据集和测试数据集的数据迭代器。

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab mxnet
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = gluon.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size,
        shuffle=True, last_batch='discard', num_workers=num_workers)
    test_iter = gluon.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size,
        last_batch='discard', num_workers=num_workers)
    return train_iter, test_iter
```

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab pytorch
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = torch.utils.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size,
        shuffle=True, drop_last=True, num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size,
        drop_last=True, num_workers=num_workers)
    return train_iter, test_iter
```

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab jax
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    train_dataset = VOCSegDataset(True, crop_size, voc_dir)
    test_dataset = VOCSegDataset(False, crop_size, voc_dir)
    train_iter = d2l.ArrayDataLoader(train_dataset, batch_size=batch_size,
                                     shuffle=True, drop_last=True)
    test_iter = d2l.ArrayDataLoader(test_dataset, batch_size=batch_size,
                                    drop_last=True)
    return train_iter, test_iter
```

```{.python .input #semantic-segmentation-and-dataset-putting-it-all-together}
#@tab tensorflow
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    train_dataset = VOCSegDataset(True, crop_size, voc_dir)
    test_dataset = VOCSegDataset(False, crop_size, voc_dir)
    n_train = len(train_dataset)
    n_test = len(test_dataset)
    # Drop last partial batch
    n_train = (n_train // batch_size) * batch_size
    n_test = (n_test // batch_size) * batch_size
    def make_tf_dataset(dataset, n, shuffle):
        # Cropping/labeling is plain NumPy; wrap in tf.py_function and run it
        # in parallel so the GPU isn't starved between batches. We use
        # from_tensor_slices(indices) + map(parallel) instead of a single
        # serial Python generator.
        feat0, label0 = dataset[0]
        feat_shape, label_shape = feat0.shape, label0.shape
        def load(i):
            feat, label = dataset[int(i)]
            return feat, label
        def tf_load(i):
            feat, label = tf.py_function(
                load, [i], (tf.float32, tf.int32))
            feat.set_shape(feat_shape)
            label.set_shape(label_shape)
            return feat, label
        ds = tf.data.Dataset.from_tensor_slices(
            np.arange(len(dataset), dtype=np.int64))
        if shuffle:
            ds = ds.shuffle(buffer_size=min(n, 1000),
                            reshuffle_each_iteration=True)
        ds = ds.take(n)
        ds = ds.map(tf_load, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size, drop_remainder=True)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds
    train_iter = make_tf_dataset(train_dataset, n_train, shuffle=True)
    test_iter = make_tf_dataset(test_dataset, n_test, shuffle=False)
    return train_iter, test_iter
```

## 小结

* 语义分割通过把图像划分成属于不同语义类别的区域，在像素级别上识别并理解图像里有什么。
* 最重要的语义分割数据集之一是 Pascal VOC2012。
* 在语义分割里，由于输入图像和标签在像素上一一对应，输入图像被随机裁剪成固定形状，而不是被重新缩放。


## 练习

1. 语义分割可以怎样用在自动驾驶车辆和医学图像诊断里？你还能想到其他应用吗？
1. 回忆 :numref:`sec_image_augmentation` 里对数据增广（data augmentation）的描述。图像分类里使用的哪些图像增广方法，用到语义分割上会不可行？
1. 用 `voc_label_indices` 在 `read_voc_images` 返回的全部训练标签上计算：21 个类别中每一个所占的像素比例，以及每个类别出现在多少张图像里。报告背景所占的比例，以及像素最少的那个类别。一个到处都预测成背景的模型能达到多大的像素准确率（accuracy）？类别 $c$ 的交并比（intersection over union, IoU）是既被预测又被标注为 $c$ 的像素个数，除以被预测或被标注为 $c$ 的像素个数。计算这个模型在每一个类别上的交并比，以及对 21 个类别的平均，并解释为什么平均交并能把这个模型与一个有用的模型区分开，而像素准确率做不到。
1. 正文裁剪图像而不是重新缩放它们，因为重新缩放标签图像并不准确。
    1. 两个相邻的标签像素分别属于猫（索引 8）和狗（索引 12）。把类别索引在二者正中间做线性插值，得到的是哪个索引，它对应哪个类别？改为对它们在 `VOC_COLORMAP` 里的颜色做插值，得到的是哪种颜色，`voc_label_indices` 对它返回哪个索引？
    1. 实现一种随机尺度的增广：在调用 `voc_rand_crop` 之前，把输入图像用双线性插值（bilinear interpolation）、把标签图像用最近邻插值（nearest-neighbor interpolation），按一个从 $[1, 2]$ 上均匀抽取的公共因子来缩放。检查所得标签的每个像素的颜色都在 `VOC_COLORMAP` 里，并统计当标签图像改为用双线性插值来缩放时，有多少像素通不过这项检查。
1. 在标签图像里，物体边界和难以标注的区域被画成颜色 $(224, 224, 192)$，它不在 `VOC_COLORMAP` 里。
    1. 从 `voc_colormap2label` 建立查找表的方式，确定 `voc_label_indices` 给这些像素指定的类别索引。计算训练标签里这类像素所占的比例。
    1. 修改 `voc_colormap2label`，使这个颜色映射到索引 255，并说明逐像素的交叉熵损失（cross-entropy loss）和像素准确率必须怎样对待具有这个索引的像素。
    1. 有了这样一个索引，`VOCSegDataset` 就不再需要丢弃比 `crop_size` 更小的训练图像。修改它，改为对图像和标签做填充，说明被填充像素的标签值，并报告当 `crop_size = (320, 480)` 时数据集这时含有多少个训练样本。


:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/375)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1480)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1480)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1480)
:end_tab:

<!-- slides -->

::: {.slide title="语义分割数据（Semantic Segmentation Data）"}
**语义分割**给*每一个像素*指定一个类别标签，而不是只给整幅图像指定。输出形状等于输入形状；输出通道数等于类别数。

有两项相关的任务需要区分开：

- **图像分割**——按相似性把像素分组（没有语义标签）。纯粹的聚类（clustering）。
- **实例分割**——与语义分割类似，但同一类别的不同实例得到不同的标签（掩码 R-CNN（mask R-CNN））。

![语义分割：狗、猫和背景的像素级标签。](../img/segmentation.svg){width=70%}

这一组幻灯片准备好 **PASCAL VOC 2012** 数据集，以及为全卷积网络（fully convolutional network, FCN）训练所用的数据管线（下一组幻灯片）。
:::

::: {.slide title="下载 VOC 2012（Downloading VOC 2012）"}
下载得到成对的目录：JPEG 图像和分割掩码（mask）。要紧的不变量是：每张输入图像对应一张 RGB 掩码，空间尺寸互相匹配。

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1

. . .

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-2
:::

::: {.slide title="读取图像与标签（Reading images and labels）"}
输入是 RGB 图像；标签也是 RGB 图像——类别编码在*颜色*里，而不是在一个单通道的编号张量里：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3
:::

::: {.slide title="读取图像与标签（续）（Reading images and labels (cont.)）"}
前五张图像及其标签掩码：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4
:::

::: {.slide title="颜色到类别索引（Color → class index）"}
建立一个查找表，把 21 个 RGB 三元组对应到类别索引 0–20。转换之后，每个标签像素都是交叉熵的一个整数目标：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-5
:::

::: {.slide title="颜色到类别索引（续）（Color → class index (cont.)）"}
把每个 RGB 三元组散列成查找表里的一个索引，再让每个标签像素都经过它：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6
:::

::: {.slide title="颜色到类别索引：一块标签（Color → class index: a label patch）" layout="code"}
第一张训练标签上的一块：飞机的像素得到类别 1（`aeroplane`），背景是类别 0：

@semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-7
:::

::: {.slide title="裁剪，不要缩放（Crop, not resize）"}
标准的图像预处理会做缩放——但缩放*标签*会在类别编号之间做插值，这没有意义。对图像和标签使用同一个随机窗口，做随机*裁剪*：

@semantic-segmentation-and-dataset-data-preprocessing-1
:::

::: {.slide title="裁剪，不要缩放（续）（Crop, not resize (cont.)）"}
第一张图像及其标签的五次随机裁剪；每一对共用同一个窗口：

@semantic-segmentation-and-dataset-data-preprocessing-2
:::

::: {.slide title="自定义 Dataset 类（Custom Dataset class）"}
丢掉比裁剪尺寸更小的图像；在 `__getitem__` 里把 RGB 标签转换成类别索引张量：

@semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class
:::

::: {.slide title="训练与验证的加载器（Train + val loaders）"}
打印出的形状应当显示：图像张量带有一个通道轴，而标签张量只有 `(batch, H, W)`。标签没有通道这一维，因为每个像素只存一个类别编号。

@semantic-segmentation-and-dataset-reading-the-dataset-1

. . .

@semantic-segmentation-and-dataset-reading-the-dataset-2
:::

::: {.slide title="可复用的加载器工厂（Reusable loader factory）"}
@semantic-segmentation-and-dataset-putting-it-all-together
:::

::: {.slide title="回顾（Recap）"}
- 语义分割就是逐像素的分类；输出形状与输入形状一致。
- VOC 的标签把类别编码成 RGB 三元组；建立一个查找表来转换。
- 对标签图做缩放是错的；对图像和标签使用同一个窗口做随机裁剪。
- 这一组幻灯片的输出：一个干净的 `(image, label)` 加载器，下一组（FCN）就在它上面训练。
:::
