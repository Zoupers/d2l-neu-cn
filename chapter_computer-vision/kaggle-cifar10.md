# Kaggle 上的图像分类（CIFAR-10）（Image Classification (CIFAR-10) on Kaggle）
:label:`sec_kaggle_cifar10`

到目前为止，我们一直用深度学习（deep learning）框架的高级 API，直接得到张量（tensor）格式的图像数据集（dataset）。然而，自定义的图像数据集常常以图像文件的形式出现。本节我们将从原始图像文件出发，一步步把它们组织、读取，再变换成张量格式。

我们在 :numref:`sec_image_augmentation` 里用 CIFAR-10 数据集做过实验，它是计算机视觉（computer vision）里的一个重要数据集。本节将运用前面几节学到的知识，来实践 CIFAR-10 图像分类（image classification）的 Kaggle 竞赛。竞赛的网址是 https://www.kaggle.com/c/cifar-10

:numref:`fig_kaggle_cifar10` 展示了竞赛网页上的信息。为了提交结果，你需要注册一个 Kaggle 账户。

![CIFAR-10 图像分类竞赛的网页信息。点击 “Data” 标签页即可获得竞赛数据集。](../img/kaggle-cifar10.png)
:width:`600px`
:label:`fig_kaggle_cifar10`

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab mxnet
import collections
import os
import pandas as pd
import shutil
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab pytorch
import collections
import os
import pandas as pd
import shutil
import torchvision
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab jax
import collections
import os
import pandas as pd
import shutil
import tensorflow as tf
```

```{.python .input #kaggle-cifar10-image-classification-cifar-10-on-kaggle-1}
#@tab tensorflow
import collections
import keras
import os
import pandas as pd
import shutil
```

## 获取并组织数据集（Obtaining and Organizing the Dataset）

竞赛数据集分成训练集（training set）和测试集（test set），分别含有 50000 张和 300000 张图像。在测试集里，10000 张图像将用于评价，其余 290000 张不会被评价：放进它们，只是为了让人难以用测试集的*人工*标注结果来作弊。这个数据集里的图像都是 png 彩色（RGB 通道（channel））图像文件，高和宽都是 32 个像素（pixel）。这些图像一共覆盖 10 个类别（category），即飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船和卡车。:numref:`fig_kaggle_cifar10` 的左上角展示了数据集里飞机、汽车和鸟的一些图像。

### 下载数据集（Downloading the Dataset）

登录 Kaggle 之后，我们可以在 :numref:`fig_kaggle_cifar10` 所示的 CIFAR-10 图像分类竞赛网页上点击 “Data” 标签页，再点击 “Download All” 按钮来下载数据集。把下载的文件在 `../data` 里解压，并解压其中的 `train.7z` 和 `test.7z` 之后，你会在下面这些路径里找到整个数据集：

* `../data/cifar-10/train/[1-50000].png`
* `../data/cifar-10/test/[1-300000].png`
* `../data/cifar-10/trainLabels.csv`
* `../data/cifar-10/sampleSubmission.csv`

其中目录 `train` 和 `test` 分别含有训练图像和测试图像，`trainLabels.csv` 给出训练图像的标签（label），`sampleSubmission.csv` 是一个提交文件的样例。

为了便于上手，我们提供了这个数据集的一个小规模样本，含有前 1000 张训练图像和 5 张随机的测试图像。要使用 Kaggle 竞赛的完整数据集，你需要把下面的变量 `demo` 设为 `False`。

```{.python .input #kaggle-cifar10-downloading-the-dataset}
#@save
d2l.DATA_HUB['cifar10_tiny'] = (d2l.DATA_URL + 'kaggle_cifar10_tiny.zip',
                                '2068874e4b9a9f0fb07ebe0ad2b29754449ccacd')

# If you use the full dataset downloaded for the Kaggle competition, set
# `demo` to False
demo = True

if demo:
    data_dir = d2l.download_extract('cifar10_tiny')
else:
    data_dir = '../data/cifar-10/'
```

### 组织数据集（Organizing the Dataset）

我们需要组织数据集，以便于模型（model）的训练和测试。让我们先从 csv 文件里读取标签。下面的函数返回一个字典，把文件名去掉扩展名的部分映射到它的标签。

```{.python .input #kaggle-cifar10-organizing-the-dataset-1}
#@save
def read_csv_labels(fname):
    """Read `fname` to return a filename to label dictionary."""
    with open(fname, 'r') as f:
        # Skip the file header line (column name)
        lines = f.readlines()[1:]
    tokens = [l.rstrip().split(',') for l in lines]
    return dict(((name, label) for name, label in tokens))

labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
print('# training examples:', len(labels))
print('# classes:', len(set(labels.values())))
```

接下来，我们定义函数 `reorg_train_valid`，从原始训练集里划分出验证集（validation set）。这个函数的参数 `valid_ratio` 是验证集中的样本数与原始训练集中的样本数之比。更具体地说，设 $n$ 是样本最少的那个类别的图像数，$r$ 是这个比例。验证集将为每个类别划分出 $\max(\lfloor nr\rfloor,1)$ 张图像。让我们以 `valid_ratio=0.1` 为例。由于原始训练集有 50000 张图像，路径 `train_valid_test/train` 里将有 45000 张图像用于训练，另外 5000 张图像将被划分出来，作为路径 `train_valid_test/valid` 里的验证集。组织好数据集之后，同一类别的图像会被放在同一个文件夹下。

```{.python .input #kaggle-cifar10-organizing-the-dataset-2}
#@save
def copyfile(filename, target_dir):
    """Copy a file into a target directory."""
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(filename, target_dir)

#@save
def reorg_train_valid(data_dir, labels, valid_ratio):
    """Split the validation set out of the original training set."""
    # The number of examples of the class that has the fewest examples in the
    # training dataset
    n = collections.Counter(labels.values()).most_common()[-1][1]
    # The number of examples per class for the validation set
    n_valid_per_label = max(1, math.floor(n * valid_ratio))
    label_count = {}
    for train_file in os.listdir(os.path.join(data_dir, 'train')):
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir, 'train', train_file)
        copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                     'train_valid', label))
        if label not in label_count or label_count[label] < n_valid_per_label:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'valid', label))
            label_count[label] = label_count.get(label, 0) + 1
        else:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'train', label))
    return n_valid_per_label
```

下面的函数 `reorg_test` 组织测试集，供预测时加载数据。

```{.python .input #kaggle-cifar10-organizing-the-dataset-3}
#@save
def reorg_test(data_dir):
    """Organize the testing set for data loading during prediction."""
    for test_file in os.listdir(os.path.join(data_dir, 'test')):
        copyfile(os.path.join(data_dir, 'test', test_file),
                 os.path.join(data_dir, 'train_valid_test', 'test',
                              'unknown'))
```

最后，我们用一个函数来调用上面定义的 `read_csv_labels`、`reorg_train_valid` 和 `reorg_test`。

```{.python .input #kaggle-cifar10-organizing-the-dataset-4}
def reorg_cifar10_data(data_dir, valid_ratio):
    labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
    reorg_train_valid(data_dir, labels, valid_ratio)
    reorg_test(data_dir)
```

这里我们只把批量大小（batch size）设为 32，用于数据集的小规模样本。在训练和测试 Kaggle 竞赛的完整数据集时，`batch_size` 应当设成一个更大的整数，例如 128。我们划分出 10% 的训练样本作为验证集，用来调节超参数（hyperparameter）。

```{.python .input #kaggle-cifar10-organizing-the-dataset-5}
batch_size = 32 if demo else 128
valid_ratio = 0.1
reorg_cifar10_data(data_dir, valid_ratio)
```

## 图像增广（Image Augmentation）

我们用图像增广（image augmentation）来应对过拟合（overfitting）。例如，训练时可以随机地水平翻转图像。我们也可以对彩色图像的三个 RGB 通道做标准化（standardization）。下面列出其中一些你可以调整的操作。

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab mxnet
transform_train = gluon.data.vision.transforms.Compose([
    # Scale the image up to a square of 40 pixels in both height and width
    gluon.data.vision.transforms.Resize(40),
    # Randomly crop a square image of 40 pixels in both height and width to
    # produce a small square of 0.64 to 1 times the area of the original
    # image, and then scale it to a square of 32 pixels in both height and
    # width
    gluon.data.vision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                                   ratio=(1.0, 1.0)),
    gluon.data.vision.transforms.RandomFlipLeftRight(),
    gluon.data.vision.transforms.ToTensor(),
    # Standardize each channel of the image
    gluon.data.vision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                           [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab pytorch
transform_train = torchvision.transforms.Compose([
    # Scale the image up to a square of 40 pixels in both height and width
    torchvision.transforms.Resize(40),
    # Randomly crop a square image of 40 pixels in both height and width to
    # produce a small square of 0.64 to 1 times the area of the original
    # image, and then scale it to a square of 32 pixels in both height and
    # width
    torchvision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                                   ratio=(1.0, 1.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    # Standardize each channel of the image
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab jax
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

def transform_train_fn(image, label):
    """Training augmentation: resize, random crop, flip, normalize."""
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, [40, 40])
    image = tf.image.random_crop(image, size=[32, 32, 3])
    image = tf.image.random_flip_left_right(image)
    image = image / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label

def transform_test_fn(image, label):
    """Test preprocessing: normalize only."""
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label
```

```{.python .input #kaggle-cifar10-image-augmentation-1}
#@tab tensorflow
CIFAR_MEAN = tf.constant([0.4914, 0.4822, 0.4465], dtype=tf.float32)
CIFAR_STD = tf.constant([0.2023, 0.1994, 0.2010], dtype=tf.float32)

def transform_train_fn(image, label):
    """Training augmentation: resize, random crop, flip, normalize."""
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, [40, 40])
    image = tf.image.random_crop(image, size=[32, 32, 3])
    image = tf.image.random_flip_left_right(image)
    image = image / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label

def transform_test_fn(image, label):
    """Test preprocessing: normalize only."""
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - CIFAR_MEAN) / CIFAR_STD
    return image, label
```

测试时，我们只对图像做标准化，以便去掉评价结果里的随机性。

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab mxnet
transform_test = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.ToTensor(),
    gluon.data.vision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                           [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab pytorch
transform_test = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])
```

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab jax
# Test transform is defined above as transform_test_fn
```

```{.python .input #kaggle-cifar10-image-augmentation-2}
#@tab tensorflow
# Test transform is defined above as transform_test_fn
```

## 读取数据集（Reading the Dataset）

接下来，我们读取由原始图像文件组成、已经组织好的数据集。每个样本包括一幅图像和一个标签。

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab mxnet
train_ds, valid_ds, train_valid_ds, test_ds = [
    gluon.data.vision.ImageFolderDataset(
        os.path.join(data_dir, 'train_valid_test', folder))
    for folder in ['train', 'valid', 'train_valid', 'test']]
```

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab pytorch
train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_train) for folder in ['train', 'train_valid']]

valid_ds, test_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_test) for folder in ['valid', 'test']]
```

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab jax
def _load_image_folder_tf(folder_path):
    """Load images from a class-subfolder directory into a tf.data.Dataset
    of (image, label) where image is uint8 [H, W, 3] and label is int."""
    ds = tf.keras.utils.image_dataset_from_directory(
        folder_path, label_mode='int', image_size=(32, 32),
        batch_size=None, shuffle=False)
    return ds

train_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train'))
train_valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train_valid'))
valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'valid'))
test_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'test'))
```

```{.python .input #kaggle-cifar10-reading-the-dataset-1}
#@tab tensorflow
def _load_image_folder_tf(folder_path):
    """Load images from a class-subfolder directory into a tf.data.Dataset
    of (image, label) where image is uint8 [H, W, 3] and label is int."""
    ds = keras.utils.image_dataset_from_directory(
        folder_path, label_mode='int', image_size=(32, 32),
        batch_size=None, shuffle=False)
    return ds

train_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train'))
train_valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'train_valid'))
valid_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'valid'))
test_ds = _load_image_folder_tf(
    os.path.join(data_dir, 'train_valid_test', 'test'))
```

训练时，我们需要指定上面定义的全部图像增广操作。当验证集在调节超参数期间用于模型评价时，不应当引入来自图像增广的随机性。在最终预测之前，我们在合并后的训练集和验证集上训练模型，以充分利用全部有标签的数据。

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab mxnet
train_iter, train_valid_iter = [gluon.data.DataLoader(
    dataset.transform_first(transform_train), batch_size, shuffle=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = gluon.data.DataLoader(
    valid_ds.transform_first(transform_test), batch_size, shuffle=False)

test_iter = gluon.data.DataLoader(
    test_ds.transform_first(transform_test), batch_size, shuffle=False)
```

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab pytorch
train_iter, train_valid_iter = [torch.utils.data.DataLoader(
    dataset, batch_size, shuffle=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = torch.utils.data.DataLoader(valid_ds, batch_size, shuffle=False)

test_iter = torch.utils.data.DataLoader(test_ds, batch_size, shuffle=False)
```

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab jax
train_iter = (train_ds.map(transform_train_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .shuffle(10000).batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
train_valid_iter = (train_valid_ds.map(transform_train_fn,
                    num_parallel_calls=tf.data.AUTOTUNE)
                    .shuffle(10000).batch(batch_size)
                    .prefetch(tf.data.AUTOTUNE))
valid_iter = (valid_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
test_iter = (test_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch_size)
             .prefetch(tf.data.AUTOTUNE))
```

```{.python .input #kaggle-cifar10-reading-the-dataset-2}
#@tab tensorflow
train_iter = (train_ds.map(transform_train_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .shuffle(10000).batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
train_valid_iter = (train_valid_ds.map(transform_train_fn,
                    num_parallel_calls=tf.data.AUTOTUNE)
                    .shuffle(10000).batch(batch_size)
                    .prefetch(tf.data.AUTOTUNE))
valid_iter = (valid_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))
test_iter = (test_ds.map(transform_test_fn, num_parallel_calls=tf.data.AUTOTUNE)
             .batch(batch_size)
             .prefetch(tf.data.AUTOTUNE))
```

## 定义模型（Defining the Model）

:begin_tab:`mxnet`
这里，我们基于 `HybridBlock` 类来构建残差块（residual block），这与 :numref:`sec_resnet` 里描述的实现略有不同。这样做是为了提高计算效率。
:end_tab:

```{.python .input #kaggle-cifar10-defining-the-model-1}
#@tab mxnet
class Residual(nn.HybridBlock):
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super(Residual, self).__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               strides=strides, use_bias=False)
        self.conv2 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               use_bias=False)
        if use_1x1conv:
            self.conv3 = nn.Conv2D(num_channels, kernel_size=1,
                                   strides=strides, use_bias=False)
            self.bn3 = nn.BatchNorm()
        else:
            self.conv3 = None
        self.bn1 = nn.BatchNorm()
        self.bn2 = nn.BatchNorm()

    def forward(self, X):
        Y = npx.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        return npx.relu(Y + X)
```

:begin_tab:`mxnet`
接下来，我们定义 ResNet-18 模型。
:end_tab:

```{.python .input #kaggle-cifar10-defining-the-model-2}
#@tab mxnet
def resnet18(num_classes):
    net = nn.HybridSequential()
    net.add(nn.Conv2D(64, kernel_size=3, strides=1, padding=1,
                      use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))

    def resnet_block(num_channels, num_residuals, first_block=False):
        blk = nn.HybridSequential()
        for i in range(num_residuals):
            if i == 0 and not first_block:
                blk.add(Residual(num_channels, use_1x1conv=True, strides=2))
            else:
                blk.add(Residual(num_channels))
        return blk

    net.add(resnet_block(64, 2, first_block=True),
            resnet_block(128, 2),
            resnet_block(256, 2),
            resnet_block(512, 2))
    net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    return net
```

:begin_tab:`mxnet`
训练开始之前，我们用 He 初始化（He initialization）（:numref:`subsec_he_init`）来初始化权重，它适合带 ReLU 激活（activation）的网络。
:end_tab:

:begin_tab:`pytorch, tensorflow, jax`
我们使用三通道输入的 ResNet-18 模型 `d2l.resnet18`。它的权重从 He 初始化（:numref:`subsec_he_init`）开始，这种初始化适合带 ReLU 激活的网络。
:end_tab:

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab mxnet
def get_net(devices):
    num_classes = 10
    net = resnet18(num_classes)
    net.initialize(device=devices, init=init.MSRAPrelu('in', 0))  # He
    return net

loss = gluon.loss.SoftmaxCrossEntropyLoss()
```

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab pytorch
def get_net():
    return d2l.resnet18(10, 3)

loss = nn.CrossEntropyLoss(reduction="none")
```

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab jax
def get_net():
    return d2l.resnet18(10, 3, rngs=nnx.Rngs(d2l.get_key()))

def loss_fn(logits, labels):
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels)
```

```{.python .input #kaggle-cifar10-defining-the-model-3}
#@tab tensorflow
def get_net():
    return d2l.resnet18(10, 3)

loss = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')
```

## 定义训练函数（Defining the Training Function）

我们将根据模型在验证集上的表现来选择模型并调节超参数。下面，我们定义模型训练函数 `train`。

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab mxnet
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    trainer = gluon.Trainer(net.collect_params(), 'sgd',
                            {'learning_rate': lr, 'momentum': 0.9, 'wd': wd})
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        if epoch > 0 and epoch % lr_period == 0:
            trainer.set_learning_rate(trainer.learning_rate * lr_decay)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(
                net, features, labels.astype('float32'), loss, trainer,
                devices, d2l.split_batch)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpus(net, valid_iter,
                                                   d2l.split_batch)
            animator.add(epoch + 1, (None, None, valid_acc))
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab pytorch
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    trainer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9,
                              weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    best_valid_acc = None
    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(net, features, labels,
                                          loss, trainer, devices)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpu(net, valid_iter)
            best_valid_acc = valid_acc if best_valid_acc is None else max(
                best_valid_acc, valid_acc)
            animator.add(epoch + 1, (None, None, valid_acc))
        scheduler.step()
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', best valid acc {best_valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab jax
def train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
          lr_decay):
    # `optax.exponential_decay` counts gradient-update steps, not epochs.
    # Scale by `num_batches` so that the learning rate decays every
    # `lr_period` epochs.
    num_batches = int(train_iter.cardinality().numpy())
    schedule = optax.exponential_decay(
        init_value=lr, transition_steps=lr_period * num_batches,
        decay_rate=lr_decay, staircase=True)
    tx = optax.chain(optax.add_decayed_weights(wd),
                     optax.sgd(schedule, momentum=0.9))
    optimizer = nnx.Optimizer(net, tx, wrt=nnx.Param)
    train_net = nnx.view(net, use_running_average=False)
    eval_net = nnx.view(net, use_running_average=True)
    timer = d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)

    @nnx.jit
    def train_step(net, optimizer, X, y):
        def compute_loss(net):
            logits = net(X)
            l = loss_fn(logits, y)
            return l.mean(), (l.sum(), (logits.argmax(axis=-1) == y).sum())
        (_, (l_sum, acc)), grads = nnx.value_and_grad(
            compute_loss, has_aux=True)(net)
        optimizer.update(net, grads)
        return l_sum, acc

    @nnx.jit
    def eval_step(net, X, y):
        logits = net(X)
        return (logits.argmax(axis=-1) == y).sum()

    for epoch in range(num_epochs):
        loss_sum = jnp.array(0.0)
        train_correct = jnp.array(0)
        num_examples = 0
        timer.start()
        for i, (features, labels) in enumerate(train_iter):
            X = jnp.array(features.numpy())  # Already NHWC from tf.data
            y = jnp.array(labels.numpy())
            l, acc = train_step(train_net, optimizer, X, y)
            loss_sum += l
            train_correct += acc
            num_examples += len(labels)
        loss_sum, train_correct = jax.device_get((loss_sum, train_correct))
        timer.stop()
        train_loss = float(loss_sum) / num_examples
        train_acc = float(train_correct) / num_examples
        if valid_iter is not None:
            valid_correct = jnp.array(0)
            valid_examples = 0
            for features, labels in valid_iter:
                X = jnp.array(features.numpy())  # Already NHWC
                y = jnp.array(labels.numpy())
                valid_correct += eval_step(eval_net, X, y)
                valid_examples += len(labels)
            valid_acc = float(jax.device_get(valid_correct)) / valid_examples
        animator.add(epoch + 1, (train_loss, train_acc,
                                 valid_acc if valid_iter is not None else None))
    measures = (f'train loss {train_loss:.3f}, '
                f'train acc {train_acc:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{num_examples * num_epochs / timer.sum():.1f}'
          f' examples/sec')
    return net
```

```{.python .input #kaggle-cifar10-defining-the-training-function}
#@tab tensorflow
def train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
          lr_decay):
    # Keras's `ExponentialDecay` counts gradient-update steps, not epochs.
    # Scale by `num_batches` so that the learning rate decays every
    # `lr_period` epochs.
    num_batches = sum(1 for _ in train_iter)
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr,
        decay_steps=lr_period * num_batches,
        decay_rate=lr_decay,
        staircase=True)
    optimizer = keras.optimizers.SGD(learning_rate=lr_schedule, momentum=0.9,
                                     weight_decay=wd)
    timer = d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            with tf.GradientTape() as tape:
                logits = net(features, training=True)
                l = loss(labels, logits)
            grads = tape.gradient(l, net.trainable_variables)
            optimizer.apply_gradients(zip(grads, net.trainable_variables))
            acc = tf.reduce_sum(tf.cast(
                tf.argmax(logits, axis=1) == tf.cast(labels, tf.int64),
                tf.float32))
            metric.add(float(tf.reduce_sum(l)), float(acc), len(labels))
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_metric = d2l.Accumulator(2)
            for features, labels in valid_iter:
                logits = net(features, training=False)
                valid_metric.add(
                    float(tf.reduce_sum(tf.cast(
                        tf.argmax(logits, axis=1) == tf.cast(labels, tf.int64),
                        tf.float32))),
                    len(labels))
            valid_acc = valid_metric[0] / valid_metric[1]
            animator.add(epoch + 1, (None, None, valid_acc))
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
          f' examples/sec')
    return net
```

## 训练并验证模型（Training and Validating the Model）

现在，我们可以训练并验证模型。下面所有的超参数都可以调节。例如，我们可以增加轮（epoch）数。当 `lr_period` 和 `lr_decay` 分别设为 4 和 0.9 时，优化算法（optimization algorithm）的学习率（learning rate）会在每 4 轮之后乘以 0.9。只是为了便于演示，这里我们只训练 20 轮。当 `demo=True` 时，这个很小的样本每个类别只有几张验证图像，因此验证准确率（accuracy）是对流水线（pipeline）的一次噪声很大的冒烟测试，而不是一个有意义的竞赛分数。要用完整数据集（`demo=False`）以及练习里更长的方案，才能评估模型的质量。

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab mxnet
# lr divided by batch_size: gluon Trainer no longer rescales (issue 7 fix in d2l.train_batch_ch13)
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 20, 0.00015625, 5e-4
lr_period, lr_decay, net = 4, 0.9, get_net(devices)
net.hybridize()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab pytorch
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 20, 0.001, 5e-4
lr_period, lr_decay, net = 4, 0.9, get_net()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab jax
num_epochs, lr, wd = 20, 0.005, 5e-4
lr_period, lr_decay = 4, 0.9
net = get_net()
net = train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
            lr_decay)
```

```{.python .input #kaggle-cifar10-training-and-validating-the-model}
#@tab tensorflow
num_epochs, lr, wd = 20, 0.001, 5e-4
lr_period, lr_decay = 4, 0.9
net = get_net()
net = train(net, train_iter, valid_iter, num_epochs, lr, wd, lr_period,
            lr_decay)
```

## 对测试集分类并在 Kaggle 上提交结果（Classifying the Testing Set and Submitting Results on Kaggle）

在用超参数得到一个有希望的模型之后，我们用全部有标签的数据（包括验证集）重新训练模型，并对测试集分类。

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab mxnet
net, preds = get_net(devices), []
net.hybridize()
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

for X, _ in test_iter:
    y_hat = net(X.to_device(devices[0]))
    preds.extend(y_hat.argmax(axis=1).astype(int).asnumpy())
sorted_ids = list(range(1, len(test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: train_valid_ds.synsets[x])
df.to_csv('submission.csv', index=False)
```

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab pytorch
net, preds = get_net(), []
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

for X, _ in test_iter:
    y_hat = net(X.to(devices[0]))
    preds.extend(y_hat.argmax(dim=1).type(torch.int32).cpu().numpy())
sorted_ids = list(range(1, len(test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: train_valid_ds.classes[x])
df.to_csv('submission.csv', index=False)
```

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab jax
net, preds = get_net(), []
net = train(net, train_valid_iter, None, num_epochs, lr, wd, lr_period,
            lr_decay)

for X, _ in test_iter:
    X_jax = jnp.array(X.numpy())  # Already NHWC from tf.data
    y_hat = nnx.view(net, use_running_average=True)(X_jax)
    preds.extend(np.array(y_hat.argmax(axis=-1)))
# Get class names from the train_valid dataset directory
class_names = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'train_valid')))
sorted_ids = list(range(1, sum(1 for _ in test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: class_names[x])
df.to_csv('submission.csv', index=False)
```

```{.python .input #kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle}
#@tab tensorflow
net = get_net()
net = train(net, train_valid_iter, None, num_epochs, lr, wd, lr_period,
            lr_decay)
preds = []
for X, _ in test_iter:
    y_hat = net(X, training=False)
    preds.extend(tf.argmax(y_hat, axis=1).numpy())
# Get class names from the train_valid dataset directory
class_names = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'train_valid')))
sorted_ids = list(range(1, sum(1 for _ in test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: class_names[x])
df.to_csv('submission.csv', index=False)
```

上面的代码会生成一个 `submission.csv` 文件，其格式符合 Kaggle 竞赛的要求。向 Kaggle 提交结果的方法与 :numref:`sec_kaggle_house` 里的相似。

## 小结

* 把含有原始图像文件的数据集组织成所要求的格式之后，我们就可以读取它们。

:begin_tab:`mxnet`
* 在图像分类竞赛里，我们可以使用卷积神经网络（convolutional neural network）、图像增广和混合式编程（hybrid programming）。
:end_tab:

:begin_tab:`pytorch`
* 在图像分类竞赛里，我们可以使用卷积神经网络和图像增广。
:end_tab:

:begin_tab:`jax`
* 在图像分类竞赛里，我们可以使用卷积神经网络和图像增广。
:end_tab:

:begin_tab:`tensorflow`
* 在图像分类竞赛里，我们可以使用卷积神经网络和图像增广。
:end_tab:

## 练习

1. `reorg_train_valid` 把每个类别的 $\max(\lfloor nr\rfloor,1)$ 张图像放进验证集。对演示数据（从 `labels` 里找出 $n$）和完整数据集，都在 `valid_ratio = 0.1` 下计算验证集的大小。把每张验证图像看成一次独立的伯努利试验（Bernoulli trial），并在演示划分的准确率为 50%、完整划分的准确率为 90% 时，计算验证准确率的标准误差（standard error）。把两个独立估计之差的标准误差的两倍当作阈值，判断每个划分上两次运行之间 0.5、2 和 10 个百分点的差别里，哪些能与噪声区分开。
1. 在写出 `submission.csv` 之前，代码把测试编号按字符串排序。通过确定测试图像从 `train_valid_test/test/unknown` 被读出的顺序来解释为什么，并按这个顺序列出 300000 张图像的完整测试集的前八个编号。如果编号保持数值顺序，一个预测完全正确的分类器大约会得到多少分，为什么？
1. 对这个 Kaggle 竞赛使用完整的 CIFAR-10 数据集。把超参数设为 `batch_size = 128`、`num_epochs = 100`、`lr = 0.1`、`lr_period = 50` 和 `lr_decay = 0.1`。看看你在这个竞赛里能达到多大的准确率和什么样的排名。你能进一步改进它们吗？
1. 不使用图像增广时，你能得到多大的准确率？
1. 本节的 ResNet-18 以一个步幅为 1 的 $3\times 3$ 卷积开始，并且没有最大池化（max-pooling）层，而 :numref:`sec_resnet` 里用于 ImageNet 的 ResNet-18 以一个步幅为 2 的 $7\times 7$ 卷积开始，后面接一个步幅为 2 的 $3\times 3$ 最大池化。对 $32\times 32$ 的输入，计算两个网络在四个残差阶段之后特征图（feature map）的高和宽。然后把本节网络的 stem 换成 ImageNet 的 stem，用相同的学习率日程在完整数据集上训练两个网络，并比较它们的验证准确率。从特征图的大小来解释这个结果。
1. 测试时增广（test-time augmentation）对每张测试图像的若干变换副本的预测取平均。对一个在完整数据集上训练的网络，对每张验证图像及其水平翻转的 softmax 输出取平均，并把得到的验证准确率与只用不翻转的图像时的准确率比较。利用验证准确率的标准误差，说明这个差别是否超过了验证集的噪声，并解释为什么水平翻转适合这个用途，而垂直翻转不适合。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/379)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1479)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1479)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1479)
:end_tab:

<!-- slides -->

::: {.slide title="Kaggle 上的 CIFAR-10（Kaggle CIFAR-10）"}
这是一组收尾的幻灯片：把本章的各部分（增广、微调（fine-tuning）、现代的 CNN 架构（architecture））组装起来，去参加一个 Kaggle 竞赛。CIFAR-10 已经被做得烂熟了，但它的规模正好适合教学——小到能放进内存，大到使增广和集成（ensembling）有意义。

![Kaggle 上的 CIFAR-10 竞赛页面。](../img/kaggle-cifar10.png){width=72%}

@kaggle-cifar10-image-classification-cifar-10-on-kaggle
:::

::: {.slide title="下载（Downloading）"}
书里用的是很小的演示子集；真正参赛时再换成完整数据集：

@kaggle-cifar10-downloading-the-dataset
:::

::: {.slide title="组织数据集（Organizing the dataset）"}
Kaggle 把所有东西放在一个文件夹里；大多数视觉工具包期望的是按类别分文件夹的布局（`train/<class>/img.png`）。根据 labels.csv 建立这种布局：

@kaggle-cifar10-organizing-the-dataset-1
:::

::: {.slide title="组织数据集（续）（Organizing the dataset (cont.)）"}
把每张训练图像复制到它的类别文件夹里；`reorg_train_valid` 先根据最稀有的类别来确定验证集划分的大小：

@-kaggle-cifar10-organizing-the-dataset-2[1-14]
:::

::: {.slide title="划分出验证集（Splitting off a validation set）"}
每个类别贡献同样数量的验证图像；其余的进入 `train`，而全部都进入 `train_valid`：

@-kaggle-cifar10-organizing-the-dataset-2[15-28]
:::

::: {.slide title="运行重组（Run the reorg）"}
没有标签的测试图像进入单独的一个 `unknown` 文件夹：

@kaggle-cifar10-organizing-the-dataset-3

. . .

@kaggle-cifar10-organizing-the-dataset-4

. . .

@kaggle-cifar10-organizing-the-dataset-5
:::

::: {.slide title="增广流水线（Augmentation pipelines）"}
标准的做法——训练时随机裁剪、翻转、归一化（normalize）；评价时只做归一化：

@kaggle-cifar10-image-augmentation-1

. . .

@kaggle-cifar10-image-augmentation-2
:::

::: {.slide title="数据加载器（Data loaders）" except="jax,tensorflow"}
基于文件夹的数据集，加上增广流水线：

@kaggle-cifar10-reading-the-dataset-1

. . .

@kaggle-cifar10-reading-the-dataset-2
:::

::: {.slide title="数据加载器（Data loaders）" only="jax,tensorflow"}
四个划分的、基于文件夹的数据集：

@kaggle-cifar10-reading-the-dataset-1
:::

::: {.slide title="数据加载器（续）（Data loaders (cont.)）" only="jax,tensorflow"}
把它们分成小批量（minibatch），并接上增广流水线：

@kaggle-cifar10-reading-the-dataset-2
:::

::: {.slide title="ResNet-18 的残差块（ResNet-18 residual block）" only="mxnet"}
从零开始训练：核心单元是 ResNet 的残差块，两个 3×3 卷积，加上一条恒等或 1×1 的捷径（shortcut）。

@kaggle-cifar10-defining-the-model-1
:::

::: {.slide title="从零训练的 ResNet-18（ResNet-18, trained from scratch）" except="mxnet"}
这一次没有迁移学习（transfer learning）——CIFAR-10 小到可以从零训练。模型是 ResNet 那一章里的 ResNet-18：四个残差阶段，分辨率减半、通道变宽，然后是全局平均池化（global average pooling），以及一个给出 10 个类别 logit 的全连接层。
:::

::: {.slide title="组装 ResNet-18（Assembling ResNet-18）" only="mxnet"}
四个残差阶段做下采样并加宽通道；全局平均池化和一个全连接层给出 10 个类别 logit：

@kaggle-cifar10-defining-the-model-2
:::

::: {.slide title="框架里的模型约定（Framework model contract）"}
`get_net` 返回一个 ResNet-18，它把一个 CIFAR-10 图像的小批量映射成形状为 `(batch, 10)` 的 logit；交叉熵（cross-entropy）是训练损失（loss）。

@kaggle-cifar10-defining-the-model-3
:::

::: {.slide title="训练函数（Training function）"}
带动量（momentum）的随机梯度下降（stochastic gradient descent, SGD）、加上权重衰减（weight decay）、再加上学习率的阶梯衰减，是小图像视觉里的经典做法。这个很长的辅助函数主要是把这套做法适配到各个框架，所以要讲清楚那个不变的循环：

- 增广并加载一个小批量；
- 计算 logit 和交叉熵；
- 用动量和权重衰减做反向传播（backpropagation）；
- 按学习率日程走一步；
- 记录验证准确率，供模型选择使用。
:::

::: {.slide title="训练（Train）"}
验证准确率显示增广和学习率日程是否有帮助：

@kaggle-cifar10-training-and-validating-the-model
:::

::: {.slide title="提交预测（Submit predictions）"}
在训练数据加验证数据上重新训练，在测试集上运行，并写出一份 Kaggle 格式的 CSV：

@-kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle
:::

::: {.slide title="提交预测（续）（Submit predictions (cont.)）"}
在全部有标签的数据上重新训练的那一次运行：

@!kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle
:::

::: {.slide title="回顾（Recap）"}
- 真实的竞赛流程：下载 → 重组文件 → 增广 → 训练 → 预测 → 提交。
- 在 CIFAR-10 这个规模上，增广比模型上的小改动更要紧。
- 从零训练的 ResNet-18 加上标准做法是一个很强的基线（baseline）；本章的技术（mixup、cutmix、余弦日程、更长的训练）把它推得更高。
- 这条流水线可以扩展到 ImageNet——变的只是模型大小和训练时间。
:::
