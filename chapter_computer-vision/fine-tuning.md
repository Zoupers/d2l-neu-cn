# 微调（Fine-Tuning）
:label:`sec_fine_tuning`

在前面的章节里，我们讨论了如何在只有 60000 张图像的 Fashion-MNIST 训练数据集上训练模型（model）。我们也介绍了 ImageNet，它是学术界使用最广的大规模图像数据集（dataset），拥有超过 1000 万张图像和 1000 个物体。然而，我们通常遇到的数据集，规模介于这两者之间。

假设我们想从图像里识别不同类型的椅子，再向用户推荐购买链接。一种可能的做法是：先确定 100 种常见的椅子，为每种椅子从不同角度拍摄 1000 张图像，然后在收集到的图像数据集上训练一个分类（classification）模型。尽管这个椅子数据集可能比 Fashion-MNIST 数据集更大，样本（example）数量仍然不到 ImageNet 的十分之一。这可能导致那些适用于 ImageNet 的复杂模型，在这个椅子数据集上过拟合（overfitting）。此外，由于训练样本数量有限，训练出来的模型，其准确率（accuracy）可能达不到实际要求。

为了解决上面的问题，一个显而易见的办法是收集更多数据。然而，收集和标注（labeling）数据可能花费大量的时间和金钱。例如，为了收集 ImageNet 数据集，研究者从研究经费里花掉了数百万美元。尽管眼下收集数据的成本已经显著降低，这笔成本仍然不能忽略。

另一种办法是应用*迁移学习*（transfer learning），把从*源数据集*（source dataset）上学到的知识迁移到*目标数据集*（target dataset）。例如，尽管 ImageNet 数据集里的大多数图像都与椅子无关，在这个数据集上训练的模型却可能提取出更一般的图像特征（feature），这些特征有助于识别边缘、纹理（texture）、形状以及物体的构成。这些相似的特征，对识别椅子可能同样有效。

## 步骤（Steps）

本节介绍迁移学习里一种常用的技术：*微调*（fine-tuning）。如 :numref:`fig_finetune` 所示，微调由下面四步组成：

1. 在一个源数据集（例如 ImageNet 数据集）上预训练（pretraining）一个神经网络（neural network）模型，即*源模型*（source model）。
1. 创建一个新的神经网络模型，即*目标模型*（target model）。它复制源模型上除输出层以外的全部模型设计及其参数（parameter）。我们假定这些模型参数包含着从源数据集学到的知识，并且这些知识也同样适用于目标数据集。我们还假定，源模型的输出层与源数据集的标签（label）密切相关，因此目标模型不用它。
1. 给目标模型增加一个输出层，其输出个数等于目标数据集里的类别（category）数。然后随机初始化（initialization）这一层的模型参数。
1. 在目标数据集（例如一个椅子数据集）上训练目标模型。输出层将从头训练，而所有其他层的参数则在源模型参数的基础上微调。

![微调。](../img/finetune.svg)
:label:`fig_finetune`

当目标数据集比源数据集小得多的时候，微调有助于提高模型的泛化（generalization）能力。

## 热狗识别（Hot Dog Recognition）

我们用一个具体的例子来演示微调：热狗识别。我们将在一个小数据集上微调一个 ResNet 模型，这个模型已经在 ImageNet 数据集上预训练过。这个小数据集由数千张有热狗和没有热狗的图像组成。我们将用微调后的模型从图像里识别热狗。

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #fine-tuning-hot-dog-recognition}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab mxnet
import os
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab pytorch
import os
import torchvision
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab jax
import os
import tensorflow as tf
from d2l.nnx_resnet import Bottleneck, ResNet50
```

```{.python .input #fine-tuning-hot-dog-recognition-1}
#@tab tensorflow
import keras
import os
```

```{.python .input #fine-tuning-hot-dog-recognition-2}
#@tab jax
# Activation (gradient) checkpointing. Fine-tuning ResNet-50 at batch size 128
# would otherwise hold the whole forward graph's activations live for the
# backward pass (~23 GB). Wrapping each residual block (`Bottleneck`) in
# `nnx.remat` recomputes that block's activations during backprop instead of
# storing them, cutting the peak to ~6 GB. `nnx.remat` propagates state
# correctly, so gradients and batch-norm running statistics are identical to
# the un-checkpointed model.
if not getattr(Bottleneck, '_d2l_remat', False):
    Bottleneck.__call__ = nnx.remat(Bottleneck.__call__)
    Bottleneck._d2l_remat = True
```

### 读取数据集（Reading the Dataset）

我们使用的热狗数据集取自网上的图像。这个数据集包含 1400 张含有热狗的正类（positive class）图像，以及同样多的、含有其他食物的负类（negative class）图像。两个类别各用 1000 张图像做训练，其余的做测试。

解压下载得到的数据集之后，我们得到两个文件夹 `hotdog/train` 和 `hotdog/test`。两个文件夹里都有 `hotdog` 和 `not-hotdog` 子文件夹，其中每一个都装着对应类别的图像。

```{.python .input #fine-tuning-reading-the-dataset-1}
#@save
d2l.DATA_HUB['hotdog'] = (d2l.DATA_URL + 'hotdog.zip', 
                         'fba480ffa8aa7e0febbb511d181409f899b9baa5')

data_dir = d2l.download_extract('hotdog')
```

我们创建两个实例，分别读取训练数据集和测试数据集里的全部图像文件。

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab mxnet
train_imgs = gluon.data.vision.ImageFolderDataset(
    os.path.join(data_dir, 'train'))
test_imgs = gluon.data.vision.ImageFolderDataset(
    os.path.join(data_dir, 'test'))
```

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab pytorch
train_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'))
test_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'))
```

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab jax
# Load images as (PIL.Image, label) lists for compatibility with show_images
from PIL import Image as _PILImage
import pathlib

def _load_image_folder(path):
    """Load images from a directory with class subfolders, returning
    a list of (PIL.Image, class_index) tuples."""
    path = pathlib.Path(path)
    class_names = sorted([p.name for p in path.iterdir() if p.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    items = []
    for cls in class_names:
        for img_path in sorted((path / cls).iterdir()):
            try:
                img = _PILImage.open(str(img_path)).convert('RGB')
                items.append((img, class_to_idx[cls]))
            except Exception:
                continue
    return items

train_imgs = _load_image_folder(os.path.join(data_dir, 'train'))
test_imgs = _load_image_folder(os.path.join(data_dir, 'test'))
```

```{.python .input #fine-tuning-reading-the-dataset-2}
#@tab tensorflow
from PIL import Image as _PILImage
import pathlib

def _load_image_folder(path):
    """Load images from a directory with class subfolders, returning
    a list of (PIL.Image, class_index) tuples."""
    path = pathlib.Path(path)
    class_names = sorted([p.name for p in path.iterdir() if p.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    items = []
    for cls in class_names:
        for img_path in sorted((path / cls).iterdir()):
            try:
                img = _PILImage.open(str(img_path)).convert('RGB')
                items.append((img, class_to_idx[cls]))
            except Exception:
                continue
    return items

train_imgs = _load_image_folder(os.path.join(data_dir, 'train'))
test_imgs = _load_image_folder(os.path.join(data_dir, 'test'))
```

下面给出前 8 张正例（positive example）和后 8 张负类图像。可以看出，这些图像的大小和宽高比（aspect ratio）各不相同。

```{.python .input #fine-tuning-reading-the-dataset-3}
hotdogs = [train_imgs[i][0] for i in range(8)]
not_hotdogs = [train_imgs[-i - 1][0] for i in range(8)]
d2l.show_images(hotdogs + not_hotdogs, 2, 8, scale=1.4);
```

训练时，我们先从图像里裁剪（crop）一块大小随机、宽高比也随机的区域，再把这块区域缩放到 $224 \times 224$ 的输入图像。测试时，我们把图像的高和宽都缩放到 256 像素（pixel），再裁剪中央一块 $224 \times 224$ 的区域作为输入。此外，对红、绿、蓝这三个 RGB 颜色通道（channel），我们逐通道*标准化*（standardize）它们的取值。具体地说，从该通道的每个值里减去该通道的均值（mean），再把结果除以该通道的标准差（standard deviation）。

:begin_tab:`jax`
图像在加载时就被调整到 $256 \times 256$ 像素，因此训练时的裁剪是一个大小和宽高比都固定的随机 $224 \times 224$ 窗口，取出来的时候不再重新缩放。
:end_tab:

:begin_tab:`tensorflow`
图像在加载时就被调整到 $256 \times 256$ 像素，因此训练时的裁剪是一个大小和宽高比都固定的随机 $224 \times 224$ 窗口，取出来的时候不再重新缩放。这里不做标准化，而是使用 Keras 的 `resnet50.preprocess_input`：它把 RGB 转换成 BGR，并减去 ImageNet 各通道的均值，但不除以标准差。这正是预训练的 Keras 权重（weight）所期望的约定。
:end_tab:



```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab mxnet
# Specify the means and standard deviations of the three RGB channels to
# standardize each channel
normalize = gluon.data.vision.transforms.Normalize(
    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_augs = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.RandomResizedCrop(224),
    gluon.data.vision.transforms.RandomFlipLeftRight(),
    gluon.data.vision.transforms.ToTensor(),
    normalize])

test_augs = gluon.data.vision.transforms.Compose([
    gluon.data.vision.transforms.Resize(256),
    gluon.data.vision.transforms.CenterCrop(224),
    gluon.data.vision.transforms.ToTensor(),
    normalize])
```

```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab pytorch
# Specify the means and standard deviations of the three RGB channels to
# standardize each channel
normalize = torchvision.transforms.Normalize(
    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomResizedCrop(224),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    normalize])

test_augs = torchvision.transforms.Compose([
    torchvision.transforms.Resize([256, 256]),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    normalize])
```

```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab jax
# Image preprocessing. We use `tf.image` ops so the pipeline can run
# inside `tf.data.Dataset.map`. The ImageNet RGB mean/std normalization
# matches the preprocessing expected by the pretrained ImageNet ResNet
# weights.
IMG_SIZE = 224
_IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
_IMAGENET_STD  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

def _normalize(x):
    return (tf.cast(x, tf.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD

def train_preprocess(x):
    # `x` is a (256, 256, 3) float32 RGB image with values in [0, 255].
    x = tf.image.random_crop(x, size=(IMG_SIZE, IMG_SIZE, 3))
    x = tf.image.random_flip_left_right(x)
    return _normalize(x)

def test_preprocess(x):
    x = tf.image.resize_with_crop_or_pad(x, IMG_SIZE, IMG_SIZE)
    return _normalize(x)
```

```{.python .input #fine-tuning-reading-the-dataset-4}
#@tab tensorflow
# Plain tf.image / tf.data preprocessing for Keras ResNet50 (NHWC). Keras
# ResNet50 expects its own `preprocess_input` convention, not an RGB
# mean/std normalization.
IMG_SIZE = 224

def _normalize(x):
    return tf.keras.applications.resnet50.preprocess_input(
        tf.cast(x, tf.float32))

def train_augs(x, training=False):
    # Input is (256, 256, 3) — already resized by image_dataset_from_directory.
    x = tf.image.random_crop(x, (IMG_SIZE, IMG_SIZE, 3))
    x = tf.image.random_flip_left_right(x)
    return _normalize(x)

def test_augs(x, training=False):
    # Input is (256, 256, 3) — already resized by image_dataset_from_directory.
    # Center crop to IMG_SIZE x IMG_SIZE.
    off = (256 - IMG_SIZE) // 2
    x = x[off:off + IMG_SIZE, off:off + IMG_SIZE, :]
    return _normalize(x)
```

### 定义并初始化模型（Defining and Initializing the Model）

:begin_tab:`mxnet,pytorch`
我们用在 ImageNet 数据集上预训练的 ResNet-18 作为源模型。这里指定 `pretrained=True`，以便自动下载预训练的模型参数。如果是第一次使用这个模型，下载需要连接互联网。
:end_tab:

:begin_tab:`jax`
我们用一个在 ImageNet 上预训练的 NNX ResNet-50 作为源模型。它官方的 Microsoft safetensors 从 Hugging Face 下载，并直接映射进这个带状态（state）的 NNX 模型。如果是第一次使用这个模型，下载需要连接互联网。
:end_tab:

:begin_tab:`tensorflow`
我们用在 ImageNet 数据集上预训练的 ResNet-50 作为源模型。（Keras 3 的 `keras.applications` 并不附带预训练的 ResNet-18，所以这里用 ResNet-50。）这里指定 `weights='imagenet'`，以便自动下载预训练的模型参数。如果是第一次使用这个模型，下载需要连接互联网。
:end_tab:

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab mxnet
pretrained_net = gluon.model_zoo.vision.resnet18_v2(pretrained=True)
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab pytorch
pretrained_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab jax
_dummy = jnp.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=jnp.float32)
pretrained_net = ResNet50.from_pretrained()
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-1}
#@tab tensorflow
# Load pretrained ResNet50 (full model with top) to inspect the output layer
pretrained_net = keras.applications.ResNet50(weights='imagenet')
```

:begin_tab:`mxnet`
预训练的源模型实例包含两个成员变量：`features` 和 `output`。前者包含模型除输出层以外的全部层（layer），后者是模型的输出层。这样划分，主要是为了便于微调除输出层以外所有层的模型参数。下面给出源模型的成员变量 `output`。
:end_tab:

:begin_tab:`pytorch`
预训练的源模型实例包含若干特征层，以及一个输出层 `fc`。这样划分，主要是为了便于微调除输出层以外所有层的模型参数。下面给出源模型的成员变量 `fc`。
:end_tab:

:begin_tab:`jax`
预训练的源模型包含一个卷积（convolution）骨干网络（backbone），以及最后的 `fc` 层（也就是 1000 类的 ImageNet 分类器（classifier））。这样划分，主要是为了便于微调除输出层以外所有层的模型参数。下面给出源模型分类器权重的形状（shape）。
:end_tab:

:begin_tab:`tensorflow`
来自 `keras.applications` 的预训练 ResNet50 包含若干特征层和一个输出层。我们将复用这些预训练权重来做迁移学习。下面给出源模型的最后一层。
:end_tab:

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab mxnet
pretrained_net.output
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab pytorch
pretrained_net.fc
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab jax
pretrained_net.fc.kernel.shape
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-2}
#@tab tensorflow
pretrained_net.layers[-1]
```

作为全连接层（fully connected layer），它把 ResNet 最后的全局平均池化（global average pooling）输出，变换成 ImageNet 数据集的 1000 个类别输出。接着我们构造一个新的神经网络作为目标模型。它的定义方式与预训练的源模型相同，只是最后一层的输出个数被设成目标数据集的类别数（而不是 1000）。

在下面的代码里，目标模型实例 `finetune_net` 在输出层之前的模型参数，被初始化成源模型对应层的模型参数。由于这些模型参数是在 ImageNet 上预训练得到的，它们是有效的。因此，我们只能用一个较小的学习率（learning rate）来*微调*这样的预训练参数。与此相对，输出层里的模型参数是随机初始化的，通常需要更大的学习率，才能从头学出来。设基础学习率为 $\eta$，迭代输出层的模型参数时将使用学习率 $10\eta$。

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab mxnet
finetune_net = gluon.model_zoo.vision.resnet18_v2(classes=2)
finetune_net.features = pretrained_net.features
finetune_net.output.initialize(init.Xavier())
# The model parameters in the output layer will be iterated using a learning
# rate ten times greater
for p in finetune_net.output.collect_params().values():
    p.lr_mult = 10
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab pytorch
finetune_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
finetune_net.fc = nn.Linear(finetune_net.fc.in_features, 2)
nn.init.xavier_uniform_(finetune_net.fc.weight);
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab jax
finetune_net = ResNet50.from_pretrained()
finetune_net.fc = nnx.Linear(2048, 2, rngs=nnx.Rngs(1))
```

```{.python .input #fine-tuning-defining-and-initializing-the-model-3}
#@tab tensorflow
# Pretrained ResNet50 base (no top) + global average pool + fresh 2-class head
finetune_net = keras.Sequential([
    keras.applications.ResNet50(weights='imagenet', include_top=False,
                                pooling='avg',
                                input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    keras.layers.Dense(2, kernel_initializer='glorot_uniform',
                       name='classifier'),
])
```

### 微调模型（Fine-Tuning the Model）

首先定义一个使用微调的训练函数 `train_fine_tuning`，这样就可以多次调用它。

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab mxnet
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5):
    train_iter = gluon.data.DataLoader(
        train_imgs.transform_first(train_augs), batch_size, shuffle=True)
    test_iter = gluon.data.DataLoader(
        test_imgs.transform_first(test_augs), batch_size)
    devices = d2l.try_all_gpus()
    net.reset_device(devices)
    net.hybridize()
    loss = gluon.loss.SoftmaxCrossEntropyLoss()
    trainer = gluon.Trainer(net.collect_params(), 'sgd', {
        'learning_rate': learning_rate, 'wd': 0.001})
    d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
                   devices)
```

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab pytorch
# If `param_group=True`, the model parameters in the output layer will be
# updated using a learning rate ten times greater
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True):
    train_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'train'), transform=train_augs),
        batch_size=batch_size, shuffle=True)
    test_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'test'), transform=test_augs),
        batch_size=batch_size)
    devices = d2l.try_all_gpus()
    loss = nn.CrossEntropyLoss(reduction="none")
    if param_group:
        params_1x = [param for name, param in net.named_parameters()
             if name not in ["fc.weight", "fc.bias"]]
        trainer = torch.optim.SGD([{'params': params_1x},
                                   {'params': net.fc.parameters(),
                                    'lr': learning_rate * 10}],
                                lr=learning_rate, weight_decay=0.001)
    else:
        trainer = torch.optim.SGD(net.parameters(), lr=learning_rate,
                                  weight_decay=0.001)    
    d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
                   devices)
```

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab jax
def _make_tf_dataset(img_dir, preprocess, batch_size, shuffle=False):
    """Create a tf.data.Dataset from an image folder directory."""
    ds = tf.keras.utils.image_dataset_from_directory(
        img_dir, label_mode='int', image_size=(256, 256),
        batch_size=None, shuffle=shuffle)
    ds = ds.map(lambda x, y: (preprocess(x), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# If `param_group=True`, the head learns ten times faster than the
# pretrained backbone; otherwise all parameters are trained at the same rate
# (used for `scratch_net`).
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True, update_batch_stats=False,
                      momentum=0.0):
    train_ds = _make_tf_dataset(os.path.join(data_dir, 'train'),
                                train_preprocess, batch_size, shuffle=True)
    test_ds = _make_tf_dataset(os.path.join(data_dir, 'test'),
                               test_preprocess, batch_size, shuffle=False)

    # Per-parameter learning rate: 10x for the new classifier, 1x for the
    # pretrained backbone. Use a label tree to drive optax.multi_transform.
    # Weight decay and optional momentum follow the comparison recipes below.
    if param_group:
        def labels(params):
            return jax.tree_util.tree_map_with_path(
                lambda path, _: ('head' if any(
                    (getattr(p, 'key', None) == 'fc' or
                     getattr(p, 'name', None) == 'fc') for p in path)
                                 else 'base'), params)
        tx = optax.multi_transform(
            {'head': optax.chain(
                 optax.add_decayed_weights(0.001),
                 optax.sgd(learning_rate * 10, momentum=momentum)),
             'base': optax.chain(
                 optax.add_decayed_weights(0.001),
                 optax.sgd(learning_rate, momentum=momentum))},
            labels)
    else:
        tx = optax.chain(
            optax.add_decayed_weights(0.001),
            optax.sgd(learning_rate, momentum=momentum))
    optimizer = nnx.Optimizer(net, tx, wrt=nnx.Param)
    train_net = nnx.view(net, use_running_average=not update_batch_stats,
                         raise_if_not_found=False)
    eval_net = nnx.view(net, use_running_average=True,
                        raise_if_not_found=False)

    @nnx.jit
    def train_step(model, optimizer, x, y):
        def loss_fn(model):
            logits = model(x)
            loss = optax.softmax_cross_entropy_with_integer_labels(
                logits, y).mean()
            return loss, logits
        (loss, logits), grads = nnx.value_and_grad(
            loss_fn, has_aux=True)(model)
        optimizer.update(model, grads)
        acc = (jnp.argmax(logits, axis=-1) == y).mean()
        return loss, acc

    @nnx.jit
    def eval_step(model, x, y):
        logits = model(x)
        return (jnp.argmax(logits, axis=-1) == y).sum()

    for epoch in range(num_epochs):
        total_loss, total_acc, n_train = jnp.array(0.0), jnp.array(0.0), 0
        for x, y in train_ds:
            x = jnp.asarray(x.numpy()); y = jnp.asarray(y.numpy())
            loss, acc = train_step(train_net, optimizer, x, y)
            total_loss += loss * len(y)  # Weight each minibatch by its size
            total_acc += acc * len(y)
            n_train += len(y)
        test_correct, test_examples = jnp.array(0), 0
        for x, y in test_ds:
            x = jnp.asarray(x.numpy()); y = jnp.asarray(y.numpy())
            test_correct += eval_step(eval_net, x, y)
            test_examples += len(y)
        total_loss, total_acc, test_correct = jax.device_get(
            (total_loss, total_acc, test_correct))
        print(f'epoch {epoch + 1}, loss {float(total_loss) / n_train:.3f}, '
              f'train acc {float(total_acc) / n_train:.3f}, '
              f'test acc {float(test_correct) / max(test_examples, 1):.3f}')

    return net
```

```{.python .input #fine-tuning-fine-tuning-the-model-1}
#@tab tensorflow
def _make_tf_dataset(img_dir, augs, batch_size, shuffle=False):
    """Create a tf.data.Dataset from an image folder using Keras pipelines."""
    ds = keras.utils.image_dataset_from_directory(
        img_dir, label_mode='int', image_size=(256, 256),
        batch_size=None, shuffle=shuffle)
    ds = ds.map(lambda x, y: (augs(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def _checkpointed_backbone(base):
    """Run the ResNet50 convolutional backbone with per-residual-block
    activation checkpointing. A plain `tf.GradientTape` over ResNet-50 at batch
    size 128 keeps every layer's activations live for the backward pass (~22 GB
    of GPU memory). Splitting the backbone into its 16 residual blocks and
    wrapping each in `tf.recompute_grad` recomputes a block's activations during
    backprop instead of storing them, dropping the peak to a few GB. The
    gradients are unchanged -- activations are simply traded for a little extra
    compute. Returns a callable `fn(x, training) -> 2048-d pooled features`."""
    boundaries = ['pool1_pool'] + [l.name for l in base.layers
                                   if l.name.endswith('_out')]
    segments = [keras.Model(base.input, base.get_layer(boundaries[0]).output)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        segments.append(keras.Model(base.get_layer(a).output,
                                    base.get_layer(b).output))
    pool = keras.layers.GlobalAveragePooling2D()
    def forward(x, training=False):
        h = x
        for seg in segments:
            h = tf.recompute_grad(
                lambda t, seg=seg: seg(t, training=training))(h)
        return pool(h)
    return forward

# If `param_group=True`, the head (classifier Dense) learns ten times
# faster than the backbone. `momentum` is forwarded to both SGD optimizers; the
# from-scratch baseline uses momentum=0.9 because plain SGD cannot train a
# randomly-initialised ResNet-50 on 2 000 images in five epochs.
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True, momentum=0.0):
    train_ds = _make_tf_dataset(os.path.join(data_dir, 'train'),
                                train_augs, batch_size, shuffle=True)
    test_ds  = _make_tf_dataset(os.path.join(data_dir, 'test'),
                                test_augs, batch_size, shuffle=False)
    # Backbone always trainable; discriminative LR (head at 10x) applied
    # by routing gradients to two separate optimizers below.
    net.layers[0].trainable = True
    # Running averages of the batch statistics decay 0.9 per step (the
    # Keras default is 0.99). tf.recompute_grad runs the forward pass twice
    # per step, so the averages update twice: 0.9 ** 0.5 per update
    for layer in net.layers[0].layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.momentum = 0.9 ** 0.5
    head_layer = net.layers[-1]
    head_vars = head_layer.trainable_variables
    head_var_ids = {id(v) for v in head_vars}
    # Activation-checkpointed backbone (see `_checkpointed_backbone`); the
    # classifier head is applied to its pooled features. Training still runs
    # over `net.trainable_variables`, so the discriminative-LR split is intact.
    backbone = _checkpointed_backbone(net.layers[0])

    opt_head = keras.optimizers.SGD(
        learning_rate=learning_rate * (10 if param_group else 1),
        momentum=momentum, weight_decay=0.001)
    opt_base = keras.optimizers.SGD(
        learning_rate=learning_rate,
        momentum=momentum, weight_decay=0.001)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    acc_metric = keras.metrics.SparseCategoricalAccuracy()
    val_acc_metric = keras.metrics.SparseCategoricalAccuracy()

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            logits = head_layer(backbone(x, training=True))
            loss = loss_fn(y, logits)
        grads = tape.gradient(loss, net.trainable_variables)
        head_pairs, base_pairs = [], []
        for g, v in zip(grads, net.trainable_variables):
            if g is None:
                continue
            (head_pairs if id(v) in head_var_ids
             else base_pairs).append((g, v))
        if head_pairs:
            opt_head.apply_gradients(head_pairs)
        if base_pairs:
            opt_base.apply_gradients(base_pairs)
        acc_metric.update_state(y, logits)
        return loss

    @tf.function
    def test_step(x, y):
        logits = net(x, training=False)
        val_acc_metric.update_state(y, logits)

    for epoch in range(num_epochs):
        acc_metric.reset_state()
        val_acc_metric.reset_state()
        total_loss, n_train = 0.0, 0
        for x, y in train_ds:  # Weight each minibatch by its size
            total_loss += float(train_step(x, y)) * len(y); n_train += len(y)
        for x, y in test_ds:
            test_step(x, y)
        print(f'epoch {epoch + 1}, loss {total_loss / max(n_train, 1):.3f}, '
              f'train acc {float(acc_metric.result()):.3f}, '
              f'test acc {float(val_acc_metric.result()):.3f}')
```

我们把基础学习率设成一个较小的值，以便*微调*经由预训练得到的模型参数。按照前面的设定，我们将用十倍的学习率，从头训练目标模型的输出层参数。

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab mxnet
# lr divided by batch_size: gluon Trainer no longer rescales (issue 7 fix in d2l.train_batch_ch13)
train_fine_tuning(finetune_net, 7.8125e-5)
```

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab pytorch
train_fine_tuning(finetune_net, 5e-5)
```

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab jax
print('fine-tuned model')
finetune_net = train_fine_tuning(finetune_net, 1e-4, momentum=0.9)
```

```{.python .input #fine-tuning-fine-tuning-the-model-2}
#@tab tensorflow
train_fine_tuning(finetune_net, 5e-5, momentum=0.9)
```

为了对照，我们定义一个一模一样的模型，但把它的全部模型参数都初始化成随机值。由于整个模型都需要从头训练，我们可以使用一个较大的学习率。

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab mxnet
scratch_net = gluon.model_zoo.vision.resnet18_v2(classes=2)
scratch_net.initialize(init=init.Xavier())
# lr divided by batch_size: gluon Trainer no longer rescales (issue 7 fix in d2l.train_batch_ch13)
train_fine_tuning(scratch_net, 7.8125e-4)
```

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab pytorch
scratch_net = torchvision.models.resnet18()
scratch_net.fc = nn.Linear(scratch_net.fc.in_features, 2)
train_fine_tuning(scratch_net, 5e-4, param_group=False)
```

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab jax
print('scratch baseline')
scratch_net = ResNet50(num_classes=2, rngs=nnx.Rngs(2))
scratch_net = train_fine_tuning(
    scratch_net, 1e-3, num_epochs=6, param_group=False,
    update_batch_stats=True, momentum=0.9)
```

```{.python .input #fine-tuning-fine-tuning-the-model-3}
#@tab tensorflow
# Train from scratch: same architecture but with random (no-pretrain) weights.
scratch_base = keras.applications.ResNet50(
    weights=None, include_top=False, pooling='avg',
    input_shape=(IMG_SIZE, IMG_SIZE, 3))
scratch_net = keras.Sequential([
    scratch_base,
    keras.layers.Dense(2, kernel_initializer='glorot_uniform',
                       name='classifier'),
])
# Plain SGD (momentum=0) cannot train a randomly-initialised ResNet-50 on
# 2 000 images in five epochs, so we use SGD with momentum=0.9 and a single
# uniform learning rate (no head/backbone split) for the from-scratch run.
train_fine_tuning(scratch_net, 1e-3, param_group=False, momentum=0.9)
```

可以看出，微调后的模型用更少的轮（epoch）就达到了较高的准确率，因为它的参数初值已经编码了有用的视觉特征。

## 小结

* 迁移学习把从源数据集学到的知识迁移到目标数据集。微调是迁移学习的一种常用技术。
* 目标模型从源模型复制除输出层以外的全部模型设计及其参数，并基于目标数据集微调这些参数。与此相对，目标模型的输出层需要从头训练。
* 一般而言，微调参数使用较小的学习率，而从头训练输出层可以使用较大的学习率。

## 练习

1. 不断提高 `finetune_net` 的学习率。模型的准确率如何变化？
2. 在对比实验里进一步调整 `finetune_net` 和 `scratch_net` 的超参数（hyperparameter）。它们的准确率是否仍然不同？
3. 把 `finetune_net` 在输出层之前的参数设成源模型的那些参数，并且在训练期间*不*更新它们。模型的准确率如何变化？可以使用下面的代码。

```{.python .input #fine-tuning-exercises-1}
#@tab mxnet
for p in finetune_net.features.collect_params().values():
    p.grad_req = 'null'
```

```{.python .input #fine-tuning-exercises-1}
#@tab pytorch
for param in finetune_net.parameters():
    param.requires_grad = False
```

```{.python .input #fine-tuning-exercises-1}
#@tab jax
# Freeze the pretrained ResNet-50 backbone; only the new `fc` head
# is updated by setting the optimizer learning rate of every other parameter
# to zero. For example, modify `train_fine_tuning` to use:
#   optax.multi_transform(
#       {'head': optax.sgd(lr * 10, momentum=0.9),
#        'base': optax.set_to_zero()},
#       labels)
```

```{.python .input #fine-tuning-exercises-1}
#@tab tensorflow
# Freeze the ResNet50 backbone (layer 0 of the Sequential); only head trains.
finetune_net.layers[0].trainable = False
```

4. 事实上，`ImageNet` 数据集里有一个 “hotdog” 类别。输出层中与它对应的权重参数可以用下面的代码取得。我们怎样利用这个权重参数？

```{.python .input #fine-tuning-exercises-2}
#@tab mxnet
weight = pretrained_net.output.weight
hotdog_w = mnp.split(weight.data(), 1000, axis=0)[713]
hotdog_w.shape
```

```{.python .input #fine-tuning-exercises-2}
#@tab pytorch
weight = pretrained_net.fc.weight
hotdog_w = torch.split(weight.data, 1, dim=0)[934]
hotdog_w.shape
```

```{.python .input #fine-tuning-exercises-2}
#@tab jax
# The pretrained classifier maps 2048-dimensional features to 1000 classes.
weight = pretrained_net.fc.kernel[...]  # Shape: (2048, 1000)
hotdog_w = weight[:, 934]
hotdog_w.shape
```

```{.python .input #fine-tuning-exercises-2}
#@tab tensorflow
weight = pretrained_net.layers[-1].get_weights()[0]  # Shape: (2048, 1000)
hotdog_w = weight[:, 934]
hotdog_w.shape
```

:begin_tab:`mxnet,pytorch`
5. `train_augs` 应用 `RandomResizedCrop(224)`。默认情况下，它把裁剪面积占图像面积的比例 $s$ 从 $[0.08, 1]$ 上均匀抽取，并把裁剪结果缩放到 $224 \times 224$ 像素；而 `test_augs` 把图像缩放到 $256 \times 256$ 像素，并保留中央的 $224 \times 224$ 像素。忽略裁剪的随机宽高比，设图像是边长为 $L$ 的正方形。
    1. 证明：原图像里边长为 $\ell$ 的物体，训练时以边长 $224\ell/(\sqrt{s}L)$ 出现，测试时以边长 $256\ell/L$ 出现。
    1. 计算训练时物体大小与测试时物体大小之比的期望（expectation） $\mathbb{E}_s[224/(256\sqrt{s})]$。训练时，物体在网络看来是更大还是更小，相差多少倍？
    1. 要把测试图像的边长缩放到多大的 $R$，才能在平均意义上消除这一不一致？解释为什么 ResNet 可以接受这个更大的输入，而不必对网络做任何改动。
    1. 假设 `train_augs` 改为从已经缩放到 $256 \times 256$ 像素的图像上，裁剪一个随机的 $224 \times 224$ 窗口。它还会有同样的不一致吗？它为此放弃了什么？
:end_tab:

:begin_tab:`jax,tensorflow`
5. `train_augs` 从已经缩放到 $256 \times 256$ 像素的图像上裁剪一个随机的 $224 \times 224$ 窗口，而 `test_augs` 保留同一张缩放后图像中央的 $224 \times 224$ 像素。一个常见的替代是 torchvision 里的 `RandomResizedCrop(224)`：它把裁剪面积占图像面积的比例 $s$ 从 $[0.08, 1]$ 上均匀抽取，并把裁剪结果缩放到 $224 \times 224$ 像素。忽略裁剪的随机宽高比，设图像是边长为 $L$ 的正方形。
    1. 证明：使用 `RandomResizedCrop(224)` 时，原图像里边长为 $\ell$ 的物体，训练时以边长 $224\ell/(\sqrt{s}L)$ 出现，测试时以边长 $256\ell/L$ 出现。
    1. 计算训练时物体大小与测试时物体大小之比的期望 $\mathbb{E}_s[224/(256\sqrt{s})]$。训练时，物体在网络看来是更大还是更小，相差多少倍？
    1. 要把测试图像的边长缩放到多大的 $R$，才能在平均意义上消除这一不一致？解释为什么 ResNet 可以接受这个更大的输入，而不必对网络做任何改动。
    1. 本节所用的裁剪是否有同样的不一致？它为此放弃了什么？
:end_tab:

6. 目标数据集较小的时候，微调应当最有帮助。在每个类别 100、250、500 和 1000 张训练图像、且类别平衡的随机子集上，分别重新训练一份新的 `finetune_net` 和一份 `scratch_net`，测试集保持不变。对较小的子集，增大 `num_epochs`，使每次运行所做的小批量（minibatch）更新次数，大约与在完整训练集上的那次运行一样多。把两个模型的测试准确率相对于训练图像数量画在对数轴上。`scratch_net` 每个类别需要多少张图像，才能达到 `finetune_net` 在每个类别 100 张图像时达到的准确率？如果在这个范围内它根本达不到，情况又是怎样？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/368)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1439)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1439)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1439)
:end_tab:

<!-- slides -->

::: {.slide title="微调（Fine-Tuning）"}
你很少会从头训练一个视觉模型。**迁移学习**——从在一个大数据集（ImageNet）上预训练的权重出发，再适配到你自己的小数据集——是默认的做法。

![微调：预训练的骨干网络，加上新的、针对任务的头。](../img/finetune.svg){width=82%}
:::

::: {.slide title="标准做法（The standard recipe）"}
1. 取一个预训练的网络（ResNet、ViT 等）。
2. 把输出层换成面向你这个任务的头（head）。
3. 可以冻结（frozen）靠前的层，只训练其余的层。
4. 预训练的部分用小的学习率，新的头用更大的学习率。
:::

::: {.slide title="准备（Setup）"}
@fine-tuning-hot-dog-recognition
:::

::: {.slide title="热狗数据集（The hot-dog dataset）" except="jax,tensorflow"}
一个很小的二分类（binary classification）数据集（热狗 / 非热狗）——小到没法从头训练一个卷积神经网络（convolutional neural network, CNN），用来做迁移学习却正好：

@fine-tuning-reading-the-dataset-1

. . .

@fine-tuning-reading-the-dataset-2
:::

::: {.slide title="热狗数据集（The hot-dog dataset）" only="jax,tensorflow"}
一个很小的二分类数据集（热狗 / 非热狗）——小到没法从头训练一个 CNN，用来做迁移学习却正好：

@fine-tuning-reading-the-dataset-1
:::

::: {.slide title="热狗数据集（续）（The hot-dog dataset (cont.)）" only="jax,tensorflow"}
@-fine-tuning-reading-the-dataset-2
:::

::: {.slide title="热狗与非热狗（Hot dogs and not hot dogs）"}
前八张正例和后八张负类训练图像；大小和宽高比各不相同：

@fine-tuning-reading-the-dataset-3
:::

::: {.slide title="增广流水线（Augmentation pipelines）"}
训练用随机缩放裁剪加翻转，评估用中心裁剪，外加预训练模型所期望的预处理（preprocessing）：

@fine-tuning-reading-the-dataset-4
:::

::: {.slide title="查看预训练的头（Inspect the pretrained head）"}
源模型是为 1000 个 ImageNet 类别训练的。它的卷积主体（body）可以复用；最终的分类器是针对任务的，将被换掉：

@fine-tuning-defining-and-initializing-the-model-1
:::

::: {.slide title="替换任务头（Replace the task head）"}
创建一个目标模型：沿用同一个预训练的骨干网络，再配上一个随机初始化的二分类器，用来区分热狗和非热狗：

@fine-tuning-defining-and-initializing-the-model-2
:::

::: {.slide title="差异化学习率（Discriminative learning rates）"}
设 $\theta_b$ 是预训练骨干网络的参数，$\theta_h$ 是新的头。在 $\theta_b$ 上走较小的一步，在 $\theta_h$ 上走较大的一步：

$$\eta_b = \eta,\qquad \eta_h = 10\eta.$$

@fine-tuning-defining-and-initializing-the-model-3
:::

::: {.slide title="训练辅助函数（Training helper）"}
这个辅助函数把框架（framework）细节藏了起来：参数分组、优化器（optimizer）的构造、指标记录，以及从头训练与微调之间的切换。那四步是：

- 搭好预训练的骨干网络和新的头；
- 给骨干网络的参数指定一个较小的学习率；
- 给随机初始化的头指定一个较大的学习率；
- 训练，并与一个从头训练的基线（baseline）比较。
:::

::: {.slide title="运行微调（Run fine-tuning）"}
配上与 ImageNet 一致的预处理，再加一个较小的基础学习率，预训练模型应当很快达到可用的准确率。要点不只是最终的分数更好，而是与把同一个网络从头训起相比，数据和计算都少得多。

@fine-tuning-fine-tuning-the-model-2
:::

::: {.slide title="从头训练的基线（From-scratch baseline）"}
同样的架构（architecture），没有预训练。在这个小数据集上差得很多——这正说明迁移学习为什么是默认选择：

@fine-tuning-fine-tuning-the-model-3
:::

::: {.slide title="可以变动的地方（What to vary）"}
自然的消融（ablation）有三件：冻结更多或更少的层，改变骨干网络与头的学习率之比，以及拿来和源 ImageNet 里 “hotdog” 类别的权重比较。

@fine-tuning-exercises-1

. . .

@fine-tuning-exercises-2
:::

::: {.slide title="回顾（Recap）"}
- 迁移学习：预训练的骨干网络加上新的头；在小型或中型数据集上，几乎总是胜过从头训练。
- 骨干网络用小的学习率（比头的学习率小 10 倍到 100 倍）——预训练的特征只需要轻轻推一下。
- 输入的预处理（均值与标准差的归一化（normalization）、输入大小，或者模型专用的 `preprocess_input`）要和预训练模型所期望的一致。
- 现代的几种做法：特征提取器（feature extractor）模式（除了头，其余全部冻结）、全量微调（所有部分都参与训练）、参数高效（parameter-efficient）的方法（LoRA、适配器（adapter））。
:::
