```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 图像分类数据（Image Classification Data）
:label:`sec_fashion_mnist`

为了训练（training）并测试 softmax 回归（softmax regression），我们需要一个图像分类基准（benchmark）：它要丰富到能够区分弱模型（model）和强模型，又要小到能在交互式笔记本（notebook）里数秒内训练完。经典的 [MNIST](https://en.wikipedia.org/wiki/MNIST_database) 手写数字 :cite:`LeCun.Bottou.Bengio.ea.1998`（$70{,}000$ 张灰度（grayscale） $28 \times 28$ 图像，分属 10 个数字类别（class））是 1990 年代的里程碑式基准，可是今天哪怕十分简单的模型也能轻松超过 $97\%$ 的准确率（accuracy），卷积神经网络（convolutional neural network, CNN）更是超过 $99\%$，几乎看不出架构（architecture）上的改进有没有用。另一端是 ImageNet :cite:`Deng.Dong.Socher.ea.2009`（$1.2$ 百万张彩色照片，共 $1{,}000$ 个类别），每次运行都要数小时的 GPU 计算。

*Fashion-MNIST* :cite:`Xiao.Rasul.Vollgraf.2017` 落在两者之间的合适位置：它沿用 MNIST 的规模（$60{,}000$ 张训练图像和 $10{,}000$ 张测试图像，尺寸 $28 \times 28$，共 $10$ 个均衡的类别），只是把数字换成服装（T 恤、裤子、套衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包和短靴）。在 Fashion-MNIST 上，线性（linear） softmax 回归的准确率大约达到 $83\%$，卷积神经网络则超过 $90\%$。本节要建立 `FashionMNIST(d2l.DataModule)` 类，在后面几章里为图像分类器（classifier）提供数据。

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #image-classification-dataset-the-image-classification-dataset}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab mxnet
import gzip
import os
import time
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab pytorch
import time
import torchvision
from torchvision import transforms
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab tensorflow
import time
```

```{.python .input #image-classification-dataset-image-classification-data-1}
%%tab jax
import tensorflow as tf
import time
```

```{.python .input #image-classification-dataset-image-classification-data-2}
d2l.use_svg_display()
```

## 加载数据集（Loading the Dataset）

Fashion-MNIST 的 $10$ 个服装类别各自包含 $6{,}000$ 张训练图像和 $1{,}000$ 张测试图像（合计 $60{,}000$ 与 $10{,}000$），以 $[0, 255]$ 中的 8 位无符号整数存放（$0$ 表示深色背景）。按照 :numref:`sec_oo-design` 的面向对象设计（object-oriented design），`FashionMNIST` 是 `d2l.DataModule` 的子类（subclass），并接受 `batch_size` 以及可选的空间 `resize` 元组（tuple），默认是 $(28, 28)$：

:begin_tab:`pytorch`
`torchvision.datasets.FashionMNIST` 会下载数据集，并把一个划分（split）中的全部图像放进同一个 `uint8` 张量（tensor）。下面定义的数据加载器（data loader）读取这个张量，一次转换整个小批量（minibatch）。`transforms.Compose` 流水线（pipeline）会调整单张图像的尺寸，并把像素（pixel）强度缩放到 $[0, 1]$ 内的 float32 张量。无论直接索引数据集（例如 `data.train[i]`），还是把 `data.train` 交给我们自己的加载器，都会走这条流水线。
:end_tab:

:begin_tab:`mxnet`
因为 Gluon 内置的 Fashion-MNIST 辅助工具使用了非标准的训练/测试划分，`FashionMNIST.read` 直接下载并解析官方 gzip 压缩的 IDX 字节文件（跳过 16 字节的图像头和 8 字节的标签（label）头），`to_dataset` 再把像素缩放到 $[0, 1]$ 内的 float32。
:end_tab:

:begin_tab:`tensorflow, jax`
`tf.keras.datasets.fashion_mnist.load_data()` 把官方的训练划分和测试划分作为 `(images, labels)` NumPy 数组返回。
:end_tab:

```{.python .input #image-classification-dataset-loading-the-dataset-1}
%%tab mxnet
class FashionMNIST(d2l.DataModule):  #@save
    """The Fashion-MNIST dataset."""
    def __init__(self, batch_size=64, resize=(28, 28)):
        super().__init__()
        self.save_hyperparameters()
        self.train = self.to_dataset(*self.read(train=True))
        self.val = self.to_dataset(*self.read(train=False))

    def read(self, train):
        """Images and labels of one split, read from the published files."""
        url = 'http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'
        folder = os.path.join(self.root, 'FashionMNIST', 'raw')
        arrays = []
        for kind, header in (('images-idx3', 16), ('labels-idx1', 8)):
            fname = f"{'train' if train else 't10k'}-{kind}-ubyte.gz"
            if not os.path.exists(os.path.join(folder, fname)):
                d2l.download(url + fname, folder)
            with gzip.open(os.path.join(folder, fname)) as f:
                data = bytearray(f.read())[header:]  # One byte per value
            arrays.append(d2l.tensor(data, dtype='uint8'))
        images, labels = arrays
        return images.reshape(-1, 28, 28, 1), labels.astype('int32')

    def to_dataset(self, images, labels):
        """Convert all images at once: channel axis first, values in [0, 1]."""
        X = images.asnumpy().transpose(0, 3, 1, 2).astype('float32') / 255
        return gluon.data.ArrayDataset(X, labels.asnumpy())
```

```{.python .input #image-classification-dataset-loading-the-dataset-1}
%%tab pytorch
class FashionMNIST(d2l.DataModule):  #@save
    """The Fashion-MNIST dataset."""
    def __init__(self, batch_size=64, resize=(28, 28)):
        super().__init__()
        self.save_hyperparameters()
        trans = transforms.Compose([transforms.Resize(resize),
                                    transforms.ToTensor()])
        self.train = torchvision.datasets.FashionMNIST(
            root=self.root, train=True, transform=trans, download=True)
        self.val = torchvision.datasets.FashionMNIST(
            root=self.root, train=False, transform=trans, download=True)
```

```{.python .input #image-classification-dataset-loading-the-dataset-1}
%%tab tensorflow, jax
class FashionMNIST(d2l.DataModule):  #@save
    """The Fashion-MNIST dataset."""
    def __init__(self, batch_size=64, resize=(28, 28)):
        super().__init__()
        self.save_hyperparameters()
        self.train, self.val = tf.keras.datasets.fashion_mnist.load_data()
```

让我们实例化这个数据集，并核对每个划分的大小。

```{.python .input #image-classification-dataset-loading-the-dataset-2}
%%tab mxnet, pytorch
data = FashionMNIST()
len(data.train), len(data.val)
```

```{.python .input #image-classification-dataset-loading-the-dataset-2}
%%tab tensorflow, jax
data = FashionMNIST()
len(data.train[0]), len(data.val[0])
```


由于 Fashion-MNIST 只提供两个划分，训练时我们把这 $10{,}000$ 张图像的测试划分用作验证集（validation set）（反复使用测试集（test set）做评估的统计效应，将在 :numref:`chap_classification_generalization` 中分析）。再附上 `text_labels`，把整数类别索引（index） $0, \ldots, 9$ 译成可读的服装名称：

```{.python .input #image-classification-dataset-loading-the-dataset-4}
@d2l.add_to_class(FashionMNIST)  #@save
def text_labels(self, indices):
    """Return text labels."""
    labels = ['T-shirt', 'trouser', 'pullover', 'dress', 'coat',
              'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [labels[int(i)] for i in indices]
```

## 读取小批量（Reading Minibatches）

在深度学习（deep learning）框架（framework）里，小批量的大小为 $n$，通道（channel）数为 $c$（灰度时 $c = 1$，RGB 彩色时 $c = 3$），高为 $h$、宽为 $w$。其中每张图像要么按*通道优先*（channel-first）布局（layout） $(n, c, h, w)$ 存放，要么按*通道在后*（channel-last）布局 $(n, h, w, c)$ 存放，具体取决于框架。

:begin_tab:`mxnet`
MXNet 按通道优先布局 $(n, c, h, w)$ 存放图像。
:end_tab:

:begin_tab:`pytorch`
PyTorch 按通道优先布局 $(n, c, h, w)$ 存放图像。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 按通道在后布局 $(n, h, w, c)$ 存放图像。
:end_tab:

:begin_tab:`jax`
JAX 按通道在后布局 $(n, h, w, c)$ 存放图像。我们用一个轻量的辅助类 `TensorFlowDataLoader` 包住 `tf.data.Dataset`，它提供 `.as_numpy_iterator()` 和 `__len__`，于是每一轮（epoch）都直接给出 NumPy 小批量：
:end_tab:

```{.python .input #image-classification-dataset-reading-minibatches-1}
%%tab jax
class TensorFlowDataLoader:  #@save
    """Expose a tf.data.Dataset as re-iterable NumPy batches."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __iter__(self):
        return self.dataset.as_numpy_iterator()

    def __len__(self):
        return len(self.dataset)
```

现在把 `get_dataloader(self, train)` 加到 `FashionMNIST` 上。它包住框架自带的数据加载器，每一轮都重新打乱（shuffle）训练划分，并保留最后那个不满的小批量（$60{,}000 = 937 \times 64 + 32$），这样每一轮都会访问到每一张图像：

:begin_tab:`mxnet`
`batchify` 辅助函数在加载器读入每个小批量时调整它的大小。
:end_tab:

:begin_tab:`pytorch`
`batchify` 辅助函数在加载器读入每个小批量时，把它缩放到 $[0, 1]$ 内的 float32，并调整大小。对整个小批量做一次运算，比给每张图像各做一次便宜得多，所以这个加载器不经过逐图像的变换。
:end_tab:

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab mxnet
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    data = self.train if train else self.val
    return gluon.data.DataLoader(data, self.batch_size, shuffle=train,
                                 batchify_fn=self.batchify)

@d2l.add_to_class(FashionMNIST)  #@save
def batchify(self, examples):
    """Stack examples into a minibatch and resize it if asked to."""
    X, y = gluon.data.batchify.Stack()(examples)
    if X.shape[2:] != tuple(self.resize):  # Resizing wants channels last
        X = npx.image.resize(X.transpose(0, 2, 3, 1), self.resize[::-1])
        X = X.transpose(0, 3, 1, 2)
    return X, y
```

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab pytorch
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    data = self.train if train else self.val
    # Serve the 8-bit image tensor directly, not one PIL image at a time
    X = data.data.unsqueeze(1)  # Add the channel axis
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, data.targets), self.batch_size,
        shuffle=train, collate_fn=self.batchify)

@d2l.add_to_class(FashionMNIST)  #@save
def batchify(self, examples):
    """Stack examples into a minibatch, scale to [0, 1], resize if asked."""
    X, y = torch.utils.data.default_collate(examples)
    X = X.float() / 255
    if X.shape[2:] != tuple(self.resize):
        X = F.interpolate(X, size=self.resize, mode='bilinear', antialias=True)
    return X, y
```

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab tensorflow
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    X, y = self.train if train else self.val
    X = tf.expand_dims(X, axis=3) / 255  # Channel axis last; values in [0, 1]
    resize = lambda X, y: (tf.image.resize(X, self.resize), y)
    return tf.data.Dataset.from_tensor_slices(
        (X, tf.cast(y, tf.int32))).shuffle(len(y) if train else 1).batch(
            self.batch_size).map(resize)
```

```{.python .input #image-classification-dataset-reading-a-minibatch-1}
%%tab jax
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    X, y = self.train if train else self.val
    X = tf.expand_dims(X, axis=3) / 255  # Channel axis last; values in [0, 1]
    resize = lambda X, y: (tf.image.resize(X, self.resize), y)
    return TensorFlowDataLoader(tf.data.Dataset.from_tensor_slices(
        (X, tf.cast(y, tf.int32))).shuffle(len(y) if train else 1).batch(
            self.batch_size).map(resize))
```


让我们从 `train_dataloader()` 取出一个小批量 `(X, y)`，查看单张图像的布局，以及整个小批量张量的形状（shape）和数据类型（dtype）：

```{.python .input #image-classification-dataset-loading-the-dataset-3}
%%tab mxnet, pytorch
X, y = next(iter(data.train_dataloader()))
X[0].shape  # Channel-first: (channels, height, width)
```

```{.python .input #image-classification-dataset-loading-the-dataset-3}
%%tab tensorflow, jax
X, y = next(iter(data.train_dataloader()))
X[0].shape  # Channel-last: (height, width, channels)
```

把样本（example）叠进小批量时，会在图像最前面添上一条批量（batch）轴，而标签则作为一个一维向量（vector）到来，每张图像对应一个分量。

```{.python .input #image-classification-dataset-reading-a-minibatch-2}
print(X.shape, X.dtype, y.shape, y.dtype)
```


按每个小批量 $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$（全部 $60{,}000$ 张 float32 训练图像共 $\sim 190\textrm{ MB}$）来算，整个数据集放进内存（RAM）绰绰有余。即便如此，单独测量数据加载器仍然至关重要：给不挂任何模型的 `train_dataloader()` 计时，让它完整走一遍。训练的每一轮都不可能快过它的数据流水线。

```{.python .input #image-classification-dataset-reading-a-minibatch-3}
tic = time.time()
for X, y in data.train_dataloader():
    continue
f'{time.time() - tic:.2f} sec'
```


## 查看图像（Inspecting the Images）

在训练任何模型之前，都要先亲眼看过一组带标签的图像：标签对不齐、明暗反了，或者形状被重塑乱了，都会毁掉训练，却不抛出运行时错误。我们给 `FashionMNIST` 加上 `visualize` 方法，它去掉长度为 1 的通道轴，并画出以文字标签为题的灰度图像网格：

```{.python .input #image-classification-dataset-visualization-2}
@d2l.add_to_class(FashionMNIST)  #@save
def visualize(self, batch, nrows=1, ncols=8, labels=None):
    """Show the images of a batch in grayscale, titled by their labels."""
    X, y = batch
    if labels is None:
        labels = self.text_labels(y)
    X = d2l.reshape(X, (-1, *self.resize))  # Drop the channel axis
    d2l.show_images(X, nrows, ncols, titles=labels, cmap='gray')
```

让我们显示每个类别的前三张验证图像，每一列一个类别。验证加载器始终按确定性（deterministic）顺序返回图像，这里正好用上这一点：

```{.python .input #image-classification-dataset-inspecting-the-images-1}
X, y = next(iter(data.val_dataloader()))
labels = d2l.numpy(y)
idx = [int(np.flatnonzero(labels == c)[r]) for r in range(3) for c in range(10)]
titles = data.text_labels(range(10)) + [''] * 20
data.visualize([d2l.stack([X[i] for i in idx]), None], nrows=3, ncols=10,
               labels=titles)
```


哪怕快速扫一眼，也能预告线性分类器要面对什么：裤子和包的轮廓（silhouette）一望即知，凉鞋、运动鞋和短靴聚成界限分明的一簇鞋类，四件上装（T 恤、套衫、外套和衬衫）几乎共用同一个方正的躯干轮廓，差别只在领口、袖子和纽扣，而 $28 \times 28$ 的分辨率（resolution）几乎分辨不清这些细节。

## 小结

Fashion-MNIST 提供 $60{,}000$ 张训练图像和 $10{,}000$ 张测试图像，都是灰度的 $28 \times 28$，均匀分在 $10$ 个服装类别里。它丰富到能把线性模型（$\sim 83\%$）和卷积神经网络（$>90\%$）分开，又小到几秒就能训练完。我们的 `FashionMNIST(d2l.DataModule)` 流水线把原始 `uint8` 像素重新缩放到 $[0, 1]$ 里的 `float32`，可以按需要调整空间尺寸，并按每个框架自己的通道布局，把重新打乱的小批量连同整数标签一起送出来。单独测量加载器，就得到每轮时间的下界（lower bound）；先看一遍带标签的图库，能在训练开始之前抓住那些不报错的形状或标签错位。

## 练习

1. [code] **类别均值。** 在训练集（training set）上计算每个类别的均值图像，并把这十张均值图像排成网格显示出来。
    1. 计算每一对类别均值之间的欧氏距离（Euclidean distance），并把距离列成一张 $10 \times 10$ 的表。哪些对最近，哪个类别离其他所有类别都最远？
    1. 根据这张表预测，线性分类器最常混淆哪些类别，又几乎从不混淆哪些类别。留着你的预测；:numref:`sec_softmax_scratch` 会算出答案。
    1. 举出人很容易分辨、均值却很接近的一对类别，并说明是哪些像素承载了这一差别。


:begin_tab:`jax`
2. [code] **加载器吞吐量（throughput）。** 遍历训练集一遍所需的时间，取决于小批量的大小，也取决于流水线有多少部分在并行（parallel）运行。
    1. 对以 `batch_size` 为 1、16、64、256 和 1024 构造的 `FashionMNIST`，为 `train_dataloader` 计时跑完一整遍，并画出每秒图像数的吞吐量对 `batch_size` 的图。用每个批量的开销（overhead）和每张图像的工作量来解释曲线的形状。
    1. `get_dataloader` 里的 `tf.data` 流水线并不使用 `DataModule` 的 `num_workers` 属性；并行度是按阶段设置的。先按现在这样计时跑一遍，再在 `map` 调用里加上 `num_parallel_calls=tf.data.AUTOTUNE`，并在末尾接上 `.prefetch(tf.data.AUTOTUNE)`。说明在什么条件下，再提高并行度就不再有帮助。
:end_tab:

:begin_tab:`tensorflow`
2. [code] **加载器吞吐量。** 遍历训练集一遍所需的时间，取决于小批量的大小，也取决于流水线有多少部分在并行运行。
    1. 对以 `batch_size` 为 1、16、64、256 和 1024 构造的 `FashionMNIST`，为 `train_dataloader` 计时跑完一整遍，并画出每秒图像数的吞吐量对 `batch_size` 的图。用每个批量的开销和每张图像的工作量来解释曲线的形状。
    1. `get_dataloader` 里的 `tf.data` 流水线并不使用 `DataModule` 的 `num_workers` 属性；并行度是按阶段设置的。先按现在这样计时跑一遍，再在 `map` 调用里加上 `num_parallel_calls=tf.data.AUTOTUNE`，并在末尾接上 `.prefetch(tf.data.AUTOTUNE)`。说明在什么条件下，再提高并行度就不再有帮助。
:end_tab:

:begin_tab:`mxnet, pytorch`
2. [code] **加载器吞吐量。** 遍历训练集一遍所需的时间，取决于小批量的大小，也取决于加载器所送出图像的大小。
    1. 对以 `batch_size` 为 1、16、64、256 和 1024 构造的 `FashionMNIST`，为 `train_dataloader` 计时跑完一整遍，并画出每秒图像数的吞吐量对 `batch_size` 的图。用每个批量的开销和每张图像的工作量来解释曲线的形状。
    1. `batchify` 会在加载器读入时调整每个小批量的大小。对 `FashionMNIST(resize=(s, s))` 计时跑完 `train_dataloader` 的一遍，其中 $s$ = 28、56、112 和 224，并画出时间对每张图像像素数的图。时间的哪一部分随像素数增长，哪一部分不增长？
:end_tab:

3. [code] **上采样（upsampling）与线性模型。** ● 把从 $28 \times 28$ 调到 $32 \times 32$ 看成一个线性映射（linear map） $\mathbf{x}' = \mathbf{A}\mathbf{x}$，它把 784 个原始像素映到 1024 个调整后的像素，其中 $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ 的各列线性无关（linearly independent）。
    1. 证明：$\mathbf{x}'$ 上的 softmax 回归所能表示的分类器，恰好就是 $\mathbf{x}$ 上的 softmax 回归所能表示的那些。
    1. 在 :numref:`sec_softmax_scratch` 之后，分别用来自 `FashionMNIST()` 和 `FashionMNIST(resize=(32, 32))` 的数据训练 `SoftmaxRegressionScratch`，并把 `num_inputs` 设为每张图像的像素数。比较验证准确率，并结合上一问解释出现的任何差别。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/48)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/49)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/224)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17980)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.2]{.kicker}

图像分类数据集：Fashion-MNIST 与数据流水线<br>**Fashion-MNIST 基准 · `DataModule` API · 张量布局 · 小批量加载器 · 流水线吞吐量 · 可视化调试**
:::
:::

::: {.slide title="为何 Fashion-MNIST 是贯穿后续章节的视觉基准"}
[基准的选择]{.kicker}

::: {.cols .vc}
::: {.col}
一个好用的开发基准，必须能把弱模型和强架构分开，同时放得进内存，并能在数秒内训练完：

- **MNIST（1998）太容易：** 线性模型达到 $\approx 92\%$，小型卷积神经网络超过 $99\%$，几乎没有余地去检验新想法。
- **ImageNet-1K（ILSVRC-2012）太重：** $1.2\text{M}$ 张彩色照片，跨 $1{,}000$ 个类别，每次实验都要数小时的多 GPU 计算。
- **Fashion-MNIST（2017）正好合适：** 可以原样换上的 $70{,}000$ 张图像（$28\times 28$）规模，线性 softmax 达到 $\sim 83\%$，卷积神经网络超过 $90\%$。
:::

::: {.col .fig .big}
@fig:ch03-cls-benchmark-sweetspot
:::
:::
:::

::: {.slide title="十个均衡的服装类别"}
[类别体系]{.kicker}

::: {.cols .vc}
::: {.col}
Fashion-MNIST 的 $q = 10$ 个服装类别，每一类都有 $6{,}000$ 张训练图像和 $1{,}000$ 张测试图像（索引从 $0$ 计起，即 $0, \ldots, 9$）：

@image-classification-dataset-loading-the-dataset-4

- **按轮廓分成几簇：** $4$ 类方正的上装（`0, 2, 4, 6`），$3$ 类鞋（`5, 7, 9`），以及 $3$ 种样子完全不同的单品（`1` 裤子、`3` 连衣裙、`8` 包）。
:::

::: {.col .fig}
@fig:ch03-cls-garment-taxonomy
:::
:::
:::

::: {.slide title="把 Fashion-MNIST 封装进 DataModule"}
[面向对象的数据流水线]{.kicker}

`FashionMNIST` 是 `d2l.DataModule` 的子类；`resize=(h, w)` 改变分辨率，训练代码不用改：

@-image-classification-dataset-loading-the-dataset-1
:::

::: {.slide title="在数据模块中重新缩放像素"}
[面向对象的数据流水线]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型看到数据之前的归一化（normalization）：** 原始 8 位像素（`uint8` 落在 $[0, 255]$，深色背景 $= 0$）在小批量离开加载器之前，被重新缩放到 $[0, 1]$ 内的 `float32`。
- **只改这一处：** 重新缩放写在 `DataModule` 里，因此每个读取 Fashion-MNIST 的模型看到的都是同一份 $[0, 1]$ 输入。
:::

::: {.col .fig}
@fig:ch03-cls-pixel-rescale
:::
:::
:::

::: {.slide title="核对官方的训练划分与验证划分"}
[数据集划分与陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
实例化 `FashionMNIST()` 会把官方的 $60{,}000$ 张图像的训练划分和 $10{,}000$ 张图像的评估划分载入内存：

@image-classification-dataset-loading-the-dataset-2

- **内存占用很小：** 每张图像 $784$ 个像素，$60{,}000$ 张训练图像在 `uint8` 下为 $\approx 47\text{ MB}$，在 `float32` 下为 $\approx 188\text{ MB}$。
- **测试集被拿来复用：** Fashion-MNIST 只有两个划分，因此 `data.val` 用的就是这 $10\text{k}$ 的测试划分（§{chap_classification_generalization} 量化这种复用所造成的膨胀）。
:::

::: {.col .fig}
@fig:ch03-cls-dataset-splits
:::
:::
:::

::: {.slide title="为何 MXNet 直接读取原始 IDX 字节文件" only="mxnet"}
[跨框架可复现性（reproducibility）]{.kicker}

::: {.cols .vc}
::: {.col}
MXNet 为什么直接解析官方的 `*-ubyte.gz` 文件，而不去调用 `gluon.data.vision.FashionMNIST`？

- **Gluon 辅助工具里的划分并不标准：** 它那 $10{,}000$ 张「测试」图像中，大约有 $80\%$ 抽自已经公布的**训练**划分。
- **跨框架才比得上：** 直接解析官方 IDX 二进制文件（跳过 $16$ 字节的图像头和 $8$ 字节的标签头），才能保证所有框架用的都是同一套 $60\text{k} + 10\text{k}$ 划分。
:::

::: {.col .fig .big}
@fig:ch03-cls-idx-header
:::
:::
:::

::: {.slide title="构建小批量加载器"}
[打乱与组批]{.kicker}

`get_dataloader(train)` 方法把数据集包进一个可迭代的小批量加载器：

@image-classification-dataset-reading-a-minibatch-1
:::

::: {.slide title="每轮重新打乱与偏短的最后一批"}
[打乱与组批]{.kicker}

::: {.cols .vc}
::: {.col}
- **每轮重新打乱（`shuffle=train`）：** 训练时每一轮重新打乱全部 $60{,}000$ 个索引；验证则按确定性顺序遍历。
- **留下偏短的最后一小批量：** 当 `batch_size=64` 时，$60{,}000 = 937 \times 64 + 32$，每一轮得到 $938$ 个批量，一个样本也不丢。
:::

::: {.col .fig}
@fig:ch03-cls-epoch-batches
:::
:::
:::

::: {.slide title="单张图像的布局：通道优先与通道在后" only="pytorch,mxnet"}
[框架的张量约定]{.kicker}

::: {.cols .vc}
::: {.col}
一张灰度图像（$c = 1$、$h = 28$、$w = 28$）存成三维张量，通道轴的位置取决于框架：

@image-classification-dataset-loading-the-dataset-3

- **通道优先 $(c, h, w) = (1, 28, 28)$：** 本框架把通道轴放在最前面（小批量记作 `NCHW`）。
- **另一种约定：** 通道在后 $(h, w, c)$（`NHWC`）把每个像素的各个通道放在一起；两种排法展平之后都是同样的 $784$ 个特征（feature）。
:::

::: {.col .fig}
@fig:ch03-cls-nchw-vs-nhwc
:::
:::
:::

::: {.slide title="单张图像的布局：通道优先与通道在后" only="tensorflow,jax"}
[框架的张量约定]{.kicker}

::: {.cols .vc}
::: {.col}
一张灰度图像（$c = 1$、$h = 28$、$w = 28$）存成三维张量，通道轴的位置取决于框架：

@image-classification-dataset-loading-the-dataset-3

- **通道在后 $(h, w, c) = (28, 28, 1)$：** 本框架把通道轴放在最后面（小批量记作 `NHWC`）。
- **另一种约定：** 通道优先 $(c, h, w)$（`NCHW`）把每个通道存成一整块连续的平面；两种排法展平之后都是同样的 $784$ 个特征。
:::

::: {.col .fig}
@fig:ch03-cls-nchw-vs-nhwc
:::
:::
:::

::: {.slide title="检查一整小批量的图像与标签"}
[四维图像张量与一维标签向量]{.kicker}

::: {.cols .vc}
::: {.col}
把 $n = 64$ 张图像叠起来，会在 `X` 前面添上一条批量轴，并配上一个一维整数向量 `y`：

@image-classification-dataset-reading-a-minibatch-2

- **小批量有多大：** $64 \times 1 \times 28 \times 28 \times 4\text{ B} \approx 200\text{ KB}$（$n = 256$ 时为 $\approx 803\text{ KB}$）。
- **为线性模型展平：** 把 `X` 重塑成 `(-1, 784)`，无论 `NCHW` 还是 `NHWC`，都得到 $\mathbf{X} \in \mathbb{R}^{n \times 784}$。
:::

::: {.col .fig}
@fig:ch03-cls-minibatch-flatten
:::
:::
:::

::: {.slide title="单独测量加载器的吞吐量"}
[系统瓶颈（bottleneck）分析]{.kicker}

在接上任何神经网络（neural network）之前，总是先单独给 `train_dataloader()` 计时，让它完整走一遍：

@image-classification-dataset-reading-a-minibatch-3

- **每轮时间的硬下界：** 加载数据与执行模型构成一条生产者–消费者（producer–consumer）流水线，因此任何一轮训练都不可能快过单独的数据加载器。
:::

::: {.slide title="诊断数据流水线的瓶颈"}
[生产者–消费者的重叠]{.kicker}

::: {.cols .vc}
::: {.col}
当后台的 CPU 工作进程（worker）预取（prefetch）批量 $b + 1$、同时 GPU 计算批量 $b$ 时，一轮的墙钟时间（wall-clock time）满足：

$$T_{\text{epoch}} \;\ge\; \max\!\big(T_{\text{load}},\; T_{\text{compute}}\big)$$

- **批量很小（$n = 1$ 或 $16$）：** 每个批量上的 Python 派发开销占主导（`T_load >> T_compute`），GPU 因此吃不饱。
- **工作进程加到何时为止：** `num_workers=0` 会在步与步之间串行堵住；一旦 $T_{\text{load}} < T_{\text{compute}}$，再增加工作进程也不会更快。
:::

::: {.col .fig}
@fig:ch03-cls-producer-consumer
:::
:::
:::

::: {.slide title="训练前先看见带标签的小批量"}
[防御性的数据检查]{.kicker}

::: {.cols .vc}
::: {.col}
静默的数据错误——标签映射整体错位、空间轴被转置（transpose），或者通道被打乱——从来不会变成语法错误。所以要先画出带标签的图库：

@-image-classification-dataset-visualization-2

- **去掉长度为 $1$ 的通道：** 把 `X` 重塑为 `(-1, *self.resize)`，即可从 `(n, 1, h, w)` 或 `(n, h, w, 1)` 中剥掉这条通道轴。
:::

::: {.col .fig}
@fig:ch03-cls-visual-debug
:::
:::
:::

::: {.slide title="服装轮廓对模型误差的预告"}
[误差的视觉预览]{.kicker}

把每个类别的前三张验证图像摆出来（每一列一个类别），马上就能看出线性模板（template）分类器会卡在哪里：

@!image-classification-dataset-inspecting-the-images-1

::: {.d2l-note}
**轮廓簇：** 裤子（`1`）和包（`8`）的轮廓一望即知；凉鞋（`5`）、运动鞋（`7`）和短靴（`9`）聚成鞋类的一簇；四件上装（**T 恤 `0`、套衫 `2`、外套 `4`、衬衫 `6`**）在 $28 \times 28$ 的分辨率下几乎是同一个方方的轮廓。
:::
:::

::: {.slide title="概念检查：形状、批量与可视化调试"}
[概念检查]{.kicker}

用三个具体问题检验你对 `FashionMNIST` 流水线的理解：

1. **小批量的个数：** 在 §{sec_softmax_scratch} 里改用 `batch_size=256` 时，一个训练轮（$60{,}000$ 张图像）会给出多少个小批量，最后一个小批量里有多少张图像？
2. **眼睛看得出的错误和看不出的错误：** 下面四种错误里，哪些能靠 `data.visualize` 的图库立刻看出来，哪些会漏掉：*(a)* 标签被加上 $+1$，*(b)* 图像被转置 $(h \leftrightarrow w)$，*(c)* 像素仍未归一化、留在 $[0, 255.0]$，*(d)* 每一轮每张图像都被重复了两遍？
3. **上采样不变性（invariance）：** 若设置 `resize=(32, 32)`（$1{,}024$ 个像素，经由双线性插值（bilinear interpolation） $\mathbf{x}' = \mathbf{A}\mathbf{x}$），线性 softmax 分类器会获得任何新的表达能力（expressive power）吗？

::: {.d2l-note .fragment .fade-up}
**答案：** **（1）** $60{,}000 = 234 \times 256 + 96$，因此每一轮有 $235$ 个小批量，最后一批是 $96$ 张图像（验证集则是 $39 \times 256 + 16 \to 40$ 个批量）。**（2）** *(a)* 和 *(b)* 一眼就能看出来（标题不对、衣服侧了过去）；*(c)* 看不出来，因为 `imshow` 会自动按 `[vmin, vmax]` 重新缩放；*(d)* 得去查 `len(dataloader)`。**（3）** 不会：任何一个线性得分（score） $\mathbf{w}'^\top(\mathbf{A}\mathbf{x}) + b = (\mathbf{A}^\top\mathbf{w}')^\top\mathbf{x} + b$ 本来就是原来那 $784$ 个像素上的线性得分。
:::
:::

::: {.slide title="小结：Fashion-MNIST 数据流水线"}
[本节小结]{.kicker}

| 流水线阶段 | 规格 / 形状 | 系统与建模要点 |
|:--|:--|:--|
| **数据集划分** | 训练 $60{,}000$ / 验证 $10{,}000$（每类 $6\text{k} / 1\text{k}$） | 在 $10$ 个服装类别上完全均衡；`float32` 下为 $\approx 188\text{ MB}$ |
| **像素编码** | 原始 `uint8` $\in [0, 255]$ $\to$ `float32` $\in [0, 1]$ | 深色背景 $= 0$；重新缩放让一开始的线性 logit $\mathbf{W}^\top\mathbf{x}$ 靠近 $0$ |
| **小批量张量 `X`** | 按框架取通道优先的 `(n, 1, 28, 28)` 或通道在后的 `(n, 28, 28, 1)` | $n = 64 \to 200\text{ KB}$；$n = 256 \to 803\text{ KB}$；送给线性层（linear layer）时展平为 `(n, 784)` |
| **标签向量 `y`** | 取值为 $\{0, \ldots, 9\}$ 的一维整数张量 `(n,)` | 直接存放从 $0$ 开始的类别索引；`text_labels` 把索引映射为服装名称 |
| **逐轮迭代** | $938$ 个批量，对应 $n=64$（$n=256$ 时为 $235$） | 每一轮打乱训练划分；保留最后不满的一批，因此不丢数据 |
| **吞吐量下界** | $T_{\text{epoch}} \ge \max(T_{\text{load}}, T_{\text{compute}})$ | 始终单独测量加载器；调节 `batch_size` 与工作进程的并行度 |
:::
