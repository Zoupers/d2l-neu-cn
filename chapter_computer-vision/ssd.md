# 单发多框检测（Single Shot Multibox Detection）
:label:`sec_ssd`

在 :numref:`sec_bbox`--:numref:`sec_object-detection-dataset` 里，我们介绍了边界框（bounding box）、锚框（anchor box）、多尺度（multiscale）目标检测（object detection），以及目标检测的数据集（dataset）。现在可以用这些背景知识来设计一个目标检测模型（model）：单发多框检测（single shot multibox detection, SSD） :cite:`Liu.Anguelov.Erhan.ea.2016`。这个模型简单、快速，而且被广泛使用。尽管它只是大量目标检测模型中的一个，本节里的一些设计原则和实现细节也适用于其他模型。

## 模型（Model）

:numref:`fig_ssd` 给出了单发多框检测设计的概览。这个模型主要由一个基础网络（base network），以及随后的若干多尺度特征图块组成。基础网络用来从输入图像提取特征（feature），因此可以用一个深度卷积神经网络（convolutional neural network, CNN）。例如，原始的单发多框检测论文采用的是在分类层之前截断的 VGG 网络 :cite:`Liu.Anguelov.Erhan.ea.2016`，而 ResNet 也常被使用。通过我们的设计，可以让基础网络输出更大的特征图（feature map），从而生成更多锚框来检测更小的物体。随后，每一个多尺度特征图块都把前一个块的特征图的高和宽缩小（例如缩小一半），并使特征图的每个单元（unit）在输入图像上的感受野（receptive field）变大。

回忆 :numref:`sec_multiscale-object-detection` 里，通过深度神经网络（deep neural network）对图像的逐层表征（layerwise representation）来做多尺度目标检测的设计。由于 :numref:`fig_ssd` 里更靠近顶部的多尺度特征图更小，但感受野更大，它们适合检测较少但更大的物体。

简而言之，单发多框检测经由它的基础网络和若干多尺度特征图块，生成数量不等、大小不同的锚框，并通过预测这些锚框的类别（class）和偏移量（offset）（从而得到边界框）来检测大小不同的物体；因此它是一个多尺度目标检测模型。

![作为多尺度目标检测模型，单发多框检测主要由一个基础网络和随后的若干多尺度特征图块组成。](../img/ssd.svg)
:label:`fig_ssd`

下面我们将描述 :numref:`fig_ssd` 里不同块的实现细节。首先讨论如何实现类别预测和边界框预测。

### 类别预测层（Class Prediction Layer）

设物体类别数为 $q$。那么锚框有 $q+1$ 个类别，其中类别 0 是背景。在某个尺度上，设特征图的高和宽分别是 $h$ 和 $w$。当以这些特征图的每个空间位置为中心生成 $a$ 个锚框时，一共有 $hwa$ 个锚框需要分类。由于参数化的代价很可能很重，这常常使使用全连接层（fully connected layer）来分类变得不可行。回忆我们在 :numref:`sec_nin` 里怎样用卷积层（convolutional layer）的通道（channel）来预测类别。单发多框检测用同样的技术来降低模型复杂度。

具体地说，类别预测层使用一个不改变特征图宽和高的卷积层。这样，在特征图相同的空间维度（宽和高）上，输出和输入之间可以一一对应。更具体地说，输出特征图在任一空间位置（$x$，$y$）上的通道，表示以输入特征图的（$x$，$y$）为中心的全部锚框的类别预测。为了产生有效的预测，必须有 $a(q+1)$ 个输出通道。对同一个空间位置，下标为 $i(q+1) + j$ 的输出通道表示锚框 $i$（$0 \leq i < a$）关于类别 $j$（$0 \leq j \leq q$）的预测。

下面我们定义这样一个类别预测层，通过参数 `num_anchors` 和 `num_classes` 分别指定 $a$ 和 $q$。这一层使用填充（padding）为 1 的 $3\times3$ 卷积层。该卷积层输入和输出的宽和高保持不变。

```{.python .input #ssd-class-prediction-layer}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #ssd-class-prediction-layer}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ssd-class-prediction-layer}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #ssd-class-prediction-layer}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab mxnet
from mxnet import image
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab pytorch
import torchvision
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab jax
from PIL import Image
```

```{.python .input #ssd-class-prediction-layer-1}
#@tab tensorflow
from tensorflow import keras
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab mxnet
def cls_predictor(num_anchors, num_classes):
    return nn.Conv2D(num_anchors * (num_classes + 1), kernel_size=3,
                     padding=1)
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab pytorch
def cls_predictor(num_inputs, num_anchors, num_classes):
    return nn.Conv2d(num_inputs, num_anchors * (num_classes + 1),
                     kernel_size=3, padding=1)
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab jax
def cls_predictor(num_inputs, num_anchors, num_classes, rngs=None):
    rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
    return nnx.Conv(num_inputs, num_anchors * (num_classes + 1),
                    kernel_size=(3, 3), padding='same', rngs=rngs)
```

```{.python .input #ssd-class-prediction-layer-2}
#@tab tensorflow
def cls_predictor(num_anchors, num_classes):
    return keras.layers.Conv2D(num_anchors * (num_classes + 1),
                               kernel_size=3, padding='same')
```

### 边界框预测层（Bounding Box Prediction Layer）

边界框预测层的设计与类别预测层相似。唯一的差别在于每个锚框的输出个数：这里我们需要预测四个偏移量，而不是 $q+1$ 个类别。

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab mxnet
def bbox_predictor(num_anchors):
    return nn.Conv2D(num_anchors * 4, kernel_size=3, padding=1)
```

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab pytorch
def bbox_predictor(num_inputs, num_anchors):
    return nn.Conv2d(num_inputs, num_anchors * 4, kernel_size=3, padding=1)
```

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab jax
def bbox_predictor(num_inputs, num_anchors, rngs=None):
    rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
    return nnx.Conv(num_inputs, num_anchors * 4, kernel_size=(3, 3),
                    padding='same', rngs=rngs)
```

```{.python .input #ssd-bounding-box-prediction-layer}
#@tab tensorflow
def bbox_predictor(num_anchors):
    return keras.layers.Conv2D(num_anchors * 4, kernel_size=3, padding='same')
```

### 拼接多个尺度上的预测（Concatenating Predictions for Multiple Scales）

如前所述，单发多框检测用多尺度特征图来生成锚框，并预测它们的类别和偏移量。在不同尺度上，特征图的形状（shape），或者以同一单元为中心的锚框个数，都可能不同。因此，不同尺度上预测输出的形状也可能不同。

在下面的例子里，我们为同一个小批量（minibatch）构造两个不同尺度的特征图 `Y1` 和 `Y2`，其中 `Y2` 的高和宽是 `Y1` 的一半。以类别预测为例。设 `Y1` 和 `Y2` 的每个单元分别生成 5 个和 3 个锚框。再设物体类别数为 10。对特征图 `Y1` 和 `Y2`，类别预测输出的通道数分别是 $5\times(10+1)=55$ 和 $3\times(10+1)=33$。

:begin_tab:`mxnet`
两种输出的形状都是（批量大小（batch size），通道数，高，宽）。
:end_tab:

:begin_tab:`pytorch`
两种输出的形状都是（批量大小，通道数，高，宽）。
:end_tab:

:begin_tab:`jax`
两种输出的形状都是（批量大小，高，宽，通道数），因为 NNX 的卷积把通道留在最后。
:end_tab:

:begin_tab:`tensorflow`
两种输出的形状都是（批量大小，高，宽，通道数），因为 Keras 的卷积把通道留在最后。
:end_tab:

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab mxnet
def forward(x, block):
    block.initialize()
    return block(x)

Y1 = forward(mnp.zeros((2, 8, 20, 20)), cls_predictor(5, 10))
Y2 = forward(mnp.zeros((2, 16, 10, 10)), cls_predictor(3, 10))
Y1.shape, Y2.shape
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab pytorch
def forward(x, block):
    return block(x)

Y1 = forward(torch.zeros((2, 8, 20, 20)), cls_predictor(8, 5, 10))
Y2 = forward(torch.zeros((2, 16, 10, 10)), cls_predictor(16, 3, 10))
Y1.shape, Y2.shape
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab jax
def forward(x, block):
    # NNX convolutions use NHWC format; input shape: (N, H, W, C)
    return block(x)

Y1 = forward(jnp.zeros((2, 20, 20, 8)), cls_predictor(8, 5, 10))
Y2 = forward(jnp.zeros((2, 10, 10, 16)), cls_predictor(16, 3, 10))
Y1.shape, Y2.shape
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-1}
#@tab tensorflow
def forward(x, block):
    # Keras uses NHWC format; input shape: (N, H, W, C)
    return block(x)

Y1 = forward(tf.zeros((2, 20, 20, 8)), cls_predictor(5, 10))
Y2 = forward(tf.zeros((2, 10, 10, 16)), cls_predictor(3, 10))
Y1.shape, Y2.shape
```

可以看到，除了批量大小这一维，另外三维的大小都不相同。为了把这两个预测输出拼接（concatenation）起来、使计算更高效，我们将把这些张量（tensor）变换成更一致的格式。

注意，通道这一维保存的是中心相同的那些锚框的预测。

:begin_tab:`mxnet`
我们先把这一维移到最里面。
:end_tab:

:begin_tab:`pytorch`
我们先把这一维移到最里面。
:end_tab:

:begin_tab:`jax`
这一维已经在最里面。
:end_tab:

:begin_tab:`tensorflow`
这一维已经在最里面。
:end_tab:

由于不同尺度的批量大小相同，我们可以把预测输出变换成形状为（批量大小，高 $\times$ 宽 $\times$ 通道数）的二维张量。然后就可以把不同尺度上的这种输出沿第 1 维拼接起来。

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab mxnet
def flatten_pred(pred):
    return npx.batch_flatten(pred.transpose(0, 2, 3, 1))

def concat_preds(preds):
    return mnp.concatenate([flatten_pred(p) for p in preds], axis=1)
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab pytorch
def flatten_pred(pred):
    return torch.flatten(pred.permute(0, 2, 3, 1), start_dim=1)

def concat_preds(preds):
    return torch.cat([flatten_pred(p) for p in preds], dim=1)
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab jax
def flatten_pred(pred):
    # Flax output is NHWC, flatten H*W*C
    return pred.reshape(pred.shape[0], -1)

def concat_preds(preds):
    return jnp.concatenate([flatten_pred(p) for p in preds], axis=1)
```

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-2}
#@tab tensorflow
def flatten_pred(pred):
    # pred is (N, H, W, C); flatten H*W*C with channel innermost so that
    # the resulting layout matches multibox_prior's anchor ordering
    return tf.reshape(pred, (tf.shape(pred)[0], -1))

def concat_preds(preds):
    return tf.concat([flatten_pred(p) for p in preds], axis=1)
```

这样，即使 `Y1` 和 `Y2` 在通道、高和宽上大小不同，我们仍然可以把同一个小批量在两个不同尺度上的这两个预测输出拼接起来。

```{.python .input #ssd-concatenating-predictions-for-multiple-scales-3}
concat_preds([Y1, Y2]).shape
```

### 下采样块（Downsampling Block）

为了在多个尺度上检测物体，我们定义下面的下采样（downsampling）块，它把输入特征图的高和宽减半。事实上，这个块采用了 :numref:`subsec_vgg-blocks` 里 VGG 块的设计。更具体地说，每个下采样块由两个填充为 1 的 $3\times3$ 卷积层，以及随后一个步幅（stride）为 2 的 $2\times2$ 最大池化（maximum pooling）层组成。我们知道，填充为 1 的 $3\times3$ 卷积层不改变特征图的形状。然而，随后的 $2\times2$ 最大池化把输入特征图的高和宽减半。对这个下采样块的输入特征图和输出特征图，因为 $1\times 2+(3-1)+(3-1)=6$，输出中的每个单元在输入上有一个 $6\times6$ 的感受野。因此，下采样块扩大了其输出特征图中每个单元的感受野。

```{.python .input #ssd-downsampling-block-1}
#@tab mxnet
def down_sample_blk(num_channels):
    blk = nn.Sequential()
    for _ in range(2):
        blk.add(nn.Conv2D(num_channels, kernel_size=3, padding=1),
                nn.BatchNorm(in_channels=num_channels),
                nn.Activation('relu'))
    blk.add(nn.MaxPool2D(2))
    return blk
```

```{.python .input #ssd-downsampling-block-1}
#@tab pytorch
def down_sample_blk(in_channels, out_channels):
    blk = []
    for _ in range(2):
        blk.append(nn.Conv2d(in_channels, out_channels,
                             kernel_size=3, padding=1))
        blk.append(nn.BatchNorm2d(out_channels))
        blk.append(nn.ReLU())
        in_channels = out_channels
    blk.append(nn.MaxPool2d(2))
    return nn.Sequential(*blk)
```

```{.python .input #ssd-downsampling-block-1}
#@tab jax
class DownSampleBlk(nnx.Module):
    def __init__(self, in_channels, out_channels, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        # Running averages decay 0.9; the variance is computed in two passes
        bn = lambda: nnx.BatchNorm(out_channels, momentum=0.9,
                                   use_fast_variance=False, rngs=rngs)
        self.layers = nnx.List([
            nnx.Conv(in_channels, out_channels, (3, 3), padding='same',
                     rngs=rngs),
            bn(), nnx.relu,
            nnx.Conv(out_channels, out_channels, (3, 3), padding='same',
                     rngs=rngs),
            bn(), nnx.relu])

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        x = nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))
        return x
```

```{.python .input #ssd-downsampling-block-1}
#@tab tensorflow
def down_sample_blk(num_channels):
    blk = keras.Sequential()
    for _ in range(2):
        blk.add(keras.layers.Conv2D(num_channels, kernel_size=3,
                                    padding='same'))
        # Running averages decay 0.9 and epsilon is 1e-5
        blk.add(keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5))
        blk.add(keras.layers.ReLU())
    blk.add(keras.layers.MaxPool2D(pool_size=2, strides=2))
    return blk
```

在下面的例子里，我们构造的下采样块改变了输入通道数，并把输入特征图的高和宽减半。

```{.python .input #ssd-downsampling-block-2}
#@tab mxnet
forward(mnp.zeros((2, 3, 20, 20)), down_sample_blk(10)).shape
```

```{.python .input #ssd-downsampling-block-2}
#@tab pytorch
forward(torch.zeros((2, 3, 20, 20)), down_sample_blk(3, 10)).shape
```

```{.python .input #ssd-downsampling-block-2}
#@tab jax
forward(jnp.zeros((2, 20, 20, 3)), DownSampleBlk(3, 10)).shape
```

```{.python .input #ssd-downsampling-block-2}
#@tab tensorflow
forward(tf.zeros((2, 20, 20, 3)), down_sample_blk(10)).shape
```

### 基础网络块（Base Network Block）

基础网络块用来从输入图像提取特征。为简单起见，我们构造一个小型基础网络，由三个下采样块组成，每个块把通道数加倍。给定一张 $256\times256$ 的输入图像，这个基础网络块输出 $32 \times 32$ 的特征图（$256/2^3=32$）。

```{.python .input #ssd-base-network-block}
#@tab mxnet
def base_net():
    blk = nn.Sequential()
    for num_filters in [16, 32, 64]:
        blk.add(down_sample_blk(num_filters))
    return blk

forward(mnp.zeros((2, 3, 256, 256)), base_net()).shape
```

```{.python .input #ssd-base-network-block}
#@tab pytorch
def base_net():
    blk = []
    num_filters = [3, 16, 32, 64]
    for i in range(len(num_filters) - 1):
        blk.append(down_sample_blk(num_filters[i], num_filters[i+1]))
    return nn.Sequential(*blk)

forward(torch.zeros((2, 3, 256, 256)), base_net()).shape
```

```{.python .input #ssd-base-network-block}
#@tab jax
class BaseNet(nnx.Module):
    def __init__(self, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.blks = nnx.List([DownSampleBlk(3, 16, rngs),
                              DownSampleBlk(16, 32, rngs),
                              DownSampleBlk(32, 64, rngs)])

    def __call__(self, x):
        for blk in self.blks:
            x = blk(x)
        return x

forward(jnp.zeros((2, 256, 256, 3)), BaseNet()).shape
```

```{.python .input #ssd-base-network-block}
#@tab tensorflow
def base_net():
    blk = keras.Sequential()
    for num_filters in [16, 32, 64]:
        blk.add(down_sample_blk(num_filters))
    return blk

forward(tf.zeros((2, 256, 256, 3)), base_net()).shape
```

### 完整的模型（The Complete Model）

完整的单发多框检测模型由五个块组成。每个块产生的特征图都用于两件事：（i）生成锚框；（ii）预测这些锚框的类别和偏移量。这五个块里，第一个是基础网络块，第二到第四个是下采样块，最后一个块用全局最大池化把高和宽都缩到 1。从技术上说，第二到第五个块就是 :numref:`fig_ssd` 里的那些多尺度特征图块。

```{.python .input #ssd-the-complete-model-1}
#@tab mxnet
def get_blk(i):
    if i == 0:
        blk = base_net()
    elif i == 4:
        blk = nn.GlobalMaxPool2D()
    else:
        blk = down_sample_blk(128)
    return blk
```

```{.python .input #ssd-the-complete-model-1}
#@tab pytorch
def get_blk(i):
    if i == 0:
        blk = base_net()
    elif i == 1:
        blk = down_sample_blk(64, 128)
    elif i == 4:
        blk = nn.AdaptiveMaxPool2d((1,1))
    else:
        blk = down_sample_blk(128, 128)
    return blk
```

```{.python .input #ssd-the-complete-model-1}
#@tab jax
def get_blk(i):
    if i == 0:
        return BaseNet()
    elif i == 1:
        return DownSampleBlk(64, 128)
    elif i == 4:
        return None  # Global max pooling handled in TinySSD
    else:
        return DownSampleBlk(128, 128)
```

```{.python .input #ssd-the-complete-model-1}
#@tab tensorflow
def get_blk(i):
    if i == 0:
        return base_net()
    elif i == 4:
        return keras.layers.GlobalMaxPool2D(keepdims=True)
    else:
        return down_sample_blk(128)
```

现在我们为每个块定义前向传播（forward propagation）。与图像分类（image classification）任务不同，这里的输出包括：（i）CNN 特征图 `Y`；（ii）在当前尺度上用 `Y` 生成的锚框；（iii）为这些锚框预测的（基于 `Y` 的）类别和偏移量。

```{.python .input #ssd-the-complete-model-2}
#@tab mxnet
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    Y = blk(X)
    anchors = d2l.multibox_prior(Y, sizes=size, ratios=ratio)
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return (Y, anchors, cls_preds, bbox_preds)
```

```{.python .input #ssd-the-complete-model-2}
#@tab pytorch
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    Y = blk(X)
    anchors = d2l.multibox_prior(Y, sizes=size, ratios=ratio)
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return (Y, anchors, cls_preds, bbox_preds)
```

```{.python .input #ssd-the-complete-model-2}
#@tab jax
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    Y = (blk(X) if blk is not None else
         X.max(axis=(1, 2), keepdims=True))
    # Convert NHWC to NCHW for multibox_prior
    Y_nchw = jnp.transpose(Y, (0, 3, 1, 2))
    anchors = d2l.multibox_prior(Y_nchw, sizes=size, ratios=ratio)
    # Keep predictions in NHWC; flatten_pred relies on channel-last layout
    # to align each anchor's class and box predictions with multibox_prior.
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return Y, anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-2}
#@tab tensorflow
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor,
                training=False):
    Y = blk(X, training=training)
    # Keras uses NHWC; multibox_prior expects NCHW (shape[-2:] = H, W)
    Y_nchw = tf.transpose(Y, (0, 3, 1, 2))
    anchors = d2l.multibox_prior(Y_nchw, sizes=size, ratios=ratio)
    # Keep cls_preds and bbox_preds in NHWC; flatten_pred relies on the
    # channel-last memory layout to align with multibox_prior's anchor order
    cls_preds = cls_predictor(Y, training=training)
    bbox_preds = bbox_predictor(Y, training=training)
    return (Y, anchors, cls_preds, bbox_preds)
```

回忆 :numref:`fig_ssd`：更靠近顶部的多尺度特征图块用于检测更大的物体，因此它需要生成更大的锚框。在上面的前向传播里，每个多尺度特征图块都通过所调用的函数 `multibox_prior`（见 :numref:`sec_anchor`）的参数 `sizes`，传入由两个尺度值组成的列表。下面，0.2 到 1.05 之间的区间被均匀分成五段，以确定五个块上较小的尺度值：0.2、0.37、0.54、0.71 和 0.88。然后它们较大的尺度值由 $\sqrt{0.2 \times 0.37} = 0.272$、$\sqrt{0.37 \times 0.54} = 0.447$ 等给出。



```{.python .input #ssd-the-complete-model-3}
sizes = [[0.2, 0.272], [0.37, 0.447], [0.54, 0.619], [0.71, 0.79],
         [0.88, 0.961]]
ratios = [[1, 2, 0.5]] * 5
num_anchors = len(sizes[0]) + len(ratios[0]) - 1
```

现在可以按下面的方式定义完整的模型 `TinySSD`。

```{.python .input #ssd-the-complete-model-4}
#@tab mxnet
class TinySSD(nn.Block):
    def __init__(self, num_classes):
        super(TinySSD, self).__init__()
        self.num_classes = num_classes
        for i in range(5):
            # Equivalent to the assignment statement `self.blk_i = get_blk(i)`
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(num_anchors))

    def forward(self, X):
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        for i in range(5):
            # Here `getattr(self, 'blk_%d' % i)` accesses `self.blk_i`
            X, anchors[i], cls_preds[i], bbox_preds[i] = blk_forward(
                X, getattr(self, f'blk_{i}'), sizes[i], ratios[i],
                getattr(self, f'cls_{i}'), getattr(self, f'bbox_{i}'))
        anchors = mnp.concatenate(anchors, axis=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-4}
#@tab pytorch
class TinySSD(nn.Module):
    def __init__(self, num_classes, **kwargs):
        super(TinySSD, self).__init__(**kwargs)
        self.num_classes = num_classes
        idx_to_in_channels = [64, 128, 128, 128, 128]
        for i in range(5):
            # Equivalent to the assignment statement `self.blk_i = get_blk(i)`
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(idx_to_in_channels[i],
                                                    num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(idx_to_in_channels[i],
                                                      num_anchors))

    def forward(self, X):
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        for i in range(5):
            # Here `getattr(self, 'blk_%d' % i)` accesses `self.blk_i`
            X, anchors[i], cls_preds[i], bbox_preds[i] = blk_forward(
                X, getattr(self, f'blk_{i}'), sizes[i], ratios[i],
                getattr(self, f'cls_{i}'), getattr(self, f'bbox_{i}'))
        anchors = torch.cat(anchors, dim=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-4}
#@tab jax
class TinySSD(nnx.Module):
    def __init__(self, num_classes, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.num_classes = num_classes
        self.blks = nnx.List([BaseNet(rngs), DownSampleBlk(64, 128, rngs),
                              DownSampleBlk(128, 128, rngs),
                              DownSampleBlk(128, 128, rngs)])
        channels = [64, 128, 128, 128, 128]
        self.cls_layers = nnx.List([
            cls_predictor(c, num_anchors, num_classes, rngs)
            for c in channels])
        self.bbox_layers = nnx.List([
            bbox_predictor(c, num_anchors, rngs) for c in channels])

    def __call__(self, X):
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        # Convert NCHW input to NHWC for Flax
        X = jnp.transpose(X, (0, 2, 3, 1))
        for i in range(5):
            X = (self.blks[i](X) if i < 4 else
                 X.max(axis=(1, 2), keepdims=True))
            # Convert NHWC to NCHW for multibox_prior
            X_nchw = jnp.transpose(X, (0, 3, 1, 2))
            anchors[i] = d2l.multibox_prior(X_nchw, sizes=sizes[i],
                                            ratios=ratios[i])
            cls_out = self.cls_layers[i](X)
            bbox_out = self.bbox_layers[i](X)
            cls_preds[i] = cls_out
            bbox_preds[i] = bbox_out
        anchors = jnp.concatenate(anchors, axis=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

```{.python .input #ssd-the-complete-model-4}
#@tab tensorflow
#@save
class TinySSD(keras.Model):
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.cls_loss = keras.losses.SparseCategoricalCrossentropy(
            from_logits=True)
        for i in range(5):
            # Equivalent to: self.blk_i, self.cls_i, self.bbox_i
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(num_anchors))

    def call(self, X, training=False):
        anchors_list = [None] * 5
        cls_preds_list = [None] * 5
        bbox_preds_list = [None] * 5
        # X is expected in NHWC layout (the Keras default)
        for i in range(5):
            blk = getattr(self, f'blk_{i}')
            cls_pred = getattr(self, f'cls_{i}')
            bbox_pred = getattr(self, f'bbox_{i}')
            X, anchors_list[i], cls_preds_list[i], bbox_preds_list[i] = \
                blk_forward(X, blk, sizes[i], ratios[i],
                            cls_pred, bbox_pred, training=training)
        anchors = tf.concat(anchors_list, axis=1)
        cls_preds = concat_preds(cls_preds_list)
        cls_preds = tf.reshape(cls_preds,
                               (tf.shape(cls_preds)[0], -1,
                                self.num_classes + 1))
        bbox_preds = concat_preds(bbox_preds_list)
        return anchors, cls_preds, bbox_preds

    def _compute_ssd_loss(self, cls_preds, cls_labels, bbox_preds,
                          bbox_labels, bbox_masks):
        num_classes = self.num_classes + 1
        cls = self.cls_loss(
            tf.reshape(cls_labels, [-1]),
            tf.reshape(cls_preds, [-1, num_classes]))
        bbox = tf.reduce_mean(
            tf.abs((bbox_preds * bbox_masks) -
                   (bbox_labels * bbox_masks)))
        return cls + bbox

    def train_step(self, data):
        features, target = data
        with tf.GradientTape() as tape:
            anchors, cls_preds, bbox_preds = self(features, training=True)
            bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(
                anchors, target)
            loss = self._compute_ssd_loss(cls_preds, cls_labels,
                                          bbox_preds, bbox_labels, bbox_masks)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        # Accumulate metrics without syncing large tensors to host
        cls_correct = tf.reduce_sum(
            tf.cast(tf.argmax(cls_preds, axis=-1) ==
                    tf.cast(cls_labels, tf.int64), tf.int64))
        cls_total = tf.cast(tf.size(cls_labels), tf.int64)
        bbox_abs = tf.reduce_sum(
            tf.abs((bbox_preds * bbox_masks) - (bbox_labels * bbox_masks)))
        bbox_total = tf.cast(tf.size(bbox_labels), tf.float32)
        return {'loss': loss,
                'cls_correct': cls_correct, 'cls_total': cls_total,
                'bbox_abs': bbox_abs, 'bbox_total': bbox_total}
```

我们创建一个模型实例，并用它对一个 $256 \times 256$ 图像的小批量 `X` 做前向传播。

如本节前面所示，第一个块输出 $32 \times 32$ 的特征图。回忆第二到第四个下采样块把高和宽减半，第五个块使用全局池化（pooling）。由于沿特征图的空间维度，每个单元生成 4 个锚框，在全部五个尺度上，每张图像一共生成 $(32^2 + 16^2 + 8^2 + 4^2 + 1)\times 4 = 5444$ 个锚框。

```{.python .input #ssd-the-complete-model-5}
#@tab mxnet
net = TinySSD(num_classes=1)
net.initialize()
X = mnp.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

```{.python .input #ssd-the-complete-model-5}
#@tab pytorch
net = TinySSD(num_classes=1)
X = torch.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

```{.python .input #ssd-the-complete-model-5}
#@tab jax
net = TinySSD(num_classes=1)
X = jnp.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

```{.python .input #ssd-the-complete-model-5}
#@tab tensorflow
net = TinySSD(num_classes=1)
X = tf.zeros((32, 256, 256, 3))  # NHWC for Keras
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

## 训练（Training）

现在我们说明怎样训练这个用于目标检测的单发多框检测模型。

### 读取数据集并初始化模型（Reading the Dataset and Initializing the Model）

首先，我们读取 :numref:`sec_object-detection-dataset` 里描述的香蕉检测数据集。

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-1}
batch_size = 32
train_iter, _ = d2l.load_data_bananas(batch_size)
```

香蕉检测数据集里只有一个类别。定义模型之后，我们需要初始化它的参数（parameter），并定义优化算法（optimization algorithm）。

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab mxnet
device, net = d2l.try_gpu(), TinySSD(num_classes=1)
net.initialize(init=init.Xavier(), device=device)
trainer = gluon.Trainer(net.collect_params(), 'sgd',
                        {'learning_rate': 0.2, 'wd': 5e-4})
```

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab pytorch
device, net = d2l.try_gpu(), TinySSD(num_classes=1)
trainer = torch.optim.SGD(net.parameters(), lr=0.2, weight_decay=5e-4)
```

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab jax
net = TinySSD(num_classes=1)
optimizer = nnx.Optimizer(net, optax.chain(optax.add_decayed_weights(5e-4),
                                           optax.sgd(learning_rate=0.2)),
                          wrt=nnx.Param)
train_net = nnx.view(net, use_running_average=False)
eval_net = nnx.view(net, use_running_average=True)
```

```{.python .input #ssd-reading-the-dataset-and-initializing-the-model-2}
#@tab tensorflow
net = TinySSD(num_classes=1)
net.compile(optimizer=keras.optimizers.SGD(learning_rate=0.2,
                                           weight_decay=5e-4))
```

### 定义损失函数与评价函数（Defining Loss and Evaluation Functions）

目标检测有两类损失（loss）。第一类损失关于锚框的类别：它的计算可以直接复用我们在图像分类里用过的交叉熵损失（cross-entropy loss）函数。第二类损失关于正类（非背景）锚框的偏移量：这是一个回归（regression）问题。然而对这个回归问题，这里我们不用 :numref:`subsec_normal_distribution_and_squared_loss` 里描述的平方损失（squared loss）。我们改用 $\ell_1$ 范数损失，也就是预测值与真实值之差的绝对值。掩码（mask）变量 `bbox_masks` 在损失计算里滤掉负类锚框和非法的（填充过的）锚框。最后，我们把锚框的类别损失和锚框的偏移量损失加起来，得到模型的损失函数。

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab mxnet
cls_loss = gluon.loss.SoftmaxCrossEntropyLoss()
bbox_loss = gluon.loss.L1Loss()

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    cls = cls_loss(cls_preds, cls_labels)
    bbox = bbox_loss(bbox_preds * bbox_masks, bbox_labels * bbox_masks)
    return cls + bbox
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab pytorch
cls_loss = nn.CrossEntropyLoss(reduction='none')
bbox_loss = nn.L1Loss(reduction='none')

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]
    cls = cls_loss(cls_preds.reshape(-1, num_classes),
                   cls_labels.reshape(-1)).reshape(batch_size, -1).mean(dim=1)
    bbox = bbox_loss(bbox_preds * bbox_masks,
                     bbox_labels * bbox_masks).mean(dim=1)
    return cls + bbox
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab jax
def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]
    cls = optax.softmax_cross_entropy_with_integer_labels(
        cls_preds.reshape(-1, num_classes),
        cls_labels.reshape(-1)).reshape(batch_size, -1).mean(axis=1)
    bbox = jnp.abs(
        (bbox_preds * bbox_masks) -
        (bbox_labels * bbox_masks)).mean(axis=1)
    return cls + bbox
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-1}
#@tab tensorflow
# Loss functions are encapsulated in TinySSD._compute_ssd_loss and
# train_step; these module-level helpers mirror the other frameworks for
# use in evaluation after training.
_cls_loss = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size = cls_preds.shape[0]
    num_classes = cls_preds.shape[2]
    # Per-example mean cross-entropy over anchors (shape: (batch_size,))
    cls = tf.reduce_mean(
        tf.reshape(_cls_loss(tf.reshape(cls_labels, [-1]),
                             tf.reshape(cls_preds, [-1, num_classes])),
                   [batch_size, -1]),
        axis=1)
    # Per-example mean L1 bbox loss (shape: (batch_size,)) to match PT/JAX
    bbox = tf.reduce_mean(
        tf.abs((bbox_preds - bbox_labels) * bbox_masks), axis=1)
    return cls + bbox
```

我们可以用准确率（accuracy）来评价分类结果。由于偏移量用的是 $\ell_1$ 范数损失，我们用*平均绝对误差*（mean absolute error）来评价预测的边界框。这些预测结果由生成的锚框以及为它们预测的偏移量得到。

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab mxnet
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float((cls_preds.argmax(axis=-1).astype(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float((mnp.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab pytorch
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float((cls_preds.argmax(dim=-1).type(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float((torch.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab jax
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float((cls_preds.argmax(axis=-1).astype(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float((jnp.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

```{.python .input #ssd-defining-loss-and-evaluation-functions-2}
#@tab tensorflow
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float(tf.reduce_sum(
        tf.cast(tf.argmax(cls_preds, axis=-1) ==
                tf.cast(cls_labels, tf.int64), tf.int64)))

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float(tf.reduce_sum(
        tf.abs((bbox_labels - bbox_preds) * bbox_masks)))
```

### 训练模型（Training the Model）

训练模型时，我们需要在前向传播里生成多尺度锚框（`anchors`），并预测它们的类别（`cls_preds`）和偏移量（`bbox_preds`）。然后根据标签信息 `Y`，给这样生成的锚框标注类别（`cls_labels`）和偏移量（`bbox_labels`）。最后，用类别和偏移量的预测值与标注值计算损失函数。为了实现得简洁，这里省略了对测试数据集的评价。

```{.python .input #ssd-training-the-model}
#@tab mxnet
num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
for epoch in range(num_epochs):
    # Sum of training accuracy, no. of examples in sum of training accuracy,
    # Sum of absolute error, no. of examples in sum of absolute error
    metric = d2l.Accumulator(4)
    for features, target in train_iter:
        timer.start()
        X = features.to_device(device)
        Y = target.to_device(device)
        with autograd.record():
            # Generate multiscale anchor boxes and predict their classes and
            # offsets
            anchors, cls_preds, bbox_preds = net(X)
            # Label the classes and offsets of these anchor boxes
            bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(anchors,
                                                                      Y)
            # Calculate the loss function using the predicted and labeled
            # values of the classes and offsets
            l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                          bbox_masks)
        l.backward()
        trainer.step(batch_size)
        metric.add(cls_eval(cls_preds, cls_labels), cls_labels.size,
                   bbox_eval(bbox_preds, bbox_labels, bbox_masks),
                   bbox_labels.size)
    cls_err, bbox_mae = 1 - metric[0] / metric[1], metric[2] / metric[3]
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter._dataset) / timer.stop():.1f} examples/sec on '
      f'{str(device)}')
```

```{.python .input #ssd-training-the-model}
#@tab pytorch
num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
net = net.to(device)
for epoch in range(num_epochs):
    # Sum of training accuracy, no. of examples in sum of training accuracy,
    # Sum of absolute error, no. of examples in sum of absolute error
    metric = d2l.Accumulator(4)
    net.train()
    for features, target in train_iter:
        timer.start()
        trainer.zero_grad()
        X, Y = features.to(device), target.to(device)
        # Generate multiscale anchor boxes and predict their classes and
        # offsets
        anchors, cls_preds, bbox_preds = net(X)
        # Label the classes and offsets of these anchor boxes
        bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(anchors, Y)
        # Calculate the loss function using the predicted and labeled values
        # of the classes and offsets
        l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                      bbox_masks)
        l.mean().backward()
        trainer.step()
        metric.add(cls_eval(cls_preds, cls_labels), cls_labels.numel(),
                   bbox_eval(bbox_preds, bbox_labels, bbox_masks),
                   bbox_labels.numel())
    cls_err, bbox_mae = 1 - metric[0] / metric[1], metric[2] / metric[3]
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter.dataset) / timer.stop():.1f} examples/sec on '
      f'{str(device)}')
```

```{.python .input #ssd-training-the-model}
#@tab jax
@nnx.jit
def train_step(net, optimizer, X, Y):
    def loss_fn(net):
        anchors, cls_preds, bbox_preds = net(X)
        bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(anchors, Y)
        l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                      bbox_masks)
        return l.mean(), (cls_preds, bbox_preds, bbox_labels, bbox_masks,
                          cls_labels)

    (loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(net)
    optimizer.update(net, grads)
    cls_preds, bbox_preds, bbox_labels, bbox_masks, cls_labels = aux
    # Compute scalar metrics inside the jit so we don't ship large tensors
    # back to the host every step.
    cls_correct = (cls_preds.argmax(axis=-1).astype(cls_labels.dtype)
                   == cls_labels).sum()
    cls_count = jnp.array(cls_labels.size, dtype=cls_correct.dtype)
    bbox_abs_sum = jnp.abs((bbox_labels - bbox_preds) * bbox_masks).sum()
    bbox_count = jnp.array(bbox_labels.size, dtype=bbox_abs_sum.dtype)
    return loss, cls_correct, cls_count, bbox_abs_sum, bbox_count

num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
for epoch in range(num_epochs):
    # Sum of training accuracy, no. of examples in sum of training accuracy,
    # Sum of absolute error, no. of examples in sum of absolute error
    cls_correct_sum = 0.0
    cls_total = 0.0
    bbox_abs_total = 0.0
    bbox_total = 0.0
    for features, target in train_iter:
        timer.start()
        X, Y = jnp.asarray(features), jnp.asarray(target)
        loss, cls_correct, cls_count, bbox_abs_sum, bbox_count = train_step(
            train_net, optimizer, X, Y)
        cls_correct_sum += cls_correct
        cls_total += cls_count
        bbox_abs_total += bbox_abs_sum
        bbox_total += bbox_count
    cls_err = float(1 - cls_correct_sum / cls_total)
    bbox_mae = float(bbox_abs_total / bbox_total)
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter.arrays[0]) / timer.stop():.1f} examples/sec on '
      f'{str(jax.devices()[0])}')
```

```{.python .input #ssd-training-the-model}
#@tab tensorflow
num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
# Anchors depend only on the input *shape*, so for a fixed input size
# they're constant across the epoch. Grab them once here and reuse
# them in every batch's multibox_target call — saves one forward pass
# per step.
sample_features, _ = next(iter(train_iter))
sample_features = tf.cast(sample_features, tf.float32)
anchors_static, _, _ = net(sample_features, training=False)
# `multibox_target` mixes TF ops with NumPy / `.numpy()` calls, which
# can't run inside `@tf.function`. We keep it eager and only put the
# pure-TF gradient step under @tf.function. The wrapper closes over
# `net` so its trainable variables aren't @tf.function arguments
# (which would re-trace each call) — same pattern that worked for
# gan / dcgan.
@tf.function(reduce_retracing=True)
def _grad_step(features, bbox_labels, bbox_masks, cls_labels):
    with tf.GradientTape() as tape:
        _, cls_preds, bbox_preds = net(features, training=True)
        loss = net._compute_ssd_loss(cls_preds, cls_labels, bbox_preds,
                                     bbox_labels, bbox_masks)
    grads = tape.gradient(loss, net.trainable_variables)
    net.optimizer.apply_gradients(zip(grads, net.trainable_variables))
    cls_correct = tf.reduce_sum(
        tf.cast(tf.argmax(cls_preds, axis=-1) ==
                tf.cast(cls_labels, tf.int64), tf.int64))
    cls_total = tf.cast(tf.size(cls_labels), tf.int64)
    bbox_abs = tf.reduce_sum(
        tf.abs((bbox_preds * bbox_masks) - (bbox_labels * bbox_masks)))
    bbox_total = tf.cast(tf.size(bbox_labels), tf.float32)
    return loss, cls_correct, cls_total, bbox_abs, bbox_total
for epoch in range(num_epochs):
    # Accumulate metrics as TF tensors so the inner loop never forces
    # a host sync (the per-batch `int(logs['cls_correct'])` was a
    # significant bottleneck before).
    cls_correct_sum = tf.zeros((), dtype=tf.int64)
    cls_total = tf.zeros((), dtype=tf.int64)
    bbox_abs_total = tf.zeros((), dtype=tf.float32)
    bbox_total = tf.zeros((), dtype=tf.float32)
    for features, target in train_iter:
        timer.start()
        features = tf.cast(features, tf.float32)
        target = tf.cast(target, tf.float32)
        bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(
            anchors_static, target)
        _, cc, ct, ba, bt = _grad_step(features, bbox_labels,
                                       bbox_masks, cls_labels)
        cls_correct_sum += cc
        cls_total += ct
        bbox_abs_total += ba
        bbox_total += bt
    cls_err = float(1 - cls_correct_sum / cls_total)
    bbox_mae = float(bbox_abs_total / bbox_total)
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter) * batch_size / timer.stop():.1f} examples/sec')
```

## 预测（Prediction）

预测时，目标是检测出图像上所有感兴趣的物体。下面我们读取并缩放一张测试图像，把它转换成卷积层所要求的四维张量。

```{.python .input #ssd-prediction-1}
#@tab mxnet
img = image.imread('../img/banana.jpg')
feature = image.imresize(img, 256, 256).astype('float32')
X = mnp.expand_dims(feature.transpose(2, 0, 1), axis=0)
```

```{.python .input #ssd-prediction-1}
#@tab pytorch
X = torchvision.io.read_image('../img/banana.jpg').unsqueeze(0).float()
img = X.squeeze(0).permute(1, 2, 0).long()
```

```{.python .input #ssd-prediction-1}
#@tab jax
from PIL import Image as PILImage
img_pil = PILImage.open('../img/banana.jpg')
img = jnp.array(img_pil)
X = jnp.transpose(img, (2, 0, 1)).astype(jnp.float32)
X = jnp.expand_dims(X, axis=0)
```

```{.python .input #ssd-prediction-1}
#@tab tensorflow
from PIL import Image as PILImage
img_pil = PILImage.open('../img/banana.jpg')
img = np.array(img_pil)
# img is (H, W, C); add batch dim for NHWC input
X = tf.expand_dims(tf.cast(img, tf.float32), axis=0)
```

使用下面的函数 `multibox_detection`，预测边界框由锚框及其预测偏移量得到。然后用非极大值抑制（non-maximum suppression, NMS）去掉相似的预测边界框。

```{.python .input #ssd-prediction-2}
#@tab mxnet
def predict(X):
    anchors, cls_preds, bbox_preds = net(X.to_device(device))
    cls_probs = npx.softmax(cls_preds).transpose(0, 2, 1)
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

output = predict(X)
```

```{.python .input #ssd-prediction-2}
#@tab pytorch
def predict(X):
    net.eval()
    anchors, cls_preds, bbox_preds = net(X.to(device))
    cls_probs = F.softmax(cls_preds, dim=2).permute(0, 2, 1)
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

output = predict(X)
```

```{.python .input #ssd-prediction-2}
#@tab jax
def predict(X):
    anchors, cls_preds, bbox_preds = eval_net(X)
    cls_probs = jax.nn.softmax(cls_preds, axis=2).transpose(0, 2, 1)
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

output = predict(X)
```

```{.python .input #ssd-prediction-2}
#@tab tensorflow
def predict(X):
    anchors, cls_preds, bbox_preds = net(X, training=False)
    # cls_preds: (batch, num_anchors, num_classes+1) -> softmax -> transpose
    # to (batch, num_classes+1, num_anchors) for multibox_detection
    cls_probs = tf.transpose(tf.nn.softmax(cls_preds, axis=-1), (0, 2, 1))
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    # Drop padding rows (class index -1).
    mask = output[0, :, 0] != -1
    idx = tf.where(mask)[:, 0]
    return tf.gather(output[0], idx)

output = predict(X)
```

最后，我们把置信度（confidence）不低于 0.9 的全部预测边界框显示为输出。

```{.python .input #ssd-prediction-3}
#@tab mxnet
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img.asnumpy())
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * mnp.array((w, h, w, h), device=row.device)]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output, threshold=0.9)
```

```{.python .input #ssd-prediction-3}
#@tab pytorch
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * torch.tensor((w, h, w, h), device=row.device)]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output.cpu(), threshold=0.9)
```

```{.python .input #ssd-prediction-3}
#@tab jax
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * jnp.array((w, h, w, h))]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output, threshold=0.9)
```

```{.python .input #ssd-prediction-3}
#@tab tensorflow
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * np.array((w, h, w, h), dtype=np.float32)]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output, threshold=0.9)
```

## 小结

* 单发多框检测是一个多尺度目标检测模型。经由它的基础网络和若干多尺度特征图块，单发多框检测生成数量不等、大小不同的锚框，并通过预测这些锚框的类别和偏移量（从而得到边界框）来检测大小不同的物体。
* 训练单发多框检测模型时，损失函数根据锚框类别和偏移量的预测值与标注值来计算。


## 练习

1. 你能通过改进损失函数来改进单发多框检测吗？例如，把预测偏移量的 $\ell_1$ 范数损失换成平滑的 $\ell_1$ 范数损失。这个损失函数在零附近使用一个平方函数以获得光滑性，光滑程度由超参数（hyperparameter）$\sigma$ 控制：

$$
f(x) =
    \begin{cases}
    (\sigma x)^2/2,& \textrm{if }|x| < 1/\sigma^2\\
    |x|-0.5/\sigma^2,& \textrm{otherwise}
    \end{cases}
$$

当 $\sigma$ 非常大时，这个损失与 $\ell_1$ 范数损失相似。当它的值更小时，损失函数更光滑。

```{.python .input #ssd-exercises-1}
#@tab mxnet
sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = mnp.arange(-2, 2, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = npx.smooth_l1(x, scalar=s)
    d2l.plt.plot(x.asnumpy(), y.asnumpy(), l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-1}
#@tab pytorch
def smooth_l1(data, scalar):
    out = []
    for i in data:
        if abs(i) < 1 / (scalar ** 2):
            out.append(((scalar * i) ** 2) / 2)
        else:
            out.append(abs(i) - 0.5 / (scalar ** 2))
    return torch.tensor(out)

sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = torch.arange(-2, 2, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = smooth_l1(x, scalar=s)
    d2l.plt.plot(x, y, l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-1}
#@tab jax
def smooth_l1(data, scalar):
    out = []
    for i in data:
        if abs(i) < 1 / (scalar ** 2):
            out.append(((scalar * i) ** 2) / 2)
        else:
            out.append(abs(i) - 0.5 / (scalar ** 2))
    return jnp.array(out)

sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = jnp.arange(-2, 2, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = smooth_l1(x, scalar=s)
    d2l.plt.plot(x, y, l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-1}
#@tab tensorflow
def smooth_l1(data, scalar):
    cond = tf.abs(data) < 1 / (scalar ** 2)
    quad = (scalar * data) ** 2 / 2
    lin = tf.abs(data) - 0.5 / (scalar ** 2)
    return tf.where(cond, quad, lin)

sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = tf.range(-2.0, 2.0, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = smooth_l1(x, scalar=s)
    d2l.plt.plot(x, y, l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

此外，实验里我们用交叉熵损失做类别预测：把真实类别 $j$ 的预测概率记为 $p_j$，交叉熵损失就是 $-\log p_j$。我们也可以使用焦点损失（focal loss） :cite:`Lin.Goyal.Girshick.ea.2017`：给定超参数 $\gamma > 0$ 和 $\alpha > 0$，这个损失定义为

$$ - \alpha (1-p_j)^{\gamma} \log p_j.$$

可以看到，增大 $\gamma$ 可以有效降低那些已经分得很好的样本（例如 $p_j > 0.5$）的相对损失，于是训练可以更专注于那些被分错的困难样本。

```{.python .input #ssd-exercises-2}
#@tab mxnet
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * mnp.log(x)

x = mnp.arange(0.01, 1, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x.asnumpy(), focal_loss(gamma, x).asnumpy(), l,
                     label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-2}
#@tab pytorch
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * torch.log(x)

x = torch.arange(0.01, 1, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x, focal_loss(gamma, x), l, label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-2}
#@tab jax
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * jnp.log(x)

x = jnp.arange(0.01, 1, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x, focal_loss(gamma, x), l, label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

```{.python .input #ssd-exercises-2}
#@tab tensorflow
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * tf.math.log(x)

x = tf.range(0.01, 1.0, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x, focal_loss(gamma, x), l, label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

2. 由于篇幅所限，本节省略了单发多框检测模型的一些实现细节。你能从下面几方面进一步改进这个模型吗？
    1. 当物体相对图像小得多的时候，模型可以把输入图像放得更大。
    1. 负类锚框通常数量极大。为了使类别分布更平衡，我们可以对负类锚框做下采样。
    1. 在损失函数里，给类别损失和偏移量损失指定不同的权重超参数。
    1. 用其他方法来评价目标检测模型，例如单发多框检测论文里的那些方法 :cite:`Liu.Anguelov.Erhan.ea.2016`。
1. 把 `d2l.multibox_target` 用到 `net` 返回的锚框上，以及 `train_iter` 的一个标签小批量上，并统计每张图像的正类（非背景）锚框个数。5444 个锚框里正类占多大比例？计算一个把每个锚框都标成背景的平凡模型的类别错误，并与训练之后打印的类别错误比较。这个比较对“用类别错误来衡量检测质量”说明了什么？
1. 正文表明，一个下采样块使每个输出单元有一个 $6 \times 6$ 的感受野。把这个计算推广到输入为 $256 \times 256$ 的 `TinySSD`，其中 `blk_0` 由三个下采样块组成。一个卷积核大小为 $k$、步幅为 $s$ 的层，把感受野扩大其输入的累积步幅 $j$ 的 $k-1$ 倍，并把 $j$ 乘以 $s$。对 `blk_0` 到 `blk_3` 的输出，计算以输入像素计的步幅 $j$，以及作用在它们之上的 $3 \times 3$ 预测层里一个单元的感受野。把每个感受野与该尺度上的锚框大小（`sizes` 的各项乘以 $256$）比较。在哪些尺度上，感受野小于它必须分类的最大锚框？为什么 `blk_4` 不需要这样的计算？
1. 训练循环省略了评价。`d2l.load_data_bananas` 还返回一个在 100 张验证图像上的迭代器，每张图像含有一根香蕉。对每张验证图像，在 `predict` 的输出里取置信度最高的框，并用 `d2l.box_iou` 计算它与真实框的交并比（intersection over union, IoU）。报告平均交并比，以及交并比至少为 0.5 的图像所占的比例，并把交并比最低的三张图像连同两个框一起画出来。这些失败有什么共同点？


:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/373)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1604)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1604)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1604)
:end_tab:

<!-- slides -->

::: {.slide title="单发检测（Single Shot Detection）"}
**单发多框检测器**（Single Shot MultiBox Detector）（Liu 等人，2016）是单阶段检测器的原型。一次前向传播就为每个尺度上的每个锚框产生类别得分和框偏移量；非极大值抑制留下那些幸存的框。

架构（architecture）是：一个 CNN 主干，然后是分辨率逐级降低的特征图*金字塔*。每一层有自己的一对一乘一式的头（head）——一个给出类别得分，一个给出框偏移量。所有层的预测被拼接起来。

![SSD = 基础网络 + 若干多尺度特征块；每个块有自己的锚框预测器。](../img/ssd.svg){width=68%}
:::

::: {.slide title="应对图像里不同大小的物体（Scaling to objects in images）"}
物体以不同的像素大小出现。SSD 通过同时从若干特征图做预测来处理这件事：

- 靠前的特征图：空间格子多，感受野小，锚框小；
- 更深的特征图：空间格子少，感受野大，锚框大。

模型并不把每一个候选区域都重新缩放。它在每个尺度上学分类头和偏移量头，再在非极大值抑制之前把所有锚框收成一个检测集合。
:::

::: {.slide title="类别头与框预测头（Class and box prediction heads）"}
对一张每个像素有 $a$ 个锚框、共 $q$ 个类别的特征图，类别头是一个输出通道为 $a(q+1)$ 的 3×3 卷积；框头的输出是 $4a$：

@ssd-class-prediction-layer
@ssd-class-prediction-layer-2

. . .

@ssd-bounding-box-prediction-layer
:::

::: {.slide title="跨尺度拼接（Concatenating across scales）"}
两层给出的预测形状不同：

@ssd-concatenating-predictions-for-multiple-scales-1
:::

::: {.slide title="跨尺度拼接（续）（Concatenating across scales (cont.)）"}
把每一层的预测展平，再拼成一个张量：

@ssd-concatenating-predictions-for-multiple-scales-2

. . .

@ssd-concatenating-predictions-for-multiple-scales-3
:::

::: {.slide title="下采样块（Downsampling block）" except="jax"}
在尺度之间把特征图的分辨率减半——两个 3×3 的卷积–批量归一化–ReLU 层，加上 2×2 最大池化：

@ssd-downsampling-block-1

. . .

@ssd-downsampling-block-2
:::

::: {.slide title="下采样块（Downsampling block）" only="jax"}
两个 3×3 的卷积–批量归一化–ReLU 层，加上 2×2 最大池化，把分辨率减半：

@-ssd-downsampling-block-1[1-13]
:::

::: {.slide title="下采样块（续）（Downsampling block (cont.)）" only="jax"}
前向传播先跑这些层，再做池化；形状检查显示出减半后的分辨率：

@-ssd-downsampling-block-1[15-19]

. . .

@ssd-downsampling-block-2
:::

::: {.slide title="基础网络（Base network）"}
一个小型 CNN，把输入图像降到第一个有用的分辨率：

@ssd-base-network-block
:::

::: {.slide title="五块金字塔（Five-block pyramid）"}
金字塔的每一层都把自己的特征图暴露出来，供锚框预测使用：

@ssd-the-complete-model-1
:::

::: {.slide title="五块金字塔（续）（Five-block pyramid (cont.)）"}
每个块的前向传播返回它的特征图、它的锚框，以及两组预测：

@ssd-the-complete-model-2
:::

::: {.slide title="逐层的尺度（Per-level scales）"}
更深的层用更大的锚框尺度（特征图小 → 感受野大 → 锚框大）：

- 五个特征层使用逐级变大的锚框；
- 每一层预测类别 logit 和框偏移量；
- 在计算损失或解码之前，各层的预测被拼接起来。

@!ssd-the-complete-model-3
:::

::: {.slide title="TinySSD 模型（TinySSD model）"}
完整的模型是一个特征金字塔，再加上每一层两个轻量的头：

$$
\text{image} \rightarrow
\{(\text{anchors}_\ell, \text{class}_\ell, \text{box}_\ell)\}_{\ell=1}^{5}.
$$

把整个类定义都放在一张幻灯片上，会把想法藏起来；重要的约定是输出形状和锚框的顺序。每个锚框都需要一个类别向量和一个四元的偏移量向量。
:::

::: {.slide title="TinySSD 的输出形状（TinySSD output shapes）"}
对一张 $256 \times 256$ 的图像，五张特征图产生 $(32^2 + 16^2 + 8^2 + 4^2 + 1) \times 4 = 5444$ 个锚框。只有一个前景类别时，应当看到：

- 锚框：`(batch, 5444, 4)`；
- 类别 logit：`(batch, 5444, 2)`，对应背景和香蕉；
- 偏移量：`(batch, 5444 * 4)`。

@!ssd-the-complete-model-5
:::

::: {.slide title="加载数据并初始化（Loading data + init）"}
@ssd-reading-the-dataset-and-initializing-the-model-1

. . .

@ssd-reading-the-dataset-and-initializing-the-model-2
:::

::: {.slide title="多任务损失（Multi-task loss）"}
两项损失：

- **分类**——类别得分上的交叉熵。
- **定位**——框偏移量上的 $L_1$，只在正类锚框上计算（其余的忽略）。

$$
\mathcal{L}
= \text{CE}(\hat{\mathbf{c}}, \mathbf{c})
+ \frac{1}{N_+}\sum_i m_i
  \lVert \hat{\mathbf{t}}_i - \mathbf{t}_i\rVert_1,
$$

其中只有与某个物体匹配上的锚框才有 $m_i=1$。
:::

::: {.slide title="多任务损失（续）（Multi-task loss (cont.)）"}
每个锚框的交叉熵，加上被掩码的 $L_1$ 偏移量损失，各自按样本取平均：

@ssd-defining-loss-and-evaluation-functions-1
:::

::: {.slide title="评价指标（Evaluation metrics）"}
要盯住的两个量：预测正确的类别个数，以及被掩码的偏移量绝对误差：

@ssd-defining-loss-and-evaluation-functions-2
:::

::: {.slide title="训练（Training）" except="jax,tensorflow"}
标准的随机梯度下降（stochastic gradient descent, SGD）循环，带两个评价指标：类别错误和框的平均绝对误差。

@-ssd-training-the-model
:::

::: {.slide title="训练：一步（Training: One Step）" only="jax"}
标准的 SGD 循环，带两个评价指标：类别错误和框的平均绝对误差。

@-ssd-training-the-model[1-21]
:::

::: {.slide title="训练：轮循环（Training: The Epoch Loop）" only="jax"}
@-ssd-training-the-model[23-]
:::

::: {.slide title="训练：一步（Training: One Step）" only="tensorflow"}
标准的 SGD 循环，带两个评价指标：类别错误和框的平均绝对误差。

@-ssd-training-the-model[1-32]
:::

::: {.slide title="训练：轮循环（Training: The Epoch Loop）" only="tensorflow"}
@-ssd-training-the-model[33-]
:::

::: {.slide title="训练（结果）（Training (result)）"}
把两条曲线放在一起读：类别错误被大量背景锚框主导，而框误差只计入匹配上的正类锚框。

@!ssd-training-the-model
:::

::: {.slide title="推理（Inference）"}
前向传播 → 锚框 + 类别得分 + 偏移量 → 把偏移量反过来 → 非极大值抑制 → 留下置信度高于阈值的框：

@ssd-prediction-1

. . .

@ssd-prediction-2
:::

::: {.slide title="检测香蕉（Detect bananas）"}
把置信度不低于 0.9 的全部预测画出来。值得注意的不是原始张量有多长，而是非极大值抑制是否为每根香蕉留下一个又紧又高置信度的框：

@-ssd-prediction-3
:::

::: {.slide title="检测香蕉（结果）（Detect bananas (result)）"}
@!ssd-prediction-3
:::

::: {.slide title="练习：平滑 L1 损失（Exercise: smooth L1 loss）" except="mxnet"}
::: {.cols .vc}
::: {.col}
平滑的 $L_1$ 在零附近是二次的，在那之外是线性的；$\sigma$ 设定这个二次区域的宽度：

@-ssd-exercises-1
:::

::: {.col .fig .narrow}
@!ssd-exercises-1
:::
:::
:::

::: {.slide title="练习：平滑 L1 损失（Exercise: smooth L1 loss）" only="mxnet"}
平滑的 $L_1$ 在零附近是二次的，在那之外是线性的；$\sigma$ 设定这个二次区域的宽度：

@ssd-exercises-1
:::

::: {.slide title="练习：焦点损失（Exercise: focal loss）"}
焦点损失 $-(1-p)^\gamma \log p$ 降低那些已经分得很好的样本的权重：

@ssd-exercises-2
:::

::: {.slide title="回顾（Recap）"}
- SSD = 基础 CNN + 多尺度特征金字塔 + 每一层的类别头与偏移量头。
- 一次前向传播得到全部锚框预测；最后做非极大值抑制。没有候选区域（region proposal）这一步。
- 损失 = 类别交叉熵 + 偏移量的 $L_1$，只加在正类锚框上。
- SSD 和 RetinaNet 是基于锚框的稠密单阶段检测器。YOLO 是相关的单阶段一族，而现代的无锚框（anchor-free）检测器去掉了显式的锚框，但仍在特征图上做稠密的分类和定位（localization）。
:::
