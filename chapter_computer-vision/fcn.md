# 全卷积网络（Fully Convolutional Networks）
:label:`sec_fcn`

如 :numref:`sec_semantic_segmentation` 所讨论的，语义分割（semantic segmentation）在像素（pixel）级别上对图像分类。全卷积网络（fully convolutional network, FCN）用一个卷积神经网络（convolutional neural network）把图像像素变换成像素类别 :cite:`Long.Shelhamer.Darrell.2015`。与我们先前在图像分类（image classification）或目标检测（object detection）里遇到的 CNN 不同，全卷积网络把中间特征图（feature map）的高和宽变回输入图像的高和宽：这是由 :numref:`sec_transposed_conv` 里介绍的转置卷积（transposed convolution）层实现的。结果是，分类输出与输入图像在像素级别上一一对应：任一输出像素的通道（channel）维，存放同一空间位置上那个输入像素的分类结果。

```{.python .input #fcn-fully-convolutional-networks}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fcn-fully-convolutional-networks}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fcn-fully-convolutional-networks}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #fcn-fully-convolutional-networks}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab mxnet
from mxnet import image
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab pytorch
import torchvision
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab jax
from PIL import Image
from d2l.nnx_resnet import ResNet50
```

```{.python .input #fcn-fully-convolutional-networks-1}
#@tab tensorflow
import keras
from PIL import Image
from safetensors.numpy import load_file
```

## 模型（Model）

这里我们描述全卷积网络模型（model）的基本设计。如 :numref:`fig_fcn` 所示，这个模型先用一个 CNN 提取图像特征（feature），再经由一个 $1\times 1$ 卷积层把通道数变换成类别（class）数，最后经由 :numref:`sec_transposed_conv` 里介绍的转置卷积，把特征图的高和宽变换成输入图像的高和宽。结果是，模型输出与输入图像的高和宽相同，其中输出通道含有同一空间位置上那个输入像素的预测类别。

![全卷积网络。](../img/fcn.svg)
:label:`fig_fcn`

下面，我们用一个在 ImageNet 数据集（dataset）上预训练（pretrained）的 ResNet 模型来提取图像特征，并把这个模型实例记为 `pretrained_net`。这个模型的最后几层包括一个全局平均池化（global average pooling）层和一个全连接层（fully connected layer）：全卷积网络里不需要它们。

```{.python .input #fcn-the-model-1}
#@tab mxnet
pretrained_net = gluon.model_zoo.vision.resnet18_v2(pretrained=True)
pretrained_net.features[-3:], pretrained_net.output
```

```{.python .input #fcn-the-model-1}
#@tab pytorch
pretrained_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
list(pretrained_net.children())[-3:]
```

```{.python .input #fcn-the-model-1}
#@tab jax
pretrained_net = ResNet50.from_pretrained()
dummy = jnp.ones((1, 320, 480, 3))
print('Feature extractor output shape:',
      pretrained_net.feature_map(dummy).shape)
```

```{.python .input #fcn-the-model-1}
#@tab tensorflow
# keras.applications ships no ResNet-18, so we build one as a Functional
# model and load ImageNet weights from the Hugging Face checkpoint
# microsoft/resnet-18. `hf` maps each checkpoint prefix to its (conv, bn).
hf = {}

def _conv_bn(x, prefix, num_channels, kernel_size, strides=1):
    # Pad k//2 on every side: 'same' pads only right and bottom when the
    # stride is 2 and the sizes are even
    if kernel_size > 1:
        x = keras.layers.ZeroPadding2D(kernel_size // 2)(x)
    conv = keras.layers.Conv2D(num_channels, kernel_size, strides=strides,
                               use_bias=False)
    # Running averages decay 0.9, epsilon 1e-5
    bn = keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
    hf[prefix] = (conv, bn)
    return bn(conv(x))

def _resnet_block(x, prefix, num_channels, strides=1, use_1x1conv=False):
    y = keras.layers.ReLU()(_conv_bn(x, prefix + '.layer.0', num_channels, 3,
                                     strides))
    y = _conv_bn(y, prefix + '.layer.1', num_channels, 3)
    if use_1x1conv:
        x = _conv_bn(x, prefix + '.shortcut', num_channels, 1, strides)
    return keras.layers.ReLU()(y + x)

inputs = keras.Input(shape=(None, None, 3))
x = _conv_bn(inputs, 'resnet.embedder.embedder', 64, 7, strides=2)
x = keras.layers.ReLU()(x)
x = keras.layers.ZeroPadding2D(1)(x)  # Zeros are safe after a ReLU
x = keras.layers.MaxPool2D(pool_size=3, strides=2)(x)
for i, (num_channels, strides) in enumerate(
        [(64, 1), (128, 2), (256, 2), (512, 2)]):
    stage = f'resnet.encoder.stages.{i}.layers'
    x = _resnet_block(x, f'{stage}.0', num_channels, strides,
                      use_1x1conv=strides > 1)
    x = _resnet_block(x, f'{stage}.1', num_channels)
features = x
pooled = keras.layers.GlobalAveragePooling2D()(features)
dense = keras.layers.Dense(1000)
pretrained_net = keras.Model(inputs=inputs, outputs=dense(pooled))

weights = load_file(d2l.download(
    'https://huggingface.co/microsoft/resnet-18/resolve/'
    '65a5785d9156231087c481e0c7dd33a5ff6f7e3e/model.safetensors',
    '../data/resnet-18', 'd905ba97ebcd156c13e528cd1731bd23406979e3'))
for prefix, (conv, bn) in hf.items():
    # Checkpoint kernels are (out, in, h, w); Keras expects (h, w, in, out)
    conv.set_weights([weights[f'{prefix}.convolution.weight'].transpose(
        2, 3, 1, 0)])
    bn.set_weights([weights[f'{prefix}.normalization.{name}'] for name in
                    ('weight', 'bias', 'running_mean', 'running_var')])
dense.set_weights([weights['classifier.1.weight'].T,
                   weights['classifier.1.bias']])
# Show the last few layers
pretrained_net.layers[-3:]
```

接下来，我们创建全卷积网络的实例 `net`。它复制 ResNet 里所有预训练的卷积层，但不包括最靠近输出的最后那个全局平均池化层和全连接层。

```{.python .input #fcn-the-model-2}
#@tab mxnet
net = nn.HybridSequential()
for layer in pretrained_net.features[:-2]:
    net.add(layer)
```

```{.python .input #fcn-the-model-2}
#@tab pytorch
net = nn.Sequential(*list(pretrained_net.children())[:-2])
```

```{.python .input #fcn-the-model-2}
#@tab jax
# `feature_map` omits the global average pooling and classification head.
```

```{.python .input #fcn-the-model-2}
#@tab tensorflow
# Build the FCN feature extractor: all layers up to (but not including)
# the global average pooling and dense head — i.e., the full conv body.
# The last conv-block output (`features`) is the 1/32-resolution feature
# map; we use it as the new model output, dropping GAP + Dense.
net = keras.Model(inputs=pretrained_net.input, outputs=features)
```

给定一个高和宽分别为 320 和 480 的输入，`net` 的前向传播（forward propagation）把输入的高和宽缩小到原来的 1/32，也就是 10 和 15。

```{.python .input #fcn-the-model-3}
#@tab mxnet
X = mnp.random.uniform(size=(1, 3, 320, 480))
net(X).shape
```

```{.python .input #fcn-the-model-3}
#@tab pytorch
X = torch.rand(size=(1, 3, 320, 480))
net(X).shape
```

```{.python .input #fcn-the-model-3}
#@tab jax
X = jnp.ones((1, 320, 480, 3))
pretrained_net.feature_map(X).shape
```

```{.python .input #fcn-the-model-3}
#@tab tensorflow
X = tf.random.uniform(shape=(1, 320, 480, 3))
net(X).shape
```

接下来，我们用一个 $1\times 1$ 卷积层，把输出通道数变换成 Pascal VOC2012 数据集的类别数（21）。最后，我们需要把特征图的高和宽放大 32 倍，使它们变回输入图像的高和宽。回忆 :numref:`sec_padding` 里如何计算卷积层的输出形状（shape）。由于 $(320-64+16\times2+32)/32=10$ 且 $(480-64+16\times2+32)/32=15$，我们构造一个步幅（stride）为 $32$ 的转置卷积层，把卷积核（kernel）的高和宽设为 $64$，把填充（padding）设为 $16$。一般地，可以看到，对步幅 $s$、填充 $s/2$（假设 $s/2$ 是整数）、卷积核的高和宽为 $2s$，转置卷积会把输入的高和宽放大 $s$ 倍。

:begin_tab:`jax`
这里 `nnx.ConvTranspose` 接受的是 `padding='SAME'`，而不是填充 $16$；它使输出的高和宽恰好是输入的 $32$ 倍。
:end_tab:

:begin_tab:`tensorflow`
这里 Keras 的 `Conv2DTranspose` 接受的是 `padding='same'`，而不是填充 $16$；它使输出的高和宽恰好是输入的 $32$ 倍。
:end_tab:

```{.python .input #fcn-the-model-4}
#@tab mxnet
num_classes = 21
net.add(nn.Conv2D(num_classes, kernel_size=1),
        nn.Conv2DTranspose(
            num_classes, kernel_size=64, padding=16, strides=32))
```

```{.python .input #fcn-the-model-4}
#@tab pytorch
num_classes = 21
net.add_module('final_conv', nn.Conv2d(512, num_classes, kernel_size=1))
net.add_module('transpose_conv', nn.ConvTranspose2d(num_classes, num_classes,
                                    kernel_size=64, padding=16, stride=32))
```

```{.python .input #fcn-the-model-4}
#@tab jax
num_classes = 21

class FCN(nnx.Module):
    """Fully Convolutional Network for semantic segmentation."""
    def __init__(self, backbone, num_classes, *, rngs):
        self.backbone = backbone
        self.classifier = nnx.Conv(2048, num_classes, (1, 1), rngs=rngs)
        self.upsample = nnx.ConvTranspose(
            num_classes, num_classes, (64, 64), strides=32, padding='SAME',
            use_bias=False, rngs=rngs)

    def __call__(self, X):
        X = self.backbone.feature_map(X)
        return self.upsample(self.classifier(X))

net = FCN(pretrained_net, num_classes, rngs=nnx.Rngs(0))
print('FCN output shape:',
      net(jnp.ones((1, 320, 480, 3))).shape)
```

```{.python .input #fcn-the-model-4}
#@tab tensorflow
num_classes = 21
# 1x1 conv to reduce channels to num_classes
final_conv = keras.layers.Conv2D(num_classes, kernel_size=1,
                                 kernel_initializer='glorot_uniform')
# Transposed conv: stride=32, kernel=64, padding='same' upsamples 32x
# (for input height/width divisible by 32, output equals input spatial size)
transpose_conv = keras.layers.Conv2DTranspose(
    num_classes, kernel_size=64, strides=32, padding='same', use_bias=False)

inputs = net.input
x = net.output
x = final_conv(x)
x = transpose_conv(x)
fcn_net = keras.Model(inputs=inputs, outputs=x)
print('FCN output shape:', fcn_net(tf.random.uniform((1, 320, 480, 3))).shape)
```

## 初始化转置卷积层（Initializing Transposed Convolutional Layers）

我们已经知道，转置卷积层可以增大特征图的高和宽。在图像处理里，我们可能需要放大一幅图像，也就是*上采样*（upsampling）。*双线性插值*（bilinear interpolation）是常用的上采样技术之一。它也常被用来初始化转置卷积层。

为了说明双线性插值，设给定一幅输入图像，我们想计算上采样后的输出图像的每个像素。为了计算输出图像在坐标 $(x, y)$ 处的像素，先把 $(x, y)$ 映射到输入图像上的坐标 $(x', y')$，例如按照输入尺寸与输出尺寸之比。注意，映射得到的 $x'$ 和 $y'$ 是实数。然后，在输入图像上找出最接近坐标 $(x', y')$ 的四个像素。最后，输出图像在坐标 $(x, y)$ 处的像素，根据输入图像上这四个最近的像素、以及它们到 $(x', y')$ 的相对距离来计算。

双线性插值的上采样，可以由转置卷积层来实现，其卷积核由下面的函数 `bilinear_kernel` 构造。由于篇幅所限，下面我们只给出函数 `bilinear_kernel` 的实现，而不讨论它的算法设计。

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab mxnet
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (mnp.arange(kernel_size).reshape(-1, 1),
          mnp.arange(kernel_size).reshape(1, -1))
    filt = (1 - mnp.abs(og[0] - center) / factor) * \
           (1 - mnp.abs(og[1] - center) / factor)
    weight = mnp.zeros((in_channels, out_channels, kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return mnp.array(weight)
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab pytorch
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1),
          torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * \
           (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels,
                          kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab jax
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (np.arange(kernel_size).reshape(-1, 1),
          np.arange(kernel_size).reshape(1, -1))
    filt = (1 - np.abs(og[0] - center) / factor) * \
           (1 - np.abs(og[1] - center) / factor)
    # Flax uses HWIO format for ConvTranspose kernels
    weight = np.zeros((kernel_size, kernel_size, in_channels, out_channels))
    for i in range(min(in_channels, out_channels)):
        weight[:, :, i, i] = filt
    return jnp.array(weight)
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-1}
#@tab tensorflow
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (np.arange(kernel_size).reshape(-1, 1),
          np.arange(kernel_size).reshape(1, -1))
    filt = (1 - np.abs(og[0] - center) / factor) * \
           (1 - np.abs(og[1] - center) / factor)
    # Keras Conv2DTranspose uses HWIO kernel format (height, width, out, in)
    weight = np.zeros((kernel_size, kernel_size, out_channels, in_channels),
                      dtype=np.float32)
    for i in range(min(in_channels, out_channels)):
        weight[:, :, i, i] = filt
    return weight
```

让我们试验由转置卷积层实现的双线性插值上采样。我们构造一个把高和宽都加倍的转置卷积层，并用函数 `bilinear_kernel` 初始化它的卷积核。

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab mxnet
conv_trans = nn.Conv2DTranspose(3, kernel_size=4, padding=1, strides=2)
conv_trans.initialize(init.Constant(bilinear_kernel(3, 3, 4)))
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab pytorch
conv_trans = nn.ConvTranspose2d(3, 3, kernel_size=4, padding=1, stride=2,
                                bias=False)
with torch.no_grad():
    conv_trans.weight.copy_(bilinear_kernel(3, 3, 4));
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab jax
class BilinearConvTranspose(nnx.Module):
    """A transposed conv layer initialized with bilinear interpolation."""
    def __init__(self, channels, kernel_size, strides, *, rngs):
        self.layer = nnx.ConvTranspose(
            channels, channels, (kernel_size, kernel_size), strides=strides,
            padding='SAME', use_bias=False, rngs=rngs)
        self.layer.kernel[...] = bilinear_kernel(
            channels, channels, kernel_size)

    def __call__(self, X):
        return self.layer(X)

conv_trans = BilinearConvTranspose(3, 4, (2, 2), rngs=nnx.Rngs(0))
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-2}
#@tab tensorflow
# Build a transposed conv layer with bilinear initialization to double H and W
bilinear_w = bilinear_kernel(3, 3, 4)
conv_trans = keras.layers.Conv2DTranspose(
    3, kernel_size=4, strides=2, padding='same', use_bias=False,
    kernel_initializer=tf.constant_initializer(bilinear_w))
# Build the layer by passing a dummy input
_ = conv_trans(tf.zeros((1, 1, 1, 3)))
```

读取图像 `X`，并把上采样的输出赋给 `Y`。

:begin_tab:`mxnet`
为了打印图像，我们需要调整通道维的位置。
:end_tab:

:begin_tab:`pytorch`
为了打印图像，我们需要调整通道维的位置。
:end_tab:

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab mxnet
img = image.imread('../img/catdog.jpg')
X = mnp.expand_dims(img.astype('float32').transpose(2, 0, 1), axis=0) / 255
Y = conv_trans(X)
out_img = Y[0].transpose(1, 2, 0)
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab pytorch
img = torchvision.transforms.ToTensor()(d2l.Image.open('../img/catdog.jpg'))
X = img.unsqueeze(0)
Y = conv_trans(X)
out_img = Y[0].permute(1, 2, 0).detach()
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab jax
img = np.array(Image.open('../img/catdog.jpg')).astype(np.float32) / 255
X = jnp.expand_dims(jnp.array(img), axis=0)  # NHWC
Y = conv_trans(X)
out_img = np.array(Y[0])
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-3}
#@tab tensorflow
img = np.array(Image.open('../img/catdog.jpg')).astype(np.float32) / 255
X = tf.expand_dims(tf.constant(img), axis=0)  # NHWC
Y = conv_trans(X)
out_img = Y[0].numpy()
```

可以看到，转置卷积层把图像的高和宽都放大了一倍。除了坐标的尺度不同，用双线性插值放大的图像与 :numref:`sec_bbox` 里打印的原始图像看起来一样。

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab mxnet
d2l.set_figsize()
print('input image shape:', img.shape)
d2l.plt.imshow(img.asnumpy());
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img.asnumpy());
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab pytorch
d2l.set_figsize()
print('input image shape:', img.permute(1, 2, 0).shape)
d2l.plt.imshow(img.permute(1, 2, 0));
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img);
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab jax
d2l.set_figsize()
print('input image shape:', img.shape)
d2l.plt.imshow(img);
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img);
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-4}
#@tab tensorflow
d2l.set_figsize()
print('input image shape:', img.shape)
d2l.plt.imshow(img);
print('output image shape:', out_img.shape)
d2l.plt.imshow(np.clip(out_img, 0, 1));
```

在全卷积网络里，我们用双线性插值的上采样来初始化转置卷积层。对 $1\times 1$ 卷积层，我们使用 Xavier 初始化（Xavier initialization）。

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab mxnet
W = bilinear_kernel(num_classes, num_classes, 64)
net[-1].initialize(init.Constant(W))
net[-2].initialize(init=init.Xavier())
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab pytorch
W = bilinear_kernel(num_classes, num_classes, 64)
net.transpose_conv.weight.data.copy_(W);
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab jax
# Initialize the FCN with bilinear weights for the transposed conv layer
# and Xavier initialization for the 1x1 conv layer
W = bilinear_kernel(num_classes, num_classes, 64)
net.upsample.kernel[...] = W
```

```{.python .input #fcn-initializing-transposed-convolutional-layers-5}
#@tab tensorflow
# Initialize the transpose conv kernel with bilinear upsampling weights.
# The 1x1 conv was already initialized with Glorot (Xavier) uniform above.
W = bilinear_kernel(num_classes, num_classes, 64)
# Find the Conv2DTranspose layer in fcn_net and set its weights
for layer in fcn_net.layers:
    if isinstance(layer, keras.layers.Conv2DTranspose):
        layer.set_weights([W])
        break
```

## 读取数据集（Reading the Dataset）

我们读取 :numref:`sec_semantic_segmentation` 里介绍的语义分割数据集。随机裁剪的输出图像形状指定为 $320\times 480$：高和宽都能被 $32$ 整除。

```{.python .input #fcn-reading-the-dataset}
#@tab mxnet,pytorch,tensorflow
batch_size, crop_size = 32, (320, 480)
train_iter, test_iter = d2l.load_data_voc(batch_size, crop_size)
```

```{.python .input #fcn-reading-the-dataset}
#@tab jax
# The NNX ResNet-50 is deeper than the ResNet-18 used in the PyTorch tab, so
# use a smaller minibatch while keeping the same crops and number of epochs.
batch_size, crop_size = 4, (320, 480)
train_iter, test_iter = d2l.load_data_voc(batch_size, crop_size)
```

## 训练（Training）

现在可以训练我们构造的全卷积网络。这里的损失函数（loss function）和准确率（accuracy）计算，与前面几章图像分类里的并没有本质差别。因为我们用转置卷积层的输出通道来预测每个像素的类别，损失计算里要指定通道这一维。此外，准确率是根据所有像素的预测类别是否正确来计算的。

```{.python .input #fcn-training}
#@tab mxnet
num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
loss = gluon.loss.SoftmaxCrossEntropyLoss(axis=1)
net.reset_device(devices)
trainer = gluon.Trainer(net.collect_params(), 'sgd',
                        {'learning_rate': lr, 'wd': wd})
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #fcn-training}
#@tab pytorch
def loss(inputs, targets):
    return F.cross_entropy(inputs, targets, reduction='none').mean(1).mean(1)

num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
trainer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=wd)
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #fcn-training}
#@tab jax
num_epochs, lr, wd = 5, 0.001, 1e-3
def parameter_labels(params):
    return jax.tree_util.tree_map_with_path(
        lambda path, _: ('head' if any(
            getattr(p, 'key', None) in ('classifier', 'upsample')
            for p in path) else 'backbone'), params)

optimizer = nnx.Optimizer(
    net, optax.multi_transform(
        {'head': optax.chain(optax.add_decayed_weights(wd),
                             optax.sgd(lr * 10)),
         'backbone': optax.chain(optax.add_decayed_weights(wd),
                                 optax.sgd(lr))},
        parameter_labels),
    wrt=nnx.Param)
eval_net = nnx.view(net, use_running_average=True, raise_if_not_found=False)

@nnx.jit
def train_step(model, optimizer, X, Y):
    def loss_fn(model):
        logits = model(X)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, Y)
        return loss.mean(), logits
    (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    correct = (jnp.argmax(logits, axis=-1) == Y).sum()
    return loss, correct

@nnx.jit
def eval_step(model, X, Y):
    logits = model(X)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, Y)
    correct = (jnp.argmax(logits, axis=-1) == Y).sum()
    return losses.sum(), correct

for epoch in range(num_epochs):
    loss_terms, correct_terms, num_pixels = [], [], 0
    for X, Y in train_iter:
        X = jnp.transpose(jnp.array(X), (0, 2, 3, 1))
        Y = jnp.array(Y)
        loss, correct = train_step(net, optimizer, X, Y)
        loss_terms.append(loss * Y.size)
        correct_terms.append(correct)
        num_pixels += Y.size
    val_loss_terms, val_correct_terms, val_pixels = [], [], 0
    for X, Y in test_iter:
        X = jnp.transpose(jnp.array(X), (0, 2, 3, 1))
        Y = jnp.array(Y)
        val_loss, val_correct = eval_step(eval_net, X, Y)
        val_loss_terms.append(val_loss)
        val_correct_terms.append(val_correct)
        val_pixels += Y.size
    loss_sum = float(jnp.stack(loss_terms).sum())
    correct = int(jnp.stack(correct_terms).sum())
    val_loss_sum = float(jnp.stack(val_loss_terms).sum())
    val_correct = int(jnp.stack(val_correct_terms).sum())
    print(f'epoch {epoch + 1}, loss {loss_sum / num_pixels:.3f}, '
          f'pixel acc {correct / num_pixels:.3f}, '
          f'val loss {val_loss_sum / val_pixels:.3f}, '
          f'val pixel acc {val_correct / val_pixels:.3f}')
```

```{.python .input #fcn-training}
#@tab tensorflow
# Each image's loss is the mean of its per-pixel cross-entropies, and an SGD
# step follows the gradient of the minibatch SUM of these image losses. Keras
# therefore logs `loss` per minibatch; the per-pixel cross-entropy is
# reported as a metric. The whole network (backbone + head) is fine-tuned.
class PixelLoss(keras.losses.Loss):
    def call(self, y, logits):
        return tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(
            y, logits, from_logits=True), axis=(1, 2))

num_epochs, lr, wd = 5, 0.001, 1e-3
fcn_net.compile(
    optimizer=keras.optimizers.SGD(learning_rate=lr, weight_decay=wd),
    loss=PixelLoss(reduction='sum'),
    metrics=['accuracy', keras.metrics.SparseCategoricalCrossentropy(
        name='pixel_ce', from_logits=True)],
    # Keras may otherwise select XLA automatically. For this unusually large
    # transposed convolution, XLA's cuDNN autotuning can take tens of minutes
    # before the first training step and offers no benefit to this example.
    jit_compile=False)
fcn_net.fit(train_iter, epochs=num_epochs, validation_data=test_iter,
            verbose=2)
```

## 预测（Prediction）

预测时，我们需要对输入图像的每个通道做标准化（standardization），并把图像变换成 CNN 所要求的四维输入格式。

```{.python .input #fcn-prediction-1}
#@tab mxnet
def predict(img):
    X = test_iter._dataset.normalize_image(img)
    X = mnp.expand_dims(X.transpose(2, 0, 1), axis=0)
    pred = net(X.to_device(devices[0])).argmax(axis=1)
    return pred.reshape(pred.shape[1], pred.shape[2])
```

```{.python .input #fcn-prediction-1}
#@tab pytorch
def predict(img):
    net.eval()
    X = test_iter.dataset.normalize_image(img).unsqueeze(0)
    with torch.no_grad():
        pred = net(X.to(devices[0])).argmax(dim=1)
    return pred.reshape(pred.shape[1], pred.shape[2])
```

```{.python .input #fcn-prediction-1}
#@tab jax
def predict(img):
    rgb_mean = np.array([0.485, 0.456, 0.406])
    rgb_std = np.array([0.229, 0.224, 0.225])
    X = (img.astype(np.float32) / 255 - rgb_mean) / rgb_std
    X = jnp.expand_dims(jnp.array(X), axis=0)  # NHWC
    pred = nnx.view(net, use_running_average=True,
                    raise_if_not_found=False)(X)
    return jnp.argmax(pred, axis=-1).reshape(pred.shape[1], pred.shape[2])
```

```{.python .input #fcn-prediction-1}
#@tab tensorflow
def predict(img):
    rgb_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    rgb_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    X = (img.astype(np.float32) / 255 - rgb_mean) / rgb_std
    X = tf.expand_dims(tf.constant(X), axis=0)  # NHWC
    pred = fcn_net(X, training=False)  # (1, H, W, num_classes)
    return tf.reshape(tf.argmax(pred, axis=-1), pred.shape[1:3])
```

为了把每个像素的预测类别可视化，我们把预测类别映射回它在数据集里的标签（label）颜色。

```{.python .input #fcn-prediction-2}
#@tab mxnet
def label2image(pred):
    colormap = mnp.array(d2l.VOC_COLORMAP, device=devices[0], dtype='uint8')
    X = pred.astype('int32')
    return colormap[X, :]
```

```{.python .input #fcn-prediction-2}
#@tab pytorch
def label2image(pred):
    colormap = torch.tensor(d2l.VOC_COLORMAP, device=devices[0])
    X = pred.long()
    return colormap[X, :]
```

```{.python .input #fcn-prediction-2}
#@tab jax
def label2image(pred):
    colormap = jnp.array(d2l.VOC_COLORMAP, dtype=jnp.uint8)
    X = pred.astype(jnp.int32)
    return colormap[X, :]
```

```{.python .input #fcn-prediction-2}
#@tab tensorflow
def label2image(pred):
    colormap = tf.constant(d2l.VOC_COLORMAP, dtype=tf.uint8)
    X = tf.cast(pred, tf.int32)
    return tf.gather(colormap, X)
```

测试数据集里的图像大小和形状各不相同。由于模型使用步幅为 32 的转置卷积层，当输入图像的高或宽不能被 32 整除时，转置卷积层的输出高或宽就会偏离输入图像的形状。为了处理这个问题，我们可以在图像里裁剪出多个高和宽都是 32 的整数倍的矩形区域，并分别对这些区域里的像素做前向传播。注意，这些矩形区域的并集需要完全覆盖输入图像。当一个像素被多个矩形区域覆盖时，可以把这些区域里对这同一个像素的转置卷积输出取平均，再送入 softmax 运算来预测类别。

为简单起见，我们只读取几张较大的测试图像，并从图像的左上角起裁剪一块 $320\times480$ 的区域来做预测。对这些测试图像，我们逐行打印它们的裁剪区域、预测结果和真实（ground truth）。

```{.python .input #fcn-prediction-3}
#@tab mxnet
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 480, 320)
    X = image.fixed_crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X, pred, image.fixed_crop(test_labels[i], *crop_rect)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```{.python .input #fcn-prediction-3}
#@tab pytorch
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 320, 480)
    X = torchvision.transforms.functional.crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X.permute(1,2,0), pred.cpu(),
             torchvision.transforms.functional.crop(
                 test_labels[i], *crop_rect).permute(1,2,0)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```{.python .input #fcn-prediction-3}
#@tab jax
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    # Crop HWC arrays: top=0, left=0, height=320, width=480
    X = test_images[i][:320, :480, :]
    pred = label2image(predict(X))
    label_crop = test_labels[i][:320, :480, :]
    imgs += [X, np.array(pred), label_crop]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```{.python .input #fcn-prediction-3}
#@tab tensorflow
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    # Crop HWC arrays: top=0, left=0, height=320, width=480
    X = test_images[i][:320, :480, :]
    pred = label2image(predict(X))
    label_crop = test_labels[i][:320, :480, :]
    imgs += [X, pred.numpy(), label_crop]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

## 小结

* 全卷积网络先用一个 CNN 提取图像特征，再经由一个 $1\times 1$ 卷积层把通道数变换成类别数，最后经由转置卷积把特征图的高和宽变换成输入图像的高和宽。
* 在全卷积网络里，我们可以用双线性插值的上采样来初始化转置卷积层。


## 练习

1. 如果我们在实验里对转置卷积层使用 Xavier 初始化，结果会怎样变化？
1. 正文使用了 `bilinear_kernel` 而没有推导它。对 `bilinear_kernel(1, 1, 4)` 把它算出来，这是层 `conv_trans` 的卷积核，该层步幅为 2，输出是输入的两倍大小。
    1. 证明这个 $4\times 4$ 的卷积核是一个向量与自身的外积，并给出这个向量。
    1. 在一维情形下，对输入 $(a, b, c)$ 计算这个转置卷积的六个输出。证明四个内部输出是输入在相邻输入像素之间 $1/4$ 处和 $3/4$ 处的线性插值，并找出第一个和最后一个输出与相邻输入像素相差的那个因子。
    1. 预测二维输出的左上角像素与输入的左上角像素之比，并通过对本节的猫狗图像应用 `conv_trans`，在三个颜色通道上分别检验它。
1. 你能通过调节超参数（hyperparameter）进一步提高模型的准确率吗？
1. 预测测试图像里所有像素的类别。
1. 像素准确率被背景类别主导。对训练好的网络，在 `test_iter` 的测试裁剪上计算每一个类别的交并比（intersection over union, IoU）：既被预测又被标注为类别 $c$ 的像素个数，除以被预测或被标注为类别 $c$ 的像素个数，两个计数都在整个测试集上累加。在测试像素准确率旁边报告 21 个类别上的平均交并比，列出交并比最低的五个类别，并描述这些类别有什么共同点。
1. 原始的全卷积网络论文也使用了一些中间 CNN 层的输出 :cite:`Long.Shelhamer.Darrell.2015`。试着实现这个想法。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/377)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1582)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1582)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1582)
:end_tab:

<!-- slides -->

::: {.slide title="全卷积网络（Fully Convolutional Networks）"}
**全卷积网络**（Long、Shelhamer、Darrell，2015）是通向逐像素预测的最简单路径：

1. 从一个预训练的分类 CNN（ResNet）开始。
2. 去掉全局平均池化，以及最后的全连接层。
3. 换成一个映射到 `num_classes` 的 1×1 卷积。
4. 经由转置卷积上采样回输入分辨率。

任何地方都没有全连接层——对任意输入大小都能工作，并在输入分辨率上输出一张类别得分图。
:::

::: {.slide title="架构（Architecture）"}
![FCN：预训练的 CNN 主体 + 1×1 卷积 → 类别得分 → 转置卷积来上采样。](../img/fcn.svg){width=82%}
:::

::: {.slide title="准备（Setup）"}
@fcn-fully-convolutional-networks
:::

::: {.slide title="预训练的骨干网络（Pretrained backbone）" except="pytorch,tensorflow"}
在 ImageNet 上预训练的 ResNet-18。丢掉头（head）（平均池化加全连接层）；保留产生 $\frac{H}{32} \times \frac{W}{32}$ 特征图的卷积主体：

@fcn-the-model-1
:::

::: {.slide title="预训练的骨干网络（Pretrained backbone）" only="pytorch"}
在 ImageNet 上预训练的 ResNet-18。丢掉头（平均池化加全连接层）；保留产生 $\frac{H}{32} \times \frac{W}{32}$ 特征图的卷积主体：

@-fcn-the-model-1

最后三个子模块是最后的残差（residual）阶段 `layer4`、全局平均池化，以及 1000 类的 `fc` 层；FCN 丢掉最后两个。
:::

::: {.slide title="预训练的骨干网络（Pretrained backbone）" only="tensorflow"}
在 ImageNet 上预训练的 ResNet-18。丢掉头（平均池化加全连接层）；保留产生 $\frac{H}{32} \times \frac{W}{32}$ 特征图的卷积主体：

@-fcn-the-model-1[1-16]
:::

::: {.slide title="预训练的骨干网络：ResNet-18 的主体（Pretrained backbone: ResNet-18 body）" only="tensorflow"}
@-fcn-the-model-1[18-24]

@-fcn-the-model-1[26-37]
:::

::: {.slide title="预训练的骨干网络：头与权重（Pretrained backbone: head and weights）" only="tensorflow"}
@fcn-the-model-1[38-]
:::

::: {.slide title="搭建 FCN（Building the FCN）"}
去掉分类器的头之后，骨干网络（backbone）产生一张低分辨率的特征图。新的 FCN 头必须在把通道改成类别 logit 的同时，恢复原来的空间分辨率。

@fcn-the-model-2

. . .

@fcn-the-model-3
:::

::: {.slide title="类别头与上采样头（The class & upsampling head）"}
一个 $1 \times 1$ 卷积把特征映射到 21 个 VOC 类别；然后一个转置卷积按 32 倍上采样到输入分辨率：

@fcn-the-model-4
:::

::: {.slide title="转置卷积的双线性初始化（Bilinear init for transposed conv）"}
一个随机初始化的 32 倍上采样器很难训练。把它初始化成双线性插值——一个合理的起点，再从那里微调（fine-tuning）：

@fcn-initializing-transposed-convolutional-layers-1
:::

::: {.slide title="上采样的健全性检查（Upsampling sanity check）"}
把初始化好的转置卷积作用到一幅图像上。输出应当更大，但看起来相似，因为卷积核一开始是双线性插值，而不是随机噪声：

@fcn-initializing-transposed-convolutional-layers-2

. . .

@fcn-initializing-transposed-convolutional-layers-3
:::

::: {.slide title="双线性初始化（续）（Bilinear init (cont.)）"}
打印出的形状应当确认空间上的放大：

@fcn-initializing-transposed-convolutional-layers-4
:::

::: {.slide title="FCN 头的双线性初始化（Bilinear init of the FCN head）"}
同一个双线性卷积核用来初始化 FCN 最后的上采样层：

@fcn-initializing-transposed-convolutional-layers-5
:::

::: {.slide title="加载数据（Loading data）"}
@fcn-reading-the-dataset
:::

::: {.slide title="训练（Training）" except="jax"}
像素级的交叉熵（cross-entropy），对每一个输出像素取平均：

@-fcn-training
:::

::: {.slide title="训练：优化器与一步（Training: Optimizer and Step）" only="jax"}
像素级的交叉熵，对每一个输出像素取平均：

@-fcn-training[1-27]
:::

::: {.slide title="训练：轮循环（Training: The Epoch Loop）" only="jax"}
@-fcn-training[29-]
:::

::: {.slide title="训练（结果）（Training (result)）"}
常用的做法：冻结骨干网络，只训练新的头——几个轮（epoch）就能得到还不错的结果：

@!fcn-training
:::

::: {.slide title="预测（Predict）"}
在测试图像上运行网络，沿类别维取 argmax，再把类别索引映射回 RGB：

@fcn-prediction-1
:::

::: {.slide title="把分割掩码画出来（Visualize segmentation masks）"}
输出的网格是图像、预测、真实。边界会比较粗：这个朴素的 FCN 从一张下采样了 32 倍的特征图上采样回来，而且没有跳跃连接（skip connection）。

@fcn-prediction-2

. . .

@-fcn-prediction-3
:::

::: {.slide title="把分割掩码画出来（结果）（Visualize segmentation masks (result)）"}
@!fcn-prediction-3
:::

::: {.slide title="回顾（Recap）"}
- FCN = 预训练的分类 CNN + 1×1 卷积 + 转置卷积上采样器。
- 全部由卷积组成，于是输入大小无关紧要。
- 用双线性插值初始化的转置卷积是一个能用的起点；再从那里微调。
- 这是 U-Net（跳跃连接弥补模糊）、DeepLab（空洞卷积（dilated convolution）避免沉重的上采样）以及现代分割网络背后的蓝图。
:::
