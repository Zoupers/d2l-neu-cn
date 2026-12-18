# 神经风格迁移（Neural Style Transfer）
:label:`sec_neural_style`

如果你是摄影爱好者，大概熟悉滤镜。它可以改变照片的色彩风格，让风景照片更锐利，或让人像照片的皮肤更白。然而，一个滤镜通常只改变照片的一个方面。要把一种理想的风格用到一张照片上，你大概需要尝试许多不同的滤镜组合。这个过程复杂得像在调节一个模型（model）的超参数（hyperparameter）。

本节里，我们将利用 CNN 的逐层表征（layerwise representation），自动把一幅图像的风格用到另一幅图像上，也就是*风格迁移*（style transfer） :cite:`Gatys.Ecker.Bethge.2016`。这个任务需要两幅输入图像：一幅是*内容图像*（content image），另一幅是*风格图像*（style image）。我们将用神经网络（neural network）修改内容图像，使它在风格上接近风格图像。例如，:numref:`fig_style_transfer` 里的内容图像是我们在西雅图郊区的雷尼尔山国家公园拍摄的一张风景照片，而风格图像是一幅以秋天的橡树为主题的油画。在输出的合成图像（synthesized image）里，用上了风格图像的油画笔触，色彩更加鲜明，同时又保留了内容图像里物体的主要形状。

![给定内容图像和风格图像，风格迁移输出一幅合成图像。](../img/style-transfer.svg)
:label:`fig_style_transfer`

## 方法（Method）

:numref:`fig_style_transfer_model` 用一个简化的例子说明基于 CNN 的风格迁移方法。首先，我们初始化合成图像，例如初始化成内容图像。这幅合成图像是风格迁移过程中唯一需要更新的变量，也就是训练期间要更新的模型参数（parameter）。然后我们选择一个预训练（pretrained）的 CNN 来提取图像特征（feature），并在训练期间冻结（freeze）它的模型参数。这个深度 CNN 用多个层来为图像提取层次化的特征。我们可以选择其中一些层的输出作为内容特征或风格特征。以 :numref:`fig_style_transfer_model` 为例。这里的预训练神经网络有 3 个卷积层（convolutional layer），其中第二层输出内容特征，第一层和第三层输出风格特征。

![基于 CNN 的风格迁移过程。实线表示前向传播（forward propagation）的方向，点线表示反向传播（backward propagation）的方向。](../img/neural-style.svg)
:label:`fig_style_transfer_model`

接下来，我们通过前向传播（实线箭头的方向）计算风格迁移的损失函数（loss function），并通过反向传播（虚线箭头的方向）更新模型参数（也就是要输出的合成图像）。风格迁移里常用的损失函数由三部分组成：（i）*内容损失*（content loss）使合成图像与内容图像在内容特征上接近；（ii）*风格损失*（style loss）使合成图像与风格图像在风格特征上接近；（iii）*全变分损失*（total variation loss）有助于减少合成图像里的噪声（noise）。最后，当模型训练结束时，我们输出风格迁移的模型参数，以生成最终的合成图像。

下面，我们将通过一个具体的实验来说明风格迁移的技术细节。

## 读取内容图像与风格图像（Reading the Content and Style Images）

首先，我们读取内容图像和风格图像。从它们打印出的坐标轴可以看出，这些图像的大小不同。

```{.python .input #neural-style-setup}
#@tab tensorflow
# Cap cuDNN's convolution workspace. At 300x450 the default algorithm picker
# reserves ~9 GiB for a single VGG-19 forward pass; a 2 GiB cap keeps the true
# footprint near 1.4 GiB with the same result. TensorFlow reads the variable
# when it starts cuDNN, so this cell runs before the imports.
import os
os.environ['TF_CUDNN_WORKSPACE_LIMIT_IN_MB'] = '2048'
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #neural-style-reading-the-content-and-style-images-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab tensorflow
import keras
from PIL import Image
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab mxnet
from mxnet import image
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab pytorch
import torchvision
```

```{.python .input #neural-style-reading-the-content-and-style-images-3}
#@tab jax
from PIL import Image
from d2l.nnx_resnet import ResNet50
```

```{.python .input #neural-style-reading-the-content-and-style-images-4}
#@tab mxnet
d2l.set_figsize()
content_img = image.imread('../img/rainier.jpg')
d2l.plt.imshow(content_img.asnumpy());
```

```{.python .input #neural-style-reading-the-content-and-style-images-4}
#@tab pytorch
d2l.set_figsize()
content_img = d2l.Image.open('../img/rainier.jpg')
d2l.plt.imshow(content_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-4}
#@tab jax, tensorflow
d2l.set_figsize()
content_img = Image.open('../img/rainier.jpg')
d2l.plt.imshow(content_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab mxnet
style_img = image.imread('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img.asnumpy());
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab pytorch
style_img = d2l.Image.open('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab jax
style_img = Image.open('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img);
```

```{.python .input #neural-style-reading-the-content-and-style-images-2}
#@tab tensorflow
style_img = Image.open('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img);
```

## 预处理与后处理（Preprocessing and Postprocessing）

下面，我们定义两个函数，分别用于图像的预处理（preprocessing）和后处理（postprocessing）。函数 `preprocess` 对输入图像的三个 RGB 通道（channel）分别做标准化（standardization），并把结果变换成 CNN 的输入格式。函数 `postprocess` 把输出图像里的像素（pixel）值恢复到标准化之前的原始值。由于打印图像的函数要求每个像素是 0 到 1 之间的浮点数，我们把任何小于 0 或大于 1 的值分别替换成 0 或 1。

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab mxnet
rgb_mean = mnp.array([0.485, 0.456, 0.406])
rgb_std = mnp.array([0.229, 0.224, 0.225])

def preprocess(img, image_shape):
    img = image.imresize(img, *image_shape)
    img = (img.astype('float32') / 255 - rgb_mean) / rgb_std
    return mnp.expand_dims(img.transpose(2, 0, 1), axis=0)

def postprocess(img):
    img = img[0].to_device(rgb_std.device)
    return (img.transpose(1, 2, 0) * rgb_std + rgb_mean).clip(0, 1)
```

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab pytorch
rgb_mean = torch.tensor([0.485, 0.456, 0.406])
rgb_std = torch.tensor([0.229, 0.224, 0.225])

def preprocess(img, image_shape):
    transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize(image_shape),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=rgb_mean, std=rgb_std)])
    return transforms(img).unsqueeze(0)

def postprocess(img):
    img = img[0].to(rgb_std.device)
    img = torch.clamp(img.permute(1, 2, 0) * rgb_std + rgb_mean, 0, 1)
    return torchvision.transforms.ToPILImage()(img.permute(2, 0, 1))
```

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab jax
rgb_mean = jnp.array([0.485, 0.456, 0.406])
rgb_std = jnp.array([0.229, 0.224, 0.225])

def preprocess(img, image_shape):
    img = img.resize((image_shape[1], image_shape[0]))  # PIL resize is (w, h)
    img = np.array(img, dtype=np.float32) / 255.0  # (H, W, C)
    img = img.transpose(2, 0, 1)  # (C, H, W)
    img = (img - np.array(rgb_mean).reshape(3, 1, 1)) / np.array(
        rgb_std).reshape(3, 1, 1)
    return jnp.expand_dims(jnp.array(img), axis=0)

def postprocess(img):
    img = np.array(img[0])  # (C, H, W)
    img = np.clip(img.transpose(1, 2, 0) * np.array(rgb_std) +
                  np.array(rgb_mean), 0, 1)
    return img
```

```{.python .input #neural-style-preprocessing-and-postprocessing}
#@tab tensorflow
# We keep the synthesized image in NCHW layout internally (matching PT/JAX
# so the #@tab-all gram/tv_loss/compute_loss cells work unchanged).
# VGG-19 expects NHWC, so we transpose when calling the feature extractor.
rgb_mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
rgb_std  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

def preprocess(img, image_shape):
    img = img.resize((image_shape[1], image_shape[0]))  # PIL: (w, h)
    img = np.array(img, dtype=np.float32) / 255.0       # (H, W, C)
    img = img.transpose(2, 0, 1)                        # (C, H, W)
    img = (img - rgb_mean.numpy().reshape(3, 1, 1)) / rgb_std.numpy().reshape(
        3, 1, 1)
    return tf.expand_dims(tf.constant(img, dtype=tf.float32), axis=0)

def postprocess(img):
    img = img[0].numpy()                                # (C, H, W)
    img = np.clip(img.transpose(1, 2, 0) * rgb_std.numpy() +
                  rgb_mean.numpy(), 0, 1)
    return img
```

## 提取特征（Extracting Features）

我们用在 ImageNet 数据集（dataset）上预训练的 VGG-19 模型来提取图像特征 :cite:`Gatys.Ecker.Bethge.2016`。

:begin_tab:`jax`
原始实验使用 VGG-19。这里我们使用一个预训练的 ResNet-50，它给我们一个原生的 NNX 模型，同时保留核心想法：一个被冻结的 ImageNet 网络的浅层特征和深层特征，分别描述风格和内容。
:end_tab:

```{.python .input #neural-style-extracting-features-1}
#@tab mxnet
pretrained_net = gluon.model_zoo.vision.vgg19(pretrained=True)
```

```{.python .input #neural-style-extracting-features-1}
#@tab pytorch
pretrained_net = torchvision.models.vgg19(
    weights=torchvision.models.VGG19_Weights.DEFAULT)
```

```{.python .input #neural-style-extracting-features-1}
#@tab jax
pretrained_net = ResNet50.from_pretrained()
```

```{.python .input #neural-style-extracting-features-1}
#@tab tensorflow
pretrained_net = keras.applications.VGG19(weights='imagenet', include_top=False)
```

为了提取图像的内容特征和风格特征，我们可以选择 VGG 网络中某些层的输出。一般说来，越靠近输入层，越容易提取图像的细节，反过来则越容易提取图像的全局信息。为了避免在合成图像里过多地保留内容图像的细节，我们选择一个更靠近输出的 VGG 层作为*内容层*（content layer），用来输出图像的内容特征。我们还选择不同 VGG 层的输出来提取局部和全局的风格特征。这些层也称*风格层*（style layer）。如 :numref:`sec_vgg` 所述，VGG 网络使用 5 个卷积块。实验里，我们选择第四个卷积块的最后一个卷积层作为内容层，并选择每个卷积块的第一个卷积层作为风格层。这些层的下标可以通过打印实例 `pretrained_net` 得到。

:begin_tab:`jax`
对 ResNet-50，我们改为把池化后的 stem 的输出，以及四个残差（residual）阶段中每一个的输出，用作风格层（下标 0 到 4），并把第三阶段的输出用作内容层（下标 3）。
:end_tab:

```{.python .input #neural-style-extracting-features-2}
style_layers, content_layers = [0, 5, 10, 19, 28], [25]
```

用 VGG 层提取特征时，我们只需要使用从输入层到最靠近输出层的那个内容层或风格层之间的全部层。让我们构造一个新的网络实例 `net`，它只保留所有要用于特征提取的 VGG 层。

:begin_tab:`jax`
对 ResNet-50，`net` 就是整个预训练网络；下面的 `extract_features` 运行它的 stem 和它的四个残差阶段。
:end_tab:

```{.python .input #neural-style-extracting-features-3}
#@tab mxnet
net = nn.Sequential()
for i in range(max(content_layers + style_layers) + 1):
    net.add(pretrained_net.features[i])
```

```{.python .input #neural-style-extracting-features-3}
#@tab pytorch
net = nn.Sequential(*[pretrained_net.features[i] for i in
                      range(max(content_layers + style_layers) + 1)])
```

```{.python .input #neural-style-extracting-features-3}
#@tab jax
# Layer 0 is the pooled stem; layers 1--4 are the four residual stages.
# Matching all five scales transfers both fine texture and broad structure.
style_layers, content_layers = [0, 1, 2, 3, 4], [3]
net = pretrained_net
```

```{.python .input #neural-style-extracting-features-3}
#@tab tensorflow
# The #@tab-all indices match torchvision's VGG-19 `features` numbering.
# Keras VGG-19 has a different layer order, so we remap.
_torch_to_tf = {0: 1, 5: 4, 10: 7, 19: 12, 25: 15, 28: 17}
style_layers  = [_torch_to_tf[i] for i in style_layers]
content_layers = [_torch_to_tf[i] for i in content_layers]
# Build a multi-output feature-extraction model (skips InputLayer at index 0)
_vgg_layers = pretrained_net.layers
net = keras.Model(
    inputs=pretrained_net.input,
    outputs=[_vgg_layers[i].output
             for i in sorted(set(content_layers + style_layers))])
```

给定输入 `X`，如果我们只是调用前向传播 `net(X)`，就只能得到最后一层的输出。由于我们还需要中间层的输出，我们需要逐层计算，并保留内容层和风格层的输出。

```{.python .input #neural-style-extracting-features-4}
#@tab mxnet, pytorch
def extract_features(X, content_layers, style_layers):
    contents = []
    styles = []
    for i in range(len(net)):
        X = net[i](X)
        if i in style_layers:
            styles.append(X)
        if i in content_layers:
            contents.append(X)
    return contents, styles
```

```{.python .input #neural-style-extracting-features-4}
#@tab jax
def extract_features(X, content_layers, style_layers, model=None):
    """Return selected ResNet features in NCHW layout."""
    model = net if model is None else model
    contents = []
    styles = []
    X = jnp.transpose(X, (0, 2, 3, 1))
    X = nnx.relu(model.stem_bn(model.stem_conv(X)))
    X = nnx.max_pool(X, (3, 3), (2, 2),
                     padding=((1, 1), (1, 1)))
    features = [X]
    for stage in model.stages:
        X = stage(X)
        features.append(X)
    for i, feature in enumerate(features):
        feature = jnp.transpose(feature, (0, 3, 1, 2))
        if i in style_layers:
            styles.append(feature)
        if i in content_layers:
            contents.append(feature)
    return contents, styles
```

```{.python .input #neural-style-extracting-features-4}
#@tab tensorflow
def _to_vgg_input(X_nchw):
    """Convert NCHW tensor (ImageNet-normalised) to VGG-19 NHWC input."""
    X_nhwc = tf.transpose(X_nchw, (0, 2, 3, 1))
    X_raw = (X_nhwc * tf.reshape(rgb_std, (1, 1, 1, 3))
             + tf.reshape(rgb_mean, (1, 1, 1, 3))) * 255.0
    return keras.applications.vgg19.preprocess_input(X_raw)

# _sorted_layers maps the sorted output index → original layer index
_sorted_layer_ids = sorted(set(content_layers + style_layers))

def extract_features(X, content_layers, style_layers):
    """Run VGG-19 and return (contents, styles) as NCHW tensors."""
    X_vgg = _to_vgg_input(X)
    all_outputs = net(X_vgg, training=False)  # list of NHWC tensors
    # all_outputs[i] corresponds to _sorted_layer_ids[i]
    layer_map = {lid: out for lid, out in zip(_sorted_layer_ids, all_outputs)}
    contents = [tf.transpose(layer_map[i], (0, 3, 1, 2)) for i in content_layers]
    styles   = [tf.transpose(layer_map[i], (0, 3, 1, 2)) for i in style_layers]
    return contents, styles
```

下面定义两个函数：函数 `get_contents` 从内容图像提取内容特征，函数 `get_styles` 从风格图像提取风格特征。由于训练期间不需要更新预训练网络的模型参数，我们甚至可以在训练开始之前就提取内容和风格特征。由于合成图像是风格迁移里一组待更新的模型参数，我们只能在训练期间通过调用函数 `extract_features` 来提取合成图像的内容特征和风格特征。

```{.python .input #neural-style-extracting-features-5}
#@tab mxnet
def get_contents(image_shape, device):
    content_X = preprocess(content_img, image_shape).copyto(device)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape, device):
    style_X = preprocess(style_img, image_shape).copyto(device)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

```{.python .input #neural-style-extracting-features-5}
#@tab pytorch
def get_contents(image_shape, device):
    content_X = preprocess(content_img, image_shape).to(device)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape, device):
    style_X = preprocess(style_img, image_shape).to(device)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

```{.python .input #neural-style-extracting-features-5}
#@tab jax
def get_contents(image_shape):
    content_X = preprocess(content_img, image_shape)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape):
    style_X = preprocess(style_img, image_shape)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

```{.python .input #neural-style-extracting-features-5}
#@tab tensorflow
def get_contents(image_shape):
    content_X = preprocess(content_img, image_shape)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape):
    style_X = preprocess(style_img, image_shape)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

## 定义损失函数（Defining the Loss Function）

现在我们描述风格迁移的损失函数。损失函数由内容损失、风格损失和全变分损失组成。

### 内容损失（Content Loss）

与线性回归（linear regression）里的损失函数类似，内容损失通过平方损失（squared loss）函数来度量合成图像与内容图像在内容特征上的差别。平方损失函数的两个输入都是由函数 `extract_features` 计算得到的内容层输出。

```{.python .input #neural-style-content-loss}
#@tab mxnet
def content_loss(Y_hat, Y):
    return mnp.square(Y_hat - Y).mean()
```

```{.python .input #neural-style-content-loss}
#@tab pytorch
def content_loss(Y_hat, Y):
    # We detach the target content from the tree used to dynamically compute
    # the gradient: this is a stated value, not a variable. Otherwise the loss
    # will throw an error.
    return torch.square(Y_hat - Y.detach()).mean()
```

```{.python .input #neural-style-content-loss}
#@tab jax
def content_loss(Y_hat, Y):
    return jnp.square(Y_hat - jax.lax.stop_gradient(Y)).mean()
```

```{.python .input #neural-style-content-loss}
#@tab tensorflow
def content_loss(Y_hat, Y):
    return tf.reduce_mean(tf.square(Y_hat - tf.stop_gradient(Y)))
```

### 风格损失（Style Loss）

风格损失与内容损失类似，也用平方损失函数来度量合成图像与风格图像在风格上的差别。为了表示任意一个风格层的风格输出，我们先用函数 `extract_features` 计算该风格层的输出。设这个输出有 1 个样本、$c$ 个通道、高为 $h$、宽为 $w$，我们可以把这个输出变换成有 $c$ 行、$hw$ 列的矩阵 $\mathbf{X}$。这个矩阵可以看成是 $c$ 个向量 $\mathbf{x}_1, \ldots, \mathbf{x}_c$ 的拼接，其中每个向量的长度都是 $hw$。这里，向量 $\mathbf{x}_i$ 表示通道 $i$ 的风格特征。

在这些向量的*格拉姆矩阵*（Gram matrix）$\mathbf{X}\mathbf{X}^\top \in \mathbb{R}^{c \times c}$ 里，第 $i$ 行、第 $j$ 列的元素 $x_{ij}$ 是向量 $\mathbf{x}_i$ 与 $\mathbf{x}_j$ 的点积（dot product）。它表示通道 $i$ 和 $j$ 的风格特征之间的相关性。我们用这个格拉姆矩阵来表示任意一个风格层的风格输出。注意，当 $hw$ 的值更大时，格拉姆矩阵里的值很可能也更大。还要注意，格拉姆矩阵的高和宽都是通道数 $c$。为了让风格损失不受这些值的影响，下面的函数 `gram` 把格拉姆矩阵除以它的元素个数，也就是 $chw$。

```{.python .input #neural-style-style-loss-1}
def gram(X):
    num_channels, n = X.shape[1], d2l.size(X) // X.shape[1]
    X = d2l.reshape(X, (num_channels, n))
    return d2l.matmul(X, d2l.transpose(X)) / (num_channels * n)
```

显然，风格损失的平方损失函数的两个格拉姆矩阵输入，分别基于合成图像和风格图像的风格层输出。这里假设基于风格图像的格拉姆矩阵 `gram_Y` 已经预先算好。

```{.python .input #neural-style-style-loss-2}
#@tab mxnet
def style_loss(Y_hat, gram_Y):
    return mnp.square(gram(Y_hat) - gram_Y).mean()
```

```{.python .input #neural-style-style-loss-2}
#@tab pytorch
def style_loss(Y_hat, gram_Y):
    return torch.square(gram(Y_hat) - gram_Y.detach()).mean()
```

```{.python .input #neural-style-style-loss-2}
#@tab jax
def style_loss(Y_hat, gram_Y):
    return jnp.square(gram(Y_hat) - jax.lax.stop_gradient(gram_Y)).mean()
```

```{.python .input #neural-style-style-loss-2}
#@tab tensorflow
def style_loss(Y_hat, gram_Y):
    return tf.reduce_mean(tf.square(gram(Y_hat) - tf.stop_gradient(gram_Y)))
```

### 全变分损失（Total Variation Loss）

有时，学到的合成图像有很多高频噪声，也就是特别亮或特别暗的像素。一种常见的降噪方法是*全变分去噪*（total variation denoising）。把坐标 $(i, j)$ 处的像素值记为 $x_{i, j}$。减小全变分损失

$$\sum_{i, j} \left|x_{i, j} - x_{i+1, j}\right| + \left|x_{i, j} - x_{i, j+1}\right|$$

会使合成图像上相邻像素的值更接近。

```{.python .input #neural-style-total-variation-loss}
def tv_loss(Y_hat):
    return 0.5 * (d2l.reduce_mean(
        d2l.abs(Y_hat[:, :, 1:, :] - Y_hat[:, :, :-1, :])) +
                  d2l.reduce_mean(
        d2l.abs(Y_hat[:, :, :, 1:] - Y_hat[:, :, :, :-1])))
```

### 损失函数（Loss Function）

风格迁移的损失函数是内容损失、风格损失和全变分损失的加权和。通过调节这些权重超参数，我们可以在合成图像的内容保留、风格迁移和降噪之间取得平衡。

```{.python .input #neural-style-loss-function}
content_weight, style_weight, tv_weight = 1, 1e4, 10

def compute_loss(X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram):
    # Calculate the content, style, and total variance losses respectively
    contents_l = [content_loss(Y_hat, Y) * content_weight for Y_hat, Y in zip(
        contents_Y_hat, contents_Y)]
    styles_l = [style_loss(Y_hat, Y) * style_weight for Y_hat, Y in zip(
        styles_Y_hat, styles_Y_gram)]
    tv_l = tv_loss(X) * tv_weight
    # Add up all the losses
    l = sum(styles_l + contents_l + [tv_l])
    return contents_l, styles_l, tv_l, l
```

## 初始化合成图像（Initializing the Synthesized Image）

在风格迁移里，合成图像是训练期间唯一需要更新的变量。因此，我们可以把合成图像当作模型参数。

:begin_tab:`mxnet`
我们定义一个简单的模型 `SynthesizedImage`，它的前向传播只是返回模型参数。
:end_tab:

:begin_tab:`pytorch`
我们定义一个简单的模型 `SynthesizedImage`，它的前向传播只是返回模型参数。
:end_tab:

:begin_tab:`jax`
不需要模型类：我们直接优化合成图像的数组。
:end_tab:

:begin_tab:`tensorflow`
不需要模型类：我们直接把合成图像当作一个 `tf.Variable` 来优化。
:end_tab:

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab mxnet
class SynthesizedImage(nn.Block):
    def __init__(self, img_shape):
        super(SynthesizedImage, self).__init__()
        self.weight = gluon.Parameter('weight', shape=img_shape)

    def forward(self):
        return self.weight.data()
```

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab pytorch
class SynthesizedImage(nn.Module):
    def __init__(self, img_shape, **kwargs):
        super(SynthesizedImage, self).__init__(**kwargs)
        self.weight = nn.Parameter(torch.rand(*img_shape))

    def forward(self):
        return self.weight
```

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab jax
# In JAX, we optimize the synthesized image array directly (no Module needed)
```

```{.python .input #neural-style-initializing-the-synthesized-image-1}
#@tab tensorflow
# In TF, we optimize the synthesized image as a tf.Variable directly
```

接下来，我们定义函数 `get_inits`。这个函数创建合成图像，并把它初始化为图像 `X`。风格图像在各个风格层上的格拉姆矩阵 `styles_Y_gram` 在训练之前就算好。

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab mxnet
def get_inits(X, device, lr, styles_Y):
    gen_img = SynthesizedImage(X.shape)
    gen_img.initialize(init.Constant(X), device=device, force_reinit=True)
    trainer = gluon.Trainer(gen_img.collect_params(), 'adam',
                            {'learning_rate': lr})
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img(), styles_Y_gram, trainer
```

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab pytorch
def get_inits(X, device, lr, styles_Y):
    gen_img = SynthesizedImage(X.shape).to(device)
    gen_img.weight.data.copy_(X.data)
    trainer = torch.optim.Adam(gen_img.parameters(), lr=lr)
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img(), styles_Y_gram, trainer
```

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab jax
def get_inits(X, lr, styles_Y):
    # Initialize synthesized image to the content image
    gen_img = jnp.array(X, dtype=jnp.float32)
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img, styles_Y_gram
```

```{.python .input #neural-style-initializing-the-synthesized-image-2}
#@tab tensorflow
def get_inits(X, lr, styles_Y):
    # Initialize synthesized image to the content image (NCHW tf.Variable)
    gen_img = tf.Variable(tf.cast(X, tf.float32))
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr, decay_steps=50, decay_rate=0.8)
    trainer = keras.optimizers.Adam(learning_rate=lr_schedule)
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img, styles_Y_gram, trainer
```

## 训练（Training）

训练风格迁移的模型时，我们不断地提取合成图像的内容特征和风格特征，并计算损失函数。下面定义训练循环。

```{.python .input #neural-style-training-1}
#@tab mxnet
def train(X, contents_Y, styles_Y, device, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram, trainer = get_inits(X, device, lr, styles_Y)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs], ylim=[0, 20],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))
    for epoch in range(num_epochs):
        with autograd.record():
            contents_Y_hat, styles_Y_hat = extract_features(
                X, content_layers, style_layers)
            contents_l, styles_l, tv_l, l = compute_loss(
                X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)
        l.backward()
        trainer.step(1)
        if (epoch + 1) % lr_decay_epoch == 0:
            trainer.set_learning_rate(trainer.learning_rate * 0.8)
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X).asnumpy())
            animator.add(epoch + 1, [float(sum(contents_l)),
                                     float(sum(styles_l)), float(tv_l)])
    return X
```

```{.python .input #neural-style-training-1}
#@tab pytorch
def train(X, contents_Y, styles_Y, device, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram, trainer = get_inits(X, device, lr, styles_Y)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_decay_epoch, 0.8)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))
    for epoch in range(num_epochs):
        trainer.zero_grad()
        contents_Y_hat, styles_Y_hat = extract_features(
            X, content_layers, style_layers)
        contents_l, styles_l, tv_l, l = compute_loss(
            X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)
        l.backward()
        trainer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X))
            animator.add(epoch + 1, [float(sum(contents_l)),
                                     float(sum(styles_l)), float(tv_l)])
    return X
```

```{.python .input #neural-style-training-1}
#@tab jax
def train(X, contents_Y, styles_Y, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram = get_inits(X, lr, styles_Y)
    schedule = optax.exponential_decay(
        lr, transition_steps=lr_decay_epoch, decay_rate=0.8,
        staircase=True)
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(X)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))

    @nnx.jit
    def train_step(model, X, opt_state):
        def loss_fn(X):
            contents_Y_hat, styles_Y_hat = extract_features(
                X, content_layers, style_layers, model)
            contents_l, styles_l, tv_l, total = compute_loss(
                X, contents_Y_hat, styles_Y_hat, contents_Y,
                styles_Y_gram)
            return total, (jnp.stack(contents_l), jnp.stack(styles_l), tv_l)
        (_, losses), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(X)
        updates, opt_state = optimizer.update(grads, opt_state, X)
        return optax.apply_updates(X, updates), opt_state, losses

    history = []
    for epoch in range(num_epochs):
        X, opt_state, (contents_l, styles_l, tv_l) = train_step(
            net, X, opt_state)
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X))
            animator.add(epoch + 1,
                         [float(jnp.sum(contents_l)),
                          float(jnp.sum(styles_l)),
                          float(tv_l)])
        if (epoch + 1) % 50 == 0:
            history.append((epoch + 1, float(jnp.sum(contents_l)),
                            float(jnp.sum(styles_l)), float(tv_l)))
    for epoch, content_l, style_l, variation_l in history:
        print(f'epoch {epoch}, content {content_l:.3f}, '
              f'style {style_l:.3f}, TV {variation_l:.3f}, '
              f'total {content_l + style_l + variation_l:.3f}')
    return X
```

```{.python .input #neural-style-training-1}
#@tab tensorflow
def train(X, contents_Y, styles_Y, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram, trainer = get_inits(X, lr, styles_Y)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))
    for epoch in range(num_epochs):
        with tf.GradientTape() as tape:
            contents_Y_hat, styles_Y_hat = extract_features(
                X, content_layers, style_layers)
            contents_l, styles_l, tv_l, l = compute_loss(
                X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)
        grads = tape.gradient(l, [X])
        trainer.apply_gradients(zip(grads, [X]))
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X))
            animator.add(epoch + 1, [float(sum(contents_l)),
                                     float(sum(styles_l)), float(tv_l)])
    return X
```

现在我们开始训练模型。我们把内容图像和风格图像的高和宽重新缩放到 300 乘 450 像素。我们用内容图像来初始化合成图像。

```{.python .input #neural-style-training-2}
#@tab mxnet
device, image_shape = d2l.try_gpu(), (450, 300)
net.reset_device(device)
content_X, contents_Y = get_contents(image_shape, device)
_, styles_Y = get_styles(image_shape, device)
output = train(content_X, contents_Y, styles_Y, device, 0.9, 500, 50)
```

```{.python .input #neural-style-training-2}
#@tab pytorch
device, image_shape = d2l.try_gpu(), (300, 450)  # PIL Image (h, w)
net = net.to(device)
content_X, contents_Y = get_contents(image_shape, device)
_, styles_Y = get_styles(image_shape, device)
output = train(content_X, contents_Y, styles_Y, device, 0.3, 500, 50)
```

```{.python .input #neural-style-training-2}
#@tab jax
image_shape = (300, 450)  # PIL Image (h, w)
content_X, contents_Y = get_contents(image_shape)
_, styles_Y = get_styles(image_shape)
output = train(content_X, contents_Y, styles_Y, 0.3, 500, 50)
```

```{.python .input #neural-style-training-2}
#@tab tensorflow
image_shape = (300, 450)  # (h, w)
content_X, contents_Y = get_contents(image_shape)
_, styles_Y = get_styles(image_shape)
output = train(content_X, contents_Y, styles_Y, 0.3, 500, 50)
```

可以看到，合成图像保留了内容图像的风景和物体，同时又迁移了风格图像的色彩。例如，合成图像里有像风格图像那样的色块。其中一些色块甚至带有笔触的细微纹理。

## 小结

* 风格迁移里常用的损失函数由三部分组成：（i）内容损失使合成图像与内容图像在内容特征上接近；（ii）风格损失使合成图像与风格图像在风格特征上接近；（iii）全变分损失有助于减少合成图像里的噪声。
* 我们可以用一个预训练的 CNN 来提取图像特征，并通过最小化损失函数，在训练期间把合成图像作为模型参数不断更新。
* 我们用格拉姆矩阵来表示风格层的风格输出。


## 练习

1. 当你选择不同的内容层和风格层时，输出会怎样变化？
1. 调节损失函数里的权重超参数。输出会保留更多内容，还是噪声更少？
1. 使用不同的内容图像和风格图像。你能创造出更有趣的合成图像吗？
1. 用手计算 `tv_loss` 在三张单通道的 $h\times w$ 图像上的值：一张常数图像，一张取值为 $\pm 1$ 的棋盘格，以及一张在相邻两列之间从 0 跳到 1 的图像。然后取一张在 $m$ 列上从 0 到 1 线性上升的图像。证明 `tv_loss` 对这个阶跃和每一条斜坡都取同一个值，而对相邻像素之差的平方所加的惩罚，在斜坡上会按 $1/m$ 减小。根据这些结果，说明这两种惩罚里哪一种能去掉孤立的噪声像素、同时保留锐利的边缘，以及为什么。
1. 风格损失比较的是格拉姆矩阵。
    1. 证明当特征图（feature map）`Y` 的 $hw$ 个空间位置被置换时，`gram(Y)` 不变，并在某一个风格层的风格特征 `styles_Y` 上用数值验证这一点。
    1. 把 `content_weight` 设为 0，用随机噪声而不是内容图像来初始化合成图像，然后训练。描述输出。利用第一问，解释它复现了风格图像的哪些性质，又没有复现哪些。
1. 我们能对文本做风格迁移吗？提示：可以参考 :citet:`10.1145/3544903.3544906` 的综述。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/378)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1476)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1476)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1476)
:end_tab:

<!-- slides -->

::: {.slide title="神经风格迁移（Neural Style Transfer）"}
**神经风格迁移**（Gatys、Ecker、Bethge，2015）：把一幅图像的*内容*与另一幅图像的*风格*结合起来。没有模型训练——只是针对一个定义在被冻结的预训练 CNN 上的损失，对像素值做迭代优化。

![内容 + 风格 → 合成图像。](../img/style-transfer.svg){width=82%}
:::

::: {.slide title="关键的洞察（The key insight）"}
在一个预训练的 ImageNet CNN 里：

- **更深层的激活**（activation）捕捉*内容*。
- **激活的格拉姆矩阵**捕捉*风格*（纹理、笔触、配色）。

定义一个同时匹配这两者的损失；在合成图像的像素上做优化。

![流水线：前向传播提取内容特征和风格特征；反向传播进像素里。](../img/neural-style.svg){width=82%}
:::

::: {.slide title="加载内容与风格（Loading content and style）"}
内容图像，结果保留它的布局：

@neural-style-reading-the-content-and-style-images-1
@neural-style-reading-the-content-and-style-images-4
:::

::: {.slide title="加载内容与风格（续）（Loading content and style (cont.)）"}
风格图像，我们迁移它的色彩和纹理：

@neural-style-reading-the-content-and-style-images-2
:::

::: {.slide title="预处理（Preprocessing）"}
进去时做 ImageNet 的均值和标准差归一化（normalization），出来时做逆变换：

@neural-style-preprocessing-and-postprocessing
:::

::: {.slide title="预训练的 VGG-19 特征提取器（Pretrained VGG-19 feature extractor）"}
风格是一种多尺度（multiscale）的现象——在 VGG-19 的若干层上匹配它（Conv1_1、2_1、3_1、4_1、5_1）。内容在一个更深的层上匹配（Conv4_2）：

@neural-style-extracting-features-1

. . .

@neural-style-extracting-features-2

. . .

@neural-style-extracting-features-3
:::

::: {.slide title="特征提取器（续）（Feature extractor (cont.)）" except="jax,tensorflow"}
@neural-style-extracting-features-4

. . .

@neural-style-extracting-features-5
:::

::: {.slide title="特征提取器（续）（Feature extractor (cont.)）" only="jax,tensorflow"}
@neural-style-extracting-features-4
:::

::: {.slide title="内容目标与风格目标（Content and style targets）" only="jax,tensorflow"}
在优化开始之前，一次性提取内容图像的内容特征，以及风格图像的风格特征：

@neural-style-extracting-features-5
:::

::: {.slide title="内容损失（Content loss）"}
内容层上，内容特征与合成特征之间的平方误差：

@neural-style-content-loss
:::

::: {.slide title="风格损失（Style loss）"}
每个风格层上，特征的*格拉姆矩阵*之间的平方误差。格拉姆矩阵 $G = F F^\top$ 捕捉通道之间成对的相关性，丢掉空间位置：

@neural-style-style-loss-1

. . .

@neural-style-style-loss-2
:::

::: {.slide title="全变分损失（Total variation loss）"}
惩罚高频噪声；让合成图像保持光滑：

@neural-style-total-variation-loss
:::

::: {.slide title="组合起来的损失（Combined loss）"}
$$\mathcal{L} = \alpha\, \mathcal{L}_\text{content} + \beta\, \mathcal{L}_\text{style} + \gamma\, \mathcal{L}_\text{tv}.$$

相对权重决定视觉风格——$\beta$ 大则偏向绘画感，$\beta$ 小则保持照片的真实感。

@neural-style-loss-function
:::

::: {.slide title="初始化合成图像（Initializing the synthesized image）"}
从内容图像开始（也可以从噪声开始——收敛更慢，但也能用）。合成图像*就是*优化变量；网络参数是被冻结的：

@neural-style-initializing-the-synthesized-image-1

. . .

@neural-style-initializing-the-synthesized-image-2
:::

::: {.slide title="优化循环（Optimization loop）" except="jax"}
Adam 更新图像的像素；VGG 的权重保持冻结：

@neural-style-training-1
:::

::: {.slide title="优化循环：一步（Optimization Loop: The Step）" only="jax"}
Adam 更新图像的像素；VGG 的权重保持冻结：

@-neural-style-training-1[1-25]
:::

::: {.slide title="优化循环：迭代（Optimization Loop: Iterating）" only="jax"}
@neural-style-training-1[27-]
:::

::: {.slide title="优化结果（Optimization result）" except="jax"}
几百次迭代之后，内容的布局应当仍然认得出，而色彩和局部纹理则移向风格图像。画出的三项损失权重不同，所以比较它们的趋势，而不是比较原始的数值大小：

@neural-style-training-2
:::

::: {.slide title="优化结果（Optimization result）" only="jax"}
几百次迭代之后，内容的布局应当仍然认得出，而色彩和局部纹理则移向风格图像。画出的三项损失权重不同，所以比较它们的趋势，而不是比较原始的数值大小：

@neural-style-training-2[out=2]
:::

::: {.slide title="回顾（Recap）"}
- 风格迁移 = 优化像素，以最小化内容损失 + 格拉姆矩阵的风格损失 + 全变分的光滑损失。
- CNN 是*被冻结的*；我们把反向传播送进图像，而不是送进权重。
- 多层的风格匹配，正是那种“纹理铺在内容上”的样子的来源。
- 现代的变体：前馈风格网络（每张图像一次前向传播）、AdaIN、带扩散模型（diffusion model）的神经风格——想法相同，推理更快。
:::
