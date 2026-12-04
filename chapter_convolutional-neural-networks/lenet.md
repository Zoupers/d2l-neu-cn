```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# LeNet
:label:`sec_lenet`

卷积神经网络（convolutional neural network, CNN）的构件现在已经齐备：卷积层（convolutional layer）（:numref:`sec_conv_layer`）、填充（padding）与步幅（stride）（:numref:`sec_padding`）、多个通道（channel）（:numref:`sec_channels`），以及池化（pooling）（:numref:`sec_pooling`）。是时候把它们组装成一个完整的图像分类器（image classifier），并检验前面的论点：遵循二维空间结构（spatial structure），是否真能胜过一个普通的多层感知机（multilayer perceptron, MLP）？

基线（baseline）是 :numref:`sec_mlp-implementation` 里的多层感知机。它在 Fashion-MNIST 上训练 30 轮（epoch）之后，验证准确率（validation accuracy）大约达到 87%。多层感知机把每张图像展平（flatten）成 784 个无序的数字（:numref:`sec_why-conv`），卷积神经网络则保留像素（pixel）网格，并在每一个空间位置上施加共享的局部卷积核（kernel）。为了公平地比较这两种架构（architecture），我们用同样的交叉熵损失（cross-entropy loss）、同样的随机梯度下降（stochastic gradient descent, SGD）优化器（optimizer），以及同样的 30 轮预算来训练这个卷积神经网络。单独一个准确率说明不了全部，因此我们还会查看第一卷积层学到的滤波器（filter），并在像素被打乱的图像上做一次对照实验（controlled experiment），确认这一优势究竟从何而来。

这里实现的架构是 *LeNet*，得名于 Yann LeCun。他与 AT&T 贝尔实验室的同事一同开发了它，用来识别手写数字 :cite:`LeCun.Bottou.Bengio.ea.1998`。它标志着十年研究的顶点，而这项研究始于最早用反向传播（backpropagation）训练的端到端（end-to-end）卷积网络之一 :cite:`LeCun.Boser.Denker.ea.1989`。到 1998 年，LeNet-5 在手写数字上的错误率（error rate）低于 1%，足以与当时主导机器学习（machine learning）的支持向量机（support vector machine）相匹敌；它的变体被投入商业使用，读取银行支票和 ATM 存款上的手写金额。LeNet 很早便给出了有力的证明：端到端学习得到的网络，可以取代精心手工设计的视觉流水线（pipeline）。

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #lenet-convolutional-neural-networks-lenet}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## LeNet 的架构（The LeNet Architecture）

从高处看，LeNet 清楚地分成两个阶段，如 :numref:`img_lenet` 所示：一个由两个卷积块（convolutional block）构成的*卷积编码器*（convolutional encoder），后面接一个由三个全连接层（fully connected layer）组成的*稠密分类头*（dense classification head）。

![LeNet 在一张 $28\times28$ 的 Fashion-MNIST 图像上的数据流，特征图（feature map）按比例绘制。每个带阴影的窗口产生它在下一层所指向的那个深色单元（unit）。三个全连接层分别有 120、84 和 10 个输出。](../img/lenet.svg)
:label:`img_lenet`

每个卷积块把一个 $5\times5$ 的卷积层和 sigmoid 激活（activation），与一个步幅为 2 的 $2\times2$ 平均池化（average pooling）层配在一起。第一个卷积层输出 6 个通道，第二个输出 16 个通道。

:begin_tab:`mxnet, pytorch`
编码器输出的形状（shape）是通道在前（channels-first）的 `(batch_size, channels, height, width)`，其中 `batch_size` 是批量（batch）大小。
:end_tab:

:begin_tab:`tensorflow, jax`
编码器输出的形状是通道在后（channels-last）的 `(batch_size, height, width, channels)`。
:end_tab:

要把卷积编码器接到稠密块上，我们把每个样本（example）的空间特征图展平成一个向量（vector），得到一个二维矩阵（matrix），小批量（minibatch）里每个样本占一行。三个全连接层再把这个向量经由 120 个和 84 个隐藏单元（hidden unit），投影到 10 个输出 logit，每个类别（class）一个，正如 softmax 回归（softmax regression）那样。

需要说明的是，这是 LeNet-5 通行的教学版本，而不是一份与历史版本逐位相同的复制。它保留了 1998 年那个网络交替出现的卷积（convolution）与池化，以及各层的宽度（width）：6、16、120 和 84，同时简化了今天已经很少再用的旧式细节，例如经过缩放的 $\tanh$ 激活、可学习的池化缩放与偏置（bias）、两个卷积之间稀疏（sparse）的通道连接，以及径向基函数（radial basis function, RBF）输出单元。有一处历史细节在代码里仍然看得见：原始的 LeNet-5 接受 $32\times32$ 的输入。MNIST 的数字是 $28\times28$，1998 年的论文在每一侧补上两个背景像素，使靠近数字边缘（edge）的笔画落进顶层特征检测器（feature detector）的感受野（receptive field）。我们在第一个卷积层上做两个像素的填充，起的是同样的作用，于是第一个 $5\times5$ 卷积再次产生 $28\times28$ 的输出。

:begin_tab:`pytorch`
定义网络之前，我们编写 `init_cnn`，按 :numref:`subsec_xavier` 的 Xavier 均匀初始化（Xavier uniform initialization）来初始化全部卷积权重与线性权重（weight）。
:end_tab:

```{.python .input #lenet-1}
%%tab pytorch
def init_cnn(module):  #@save
    """Initialize weights for CNNs."""
    if type(module) == nn.Linear or type(module) == nn.Conv2d:
        nn.init.xavier_uniform_(module.weight)
```

借助现代的深度学习（deep learning）框架（framework），组装 `LeNet` 只需要单独一个 `Sequential` 块 `self.net`。它把两个卷积–池化阶段和三个全连接层串在一起，并把全部偏置设为 0。

```{.python .input #lenet-2}
%%tab mxnet
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(
            nn.Conv2D(6, kernel_size=5, padding=2), nn.Activation('sigmoid'),
            nn.AvgPool2D(pool_size=2, strides=2),
            nn.Conv2D(16, kernel_size=5), nn.Activation('sigmoid'),
            nn.AvgPool2D(pool_size=2, strides=2),
            nn.Flatten(),
            nn.Dense(120), nn.Activation('sigmoid'),
            nn.Dense(84), nn.Activation('sigmoid'),
            nn.Dense(num_classes))
        self.net.initialize(init.Xavier())
```

```{.python .input #lenet-2}
%%tab pytorch
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(6, kernel_size=5, padding=2), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120), nn.Sigmoid(),
            nn.LazyLinear(84), nn.Sigmoid(),
            nn.LazyLinear(num_classes))

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        init_cnn(module)  # Xavier-uniform weights
        if type(module) in (nn.Linear, nn.Conv2d) and module.bias is not None:
            nn.init.zeros_(module.bias)
```

```{.python .input #lenet-2}
%%tab tensorflow
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Conv2D(6, kernel_size=5, padding='same'),
            tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.AvgPool2D(pool_size=2, strides=2),
            tf.keras.layers.Conv2D(16, kernel_size=5),
            tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.AvgPool2D(pool_size=2, strides=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(120), tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.Dense(84), tf.keras.layers.Activation('sigmoid'),
            tf.keras.layers.Dense(num_classes)])
```

```{.python .input #lenet-2}
%%tab jax
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10, kernel_init=None, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs', 'kernel_init'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        kernel_init = (nnx.initializers.xavier_uniform() if kernel_init is None
                       else kernel_init)

        def avg_pool(x):  # 2x2 windows, stride 2
            return nnx.avg_pool(x, window_shape=(2, 2), strides=(2, 2))

        def flatten(x):
            return x.reshape((x.shape[0], -1))

        self.net = nnx.Sequential(
            nnx.Conv(1, 6, kernel_size=(5, 5), padding=2,
                     kernel_init=kernel_init, rngs=rngs), nnx.sigmoid,
            avg_pool,
            nnx.Conv(6, 16, kernel_size=(5, 5), padding='VALID',
                     kernel_init=kernel_init, rngs=rngs), nnx.sigmoid,
            avg_pool,
            flatten,
            nnx.Linear(400, 120, kernel_init=kernel_init, rngs=rngs),
            nnx.sigmoid,
            nnx.Linear(120, 84, kernel_init=kernel_init, rngs=rngs),
            nnx.sigmoid,
            nnx.Linear(84, num_classes, kernel_init=kernel_init, rngs=rngs))
```

## 层的形状（Layer Shapes）

填充的数值只要差一个，或者漏掉展平层，其后每一个张量（tensor）的形状都会跟着错位。因此在开始训练（training）之前核验中间形状，是个好习惯。:numref:`img_lenet_vert` 用压缩记号（compressed notation）画出 LeNet，并在每个交界处标出期望的张量形状。为了检查我们的实现（implementation）是否与这张图一致，我们把一个单通道的 $28 \times 28$ 占位张量（dummy tensor）送进模型（model），打印每一层之后的输出形状。这个诊断被做成 `d2l.Classifier` 上的 `layer_summary` 方法，下一章更深的架构可以复用它。

![LeNet 的压缩记号。每条箭头旁边是它所携带的张量形状，记作通道@高度×宽度。](../img/lenet-vert.svg)
:label:`img_lenet_vert`

```{.python .input #lenet-3}
%%tab mxnet, pytorch
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = d2l.randn(*X_shape)
    for layer in self.net:
        X = layer(X)
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 1, 28, 28))
```

```{.python .input #lenet-3}
%%tab tensorflow
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = d2l.normal(X_shape)
    for layer in self.net.layers:
        X = layer(X)
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 28, 28, 1))
```

```{.python .input #lenet-3}
%%tab jax
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = jnp.zeros(X_shape)
    for layer in self.net.layers:
        X = layer(X)
        # Activations and pooling are plain functions: print their names
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 28, 28, 1))
```

打印出的形状与 :numref:`img_lenet_vert` 完全一致，也符合 :numref:`sec_padding` 里的输出形状规则。一个不加填充的 $5\times5$ 卷积核会使高度和宽度各减少 4：第一个卷积层在每一侧加上 2 个像素的填充，从而保持 $28\times28$ 的分辨率（resolution）；第二个不用填充，把 $14\times14$ 缩到 $10\times10$。每个 $2\times2$ 的平均池化层把两个空间维度都减半（$28 \to 14$，以及 $10 \to 5$）。与此同时，通道的深度（depth）从 1 增到 6，再增到 16：编码器拿空间分辨率换取更丰富的特征表示（representation）。把最后的 $16 \times 5 \times 5$ 张量展平，得到一个 400 维的向量，稠密块再把它逐步压到 10 个类别 logit。

## 参数与乘加（Parameters and Multiply-Adds）

每一层的输出形状都核验过之后，就可以同时清点参数（parameter）占用的内存和算术开销。回忆 :numref:`subsec_multi-output-channels`：卷积层若有 $c_\textrm{i}$ 个输入通道、$c_\textrm{o}$ 个输出通道，卷积核为 $k\times k$，就要存下 $c_\textrm{i} c_\textrm{o} k^2$ 个权重，外加 $c_\textrm{o}$ 个偏置，并且每个权重在每一个输出空间位置上都被复用一次。全连接层则相反，每个权重对每个样本只用一次。:numref:`tab_lenet_cost` 把这些数字按 LeNet 的各层拆开。

:LeNet 各层在每个样本上的参数与乘加（multiply-add）。池化层和激活层没有参数。
:label:`tab_lenet_cost`

| 层 | 输出 | 参数 | 乘加 |
|:--|:--|--:|--:|
| $5\times5$ 卷积，1 到 6 通道 | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |
| $5\times5$ 卷积，6 到 16 通道 | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |
| 全连接，400 到 120 | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |
| 全连接，120 到 84 | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |
| 全连接，84 到 10 | 10 | $840 + 10 = 850$ | $840$ |
| 合计 | | $61{,}706$ | $416{,}520$ |

这张表把一种鲜明的分工摆了出来，而它在卷积神经网络的设计里会反复出现：参数所占的内存和算术量，并不落在同一些层上。两个卷积层只占 LeNet 参数的 4%，却做了 86% 的乘加，因为每个卷积核权重都要在整张空间网格上求值。反过来，仅仅第一个全连接层就持有 78% 的参数，算术量却只占 12%。拿它和我们早先那个 Fashion-MNIST 多层感知机比（203,530 个参数，每张图像大约 203,000 次乘加），LeNet 的参数不到三分之一，计算量却大约是两倍。

## 训练（Training）

和多层感知机一样，我们用小批量随机梯度下降最小化交叉熵损失，把 LeNet 训练 30 轮，小批量大小为 128（是多层感知机所用 256 的一半）。不过有一个超参数（hyperparameter）必须大幅改动：学习率（learning rate）。sigmoid 激活的导数（derivative）从不超过 $1/4$（:numref:`subsec_activation-functions`），因此传回第一个卷积层的梯度（gradient）要被相继的四个 sigmoid 衰减。若仍用多层感知机的学习率 0.1，训练会爬得很慢：验证准确率在开头的两到四轮里徘徊在随机水平（chance）附近，10 轮之后也只爬到大约 73%。因此我们把学习率提高到 2.0（凭经验调出的二十倍，反映的是更小的梯度尺度）。

正如 :numref:`subsec_device_aware_trainer` 那样，只要有 GPU，`d2l.Trainer` 就会自动把训练调度到 GPU 上。

```{.python .input #lenet-training}
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
data = d2l.FashionMNIST(batch_size=128)
model = LeNet(lr=2.0)
trainer.fit(model, data)
```

30 轮之后，LeNet 的验证准确率大约达到 88%--90%。尽管参数不到三分之一，仍好过多层感知机的约 87%。

训练曲线（training curve）的开头也值得盯紧。结果完全取决于随机初始化：准确率有时立刻上升；在另一些运行里，它又停在随机水平（10%）上，损失（loss）在 $\ln 10 \approx 2.3$ 附近钉住几轮，然后突然起飞。在这段起始的平台期（plateau）里，网络对每一张图像给出的预测几乎是同一组均匀概率（probability）。四个 sigmoid 层走完之后，logit 里随输入变化的那一部分一开始小到还分不开各个类别。我们在下面的习题里量化这种信号消失（vanishing-signal）效应，也会在像素打乱的实验里再次碰到同一个平台期。

### 学到的特征（The Learned Features）

做 softmax 回归时，每个类别的权重可以直接画成一张 $28\times28$ 的模板（template）图像（:numref:`sec_softmax_scratch`）；多层感知机的每个隐藏单元也是在给固定的像素位置加权（:numref:`sec_mlp-implementation`）。卷积核不是这样。它不绑在任何一个特定像素上，只是一块 $5\times5$ 的权重，单独看很难解释。为了看清第一卷积层发现了什么，我们先从一个验证小批量里取出一只运动鞋（sneaker，类别 7）和一件衬衫（shirt，类别 6），放进含有两张图像的张量 `X`。

```{.python .input #lenet-the-learned-features-1}
X, y = trainer.prepare_batch(next(iter(data.val_dataloader())))
labels = d2l.numpy(y)
X = d2l.stack([X[int(np.argmax(labels == c))] for c in (7, 6)], 0)
```

接着让 `X` 穿过第一卷积层和它的 sigmoid 激活，取出六张 $28 \times 28$ 的特征 `maps`，以及学到的 $5 \times 5$ `kernels`。

```{.python .input #lenet-the-learned-features-2}
%%tab mxnet
maps = model.net[1](model.net[0](X))  # The first convolution and its sigmoid
images, maps = d2l.numpy(X[:, 0]), d2l.numpy(maps)
kernels = d2l.numpy(model.net[0].weight.data()[:, 0])  # Six 5x5 kernels
```

```{.python .input #lenet-the-learned-features-2}
%%tab pytorch
maps = model.net[1](model.net[0](X))  # The first convolution and its sigmoid
images, maps = d2l.numpy(X[:, 0]), d2l.numpy(maps)
kernels = d2l.numpy(model.net[0].weight[:, 0])  # Six 5x5 kernels
```

```{.python .input #lenet-the-learned-features-2}
%%tab tensorflow
layers = model.net.layers
maps = layers[1](layers[0](X))  # The first convolution and its sigmoid
# Channels-last to channels-first, so that maps[k, c] is one 28x28 map
images, maps = d2l.numpy(X[..., 0]), d2l.numpy(maps).transpose(0, 3, 1, 2)
kernels = d2l.numpy(layers[0].kernel)[:, :, 0].transpose(2, 0, 1)
```

```{.python .input #lenet-the-learned-features-2}
%%tab jax
layers = model.net.layers
maps = layers[1](layers[0](X))  # The first convolution and its sigmoid
# Channels-last to channels-first, so that maps[k, c] is one 28x28 map
images, maps = d2l.numpy(X[..., 0]), d2l.numpy(maps).transpose(0, 3, 1, 2)
kernels = d2l.numpy(layers[0].kernel[...])[:, :, 0].transpose(2, 0, 1)
```

六个 `kernels` 可以排在最上面一行，下面是输入 `images`，以及它们六张 sigmoid 之后的特征 `maps`。每个面板各自从自己的最小值（黑）缩放到最大值（白）。

```{.python .input #lenet-the-learned-features-3}
names = data.text_labels([7, 6])
axes = d2l.show_images(
    [kernels[0], *kernels, images[0], *maps[0], images[1], *maps[1]], 3, 7,
    titles=['', *[f'channel {c}' for c in range(1, 7)],
            names[0], *[''] * 6, names[1], *[''] * 6], cmap='gray')
axes[0].set_visible(False)  # No kernel above the input images
```

一次次训练下来，两类不同的特征图总会稳定出现。有些通道充当局部亮度或前景的检测器，复现出服装被填实的剪影（silhouette），要么是暗底上的亮色，要么极性相反。其余通道则沿着服装的轮廓（contour）选择性地亮起来，尤其是左侧或右侧的边界。看它们的 $5\times5$ 卷积核就知道是怎么做到的：亮的一列紧挨着暗的一列，正是 :numref:`subsec_edge_detection` 里那个手工的 $(1, -1)$ 竖直边缘卷积核在多行上的、学出来的近亲。早先，要让梯度下降（gradient descent）学到一个边缘滤波器，我们必须提供一张明确的目标边缘图；这里除了原始的服装像素和类别标签（label），什么都没给，LeNet 自己发现边缘和剪影是视觉分类用得上的构件。（六个通道上的角色具体怎么分，每次运行都不一样。）

### 打乱的像素（Shuffled Pixels）

比多层感知机高出 1 到 3 个百分点，这件事我们该看重多少？只看这个差距，它可能只是噪声（noise）：多层感知机的验证准确率从一轮到下一轮大约会波动一个点（:numref:`sec_mlp-implementation`），而 LeNet 在深度、激活函数（activation function）和学习率上也不相同。一次更干净的对照实验，去掉只有卷积才会利用的那一份信息：空间邻接（spatial adjacency）。回到本章引言里的思想实验，我们抽取 784 个像素位置的一个固定随机置换（permutation），并把完全相同的这一重排用到每一张训练图像和验证图像上。

```{.python .input #lenet-shuffled-pixels-1}
perm = np.random.permutation(28 * 28)  # One fixed order for every image

def shuffle_pixels(images):
    """Rearrange the 784 pixels of every image into the order perm."""
    return images.reshape(len(images), -1)[:, perm].reshape(images.shape)
```

现在用这个共享的置换 `perm`，对 `data_shuffled` 的训练划分（split）和验证划分里的每一张图像调用 `shuffle_pixels`。

```{.python .input #lenet-shuffled-pixels-2}
%%tab mxnet
data_shuffled = d2l.FashionMNIST(batch_size=128)
data_shuffled.train, data_shuffled.val = [
    data_shuffled.to_dataset(shuffle_pixels(images), labels)
    for images, labels in (data_shuffled.read(train=True),
                           data_shuffled.read(train=False))]
```

```{.python .input #lenet-shuffled-pixels-2}
%%tab pytorch
data_shuffled = d2l.FashionMNIST(batch_size=128)
for split in (data_shuffled.train, data_shuffled.val):
    split.data = shuffle_pixels(split.data)  # The stored 8-bit images
```

```{.python .input #lenet-shuffled-pixels-2}
%%tab tensorflow, jax
data_shuffled = d2l.FashionMNIST(batch_size=128)
data_shuffled.train, data_shuffled.val = [
    (shuffle_pixels(images), labels)
    for images, labels in (data_shuffled.train, data_shuffled.val)]
```

把 `data_shuffled` 的一个验证小批量画出来就可以确认：784 个像素坐标一经置换，认得出的服装轮廓就都没了，留下的图案在人眼看来纯是雪花噪点。

```{.python .input #lenet-shuffled-pixels-3}
data_shuffled.visualize(next(iter(data_shuffled.val_dataloader())))
```

多层感知机对这个置换完全视而不见，甚至不必重新训练就能说明原因：置换输入坐标，只不过重排了它第一个权重矩阵 $\mathbf{W}^{(1)}$ 的各行。每个权重都按同一分布、彼此独立地初始化，因此在打乱的像素上训练，和在原始图像上训练在统计上是一回事，准确率同样约为 87%。LeNet 则不然。打乱破坏了空间局部性（spatial locality）：每个 $5\times5$ 卷积核现在读到的，是随机散落在原始服装上的 25 个像素。我们用完全相同的设置，在打乱后的数据集（dataset）上重新训练 LeNet，并把两条验证曲线并排画出来。

```{.python .input #lenet-shuffled-pixels-4}
curves = {'pixels in place': trainer.history['val_acc']}
trainer.board.display = False
trainer.fit(LeNet(lr=2.0), data_shuffled)
curves['pixels shuffled'] = trainer.history['val_acc']
d2l.plot(list(range(1, trainer.max_epochs + 1)), list(curves.values()),
         'epoch', 'validation accuracy', legend=list(curves))
for name, acc in curves.items():  # A single epoch can land a point low
    print(f'{name}: {sum(acc[-5:]) / 5:.3f} averaged over the last 5 epochs')
```

在打乱的像素上，一次典型的运行里，LeNet 会下降几个百分点，落到大约 85%--86%，与多层感知机持平，或略低一点。空间上的邻域（neighborhood）结构一旦被破坏，LeNet 的优势就消失了。这确认它相对多层感知机的优势，直接来自卷积的归纳偏置（inductive bias）。

还要看到，开头那段停在随机水平的平台期在这里也会再出现，而且同样无法预料。在像素保持原序的图像上，它很少超过几轮；在打乱的图像上，一次不巧的初始化偶尔会让模型在这 30 轮的大部分时间里卡在随机水平附近，把最终准确率压得更低。这种不稳定来自叠了四个 sigmoid 激活，而不是来自像素排列本身；即便在那些立刻离开平台期的运行里，打乱像素上的 LeNet 也从不超过多层感知机。

最后，把 LeNet 接回 :numref:`sec_why-conv` 的对称性（symmetry）原则。理想中的图像分类器会有严格平移等变（translation-equivariant）的特征层，以及严格平移不变（translation-invariant）的输出，LeNet 却哪一条都没有严格做到：带填充的卷积在靠近图像边界处破坏等变性，池化只吸收那些仍留在同一个池化块里的平移（:numref:`sec_pooling`），而把最后的 $5\times5$ 特征图一展平，就会给每一个空间格（spatial cell）分配不同的稠密权重。因此 LeNet 对平移只有部分的容忍：Fashion-MNIST 上已经够用，因为每件服装都端正地居中；换到不受约束的场景，就不够了。

合在一起看，这两个实验说明：卷积神经网络可以用不到三分之一的参数追上并超过多层感知机，原因就在于权重共享（weight sharing）让每个卷积核把一种局部视觉模式只学一次，然后在网格的任何一处把它检测出来。在小小的 $28\times28$ 图像上，这份效率只是一点不大的额外好处；到了 :numref:`sec_why-conv` 里那些百万像素（megapixel）的照片，单个稠密层（dense layer）就要十亿个权重，同一条原则决定了模型到底还能不能被造出来。下一步的难题，是让深层卷积网络在大规模下*容易训练*。LeNet 那四个 sigmoid 层迟缓而飘忽的收敛（convergence），已经预示了现代架构为什么必须远远超出 1998 年。

## 小结

LeNet 把一个卷积编码器（它逐步用空间分辨率换更深的通道表示）和一个三层的全连接分类头配在一起。卷积层只持有 4% 的参数，却完成 86% 的乘加；仅仅第一个稠密层就占了 78% 的参数。训练设置与 :numref:`sec_mlp-implementation` 的多层感知机相同，都是 30 轮随机梯度下降。LeNet 在 Fashion-MNIST 上的验证准确率约 88%--90%（多层感知机约 87%），参数却不到三分之一，并且只凭类别标签就自己学出了剪影滤波器和竖直边缘滤波器。把像素位置打乱，这份增益就没了，空间局部性于是被单独分离出来，成为它的来源。与此同时，梯度要穿过四个 sigmoid 层，学习率就得大得多（2.0 而不是 0.1），训练开头也会出现无法预料的平台期。

编码器加分类头这张总蓝图今天仍然是根基，但 LeNet 几乎每一个组件后来都被换过：修正线性单元（rectified linear unit, ReLU）取代了 sigmoid，最大池化（max-pooling）和带步幅的卷积（strided convolution）取代了平均池化，全局平均池化（global average pooling, GAP）再接单独一个线性层（linear layer）取代了沉重的稠密头，归一化（normalization）层则稳定了深层训练。下一章从 AlexNet（:numref:`sec_alexnet`）讲起。网络在深度、宽度和分辨率上变大，我们逐一追溯这些架构上的进展。

## 练习

1. [code] **现代组件。** 用本节的训练设置，按下面的改动重新训练 `LeNet`，并把每个变体在 30 轮之后的验证准确率与 `LeNet` 比较。
    1. 用最大池化替换平均池化。
    1. 用 ReLU 替换 sigmoid 激活。如果损失发散（diverge），或者准确率停在随机水平，就把学习率降到训练能够成功，并报告你用的学习率。
    1. 两处改动一起做，把得到的网络称为现代化的 LeNet。准确率上的差别，大部分该算在哪一处改动上？
    1. ● 用模型在训练开始时的权重，对 `LeNet` 和现代化的 LeNet，测量损失关于第一个卷积核的梯度范数（norm），以及一个小批量上 logit 的标准差（standard deviation）。:numref:`subsec_xavier` 里对 Xavier 初始化的推导，假定输入的均值（mean）为零，并且没有非线性（nonlinearity）。用 sigmoid 输出的均值，以及它在 0 处的斜率（slope） $\sigma'(0) = 1/4$，解释你测到的数、`LeNet` 所需要的学习率，还有它在训练开头停在随机水平上的那些轮。
   :exlabel:`ex_lenet-modern-components`

2. [code] **原始的 MNIST。** 改编 `d2l.FashionMNIST`，写一个 `MNIST` 数据类，并用各自在 Fashion-MNIST 上所用的设置，在该数据集上训练 `LeNet` 和 :numref:`sec_mlp-implementation` 的多层感知机。:citet:`LeCun.Bottou.Bengio.ea.1998` 报告，LeNet-5 在 MNIST 上的测试错误率低于 1%。
    1. 把 `LeNet` 的验证错误率与这个数字比较。二者测的是同一批图像：和 Fashion-MNIST 一样，我们的验证集（validation set）就是该数据集的官方测试集（test set）。
    1. 对每个数据集，计算两个网络验证错误率的差和比值。:numref:`sec_fashion_mnist` 说，MNIST 会让模型类（model class）之间的差别不那么显眼。这两种度量是否各自都支持这句话？

3. [code] **更深的特征图。** 正文画了第一卷积层的特征图。
    1. 对训练好的 `LeNet`，在 sigmoid 之后显示第二卷积层的 16 张特征图。用两类容易混淆的验证图像，例如套衫（pullover）和外套（coat）。你还能说出一个通道在响应什么吗？哪些通道在这两个类别之间差别最大？
    1. 训练习题 :exref:`ex_lenet-modern-components` 里的现代化 LeNet，测量它两个卷积层在 ReLU 之后的最大激活。分别在 Fashion-MNIST 的验证图像上、在猫或汽车这类分布外（out-of-distribution）的照片上，以及在均匀随机噪声上测量。把每张照片转成 $28 \times 28$ 的灰度（grayscale）图像，并让每个输入都留在 $[0, 1]$ 里，也就是 `d2l.FashionMNIST` 的像素范围。照片和噪声的最大值，是落在验证图像上看到的范围之内，还是明显落在范围之外？

4. [code] **平移后的服装。** 正文认为 `LeNet` 对平移只有部分的容忍。
    1. 把每一张验证图像向右平移一个、两个和四个像素，空出来的列用 0 填上，并测量训练好的 `LeNet` 在每一组平移图像上的验证准确率。网络容忍哪些平移？把你看到的和两个池化层、以及稠密头联系起来。
    1. 解释为什么在训练图像的平移副本上训练 `LeNet`，即使它的卷积层在所有位置共享权重，也能提高平移后的验证图像上的准确率。

    *改编自 Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    第 6 章。*

5. [code] **稠密头。** ● :numref:`tab_lenet_cost` 表明，第一个全连接层持有 LeNet 78% 的参数。
    1. 把整个稠密头，从展平一直到输出层，换成全局平均池化，再接一个从 16 个单元到 10 个单元的线性层。这个网络现在有多少参数？训练之前先预测：验证准确率相对 `LeNet` 的变化会不会超过一个百分点；然后重新训练，再来比较。
    1. 另做一版：把展平后的 400 维卷积输出直接接到一个十路的线性输出层。这个网络有多少参数？重新训练，把两个精简头的准确率互相比较，也和你的预测比较。这个比较说明，LeNet 的容量（capacity）用在了哪里？

    *改编自 Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    第 6 章。*

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/73)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/74)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/275)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18000)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.6]{.kicker}

卷积神经网络（LeNet）<br>**卷积编码器 · 稠密头 · 参数与浮点运算的分配 · 学到的滤波器 · 像素打乱检验**
:::
:::

::: {.slide title="让空间卷积神经网络对上展平后的多层感知机（Pitting a Spatial CNN Against Our Flattened MLP）"}
[动机与 Fashion-MNIST 基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 §{num:chap_perceptrons} 章的多层感知机（$784 \to 256 \to 10$）：** 把 $28 \times 28$ 的图像展平，用 **$203{,}530$ 个参数**达到 $\approx 87\%$ 的验证准确率。
- **空间上的 LeNet-5：** 保留二维局部性，并在空间上共享 $5 \times 5$ 卷积核，以 **少 $3.3\times$ 的参数**（$61{,}706$）达到 **$\approx 88\text{--}90\%$**。
- **对照检验：** 再把全部 784 个像素做一次置换，把空间上的归纳偏置单独拆出来。
:::

::: {.col .fig .big}
@fig:ch06-cnn-mlp-vs-lenet-paradigm
:::
:::
:::

::: {.slide title="LeNet 的架构：编码器加上稠密头（The LeNet Architecture: Encoder Plus Dense Head）"}
[两个卷积块，后面是三个稠密层]{.kicker}

LeNet 分成一个**卷积编码器**（用空间分辨率 $28 \to 14 \to 10 \to 5$ 去换通道深度 $1 \to 6 \to 16$）和一个**稠密分类头**（$400 \to 120 \to 84 \to 10$）：

![](../img/lenet.svg){.nostretch width=92% fig-align="center"}

- **卷积块 1：** $5 \times 5$ 卷积（$1 \to 6$ 通道，$p=2, s=1$）$\to$ sigmoid $\to$ $2 \times 2$ 平均池化（$s=2$）。
- **卷积块 2：** $5 \times 5$ 卷积（$6 \to 16$ 通道，$p=0, s=1$）$\to$ sigmoid $\to$ $2 \times 2$ 平均池化（$s=2$）。
- **稠密头：** 展平（$16 \times 5 \times 5 = 400$）$\to$ 全连接（$120$）$\to$ sigmoid $\to$ 全连接（$84$）$\to$ sigmoid $\to$ 全连接（$10$）。
:::

::: {.slide title="1998 年的 LeNet-5 与我们的教学用 LeNet（Historical LeNet-5 (1998) vs. Our Pedagogical LeNet）"}
[为什么第一层在 28×28 的图像上用填充 p = 2]{.kicker}

::: {.cols .vc}
::: {.col}
- **Conv1 上的填充 $p = 2$：** 把 $28 \times 28$ 的 Fashion-MNIST 图像垫成 $32 \times 32$，以对准 1998 年论文的 $32 \times 32$ 输入网格。
- **简化了的基本运算：** 用标准的 sigmoid $\sigma(x)$、不带参数的 $2 \times 2$ 平均池化，以及 $6 \to 16$ 的全对全（all-to-all）Conv2 连接；输出则用线性的 softmax 交叉熵，而不用欧氏径向基函数单元。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet5-1998-vs-modern
:::
:::
:::

::: {.slide title="把 LeNet 写成一个 Sequential 模块（Implementing LeNet as a Sequential Module）"}
[Xavier 均匀初始化，以及 Sequential 里的层堆叠]{.kicker}

全部权重按 Xavier 初始化，编码器与稠密头放进同一个 `Sequential`：

@lenet-2
:::

::: {.slide title="逐层追踪 LeNet 里的张量形状（Tracing Tensor Shapes Through LeNet）" layout="tall-output"}
[空间逐层变小，通道逐层变多]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-3
:::

::: {.col .fig .narrow}
![](../img/lenet-vert.svg){.nostretch width=42% fig-align="center"}
:::
:::
:::

::: {.slide title="参数待在哪里，浮点运算发生在哪里（Where Parameters Live vs. Where FLOPs Happen）"}
[卷积神经网络在内存与计算上的根本不对称]{.kicker}

::: {.cols .vc}
::: {.col}
- **卷积（参数占 $4.2\%$，乘加占 $85.9\%$）：** Conv1（$156$ 个参数）和 Conv2（$2{,}416$ 个参数）把每个权重在 $784$ 个和 $100$ 个空间位置上复用（$357{,}600$ 次乘加（multiply-accumulate, MAC））。
- **稠密头（参数占 $95.8\%$，乘加占 $14.1\%$）：** `Dense1`（$400 \to 120$）持有**全部权重的 $78\%$**（$48{,}120$），但每张图像只算一次。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-param-flop-asymmetry
:::
:::
:::

::: {.slide title="陷阱：四个 sigmoid 与梯度消失（Pitfall: Four Sigmoids and Vanishing Gradients）"}
[为什么 LeNet 要用学习率 2.0，而不是多层感知机的 0.1]{.kicker}

::: {.cols .vc}
::: {.col}
- **导数的上限 $\sigma'(x) \le \tfrac{1}{4}$：** Conv1 的梯度带着四个 $\sigma'$ 因子，乘积至多是 $(1/4)^4 = 1/256$。
- **开头 $\ln 10 \approx 2.30$ 的平台期：** sigmoid 挤在 $0.5$ 附近，训练一开始就把 logit 的方差（variance）压扁。
- **补偿：** 经典 LeNet 需要 $\eta = 2.0$（比 ReLU 多层感知机的 $\eta = 0.1$ 高 $20\times$）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-sigmoid-gradient-attenuation
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上训练 LeNet（Training LeNet on Fashion-MNIST）"}
[小批量随机梯度下降 30 轮（批量大小 128，学习率 = 2.0）]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-training

- **轨迹：** 平台期有多长取决于初始化，$\mathcal{L} \approx 2.30$（从没有，到几轮都可能）。过后验证准确率达到 **$\approx 88\text{--}90\%$**（参数比多层感知机少 $3.3\times$）。
:::

::: {.col .fig}
@fig:ch06-cnn-lenet-training-trajectory
:::
:::
:::

::: {.slide title="取出第一层的卷积核与特征图（Extracting First-Layer Kernels and Feature Maps）"}
[在验证集的一只运动鞋和一件衬衫上看 Conv1]{.kicker}

不同于稠密层那种 $28 \times 28$ 的全局模板，Conv1 学的是六个 $5 \times 5$ 的局部卷积核。为了看出每个通道在检测什么，我们在一只运动鞋和一件衬衫上，取出学到的 $6$ 个 $5 \times 5$ 卷积核，以及 sigmoid 之后的 $28 \times 28$ 特征图：

@lenet-the-learned-features-1

@lenet-the-learned-features-2
:::

::: {.slide title="看见 LeNet 学到的边缘与剪影滤波器（Visualizing LeNet's Learned Edge & Silhouette Filters）"}
[有方向的边缘检测器，只从类别标签里长出来]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-the-learned-features-3
:::

::: {.col .fig}
@fig:ch06-cnn-lenet-filter-families
:::
:::
:::

::: {.slide title="对照实验：像素打乱检验（Controlled Experiment: The Pixel-Shuffling Test）"}
[用一个固定的随机置换拆掉空间邻接]{.kicker}

::: {.cols .vc}
::: {.col}
@lenet-shuffled-pixels-1

@lenet-shuffled-pixels-2

- **多层感知机的不变性：** $(\mathbf{X}\mathbf{P})\mathbf{W}^{(1)} = \mathbf{X}(\mathbf{P}\mathbf{W}^{(1)})$ 只是把独立同分布（independent and identically distributed, i.i.d.）的初始行做了置换（$\approx 87\%$）。
- **卷积神经网络的局部性被拆掉：** 每个 $5 \times 5$ 窗口读到的是 25 个散落的像素。
:::

::: {.col .fig}
@fig:ch06-cnn-pixel-shuffle-invariance
:::
:::
:::

::: {.slide title="像素打乱之后的 Fashion-MNIST 服装（Visualizing Pixel-Shuffled Fashion-MNIST Garments）"}
[信息量一样，局部几何是零]{.kicker}

每一张置换后的图像，仍以同一套坐标顺序装着完全相同的 784 个像素强度，可在人看来却像纯粹的白噪声（white noise）：

@lenet-shuffled-pixels-3
:::

::: {.slide title="原序像素与打乱像素：空间先验（Ordered vs. Shuffled Pixels: The Spatial Prior）"}
[在打乱的 Fashion-MNIST 上重新训练 LeNet]{.kicker}

@-lenet-shuffled-pixels-4
:::

::: {.slide title="原序像素与打乱像素：空间先验（续）（Ordered vs. Shuffled Pixels: The Spatial Prior (cont.)）"}
[在打乱的 Fashion-MNIST 上重新训练 LeNet]{.kicker}

::: {.cols .vc}
::: {.col}
@!lenet-shuffled-pixels-4

- **归纳偏置被单独拆出来：** 毁掉二维空间局部性之后，LeNet 下降 $3\text{--}4$ 个点（$\approx 85\text{--}86\%$），相对多层感知机的增益也就没了。
:::

::: {.col .fig}
@fig:ch06-cnn-ordered-vs-shuffled-acc
:::
:::
:::

::: {.slide title="LeNet 在哪里够不上平移不变（Where LeNet Falls Short of Shift Invariance）"}
[边界效应、局部的池化块，以及展平后的稠密头]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 填过的边界：** 靠近画框的平移会改变 Conv1 里 0 的个数（$p=2$）。
- **2. 局部池化块：** 峰值一旦跨过块的边界，$2 \times 2$ 平均池化就发生跳跃。
- **3. 展平后的稠密头（$400 \to 120$）：** 给 $5 \times 5$ 的每一个空间格各分一组权重。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-shift-breakers
:::
:::
:::

::: {.slide title="三十年：从 LeNet 到现代卷积神经网络（Thirty Years of Evolution: LeNet to Modern CNNs）"}
[蓝图仍是编码器加头，组件已经换过]{.kicker}

::: {.cols .vc}
::: {.col}
- **信号传播：** 现代卷积神经网络用 **ReLU/GELU + He 初始化（He initialization） + 批量归一化（batch normalization, BatchNorm）/层归一化（layer normalization, LayerNorm） + 残差跳跃（residual skip）** 换下 sigmoid + Xavier，于是 $(1/4)^L$ 那种梯度衰减（gradient attenuation）就没有了。
- **下采样（downsampling）与头：** 步幅为 2 的卷积和**全局平均池化**换下了平均池化，也换下了三层稠密头。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-to-modern-evolution
:::
:::
:::

::: {.slide title="概念检查：LeNet 的架构与开销（Concept Check: LeNet Architecture & Cost）"}
[概念检查]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 全局平均池化头：** 把 `Flatten + 3 Dense`（$59{,}134$ 个参数）换成全局平均池化（$16 \times 5 \times 5 \to 16$）再加一个 $16 \to 10$ 的线性层（$170$ 个参数），LeNet 的参数总量削减 $22.5\times$（$61{,}706 \to 2{,}742$）。
- **2. 换成 ReLU 之后为什么要降低学习率：** ReLU 在 $x>0$ 时斜率为 1（$\sigma' = 1$），四个 $\sigma' \le \tfrac{1}{4}$ 的因子不再存在，于是 $\eta = 2.0$ 会让训练爆炸。
:::

::: {.col .fig .big}
@fig:ch06-cnn-lenet-vs-gap-head
:::
:::
:::

::: {.slide title="小结与要点：多层感知机对上 LeNet（Summary & Key Takeaways: MLP vs. LeNet）"}
[本节与全章的综合]{.kicker}

| 指标 / 组件 | 第 §{num:chap_perceptrons} 章的多层感知机（$784 \to 256 \to 10$） | 经典 LeNet（1998 年的布局） | 现代卷积神经网络（第 §{num:chap_modern_cnn} 章预览） |
|---|---|---|---|
| **参数** | $203{,}530$（第 1 层占 $98.6\%$） | **$61{,}706$**（卷积 $4.2\%$，稠密 $95.8\%$） | 瓶颈（bottleneck）+ 全局平均池化头 |
| **每张图像的乘加** | $\approx 203{,}000$ | **$416{,}520$**（$85.9\%$ 在卷积层） | 由空间卷积层主导 |
| **激活与学习率** | ReLU，$\eta = 0.1$ | sigmoid（$\sigma' \le 1/4$），$\eta = 2.0$ | ReLU / GELU + 批量归一化 / 层归一化 |
| **下采样与头** | 无（一开始就把输入展平） | $2 \times 2$ 平均池化 + 三层稠密头 | 带步幅的卷积 / 最大池化 + 全局平均池化 |
| **Fashion-MNIST（原序）** | $\approx 87\%$ | **$\approx 88\text{--}90\%$**（参数少 $3.3\times$） | 更深的残差阶段下 > 92% |
| **Fashion-MNIST（打乱）** | $\approx 87\%$（置换不变（permutation-invariant）） | **$\approx 85\text{--}86\%$**（局部性被破坏） | 没有空间网格时急剧下降 |
:::
