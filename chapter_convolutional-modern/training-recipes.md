```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 卷积网络的现代训练配方（Modern Training Recipes for Convnets）
:label:`sec_training_recipes`

本章里，我们一直刻意把每一节内部的训练过程（training procedure）保持不变，好让准确率（accuracy）的差别能够归因于架构（architecture）。即便在这样的受控条件下，仅仅改变峰值学习率（learning rate），就使 VGG 的准确率变动了 1.5 个百分点（:numref:`sec_blocks`）。已发表的基准（benchmark）往往远没有这么受控：新提出的网络用最新的优化（optimization）与正则化（regularization）技巧来训练，再去和一份经典基线（baseline）比较，而那份基线的准确率抄自多年前的论文。所报告的突破里，究竟有多少真正来自*训练配方（training recipe）*（优化器（optimizer）、学习率调度（learning-rate schedule）、数据增广（data augmentation）、正则化，以及训练时长），而不是来自架构本身？

ResNet-50 是我们在 :numref:`sec_resnet` 里搭建的 ResNet-18 更深的姊妹网络，它给出一个鲜明的回答。:citet:`wightman2021resnet` 没有改动 2015 年这一架构的任何一层（layer），只用 2020 年代初的训练做法重新训练了 ResNet-50，把它在 ImageNet 上的 top-1 准确率从 76.1% 提高到 80.4%——整整 4.3 个百分点的跃升，完全由训练配方推动。这一增益与其间多年发表的许多新架构所声称的改进相当，甚至更大。因此，每当一篇论文声称相对一份用过时配方训练的基线赢了两个百分点，我们就分不清功劳该归架构，还是该归配方。

本节考察 2015 年到 2022 年之间改变了什么，用几行代码实现每一项核心成分，并让同一套 ResNet-18 分别在经典配方和现代配方下训练，直接观察差别。这些技术没有一项绑在卷积（convolution）上：完全同一套工具也支撑着现代的 Transformer 训练，因此本节是现代深度学习（deep learning）实践的一块通用基础。

```{.python .input #training-recipes-training-recipes-matter}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #training-recipes-training-recipes-matter}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #training-recipes-training-recipes-matter}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #training-recipes-training-recipes-matter}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #training-recipes-modern-training-recipes-for-convnets-1}
%%tab mxnet
import mxnet as mx
import random
```

```{.python .input #training-recipes-modern-training-recipes-for-convnets-1}
%%tab pytorch
import random
```

## 从 2015 年到 2022 年的训练配方（Training Recipes from 2015 to 2022）

2015 年最初的 ResNet 配方已经经过仔细调节：带动量（momentum）的随机梯度下降（stochastic gradient descent, SGD）（:numref:`sec_efficient_cnns`）、权重衰减（weight decay）、阶梯衰减（step decay）（除以 10，一共两次），以及随机裁剪（random cropping）与水平翻转（horizontal flip） :cite:`He.Zhang.Ren.ea.2016`。随后的几年里，研究者把这条流水线（pipeline）的每一处都重新考察了一遍——先逐项单独考察，再做大规模的系统性组合 :cite:`He.Zhang.Zhang.ea.2019,wightman2021resnet`。:numref:`tab_recipe_2015_2022` 把 2015 年的基线与一套有代表性的 2020 年代初配方对照列出；每一种新成分，我们紧接着就拆开并实现。

:2015 年的一套 ImageNet 配方，以及 2020 年代初一套有代表性的高准确率配方。后一列并不是通用标准；强的配方仍随模型（model）与计算预算而不同。
:label:`tab_recipe_2015_2022`

| 成分 | 2015 年的配方 | 2022 年的配方 |
|:--|:--|:--|
| 优化器 | 带动量的 SGD | AdamW 或 LAMB；调好的 SGD 仍然有竞争力 |
| 调度 | 阶梯衰减（除以 10，一共两次） | 带线性预热（warmup）的余弦衰减（cosine decay） |
| 增广 | 随机裁剪、水平翻转 | RandAugment、Mixup、CutMix、随机擦除（random erasing） |
| 正则化 | 权重衰减 | 另加标签平滑（label smoothing）、随机深度（stochastic depth） |
| 时长 | 90 轮（epoch） | 300 到 600 轮 |
| 用于评估的权重 | 最终权重 | 权重的指数移动平均（exponential moving average, EMA） |

读 :numref:`tab_recipe_2015_2022` 时，有两点必须抓住。第一，表中各行彼此紧密作用，而不是各自孤立地起作用。更强的数据增广和正则化使训练目标（training objective）更难拟合，于是需要多得多的训练轮数——这解释了训练调度为何从 90 轮增长到 300--600 轮。正则化的强度必须与训练时长一起放大：把很重的增广堆到一次短训练上，准确率常常会受到*损害*，不如一套更轻的配方。

第二，优化器那一行表示可选项变多了，而不是一条放之四海而皆准的规定。像 Adam 这样的自适应优化器（adaptive optimizer）（完整的讨论见 :numref:`chap_optimization`）用梯度幅度（magnitude）的一份运行估计来归一化每个参数（parameter）的梯度（gradient），使每个坐标（coordinate）的更新大致都处在学习率的尺度上。经典实现把权重衰减先折进梯度，再做这一重缩放，无意间扭曲了惩罚（penalty）。*AdamW* :cite:`Loshchilov.Hutter.2019` 把权重衰减从自适应梯度步中解耦，直接把每个权重缩小一个比例，该比例等于学习率乘以衰减系数——这一处干净的修正，使自适应优化器在各项视觉基准上都能与仔细调好的 SGD 相竞争。（LAMB 是 AdamW 面向大批量（large-batch）的近亲。上面那个达到 80.4% 的 ResNet-50 就是用它训练的，共 600 轮，损失是二元交叉熵损失（binary cross-entropy loss），而且没有做权重平均（weight averaging）。这里我们用不到它。）

## 实现这些成分（Implementing the Ingredients）

每一种现代成分都只需要几行代码。下面我们实现标签平滑、带预热的余弦调度（cosine schedule）、Mixup、随机深度，以及指数权重平均。（RandAugment :cite:`cubuk2020randaugment` 略去不写：它以调好的强度，把标准图像变换排成随机序列来用；实践中它就是一次预处理（preprocessing）库的调用，价值在于调节，而不在于实现。）

### 标签平滑（Label Smoothing）

在以独热（one-hot）为目标的标准交叉熵下，一个已经分对的样本（example），其损失会随着真实类别（class）的 logit 趋向 $+\infty$ 而无下界地下降。因为没有任何有限的 logit 能使目标达到最小，网络被持续推向极端而校准（calibration）很差的置信度（confidence）。*标签平滑* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` 抑制这一点的办法，是用一个软化了的分布替换硬的独热目标：在真实类别 $y$ 上放权重 $1-\epsilon$，并把 $\epsilon$ 均匀摊到全部 $K$ 个类别上。把 $p_k$ 记为预测的 softmax 概率（probability），逐样本的损失就是

$$
l_\epsilon = -(1-\epsilon) \log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k.
$$
:eqlabel:`eq_label_smoothing`

第一项是乘上 $1-\epsilon$ 的普通交叉熵，第二项则惩罚把任何一个类别概率推向零。损失在 $p_y = 1-\epsilon+\epsilon/K$、并且当 $k \neq y$ 时 $p_k = \epsilon/K$ 处达到最小，这对应着 logit 之间一个干净、有限的间隔（margin）。看一个已经很有把握、而且预测正确的结果，在未平滑与做了平滑的交叉熵下分别如何：

```{.python .input #training-recipes-label-smoothing}
%%tab mxnet
def smoothed_ce(Y_hat, y, epsilon):
    """Label-smoothed cross-entropy of each example."""
    log_p = npx.log_softmax(Y_hat)
    return -(1 - epsilon) * npx.pick(log_p, y) - epsilon * log_p.mean(axis=1)

logits, y = mnp.array([[10.0, 0.0, 0.0]]), mnp.array([0])
for epsilon in (0.0, 0.1):
    loss = float(smoothed_ce(logits, y, epsilon))
    print(f'epsilon={epsilon}: loss={loss:.4f}')
```

```{.python .input #training-recipes-label-smoothing}
%%tab pytorch
logits, y = d2l.tensor([[10.0, 0.0, 0.0]]), d2l.tensor([0])
for epsilon in (0.0, 0.1):
    loss = F.cross_entropy(logits, y, label_smoothing=epsilon)
    print(f'epsilon={epsilon}: loss={float(loss):.4f}')
```

```{.python .input #training-recipes-label-smoothing}
%%tab tensorflow
logits, Y = tf.constant([[10.0, 0.0, 0.0]]), tf.one_hot([0], 3)
for epsilon in (0.0, 0.1):
    loss = tf.keras.losses.categorical_crossentropy(
        Y, logits, from_logits=True, label_smoothing=epsilon)
    print(f'epsilon={epsilon}: loss={float(loss[0]):.4f}')
```

```{.python .input #training-recipes-label-smoothing}
%%tab jax
logits, Y = jnp.array([[10.0, 0.0, 0.0]]), jax.nn.one_hot(jnp.array([0]), 3)
for epsilon in (0.0, 0.1):
    loss = optax.softmax_cross_entropy(logits,
                                       optax.smooth_labels(Y, epsilon))
    print(f'epsilon={epsilon}: loss={float(loss[0]):.4f}')
```

当 $\epsilon = 0.1$ 时，损失从 0.0001 跳到 0.67。对三个类别而言，平滑后损失可能达到的最小值大约是 0.29，出现在胜出的 logit 领先其余大约 3.3 的时候。因此间隔为 10 会被当成过度自信而受到惩罚，梯度方向反过来，把极端的 logit 拉回到一个适中的间隔，而不是把它们推得更开。

### 带预热的余弦调度（Cosine Schedules with Warmup）

传统的阶梯调度把学习率恒定保持几十轮，然后突然降为原来的十分之一——下降发生在哪一轮，就成了额外要调的超参数（hyperparameter）。现代的默认做法 :cite:`Loshchilov.Hutter.2016` 从 AlexNet 起就已经熟悉（:numref:`sec_alexnet`）：在 $t_\textrm{w}$ 步上从 0 线性*预热*到峰值学习率 $\eta_0$，再接一段光滑的半余弦*衰减*，到第 $T$ 步降到 0。预热除了防止早期发散（divergence），还让批量归一化（batch normalization）的运行统计量以及自适应优化器的矩（moment），在全尺寸的步开始之前有时间稳定下来；余弦衰减则把突然下降的阈值（threshold）一并去掉。下面我们把 `step_decay`（30 轮，其中两轮预热）与 `d2l.cosine_warmup`（45 轮，三轮预热）画在一起，每轮 79 个小批量（minibatch），与本节后面实验所用的时长完全一致。

```{.python .input #training-recipes-cosine-schedules-with-warmup}
def step_decay(t, num_steps, warmup_steps):
    """Recipe A: linear warmup, then divide by 10 at 60% and 85% of steps."""
    warmup = min((t + 1) / warmup_steps, 1)
    return warmup * 0.1 ** sum(t >= int(f * num_steps) for f in (0.6, 0.85))

steps_per_epoch = 79
steps_a = list(range(30 * steps_per_epoch))  # Recipe A: 30 epochs
steps_b = list(range(45 * steps_per_epoch))  # Recipe B: 45 epochs
d2l.plot([[t / steps_per_epoch for t in steps_a],
          [t / steps_per_epoch for t in steps_b]],
         [[step_decay(t, len(steps_a), 2 * steps_per_epoch) for t in steps_a],
          [float(d2l.cosine_warmup(t, len(steps_b), 3 * steps_per_epoch))
           for t in steps_b]],
         xlabel='epoch', ylabel='learning rate / base rate',
         legend=['step decay (30 epochs)', 'cosine decay (45 epochs)'])
```

### 混合（Mixup）

*Mixup* :cite:`zhang2018mixup` 通过在成对训练样本的凸组合（convex combination）上训练，来正则化分类器（classifier）。对每个小批量，它抽取混合系数 $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$，再把每个样本 $i$ 与一个随机打乱后的配对样本 $j$ 配在一起，构造

$$
\begin{aligned}
\tilde{\mathbf{x}} &= \lambda \mathbf{x}_i + (1-\lambda) \mathbf{x}_j, \\
\tilde{\mathbf{y}} &= \lambda \mathbf{y}_i + (1-\lambda) \mathbf{y}_j,
\end{aligned}
$$
:eqlabel:`eq_mixup`

其中 $\mathbf{y}_i$ 与 $\mathbf{y}_j$ 是独热类别向量（vector），因此 $\tilde{\mathbf{y}}$ 是一个软目标分布。因为交叉熵对其目标分布是线性的，在 $\tilde{\mathbf{y}}$ 上的损失等于针对 $y_i$ 与 $y_j$ 的两份交叉熵以 $\lambda$ 与 $1-\lambda$ 为权重的和，算起来更简单，也更快。鼓励预测在训练样本对之间线性插值（interpolate），可以抑制围绕单个点的尖锐记忆（memorization）。在通常较小的取值（$\alpha \in [0.1, 0.2]$）下，Beta 分布集中在 0 和 1 附近，于是大多数小批量只受到轻微扰动，少数则被强烈地混合。下面我们实现 `mixup`：每个小批量共用一个 $\lambda$，并把它保存到 `d2l`，供 :numref:`sec_convnext` 复用。

```{.python .input #training-recipes-mixup-1}
%%tab mxnet
def mixup(X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    lam = random.betavariate(alpha, alpha)
    perm = d2l.tensor(random.sample(range(X.shape[0]), X.shape[0]),
                      dtype='int32', device=X.device)
    return lam * X + (1 - lam) * X[perm], y, y[perm], lam
```

```{.python .input #training-recipes-mixup-1}
%%tab pytorch
def mixup(X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    lam = random.betavariate(alpha, alpha)
    perm = torch.randperm(X.shape[0], device=X.device)
    return lam * X + (1 - lam) * X[perm], y, y[perm], lam
```

```{.python .input #training-recipes-mixup-1}
%%tab tensorflow
def mixup(X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    g1, g2 = tf.random.gamma([], alpha), tf.random.gamma([], alpha)
    lam = g1 / (g1 + g2)  # Beta(alpha, alpha) as a ratio of Gammas
    perm = tf.random.shuffle(tf.range(tf.shape(X)[0]))
    return (lam * X + (1 - lam) * tf.gather(X, perm),
            y, tf.gather(y, perm), lam)
```

```{.python .input #training-recipes-mixup-1}
%%tab jax
def mixup(key, X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    key_lam, key_perm = jax.random.split(key)
    lam = jax.random.beta(key_lam, alpha, alpha)
    perm = jax.random.permutation(key_perm, X.shape[0])
    return lam * X + (1 - lam) * X[perm], y, y[perm], lam
```

为了把效果看得清楚，我们用 $\alpha = 2$ 去混合一个 Fashion-MNIST 服装的小批量。这个取值把 $\lambda$ 集中在 0.5 附近（训练时用的 $\alpha$ 小得多）。上面一行是原始图像，下面一行是它们叠加后的混合。

```{.python .input #training-recipes-mixup-2}
%%tab mxnet
data = d2l.FashionMNIST(batch_size=8)
X, y = next(iter(data.train_dataloader()))
X_mix, y_a, y_b, lam = mixup(X, y, alpha=2.0)
d2l.show_images(mnp.concatenate([X, X_mix]).squeeze(axis=1), 2, 8)
print(f'lambda = {lam:.2f}')
```

```{.python .input #training-recipes-mixup-2}
%%tab pytorch
data = d2l.FashionMNIST(batch_size=8)
X, y = next(iter(data.train_dataloader()))
X_mix, y_a, y_b, lam = mixup(X, y, alpha=2.0)
d2l.show_images(torch.cat([X, X_mix]).squeeze(1), 2, 8)
print(f'lambda = {lam:.2f}')
```

```{.python .input #training-recipes-mixup-2}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=8)
X, y = next(iter(data.train_dataloader()))
X_mix, y_a, y_b, lam = mixup(X, y, alpha=2.0)
d2l.show_images(tf.squeeze(tf.concat([X, X_mix], axis=0), -1), 2, 8)
print(f'lambda = {float(lam):.2f}')
```

```{.python .input #training-recipes-mixup-2}
%%tab jax
data = d2l.FashionMNIST(batch_size=8)
X, y = map(jnp.asarray, next(iter(data.train_dataloader())))
X_mix, y_a, y_b, lam = mixup(d2l.get_key(), X, y, alpha=2.0)
d2l.show_images(jnp.concatenate([X, X_mix]).squeeze(-1), 2, 8)
print(f'lambda = {float(lam):.2f}')
```

因为 Mixup 会造出真实照片里从不出现的、幽灵般的双重曝光，*CutMix* :cite:`yun2019cutmix` 改为在空间上混合：从一张图像里切下一块矩形图像块（patch），贴到另一张上，并按这块图像块的面积比例混合标签（label），使每个像素在局部上都仍然真实。许多现代视觉配方会在小批量与小批量之间，随机地在 Mixup 和 CutMix 之间交替（见下面的练习）。

### 随机深度（Stochastic Depth）

暂退法（dropout）（:numref:`sec_dropout`）在训练时把单个激活（activation）随机置零，*随机深度* :cite:`huang2016stochasticdepth` 则随机丢掉整条残差分支（residual branch）：以概率 $p$，一个块的残差分支被旁路，该块把输入原样送出，实际上是在训练一组更浅子网络的集成（ensemble）。残差连接（residual connection）使这样做是安全的，因为恒等捷径（identity shortcut）始终让信号继续流动。对于计算 $\mathbf{x} + f(\mathbf{x})$ 的块，随机深度把这条分支替换为

$$
\mathbf{x} + \frac{b}{1 - p} f(\mathbf{x}), \qquad b \sim \mathrm{Bernoulli}(1-p).
$$
:eqlabel:`eq_stochastic_depth`

和倒置暂退（inverted dropout）一样，乘上 $1/(1-p)$ 使训练时期望（expectation）的分支输出保持不变，因此评估时不必再重缩放。现代实现为小批量里的每个样本独立抽取 $b$（下面的 `drop_path`，保存到 `d2l` 供 ConvNeXt 使用）。我们子类化 `d2l.Residual`（:numref:`sec_resnet`），在加上捷径之前丢掉残差分支；在训练模式下以 $p = 0.5$ 把 1,000 个随机输入送过这个块，全部输出里大约一半应当与 $\mathrm{ReLU}(\mathbf{x})$ 完全相同。

:begin_tab:`mxnet`
MXNet 把训练模式放在一个全局标志里，网络运行时 `npx.dropout` 会读取它，在混合化（hybridize）之后的网络内部也是如此。MXNet 的 `drop_path` 就是每个样本抽取一次的暂退，因此不接收 `training` 参数。
:end_tab:

```{.python .input #training-recipes-stochastic-depth}
%%tab mxnet
def drop_path(Y, p):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if p == 0:
        return Y
    # Dropout with one draw per example (shared along all other axes); it
    # reads the training mode at run time, also when hybridized
    return npx.dropout(Y, p=p, axes=tuple(range(1, Y.ndim)))

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    def __init__(self, num_channels, p):
        super().__init__(num_channels)
        self.p = p

    def forward(self, X):
        Y = self.bn2(self.conv2(npx.relu(self.bn1(self.conv1(X)))))
        return npx.relu(X + drop_path(Y, self.p))

blk, X = StochasticResidual(3, p=0.5), mnp.random.normal(size=(1000, 3, 8, 8))
blk.initialize()
with autograd.train_mode():
    Y = blk(X)
dropped = (Y == npx.relu(X)).reshape(1000, -1).all(axis=1).mean()
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

```{.python .input #training-recipes-stochastic-depth}
%%tab pytorch
def drop_path(Y, p, training):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if not training or p == 0:
        return Y
    shape = (Y.shape[0],) + (1,) * (Y.ndim - 1)  # One draw per example
    keep = torch.rand(shape, device=Y.device) > p
    return Y * keep / (1 - p)

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    def __init__(self, num_channels, p):
        super().__init__(num_channels)
        self.p = p

    def forward(self, X):
        Y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(X)))))
        return F.relu(X + drop_path(Y, self.p, self.training))

blk, X = StochasticResidual(3, p=0.5), torch.randn(1000, 3, 8, 8)
Y = blk(X)  # A module is in training mode until .eval() is called
dropped = (Y == F.relu(X)).flatten(1).all(1).float().mean()
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

```{.python .input #training-recipes-stochastic-depth}
%%tab tensorflow
def drop_path(Y, p, training):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if not training or p == 0:
        return Y
    shape = [tf.shape(Y)[0]] + [1] * (len(Y.shape) - 1)
    keep = tf.random.uniform(shape) > p
    return Y * tf.cast(keep, Y.dtype) / (1 - p)

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    def __init__(self, num_channels, p):
        super().__init__(num_channels)
        self.p = p

    def call(self, X, training=False):
        Y = tf.nn.relu(self.bn1(self.conv1(X), training=training))
        Y = self.bn2(self.conv2(Y), training=training)
        return tf.nn.relu(X + drop_path(Y, self.p, training))

blk, X = StochasticResidual(3, p=0.5), tf.random.normal((1000, 8, 8, 3))
Y = blk(X, training=True)
same = tf.reduce_all(tf.reshape(Y == tf.nn.relu(X), (1000, -1)), axis=1)
dropped = tf.reduce_mean(tf.cast(same, tf.float32))
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

```{.python .input #training-recipes-stochastic-depth}
%%tab jax
def drop_path(key, Y, p, training):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if not training or p == 0:
        return Y
    shape = (Y.shape[0],) + (1,) * (Y.ndim - 1)  # One draw per example
    keep = jax.random.bernoulli(key, 1 - p, shape)
    return Y * keep / (1 - p)

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    deterministic: bool

    def __init__(self, num_channels, p, rngs=None):
        rngs = (nnx.Rngs(params=d2l.get_key(), drop_path=d2l.get_key())
                if rngs is None else rngs)
        super().__init__(num_channels, rngs=rngs)
        self.p, self.deterministic, self.rngs = p, False, rngs

    def set_view(self, *, deterministic):  # The Trainer switches this
        self.deterministic = deterministic

    def __call__(self, X):
        Y = self.bn2(self.conv2(nnx.relu(self.bn1(self.conv1(X)))))
        Y = drop_path(self.rngs.drop_path(), Y, self.p,
                      not self.deterministic)
        return nnx.relu(X + Y)

blk = StochasticResidual(3, p=0.5)
X = jax.random.normal(d2l.get_key(), (1000, 8, 8, 3))
Y = blk(X)
dropped = jnp.all(Y == nnx.relu(X), axis=(1, 2, 3)).mean()
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

在深的架构里，丢弃概率 $p$ 通常从最前面那个块的 0，线性升到最深那个块的峰值 0.1--0.5。注意，逐样本的掩码（mask）仍会先把每一条分支都算完，再把被丢掉的样本置零，因此它带来正则化，却不会加快训练；最初的逐小批量做法每个块只抽一个 $b$，被丢掉的分支可以整个跳过，从而省下计算。

### 对权重取平均（Averaging Weights）

:numref:`tab_recipe_2015_2022` 的最后一行，以几乎为零的额外代价换来更干净的泛化（generalization）。训练接近结束时，小批量噪声使参数在一个低损失盆地（basin）的底部来回弹跳，因此把近期的迭代（iterate）平均起来，会比任何一个单独的检查点（checkpoint）更靠近盆地中央。*随机权重平均（stochastic weight averaging, SWA）* :cite:`Izmailov.Podoprikhin.Garipov.ea.2018` 在训练后期对快照（snapshot）做均匀平均，而现代视觉配方通常维护一份*指数移动平均*，也就是批量归一化对其运行统计量所用的同一条递推（:numref:`sec_batch_norm`）。每一步优化器更新之后，可训练参数的一份*影子副本（shadow copy）* $\bar{\theta}$ 以衰减 $\rho$ 把最新权重 $\theta$ 掺进来：

$$
\bar{\theta} \leftarrow \rho \bar{\theta} + (1-\rho) \theta.
$$
:eqlabel:`eq_ema`

$k$ 步之前的参数带着权重 $(1-\rho)\rho^k$，有效平均范围大约是 $1/(1-\rho)$ 步（$\rho = 0.99$ 时为 100 步）。优化照常继续更新 $\theta$，评估时则换上 $\bar{\theta}$。（因为批量归一化的运行统计量是缓冲区（buffer），而不是可训练权重，下面有一道练习讨论怎样把它们与指数移动平均的权重配在一起最好。）为了看出 $\rho$ 上的折中，我们跟踪一个合成的权重：它在 50 步内从 0 爬升到 1，然后带着噪声在 1 附近振荡。

```{.python .input #training-recipes-averaging-weights}
%%tab mxnet
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = {k: p.data().copy()
                       for k, p in model.collect_params().items()
                       if p.grad_req != 'null'}  # Trainable parameters only

    def update(self, model):
        for k, p in model.collect_params().items():
            if k in self.shadow:
                self.shadow[k] = (self.decay * self.shadow[k]
                                  + (1 - self.decay) * p.data())

net = nn.Dense(1, in_units=1, use_bias=False)
net.initialize(init.Zero())  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    net.weight.set_data(min(t / 50, 1) + 0.3 * mnp.random.normal(size=(1, 1)))
    raw.append(float(net.weight.data()))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow['weight']))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

```{.python .input #training-recipes-averaging-weights}
%%tab pytorch
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = {k: p.detach().clone()
                       for k, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        for k, p in model.named_parameters():
            self.shadow[k].lerp_(p, 1 - self.decay)  # beta*avg + (1-beta)*p

net = nn.Linear(1, 1, bias=False)
nn.init.zeros_(net.weight)  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    with torch.no_grad():
        net.weight.copy_(min(t / 50, 1) + 0.3 * torch.randn(1, 1))
    raw.append(float(net.weight.detach()))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow['weight']))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

```{.python .input #training-recipes-averaging-weights}
%%tab tensorflow
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = [tf.Variable(v) for v in model.trainable_variables]

    def update(self, model):
        for s, v in zip(self.shadow, model.trainable_variables):
            s.assign(self.decay * s + (1 - self.decay) * v)

net = tf.keras.layers.Dense(1, use_bias=False, kernel_initializer='zeros')
net.build((None, 1))  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    net.kernel.assign(min(t / 50, 1) + 0.3 * tf.random.normal((1, 1)))
    raw.append(float(net.kernel[0, 0]))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow[0][0, 0]))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

```{.python .input #training-recipes-averaging-weights}
%%tab jax
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        # A copy: nnx.state returns references to the model's arrays
        self.shadow = jax.tree.map(jnp.copy, nnx.state(model, nnx.Param))

    def update(self, model):  # beta * avg + (1 - beta) * current
        self.shadow = optax.incremental_update(
            nnx.state(model, nnx.Param), self.shadow, 1 - self.decay)

net = nnx.Linear(1, 1, use_bias=False, kernel_init=nnx.initializers.zeros,
                 rngs=nnx.Rngs(d2l.get_key()))  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    net.kernel[...] = (min(t / 50, 1)
                       + 0.3 * jax.random.normal(d2l.get_key(), (1, 1)))
    raw.append(float(net.kernel[0, 0]))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow['kernel'][...][0, 0]))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

当 $\rho = 0.9$（范围约 10 步）时，影子权重比这段爬升滞后大约 10 步，随后把噪声大幅度地压下去。当 $\rho = 0.99$（范围约 100 步）时，它更平滑，但滞后得如此之远，以至于 200 步之后仍然大约比 1 低 20%。这说明指数移动平均的主要陷阱：只要 $1/(1-\rho)$ 相对训练长度很大，影子副本就会落在还在变好的权重后面，表现不如最终的检查点。因此 0.999 或 0.9999 这样很大的衰减，只属于很长的训练。

## 同一网络上的两套配方（Two Recipes on One Network）

现在把这些零件组装起来，在一个固定的架构上做一次正面比较：:numref:`sec_resnet` 的 ResNet-18，用 `d2l.Residual` 重建，并采用 He 初始化（He initialization）（:numref:`sec_numerical_stability`）。我们在随机抽出的 10,000 张 Fashion-MNIST 图像上训练，图像被缩放到 $96 \times 96$（同一次运行里两套配方共用这一子集）：训练样本更少，会放大正则化的作用，同时让反复实验仍然很快。两套配方都直接由 `lr` 和 `num_steps` 计算自己的步数调度。

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab mxnet
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        full = self.train
        idx = random.sample(range(len(full)), num_train)
        self.train = gluon.data.SimpleDataset(idx).transform(lambda i: full[i])

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(64, kernel_size=7, strides=2, padding=3,
                               use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'),
                     nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))  # Variance 2/n_in
        self.net.hybridize()
```

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab pytorch
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        idx = torch.randperm(len(self.train))[:num_train]
        self.train.data = self.train.data[idx]  # get_dataloader reads these
        self.train.targets = self.train.targets[idx]

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3,
                                bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU(),
                  nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(c, use_1x1conv=down,
                                           strides=2 if down else 1))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):  # The Trainer applies it after a dry run
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight)  # Variance 2/n_in
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab tensorflow
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        idx = tf.random.shuffle(tf.range(len(self.train[1])))[:num_train]
        self.train = tuple(tf.gather(a, idx).numpy() for a in self.train)

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        he_init = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')  # One instance per layer
        self.net = tf.keras.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(64, 7, strides=2, use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.ReLU(),
            tf.keras.layers.ZeroPadding2D(1),  # After the ReLU, 0 = -inf
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                self.net.add(d2l.Residual(c, use_1x1conv=down,
                                          strides=2 if down else 1))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))
```

```{.python .input #training-recipes-one-network-two-recipes-1}
%%tab jax
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        idx = jax.random.permutation(d2l.get_key(), len(self.train[1]))
        self.train = tuple(a[idx[:num_train]] for a in self.train)

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        self.rngs = (nnx.Rngs(params=d2l.get_key(), mixup=d2l.get_key())
                     if rngs is None else rngs)
        he_init = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        layers = [nnx.Conv(1, 64, (7, 7), strides=2, padding=3,
                           use_bias=False, kernel_init=he_init,
                           rngs=self.rngs),
                  nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False,
                                rngs=self.rngs),
                  nnx.relu, max_pool]
        in_channels = 64
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(
                    c, use_1x1conv=down, strides=(2, 2) if down else (1, 1),
                    in_channels=in_channels, rngs=self.rngs))
                in_channels = c
        layers += [global_avg_pool,
                   nnx.Linear(512, num_classes, kernel_init=he_init,
                              rngs=self.rngs)]
        self.net = nnx.Sequential(*layers)

def max_pool(X):  # 3x3 windows, stride 2, padding 1
    return nnx.max_pool(X, (3, 3), (2, 2), padding=((1, 1), (1, 1)))

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

两个模型共用完全相同的架构和训练划分，优化与正则化的配方则整个换掉。*配方 A* 沿用 2015 年的做法：动量为 0.9 的 SGD、耦合的权重衰减（coupled weight decay）$5 \times 10^{-4}$、峰值学习率 0.05，先做两轮线性预热，再在训练进程的 60% 与 85% 处各除以 10，损失用普通交叉熵，共 30 轮。（这两轮很短的预热是一处轻微的现代稳定化，由 :citet:`Goyal.Dollar.Girshick.ea.2017` 针对大批量 SGD 提出：若没有它，学习率为 0.05、带批量归一化的 SGD，在我们大约三分之一的运行里，第 1 轮就发散了。）我们的*紧凑现代配方*使用权重衰减为 0.05 的 AdamW、峰值学习率 0.002，三轮预热加余弦衰减，标签平滑（$\epsilon = 0.1$），Mixup（$\alpha = 0.2$），以及 45 轮（这对应着现代正则化所需要的更长训练）。为了让运行时间仍然可控，它省去了 RandAugment、CutMix、随机深度和指数移动平均，只检验完整菜单里精简的一个子集。

不要被两个权重衰减数字之间 100 倍的差距误导（0.05 对 $5 \times 10^{-4}$）。每一步实际的比例收缩是学习率乘以权重衰减：在峰值学习率处，AdamW 为 $0.002 \times 0.05 = 10^{-4}$，SGD 为 $0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$——动量最多再把 SGD 的这一项放大到原来的十倍，于是 SGD 的有效衰减实际上更强。最后，两套配方在评估验证（validation）损失时，都对未混合的验证图像使用普通交叉熵；标签平滑和 Mixup 只修改训练目标。

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab mxnet
class Schedule(mx.lr_scheduler.LRScheduler):
    """The rate base_lr * factor(t), with t counted from 0."""
    def __init__(self, factor, base_lr=0.01):
        super().__init__(base_lr)
        self.factor = factor

    def __call__(self, num_update):  # MXNet counts updates from 1
        return self.base_lr * self.factor(num_update - 1)

class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        schedule = Schedule(
            lambda t: step_decay(t, self.num_steps, warmup), self.lr)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': self.lr, 'momentum': 0.9, 'wd': 5e-4,
            'lr_scheduler': schedule})

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        schedule = Schedule(
            lambda t: d2l.cosine_warmup(t, self.num_steps, warmup), self.lr)
        # MXNet scales the decay by the bias-corrected rate, which is smaller
        # early on: over 3,555 steps the weights shrink about a quarter less
        return gluon.Trainer(self.collect_params(), 'adamw', {
            'learning_rate': self.lr, 'wd': 0.05, 'epsilon': 1e-8,
            'lr_scheduler': schedule})

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        return (lam * smoothed_ce(Y_hat, y_a, 0.1)
                + (1 - lam) * smoothed_ce(Y_hat, y_b, 0.1)).mean()
```

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab pytorch
class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9,
                                weight_decay=5e-4)
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        return optim, torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: step_decay(t, self.num_steps, warmup))

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        optim = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                  weight_decay=0.05)
        return optim, torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        smooth = lambda y: F.cross_entropy(Y_hat, y, label_smoothing=0.1)
        return lam * smooth(y_a) + (1 - lam) * smooth(y_b)
```

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab tensorflow
class Schedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    """The rate base_lr * factor(step)."""
    def __init__(self, factor, base_lr):
        self.factor, self.base_lr = factor, base_lr

    def __call__(self, step):
        return self.base_lr * self.factor(step)

class CoupledSGD(tf.keras.optimizers.SGD):
    """SGD that adds weight decay to the gradient (L2 regularization)."""
    # The weight_decay of a Keras optimizer would shrink the weights directly
    def __init__(self, weight_decay, **kwargs):
        super().__init__(**kwargs)
        self.l2 = weight_decay

    def apply_gradients(self, grads_and_vars):
        return super().apply_gradients(
            [(g + self.l2 * v, v) for g, v in grads_and_vars])

class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        # PiecewiseConstantDecay switches after a boundary, step_decay at it
        drops = [int(f * self.num_steps) - 1 for f in (0.6, 0.85)]
        decay = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            drops, [1.0, 0.1, 0.01])
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        schedule = Schedule(lambda t: decay(t) * tf.minimum(
            tf.cast(t + 1, tf.float32) / warmup, 1.0), self.lr)
        return CoupledSGD(5e-4, learning_rate=schedule, momentum=0.9)

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        schedule = Schedule(
            lambda t: d2l.cosine_warmup(t, self.num_steps, warmup), self.lr)
        return tf.keras.optimizers.AdamW(schedule, weight_decay=0.05,
                                         epsilon=1e-8)

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(*batch, alpha=0.2)
        Y_hat = self(X, training=True)
        smooth = lambda y: tf.reduce_mean(
            tf.keras.losses.categorical_crossentropy(
                tf.one_hot(y, self.num_classes), Y_hat, from_logits=True,
                label_smoothing=0.1))
        return lam * smooth(y_a) + (1 - lam) * smooth(y_b)
```

```{.python .input #training-recipes-one-network-two-recipes-2}
%%tab jax
class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        decay = optax.piecewise_constant_schedule(self.lr, {
            int(0.6 * self.num_steps): 0.1, int(0.85 * self.num_steps): 0.1})
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        schedule = lambda t: decay(t) * jnp.minimum((t + 1) / warmup, 1.0)
        return optax.chain(optax.add_decayed_weights(5e-4),  # In the gradient
                           optax.sgd(schedule, momentum=0.9))

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        schedule = lambda t: self.lr * d2l.cosine_warmup(
            t, self.num_steps, warmup)
        return optax.adamw(schedule, weight_decay=0.05)

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(self.rngs.mixup(), *batch, alpha=0.2)
        Y_hat = self(X)
        targets = lambda y: optax.smooth_labels(
            jax.nn.one_hot(y, self.num_classes), 0.1)
        smooth = lambda y: optax.softmax_cross_entropy(
            Y_hat, targets(y)).mean()
        return lam * smooth(y_a) + (1 - lam) * smooth(y_b)
```

我们先把配方 A 训练 30 轮，并在全部 10,000 张图像的验证集上评估。

```{.python .input #training-recipes-one-network-two-recipes-4}
data = FashionMNIST10k()
steps_per_epoch = len(data.train_dataloader())  # 79 minibatches of <= 128
model = ClassicRecipe(lr=0.05, num_steps=30 * steps_per_epoch)
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
trainer.fit(model, data)
trainer.history['val_acc'][-1]
```

接下来，我们在完全相同的架构、完全相同的训练子集上，用紧凑现代配方训练 45 轮。

```{.python .input #training-recipes-one-network-two-recipes-5}
model = ModernRecipe(lr=2e-3, num_steps=45 * steps_per_epoch)
trainer = d2l.Trainer(max_epochs=45, num_gpus=1)
trainer.fit(model, data)
trainer.history['val_acc'][-1]
```

:numref:`tab_recipe_results` 给出重复运行中验证准确率的范围（每一次都重新抽取 10,000 张图像的子集、重新初始化，并重新排列小批量的顺序）。

:同一套 ResNet-18 在两套配方下的结果（10,000 张 $96 \times 96$ 的 Fashion-MNIST 训练图像；验证准确率，重复运行的范围）。
:label:`tab_recipe_results`

| 配方 | 轮数 | 验证准确率 |
|:--|--:|--:|
| A（2015）：SGD、预热、阶梯衰减 | 30 | 89–90.5% |
| 紧凑现代：AdamW、余弦、平滑、Mixup | 45 | 90.5–91% |

在同一个 10,000 张图像子集上的每一次配对运行里，`ModernRecipe` 都比 `ClassicRecipe` 高出 0.5--1.5 个百分点（即便省去了 RandAugment、CutMix、随机深度和指数移动平均）。伴随这次比较，有三条实用的教训：

1. **捆在一起的比较与消融（ablation）：** 因为优化器、调度、损失、增广和轮数预算是一起改变的，只有一次改一项的消融（练习 :exref:`ex_training-recipes-ablation`）才能分离出哪一种成分贡献最大——而且因为 AdamW（$0.002$）与 SGD（$0.05$）的最优学习率相差 $25\times$，任何一次优化器替换都必须重新调节学习率。
1. **切勿跨配方比较原始的训练损失：** 在 `ClassicRecipe` 下，训练损失向零骤降，而验证损失反弹到 0.4--0.5，因为 logit 变得过度自信；在 `ModernRecipe` 下，验证损失降到 0.4 以下，训练损失却*高于*验证损失，因为 Mixup 和标签平滑评估的是一个软的、混合过的训练目标。
1. **怎样读已发表的排行榜（leaderboard）：** 仅仅训练配方，就能让一个固定的 ResNet-50 在 ImageNet 上移动 $>4$ 个百分点 :cite:`wightman2021resnet`，因此相对一份从更早论文里抄来的基线声称 1 个百分点的优势，是把配方和架构混在了一起。即便配方已经对齐，ImageNet 上的测试集（test set）噪声与多物体歧义 :cite:`Recht.Roelofs.Schmidt.ea.2019,beyer2020imagenetreal` 也意味着，迁移到检测（detection）或分割（segmentation），往往比不到一个百分点的 ImageNet top-1 差距更能检验骨干网络（backbone）的质量。

## 小结

从 2015 年到 2020 年代初，卷积网络的训练配方在每一个方面都变了：带解耦权重衰减的自适应优化器（AdamW、LAMB）、带预热的余弦调度、RandAugment/Mixup/CutMix、标签平滑、随机深度、更长的训练，以及指数移动平均形式的权重平均。其中一套配方（LAMB、余弦调度、带 Mixup 和 CutMix 的 RandAugment、随机深度、600 轮，并且不做权重平均）把一个未曾改动的 ResNet-50 在 ImageNet 上从 76.1% 提升到 80.4%。每一种成分都只要几行代码，而一个紧凑子集能稳定地提升 `FashionMNIST10k` 上的 ResNet-18。接下来，:numref:`sec_convnext` 把现代配方固定住，再一步一步地改造 ResNet 架构本身。

## 练习

1. **二元交叉熵与 Mixup。** :citet:`wightman2021resnet` 用二元交叉熵训练 ImageNet 分类器（把 $K$ 个类别各自当作一个独立的 sigmoid 二分类任务），而不是 $K$ 路的 softmax 交叉熵。请解释：当一张混合图像同时含有两个不同类别的物体时，为什么相互独立的 sigmoid 输出会与 Mixup 和 CutMix 自然地配合。

1. [code] **CutMix。** CutMix :cite:`yun2019cutmix` 抽取 $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$，并从打乱后的配对图像上粘贴一块随机矩形，使其覆盖的目标面积比例为 $1 - \lambda$。把 `cutmix` 实现成 `mixup` 的一个可直接替换的变体，混合独热标签时使用矩形被裁到图像边界之内以后*实际*保留的像素比例。在 `FashionMNIST10k` 上把 `ModernRecipe` 训练两次：一次用 CutMix 替换 Mixup，一次在每个小批量上随机地在 Mixup 与 CutMix 之间交替，再把验证准确率与 :numref:`tab_recipe_results` 比较。

1. [code] **权重平均的范围（指数移动平均）。** 把 `EMA` 类接进 `ModernRecipe`：每一步优化器更新之后更新影子权重，并用影子参数评估验证准确率。在 :eqref:`eq_ema` 中扫描衰减 $\rho \in \{0.9, 0.99, 0.999\}$。把表现最好的 $\rho$ 与有效范围 $1/(1-\rho)$ 以及总步数（$45 \times 79 = 3{,}555$）联系起来，并解释在用指数移动平均的权重做评估时，应当如何处理批量归一化的运行统计量。

1. [code] **一次改一项的配方消融。** ● 在 :numref:`tab_recipe_results` 里，当全部五项成分同时改变时，`ModernRecipe` 比 `ClassicRecipe` 高出 0.5--1.5 个百分点。
    1. 在 `FashionMNIST10k` 上把 `ClassicRecipe` 和 `ModernRecipe` 各运行五次，估计验证准确率在不同运行之间的标准差（standard deviation）。
    1. 从 `ModernRecipe` 出发，一次把一项成分改回 `ClassicRecipe` 的对应做法：（i）去掉 Mixup，（ii）去掉标签平滑，（iii）用 `step_decay` 替换余弦预热，（iv）用带动量的 SGD 替换 AdamW（把峰值学习率重新调到 $0.05$），（v）把训练从 45 轮缩短到 30 轮。哪些单独的改动超过了运行之间的噪声底（noise floor）？
    1. 在开启 Mixup 和标签平滑的前提下，补全优化器（SGD 对 AdamW）$\times$ 调度（`step_decay` 对 `cosine_warmup`）的 $2 \times 2$ 表。优化器和调度之间有交互吗？
   :exlabel:`ex_training-recipes-ablation`

1. [code] **配方中的随机深度。** ● 我们的紧凑现代配方省去了随机深度。把它加回 `ResNet18`：
    1. 扩展 `StochasticResidual`，使它支持带 $1 \times 1$ 捷径、步幅（stride）为 2 的下采样（downsampling）块，并用从第 1 块的 $0$ 线性增长到第 8 块的 $p_{\max}$ 的丢弃概率来搭建 `ResNet18`。作为 $p_{\max}$ 的函数，每次前向传播（forward pass）时期望有多少条残差分支处于开启状态？
    1. 在 `FashionMNIST10k` 上、`ModernRecipe` 之下扫描 $p_{\max} \in \{0.1, 0.2, 0.5\}$（与 $p_{\max} = 0$ 比较）。为什么一个只有 8 个块的浅网络，从很大的 $p_{\max}$ 里得到的好处，要少于 50 个块或 100 个块的网络？
    1. 实现 :citet:`huang2016stochasticdepth` 的逐小批量变体：每个块只抽一个伯努利（Bernoulli）变量 $b$，并且当 $b = 0$ 时完全跳过残差分支的计算。在 $p_{\max} = 0.5$ 时，把理论上被跳过的分支比例，与测得的墙钟（wall-clock）训练时间降幅相比较。

[讨论](https://d2l.discourse.group/t/36761)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.6]{.kicker}

卷积网络的现代训练配方<br>**AdamW · 余弦预热 · 标签平滑 · Mixup 与 CutMix · 随机深度 · EMA 权重平均**
:::
:::

::: {.slide title="为何报告中的架构增益常常是配方增益（Why Reported Architecture Gains Are Often Recipe Gains）"}
[动机与基准混淆]{.kicker}

::: {.cols .vc}
::: {.col}
- **ResNet-50 的反击（Wightman 等人，2021）：** 升级训练配方，把一个*未曾改动*的 2015 年 ResNet-50 在 ImageNet 上从 **$76.1\%$ 提升到 $80.4\%$**（+4.3 个百分点），用的是 LAMB、二元交叉熵（BCE）损失、RandAugment/Mixup/CutMix，以及 600 轮。
- **科学上的规则：** 比较架构时必须使用对齐的训练配方；相对一个没有用新配方重训过的基线取得 1–2 个百分点，是把配方和架构混在了一起。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-resnet50-strikes-back
:::
:::
:::

::: {.slide title="视觉训练配方的演变（2015 与 2022）（Evolution of Vision Training Recipes (2015 vs. 2022)）"}
[现代配方菜单]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据与前向传播：** RandAugment + Mixup + CutMix + 随机深度（`drop_path`）。
- **目标与优化器：** 标签平滑（$\epsilon = 0.1$）+ AdamW 或 LAMB（解耦的权重衰减）+ 线性预热与半余弦衰减，历时 300–600 轮。
- **检查点：** 常常是一份影子指数移动平均 $\bar{\boldsymbol{\theta}}_T$；达到 $80.4\%$ 的那次 ResNet-50 运行并没有用它。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-recipe-pipeline-2015-2022
:::
:::
:::

::: {.slide title="AdamW 中解耦的权重衰减与耦合的 SGD（Decoupled Weight Decay in AdamW vs. Coupled SGD）"}
[优化器机理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\,\boldsymbol{\theta}_t - \eta_t \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

- **为何 L2 在 Adam 里失效：** 把 $\lambda \boldsymbol{\theta}_t$ 除以 $\sqrt{\hat{\mathbf{v}}_t}$，高梯度的权重收缩得*更少*。
- **跨优化器的比较：** 比较每一步的比例衰减 $\eta_0 \lambda$（AdamW 为 $0.002 \times 0.05 = 10^{-4}$）。
:::

::: {.col .fig}
@fig:ch07-mcnn-adamw-decoupled-decay
:::
:::
:::

::: {.slide title="标签平滑：为最优 logit 间隔加上界（Label Smoothing: Bounding Optimal Logit Margins）"}
[损失正则化]{.kicker}

在标准的独热交叉熵（$-\log p_y$）下，把损失推向零会迫使真实类别的 logit $z_y \to +\infty$，从而产生过度自信、校准很差的预测：

- **软化后的目标分布：** *标签平滑*（Szegedy 等人，2016）在真实类别 $y$ 上放置概率 $1 - \epsilon$，并把 $\epsilon$ 均匀分到全部 $K$ 个类别上（每个 $\epsilon / K$）：
  $$l_\epsilon(\mathbf{p}, y) = -(1 - \epsilon)\log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k$$
- **有限的最优 logit 间隔：** 在 $p_y^* = 1 - \epsilon + \epsilon/K$ 且 $p_k^* = \epsilon/K$（$k \neq y$）时达到最小，这恰好落在有限的 logit 间隔 $z_y^* - z_k^* = \log\bigl(1 + \frac{K(1-\epsilon)}{\epsilon}\bigr)$ 上（例如 $\approx 3.33$，当 $K=3, \epsilon=0.1$）。
- **惩罚过度自信：** 在 logit $(10, 0, 0)$ 上，$\epsilon=0.1$ 把损失从 $0.0001$ 提高到 $0.67$，并把极端的 logit 拉回来：

@!training-recipes-label-smoothing
:::

::: {.slide title="阶梯衰减与带线性预热的余弦衰减（Step Decay vs. Cosine Decay with Linear Warmup）"}
[学习率调度]{.kicker}

把我们 30 轮的阶梯调度与 45 轮的余弦预热调度画在一起，可以看出现代配方为什么放弃了离散的阶梯下降：

::: {.cols .vc}
::: {.col}
- **预热（$0 \le t < t_{\textrm{w}}$）：** 按 $\eta_t = \eta_0 \cdot (t / t_{\textrm{w}})$ 线性爬升，让批量归一化的运行统计量和 AdamW 的二阶矩 $\hat{\mathbf{v}}_t$ 在全尺寸的步发生之前达到平衡。
- **半余弦衰减（$t_{\textrm{w}} \le t \le T$）：**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi(t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)$$
  免去了对下降轮次的调节，并平滑地退火（annealing）到第 $T$ 步的 $0$。
:::

::: {.col .fig}
@!training-recipes-cosine-schedules-with-warmup
:::
:::
:::

::: {.slide title="Mixup 与 CutMix：混合样本与标签（Mixup and CutMix: Blending Examples and Labels）"}
[数据增广]{.kicker}

::: {.cols .vc}
::: {.col}
@training-recipes-mixup-1

- **凸组合（$\lambda \sim \mathrm{Beta}(\alpha, \alpha)$）：** Mixup 混合整张图像；CutMix 粘贴一块面积为 $1-\lambda$ 的矩形图像块，并按面积混合标签。
:::

::: {.col .fig}
@fig:ch07-mcnn-mixup-vs-cutmix
:::
:::
:::

::: {.slide title="看见 Mixup，并与 CutMix 对照（Visualizing Mixup and Contrasting with CutMix）"}
[增广的几何]{.kicker}

训练时 $\alpha = 0.2$ 把 $\lambda$ 集中在 $0$ 和 $1$ 附近；下面画的是 $\alpha = 2.0$（$\lambda \approx 0.5$），好让叠加后的服装混合清楚可见：

::: {.cols .vc}
::: {.col}
- **线性的决策边界（decision boundary）：** 迫使网络的预测在类别之间线性过渡，而不是在训练流形（manifold）之外剧烈振荡。
- **CutMix（Yun 等人，2019）：** 因为全局的 alpha 混合（alpha-blending）会造出幽灵般的双重曝光，CutMix 从 $\mathbf{x}_j$ 上切下面积比例为 $1 - \lambda$ 的矩形块贴到 $\mathbf{x}_i$ 上，并按图像块的精确面积混合标签，从而保持局部的像素统计。
:::

::: {.col .fig}
@!training-recipes-mixup-2
:::
:::
:::

::: {.slide title="随机深度：丢掉整条残差分支（Stochastic Depth: Dropping Whole Residual Branches）"}
[结构正则化]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + \frac{b}{1 - p_\ell}\,f(\mathbf{x}_\ell), \qquad b \sim \mathrm{Bernoulli}(1 - p_\ell)$$

- **不同深度的隐式集成：** 按线性调度 $p_\ell = (\ell/L)p_{\max}$，逐样本丢掉整条残差分支。
- **保持期望：** 乘上 $1/(1-p_\ell)$ 使 $\mathbb{E}[\mathbf{x}_{\ell+1}] = \mathbf{x}_\ell + f(\mathbf{x}_\ell)$，因此评估时 $b \equiv 1$。
:::

::: {.col .fig}
@fig:ch07-mcnn-stochastic-depth-gate
:::
:::
:::

::: {.slide title="实现并核验 `drop_path`（Implementing and Verifying `drop_path`）"}
[随机深度的代码]{.kicker}

@-training-recipes-stochastic-depth
:::

::: {.slide title="实现并核验 `drop_path`（续）（Implementing and Verifying `drop_path` (cont.)）"}
[随机深度的代码]{.kicker}

每个样本抽一个伯努利掩码（`shape = (B, 1, 1, 1)`），并把 1,000 个输入送过 `StochasticResidual(p=0.5)`，可以确认一半样本绕过了分支，并且与 $\textrm{ReLU}(\mathbf{X})$ 完全相同：

@!training-recipes-stochastic-depth
:::

::: {.slide title="模型权重的指数移动平均（EMA）（Exponential Moving Average (EMA) of Model Weights）"}
[迭代平均]{.kicker}

接近收敛时，小批量噪声使 SGD/AdamW 的迭代 $\boldsymbol{\theta}_t$ 在一个平坦损失谷的谷壁上来回弹。维护一份不可训练的影子副本 $\bar{\boldsymbol{\theta}}_t$，可以把这种振荡平均掉：

::: {.cols .vc}
::: {.col}
- **每一步优化器更新之后的指数移动平均：**
  $$\bar{\boldsymbol{\theta}}_t \leftarrow \rho\,\bar{\boldsymbol{\theta}}_{t-1} + (1 - \rho)\,\boldsymbol{\theta}_t$$
- **有效记忆范围 $1/(1-\rho)$：** 迭代 $\boldsymbol{\theta}_{t-k}$ 带着权重 $(1-\rho)\rho^k$。
- **陷阱（范围相对训练长度）：** 当 $\rho = 0.99$（范围 $100$ 步）时，即便到了第 200 步，影子轨迹仍比一段 50 步的爬升低 $20\%$。始终选择 $1/(1-\rho) \ll T$（例如 $\rho = 0.9999$ 只用于 $>50{,}000$ 步的训练）。
:::

::: {.col .fig}
@!training-recipes-averaging-weights
:::
:::
:::

::: {.slide title="受控实验：同一 ResNet-18 上的两套配方（Controlled Experiment: One ResNet-18 Under Two Recipes）"}
[正面比较]{.kicker}

::: {.cols .vc}
::: {.col}
- **`FashionMNIST10k` 上同一个参数量为 11.2M 的 ResNet-18：** 比较 `ClassicRecipe`（30 轮，SGD $\eta_0=0.05$，阶梯下降，独热交叉熵）与 `ModernRecipe`（45 轮，AdamW $\eta_0=0.002$，余弦预热，Mixup $0.2$，标签平滑 $0.1$）。
- **结果：** `ModernRecipe` 在每一次配对运行中都胜出 **+0.5 到 +1.5 个百分点**（$90.5\text{--}91.0\%$ 对 $89.0\text{--}90.5\%$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-classic-vs-modern-setup
:::
:::
:::

::: {.slide title="实现经典与现代的训练步（Implementing Classic vs. Modern Training Steps）" except="tensorflow"}
[配方实现]{.kicker}

`ClassicRecipe` 与 `ModernRecipe` 共用 `ResNet18`，差别只在两个方法：

@training-recipes-one-network-two-recipes-2
:::

::: {.slide title="实现这些配方：调度与耦合的权重衰减（Implementing the Recipes: Schedule and Coupled Weight Decay）" only="tensorflow"}
[配方实现]{.kicker}

`ClassicRecipe` 与 `ModernRecipe` 共用 `ResNet18`，差别只在两个方法：

@-training-recipes-one-network-two-recipes-2[1-18]
:::

::: {.slide title="实现经典与现代的训练步（Implementing Classic vs. Modern Training Steps）" only="tensorflow"}
@training-recipes-one-network-two-recipes-2[20-]
:::

::: {.slide title="基线轨迹：经典配方 A 的 30 轮（Baseline Trajectory: 30 Epochs of Classic Recipe A）"}
[经典配方的训练曲线]{.kicker}

在 `ClassicRecipe` 下（30 轮，没有 Mixup 的未平滑交叉熵），训练损失向零骤降，而验证损失反弹到 $0.4\text{--}0.5$，因为 logit 变得过度自信：

@!training-recipes-one-network-two-recipes-4
:::

::: {.slide title="诊断陷阱：切勿比较原始的训练损失（Diagnostic Pitfall: Never Compare Raw Training Losses）"}
[读配方曲线]{.kicker}

查看 `ModernRecipe` 的训练曲线与验证曲线，会露出一个绊倒许多人的诊断陷阱：

::: {.cols .vc}
::: {.col}
- **为何 `ModernRecipe` 下 `train_loss > val_loss`：** `train_loss` 是在 Mixup 混合后的图像上、以标签平滑后的目标来评估的（其理论上的最小值被限制在远高于 $0$ 的地方），而 `val_loss` 是干净、未混合的验证图像上的普通交叉熵。
- **更好的校准：** 在 `ClassicRecipe` 下，训练损失达到 $\approx 0$，过度自信的验证损失则反弹到 $0.4\text{--}0.5$；`ModernRecipe` 把验证损失保持在 $0.4$ 以下。
:::

::: {.col .fig}
@!training-recipes-one-network-two-recipes-5
:::
:::
:::

::: {.slide title="读排行榜：消融与分布偏移（Reading Leaderboards: Ablations & Distribution Shift）"}
[基准方法]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 更换优化器时一定要重调学习率：** AdamW（$\eta_0 = 0.002$）与 SGD（$\eta_0 = 0.05$）相差 $25\times$。
- **2. ImageNet-V2 的分布偏移（Recht 等人，2019）：** 所有模型都下降 $11\text{--}14\%$，同时模型之间的相对排序按线性关系保持。
- **3. 下游迁移：** 一旦 ImageNet 的 top-1 接近它的多标签下限，就把骨干网络放到 COCO 的检测和分割上去检验。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-leaderboard-methodology
:::
:::
:::

::: {.slide title="概念检查：平滑后的 logit、指数移动平均与权重衰减（Concept Check: Smoothed Logits, EMA & Weight Decay）"}
[概念检查]{.kicker}

用下面三道计算，检验你对现代配方机理的掌握：

1. **标签平滑下的最优 logit 间隔：** 对于 $K = 10$ 个类别、$\epsilon = 0.1$，标签平滑赋给真实类别的概率 $p_y^*$ 是多少，赋给 9 个错误类别中每一个的概率 $p_k^*$ 是多少，最优 logit 差 $z_y^* - z_k^* = \log(p_y^* / p_k^*)$ 又是多少？
2. **指数移动平均的范围与轮数：** 在我们 45 轮的 `FashionMNIST10k` 运行中（每轮 $79$ 步，总步数 $T = 3{,}555$），$\rho = 0.999$ 的指数移动平均是在多少轮上取平均，为什么这可能损害最终的验证准确率？
3. **指数移动平均与批量归一化的陷阱：** 评估时换上指数移动平均的影子权重 $\bar{\boldsymbol{\theta}}$，为什么批量归一化的运行统计量 $(\hat{\mu}, \hat{\sigma}^2)$ 可能略有失配，这又如何修正？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $p_y^* = 1 - 0.1 + 0.1/10 = 0.91$，9 个其余类别各自 $p_k^* = 0.1/10 = 0.01$。最优 logit 间隔为 $\log(0.91 / 0.01) = \log(91) \approx \mathbf{4.51}$（不做平滑时则为 $\infty$）。
2. 有效窗口是 $1/(1 - 0.999) = 1{,}000$ 步 $\approx \mathbf{12.7\text{ epochs}}$（超过整个 45 轮训练的三分之一），会把平均拉回那些训练不足的早期权重。
3. 批量归一化的 `moving_mean` 和 `moving_var` 是用当时的权重 $\boldsymbol{\theta}_t$、以 $\rho_{\text{BN}} = 0.9$（10 步的窗口）累积的，而不是用平滑后的权重 $\bar{\boldsymbol{\theta}}_t$。要么为批量归一化的缓冲区也维护指数移动平均的影子副本，要么在 $\bar{\boldsymbol{\theta}}$ 冻结的情况下，对训练批量再做一次前向传播，重新计算新的批量归一化统计量。
:::
:::

::: {.slide title="小结：现代训练配方的要点（Summary: Key Takeaways on Modern Training Recipes）"}
[小结]{.kicker}

| 成分 | 数学形式 | 实际作用与调节规则 |
|:--|:--|:--|
| **AdamW** | $\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\boldsymbol{\theta}_t - \eta_t \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | 把权重收缩 $\eta_t \lambda$ 从自适应的梯度归一化中解耦；基础学习率比 SGD 小 $\sim 25\times$ |
| **余弦预热** | 在 $t_{\textrm{w}}$ 上从 $0 \to \eta_0$ 线性爬升，然后 $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | 防止早期的批量归一化与 Adam 发散，并免去对阶梯下降阈值的调节 |
| **标签平滑** | $l_\epsilon = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_k \log p_k$ | 把最优 logit 间隔限制在 $\log(1 + K(1-\epsilon)/\epsilon)$，从而改善校准 |
| **Mixup / CutMix** | $\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\mathbf{x}_j$, $\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\mathbf{y}_j$ | 正则化类别之间的路径；需要更长的训练（ImageNet 上 300–600 轮） |
| **随机深度** | 每个样本 $\mathbf{x} + \frac{b}{1-p}f(\mathbf{x})$，$b \sim \mathrm{Bernoulli}(1-p)$ | 训练时丢掉整条残差分支；$p_\ell$ 随深度从 $0$ 线性升到 $p_{\max}$ |
| **权重的指数移动平均** | $\bar{\boldsymbol{\theta}}_t \leftarrow \rho \bar{\boldsymbol{\theta}}_{t-1} + (1-\rho)\boldsymbol{\theta}_t$ | 以零推理（inference）代价抑制训练后期的振荡；保持范围 $1/(1-\rho) \ll T$ |
:::

