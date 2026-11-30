```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 深度学习中的泛化（Generalization in Deep Learning）
:label:`sec_generalization_deep`

在 :numref:`sec_generalization_basics` 中，一个有 $20$ 个参数（parameter）的 19 次多项式（polynomial）插值了 $20$ 个带噪声的数据点，并在测试数据上爆炸。按照那种经典直觉，我们在 :numref:`sec_mlp-implementation` 中的 Fashion-MNIST 多层感知机（multilayer perceptron, MLP），以 $203{,}530$ 个参数面对 $60{,}000$ 张训练（training）图像（每张图像 $3.4$ 个参数），应当严重过拟合（overfitting），尤其是当它被训练到插值每一张训练图像时。然而它在未见图像上达到了 $\sim 87\%$ 的准确率（accuracy）。而且如下文将看到的，同一架构（architecture）在只有 $1{,}000$ 张训练图像、并被推到 $100\%$ 训练准确率时，仍能正确分类约 $80\%$ 的未见图像。

理解严重过参数化（overparameterized）的网络为何能够泛化（generalization），是现代机器学习（machine learning）的核心未解问题之一。在本节中，我们把受控实验与易于处理的模型（model）上的精确结果结合起来，揭开这幅拼图的四块关键：

1. **随机标签记忆（random-label memorization）：**标准 MLP 很容易在完全随机的标签（label）上达到 $100\%$ 的训练准确率 :cite:`zhang2021understanding`，这证明经典的、与分布无关（distribution-free）的容量（capacity）界（如 VC 维（VC dimension））无法解释它们在真实标签上的泛化。
2. **双下降（double descent）：**把模型宽度扫过插值阈值（interpolation threshold）$h = n$，会在 $h = n$ 处看到测试误差（test error）的尖峰（此处特征（feature）矩阵（matrix）近乎奇异），随后额外的参数允许范数（norm）更小的插值器（interpolator），于是出现*第二次下降* :cite:`Belkin.Hsu.Ma.ea.2019`。
3. **梯度下降的隐式偏置（implicit bias）：**在无穷多个零损失（loss）解之中，梯度下降（gradient descent）在平方损失（squared loss）下自动选出最小范数插值器，在逻辑损失（logistic loss）下自动选出最大间隔分离器（maximum-margin separator） :cite:`Soudry.Hoffer.Nacson.ea.2018`。
4. **先学干净结构与早停（early stopping）：**在带噪声（noise）的数据集（dataset）上，梯度下降远在记住被破坏的标签之前就拟合干净的结构化模式 :cite:`Arpit.Jastrzebski.Ballas.ea.2017`，这使得*早停*成为一种强有力的正则化（regularizer）手段。

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #generalization-deep-fitting-random-labels-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 记忆与容量（Memorization and Capacity）

### 随机标签（Random Labels）
:label:`subsec_random_labels`

为了依照 :citet:`zhang2021understanding` 检验原始的记忆容量，我们抽取 $2{,}000$ 张 Fashion-MNIST 训练图像（$1{,}000$ 张用于训练，$1{,}000$ 张用于验证（validation））以及 $2{,}000$ 张测试图像，定义 `ArrayData` 与 `Tracker` 这两个辅助工具，连同一个经 He 初始化（He initialization）、有 256 个隐藏单元（hidden unit）的 `MLP`，并在真实标签（`fraction=0`）与完全随机的标签（`fraction=1`）上各训练 200 轮（epoch）：

```{.python .input #generalization-deep-fitting-random-labels-2}
data = d2l.FashionMNIST(batch_size=2000)
X, y = next(iter(data.train_dataloader()))          # 2,000 random images
X_test, y_test = next(iter(data.val_dataloader()))  # the first 2,000
X, y, X_test, y_test = (d2l.numpy(a) for a in (X, y, X_test, y_test))
X, X_test = X.reshape(2000, -1), X_test.reshape(2000, -1)
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

两个轻量的辅助工具简化了后面的实验：`ArrayData` 把 NumPy 数组包成小批量（minibatch），只在 `train=True` 时打乱训练批次，`Tracker` 作为 `Trainer` 的子类，在任意一个由具名数据集组成的字典上逐轮记录准确率。

```{.python .input #generalization-deep-fitting-random-labels-3}
class ArrayData(d2l.DataModule):  #@save
    """Minibatches of the arrays X and y; training batches are shuffled."""
    def __init__(self, X, y, batch_size=64):
        super().__init__()
        self.save_hyperparameters()

    def get_dataloader(self, train):
        return self.get_tensorloader(
            (d2l.tensor(self.X), d2l.tensor(self.y)), train)

class Tracker(d2l.Trainer):  #@save
    """A Trainer that records the accuracy on named datasets every epoch."""
    def __init__(self, max_epochs, datasets):
        super().__init__(max_epochs, num_gpus=1)
        self.datasets = datasets
        self.accuracy = {name: [] for name in datasets}
        self.board.display = False  # We plot the accuracies ourselves

    def validate(self):
        for name, dataset in self.datasets.items():
            self.val_dataloader = dataset.val_dataloader()
            self.accuracy[name].append(super().validate()['acc'])
        return {}
```

我们的模型与 :numref:`sec_mlp-implementation` 中那个有 256 个隐藏单元、使用修正线性单元（rectified linear unit, ReLU）的多层感知机相同，只是用 He 初始化（:numref:`subsec_he_init`）替换了 `std=0.01`，因此训练从第 1 轮就立刻起步（偏置（bias）为零，输入预先展平）。

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab mxnet
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu'), nn.Dense(10))
        # Normal weights with variance 2 / fan_in; biases stay zero
        self.net.initialize(init.Xavier(rnd_type='gaussian', factor_type='in',
                                        magnitude=2))
```

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab pytorch
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.LazyLinear(num_hiddens), nn.ReLU(),
                                 nn.LazyLinear(10))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab tensorflow
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        # One initializer per layer: an unseeded Keras initializer returns
        # the same values on every call
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dense(10, kernel_initializer=he())])
```

```{.python .input #generalization-deep-fitting-random-labels-4}
%%tab jax
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens, kernel_init=he, rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, 10, kernel_init=he, rngs=rngs))
```

现在定义 `corrupt(y, fraction, rng)`，以概率 `fraction` 把每个训练标签替换成 $\{0, \ldots, 9\}$ 中均匀随机的类别（class），在 `fraction = 0`（真实标签）与 `fraction = 1`（纯随机标签）下把 `MLP(num_hiddens=256, lr=0.1)` 训练 $200$ 轮，并画出训练准确率与测试准确率的轨迹：

```{.python .input #generalization-deep-fitting-random-labels-5}
def corrupt(y, fraction, rng):  #@save
    """Replace each label, with probability fraction, by a random class."""
    redraw = rng.random(len(y)) < fraction
    y = y.copy()
    y[redraw] = rng.integers(0, 10, redraw.sum())
    return y

rng = np.random.default_rng()
curves = []
for fraction in (0, 1):
    labels = corrupt(y_train, fraction, rng)
    trainer = Tracker(max_epochs=200, datasets={
        'train': ArrayData(X_train, labels, 1000),
        'test': ArrayData(X_test, y_test, 1000)})
    trainer.fit(MLP(num_hiddens=256, lr=0.1), ArrayData(X_train, labels))
    curves += [trainer.accuracy['train'], trainer.accuracy['test']]
d2l.plot(list(range(1, 201)), curves, 'epoch', 'accuracy',
         fmts=('C0-', 'C1-', 'C0--', 'C1--'), figsize=(5, 3))
d2l.plt.legend(['train, true labels', 'test, true labels',
                'train, random labels', 'test, random labels'],
               loc='center right', bbox_to_anchor=(1, 0.4));
```


看这两次运行证明了什么：

- 在**真实标签**上，训练准确率在 60–90 轮内达到 $100\%$，而测试准确率在 $80\%$ 以上进入平台（即便训练图像只有 $1{,}000$ 张）。
- 在**完全随机的标签**上，完全相同的架构与优化器（optimizer）仍然达到 $100\%$ 的训练准确率（稍久一些，$\sim 120$–$150$ 轮），而测试准确率停留在 $10\%$ 的随机水平。

### 容量界的局限与归纳偏置（Limits of Capacity Bounds and Inductive Bias）

因为我们的 MLP 在随机标签上的训练误差（training error）为零（$\epsilon_{\mathcal{S}}(f) = 0$），而那里真正的总体误差（population error）是 $\epsilon(f) = 0.90$，*任何*只依赖于假设类（hypothesis class）$\mathcal{F}$、形如 $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ 的与分布无关的界，都必须有 $B(\mathcal{F}, n, \delta) \geq 0.90$，于是它在真实标签上同样空洞（练习 :exref:`ex_generalization-deep-complexity`）。

根据*没有免费的午餐定理*（no free lunch theorem） :cite:`Wolpert.1996`，没有一个学习器（learner）能在所有分布（distribution）上泛化；泛化取决于学习器的*归纳偏置（inductive bias）*——它在无穷多个插值函数里偏好哪一个——是否与真实数据的结构相符，正如 1-最近邻分类器（1-nearest-neighbor classifier）插值了 $100\%$ 的训练数据，却每当邻近输入共享标签时就能很好地泛化 :cite:`Cover.Hart.1967`。

## 双下降（Double Descent）
:label:`subsec_double_descent`

### 插值阈值与条件数（The Interpolation Threshold and Conditioning）

当我们把模型宽度 $h$ 增大到刚好超过样本量（sample size）$n$ 时会发生什么？让我们检验一个易于处理的*随机特征*（random-features）模型 :cite:`Rahimi.Recht.2007`：在我们的 $n = 1{,}000$ 张中心化训练图像上冻结经 He 初始化的第一层（layer）$\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$，预先算出 $10{,}000$ 个随机 ReLU 特征 `H` 与 `H_test`，把标签编码成独热（one-hot）矩阵 `Y`，并定义 `error(H, W2, y)`：

```{.python .input #generalization-deep-beyond-the-interpolation-threshold-1}
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 10000))  # He-initialized, frozen
mean = X_train.mean(axis=0)                         # The mean training image
H = np.maximum((X_train - mean) @ W1, 0)
H_test = np.maximum((X_test - mean) @ W1, 0)
Y = np.eye(10)[y_train]                             # One-hot labels

def error(H, W2, y):
    """Fraction of examples whose largest output is not their label."""
    return (np.argmax(H @ W2, axis=1) != y).mean()
```

现在把隐藏宽度 `h` 在从 $50$ 到 $10{,}000$ 的 15 个取值上扫描，用最小范数最小二乘（least squares）（`np.linalg.lstsq`）在前 `h` 列特征 `H[:, :h]` 上拟合输出权重（weight）$\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$，同时记录最小奇异值（singular value）`s_min[h]` 与 Frobenius 范数（Frobenius norm）`norm[h]`：

```{.python .input #generalization-deep-beyond-the-interpolation-threshold-2}
widths = [50, 100, 200, 400, 600, 800, 900, 1000, 1100, 1200, 1500, 2000,
          3000, 5000, 10000]
train_err, test_err, s_min, norm = [], [], {}, {}
for h in widths:
    W2, _, _, s = np.linalg.lstsq(H[:, :h], Y, rcond=None)
    train_err.append(error(H[:, :h], W2, y_train))
    test_err.append(error(H_test[:, :h], W2, y_test))
    s_min[h], norm[h] = s.min(), np.linalg.norm(W2)
d2l.plot([widths, widths, [1000, 1000]], [train_err, test_err, [0, 1]],
         'hidden units h', 'error', legend=['train', 'test', 'h = n'],
         xscale='log', fmts=('C0-', 'C1-', 'k:'), figsize=(5, 3))
```


这就是著名的*双下降*曲线 :cite:`Belkin.Hsu.Ma.ea.2019`：

1. **经典 U 形曲线（$h < n$）：**测试误差从 $h = 50$ 处的 $\sim 30\%$ 降到 $h = 200$ 附近的 $\sim 23\%$，然后恰好在*插值阈值* $h = n = 1{,}000$ 处窜到 $\sim 90\%$。
2. **第二次下降（$h > n$）：**当 $h$ 越过 $n = 1{,}000$、一直增到 $10{,}000$ 时，每个模型都插值了训练集，测试误差却回落到 $\sim 20\%$，胜过最好的欠参数化（underparameterized）模型。

为什么测试误差在 $h = n$ 处如此剧烈地尖峰，又在 $h \gg n$ 时愈合？让我们查看 $\mathbf{H}_{:, :h}$ 的最小奇异值 $s_{\min}$ 以及 Frobenius 范数 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$：

```{.python .input #generalization-deep-conditioning-at-the-threshold-1}
for h in (200, 900, 1000, 1100, 10000):
    print(f'h = {h:5d}: smallest singular value {s_min[h]:.1e}, '
          f'norm of W2 {norm[h]:6.1f}')
```


在 $h = n = 1{,}000$ 处，$\mathbf{H}$ 是一个 $1000 \times 1000$ 的方阵，其最小奇异值 $s_{\min}$ 极小，于是唯一的精确逆 $\mathbf{H}^{-1}\mathbf{Y}$ 把标签噪声除以 $s_{\min}$，使 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 爆炸到数百乃至更大。当 $h \gg n$ 时，多出来的列开辟出一个由精确插值器构成的 $(h - n)$ 维子空间（subspace），使*最小范数*解能够避开条件很差的方向，并把 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 一路收到 $\sim 2$。事实上，把 $h = 1{,}000$ 固定，把训练集从 $n = 500$ 加倍到 $n = 1{,}000$，会让未经正则化的拟合不偏不倚地落在 $h = n$ 这道悬崖上，并把测试误差从 $\sim 30\%$ *抬升*到 $85\text{--}90\%$：

```{.python .input #generalization-deep-conditioning-at-the-threshold-2}
for n in (500, 1000):
    W2 = np.linalg.lstsq(H[:n, :1000], Y[:n], rcond=None)[0]
    test_error = error(H_test[:, :1000], W2, y_test)
    print(f'{n} training images: test error {test_error:.2f}')
```


## 梯度下降的隐式偏置（Implicit Bias of Gradient Descent）
:label:`subsec_implicit_regularization`

上面的第二次下降，靠的是 `lstsq` 在无穷多个零损失解里挑出*最小范数*插值器。值得注意的是，梯度下降内建了完全相同的偏好——一种*隐式偏置*（或*隐式正则化*（implicit regularization）），即便没有任何显式惩罚项也在起作用。

### 平方损失下的最小范数插值（Minimum-Norm Interpolation under Squared Loss）

对于过参数化的线性系统 $\mathbf{H}\mathbf{w} = \mathbf{y}$（$h > n$，行满秩（full row rank）），唯一的最小范数插值器是 $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$。

**命题.** 在 $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$ 上、从 $\mathbf{w}_0 = \mathbf{0}$ 出发、采用能收敛的固定步长（step size）的梯度下降，收敛到最小范数插值器 $\mathbf{w}^\star$。

**证明.** 每一个梯度 $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ 都落在 $\mathbf{H}$ 的行空间（row space）里。从 $\mathbf{w}_0 = \mathbf{0}$ 出发，每一次迭代 $\mathbf{w}_t$，因而极限 $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$，都停留在 $\mathbf{H}$ 的行空间中（:numref:`fig_mdl-mlp-min-norm`）。既然 $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$，便有 $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$，且 $\mathbf{w}_{\infty} = \mathbf{w}^\star$。任何其他插值器 $\mathbf{w}^\star + \mathbf{v}$ 都满足 $\mathbf{H}\mathbf{v} = \mathbf{0}$（因此 $\mathbf{v} \perp \mathbf{w}^\star$），范数严格更大：$\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$。$\blacksquare$

![梯度下降在欠定线性方程 $\mathbf{h}^\top\mathbf{w} = y$ 上严格垂直于解超平面移动，因此从 $\mathbf{0}$（蓝色）出发会落到最小范数解 $\mathbf{w}^\star$，而从 $\mathbf{w}_0 \neq \mathbf{0}$（橙色）出发则会保留 $\mathbf{w}_0$ 的零空间（null space）分量。](../img/mdl-mlp-min-norm.svg)
:label:`fig_mdl-mlp-min-norm`

让我们在 $100$ 个未知量的 $20$ 条方程上数值验证这一命题，并把 $\mathbf{w}_0 = \mathbf{0}$ 与一次随机初始化加以比较：

```{.python .input #generalization-deep-minimum-norm-interpolation}
H_small = rng.normal(size=(20, 100))
y_small = rng.normal(size=20)
w_star = np.linalg.lstsq(H_small, y_small, rcond=None)[0]
lr = 1 / np.linalg.norm(H_small, 2) ** 2  # Below 2 / largest curvature
for name, w in (('zero', np.zeros(100)), ('random', rng.normal(size=100))):
    for _ in range(2000):
        w = w - lr * H_small.T @ (H_small @ w - y_small)
    residual = np.linalg.norm(H_small @ w - y_small)
    print(f'start {name:6s}: residual {residual:.0e}, norm '
          f'{np.linalg.norm(w):5.2f}, distance to w* '
          f'{np.linalg.norm(w - w_star):.1f}')
```


### 逻辑损失下的最大间隔分类（Maximum-Margin Classification under Logistic Loss）

在线性可分（linearly separable）的二分类（binary classification）数据（$y_i \in \{-1, +1\}$）上，逻辑（交叉熵（cross-entropy））损失 $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$ 使得 $\|\mathbf{w}_t\|_2 \to \infty$（当 $t \to \infty$），而 :citet:`Soudry.Hoffer.Nacson.ea.2018` 证明*方向* $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 以 $1/\log t$ 的速率收敛到硬间隔支持向量机（hard-margin support vector machine, SVM）的*最大间隔分离器*（:numref:`fig_mdl-mlp-max-margin`），因为间隔最小的支持向量（support vector）主导了 $\log(1 + e^{-m})$ 指数衰减的尾部（多层 ReLU 网络中，层的重缩放如何使按参数范数衡量的间隔变复杂，见练习 :exref:`ex_generalization-deep-implicit-bias`）。

![在线性可分的逻辑回归上，梯度下降把 $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 转向最大间隔超平面（左），其对数速率在训练准确率达到 $100\%$ 之后仍会持续很久（右）。](../img/mdl-mlp-max-margin.svg)
:label:`fig_mdl-mlp-max-margin`

## 早停（Early Stopping）
:label:`subsec_early_stopping`

即便 MLP 的容量足以记住被破坏的标签，梯度下降仍会*先学会干净的结构化模式*，而*很久以后才记住标签噪声* :cite:`Arpit.Jastrzebski.Ballas.ea.2017`。让我们破坏 $1{,}000$ 张图像的训练集里 $20\%$ 的标签，并在 200 轮里分别跟踪干净训练样本、标错的训练样本（按其被破坏后的标签计分）以及 $1{,}000$ 张干净验证图像上的准确率：

```{.python .input #generalization-deep-clean-labels-first}
labels = corrupt(y_train, 0.2, rng)
wrong = labels != y_train
trainer = Tracker(max_epochs=200, datasets={
    'clean': ArrayData(X_train[~wrong], labels[~wrong], 1000),
    'mislabeled': ArrayData(X_train[wrong], labels[wrong], 1000),
    'validation': ArrayData(X_val, y_val, 1000),
    'test': ArrayData(X_test, y_test, 1000)})
trainer.fit(MLP(num_hiddens=256, lr=0.1), ArrayData(X_train, labels))
acc = trainer.accuracy
d2l.plot(list(range(1, 201)), [acc['clean'], acc['mislabeled'],
                               acc['validation']], 'epoch', 'accuracy',
         legend=['clean training labels', 'wrong training labels',
                 'validation'], figsize=(5, 3))
```


到第 20 轮，MLP 已经把超过 $80\%$ 的干净训练图像分对，同时记住的被破坏标签还不到 $20\%$，验证准确率也在这个早期窗口达到峰值，随后晚期对噪声的记忆把它拖下来。*早停*在验证表现于指定的*耐心*（patience）窗口内不再改善时停止训练（练习 :exref:`ex_generalization-deep-patience`），并恢复最佳验证检查点（checkpoint），从而挽回几个百分点的测试准确率，同时省下计算；在线性最小二乘里，它的作用类似于 $\ell_2$ 权重衰减（weight decay）（见练习 :exref:`ex_generalization-deep-early-stopping-ridge`）：

```{.python .input #generalization-deep-stopping-rule}
best = int(np.argmax(acc['validation']))
print(f'best validation accuracy after epoch {best + 1}: '
      f'test accuracy {acc["test"][best]:.3f}')
print(f'after all 200 epochs: test accuracy {acc["test"][-1]:.3f}')
```


早停的一个著名例外是*顿悟（grokking）* :cite:`Power.Burda.Edwards.ea.2022`（:numref:`fig_grokking`，练习 :exref:`ex_generalization-deep-grokking`）：在小型算法任务（例如模加法（modular addition））上用权重衰减训练的网络，会迅速记住训练表，而验证准确率在长达 $100\times$ 的时间里停留在接近随机猜测的水平，然后突然跳到 $100\%$。

![顿悟（:citet:`Power.Burda.Edwards.ea.2022`）：在模算术上，训练准确率在 $\sim 10^3$ 步之内饱和，而验证准确率要到 $\sim 10^5$ 步之后才跳到泛化。](../img/mdl-mlp-grokking.svg)
:label:`fig_grokking`

## 小结

过参数化的神经网络（neural network）可以记住完全随机的标签，同时在有结构的数据上泛化良好，这使与分布无关的容量界变得空洞，并把解释的责任放到归纳偏置上。在随机特征最小二乘里，测试误差在插值阈值 $h = n$ 处出现尖峰，那里极小的最小奇异值 $s_{\min}(\mathbf{H})$ 膨胀了 $\|\mathbf{W}^{(2)}\|$，而当 $h \gg n$ 时最小范数插值把权重铺到冗余特征上，测试误差第二次下降。值得注意的是，从零出发的梯度下降在平方损失下会自动找到这个最小范数插值器，并在逻辑损失下于方向上收敛到最大间隔分离器。因为梯度下降还会在记住被破坏的标签之前先拟合连贯的模式，在验证集上早停是一种简单而有效的正则化。

## 练习

1. **复杂度度量的局限。**考虑一个对每一个数据分布都成立的泛化界：在抽取 $n$ 个训练样本时，以至少 $1 - \delta$ 的概率，类 $\mathcal{F}$ 中的每一个分类器 $f$ 都满足

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    这里 $\epsilon(f)$ 是总体误差，$\epsilon_\mathcal{S}(f)$ 是训练误差，而 $B$ 只依赖于 $\mathcal{F}$、$n$ 与 $\delta$，正如 VC 界中的项 $c\sqrt{(v + \log(1/\delta))/n}$ 那样。正文用 1,000 张图像上的随机标签论证针对了这样一个界。
    1. 假设训练还能在全部 60,000 张 Fashion-MNIST 训练图像上、当标签均匀随机抽取时，找到 $\mathcal{F}$ 中一个训练误差为零的成员，正如 :citet:`zhang2021understanding` 对图像分类器所观察到的。由此得到 $B(\mathcal{F}, 60{,}000, \delta)$ 的什么下界？这个界对在真实标签上训练的网络又能保证什么？
    1. 后来的许多界让第二项依赖于训练所返回的那个分类器，例如通过其权重的范数，或通过它在训练样本上的间隔。论证的哪一步不再成立？若这个界要对真实标签说出些什么，该量在随机标签的那次运行上必须表现出什么？
   :exlabel:`ex_generalization-deep-complexity`
1. [code] **基于耐心的停止。**`FashionMNIST` 把 Fashion-MNIST 的测试集（test set）用作验证数据，因此改为留出 10,000 张训练图像作为验证集。像 :numref:`sec_mlp-implementation` 那样，在其余图像上训练一个隐藏层有 256 个单元的 MLP，轮数固定且大到足以过拟合，并在每一轮之后记录验证损失与测试准确率。容差为 $\theta$、耐心为 $k$ 的规则在验证损失连续 $k$ 轮未能比其最佳值改善超过 $\theta$ 时停止，然后保留到目前为止验证损失最低的那一轮的参数。
    1. 固定 $\theta$，把该规则用到记录下来的曲线上，取 $k \in \{1, 5, 20\}$。对每个 $k$，报告停止的轮次、保留的轮次，以及二者的测试准确率。
    1. 保留轮次上的测试准确率如何依赖于 $k$？把这种依赖与验证损失逐轮的波动联系起来。

    *改编自 Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html),
    第 3 章。*
   :exlabel:`ex_generalization-deep-patience`

1. [code] **阈值处的权重衰减。**把双下降实验中的最小范数拟合替换成 :numref:`sec_weight_decay` 的岭回归（ridge regression）解
   $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
   \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$，它像那里一样，对 $n$ 个样本上的平方误差取平均。
    1. 对 $\lambda \in \{10^{-5},
       10^{-3}, 10^{-1}\}$ 画出测试误差随宽度的变化。$h = n$ 处的尖峰会怎样？
    1. 证明当 $h > n$ 时，岭回归解在 $\lambda \to 0$ 时趋近最小范数解。提示：写下
       $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
       \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top =
       \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$。
    1. 对每个宽度，在 1,000 张验证图像上选择 $\lambda$。调好的模型其曲线是否仍然下降两次？
1. **早停与权重衰减。** ● 早停限制的是训练轮数，权重衰减限制的是权重。线性最小二乘把这件事说精确。设 $\mathbf{X}^\top\mathbf{X}/n$ 的特征值（eigenvalue）为 $\mu_i > 0$，设 $\mathbf{w}^*$ 最小化 $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，并从 $\mathbf{w}_0 = \mathbf{0}$ 出发、以学习率（learning rate）$\eta < 1/\max_i \mu_i$ 对 $L$ 做梯度下降。
    1. 证明 $t$ 步之后，$\mathbf{w}_t$ 沿第 $i$ 个特征向量（eigenvector）的坐标等于 $\mathbf{w}^*$ 的相应坐标乘以 $1 - (1 - \eta\mu_i)^t$。
    1. $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$ 的极小化把同一坐标缩放 $\mu_i/(\mu_i + \lambda)$（:numref:`subsec_wd-shrinkage`）。$\lambda$ 作为 $\eta$ 与 $t$ 的函数取何值时，两个因子在 $\eta\mu_i t \ll 1$ 的方向上与在 $\eta\mu_i t \gg 1$ 的方向上都会近似相符？

    *改编自 Ian Goodfellow、Yoshua Bengio 与 Aaron Courville,
    [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html),
    第 7.8 节。*
   :exlabel:`ex_generalization-deep-early-stopping-ridge`
1. **逻辑损失的隐式偏置。** ● 对线性可分的数据，逻辑损失上的梯度下降在方向上收敛到最大间隔分离器 :cite:`Soudry.Hoffer.Nacson.ea.2018`。取标签 $y_i \in \{-1, +1\}$。
    1. 对线性预测器 $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$，证明在可分数据上损失 $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ 对每一个 $\mathbf{w}$ 都为正，但下确界为零。由此得出：当梯度下降把损失驱向零时 $\|\mathbf{w}_t\|$ 无界增长，因此只有方向 $\mathbf{w}_t/\|\mathbf{w}_t\|$ 能够收敛。
    1. 对两层 ReLU 网络 $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$，证明把 $(\mathbf{w}_j, v_j)$ 换成 $(c_j\mathbf{w}_j, v_j/c_j)$（$c_j > 0$）不会改变 $f$。在这些重缩放上求出 $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ 的最小值。解释为什么用网络的参数范数衡量的间隔，与线性预测器用 $\|\mathbf{w}\|$ 衡量的间隔不同，并不只是函数 $f$ 本身的性质。
   :exlabel:`ex_generalization-deep-implicit-bias`

1. [extended] **顿悟。** ●● 复现 :citet:`Power.Burda.Edwards.ea.2022` 的设置：训练一个小网络（他们用的是两层 Transformer，但在独热对上用一个宽 MLP 也同样可行），从数对 $(a, b)$ 预测 $c = (a + b) \bmod 97$，用全部数对中随机的 50% 做训练，带权重衰减，训练 $10^5$ 步或更多。把训练准确率与验证准确率对步数的对数作图，并与 :numref:`fig_grokking` 比较。泛化出现之前的延迟如何随训练比例以及权重衰减的强度变化？
   :exlabel:`ex_generalization-deep-grokking`

[讨论](https://d2l.discourse.group/t/7473)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.5]{.kicker}

深度学习中的泛化<br>**随机标签记忆 · 双下降 · 最小范数与最大间隔的隐式偏置 · 早停与顿悟**
:::
:::

::: {.slide title="深度学习中的过参数化悖论"}
[经典直觉与现代直觉]{.kicker}

::: {.cols .vc}
::: {.col}
- **经典阈值（$p / n = 1.0$）：**一个 19 次多项式（$p = 20$）在插值 $n = 20$ 个带噪声的点时会剧烈振荡（测试均方误差（mean squared error）$\geq 10^5$，而真实的三次曲线为 $0.01$）。
- **过参数化的 MLP（$p \gg n$）：**我们的 256 单元 MLP（$p = 203{,}530$）在 $n = 60{,}000$ 张图像上达到 $\sim 87\%$ 的测试准确率（$p/n = 3.4$），并在 $n = 1{,}000$ 张图像上、于 $100\%$ 训练准确率时达到 $\approx 80\%$ 的测试准确率（$p/n = 203.5$）。
- **疑难：**要解释为何 $p/n = 203.5$ 仍能泛化，需要检验容量、在 $h = n$ 处的条件，以及随机梯度下降（stochastic gradient descent, SGD）的隐式偏置。
:::

::: {.col .fig .big}
@fig:ch04-mlp-overparam-paradox
:::
:::
:::

::: {.slide title="实验一：记忆随机标签与真实标签"}
[记忆与容量]{.kicker}

依照 Zhang 等人（2017），我们把经 He 初始化的 256 单元 MLP（$203{,}530$ 个参数）在 $n = 1{,}000$ 张 Fashion-MNIST 图像上训练 $200$ 轮，一次用真实标签，一次用均匀随机的标签：

::: {.cols .vc}
::: {.col}
- **真实标签（`fraction = 0`）：**在 60–90 轮内达到 $100\%$ 的训练准确率，测试准确率则在 $80\%$ 以上进入平台。
- **随机标签（`fraction = 1`）：**完全相同的网络与 SGD 学习率仍然达到 **$100\%$ 的训练准确率**（在 $\sim 120$–$150$ 轮内），测试准确率处于 $10\%$ 的随机水平。
:::

::: {.col .fig .big}
@!generalization-deep-fitting-random-labels-5
:::
:::
:::

::: {.slide title="为什么与分布无关的容量界是空洞的"}
[记忆与容量 · 理论]{.kicker}

::: {.cols .vc}
::: {.col}
$$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$$

- **朴素的参数计数失败：**把 VC 维近似为 $v \approx p = 203{,}530$，在 $n = 60{,}000$ 上给出 $\sqrt{p/n} \approx 1.84 > 1$。
- **随机标签击破*每一个*对标签视而不见的类界：**因为 $B(\mathcal{F}, n, \delta)$ 只依赖于函数类 $\mathcal{F}$ 与样本量 $n$，在随机标签上达到 $\epsilon_{\mathcal{S}}(f) = 0$（$\epsilon(f) = 0.90$）就迫使在真实标签上也有 $B(\mathcal{F}, n, \delta) \ge 0.90$。
:::

::: {.col .fig}
@fig:ch04-mlp-vacuous-vc-bound
:::
:::
:::

::: {.slide title="没有免费的午餐，以及归纳偏置的作用"}
[归纳偏置]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有免费的午餐（Wolpert，1996）：**对未见输入的全部可能标记均匀平均时，每一个学习算法的期望测试误差都完全相同。
- **插值 $\neq$ 过拟合：**1-最近邻达到 $100\%$ 的训练准确率，却凭借局部的 Voronoi 光滑性使渐近测试误差 $\le 2\epsilon^\star$。
- **深度学习的归纳偏置：**过参数化的 MLP 加上 SGD，选出最小范数 / 最大间隔的插值器，在噪声之前先拟合连贯的信号。
:::

::: {.col .fig .big}
@fig:ch04-mlp-inductive-bias-map
:::
:::
:::

::: {.slide title="经典偏差–方差（bias–variance）U 形曲线与过参数化"}
[从经典情形到现代情形]{.kicker}

在经典的欠参数化情形（$h < n$）里，增加容量会降低训练误差，而测试误差画出一条 U 形曲线：

::: {.cols .vc}
::: {.col}
- **欠拟合（underfitting）（U 的左侧）：**特征太少，捕捉不到真实信号。
- **趋近 $h = n$ 时的过拟合（U 的右侧）：**参数刚刚够插值全部 $n$ 个带噪声的点，迫使训练样本之间出现剧烈振荡。
- **图之外的问题：**当宽度 $h$ *越过* $n$（$h \gg n$）、存在无穷多个零误差插值器、而我们选出**最小范数**的那一个时，会发生什么？
:::

::: {.col .fig .big}
![](../img/mdl-gen-capacity-error.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="随机特征最小二乘中的双下降"}
[双下降 · 实验]{.kicker}

我们在 $n = 1{,}000$ 张图像上冻结一个经 He 初始化的随机 ReLU 层 $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$，并用最小范数最小二乘（`np.linalg.lstsq`）在宽度 $h \in [50, 10{,}000]$ 上拟合 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$：

::: {.cols .vc}
::: {.col}
- **经典 U 形曲线（$h < 1{,}000$）：**测试误差在 $h = 200$ 处降到 $\sim 23\%$，然后恰好在**插值阈值** $h = n = 1{,}000$ 处尖峰到 $\sim 90\%$。
- **第二次下降（$h > 1{,}000$）：**越过 $h = n$ 之后训练误差保持为 $0$，测试误差却在 $h = 10{,}000$ 处落到 $\sim 20\%$，胜过最好的 $h < n$ 模型。
:::

::: {.col .fig .big}
@!generalization-deep-beyond-the-interpolation-threshold-2
:::
:::
:::

::: {.slide title="为什么测试误差在 h = n 处尖峰：奇异条件"}
[双下降 · 条件]{.kicker}

查看最小奇异值 $s_{\min}(\mathbf{H})$ 与权重范数 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$，既能解释 $h = n$ 处的尖峰，也能解释 $h \gg n$ 处的愈合：

@!generalization-deep-conditioning-at-the-threshold-1

- **在 $h = n = 1{,}000$ 处：**$\mathbf{H}$ 是一个 $1000 \times 1000$ 的方阵，有唯一的精确逆 $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$。因为随机特征有近乎共线的方向（$s_{\min} \sim 10^{-4}\text{--}10^{-2}$），对 $\mathbf{H}$ 求逆会把标签噪声除以 $s_{\min}$，从而使 $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ 爆炸。
- **在 $h = 10{,}000 \gg n$ 处：**额外的特征提供一个 $9{,}000$ 维的精确插值器子空间，使最小范数拟合能够把权重铺到条件良好的方向上（$\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$）。
:::

::: {.slide title="何时增加训练数据反而伤害测试准确率"}
[双下降 · 随样本]{.kicker}

因为病态的悬崖沿着对角线 $h = n$ 分布，在*固定*的模型宽度 $h = 1{,}000$ 上增大样本量 $n$，可能把一个过参数化模型推上插值阈值：

@!generalization-deep-conditioning-at-the-threshold-2

::: {.d2l-note .warn}
宽度固定在 $h = 1{,}000$ 时，在 $n = 500$ 张图像上训练安全地处在过参数化区域（$h = 2n$，测试误差 $\sim 28\text{--}30\%$），而把数据集加倍到 $n = 1{,}000$ 则正好落在 $h = n$ 上，测试误差恶化到 $85\text{--}89\%$。正则化（$\ell_2$ 岭惩罚）阻尼 $1/s_{\min}$，并消除这一尖峰。
:::
:::

::: {.slide title="隐式偏置一：最小二乘中的最小范数拟合"}
[隐式偏置 · 平方损失]{.kicker}

为什么 `lstsq` 的最小范数偏好在 $h \gg n$ 时能够泛化？因为**从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降会自动找到最小范数插值器**，无需任何显式正则化：

::: {.cols .vc}
::: {.col}
$$\nabla_{\mathbf{w}} \tfrac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2 = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y}) \in \mathrm{row}(\mathbf{H})$$

- **行空间不变：**每一步梯度都是 $\mathbf{H}$ 各行的线性组合。从 $\mathbf{w}_0 = \mathbf{0}$ 出发，每一次迭代 $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ 都与 $\mathrm{null}(\mathbf{H})$ 正交。
- **勾股最优：**收敛时（$\mathbf{H}\mathbf{w}^\star = \mathbf{y}$），$\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$。任何其他插值器 $\mathbf{w}^\star + \mathbf{v}$（$\mathbf{H}\mathbf{v} = \mathbf{0}$）的范数都严格更大：$\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$。
:::

::: {.col .fig}
![](../img/mdl-mlp-min-norm.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="最小范数隐式偏置的数值验证"}
[隐式偏置 · 验证]{.kicker}

在一个欠定的 $20 \times 100$ 系统上做 $2{,}000$ 步无正则的梯度下降，证实了初始化 $\mathbf{w}_0$ 的作用：

@!generalization-deep-minimum-norm-interpolation

- **初始化为 $\mathbf{w}_0 = \mathbf{0}$：**收敛到精确的最小范数解 $\mathbf{w}^\star$（`distance to w* = 0.0`，范数低于 $1$）。
- **初始化为随机的 $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$：**仍然插值数据（`residual` 处于舍入误差），但保留了初始的零空间分量 $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$，最终的权重范数大出 $10\times$ 以上。
:::

::: {.slide title="隐式偏置二：分类中的最大间隔方向"}
[隐式偏置 · 分类]{.kicker}

在逻辑（交叉熵）损失 $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$ 下，梯度下降对线性可分的分类（$y_i \in \{-1, +1\}$）有怎样的隐式偏置？

::: {.cols .vc}
::: {.col}
- **范数发散，方向收敛：**因为对一切有限间隔都有 $\log(1 + e^{-m}) > 0$，$\|\mathbf{w}_t\|_2 \to \infty$，而 $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ 转向硬间隔支持向量机的**最大间隔分离器**（Soudry 等人，2018）。
- **为什么训练准确率达到 $100\%$ 之后间隔仍在改善：**间隔最小的边界样本主导梯度 $\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$，在训练误差碰到 $0$ 之后很久仍把测试误差往下推。
:::

::: {.col .fig}
![](../img/mdl-mlp-max-margin.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="时间上的偏置：SGD 先拟合干净结构，再拟合噪声"}
[早停 · 动态]{.kicker}

在带噪声的数据集上，梯度下降呈现出鲜明的时间顺序（Arpit 等人，2017）。把我们 $1{,}000$ 个 Fashion-MNIST 标签中的 $20\%$ 加以破坏（$\sim 18\%$ 确实标错），我们分别跟踪干净训练样本、标错的训练样本以及干净验证图像上的准确率：

::: {.cols .vc}
::: {.col}
- **第 1–20 轮（先学干净的窗口）：**干净图像上方向一致的梯度把干净训练准确率推到 $80\%$ 以上，同时被记住的错误标签不到 $20\%$；验证准确率在这里达到峰值。
- **第 20–200 轮（记忆阶段）：**随着干净残差缩小，SGD 把相互冲突的错误标签拟合到 $\sim 100\%$，把验证准确率拉低若干个百分点。
:::

::: {.col .fig .big}
@!generalization-deep-clean-labels-first
:::
:::
:::

::: {.slide title="早停及其例外：顿悟"}
[早停与顿悟]{.kicker}

在最佳验证检查点停止训练（*早停*）可以防止晚期对噪声的记忆，不过带权重衰减的算法任务可能表现出相反的现象（*顿悟*，Power 等人，2022）：

::: {.cols .vc}
::: {.col}
@!generalization-deep-stopping-rule

- **早停作为隐式岭回归：**在线性最小二乘中，以学习率 $\eta$ 走 $t$ 步后停止，作用类似于 $\lambda \approx 1/(\eta t)$ 的 $\ell_2$ 权重衰减。
- **顿悟这一例外（右）：**在带权重衰减的模加法 $(a + b) \bmod 97$ 上，训练准确率到 $10^3$ 步就达到 $100\%$，而验证准确率停在随机水平，直到 $10^5$ 步才跳到 $100\%$。
:::

::: {.col .fig}
![](../img/mdl-mlp-grokking.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：容量、条件与隐式偏置"}
[检查]{.kicker}

检验你对现代泛化现象的理解：

1. **被破坏标签的算术：**当 $1{,}000$ 个标签里有 $20\%$、跨 $10$ 个类别被均匀随机重抽，且网络在第 200 轮记住了 $100\%$ 的被破坏训练集时，用*真实的*、未被破坏的训练标签来衡量，它的准确率是多少？
2. **从非零起点出发的梯度下降：**对单个线性方程 $w_1 + 2w_2 = 4$（$\mathbf{h} = (1, 2)^\top$），梯度下降在初始化为 $\mathbf{w}_0 = (0, 0)$ 与 $\mathbf{w}_0 = (1, 1)$ 时分别收敛到哪里？
3. **消除双下降的尖峰：**为什么加上 $\ell_2$ 岭惩罚 $\lambda\mathbf{I}$ 就能消除插值阈值 $h = n$ 处的测试误差尖峰？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **真实标签上的准确率为 $82\%$：**重抽的标签有 $1/10$ 的机会碰巧等于真实类别，因此 $0.20 \times (9/10) = 18\%$ 的训练标签是真正标错并被记住的。
2. **投影到 $w_1 + 2w_2 = 4$：**从 $(0, 0)$ 出发，落到最小范数点 $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$（范数 $1.79$）。从 $(1, 1)$ 出发，沿 $\mathbf{h}$ 走到 $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$（范数 $1.84$）。
3. **阻尼 $s_{\min}$：**岭回归把奇异值求逆 $1/s_i$ 换成 $s_i / (s_i^2 + n\lambda)$，从而在 $h = n$ 处给微小奇异值 $s_{\min} \approx 0$ 的放大加上界。
:::
:::

::: {.slide title="小结：深度学习中的泛化"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **容量与双下降：**随机标签记忆使对标签视而不见的 VC 界变得空洞；测试误差在 $h = n$ 处尖峰（$s_{\min}(\mathbf{H}) \approx 0$），并在 $h \gg n$ 时下降。
- **空间上的隐式偏置：**从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降在平方损失下找到最小 $\ell_2$ 范数插值器，并在逻辑损失下转向最大间隔的支持向量机分离器。
- **时间上的隐式偏置：**SGD 在约 20 轮里先拟合连贯的干净标签，然后才记住噪声，使早停表现得像 $\lambda \approx 1/(\eta t)$ 的岭正则化。
:::

::: {.col .fig .big}
@fig:ch04-mlp-gen-summary
:::
:::
:::
