```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 权重衰减（Weight Decay）
:label:`sec_weight_decay`

在 :numref:`sec_generalization_basics` 中，我们以最直接的方式控制了模型（model）的复杂度（complexity）：改变多项式（polynomial）特征（feature）的离散个数 $k + 1$。然而离散的特征选择（feature selection）很快就会碰壁。在具有成百上千个特征的高维（high-dimensional）问题里，可能的特征子集有 $2^d$ 个；更糟的是，我们看到多项式一旦过拟合（overfitting），其权重（weight）$w_j$ 就会膨胀到数百万乃至更大，以便让几乎共线（collinear）的特征彼此抵消。

为了在最简单的双特征形式下看清这一核心病征，设想用并排放置的两支带噪声（noise）的温度计 $x_1$ 与 $x_2$ 来预测室温，每支读数都是真实温度加上一点彼此独立的微小噪声晃动。考虑两个权重之和为 $2$ 的线性模型（linear model）：

- **模型 A** 取 $\mathbf{w} = (1, 1)^\top$，对两支传感器取平均，把传感器噪声的方差（variance）削减一半。
- **模型 B** 取 $\mathbf{w} = (501, -499)^\top$。每当两支温度计读数一致，$501 x_1 - 499 x_2 = 2 x_1$ 就给出同样的平均值，然而两支传感器之间任何微小差异 $x_1 - x_2$ 都会被放大 $500$ 倍。

在一份较小的训练（training）样本（sample）上，若 $x_1 - x_2$ 碰巧与标签（label）噪声略有相关，未经正则化（regularization）的最小二乘（least squares）会选中 $(501, -499)^\top$，只为从训练误差（training error）上削去薄薄一层，却在新的读数上严重失败。怎样才能把全部 $d$ 个特征留在模型里，同时防止权重沿着难以确定的方向急剧膨胀？

经典的补救办法，在统计学（statistics）中称为*岭回归*（ridge regression）或 *Tikhonov 正则化*（Tikhonov regularization）:cite:`Hoerl.Kennard.1970,tikhonov1977solutions`，在深度学习（deep learning）中称为权重衰减，就是把平方欧氏范数（Euclidean norm）$\|\mathbf{w}\|_2^2$ 上的光滑 L2 惩罚（L2 penalty）直接加到损失函数（loss function）上。本节从四个互补的视角推导权重衰减（带惩罚的优化、随机梯度下降（stochastic gradient descent, SGD）中逐步的乘性衰减（multiplicative decay）、贝叶斯（Bayesian）高斯（Gaussian）先验（prior），以及沿 $\mathbf{X}^\top\mathbf{X}$ 的特征向量（eigenvector）做谱收缩（spectral shrinkage）），并且既从零开始实现，也在全部四个框架（framework）里做简洁实现。

```{.python .input #weight-decay}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #weight-decay}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #weight-decay}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #weight-decay}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 范数惩罚（Norm Penalties）

### 带惩罚的损失（The Penalized Loss）

我们不再限制特征的个数，而是通过惩罚权重向量（vector）的平方 $\ell_2$ 范数 $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$，来控制线性模型的有效容量（capacity）。把这项惩罚以非负的*正则化常数*（regularization constant）$\lambda \geq 0$ 加到均方误差（mean squared error）损失 $L(\mathbf{w}, b)$ 上，就得到正则化目标（objective）：

$$L(\mathbf{w}, b) + \frac{\lambda}{2} \|\mathbf{w}\|_2^2.$$
:eqlabel:`eq_wd-objective`

同样，因子 $\frac{1}{2}$ 会在对 $\|\mathbf{w}\|_2^2$ 求导时把那个 $2$ 消掉。注意 :eqref:`eq_wd-objective` 的三个基本性质：

1. **用 $\lambda$ 做权衡：** 取 $\lambda = 0$ 就回到未经正则化的最小二乘；增大 $\lambda$，就是对大权重课以更陡的税，把 $\mathbf{w}$ 拉向 $\mathbf{0}$（并且当 $\lambda \to \infty$ 时驱动 $\mathbf{w} \to \mathbf{0}$）。
2. **为什么不惩罚偏置（bias）$b$：** 偏置 $b$ 只是平移平均输出的水平，使之对齐目标 $y$ 的均值（mean）；若把 $b$ 收向零，那么当 $y$ 用开尔文而不是摄氏来度量时，每个预测都会偏向零，而模型对输入扰动的敏感度却一点也不会下降。
3. **特征缩放（feature scaling）举足轻重：** 因为 $\sum_j w_j^2$ 是把各坐标（coordinate）上原始的平方系数加在一起，把某个特征从米改成毫米，会把它的权重 $w_j$ 除以 $1{,}000$，并使它在惩罚里的贡献缩小 $10^6$ 倍。实践中，人们先把特征标准化（standardize）到可比的尺度（零均值、单位方差），再施加各向同性（isotropic）的 $\|\mathbf{w}\|_2^2$ 惩罚。

为什么要惩罚平方 $\ell_2$ 范数？在两支温度计的例子里，$(1, 1)^\top$ 的 $\|\mathbf{w}\|_2^2 = 2$，而 $(501, -499)^\top$ 的 $\|\mathbf{w}\|_2^2 = 500{,}002$，因此哪怕极小的 $\lambda > 0$，也强烈偏好对两支传感器取平均，而不是把它们相减。

### 梯度步中的权重衰减（Weight Decay in the Gradient Step）

惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 怎样改变小批量（minibatch）SGD 的更新规则？由于 $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$，带惩罚的梯度（gradient）步是

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \left(\frac{\partial L}{\partial \mathbf{w}} + \lambda \mathbf{w}\right) = (1 - \eta \lambda) \mathbf{w} - \eta \frac{\partial L}{\partial \mathbf{w}}.$$
:eqlabel:`eq_wd-update`

看右边的第一项：**在走通常那一步由数据驱动的梯度 $-\eta\,\partial L / \partial \mathbf{w}$ 之前，我们先把权重向量乘以 $(1 - \eta\lambda) < 1$，于是每次更新都把它略微向零收缩（“衰减”）。** 这个乘性收缩因子（shrinkage factor）$(1 - \eta\lambda)$，正是深度学习的实践者把 $\ell_2$ 正则化称为*权重衰减*的原因。（对普通 SGD 而言，把 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 加进损失，与按 $(1 - \eta\lambda)$ 衰减权重，在代数上是同一件事；对 :numref:`chap_optimization` 中 Adam 这样的自适应优化器（optimizer），把乘性的权重衰减解耦成 *AdamW*，差别就很重要。）

### $\ell_1$ 惩罚与稀疏性（The ℓ₁ Penalty and Sparsity）

如果把平方 $\ell_2$ 范数 $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$ 换成 $\ell_1$ 范数 $\|\mathbf{w}\|_1 = \sum_j |w_j|$，也就是统计学中的*套索*（Lasso）:cite:`Tibshirani.1996`，又会怎样？比较二者约束集（constraint set）的几何（:numref:`fig_ridge_geometry`），差别十分醒目。在 $\|\mathbf{w}\|_2^2 \leq r^2$ 的约束下最小化数据损失 $L(\mathbf{w})$，搜索范围是一只光滑的圆盘（在 $\mathbb{R}^d$ 中则是球），损失的椭圆等高线几乎总是在*每一个*坐标 $w_j$ 都很小但非零的那一点碰上边界。反过来，在 $\|\mathbf{w}\|_1 \leq r$ 的约束下最小化 $L(\mathbf{w})$，搜索范围是一只尖角菱形（交叉多面体（cross-polytope）），顶点正好落在坐标轴上。椭圆等高线常常先撞上某个尖角，于是把许多坐标 $w_j$ 设成*精确的零*，并自动做特征选择（*稀疏性*）。

![$\ell_2$ 岭回归（左）与 $\ell_1$ 套索回归（右）的约束几何。从未经正则化的最小值 $\hat{\mathbf{w}}$ 向外扩张的数据损失 $L(\mathbf{w})$ 的椭圆等高线，通常在远离坐标轴处碰上光滑的 $\ell_2$ 圆（两个权重都保持非零），而它们常常正好在某根坐标轴上撞上 $\ell_1$ 菱形的尖角（于是 $w_2 = 0$）。](../img/mdl-linreg-ridge-geometry.svg)
:label:`fig_ridge_geometry`

### 权重上的高斯先验（A Gaussian Prior on the Weights）

正如高斯观测噪声下的最大似然（maximum likelihood）在 :numref:`subsec_normal_distribution_and_squared_loss` 中给出了平方数据损失，贝叶斯统计也为权重衰减给出同样干净的概率（probability）解释。假设在观测到任何数据之前，我们在权重上放置一个各向同性、零均值的高斯*先验分布*，$w_j \sim \mathcal{N}(0, \tau^2)$ 且彼此独立，于是 $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$，而标签服从 $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$。

根据贝叶斯定理（Bayes' theorem），*后验密度*（posterior density）$p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ 在最小化其负对数时达到最大（*最大后验*（maximum a posteriori, MAP）估计）：

$$\frac{1}{2\sigma^2} \sum_{i=1}^n \left(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\right)^2 + \frac{1}{2\tau^2} \|\mathbf{w}\|_2^2.$$

通除以 $n / \sigma^2$，就回到权重衰减目标 :eqref:`eq_wd-objective`，其中 $\lambda = \sigma^2 / (n\tau^2)$。注意这个比值多么合理：越是事先相信权重很小（更小的 $\tau^2$），或者观测越嘈杂（更大的 $\sigma^2$），就越需要更强的正则化 $\lambda$；而当样本量 $n \to \infty$ 时，惩罚 $\lambda = \sigma^2 / (n\tau^2) \to 0$，因为数据一旦充足，最终会自己说话。

## 从零开始的权重衰减（Weight Decay from Scratch）

为了看清权重衰减如何挽救一个权重个数几乎与训练样本一样多的模型，我们构造一个高维合成（synthetic）回归（regression）问题，其中维度（dimension）$d = 200$ 接近训练样本量 $n_{\textrm{train}} = 300$。具体而言，抽取输入 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$，并按下式生成标签

$$y = 0.05 + \sum_{j=1}^{200} 0.1\, x_j + \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1),$$

其中有 $300$ 个训练样本（小批量大小为 20）和 $1{,}000$ 个验证（validation）样本，使用 :numref:`sec_oo-design` 中的 `SyntheticRegressionData`。真实权重 $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ 的坐标尺度为 $\tau = 0.1$，噪声相当大：其标准差（standard deviation）$\sigma = 1$，与无噪声信号（signal）的尺度相当，$\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$。300 个样本在技术上虽然足以辨认全部 200 个权重，我们很快会看到，它们的许多线性组合只被很弱地钉住。

```{.python .input #weight-decay-high-dimensional-linear-regression}
tau, sigma, n = 0.1, 1.0, 300   # size of the weights, noise, examples
data = d2l.SyntheticRegressionData(w=d2l.ones(200) * tau, b=0.05,
                                   noise=sigma, num_train=n, num_val=1000,
                                   batch_size=20)
```

在训练任何东西之前，先为验证损失立下两个基准（benchmark）。对于相互独立的标准正态输入 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 与噪声 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，$(\mathbf{w}, b^*)$ 处的期望（expectation）损失等于 $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$（:numref:`sec_linear_scratch`）。一个忽略全部 200 个输入、处处预测 $b^*$ 的平凡常数模型，因此承担的期望损失为 $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$，而神谕（oracle）参数（parameter）$(\mathbf{w}^*, b^*)$ 达到 $\sigma^2/2 = 0.5$。任何学到的模型都必须稳稳落在 1.5 以下，才对得起它的 200 个权重。


### 带惩罚的模型（The Penalized Model）

我们定义 `l2_penalty(w)`，令它返回 $\frac{1}{2}\|\mathbf{w}\|_2^2$：

```{.python .input #weight-decay-defining-ell-2-norm-penalty}
def l2_penalty(w):
    return d2l.reduce_sum(w**2) / 2
```

我们从 :numref:`sec_oo-design` 子类化 `LinearRegressionScratch`（它是 :numref:`sec_linear_scratch` 中从零开始的模型的面向对象（object-oriented）版本）。只有 `training_step` 需要改动，使它返回带惩罚的目标 :eqref:`eq_wd-objective`，以便求导和优化。关键在于，`validation_step` 继续报告未加惩罚的平方损失，从而不同 $\lambda$ 下的验证损失仍然可以直接比较，都是对预测准确率（accuracy）的度量。

```{.python .input #weight-decay-defining-the-model-1}
%%tab pytorch, tensorflow, jax
class WeightDecayScratch(d2l.LinearRegressionScratch):
    def __init__(self, num_inputs, lambd, lr, sigma=0.01):
        super().__init__(num_inputs, lr, sigma)
        self.save_hyperparameters()

    def training_step(self, batch):
        loss = super().training_step(batch)
        return loss + self.lambd * l2_penalty(self.w)
```

```{.python .input #weight-decay-defining-the-model-1}
%%tab mxnet
class WeightDecayScratch(d2l.LinearRegressionScratch):
    def __init__(self, num_inputs, lambd, lr, sigma=0.01):
        super().__init__(num_inputs, lr, sigma)
        self.save_hyperparameters()

    def training_step(self, batch):
        loss = super().training_step(batch)
        return loss + self.lambd * l2_penalty(self.w.data())
```


### 有惩罚与无惩罚的训练（Training with and without the Penalty）

写下 `train_scratch(lambd, data)`，以学习率（learning rate）$\eta = 0.05$ 把 `WeightDecayScratch` 训练 50 轮（epoch）（750 步 SGD），同时画出训练曲线与验证曲线，并返回拟合（fit）得到的模型、逐轮的验证损失，以及学到的权重范数 $\|\mathbf{w}\|_2$（作为对照，真实权重向量 $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ 满足 $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$）：

```{.python .input #weight-decay-defining-the-model-2}
%%tab pytorch
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(torch.linalg.vector_norm(model.w.detach()))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

```{.python .input #weight-decay-defining-the-model-2}
%%tab tensorflow
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(tf.norm(model.w))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

```{.python .input #weight-decay-defining-the-model-2}
%%tab jax
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(jnp.linalg.norm(model.w[...]))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

```{.python .input #weight-decay-defining-the-model-2}
%%tab mxnet
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(mnp.linalg.norm(model.w.data()))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

我们从 `lambd = 0` 开始，把正则化完全关掉。

```{.python .input #weight-decay-training-without-regularization}
model_0, val_losses, norm = train_scratch(0, data)
```

```{.python .input #weight-decay-training-with-and-without-the-penalty-1}
print(f'validation loss {val_losses[-1]:.3f} (lowest {min(val_losses):.3f}, '
      f'epoch {val_losses.index(min(val_losses)) + 1}), norm of w {norm:.2f}')
```

训练损失骤降到大约 0.2–0.3，远低于真实参数所达到的 0.5 这一不可约噪声下限（irreducible noise floor），说明模型正在记忆它那 300 个训练标签里的噪声。与此同时，验证损失在仅仅两到三轮之后就降到 0.8–1.0 的最低点，然后稳步爬升，结束时通常落在 1.1 到 1.9 之间。50 轮之后，这个有 200 个权重的模型把早期收益吐回了大半，常常并不优于、有时还差于落在 1.5 的平凡常数 $b^*$：这是过拟合的标准展示。验证损失为什么这么早见底，只经过 30 到 45 步梯度？等我们看清梯度下降（gradient descent）最先学会权重空间里的哪些方向，原因就会浮现。

接下来打开权重衰减。与其盲目猜测 $\lambda$，我们对照高斯先验公式：对于 $\sigma = 1$、$n = 300$ 以及真实权重尺度 $\tau = 0.1$，最大后验估计给出 $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$。

```{.python .input #weight-decay-using-weight-decay}
lambd = sigma**2 / (n * tau**2)   # the value the prior suggests, 1/3
model_lambd, val_losses, norm = train_scratch(lambd, data)
```

```{.python .input #weight-decay-training-with-and-without-the-penalty-2}
print(f'validation loss {val_losses[-1]:.3f}, norm of w {norm:.2f}')
```

现在训练曲线跟踪的是带惩罚的目标，它安全地停留在 0.5 以上：惩罚使模型不去追逐训练标签里的噪声。验证损失稳定在大约 0.75–1.05 并保持平坦，明显低于常数预测器的 1.5 基线（baseline），同时权重范数从大约 2 收到约 1.2，实际上*短于*真实范数 $\|\mathbf{w}^*\| \approx 1.4$。尽管正则化后的权重被收到了真实长度以下，它们的泛化（generalization）却远远好于未经正则化的权重。

这里的收获，不妨老实说清楚。与训满全部 50 轮的无惩罚模型相比，权重衰减把验证损失削减了四分之一到一半。然而与同一个无惩罚模型停在其最佳轮次时相比，收益很小：两者都到达大约 0.8–1.0。实际的差别在于稳定性。因为权重衰减改变的是目标本身，无论训练多久，它的解都保持良好；而无惩罚的运行必须停在一个最佳点上，单看训练损失对此毫无提示。为了理解*为什么*正则化与早停（early stopping）都会如此，让我们看进权重向量内部，问问惩罚实际上去掉了哪些分量。

## 沿特征向量的收缩（Shrinkage Along Eigenvectors）
:label:`subsec_wd-shrinkage`

为什么加上 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 会如此显著地改善验证误差，而不是盲目地把每个权重都按比例缩小？在特征协方差（covariance）矩阵（matrix）的特征基（eigenbasis）里看岭目标的精确最小化器，可以得到闭式（closed form）的回答。

### 岭估计量（The Ridge Estimator）

假设特征与标签已经中心化（center），从而 $b = 0$，并把岭目标 :eqref:`eq_wd-objective` 写成矩阵形式：

$$L_{\lambda}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2.$$

令梯度 $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$，就得到正则化的正规方程（normal equations）：

$$
\begin{aligned}
\left(\frac{1}{n}\mathbf{X}^\top\mathbf{X} + \lambda \mathbf{I}\right) \hat{\mathbf{w}}_{\lambda} &= \frac{1}{n}\mathbf{X}^\top\mathbf{y}, \\
\hat{\mathbf{w}}_{\lambda} &= \left(\mathbf{X}^\top\mathbf{X} + n\lambda \mathbf{I}\right)^{-1}\mathbf{X}^\top\mathbf{y}.
\end{aligned}
$$
:eqlabel:`eq_wd-ridge-normal`

注意直接的代数后果：即便 $\mathbf{X}^\top\mathbf{X}$ 奇异（singular）（样本少于特征时正是如此：当 $n = 20$、$d = 200$ 时，$\mathbf{X}^\top\mathbf{X}$ 有 180 个零特征值（eigenvalue），练习 :exref:`ex_weight-decay-more-weights`），对任意 $\lambda > 0$ 加上 $n\lambda\mathbf{I}$ 都会把每个特征值上移 $n\lambda > 0$，使 $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ 严格正定（positive definite）并可逆。

### 收缩因子（Shrinkage Factors）

为了看出 :eqref:`eq_wd-ridge-normal` 如何沿特征空间的每个方向起作用，令 $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 为特征的 $d \times d$ 样本二阶矩（second moment）（协方差）矩阵。由于 $\mathbf{S}$ 对称且半正定（positive semidefinite）（:numref:`sec_linear-algebra`），它有标准正交（orthonormal）的特征分解（eigendecomposition）$\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$，特征值 $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$，特征向量 $\mathbf{v}_1, \ldots, \mathbf{v}_d$ 标准正交。这里 $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ 度量训练输入沿方向 $\mathbf{v}_j$ 的经验方差（散布）。

在这个特征基里，$\mathbf{S}$ 作用在 $\mathbf{v}_j$ 上是乘以 $\mu_j$，而 $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ 作用在 $\mathbf{v}_j$ 上是除以 $\mu_j + \lambda$。只要 $\mu_j > 0$，把岭分量 $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ 与未经正则化的最小二乘分量 $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ 相比较，就得到

$$
\begin{aligned}
\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} &= \frac{\mu_j}{\mu_j + \lambda}\, \left(\mathbf{v}_j^\top \hat{\mathbf{w}}_0\right), \\
\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} &= 0 \quad \textrm{whenever } \mu_j = 0.
\end{aligned}
$$

每个特征方向 $\mathbf{v}_j$ 都乘以它自己的*收缩因子*（:numref:`fig_ridge_shrinkage`）：

$$\frac{\mu_j}{\mu_j + \lambda} \in [0, 1).$$

![沿特征值为 $\mu$ 的特征向量，岭收缩因子 $\mu / (\mu + \lambda)$ 随正则化常数 $\lambda$（对数刻度）的变化。数据充分确定的方向在 $\lambda \ll \mu$ 时几乎原样保留，一旦 $\lambda \gg \mu$ 就被强烈收向零；该因子在 $\lambda = \mu$ 处为 $\frac{1}{2}$（圆点）。$\mu = 0$ 的方向对每一个 $\lambda > 0$ 都被置为零（虚线）。](../img/mdl-linreg-ridge-shrinkage.svg)
:label:`fig_ridge_shrinkage`

岭回归的秘密就在这里：**权重衰减不是均匀收缩，而是方差自适应的方向滤波（variance-adaptive directional filtering）。**

- 沿**充分确定的方向**，数据变化丰富（$\mu_j \gg \lambda$），斜率被观测紧紧钉住，收缩因子 $\mu_j / (\mu_j + \lambda) \approx 1$ 使最小二乘估计几乎原封不动。
- 沿**确定得很差的方向**，数据几乎不变（$\mu_j \ll \lambda$），例如我们两支几乎相同的温度计之差 $x_1 - x_2$，未经正则化的最小二乘会把噪声除以微小的 $\mu_j$ 从而爆炸（系数方差为 $\sigma^2 / (n \mu_j)$），而岭回归乘以 $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$，把带噪声的分量阻尼（damping）掉。
- 沿**未观测到的零空间（null space）方向**（$\mu_j = 0$），岭回归把该权重分量恒等地设为 $0$。

### 数据所确定的方向（The Directions Our Data Determine）

让我们在 $d = 200$ 的数据集（dataset）`data` 上核验这幅谱图景。首先，对 300 个训练输入计算 $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值 $\mu_j$（未做中心化，这几乎不改变谱），以及 $\lambda = \frac{1}{3}$ 处的收缩因子。如同 :numref:`sec_linear-algebra`，`eigh` 按升序返回特征值，特征向量是其第二个输出的各列。我们还数一数有多少特征值落在 $\lambda$ 以下，标出那些确定得很差、岭回归会削去一半以上最小二乘坐标的方向：

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab pytorch
X = data.X[:n]                                # the 300 training inputs
mu, V = torch.linalg.eigh(X.T @ X / n)        # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int((mu < lambd).sum())                   # the poorly determined ones
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(factors.sum()):.0f}')
```

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab tensorflow
X = data.X[:n]                                # the 300 training inputs
mu, V = tf.linalg.eigh(tf.transpose(X) @ X / n)  # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int(tf.reduce_sum(tf.cast(mu < lambd, tf.int32)))  # poorly determined
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(tf.reduce_sum(factors)):.0f}')
```

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab jax
X = data.X[:n]                                # the 300 training inputs
mu, V = jnp.linalg.eigh(X.T @ X / n)          # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int((mu < lambd).sum())                   # the poorly determined ones
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(factors.sum()):.0f}')
```

```{.python .input #weight-decay-why-shrinkage-helps-the-spectral-view}
%%tab mxnet
X = data.X[:n]                                # the 300 training inputs
mu, V = mnp.linalg.eigh(X.T @ X / n)          # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int((mu < lambd).sum())                   # the poorly determined ones
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(factors.sum()):.0f}')
```

没有一个特征值是零：300 个样本足以张成（span）权重空间的全部 200 个维度。然而数据对某些方向的约束远比另一些更紧。特征值跨越将近两个数量级，从百分之几直到大约 3.2，其中大约四分之一（50 到 60 个方向）落在 $\lambda = \frac{1}{3}$ 以下。相应的收缩因子大约从 0.1 到 0.9。它们的和定义了*有效参数个数*（effective number of parameters）$\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$，这里 $\textrm{df}(\frac{1}{3}) \approx 127$：在 200 个原始权重中，正则化模型表现得仿佛只有大约 127 个有效参数。

一个微小的特征值会给最小二乘造成多大损害？沿特征向量 $\mathbf{v}_j$，标签噪声把 $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$ 注入 $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$，这是一个标准差为 $\sigma\sqrt{\mu_j/n}$ 的随机扰动（因为 $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$）。最小二乘再除以 $\mu_j$，于是把它的坐标 $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ 大约移动 $\sigma/\sqrt{n\mu_j}$：当 $\mu_j = 1$ 时约为 0.06，而当 $\mu_j = 0.04$ 时高达 0.3。由于真实坐标的量级只有 $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$，沿最小特征值方向的最小二乘被噪声淹没。与此同时，验证输入是各向同性的标准正态，因此 $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ 的正交不变性（orthogonal invariance）意味着，沿 $\mathbf{v}_j$ 的误差 $c_j$ 使期望验证损失增加 $c_j^2/2$，与 $\mu_j$ 无关。让我们直接验证：把两个已训练模型的参数误差 $\mathbf{w} - \mathbf{w}^*$ 投影到特征向量上（`V.T @ (w - w_star)`），并比较累积在 $k$ 个确定得很差的方向上的总平方误差与其余方向上的总平方误差：

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab pytorch
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = V.T @ (model.w.detach() - w_star)     # error along each eigenvector
    print(f'{name:>12}: squared error {float((c[:k] ** 2).sum()):.2f} in the '
          f'{k} poorly determined directions, '
          f'{float((c[k:] ** 2).sum()):.2f} in the rest')
```

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab tensorflow
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = tf.transpose(V) @ (model.w - w_star)  # error along each eigenvector
    print(f'{name:>12}: squared error {float(tf.reduce_sum(c[:k] ** 2)):.2f} '
          f'in the {k} poorly determined directions, '
          f'{float(tf.reduce_sum(c[k:] ** 2)):.2f} in the rest')
```

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab jax
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = V.T @ (model.w[...] - w_star)         # error along each eigenvector
    print(f'{name:>12}: squared error {float((c[:k] ** 2).sum()):.2f} in the '
          f'{k} poorly determined directions, '
          f'{float((c[k:] ** 2).sum()):.2f} in the rest')
```

```{.python .input #weight-decay-the-directions-our-data-determine-1}
%%tab mxnet
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = V.T @ (model.w.data() - w_star)       # error along each eigenvector
    print(f'{name:>12}: squared error {float((c[:k] ** 2).sum()):.2f} in the '
          f'{k} poorly determined directions, '
          f'{float((c[k:] ** 2).sum()):.2f} in the rest')
```

这组分解把整件事说清楚了。没有正则化时，大约四分之一的特征向量贡献了总平方参数误差的一半以上：通常在 0.8 到 2.2 之间，而其余所有方向加起来只有大约 0.5。打开权重衰减，把那部分确定得很差的误差削减到原来的二分之一至六分之一，同时对其余部分做适度修剪，使每一组都留下大约 0.3 到 0.5。即便沿确定得较好的方向，标签噪声相对真实坐标也不可忽略，因此按 0.5–0.9 的因子收缩它们，丢掉的噪声仍然多于信号。作为一个快速核对，总平方参数误差的一半加上 $\sigma^2/2 = 0.5$，大致符合我们在两次运行中观察到的验证损失。实际上，权重衰减在大约五十个病态（ill-conditioned）方向上同时做了它在两支温度计的差分方向 $x_1 - x_2$ 上所做的那种选择性阻尼。

这副谱透镜也解开了我们先前挂起的谜：无惩罚的运行为什么在仅仅两到三轮之后就达到最低的验证损失？在无惩罚的损失上，每一步梯度都把当前沿 $\mathbf{v}_j$ 的坐标与其最小二乘解之间的差距乘以因子 $1 - \eta\mu_j$。以 $\eta = 0.05$ 跑完含 15 步的一轮之后，大特征值方向（$\mu_j = 3.2$）已经闭合了差距的 $1 - 0.84^{15} \approx 93\%$，而小特征值方向（$\mu_j = 0.04$）仅仅闭合了 $1 - 0.998^{15} \approx 3\%$。两轮之后，梯度下降沿充分确定的方向实质上已经收敛，沿嘈杂的方向却几乎没动——很接近岭估计量。这种相似可以量化。从接近零的权重出发，$t$ 步会沿 $\mathbf{v}_j$ 建起最小二乘坐标的比例 $1 - (1 - \eta\mu_j)^t$，而这接近岭因子 $\mu_j/(\mu_j + \lambda)$，其中 $\lambda \approx 1/(\eta t)$：当 $\mu_j \gg 1/(\eta t)$ 时两者都接近 $1$，当 $\mu_j \ll 1/(\eta t)$ 时都接近 $\eta t \mu_j$。我们最佳的停止点是 $\eta = 0.05$ 下的 30 到 45 步，给出的 $1/(\eta t)$ 在 $0.45$ 与 $0.67$ 之间，与先验所规定的 $\lambda = \frac{1}{3}$ 同阶。然而若继续训练，那些确定得很差的方向会稳步吸走标签噪声，把验证损失重新推高。因此*早停*本身就是一种真正的正则化，并且在这个实验里它在准确率上与权重衰减相当。不过它更难部署，因为最优停止点会随学习率和小批量噪声移动，并且必须在每一次运行中全程用验证数据来监测（练习 :exref:`ex_weight-decay-early-stopping`）。

## 简洁实现（Concise Implementation）

因为权重衰减在神经网络（neural network）训练中无处不在，每一个主要的深度学习框架都让优化器施加更新 :eqref:`eq_wd-update`，所以不必修改损失函数。除了方便，这种集成在计算上也干净：优化器每一步本来就要访问每个参数一次，因此乘上衰减因子几乎不增加开销。框架还支持按参数规定更新规则，使我们能够衰减权重而保持偏置不动。

我们只需把 `d2l.LinearRegression` 子类化为 `WeightDecay`，并在 `configure_optimizers` 里把权重衰减超参数（hyperparameter）`wd` 传给框架的 SGD 优化器（把偏置参数排除在衰减之外，从而只有权重 $\mathbf{w}$ 被惩罚，与 :eqref:`eq_wd-objective` 一致）。

:begin_tab:`mxnet`
在 Gluon 中，实例化 `Trainer` 时把权重衰减超参数直接作为 `wd` 传入。因为 Gluon 按每个参数自己的 `wd_mult` 属性缩放其衰减，在偏置上设置 `wd_mult = 0` 就使它免于衰减。
:end_tab:

:begin_tab:`pytorch`
PyTorch 优化器接受 `weight_decay` 参数。把参数拆成两个参数组（parameter group），我们只对 `net.weight` 施加 `weight_decay`，而让 `net.bias` 保持未正则化。正如 :numref:`sec_linear_concise`，我们在第一次前向传播（forward pass）把惰性层（lazy layer）的参数具体化之后，通过应用 `weight_init`，把权重初始化为 $\mathcal{N}(0, 0.01^2)$、把偏置初始化为零。
:end_tab:

:begin_tab:`tensorflow`
Keras 优化器接受 `weight_decay` 参数，并在每次更新之前把每个变量乘以 $1 - \eta \cdot$ `weight_decay`。调用 `exclude_from_weight_decay` 使偏置免于收缩。
:end_tab:

:begin_tab:`jax`
虽然 `optax.sgd` 并不直接包含权重衰减，Optax 通过把梯度变换串成链来组合优化器。这里 `add_decayed_weights` 把 `wd` 乘每个参数后加到它的梯度上，而 `masked` 把该变换限制到匹配某个谓词（predicate）的参数——即维数多于一的数组（权重矩阵，排除偏置向量）。
:end_tab:

```{.python .input #weight-decay-concise-implementation-1}
%%tab mxnet
class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, lr):
        super().__init__(lr)
        self.save_hyperparameters()

    def configure_optimizers(self):
        for p in self.collect_params('.*bias').values():
            p.wd_mult = 0
        return gluon.Trainer(self.collect_params(), 'sgd',
                             {'learning_rate': self.lr, 'wd': self.wd})
```

```{.python .input #weight-decay-concise-implementation-1}
%%tab pytorch
class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, lr):
        super().__init__(lr)
        self.save_hyperparameters()

    def configure_optimizers(self):
        return torch.optim.SGD([
            {'params': self.net.weight, 'weight_decay': self.wd},
            {'params': self.net.bias}], lr=self.lr)
```

```{.python .input #weight-decay-concise-implementation-1}
%%tab tensorflow
class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, lr):
        super().__init__(lr)
        self.save_hyperparameters()

    def configure_optimizers(self):
        optimizer = tf.keras.optimizers.SGD(self.lr, weight_decay=self.wd)
        optimizer.exclude_from_weight_decay(var_names=['bias'])
        return optimizer
```

```{.python .input #weight-decay-concise-implementation-1}
%%tab jax
def is_matrix(params):
    """Mask that selects the parameters with more than one dimension."""
    return jax.tree.map(lambda p: p.ndim > 1, params)

class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, num_inputs, lr, rngs=None):
        super().__init__(num_inputs, lr, rngs)
        self.save_hyperparameters(ignore=['rngs'])

    def configure_optimizers(self):
        return optax.chain(
            optax.masked(optax.add_decayed_weights(self.wd), is_matrix),
            optax.sgd(self.lr))
```

为了与 `train_scratch(lambd, data)` 精确匹配，我们必须重新定标两个超参数。因为内置的平方误差损失省去了因子 $\frac{1}{2}$，我们像 :numref:`sec_linear_concise` 那样把学习率减半为 0.025。然而衰减项 $\lambda\mathbf{w}$ 是注入在优化器内部，而不是乘在损失梯度上。学习率减半之后，优化器的权重衰减因此必须加倍为 $2\lambda = \frac{2}{3}$，使每一步保留完全相同的收缩因子 $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$。

```{.python .input #weight-decay-concise-implementation-2}
%%tab pytorch
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, lr=0.025)
model(data.X[:1])  # Creates the parameters of the lazy layer
model.net.apply(model.weight_init)
trainer.fit(model, data)
norm = float(torch.linalg.vector_norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-2}
%%tab tensorflow
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, lr=0.025)
trainer.fit(model, data)
norm = float(tf.norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-2}
%%tab jax
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, num_inputs=200, lr=0.025)
trainer.fit(model, data)
norm = float(jnp.linalg.norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-2}
%%tab mxnet
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, lr=0.025)
trainer.fit(model, data)
norm = float(mnp.linalg.norm(model.get_w_b()[0]))
```

```{.python .input #weight-decay-concise-implementation-3}
print(f'validation loss {trainer.history["val_loss"][-1]:.3f}, '
      f'norm of w {norm:.2f}')
```

得到的权重范数（大约 1.2）复现了我们在 $\lambda = \frac{1}{3}$ 处的从零开始运行，验证损失（大约是从零开始那个值的两倍）在计入框架均方误差中的因子 2 之后也一致。注意现在画出的训练曲线跟踪的是普通均方误差，而不是带惩罚的损失，因为衰减住在优化器里，而不是损失函数里。

在日常实践中，启用权重衰减就和传入这一个优化器超参数一样简单。在合成基准之外，我们很少事先知道噪声水平 $\sigma$ 或先验尺度 $\tau$，因此 $\lambda$ 通常在各次候选运行上用验证数据来调节。请记住，我们这套基于范数的叙述直接适用于线性模型，其权重就是函数本身的斜率。对于非线性（nonlinear）函数，严格地度量复杂度更为微妙：诸如再生核希尔伯特空间（reproducing kernel Hilbert spaces, RKHS）之类的框架把范数惩罚推广到非线性函数，不过经典的核方法（kernel method）难以扩展到大规模数据集。即便如此，对神经网络各层的权重施加权重衰减，仍然是现代深度学习里最可靠的正则化手段之一。

## 小结

把平方 $\ell_2$ 惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ 加到训练目标上（同时不惩罚偏置 $b$），可以防止高维模型沿几乎共线的特征组合放大噪声。在小批量 SGD 中，这一惩罚在每一步梯度之前把 $\mathbf{w}$ 乘以 $(1 - \eta\lambda)$——因此得名权重衰减——并且对应于各向同性高斯先验 $w_j \sim \mathcal{N}(0, \tau^2)$ 下的最大后验估计，其中 $\lambda = \sigma^2/(n\tau^2)$。$\ell_1$ 惩罚的尖角把权重驱动到精确的零，而光滑的 $\ell_2$ 惩罚则在 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征基里充当方向滤波器：把每个最小二乘分量乘以 $\mu_j/(\mu_j + \lambda)$，保留数据充分确定的方向（$\mu_j \gg \lambda$），强烈阻尼嘈杂方向（$\mu_j \ll \lambda$），并把未观测到的零空间方向（$\mu_j = 0$）置零。

## 练习

1. **$\ell_1$ 更新。** 把惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 换成 $\lambda \sum_j |w_j|$。
    1. 推导 $\mathbf{w}$ 的小批量 SGD 更新，用练习 :exref:`ex_linear-regression-laplace-noise` 的次梯度（subgradient）$\operatorname{sign}(w_j)$ 代替 $|w_j|$ 的导数（derivative）。
    1. 把该更新中仅由惩罚在一步里对 $w_j$ 造成的改变，与它在更新 :eqref:`eq_wd-update` 中造成的改变相比较，对大的和小的 $|w_j|$ 各做一次。
    1. (a) 的更新几乎从不会把 $w_j$ 精确地设为零。把它拆成先对 $L$ 做梯度步、再做惩罚步，并修改惩罚步，使得每当它会改变 $w_j$ 的符号时就把 $w_j$ 设为零。把结果与套索所做的特征选择联系起来。修改后的这一步是*软阈值*（soft-thresholding），即 $\ell_1$ 范数的近端步（proximal step）（:numref:`subsec_mdl-proximal-operators`）。

1. **收缩与惩罚。** 权重衰减既可以在梯度步之前收缩权重来施加，也可以把 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 加到损失 $L$ 上来施加。
    1. 证明更新 $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ 与在带惩罚的损失 $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$ 上做一步梯度完全相同。
    1. 假设在步进之前，梯度被固定常数 $a_j > 0$ 按坐标重新缩放。先收缩再步进给出下面的第一个更新，在带惩罚的梯度上步进给出第二个：

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       确定两者对哪些 $a_j$ 重合，以及当一步中 $\partial_{w_j} L = 0$ 时，第二个更新把 $w_j$ 收缩的因子是多少。深度学习里使用的许多优化器都这样重新缩放梯度。两种更新中，哪一种让 $\lambda$ 成为对每个权重都相同的衰减率？

    *改编自 Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), 习题 9.5.*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

1. [code] **岭回归作为增广最小二乘（augmented least squares）。** 把 300 个训练输入和标签中心化，使偏置消失，并用两种方式计算 $\lambda = \frac{1}{3}$ 的岭估计量。
    1. 直接求解线性系统 :eqref:`eq_wd-ridge-normal`，例如用 `np.linalg.solve`。
    1. 在把 $\mathbf{X}$ 叠放在 $\sqrt{n\lambda}\,\mathbf{I}$ 之上、标签 $\mathbf{y}$ 后面跟着 $d$ 个零的数据上，用 `lstsq` 做普通最小二乘（ordinary least squares）。

    确认两者在舍入误差的范围内一致，并解释原因。然后把结果的范数与 `train_scratch(lambd, data)` 所返回的范数比较，并指出两种做法之间哪些差别可以解释任何差距。

    *改编自 Hastie、Tibshirani 与 Friedman, [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), 习题 3.12.*
   :exlabel:`ex_weight-decay-augmented-least-squares`

1. [code] **$\lambda$ 扫描（sweep）。** 在 `data` 上对 $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$ 训练 `WeightDecayScratch`。
    1. 在对数坐标轴（logarithmic axis）上画出最终验证损失以及 $\mathbf{w}$ 的范数对 $\lambda$ 的关系，以 `train_scratch(0, data)` 的值作为水平线，并报告验证损失最小的那个 $\lambda$。
    1. 由 :numref:`subsec_wd-shrinkage` 的特征值，对同样这些取值计算 $\textrm{df}(\lambda)$，并画出验证损失对 $\textrm{df}(\lambda)$ 的关系。把形状与 :numref:`fig_capacity_vs_error` 比较。
    1. 先验所建议的 $\lambda = \frac{1}{3}$ 是否接近这次扫描里的最佳值？分别用噪声 $\sigma = 0.5$ 和 $\sigma = 2$ 生成数据，对每一种重算先验的 $\lambda$，并检查它是否跟着扫描的最佳值走。

1. [code] **早停与衰减。** 本节中无惩罚的运行在两到三轮之后达到最低的验证损失，大约和以 $\lambda = \frac{1}{3}$ 结束的那次运行一样低。
    1. 从接近零的权重出发，无惩罚损失上的梯度下降每一步把沿 $\mathbf{v}_j$ 的坐标与其最小二乘值之间的差距乘以 $1 - \eta\mu_j$，因此 $t$ 步之后它建起该坐标的比例 $1 - (1 - \eta\mu_j)^t$。针对 :numref:`subsec_wd-shrinkage` 的特征值，把这个因子对 $\mu_j$ 画出来，其中 $t$ 分别等于以 $\eta = 0.05$、每轮 15 步的一轮、两轮和五十轮，并在旁边画出 $\lambda = \frac{1}{3}$ 处的岭因子 $\mu_j/(\mu_j + \lambda)$。哪个 $t$ 最接近岭回归？
    1. 以 $\lambda = 0$ 把 `WeightDecayScratch` 训练两轮，并像 :numref:`subsec_wd-shrinkage` 那样沿特征向量拆分它的误差。把 $k$ 个确定得很差的方向上的平方误差以及其余方向上的平方误差，与那里为 $\lambda = 0$ 和 $\lambda = \frac{1}{3}$、训练 50 轮所打印的数值相比较。
    1. 在 $\eta = 0.01$ 和 $\eta = 0.1$ 下重复无惩罚的运行，并从 `trainer.history` 读出最佳轮次。解释它如何移动，并说明实践中早停需要、而惩罚并不需要的是什么。
   :exlabel:`ex_weight-decay-early-stopping`

1. [code] **权重比样本更多。** ● 生成具有 200 个特征、只有 20 个训练样本的数据，真实权重为 $0.01$，偏置为 $0.05$，噪声 $\sigma = 0.01$，小批量大小为 5。
    1. 对这 20 个训练输入计算 $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值。其中有多少个是零？为什么梯度下降永远不沿它们的特征向量改变权重？
    1. 以学习率 0.01 训练 30 轮，分别取 $\lambda = 0$ 与 $\lambda = 3$，一次从 `WeightDecayScratch` 的随机初始化出发，一次从 $\mathbf{w} = \mathbf{0}$ 出发（传入 `sigma=0`）。运行之前，根据未确定方向上初始权重的范数预测这四个验证损失，然后再作比较。
    1. 把全部四个损失与一个处处预测 $b^*$ 的模型的损失相比较。权重衰减在这里达成了什么，而 $\lambda$ 的任何取值都无法达成什么？
   :exlabel:`ex_weight-decay-more-weights`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/98)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/99)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/236)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17979)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.7]{.kicker}

权重衰减与谱正则化<br>
**ℓ₂ 岭惩罚 · 乘性衰减 · ℓ₁ 套索稀疏性 · 高斯最大后验先验 · 特征谱收缩**
:::
:::

::: {.slide title="为何特征选择在共线特征上失败"}
[动机：双温度计病征]{.kicker}

::: {.cols .vc}
::: {.col}
- **模型 A（$\mathbf{w} = (1, 1)^\top$）：** 对两支传感器 $x_1 \approx x_2$ 取平均，$\|\mathbf{w}\|_2^2 = 2$，把传感器噪声的方差削减一半。
- **模型 B（$\mathbf{w} = (501, -499)^\top$）：** $\|\mathbf{w}\|_2^2 = 500{,}002$；去拟合 $x_1 - x_2$ 里的微小噪声，并把 $2^\circ$ 的传感器漂移放大 $+1{,}000$。
- **连续的容量控制：** 惩罚 $\|\mathbf{w}\|_2^2$，从而保留全部 $d$ 个特征，同时连续地阻尼那些确定得很差的方向。
:::

::: {.col .fig .big}
@fig:ch02-lr-two-thermometers
:::
:::
:::

::: {.slide title="ℓ₂ 惩罚目标（岭回归）"}
[带惩罚的经验风险（empirical risk）]{.kicker}

::: {.cols .vc}
::: {.col}
$$L_{\lambda}(\mathbf{w}, b) = L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$$

- **利普希茨（Lipschitz）敏感度界：** 给 $\|\mathbf{w}\|_2$ 加上界，就给 $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$ 加上了界。
- **不惩罚的偏置与标准化的特征：** 截距（intercept）$b$ 只平移基线输出的单位，因此不加惩罚；特征应当标准化到单位方差。
:::

::: {.col .fig}
@fig:ch02-lr-penalized-loss
:::
:::
:::

::: {.slide title="为何 ℓ₂ 正则化被称为“权重衰减”"}
[逐步的乘性收缩]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} \leftarrow (1 - \eta\lambda)\,\mathbf{w} - \eta\,\nabla_{\mathbf{w}} L_{\mathcal{B}}(\mathbf{w}, b)$$

- **乘性收缩：** 在施加数据梯度步 $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$ 之前，每次更新都把 $\mathbf{w}$ 以 $(1 - \eta\lambda) < 1$ 收向 $\mathbf{0}$。
- **未受强化方向的几何衰减（geometric decay）：** 当 $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$ 时，权重按 $(1 - \eta\lambda)^t$ 指数式衰减。
:::

::: {.col .fig}
@fig:ch02-lr-multiplicative-decay
:::
:::
:::

::: {.slide title="约束几何：ℓ₂ 岭回归与 ℓ₁ 套索的稀疏性"}
[为何套索把坐标置零，而岭回归保持全部非零]{.kicker}

由拉格朗日对偶（Lagrangian duality），最小化 $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ 等价于在范数球 $\|\mathbf{w}\|_p \leq r$ 内最小化 $L(\mathbf{w})$：

::: {.cols .vc}
::: {.col}
- **$\ell_2$ 岭回归（光滑圆盘 $\|\mathbf{w}\|_2 \leq r$）：** 以 $\hat{\mathbf{w}}$ 为中心向外扩张的 $L(\mathbf{w})$ 椭圆等高线，在远离坐标轴处与光滑的圆相切，使所有坐标保持非零，并偏好 $(1, 1)^\top$ 胜过 $(2, 0)^\top$。
- **$\ell_1$ 套索（尖角菱形 $\|\mathbf{w}\|_1 \leq r$）：** $\ell_1$ 球 $\sum_j |w_j| \leq r$ 的尖角正好坐落在坐标轴上；损失等高线常常先撞上某个角，从而令 $w_2 = 0$（**稀疏性** / 特征选择）。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-ridge-geometry.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="贝叶斯视角：带高斯先验的最大后验估计"}
[λ 的概率推导]{.kicker}

::: {.cols .vc}
::: {.col}
$$-\log p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) = \frac{n}{\sigma^2}L(\mathbf{w}, b) + \frac{1}{2\tau^2}\|\mathbf{w}\|_2^2 + \textrm{const} \implies \lambda = \frac{\sigma^2}{n\tau^2}$$

- **零均值高斯先验 $w_j \sim \mathcal{N}(0, \tau^2)$：** 最大化后验密度就得到岭回归，其中 $\lambda = \sigma^2 / (n\tau^2)$（$\sigma = 1, n = 300, \tau = 0.1$ 时为 $1/3$）。
:::

::: {.col .fig}
@fig:ch02-lr-gaussian-prior-map
:::
:::
:::

::: {.slide title="高维试验台：200 个特征，300 个样本"}
[从零开始的实验设置]{.kicker}

::: {.cols .vc}
::: {.col}
@weight-decay-high-dimensional-linear-regression

@weight-decay-defining-the-model-1

- **参照基准：** 神谕 $(\mathbf{w}^*, b^*)$ 达到 $\frac{1}{2}\sigma^2 = 0.50$，而常数预测器 $\mathbf{w} = \mathbf{0}$ 承担 $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$。
:::

::: {.col .fig}
@fig:ch02-lr-highdim-testbed
:::
:::
:::

::: {.slide title="无正则化（λ = 0）与先验衰减（λ = 1/3）"}
[过拟合被权重衰减治好]{.kicker}

对于 $\sigma = 1.0, n = 300, \tau = 0.1$，高斯先验公式规定 $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$：

::: {.cols .vc}
::: {.col}
@!weight-decay-training-with-and-without-the-penalty-1

@!weight-decay-training-with-and-without-the-penalty-2

- **无惩罚（$\lambda = 0$）：** 训练损失降到 $\sim 0.25$（远低于 $0.50$ 的噪声下限），而验证损失爬升到 $1.1$–$1.9$，并不比位于 $1.50$ 的平凡常数预测器更好。
- **有惩罚（$\lambda = 1/3$）：** 验证损失稳定在大约 $0.75$–$1.05$，并且 $\|\hat{\mathbf{w}}\|_2 \approx 1.2$ 保持紧凑。
:::

::: {.col .fig}
@!weight-decay-using-weight-decay
:::
:::
:::

::: {.slide title="谱视角：在 XᵀX/n 的特征基里收缩"}
[为何权重衰减是方向滤波，而不是盲目缩放]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} = \frac{\mu_j}{\mu_j + \lambda}\bigl(\mathbf{v}_j^\top \hat{\mathbf{w}}_0\bigr), \qquad \operatorname{df}(\lambda) = \sum_{j=1}^d \frac{\mu_j}{\mu_j + \lambda}$$

- **方差自适应的滤波：** 保留充分确定的方向（$\mu_j \gg \lambda$），强烈阻尼嘈杂的共线方向（$\mu_j \ll \lambda$），并把零空间方向（$\mu_j = 0$）置零。
:::

::: {.col .fig}
@fig:ch02-lr-eigen-filter
:::
:::
:::

::: {.slide title="可视化方向收缩因子 μ/(μ + λ)"}
[方差自适应的滤波]{.kicker}

::: {.cols .vc}
::: {.col}
- **半功率阈值（half-power threshold）（$\mu_j = \lambda$）：** 经验特征方差等于 $\lambda$ 的特征方向，其最小二乘系数被减半（$\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$）。
- **零空间湮灭（null-space annihilation）（$\mu_j = 0$）：** 任何未观测到的方向（$d > n$，或特征完全重复）都被恒等地设为 $0$。
- **双温度计的解决办法：** 对于 $x_1 \approx x_2$，和方向 $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$ 有 $\mu_+ \approx 2 \gg \lambda$（得以保留），而差方向 $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ 有 $\mu_- \approx 10^{-6} \ll \lambda$（被置零，迫使 $\hat{w}_1 \approx \hat{w}_2 \approx 1$）。
:::

::: {.col .fig .big}
![](../img/mdl-linreg-ridge-shrinkage.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="我们这 200 个特征上的谱与误差分解"}
[误差住在哪里]{.kicker}

::: {.cols .vc}
::: {.col}
@!weight-decay-why-shrinkage-helps-the-spectral-view

@!weight-decay-the-directions-our-data-determine-1

- **选择性去噪：** 大约 $k \approx 55$ 个特征值落在 $\lambda = 1/3$ 以下（$\operatorname{df} \approx 127$）；打开 $\lambda = 1/3$，那些嘈杂方向上的平方误差被削减 $2\times$–$6\times$。
:::

::: {.col .fig}
@fig:ch02-lr-error-spectrum
:::
:::
:::

::: {.slide title="为何无正则化的 SGD 很早见顶：早停"}
[梯度下降的谱动力学（spectral dynamics）]{.kicker}

::: {.cols .vc}
::: {.col}
- **依赖于特征值的速度：** 沿 $\mathbf{v}_j$，每一步把通向 $\hat{w}_{0,j}$ 的差距收缩为 $(1 - \eta\mu_j)$ 倍——1 轮之后（$\eta = 0.05$ 的 $15$ 步），$\mu_j = 3.2$ 已收敛 $93\%$，而 $\mu_j = 0.04$ 只收敛 $3\%$。
- **作为谱滤波器的早停：** 在 $T$ 步之后停下，相当于施加滤波器 $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$，不必加惩罚就模仿了岭回归。
:::

::: {.col .fig .big}
@fig:ch02-lr-early-stopping-filter
:::
:::
:::

::: {.slide title="简洁实现：优化器层面的权重衰减"}
[框架的参数组与掩码（mask）]{.kicker}

::: {.cols .vc}
::: {.col}
@weight-decay-concise-implementation-1

- **豁免偏置：** 优化器衰减权重，同时让偏置不加惩罚。
:::

::: {.col .fig}
@fig:ch02-lr-param-groups-wd
:::
:::
:::

::: {.slide title="框架均方误差省去 1/2 时如何匹配超参数"}
[简洁训练的核验]{.kicker}

因为框架的均方误差省去了数据损失上的因子 $\frac{1}{2}$，它的数据梯度被加倍（$2\nabla L$），而优化器层面的权重衰减把 `wd` $\cdot\,\mathbf{w}$ 直接加到梯度上，并不经过损失：

::: {.cols .vc}
::: {.col}
@!weight-decay-concise-implementation-3

- **把 `lr` 减半，把 `wd` 加倍：** 为了同时保留数据步 $-\eta \nabla L$ 和逐步的乘性衰减因子 $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$，我们设 `lr = 0.025`（$\eta/2$）以及 `wd = 2 * lambd`（$2/3$）。
- **同一个解：** 简洁运行恢复了相同的权重范数 $\|\hat{\mathbf{w}}\|_2 \approx 1.2$；它的验证均方误差是从零开始的损失的两倍，正好是省掉的那个 $\frac{1}{2}$。
:::

::: {.col .fig}
@!weight-decay-concise-implementation-2
:::
:::
:::

::: {.slide title="概念检查：先验、收缩与自适应衰减"}
[检查你的理解]{.kicker}

请解答下面三个问题：

1. **收缩真实值的代价：** 在我们这个 200 特征的基准里（$\|\mathbf{w}^*\|_2^2 = 2.0$，期望验证损失为 $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$），$\mathbf{w} = 0.8\,\mathbf{w}^*$ 会承担多大的验证损失？
2. **$\lambda = \mu_j$ 处的有效参数：** 一个有 $10$ 个特征的设计矩阵（design matrix），其特征值为 $\mu = 2.0$（$5\times$）、$0.5$（$3\times$）和 $0$（$2\times$）。$\lambda = 0.5$ 时 $\operatorname{df}(\lambda)$ 是多少？
3. **解耦（decoupled）的权重衰减（AdamW 与 $\ell_2$ 惩罚）：** 若自适应优化器把每个坐标的梯度按 $a_j > 0$ 做预条件（precondition），请比较解耦更新 $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ 与耦合（coupled）更新 $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$。哪一个以与 $a_j$ 无关的同一速率衰减所有权重？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 把 $\mathbf{w}^*$ 收缩 $20\%$ 得到 $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$：只比神谕下限 $0.50$ 高出 $0.04$，而未经正则化地拟合噪声的代价 $> 0.70$。
2. $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$，即 $10$ 个参数中的有效参数个数。
3. **解耦更新**（`AdamW`）以统一因子 $(1 - \eta\lambda)$ 收缩每一个权重；耦合更新把坐标 $j$ 收缩为 $(1 - \eta a_j \lambda)$ 倍，从而对历史梯度很大的坐标（$a_j \ll 1$）衰减不足。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 看待权重衰减的视角 | 数学形式 | 要点 / 机制 |
|---|---|---|
| **带惩罚的优化** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | 给利普希茨斜率 $\|\mathbf{w}\|_2$ 加上界；偏置 $b$ 从不被惩罚；特征必须标准化 |
| **SGD 的乘性步** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | 在施加数据梯度之前，每一步都以因子 $1 - \eta\lambda$ 把 $\mathbf{w}$ 收向 $\mathbf{0}$ |
| **约束几何（$\ell_2$ 与 $\ell_1$）** | 光滑球面 $\|\mathbf{w}\|_2 \leq r$ 对菱形 $\|\mathbf{w}\|_1 \leq r$ | $\ell_2$ 岭回归在相关特征之间分摊权重 $(1,1)$；$\ell_1$ 套索撞上坐标轴的尖角（稀疏性） |
| **贝叶斯最大后验先验** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | 最优惩罚随噪信比（noise-to-signal ratio）$\sigma^2/\tau^2$ 缩放，并按 $1/n$ 衰减 |
| **谱收缩** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$，$\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | 保留充分确定的方向（$\mu_j \gg \lambda$），并压掉病态的噪声（$\mu_j \ll \lambda$） |
:::
