# 随机梯度方法（Stochastic Gradient Methods）
:label:`sec_mdl-stochastic-gradient-methods`

训练一个神经网络（neural network）几乎从不使用其损失（loss）的精确梯度（gradient）。
每一步并不扫过整个数据集（dataset）来做一次更新，而是在由几百个样本组成的随机小批量（minibatch）上计算梯度。
迄今每一节都假定梯度精确，此时曲率（curvature）决定步数，而凸性（convexity）把任何一个驻点（stationary point）变成全局极小化点（global minimizer）。
小批量梯度平均而言指向正确方向，但它带有噪声，
而这份噪声把优化（optimization）的中心问题，从一次运行需要多少步，改成它能靠近极小化点（minimizer）到什么程度。
本节问梯度噪声（gradient noise）要付出什么代价，以及我们如何克服它。

即便最简单的损失也会揭示这份代价。考虑
$f(x) = \tfrac12 x^2$，其极小化点是 $0$，并假定我们在每一步梯度上加上单位方差（variance）的独立噪声，同时取恒定步长（step size）
$\eta = 0.1$。若梯度精确，每一步会把 $x$ 缩小十分之一，
把迭代点（iterate）推到我们想要的任意接近 $0$。若梯度带噪声，
迭代点永远安定不下来：它的均方收敛到 $0.1/1.9 \approx 0.053$，因此
无论我们走多少步，它都在离极小化点大约 $0.23$ 处游荡。三个量决定损失能降到多低：噪声的大小、步长，以及我们负担得起的步数。

我们先量化小批量梯度的噪声。在一个二次（quadratic）目标上，我们随后算出固定步长停在何处，以及到达那里需要多少步。
接下来，我们说明衰减的步长如何消除那种停滞，以及一个 $1/k$ 调度（schedule）需要怎样的常数，然后给针对固定预算调好的恒定步长在凸损失与非凸（nonconvex）损失上所能达到的误差定界。
最后，我们说明如何用一份存下来的快照（snapshot）梯度，在有限训练集（training set）上消去噪声。
贯穿全节有三条值得记住的要点：噪声底（noise floor）与步长成正比，$1/k$ 调度需要足够大的常数才能达到其速率，而固定的 $K$ 步预算要求步长与 $1/\sqrt{K}$ 成正比。
关于方差缩减（variance reduction）的最后一小节，第一遍阅读可以跳过。

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-stochastic-gradient-methods-stochastic-gradient-methods}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 小批量梯度（Minibatch Gradients）
:label:`subsec_mdl-stochastic-gradients`

### 完整梯度的代价（The Cost of a Full Gradient）

一个典型的训练目标对 $n$ 个样本的损失取平均，

$$
f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x}),
$$

其中 $f_i$ 是样本 $i$ 上的损失，而 $\mathbf{x} \in \mathbb{R}^d$ 存放模型参数（model parameters）。
因为它的梯度
$\nabla f = \tfrac1n \sum_i \nabla f_i$ 也是一个平均，求值它会触及全部 $n$ 个样本。
当 $n = 10^9$ 时，梯度下降（gradient descent）的单独一步就需要对数据集完整过一遍，而梯度下降通常需要数千步。
即便在本章的贯穿例子
$\tfrac12(x_1^2 + 1000\,x_2^2)$ 上——其曲率相差 $1000$ 倍——最优固定步长也大约需要 $7{,}000$ 次迭代，才能把误差缩小一百万倍（:numref:`sec_mdl-gradient-based-optimization`）。
**随机梯度下降**（stochastic gradient descent, SGD）用一个由 $b$ 个下标组成的随机**小批量** $\mathcal{B}$ 上的平均，取代完整平均，从而避开这份代价，

$$
\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b} \sum_{i \in \mathcal{B}} \nabla f_i(\mathbf{x}),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta_k\, \hat{\mathbf{g}}_b(\mathbf{x}_k).
$$
:eqlabel:`eq_mdl-opt-minibatch`

现在每一步只检查 $b$ 个样本，而不是 $n$ 个：从 $10^9$ 个样本里取出 $b = 256$ 的小批量，大约比完整过一遍便宜四百万倍。
贯穿本节，$k$ 给优化器（optimizer）步编号，而步长 $\eta_k$ 可以随 $k$ 变化。
为了分析，我们在每一步抽取一个新的小批量，其 $b$ 个下标在 $\{1, \ldots, n\}$ 上独立且均匀（有放回抽样（sampling with replacement））。
真实的训练循环通常打乱数据集并无放回抽样（sampling without replacement），这会把下面导出的梯度方差乘以 $(n-b)/(n-1)$——每当 $b \ll n$ 时，这个因子接近 $1$（:numref:`sec_sgd`）。

### 无偏性与 $1/b$ 定律（Unbiasedness and the $1/b$ Law）

小批量梯度有多准？两个量刻画它的质量：它的均值，告诉我们它平均而言是否指向正确方向；以及它到真实梯度的均方距离，我们称之为它的*噪声功率*（noise power）。
那个噪声功率取决于各个样本梯度围绕其均值散开得有多宽，由它们的协方差矩阵（covariance matrix）度量。

**命题（小批量梯度无偏，噪声功率为 $\operatorname{tr}\boldsymbol{\Sigma}/b$）。** *固定 $\mathbf{x}$，并令*

$$
\boldsymbol{\Sigma} = \frac{1}{n} \sum_{i=1}^n \big(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\big)\big(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\big)^\top
$$

*为一个均匀抽取的单个样本梯度的协方差。若 $\mathcal{B}$ 的 $b$ 个下标在 $\{1, \ldots, n\}$ 上独立且均匀，则*

$$
\mathbb{E}\big[\hat{\mathbf{g}}_b(\mathbf{x})\big] = \nabla f(\mathbf{x}),
\qquad
\mathbb{E}\big[\|\hat{\mathbf{g}}_b(\mathbf{x}) - \nabla f(\mathbf{x})\|^2\big] = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.
$$
:eqlabel:`eq_mdl-opt-variance`

**证明。** 对单独一个均匀下标 $i$，
$\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$。
因此小批量里的每一项都有均值 $\nabla f(\mathbf{x})$，它们的平均也是如此。
因为 $b$ 个下标独立，且每一项的协方差都是 $\boldsymbol{\Sigma}$，它们之和的协方差是
$b\boldsymbol{\Sigma}$，再除以 $b$ 就把协方差按 $1/b^2$ 缩放，得到 $\boldsymbol{\Sigma}/b$。
最后，任何均值为零的随机向量的期望（expectation）平方范数（norm）等于其协方差矩阵的迹（trace）。
$\blacksquare$

在优化过程中，$\mathbf{x}$ 是当前迭代点 $\mathbf{x}_k$，而小批量的抽取独立于过去的步，因此两条恒等式在给定 $\mathbf{x}_k$ 的条件下都成立。
注意无偏性（unbiasedness）依赖于均匀抽样：若一个抽样器以概率 $p_i$ 抽取样本 $i$，则每一个梯度都必须按 $1/(np_i)$ 重新加权，才能让估计器（estimator）保持无偏（unbiased）。

因为噪声功率按 $1/b$ 衰减，它的均方根（root-mean-square）幅度只按 $1/\sqrt{b}$ 衰减：要把梯度噪声砍到十分之一，每一步需要一百倍那么多样本。
与此同时，真实梯度信号的平方范数是 $\|\nabla f\|^2$，与批量大小（batch size）无关。
信号与噪声在批量大小
$b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$
处功率相等，正文把这个量称为*梯度噪声尺度*（gradient-noise scale）（:numref:`sec_batch_size`）；
练习 :exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` 推导它按曲率加权的对应量。

为了看清这份噪声在具体数据上有多大，我们搭一个小型逻辑回归（logistic regression）问题，后面的步长实验会再次用到它。
它有 $n = 200$ 个样本 $\mathbf{a}_i \in \mathbb{R}^5$，特征（feature）为标准正态，标签（label） $y_i \in \{-1, +1\}$ 由真实权重（weight）为 $(1, -2, 1.5, 0, 2)$ 的逻辑模型生成，以及正则化（regularization）损失

$$
f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n \log\big(1 + e^{-y_i \mathbf{a}_i^\top \mathbf{x}}\big) + \frac{0.1}{2} \|\mathbf{x}\|^2.
$$

二次惩罚使 $f$ 强凸（strongly convex），且 $\mu \ge 0.1$。样本 $i$ 的梯度是
$\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$，其中
$s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ 是模型赋给错误标签的概率。
下面的单元生成数据集，并定义损失，以及一个向量化辅助函数，把全部 $n$ 个逐样本梯度作为 $n \times d$ 矩阵的行返回。

```{.python .input #mdl-stochastic-gradient-methods-unbiasedness-and-the-1-b-law-1}
n, d, reg = 200, 5, 0.1                          # examples, parameters, l2 weight
x_true = np.array([1.0, -2.0, 1.5, 0.0, 2.0])
rng = np.random.default_rng()
A = rng.normal(size=(n, d))                       # row i: the features a_i
y = np.where(rng.random(n) < 1 / (1 + np.exp(-A @ x_true)), 1.0, -1.0)

def loss(x, A, y, reg):
    """The regularized logistic loss f(x)."""
    return np.mean(np.log1p(np.exp(-y * (A @ x)))) + 0.5 * reg * x @ x

def example_grads(x, A, y, reg):
    """The n x d matrix whose row i is the gradient of f_i at x."""
    s = 1 / (1 + np.exp(y * (A @ x)))             # probability of the wrong label
    return -(y * s)[:, None] * A + reg * x
```

因为命题是精确的，模拟主要用作健全性检查，并展示这个问题上 $\operatorname{tr}\boldsymbol{\Sigma}$ 的实际尺度。
下面，我们在 $\mathbf{x} = \mathbf{0}$ 处对每一种大小求值 $10{,}000$ 个随机小批量，并把经验误差与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 比较。

```{.python .input #gradient-based-optimization-sgd-variance}
G = example_grads(np.zeros(d), A, y, reg)        # per-example gradients at x = 0
g = G.mean(axis=0)                                # the full gradient
tr_sigma = ((G - g)**2).sum(axis=1).mean()
print(f'tr Sigma = {tr_sigma:.3f}')
for b in [1, 4, 16, 64]:
    idx = rng.integers(0, n, size=(10000, b))    # minibatches, with replacement
    err = ((G[idx].mean(axis=1) - g)**2).sum(axis=1).mean()
    print(f'b = {b:2d}: measured {err:.4f}, tr Sigma / b = {tr_sigma / b:.4f}, '
          f'ratio {err * b / tr_sigma:.3f}')
```

单样本噪声功率 $\operatorname{tr}\boldsymbol{\Sigma}$ 大约是 $1.1$，而在全部四种批量大小上，测得的误差与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 相符，偏差落在抽样涨落的百分之几以内。
知道了单独一步的噪声，我们现在可以问：这份噪声在整次优化运行里会做什么。

### 噪声底（The Noise Floor）

梯度噪声会在许多步上平均掉，还是会累积？
:numref:`sec_sgd` 测量了 SGD 在山谷里安定下来的那团云，并导出了它的半径。
这里我们以闭式（closed form）解出整条轨迹，这同时也告诉我们到达那团云需要多少步。
最简单的情形已经包含完整机制：二次函数的单独一个坐标，
$f(x) = \tfrac12 \lambda x^2$，曲率 $\lambda > 0$，极小化点为 $0$。
把随机梯度建模为真实梯度 $\lambda x_k$ 加上随机噪声 $\xi_k$，后者在给定 $x_k$ 时均值为零、方差为 $\sigma^2$。
这里 $\sigma^2$ 扮演 $\boldsymbol{\Sigma}/b$ 的一个对角元，因此每一个与 $\sigma^2$ 成正比的量都按 $1/b$ 缩放。
一步 SGD 写成

$$
x_{k+1} = x_k - \eta\,(\lambda x_k + \xi_k) = \rho\, x_k - \eta\, \xi_k,
\qquad \rho = 1 - \eta\lambda.
$$

每一步，确定性部分按因子 $\rho$ 把迭代点拉向极小化点，正如精确梯度下降所做的，而随机部分则给出一次随机踢动 $-\eta\xi_k$。
为了跟踪迭代点的大小，我们跟随它的二阶矩（second moment） $e_k = \mathbb{E}[x_k^2]$。
把更新平方并取期望，交叉项 $-2\rho\eta\,\mathbb{E}[x_k \xi_k]$ 消失，因为 $\xi_k$ 在给定 $x_k$ 时均值为零，留下

$$
e_{k+1} = \rho^2 e_k + \eta^2 \sigma^2.
$$

每一步把二阶矩按 $\rho^2$ 收缩，并注入新的噪声功率 $\eta^2\sigma^2$。
本节几乎每一个结果都可以从这一条递推读出来。
带常数驱动项的线性递推，通过找出其不动点 $V$ 来求解，那里 $V = \rho^2 V + \eta^2\sigma^2$。
从递推中减去那条不动点方程，表明余项 $e_k - V$ 每一步按 $\rho^2$ 缩小，给出

$$
e_k = V + \rho^{2k}\,(e_0 - V)
$$
:eqlabel:`eq_mdl-opt-noise-floor-trajectory`

以及**噪声底**

$$
V = \frac{\eta^2 \sigma^2}{1 - \rho^2}
= \frac{\eta\, \sigma^2}{\lambda\, (2 - \eta\lambda)}
\;\approx\; \frac{\eta\, \sigma^2}{2\lambda}
\qquad (\eta\lambda \ll 1).
$$
:eqlabel:`eq_mdl-opt-noise-ball`

这个底随步长和噪声方差线性增长，并随曲率成反比缩小。
两个公式都要求 $0 < \eta < 2/\lambda$，这与二次函数上精确梯度下降的稳定性上限（stability ceiling）相同；高于它时，即便没有噪声，二阶矩也会发散（diverge）。

轨迹干净地分成两个阶段。
暂态（transient） $\rho^{2k}(e_0 - V)$ 按几何方式衰减，正如确定性梯度下降，而底 $V$ 纯粹是噪声的效应。
远离极小化点时，暂态占主导，SGD 的行为很像梯度下降。
靠近极小化点时，向内的拉力 $\eta\lambda x$ 减弱，而随机踢动保持同样的方差 $\eta^2\sigma^2$，直到二者在 $e = V$ 处平衡。
从那时起迭代点永不收敛；相反，它的分布安定进极小化点周围一个平稳的**噪声球**（noise ball），其均方根半径大约是 $\sqrt{\eta\sigma^2/(2\lambda)}$，按 $\sqrt{\eta}$ 缩放。
:numref:`fig_mdl-opt-sgd-noise-ball` 在一个二维二次碗上说明这两个阶段。

![在 $\tfrac12\|\mathbf{x}\|^2$ 上、$\eta=0.15$、梯度噪声标准差（standard deviation）为 $0.6$ 的梯度下降与固定步长 SGD。全批量（full-batch）路径收敛到极小化点，而 SGD 先像梯度下降那样下降，然后在一个噪声球里波动。虚线圆标出该步长以及一半步长下的噪声球；它们的半径按逐坐标均方根距离 $\sqrt{\eta\sigma^2/(2\lambda)}$ 的三倍画出，以包住散点，二者相差因子 $\sqrt{2}$。](../img/mdl-opt-sgd-noise-ball.svg)
:label:`fig_mdl-opt-sgd-noise-ball`

实践中我们关心的是期望损失，而不是平方距离。
因为 $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$，损失底是

$$
\tfrac12 \lambda V = \frac{\eta\, \sigma^2}{2\,(2 - \eta\lambda)} \;\approx\; \frac{\eta\, \sigma^2}{4}.
$$

令人惊讶的是，对小步长，曲率 $\lambda$ 完全抵消：更平坦的方向让迭代点游荡得更远，恰好按它的平坦性从损失里折掉的那个因子。

在 $d$ 维二次函数上，沿海森矩阵（Hessian）特征向量（eigenvector）的坐标解耦成这条标量递推的 $d$ 份独立副本，每一份有自己的特征值（eigenvalue） $\lambda_i$ 与噪声方差 $\sigma_i^2$。
因此总的期望损失底是和
$\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$。
因为 $\sigma_i^2$ 是特征基（eigenbasis）下 $\boldsymbol{\Sigma}/b$ 的对角元，它们加起来等于
$\operatorname{tr}\boldsymbol{\Sigma}/b$。
每当每一个 $\eta\lambda_i \ll 1$，总损失底简化为大约
$\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$，它只通过比值 $\eta/b$ 依赖于步长与批量大小。
因此把步长减半并把批量大小加倍，会按同一因子降低这个底——这就是
:numref:`sec_batch_size` 里大批量学习率（learning rate）规则背后的耦合。

一次运行多快到达它的底？取 $\lambda = \sigma = 1$，如同开篇例子，那里 $\eta = 0.1$ 产生 $V = 0.053$。
把步长抬到 $\eta = 0.3$，把底抬到 $V = 0.176$（略高于三倍，损失底为 $0.088$）。
从 $x_0 = 3$（$e_0 = 9$）出发，暂态 $e_k - V$ 在 $\eta = 0.1$ 下经过 $36$ 步落到 $V$ 的十分之一以下
（$\rho^2 = 0.81$），而在 $\eta = 0.3$ 下只需 $9$ 步
（$\rho^2 = 0.49$）。
把步长砍到三分之一，把底砍到大约三分之一，但到达它需要四倍那么多步。
本节其余每一种方法，都是在速度与精度之间驾驭这一权衡（trade-off）的不同方式。

现在回到我们的贯穿例子 $\tfrac12(x_1^2 + 1000\,x_2^2)$，直接建模噪声：每一步给梯度 $(x_1, 1000\,x_2)$ 的每一个坐标加上方差 $\sigma^2 = 1$、均值为零的独立噪声。
两个坐标服从标量递推，其中 $\lambda_1 = 1$、$\lambda_2 = 1000$。
取 $\eta = 1/L = 10^{-3}$，即稳定性上限 $2/1000$ 的一半。
刚性坐标有 $\rho_2 = 0$：单独一步就把它的暂态完全抹掉，把它留在它的底 $V_2 = 10^{-3}/1000 = 10^{-6}$ 上。
慢坐标有 $\rho_1 = 0.999$，底为
$V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$，而它的暂态需要
$\log 1000/(-2\log 0.999) \approx 3{,}450$ 步才能缩小一千倍。
总损失底是 $7.5 \times 10^{-4}$，其中 $2.5 \times 10^{-4}$ 来自慢坐标，$5 \times 10^{-4}$ 来自刚性坐标。
注意这份反讽：梯度下降一步就消灭的刚性坐标，却占了损失底的三分之二，因为在 $\eta\lambda_2 = 1$ 时它的损失底是 $\eta\sigma^2/2$，是小步长值 $\eta\sigma^2/4$ 的两倍。
病态条件（ill-conditioning）拖慢平坦方向，而噪声沿两个方向都抬高损失。

我们的闭式底只对带加性噪声的二次函数精确。
接下来，我们检验缩放关系「底与 $\eta$ 成正比」在非二次的逻辑损失上是否仍然成立，并看衰减的步长如何突破这个底。

## 步长衰减（Step-Size Decay）
:label:`subsec_mdl-step-size-decay`

### Robbins–Monro 条件（The Robbins--Monro Conditions）

因为噪声底随 $\eta$ 线性缩放，真正到达极小化点需要把步长缩向零。
然而缩得太快，迭代点会在目标之前停滞：在单位大小的梯度下，走过的总距离不能超过 $\sum_k \eta_k$。
:citet:`Robbins.Monro.1951` 的经典条件同时抓住这两项要求，

$$
\sum_{k} \eta_k = \infty,
\qquad
\sum_{k} \eta_k^2 < \infty.
$$
:eqlabel:`eq_mdl-opt-robbins-monro`

第一个条件保证迭代点可以从起点走出任意远，而第二个条件使噪声注入的累积方差 $\sigma^2 \sum_k \eta_k^2$ 保持有限。
调度 $\eta_k = c/k$ 同时满足两个条件，而 $\eta_k = c/\sqrt{k}$ 与恒定步长只满足第一个。
再加上方差随到极小化点的距离至多二次增长的无偏梯度，这两个条件保证 SGD 收敛到任何强凸损失的极小化点
:cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`。

在我们的标量二次函数上，均方收敛实际上需要更少。
展开递推表明，每当 $\eta_k \to 0$ 且
$\sum_k \eta_k = \infty$（并且 $\eta_k < 2/\lambda$）时，$e_k \to 0$；特别地，
$\eta_k = c/\sqrt{k}$ 给出 $e_k \approx c\sigma^2/(2\lambda\sqrt{k})$，它只是跟踪当前步的瞬时底。
更强的平方可和条件，才是一般定理为保证沿几乎每一条单独样本路径（sample path）收敛所需要的。

对非二次目标还剩两个问题：噪声底是否仍随 $\eta$ 线性缩放，以及衰减调度是否把它压到更低？
为了在我们的逻辑回归问题上检查，我们先用 $4{,}000$ 步全梯度算出参照最优 $f^\star$，然后定义一个小批量 SGD 循环，在每一步记录次优性间隙（suboptimality gap） $f(\mathbf{x}_k) - f^\star$。

```{.python .input #mdl-stochastic-gradient-methods-the-robbins-monro-conditions-1}
x_star = np.zeros(d)
for _ in range(4000):                             # full-gradient reference optimum
    x_star -= 0.5 * example_grads(x_star, A, y, reg).mean(axis=0)
f_star = loss(x_star, A, y, reg)

def sgd(schedule, A, y, reg, f_star, rng, steps=4000, b=8):
    """Minibatch SGD from x = 0; returns the gap f(x_k) - f* after every step."""
    x, gaps = np.zeros(A.shape[1]), np.empty(steps)
    for k in range(steps):
        idx = rng.integers(0, len(y), size=b)
        x -= schedule(k) * example_grads(x, A[idx], y[idx], reg).mean(axis=0)
        gaps[k] = loss(x, A, y, reg) - f_star
    return gaps
```

若二次模型是可靠的向导，把固定步长减半应当把 SGD 停滞处的间隙减半。
我们用恒定步长 $\eta = 0.8$ 与 $\eta = 0.4$，以及衰减调度
$\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$（它从 $0.8$ 开始），以 $b = 8$ 跑 $4{,}000$ 步。
该单元印出每次运行最后 $1{,}000$ 步的平均间隙，报告它们之间的比值，并在对数–对数轴上画出 $100$ 步移动平均。

```{.python .input #gradient-based-optimization-sgd-schedule}
rules = {'fixed 0.8': lambda k: 0.8, 'fixed 0.4': lambda k: 0.4,
         'decay 0.8/(1+k/100)': lambda k: 0.8 / (1 + k / 100)}
gaps = {name: sgd(s, A, y, reg, f_star, rng) for name, s in rules.items()}
tail = [gap[-1000:].mean() for gap in gaps.values()]
print('mean gap, last 1000 steps: ' + ', '.join(f'{t:.1e}' for t in tail))
print(f'floor(0.8) / floor(0.4) = {tail[0] / tail[1]:.2f}, '
      f'floor(0.8) / decay = {tail[0] / tail[2]:.0f}')
window = np.ones(100) / 100                       # plot 100-step moving averages
d2l.plot(np.arange(100, 4001), [np.convolve(gap, window, 'valid') for gap in gaps.values()],
         'step k', 'f(x_k) - f*', xscale='log', yscale='log', legend=list(gaps))
```

两次固定步长运行都停滞。
在 $\eta = 0.8$ 时，最后 $1{,}000$ 步的平均间隙安定在大约 $1$ 到 $2 \times 10^{-2}$，而把步长减半大约把它砍半：在重复运行中，比值在大约 $1.7$ 与 $2.8$ 之间涨落，中心落在二次模型预言的因子 $2$ 上，即便逻辑损失并不是二次的。
与此同时，衰减调度结束时大约比 $\eta = 0.8$ 的底低 $20$ 到 $90$ 倍，尽管有小批量抖动，它在对数–对数图上的曲线仍在向下走。
它早期的大步迅速覆盖到极小化点的距离，而后期的小步则缩小噪声球。

### $1/k$ 调度中的常数（The Constant in a $1/k$ Schedule）

调度 $\eta_k = c/(k + k_0)$ 对任何 $c > 0$ 都满足两个 Robbins–Monro 条件，移位 $k_0$ 使初始步安全地低于稳定性上限。
每一个 $c$ 的选择都能达到 $O(1/k)$ 速率吗？
曲率为 $\lambda = \mu$ 的标量二次函数给出精确答案。
记 $t = k + k_0$，二阶矩递推变成

$$
e_{k+1} = \Big(1 - \frac{c\mu}{t}\Big)^2 e_k + \frac{c^2 \sigma^2}{t^2}.
$$

这里收缩按 $1/t$ 减弱，而注入的噪声功率按 $1/t^2$ 下降。
哪一种效应占主导，关键取决于 $c$：若 $c$ 太小，步长缩小得比迭代点向极小化点收缩更快，于是调度本身成为瓶颈，而不是噪声。

**命题（$1/k$ 调度的常数）。** *在曲率为 $\mu$、步长为 $\eta_k = c/(k + k_0)$ 的标量模型上，若 $2c\mu > 1$，则
$k\, e_k \to A$，其中*

$$
A = \frac{c^2 \sigma^2}{2c\mu - 1}.
$$
:eqlabel:`eq_mdl-opt-one-over-k-constant`

*若 $2c\mu < 1$，则 $e_k$ 按 $k^{-2c\mu}$ 衰减，严格慢于
$1/k$，而在边界 $2c\mu = 1$ 处它按 $\log k / k$ 衰减。对每一个
$c > 0$，$e_k \to 0$。*

我们在这里略去完整证明，通过匹配主导项导出常数 $A$，并非正式地勾勒另外两个体制；练习
:exref:`ex_mdl-gradient-based-optimization-one-over-k-constant` 提供一份完整证明：在阈值以上用归纳法，在阈值以下展开递推。

**常数的推导。** 尝试渐近形式 $e_k \approx A/t$。
递推的左边是 $A/(t+1) \approx A/t - A/t^2$。
在右边，展开 $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ 给出
$A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$，直到 $t^{-3}$ 阶的项。
$1/t$ 项自动匹配，令 $1/t^2$ 的系数相等得到
$-A = -2c\mu A + c^2\sigma^2$，或 $A(2c\mu - 1) = c^2\sigma^2$。
注意左边那个微妙的项：从 $t$ 前进到 $t+1$ 贡献 $-A/t^2$，它与收缩项同阶，并造成阈值
$2c\mu > 1$。忽略那个移位，会错误地预言对每一个 $c > 0$ 都有 $A = c\sigma^2/(2\mu)$。

**阈值以下（非正式）。** 当 $2c\mu < 1$ 时，累积收缩为初始误差与早期噪声都设定衰减速率。
因为 $\log(1 - u) \approx -u$ 且 $\sum_{j \le t} 1/j \approx \log t$，收缩之积表现为
$\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$，它衰减得比 $1/t$ 更慢。
在边界 $2c\mu = 1$ 处，第 $j$ 步注入的噪声在第 $t$ 步以大约 $c^2\sigma^2/(jt)$ 的权重存活，对 $j$ 求和产生额外的 $\log k$ 因子。

为了用数字看到这份敏感性，取 $\mu = \sigma = 1$。取 $c = 1$
给出 $A = 1$，从 $e_0 = 1$、$k_0 = 10$ 迭代递推，在 $k = 10^6$ 处得到 $k\, e_k = 1.0001$。
加倍到 $c = 2$ 只把常数略微抬到 $A = 4/3$。
掉到阈值以下则破坏得多：
$c = 0.25$ 在 $k = 10^5$ 与 $10^6$ 之间给出对数–对数斜率 $-0.50$，而 $c = 0.1$ 只给出斜率 $-0.20$。
对 $c$ 极小化 $A$ 给出最优常数 $c = 1/\mu$，那里 $A = \sigma^2/\mu^2$ 且
$e_k \approx \sigma^2/(\mu^2 k)$。
值得注意的是，对一次恒定步长运行的迭代点做平均，达到完全相同的最优常数，而根本不必衰减步长（练习
:exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging`）。
$c = 1/(2\mu)$ 处的尖锐阈值使 $1/k$ 调度在实践中很脆弱：最小曲率 $\mu$ 很少已知，而低估 $c$ 会牺牲收敛速率本身。
这种脆弱性是实践中学习率调度（learning-rate schedule）比 $1/k$ 衰减得更慢的一个主要原因。

在贯穿例子 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，移位 $k_0$
造成第二个困难。第一步的稳定性要求
$c/k_0 < 2/L$，或 $k_0 > cL/2$。因此为慢坐标选择最优常数 $c = 1/\mu = 1$，就迫使 $k_0 > 500$。
取 $k_0 = 1000$ 与
$\mathbf{x}_0 = (1, 1)$，慢坐标的暂态在 $k = 10^4$ 步之后仍保留其初始误差的一份
$(k_0/(k + k_0))^2 \approx 0.008$，使期望损失停在 $4.2 \times 10^{-3}$——比恒定步长底 $7.5 \times 10^{-4}$ 差五倍以上。
刚性坐标所要求的小初始步饿着慢坐标，而条件数（condition number）在 $k_0$ 里重新出现。

### 精确递推下的调度形状（Schedule Shapes under the Exact Recursion）

现代训练很少使用 $1/k$ 衰减；实践者更偏好余弦衰减（cosine decay）与预热–平稳–衰减（warmup–stable–decay, WSD），:numref:`sec_scheduler` 在神经网络上比较它们。
尽管没有一般定理在深度网络（deep network）上给那些调度排名，我们的二次模型让我们能够精确计算*任何*调度的期望损失，无需抽样、也无需随机噪声。
因为我们先前对二阶矩递推的推导即便在 $\eta_k$ 变化时也逐步成立，我们简单地有

$$
e_{k+1} = (1 - \eta_k \lambda)^2 e_k + \eta_k^2 \sigma^2,
\qquad
\mathbb{E} f(x_k) = \tfrac12 \lambda e_k.
$$

迭代这一更新，用 $K$ 次乘法算出 $K$ 步预算上的精确期望损失曲线。
我们在同一预算 $K$ 上比较四种形状，如 :numref:`fig_mdl-opt-schedule-zoo` 所示：恒定步长
$\eta_0$；$1/k$ 调度 $c/(k + k_0)$，取 $c = \eta_0 k_0$ 使它也从 $\eta_0$ 开始；**余弦衰减** :cite:`Loshchilov.Hutter.2016`；以及
**预热–平稳–衰减**（WSD） :cite:`Hu.Tu.Han.ea.2024`，它在预算的前 $80\%$ 保持 $\eta_0$ 恒定，然后线性衰减到零：

$$
\begin{aligned}
\eta_k^{\textrm{cos}} &= \tfrac12 \eta_0 \Big(1 + \cos\frac{\pi k}{K}\Big), \\
\eta_k^{\textrm{WSD}} &=
\begin{cases}
\eta_0, & k < 0.8K, \\
\eta_0\, \dfrac{K - k}{0.2K}, & k \ge 0.8K.
\end{cases}
\end{aligned}
$$

余弦与 WSD 都从 $\eta_0$ 开始并在零结束，但余弦在整次运行中连续衰减，而 WSD 把全部衰减推迟到最后五分之一。
我们略去短暂的初始预热（warmup）斜坡（在 :numref:`subsec_mdl-schedules-warmup` 讨论），因为二次模型从第零步起在 $\eta_0$ 处已经稳定。
WSD 在大规模预训练（pretraining）里流行，有一个操作上的原因：从其恒定平台上的任何检查点（checkpoint）都可以衰减到任意选定的地平线，因此总预算不必事先承诺。
我们的二次模型评估的是最终期望损失，而不是那种灵活性。

![一个预算 $K$ 上的调度形状：恒定、$1/k$ 衰减（标为 $c/k$）、余弦，以及预热–平稳–衰减（WSD），每一种前面都有一段短暂的线性预热，下面的计算中略去。图画出步长序列；每一种在二次模型上产生的期望损失在下面计算。](../img/mdl-opt-schedule-zoo.svg)
:label:`fig_mdl-opt-schedule-zoo`

这四种调度哪一种到达最低的最终损失？在跑数字之前值得先猜一猜。
下面的单元用 $\lambda = \sigma = 1$、$K = 2000$、$\eta_0 = 0.3$、$x_0 = 3$，以及对 $1/k$ 调度取 $k_0 = 50$，迭代精确递推，在预算的 $80\%$ 处与结束时印出期望损失，然后画出 $\mathbb{E} f(x_k)$。

```{.python .input #adaptive-stochastic-methods-schedules}
lam, sigma, K, eta0, x0 = 1.0, 1.0, 2000, 0.3, 3.0

def expected_loss(schedule, lam, sigma, K, x0):
    """E f(x_k) = lam e_k / 2 for k = 1..K from the exact second-moment recursion."""
    e, Ef = x0**2, np.empty(K)
    for k in range(K):
        eta = schedule(k)
        e = (1 - eta * lam)**2 * e + eta**2 * sigma**2
        Ef[k] = 0.5 * lam * e
    return Ef

schedules = {
    'constant': lambda k: eta0,
    'c/k': lambda k: eta0 / (1 + k / 50),
    'cosine': lambda k: 0.5 * eta0 * (1 + np.cos(np.pi * k / K)),
    'WSD': lambda k: eta0 if k < 0.8 * K else eta0 * (K - k) / (0.2 * K)}
traces = {name: expected_loss(s, lam, sigma, K, x0) for name, s in schedules.items()}
print(f'floor {eta0 * sigma**2 / (2 * (2 - eta0 * lam)):.4f}   '
      + ''.join(f'{name:>10s}' for name in traces))
for label, k in [('E f at 80%', int(0.8 * K) - 1), ('E f at end', K - 1)]:
    print(f'{label:15s}' + ''.join(f'{Ef[k]:10.2e}' for Ef in traces.values()))
d2l.plot(np.arange(1, K + 1), list(traces.values()), 'step k', 'E f(x_k)',
         yscale='log', legend=list(traces))
```

因为递推是确定性的，数字在每一次运行上都相同。
恒定步长在第 $9$ 步就安定到其损失底 $0.0882$ 的十分之一以内，并停在那里。
WSD *就是*恒定运行，直到它的衰减阶段开始，因此在预算的 $80\%$ 处它坐在完全相同的底上；它最后的 $400$ 步随后把损失按因子 $14.4$ 降下来，降到 $6.1 \times 10^{-3}$，
这构成它全部的增益。余弦衰减与 $1/k$ 衰减结束时彼此接近，分别为 $1.7 \times 10^{-3}$ 与 $1.9 \times 10^{-3}$，大约比 WSD 低三到四倍。

$1/k$ 的终点与我们的命题密切相符：这里
$c = 0.3 \cdot 50 = 15$，给出 $A = 225/29 \approx 7.8$ 以及
$\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$。
记住，这个排名对这些二次参数是精确的，不必直接迁移到神经网络。
在二次函数本身上，保持一段恒定平台并不改善最终损失：加长 WSD 的衰减阶段会单调地降低最终损失，对整次运行的线性衰减达到 $2.7 \times 10^{-3}$。

## 固定预算下的速率（Rates for a Fixed Budget）
:label:`subsec_mdl-fixed-budget-rates`

衰减调度是为无限期运行而建的。然而实践中，我们通常事先知道计算预算 $K$，这把问题重新表述为：
对 $K$ 步我们应当选择怎样的恒定步长，它保证怎样的精度？
没有强凸性（strong convexity），就没有几何收缩因子，也没有精确噪声底，因此我们证明上界，而不是精确轨迹。
下面两个界共享同一套两项结构：一项暂态按 $1/(\eta K)$ 下降，加上一项噪声按 $\eta$ 增长。
平衡二者选出 $\eta \propto 1/\sqrt{K}$，如
:numref:`fig_mdl-opt-budget-tradeoff` 所示。

![:eqref:`eq_mdl-opt-convex-averaged` 的两项界 $D^2/(2\eta K)+\eta G^2/2$ 对步长 $\eta$ 作图，$D=G=1$，两种预算。暂态随 $\eta$ 下降，而底随它上升；它们的和在 $\eta^\star=D/(G\sqrt{K})$ 处达到最小值 $DG/\sqrt{K}$，因此预算大 $100\times$ 会把最优步长与这个界都降低 $10\times$。](../img/mdl-opt-budget-tradeoff.svg)
:label:`fig_mdl-opt-budget-tradeoff`

### 凸损失上的平均迭代点（Averaged Iterates on Convex Losses）

我们的第一个界除凸性之外什么也不需要，通过 :numref:`sec_mdl-convexity` 的次梯度不等式（subgradient inequality）来应用：
对一切 $\mathbf{y}$ 以及每一个次梯度（subgradient）
$\mathbf{s} \in \partial f(\mathbf{x})$（在 $f$ 可微处它归结为 $\nabla f(\mathbf{x})$），有
$f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$。

**命题（凸损失上的 SGD，平均迭代点）。** *设 $f$ 凸，有极小化点 $\mathbf{x}^\star$ 与最优值
$f^\star = f(\mathbf{x}^\star)$。从满足 $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ 的初始点运行
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$，其中每一个随机梯度满足
$\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ 以及
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$。则平均迭代点
$\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ 满足*

$$
\mathbb{E}\big[f(\bar{\mathbf{x}}_K)\big] - f^\star \;\le\; \frac{D^2}{2\eta K} + \frac{\eta\, G^2}{2},
$$
:eqlabel:`eq_mdl-opt-convex-averaged`

*并且选择 $\eta = D/(G\sqrt{K})$ 给出
$\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$。*

**证明。** 我们跟踪到极小化点的平方距离。展开一次更新给出

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2
= \|\mathbf{x}_k - \mathbf{x}^\star\|^2 - 2\eta\, \mathbf{g}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) + \eta^2 \|\mathbf{g}_k\|^2.
$$

现在取给定 $\mathbf{x}_k$ 的条件期望（conditional expectation）。记
$\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$，交叉项变成 $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$。
由在 $\mathbf{y} = \mathbf{x}^\star$ 处的次梯度不等式，
$\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$。
整个论证都系于这一步：每当损失间隙很大时，梯度与从 $\mathbf{x}^\star$ 出发的位移对齐，并把迭代点拉近。
用 $\eta^2 G^2$ 给最后一项定界，取全期望，并令
$r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$，我们得到

$$
2\eta\, \mathbb{E}\big[f(\mathbf{x}_k) - f^\star\big] \;\le\; r_k - r_{k+1} + \eta^2 G^2 .
$$

对 $k = 0, \ldots, K-1$ 求和使距离望远镜相消，并且因为
$r_0 - r_K \le r_0 \le D^2$，我们有
$2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$。
除以 $2\eta K$，并对凸函数 $f$ 应用 Jensen 不等式（Jensen's inequality），
$f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$，得到
:eqref:`eq_mdl-opt-convex-averaged`。两项在
$\eta = D/(G\sqrt{K})$ 处匹配，那里每一项都等于 $DG/(2\sqrt{K})$。$\blacksquare$

两项的含义是透明的：$D^2/(2\eta K)$ 是用大小为 $\eta$ 的 $K$ 步走过距离 $D$ 的暂态代价，而
$\eta G^2/2$ 是每一步注入的噪声底。
值得注意的是，证明完全不需要光滑性（smoothness），因此这个界即便对带折角的非光滑（nonsmooth）损失也成立，例如铰链损失（hinge loss）。
把预算乘以 $100$，会把最优步长与保证误差都按因子 $10$ 降低。
这个 $O(1/\sqrt{K})$ 速率在最坏情形下不可改进：在命题中的问题类上，任何只看到满足 $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ 的无偏随机梯度的算法，都不能保证优于 $DG/\sqrt{K}$ 的一个常数倍 :cite:`Nemirovski.Yudin.1983`。

加上强凸性会剧烈改变缩放。在我们的标量二次函数上，预算 $K$ 的最优恒定步长达到
$e_K = \Theta(\log K / K)$，因为强凸性把暂态按几何方式像 $\rho^{2K}$ 那样缩小，而不是按代数方式像 $1/(\eta K)$ 那样缩小。

有两点告诫值得注意。第一，命题给的是*平均*迭代点 $\bar{\mathbf{x}}_K$ 的界；最终迭代点服从更弱的界，而对已知预算上的最终迭代点，最坏情形最优调度线性衰减到零 :cite:`Defazio.Cutkosky.Mehta.ea.2023`。
第二，假设
$\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ 排除了无界梯度损失，例如整个 $\mathbb{R}^d$ 上的二次函数，尽管它对特征有界的 Lipschitz 损失成立（例如未正则化的逻辑回归），或每当迭代点留在一个有界集内时成立。
因为它是最坏情形界，它在良性问题上也可能保守：在我们限制到一个球上的逻辑回归任务上，它把真实间隙高估了大约一个数量级。

### 非凸损失上的随机迭代点（Random Iterates on Nonconvex Losses）
:label:`subsec_mdl-nonconvex-sgd`

神经网络同时把非凸损失*与*带噪声的梯度摆在我们面前，而迄今我们的结果一次只处理一种困难。
对梯度为 $L$-Lipschitz 的函数 $f$（一个 $L$-光滑（$L$-smooth）函数），损失曲面处处位于一条曲率为 $L$ 的切抛物线之下：

$$
f(\mathbf{y}) \;\le\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \frac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2
\quad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$

在精确梯度与 $\eta = 1/L$ 下，这个二次上界给出
$\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$，无需任何凸性假设，其中 $f^\star$ 是 $f$ 的一个下界，而
$\Delta = f(\mathbf{x}_0) - f^\star$
（:numref:`sec_mdl-gradient-based-optimization`）。
在二次函数上带噪声梯度时，恒定步长停在一个噪声底上。
:citet:`Ghadimi.Lan.2013` 的定理把两种成分合在一起。
把每一步 SGD 建模为
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$，其中随机梯度满足

$$
\mathbb{E}\left[\mathbf{g}_k \mid \mathbf{x}_k\right] = \nabla f(\mathbf{x}_k),
\qquad
\mathbb{E}\left[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k\right] \;\le\; \sigma^2.
$$
:eqlabel:`eq_mdl-opt-sgd-oracle`

用文字说，随机梯度是无偏的，并且它的噪声功率被 $\sigma^2$ 一致地界住。
由 :eqref:`eq_mdl-opt-variance`，小批量梯度在
$\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$
下同时满足两条假设，只要那个上确界有限。
它对下面有界的 $\tanh$ 模型是有限的，尽管它对整个 $\mathbb{R}^d$ 上的最小二乘（least squares）是无穷的，那里梯度噪声随到极小化点的距离增长。

**命题（SGD 找到近似驻点）。** *设 $f$ 为
$L$-光滑且被 $f^\star$ 下界，令
$\Delta = f(\mathbf{x}_0) - f^\star$，并用满足 :eqref:`eq_mdl-opt-sgd-oracle` 的随机梯度以及恒定步长
$\eta \le 1/L$ 运行 SGD。则*

$$
\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right]
\;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2,
$$
:eqlabel:`eq_mdl-opt-ghadimi-lan`

*并且选择
$\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ 保证：对一个从 $\{0, \ldots, K-1\}$ 均匀抽取、且独立于这次运行的下标 $R$，*

$$
\mathbb{E}\left[\|\nabla f(\mathbf{x}_R)\|^2\right]
\;\le\; \frac{2L\Delta}{K} + 2\sigma\,\sqrt{\frac{2L\Delta}{K}}.
$$
:eqlabel:`eq_mdl-opt-ghadimi-lan-balanced`

**证明。** 把 $L$-光滑性上界应用到实际步
$\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$：

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta\, \nabla f(\mathbf{x}_k)^\top \mathbf{g}_k + \tfrac{L\eta^2}{2}\, \|\mathbf{g}_k\|^2.
$$

取给定 $\mathbf{x}_k$ 的条件期望同时做成两件事：无偏性把中间项变成
$-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$，而方差分解把二次项拆成信号加噪声，
$\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$。
收集各项得到

$$
\mathbb{E}\left[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\right]
\;\le\; f(\mathbf{x}_k) - \eta\left(1 - \tfrac{L\eta}{2}\right) \|\nabla f(\mathbf{x}_k)\|^2 + \tfrac{L\eta^2 \sigma^2}{2}.
$$

这就是标准的下降引理（descent lemma），每一步多一项方差惩罚
$\tfrac12 L\eta^2\sigma^2$。每当 $\eta \le 1/L$，我们有
$1 - \tfrac{L\eta}{2} \ge \tfrac12$。取全期望并对
$k = 0, \ldots, K-1$ 求和，损失望远镜相消到
$\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$；两边除以 $\eta K/2$ 得到 :eqref:`eq_mdl-opt-ghadimi-lan`。
左边恰好是均匀随机下标 $R$ 的 $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$。
最后，对平衡步长有两种情形。若
$\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$，则
:eqref:`eq_mdl-opt-ghadimi-lan` 中的两项相等，每一项给出
$\sigma\sqrt{2L\Delta/K}$。否则 $\eta = 1/L$ 且
$\sigma^2 < 2L\Delta/K$，因此这个界是
$2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$。两种情形都被 :eqref:`eq_mdl-opt-ghadimi-lan-balanced` 界住。$\blacksquare$

当 $\sigma = 0$ 时，第二项消失，我们恢复确定性速率 $2L\Delta/K$。
当存在噪声且预算大到
$K > 2L\Delta/\sigma^2$（从而 $\eta < 1/L$）时，噪声项占主导，并且只按 $K^{-1/2}$ 衰减。
例如取 $L = \Delta = \sigma = 1$ 与 $K = 10^4$，平衡步长是 $\eta \approx 0.014$，这个界读作
$2 \times 10^{-4} + 0.028$——噪声项比确定性项大 $140$ 倍。
还要注意，这个界控制的是*平方*梯度范数：把预算乘以 $100$，会把 $\mathbb{E}\|\nabla f\|^2$ 按因子 $10$ 降低，这意味着把梯度范数本身缩小因子 $10$ 需要 $10^4$ 倍那么多步。
若梯度估计器有偏，证明里会留下一个额外的内积（inner product），并加上一个永不随 $K$ 消失的常数底（练习
:exref:`ex_mdl-stochastic-gradient-methods-biased-estimators`）。

为什么定理返回一个*随机*迭代点 $\mathbf{x}_R$，而不是最好的那个？
在精确梯度下，我们在每一步都观察到 $\|\nabla f(\mathbf{x}_k)\|$，并且可以简单地挑出梯度最小的迭代点。
在随机梯度下，真实梯度范数对算法是隐藏的；
均匀随机地挑一个下标 $R$ 是一条可实现的规则，而
:eqref:`eq_mdl-opt-ghadimi-lan` 里的时间平均恰好就是它的期望平方梯度范数。

与凸情形相比，有两件事变了：我们给平方梯度范数定界，而不是损失间隙；并且我们在一个随机迭代点上求值，而不是在平均上。
没有凸性，小梯度是一阶方法（first-order method）所能认证的全部，因为驻点不必是全局极小化点。
与凸界一样，这个 $K^{-1/2}$ 速率对任何只接触满足
:eqref:`eq_mdl-opt-sgd-oracle` 的随机梯度的方法，都是最坏情形最优的 :cite:`Arjevani.Carmon.Duchi.ea.2023`。

### 单个 $\tanh$ 神经元上的速率（The Rate on a Single $\tanh$ Neuron）

因为命题是一个上界，实验不能证明速率是紧的；它只能检查真实运行相对于 $K^{-1/2}$ 天花板表现如何。
下面，我们在一个小型非凸问题上同时测量随机迭代点量与最佳迭代点——用最小二乘把单个 $\tanh$ 神经元（neuron）拟合到五维里 $n = 64$ 个带噪声样本：

$$
f(\mathbf{x}) = \frac1n \sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top \mathbf{x}) - y_i\big)^2 .
$$

每一个分量都光滑且有界，但没有一个是凸的，因为 $\tanh$ 对大的自变量饱和进平坦的平台。
下面的单元创建数据，并定义一个向量化辅助函数，对一批参数向量计算精确的完整梯度，`X` 的每一行一个。

```{.python .input #mdl-stochastic-gradient-methods-the-measured-slope-1}
n_nc, d_nc = 64, 5                                # a small nonconvex problem
A_nc = rng.normal(size=(n_nc, d_nc))
y_nc = np.tanh(A_nc @ rng.normal(size=d_nc)) + 0.5 * rng.normal(size=n_nc)

def full_grad(X, A, y):
    """Exact gradient of mean_i (tanh(a_i^T x) - y_i)^2 at each row x of X."""
    t = np.tanh(X @ A.T)                          # (runs, n)
    return 2 * ((t - y) * (1 - t**2)) @ A / len(y)
```

我们对预算 $K \in \{125, 500, 2000, 8000\}$ 运行单样本 SGD，使用定理的缩放 $\eta = 0.5/\sqrt{K}$，把 $20$ 次独立运行作为 `X` 的行并行执行。
对每一个预算，该单元同时记录整次运行上 $\|\nabla f(\mathbf{x}_k)\|^2$ 的平均（随机迭代点度量）及其最小值（最佳迭代点），印出它们对 $K$ 的对数–对数斜率，并把随机迭代点曲线画在参考斜率 $-1/2$ 旁边。

```{.python .input #adaptive-stochastic-methods-ghadimi-lan}
runs, Ks, avg, best = 20, np.array([125, 500, 2000, 8000]), [], []
for K in Ks:
    eta = 0.5 / np.sqrt(K)                        # the theorem's eta ~ 1/sqrt(K)
    X = np.zeros((runs, d_nc))                    # one row per independent run
    total, low = np.zeros(runs), np.full(runs, np.inf)
    for k in range(K):
        g2 = (full_grad(X, A_nc, y_nc)**2).sum(axis=1)   # |grad f(x_k)|^2
        total, low = total + g2, np.minimum(low, g2)
        i = rng.integers(0, n_nc, size=runs)             # one example per run
        t = np.tanh((X * A_nc[i]).sum(axis=1))
        X -= eta * (2 * (t - y_nc[i]) * (1 - t**2))[:, None] * A_nc[i]
    avg.append(total.mean() / K), best.append(low.mean())

def slope(v):
    return np.polyfit(np.log(Ks), np.log(v), 1)[0]

for name, v in [('random iterate', avg), ('best iterate', best)]:
    print(f'{name:15s}' + ' '.join(f'{u:.1e}' for u in v) + f'   slope {slope(v):.2f}')
d2l.plot(Ks, [avg, avg[0] * (Ks / Ks[0])**-0.5], 'budget K', 'E |grad f(x_R)|^2',
         xscale='log', yscale='log', legend=['random iterate', 'slope -1/2'])
```

在预算增加 $64$ 倍的过程中，随机迭代点度量下降大约 $12$ 倍（各次运行通常在 $9$ 与 $16$ 之间），对应接近 $-0.6$ 的对数–对数斜率。
这比定理的 $-1/2$ 上界略陡，正如预期。
最佳迭代点下降得快得多——斜率大约 $-1$ 或更陡——但如上所述，只看到带噪声梯度的算法没有办法识别它。

## 方差缩减（Variance Reduction）
:label:`sec_mdl-variance-reduction`

### 控制变量（Control Variates）

衰减步长通过缩小 $\eta$ 来消除噪声底，但只是把进展放慢到代数速率。
当目标是对 $n$ 个样本的*有限*和（finite sum）时，还有第二种选择：消除梯度噪声本身。
在极小化点 $\mathbf{x}^\star$ 处，完整梯度消失，然而各个样本梯度 $\nabla f_i(\mathbf{x}^\star)$ 一般并不消失——那些非零的分量梯度，正是恒定步长不断注入的噪声。

有一个重要体制根本不需要补救。
若一个模型插值（interpolate）训练集（以零损失拟合每一个样本），则每一个 $\nabla f_i(\mathbf{x}^\star)$ 在极小化点处都消失，而强凸目标上的恒定步长 SGD 线性收敛，没有噪声底
（练习 :exref:`ex_mdl-stochastic-gradient-methods-interpolation`）。
大型神经网络常常插值它们的训练集，这有助于解释为什么恒定步长 SGD 在它们上面的表现，远好于加性噪声底所预言的。

当分量梯度在 $\mathbf{x}^\star$ 处并不消失时，我们必须直接抵消它们的方差。
一个标准的蒙特卡洛（Monte Carlo）技巧做到这一点：从带噪声的估计器 $\nabla f_i(\mathbf{x})$ 减去一个相关的随机变量，其精确均值我们已知，再把那个均值加回去。
这样一种校正称为**控制变量**（control variate）；我们在策略梯度（policy gradient）的基线（baseline）里会再次遇到它（:numref:`sec_baselines`）。
在有限和上，一个自然的控制变量是同一例样本在保存的快照 $\tilde{\mathbf{x}}$ 处求值的梯度 $\nabla f_i(\tilde{\mathbf{x}})$，它对全部 $i$ 的平均是完整梯度 $\nabla f(\tilde{\mathbf{x}})$，每次过一遍数据集计算一次。
这给出随机方差缩减梯度（stochastic variance-reduced gradient, SVRG）估计器 :cite:`Johnson.Zhang.2013`，

$$
\tilde{\mathbf{g}}_i(\mathbf{x})
= \nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_mdl-opt-svrg`

用文字说，SVRG 从快照处的精确完整梯度出发，并按单个样本的梯度在
$\tilde{\mathbf{x}}$ 与 $\mathbf{x}$ 之间改变了多少来调整它。
对均匀抽取的下标 $i$，估计器保持无偏，

$$
\mathbb{E}_i\big[\tilde{\mathbf{g}}_i(\mathbf{x})\big]
= \nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})
= \nabla f(\mathbf{x}),
$$

而它的方差随迭代点与快照收敛而缩到零。

**命题（SVRG 方差被到快照的距离界住）。**
*若每一个分量 $f_i$ 有 $L_i$-Lipschitz 梯度，且
$L_{\max} = \max_i L_i$，则对均匀抽取的下标 $i$，*

$$
\mathbb{E}_i\big\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\big\|^2
\;\le\; \mathbb{E}_i\big\|\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})\big\|^2
\;\le\; L_{\max}^2\, \|\mathbf{x} - \tilde{\mathbf{x}}\|^2 .
$$
:eqlabel:`eq_mdl-opt-svrg-variance`

**证明。** 左边是随机向量
$\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$ 的方差，其均值是
$\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$。
因为任何随机向量的方差至多是它的二阶矩，第一个不等式立刻得出。
把 $L_i$-Lipschitz 界应用到二阶矩的每一项，得到第二个不等式。$\blacksquare$

因为噪声功率被 $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$ 的一个倍数界住，当 $\mathbf{x}$ 与 $\tilde{\mathbf{x}}$ 都趋近 $\mathbf{x}^\star$ 时它自动消失，即便对恒定步长也去掉了噪声底。
直观上，在两个邻近点求值同一例样本，产生几乎共享同一份噪声的梯度；取它们的差抵消那份共享噪声，同时保留梯度里那一小份真正的变化。

### SVRG 与 SAGA（SVRG and SAGA）

为了让界 :eqref:`eq_mdl-opt-svrg-variance` 持续缩小，快照必须周期性地追上迭代点；然而每一步都重新计算完整梯度，会挫败随机优化的目的。
SVRG 通过按轮（epoch）运行来解决这一点。
在每一轮开始时，它把当前迭代点保存为快照 $\tilde{\mathbf{x}}$，并计算其完整梯度
$\nabla f(\tilde{\mathbf{x}})$。
然后它用新的随机下标执行 $m$ 次内部更新
$\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$，并把最终的内部迭代点设为下一个快照。
因此一轮花费 $n + 2m$ 次样本梯度求值。
:citet:`Johnson.Zhang.2013`（定理 1）证明：若每一个 $f_i$ 凸且有 $L_{\max}$-Lipschitz 梯度，$f$ 为 $\mu$-强凸，
$\eta < 1/(4L_{\max})$，并且 $m$ 大到使每轮收缩因子落到 $1$ 以下，则期望次优性
$\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ 随轮数几何衰减。
（定理选取一个随机内部迭代点作为下一个快照；我们的实现使用最后一个迭代点，实践中行为类似。）

我们在岭回归（ridge regression）上检验 SVRG，这是一个强凸有限和，
$f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$，
$n = 300$ 个样本，$d = 12$ 个参数。
它的精确极小化点求解正规方程（normal equations），并且每一个分量梯度是 $L_i$-Lipschitz 的，其中
$L_i = \|\mathbf{a}_i\|^2 + 0.1$。
下面的单元生成数据，定义分量梯度与完整梯度，并印出 $L_{\max}$ 以及理论步长上限 $1/(4L_{\max})$。

```{.python .input #mdl-stochastic-gradient-methods-svrg-and-saga-1}
n_r, d_r, reg_r = 300, 12, 0.1                    # ridge regression, a finite sum
A_r = rng.standard_normal((n_r, d_r))
y_r = A_r @ rng.standard_normal(d_r) + 0.5 * rng.standard_normal(n_r)
H_r = A_r.T @ A_r / n_r + reg_r * np.eye(d_r)     # Hessian of f
x_star_r = np.linalg.solve(H_r, A_r.T @ y_r / n_r)

def component_grad(x, i, A, y, reg):
    """Gradient of f_i(x) = (a_i^T x - y_i)^2 / 2 + reg |x|^2 / 2 (i: index or array)."""
    return A[i] * (A[i] @ x - y[i])[..., None] + reg * x

def full_grad_sum(x, A, y, reg):
    """Gradient of the finite sum f = mean_i f_i."""
    return A.T @ (A @ x - y) / len(y) + reg * x

def objective(x, A, y, reg):
    """The ridge objective f(x)."""
    return 0.5 * np.mean((A @ x - y)**2) + 0.5 * reg * x @ x

L_max = (A_r**2).sum(axis=1).max() + reg_r       # largest per-example smoothness
print(f'L_max = {L_max:.0f}, 1 / (4 L_max) = {1 / (4 * L_max):.4f}')
```

在数据的随机抽取上，$L_{\max}$ 通常在 $25$ 与 $40$ 之间，使定理的步长上限 $1/(4L_{\max})$ 大约落在 $0.006$ 与 $0.01$ 之间。

接下来，我们在同一恒定步长 $\eta = 0.02$（超过定理界的两倍）下，把 SVRG（$m = n$）与单样本 SGD 比较 $12$ 轮，每轮花费 $3n$ 次样本梯度求值。
我们还在 SGD 上检验先前的二次底公式：它的稳态（steady state）损失间隙应当等于海森矩阵特征向量上
$\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ 之和，其中 $\sigma_i^2$ 是 $\mathbf{x}^\star$ 处样本梯度沿特征向量 $i$ 的方差。

```{.python .input #mdl-adaptive-svrg}
eta, epochs = 0.02, 12
f_star_r = objective(x_star_r, A_r, y_r, reg_r)
snap, gaps_svrg = np.zeros(d_r), []
for _ in range(epochs):                           # n + 2n example gradients per epoch
    g_snap = full_grad_sum(snap, A_r, y_r, reg_r)
    x = snap.copy()
    for i in rng.integers(0, n_r, size=n_r):
        x -= eta * (component_grad(x, i, A_r, y_r, reg_r)
                    - component_grad(snap, i, A_r, y_r, reg_r) + g_snap)
    snap = x
    gaps_svrg.append(objective(snap, A_r, y_r, reg_r) - f_star_r)
x, gaps_sgd = np.zeros(d_r), []
for _ in range(epochs):
    for i in rng.integers(0, n_r, size=3 * n_r):  # the same 3n budget per epoch
        x -= eta * component_grad(x, i, A_r, y_r, reg_r)
    gaps_sgd.append(objective(x, A_r, y_r, reg_r) - f_star_r)
G_r = component_grad(x_star_r, np.arange(n_r), A_r, y_r, reg_r)  # noise at x*
ev, Q = np.linalg.eigh(H_r)                       # Hessian eigenvalues, eigenvectors
s2 = ((G_r @ Q)**2).mean(axis=0)                  # noise variance per eigenvector
floor = (eta * s2 / (2 * (2 - eta * ev))).sum()   # the loss floors add
print(f'SGD: predicted floor {floor:.1e}, mean gap in epochs 4-12 '
      f'{np.mean(gaps_sgd[3:]):.1e}')
print('SVRG: gap after epochs 1, 4, 12: '
      + ', '.join(f'{gaps_svrg[e - 1]:.0e}' for e in (1, 4, 12)))
d2l.plot(np.arange(1, epochs + 1), [gaps_sgd, gaps_svrg], 'epoch (3n gradients)',
         'f(x) - f*', yscale='log', legend=['SGD', 'SVRG'])
```

SGD 起初迅速下降，然后在几倍 $10^{-2}$ 处形成平台，正好是我们的底公式所预言的位置。
在各次运行中，测得的平台落在大约比预言低 $10\%$ 到高 $40\%$ 之间——略高比略低更常见，因为公式只在 $\mathbf{x}^\star$ 处求值梯度方差，而样本梯度在离开极小化点时散得略开一些。
SVRG 起步落后，结束时远远领先。
在它的第一轮之后（那一轮只走 $n$ 次锚定在起点的内部步），它的间隙仍超过 SGD 的。
然而从第 $2$ 轮起，它大约每轮按因子八缩小（各次运行在五与十三之间），到第 $12$ 轮达到 $10^{-13}$ 到 $10^{-8}$。
值得注意的是，它在超过定理极限两倍多的步长上达到这种线性收敛（linear convergence），表明理论步长条件是充分的，而不是必要的。
记住这场胜利背后的三条假设：有限和、对它的多遍扫描，以及线性速率所需的强凸性。
在流式数据（streaming data）上，每一例样本只见一次，没有可供做快照的有限和。

**SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014` 完全避开周期性的完整扫描，办法是用一张表
$\mathbf{t}_1, \ldots, \mathbf{t}_n$ 取代快照，存放每一例样本最近一次求值的梯度。
每一步它形成估计器
$\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$，然后用 $\nabla f_i(\mathbf{x})$ 覆盖 $\mathbf{t}_i$。
SAGA 每一步只计算一个新的样本梯度，代价是存储 $n \times d$ 个数（对广义线性模型（generalized linear models）只需每例一个标量；见练习
:exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`）。

不幸的是，在深度神经网络上，SVRG 与 SAGA 都没有交出一致的增益：当损失地形迅速移动，或数据增广（data augmentation）在每一遍都扰动每一例样本时，控制变量很快过期。
与此同时，第二种限制自从病态山谷以来一直伴随着我们：本节每一种方法都对所有坐标施加单独一个全局步长，迫使我们贯穿例子的最刚方向把 $\eta$ 封顶在 $2/1000$。
在下一节，我们通过让每一个坐标从它观察到的梯度自适应自己的步长，去掉那个瓶颈。

## 小结

大小为 $b$ 的小批量梯度是 $\nabla f$ 的无偏估计器，其噪声功率是 $\operatorname{tr}\boldsymbol{\Sigma}/b$。
在二次函数上，固定步长 $\eta$ 把每一个坐标的二阶矩按速率 $(1 - \eta\lambda)^2$ 几何地驱向噪声底
$\eta\sigma^2/(\lambda(2 - \eta\lambda))$，而逐坐标损失底
$\eta\sigma^2/(2(2 - \eta\lambda))$ 在各维上相加。
因为底随 $\eta$ 线性增长，而暂态在更大的 $\eta$ 下收缩得更快，没有恒定步长能到达极小化点，本节每一种技术都在管理这一权衡。
Robbins–Monro 调度去掉这个底，其中
$\eta_k = c/k$ 只在 $c > 1/(2\mu)$ 时达到 $O(1/k)$。
在固定的 $K$ 步预算上，恒定步长 $\eta \propto 1/\sqrt{K}$ 对凸损失上的平均迭代点保证
$DG/\sqrt{K}$，并对光滑非凸损失上随机迭代点处的期望平方梯度保证
$O(\sigma\sqrt{L\Delta/K})$。
最后，在有限和上，SVRG 控制变量保持无偏，方差至多为
$L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$，从而允许固定步长在强凸问题上线性收敛。

## 练习

1. [code] **噪声尺度与临界批量大小。** ● 一步小批量把损失降低多少，增益如何依赖于 $b$？记
   $\mathbf{g} = \nabla f(\mathbf{x})$ 与 $\mathbf{H} = \nabla^2 f(\mathbf{x})$，
   并用 :eqref:`eq_mdl-opt-minibatch` 的步
   $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$ 之后的损失，在 $\mathbf{x}$ 处用其二阶泰勒展开（Taylor expansion）来近似。
   分析跟随 :citet:`McCandlish.Kaplan.Amodei.ea.2018`。
    1. 用 :eqref:`eq_mdl-opt-variance` 的证明中确立的 $\hat{\mathbf{g}}_b$ 的协方差 $\boldsymbol{\Sigma}/b$，证明该步之后的期望损失被
       $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$
       极小化，期望改进为 $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$，其中

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. :citet:`Goyal.Dollar.Girshick.ea.2017` 的线性缩放规则（linear scaling rule）把 $\eta$ 乘以与 $b$ 相同的因子。
       对哪些批量大小，这条规则从 $\eta_{\textrm{opt}}(b)$ 得出？一旦 $b \gg B_{\textrm{noise}}$，更大的批量每一步还得到什么？
    1. 对与单位矩阵成正比的 $\mathbf{H}$，$B_{\textrm{noise}}$
       归结为 $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$，
       即正文的梯度噪声尺度 $b_{\textrm{noise}}$。对本节的逻辑回归问题，在 $\mathbf{x} = \mathbf{0}$ 处以及用 $\eta = 0.5$ 走 $5$、$10$ 与 $20$ 步全梯度之后，用 `example_grads` 与海森矩阵
       $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$
       （其中 $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$）计算
       $B_{\textrm{simple}}$ 与 $B_{\textrm{noise}}$。当迭代点接近最优时，噪声尺度如何变化？把
       $B_{\textrm{noise}}$ 当作分隔 (b) 中两个体制的临界批量大小（critical batch size）。一次训练运行中批量大小应当如何变化？
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

1. [code] **$1/k$ 调度中的常数。** ●● 正文按主导阶找到了 :eqref:`eq_mdl-opt-one-over-k-constant` 的常数 $A$。
   本练习把它做成严格的，并把它带到贯穿例子上。
    1. 令 $t = k + k_0$，并假定对一切 $k \ge 0$ 有
       $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$，其中 $a > 1$、
       $q > 0$、$u_k \ge 0$ 且 $k_0 \ge a$。用归纳法证明
       $u_k \le \nu/(k + k_0)$，其中 $\nu = \max\{q/(a - 1),\ k_0 u_0\}$。
       （提示：$1 - a/t \ge 0$，并且 $1/t - 1/t^2 \le 1/(t + 1)$。）
    1. 把引理应用到递推
       $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$。证明对 $t \ge k_0$ 有
       $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$，从而任何 $2c\mu > 1$ 在 $k_0$ 足够大时给出 $e_k = O(1/k)$。
       识别 $a$ 与 $q$，并证明当 $k_0 \to \infty$ 时 $q/(a - 1) \to A$。
    1. 对 $2c\mu < 1$，从乘积
       $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ 以及展开的噪声和，证明 $e_k = \Theta(k^{-2c\mu})$。
    1. 用 $\mu = \sigma = 1$、$k_0 = 10$ 与 $e_0 = 1$，对 $c \in \{0.1, 0.25, 0.5, 1, 2\}$ 把递推迭代到 $k = 10^6$。报告
       $k = 10^5$ 与 $10^6$ 之间的对数–对数斜率，以及 $10^6$ 处 $k\, e_k$ 的值。哪一种代价更大：常数取 $A$ 的极小化点的两倍，还是它的一半？
    1. 在贯穿例子 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，每个坐标单位噪声，第一步的稳定性迫使
       $c/k_0 < 2/1000$。取 $c = 1/\mu = 1$、$k_0 = 1000$、
       $\mathbf{x}_0 = (1, 1)$ 与 $K = 10^4$。用两坐标递推计算期望损失（大约是 $4.2 \times 10^{-3}$），并与恒定步长 $\eta = 10^{-3}$（$7.5 \times 10^{-4}$）以及从同一 $\eta_0$ 出发的余弦衰减（$1.0 \times 10^{-4}$）比较。
       $1/k$ 衰减饿着哪一个坐标，为什么条件数在 $k_0$ 里重新出现？
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

1. [code] **SVRG 内循环与 SAGA。** 使用本节的岭数据以及函数
   `component_grad`、`full_grad_sum` 与 `objective`，预算为 $36n = 10{,}800$ 次样本梯度求值，这是 SVRG 单元所报告的 $12$ 轮背后的预算。
   用每一次运行把间隙降到 $10^{-10}$ 以下所需的求值次数来度量它，每轮检查一次。
    1. 让内循环跑 $m$ 步，从而一轮花费 $n + 2m$ 次求值，并在
       $\eta \in \{0.01, 0.02\}$ 下变动 $m \in \{10, 30, 75, 300, 1200\}$。
       每一个步长下哪一个 $m$ 最好？
       解释在摊销快照梯度与让控制变量过期之间的权衡，以及为什么最好的 $m$ 随 $\eta$ 移动。
    1. 实现 SAGA：保留一张存放每一例样本最近梯度的表，在 $\mathbf{x}_0$ 处用 $n$ 次求值填满，并用
       $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$
       作为估计器，其中 $\mathbf{t}_i$ 是样本 $i$ 的表项。
       在两个步长上把 SAGA 与最好的 SVRG 运行比较。这张表对这个问题存放多少个数，若你每例只存储标量 $\mathbf{a}_i^\top\mathbf{x} - y_i$，又需要多少个？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

1. **有偏梯度估计器。** ● 保留 :eqref:`eq_mdl-opt-sgd-oracle` 的方差界，现在围绕条件均值来度量，但把无偏性换成
   $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$，
   其中 $\|\boldsymbol{\delta}_k\| \le \delta$。
    1. 对 $\eta \le 1/L$ 重做 :eqref:`eq_mdl-opt-ghadimi-lan` 的证明，并证明

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       在展开项
       $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$
       之前，对它使用 $L\eta \le 1$。
    1. 证明项 $\delta^2$ 不能去掉：给出一个一维 $f$ 与一个恒定偏差，使得 $\sigma = 0$ 的 SGD 收敛到 $|f'|^2 = \delta^2$ 的一点。
    1. 均匀无放回抽取的单独一个小批量，仍然是完整梯度的无偏估计器。下列估计器中哪些在这个意义上是有偏的：随机重排的一步处的样本梯度（:numref:`sec_sgd`），它以新的随机顺序每轮访问每一例样本一次；裁剪（clip）到固定最大范数的随机梯度；在 $\tau$ 步之前的迭代点处求值的梯度，如同异步训练（asynchronous training）？
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

1. [code] **迭代点平均（iterate averaging）。** ● :citet:`Polyak.Juditsky.1992` 表明，对缓慢衰减或恒定步长运行的迭代点做平均，达到最好可能的常数。
   考虑带恒定步长 $\eta \in (0, 2/\lambda)$、从其平稳分布出发的标量模型。
    1. 证明 $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$。
    1. 证明平均 $\bar{x}_K = \frac1K \sum_{k<K} x_k$ 有
       $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$，
       并且对每一个这样的 $\eta$ 有 $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$：到主导阶，平均迭代点不依赖于步长。
    1. 用 $K = 2000$ 以及 $\eta = 0.3$ 与 $\eta = 0.1$ 下的 $4{,}000$ 次运行做模拟检查，取 $\lambda = \sigma = 1$。你应当在两种情形下都发现
       $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$，对照末迭代点底 $0.18$ 与 $0.053$。
    1. 若改为从 $x_0 = 3$ 出发，平均会记住暂态。证明它对 $\mathbb{E}[\bar{x}_K^2]$ 的贡献大约是
       $(x_0/(\eta\lambda K))^2$，并判断何时只平均运行的后一半更好。
    1. 与最好的 $1/k$ 调度比较，其常数是
       $A = \sigma^2/\mu^2$。通向速率 $\sigma^2/(\mu^2 K)$ 的两条路各自需要什么？
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

1. [code] **插值与线性收敛。** ●● 假定每一个 $f_i$ 凸且有 $L_i$-Lipschitz 梯度，$f$ 为 $\mu$-强凸，并且每一个 $f_i$ 在同一点 $\mathbf{x}^\star$ 处被极小化，如同一个模型精确拟合每一个训练样本。
   分析跟随 :citet:`Vaswani.Bach.Schmidt.2019`。
    1. 证明 $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$。
       （提示：在 $\mathbf{x}^\star$ 处被极小化的凸 $L$-光滑 $h$ 满足
       $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$。）
    1. 由此推出，带恒定 $\eta \le 1/L_{\max}$ 的单样本 SGD 满足
       $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$：
       没有底的线性收敛。在这种情形下
       $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ 是什么？
    1. 在最小二乘上检查它，取 $n = 50$ 个样本与 $d = 100$ 个参数、$\eta = 1/L_{\max}$ 与 $\mathbf{x}_0 = \mathbf{0}$。
       迭代点留在 $\mathbf{A}$ 的行空间（row space）里，那里 $f$ 强凸，因此 (b) 在那里适用。
       证明间隙在一致标签下线性下降，在被标准差 $0.5$ 的噪声污染的标签下也线性下降，并解释为什么噪声在这里无关紧要。
    1. 用 $n = 200$ 与 $d = 100$ 重复。现在带噪声的标签把底带回来。为什么？
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

[讨论](https://d2l.discourse.group/t/36859)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.4]{.kicker}

随机梯度方法<br>**小批量方差 · 平稳噪声底 · Robbins–Monro 衰减 · 固定预算速率 · 方差缩减**
:::
:::

::: {.slide title="为什么小批量噪声改变优化问题（Why Minibatch Noise Changes the Optimization Question）"}
[动机]{.kicker}

在 $n = 10^9$ 个样本上训练一个基础模型（foundation model），从不求值精确梯度 $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$：

::: {.cols}
::: {.col}
- **精确梯度的代价：** 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上达到六位精度需要 $\approx 7{,}000$ 步全批量——需要 $7 \times 10^{12}$ 次样本求值。
- **小批量捷径：** 对大小为 $b = 256$ 的随机小批量 $\mathcal{B}$ 取平均，每一步大约便宜 $4 \times 10^6$ 倍，并且平均而言指向正确方向。
:::

::: {.col}
- **梯度噪声的代价：** 在 $f(x) = \tfrac12 x^2$ 上，带单位方差梯度噪声与恒定步长 $\eta = 0.1$，迭代点永不收敛到 $x^\star = 0$。
- 相反，它的均方安定到 $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$，永远在离最小值距离 $\approx 0.23$ 处游荡。
:::
:::

::: {.d2l-note}
梯度噪声把中心问题从优化器需要*多少步*，改成给定步长与预算能*靠近最小值到什么程度*。
:::
:::

::: {.slide title="小批量梯度与 $1/b$ 方差定律（Minibatch Gradients and the 1/b Variance Law）"}
[小批量统计]{.kicker}

::: {.cols .vc}
::: {.col}
对 $b$ 个独立的样本梯度，逐样本协方差为 $\boldsymbol{\Sigma}$，小批量平均 $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ 无偏，方差为：

$$\mathbb{E}\big[\|\hat{\mathbf{g}}_b(\mathbf{x}) - \nabla f(\mathbf{x})\|^2\big] = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$$

- **平方根幅度定律：** 均方根噪声幅度按 $1/\sqrt{b}$ 下降，因此把噪声砍 $10\times$ 需要大 $100\times$ 的批量。
- **梯度噪声尺度：** 信号与噪声在 $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$ 处功率相等。
:::

::: {.col .fig}
@fig:ch35-opt-minibatch-variance-law
:::
:::
:::

::: {.slide title="$1/b$ 噪声定律的经验核验（Empirical Verification of the 1/b Noise Law）"}
[小批量统计]{.kicker}

在 $\ell_2$ 正则化的逻辑回归（$n = 200$ 个样本，$d = 5$ 个特征）上、于 $\mathbf{x} = \mathbf{0}$ 处求值，单样本噪声功率是 $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$，而每一种大小 $10{,}000$ 个随机小批量在所有尺度上都与 $\operatorname{tr}\boldsymbol{\Sigma}/b$ 相符：

@!gradient-based-optimization-sgd-variance

::: {.d2l-note}
无放回抽样（标准的按轮打乱）把这份方差乘以有限总体（finite-population）因子 $(n - b)/(n - 1)$，每当 $b \ll n$ 时它几乎是 $1$。
:::
:::

::: {.slide title="梯度噪声下的精确二阶矩递推（Exact Second-Moment Recursion Under Gradient Noise）"}
[噪声底]{.kicker}

::: {.cols .vc}
::: {.col}
在标量模态 $f(x) = \tfrac12\lambda x^2$ 上，带噪声梯度 $g_k = \lambda x_k + \xi_k$（$\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$），二阶矩 $e_k = \mathbb{E}[x_k^2]$ 服从（$\rho = 1 - \eta\lambda$）：

$$e_{k+1} = \rho^2\,e_k + \eta^2\sigma^2$$

- **正交噪声注入：** 交叉项 $\mathbb{E}[x_k\xi_k] = 0$ 由迭代期望消失。
- **物理平衡：** 每一步把已有方差按 $\rho^2$ 收缩，同时注入新的噪声功率 $\eta^2\sigma^2$。
:::

::: {.col .fig}
@fig:ch35-opt-second-moment-balance
:::
:::
:::

::: {.slide title="闭式轨迹与平稳噪声球（Closed-Form Trajectory and the Stationary Noise Ball）"}
[噪声底]{.kicker}

::: {.cols .vc}
::: {.col}
当 $0 < \eta < 2/\lambda$（$|\rho| < 1$）时，线性递推 $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ 有唯一的平稳不动点 $V = \rho^2 V + \eta^2\sigma^2$：

$$e_k = V + \rho^{2k}(e_0 - V)$$

- **平稳噪声底：**
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$
- **两阶段动力学：** 确定性暂态 $\rho^{2k}(e_0 - V)$ 按几何方式衰减，进入均方根半径 $\sqrt{V} \propto \sqrt{\eta}$ 的平稳**噪声球**。
:::

::: {.col .fig}
@fig:mdl-opt-sgd-noise-ball
:::
:::
:::

::: {.slide title="可加的损失底与线性批量大小缩放（Additive Loss Floors and Linear Batch-Size Scaling）"}
[噪声底]{.kicker}

在深度学习（deep learning）里我们关心的是期望次优性间隙 $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$，而不是参数距离：

- **损失底中的曲率抵消：** 对标量模态 $f(x) = \tfrac12\lambda x^2$，把 $V$ 乘以 $\tfrac12\lambda$，在小步长体制（$\eta\lambda \ll 1$）下抵消 $\lambda$：
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  更平坦的方向让迭代点游荡得更远（$\propto 1/\lambda$），恰好按平坦性从损失里折掉的那个因子（$\propto \lambda$）。
- **对 $d$ 个特征模态求和：** 在 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，小批量协方差为 $\boldsymbol{\Sigma}/b$，模态方差加起来 $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$，给出总的期望损失底：
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$
- **线性缩放规则：** 因为底只通过 $\eta/b$ 依赖于 $(\eta, b)$，把批量大小 $b$ 加倍并把学习率 $\eta$ 减半，会按完全相同的因子降低噪声底。
:::

::: {.slide title="$\kappa = 1000$ 山谷上的速度对精度（Speed vs. Accuracy on the κ = 1000 Valley）"}
[贯穿基准]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上，取 $\eta = 1/L = 10^{-3}$ 与单位噪声（$\sigma_1^2 = \sigma_2^2 = 1$）：

- **平坦模态（$\lambda_1 = 1$）：** 按 $\rho_1 = 0.999$ 收缩，需要 $\approx 3{,}450$ 步才把它的暂态衰减到底 $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$（$33\%$）。
- **陡峭模态（$\lambda_2 = 1000$）：** $1$ 步收缩（$\rho_2 = 0$），但因为 $2 - \eta\lambda_2 = 1$，它贡献 $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$（总损失底 $7.5 \times 10^{-4}$ 的 $67\%$）。
:::

::: {.col .fig .big}
@fig:ch35-opt-valley-noise-penalty
:::
:::
:::

::: {.slide title="突破这个底：Robbins–Monro 条件（Breaking the Floor: The Robbins–Monro Conditions）"}
[步长衰减]{.kicker}

::: {.cols .vc}
::: {.col}
要突破恒定步长的噪声底，衰减调度 $\eta_k \to 0$ 必须平衡两个级数：

$$\sum_{k=1}^\infty \eta_k = \infty, \qquad \sum_{k=1}^\infty \eta_k^2 < \infty$$

- **无穷可达（$\sum \eta_k = \infty$）：** 保证迭代点可以从 $\mathbf{x}_0$ 走出任意远，到达 $\mathbf{x}^\star$。
- **有限累积噪声（$\sum \eta_k^2 < \infty$）：** 保证总注入方差 $\sigma^2\sum \eta_k^2$ 保持有限（由 $\eta_k = c/(k + k_0)$ 满足）。
:::

::: {.col .fig}
@fig:ch35-opt-robbins-monro-balance
:::
:::
:::

::: {.slide title="逻辑回归上的固定步长对 $1/k$ 衰减（Fixed Steps vs. 1/k Decay on Logistic Regression）"}
[步长衰减]{.kicker}

在我们的 $\ell_2$ 正则化逻辑回归基准（$n = 200, d = 5, b = 8$）上，把恒定步长 $\eta = 0.8$ 与 $\eta = 0.4$ 对照衰减调度 $\eta_k = 0.8 / (1 + k/100)$：

@!gradient-based-optimization-sgd-schedule

- 把恒定步长从 $0.8$ 减半到 $0.4$，把渐近损失平台砍半（在非二次目标上确认 $V \propto \eta$），而 $1/k$ 调度降到低 $20\times$–$90\times$，并继续下降。
:::

::: {.slide title="为什么 $c/k$ 调度里的常数 $c$ 至关重要（Why the Constant c in a c/k Schedule Is Critical）"}
[步长衰减]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\eta_k = c/t$（$t = k + k_0$）代入二阶矩递推给出：

$$e_{k+1} = \left(1 - \frac{c\mu}{t}\right)^{\!2} e_k + \frac{c^2\sigma^2}{t^2}$$

- **临界阈值（$2c\mu > 1$）：** 匹配 $e_k \approx A/t$ 得到 $A = \frac{c^2\sigma^2}{2c\mu - 1}$，在 $c^\star = 1/\mu$ 处极小（$e_k \approx \frac{\sigma^2}{\mu^2 k}$）。
- **灾难性放慢（$2c\mu < 1$）：** 步长缩小得比迭代点收缩更快，把速率降到 $\Theta(k^{-2c\mu})$。
:::

::: {.col .fig}
@fig:ch35-opt-one-over-k-threshold
:::
:::
:::

::: {.slide title="$1/k$ 调度的敏感性与条件数（Sensitivity of 1/k Schedules and Condition Number）"}
[步长衰减]{.kicker}

阈值 $2c\mu > 1$ 解释了为什么原始 $1/k$ 衰减在深度学习里很脆弱，以及为什么现代流水线更偏好更慢的衰减调度或迭代点平均：

- **最优常数 $c^\star = 1/\mu$：** 对 $c > \frac{1}{2\mu}$ 极小化 $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ 选出 $c^\star = \frac{1}{\mu}$，达到极小极大速率 $e_k \approx \frac{\sigma^2}{\mu^2 k}$。
- **不对称敏感性：** 把 $c$ 选大两倍（$c = 2/\mu$）只把 $A$ 抬高 $33\%$（$A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$），而把 $c$ 选小四倍（$c = 1/(4\mu)$）把指数从 $O(k^{-1})$ 毁掉到 $O(k^{-1/2})$。
- **病态条件经由 $k_0$ 重新进入：** 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，为平坦模态取 $c = 1/\mu = 1$，同时为刚性模态保持 $\eta_0 = c/k_0 < 2/L = 2/1000$，迫使 $k_0 > 500$，饿着平坦模态的早期进展。
:::

::: {.slide title="现代调度形状：余弦与 WSD（Modern Schedule Shapes: Cosine and WSD）"}
[实用调度]{.kicker}

::: {.cols .vc}
::: {.col}
在从基础学习率 $\eta_0$ 出发、固定训练地平线为 $K$ 步时，现代预训练偏好早期保持较大、并在 $k = K$ 处平滑衰减到零的调度：

- **余弦衰减：**
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$
- **预热–平稳–衰减（WSD）：** 在预算的 $80\%$ 保持 $\eta_0$ 恒定，然后在最后 $20\%$ 线性衰减，使平台上的检查点可以分支到任意地平线 $K$。
:::

::: {.col .fig}
@fig:mdl-opt-schedule-zoo
:::
:::
:::

::: {.slide title="经由精确递推给调度形状排名（Ranking Schedule Shapes via the Exact Recursion）"}
[实用调度]{.kicker}

因为 $e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ 对任何随时间变化的序列 $\eta_k$ 都逐步成立，我们可以在 $K = 2000$ 步上、以零抽样噪声计算精确期望损失曲线 $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$：

@!adaptive-stochastic-methods-schedules

- WSD 在前 $1{,}600$ 步坐在恒定步长底（$0.0882$）上，然后在其 $400$ 步线性冷却期间下降 $14.4\times$；余弦与 $c/(k+k_0)$ 连续衰减，到达 $\approx 1.8 \times 10^{-3}$。
:::

::: {.slide title="固定计算预算：暂态对噪声平衡（Fixed Compute Budgets: Transient vs. Noise Balance）"}
[固定预算速率]{.kicker}

::: {.cols .vc}
::: {.col}
当计算预算 $K$ 事先固定且 $\mu = 0$（没有强凸性）时，怎样的恒定学习率 $\eta$ 极小化最终误差？

- **普适的两项界结构：**
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$
- **最优预算缩放：** 令两个竞争项相等，总是选出 $\eta^\star \propto 1/\sqrt{K}$，给出整体收敛速率 $O(1/\sqrt{K})$。
:::

::: {.col .fig}
@fig:mdl-opt-budget-tradeoff
:::
:::
:::

::: {.slide title="证明凸 SGD 的 $O(1/\sqrt{K})$ 速率（Proving the O(1/√K) Rate for Convex SGD）"}
[凸预算证明]{.kicker}

::: {.cols .vc}
::: {.col}
对凸 $f$，满足 $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ 与 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$，对距离展开做望远镜求和，并对 $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ 应用 Jensen，给出：

$$\mathbb{E}\big[f(\bar{\mathbf{x}}_K)\big] - f^\star \le \frac{D^2}{2\eta K} + \frac{\eta G^2}{2}$$

- **极小极大预算步长：** 令 $\eta^\star = \frac{D}{G\sqrt{K}}$ 使两项相等，并达到 $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$，无需光滑性。
:::

::: {.col .fig}
@fig:ch35-opt-convex-sgd-telescoping
:::
:::
:::

::: {.slide title="非凸 SGD：Ghadimi–Lan 平稳性界（Nonconvex SGD: The Ghadimi–Lan Stationarity Bound）"}
[非凸预算证明]{.kicker}

对非凸神经网络，假定 $f$ 为 $L$-光滑，且 $\Delta = f(\mathbf{x}_0) - f^\star$，并且随机梯度满足 $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$ 与 $\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$：

- **第 1 步：随机下降引理：** 把 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ 代入 $L$-光滑性二次天花板，并使用 $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$：
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$
- **第 2 步：对 $\eta \le 1/L$ 做望远镜求和（从而 $1 - L\eta/2 \ge \tfrac12$）：** 对 $k = 0, \ldots, K-1$ 求和并除以 $\eta K / 2$，给平均平方梯度范数定界：
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$
:::

::: {.slide title="最优非凸步长与样本复杂度（Optimal Nonconvex Step and Sample Complexity）"}
[非凸预算证明]{.kicker}

::: {.cols .vc}
::: {.col}
返回一个均匀抽取的迭代点 $\mathbf{x}_R$（$R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$），取 $\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$，认证：

$$\mathbb{E}\big[\|\nabla f(\mathbf{x}_R)\|^2\big] \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$$

- **为什么随机停止？** SGD 无法观察精确的 $\|\nabla f(\mathbf{x}_k)\|$ 来挑选最佳迭代点，因此对 $R$ 抽样把平均变成期望。
- **$O(1/\epsilon^4)$ 样本复杂度（sample complexity）：** 把 $\mathbb{E}\|\nabla f\|^2$ 砍 $100\times$（从而均方根梯度下降 $10\times$）需要多 $10^4\times$ 步。
:::

::: {.col .fig}
@fig:ch35-opt-ghadimi-lan-random-stop
:::
:::
:::

::: {.slide title="在 $\tanh$ 神经元上测量非凸速率（Measuring the Nonconvex Rate on a tanh Neuron）"}
[经验核验]{.kicker}

用 $\eta = 0.5/\sqrt{K}$，在预算 $K \in \{125, 500, 2000, 8000\}$ 上训练一个非凸单神经元回归模型 $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$（$n = 64, d = 5$），跟踪理论 $K^{-1/2}$ 定律：

@!adaptive-stochastic-methods-ghadimi-lan

- 随机迭代点度量 $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$ 以对数–对数斜率 $\approx -0.60$ 衰减，密切跟踪最坏情形 $-0.50$ 保证。
:::

::: {.slide title="有限和目标与插值对噪声（Finite-Sum Objectives and Interpolation vs. Noise）"}
[方差缩减]{.kicker}

为什么恒定步长 SGD 停在一个噪声底上？在全局极小化点 $\mathbf{x}^\star$ 处，平均梯度消失（$\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$），但各个样本梯度 $\nabla f_i(\mathbf{x}^\star)$ 一般并不消失：

- **插值体制（对一切 $i$ 有 $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$）：** 当过参数化（overparameterized）网络以零损失拟合每一个训练样本时，每一个分量梯度在 $\mathbf{x}^\star$ 处都消失。噪声方差 $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ 在最优点自动消失，而恒定步长 SGD 线性收敛，没有噪声底。
- **非插值有限和（$\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$）：** 当各个样本在 $\mathbf{x}^\star$ 处意见不一，我们可以用蒙特卡洛**控制变量**抵消它们持续的方差——减去一个相关梯度，其对 $n$ 个样本的精确均值已知。
:::

::: {.slide title="SVRG：快照控制变量缩小方差（SVRG: Snapshot Control Variates Shrink Variance）"}
[方差缩减]{.kicker}

::: {.cols .vc}
::: {.col}
**SVRG** 周期性地保存快照 $\tilde{\mathbf{x}}$ 及其精确完整梯度 $\nabla f(\tilde{\mathbf{x}})$，并形成无偏的控制变量估计器：

$$\tilde{\mathbf{g}}_i(\mathbf{x}) = \nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$$

- **消失的方差：** 由每一个 $f_i$ 的 $L_{\max}$-光滑性，$\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$。
- **固定 $\eta$ 下的线性收敛：** 当 $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$ 时，梯度噪声消失，而无需衰减 $\eta$。
:::

::: {.col .fig}
@fig:ch35-opt-svrg-control-variate
:::
:::
:::

::: {.slide title="岭回归上的 SVRG 对 SGD（SVRG vs. SGD on Ridge Regression）"}
[方差缩减]{.kicker}

在岭回归（$n = 300, d = 12$）上，以同一恒定步长 $\eta = 0.02$ 以及每轮 $3n$ 次样本梯度的同一预算，比较单样本 SGD 与 SVRG：

@!mdl-adaptive-svrg

- **SGD** 永久停在精确的理论噪声底 $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$，而 **SVRG** 每轮按几何方式收缩 $\sim 8\times$，直到机器精度（machine precision）（$10^{-11}$）。
:::

::: {.slide title="概念检查：噪声底、调度与预算（Concept Check: Noise Floors, Schedules, and Budgets）"}
[概念检查]{.kicker}

检验你对随机梯度动力学的理解：

1. 在 $\lambda = \sigma = 1$ 的标量二次函数上，$\eta = 0.3$ 处的期望损失底是什么？若我们同时把 $\eta$ 减半到 $0.15$ 并把批量大小 $b$ 加倍，这个底按什么因子下降？
2. 假定一个强凸目标的最小曲率为 $\mu = 0.25$。调度 $\eta_k = c/(k + k_0)$ 要达到 $O(1/k)$ 速率，$c$ 必须满足什么条件，哪一种 $c$ 的选择极小化渐近常数？
3. 对 $L = \Delta = \sigma = 1$、预算 $K = 10^6$ 的光滑非凸损失，Ghadimi–Lan 定理规定怎样的步长 $\eta$ 与平稳性界？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 在 $\eta = 0.3$ 时，损失底是 $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$。把 $\eta$ 减半并把 $b$ 加倍，把 $\eta/b$ 按因子 **$4\times$** 砍掉（并且略多，约 $4.3\times$，因为 $2 - \eta\lambda$ 从 $1.7$ 增加到 $1.85$）。**(2)** 要求 $2c\mu > 1$ 且 $\mu = 0.25$，迫使 **$c > 2$**；低于 $c = 2$ 时，收敛放慢到 $O(k^{-c/2})$。最优常数是 $c^\star = 1/\mu = \mathbf{4}$。**(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$，保证 $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$。
:::
:::

::: {.slide title="小结：随机梯度方法与速率（Summary: Stochastic Gradient Methods and Rates）"}
[要点]{.kicker}

| 体制 / 算法 | 步长 / 估计器 | 收敛速率 / 底 | 关键机制与实践要点 |
| :--- | :--- | :--- | :--- |
| **恒定步长 SGD** | 固定 $\eta \in (0, 2/L)$，小批量 $b$ | 暂态 $\rho^{2k} \to$ 损失底 $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | 初期快速下降，停在与 $\eta/b$ 成正比的噪声球里 |
| **Robbins–Monro 衰减** | $\eta_k = \frac{c}{k + k_0}$，且 $2c\mu > 1$ | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | 突破噪声底；若 $c < \frac{1}{2\mu}$ 则降到 $O(k^{-2c\mu})$ |
| **凸固定预算** | 固定 $\eta = \frac{D}{G\sqrt{K}}$，平均 $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | 无需光滑性的极小极大最优 $O(K^{-1/2})$ |
| **非凸固定预算** | 固定 $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$，随机 $\mathbf{x}_R$ | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | 在 $O(1/\epsilon^4)$ 步内认证近似平稳性 |
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | 方差 $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$；线性速率 | 在恒定 $\eta$ 下消除有限和噪声底 |
:::
