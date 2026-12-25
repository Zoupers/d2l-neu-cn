```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
#required_libs("gpytorch")
```

# 高斯过程推断（Gaussian Process Inference）

在本节中，我们将说明如何用上一节介绍的高斯过程（Gaussian process, GP）先验（prior）执行后验推断（posterior inference）并作出预测。我们从回归（regression）开始，那里可以在*闭式*（closed form）中执行推断。这是一节“口袋里的高斯过程”，用来迅速在实践中上手高斯过程。我们先从头编写所有基本运算，然后介绍 [GPyTorch](https://gpytorch.ai/)，它会使处理当时最优的高斯过程以及与深度神经网络（deep neural network）的集成方便得多。我们将在下一节深入考虑这些更高级的主题。在那一节里，我们还将考虑需要近似推断的设定——分类（classification）、点过程，或任何非高斯似然（likelihood）。

## 回归的后验推断（Posterior Inference for Regression）

一个*观测*（observation）模型把我们想学习的函数 $f(x)$ 与我们的观测 $y(x)$ 联系起来，二者都由某个输入 $x$ 索引。在分类中，$x$ 可以是图像的像素，$y$ 可以是相应的类别标签（class label）。在回归中，$y$ 通常表示一个连续输出，例如陆地表面温度、海平面、$CO_2$ 浓度等等。

在回归中，我们常常假定输出由一个潜在的无噪声函数 $f(x)$ 加上独立同分布（i.i.d.）高斯噪声 $\epsilon(x)$ 给出：

$$y(x) = f(x) + \epsilon(x),$$
:eqlabel:`eq_gp-regression`

其中 $\epsilon(x) \sim \mathcal{N}(0,\sigma^2)$。令 $\mathbf{y} = y(X) = (y(x_1),\dots,y(x_n))^{\top}$ 为我们训练观测的向量，$\mathbf{f} = (f(x_1),\dots,f(x_n))^{\top}$ 为在训练输入 $X = {x_1, \dots, x_n}$ 上查询的潜在无噪声函数值向量。

我们将假定 $f(x) \sim \mathcal{GP}(m,k)$，这意味着任意一组函数值 $\mathbf{f}$ 具有联合多元高斯分布（joint multivariate Gaussian distribution），均值向量为 $\mu_i = m(x_i)$，协方差矩阵（covariance matrix）为 $K_{ij} = k(x_i,x_j)$。RBF 核 $k(x_i,x_j) = a^2 \exp\left(-\frac{1}{2\ell^2}||x_i-x_j||^2\right)$ 会是协方差函数（covariance function）的标准选择。为记号简便，我们假定均值函数（mean function） $m(x)=0$；我们的推导稍后可以轻松推广。

假设我们想在一组输入 $$X_* = x_{*1},x_{*2},\dots,x_{*m}.$$ 上作出预测。那么我们想找到 $p(\mathbf{f}_* | \mathbf{y}, X)$。在回归设定中，在找到 $\mathbf{f}_* = f(X_*)$ 与 $\mathbf{y}$ 上的联合分布之后，我们可以方便地用高斯恒等式找到这个分布。

如果我们在训练输入 $X$ 上求值方程 :eqref:`eq_gp-regression`，就有 $\mathbf{y} = \mathbf{f} + \mathbf{\epsilon}$。由高斯过程的定义（见上一节），$\mathbf{f} \sim \mathcal{N}(0,K(X,X))$，其中 $K(X,X)$ 是通过在所有可能的输入对 $x_i, x_j \in X$ 上求值我们的协方差函数（也称*核*（kernel））形成的 $n \times n$ 矩阵。$\mathbf{\epsilon}$ 只是由从 $\mathcal{N}(0,\sigma^2)$ 抽出的独立同分布样本组成的向量，因此具有分布 $\mathcal{N}(0,\sigma^2I)$。于是 $\mathbf{y}$ 是两个独立多元高斯变量之和，因此具有分布 $\mathcal{N}(0, K(X,X) + \sigma^2I)$。也可以证明 $\textrm{Cov}(\mathbf{f}_*, \mathbf{y}) = \textrm{Cov}(\mathbf{y},\mathbf{f}_*)^{\top} = K(X_*,X)$，其中 $K(X_*,X)$ 是通过在所有测试与训练输入对上求值核形成的 $m \times n$ 矩阵。

$$
\begin{bmatrix}
\mathbf{y} \\
\mathbf{f}_*
\end{bmatrix}
\sim
\mathcal{N}\left(0, 
\mathbf{A} = \begin{bmatrix}
K(X,X)+\sigma^2I & K(X,X_*) \\
K(X_*,X) & K(X_*,X_*)
\end{bmatrix}
\right)
$$

然后我们可以用标准高斯恒等式从联合分布找到条件分布（例如见 Bishop 第 2 章），
$\mathbf{f}_* | \mathbf{y}, X, X_* \sim \mathcal{N}(m_*,S)$，其中

$$
\begin{aligned}
m_* &= K(X_*,X)[K(X,X)+\sigma^2I]^{-1}\mathbf{y}, \\
S &= K(X_*,X_*) - K(X_*,X)[K(X,X)+\sigma^2I]^{-1}K(X,X_*).
\end{aligned}
$$

通常，我们不需要使用完整的预测协方差矩阵 $S$，而是用 $S$ 的对角元表示每个预测的不确定性。常常因此我们写出单个测试点 $x_*$ 的预测分布，而不是一组测试点。

核矩阵有参数 $\theta$，我们也希望估计它们，例如上面 RBF 核的振幅 $a$ 与长度尺度 $\ell$。为此我们使用*边缘似然*（marginal likelihood） $p(\mathbf{y} | \theta, X)$，我们在求出边缘分布以找到 $\mathbf{y},\mathbf{f}_*$ 上的联合分布时已经推导过它。正如我们将看到的，边缘似然分成模型拟合与模型复杂度两项，并自动编码一种用于学习超参数（hyperparameter）的奥卡姆剃刀（Occam's razor）。完整讨论见 MacKay 第 28 章 :cite:`mackay2003information`，以及 Rasmussen 与 Williams 第 5 章 :cite:`rasmussen2006gaussian`。

```{.python .input #gp-inference-posterior-inference-for-regression}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gp-inference-posterior-inference-for-regression-1}
import gpytorch
import matplotlib.pyplot as plt
import os
from scipy import optimize
from scipy.spatial import distance_matrix
```

```{.python .input #gp-inference-posterior-inference-for-regression-2}
# Seed RNGs so the from-scratch fit and the GPyTorch optimization land
# at reproducible values for the prose numbers below.
np.random.seed(2)
torch.manual_seed(2)

d2l.set_figsize()
```

## 高斯过程回归中作出预测与学习核超参数的方程（Equations for Making Predictions and Learning Kernel Hyperparameters in GP Regression）

我们在此列出你将用于在高斯过程回归中学习超参数并作出预测的方程。再次假定回归目标向量 $\mathbf{y}$ 由输入 $X = \{x_1,\dots,x_n\}$ 索引，并且我们希望在测试输入 $x_*$ 作出预测。我们假定独立同分布的加性零均值高斯噪声，方差为 $\sigma^2$。我们对潜在无噪声函数使用高斯过程先验 $f(x) \sim \mathcal{GP}(m,k)$，均值函数为 $m$，核函数为 $k$。核本身有我们想学习的参数 $\theta$。例如，如果我们使用 RBF 核 $k(x_i,x_j) = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right)$，我们想学习 $\theta = \{a^2, \ell^2\}$。令 $K(X,X)$ 表示对 $n$ 个训练输入的所有可能对求值核所对应的 $n \times n$ 矩阵。令 $K(x_*,X)$ 表示通过求值 $k(x_*, x_i)$，$i=1,\dots,n$ 形成的 $1 \times n$ 向量。令 $\mu$ 为通过在每个训练点 $x$ 求值均值函数 $m(x)$ 形成的均值向量。

在使用高斯过程时，我们通常遵循两步程序。

1. 通过对这些超参数最大化边缘似然，学习核超参数 $\hat{\theta}$。
2. 以这些学到的超参数 $\hat{\theta}$ 为条件，用预测均值作为点预测器，并用 2 倍预测标准差形成 $95\%$ 可信集（credible set）。

对数边缘似然只是一个对数高斯密度，其形式为：
$$\log p(\mathbf{y} | \theta, X) = -\frac{1}{2}\mathbf{y}^{\top}[K_{\theta}(X,X) + \sigma^2I]^{-1}\mathbf{y} - \frac{1}{2}\log|K_{\theta}(X,X) + \sigma^2I| + c$$

预测分布的形式为：
$$p(y_* | x_*, \mathbf{y}, \theta) = \mathcal{N}(a_*,v_*)$$
$$a_* = K_{\theta}(x_*,X)[K_{\theta}(X,X)+\sigma^2I]^{-1}(\mathbf{y}-\mu) + \mu$$
$$v_* = k_{\theta}(x_*,x_*) - K_{\theta}(x_*,X)[K_{\theta}(X,X)+\sigma^2I]^{-1}K_{\theta}(X,x_*)$$

## 解释学习与预测的方程（Interpreting Equations for Learning and Predictions）

关于高斯过程的预测分布，有几点关键需要注意：

* 尽管模型类很灵活，对高斯过程回归仍可以在*闭式*中做*精确*贝叶斯推断（Bayesian inference）。除了学习核超参数之外，没有*训练*（training）。我们可以精确写下我们想用来作出预测的方程。高斯过程在这方面相对例外，这极大地促成了它们的便利、通用与持续流行。

* 预测均值 $a_*$ 是训练目标 $\mathbf{y}$ 的线性组合，由核 $K_{\theta}(x_*,X)[K_{\theta}(X,X)+\sigma^2I]^{-1}$ 加权。正如我们将看到的，核（及其超参数）因此在模型的泛化（generalization）性质中扮演关键角色。

* 预测均值显式依赖于目标值 $\mathbf{y}$，但预测方差并不依赖。预测不确定性反而随着测试输入 $x_*$ 离开目标位置 $X$ 而增长，由核函数支配。然而，不确定性会通过从数据学到的核超参数 $\theta$，隐式依赖于目标 $\mathbf{y}$ 的值。

* 边缘似然分成模型拟合与模型复杂度（对数行列式）两项。边缘似然倾向于选择那些给出仍与数据一致的最简单拟合的超参数。

* 关键计算瓶颈来自对 $n$ 个训练点的 $n \times n$ 对称正定（positive definite）矩阵 $K(X,X)$ 求解线性系统并计算对数行列式。朴素地，这些运算各自产生 $O(n^3)$ 次计算，以及核（协方差）矩阵每个元素的 $O(n^2)$ 存储，常常从 Cholesky 分解开始。历史上，这些瓶颈把高斯过程限制在大约不到 10,000 个训练点的问题上，并给高斯过程带来“很慢”的名声，而这一名声近十年来已经不准确。在高级主题中，我们将讨论如何把高斯过程扩展到具有数百万个点的问题。

* 对流行的核函数选择，$K(X,X)$ 常常接近奇异，这会在执行 Cholesky 分解或其他旨在求解线性系统的运算时造成数值问题。幸运的是，在回归中我们常常处理 $K_{\theta}(X,X)+\sigma^2I$，从而噪声方差 $\sigma^2$ 被加到 $K(X,X)$ 的对角线上，显著改善其条件性（conditioning）。如果噪声方差很小，或者我们在做无噪声回归，常见做法是在对角线上加一点“抖动”（jitter），量级约为 $10^{-6}$，以改善条件性。


## 从头做起的完整例子（Worked Example from Scratch）

让我们创建一些回归数据，然后用高斯过程拟合这些数据，从头实现每一步。
我们将从

$$y(x) = \sin(x) + \frac{1}{2}\sin(4x) + \epsilon,$$

采样数据，其中 $\epsilon \sim \mathcal{N}(0,\sigma^2)$。我们希望找到的无噪声函数是 $f(x) = \sin(x) + \frac{1}{2}\sin(4x)$。我们先使用噪声标准差 $\sigma = 0.25$。

```{.python .input #gp-inference-worked-example-from-scratch-1}
def data_maker1(x, sig):
    return np.sin(x) + 0.5 * np.sin(4 * x) + np.random.randn(x.shape[0]) * sig

sig = 0.25
train_x, test_x = np.linspace(0, 5, 50), np.linspace(0, 5, 500)
train_y, test_y = data_maker1(train_x, sig=sig), data_maker1(test_x, sig=0.)

d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y)
d2l.plt.xlabel("x", fontsize=20)
d2l.plt.ylabel("Observations y", fontsize=20)
d2l.plt.show()
```

这里我们看到带噪声的观测为圆点，以及我们希望找到的蓝色无噪声函数。

现在，让我们为潜在无噪声函数指定一个高斯过程先验，$f(x)\sim \mathcal{GP}(m,k)$。我们将使用均值函数 $m(x) = 0$，以及 RBF 协方差函数（核）
$$k(x_i,x_j) = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right).$$

```{.python .input #gp-inference-worked-example-from-scratch-2}
mean = np.zeros(test_x.shape[0])
cov = d2l.rbfkernel(test_x, test_x, ls=0.2)
```

我们从长度尺度 0.2 开始。在拟合数据之前，重要的是考虑我们是否指定了一个合理的先验。让我们可视化来自这个先验的一些样本函数，以及 $95\%$ 可信集（我们相信真实函数有 $95\%$ 的机会落在这一区域内）。

```{.python .input #gp-inference-worked-example-from-scratch-3}
prior_samples = np.random.multivariate_normal(mean=mean, cov=cov, size=5)
d2l.plt.plot(test_x, prior_samples.T, color='black', alpha=0.5)
d2l.plt.plot(test_x, mean, linewidth=2.)
d2l.plt.fill_between(test_x, mean - 2 * np.sqrt(np.diag(cov)),
                 mean + 2 * np.sqrt(np.diag(cov)), alpha=0.25)
d2l.plt.show()
```

这些样本看起来合理吗？函数的高层性质是否与我们试图建模的数据类型一致？

现在让我们形成任意测试点 $x_*$ 处后验预测分布的均值与方差。

$$
\bar{f}_{*} = K(x, x_*)^T (K(x, x) + \sigma^2 I)^{-1}y
$$

$$
V(f_{*}) = K(x_*, x_*) - K(x, x_*)^T (K(x, x) + \sigma^2 I)^{-1}K(x, x_*)
$$

在作出预测之前，我们应当学习核超参数 $\theta$ 与噪声方差 $\sigma^2$。为此，我们将对这些参数最大化边缘似然。

$$
\log p(y | X) = \log \int p(y | f, X)p(f | X)df
$$
$$
\log p(y | X) = -\frac{1}{2}y^T(K(x, x) + \sigma^2 I)^{-1}y - \frac{1}{2}\log |K(x, x) + \sigma^2 I| - \frac{n}{2}\log 2\pi
$$


也许我们的先验函数变化得太快。让我们猜测长度尺度为 0.4。我们还将猜测噪声标准差为 0.75。这些只是超参数初始化——我们将从边缘似然学习这些参数。

```{.python .input #gp-inference-worked-example-from-scratch-4}
ell_est = 0.4
post_sig_est = 0.5

def neg_MLL(pars):
    K = d2l.rbfkernel(train_x, train_x, ls=pars[0])
    # Solve (K + sigma^2 I) z = y rather than inverting the matrix; this is
    # numerically more stable and a bit cheaper.
    A = K + pars[1] ** 2 * np.eye(train_x.shape[0])
    alpha = np.linalg.solve(A, train_y)
    kernel_term = -0.5 * train_y @ alpha
    sign, logabsdet = np.linalg.slogdet(A)
    logdet = -0.5 * logabsdet
    const = -train_x.shape[0] / 2. * np.log(2 * np.pi)

    return -(kernel_term + logdet + const)


learned_hypers = optimize.minimize(neg_MLL, x0=np.array([ell_est,post_sig_est]), 
                                   bounds=((0.01, 10.), (0.01, 10.)))
ell = learned_hypers.x[0]
post_sig_est = learned_hypers.x[1]
```

在这一实例中，我们学到长度尺度 0.325，以及噪声标准差 0.275。注意，学到的噪声相当接近真实噪声（0.25），这有助于表明我们的高斯过程对该问题设定良好。

一般而言，仔细考虑核的选择与超参数的初始化至关重要。虽然边缘似然优化对初始化可以相对稳健，它并不能免疫糟糕的初始化。试着用多种初始化运行上面的脚本，看看你会得到什么结果。

现在，让我们用这些学到的超参数作出预测。

```{.python .input #gp-inference-worked-example-from-scratch-5}
K_x_xstar = d2l.rbfkernel(train_x, test_x, ls=ell)
K_x_x = d2l.rbfkernel(train_x, train_x, ls=ell)
K_xstar_xstar = d2l.rbfkernel(test_x, test_x, ls=ell)

# Solve against (K_x_x + sigma^2 I) once rather than inverting the matrix:
# `np.linalg.solve` is numerically more stable and a bit cheaper.
A = K_x_x + post_sig_est ** 2 * np.eye(train_x.shape[0])
post_mean = K_x_xstar.T @ np.linalg.solve(A, train_y)
post_cov = K_xstar_xstar - K_x_xstar.T @ np.linalg.solve(A, K_x_xstar)

lw_bd = post_mean - 2 * np.sqrt(np.diag(post_cov))
up_bd = post_mean + 2 * np.sqrt(np.diag(post_cov))

d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y, linewidth=2.)
d2l.plt.plot(test_x, post_mean, linewidth=2.)
d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
d2l.plt.legend(['Observed Data', 'True Function', 'Predictive Mean', '95% Set on True Func'])
d2l.plt.show()
```

我们看到橙色的后验均值几乎完美匹配真实的无噪声函数！注意，我们展示的 $95\%$ 可信集是针对潜在的*无噪声*（真实）函数，而不是数据点。我们看到这个可信集完全包含真实函数，并且看起来既不过宽也不过窄。我们不会希望、也不应预期它包含数据点。如果我们希望有一个针对观测的可信集，应当计算

```{.python .input #gp-inference-worked-example-from-scratch-6}
lw_bd_observed = post_mean - 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)
up_bd_observed = post_mean + 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)
```

不确定性有两个来源：*认知*（epistemic）不确定性，表示*可约*不确定性，以及*偶然*（aleatoric）或*不可约*不确定性。这里的*认知*不确定性表示关于无噪声函数真实值的不确定性。这种不确定性应当随着我们离开数据点而增长，因为离开数据后，与我们的数据一致的函数值种类更多。随着我们观测到越来越多的数据，我们对真实函数的信念变得更有把握，认知不确定性消失。这一实例中的*偶然*不确定性是观测噪声，因为数据带着这种噪声给我们，并且它无法被约减。

数据中的*认知*不确定性由潜在无噪声函数的方差 `np.diag(post_cov)` 捕获。*偶然*不确定性由噪声方差 `post_sig_est**2` 捕获。

不幸的是，人们常常对如何表示不确定性漫不经心：许多论文展示完全未定义的误差条，不清楚我们是在可视化认知不确定性还是偶然不确定性或两者，并把噪声方差与噪声标准差、标准差与标准误、置信区间（confidence interval）与可信集等等混为一谈。如果不精确说明不确定性表示什么，它基本上没有意义。

本着密切关注我们的不确定性表示什么的精神，必须注意我们取的是无噪声函数方差估计的*两倍**平方根*。由于我们的预测分布是高斯的，这个量使我们能够形成一个 $95\%$ 可信集，表示我们对以 $95\%$ 可能包含真实函数的区间的信念。噪声*方差*处在完全不同的尺度上，并且远不那么可解释。

最后，让我们看 20 个后验样本。这些样本告诉我们，在后验意义上，我们认为哪些类型的函数可能拟合我们的数据。

```{.python .input #gp-inference-worked-example-from-scratch-7}
post_samples = np.random.multivariate_normal(post_mean, post_cov, size=20)
d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y, linewidth=2.)
d2l.plt.plot(test_x, post_mean, linewidth=2.)
d2l.plt.plot(test_x, post_samples.T, color='gray', alpha=0.25)
d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
d2l.plt.legend(['Observed Data', 'True Function', 'Predictive Mean', 'Posterior Samples'])
d2l.plt.show()
```

在基本回归应用中，最常见的是分别用后验预测均值与标准差作为点预测器与不确定性度量。在更高级的应用中，例如带蒙特卡洛（Monte Carlo）采集函数（acquisition function）的贝叶斯优化（Bayesian optimization），或用于基于模型的强化学习（reinforcement learning）的高斯过程，常常需要抽取后验样本。然而，即使在基本应用中并非严格必需，这些样本也让我们对数据的拟合有更多直觉，并且常常值得纳入可视化。

## 用 GPyTorch 让生活更轻松（Making Life Easy with GPyTorch）

正如我们已经看到的，完全从头实现基本的高斯过程回归其实相当容易。然而，一旦我们想探索多种核选择、考虑近似推断（即使对分类也需要）、把高斯过程与神经网络结合，或者甚至拥有大约超过 10,000 个点的数据集（dataset），从头实现就会变得笨重而繁琐。一些最有效的可扩展高斯过程推断方法，例如 SKI（也称 KISS-GP），可能需要数百行代码来实现高级数值线性代数例程。

在这些情况下，*GPyTorch* 库会让我们的生活轻松许多。我们将在未来关于高斯过程数值计算与高级方法的笔记本（notebook）中更多地讨论 GPyTorch。GPyTorch 库包含[许多例子](https://github.com/cornellius-gp/gpytorch/tree/master/examples)。为了感受这个包，我们将走过[简单回归例子](https://github.com/cornellius-gp/gpytorch/blob/master/examples/01_Exact_GPs/Simple_GP_Regression.ipynb)，展示如何改写它以用 GPyTorch 复现我们上面的结果。这可能看起来像是为了简单复现上面的基本回归而写了很多代码，在某种意义上确实如此。但我们只需从下面改几行代码，就能立刻使用多种核、可扩展推断技术与近似推断，而不必写可能成千上万行新代码。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-1}
# First let's convert our data into tensors for use with PyTorch
train_x = torch.from_numpy(np.asarray(train_x)).float()
train_y = torch.from_numpy(np.asarray(train_y)).float()
test_y = torch.from_numpy(np.asarray(test_y)).float()

# We are using exact GP inference with a zero mean and RBF kernel
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel())
    
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
```

这个代码块把数据放到 GPyTorch 所需的正确格式，并指定我们使用精确推断，以及
我们想使用的均值函数（零）与核函数（RBF）。我们可以非常容易地使用任何其他核，例如
调用 `gpytorch.kernels.MaternKernel()` 或 `gpytorch.kernels.SpectralMixtureKernel()`。到目前为止，我们
只讨论了精确推断，即可以在不作任何近似的情况下推断预测分布。
对高斯过程，只有当我们有高斯似然时才能执行精确推断；更具体地说，当我们
假定观测由一个用高斯过程表示的无噪声函数加上高斯噪声生成时。
在未来的笔记本中，我们将考虑其他设定，例如分类，那时我们不能作这些假定。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-2}
# Initialize Gaussian likelihood
likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = ExactGPModel(train_x, train_y, likelihood)
training_iter = 50
# Find optimal model hyperparameters
model.train()
likelihood.train()
# Use the adam optimizer, includes GaussianLikelihood parameters
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)  
# Set our loss as the negative log GP marginal likelihood
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
```

这里，我们显式指定想使用的似然（高斯）、我们将用于训练核超参数的目标（这里是边缘似然），以及我们想用来优化该目标的程序（在此情况下是 Adam）。我们注意到，虽然我们使用 Adam，它是一个“随机”优化器，但在此情况下它是全批量 Adam。因为边缘似然并不在数据实例上因子分解，我们不能对数据的“小批量”（minibatch）使用优化器并保证收敛。GPyTorch 也支持其他优化器，例如 L-BFGS。与标准深度学习（deep learning）不同，把边缘似然优化得好与良好泛化强烈对应，这常常使我们倾向于像 L-BFGS 这样强大的优化器，假定它们的代价并非不可承受。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-3}
for i in range(training_iter):
    # Zero gradients from previous iteration
    optimizer.zero_grad()
    # Output from model
    output = model(train_x)
    # Calc loss and backprop gradients
    loss = -mll(output, train_y)
    loss.backward()
    if i % 10 == 0:
        print(f'Iter {i+1:d}/{training_iter:d} - Loss: {loss.item():.3f} '
              f'squared lengthscale: '
              f'{model.covar_module.base_kernel.lengthscale.item():.3f} '
              f'noise variance: {model.likelihood.noise.item():.3f}')
    optimizer.step()
```

这里我们实际运行优化程序，每 10 次迭代输出损失的值。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-4}
# Get into evaluation (predictive posterior) mode
test_x = torch.from_numpy(np.asarray(test_x)).float()
model.eval()
likelihood.eval()
observed_pred = likelihood(model(test_x)) 
```

上面的代码块使我们能够在测试输入上作出预测。

```{.python .input #gp-inference-making-life-easy-with-gpytorch-5}
with torch.no_grad():
    # Initialize plot
    f, ax = d2l.plt.subplots(1, 1, figsize=(4, 3))
    # Get upper and lower bounds for 95\% credible set (in this case, in
    # observation space)
    lower, upper = observed_pred.confidence_region()
    ax.scatter(train_x.numpy(), train_y.numpy())
    ax.plot(test_x.numpy(), test_y.numpy(), linewidth=2.)
    ax.plot(test_x.numpy(), observed_pred.mean.numpy(), linewidth=2.)
    ax.fill_between(test_x.numpy(), lower.numpy(), upper.numpy(), alpha=0.25)
    ax.set_ylim([-1.5, 1.5])
    ax.legend(['Observed Data', 'True Function', 'Predictive Mean', '95% Credible Set'])
```

最后，我们绘制拟合。

我们看到拟合几乎完全相同。有几点需要注意：GPyTorch 处理的是*平方*长度尺度与观测噪声。例如，我们从头代码中学到的噪声标准差约为 0.275。GPyTorch 找到的噪声方差是 $0.078 \approx 0.279^2$。在 GPyTorch 图中，我们还展示*观测空间*中的可信集，而不是潜在函数空间，以表明它们确实覆盖了观测数据点。

## 小结

我们可以把高斯过程先验与数据结合起来形成后验（posterior），并用它作出预测。我们也可以形成边缘似然，它对自动学习核超参数有用，这些超参数控制诸如高斯过程变化速率等性质。为回归形成后验并学习核超参数的机制很简单，大约十几行代码。这本笔记本对任何想迅速“上手”高斯过程的读者都是很好的参考。我们还介绍了 GPyTorch 库。虽然用于基本回归的 GPyTorch 代码相对较长，它可以轻易改成其他核函数，或我们在未来笔记本中将讨论的更高级功能，例如可扩展推断，或用于分类的非高斯似然。


## 练习

1. 我们强调了*学习*核超参数的重要性，以及超参数与核对高斯过程泛化性质的影响。试着跳过我们学习超参数的步骤，改为猜测多种长度尺度与噪声方差，并检查它们对预测的影响。当你使用大的长度尺度时会发生什么？小的长度尺度？大的噪声方差？小的噪声方差？
2. 我们说过边缘似然不是一个凸（convex）目标，但长度尺度与噪声方差等超参数可以在高斯过程回归中被可靠估计。这一般是对的——事实上，边缘似然在学习长度尺度超参数方面，比空间统计学中拟合经验自相关函数（“协方差图”，covariogram）的常规方法*好得多*。可以说，至少在近期可扩展推断工作之前，机器学习对高斯过程研究的最大贡献，是引入用于超参数学习的边缘似然。

   *然而*，即便这些参数的不同配对，也会对许多数据集给出可解释且不同的合理解释，从而在我们的目标中导致局部最优。如果我们使用大的长度尺度，那么我们假定真实底层函数变化缓慢。如果观测数据*确实*变化显著，那么我们能合理拥有大长度尺度的唯一方式，就是配上大的噪声方差。另一方面，如果我们使用小的长度尺度，我们的拟合将对数据中的变化非常敏感，几乎没有余地用噪声（偶然不确定性）来解释变化。

   试着看看你能否找到这些局部最优：用很大的长度尺度配大噪声、以及小的长度尺度配小噪声来初始化。你会收敛到不同的解吗？

3. 我们说过贝叶斯方法的一个根本优点是自然地表示*认知*不确定性。在上面的例子中，我们无法完全看到认知不确定性的效应。试着改为用 `test_x = np.linspace(0, 10, 1000)` 作预测。当你的预测移出数据之外时，$95\%$ 可信集会怎样？它在该区间覆盖真实函数吗？如果你只在该区域可视化偶然不确定性，会发生什么？

4. 试着运行上面的例子，但改为使用 10,000、20,000 与 40,000 个训练点，并测量运行时间。训练时间如何缩放？或者，运行时间如何随测试点数目缩放？对预测均值与预测方差是否不同？既通过理论上算出训练与测试的时间复杂度，也通过用不同数目的点运行上面的代码来回答这个问题。

5. 试着用不同的协方差函数运行 GPyTorch 例子，例如 Matern 核。结果如何变化？GPyTorch 库中的谱混合核呢？有些核是否比其他核更容易训练边缘似然？有些核对长程与短程预测是否更有价值？

6. 在我们的 GPyTorch 例子中，我们绘制了包含观测噪声的预测分布，而在“从头做起”的例子中，我们只包含了认知不确定性。重做 GPyTorch 例子，但这次只绘制认知不确定性，并与从头做起的结果比较。预测分布现在看起来相同吗？（它们应当相同。）

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12117)
:end_tab:

<!-- slides -->

::: {.slide title="高斯过程回归推断（GP Regression Inference）"}
高斯过程回归有闭式后验。给定训练
数据 $(\mathbf{X}, \mathbf{y})$ 与噪声 $\sigma_n^2$，
新测试点 $\mathbf{x}_*$ 处的后验是
高斯的，且：

$$\mu(\mathbf{x}_*) = \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1} \mathbf{y},$$
$$\sigma^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1} \mathbf{k}_*.$$

均值 = 最佳线性无偏估计。方差 =
校准过的不确定性。二者都从多元
高斯条件化中得出。

超参数（长度尺度、噪声、信号方差）
通过最大化**对数边缘似然**来学习——闭式中的贝叶斯奥卡姆剃刀。
:::

::: {.slide title="后验方程（The posterior equations）"}
@gp-inference-posterior-inference-for-regression
:::

::: {.slide title="从头准备（From-Scratch Setup）" except="pytorch"}
构造训练与测试输入，选择一个核，并准备
高斯过程后验所用的协方差矩阵：

@gp-inference-worked-example-from-scratch-1
:::

::: {.slide title="从头准备（From-Scratch Setup）" only="pytorch"}
构造训练与测试输入，选择一个核，并准备
高斯过程后验所用的协方差矩阵：

::: {.cols .vc}
::: {.col}
@-gp-inference-worked-example-from-scratch-1
:::

::: {.col .fig}
@!gp-inference-worked-example-from-scratch-1
:::
:::
:::

::: {.slide title="后验均值与方差（Posterior Mean and Variance）"}
预测均值与协方差是高斯条件化
公式。当把这扩展到玩具例子之外时，用线性求解而不是显式
矩阵求逆来实现它们：

@gp-inference-worked-example-from-scratch-2
:::

::: {.slide title="学习核超参数（Learning Kernel Hyperparameters）"}
最大化对数边缘似然以拟合长度尺度、信号
方差与观测噪声。输出应当走向
光滑拟合，而不把噪声驱到零：

@gp-inference-worked-example-from-scratch-3
:::

::: {.slide title="可视化预测（Visualizing predictions）"}
均值预测 + $2\sigma$ 阴影带——不确定性在
训练点之间以及数据边缘处增长：

@gp-inference-worked-example-from-scratch-4
:::

::: {.slide title="潜在函数不确定性（Latent-function uncertainty）" except="pytorch"}
下面的阴影区域是针对**无噪声潜在
函数**的可信集，而不是针对未来的带噪声观测。它应当包含
真实函数，但不应被期望包含每一个数据
点：

@gp-inference-worked-example-from-scratch-5
:::

::: {.slide title="潜在函数不确定性（Latent-function uncertainty）" only="pytorch"}
右侧的阴影区域是针对**无噪声潜在
函数**的可信集，而不是针对未来的带噪声观测。它应当包含
真实函数，但不应被期望包含每一个数据
点：

::: {.cols .vc}
::: {.col}
@-gp-inference-worked-example-from-scratch-5
:::

::: {.col .fig}
@!gp-inference-worked-example-from-scratch-5
:::
:::
:::

::: {.slide title="两类不确定性（Two kinds of uncertainty）" except="pytorch"}
对带噪声的观测，不确定性有两个分量：

- **认知**：关于潜在函数的可约不确定性，
  由 `diag(post_cov)` 捕获。
- **偶然**：不可约的观测噪声，由
  `post_sig_est**2` 捕获。

@gp-inference-worked-example-from-scratch-6

. . .

@gp-inference-worked-example-from-scratch-7
:::

::: {.slide title="两类不确定性（Two kinds of uncertainty）" only="pytorch"}
对带噪声的观测，不确定性有两个分量：

- **认知**：关于潜在函数的可约不确定性，
  由 `diag(post_cov)` 捕获。
- **偶然**：不可约的观测噪声，由
  `post_sig_est**2` 捕获。

@gp-inference-worked-example-from-scratch-6
:::

::: {.slide title="两类不确定性（续）（Two kinds of uncertainty (cont.)）" only="pytorch"}
绘制后验均值、后验样本以及两条带：

::: {.cols .vc}
::: {.col}
@-gp-inference-worked-example-from-scratch-7
:::

::: {.col .fig}
@!gp-inference-worked-example-from-scratch-7
:::
:::
:::

::: {.slide title="用 GPyTorch 做生产级高斯过程（Production GPs with GPyTorch）"}
同一模型，库实现。处理批量
推断、GPU，以及更大高斯过程模型所用的线性代数抽象：

@gp-inference-making-life-easy-with-gpytorch-1
:::

::: {.slide title="GPyTorch 训练目标（GPyTorch Training Objective）"}
高斯似然贡献噪声参数；负
边缘对数似然是核
超参数的训练损失（loss）：

@gp-inference-making-life-easy-with-gpytorch-2
:::

::: {.slide title="优化高斯过程超参数（Optimizing GP Hyperparameters）"}
随着边缘似然改善，长度尺度与噪声安定下来；这是全批量，而不是小批量 SGD：

@gp-inference-making-life-easy-with-gpytorch-3
:::

::: {.slide title="立方代价从何而来（Where the cubic cost comes from）"}
精确高斯过程回归需要矩阵
$\mathbf{K}+\sigma_n^2\mathbf{I}$。

- 训练对数边缘似然使用 Cholesky 分解：
  $O(n^3)$ 时间与 $O(n^2)$ 内存。
- 预测均值需要三角求解；预测方差
  通常比均值更昂贵。
- 瓶颈是线性代数，而不是求值核。

可扩展高斯过程改变代数：诱导点（inducing point）、结构化
核/KISS-GP、共轭梯度（conjugate gradient），以及变分目标。
它们的复杂度依赖于诸如诱导
点数目、网格结构与求解器容差等假定；它一般
并不对 $n$ 线性。
:::

::: {.slide title="GPyTorch（续）（GPyTorch (cont.)）" except="pytorch"}
切换到评估模式以计算预测后验，然后
在观测空间绘制均值与 $95\%$ 可信集：

@gp-inference-making-life-easy-with-gpytorch-4

. . .

@gp-inference-making-life-easy-with-gpytorch-5
:::

::: {.slide title="GPyTorch（续）（GPyTorch (cont.)）" only="pytorch"}
切换到评估模式以计算预测后验，然后
在观测空间绘制均值与 $95\%$ 可信集：

@gp-inference-making-life-easy-with-gpytorch-4
:::

::: {.slide title="GPyTorch（续）：预测后验（GPyTorch (cont.): the predictive posterior）" only="pytorch"}
所得的预测均值与 $95\%$ 可信集：

::: {.cols .vc}
::: {.col}
@-gp-inference-making-life-easy-with-gpytorch-5
:::

::: {.col .fig}
@!gp-inference-making-life-easy-with-gpytorch-5
:::
:::
:::

::: {.slide title="回顾（Recap）"}
- 高斯过程回归后验是闭式高斯；均值 +
  方差从共轭更新中得出。
- 超参数通过最大化对数边缘
  似然来拟合——自动容量控制。
- 精确训练代价因 Cholesky 分解而是立方的；
  可扩展近似用结构化或
  迭代线性代数换取精确性。
- 贝叶斯优化、主动学习
  与不确定性感知回归的主力工具。
:::
