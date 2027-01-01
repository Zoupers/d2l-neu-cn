```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
```

# 高斯过程先验（Gaussian Process Priors）

理解高斯过程（Gaussian process, GP）对于推理模型构造与泛化（generalization）、以及在包括主动学习（active learning）与深度学习（deep learning）中的超参数调优在内的多种应用中达到当时的最优性能，都很重要。高斯过程无处不在，知道它们是什么以及我们如何使用它们，符合我们的利益。

在本节中，我们介绍函数上的高斯过程*先验*（prior）。在下一本笔记本（notebook）中，我们说明如何用这些先验做*后验推断*（posterior inference）并作出预测。下一节可以看作“口袋里的高斯过程”，迅速给出在实践中应用高斯过程所需的内容。

```{.python .input #gp-priors-gaussian-process-priors}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gp-priors-gaussian-process-priors-1}
from scipy.spatial import distance_matrix
```

```{.python .input #gp-priors-gaussian-process-priors-2}
d2l.set_figsize()
```

## 定义（Definition）

高斯过程被定义为*一组随机变量（random variable），其中任意有限多个都具有联合高斯分布（joint Gaussian distribution）*。如果函数 $f(x)$ 是一个高斯过程，具有*均值函数*（mean function） $m(x)$ 与*协方差函数*（covariance function）或*核*（kernel） $k(x,x')$，$f(x) \sim \mathcal{GP}(m, k)$，那么在任意一组输入点 $x$（时间、空间位置、图像像素等）上查询的任意一组函数值，都具有联合多元高斯分布（joint multivariate Gaussian distribution），均值向量为 $\mu$、协方差矩阵（covariance matrix）为 $K$：$f(x_1),\dots,f(x_n) \sim \mathcal{N}(\mu, K)$，其中 $\mu_i = \mathbb{E}[f(x_i)] = m(x_i)$ 且 $K_{ij} = \textrm{Cov}(f(x_i),f(x_j)) = k(x_i,x_j)$。

这个定义可能显得抽象而难以接近，但高斯过程实际上是非常简单的对象。任何函数

$$f(x) = w^{\top} \phi(x) = \langle w, \phi(x) \rangle,$$
:eqlabel:`eq_gp-function`

其中 $w$ 从高斯（正态）分布抽出，而 $\phi$ 是任意基函数向量，例如 $\phi(x) = (1, x, x^2, ..., x^d)^{\top}$，
都是一个高斯过程。此外，任何高斯过程 $f(x)$ 都可以写成方程 :eqref:`eq_gp-function` 的形式。让我们先考虑几个具体例子，开始熟悉高斯过程，之后我们就能体会它们究竟有多简单、多有用。

## 一个简单的高斯过程（A Simple Gaussian Process）

假设 $f(x) = w_0 + w_1 x$，且 $w_0, w_1 \sim \mathcal{N}(0,1)$，$w_0, w_1, x$ 都在一维。我们可以等价地把这个函数写成内积（inner product） $f(x) = (w_0, w_1)(1, x)^{\top}$。在上面的 :eqref:`eq_gp-function` 中，$w = (w_0, w_1)^{\top}$ 且 $\phi(x) = (1,x)^{\top}$。

对任意 $x$，$f(x)$ 是两个高斯随机变量之和。由于高斯分布对加法封闭，对任意 $x$，$f(x)$ 也是一个高斯随机变量。事实上，对任意特定的 $x$，我们可以算出 $f(x)$ 服从 $\mathcal{N}(0,1+x^2)$。类似地，对任意一组输入 $x_1,\dots,x_n$，任意一组函数值 $(f(x_1),\dots,f(x_n))$ 的联合分布都是多元高斯分布。因此 $f(x)$ 是一个高斯过程。

简言之，$f(x)$ 是一个*随机函数*（random function），或一个*函数上的分布*（distribution over functions）。我们可以通过反复为 $w_0, w_1$ 采样取值，并可视化对应的函数 $f(x)$——它们是斜率与截距各不相同的直线——来获得对这个分布的一些洞察，如下所示：

```{.python .input #gp-priors-a-simple-gaussian-process}
def lin_func(x, n_sample):
    preds = np.zeros((n_sample, x.shape[0]))
    for ii in range(n_sample):
        w = np.random.normal(0, 1, 2)
        y = w[0] + w[1] * x
        preds[ii, :] = y
    return preds

x_points = np.linspace(-5, 5, 50)
outs = lin_func(x_points, 10)
lw_bd = -2 * np.sqrt((1 + x_points ** 2))
up_bd = 2 * np.sqrt((1 + x_points ** 2))

d2l.plt.fill_between(x_points, lw_bd, up_bd, alpha=0.25)
d2l.plt.plot(x_points, np.zeros(len(x_points)), linewidth=4, color='black')
d2l.plt.plot(x_points, outs.T)
d2l.plt.xlabel("x", fontsize=20)
d2l.plt.ylabel("f(x)", fontsize=20)
d2l.plt.show()
```

如果 $w_0$ 与 $w_1$ 改为从 $\mathcal{N}(0,\alpha^2)$ 抽出，你想象改变 $\alpha$ 会如何影响函数上的分布？

## 从权重空间到函数空间（From Weight Space to Function Space）

在上面的图中，我们看到模型中参数上的分布如何诱导出函数上的分布。虽然我们常常对想要建模的函数有想法——它们是否光滑、周期、快速变化等等——但推理那些大体难以解释的参数相对繁琐。幸运的是，高斯过程提供了一种轻松机制，可以*直接*推理函数。由于高斯分布完全由其前两阶矩——均值与协方差矩阵——定义，高斯过程相应地由其均值函数与协方差函数定义。

在上面的例子中，均值函数为

$$m(x) = \mathbb{E}[f(x)] = \mathbb{E}[w_0 + w_1x] = \mathbb{E}[w_0] + \mathbb{E}[w_1]x = 0+0 = 0.$$

类似地，协方差函数为

$$
\begin{aligned}
k(x,x') &= \textrm{Cov}(f(x),f(x')) = \mathbb{E}[f(x)f(x')]-\mathbb{E}[f(x)]\mathbb{E}[f(x')] \\
&= \mathbb{E}[w_0^2 + w_0w_1x' + w_1w_0x + w_1^2xx'] = 1 + xx'.
\end{aligned}
$$

我们现在可以直接指定函数上的分布并从中采样，而无需从参数上的分布采样。例如，要从 $f(x)$ 抽取，我们可以简单地形成与任意一组想查询的 $x$ 相关联的多元高斯分布，并直接从中采样。我们将开始看到这种表述会有多么有利。

首先，我们注意到，上面简单直线模型的推导，本质上可以同样应用于找出形如 $f(x) = w^{\top} \phi(x)$、且 $w \sim \mathcal{N}(u,S)$ 的*任意*模型的均值与协方差函数。在这种情况下，均值函数 $m(x) = u^{\top}\phi(x)$，协方差函数 $k(x,x') = \phi(x)^{\top}S\phi(x')$。由于 $\phi(x)$ 可以表示任意非线性基函数向量，我们考虑的是一个非常一般的模型类，包括甚至具有*无穷*多个参数的模型。

## 径向基函数（RBF）核（The Radial Basis Function (RBF) Kernel）

*径向基函数*（radial basis function, RBF）核是高斯过程以及一般核机器最流行的协方差函数。
该核的形式为 $k_{\textrm{RBF}}(x,x') = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right)$，其中 $a$ 是振幅（amplitude）参数，$\ell$ 是*长度尺度*（lengthscale）超参数（hyperparameter）。

让我们从权重空间（weight space）出发推导这个核。考虑函数

$$f(x) = \sum_{i=1}^J w_i \phi_i(x), w_i  \sim \mathcal{N}\left(0,\frac{\sigma^2}{J}\right), \phi_i(x) = \exp\left(-\frac{(x-c_i)^2}{2\ell^2 }\right).$$

$f(x)$ 是径向基函数之和，宽度为 $\ell$，中心在点 $c_i$，如下图所示。

```{.python .input #gp-priors-rbf-basis-figure}
# Plot a handful of radial basis functions phi_i(x) centred at points c_i,
# and a sample f(x) = sum_i w_i phi_i(x) with w_i ~ N(0, sigma^2/J).
ell = 0.4
centres = np.linspace(-2, 2, 9)
xs = np.linspace(-3, 3, 400)
basis = np.exp(-((xs[:, None] - centres[None, :]) ** 2) / (2 * ell ** 2))

rng = np.random.default_rng(0)
w = rng.normal(0., 1. / np.sqrt(len(centres)), size=len(centres))
f = basis @ w

fig, ax = d2l.plt.subplots(1, 2, figsize=(7, 2.6))
ax[0].plot(xs, basis, alpha=0.7)
ax[0].set_title(r"Basis functions $\phi_i(x)$")
ax[0].set_xlabel("x")
ax[1].plot(xs, f, color="C3")
ax[1].set_title(r"$f(x) = \sum_i w_i \phi_i(x)$")
ax[1].set_xlabel("x")
d2l.plt.tight_layout()
d2l.plt.show()
```

我们可以认出 $f(x)$ 具有 $w^{\top} \phi(x)$ 的形式，其中 $w = (w_1,\dots,w_J)^{\top}$，而 $\phi(x)$ 是包含每一个径向基函数的向量。于是这个高斯过程的协方差函数为

$$k(x,x') = \frac{\sigma^2}{J} \sum_{i=1}^{J} \phi_i(x)\phi_i(x').$$

现在让我们考虑当参数（以及基函数）数目趋于无穷时会发生什么。令 $c_J = \log J$，$c_1 = -\log J$，且 $c_{i+1}-c_{i} = \Delta c = 2\frac{\log J}{J}$，以及 $J \to \infty$。协方差函数变成黎曼和（Riemann sum）：

$$k(x,x') = \lim_{J \to \infty} \frac{\sigma^2}{J} \sum_{i=1}^{J} \phi_i(x)\phi_i(x') = \int_{c_0}^{c_\infty} \phi_c(x)\phi_c(x') dc.$$

通过令 $c_0 = -\infty$ 与 $c_\infty = \infty$，我们把无穷多个基函数铺满整条实线，每个
相距 $\Delta c \to 0$：

$$
\begin{aligned}
k(x,x') &= \int_{-\infty}^{\infty} \exp(-\frac{(x-c)^2}{2\ell^2}) \exp(-\frac{(x'-c)^2}{2\ell^2 }) dc \\
&= \sqrt{\pi}\ell \sigma^2 \exp(-\frac{(x-x')^2}{2(\sqrt{2} \ell)^2}) \propto k_{\textrm{RBF}}(x,x').
\end{aligned}
$$

值得花一点时间消化我们在这里做了什么。通过进入函数空间（function space）表示，我们推导出如何用有限的计算量表示一个具有*无穷*多个参数的模型。带 RBF 核的高斯过程是一个*万能逼近器*（universal approximator），能够以任意精度表示任意连续函数。从上面的推导我们可以直观看出原因。我们可以令 $\ell \to 0$，把每个径向基函数塌缩成一个点质量（point mass），并给每个点质量任意我们想要的高度。

因此，带 RBF 核的高斯过程是一个具有无穷多个参数的模型，并且比任何有限神经网络（neural network）灵活得多。也许关于*过参数化*（overparametrized）神经网络的那些喧哗放错了地方。正如我们将看到的，带 RBF 核的高斯过程不会过拟合（overfitting），并且事实上在小数据集（dataset）上提供特别令人信服的泛化性能。此外，:cite:`zhang2021understanding` 中的例子，例如能够完美拟合带随机标签（label）的图像、却仍在有结构的问题上泛化良好，可以用高斯过程完美复现 :cite:`wilson2020bayesian`。神经网络并不像我们把它们说成的那样独特。

我们可以通过直接从函数上的分布采样，进一步建立对带 RBF 核的高斯过程、以及*长度尺度*等超参数的直觉。与之前一样，这涉及一个简单程序：

1. 选择我们想查询高斯过程的输入 $x$ 点：$x_1,\dots,x_n$。
2. 求值 $m(x_i)$，$i = 1,\dots,n$，以及 $k(x_i,x_j)$，$i,j = 1,\dots,n$，分别形成均值向量与协方差矩阵 $\mu$ 与 $K$，其中 $(f(x_1),\dots,f(x_n)) \sim \mathcal{N}(\mu, K)$。
3. 从这个多元高斯分布采样，得到样本函数值。
4. 再多采样几次，以可视化在这些点上查询的更多样本函数。

我们在下图中说明这一过程。

```{.python .input #gp-priors-the-radial-basis-function-rbf-kernel}
def rbfkernel(x1, x2, ls=4.):  #@save
    dist = distance_matrix(np.expand_dims(x1, 1), np.expand_dims(x2, 1))
    return np.exp(-(1. / ls**2 / 2) * (dist ** 2))

x_points = np.linspace(0, 5, 50)
meanvec = np.zeros(len(x_points))
covmat = rbfkernel(x_points,x_points, 1)

prior_samples= np.random.multivariate_normal(meanvec, covmat, size=5);
d2l.plt.plot(x_points, prior_samples.T, alpha=0.5)
d2l.plt.show()
```

## 神经网络核（The Neural Network Kernel）

机器学习中对高斯过程的研究，是由对神经网络的研究触发的。Radford Neal 一直在追求越来越大的贝叶斯神经网络（Bayesian neural network），最终在 1994 年表明（后来于 1996 年发表，因为它是最著名的 NeurIPS 拒稿之一）：这类具有无穷多个隐藏单元（hidden unit）的网络，会变成具有特定核函数的高斯过程 :cite:`neal1996bayesian`。对这一推导的兴趣重新浮现，神经正切核（neural tangent kernel）等想法被用来考察神经网络的泛化性质 :cite:`matthews2018gaussian` :cite:`novak2018bayesian`。我们可以如下推导神经网络核。

考虑一个带一个隐藏层（hidden layer）的神经网络函数 $f(x)$：

$$f(x) = b + \sum_{i=1}^{J} v_i h(x; u_i).$$

$b$ 是偏置（bias），$v_i$ 是隐藏层到输出的权重（weight），$h$ 是任意有界的隐藏单元传递函数，$u_i$ 是输入到隐藏层的权重，$J$ 是隐藏单元的数目。令 $b$ 与 $v_i$ 独立、均值为零，方差分别为 $\sigma_b^2$ 与 $\sigma_v^2/J$，并令 $u_i$ 具有独立同分布。于是我们可以用中心极限定理（central limit theorem）表明，任意一组函数值 $f(x_1),\dots,f(x_n)$ 具有联合多元高斯分布。

对应高斯过程的均值与协方差函数为：

$$m(x) = \mathbb{E}[f(x)] = 0$$

$$k(x,x') = \textrm{Cov}[f(x),f(x')] = \mathbb{E}[f(x)f(x')] = \sigma_b^2 + \frac{1}{J} \sum_{i=1}^{J} \sigma_v^2 \mathbb{E}[h_i(x; u_i)h_i(x'; u_i)]$$

在某些情况下，我们基本上可以用闭式（closed form）求值这个协方差函数。令 $h(x; u) = \textrm{erf}(u_0 + \sum_{j=1}^{P} u_j x_j)$，其中 $\textrm{erf}(z) = \frac{2}{\sqrt{\pi}} \int_{0}^{z} e^{-t^2} dt$，且 $u \sim \mathcal{N}(0,\Sigma)$。令 $\tilde{x} = (1, x_1, \dots, x_P)^{\top}$ 表示在前面加一个 $1$ 以吸收偏置 $u_0$ 后的输入 $x$。则

$$k(x,x') = \frac{2}{\pi} \arcsin\left(\frac{2 \tilde{x}^{\top} \Sigma \tilde{x}'}{\sqrt{(1 + 2 \tilde{x}^{\top} \Sigma \tilde{x})(1 + 2 \tilde{x}'^{\top} \Sigma \tilde{x}')}}\right).$$

RBF 核是*平稳的*（stationary），意味着它是*平移不变的*（translation invariant），因此可以写成 $\tau = x-x'$ 的函数。直观上，平稳性意味着函数的高层性质，例如变化速率，不会随我们在输入空间中移动而改变。然而，神经网络核是*非平稳的*（non-stationary）。下面我们展示来自带该核的高斯过程的样本函数。我们可以看到，函数在原点附近看起来在性质上不同。

## 小结


执行贝叶斯推断（Bayesian inference）的第一步涉及指定一个先验。高斯过程可以用来指定整个函数上的先验。从传统的“权重空间”建模视角出发，我们可以通过从模型的函数形式开始、并在其参数上引入一个分布，来诱导函数上的先验。我们也可以直接在函数空间中指定先验分布，其性质由核控制。函数空间方法有许多优点。我们可以构造实际上对应无穷多个参数、却只用有限计算量的模型！此外，虽然这些模型具有很大的灵活性，它们也对哪些类型的函数先验上更可能作出强假定，从而在小数据集上带来相对良好的泛化。

函数空间中模型的假定由核直观地控制，核往往编码函数的更高层性质，例如光滑性与周期性。许多核是平稳的，意味着它们是平移不变的。从带平稳核的高斯过程抽出的函数，无论我们在输入空间的何处观察，都具有大致相同的高层性质（例如变化速率）。

高斯过程是一个相对一般的模型类，包含许多我们已经熟悉的模型例子，包括多项式、傅里叶级数等等，只要我们在参数上有一个高斯先验。它们也包括具有无穷多个参数的神经网络，甚至不需要参数上的高斯分布。这一由 Radford Neal 发现的联系，促使机器学习研究者离开神经网络，转向高斯过程。


## 练习

1. 从带 Ornstein-Uhlenbeck（OU）核 $k_{\textrm{OU}}(x,x') = \exp\left(-\frac{|x - x'|}{\ell}\right)$ 的高斯过程抽出样本先验函数。如果你把长度尺度 $\ell$ 固定为相同，这些函数看起来与带 RBF 核的高斯过程的样本函数有何不同？

2. 改变 RBF 核的*振幅* $a^2$ 如何影响函数上的分布？

3. 假设我们形成 $u(x) = f(x) + 2g(x)$，其中 $f(x) \sim \mathcal{GP}(m_1,k_1)$ 且 $g(x) \sim \mathcal{GP}(m_2,k_2)$。$u(x)$ 是高斯过程吗？如果是，它的均值与协方差函数是什么？

4. 假设我们形成 $g(x) = a(x)f(x)$，其中 $f(x) \sim \mathcal{GP}(0,k)$ 且 $a(x) = x^2$。$g(x)$ 是高斯过程吗？如果是，它的均值与协方差函数是什么？$a(x)$ 的作用是什么？从 $g(x)$ 抽出的样本函数看起来像什么？

5. 假设我们形成 $u(x) = f(x)g(x)$，其中 $f(x) \sim \mathcal{GP}(m_1,k_1)$ 且 $g(x) \sim \mathcal{GP}(m_2,k_2)$。$u(x)$ 是高斯过程吗？如果是，它的均值与协方差函数是什么？

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12116)
:end_tab:

<!-- slides -->

::: {.slide title="高斯过程先验（Gaussian Process Priors）"}
**高斯过程** = 函数上的
概率分布（probability distribution）。任取有限个输入点
$\{x_1, \ldots, x_n\}$；取值 $\{f(x_1), \ldots,
f(x_n)\}$ 是联合高斯的：

$$f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}')).$$

由**均值函数** $m$（常为 0）与
**协方差核** $k$ 指定。在有限多个点上从高斯过程采样
= 从一个多元高斯采样，其
协方差矩阵由 $k$ 填入。

高斯过程是非参数的——模型容量随
数据增长。免费得到闭式贝叶斯回归；处处有有原则的
不确定性。它是贝叶斯
优化（Bayesian optimization）、主动学习与不确定性
量化的基底。
:::

::: {.slide title="准备（Setup）"}
@gp-priors-gaussian-process-priors
:::

::: {.slide title="从简单高斯过程采样（Sampling from a simple GP）" except="pytorch"}
选一个核，在网格上求值 → 协方差矩阵
→ 多元正态样本。每个样本是一个光滑
函数：

@gp-priors-a-simple-gaussian-process
:::

::: {.slide title="从简单高斯过程采样（Sampling from a simple GP）" only="pytorch"}
选一个核，在网格上求值 → 协方差矩阵
→ 多元正态样本。每个样本是一个光滑
函数：

::: {.cols .vc}
::: {.col}
@-gp-priors-a-simple-gaussian-process
:::

::: {.col .fig}
@!gp-priors-a-simple-gaussian-process
:::
:::
:::

::: {.slide title="RBF 核（The RBF kernel）" except="pytorch"}
$$k(x, x') = \sigma^2 \exp\!\left(-\frac{(x - x')^2}{2 \ell^2}\right).$$

两个超参数：振幅 $\sigma$ 与长度尺度
$\ell$。长的 $\ell$ → 光滑函数；短的 $\ell$ →
起伏函数。通用回归最常用的核：

@gp-priors-the-radial-basis-function-rbf-kernel
:::

::: {.slide title="RBF 核（The RBF kernel）" only="pytorch"}
$$k(x, x') = \sigma^2 \exp\!\left(-\frac{(x - x')^2}{2 \ell^2}\right).$$

两个超参数：振幅 $\sigma$ 与长度尺度
$\ell$。长的 $\ell$ → 光滑函数；短的 $\ell$ →
起伏函数。通用回归最常用的核：

::: {.cols .vc}
::: {.col}
@-gp-priors-the-radial-basis-function-rbf-kernel
:::

::: {.col .fig}
@!gp-priors-the-radial-basis-function-rbf-kernel
:::
:::
:::

::: {.slide title="神经网络核（Neural network kernels）"}
一个无限宽的单隐藏层贝叶斯神经网络变成一个
高斯过程：

$$f(x) = b + \sum_{i=1}^{J} v_i h(x; u_i).$$

在零均值独立权重下，有限组函数
值是联合高斯的，且

$$m(x)=\mathbb{E}[f(x)]=0,$$
$$k(x,x')=\mathbb{E}[f(x)f(x')].$$

RBF 核是平稳的：行为只依赖于 $x-x'$。神经网络
核是非平稳的，因此函数类可以在
输入空间中变化。
:::

::: {.slide title="回顾（Recap）"}
- 高斯过程 = 由均值 +
  核定义的函数上的分布。
- 有限维边缘 = 多元高斯；这正是
  使高斯过程可处理的原因。
- 核设计 = 函数类设计（光滑性、
  周期性、ARD、深度核，……）。
- 后验推断（下一套幻灯片）是闭式
  高斯算术。
:::
