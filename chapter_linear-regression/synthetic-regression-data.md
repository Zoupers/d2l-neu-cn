```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 合成数据（Synthetic Data）
:label:`sec_synthetic-regression-data`

现实世界的数据集（dataset）杂乱，更糟的是，它们从不附带答案：在真实房价记录上训练（training）一个新算法（algorithm），得到权重（weight）向量（vector） $\hat{\mathbf{w}}$ 之后，无从得知真正的数据生成参数（parameter） $\mathbf{w}^*$，也无从得知不可约噪声下限（irreducible noise floor）。在把一份实现（implementation）用到真实数据上之前，有经验的研究者会先在由已知真实模型（ground-truth model）生成的*合成数据*（synthetic data）上检验它。

在合成数据集上，我们控制特征（feature）分布（distribution）、真实权重 $\mathbf{w}^*$ 与偏置（bias） $b^*$、样本量（sample size） $n$ 以及噪声水平 $\sigma$。这就给代码两项直接的检验：学到的参数 $(\hat{\mathbf{w}}, \hat{b})$ 是否趋近 $(\mathbf{w}^*, b^*)$，以及最终损失（loss）与理论上的噪声下限 $\frac{1}{2}\sigma^2$ 相比如何。本节构造后面三节一直要用的合成数据集，查看它的散点图（scatter plot），并计算最小二乘（least squares）拟合，作为参照基准（benchmark）。

```{.python .input #synthetic-regression-data}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #synthetic-regression-data}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #synthetic-regression-data}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #synthetic-regression-data}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 生成数据（Generating the Data）

为了让可视化（visualization）毫不费力，同时练习多特征的矩阵（matrix）代数，我们生成 $n = 1{,}000$ 个训练样本（example），特征个数为 $d = 2$。我们抽取设计矩阵（design matrix） $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$，其中的元素（entry）相互独立（independent），且服从标准正态（standard normal） $X_{ij} \sim \mathcal{N}(0, 1)$，再由线性模型（linear model）生成标签（label）

$$\mathbf{y} = \mathbf{X} \mathbf{w}^* + b^* + \boldsymbol{\epsilon},$$

所用的真实参数是

$$\mathbf{w}^* = (2,\, -3.4)^\top, \qquad b^* = 4.2,$$

再加上加性高斯噪声（additive Gaussian noise） $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$，标准差（standard deviation） $\sigma = 0.01$。请注意，信号（signal） $(\mathbf{X}\mathbf{w}^* + b^*)$ 的变化幅度有好几个单位，而噪声 $\sigma = 0.01$ 比它小上百倍——因此任何一个正常的优化器（optimizer）都应当把 $\mathbf{w}^*$ 和 $b^*$ 恢复到千分之几以内。

:begin_tab:`jax`
因为 JAX 使用显式（explicit）的函数式伪随机键（functional pseudorandom key）（:numref:`sec_ndarray`），我们的数据生成器（generator）要多接收一个实参（argument） `key`，它取自有状态（stateful）的键辅助函数 `d2l.get_key`。
:end_tab:

```{.python .input #synthetic-regression-data-generating-the-data-1}
%%tab pytorch, mxnet
def synthetic_data(w, b, noise, n):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    X = d2l.randn(n, len(w))
    eps = d2l.randn(n, 1) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

```{.python .input #synthetic-regression-data-generating-the-data-1}
%%tab tensorflow
def synthetic_data(w, b, noise, n):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    X = tf.random.normal((n, w.shape[0]))
    eps = tf.random.normal((n, 1)) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

```{.python .input #synthetic-regression-data-generating-the-data-1}
%%tab jax
def synthetic_data(w, b, noise, n, key):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    key1, key2 = jax.random.split(key)
    X = jax.random.normal(key1, (n, w.shape[0]))
    eps = jax.random.normal(key2, (n, 1)) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

用 $\mathbf{w}^* = (2, -3.4)$、$b^* = 4.2$ 和 $\sigma = 0.01$ 抽取 $2{,}000$ 个样本：前 $1{,}000$ 个留作训练，其余 $1{,}000$ 个留作验证集（validation set）。这些验证样本来自完全相同的分布，但在拟合（fitting）时从未被用到，因此在它们上面计算损失，就能看出模型对未见数据预测得有多准——这一区别我们将在 :numref:`sec_generalization_basics` 中仔细考察。

```{.python .input #synthetic-regression-data-generating-the-dataset-2}
%%tab pytorch, tensorflow, mxnet
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = synthetic_data(w_star, b_star, noise, 2000)
```

```{.python .input #synthetic-regression-data-generating-the-dataset-2}
%%tab jax
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = synthetic_data(w_star, b_star, noise, 2000, d2l.get_key())
```

`X` 的每一行（row）存放一个二维特征向量，`y` 的每一行存放对应的标量（scalar）标签。查看第一个样本，并反推出它的噪声 $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$，立刻就能做一次健全性检查（sanity check）。

```{.python .input #synthetic-regression-data-generating-the-dataset-3}
x, label = X[0], y[0, 0]
eps = label - (d2l.reduce_sum(w_star * x) + b_star)
print(f'features: ({float(x[0]):.4f}, {float(x[1]):.4f})')
print(f'label: {float(label):.4f}, noise: {float(eps):.4f}')
```

对第一个样本，请用手核验：$2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ 与 $y^{(1)}$ 一致，差别只是一个微小的 $\mathcal{N}(0, 0.01^2)$ 扰动（perturbation）。

## 查看数据（Inspecting the Data）

在拟合任何模型之前，先分别把标签 $y$ 对每一个特征 $x_1$ 和 $x_2$ 作图：

```{.python .input #synthetic-regression-data-inspecting-the-data}
d2l.set_figsize((7, 2.5))
_, axes = d2l.plt.subplots(1, 2, sharey=True)
for j, ax in enumerate(axes):
    ax.scatter(d2l.numpy(X[:1000, j]), d2l.numpy(y[:1000, 0]), s=2)
    ax.set_xlabel(f'$x_{j + 1}$')
    ax.set_ylabel('$y$' if j == 0 else '')
```

每张散点图都显示出符号符合预期的清晰线性趋势（linear trend）：$y$ 随 $x_1$ 上升（斜率（slope）为 $+2$），随 $x_2$ 下降得更陡（斜率为 $-3.4$）。$\sigma = 0.01$ 这么小，为什么每张二维散点图看起来是一条粗带，而不是一条极细的直线？因为只把 $y$ 对 $x_2$ 作图时，每个点在 $x_1$ 上的变化被忽略了：没画出来的那一项 $2 x_1$ 的标准差是 $2$，于是这些点的竖直位置铺开成一条宽达好几个单位的带子。观看一个多元（multivariate）关系的二维边缘（marginal）投影（projection）时，没画出来的坐标总会被折进表面上的竖直散布。

## 恢复参数（Recovering the Parameters）
:label:`subsec_synthetic-regression-data-recovery`

既然闭式（closed form）正规方程（normal equations）已经在 :numref:`subsec_linear-regression-analytic-solution` 里推导过，现在就用 `lstsq`，在增广（augmented）后的设计矩阵 $[\mathbf{X}, \mathbf{1}]$ 上，对这 1,000 个样本求出精确的最小二乘解 $(\hat{\mathbf{w}}, \hat{b})$。这就是有限样本（finite sample）下的金标准（gold standard）拟合，也是 :numref:`sec_linear_scratch` 里的小批量随机梯度下降（minibatch stochastic gradient descent, SGD）所要去匹配的：

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab pytorch
n = 1000                                          # The training examples
X1 = torch.cat((X[:n], torch.ones(n, 1)), 1)      # A column of ones for b
w_hat = torch.linalg.lstsq(X1, y[:n]).solution[:, 0]
```

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab tensorflow
n = 1000                                          # The training examples
X1 = tf.concat((X[:n], tf.ones((n, 1))), 1)       # A column of ones for b
w_hat = tf.linalg.lstsq(X1, y[:n], fast=False)[:, 0]
```

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab jax
n = 1000                                          # The training examples
X1 = jnp.concatenate((X[:n], jnp.ones((n, 1))), 1)  # A column of ones for b
w_hat = jnp.linalg.lstsq(X1, y[:n])[0][:, 0]
```

```{.python .input #synthetic-regression-data-recovering-the-parameters-1}
%%tab mxnet
n = 1000                                          # The training examples
X1 = mnp.concatenate((X[:n], mnp.ones((n, 1))), 1)  # A column of ones for b
w_hat = mnp.linalg.lstsq(X1, y[:n], rcond=None)[0][:, 0]
```

现在把实际的估计误差（estimation error）和预测的标准误差（standard error） $\sigma / \sqrt{n}$ 一起打印出来。

```{.python .input #synthetic-regression-data-recovering-the-parameters-2}
e_w = d2l.numpy(w_hat[:2] - w_star)
print(f'error in w: ({e_w[0]:.1e}, {e_w[1]:.1e})')
print(f'error in b: {float(w_hat[2] - b_star):.1e}')
print(f'standard error: {noise / n ** 0.5:.1e}')
```

即便 `lstsq` 把经验损失（empirical loss）解到了机器精度（machine precision），$(\hat{\mathbf{w}}, \hat{b})$ 和真实的 $(2, -3.4, 4.2)$ 从小数点后第四位起就不相同。这一微小差异是*统计估计误差*（statistical estimation error），而不是数值误差（numerical error）：那 1,000 次抽出的噪声 $\boldsymbol{\epsilon}$ 恰好与 $\mathbf{X}$ 的各列（column）略有相关（correlation），使最小二乘平面倾斜了一个量级为 $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ 的量（练习 :exref:`ex_synthetic-regression-data-recovery-under-noise`）。这是数据本身的极限，不是求解器（solver）的极限：从这 1,000 个带噪声的点算出的任何无偏估计量（unbiased estimator），期望平方误差（expected squared error）都不会更小，这就是*克拉美–拉奥下界*（Cramér–Rao bound）；尽管单次运行仍可能靠运气离真值更近。而正如练习 :exref:`ex_synthetic-regression-data-misspecified` 所探讨的，当真实的数据生成函数是非线性（nonlinear）的，最小二乘求出的是它在这个特征分布上最好的线性近似（linear approximation）。

## 小结

由已知线性模型 $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ 生成合成数据，其中 $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$、$\sigma = 0.01$，就得到真实数据所没有的两项定量检验：不可约损失下限（loss floor） $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$，以及已知的真实参数。把 $y$ 对单个坐标 $x_j$ 作图，会把没画出来的特征的变化折进竖直方向的展宽，于是一张几乎没有噪声的平面变成一条很宽的二维带子。即便精确的最小二乘求解器，也会偏离 $(\mathbf{w}^*, b^*)$，偏离量是量级为 $\sigma/\sqrt{n}$ 的统计估计误差（$n = 1{,}000$ 时 $\approx 3 \times 10^{-4}$），这就为下一节的迭代优化（iterative optimization）定下了要达到的精度。

## 练习

1. [code] **噪声下的恢复。** ● 对下面每一种设定，在 1,000 个相互独立的数据集上重复 :numref:`subsec_synthetic-regression-data-recovery` 的最小二乘拟合，并测量第一个权重的估计误差 $\hat{w}_1 - w_1^*$ 的标准差。
    1. 在 1,000 个训练样本下，令 `noise` 取遍 $\{0.001, 0.01, 0.1, 1\}$；在 `noise=0.01` 下，令训练样本数 $n$ 取遍 $\{10, 100, 1{,}000, 10{,}000\}$。在对数坐标轴（logarithmic axes）上，把两项测量都对照预测 $\sigma/\sqrt{n}$ 作图。
    1. 找出测量值与 $\sigma/\sqrt{n}$ 相差不超过 10% 的最小 $n$，并说明样本更少时，这个预测背后的哪一个近似不再成立。
    1. 记 $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$、$\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$、$\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$。由正规方程证明 $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$，并由此推出 $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$。然后生成相关特征 $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$，其中 $x_1$ 与 $z$ 相互独立且服从标准正态，$\rho \in \{0, 0.9, 0.99\}$。用这个公式预测 $\hat{w}_1$ 的标准误差，做数值核验，并解释为什么对从同一分布新抽出的样本，预测 $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$（其中 $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$）在权重并不准确时仍然准确。
   :exlabel:`ex_synthetic-regression-data-recovery-under-noise`

1. [code] **一个拟合不上的模型。** ● 给每一个标签加上项 $c\,x_1^2$，取 $c = 0.5$，使标签不再是特征的线性函数，并按本节的做法用最小二乘拟合线性模型。
    1. 利用 $\mathbb{E}[x_1^2] = 1$ 和 $\mathbb{E}[x_1^3] = 0$，预测 $\hat{w}_1$、$\hat{w}_2$ 和 $\hat{b}$ 中哪些会偏离真实值，大约偏离多少。
    1. 对训练样本数 $n \in \{100, 1{,}000, 10{,}000\}$ 核验这一预测。哪些估计误差随 $n$ 增大而缩小，哪些不缩小，缩小的那些与 $\sigma/\sqrt{n}$ 相比如何？
    1. 一项检验只要参数误差超过 $10^{-3}$（大约三倍标准误差）就报警；在本节的数据上，正确的实现会通过这项检验。在这些数据上，它会不会把正确的实现判成有错？请解释：当模型与数据不相符时，这种检验的通过或失败能告诉你什么。
   :exlabel:`ex_synthetic-regression-data-misspecified`

1. **损失下限及其波动（fluctuation）。** 下一节用验证损失来评判一次训练，也就是 1,000 个验证样本上 $\frac{1}{2}(\hat{y} - y)^2$ 的平均。
    1. 证明：参数取真实值的模型，在一个新样本上的期望损失是 $\sigma^2/2$，而且任何其他参数的期望损失都不会更小。这就是一次正确的训练最终趋平所在的下限。
    1. 对 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，有 $\mathbb{E}[\epsilon^4] = 3\sigma^4$。计算单个样本的损失 $\frac{1}{2}\epsilon^2$ 的标准差，并由此得到真实参数在 $n' = 1{,}000$ 个样本上的验证损失的标准误差，表示成这条下限的一个比例。
    1. [code] 在许多相互独立的验证集上评估真实参数，以核验这两个数。再用 (a) 的结果，找出使期望损失升高一个验证损失标准误差所需的最小参数误差，并与上一题里 $10^{-3}$ 的参数误差阈值（threshold）相比较。
   :exlabel:`ex_synthetic-regression-data-loss-floor`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/6662)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/6663)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/6664)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17975)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.2]{.kicker}

合成回归（regression）数据：真实值核验<br>
**已知参数 · 高斯生成器 · 噪声下限 · 统计估计误差**
:::
:::

::: {.slide title="为什么要在合成数据上调试机器学习（machine learning）代码？"}
[调试的两难]{.kicker}

::: {.cols .vc}
::: {.col}
- **现实中的歧义：**损失在真实数据上进入平台（plateau）时，到底是模型误设（misspecification），是标签被污染了，还是代码里藏着一个不报错的缺陷？
- **受控的真实值：**按 $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ 生成数据，其中 $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$、$\sigma = 0.01$，线性模型与平方损失（squared loss）在构造上就是统计最优（statistically optimal）的。
- **定量的对错裁决（pass/fail oracle）：**只要没有达到损失下限 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$，或者没有在 $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ 以内恢复 $(\mathbf{w}^*, b^*)$，就可以判定代码有错。
:::

::: {.col .fig .big}
@fig:ch02-lr-synth-oracle
:::
:::
:::

::: {.slide title="真实的数据生成过程"}
[数学设定]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}, \qquad X_{ij} \sim \mathcal{N}(0, 1), \quad \epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$$

- **真实参数与高信噪比（signal-to-noise ratio, SNR）：**权重 $\mathbf{w}^* = (2, -3.4)^\top$，偏置 $b^* = 4.2$，信号的标准差 $\sqrt{2^2 + (-3.4)^2} \approx 3.94$（是噪声 $\sigma = 0.01$ 的 $400\times$）。
- **训练与验证的划分：**抽取 $2{,}000$ 个独立同分布（independent and identically distributed, i.i.d.）样本，得到 $1{,}000$ 个用于拟合的训练样本，以及 $1{,}000$ 个用于样本外（out-of-sample）评估的验证样本。
:::

::: {.col .fig}
@fig:ch02-lr-synth-dgp
:::
:::
:::

::: {.slide title="实现合成数据生成器"}
[向量化（vectorized）的数据生成]{.kicker}

::: {.cols .vc}
::: {.col}
@synthetic-regression-data-generating-the-data-1

- **显式的列形状 `(-1, 1)`：**把 `w` 重塑为 `(d, 1)`，`matmul(X, w)` 才会得到 `(n, 1)` 的列，与形状为 `(n, 1)` 的 `eps` 一致，以免酿成 `(n, n)` 的外和（outer sum）广播（broadcasting）灾难。
:::

::: {.col .fig}
@fig:ch02-lr-synth-shapes
:::
:::
:::

::: {.slide title="JAX 中显式拆分伪随机数生成器（pseudorandom number generator, PRNG）的键" only="jax"}
[无状态随机性（stateless randomness） · JAX]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #synthetic-regression-data-exercises}
key1, key2 = jax.random.split(key)
X = jax.random.normal(key1, (n, w.shape[0]))
eps = jax.random.normal(key2, (n, 1)) * noise
```

- **为什么要拆分键：**把*同一个* `key` 同时传给 `X` 和 `eps`，就会抽到完全相同的正态随机变量（random variable）；`jax.random.split` 会确定性地分叉出相互独立的子键（subkey） `key1` 和 `key2`。
:::

::: {.col .fig}
@fig:ch02-lr-jax-key-split
:::
:::
:::

::: {.slide title="查看生成的张量（tensor）和抽到的噪声"}
[健全性检查]{.kicker}

我们抽取 $2{,}000$ 个样本，并查看第一个训练样本对 $(\mathbf{x}^{(1)}, y^{(1)})$ 以及它抽到的噪声 $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$：

@synthetic-regression-data-generating-the-dataset-2

@synthetic-regression-data-generating-the-dataset-3

::: {.d2l-note}
请直接核验这道算术：$2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ 与观测到的标签 $y^{(1)}$ 一致，差别只是量级为 $\sigma = 0.01$ 的微小高斯扰动 $\epsilon^{(1)}$。
:::
:::

::: {.slide title="为什么二维边缘散点图看起来像一条粗带"}
[几何直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$\sigma = 0.01$ 已经很小，为什么把 $y$ 对 $x_1$ 和 $x_2$ 作图，看到的却是宽达好几个单位的厚竖直云团，而不是极细的直线？

- **遗漏变量（omitted variable）的投影：**在三维空间 $(x_1, x_2, y)$ 里，$1{,}000$ 个点中除了少数几个，都落在倾斜平面 $y = 2x_1 - 3.4x_2 + 4.2$ 上下 $\pm 0.03$（$3\sigma$）以内。
- **没画出的特征的方差（variance）：**投影到 $(x_2, y)$ 时，每个点没画出的坐标 $2x_1 \sim \mathcal{N}(0, 4)$ 被折进竖直方向的展宽（$\textrm{std} = 2.0$）；投影到 $(x_1, y)$ 时，折进去的是 $-3.4x_2$（$\textrm{std} = 3.4$）。
:::

::: {.col .fig}
@!synthetic-regression-data-inspecting-the-data
:::
:::

::: {.d2l-note .rule}
多元函数的二维边缘散点图，总会把没画出的特征的变化折进竖直方向的散布。
:::
:::

::: {.slide title="真实参数不可约的损失下限"}
[理论基准]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[L(\mathbf{w}^*, b^*)\bigr] = \frac{1}{2}\,\mathbb{E}\bigl[(-\epsilon)^2\bigr] = \frac{\sigma^2}{2} = 5 \times 10^{-5}$$

- **不可约噪声下限：**以后抽出的噪声 $\epsilon \sim \mathcal{N}(0, \sigma^2)$ 与 $\mathbf{x}$ 相互独立，因此*没有*任何一个预测器（predictor）能让期望验证损失低于 $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$。
- **有限样本下的波动：**在 $n' = 1{,}000$ 个验证样本上，$\frac{1}{2}\epsilon^2$ 的样本平均在 $5 \times 10^{-5}$ 附近波动，标准误差为 $\sigma^2/\sqrt{2n'} \approx 2.2 \times 10^{-6}$。
:::

::: {.col .fig}
@fig:ch02-lr-noise-floor
:::
:::
:::

::: {.slide title="恢复之一：估计误差与噪声成线性"}
[统计恢复分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = \bigl(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\bigr)^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$$

- **信号抵消：**把 $\mathbf{y} = \tilde{\mathbf{X}}\tilde{\mathbf{w}}^* + \boldsymbol{\epsilon}$ 代入正规方程，真实参数向量 $\tilde{\mathbf{w}}^*$ 就被消掉。
- **无偏性与无噪声极限：**因为 $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$，$\hat{\tilde{\mathbf{w}}}$ 是无偏的（$\mathbb{E}[\hat{\tilde{\mathbf{w}}}] = \tilde{\mathbf{w}}^*$），并且当 $\sigma = 0$ 时，能把 $\tilde{\mathbf{w}}^*$ 恢复到机器精度。
:::

::: {.col .fig}
@fig:ch02-lr-recovery-decomp
:::
:::
:::

::: {.slide title="恢复之二：各向同性（isotropic）特征使 X̃ᵀX̃ ≈ nI"}
[格拉姆矩阵（Gram matrix）上的大数定律（law of large numbers）]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} \approx \mathbf{I}_3 \quad\Longrightarrow\quad \hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* \approx \frac{1}{n}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$$

- **对角元的集中（concentration）：**样本方差 $\frac{1}{n}\sum_{i=1}^n (x_j^{(i)})^2$ 紧紧集中在 $\mathbb{E}[x_j^2] = 1$ 附近。
- **非对角元的解耦（decoupling）：**样本交叉乘积 $\frac{1}{n}\sum_{i=1}^n x_j^{(i)} x_k^{(i)}$ 集中在 $\mathbb{E}[x_j x_k] = 0$ 附近，于是三个参数误差彼此解耦。
:::

::: {.col .fig}
@fig:ch02-lr-gram-concentration
:::
:::
:::

::: {.slide title="恢复之三：σ/√n 的标准误差下限"}
[统计极限]{.kicker}

::: {.cols .vc}
::: {.col}
$$\operatorname{SE}(\hat{w}_j) = \operatorname{SE}(\hat{b}) \approx \frac{\sigma}{\sqrt{n}} = \frac{0.01}{\sqrt{1000}} \approx 3.16 \times 10^{-4}$$

- **按样本量的平方根缩放：**要把估计误差减小 $10\times$，训练样本需要增加 $100\times$（$n = 100{,}000$）；而把 $\sigma$ 减小 $10\times$，误差会立刻减小 $10\times$。
- **精确的协方差（covariance）：**特征共线（collinear）时，$\operatorname{Cov}(\hat{\tilde{\mathbf{w}}} \mid \tilde{\mathbf{X}}) = \sigma^2 (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ 会变大。
:::

::: {.col .fig}
@fig:ch02-lr-se-scaling
:::
:::
:::

::: {.slide title="在代码中核验最小二乘参照拟合"}
[金标准基准]{.kicker}

::: {.cols .vc}
::: {.col}
我们在 $n = 1{,}000$ 个训练样本上用 `lstsq` 求解正规方程，并把实际的参数误差与 $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ 相比较：

@synthetic-regression-data-recovering-the-parameters-1

@synthetic-regression-data-recovering-the-parameters-2

- **对错容差（tolerance）：**本章任何一个已经收敛（convergence）的迭代优化器，都必须落在 $(\mathbf{w}^*, b^*)$ 的 $\sim 10^{-3}$（$\approx 3\text{ SE}$）以内。
:::

::: {.col .fig}
@fig:ch02-lr-lstsq-reference
:::
:::
:::

::: {.slide title="概念检查：损失下限、样本量与共线性"}
[检查你的理解]{.kicker}

预测这个合成基准的每一处改动会带来什么定量影响：

1. **样本量与噪声：**当 (a) $n = 100, \sigma = 0.01$，以及 (b) $n = 1{,}000, \sigma = 0.1$ 时，$\hat{w}_1$ 的标准误差是多少？
2. **误设的二次项（quadratic term）：**设真实标签由 $y = 2x_1 - 3.4x_2 + 4.2 + 0.5x_1^2 + \epsilon$ 生成，其中 $x_1, x_2 \sim \mathcal{N}(0, 1)$，而我们拟合线性模型 $\hat{y} = w_1 x_1 + w_2 x_2 + b$。当 $n \to \infty$ 时，哪个参数会吸收模型里没有的 $0.5x_1^2$ 这一项？
3. **相关特征：**若 $x_2 = 0.99 x_1 + \sqrt{1 - 0.99^2}\,z$，为什么单个权重误差 $|\hat{w}_j - w_j^*|$ 会膨胀 $\sim 7\times$，而同一分布上新测试点（test point）的预测 $\hat{\mathbf{w}}^\top\mathbf{x}$ 仍然准确？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. (a) $\sigma / \sqrt{n} = 0.01 / \sqrt{100} = 10^{-3}$；(b) $0.1 / \sqrt{1000} \approx 3.16 \times 10^{-3}$。
2. 因为 $\mathbb{E}[x_1^2] = 1$，并且 $\mathbb{E}[x_1 \cdot x_1^2] = \mathbb{E}[x_1^3] = 0$，二次项 $0.5x_1^2$ 与 $x_1$ 和 $x_2$ 正交（orthogonal），但会把标签的均值上移 $+0.5$，因此 $\hat{b} \to 4.2 + 0.5 = 4.7$，而 $\hat{\mathbf{w}} \to (2, -3.4)^\top$。
3. 当 $x_1 \approx x_2$ 时，差的方向 $x_1 - x_2$ 方差很小（$1 - \rho = 0.01$），于是 $\operatorname{Var}(\hat{w}_1 - \hat{w}_2)$ 变大；但同一分布上的新测试点同样有 $x_1 \approx x_2$，它们只探测那个已经被很好地确定的和 $\hat{w}_1 + \hat{w}_2$。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 基准量 | 公式 / 定义 | 贯穿例子中的取值 | 在后文各节里的诊断作用 |
|---|---|---|---|
| **数据生成器** | $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ | $\mathbf{w}^* = (2, -3.4)^\top$、$b^* = 4.2$、$\sigma = 0.01$ | 真实线性试验台（testbed）（训练 $n = 1{,}000$，验证 $1{,}000$） |
| **不可约损失下限** | $\mathbb{E}[L(\mathbf{w}^*, b^*)] = \frac{1}{2}\sigma^2$ | $5 \times 10^{-5}$（去掉 $\frac{1}{2}$ 则为 $\sigma^2 = 10^{-4}$） | 训练损失曲线和验证损失曲线要到达的平台 |
| **估计误差** | $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ | $\sigma = 0$ 时精确为零 | 把统计噪声下限与优化误差（optimization error）分开 |
| **参数标准误差** | $\operatorname{SE}(\hat{w}_j) \approx \sigma / \sqrt{n}$ | $0.01 / \sqrt{1000} \approx 3.2 \times 10^{-4}$ | 给恢复出来的权重设定 $3\text{ SE} \approx 10^{-3}$ 的对错容差 |
:::
