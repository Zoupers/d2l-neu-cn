# 得分匹配与扩散模型（Score Matching and Diffusion Models）
:label:`sec_mdl-score-matching-diffusion-flow`

我们知道怎样把高斯噪声变成数据：积分逆向时间随机微分方程（reverse-time SDE），或积分概率流常微分方程（probability-flow ODE）。二者都只要一样东西作为回报，即它们访问的每一点上含噪数据的得分（score）$\nabla\log p_t$。对上一节的双模态混合，一个公式提供了它。图像带来样本，却没有公式。这里的样本是从那个混合抽出的 $4{,}096$ 次，代替一个图像训练集（training set）。我们必须学习一个场，而我们甚至不能在单独一点上求值它。

用最大似然（maximum likelihood）拟合密度再对它求导帮不上忙，因为一个灵活的密度——网络输出的指数——需要一个归一化常数（normalizing constant），即对整个空间的积分。Aapo Hyvärinen 在 2005 年观察到，得分不需要归一化子，并且一次分部积分（integration by parts）把未知的数据得分从目标里去掉 :cite:`Hyvarinen.2005`。Pascal Vincent 注意到更简单的一件事 :cite:`Vincent.2011`。含噪数据的得分，是对可能产生一个含噪点的干净点取平均后、指向那个干净点的方向。那个方向对每一个训练对都已知，因此普通最小二乘（least squares）只凭样本就能学到得分。

扩散模型（diffusion model）就是这样训练的：它们的标准损失（loss）——“预测你加上的噪声”——就是这一回归，带有一种特定的加权。它们两个最知名的采样器（sampler），DDPM 与 DDIM，也不带来新方程：每一个都离散化我们已经有的一个方程。一维高斯把每一条断言变成一个我们可以在混合检验它之前用手核对的数。

本节不训练任何网络。我们用最小二乘在一个噪声水平（noise level）上学得分，所用模型小到可以精确求解。然后在混合的精确得分上分析采样器，使得我们测量的每一个误差都是采样器自己的：先在单个噪声水平上，结果证明这不够，然后在所有水平上同时。有一次，靠近末尾，一个采样器跑在每一水平上由最小二乘拟合的得分上。网络及其误差是 :numref:`chap_diffusion` 的事，那一章建立在这里的三个结果上：Vincent 定理，DDPM 与 :numref:`sec_mdl-sdes` 的方差保持（variance-preserving）随机微分方程的等同，以及 DDIM 与 Euler 法的等同。Hyvärinen 恒等式的证明以及关于引导（guidance）的小节，第一遍阅读可以跳过。

```{.python .input #score-matching-diffusion-flow-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #score-matching-diffusion-flow-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #score-matching-diffusion-flow-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #score-matching-diffusion-flow-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 学习得分（Learning the Score）
:label:`sec_mdl-score-matching`

我们想要一个向量场（vector field）$\mathbf{s}_{\boldsymbol{\theta}}$，实践中是一个有 $d$ 个输入与 $d$ 个输出的网络，它逼近数据的得分，而我们只能抽取样本。第一项任务是一个把模型与真实场比较、并且我们能从样本求值的目标。

### 无需归一化子的目标（A Normalizer-Free Objective）

神经网络最灵活地通过能量定义密度：*基于能量的模型*（energy-based model）是
$p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$，
带有网络 $E_{\boldsymbol{\theta}}$ 与归一化子
$Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$
:cite:`LeCun.Chopra.Hadsell.ea.2006`。最大似然需要
$\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$，一个随 $\boldsymbol{\theta}$ 每一次更新而改变的 $d$ 维积分。关于 $\mathbf{x}$ 的得分看不见它：
$Z_{\boldsymbol{\theta}}$ 关于 $\mathbf{x}$ 是常数，因此
$\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$。

因此我们比较场而不是密度。以 $\nabla\log p$ 为数据的得分，**显式得分匹配**（explicit score matching）目标是两个场之间的均方距离，按数据所在之处加权：

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
= \tfrac{1}{2}\, \mathbb{E}_{\mathbf{x} \sim p}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla \log p(\mathbf{x}) \right\|^2 \right].
$$
:eqlabel:`eq_mdl-esm-objective`

它恰好在模型场等于数据有质量之处的数据得分时为零。当 $\mathbf{s}_{\boldsymbol{\theta}}$ 是密度 $q$ 的得分时，这就是 :numref:`sec_mdl-fisher-divergence` 的费舍尔散度（Fisher divergence），那里也讨论这样的散度能看见什么、不能看见什么。这里 $\mathbf{s}_{\boldsymbol{\theta}}$ 可以是任何向量场，因为有 $d$ 个输出的网络不必是任何东西的梯度。目标已经去掉归一化子，但它仍含有 $\nabla \log p$，那个我们不知道的场。Hyvärinen 的分部积分把它去掉。

**命题（Hyvärinen 恒等式）。** *设 $p$ 是光滑正密度，$\mathbf{s}_{\boldsymbol{\theta}}$ 是光滑向量场，并且当 $\|\mathbf{x}\| \to \infty$ 时 $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$，下面所有期望有限。则*

$$
J_{\mathrm{ESM}}(\boldsymbol{\theta})
= \mathbb{E}_{\mathbf{x} \sim p}
\left[\, \tfrac{1}{2} \| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \|^2
+ \nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \right] + C,
$$
:eqlabel:`eq_mdl-hyvarinen`

*其中 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$ 是散度（divergence），并且 $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ 不依赖于 $\boldsymbol{\theta}$。*

**证明。** 展开 :eqref:`eq_mdl-esm-objective` 中的平方。项 $\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ 是常数 $C$，项 $\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 原样出现在 :eqref:`eq_mdl-hyvarinen` 中，剩下的是变换交叉项。在一维，

$$
-\mathbb{E}_{x \sim p}\left[ s_{\boldsymbol{\theta}}(x)\, (\log p)'(x) \right]
= -\int s_{\boldsymbol{\theta}}(x)\, \frac{p'(x)}{p(x)}\, p(x)\, dx
= -\int s_{\boldsymbol{\theta}}(x)\, p'(x)\, dx,
$$

并且用边界项 $\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ 分部积分，留下 $+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$。这是 :numref:`sec_mdl-stein-discrepancy` 的 Stein 恒等式 $\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$：导数已经从未知密度移到模型上。在 $d$ 维，对每一个坐标 $i$ 应用同一步，用 $s_i$ 代替 $s_{\boldsymbol{\theta}}$、用 $\partial_i p$ 代替 $p'$，先对 $x_i$ 积分；Fubini 定理在所述可积性下允许这样做。对 $i$ 求和，交叉项变成 $\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$。$\blacksquare$

:eqref:`eq_mdl-hyvarinen` 右边的每一项都是 $p$ 下某个我们对给定模型可以求值的量的期望，因此样本平均估计它，没有 $Z_{\boldsymbol{\theta}}$，也没有 $\nabla \log p$。右边叫做**隐式得分匹配**（implicit score matching）。

一个高斯表明恒等式有效。设数据为 $x \sim \mathcal{N}(0, v)$，其得分是 $-x/v$，并取单参数模型 $s_w(x) = -x/w$。则 $\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$，因此隐式目标是 $J(w) = v/(2w^2) - 1/w$。它的导数 $-v/w^3 + 1/w^2$ 在 $w = v$ 处消失：目标从未看见数据得分，仍返回方差。常数也一致。在极小值处 $J(v) = -1/(2v)$，并且 $C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$，因此显式目标在那里是 $J(v) + C = 0$，正如模型匹配数据时必须的那样。

实践中期望是样本平均。让我们把 $J$ 中的 $v$ 换成从 $\mathcal{N}(0, 2)$ 的 $10{,}000$ 次抽取上 $x^2$ 的均值，并在 $w$ 的网格上极小化。极小化点于是是那个样本均值，其标准误差是 $v\sqrt{2/10^4} \approx 0.03$，因此我们应当看见 $2$，上下差百分之几。

```{.python .input #mdl-score-matching-diffusion-flow-a-normalizer-free-objective}
rng = np.random.default_rng()
v = 2.0
x = rng.normal(0.0, np.sqrt(v), 10000)        # data x ~ N(0, v)
w = np.linspace(0.5, 4.0, 701)                # model s_w(x) = -x / w
J_ism = (x**2).mean() / (2 * w**2) - 1 / w    # E[s_w^2 / 2 + s_w']
print(f'implicit score matching picks w = {w[J_ism.argmin()]:.2f}  (v = {v})')
```

我们确实看见了。:eqref:`eq_mdl-hyvarinen` 的两项互相拉扯，而高斯显示怎样。散度项 $-1/w$ 奖励一个在样本处指向内侧的场，即数据所在之处的一个汇，并且汇越陡奖励越多。平方范数 $x^2/(2w^2)$ 阻止场无界增长。平衡坐在真实方差处。

隐式得分匹配有两个极限。证明需要边界项消失。对有界区间上的数据它不消失，隐式目标于是挑出错误的场。第二个极限是代价。散度是雅可比矩阵（Jacobian）的迹（trace），$\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$。精确计算它，雅可比矩阵每一行需要一次反向模式传播，总共 $d$ 次，而对图像 $d$ 以百万计。Hutchinson 估计器（Hutchinson's estimator）（:numref:`sec_mdl-continuous-normalizing-flows`）用每个随机方向一次向量–雅可比积（vector–Jacobian product）替换迹，但它加上方差。去噪得分匹配完全避开迹。

### 去噪得分匹配（Denoising Score Matching）
:label:`sec_mdl-denoising-score-matching`

我们想要一个没有迹的目标，并且我们想要采样器将需要它的地方的得分，其中包括靠近数据但不在数据上的点。匹配*含噪*数据的得分同时满足这两项要求。用尺度 $\sigma$ 的高斯噪声扰动每一个样本：

$$
\begin{aligned}
\tilde{\mathbf{x}} &= \mathbf{x} + \sigma \boldsymbol{\epsilon}, \qquad
\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \\
p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) &= \mathcal{N}(\tilde{\mathbf{x}};\, \mathbf{x},\, \sigma^2 \mathbf{I}).
\end{aligned}
$$

含噪边缘 $p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$ 是被高斯模糊的数据密度，并且当 $\sigma$ 收缩时它趋近 $p$。它的得分与数据得分一样未知。然而*条件*的得分由高斯密度的对数得出：

$$
\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})
= \frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2}
= -\frac{\boldsymbol{\epsilon}}{\sigma}.
$$
:eqlabel:`eq_mdl-dsm-target`

这个向量从含噪观测指向产生它的干净样本，并且对我们生成的每一对它都已知。**去噪得分匹配**（denoising score matching, DSM）用它作为回归目标：

$$
\begin{aligned}
J_{\mathrm{DSM}}(\boldsymbol{\theta})
&= \tfrac12\,\mathbb{E}_{\mathbf{x} \sim p,\ \tilde{\mathbf{x}} \sim p_\sigma(\cdot \mid \mathbf{x})} \\
&\quad \left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})
- \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \right\|^2 \right].
\end{aligned}
$$
:eqlabel:`eq_mdl-dsm-loss`

损失要求网络只从含噪点预测回到一个它看不见的干净点的方向。目标依赖于干净点，而我们想要的得分只依赖于含噪点。最小二乘把二者连起来，因为它拟合目标的条件均值。下面的引理陈述这一事实。它是初等的，本节与下一节都建立在它之上；下一节把它用到速度上。

**引理（向条件均值的回归）。** *设 $(X, Y)$ 联合分布且 $\mathbb{E}\|Y\|^2 < \infty$，并设 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$。则对每一个满足 $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$ 的可测 $\mathbf{v}$，*

$$
\mathbb{E} \left\| \mathbf{v}(X) - Y \right\|^2
= \mathbb{E} \left\| \mathbf{v}(X) - \mathbf{m}(X) \right\|^2
+ \mathbb{E} \left\| Y - \mathbf{m}(X) \right\|^2.
$$
:eqlabel:`eq_mdl-regression-lemma`

*第二项不涉及 $\mathbf{v}$：对照含噪目标 $Y$ 极小化最小二乘损失，与对照条件均值 $\mathbf{m}(X)$ 极小化它是同一问题，只差一个加性常数。*

**证明。** 插入 $\pm\mathbf{m}(X)$ 并展开。交叉项是 $2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$。由塔式法则（tower rule）$\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$（:numref:`sec_mdl-joint-distributions`），我们可以先在 $X$ 固定时对 $Y$ 取平均，而 $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ 使交叉项消失。$\blacksquare$

**命题（Vincent 定理）。** *设加噪核 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 关于 $\tilde{\mathbf{x}}$ 可微，并且梯度与对 $\mathbf{x}$ 的积分可交换（对高斯核二者都成立），并设 DSM 目标与 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ 有有限二阶矩。则*

$$
J_{\mathrm{DSM}}(\boldsymbol{\theta})
= \tfrac12\,\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2 \right] + C,
$$

*其中 $C$ 不依赖于 $\boldsymbol{\theta}$。右边是 $p_\sigma$ 的显式目标 :eqref:`eq_mdl-esm-objective`，因此含噪数据上的去噪与显式得分匹配有相同的极小化点与相同的梯度。*

**证明。** 用 $X = \tilde{\mathbf{x}}$ 与 $Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ 应用引理。剩下的是识别 $Y$ 的条件均值，而这一识别就是定理的内容：*边缘得分是条件得分的后验均值*。用贝叶斯法则写出后验 $p(\mathbf{x} \mid \tilde{\mathbf{x}})$，再交换梯度与积分，

$$
\begin{aligned}
\mathbb{E}\left[ Y \mid \tilde{\mathbf{x}} \right]
&= \int \frac{\nabla_{\tilde{\mathbf{x}}}\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}
\; \frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\, d\mathbf{x} \\
&= \frac{\nabla_{\tilde{\mathbf{x}}} \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})}
= \nabla \log p_\sigma(\tilde{\mathbf{x}}).
\end{aligned}
$$

$\blacksquare$

证明除可微性外没有用到高斯的任何性质，也没有用到数据分布的任何性质：对有限训练集，积分是求和，定理返回模糊后训练集的得分。这有一个令人清醒的后果。一个在每一个噪声水平都到达极小值的网络，以及一个无误差跟随其得分的采样器，会返回训练点而别无其他（练习 :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 取极限 $\sigma\to0$）。因此一个产生新样本的模型把它们归功于停在其极小值之前的回归，而不是归功于目标；:numref:`sec_diffusion-further-reading` 列出关于它何时如此的已知结果。选择高斯噪声，是因为它的条件得分 :eqref:`eq_mdl-dsm-target` 就是噪声本身，乘以 $-1/\sigma$。因此预测得分与预测噪声 $\boldsymbol{\epsilon}$ 是同一任务，而预测噪声的网络 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 定义得分模型 $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$。这一*噪声预测*（noise-prediction）形式是扩散模型所用的形式。

**例子：高斯。** 设数据再次为 $x \sim \mathcal{N}(0, v)$，在水平 $\sigma$ 加噪。含噪边缘是 $p_\sigma = \mathcal{N}(0, v + \sigma^2)$，得分为 $-\tilde x/(v + \sigma^2)$。两个高斯的贝叶斯法则给出干净点的后验，

$$
x \mid \tilde x \;\sim\; \mathcal{N}\Big(\frac{v}{v + \sigma^2}\,\tilde x,\ \frac{v \sigma^2}{v + \sigma^2}\Big),
$$

即含噪点朝数据均值的一次收缩，其散布不依赖于 $\tilde x$。本小节的每一条断言都变成一个公式。目标 $Y = (x - \tilde x)/\sigma^2$ 的条件均值是 $\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$，即边缘得分，正如 Vincent 定理所说。最好可能的均方误差，即 :eqref:`eq_mdl-regression-lemma` 的第二项，是目标的后验方差，$\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$。取 $v = 1$ 与 $\sigma = 0.5$，地板是 $4 - 0.8 = 3.2$，干净点的后验均值是 $0.8\,\tilde x$。在 $100{,}000$ 对上的一次蒙特卡洛（Monte Carlo）运行核对这两个数。

```{.python .input #mdl-score-matching-diffusion-flow-denoising-score-matching}
x, eps = rng.standard_normal((2, 100000))             # v = 1
xt, y = x + 0.5 * eps, -eps / 0.5                      # sigma = 0.5; DSM target y
print(f'mean squared error of the conditional mean -xt/1.25: {((y + xt / 1.25)**2).mean():.3f}'
      '  (floor 3.2)')
print(f'least-squares slope of x on xt: {(xt * x).mean() / (xt**2).mean():.3f}  (0.8)')
```

最好的回归函数在目标上有均方误差 $3.2$，而不是 $0$，因为许多干净点解释一个含噪点，而回归只能返回它们的平均。这里损失 $3.2$ 是完美拟合，损失为零不可能。斜率 $0.80$ 是收缩因子 $v/(v+\sigma^2)$。两项观察都不是高斯特有的。

斜率是 *Tweedie 公式*（Tweedie's formula）的一个实例，Robbins 发表它并把它归功于 Tweedie :cite:`Robbins.1956,Efron.2011`。重排 Vincent 恒等式 $\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$ 给出

$$
\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\, \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_mdl-tweedie`

平方误差下最好的去噪器把含噪点沿含噪数据的得分向上移动大小为 $\sigma^2$ 的一步（:numref:`fig_mdl-dyn-tweedie`）。对高斯它读作 $\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$，即刚才测到的斜率。

![混合 $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ 在 $\sigma = 0.5$ 加噪后的 Tweedie 公式。含噪观测 $\tilde{x}$ 位于含噪密度 $p_\sigma$ 的低密度谷里。干净点的后验是双模态但不对称的，而一步 $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ 落在它的均值 $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$ 上，即最优去噪器。](../img/mdl-dyn-tweedie.svg)
:label:`fig_mdl-dyn-tweedie`

地板也是一般的。在最优处，均方误差 $2J_{\mathrm{DSM}}$ 等于 $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$，即目标的平均后验方差，也是回归的*贝叶斯风险*（Bayes risk）。要计算它，把引理 :eqref:`eq_mdl-regression-lemma` 用到场 $\mathbf{v} = \mathbf{0}$，给出 $\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$。目标 $Y = -\boldsymbol{\epsilon}/\sigma$ 在 $d$ 维有 $\mathbb{E}\|Y\|^2 = d/\sigma^2$，并且它的条件均值是得分，因此

$$
\mathbb{E}\left\| Y - \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2
= \frac{d}{\sigma^2} - \mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma} \left\| \nabla \log p_\sigma(\tilde{\mathbf{x}}) \right\|^2 .
$$
:eqlabel:`eq_mdl-dsm-floor`

对高斯这再次是 $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$。观察到的损失还含有拟合自己的误差，因此应当对照这一地板而不是对照零来评判。

地板也说出在很小噪声水平上出了什么问题。对有光滑密度的数据，当 $\sigma \to 0$ 时它像 $d/\sigma^2$ 那样增长。目标 $-\boldsymbol{\epsilon}/\sigma$ 变得很大，而它平均到的得分保持有限均方。因此单个小噪声水平给出条件性很差的回归，其目标大多是噪声。

Tweedie 公式说出最好的去噪器把含噪点送到哪里。再对它求导一次，说出那个答案随含噪点改变有多快，而这原来限制含噪密度能弯曲得多锐。我们只需要这个界一次，在最后一小节，那里采样器被导向一个类别，但证明在这里只要几行，而后验就在我们面前。

**命题（含噪密度的曲率）。** *对任何数据分布与任何 $\sigma > 0$，*

$$
\nabla^2 \log p_\sigma(\tilde{\mathbf{x}})
= -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\, \textrm{Cov}\left[ \mathbf{x} \mid \tilde{\mathbf{x}} \right],
$$
:eqlabel:`eq_mdl-noised-curvature`

*因此 $-\nabla^2 \log p_\sigma$ 的任何特征值（eigenvalue）都不超过 $1/\sigma^2$。*

**证明。** 由 Tweedie 公式 :eqref:`eq_mdl-tweedie`，$\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$，因此剩下的是对后验均值 $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$ 求导。后验通过贝叶斯法则依赖于 $\tilde{\mathbf{x}}$，这给出 $\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$。用 $\nabla p = p\, \nabla \log p$ 在积分号下求导，后验均值的雅可比矩阵是

$$
\int \mathbf{x}\, \frac{(\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])^\top}{\sigma^2}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}
= \frac{1}{\sigma^2}\, \textrm{Cov}\left[ \mathbf{x} \mid \tilde{\mathbf{x}} \right].
$$

减去 $\tilde{\mathbf{x}}$ 的雅可比矩阵 $\mathbf{I}$ 并除以 $\sigma^2$，给出 :eqref:`eq_mdl-noised-curvature`。协方差是半正定（positive semidefinite）的，这给出界。$\blacksquare$

含噪密度不能比它自己的噪声弯曲得更锐：它的任何峰都不比模糊它的高斯更窄。对高斯数据，:eqref:`eq_mdl-noised-curvature` 的右边是 $-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$，即 $\log \mathcal{N}(0, v + \sigma^2)$ 的曲率，正如应当的那样。

### 一维中的最小二乘得分（A Least-Squares Score in One Dimension）

高斯有线性得分，单参数模型可以表示它。含噪对上的最小二乘也能恢复弯曲的得分吗？数据是上一节的混合，$p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$，在 $\sigma = 0.5$ 加噪。加噪给每一个分量的方差加上 $\sigma^2$，因此 $p_\sigma$ 再次是混合，分量方差为 $0.25 + 0.25 = 0.5$。如 :numref:`sec_mdl-score-function` 所导出，均值为 $\pm\mu$、共同分量方差为 $v$ 的对称混合有得分 $(\mu \tanh(\mu x/v) - x)/v$。取 $\mu = 2$ 与 $v = 0.5$，目标曲线是

$$
\nabla \log p_\sigma(\tilde x) = 4 \tanh(4 \tilde x) - 2 \tilde x .
$$

在每一个模态附近它接近 $-(\tilde x \mp 2)/0.5$，即单个分量的线性得分。在模态之间它从 $\tilde x = -0.45$ 处的约 $-2.9$ 升到 $\tilde x = 0.45$ 处的 $+2.9$，把点推出谷。

模型不是网络。它是 $17$ 个固定特征的线性组合，十六个宽度 $0.6$、中心在 $[-4.5, 4.5]$ 上的高斯凸起，加上恒等 $x$。我们选择它，因为拟合 DSM 损失 :eqref:`eq_mdl-dsm-loss` 于是是对 $(\tilde x, -\epsilon/\sigma)$ 的普通最小二乘，`np.linalg.lstsq` 精确求解它：拟合与得分之间的任何间隙都是采样误差，没有优化器可怪。抽取噪声不花代价，因此 $4{,}096$ 个干净点每一个被加噪四次。我们在这 $16{,}384$ 对上拟合模型，把它与解析得分比较，并在远离数据之外、在 $x = 8$ 处求值二者。打印的均方误差是 $2J_{\mathrm{DSM}}$，即回归引理所拆开的那个量。

```{.python .input #score-matching-diffusion-flow-dsm-train}
n, sigma = 4096, 0.5
def mixture_score(q, var, means=(-2.0, 2.0), ws=(0.5, 0.5)):   # analytic score, any level
    logw = np.stack([np.log(w) - (q - mu)**2 / (2 * var) for mu, w in zip(means, ws)])
    r = np.exp(logw - logw.max(0))                              # responsibilities, stable softmax
    return (r * np.stack([(mu - q) / var for mu in means])).sum(0) / r.sum(0)
def noisy_pairs(n, rng):                                        # n points of p, four noisings each
    x = np.repeat(rng.normal(4.0 * rng.integers(0, 2, n) - 2.0, 0.5), 4)   # x ~ p, the mixture
    eps = rng.standard_normal(x.size)
    return x + sigma * eps, -eps / sigma                        # the (input, target) pairs
centers = np.linspace(-4.5, 4.5, 16)
def features(q):                                                # identity + 16 bumps, width 0.6
    return np.column_stack([q, np.exp(-(q[:, None] - centers)**2 / 0.72)])
def fit(xt, y):                                                 # least squares = the regression
    return np.linalg.lstsq(features(xt), y, rcond=None)[0]
xt, y = noisy_pairs(n, rng)
w_ls = fit(xt, y)
s_hat = lambda q: features(q) @ w_ls
g = np.linspace(-8, 8, 16001); dg = g[1] - g[0]
p_sigma = 0.5 * (np.exp(-(g + 2)**2) + np.exp(-(g - 2)**2)) / np.sqrt(np.pi)  # var 0.5 each
floor = 1 / sigma**2 - (p_sigma * mixture_score(g, 0.5)**2).sum() * dg
excess = (p_sigma * (s_hat(g) - mixture_score(g, 0.5))**2).sum() * dg
print(f'mean squared error: fit {((s_hat(xt) - y)**2).mean():.2f}, exact score '
      f'{((mixture_score(xt, 0.5) - y)**2).mean():.2f}, population floor {floor:.2f}')
print(f'excess risk {excess:.3f}; fit at x = 8: {s_hat(np.array([8.0]))[0]:+.1f}, '
      f'exact score {4 * np.tanh(32) - 16:.0f} (no pairs there)')
grid = np.linspace(-4, 4, 201)
d2l.plot([xt[:600], grid, grid], [y[:600], 4 * np.tanh(4 * grid) - 2 * grid, s_hat(grid)],
         'noisy input', 'target and score', fmts=('.', '-', '--'),
         legend=['pairs', 'score of p_sigma', 'least-squares fit'], figsize=(5.5, 3))
```

图显示回归所看见的全部：一团目标 $-\epsilon/\sigma$ 的云，在每一个 $\tilde x$ 上散布若干个单位。穿过云的是它的条件均值，即 $p_\sigma$ 的得分，而最小二乘拟合落在它上面。打印结果跟随回归引理。总体地板 :eqref:`eq_mdl-dsm-floor`，这里是用求积算出的 $\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$，是 $2.11$。它是云绕曲线的均方竖直散布。拟合与精确得分都打印出在这一地板十分之一以内的均方误差，并且它们彼此吻合到约百分之一。二者都不必落在 $2.11$ 上，因为每一个都是对一对样本的平均，而这样的平均从一个样本到下一个会移动。把拟合与得分分开的是*超额风险*（excess risk），引理的第一项。它大约是 $0.01$，不到地板的百分之一。

最后一个数显示方法的极限。没有含噪对落在 $|\tilde x| \approx 5$ 之外，因此在 $x = 8$ 拟合是基外推到的任何值。打印值可能靠近精确的 $-12$，也可能远离它，而一次拟合不能告诉我们该期望哪一种。因此让我们把实验重复二十次，每一次用新鲜数据与新鲜噪声。我们记录精确得分的均方误差，看一个样本把它移动多远，以及拟合在两点的值：在 $x = 1$，右边模态的侧翼，那里对很多；以及在 $x = 8$，那里没有对。

```{.python .input #mdl-score-matching-diffusion-flow-a-least-squares-score-in-one-dimension-1}
runs = [noisy_pairs(n, rng) for _ in range(20)]                 # 20 fresh draws of data and noise
errs = np.array([((mixture_score(xt_r, 0.5) - y_r)**2).mean() for xt_r, y_r in runs])
W = np.array([fit(xt_r, y_r) for xt_r, y_r in runs])            # (20, 17) fitted weights
print(f'exact score over 20 draws: mean squared error {errs.mean():.2f}, sd {errs.std():.3f}')
for q in (1.0, 8.0):
    s_q = W @ features(np.array([q]))[0]
    print(f'fit at x = {q:.0f} over 20 draws: from {s_q.min():+.1f} to {s_q.max():+.1f} '
          f'(exact score {4 * np.tanh(4 * q) - 2 * q:+.1f})')
```

在二十次抽取上，精确得分的均方误差有标准差 $0.03$ 到 $0.05$。因此一对样本把地板给到百分之几，不能更好（练习 :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` 从单个样本得到同一数字）。在 $x = 1$，二十次拟合都停在精确得分 $+2.0$ 的约两成以内。在 $x = 8$ 它们散布在几十个单位上并取两种符号：在某些抽取里拟合得分是正的，指向离开数据。回归对它没有看见对的地方没有意见，却仍在那里返回一个数。最小二乘只在对落下的地方约束拟合，因此从远离数据处出发的采样器在那里遇见任意场。

## 用得分采样（Sampling with a Score）
:label:`sec_mdl-langevin-sampling`

上一节的采样器需要前向过程每一个噪声水平上的得分。只有一个水平上的得分，或 $p$ 本身的精确得分，我们仍能抽取样本，用一种完全不需要前向过程的方法。它带着 Paul Langevin 的名字，他在 1908 年用一个力加上随机踢描述流体中的粒子。

### Langevin 动力学（Langevin Dynamics）

想象一个粒子沿对数密度向上漂移，并被噪声推搡。漂移把它拉向高密度，噪声阻止它坍塌到一个模态上。**Langevin 动力学**（Langevin dynamics）是随机微分方程

$$
d\mathbf{X} = \tfrac{1}{2} \nabla \log p(\mathbf{X})\, dt + d\mathbf{W},
$$
:eqlabel:`eq_mdl-langevin`

其漂移是得分的一半，其噪声是标准布朗运动（Brownian motion）$\mathbf{W}$。断言是 $p$ 是它的平稳律（stationary law）。

对高斯 $p = \mathcal{N}(0, v)$，得分为 $-x/v$，我们已经知道这一点。则 :eqref:`eq_mdl-langevin` 读作 $dX = -\tfrac{X}{2v}\, dt + dW$，一个 Ornstein–Uhlenbeck 过程。OU 过程 $dX = -\theta X\, dt + g\, dW$ 有平稳律 $\mathcal{N}(0, g^2/(2\theta))$（:numref:`sec_mdl-ornstein-uhlenbeck`），而这里 $\theta = 1/(2v)$ 与 $g = 1$ 给出方差 $v$。命题把这一点推广到得分至多线性增长的光滑目标。

**命题（平稳性）。** *设 $p$ 是光滑正密度，其得分 $\nabla \log p$ 局部 Lipschitz 并且至多线性增长，因此 :eqref:`eq_mdl-langevin` 有唯一不爆炸的解，并且它的 Fokker–Planck 方程对每一个初始密度有唯一解。若 $\mathbf{X}_0 \sim p$，则对所有 $t \ge 0$ 有 $\mathbf{X}_t \sim p$。*

**证明。** 对带单位扩散的随机微分方程 $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$，$\mathbf{X}_t$ 的密度 $q_t$ 求解 Fokker–Planck 方程 $\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$（:numref:`sec_mdl-fokker-planck`）。代入 $\mathbf{b} = \tfrac12 \nabla \log p$ 与 $q = p$，并用 $p\, \nabla \log p = \nabla p$：

$$
-\nabla \cdot \left( \tfrac{1}{2}\, p\, \nabla \log p \right) + \tfrac{1}{2} \Delta p
= -\tfrac{1}{2} \nabla \cdot (\nabla p) + \tfrac{1}{2} \Delta p = 0.
$$

因此 $q_t \equiv p$ 以初始密度 $p$ 求解方程。唯一性把“$p$ 求解方程”变成“$\mathbf{X}_t$ 的律是 $p$”。$\blacksquare$

漂移以噪声把它摊开的恰好同一速率，把质量沿对数密度向上输运。平稳性还没有说出从别处出发的链，而采样器总是从别处出发。对命题那样的目标——光滑且为正、得分至多线性增长——$\mathbf{X}_t$ 的律确实从每一个起点收敛到 $p$ :cite:`Roberts.Tweedie.1996`。我们不证明它。收敛要多久是另一回事，下面的实验测量它。

要采样，我们离散化。:eqref:`eq_mdl-langevin` 步长为 $h$ 的 Euler–Maruyama 步是 **Langevin 采样器**（Langevin sampler）

$$
\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\, \mathbf{s}(\mathbf{x}) + \sqrt{h}\, \boldsymbol{\xi},
\qquad \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

它只需要一个得分 $\mathbf{s}$，精确的或学到的。离散化后的链并不继承随机微分方程的平稳性。对高斯，这一步是线性递归 $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$，其平稳方差 $V$ 求解 $V = (1 - \tfrac{h}{2v})^2 V + h$。因此 $V = v/(1 - h/(4v))$，采样器把方差高估约 $h/4$（练习 :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` 测量这一点）。

高斯有一个模态，而一个模态藏起困难。让我们给采样器 :numref:`sec_mdl-time-reversal` 的不对称混合 $p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$，并给它 $p$ 的精确得分，而不是拟合，使得无论出什么错都是采样器所为。$p$ 的五分之一质量位于零的右边，并且无论权重如何 $\mathbb{E}X^2 = 4 + 0.25 = 4.25$。我们跑 $10{,}000$ 条链，每条 $2{,}000$ 步、大小 $h = 0.01$，三次：从宽起点 $\mathcal{N}(0, 3^2)$，从左边均值，以及从右边均值。在读输出之前，猜宽起点有多大比例结束在零的右边，以及从一个模态出发的链有多少结束在另一个模态。

```{.python .input #score-matching-diffusion-flow-langevin}
def langevin(q, h, steps, var=0.25, ws=(0.8, 0.2)):   # var: component variance of p
    for _ in range(steps):
        xi = rng.standard_normal(q.shape)
        q = q + 0.5 * h * mixture_score(q, var, ws=ws) + np.sqrt(h) * xi
    return q
warm = langevin(rng.normal(0.0, 3.0, 10000), 0.01, 2000)
print(f'broad start: P(X > 0) = {(warm > 0).mean():.3f}, '
      f'E[X^2] = {(warm**2).mean():.2f}  (truth 0.2, 4.25)')
for start, w in ((-2.0, 0.8), (2.0, 0.2)):              # every chain in one mode
    q = langevin(np.full(10000, start), 0.01, 2000)
    print(f'all chains at {start:+.0f} (weight {w}): '
          f'{(np.sign(q) != np.sign(start)).mean():.3f} end on the other side')
```

在重模态出发的 $10{,}000$ 条链中，大约两百分之一结束在另一边。在轻模态出发的那些中，大约四十分之一或五十分之一。在谷里密度很小，漂移指回链所来的模态。穿越需要一串朝一个方向的稀有噪声，并且等待时间随 $-\log p$ 中势垒的高度指数增长。

两个比例不同，正如应当的那样。在平衡中，从左到右流动的质量与从右到左一样多，因此轻模态——质量是重模态的四分之一——必须以四倍的容易程度交出它的链。采样器的速率比例大致对。它们远远太小。有两个状态的系统以其两个速率之和忘记初始比例，而打印的两个比例加起来每次运行约 $0.03$。因此比例中的误差只有每 $2{,}000/0.03 \approx 67{,}000$ 步才缩小因子 $e$，是我们运行长度的三十多倍。

这改变了第一行必须怎样读。二阶矩与 $4.25$ 吻合到百分之几以内，即 $10{,}000$ 条链的采样误差（步长偏差 $h/4 \approx 0.0025$ 远在它之下）。每一条链已经在它落入的模态内达到平衡。但几乎一半的链结束在零的右边，那里 $p$ 只有五分之一的质量。起点是对称的，每一条链滑进谷它那一侧的模态，几乎没有离开。比例是起点的比例，而不是 $p$ 的（:numref:`sec_diffusion-denoising` 用学到的得分在三个模态上测量同样的盲目）。

一条链忘记它从哪里出发所需的时间是它的*混合时间*（mixing time）。慢混合是随机微分方程本身的性质，因此更小的步治不好它。更小的步只去掉离散化偏差。

### 单个噪声水平的极限（Limits of a Single Noise Level）

一个噪声水平上的得分现在已经以三种方式失败。在没有含噪对落下的地方，学到的得分是任意的。即使用正确的得分，Langevin 动力学也几乎从不穿越模态之间的谷。并且它的样本有起点的比例：几乎一半的质量在一个只持有五分之一的模态里。第三种失败不只是采样器的。在分离良好的模态混合有质量的地方，它的得分几乎是最近模态的得分，无论权重如何（:numref:`sec_mdl-fisher-divergence`）：在低噪声，得分几乎不记录比例。

:numref:`sec_mdl-time-reversal` 的逆向采样器从同样对称的起点遇见同一个不对称混合，并把五分之四的质量送回左边。它有 Langevin 动力学所缺的东西，每一个噪声水平上的得分。它的比例在中间噪声被决定，那里两个分量仍重叠并且它们的拉力已经不同，因此权重决定粒子去哪里。

一列递减的噪声水平同时处理这三种极限。在大的 $\sigma$，含噪密度没有谷，并且含噪对覆盖采样器访问的整个区域。对对称混合，$p_\sigma$ 有分量方差 $0.25 + \sigma^2$，并且一旦它的分量标准差达到从中心到每一个均值的距离 $2$ 就成为单模态（上一节的练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`），即对 $\sigma \ge 1.94$。不相等的权重更早关上谷。当 $\sigma$ 收缩时细节回来，而已经把质量摊到两个模态上的采样器只需要细化它。

*退火 Langevin 动力学*（annealed Langevin dynamics）:cite:`song2019generative` 沿这样一列水平跑采样器，每一个水平有它自己的得分。练习 :exref:`ex_mdl-score-matching-diffusion-flow-annealing` 用这种方式把链从一个模态里解放出来，并且 :numref:`sec_diffusion-gaussian-paths` 表明这样一列水平恢复不相等的权重。一个一个选出的水平留下两个问题：怎样间隔它们，以及怎样从一个移到下一个。前向过程同时解决二者。它提供噪声水平的连续统，而它的逆向就是采样器。

## 跨噪声水平的得分（Scores Across Noise Levels）
:label:`sec_mdl-score-based-generative-modeling`

从这里起，模型是一个场 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$，它把噪声水平作为第二个输入，并用下一小节的损失在每一个水平上同时训练。采样器是我们从一开始的那两个，:numref:`sec_mdl-time-reversal` 的逆向时间随机微分方程，以及 :numref:`sec_mdl-probability-flow-ode` 的概率流常微分方程。

### 前向过程与噪声条件损失（Forward Processes and the Noise-Conditional Loss）

DSM 需要给定干净点时含噪点的条件律，并且它需要那个律是高斯，以便目标是显式的。每一个漂移关于 $\mathbf{x}$ 线性、噪声幅度不依赖于 $\mathbf{x}$ 的随机微分方程都有高斯转移核，正如 :numref:`sec_mdl-ornstein-uhlenbeck` 对 OU 过程所示。:numref:`sec_mdl-sdes` 的两个标准前向过程属于这一类，并且它们的核可以对二者一次写成

$$
p_t(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\alpha_t \mathbf{x}_0,\ \sigma_t^2 \mathbf{I}),
\qquad\textrm{i.e.}\qquad
\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}.
$$

系数 $\alpha_t$ 收缩信号，$\sigma_t$ 缩放噪声。两个过程只在这两个数上不同。

* **方差爆炸**（variance-exploding, VE）随机微分方程 $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$，其中 $\sigma^2(t)$ 递增且 $\sigma(0) = 0$，加上噪声而不收缩数据：$\alpha_t = 1$ 且 $\sigma_t = \sigma(t)$。它是退火 Langevin 动力学所下降的那列噪声水平的连续版本。
* **方差保持**（variance-preserving, VP）随机微分方程是速率随时间变化的 Ornstein–Uhlenbeck 过程，

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  其中 $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ 且 $\sigma_t^2 = 1 - \alpha_t^2$，因此单位方差数据在每一个 $t$ 保持单位方差（:numref:`sec_mdl-sdes`）。

本节其余部分用 VP 过程。VE 过程回来一次，作为 DDIM 原来很简单的那些坐标。

在每一个 $t$ 都有高斯核时，条件得分是 $-\boldsymbol{\epsilon}/\sigma_t$，并且 DSM 在每一个水平上适用。用权重 $w(t) > 0$ 对水平取平均，给出**噪声条件 DSM 损失**（noise-conditional DSM loss）

$$
\mathcal{L}(\boldsymbol{\theta})
= \tfrac12\, \mathbb{E}_{t}\, w(t)\; \mathbb{E}_{\mathbf{x}_0,\, \boldsymbol{\epsilon}}
\left[\, \left\| \mathbf{s}_{\boldsymbol{\theta}}(\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}, t)
+ \frac{\boldsymbol{\epsilon}}{\sigma_t} \right\|^2 \right],
$$
:eqlabel:`eq_mdl-ncsm-loss`

其中 $t$ 从训练范围均匀抽取。每一次抽取 $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ 是一对回归。本节其余部分用这一损失。权重的选择——我们现在转向它——在第一遍阅读上是细节。

权重决定网络把哪些水平服务得最好，而不是它学到什么。对任何正的 $w$，总体极小化点在每一个 $t$ 都是 $\mathbf{s}(\cdot, t) = \nabla \log p_t$，由每一个水平上的 Vincent 定理，只要网络能表示它。权重改变的是每一个水平贡献的大小。由 :eqref:`eq_mdl-dsm-floor`，水平 $t$ 的地板是 $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$，它在小 $\sigma_t$ 时像 $d/\sigma_t^2$ 那样增长。因此未加权损失被它最不吵的水平主导。

两种权重是标准的。下一小节的离散时间模型用 $w(t) = \sigma_t^2$，它抵消这一增长，因此每一个水平贡献同一阶的损失。

*似然加权*（likelihood weighting）$w = g^2$，即前向随机微分方程的扩散系数的平方，是得分误差控制似然的那种权重。这一权重下得分的平方误差，对水平积分，给从数据到逆向时间随机微分方程所定义模型的 KL 散度（KL divergence）定界，除了 $p_T$ 与采样器起步的高斯之间失配的一项（练习 :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`）。我们能计算的损失在这一误差之上还含有地板，而在似然加权下地板是麻烦的。对 VP 过程 $g^2 = \beta$，并且当 $t \to 0$ 时加权地板像 $d/t$ 那样增长，因此它积到 $t = 0$ 是无穷。训练因此从一个小时间 $\varepsilon > 0$ 开始（练习 :exref:`ex_mdl-score-matching-diffusion-flow-weightings`）。

生成不需要新东西。两个采样器用学到的场代替精确得分来跑。对 $[0, T]$ 上的前向随机微分方程 $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$，我们从逼近 $p_T$ 的高斯出发，并把逆向时间随机微分方程（:numref:`sec_mdl-time-reversal`）或概率流常微分方程（:numref:`sec_mdl-probability-flow-ode`）从 $t = T$ 积到 $0$：

$$
d\mathbf{X} = \big[\mathbf{f} - g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{X}, t)\big]\, dt + g\, d\bar{\mathbf{W}},
\qquad
\frac{d\mathbf{x}}{dt} = \mathbf{f} - \tfrac12 g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t),
$$
:eqlabel:`eq_mdl-score-samplers`

其中 $\bar{\mathbf{W}}$ 是时间向后跑的布朗运动。对 VP，$\mathbf{f} = -\tfrac12 \beta \mathbf{x}$ 且 $g^2 = \beta$。

因此生成模型是一个三元组：前向过程、学到的得分，以及采样器。:numref:`fig_mdl-dyn-noising-denoising` 在二维显示三者在工作，是 :numref:`fig_mdl-dyn-forward-reverse` 前向与逆向密度的同伴。

![VP 前向过程下的双月（two-moons）分布，在 $t/T = 0$、$0.02$ 与 $1$（顶行，从左到右），趋近各向同性高斯。底行以相反次序走过同样的边缘，从右到左；短箭头显示含噪数据精确得分 $\nabla\log p_t$ 的方向。在高噪声，得分是朝原点的拉力；在低噪声，它指向数据。](../img/mdl-dyn-noising-denoising.svg)
:label:`fig_mdl-dyn-noising-denoising`

### DDPM 与方差保持随机微分方程（DDPM and the Variance-Preserving SDE）
:label:`sec_mdl-ddpm-discretized-sde`

去噪扩散概率模型（Denoising Diffusion Probabilistic Model, DDPM）:cite:`ho2020denoising` 用离散时间写成，乍看像一个单独的构造。它有三部分，一条加噪链、一个损失与一个采样器，并且每一部分原来都是我们已经有的东西。链是 $N = 1000$ 步加噪的马尔可夫链（Markov chain），调度（schedule）为 $\beta_1, \ldots, \beta_N \in (0, 1)$，

$$
\mathbf{x}_t = \sqrt{1 - \beta_t}\; \mathbf{x}_{t-1} + \sqrt{\beta_t}\; \boldsymbol{\epsilon}_t,
\qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I})\ \textrm{i.i.d.},
$$
:eqlabel:`eq_mdl-ddpm-forward`

它每一步把状态稍微收缩并加上一点噪声。在本小节与下一小节，$t$ 计数水平，$t = 0, 1, \ldots, N$，并且水平 $t$ 代表随机微分方程的时刻 $t\, \Delta$，其中 $\Delta = T/N$。

链与 VP 随机微分方程怎样相关？取 $\beta_t = \beta((t-1)\Delta)\, \Delta$，这一步在 $\beta_t$ 的一阶上与 VP 随机微分方程的 Euler–Maruyama 步 $(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$ 一致。还有更多，并且 :numref:`sec_mdl-euler-maruyama` 对常数速率表明了它：这一步是 VP 过程在几乎同样长度区间上的*精确*转移。在任何两个时刻之间，VP 核有我们从时刻 $0$ 写下的形式，只是 $\beta$ 的积分取在那些时刻之间。取一个区间，其上 $\int \beta(r)\, dr = -\log(1 - \beta_t)$。它的核的均值系数是 $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$，方差是 $1 - (1 - \beta_t) = \beta_t$，即给定 $\mathbf{x}_{t-1}$ 时 :eqref:`eq_mdl-ddpm-forward` 的律。对标准调度的最大步 $\beta_t = 0.02$，这样一个区间有 $\int \beta = 0.0202$ 而不是 $0.02$。因此 DDPM 链是在离散时刻观察的 VP 过程，并且给定 $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的律是从时刻 $0$ 的 VP 核。这是本小节要记住的结果；DDPM 训练损失从它两行得出。用 DDPM 自己的记号，边缘也可以不经过随机微分方程、直接在链上核对。

**命题（$\bar{\alpha}$ 边缘）。** *设 $\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$。则在 $\mathbf{x}_0$ 条件下，*

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\; \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\; \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$
:eqlabel:`eq_mdl-ddpm-marginal`

**证明。** 对 $t$ 归纳；$t = 0$ 的情形在 $\bar\alpha_0 = 1$ 时成立。假定 :eqref:`eq_mdl-ddpm-marginal` 在 $t - 1$ 成立，并把它代入 :eqref:`eq_mdl-ddpm-forward`：

$$
\mathbf{x}_t
= \sqrt{(1 - \beta_t) \bar{\alpha}_{t-1}}\; \mathbf{x}_0
+ \sqrt{(1 - \beta_t) (1 - \bar{\alpha}_{t-1})}\; \boldsymbol{\epsilon}'
+ \sqrt{\beta_t}\; \boldsymbol{\epsilon}_t,
$$

其中 $\boldsymbol{\epsilon}'$ 与 $\boldsymbol{\epsilon}_t$ 是独立的标准高斯。独立高斯之和是高斯，方差相加，$(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$，并且 $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$。$\blacksquare$

用上一小节的核记号，DDPM 有 $\alpha_t = \sqrt{\bar{\alpha}_t}$ 与 $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$。因此训练从不模拟链。它用 :eqref:`eq_mdl-ddpm-marginal` 一步跳到任何水平，并且因为核是高斯，DSM 直接适用：条件得分是 $-\boldsymbol{\epsilon}/\sigma_t$。通过噪声预测网络参数化得分模型，$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$。则

$$
\left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t} \right\|^2
= \frac{1}{\sigma_t^2} \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \right\|^2,
$$

因此 DDPM *简单损失*（simple loss）$\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$ 是权重 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ 的噪声条件 DSM 损失 :eqref:`eq_mdl-ncsm-loss`。“预测你加上的噪声”就是去噪得分匹配，带有抵消地板 $1/\sigma_t^2$ 增长的权重：每一个水平贡献阶为 $d$ 的损失。（对 :cite:`ho2020denoising` 的读者的警告：论文把 $\alpha_t$ 写成 $1 - \beta_t$，而我们的 $\alpha_t$ 是信号系数 $\sqrt{\bar\alpha_t}$，并且它的简单损失缺少我们的因子 $\tfrac12$。）

第三部分是采样器。*祖先采样*（ancestral sampling）从 $N$ 下到 $1$ 走过水平，

$$
\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\; \boldsymbol{\xi},
\qquad \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

最后一步不加噪声。在 $\beta_t$ 的一阶上这是 $\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$，即 VP 过程 :eqref:`eq_mdl-score-samplers` 中逆向随机微分方程的 Euler–Maruyama 步。模型最初由另一条路线导出 :cite:`sohl2015deep,ho2020denoising`，作为潜变量（latent variable）模型对数似然的一个界，即 :numref:`sec_diffusion-design-space` 所走的路线；它给出同一回归，只是每一个水平上的权重不同。

下面的采样器用标准调度，$\beta_t$ 在 $N = 1000$ 个水平上从 $10^{-4}$ 线性到 $0.02$。VP 过程是为单位方差数据建造的，因此从这里起混合被*标准化*（standardized）：除以 $\sqrt{4.25}$，模态在 $\pm 2/\sqrt{4.25} = \pm 0.970$，分量标准差 $0.243$。在任何采样之前，让我们看调度本身。我们在三个水平上打印 $\bar\alpha_t$，并且在第一个与最后一个水平上打印噪声对信号之比 $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$，下一小节用它作为时间变量。

```{.python .input #score-matching-diffusion-flow-ddpm-marginal}
N = 1000
beta = np.linspace(1e-4, 0.02, N)                       # the DDPM schedule
alpha_bar = np.cumprod(1.0 - beta)
sigma_bar = np.sqrt((1 - alpha_bar) / alpha_bar)        # noise scale of x_t / sqrt(alpha_bar)
print(f'alpha_bar at t = 10, 100, 1000: {alpha_bar[9]:.3f}, {alpha_bar[99]:.3f}, '
      f'{alpha_bar[-1]:.0e}; sigma_bar from {sigma_bar[0]:.2f} to {sigma_bar[-1]:.0f}')
```

信号起初慢慢消退，最后完全消退。在 $t = 100$，$\bar{\alpha} = 0.897$，含噪律仍是双模态的，模态在 $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$，分量标准差 $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$。在 $t = N$，$\bar\alpha_N \approx 4 \times 10^{-5}$，样本是标准高斯，无论数据是什么。从第一个水平到最后一个，噪声对信号之比从 $0.01$ 长到 $157$，四个数量级。

## 确定性采样与引导（Deterministic Sampling and Guidance）
:label:`sec_mdl-ddim-guidance`

祖先采样每个水平调用网络一次，每个样本 $N = 1000$ 次。同一个网络能用少得多的调用产生样本吗？DDIM 做到了，原因是关于常微分方程求解器的一个事实。我们在精确得分上证明它，然后在拟合得分上跑一次 DDIM，最后问当采样器被导向一个类别时它跟随什么。

### 去噪扩散隐式模型（Denoising Diffusion Implicit Models）

概率流常微分方程是确定性且光滑的，因此水平的粗网格应当足以积分它。去噪扩散隐式模型（denoising diffusion implicit models, DDIM）:cite:`Song.Meng.Ermon.2020` 用一个复用训练好的噪声预测网络并跳过水平的更新实现这一点。在水平 $t$，网络的噪声估计通过反演边缘 :eqref:`eq_mdl-ddpm-marginal` 给出干净样本的猜测，

$$
\hat{\mathbf{x}}_0
= \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\; \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}.
$$

要移到任何更早的水平 $t' < t$，DDIM 用这一猜测与*同一*噪声估计、以及水平 $t'$ 的系数重建样本：

$$
\mathbf{x}_{t'}
= \sqrt{\bar{\alpha}_{t'}}\; \hat{\mathbf{x}}_0
+ \sqrt{1 - \bar{\alpha}_{t'}}\; \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t).
$$
:eqlabel:`eq_mdl-ddim-update`

更新是确定性的：没有新鲜噪声进入。按字面读，它把样本沿对 $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$ 的前向曲线 $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ 移动。但由最小二乘训练的网络返回条件均值 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$，而不是产生这个样本的噪声，并且估计从一个水平到下一个会变。那么 DDIM 积分什么，长跨步又造成多大误差？

坐标变换回答这两个问题。除以 $\sqrt{\bar\alpha_t}$。重缩放后的点 $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ 等于 $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$，其中 $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$，即我们与调度一起打印的噪声对信号之比。在这些坐标里，VP 过程是 VE 过程，干净数据加上尺度 $\bar\sigma$ 的噪声，从第一个水平的 $0.01$ 长到最后一个的 $157$。调度只决定网格访问哪些 $\bar\sigma$ 值。在 $\bar{\mathbf{x}}_t$ 与 $\bar\sigma_t$ 上，横杠标记重缩放后的点及其噪声水平；$\bar\alpha_t$ 上的横杠是 DDPM 的，意思不同。

**命题（DDIM 是 Euler 法）。** *在坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 中，DDIM 更新 :eqref:`eq_mdl-ddim-update` 读作*

$$
\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\, \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t),
$$
:eqlabel:`eq_mdl-ddim-euler`

*即常微分方程 $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 的一步 Euler 步。若 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 是精确噪声预测 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$，这一常微分方程就是 VP 过程的概率流常微分方程，写在坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 中。*

**证明。** 步骤 (i) 是代数；实质在 (ii) 与 (iii)，它们表明概率流常微分方程在新坐标中取这一形式。在 (ii) 中，$t$ 是随机微分方程的连续时间。

(i) 把 :eqref:`eq_mdl-ddim-update` 除以 $\sqrt{\bar\alpha_{t'}}$，并代入 $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$：$\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$。

(ii) 在 VP 概率流常微分方程 $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$（:eqref:`eq_mdl-score-samplers`）中换元，其中 $\alpha_t = \sqrt{\bar\alpha(t)}$ 且 $\bar\alpha(t) = e^{-\int_0^t\beta}$。设 $\bar p_t$ 是 $\bar{\mathbf{x}}_t$ 的密度；则 $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$。由于 $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$，收缩项相消，并且 $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$。由于 $\bar\sigma^2 = 1/\bar\alpha - 1$，我们有 $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$，相除给出 $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$。

(iii) 核 $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ 的 Tweedie 公式读作 $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$，因此 $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$，即 (ii) 的右边。以 $\bar{\mathbf{x}}_t$ 为条件与以 $\mathbf{x}_t$ 为条件相同。$\blacksquare$

因此 DDIM 是概率流常微分方程的一阶求解器，在噪声水平就是时间的时钟里。它的误差是 Euler 的误差：一个跨步把 $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ 保持固定，而精确的 $\hat{\boldsymbol{\epsilon}}$ 沿轨迹改变。两个推论标出这一误差的两端。

**推论（点质量被无误差积分）。** *若数据是单个点 $\mathbf{x}_0$，每一个用精确 $\hat{\boldsymbol{\epsilon}}$ 的 DDIM 跨步都落在概率流轨迹上，无论它有多长。* 这里 $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$，并且沿 $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 的解，比值 $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ 是常数。对常数右边的 Euler 步是精确的。

**推论（高斯数据收缩）。** *对数据 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，精确流是恒等，但用精确噪声预测的一次 DDIM 跨步把每一个样本乘以*

$$
\sqrt{\bar\alpha_t \bar\alpha_{t'}} + \sqrt{(1 - \bar\alpha_t)(1 - \bar\alpha_{t'})}
= \cos(\phi_t - \phi_{t'}),
\qquad \bar\alpha_t = \cos^2\phi_t,
$$

*它对每一个正长度的跨步都低于 $1$。* VP 过程让这样的数据保持原样：边缘在每一个水平都是 $\mathcal{N}(\mathbf{0}, \mathbf{I})$，得分是 $-\mathbf{x}$，并且概率流漂移 $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ 消失，因此精确流的样本都不动。由 Tweedie，$\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$，代入 :eqref:`eq_mdl-ddim-update` 给出那个因子。写 $\bar\alpha_t = \cos^2\phi_t$ 把它变成所推进角度的余弦。在横杠坐标里，精确解是 $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$，因此 $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ 沿它改变。跨一个跨步把它保持固定，会按上面的因子去掉太多信号。

推论给出一个跨步的因子。在一次采样运行上因子相乘，我们对 DDPM 调度的 $10$、$50$ 与 $999$ 个等间隔跨步计算乘积；$999$ 个跨步一次一个地走过它的 $1{,}000$ 个水平。这一误差在非高斯数据上还剩多少？为了看见，DDIM 在标准化混合上用它的精确噪声预测 $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$ 运行，其中水平 $t$ 的含噪律有模态 $\pm\sqrt{\bar\alpha_t}\, m$ 与分量方差 $\bar\alpha_t v_0 + 1 - \bar\alpha_t$，干净值为 $m = 0.970$ 与 $v_0 = 0.243^2$。我们从同样的初始抽取，用两种方式把 $10$ 与 $50$ 个跨步与 $999$ 比较：配对终点之间的平均距离，以及两个样本的 Kolmogorov–Smirnov（KS）统计量，即它们经验分布函数之间的最大间隙。

```{.python .input #mdl-score-matching-diffusion-flow-ddim-trading-noise-for-speed}
m, v0 = 2 / np.sqrt(4.25), 0.25 / 4.25                  # standardized: modes +-m, variance v0
def ks(a, b):                                           # two-sample Kolmogorov-Smirnov statistic
    q = np.sort(np.concatenate([a, b]))
    return np.abs(np.searchsorted(np.sort(a), q, 'right') / len(a)
                  - np.searchsorted(np.sort(b), q, 'right') / len(b)).max()
def strides(K):                                         # K equal strides from level N to level 1
    return np.linspace(N - 1, 0, K + 1).round().astype(int)
for K in (10, 50, 999):                                 # the Gaussian corollary
    a = alpha_bar[strides(K)]
    print(f'N(0,1) data, {K:4d} strides: every sample times '
          f'{np.prod(np.sqrt(a[:-1] * a[1:]) + np.sqrt((1 - a[:-1]) * (1 - a[1:]))):.3f}')
def eps_hat(xt, a, ws=(0.5, 0.5)):                      # exact noise prediction of the mixture
    means = (-np.sqrt(a) * m, np.sqrt(a) * m)
    return -np.sqrt(1 - a) * mixture_score(xt, a * v0 + 1 - a, means, ws)
def ddim(z, K, eps_fn):                                 # K DDIM strides from noise z
    xt, idx = z.copy(), strides(K)
    for t1, t2 in zip(idx[:-1], idx[1:]):
        a1, a2 = alpha_bar[t1], alpha_bar[t2]
        e = eps_fn(xt, a1)
        xt = np.sqrt(a2) * (xt - np.sqrt(1 - a1) * e) / np.sqrt(a1) + np.sqrt(1 - a2) * e
    return xt
z = rng.standard_normal(8000)                           # one draw, shared by every stride count
x_ref = ddim(z, 999, eps_hat)
for K in (10, 50):
    x_K = ddim(z, K, eps_hat)
    print(f'mixture, {K:3d} strides vs 999: mean |gap| {np.abs(x_K - x_ref).mean():.3f}, '
          f'KS {ks(x_K, x_ref):.3f}')
```

十个跨步把单位方差高斯数据收缩因子 $0.832$，五十个收缩 $0.964$，$999$ 个收缩 $0.998$。这些因子是确定性的，并且只测量 Euler 误差，因为噪声预测是精确的。五倍多的跨步把亏空从 $0.17$ 降到 $0.04$，正如一阶方法应当的那样。混合的行为相同。十个跨步平均落在离 $999$ 跨步结果 $0.08$ 处，在模态坐在 $\pm 0.97$ 的尺度上，并且 KS 统计量也是 $0.08$。五十个跨步把两个数都降到约 $0.02$。:numref:`fig_mdl-dyn-ddim-strides` 画出两个实验。

![(a) 标准化混合的每一个前向对 $(x_0,\epsilon)$ 拥有一条曲线；蓝色对穿越了谷。从同一噪声端出发，用精确噪声预测的 DDIM 跟随概率流常微分方程（$10$ 个跨步，点；$999$ 个跨步，每个水平一个，虚线）进入另一个模态：它从未看见样本自己的曲线。(b) 对单位方差高斯数据，精确流是恒等（虚线）；用精确噪声预测的十个 DDIM 跨步把每一个样本收缩 $0.83$，即高斯推论的 Euler 误差。](../img/mdl-dyn-ddim-strides.svg)
:label:`fig_mdl-dyn-ddim-strides`

面板 (a) 回答对更新的字面读法。样本沿穿过它噪声端的概率流轨迹旅行，而不是沿产生它的前向曲线。DDIM 是逆向过程族（:numref:`sec_mdl-time-reversal`）的确定性一端，其成员重新注入选定数量的噪声，并共享前向过程的单时刻边缘，因此一个训练好的网络服务于它们全部。:numref:`sec_diffusion-samplers` 在它们之间选择。

### 拟合得分上的 DDIM（DDIM on Fitted Scores）

到目前为止每一个采样器都被交给精确得分。我们现在学习一个并用它采样，在击败 Langevin 动力学的数据上：标准化后位于 $-m$ 与 $+m$ 的两个模态，重新加权使得左边那个持有 $0.8$ 的质量，右边那个持有 $0.2$。

模型是在单个水平上有效的那一个，$17$ 个固定特征，现在在 $50$ 跨步 DDIM 运行所访问的 $50$ 个水平上分别拟合。在每一个水平上，我们把 $4{,}096$ 次干净抽取加噪四次，并把噪声 $\epsilon$ 对含噪点的特征回归，在 $\sqrt{4.25}\, x_t$ 处求值，使得凸起覆盖标准化数据，正如它们覆盖原来的数据。小的权重衰减（weight decay）（:numref:`sec_weight_decay`）处理在给定水平上没有对到达的凸起：最小二乘会让它们的权重任意，正如它让 $x = 8$ 处的拟合任意，而惩罚把它们设为零。DDIM 然后从上一个单元格的噪声出发跑两次，一次用倾斜混合的精确噪声预测，一次用拟合的。若每一个水平上的回归学到单个水平学不到的东西，两行都会显示质量为 $0.2$ 的轻模态。

```{.python .input #mdl-score-matching-diffusion-flow-denoising-diffusion-implicit-models-1}
ws = (0.8, 0.2)                                         # the right mode is the light one
def draw(size):                                         # standardized modes +-m, weights ws
    return rng.normal(np.where(rng.random(size) < ws[0], -m, m), np.sqrt(v0))
x_pairs = np.repeat(draw(4096), 4)                      # four noisy copies per clean point
def fit_eps(a, x_pairs):                                # ridge least squares for eps at one level
    e = rng.standard_normal(x_pairs.size)
    F = features(np.sqrt(4.25) * (np.sqrt(a) * x_pairs + np.sqrt(1 - a) * e))
    return np.linalg.solve(F.T @ F + 1e-6 * e.size * np.eye(17), F.T @ e)
coef = {a: fit_eps(a, x_pairs) for a in alpha_bar[strides(50)[:-1]]}   # the levels DDIM visits
x_exact = ddim(z, 50, lambda q, a: eps_hat(q, a, ws))
x_fit = ddim(z, 50, lambda q, a: features(np.sqrt(4.25) * q) @ coef[a])
x_true = draw(8000)
for name, xs in (('exact', x_exact), ('fitted', x_fit)):
    L, R = xs[xs < 0], xs[xs > 0]
    print(f'{name:6s} scores: light mode {(xs > 0).mean():.3f}, means {L.mean():+.2f} '
          f'{R.mean():+.2f}, widths {L.std():.3f} {R.std():.3f}, KS to p0 {ks(xs, x_true):.2f}')
print(f'truth: light mode 0.2, means {-m:+.2f} {m:+.2f}, widths {np.sqrt(v0):.3f}; '
      f'KS between the clouds {ks(x_exact, x_fit):.2f}')
```

它们确实如此。两行都把五分之一的样本放进轻模态，到百分之一或二以内，而用一个水平精确得分的 Langevin 动力学留下几乎一半。拟合采样器从未看见密度、得分或数 $0.2$。它看见含噪点以及造成它们的噪声。

两行从同一噪声出发，因此它们共享的是采样器的误差，分开它们的是拟合的误差。它们共享一个比 $0.97$ 短百分之几的轻模态，以及一个略窄的重模态，约 $0.23$ 对照 $0.243$。用精确噪声预测时唯一的误差是 Euler 的，因此这是五十个跨步的误差。它有高斯推论让我们期望的大小，百分之几的收缩，那里五十个跨步把高斯数据乘以 $0.964$。拟合加上它自己的一个可见误差，宽度 $0.25$ 到 $0.28$ 的轻模态，而精确行约有 $0.24$。两个模态除了它们在数据中的份额别无不同，因此超额来自那里。最小二乘把它的 $17$ 个权重花在对所在之处，而只有五分之一的对落在轻模态。KS 统计量一致。任一行离数据的新鲜抽取只有百分之几，并且两行彼此也不更远。

扩散模型并不分别拟合每一个水平。它的网络把水平作为输入，并跨水平共享权重（练习 :exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`）。回归、采样器与两种误差保持相同。

### 用贝叶斯法则做引导（Guidance with Bayes' Rule）

对 $p$ 的采样器返回 $p$ 所含每一种样本。我们常常只要一种：一个类别的图像，或符合一段说明的图像。*引导*（guidance）通过改变采样器所跟随的得分，把它导向类别 $y$。:numref:`sec_diffusion-images` 建造引导采样器并在图像上测量它们。这里我们保留混合让我们用手核对的两个事实：引导是得分上的贝叶斯法则，并且尺度大于一时，采样器跟随任何含噪数据都不可能有的密度。

在权重相等的标准化混合上，设 $y$ 为“右边模态”，因此我们只要来自类别 $\mathcal{N}(m, v_0)$ 的样本，其中 $m = 0.970$ 且 $v_0 = 0.243^2$。噪声水平 $t$ 上的贝叶斯法则 $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$ 对得分变成可加的，因为证据 $p(y)$ 不依赖于 $\mathbf{x}$：

$$
\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid y)
= \nabla_{\mathbf{x}} \log p_t(\mathbf{x})
+ \nabla_{\mathbf{x}} \log p_t(y \mid \mathbf{x}).
$$
:eqlabel:`eq_mdl-guidance-bayes`

条件得分是无条件得分加上分类器对数概率的梯度，并且本节每一个采样器用它都不变地跑。**分类器引导**（classifier guidance）:cite:`Dhariwal.Nichol.2021` 从含噪输入的分类器 $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ 取第二项，并用**引导尺度**（guidance scale）$\gamma$ 缩放它：

$$
\begin{aligned}
\tilde{\mathbf{s}}(\mathbf{x}, t)
&= \nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t), \\
\tilde{\mathbf{s}} &= \nabla \log \tilde p_t,\qquad
\tilde p_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)^{\gamma}.
\end{aligned}
$$

取 $\gamma = 1$，这是贝叶斯法则。取 $\gamma > 1$，引导场是一个*倾斜*（tilted）密度的得分，它把分类器的概率升到一个幂。**无分类器引导**（classifier-free guidance, CFG）:cite:`Ho.Salimans.2022` 从右到左读 :eqref:`eq_mdl-guidance-bayes`，$\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$，因此不需要分类器，只要一个条件得分模型与一个无条件得分模型 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ 与 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$，一个网络就能提供（:numref:`subsec_diffusion-images-guided`）：

$$
\tilde{\mathbf{s}}(\mathbf{x}, t)
= \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)
+ \gamma \left[ \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)
- \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing) \right],
$$
:eqlabel:`eq_mdl-cfg`

等价地 $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$，它对 $\gamma > 1$ 外推过条件得分。

一个事实限制 $\gamma > 1$ 的解释。倾斜密度 $\tilde p_t$ 一般不是*任何*干净分布的含噪边缘。边缘 $p_t$ 是 $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ 在尺度 $\sigma_t$ 加噪后的律，因此由曲率界 :eqref:`eq_mdl-noised-curvature`，无论数据如何，$-\nabla^2 \log p_t$ 的任何特征值都不超过 $1/\sigma_t^2$。把分类器升到幂 $\gamma$ 加上曲率，大部分在类别之间的中途。对混合，一旦 $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$，界在那里失败，其中 $v_t = \bar\alpha_t v_0 + \sigma_t^2$ 是含噪类别的方差（练习 :exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`）。这一阈值在最吵的水平上是 $1.0625$，在 $t = 100$ 是 $1.09$。在 $\gamma = 3$，界只在一千个水平中约十个上成立，即最不吵的那些，并且在 $\gamma = 10$ 更少。

我们为什么应当在意？若倾斜密度是某一个干净分布的含噪边缘，跑在它们得分上的逆向链会结束在那个分布上，正如它对 $p$ 所做的。它们不是，因此没有什么事先告诉我们引导链结束在哪里。让我们看。我们在精确得分上跑 :numref:`sec_mdl-ddpm-discretized-sde` 的祖先链，混合的无条件得分与类别条件得分——单个高斯 $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ 的得分——由 :eqref:`eq_mdl-cfg` 在 $\gamma \in \{1, 3, 10\}$ 组合。

```{.python .input #mdl-score-matching-diffusion-flow-guidance-steering-with-bayes-rule}
def cfg_sample(gamma, n=8000):                          # ancestral chain with the guided score
    xt = rng.standard_normal(n)
    for t in range(N - 1, -1, -1):
        a, b = alpha_bar[t], beta[t]
        v = a * v0 + 1 - a                              # noised component variance
        s_uncond = mixture_score(xt, v, (-np.sqrt(a) * m, np.sqrt(a) * m))
        s_cond = (np.sqrt(a) * m - xt) / v              # class y = the right mode
        xt = (xt + b * ((1 - gamma) * s_uncond + gamma * s_cond)) / np.sqrt(1 - b)
        if t > 0:
            xt = xt + np.sqrt(b) * rng.standard_normal(n)
    return xt
for gamma in (1.0, 3.0, 10.0):
    xs = cfg_sample(gamma)
    print(f'gamma = {gamma:4.1f}: mass right of 0 {(xs > 0).mean():.3f}, '
          f'mean {xs.mean():.3f}, std {xs.std():.3f}')
print(f'exact conditional: mean {m:.3f}, std {np.sqrt(v0):.3f}')
```

在 $\gamma = 1$，链再现类别：全部质量位于零的右边，而无条件混合只把一半放在那里，并且均值与标准差在精确的 $0.970$ 与 $0.243$ 的约 $0.01$ 以内。在 $\gamma = 3$ 与 $10$，没有质量可在模态之间移动，因此引导移动模态本身，先到约 $1.03$，然后到 $1.07$ 与 $1.08$ 之间，离开类别边界。宽度几乎不变，并且停在 $0.24$ 的约 $5\%$ 以内。

这就是被打破的界显现之处。在干净水平，类别相隔八个标准差，分类器是确定的，因此那里的倾斜密度就是类别本身，对每一个 $\gamma$ 均值都是 $0.970$。跟随一个前向过程边缘的链会结束在它上面。在 $\gamma = 3$ 与 $10$，我们的链结束在它右边约 $0.06$ 与 $0.1$，因为它所跟随得分的密度不属于一个过程。移位在中间水平产生，那里含噪类别重叠（练习 :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`）。因此 $\gamma > 1$ 的引导把样本移离另一个类别，超出类别本身所坐之处。只有单个高斯模态的类别几乎没有多样性可失；在图像上损失是可测量的（:numref:`subsec_diffusion-images-guided`）。

无论是否引导，本节每一个采样器都多次求值得分，因为它的路径弯曲。高斯推论表明，即使最简单的数据也在 DDIM 的时钟里把它们弯曲。我们为高斯核选取前向过程，从未问它的路径是否容易跟随。从噪声到数据，哪些路径是直的？

## 小结（Summary）

得分不需要归一化常数，并且对含噪数据它是我们对每一个训练对都知道的目标 $-\boldsymbol{\epsilon}/\sigma$ 的条件均值。因此含噪对上的最小二乘只凭样本就能学到它，并且它的损失结束在后验方差地板，而不是零。一个噪声水平不够：远离数据处拟合是任意的，并且 Langevin 动力学保持起点的比例，几乎一半的样本在一个只持有五分之一的模态里。有了前向过程每一个水平上的得分，两个最知名的采样器离散化我们已经有的方程。DDPM 是在离散时刻观察的方差保持随机微分方程，以其损失为用 $\sigma_t^2$ 加权的去噪得分匹配。DDIM 是坐标 $(\bar\sigma, \bar{\mathbf{x}})$ 中概率流常微分方程的 Euler 法，对点质量精确，对高斯数据收缩过多。在每一个水平上由最小二乘拟合的得分上运行，DDIM 返回单个水平做不到的权重 $0.8$ 与 $0.2$。引导是得分上的贝叶斯法则，并且对 $\gamma > 1$ 它跟随比任何含噪密度所能弯曲得更锐的密度。

## 练习

1. [code] **Langevin 离散化偏差。** 对高斯目标 $p = \mathcal{N}(0, v)$，:eqref:`eq_mdl-langevin` 步长为 $h$ 的 Langevin 采样器是线性递归 $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$。
    1. 找出使递归有平稳分布的步长，计算它的方差，并把偏差展开到 $h$ 的一阶。
    1. 把定义 `langevin` 的单元格里混合的每一个模态当作单独的高斯，取 $v = 0.25$，并预测 $h \in \{0.01, 0.1, 0.25, 0.5\}$ 时的平稳 $\mathbb{E}[X^2]$。把每一个预测偏差与从 $10{,}000$ 条链得到的估计的蒙特卡洛标准误差比较。然后从 `warm` 的初始点 `rng.normal(0.0, 3.0, 10000)` 出发，在这些步长的每一个上跑 `langevin` $2{,}000$ 步。从哪一个步长起实验能分辨偏差？
    1. Metropolis 调整的 Langevin 算法 :cite:`Roberts.Tweedie.1996` 用需要密度比 $p(\mathbf{x}') / p(\mathbf{x})$ 的接受–拒绝检验去掉偏差。为什么只有训练好的得分网络 $\mathbf{s}_{\boldsymbol{\theta}}$ 的采样器不能直接应用这一检验？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

1. [code] **从一个模态退火出来。** 在定义 `langevin` 的单元格里，从 $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ 的一个模态出发的链停在那里，并且宽起点把几乎一半的质量留在右边。退火 Langevin 动力学先在平滑密度 $p_\sigma$ 上跑采样器，这里是分量方差 $0.25 + \sigma^2$ 的混合，对递减的噪声水平序列 $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$。
    1. 权重相等时，对 $\sigma \ge 1.94$，$p_\sigma$ 没有谷，正如正文所发现。权重为 $0.8$ 与 $0.2$ 时谷更早关上。在细网格上数 `mixture_score` 取 `ws=(0.8, 0.2)` 的变号，找出没有谷的最小 $\sigma$。序列的哪些水平没有谷？
    1. 在序列的每一个水平上跑 `langevin` $300$ 步，把分量方差 $0.25 + \sigma^2$ 作为 `var` 传入，对从 $-2$ 出发的 $10{,}000$ 条链，再对从 $+2$ 出发的 $10{,}000$ 条链。用固定步长 $h = 0.01$ 做一次，再用 $h = 0.04\, (0.25 + \sigma^2)$ 做一次，后者在 $\sigma = 0$ 时等于 $0.01$。报告四次运行每一次结束时 $X > 0$ 的链的比例。哪一种步规则忘记起点？它的比例接近目标 $0.2$ 而不到达它。计算每一个水平上 $p_\sigma$ 在零右边的质量，并说出比例在哪一个水平上被固定。
    1. :citet:`song2019generative` 用 $\sigma^2$ 缩放每一个水平的步长。用练习 :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` 中线性递归的收缩因子，解释为什么固定步长在大噪声水平上失败。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

1. [code] **贝叶斯风险地板。** ● 拟合 `w_ls` 的单元格打印拟合与精确得分的均方误差，二者都是对同样 $16{,}384$ 个含噪对的平均，以及用求积得到的总体地板。
    1. 正文从引理取 $\mathbf{v} = \mathbf{0}$ 得到地板 :eqref:`eq_mdl-dsm-floor`，即回归的贝叶斯风险。用 Tweedie 公式 :eqref:`eq_mdl-tweedie` 表明它也等于 $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$，并核对两个表达式对 $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$ 一致。对有光滑密度的数据，当 $\sigma \to 0$ 时地板做什么，对 $n$ 个不同点的训练集又做什么？在那个极限里，训练集的最优去噪器返回什么？
    1. 打印的精确得分平均不是地板。把它的标准误差计算两次：从 $16{,}384$ 个逐对平方误差，仿佛它们独立，以及从每一个干净点四个含噪副本上的 $4{,}096$ 个平均。为什么二者不同，哪一个与正文打印的二十次新鲜抽取上的标准差 `errs.std()` 一致？打印值与总体地板一致吗？然后解释为什么在同样对上求值的拟合与精确得分，彼此相差远小于这一标准误差。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

1. **跨噪声水平的加权。** ● 考虑 $[0, 1]$ 上带线性调度 $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ 的 VP 随机微分方程，其中 $\beta_{\min} = 0.1$ 且 $\beta_{\max} = 20$，因此 $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$ 且 $\sigma_t^2 = 1 - \bar{\alpha}(t)$。设 $\mathbb{R}^d$ 中的数据有光滑密度，并假定当 $t \to 0$ 时 $\mathbb{E} \| \nabla \log p_t \|^2$ 保持有界。用 $R(t)$ 表示水平 $t$ 上噪声条件 DSM 损失 :eqref:`eq_mdl-ncsm-loss` 的贝叶斯风险，即把 $\sigma$ 换成 $\sigma_t$ 的地板 :eqref:`eq_mdl-dsm-floor`。
    1. 表明当 $t \to 0$ 时 $R(t) \approx d / (\beta_{\min} t)$。
    1. 找出 $w = 1$、DDPM 加权 $w = \sigma_t^2$ 以及似然加权 $w = g^2 = \beta(t)$ 时，$w(t)\, R(t)$ 当 $t \to 0$ 的行为。对哪些加权 $\int_0^1 w(t)\, R(t)\, dt$ 有限，并且每一种加权强调哪些噪声水平？
    1. 训练从 $[\varepsilon, 1]$ 均匀抽取 $t$。对似然加权，表明在这一抽取下 $w(t)\, R(t)$ 的二阶矩像 $1/\varepsilon$ 那样增长。:citet:`Song.Durkan.Murray.ea.2021`（第 5.1 节）改为从 $[\varepsilon, 1]$ 上与 $\beta(t) / \sigma_t^2$ 成正比的密度抽取 $t$，并把所抽水平上的 DSM 项乘以 $c\, \sigma_t^2$，常数 $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$。表明这一估计对似然加权损失无偏，并且它在最优处的值 $c\, \sigma_t^2\, R(t)$ 当 $t \to 0$ 时保持有界。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

1. [code] **按噪声水平的引导。** ● 在定义 `cfg_sample` 的单元格里，把 $\gamma$ 从 $1$ 升到 $10$，把引导样本的均值从约 $0.97$ 移到 $1.07$ 与 $1.08$ 之间。
    1. 正文声称在干净水平，倾斜密度就是类别本身。核对它。在链的最后一个水平，`cfg_sample` 中的 $t = 0$，右边模态的类别后验是 $x$ 的逻辑斯谛函数。写出它，并用求积计算那个水平上与 $p_t(x)\, p_t(y \mid x)^{\gamma}$ 成正比的倾斜密度的均值，对 $\gamma \in \{1, 3, 10\}$。每一个均值离 $m$ 多远，打印的均值又离多远？
    1. 修改 `cfg_sample`，使它只在步 $t \ge 500$ 上、只在 $200 \le t < 500$ 上、或只在 $t < 200$ 上用 $\gamma = 10$，而在其他步上用 $\gamma = 1$。哪一带噪声水平产生移位？把答案与两个含噪类别的分离 $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ 联系起来，其中 $m$ 与 $v_0$ 是变量 `m` 与 `v0`，并且 $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ 是含噪分量方差，即 `cfg_sample` 的变量 `v`。
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 在图像模型上发现，引导在高噪声水平有害，在低噪声水平大体不必要，在中间有益。一维例子再现这一模式的哪些部分，又不能展现哪些？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

1. **引导密度与含噪边缘。** ● 取 $\gamma > 1$ 的引导场 :eqref:`eq_mdl-cfg` 是倾斜密度 $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$ 的得分。若一个密度是对 $\mathbf{x}_0$ 的某个干净分布、$\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$ 的律，其中 $\sigma_t^2 = 1 - \bar{\alpha}_t$，则称它为水平 $t$ 的含噪边缘。
    1. 把 :eqref:`eq_mdl-noised-curvature` 用到干净变量 $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$，表明含噪边缘 $p_t$ 有

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       得出结论：无论干净分布如何，$-\nabla^2 \log p_t$ 的任何特征值都不超过 $1 / \sigma_t^2$。
    1. 在 `cfg_sample` 中，两个含噪类别是 $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$，其中 $m$ 与 $v_0$ 是变量 `m` 与 `v0`，并且 $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ 是含噪分量方差。标签 $y$ 命名右边类别。表明 $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$，其中 $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ 且 $\varsigma(u) = 1 / (1 + e^{-u})$ 是逻辑斯谛函数。
    1. 找出使 $\tilde{p}_t$ 在某个 $x$ 违反 (a) 的界的最小 $\gamma$。在 `alpha_bar` 的水平 $t = 0$、$100$ 与 $500$ 求值它，并找出当 $t \to N$ 时它的极限。这些值对 `cfg_sample` 的链在 $\gamma = 3$ 时所跟随的密度说出什么？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

1. **得分误差与似然。** ●● 取似然加权 $w = g^2$，总体得分损失给从数据到模型的 Kullback–Leibler 散度定界，由 :citet:`Song.Durkan.Murray.ea.2021` 的定理 1。论文用路径测度证明这个界；本问题从 :numref:`sec_mdl-fokker-planck` 的 Fokker–Planck 方程导出它，跟随 :citet:`Lu.Zheng.Bao.ea.2022`，他们对随机微分方程（他们的命题 C.1）与概率流常微分方程（他们的定理 3.1）走这条路线。设前向随机微分方程 $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 在 $[0, T]$ 上有边缘 $p_t$。在逆向时间 $\bar t = T - t$，精确反演与模型是

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   在 $t = T - \bar t$ 求值。第一个有边缘 $p_t$；第二个从 $\bar t = 0$ 的先验 $\pi$ 出发，有边缘 $q_t$。假定所有密度光滑且为正，并且衰减得足够快，使得每一次分部积分都成立。
    1. 把两个 Fokker–Planck 方程在 $\bar t$ 中写成 $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ 的形式，并识别速度 $\mathbf{u}_p$ 与 $\mathbf{u}_q$。
    1. 表明 $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$。
    1. 用 $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$ 给右边定界，对 $\bar t$ 积分，并得到

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       在 $q_t$ 的什么条件下，导数的界是紧的？
    1. 对用 $\mathbf{s}_{\boldsymbol{\theta}}$ 代替得分的概率流常微分方程重复 (a) 与 (b)。使 (c) 成为可能的哪一项缺失，并且为什么单凭得分损失不再给 $D_{\textrm{KL}}(p_0 \,\|\, q_0)$ 定界？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

1. [extended] **学到的噪声预测。** ●● 定义 `fit_eps` 的单元格用 $17$ 个固定特征以及 $50$ 个水平上各自的拟合来学习噪声预测。扩散模型对所有水平有一个网络。对同样的数据，即倾斜标准化混合的抽取 `draw(size)`，在 DDPM 调度 `beta` 与 `alpha_bar` 下建造它。
    1. 在你的标签页框架里，训练噪声预测网络 $\epsilon_{\boldsymbol{\theta}}(x_t, t)$，输入 $(x_t, t/1000)$，两个隐藏层各 $64$ 个 tanh 单元，用 Adam、学习率 $3\times10^{-3}$、$4{,}000$ 步、批量 $256$ 次新鲜抽取，在 $t$ 对 $1{,}000$ 个水平均匀的简单损失上。在若干水平 $t$ 上 $p_t$ 的样本上，计算它对照精确噪声预测 `eps_hat(xt, a, ws)` 的均方根误差，并对正文在它们被拟合的水平上的拟合特征做同样的事。每一个误差在哪里最大？
    1. 用 `ddim` 从噪声 `z` 在 $K = 10$ 与 $K = 50$ 采样，并用 :numref:`sec_mdl-ddpm-discretized-sde` 的祖先步采样，即 `cfg_sample` 的循环，用网络的得分代替引导得分。用轻模态的质量、两个模态的宽度以及 `ks`，把每一组样本与 `x_exact`、`x_fit` 与 `x_true` 比较。哪一个采样器对 (a) 的误差最敏感，并且误差在那个采样器的哪一步进入？
    1. 用对应于 $w = 1$ 与似然加权 $w = \beta$ 的逐水平权重重新训练，即把水平 $t$ 的噪声损失乘以 $w(t) / (1 - \bar{\alpha}_t)$，并重复 (a) 与 (b)。练习 :exref:`ex_mdl-score-matching-diffusion-flow-weightings` 预测每一种加权服务哪些水平：误差一致吗？

   交付物是每一种加权与采样器在 (b) 的统计量表，以及 (a) 的误差对 $t$ 的图。
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

[Discussions](https://d2l.discourse.group/t/36840)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.6]{.kicker}

去噪得分匹配与基于得分的扩散模型（Denoising Score Matching and Score-Based Diffusion Models）<br>**Hyvärinen 与 Vincent 定理 · Tweedie 公式 · Langevin 混合 · DDPM 与 DDIM · 无分类器引导**
:::
:::

::: {.slide title="我们怎样学习一个不能求值的得分场？（How Can We Learn a Score Field We Cannot Evaluate?）"}
[动机]{.kicker}

两个生成逆向过程，Anderson 的逆向时间随机微分方程与概率流常微分方程，都只需要一个未知量：含噪数据分布的得分 $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$。

- **最大似然为什么在基于能量的模型上停滞：** 参数化灵活密度 $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ 需要归一化常数 $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$，它在高维不可处理。
- **得分消去归一化子：** 关于**状态 $\mathbf{x}$** 对 $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ 求导，使 $\log Z_{\boldsymbol{\theta}}$ 消失：
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$
- **训练悖论：** 我们想极小化**显式得分匹配**（Explicit Score Matching, ESM）目标 $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$，但我们只有 $n = 4{,}096$ 个数据样本 $\mathbf{x}_i \sim p$，并且甚至不能在单独一点上求值 $\nabla\log p(\mathbf{x}_i)$。
:::

::: {.slide title="隐式得分匹配：分部积分（Implicit Score Matching: Integration by Parts）"}
[Hyvärinen 恒等式（2005）]{.kicker}

展开 $J_{\text{ESM}}(\boldsymbol{\theta})$ 中的平方，并对交叉项 $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ 分部积分，把导数从未知数据密度 $p$ 移到网络 $\mathbf{s}_{\boldsymbol{\theta}}$ 上：

$$J_{\text{ESM}}(\boldsymbol{\theta}) = \mathbb{E}_{\mathbf{x} \sim p}\!\left[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\|^2 + \nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\right] + C, \qquad C = \frac{1}{2}\mathbb{E}_p\|\nabla\log p(\mathbf{x})\|^2$$

- **几何机制：** 极小化 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ 在观察到的数据样本处造成向内的**汇**（$\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 为负），而二次惩罚 $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ 阻止汇变得无限陡。
- **计算瓶颈：** 求值散度 $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ 对每一个训练例子需要 $d$ 次反向传播（每张图像数百万次）。
:::

::: {.slide title="在一维高斯上核对隐式得分匹配（Verifying Implicit Score Matching on a 1D Gaussian）"}
[健全核对]{.kicker}

对数据 $x \sim \mathcal{N}(0, v)$ 与线性得分模型 $s_w(x) = -x/w$，隐式目标是 $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$，其导数 $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ 只凭样本恢复 $w = v$：

@!mdl-score-matching-diffusion-flow-a-normalizer-free-objective
:::

::: {.slide title="回归引理：最小二乘拟合 E[Y | X]（The Regression Lemma: Least Squares Fits E[Y | X]）"}
[基础恒等式]{.kicker}

::: {.cols .vc}
::: {.col}
对任何带条件期望 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$ 的对 $(X, Y)$，塔式法则消去交叉项：

$$\mathbb{E}\!\left[\|\mathbf{v}(X) - Y\|^2\right] = \mathbb{E}\!\left[\|\mathbf{v}(X) - \mathbf{m}(X)\|^2\right] + \mathbb{E}\!\left[\|Y - \mathbf{m}(X)\|^2\right]$$

- **无迹后果：** 把 $\mathbf{v}(X)$ 回归到含噪的逐样本目标 $Y$，与回归到不可处理的条件均值 $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$，有**完全相同的梯度与极小化点**。
:::

::: {.col .fig}
@fig:ch38-dyn-regression-lemma-floor
:::
:::
:::

::: {.slide title="去噪得分匹配与 Vincent 定理（Denoising Score Matching and Vincent's Theorem）"}
[无迹得分学习]{.kicker}

用尺度 $\sigma$ 的高斯噪声扰动每一个干净样本 $\mathbf{x} \sim p$：$\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$（$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$），因此 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$。边缘得分 $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ 未知，而**条件得分**对每一个训练对都以闭式已知：

$$\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} = -\frac{\boldsymbol{\epsilon}}{\sigma}$$

- **Vincent 恒等式（边缘得分 = 条件得分的后验均值）：** 由贝叶斯法则，
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$
- **定理（Vincent, 2011）：** 由回归引理，**去噪得分匹配**（Denoising Score Matching, DSM）损失
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  用普通最小二乘学习 $\nabla\log p_\sigma$，**雅可比迹为零**。
:::

::: {.slide title="Tweedie 公式与非零 DSM 损失地板（Tweedie's Formula and the Non-Zero DSM Loss Floor）"}
[最优去噪]{.kicker}

重排 Vincent 恒等式 $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$，给出 MMSE 干净点估计 $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$ 的 **Tweedie 公式**：

::: {.cols .vc}
::: {.col}
- **Tweedie 公式：**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$
- **噪声预测（$\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$）：** 参数化 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$，使得分匹配与预测所加噪声 $\boldsymbol{\epsilon}$ 相同。
- **不可约 DSM 损失地板（$2J_{\text{DSM}}^\star$）：** 在回归引理中取 $\mathbf{v} = \mathbf{0}$ 给出：
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$
:::

::: {.col .fig}
![](../img/mdl-dyn-tweedie.svg)
:::
:::
:::

::: {.slide title="核对 DSM 地板与曲率界（Verifying the DSM Floor and Curvature Bound）"}
[高斯核对与曲率]{.kicker}

对高斯数据 $x \sim \mathcal{N}(0, v)$，取 $v = 1$ 与噪声 $\sigma = 0.5$，含噪边缘是 $p_\sigma = \mathcal{N}(0, 1.25)$，Tweedie 的最优去噪器按 $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$ 收缩，并且不可约 MSE 地板是 $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$：

@!mdl-score-matching-diffusion-flow-denoising-score-matching

::: {.d2l-note .rule}
**任何含噪密度的曲率界：** 再对 $\tilde{\mathbf{x}}$ 求 Tweedie 公式一次导数证明：
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
$\sigma$ 模糊密度的任何峰都不能比模糊它的高斯核 $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ 弯曲得更锐。
:::
:::

::: {.slide title="用最小二乘拟合弯曲的双模态得分（Fitting a Curved Bimodal Score by Least Squares）"}
[一维混合实验]{.kicker}

在从 $p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$ 抽出的 $4{,}096$ 次、每一次在 $\sigma = 0.5$ 加噪四次（$16{,}384$ 对）上，用 `np.linalg.lstsq` 对照 $y = -\epsilon/\sigma$ 拟合 $17$ 个固定基函数，恢复精确得分 $4\tanh(4\tilde{x}) - 2\tilde{x}$：

@!score-matching-diffusion-flow-dsm-train
:::

::: {.slide title="用最小二乘拟合弯曲的双模态得分（续）（Fitting a Curved Bimodal Score by Least Squares (cont.)）"}
[一维混合实验]{.kicker}

::: {.d2l-note}
尽管目标 $-\epsilon/\sigma$ 的云竖直散布、方差 $\approx 2.11$（总体地板），它的条件均值是精确得分曲线，并且最小二乘拟合达到的超额风险只有 $0.01$。
:::
:::

::: {.slide title="没有训练对落下之处的外推危险（Extrapolation Hazard Where No Training Pairs Land）"}
[支撑外方差]{.kicker}

在数据与噪声的 $20$ 次独立抽取上重复最小二乘拟合，揭示单水平得分匹配的一个根本限制：

@!mdl-score-matching-diffusion-flow-a-least-squares-score-in-one-dimension-1

- **支撑内准确（$x = 1$）：** 在含噪对很多的地方，全部 $20$ 次拟合都停在真实得分 $+2.0$ 的 $\pm 0.2$ 以内。
- **远尾处任意（$x = 8$）：** 因为没有训练对落在 $|\tilde{x}| \approx 5$ 之外，回归损失在 $x = 8$ 施加零控制——拟合得分在几十个单位上剧烈摆动，甚至变号（指向*离开*数据）。
:::

::: {.slide title="用一个得分采样：Langevin 动力学（Sampling With One Score: Langevin Dynamics）"}
[经由得分的 MCMC]{.kicker}

给定单个噪声水平上的得分场 $\nabla\log p(\mathbf{x})$，**Langevin 动力学**攀登对数密度，同时注入单位布朗噪声以防止坍塌到一个模态上：

$$d\mathbf{X}_t = \frac{1}{2}\nabla\log p(\mathbf{X}_t)\,dt + d\mathbf{W}_t \;\xrightarrow{\text{Euler–Maruyama, step } h}\; \mathbf{x}_{k+1} = \mathbf{x}_k + \frac{h}{2}\mathbf{s}(\mathbf{x}_k) + \sqrt{h}\,\boldsymbol{\xi}_k$$

- **命题（$p$ 是平稳分布）：** 把漂移 $\mathbf{b} = \frac{1}{2}\nabla\log p$、单位扩散 $g = 1$ 与 $q_t = p$ 代入 Fokker–Planck 方程给出：
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$
- **步长方差偏差：** 在 $p = \mathcal{N}(0, v)$ 上，离散递归 $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ 有平稳方差 $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$，把真实方差高估 $O(h)$。
:::

::: {.slide title="单水平 Langevin 为什么在多模态数据上失败（Why Single-Level Langevin Fails on Multimodal Data）"}
[模态混合瓶颈]{.kicker}

当我们用倾斜混合 $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$ 的**精确得分**，跑 $10{,}000$ 条 Langevin 链、$2{,}000$ 步（$h = 0.01$）时，会发生什么？

@!score-matching-diffusion-flow-langevin

- **指数谷陷阱：** 逆着回复拉力穿越 $x = 0$ 附近的低密度谷，需要一串指数稀有的噪声踢（离开重模态的转移率 $0.5\%$，离开轻模态 $2$–$2.5\%$；混合弛豫要约 $67{,}000$ 步）。
- **错误的模态比例（$0.48$ 对 $0.20$）：** 从对称 $\mathcal{N}(0, 3^2)$ 出发的链只是滑进最近的模态并被困住，保持初始化的 $50/50$ 比例，而不是数据的 $80/20$ 权重。
:::

::: {.slide title="多尺度噪声怎样解决全部三种失败（How Multi-Scale Noise Solves All Three Failures）"}
[噪声条件得分匹配]{.kicker}

跨高斯加噪水平 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ 的连续统训练单个以时间为条件的得分网络 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$，治愈单水平得分匹配的全部三种缺陷：

::: {.cols .vc}
::: {.col}
1. **高噪声处没有空区域：** 在大的 $\sigma_t$，含噪密度填满采样器起步的整个空间。
2. **没有谷势垒（$\sigma \ge 1.94$）：** 一旦分量方差 $0.25 + \sigma^2 \ge \mu^2 = 4$，双模态谷消失成一条单模态钟形曲线。
3. **正确的模态比例：** 当逆向采样中噪声下降时，中间 $\sigma_t$ 上得分的分水岭按混合权重 $(0.8, 0.2)$ 的精确比例分配粒子。
:::

::: {.col .fig}
![](../img/mdl-dyn-noising-denoising.svg)
:::
:::
:::

::: {.slide title="噪声条件 DSM 损失与水平加权（The Noise-Conditional DSM Loss and Level Weightings）"}
[跨所有水平训练]{.kicker}

::: {.cols .vc}
::: {.col}
用权重调度 $w(t) > 0$，对噪声水平 $t \sim \mathcal{U}[\varepsilon, T]$ 平均 DSM 损失：

$$\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{t}\!\left[w(t)\,\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2\right]\right]$$

- **三种权重调度：** 未加权 $w(t) = 1$ 像 $d/\sigma_t^2$ 那样爆炸；**DDPM 简单** $w(t) = \sigma_t^2$ 把地板在所有水平上均等为 $d = O(1)$（$\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$）；**似然** $w(t) = g(t)^2$ 给逆向随机微分方程的 KL 定界。
:::

::: {.col .fig}
@fig:ch38-dyn-dsm-weight-schedules
:::
:::
:::

::: {.slide title="DDPM 是离散时间的方差保持随机微分方程（DDPM Is the Variance-Preserving SDE in Discrete Time）"}
[连接离散与连续]{.kicker}

**去噪扩散概率模型（DDPM）** 跑一条 $N = 1000$ 步的马尔可夫链，调度 $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$：

$$\mathbf{x}_t = \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1} + \sqrt{\beta_t}\,\boldsymbol{\epsilon}_t \quad \Longrightarrow \quad \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$$

@!score-matching-diffusion-flow-ddpm-marginal

- **精确 VP 随机微分方程转移：** 每一个 DDPM 步是 VP 随机微分方程 $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ 在区间 $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$ 上的*精确*转移。
- **一次抽取跳到任何水平：** 训练从不模拟 $1{,}000$ 步链——它在 $O(1)$ 时间从 $\mathbf{x}_0$ 直接采样 $\mathbf{x}_t$，噪声对信号 $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 从 $0.01$ 长到 $157$。
:::

::: {.slide title="DDPM 简单损失与祖先逆向随机微分方程采样器（DDPM Simple Loss and Ancestral Reverse-SDE Sampler）"}
[噪声预测与采样]{.kicker}

通过噪声预测网络参数化得分模型 $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$（$\sigma_t = \sqrt{1 - \bar{\alpha}_t}$），把 DDPM 训练与采样同基于得分的随机微分方程统一起来：

- **DDPM“预测噪声”损失：** 把 $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ 代入权重 $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ 的噪声条件 DSM 损失，抵消 $1/\sigma_t^2$ 因子：
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$
- **作为逆向 Euler–Maruyama 的祖先采样：** 从 $t = N$ 下到 $1$，经由
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  在 $\beta_t$ 的一阶上是 Anderson 逆向 VP 随机微分方程的 Euler–Maruyama 离散化（每个生成样本 $1{,}000$ 次网络求值）。
:::

::: {.slide title="DDIM：作为前向 Euler 的快速确定性采样（DDIM: Fast Deterministic Sampling as Forward Euler）"}
[经由概率流常微分方程跳过水平]{.kicker}

::: {.cols .vc}
::: {.col}
**DDIM** 预测 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$，并直接跳到更早的水平 $t' < t$。在重缩放坐标 $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ 与 $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ 中：

$$\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\,\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$$

- **精确前向 Euler 步：** DDIM 是 VP 概率流常微分方程 $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 上的一阶前向 Euler，使 $20$–$50$ 个确定性跨步成为可能。
:::

::: {.col .fig}
@fig:ch38-dyn-ddpm-to-ddim-euler
:::
:::
:::

::: {.slide title="DDIM 跨步误差：点质量对高斯收缩（DDIM Stride Error: Point Masses vs. Gaussian Shrinkage）"}
[分析 DDIM 截断误差]{.kicker}

因为 DDIM 是 $\bar{\sigma}$ 时钟里的一阶 Euler 求解器，它的跨步误差取决于 $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ 沿概率流轨迹弯曲多少：

::: {.cols .vc}
::: {.col}
- **在单个点质量上精确：** 当 $p_0 = \delta_{\mathbf{x}_0}$ 时，$\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ 沿精确射线是常数，因此**任何长度的一次 DDIM 跨步都精确**。
- **在 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 数据上收缩：** 精确流是恒等，但跨一个跨步把 $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ 保持固定，把每一个样本收缩：
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  其中 $\bar{\alpha}_t = \cos^2\phi_t$（$10$ 个跨步 $0.832\times$，$50$ 个跨步 $0.964\times$）。
:::

::: {.col .fig}
![](../img/mdl-dyn-ddim-strides.svg)
:::
:::
:::

::: {.slide title="测量 DDIM 跨步收缩与收敛（Measuring DDIM Stride Contraction and Convergence）"}
[$10$ 对 $50$ 对 $999$ 个跨步]{.kicker}

在 $\mathcal{N}(0, 1)$ 数据与标准化双模态混合上，用精确噪声预测 $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$，比较 $10$、$50$ 与 $999$（每个水平一个）个等间隔 DDIM 跨步：

@!mdl-score-matching-diffusion-flow-ddim-trading-noise-for-speed

- **一阶 Euler 收敛：** 从 $10$ 增到 $50$ 个跨步（$5\times$ 更细的步）把高斯收缩误差削减 $4.7\times$（$1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$），并把混合终点间隙从约 $0.08$ 降到约 $0.015$。
:::

::: {.slide title="最小二乘得分上的 DDIM 恢复模态权重（DDIM on Least-Squares Scores Recovers Mode Weights）"}
[端到端多水平学习]{.kicker}

在倾斜 $0.8 / 0.2$ 混合上，对 $50$ 跨步 DDIM 采样器访问的 $50$ 个噪声水平的每一个，用岭最小二乘拟合我们的 $17$ 特征线性模型：

@!mdl-score-matching-diffusion-flow-denoising-diffusion-implicit-models-1

::: {.d2l-note .rule}
**多水平回归解决模态加权：** 在单水平 Langevin 用*精确*得分把 $48\%$ 的样本留在轻模态之处，$50$ 跨步 DDIM 在*最小二乘拟合*得分上把真实的 $20\%$ 轻模态质量恢复到百分之一或二以内，并以百分之几的 KS 距离匹配精确得分 DDIM 轨迹。
:::
:::

::: {.slide title="经由贝叶斯法则的分类器与无分类器引导（Classifier and Classifier-Free Guidance via Bayes' Rule）"}
[条件导向]{.kicker}

::: {.cols .vc}
::: {.col}
由贝叶斯法则，$\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$。**无分类器引导**（Classifier-Free Guidance, CFG）用引导尺度 $\gamma \ge 1$ 放大这一类别差：

$$\tilde{\mathbf{s}}_{\boldsymbol{\theta}}(\mathbf{x}, t, y) = \mathbf{s}_\varnothing + \gamma\big(\mathbf{s}_y - \mathbf{s}_\varnothing\big) = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$$

- **被打破的曲率界（$\gamma > 1$）：** 一旦 $\gamma$ 很大，$-\nabla^2\log\tilde{p}_t$ 超过任何真实含噪密度的普遍 $1/\sigma_t^2$ 界，把终点模态锐化并向外移位。
:::

::: {.col .fig}
@fig:ch38-dyn-cfg-extrapolation
:::
:::
:::

::: {.slide title="测量高引导尺度下的模态移位（Measuring Mode Shift Under High Guidance Scales）"}
[引导实验]{.kicker}

朝右边模态（$y = \mathcal{N}(+0.970, 0.243^2)$）跑 $1{,}000$ 步祖先逆向链，跨引导尺度 $\gamma \in \{1, 3, 10\}$：

@!mdl-score-matching-diffusion-flow-guidance-steering-with-bayes-rule

::: {.d2l-note}
在 $\gamma = 1$（精确贝叶斯法则），链恢复精确类别均值 $0.970$ 与标准差 $0.243$。在 $\gamma = 3$ 与 $\gamma = 10$，线性外推把样本推*离*相对的左边模态，把终点均值向外移到 $1.03$ 与 $1.08$。
:::
:::

::: {.slide title="概念检查：得分匹配、DDIM 与引导（Concept Check: Score Matching, DDIM, and Guidance）"}
[概念检查]{.kicker}

检验你对得分匹配与扩散采样器的理解：

1. **非零 DSM 损失：** 你在 $d = 100$ 维数据、噪声水平 $\sigma = 0.1$ 上训练高容量得分网络，并且 DSM 损失 $2J_{\text{DSM}}$ 在 $9{,}800$ 附近走平。这一大损失表明欠拟合吗？
2. **Tweedie 去噪器：** 给定噪声尺度 $\sigma = 0.5$ 的含噪观测 $\tilde{\mathbf{x}}$，那里学到的得分求值为 $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$，MMSE 估计 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 是什么？
3. **CFG 线性组合：** 在引导尺度 $\gamma = 7.5$ 的无分类器引导中，条件得分 $\mathbf{s}_y$ 与无条件得分 $\mathbf{s}_\varnothing$ 上放什么权重？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **不是。** 由回归引理，不可约贝叶斯风险地板是 $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$。损失 $9{,}800$ 可以是全局最优拟合。
2. 由 Tweedie 公式，$\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$。
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$（越过 $\mathbf{s}_y$、离开 $\mathbf{s}_\varnothing$ 的线性外推）。
:::
:::

::: {.slide title="小结：得分匹配与扩散采样器（Summary: Score Matching and Diffusion Samplers）"}
[要点]{.kicker}

| 方法 / 定理 | 数学公式 | 角色与实践特征 |
| :--- | :--- | :--- |
| **Hyvärinen 恒等式（ISM）** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | 去掉未知的 $\nabla\log p$，但 $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ 花费 $O(d)$ 次反向传播 |
| **Vincent 定理（DSM）** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | 对 $-\boldsymbol{\epsilon}/\sigma_t$ 的无迹回归；最优地板是 $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |
| **Tweedie 公式** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | 把任何得分或噪声预测器变成 MMSE 干净点去噪器 |
| **DDPM 前向与损失** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$，$w(t) = \sigma_t^2$ | 精确离散 VP 随机微分方程转移；$\sigma_t^2$ 权重抵消 $1/\sigma_t^2$ 地板 |
| **DDIM 确定性跨步** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | 坐标 $(\bar{\sigma}, \bar{\mathbf{x}})$ 中 VP 概率流常微分方程上的前向 Euler |
| **无分类器引导** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | 经由贝叶斯法则放大类别方向；$\gamma > 1$ 打破 $1/\sigma_t^2$ 曲率界 |
:::
