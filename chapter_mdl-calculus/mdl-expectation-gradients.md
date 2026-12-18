# 期望及其梯度（Expectations and Their Gradients）
:label:`sec_mdl-expectation-gradients`

到目前为止我们最小化的几乎每一个损失都是一个平均：对一小批量（minibatch）样本，对随机的暂退法（dropout）掩码，或对注入输入的噪声。只要随机性的来源不依赖于模型参数，对这样的平均求导就是直接的。平均的导数等于导数的平均，因此小批量梯度（gradient）下降直接计算它，不需要任何额外装置。困难出现在参数控制概率分布本身的时候。变分自编码器从均值与方差（variance）由编码器产生的分布里抽取潜变量；策略梯度智能体（:numref:`sec_policygradient`）从它试图改进的那份策略本身里采样动作。在两种情形里，目标都是对样本的期望（expectation），而样本的分布随参数移动，然而一个样本一旦抽出来，就只是一个数。它不记得生成它的那个参数。

考虑这类问题里最简单的一个。设 $X\sim\mathcal N(\theta,1)$ 是均值为 $\theta$、单位方差的正态随机变量，并取期望平方损失

$$
\ell(\theta)=\mathbb{E}\bigl[X^2\bigr]=\theta^2+1 .
$$

闭式立刻由写下 $X=\theta+Z$、$Z$ 标准正态得出：$\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$，其中由对称性 $\mathbb{E}[Z]=0$，并且 $\mathbb{E}[Z^2]=1$（:numref:`subsec_mdl-integration-by-parts`）。在 $\theta=1.5$ 处，精确导数是 $\ell'(1.5)=3$。然而实践中，模型可以抽取 $X$ 的样本，却不能以闭式求 $\ell(\theta)$。那么，我们如何只从样本估计 $\ell'(\theta)$？

微积分给出两个根本不同的答案。两者都把期望写成积分（integral）（:numref:`sec_mdl-integral_calculus`），并把导数传进积分里面。从那里它们分道：*得分函数*（score function）估计对概率密度求导，而让样本不动；*路径式*（pathwise）估计对样本求导，而让噪声密度不动。没有一种方法在每一种情形里都占优，比较它们（:numref:`subsec_mdl-stochastic-gradient-estimators`）是本节的中心目标。首先，我们简短地回忆期望如何写成积分，并确立何时把导数传进积分是合法的，因为微妙的错误正是从这一步钻进来的。
```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-expectation-gradients-expectations-and-their-gradients}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 作为积分的期望（Expectations as Integrals）
:label:`subsec_mdl-integration-in-probability`

在对任何东西求导之前，让我们固定密度与期望的记号。概率那一章详细发展这两个概念（:numref:`sec_mdl-random_variables`）；这里我们用上一节的积分语言重述它们。区域 $\mathcal X$ 上的概率**密度**（density）是一个非负函数，其总积分等于 $1$：

$$
p(x)\ge 0, \qquad \int_{\mathcal X} p(x)\,dx = 1 .
$$
:eqlabel:`eq_mdl-density`

密度为 $p$ 的随机变量 $X$ 落在区间 $[a, b]$ 里的概率，是 $p$ 在该区间上的面积，$P(a\le X\le b)=\int_a^b p(x)\,dx$（:numref:`sec_mdl-random_variables`）。因为密度度量的是单位长度上的概率，而不是概率本身，它的值可以超过 $1$；例如，$[0,\tfrac12]$ 上的均匀密度在其支撑上处处等于 $2$。我们的主要贯穿例子是**标准正态**分布 $\mathcal N(0,1)$，其密度 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ 由 :numref:`sec_mdl-integral_calculus` 的高斯积分归一化。

**期望**计算 $X$ 的加权平均，或函数 $g(X)$ 的加权平均，每个结果按其概率密度加权：

$$
\mathbb{E}[X] = \int_{\mathcal X} x\,p(x)\,dx,
\qquad
\mathbb{E}[g(X)] = \int_{\mathcal X} g(x)\,p(x)\,dx .
$$
:eqlabel:`eq_mdl-expectation`

只要积分绝对收敛，$\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$，期望 $\mathbb{E}[g(X)]$ 就有定义。重尾分布可以违反这个条件；例如练习 :exref:`ex_mdl-integral-calculus-heavy-tails` 里的柯西密度没有有限均值。

在深度学习里，期望很少有闭式，而且它们常常生活在成千上万维里，网格上的数值求积根本谈不上。取而代之，我们从 $p$ 抽取独立样本 $x_1,\ldots,x_n$，并形成样本平均 $\frac1n\sum_{i=1}^n g(x_i)$，称为*蒙特卡洛*（Monte Carlo）估计。若单个样本 $g(X)$ 的标准差是 $\sigma$，蒙特卡洛平均的均方根误差是 $\sigma/\sqrt n$，与维数无关（:numref:`subsec_mdl-monte-carlo`）。本节的两个梯度估计都是这种形式的蒙特卡洛平均。因为两者对同一个真梯度都无偏，它们只在单个样本的散布上不同，因此单样本标准差 $\sigma$ 是比较它们的自然尺度。

## 在积分号下求导（Differentiation under the Integral Sign）

### 交换（The Swap）

我们的玩具损失 $\ell(\theta)=\mathbb{E}[X^2]$ 是一个随参数 $\theta$ 变化的积分。一般地，参数可以在两个地方影响积分：通过积分限，这由微积分基本定理（fundamental theorem of calculus）（:numref:`sec_mdl-integral_calculus`）处理；或者通过被积函数本身。

当积分限固定、只有被积函数依赖于 $\theta$ 时，我们把导数传进积分来求导：

$$
\frac{d}{d\theta} \int f(x, \theta)\,dx
= \int \frac{\partial f}{\partial\theta}(x, \theta)\,dx .
$$
:eqlabel:`eq_mdl-diff-under-integral`

几何上，总面积的变化率等于高度逐点变化率的积分。我们把导数与积分的这次交换称为*交换*（swap）；两个梯度估计都依赖它。乍看这条恒等式无害，因为导数是差商的极限，积分是和的极限，而有限的和与差总是可交换的。然而交换两个极限从来不是自动的，需要正则性条件。在 $x$ 的有界区间上，$\partial_\theta f$ 对两个变量的连续性就够了。在无界区域上，我们还需要一个关于 $x$ 的可积函数，对 $\theta$ 附近的所有 $\theta'$ 都控制 $|\partial_\theta f(x,\theta')|$（控制收敛定理的一个直接推论，不加证明地引自 :cite:`Folland.1999`）。对我们的贯穿例子 $f(x,\theta)=x^2p_\theta(x)$ 与正态密度，这样的控制界总是存在，因为高斯尾衰减得比任何多项式增长都快。

### 莱布尼茨法则（The Leibniz Rule）

当积分限也随 $\theta$ 移动时，单纯的交换是不完整的，并给出错误的答案。莱布尼茨法则（Leibniz rule）补上缺失的边界项：内部的变化与扫过的边界只是相加（:numref:`fig_mdl-leibniz-boundary`）。

**命题（莱布尼茨法则）。** *设 $f$ 与 $\partial_\theta f$ 在一个包含 $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ 的区域上连续，$\theta$ 在一个开区间里，并设 $a$ 与 $b$ 可微。则*

$$
\frac{d}{d\theta} \int_{a(\theta)}^{b(\theta)} f(x, \theta)\,dx
= \int_{a(\theta)}^{b(\theta)} \frac{\partial f}{\partial\theta}(x,\theta)\,dx
+ f\bigl(b(\theta), \theta\bigr)\,b'(\theta)
- f\bigl(a(\theta), \theta\bigr)\,a'(\theta) .
$$
:eqlabel:`eq_mdl-leibniz`

**证明。** 定义 $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$。由微积分基本定理，$\partial_\beta H=f(\beta,\theta)$ 且 $\partial_\alpha H=-f(\alpha,\theta)$，而在有界区间 $[\alpha,\beta]$ 上的交换给出 $\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$。因为三个偏导数（partial derivative）都连续，多元链式法则（chain rule）（:numref:`sec_mdl-chain-rule-graphs`）适用于复合 $\theta\mapsto H(a(\theta),b(\theta),\theta)$，并把三项按 $a'(\theta)$、$b'(\theta)$ 与 $1$ 加权合并。$\blacksquare$

![$f(x,\theta)=x/\theta$ 在 $[0,\theta]$ 上的莱布尼茨法则，即均匀分布的例子。当 $\theta$ 增加 $d\theta$ 时，被积曲线移到 $f(\cdot,\theta+d\theta)$（虚线；这里它下降，因此阴影区域代表失去的面积），同时右边界向外移动，扫进一条高度为 $f(b,\theta)$、宽度为 $b'\,d\theta$ 的细条。](../img/mdl-cal-leibniz-boundary.svg)
:label:`fig_mdl-leibniz-boundary`

忽略边界项不是小的不精确；它可以翻转导数的符号。设 $X$ 在 $[0,\theta]$ 上均匀，密度为 $1/\theta$。它的均值是 $\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$，导数是 $+\tfrac12$。只对被积函数求导给出 $\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$，符号错了。加上上边界的贡献 $f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$，恢复真导数 $-\tfrac12+1=+\tfrac12$。每当分布的支撑依赖于参数，单纯的交换就不合法（练习 :exref:`ex_mdl-integral-calculus-moving-support` 算出 $\mathbb{E}[X^2]$）。

### 对数-积分-指数（Log-Integral-Exp）

交换也产生对数-求和-指数函数的连续对应物。把链式法则与 :eqref:`eq_mdl-diff-under-integral` 用到 $\log\int e^{\theta x}p(x)\,dx$ 上，得到

$$
\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx=\frac{\int x\,e^{\theta x}p(x)\,dx}{\int e^{\theta x}p(x)\,dx}.
$$

右端是 $x$ 在与 $e^{\theta x}p(x)$ 成比例的指数*倾斜*（tilted）密度下的均值。对标准正态密度，经由 $\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ 配方，表明倾斜密度是 $\mathcal N(\theta,1)$，并且 $\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$，其导数 $\theta$ 确实是倾斜均值。正如对数-求和-指数的梯度是 softmax 向量，对数-积分-指数的梯度是一个期望。我们将在 :numref:`sec_mdl-exponential-family` 里再次遇到这条恒等式，作为对数配分函数的导数 $A'(\eta)$。

## 得分函数梯度与路径式梯度（Score-Function and Pathwise Gradients）
:label:`subsec_mdl-stochastic-gradient-estimators`

把交换用到期望损失上，给出积分 $\int g(x)\,\partial_\theta p_\theta(x)\,dx$。不幸的是，我们不能用蒙特卡洛抽样直接估计这个积分：$\partial_\theta p_\theta$ 不是概率密度（它既取正值也取负值，并且积分为零），因此我们不能从它抽样。两条简单的恒等式把这个积分改写回一个样本能够估计的期望。

### 得分函数估计（The Score-Function Estimator）

设 $p_{\boldsymbol\theta}$ 是由 $\boldsymbol\theta$ 参数化的密度。把链式法则用到 $\log p_{\boldsymbol\theta}(x)$ 上，得到**对数导数恒等式**（log-derivative identity）：

$$
\nabla_{\boldsymbol\theta}\,p_{\boldsymbol\theta}(x)=p_{\boldsymbol\theta}(x)\,\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x).
$$
:eqlabel:`eq_mdl-log-derivative`

用话说，密度的梯度等于密度本身乘以其对数的梯度，这个向量称为**得分**（score） $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$。只要交换合法，并且 $p_{\boldsymbol\theta}$ 的支撑不随 $\boldsymbol\theta$ 移动，得分的期望就是零：$\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$。$[0,\theta]$ 上的均匀密度说明为什么固定支撑是本质的：它的得分是 $\partial_\theta\log(1/\theta)=-1/\theta$，期望是 $-1/\theta\ne0$，因为对 $\int_0^\theta p_\theta(x)\,dx=1$ 求导也带上边界项 $p_\theta(\theta)=1/\theta$。得分均值为零这一性质，也是费舍尔信息（Fisher information）的起点（:numref:`sec_mdl-maximum_likelihood`）。

把 :eqref:`eq_mdl-log-derivative` 乘上一个不依赖于 $\boldsymbol\theta$ 的函数 $g(x)$ 再积分，得到**得分函数恒等式**（score-function identity）：

$$
\nabla_{\boldsymbol{\theta}}\,\mathbb{E}_{X\sim p_{\boldsymbol{\theta}}}[g(X)]
=\int g(x)\,\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}(x)\,dx
= \mathbb{E}\bigl[g(X)\,\nabla_{\boldsymbol{\theta}}\log
p_{\boldsymbol{\theta}}(X)\bigr].
$$
:eqlabel:`eq_mdl-score-function-gradient`

这条恒等式把期望损失的梯度变回 $p_{\boldsymbol\theta}$ 下的一个期望：每个样本的损失 $g(x)$ 按 $\boldsymbol\theta$ 提高该样本对数概率的强度来加权。要用蒙特卡洛估计它，我们抽取样本 $x_i\sim p_{\boldsymbol\theta}$，并平均 $g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$。在强化学习里，这就是策略梯度方法的 REINFORCE 估计（:numref:`sec_policygradient`）:cite:`Williams.1992`。（若 $g$ 也直接依赖于 $\boldsymbol\theta$，乘积法则只是加上一项 $\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$。）

因为得分均值为零，我们可以从 $g(X)$ 减去任何一个常数**基线**（baseline） $b$（不依赖于 $x$）而不给估计引入偏差（:numref:`sec_baselines`）：$\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$。选得好的 $b$ 可以大幅降低估计的方差。

### 路径式估计（The Pathwise Estimator）

第二条恒等式恢复样本对 $\boldsymbol\theta$ 的记忆。常常，来自 $p_{\boldsymbol\theta}$ 的样本可以由一个确定性变换 $x=T_{\boldsymbol\theta}(\mathbf z)$ 作用在辅助噪声变量 $\mathbf z\sim q$ 上生成，而这份分布不依赖于 $\boldsymbol\theta$。例如，正态随机变量 $\mathcal N(\mu,\sigma^2)$ 不过是 $\mu+\sigma z$，$z\sim\mathcal N(0,1)$。把期望改写成对 $\mathbf z$ 的积分，就把 $\boldsymbol\theta$ 从密度里完全拿掉，因此交换给出**路径式恒等式**（pathwise identity）：

$$
\nabla_{\boldsymbol\theta}\,
\mathbb{E}_{X\sim p_{\boldsymbol\theta}}[g(X)]
=\nabla_{\boldsymbol\theta}\int g\bigl(T_{\boldsymbol\theta}(\mathbf z)\bigr)\,q(\mathbf z)\,d\mathbf z
=\mathbb{E}_{\mathbf z\sim q}
\Bigl[\nabla_{\boldsymbol\theta}\,
 g\bigl(T_{\boldsymbol\theta}(\mathbf z)\bigr)\Bigr].
$$
:eqlabel:`eq_mdl-pathwise-gradient`

这个估计不对密度求导，而是直接穿过样本求导：自动微分（automatic differentiation）追踪从 $\boldsymbol\theta$ 经过 $T_{\boldsymbol\theta}$ 进入 $g$ 的路径。称为*重参数化*（reparameterization）技巧，这就是变分自编码器如何穿过高斯潜变量反向传播（backpropagation）的方式 :cite:`Kingma.Welling.2014,rezende2014stochastic`。估计本身更老：仿真文献早就以路径式导数与无穷小扰动导数（infinitesimal-perturbation derivative）的名字使用它 :cite:`Mohamed.Rosca.Figurnov.ea.2020`。合法使用要求 $T_{\boldsymbol\theta}$ 对 $\boldsymbol\theta$ 可微，$g$ 沿路径可微（当 $X$ 有连续密度时，Lipschitz 的 $g$ 就够了），以及交换所需的可积控制界。注意边界项永远不出现，即使 $X$ 的支撑随 $\boldsymbol\theta$ 移动，因为积分是对 $\mathbf z$ 取的，其密度 $q$ 保持固定。

对 $g$ 的可微性要求不是我们可以忽略的技术细节。考虑阶跃函数 $g(x)=\mathbf{1}(x>0)$，对正的 $x$ 等于 $1$，否则为 $0$，并设 $X=\theta+z$。真期望 $\mathbb{E}[g(X)]=P(z>-\theta)$ 的导数是 $\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$，在 $\theta=1.5$ 处大约是 $0.13$。然而路径式样本 $\partial_\theta\mathbf{1}(\theta+z>0)$ 对每一个 $z$ 都是 $0$，除了单点 $z=-\theta$（概率为零的事件），因此路径式估计以概率 $1$ 返回 $0$。对照之下，得分函数样本 $\mathbf{1}(x>0)\,z$ 的期望是 $\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$，恢复精确导数。因为得分函数估计从不穿过 $g$ 或采样步骤求导，它对不连续损失以及离散分布同样适用，例如 Bernoulli 或类别选择，那里不存在从 $\boldsymbol\theta$ 到样本的可微路径。

### 两种估计的比较（The Two Estimators Compared）

我们现在有同一个导数的两个无偏估计，而贯穿例子 $\ell(\theta)=\mathbb{E}[X^2]$、$X=\theta+z$ 简单到可以用手算出两者的方差。对路径式估计，单个样本贡献 $\partial_\theta(\theta+z)^2 = 2X$，其方差是 $\textrm{Var}(2X)=4$。对得分函数估计，正态位置族的得分是 $\partial_\theta\log p_\theta(X)=X-\theta=z$，因此一个样本贡献 $X^2z$，或在使用基线 $b$ 时贡献 $(X^2-b)z$。为了求 $X^2z$ 的方差，我们用标准正态矩 $\mathbb{E}[z^2]=1$、$\mathbb{E}[z^4]=3$ 与 $\mathbb{E}[z^6]=15$，它们都来自 Stein 恒等式 $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$（:numref:`subsec_mdl-integration-by-parts`）。由对称性，$z$ 的所有奇次幂在二阶矩里消失：

$$
\mathbb{E}\bigl[(\theta+z)^4z^2\bigr]=\theta^4\,\mathbb{E}[z^2]+6\theta^2\,\mathbb{E}[z^4]+\mathbb{E}[z^6]=\theta^4+18\theta^2+15.
$$

减去均值的平方 $(2\theta)^2$，留下方差 $\theta^4+14\theta^2+15$。使方差最小的常数基线原来是 $b^\star=\theta^2+3$，把方差降到 $8\theta^2+6$（练习 :exref:`ex_mdl-integral-calculus-quartic-estimators`）。在 $\theta=1.5$ 处，三个单样本标准差是：路径式估计 $2$，朴素得分函数估计 $7.18$，带最优基线的得分函数估计 $4.90$。尽管基线帮助明显，对这个损失它填不平差距，因为对每一个 $\theta$ 都有 $8\theta^2+6>4$。

让我们在一次蒙特卡洛模拟里检验全部三个闭式预测。因为路径式导数不过是 $2x_i$，这里我们甚至不需要自动微分。若代数是对的，三个样本标准差应当落在 $2$、$7.18$ 与 $4.90$ 附近，并且每个样本均值都应当落在真导数 $3$ 的几个标准误 $\mathrm{sd}/\sqrt n$ 之内。
```{.python .input #mdl-integral-calculus-score-function-and-pathwise-gradients-1}
theta, n = 1.5, 200_000
z = np.random.default_rng().standard_normal(n)     # noise, independent of theta
x = theta + z                                      # samples of N(theta, 1)
pathwise = 2 * x                                   # d/dtheta (theta + z_i)^2
score = x**2 * z                                   # g(x) times the score x - theta
baseline = (x**2 - (theta**2 + 3)) * z             # with the optimal baseline
exact_sd = {'pathwise': 2, 'score': math.sqrt(theta**4 + 14 * theta**2 + 15),
            'score+baseline': math.sqrt(8 * theta**2 + 6)}
print(f'true derivative 2*theta = {2 * theta}')
for name, s in zip(exact_sd, [pathwise, score, baseline]):
    print(f'{name:15s} mean={s.mean():.4f}  sd={s.std():.3f} '
          f'(exact {exact_sd[name]:.3f})  se={s.std() / math.sqrt(n):.4f}')
```

在典型的运行里，三个均值都落在 $3$ 的一两个标准误之内，经验标准差与闭式预测相差在百分之几以内。对固定的样本预算，路径式估计大约比朴素得分函数估计准确 $3.6$ 倍；等价地，朴素得分函数估计需要大约十三倍的样本才能达到同样的精度。

然而，若由此断定路径式估计的方差总是更低，那就错了。考虑振荡损失 $g(x)=\sin(\omega x)$，其期望的真导数是 $\omega\cos(\omega\theta)e^{-\omega^2/2}$。路径式样本 $\omega\cos(\omega X)$ 随频率 $\omega$ 缩放，标准差接近 $\omega/\sqrt2$，而得分函数样本 $\sin(\omega X)\,z$ 的标准差至多是 $\sqrt{\mathbb{E}[z^2]}=1$，因为 $|\sin|\le1$。每当被积函数快速振荡，它的导数可以很大，即使它的值保持有界。让我们在 $\omega=1$ 与 $\omega=3$ 处比较两种估计，复用已经抽好的样本。
```{.python .input #integral-score-wins}
for omega in [1, 3]:
    true = omega * math.cos(omega * theta) * math.exp(-omega**2 / 2)
    path, score = omega * np.cos(omega * x), np.sin(omega * x) * z
    print(f'omega={omega}  true={true:+.4f}  pathwise {path.mean():+.4f} '
          f'(sd {path.std():.2f})  score {score.mean():+.4f} (sd {score.std():.2f})')
```

即使在 $\omega=1$ 处，得分函数估计的散布已经更小（大约 $0.5$ 对 $0.7$），而在 $\omega=3$ 处它以三倍胜出（大约 $0.7$ 对 $2.1$）。两个样本均值都与精确导数相符，落在几个标准误之内。

没有一种估计在每一个问题里都占优。路径式估计对 $g$ 求导，因此每当 $g'$ 很大，它的方差就增长；得分函数估计把 $g$ 乘以得分，因此每当 $g$ 本身很大，它的方差就增长。在两种情形里，单样本标准差 $\sigma$ 决定为了给定精度需要多少样本。因为 $\sigma$ 也依赖于我们从中抽样的分布，选择一个使 $\sigma$ 变小的提议分布，就直接通向重要性采样（importance sampling），我们在 :numref:`sec_mdl-bayesian-computation` 里讨论它。

## 小结

当模型的参数支配其样本的分布时，期望损失的梯度必须先改写成一个期望，蒙特卡洛抽样才能估计它。两种做法都把导数传进积分，这一步需要一个可积的控制界，并且每当积分限随参数移动，还需要莱布尼茨法则的边界项。得分函数恒等式对对数密度求导；它对任意损失 $g$ 和离散随机变量都有效，尽管它的样本随 $g$ 的大小缩放，没有好的基线时可以很吵。路径式恒等式穿过一个重参数化的样本求导；它要求 $g$ 可微，并且常常、尽管不总是、达到低得多的方差。因为两种估计的均方根误差都是 $\sigma/\sqrt n$（:numref:`subsec_mdl-monte-carlo`），单样本标准差 $\sigma$ 决定对给定问题哪一种更可取。

## 练习

1. **移动的支撑。** 设 $X$ 在 $[0,\theta]$ 上均匀，$\theta>0$，于是 $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$，并且 $\ell'(\theta)=\tfrac{2\theta}{3}$。
    1. 用莱布尼茨法则 :eqref:`eq_mdl-leibniz` 对 $\ell$ 求导。结果的哪一部分由单纯的交换 :eqref:`eq_mdl-diff-under-integral` 产生，哪一部分被它漏掉？
    1. 在支撑上，$\log p_\theta(x)=-\log\theta$。计算得分函数估计 $X^2\,\partial_\theta\log p_\theta(X)$（:eqref:`eq_mdl-score-function-gradient`）的期望。然后设 $g$ 在 $[0,\infty)$ 上连续。证明 $g(X)\,\partial_\theta\log p_\theta(X)$ 的均值等于把单纯的交换 :eqref:`eq_mdl-diff-under-integral` 用到 $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$ 上。作为 $\frac{d}{d\theta}\mathbb{E}[g(X)]$ 的估计，它的偏差是什么，用 $g(\theta)$ 与 $\theta$ 表示？
    1. 写下 $X=\theta U$，$U$ 在 $[0,1]$ 上均匀，并计算路径式估计（:eqref:`eq_mdl-pathwise-gradient`）的期望。为什么它不需要边界项，尽管 $X$ 的支撑随 $\theta$ 移动？
   :exlabel:`ex_mdl-integral-calculus-moving-support`

1. [code] **四次损失的估计方差。** ● 设 $X\sim\mathcal N(\theta,1)$，写下 $X=\theta+z$，并设 $s(X)=\partial_\theta\log p_\theta(X)=z$ 是得分。
    1. 取 $g(X)=X^4$，于是 $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$。从 :eqref:`eq_mdl-pathwise-gradient` 推导单样本路径式估计，从 :eqref:`eq_mdl-score-function-gradient` 推导单样本得分函数估计。用练习 :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) 的恒等式证明两者的均值都是 $4\theta^3+12\theta$。
    1. 对常数基线 $b$，证明 $(g(X)-b)\,s(X)$ 的方差由 $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$ 最小化。对 $g(X)=X^2$ 证明 $b^\star=\theta^2+3$，并用 $\mathbb{E}[z^2]=1$、$\mathbb{E}[z^4]=3$、$\mathbb{E}[z^6]=15$ 推导正文引用的三个方差 $4$、$\theta^4+14\theta^2+15$ 与 $8\theta^2+6$。
    1. 对 $g(X)=X^4$ 求 $b^\star$。在 $\theta\in\{0,1,2\}$ 处用 $10^6$ 个样本，估计路径式估计、得分函数估计、以及带基线的得分函数估计的标准差。对哪个 $\theta$ 基线的收益最大，它是否曾经填平与路径式估计的差距？从 $g'$ 与 $g$ 的大小解释这个排序。
    1. 在 $\theta=1.5$ 处取 $g(x)=\mathbf{1}(x>0)$。正文表明路径式估计对几乎每一个样本都是 $0$，而得分函数估计 $\mathbf{1}(x>0)\,z$ 有正确的均值 $\varphi(\theta)=0.1295$。用模拟验证两者。
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

1. [extended] **穿过一次抛硬币的梯度。** ●● 当 $x$ 是离散选择时，不存在从 $\theta$ 到样本的可微路径，因此路径式估计不存在。连续松弛，例如 Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017`，造出一个可微的替代，而直通估计（straight-through estimator）:cite:`Bengio.Leonard.Courville.2013` 在前向传播（forward pass）里用硬样本、在反向传播里用替代；两者对原始目标都有偏。本题度量这份偏差。:citet:`Tucker.Mnih.Maddison.ea.2017` 在一个玩具问题上说明它。单个 Bernoulli 变量 $b\in\{0,1\}$ 有 $P(b=1)=\sigma(\theta)$，其中 $\theta$ 是一个 logit，目标是 $\ell(\theta)=\mathbb{E}[(b-t)^2]$，靶值 $t=0.45$。设 $U$ 在 $(0,1)$ 上均匀，设 $\zeta=\log U-\log(1-U)$，并对温度 $\tau>0$，设 $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$，即 Gumbel-softmax 松弛的两类情形。
    1. 以闭式计算 $\ell(\theta)$ 与 $\ell'(\theta)$。哪个概率 $\sigma(\theta)$ 使 $\ell$ 最小，有限的 $\theta$ 能否达到它？
    1. 证明 $b=\mathbf{1}(z>\tfrac12)$ 对每一个 $\tau$ 都满足 $P(b=1)=\sigma(\theta)$。
    1. 实现 $\ell'(\theta)$ 的三个单样本估计：带基线 $\ell(\theta)$ 的 REINFORCE :eqref:`eq_mdl-score-function-gradient`；松弛估计 $\frac{d}{d\theta}(z-t)^2$；以及直通估计 $2(b-t)\frac{dz}{d\theta}$，它在损失里用硬样本、在导数里用松弛样本。对 $\theta\in\{-2,0,2\}$ 与 $\tau\in\{1,0.5,0.1\}$，把每个估计的均值与标准差对照 $\ell'(\theta)$ 列成表。每个估计的偏差如何依赖于 $\theta$ 与 $\tau$？
    1. 从 $\theta=0$ 出发、步长（step size） $1$，对 $\theta$ 做 $5000$ 步随机梯度下降，分别用 REINFORCE，以及每个 $\tau$ 下的松弛估计与直通估计，并把 REINFORCE 的基线换成过去损失的指数移动平均。画出每次运行沿途的 $\ell(\theta)$。通过对 $U$ 求积计算松弛目标 $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$，并把它的极小化点与松弛运行稳定下来的 $\theta$ 值比较。降低 $\tau$ 如何在松弛估计的偏差与它的方差之间做权衡？
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

[讨论](https://d2l.discourse.group/t/36878)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.7]{.kicker}

期望及其梯度<br>**积分号下求导 · 莱布尼茨法则 · 得分函数（REINFORCE） · 路径式重参数化 · 方差权衡**
:::
:::

::: {.slide title="当参数支配抽样分布时（When Parameters Govern the Sampling Distribution）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数化抽样出现在哪里：** 变分自编码器抽取潜码 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$，强化学习策略抽取动作 $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$。
- **切断计算图的障碍：** 一个原始样本 $x_i \sim p_{\boldsymbol{\theta}}$ 只是一个数，没有把它连到 $\boldsymbol{\theta}$ 的计算图（computation graph）。
- **贯穿基准：** 对 $X \sim \mathcal{N}(\theta, 1)$ 与 $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$，在 $\theta = 1.5$ 处的真斜率是 $\ell'(1.5) = 2\theta = 3$。
:::

::: {.col .fig .big}
@fig:ch34-calc-param-dependent-sampling
:::
:::
:::

::: {.slide title="作为积分的期望与蒙特卡洛误差（Expectations as Integrals and Monte Carlo Error）"}
[基础]{.kicker}

::: {.cols .vc}
::: {.col}
- **作为积分的期望：** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$，由 $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$ 近似。
- **与维数无关的均方根误差（$\sigma/\sqrt{n}$）：** 均方根误差按 $\sigma/\sqrt{n}$ 缩放，与维数 $d$ 无关。
- **尺度：** 任何无偏梯度估计的样本效率，由其单样本标准差 $\sigma$ 支配。
:::

::: {.col .fig .big}
@fig:ch34-calc-mc-rmse-scaling
:::
:::
:::

::: {.slide title="在积分号下求导：交换（Differentiating Under the Integral Sign: The Swap）"}
[交换极限]{.kicker}

::: {.cols .vc}
::: {.col}
- **内部交换：** 在固定支撑 $\mathcal{X}$ 上，$\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$。
- **正则性条件：** 在有界 $[a, b]$ 上 $\partial_\theta f$ 联合连续，外加无界 $\mathbb{R}$ 上的可积控制界 $|\partial_\theta f(x, \theta')| \le M(x)$（高斯尾满足它）。
:::

::: {.col .fig .big}
@fig:ch34-calc-integral-swap
:::
:::
:::

::: {.slide title="对数-积分-指数与指数族倾斜（Log-Integral-Exp and Exponential Family Tilting）"}
[连续的 softmax]{.kicker}

::: {.cols .vc}
::: {.col}
- **对数配分函数的导数：** 经由交换对 $\log\int e^{\theta x}p(x)\,dx$ 求导，给出在 $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$ 下的倾斜期望 $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$。
- **标准正态的检验：** 对 $Z \sim \mathcal{N}(0, 1)$，$\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ 的导数是 $\theta$，与 $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$ 的均值相符。
:::

::: {.col .fig .big}
@fig:ch34-calc-exponential-tilting
:::
:::
:::

::: {.slide title="莱布尼茨法则：移动积分边界（The Leibniz Rule: Moving Integration Boundaries）"}
[移动的支撑]{.kicker}

$$\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f(x, \theta)\,dx = \int_{a(\theta)}^{b(\theta)} \frac{\partial f}{\partial \theta}(x, \theta)\,dx + f\bigl(b(\theta), \theta\bigr)b'(\theta) - f\bigl(a(\theta), \theta\bigr)a'(\theta)$$

::: {.cols .vc}
::: {.col}
- **内部移动加上扫过的边界：** 当 $a(\theta)$ 与 $b(\theta)$ 随 $\theta$ 移动时，总面积的变化既因为被积函数的屋顶竖直移动（$\int_a^b \partial_\theta f\,dx$），也因为端点水平扫过（$f(b,\theta)b' - f(a,\theta)a'$）。
- **经由多元链式法则的证明（§{sec_mdl-chain-rule-graphs}）：** 令 $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$。由微积分基本定理，$\partial_\beta H = f(\beta, \theta)$ 且 $\partial_\alpha H = -f(\alpha, \theta)$，而有界交换给出 $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$。求 $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ 把三条路径的乘积加起来。
:::

::: {.col .fig}
![](../img/mdl-cal-leibniz-boundary.svg){width=100%}
:::
:::
:::

::: {.slide title="为什么忽略边界项会翻转符号（Why Ignoring Boundary Terms Flips the Sign）"}
[移动支撑的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **Uniform$(0, \theta)$ 的均值：** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ 的真导数是 $+\frac{1}{2}$。
- **朴素交换给出错误的符号：** 只在内部求导给出 $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$。
- **莱布尼茨边界项：** 加上上壁的扫过 $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$，恢复 $-\frac{1}{2} + 1 = +\frac{1}{2}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-moving-support-sign
:::
:::
:::

::: {.slide title="为什么原始的密度导数不能抽样（Why Raw Density Derivatives Cannot Be Sampled）"}
[蒙特卡洛的障碍]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ 不是密度：** 在 $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$ 里，$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ 取负值，并且积分为 $\mathbf{0}$。
- **两条回到期望的出路：**
  1. *得分函数：* 乘以并除以 $p_{\boldsymbol{\theta}}(x)$（$\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$）。
  2. *路径式：* 换元到 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$，$\mathbf{z} \sim q(\mathbf{z})$。
:::

::: {.col .fig .big}
@fig:ch34-calc-two-escape-routes
:::
:::
:::

::: {.slide title="对数导数技巧与得分函数（The Log-Derivative Trick and the Score Function）"}
[得分函数恒等式]{.kicker}

::: {.cols .vc}
::: {.col}
- **REINFORCE 恒等式：** 用 $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ 给出 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$。
- **均值为零的得分：** 在固定支撑上，$\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$（对 $\mathcal{N}(\theta, 1)$，$s_\theta(X) = X - \theta = Z$）。
- **一般性：** 从不对 $g(x)$ 求导，因此对离散动作与黑盒奖励都有效。
:::

::: {.col .fig .big}
@fig:ch34-calc-score-log-deriv
:::
:::
:::

::: {.slide title="经由控制变量基线降低方差（Variance Reduction via Control-Variate Baselines）"}
[减去基线]{.kicker}

::: {.cols .vc}
::: {.col}
- **无偏的基线减法：** 因为 $\mathbb{E}[s_\theta(X)] = 0$，把 $g(X)$ 换成 $g(X) - b$ 对任何常数 $b$ 都不改变均值。
- **最优常数基线：** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$（对 $g(X) = X^2$ 为 $= \theta^2 + 3$），把方差从 $O(\theta^4)$ 降到 $8\theta^2 + 6 = O(\theta^2)$。
:::

::: {.col .fig .big}
@fig:ch34-calc-baseline-variance
:::
:::
:::

::: {.slide title="路径式（重参数化）估计（The Pathwise (Reparameterization) Estimator）"}
[穿过样本求导]{.kicker}

::: {.cols .vc}
::: {.col}
- **重参数化（$X = T_{\boldsymbol{\theta}}(\mathbf{z})$，$\mathbf{z} \sim q$）：** 换元到与参数无关的噪声 $\mathbf{z}$，给出 $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$。
- **穿过 $g$ 的直接链式法则：** 对 $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$，反向传播直接对 $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ 求导，方差低。
:::

::: {.col .fig .big}
@fig:ch34-calc-pathwise-reparam
:::
:::
:::

::: {.slide title="路径式何时失败：阶跃损失与离散选择（When Pathwise Fails: Step Losses & Discrete Choices）"}
[可微性的边界]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶跃损失 $g(x) = \mathbf{1}(x > 0)$，在 $\theta = 1.5$ 处：** $\Phi(\theta)$ 的真导数是 $\varphi(1.5) \approx 0.1295$。
- **路径式几乎必然返回 $0$：** 阶跃 $\theta \mapsto \mathbf{1}(\theta + z > 0)$ 除了概率为零的跳跃 $z = -\theta$ 之外处处平坦。
- **得分函数成功：** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$。
:::

::: {.col .fig .big}
@fig:ch34-calc-step-loss-failure
:::
:::
:::

::: {.slide title="在 E[X²] 上的解析方差比较（Analytical Variance Comparison on E[X²]）"}
[精确的矩计算]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $\theta = 1.5$ 处、$\ell(\theta) = \mathbb{E}[X^2]$ 上的精确方差：**
  - *路径式（$2X$）：* $\operatorname{Var} = 4 \implies \sigma = 2.000$。
  - *得分加基线（$b^\star = \theta^2+3$）：* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$。
  - *朴素 REINFORCE（$X^2 Z$）：* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$（方差高 $12.9\times$）。
:::

::: {.col .fig .big}
@fig:ch34-calc-estimator-variance-bars
:::
:::
:::

::: {.slide title="蒙特卡洛验证：路径式与 REINFORCE（Monte Carlo Verification: Pathwise vs. REINFORCE）"}
[经验基准]{.kicker}

在 $\theta = 1.5$ 处抽取 $n = 200{,}000$ 个样本，确认三种估计对 $\ell'(1.5) = 3.0000$ 都无偏，并复现精确的理论标准差 $2.000$、$7.181$ 与 $4.899$：

@!mdl-integral-calculus-score-function-and-pathwise-gradients-1
:::

::: {.slide title="得分何时胜过路径式：快速振荡的损失（When Score Beats Pathwise: Rapidly Oscillating Losses）"}
[高频情形]{.kicker}

路径式估计的方差是否总是低于得分函数估计？**不是。** 考虑振荡损失 $g(x) = \sin(\omega x)$，其中 $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$：

- **路径式方差按 $|g'|^2 = O(\omega^2)$ 缩放：** 一个路径式样本是 $\omega\cos(\omega X)$，其标准差随频率线性增长，为 $\approx \omega/\sqrt{2}$。
- **得分函数方差被 $|g|^2 \le 1$ 所界：** 一个得分样本是 $\sin(\omega X)\,Z$；因为 $|\sin(\omega X)| \le 1$，其二阶矩至多是 $\mathbb{E}[Z^2] = 1$，无论 $\omega$ 变得多大。

@!integral-score-wins
:::

::: {.slide title="决策指南：选择一个梯度估计（Decision Guide: Choosing a Gradient Estimator）"}
[设计上的权衡]{.kicker}

| 性质 / 要求 | 得分函数（REINFORCE） | 路径式（重参数化） | 松弛 / 直通（例如 Gumbel-Softmax） |
| :--- | :--- | :--- | :--- |
| **核心公式** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | 对光滑替代 $z_\tau = \sigma((\theta+\zeta)/\tau)$ 求导 |
| **要求 $g$ 可微？** | **否**（对阶跃与黑盒奖励有效） | **是**（$g$ 必须可微或 Lipschitz） | **是**（替代损失必须可微） |
| **处理离散的 $X$？** | **是**（Bernoulli、类别动作） | **否**（没有连续路径 $T_{\boldsymbol{\theta}}(\mathbf{z})$） | **是**（在温度 $\tau$ 处近似离散选择） |
| **偏差** | **无偏**（在固定支撑上） | **无偏**（对光滑的 $g$） | **有偏**（偏差随 $\tau \to 0$ 缩小，方差炸开） |
| **单样本方差** | 随 $\|g(X)\|^2$ 缩放（需要基线 $b$） | 随 $\|\nabla_x g(X)\|^2$ 缩放（对光滑的 $g$ 较低） | 由温度 $\tau$ 控制（偏差–方差权衡） |
:::

::: {.slide title="概念检查：对期望求导（Concept Check: Differentiating Expectations）"}
[复习与练习]{.kicker}

把这三个关于莱布尼茨法则、得分函数与路径式估计的问题做出来：

1. **移动支撑的偏差：** 对 $X \sim \mathrm{Uniform}(0, \theta)$、密度在 $[0, \theta]$ 上为 $p_\theta(x) = 1/\theta$，得分是 $\partial_\theta \log(1/\theta) = -1/\theta$。得分函数估计 $X^2 \partial_\theta \log p_\theta(X)$ 对 $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$ 的期望给出什么，为什么它漏掉 $\ell'(\theta) = 2\theta/3$？
2. **重参数化 Uniform$(0, \theta)$：** 如何用 $U \sim \mathrm{Uniform}(0, 1)$ 重参数化 $X \sim \mathrm{Uniform}(0, \theta)$，使路径式估计给出精确的无偏导数 $\ell'(\theta) = 2\theta/3$，而不需要边界项？
3. **高维里的方差比较：** 若 $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$，$\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$，进入 REINFORCE 的 $g(\mathbf{X})$ 的大小，与进入路径式的 $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ 的大小，如何随维数 $d$ 缩放？
:::

::: {.slide title="概念检查：对期望求导（续）（Concept Check: Differentiating Expectations (cont.)）"}
[复习与练习]{.kicker}

::: {.d2l-note}
**答案：**

1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$——它等于朴素的内部交换 $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$，并漏掉莱布尼茨上边界项 $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$（$-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$）。
2. 在固定支撑 $U \in [0, 1]$ 上写下 $X = T_\theta(U) = \theta U$：路径式估计是 $\partial_\theta(\theta U)^2 = 2\theta U^2$，其期望是 $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$。
3. 标量损失 $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ 乘上得分向量的全部 $d$ 个坐标，使 REINFORCE 的方差按 $O(d^2)$ 增长（有基线时为 $O(d)$），而第 $k$ 个坐标的路径式导数不过是 $2X_k$，方差为 $O(1)$，与 $d$ 无关。
:::
:::

::: {.slide title="小结：期望梯度工具箱（Summary: Expectation Gradients Toolkit）"}
[要点]{.kicker}

| 法则 / 估计 | 数学恒等式 | 条件与方差行为 |
| :--- | :--- | :--- |
| **内部交换** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | 固定的积分限；连续的 $\partial_\theta f$，外加可积的控制界 |
| **莱布尼茨边界法则** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | 每当积分限或支撑随 $\theta$ 移动时需要 |
| **对数-积分-指数** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$（$\tilde{p}_\theta \propto e^{\theta x}p$） | $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ 的连续对应物 |
| **得分函数（REINFORCE）** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | 对不连续的 $g$ 与离散的 $X$ 有效；方差随 $\|g-b\|^2$ 缩放 |
| **最优基线 $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | 无偏，因为在固定支撑上 $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ |
| **路径式（重参数化）** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | 要求光滑的 $g$ 与连续的 $X = T_{\boldsymbol{\theta}}(\mathbf{z})$；方差随 $\|\nabla g\|^2$ 缩放 |
:::
