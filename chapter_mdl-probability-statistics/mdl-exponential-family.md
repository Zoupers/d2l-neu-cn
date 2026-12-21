# 指数族（The Exponential Family）
:label:`sec_mdl-exponential-family`

线性回归（linear regression）、逻辑回归（logistic regression）与 softmax 回归（softmax regression）各自极小化一个不同的损失函数（loss function）。然而，当我们把这些损失对模型权重（weight）求导时，三者给出完全相同的训练规则：输入乘以预测与观测之差。当三条看似彼此独立的推导汇合到同一个公式时，底下通常只有一个结构。:numref:`sec_mdl-distributions` 的分布目录里，每个分布的均值（mean）与方差（variance）似乎都需要各自巧妙的代数技巧，这指向同一种怀疑。

考虑贯穿本章的那枚硬币：它在 $13$ 次抛掷中有 $9$ 次正面朝上。对其偏差（bias）的自然估计是 $9/13\approx0.69$。若我们只用一个偏置项（bias term）把一个逻辑回归模型拟合到这同样的 $13$ 次抛掷上，它会经由一条间接的路径到达 $9/13$：最后一层算出对数几率（log-odds）$\log(9/4)\approx0.81$，再由 sigmoid 把这个数映回 $9/13$。为什么要绕道对数几率，而不直接处理概率（probability）？

一个想法同时解释这两个谜题。我们目录里几乎每一个分布都可以写成同一种典范形式（canonical form），其中参数只通过少数几个数据统计量的线性组合的指数进入。具有这种结构的分布构成*指数族*（exponential family），而对一枚硬币，坐在指数里的参数恰好就是对数几率。值得注意的是，仅凭这种形式就推出四条中心性质：均值与方差不过是同一个函数的前两阶导数；最大似然（maximum likelihood）变成一个凸优化（convex optimization）问题，其梯度（gradient）始终是预测减去观测；当我们给类别标签建模时，softmax 自动出现；以及同一种形式的先验（prior）通过加上计数来更新。

对深度学习（deep learning）而言，第二条性质是中心结果，而第一条正是证明它的东西（:numref:`subsec_mdl-moment-matching` 与 :numref:`subsec_mdl-glm`）。合在一起，它们告诉我们该把哪一种损失函数配给一种新的标签，例如一个计数，以及最大似然拟合何时根本没有有限解，正如硬币每一次抛掷都正面朝上时所发生的那样。本节有两部分第一次阅读时可以跳过：最大熵（maximum entropy）推导（:numref:`subsec_mdl-max-entropy-derivation`），它解释指数形式从何而来；以及从带噪声的选择与统计物理（statistical physics）出发对 softmax 的另外两种推导。

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-exponential-family-the-exponential-family}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-exponential-family-the-exponential-family-1}
#@tab mxnet
from mxnet import nd
```

## 许多分布的同一种形式（One Form for Many Distributions）

让我们从目录里最简单的分布开始，单次抛硬币，并把它改写到对数几率独自出现为止。那一小段代数将告诉我们一般形式必须长什么样。

### 指数形式下的伯努利分布（The Bernoulli in Exponential Form）

一枚偏差为 $p$ 的硬币以概率 $p$ 正面朝上（$x=1$），以概率 $1-p$ 反面朝上（$x=0$）。上一节我们把两种情形写成同一个表达式 $p^x(1-p)^{1-x}$。要看清结果 $x$ 与参数 $p$ 如何相互作用，取对数并把含有 $x$ 的项归在一起：

$$
\log P(X=x) = x\log p + (1-x)\log(1-p) = x\log\frac{p}{1-p} + \log(1-p).
$$

注意这两个角色分离得多么干净：结果只通过 $x$ 乘以对数几率 $\log\frac{p}{1-p}$ 进入，而第二项只依赖 $p$。让我们给对数几率起个名字，$\eta=\log\frac{p}{1-p}$，并把第二项用 $\eta$ 改写。解出 $p$ 得到 $p=e^\eta/(1+e^\eta)$，因此 $1-p=1/(1+e^\eta)$ 且 $\log(1-p)=-\log(1+e^\eta)$。两边取指数得到

$$
P(X=x) = \exp\bigl(x\eta - \log(1+e^\eta)\bigr), \qquad x\in\{0,1\}.
$$

硬币的概率现在是 $x$ 的一个线性函数的指数，减去一个完全不依赖 $x$ 的项。那第二项不过是归一化因子（normalizer）：两个未归一化的权重是 $e^{0}=1$ 与 $e^\eta$，它们加起来是 $1+e^\eta$。

这个表达式里的三个成分将贯穿本节反复出现。*统计量*（statistic）$T(x)=x$ 是结果中真正要紧的部分。*自然参数*（natural parameter）$\eta$ 乘在它上面；对伯努利分布（Bernoulli distribution），这就是对数几率，也称为 *logit*。最后，*对数配分函数*（log-partition function）$A(\eta)=\log(1+e^\eta)$ 是归一化因子的对数，你或许认得它就是*软加函数*（softplus）。把我们先前的代入倒过来读，

$$
p = \frac{e^\eta}{1+e^\eta} = \operatorname{sigmoid}(\eta),
\qquad \operatorname{sigmoid}(\eta)=\frac{1}{1+e^{-\eta}}.
$$

因此，逻辑回归的 sigmoid 不过是从硬币的自然参数映回其均值的映射。没有人必须发明它。

对我们贯穿的硬币例子，经验偏差 $9/13$ 对应自然参数

$$
\hat\eta = \log\frac{9/13}{4/13} = \log\frac94 \approx 0.811,
$$

而 sigmoid 把它径直映回去：
$\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$。
稍后我们会看到为什么 $\hat\eta$ 是对数几率的最大似然值，以及损失在 $\hat\eta$ 附近的曲率（curvature）告诉我们这个估计有多不确定。

### 定义与成员（Definition and Members）

我们对伯努利分布的改写有三个活动部件：数据的一个统计量、乘在它上面的一个参数，以及一个归一化因子。推广到同时有若干个统计量，并允许每个结果带一个固定的、不含参数的权重，就得到一个单一模板，它抓住了我们目录里的大多数分布。

一族分布称为*指数族*，如果它的概率质量（probability mass）或密度（density）函数可以写成

$$
p(\mathbf x\mid\boldsymbol\eta) = h(\mathbf x)\,\exp\bigl(\boldsymbol\eta^\top T(\mathbf x) - A(\boldsymbol\eta)\bigr).
$$
:eqlabel:`eq_mdl-exp_family`

在这种形式里，数据与参数只通过内积（inner product）$\boldsymbol\eta^\top T(\mathbf x)$ 相互作用。*基测度*（base measure）$h(\mathbf x)\ge0$ 给每个结果分配一个与参数无关的固定权重，而 $h>0$ 的区域定义分布的支撑（support）。*自然参数* $\boldsymbol\eta\in\mathbb R^d$ 是可调参数，而*充分统计量*（sufficient statistic）$T(\mathbf x)\in\mathbb R^d$ 是它们所乘的数据特征（feature）。*对数配分函数*是归一化常数（normalizing constant）的对数，

$$
A(\boldsymbol\eta) = \log\int h(\mathbf x)\,\exp\bigl(\boldsymbol\eta^\top T(\mathbf x)\bigr)\,d\mathbf x,
$$
:eqlabel:`eq_mdl-log_partition`

对连续密度用积分，对离散的 $\mathbf x$ 用求和。用平常的话说，$A$ 就是使 :eqref:`eq_mdl-exp_family` 积分或求和等于一的那个常数，而有效的自然参数是那些使 $A(\boldsymbol\eta)$ 有限的参数。伯努利分布是特例 $h(x)=1$、$T(x)=x$ 与 $A(\eta)=\log(1+e^\eta)$。

为什么特征 $T(\mathbf x)$ 称为*充分*的？因为它们持有数据关于 $\boldsymbol\eta$ 所能告诉我们的一切。对 $n$ 个独立观测，联合似然（joint likelihood）分解为

$$
\prod_{i=1}^n p(\mathbf x_i\mid\boldsymbol\eta)
= \Bigl(\prod_{i=1}^n h(\mathbf x_i)\Bigr)
\exp\Bigl(\boldsymbol\eta^\top\sum_{i=1}^n T(\mathbf x_i) - nA(\boldsymbol\eta)\Bigr).
$$

参数只通过和 $\sum_i T(\mathbf x_i)$ 触及数据。任何两份共享同一个和的数据集，产生的似然只相差一个与 $\boldsymbol\eta$ 无关的常数因子，因此它们给出相同的参数估计。对一枚硬币，这个和不过是正面的总数。$13$ 次抛掷的任何置换（permutation）在每一种偏差下都有相同的概率，因此一旦我们知道有 $9$ 次抛掷正面朝上，它们出现的顺序关于这枚硬币就不再增加任何信息。

把各块与 :eqref:`eq_mdl-exp_family` 对照，很快就能认出族里的其他成员。对速率为 $\lambda$ 的泊松分布（Poisson distribution），$k$ 个事件的概率是
$\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$，
因此我们读出 $h(k)=1/k!$、$T(k)=k$、$\eta=\log\lambda$ 与
$A(\eta)=e^\eta=\lambda$。均值与方差都未知的高斯分布（Gaussian）需要两个统计量。把它指数里的平方展开，并收集 $x$ 与 $x^2$ 的项，得到

$$
\frac{1}{\sqrt{2\pi}}\exp\Bigl(\underbrace{\tfrac{\mu}{\sigma^2}}_{\eta_1}\,x
+ \underbrace{\bigl(-\tfrac{1}{2\sigma^2}\bigr)}_{\eta_2}\,x^2
- \underbrace{\bigl(\tfrac{\mu^2}{2\sigma^2}+\log\sigma\bigr)}_{A(\boldsymbol\eta)}\Bigr),
$$

因此 $T(x)=(x,x^2)^\top$ 且 $h(x)=1/\sqrt{2\pi}$。注意第二个自然参数必须严格为负：当 $\eta_2<0$ 时，因子 $e^{\eta_2 x^2}$ 提供高斯分布迅速的尾部衰减，而当 $\eta_2\ge0$ 时，$A$ 的归一化积分发散。:numref:`tab_mdl-exp-family-members` 收集了这些以及其他若干常见成员。

:指数族的成员。每一行的概率或密度都是 $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$；二项分布（binomial distribution）需要固定的试验次数 $n$，拉普拉斯分布（Laplace distribution）需要固定的位置 $\mu$。
:label:`tab_mdl-exp-family-members`

| 分布 | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |
|:--|:--|:--|:--|:--|
| 伯努利($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |
| 二项($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |
| 泊松($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |
| 类别分布（categorical），独热（one-hot） $\mathbf y$ | $1$ | $\mathbf y$ | logit $\mathbf z$ | $\log\sum_k e^{z_k}$ |
| 指数分布（exponential distribution）($\lambda$) | $x\ge0$ 时为 $1$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |
| $\mathcal N(\mu,\sigma^2)$ | $1/\sqrt{2\pi}$ | $(x,x^2)$ | $\bigl(\frac{\mu}{\sigma^2},-\frac{1}{2\sigma^2}\bigr)$ | $-\frac{\eta_1^2}{4\eta_2}-\frac12\log(-2\eta_2)$ |
| 拉普拉斯($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

类别分布那一行通过 logit 表达类别概率，由此产生 softmax，其起源我们在 :numref:`subsec_mdl-softmax-origins` 探讨。还有两个成员生活在更高维：多元高斯分布，充分统计量为 $\mathbf x$ 与 $\mathbf x\mathbf x^\top$，自然参数为 $\boldsymbol\Sigma^{-1}\boldsymbol\mu$ 与 $-\frac12\boldsymbol\Sigma^{-1}$；以及抽取次数固定的多项分布（multinomial）。请记住，$h$、$\boldsymbol\eta$ 与 $T$ 之间的拆分并不唯一。稍后要紧的那一处冗余坐在类别分布那一行：因为独热向量的 $K$ 个条目之和始终为一，$K$ 个 logit 中有一个是冗余的（:numref:`subsec_mdl-moment-matching`）。

### 族外的分布（Distributions Outside the Family）

并非每一个分布都装得进 :eqref:`eq_mdl-exp_family`，而两个经典例外失败的原因各不相同，却都富有启发。

首先考虑均匀分布（uniform distribution）$U(0,\theta)$，其密度在 $[0,\theta]$ 上为 $1/\theta$，在其外为零。这里支撑本身随参数 $\theta$ 移动。相比之下，每一个指数族都有固定的支撑，即 $h>0$ 的集合，因为指数因子从不消失。移动的支撑从根本上改变估计。假设我们观察到三次抽取：$0.1$、$0.2$ 与 $0.9$。每当 $\theta\ge0.9$ 时似然为 $\theta^{-3}$，每当 $\theta<0.9$ 时为 $0$（更小的 $\theta$ 永远不可能生成 $0.9$），因此最大似然估计是样本最大值，$\hat\theta=\max_i x_i=0.9$。

在指数族内部，正如我们稍后将证明的，最大似然始终让模型对充分统计量的均值等于其样本平均。把那条配方用到这里，会把均值 $\theta/2$ 设成等于 $\bar x=0.4$，得到 $\theta=0.8$，而在这个值下，观察到的抽取 $0.9$ 是不可能的。因为均匀分布的似然通过数据的最大值而不是一个和依赖数据，本节的机制并不适用。:numref:`sec_mdl-maximum_likelihood` 中的练习 :exref:`ex_mdl-maximum-likelihood-moving-support` 比较这两个估计量（estimator）随样本量增长时的行为。

重尾（heavy-tailed）分布因第二个原因落在族外。*Student-$t$* 分布来自取一个精度（precision）$1/\sigma^2$ 本身随机的高斯分布；对该精度取平均，把迅速衰减的 $e^{-x^2}$ 尾换成多项式尾（练习 :exref:`ex_mdl-distributions-student-t` 推导其密度）。在单位尺度与 $\nu$ 个自由度（degrees of freedom）下，$n$ 个观测的似然是因子 $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ 的乘积，它无法压缩成数据的任何固定个数的和。事实上，Pitman、Koopman 与 Darmois 的一条经典定理说，在具有固定支撑的正则族中，只有指数族拥有固定维数的充分统计量 :cite:`Darmois.1935,Koopman.1936,Pitman.1936`。

作为一个实际后果，负对数似然（negative log-likelihood）的凸性——我们将证明它对每一个指数族都成立——在族外可能失效。对 Student-$t$ 分布，当数据落入两个分得很开的簇时，位置 $\mu$ 的负对数似然会在每个簇附近发展出一个单独的局部极小值。

## 最大熵（Maximum Entropy）
:label:`subsec_mdl-max-entropy-derivation`

到目前为止，指数形式只是通过改写熟悉的分布而出现。一个更深的问题问这种形式最初从何而来。假设我们对一个随机量所知的全部，只是它少数几个统计量的平均值。我们应当选择哪一个分布？值得注意的是，除了那些平均值之外什么也不假定的分布，始终是指数族的成员。

### 熵与一枚灌铅骰子（Entropy and a Loaded Die）

要把“除了平均值之外什么也不假定”说精确，我们需要一种办法来度量一个分布有多分散，或者说有多不作出承诺。对有限集上的分布 $p=(p_1,\dots,p_K)$，*熵*（entropy）是

$$
H[p] = -\sum_{k=1}^K p_k\log p_k,
$$

以奈特（nat）为单位，并约定 $0\log0=0$。每一项用结果 $k$ 的概率去加权它的惊奇 $-\log p_k$，因此熵不过是平均惊奇。一枚公平的六面骰子给每一面分配惊奇 $\log6$，熵为 $\log6\approx1.79$ 奈特。一枚总是落到六点的骰子完全没有惊奇，熵为 $0$。在 $K$ 个结果上的所有分布中，均匀分布达到最大可能的熵 $\log K$，这一点我们稍后证明。

E. T. Jaynes 用一个具体的谜题来框定这个问题 :cite:`Jaynes.1957`。假设有人告诉你，一枚六面骰子的平均点数是 $4.5$ 而不是 $3.5$，此外别无其他。$\{1,\dots,6\}$ 上有许多分布的均值为 $4.5$。把概率 $1/2$ 放在 $3$ 上、$1/2$ 放在 $6$ 上是其中之一，然而它大胆地断言 $1$、$2$、$4$ 与 $5$ 永远不会出现，这一主张在我们被告知的内容里没有任何支持。它的熵只有 $\log2\approx0.69$。

Jaynes 的*最大熵原理*（principle of maximum entropy）在所有匹配已知平均值的分布中，选出熵最大的那一个，即与我们的知识相容、作出承诺最少的选择。让我们先陈述答案再证明它。唯一的极大化者是均匀分布的一个*指数倾斜*（exponential tilt），

$$
p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \qquad k=1,\dots,6,
$$

其中 $\eta$ 被调到使均值等于 $4.5$。集中在三点和六点上的分布，为了达到这个均值，交出了公平骰子 $1.79$ 奈特中的 $\log6-\log2\approx1.10$。在运行下面的代码之前，先停下来猜一猜指数倾斜必须交出多少熵。因为倾斜的均值随 $\eta$ 单调增加，简单的二分法（bisection）就能找到 $\eta$ 的精确值。

```{.python .input #mdl-exponential-family-entropy-and-a-loaded-die}
k = np.arange(1, 7)
def tilt(eta):                                   # p_k proportional to exp(eta k)
    w = np.exp(eta * k)
    return w / w.sum()

lo, hi = -5.0, 5.0
for _ in range(50):                              # bisection: the mean increases with eta
    eta = (lo + hi) / 2
    lo, hi = (eta, hi) if (tilt(eta) * k).sum() < 4.5 else (lo, eta)
p = tilt(eta)
print('eta =', round(eta, 3), ' p =', p.round(3))
print('H =', round(-(p * np.log(p)).sum(), 3), ' log 6 =', round(np.log(6), 3))
```

所得分布在各面上是几何的：每一面是它下面那一面的 $e^{0.371}\approx1.45$ 倍那么可能。它的熵是 $1.61$ 奈特，与公平骰子相比只交出 $0.18$ 奈特，而令 $\eta=0$ 就恢复公平骰子。:numref:`fig_mdl-prob-maxent-die` 比较三种不同所需均值下的指数倾斜。

![平均点数固定为 $3.5$、$4.5$ 与 $5.5$（黑色三角）的骰子的最大熵分布。每一个都是均匀分布的指数倾斜 $p_k\propto e^{\eta k}$；随着所需均值升高，倾斜 $\eta$ 增大，熵 $H$ 下降。](../img/mdl-prob-maxent-die.svg)
:label:`fig_mdl-prob-maxent-die`

注意这个倾斜已经具有指数族形式 :eqref:`eq_mdl-exp_family`，在六个面上 $h\equiv1$，统计量 $T(k)=k$，自然参数 $\eta$。固定一个统计量的均值并极大化熵，把我们径直带到该统计量的一个倍数的指数。这并不是骰子的巧合。

### 最大熵命题（The Maximum-Entropy Proposition）

要陈述一般定理，我们需要熵的一个小小推广，因为有些结果空间带有自然的基线权重。对分布 $q$ 与基测度 $h$，*相对于* $h$ 的熵是

$$
H_h[q] = -\sum_{\mathbf x} q(\mathbf x)\log\frac{q(\mathbf x)}{h(\mathbf x)}
$$

对离散结果，对连续密度则用积分代替求和。令 $h\equiv1$ 就恢复上面定义的普通熵。

证明把任何一个候选分布 $q$ 直接与指数族的一个成员 $p$ 比较。给定同一空间上的两个分布 $p$ 与 $q$，并且凡 $q(\mathbf x)>0$ 处都有 $p(\mathbf x)>0$，$q$ 相对 $p$ 的 *KL 散度*（Kullback--Leibler divergence）是 $D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$，在 $q>0$ 的结果上求和，或对密度取相应的积分 :cite:`Cover.Thomas.1999`。:numref:`sec_mdl-information_theory` 深入研究熵与这一散度。这里我们只需要一条初等事实，由单独一条切线证明：因为对数是凹的（concave），对每一个 $u>0$ 有 $\log u\le u-1$，等号仅在 $u=1$ 处成立（:numref:`fig_mdl-prob-gibbs-tangent`）。

![切线界 $\log u\le u-1$。凹的对数（蓝色）对每一个 $u>0$ 都位于它在 $u=1$ 处的切线（橙色）之下，并且只在那里与之相触。](../img/mdl-prob-gibbs-tangent.svg)
:label:`fig_mdl-prob-gibbs-tangent`

**引理（Gibbs 不等式）。** *KL 散度从不取负，*

$$
D_{\textrm{KL}}(q\|p) = \sum_{\mathbf x:\,q(\mathbf x)>0} q(\mathbf x)\log\frac{q(\mathbf x)}{p(\mathbf x)} \ge 0,
$$
:eqlabel:`eq_mdl-exp_family_gibbs`

*等号成立当且仅当 $q=p$。*

**证明。** 把切线界 $\log u \le u-1$ 用于 $u=p(\mathbf x)/q(\mathbf x)$，并在所有 $q(\mathbf x)>0$ 的结果上求和：

$$
-D_{\textrm{KL}}(q\|p) = \sum_{q>0} q\log\frac pq \le \sum_{q>0} q\Bigl(\frac pq-1\Bigr) = \sum_{q>0} p - 1 \le 0.
$$

第一个不等式取等号要求凡 $q>0$ 处 $p=q$。这迫使 $\sum_{q>0}p=1$，使 $p$ 在 $q$ 的支撑之外不再剩下任何概率质量，因此处处 $p=q$。$\blacksquare$

**命题（最大熵）。** *设
$p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$
是一个指数族的成员，并设 $q$ 是任何一个分布（连续情形下带有密度），它在 $h$ 消失之处消失，具有有限的均值统计量 $\mathbb{E}_q[T(\mathbf x)]$，并且在该均值上与 $p$ 匹配：$\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$。则
$H_h[q]\le H_h[p]$，等号成立当且仅当 $q=p$。*

**证明。** 通过插入 $p$ 把 $H_h[q]$ 里的对数拆开：
$\log\frac qh=\log\frac qp+\log\frac ph$。第一项由 Gibbs 不等式给出
$-D_{\textrm{KL}}(q\|p)\le0$，该不等式适用是因为凡 $h>0$ 处 $p>0$。第二项对充分统计量是线性的，
$\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$，因此 $q$ 只通过它对 $T$ 的均值进入：

$$
-\sum_{\mathbf x} q\log\frac ph = -\boldsymbol\eta^\top\mathbb{E}_q[T] + A(\boldsymbol\eta)
= -\boldsymbol\eta^\top\mathbb{E}_p[T] + A(\boldsymbol\eta) = H_h[p].
$$

中间的等号用了均值约束，最后一步用 $p$ 代替 $q$ 重复同一计算。把两项合起来得到 $H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$，等号仅在 $q=p$ 时成立。$\blacksquare$

关键的一步是第二步：因为 $\log(p/h)$ 对 $T$ 是线性的，交叉项只通过 $\mathbb{E}_q[T]$ 依赖 $q$，而约束把这个均值固定住。用平常的话说，*每当指数族的一个成员满足均值约束时，它就是满足这些约束的所有分布中熵最大的唯一分布*。值得注意的是，并不需要拉格朗日乘子（Lagrange multiplier），并且证明认证的是一个全局极大值，而不只是一个驻点（stationary point）。

对灌铅骰子，$\eta\approx0.371$ 的倾斜属于 $h\equiv1$、$T(k)=k$ 的族，并且均值为 $4.5$，因此它是唯一的极大化者。三个熟悉的分布立刻作为推论得出：

* *无约束*（$T\equiv0$）：每一个 $q$ 都可采纳，极大化者是 $p\propto h$，只要 $h$ 有有限的和。在 $h\equiv1$ 的有限集上，这就是熵为 $\log K$ 的均匀分布；公平骰子是 $K=6$ 的情形。
* *$\mathbb R$ 上的均值与方差*：取 $T(x)=(x,x^2)$ 与常数 $h$，极大化者是高斯分布。因为常数 $h$ 把 $H_h$ 平移一个固定常数，高斯分布在所有具有指定均值与方差的密度中具有最大的熵。
* *计数 $\{0,1,2,\dots\}$ 上的均值*，取 $T(k)=k$：取 $h(k)=1/k!$ 使均值为 $m$ 时 $H_h$ 的极大化者成为速率 $\lambda=m$ 的泊松分布，而取 $h\equiv1$ 则得到几何分布（geometric distribution）$p_k=(1-r)r^k$，其中 $r=m/(1+m)$。基测度决定哪一个分布出现，练习 :exref:`ex_mdl-distributions-max-entropy-integers` 对此作了探讨。

小心不要丢掉“族中某个成员满足约束”这一假设。假设我们只固定整个 $\mathbb R$ 上的均值 $m$，并取 $h\equiv1$。候选密度 $e^{\eta x}$ 对任何 $\eta$ 在 $\mathbb R$ 上都不可积，因此不存在任何成员。也根本不存在任何极大化者：高斯分布 $\mathcal N(m,s^2)$ 均值为 $m$，熵为 $\frac12\log(2\pi e s^2)$，当 $s\to\infty$ 时无界增长。

## 对数配分函数（The Log-Partition Function）

在 :numref:`sec_mdl-distributions` 的目录里，每一个均值与方差似乎都需要自己的技巧：伯努利分布的 $X^2=X$，二项分布的独立抛掷之和，泊松分布级数里的指标平移，以及高斯分布的分部积分（integration by parts）。在指数族内部，所有这些计算都坍缩成一个操作：对对数配分函数 $A$ 求导。一阶导数给出均值，二阶导数给出方差，而同一个函数支配着最大似然。

### 矩性质（The Moment Property）

回想 $A(\boldsymbol\eta)$ 是指数 $\exp(\boldsymbol\eta^\top T(\mathbf x))$ 的积分或求和的对数。对这样一个对数求导，会拉下一个因子 $T(\mathbf x)$，并以 $\mathbf x$ 的概率加权，这不过是 $T$ 的期望（expectation）。

**命题（充分统计量的均值）。** *对指数族分布 :eqref:`eq_mdl-exp_family`，*

$$
\nabla_{\boldsymbol\eta} A(\boldsymbol\eta) = \mathbb{E}[T(\mathbf x)].
$$
:eqlabel:`eq_mdl-exp_family_moment`

**证明。** 在积分号下对 :eqref:`eq_mdl-log_partition` 求导。这一交换在自然参数集合的内部是正当的，那里 $A(\boldsymbol\eta)<\infty$ :cite:`Folland.1999`；该集合是凸的（由 Hölder 不等式），从这里起我们取 $\boldsymbol\eta$ 在其内部。记
$Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$，
链式法则（chain rule）给出 $\nabla A = (\nabla Z)/Z$，其中

$$
\nabla_{\boldsymbol\eta} Z
= \int h(\mathbf x)\,T(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x)}\,d\mathbf x .
$$

除以 $Z=e^{A}$ 把因子 $e^{-A}$ 带进积分，从而补全密度 :eqref:`eq_mdl-exp_family`：

$$
\begin{aligned}
\nabla_{\boldsymbol\eta} A
&= \frac{1}{Z}\int h(\mathbf x)\,T(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x)}\,d\mathbf x \\
&= \int T(\mathbf x)\,\underbrace{h(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x) - A(\boldsymbol\eta)}}_{p(\mathbf x\mid\boldsymbol\eta)}\,d\mathbf x
= \mathbb{E}[T(\mathbf x)] . \quad\blacksquare
\end{aligned}
$$

在同样的交换下，对 $\nabla A=(\nabla Z)/Z$ 再求一次导，产生充分统计量的协方差矩阵（covariance matrix）：

$$
\nabla^2 A
= \frac{\nabla^2 Z}{Z} - \frac{(\nabla Z)(\nabla Z)^\top}{Z^2}
= \mathbb{E}[T\,T^\top] - \mathbb{E}[T]\,\mathbb{E}[T]^\top
= \textrm{Cov}(T).
$$

简言之，$A$ 的斜率是 $T$ 的均值，它的曲率是 $T$ 的协方差（covariance）。因为每一个协方差矩阵都是半正定的（positive semidefinite）（对一切 $\mathbf v$ 有 $\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$；:numref:`subsec_mdl-psd`），对数配分函数 $A$ 始终是凸的。

让我们在两个熟悉的例子上核对这一点。对硬币，$A(\eta)=\log(1+e^\eta)$ 给出 $A'(\eta)=\operatorname{sigmoid}(\eta)=p$，即伯努利均值，以及 $A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$，即其方差。在 $\hat\eta=\log\frac94$ 处，它们分别等于 $9/13\approx0.692$ 与 $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$。对泊松分布，$A(\eta)=e^\eta$ 是它自己的导数，因此在 $\lambda=4$（$\eta=\log4$）处 $A'$ 与 $A''$ 都等于 $4$。因为矩（moment）不过是导数，自动微分（automatic differentiation）对任何我们能写成代码的 $A$ 都直接算出它们。让我们核对这两种情形。

```{.python .input #distributions-exp-family}
#@tab mxnet
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    x = nd.array([eta], dtype='float64')
    x.attach_grad()
    with autograd.record():           # the np-module ops lack second derivatives
        dA = autograd.grad(A(x), [x], create_graph=True)[0]
    dA.backward()
    return dA.asscalar(), x.grad.asscalar()

cases = [('Bernoulli', lambda x: nd.log(1 + nd.exp(x)), math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', nd.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

```{.python .input #distributions-exp-family}
#@tab pytorch
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    eta = torch.tensor(eta, dtype=torch.float64, requires_grad=True)
    (dA,) = torch.autograd.grad(A(eta), eta, create_graph=True)
    (d2A,) = torch.autograd.grad(dA, eta)
    return dA.item(), d2A.item()

cases = [('Bernoulli', torch.nn.functional.softplus, math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', torch.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

```{.python .input #distributions-exp-family}
#@tab tensorflow
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    eta = tf.Variable(eta, dtype=tf.float64)
    with tf.GradientTape() as outer:
        with tf.GradientTape() as inner:
            a = A(eta)
        dA = inner.gradient(a, eta)
    d2A = outer.gradient(dA, eta)
    return float(dA), float(d2A)

cases = [('Bernoulli', tf.math.softplus, math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', tf.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

```{.python .input #distributions-exp-family}
#@tab jax
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    return float(jax.grad(A)(eta)), float(jax.grad(jax.grad(A))(eta))

cases = [('Bernoulli', jax.nn.softplus, math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', jnp.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

两个导数与解析的均值和方差在印出的全部四位数字上相符。注意泊松分布著名的均值等于方差，在目录里需要一次幂级数计算，现在化成单独一行：对 $A(\eta)=e^\eta$ 有 $A=A'=A''$。

### 作为矩匹配的最大似然（Maximum Likelihood as Moment Matching）
:label:`subsec_mdl-moment-matching`

矩性质把最大似然变成关于期望的一条异常干净的条件：拟合后的模型必须再现充分统计量的样本平均。给定独立观测 $\mathbf x_1,\dots,\mathbf x_n$，对来自 :eqref:`eq_mdl-exp_family` 的乘积似然取负对数，得到

$$
-\sum_{i=1}^{n} \log p(\mathbf x_i\mid\boldsymbol\eta)
= n\,A(\boldsymbol\eta) - \boldsymbol\eta^\top \sum_{i=1}^{n} T(\mathbf x_i)
- \sum_{i=1}^{n} \log h(\mathbf x_i).
$$
:eqlabel:`eq_mdl-exp_family_nll`

这里数据只通过和 $\sum_{i=1}^n T(\mathbf x_i)$ 进入。因为 $A$ 是凸的，而第二项对 $\boldsymbol\eta$ 是线性的，负对数似然对 $\boldsymbol\eta$ 是凸的。令其梯度为零并应用矩性质 :eqref:`eq_mdl-exp_family_moment`，得到

$$
\nabla A(\hat{\boldsymbol\eta}) = \bar T, \qquad \bar T=\frac1n\sum_{i=1}^n T(\mathbf x_i).
$$

因此最大似然让模型的期望充分统计量等于其观察到的样本平均，这一原则称为*矩匹配*（moment matching）。又因为目标是凸的，这一方程的任何解自动是全局极小化点。

让我们看看这对我们那枚 $13$ 次抛掷中有 $9$ 次正面的硬币给出什么。它的负对数似然是 $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$。导数 $13\operatorname{sigmoid}(\eta)-9$ 恰好在 $\operatorname{sigmoid}(\hat\eta)=9/13$ 处消失，这给出 $\hat\eta=\log\frac94\approx0.811$。在这个极小值处，损失等于

$$
13\log\frac{13}{4} - 9\log\frac94 \approx 8.02 \text{ nats},
$$

这是偏差为 $9/13$ 的硬币的熵的 $13$ 倍，$-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$。在最优点，每次抛掷的平均损失等于拟合后硬币的熵。

这一恒等式对每一个 $h\equiv1$ 的指数族都成立：在 $\hat{\boldsymbol\eta}$ 处的平均负对数似然是 $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$，而拟合分布的熵是 $A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$。因为 $\nabla A(\hat{\boldsymbol\eta})=\bar T$，这两个数重合。

损失在极小值处的二阶导数是 $13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$。大的曲率意味着损失离开 $\hat\eta$ 时爬升得很陡，把对数几率钉得很紧。十三次抛掷留下充足的活动余地：从 $\hat\eta\approx0.81$ 移开 $1/\sqrt{2.77}\approx0.60$，损失只升高大约半个奈特。:numref:`sec_mdl-maximum_likelihood` 把这一曲率认作费舍尔信息（Fisher information），并把它变成一条误差条（error bar）。:numref:`fig_mdl-prob-log-partition` 同时画出 $A$ 在 $\hat\eta$ 处的切线以及负对数似然的形状。

![左：伯努利对数配分函数 $A(\eta)=\log(1+e^\eta)$，连同其渐近线以及它在 $\hat\eta=\log(9/4)$ 处的切线，该切线的斜率是均值 $9/13$。右：$13$ 次抛掷中有 $x=9$ 次正面时的负对数似然 $13A(\eta)-x\eta$，其极小值在 $\hat\eta$；以及 $x=13$ 次正面，它对每一个 $\eta$ 都下降，并且没有有限的极小化点。](../img/mdl-prob-log-partition.svg)
:label:`fig_mdl-prob-log-partition`

有一条重要的告诫：矩匹配方程 $\nabla A(\hat{\boldsymbol\eta})=\bar T$ 有解，仅当 $\bar T$ 是族中某个成员实际能够达到的均值。对一枚伯努利硬币，可达到的均值是实数 $\eta$ 的 $\operatorname{sigmoid}(\eta)$，即开区间 $(0,1)$。若全部 $13$ 次抛掷都正面朝上，则 $\bar T=1$ 落在边界上，不可达到。负对数似然变成 $13A(\eta)-13\eta=13\log(1+e^{-\eta})$，它对每一个 $\eta$ 单调下降：在 $\eta=0$ 处等于 $9.01$，在 $\eta=5$ 处等于 $0.087$，在 $\eta=10$ 处等于 $0.0006$。它趋近 $0$ 却永不达到，因此不存在有限的极小化点；拟合概率在 $\hat\eta\to\infty$ 时趋近 $1$。

每当训练集（training set）里一个超平面（hyperplane）把两类分开时，逻辑回归撞上完全同一堵墙：随着权重放大，损失持续下降，把它们推向无穷。给参数加上一个先验（我们在本节末引入）或使用权重衰减（weight decay），会恢复一个有限的最优解；:numref:`sec_mdl-maximum_likelihood` 中的练习 :exref:`ex_mdl-maximum-likelihood-small-samples-boundary` 算出细节。

当极小化点确实存在时，只要负对数似然严格凸，它就是唯一的。若 $\textrm{Cov}(T)$ 正定（positive definite），即充分统计量没有任何非平凡的线性组合在支撑上为常数，这一点就成立。这样的参数化称为*最小的*（minimal）。由全部 $K$ 个 logit 参数化的类别分布不是最小的：$K$ 个独热坐标之和始终为一，因此给每一个 logit 加上同一个常数，所有概率都不变。结果是，它的负对数似然沿方向 $\mathbf 1$ 是平坦的，其极小化点形成一条直线而不是一个点。深度学习库仍然保留全部 $K$ 个 logit，并利用这种移位不变性（shift invariance），在取指数之前减去最大的 logit，以获得数值稳定性（numerical stability）（:numref:`sec_softmax_concise`）。

### 广义线性模型（Generalized Linear Models）
:label:`subsec_mdl-glm`

监督学习（supervised learning）模型在给定输入 $\mathbf x$ 时预测标签 $y$ 上的条件分布（conditional distribution）。一个*广义线性模型*（generalized linear model）从指数族 :eqref:`eq_mdl-exp_family` 中选择该分布，并让输入通过线性映射 $\mathbf W^\top\mathbf x$ 进入（把任何偏置项折进一个常数特征）。最干净的选择把这个线性映射直接设成等于自然参数，$\boldsymbol\eta = \mathbf W^\top\mathbf x$，这一配对称为*典范连接*（canonical link）。记 $\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$ 为模型对充分统计量的预测均值，单个样本的负对数似然是 $A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$。由矩性质 :eqref:`eq_mdl-exp_family_moment`，它对 $\boldsymbol\eta$ 的梯度不过是 $\boldsymbol\mu(\mathbf x) - T(y)$。把链式法则穿过 $\boldsymbol\eta = \mathbf W^\top\mathbf x$ 立刻给出

$$
\nabla_{\mathbf W}\bigl(-\log p(y\mid\mathbf x)\bigr)
= \mathbf x\,\bigl(\boldsymbol\mu(\mathbf x) - T(y)\bigr)^\top .
$$
:eqlabel:`eq_mdl-glm-gradient`

无论指数族是哪一个，梯度始终是输入乘以预测误差：预测均值减去观察到的统计量。有了矩性质，本节开头的谜题用两行就解开了。此外，损失对 $\mathbf W$ 是凸的，因为它把凸函数 $A$ 与 $\mathbf W$ 的一个线性函数复合，再加上一个线性项。注意这个干净的梯度专门属于典范连接：:numref:`subsec_mdl-softmax-origins` 里的 probit 模型把同一个线性得分送进一个高斯累积分布函数（cumulative distribution function, CDF），其梯度会多出一个随预测变化的因子。四种熟悉的模型不过是换掉指数族就出现：

| 标签 $y$ | 族 | $T(y)$ | 均值 $\boldsymbol\mu(\mathbf x)$ | 模型 |
|:--|:--|:--|:--|:--|
| 实数 | 高斯，方差 $1$ | $y$ | $\eta$ | 线性回归 |
| 是或否 | 伯努利 | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | 逻辑回归 |
| $K$ 类之一 | 类别分布 | 独热 $\mathbf y$ | $\mathrm{softmax}(\boldsymbol\eta)$ | softmax 回归 |
| 计数 | 泊松 | $y$ | $e^{\eta}$ | 泊松回归 |

要在一个不那么熟悉的标签上看这条规则，考虑计数数据的泊松模型。若模型对某个输入预测均值 $e^\eta=3$，而观察到的计数是 $y=5$，则损失对 $\eta$ 的梯度是 $3-5=-2$。因此一次梯度下降（gradient descent）步会增大 $\eta$，并把预测均值向上推向 $5$。

在第一行，把高斯方差固定为 $1$，就把二次项 $e^{-y^2/2}$ 放进基测度 $h(y)$，因此负对数似然在相差一个可加常数的意义下，化成 :numref:`sec_linear_regression` 的平方损失。深度神经网络（deep neural network）保持这一最后一层不变（一个进入自然参数的线性映射，随后接上该族的负对数似然），同时把原始输入 $\mathbf x$ 换成学到的表征（representation）。尽管总体损失对网络权重不再是凸的，它对输出层自然参数的梯度仍然是预测减去观测 :cite:`Bishop.2006`。

## softmax 的起源（Origins of the Softmax）
:label:`subsec_mdl-softmax-origins`

贯穿正文，分类器（classifier）用 *softmax* 把 $K$ 个 logit 的向量 $\mathbf z$ 转换成类别概率，

$$
\mathrm{softmax}(\mathbf z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad k=1,\dots,K.
$$
:eqlabel:`eq_mdl-exp_family_softmax`

我们刚刚看到这个映射从指数族表格的类别分布那一行出现。它有显而易见的可取性质：每个概率随它自己的 logit 增加，并且所有概率为正且和为一。然而许多其他映射也共享这些性质；例如，把 $\log(1+e^{z_k})$ 而不是 $e^{z_k}$ 归一化，也产生保持 logit 排序的正概率。使 softmax 与众不同的，是 logit 之差就是对数几率：$z_i-z_j=\log(p_i/p_j)$。值得注意的是，来自三个不同领域的三条独立论证全都汇合到这同一个公式：一个带噪声的人类选择模型、统计物理的 Boltzmann 分布，以及指数族。第三条最短，也是本节其余部分唯一依赖的一条。

### 带噪声的选择与 Gumbel 噪声（Noisy Choices and Gumbel Noise）

第一条论证给离散标签最初如何生成建模。设想一个决策者，例如挑选商品的购物者或给图像打标签的标注员（annotator），给每个选项 $k$ 分配一个底层得分 $z_k$，但偶尔会出错。给带噪声的选择建模的一种自然方式，是给每一个得分加上独立的随机噪声 $\epsilon_k$，并挑选扰动后得分最高的选项：

$$
y = \operatorname*{argmax}_{k}\,(z_k+\epsilon_k).
$$

在这个模型下，类别 $k$ 的概率是选项 $k$ 赢得这场带噪声竞赛的机会，因此它的公式由噪声的分布决定。高斯噪声是大多数人首先尝试的。有两个选项且 $\epsilon_k\sim\mathcal N(0,s^2)$ 时，每当 $\epsilon_2-\epsilon_1<z_1-z_2$，选项 $1$ 就获胜。因为差 $\epsilon_2-\epsilon_1$ 本身是方差为 $2s^2$ 的高斯，获胜概率是

$$
P(y=1) = \Phi\Bigl(\frac{z_1-z_2}{\sqrt2\,s}\Bigr),
$$

其中 $\Phi$ 表示标准高斯 CDF（$\phi$ 表示其密度）。这就是 *probit* 模型：选择概率只依赖得分差距，以噪声尺度为单位来度量。

不幸的是，一旦选项多于两个，probit 模型就失去闭式（closed form）。选项 $k$ 击败全部 $K-1$ 个对手的概率，变成 $K-1$ 个高斯 CDF 之积的积分，它没有初等公式，并且对每一个训练样本、在每一步，都必须连同其梯度一起数值积分。

从高斯噪声换成 Gumbel 噪声，完全消去了那个积分。标准 *Gumbel* 分布的 CDF 是 $G(x)=\exp(-e^{-x})$。它在极值理论（extreme-value theory）中自然出现，作为来自指数衰减尾（例如高斯或指数分布）的许多独立抽取，经适当平移与缩放后的最大值的极限分布 :cite:`Gumbel.1954`，而 :citet:`McFadden.1974` 引入它来给经济选择建模。

**命题（Gumbel 噪声给出 softmax）。** *若
$\epsilon_1,\dots,\epsilon_K$ 是独立的标准 Gumbel 随机变量（random variable），则带噪声的 argmax 服从 softmax 分布，*

$$
P\Bigl(\operatorname*{argmax}_j\,(z_j+\epsilon_j)=k\Bigr) = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}} .
$$

**证明。** 令 $S=\sum_j e^{z_j}$。每个扰动后的得分 $z_j+\epsilon_j$ 的 CDF 是 $G(t-z_j)=\exp(-e^{z_j}e^{-t})$。在选项 $k$ 达到得分 $t=z_k+\epsilon_k$ 的条件下，独立性意味着其余 $K-1$ 个选项以概率 $\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$ 落在 $t$ 之下。乘以 $t=z_k+\epsilon_k$ 的密度 $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$，对 $t$ 积分，并代入 $v=e^{-t}$，得到

$$
P(y=k) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp\bigl(-Se^{-t}\bigr)\,dt
= e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{S} . \quad\blacksquare
$$

计算成功，是因为 Gumbel CDF 的乘积仍然是一个 Gumbel CDF。在全部 $K$ 个选项上，最大得分满足 $P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$，意思是获胜得分不过是一个标准 Gumbel 变量，平移了对数-求和-指数（log-sum-exp）$\log\sum_j e^{z_j}$。这样看来，对数-求和-指数充当 logit 的一个光滑最大值，而它的梯度，即 softmax，给出每个选项达到该最大值的概率。练习 :exref:`ex_mdl-distributions-exponential-races` 用相互竞争的指数等待时间给出同一恒等式的第二种证明。

倒过来读，这个命题兼作一个抽样（sampling）算法：要从 $\mathrm{softmax}(\mathbf z)$ 抽取一个类别，给每个 logit 加上独立的标准 Gumbel 噪声并取 argmax。这就是广泛使用的 *Gumbel-max 技巧*（Gumbel-max trick）。

在 :numref:`subsec_mdl-softmax-origins` 的其余部分，我们跟随正文，用 $T$ 表示温度（temperature）而不是充分统计量。因为对任何 $T>0$ 有 $\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$，把 Gumbel 噪声按 $T$ 缩放，就是从 $\mathrm{softmax}(\mathbf z/T)$ 抽样：更嘈杂的决策对应更高的温度。让我们直接检验 Gumbel-max 技巧：在 $T=1$ 与 $T=2$ 下，对四个 logit 抽取 $10^5$ 次选择，并把经验获胜率与精确的 softmax 概率比较。

```{.python .input #mdl-exponential-family-noisy-choices-and-gumbel-noise}
z = np.array([2.0, 1.0, 0.1, -1.0])                      # four logits
softmax = lambda v: np.exp(v) / np.exp(v).sum()
rng = np.random.default_rng()
n = 100_000
for T in (1.0, 2.0):                                      # noise scale = temperature
    winners = np.argmax(z + T * rng.gumbel(size=(n, 4)), axis=1)
    freq = np.bincount(winners, minlength=4) / n
    print(f'T = {T:.0f}: argmax frequencies {freq.round(3)}')
    print(f'      softmax(z / T)        {softmax(z / T).round(3)}'
          f'  max diff {np.abs(freq - softmax(z / T)).max():.3f}')
```

经验频率与 $\mathrm{softmax}(\mathbf z/T)$ 相符到千分之几，恰好落在 $10^5$ 次抽取的蒙特卡洛（Monte Carlo）噪声底上。把噪声尺度加倍，以与把 logit 减半完全相同的方式把获胜率压平。

有两个选项时，两个独立标准 Gumbel 随机变量之差服从逻辑斯谛分布（logistic distribution），其 CDF 是 $\operatorname{sigmoid}(x)=1/(1+e^{-x})$，因此这个 *logit* 模型给出 $P(y=1)=\operatorname{sigmoid}(z_1-z_2)$。因为 sigmoid 紧跟一条重新缩放的高斯 CDF（对一切 $x$ 有 $|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$），拟合后的 probit 与 logit 模型在普通样本上产生几乎相同的概率。它们分道扬镳之处在尾部：在一个被自信地错标的离群点上，logit 损失只随得分差线性增长，而 probit 损失二次增长，使离群点能更用力地拉动一次 probit 拟合（练习 :exref:`ex_mdl-distributions-probit-logit`）。

### 温度与 Boltzmann 分布（Temperature and the Boltzmann Distribution）

第二条论证来自统计物理，那里完全相同的指数定律支配能量状态。一个在温度 $T$ 下处于热平衡（thermal equilibrium）的物理系统，例如气体中的一个分子，以概率占据能量为 $E_k$ 的状态 $k$

$$
p_k = \frac{\exp\bigl(-E_k/(k_{\mathrm B}T)\bigr)}{\sum_j \exp\bigl(-E_j/(k_{\mathrm B}T)\bigr)},
$$

其中 $k_{\mathrm B}$ 是 Boltzmann 常数。能量较低的状态更可能，而温度 $T$ 控制概率向它们集中得有多尖锐。Boltzmann 为气体分子发现了这个分布，:citet:`Gibbs.1902` 在其上建立了统计力学（statistical mechanics）。若我们用能量单位度量温度（令 $k_{\mathrm B}=1$），并把能量认作负的 logit（$E_k=-z_k$），Boltzmann 定律就变成 $\mathrm{softmax}(\mathbf z/T)$。用这种语言，一个 logit 是一个负能量，而最可能的类别不过是能量最低的状态。

我们的最大熵命题在完全不援引物理的情况下导出同一个公式。物理学家固定平均能量，此外什么也不假定；在分类里，类似的约束固定平均 logit $\sum_k p_k z_k$。把 $K$ 个类别当作结果，取 $h\equiv1$，并把 logit $z_k$ 当作统计量。在 $K$ 个类别上所有达到指定平均 logit（严格介于 $\mathbf z$ 的最小与最大条目之间）的分布中，最大熵分布是 $p_k\propto e^{\eta z_k}$。每当目标平均值超过 logit 的未加权均值时，$\eta>0$，而令 $T=1/\eta$ 就恢复 $\mathrm{softmax}(\mathbf z/T)$。当 $T$ 从 $\infty$ 冷却到 $0$ 时，平均 logit 从 logit 的均值光滑地上升到它们的最大值。对我们模拟中的 logit $\mathbf z=(2,1,0.1,-1)$，标准 softmax（$T=1$）达到平均 logit $1.49$，介于未加权均值 $0.525$ 与最大值 $2$ 之间。

### 作为指数族的类别分布（The Categorical as an Exponential Family）

第三条论证是我们在本节前面已经揭开的那一条。把类别标签编码成独热向量 $\mathbf y$，类别分布是 $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$，对数配分函数 $A(\mathbf z)=\log\sum_k e^{z_k}$，这是一个自然参数为 logit 的指数族。由矩性质，它的均值是 $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$。它的负对数似然自动对 $\mathbf z$ 凸，并且由 :eqref:`eq_mdl-glm-gradient`，它的梯度不过是 $\mathrm{softmax}(\mathbf z)-\mathbf y$。

三条论证到达同一个函数，然而每一条照亮它的一个不同侧面：带噪声的选择给我们一个精确的抽样器，Boltzmann 分布解释温度缩放（temperature scaling），而指数族交给我们一个凸损失及其毫不费力的梯度。

## 共轭先验（Conjugate Priors）

最大似然把 $13$ 次抛掷中的 $9$ 次正面压缩成单独一个数 $9/13$。单靠一个点估计（point estimate）无法告诉我们该对它有多自信：$13$ 次抛掷中 $9$ 次正面，与 $1300$ 次抛掷中 $900$ 次正面，产生完全相同的比率。把我们的知识表示成硬币偏差上的一个概率分布，直接抓住那份不确定性，并且理想情况下，它应当通过一次简单的更新吸收每一次新的抛掷，而不是从头开始。

从这里起，我们把偏差本身当作一个未知的随机量，并用 $\theta$ 表示它，以匹配即将到来各节的记号。看到数据之前 $\theta$ 上的分布是一个*先验*。贝叶斯法则（Bayes' rule）把先验乘以似然并归一化结果，$p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$，产生*后验*（posterior）。当后验属于与先验完全相同的分布族时，先验对一个似然是*共轭的*（conjugate），因此观察数据不过是更新它的参数。

### 硬币上的 Beta 先验（The Beta Prior on a Coin）

硬币偏差上的先验必须是支撑在 $[0,1]$ 上的密度。把 $n$ 次抛掷中 $x$ 次正面的似然看作 $\theta$ 的函数，它是 $\theta^x(1-\theta)^{n-x}$，因此具有相同代数形式的先验与它结合时，不过是把指数相加。它的归一化常数用到 :numref:`sec_mdl-distributions` 的伽马函数（Gamma function）$\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$，它经由 $\Gamma(z+1)=z\,\Gamma(z)$ 与 $\Gamma(n+1)=n!$ 推广阶乘。参数为 $a,b>0$ 的 *Beta* 分布具有密度

$$
\mathrm{Beta}(\theta\mid a,b) = \frac{\theta^{a-1}(1-\theta)^{b-1}}{B(a,b)}, \qquad 0\le\theta\le1,
$$
:eqlabel:`eq_mdl-beta_pdf`

其中归一化因子 $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$ 等于 $\Gamma(a)\Gamma(b)/\Gamma(a+b)$。均值毫不费力地从这个归一化因子得出，因为把密度乘以 $\theta$ 不过是把 $a$ 加一：

$$
\mathbb{E}[\theta]
= \frac{1}{B(a,b)}\int_0^1 \theta^{a}(1-\theta)^{b-1}\,d\theta
= \frac{B(a+1,b)}{B(a,b)}
= \frac{a}{a+b},
$$

其中我们用了 $\Gamma(a+1)=a\,\Gamma(a)$ 与 $\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ 来消去伽马因子。把同一技巧用两次得到方差；记 $m=a/(a+b)$ 为均值，

$$
\textrm{Var}(\theta) = \frac{ab}{(a+b)^2(a+b+1)} = \frac{m(1-m)}{a+b+1}.
$$

更大的 $a+b$ 值把密度更紧地集中在其均值周围，而 $a=b=1$ 给出 $[0,1]$ 上平坦的均匀密度。

现在假设我们观察到 $n$ 次抛掷中有 $x$ 次正面。把先验乘以似然，直接把指数相加，

$$
\underbrace{\theta^{a-1}(1-\theta)^{b-1}}_{\text{prior}}\cdot
\underbrace{\theta^{x}(1-\theta)^{n-x}}_{\text{likelihood}}
= \theta^{(a+x)-1}(1-\theta)^{(b+n-x)-1},
$$

一旦归一化，这又是一个 Beta 密度，参数按观察到的计数平移：

$$
\theta \mid x \;\sim\; \mathrm{Beta}\bigl(a+x,\ b+n-x\bigr).
$$
:eqlabel:`eq_mdl-beta_posterior`

这一更新有一个干净的*伪计数*（pseudo-count）解释：$a$ 与 $b$ 充当正面与反面的先验计数，而看到 $x$ 次正面与 $n-x$ 次反面，不过是把它们加到计数上。后验均值

$$
\mathbb{E}[\theta\mid x] = \frac{a+x}{a+b+n},
$$

是把那些伪计数折进去之后的正面比例。它坐在先验均值 $a/(a+b)$ 与最大似然估计 $x/n$ 之间，并在 $n$ 变大时收敛到 $x/n$。

小心一个细微的区别：先验值多少次抛掷，取决于你计算哪一个汇总。当两个后验参数都超过 $1$ 时，后验众数（mode）是 $(a+x-1)/(a+b+n-2)$，因此先验给众数贡献 $a-1$ 次正面与 $b-1$ 次反面。为了一次把约定说清楚：*$a$ 与 $b$ 是后验均值的伪计数，而 $a-1$ 与 $b-1$ 是后验众数的伪计数*。在均匀先验 $\mathrm{Beta}(1,1)$ 下，均值包含一次想象的正面与一次想象的反面，而众数一次也不包含。

回到本章那枚硬币，取均匀先验，$13$ 次抛掷中 $9$ 次正面把 $\mathrm{Beta}(1,1)$ 更新为 $\mathrm{Beta}(10,5)$。它的后验均值是 $10/15=2/3$，这是一条经典公式，称为*拉普拉斯继承法则*（Laplace's rule of succession），$(x+1)/(n+2)$ :cite:`Laplace.1814`。它的众数 $9/13$ 与最大似然估计重合，其标准差（standard deviation）是 $\sqrt{(2/3)(1/3)/16}\approx0.118$。

若我们改为看到 $130$ 次抛掷中 $90$ 次正面，后验锐化到 $\mathrm{Beta}(91,41)$，均值为 $0.689$，标准差为 $0.040$。收集十倍那么多的抛掷，把标准差缩小因子 $2.9\approx\sqrt{133/16}$：后验不确定性按 $1/\sqrt n$ 的速率收窄，与我们将在 :numref:`sec_mdl-statistics` 看到的标准误（standard error）同一缩放。

我们应当给下一次抛掷正面朝上分配什么概率？给定 $\theta$，那个概率是 $\theta$；对我们的后验信念取平均，得到 $P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$。对我们的硬币，那个预测概率是 $2/3$：拉普拉斯法则直接给出下一次正面的概率。

共轭性使我们免于计算贝叶斯法则里的归一化积分。若我们的先验不是共轭的呢？在一维，我们可以简单地在 $\theta$ 值的一张细网格上求先验与似然之积，并把和归一化。考虑自然参数上的一个高斯先验，$\eta\sim\mathcal N(0,1)$，与 :numref:`sec_mdl-bayesian-computation` 放在逻辑回归权重上的是同一种先验。它表达一种信念：硬币大概接近公平，并且它与伯努利似然并不共轭：由换元（change of variables），它在 $\theta$ 中的密度是 $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$，其中 $\phi$ 是标准高斯密度，而这不是一个 Beta 密度。让我们在同一张网格上计算两种先验下的后验，并比较它们的汇总。

```{.python .input #distributions-conjugate}
x, n = 9, 13                                     # 9 heads in 13 flips
theta = np.linspace(0, 1, 100_001)[1:-1]         # interior grid points
eta = np.log(theta) - np.log1p(-theta)           # natural parameter
priors = {'Beta(1, 1)': np.ones_like(theta),     # densities in theta
          'eta ~ N(0, 1)': np.exp(-eta**2 / 2) / (theta * (1 - theta))}
for name, prior in priors.items():
    post = prior * theta**x * (1 - theta)**(n - x)
    post /= post.sum()                           # grid weights sum to one
    mean = post @ theta
    sd = math.sqrt(post @ (theta - mean)**2)
    print(f'{name:13s}: mean {mean:.3f}, sd {sd:.3f}, '
          f'mode {theta[post.argmax()]:.3f}')
```

在均匀先验下，网格恢复 $\mathrm{Beta}(10,5)$ 的精确矩：均值 $0.667$、标准差 $0.118$、众数 $9/13\approx0.692$。把高斯先验放在对数几率上，把后验拉得更接近一枚公平硬币，把均值降到 $0.644$、众数降到 $0.665$、标准差略降到 $0.111$。一张网格处理非共轭先验与处理共轭先验一样容易，但这只是因为 $\theta$ 是标量；:numref:`sec_mdl-bayesian-computation` 发展能扩展到高维参数向量的方法。:numref:`fig_mdl-prob-beta-posterior` 可视化 Beta 后验如何随抛掷累积而锐化。

![硬币偏差 $\theta$ 的贝叶斯更新。左：平坦的 $\mathrm{Beta}(1,1)$ 先验。中：真实偏差 $\theta^\ast=0.7$（虚线）的硬币在 $13$ 次抛掷中 $9$ 次正面之后的 $\mathrm{Beta}(10,5)$ 后验，均值为 $2/3$，标准差为 $0.12$。右：$130$ 次抛掷之后的 $\mathrm{Beta}(91,41)$ 后验，标准差为 $0.04$。每一次更新把观察到的正面与反面加到伪计数上，后验宽度像 $1/\sqrt{n}$ 那样收缩。](../img/mdl-prob-beta-posterior.svg)
:label:`fig_mdl-prob-beta-posterior`

### 每一个指数族的共轭性（Conjugacy for Every Exponential Family）

乍看之下，Beta 更新像是一次幸运的代数巧合。事实上，它是指数族的一条普遍性质：每一个指数族都承认一个共轭先验，而更新它始终相当于加上充分统计量。

**命题（共轭先验）。** *考虑似然
:eqref:`eq_mdl-exp_family` 及其自然参数上的先验*

$$
p(\boldsymbol\eta) \propto \exp\bigl(\boldsymbol\nu^\top\boldsymbol\eta - \kappa\,A(\boldsymbol\eta)\bigr),
$$
:eqlabel:`eq_mdl-exp_family_conjugate`

*其中 $\boldsymbol\nu\in\mathbb R^d$ 与 $\kappa\in\mathbb R$ 选得使密度可归一化。在 $n$ 个独立观测 $\mathbf x_1,\dots,\mathbf x_n$ 之后，后验保持完全相同的形式，$\boldsymbol\nu$ 更新为 $\boldsymbol\nu+\sum_i T(\mathbf x_i)$，$\kappa$ 更新为 $\kappa+n$。*

**证明。** 丢掉不依赖 $\boldsymbol\eta$ 的因子，似然贡献
$\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$。
把它乘以先验，在单独一行里把指数合起来：

$$
e^{\boldsymbol\nu^\top\boldsymbol\eta-\kappa A(\boldsymbol\eta)}\cdot
e^{\boldsymbol\eta^\top\sum_iT(\mathbf x_i)-nA(\boldsymbol\eta)}
= e^{(\boldsymbol\nu+\sum_iT(\mathbf x_i))^\top\boldsymbol\eta-(\kappa+n)A(\boldsymbol\eta)} .
$$

把这个乘积归一化就得到后验，因此它属于同一族，参数更新为 $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ 与 $\kappa+n$。$\blacksquare$

先验的参数 $\boldsymbol\nu$ 与 $\kappa$，称为*超参数*（hyperparameter），行为像*伪数据*（pseudo-data）：$\boldsymbol\nu$ 充当充分统计量的一个先验和，$\kappa$ 充当一个先验样本量 :cite:`Bishop.2006`。对伯努利硬币，这个先验用 logit $\eta=\log\frac{\theta}{1-\theta}$ 写出；把变量从 $\eta$ 换成 $\theta$，把它变成 $\mathrm{Beta}(\nu,\kappa-\nu)$，而一般更新 $\nu\to\nu+x$、$\kappa\to\kappa+n$ 再现 Beta 更新 $a\to a+x$、$b\to b+n-x$。练习 :exref:`ex_mdl-distributions-conjugate-recipe` 走过这一换元，包括它的雅可比矩阵（Jacobian）。

### 伽马–泊松与狄利克雷–多项（Gamma–Poisson and Dirichlet–Multinomial）
:label:`subsec_mdl-other-conjugate-pairs`

另外两对广泛使用的共轭对遵循同一模式，一对用于事件速率，一对用于词或类别上的类别概率。把 $n$ 个泊松计数 $x_1,\dots,x_n$ 的似然看作速率 $\lambda$ 的函数，它与 $\lambda^{\sum_i x_i}e^{-n\lambda}$ 成比例。相配的共轭先验是形状 $a>0$、速率 $b>0$ 的*伽马*（Gamma）分布，其密度为 $\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$（$\lambda>0$，均值为 $a/b$）。把先验与似然相乘得到后验 $\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$，因此先验编码了散布在 $b$ 个想象时间段上的 $a$ 次想象事件。练习 :exref:`ex_mdl-distributions-conjugate-recipe` 直接从一般命题导出这一对。

要把 Beta 先验从两个结果推广到 $K$ 个类别，我们使用*狄利克雷*（Dirichlet）分布，它是概率向量 $\mathbf p$ 上的密度，满足 $p_k\ge0$ 与 $\sum_k p_k=1$。在浓度参数（concentration parameter）$a_k>0$ 下，其密度是

$$
\mathrm{Dir}(\mathbf p\mid\mathbf a)=\frac{\Gamma(\sum_ka_k)}{\prod_k\Gamma(a_k)}\prod_{k=1}^K p_k^{a_k-1},
$$

它的均值是 $\mathbb{E}[p_k]=a_k/\sum_j a_j$，并且当 $K=2$ 时化为 Beta 分布。观察到类别计数 $x_1,\dots,x_K$ 给出与 $\prod_k p_k^{x_k}$ 成比例的似然，因此后验是 $\mathrm{Dir}(\mathbf a+\mathbf x)$：每个类别观察到的计数加到它的伪计数上。

要看清这在实践中为何要紧，假设一个三词词表（vocabulary）产生计数 $(3,0,1)$。最大似然估计 $(0.75,0,0.25)$ 给未见过的第二个词分配概率零，这会使任何包含该词的未来文档显得不可能。在 $\mathbf p$ 上放置均匀先验 $\mathrm{Dir}(1,1,1)$，得到后验 $\mathrm{Dir}(4,1,2)$，其均值为 $(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$。在归一化之前给每一个计数加一，称为*加一平滑*（add-one smoothing），不过是这一狄利克雷先验下的后验均值；:numref:`sec_mdl-naive_bayes` 里的朴素贝叶斯（naive Bayes）分类器使用两类情形。

闭式后验是例外而非常态：在共轭对之外，贝叶斯推断（Bayesian inference）需要数值近似（:numref:`sec_mdl-bayesian-computation`）。然而在处理它之前，我们需要对点估计的一个更基本的问题给出答案。从 $13$ 次抛掷我们得到 $9/13$，一个没有误差条的单独的数：$9/13$ 可能离真实偏差有多远，而一枚 $13$ 次抛掷中有 $11$ 次正面的硬币，是否真的不同于一枚有 $9$ 次的？:numref:`sec_mdl-statistics` 着手这些问题。

## 小结

我们目录里几乎每一个分布都共享指数族形式 $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$，其中数据与参数只通过内积 $\boldsymbol\eta^\top T(\mathbf x)$ 相互作用，而在固定平均统计量下极大化熵产生这同一种形式。对对数配分函数 $A$ 求导生成矩：$\nabla A$ 是 $T$ 的均值，$\nabla^2 A$ 是它的协方差，这立刻证明 $A$ 是凸的。因此，最大似然是一个凸优化问题，它把模型的期望充分统计量与其样本平均匹配，并且每当那个样本平均可达到时，承认一个有限解。把一个指数族与其典范连接配对，得到一个广义线性模型，其梯度始终是输入乘以预测减去观测，从而统一线性、逻辑、softmax 与泊松回归，同时解释为什么像 probit 这样的非典范连接行为不同。softmax 作为类别族的均值映射出现（也从 Gumbel 噪声与 Boltzmann 分布出现）。最后，每一个指数族都承认一个共轭先验，只需加上充分统计量即可更新；对一枚硬币，$\mathrm{Beta}(a,b)$ 给后验均值贡献 $a$ 与 $b$ 个伪计数，给众数贡献 $a-1$ 与 $b-1$。

## 练习

1. **指数竞赛（Exponential races）。** 设 $X_1,\dots,X_m$ 独立，且 $X_i\sim\mathrm{Exp}(\lambda_i)$，例如 $m$ 条独立事件流中下一次事件的等待时间。
    1. 证明 $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$。
    1. 证明第 $j$ 条流最先触发的概率是 $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$。
    1. 设 $V_1,\dots,V_K$ 是独立的 $\mathrm{Exp}(1)$ 变量，并设 $\mathbf z\in\mathbb R^K$ 是一个 logit 向量。用 (b) 证明 $\operatorname{argmax}_k\,(z_k-\log V_k)$ 按 softmax 概率 :eqref:`eq_mdl-exp_family_softmax` 分布。因为 $-\log V_k$ 具有标准 Gumbel 分布，这是 Gumbel 噪声给出 softmax 的第二种证明。
   :exlabel:`ex_mdl-distributions-exponential-races`

1. **整数上的最大熵（Maximum entropy on the integers）。** 考虑 $\{0,1,2,\dots\}$ 上均值为固定 $m>0$ 的分布 $(p_0,p_1,p_2,\dots)$。
    1. 在约束 $\sum_k p_k=1$ 与 $\sum_k k\,p_k=m$ 下，用拉格朗日乘子（:numref:`subsec_mdl-lagrange-multipliers`）极大化香农熵（Shannon entropy）$H[p]=-\sum_k p_k\log p_k$。证明驻点是几何分布 $p_k=(1-r)\,r^k$，并用 $m$ 表示 $r$。
    1. 对相对于 $h(k)=1/k!$ 的熵 $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$ 重复这一推导，并证明驻点是 $\mathrm{Poisson}(m)$。
    1. 在 $m=4$ 处，数值计算两个分布的香农熵。哪一个更大，为什么必须如此？比较两个分布下的 $P(X\ge15)$。基测度的选择编码了关于大计数的哪一条假设？
    1. 拉格朗日函数的驻点不必是极大值。用最大熵命题证明 (a) 与 (b) 的两个分布是全局极大化者，办法是把每一个都展示为均值等于 $m$ 的一个指数族成员。
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

1. **从对数配分得到的矩（Moments from the log-partition）。** 矩性质 :eqref:`eq_mdl-exp_family_moment` 及其二阶形式 $\nabla^2A=\textrm{Cov}(T)$ 把矩计算变成求导。
    1. 对泊松分布，$A(\eta)=e^\eta$。从 $A$ 导出均值与方差。函数 $A$ 的哪一条性质使它们相等？
    1. 对高斯分布，自然参数是 $\eta_1=\mu/\sigma^2$ 与 $\eta_2=-1/(2\sigma^2)$。证明 $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$，并对它求导以恢复 $\mathbb{E}[x]$、$\mathbb{E}[x^2]$、$\textrm{Var}(x)$ 与 $\textrm{Cov}(x,x^2)$。
    1. 位置 $\mu$ 固定、尺度 $b$ 的拉普拉斯分布具有充分统计量 $T(x)=|x-\mu|$。把它写成 :eqref:`eq_mdl-exp_family` 的形式，并用 $A$ 计算 $\mathbb{E}\,|x-\mu|$ 与 $\textrm{Var}|x-\mu|$。把结果与拉普拉斯方差 $2b^2$ 核对。
    1. 对 $n$ 个高斯观测，写出两条矩匹配方程 $\nabla A(\hat{\boldsymbol\eta})=\bar T$，并对 $\hat\mu$ 与 $\hat\sigma^2$ 求解。$n=1$ 时会发生什么？把你的答案与“$\bar T$ 是一个可达到的均值”这一条件联系起来。
   :exlabel:`ex_mdl-distributions-log-partition-moments`

1. [code] **Probit 与 logit（Probit and logit）。** 对两类、得分差为 $m=z_1-z_2$，logit 模型给出 $P(y=1)=\operatorname{sigmoid}(m)$，噪声尺度为 $s$ 的 probit 模型给出 $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$。
    1. 证明两个独立标准 Gumbel 变量之差的 CDF 是 $\operatorname{sigmoid}(x)$。标准 Gumbel 分布的方差是 $\pi^2/6$。找出尺度 $c$，使 CDF 为 $\operatorname{sigmoid}(cx)$ 的分布方差为 $1$，如同标准高斯。
    1. 数值地找出使 $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$ 最小的尺度 $c$，以及这个最大值。为什么这个尺度小于 (a) 的那个？
    1. 一个第 2 类的样本落在决策边界（decision boundary）的错误一侧，且 $m>0$。证明它在 logit 模型下的负对数似然 $-\log\operatorname{sigmoid}(-m)$ 介于 $m$ 与 $m+e^{-m}$ 之间，并且它对 $m$ 的导数小于 $1$。用 $x>0$ 时的界 $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$，证明它在 probit 模型下的负对数似然 $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ 像 $m^2/(4s^2)$ 那样增长，并且它的导数随 $m$ 线性增长。
    1. 抽取 $100$ 个第 1 类输入 $x\sim\mathcal N(1,1)$ 与 $100$ 个第 2 类输入 $x\sim\mathcal N(-1,1)$，并令 $m=wx+b$。在两个模型下都用最大似然拟合 $(w,b)$。然后加入三个位于 $x=6$、标签为第 2 类的样本，并再次拟合。对每个模型，计算带有这些错标样本时的斜率 $w$ 与不带它们时的斜率之比，并用 (c) 解释两个模型之间的差别。用数值稳定的例程计算 $\log\Phi$，例如 `scipy.special.log_ndtr`。
   :exlabel:`ex_mdl-distributions-probit-logit`

1. **最小的类别族（Minimal categorical family）。** ● 把一个类别结果编码成独热向量 $\mathbf x\in\{0,1\}^K$，类别概率为 $\mathbf p=\mathrm{softmax}(\mathbf z)$，写成指数族，其中 $T(\mathbf x)=\mathbf x$，自然参数为 $\mathbf z$，且 $A(\mathbf z)=\log\sum_ke^{z_k}$。
    1. 计算 $\nabla^2 A(\mathbf z)$，并证明它等于独热向量 $\mathbf x$ 的协方差 $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$。每一个独热向量都满足 $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$。证明 $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$，并且一份数据集的负对数似然的梯度在每一个 $\mathbf z$ 处都正交于 $\mathbf 1$。小步长的梯度下降从起点 $\mathbf z_0$ 在 logit 上运行，并且每一类都在数据中出现。梯度下降从不改变 $\mathbf z$ 的哪一个函数？因此它逼近哪一个极小化点？
    1. 固定 $z_K=0$。这给出一个最小表示，其中 $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ 且 $T(\mathbf x)=(x_1,\dots,x_{K-1})$。证明每当每一个 $p_k>0$ 时，$\nabla^2A(\boldsymbol\eta)$ 正定。给定类别计数 $n_1,\dots,n_K$，对最大似然的 $\hat{\boldsymbol\eta}$ 求解矩匹配条件 $\nabla A(\hat{\boldsymbol\eta})=\bar T$。当某一类有 $n_k=0$ 时会发生什么？
   :exlabel:`ex_mdl-distributions-minimal-categorical`

1. [code] **泊松回归（Poisson regression）。** ● 计数的广义线性模型把泊松分布的自然参数做成特征的仿射（affine）函数：$y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$，其中 $\eta_i=\mathbf w^\top\mathbf x_i+b$。
    1. 用负对数似然 :eqref:`eq_mdl-exp_family_nll` 把损失写成 $(\mathbf w,b)$ 的函数，并计算它的梯度与海森矩阵（Hessian）。证明损失是凸的。零梯度对拟合均值 $\hat m_i=e^{\hat\eta_i}$ 施加哪些方程？
    1. 生成 $n=1000$ 个样本，其中 $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$，$\mathbf w=(-0.3,1.0)$ 且 $b=0.5$。从零出发，用牛顿法（Newton's method）拟合 $\mathbf u=(\mathbf w,b)$，它对损失 $L$ 重复步 $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$，并在解处核对 (a) 的方程。
    1. 把每一个速率乘以一个独立的 $g_i\sim\mathrm{Gamma}(1,1)$，其均值为 $1$，从而使计数变成过度离散（overdispersed），同时它们的条件均值仍为 $e^{\eta_i}$。把泊松模型拟合到 $200$ 份这样的数据集，以及 $200$ 份没有该乘子的数据集。比较各数据集上估计的均值与标准差。用 (a) 的方程解释均值的行为。
   :exlabel:`ex_mdl-distributions-poisson-regression`

1. **从自然参数得到的共轭先验（Conjugate priors from natural parameters）。** ● 对标量自然参数 $\eta$，共轭先验 :eqref:`eq_mdl-exp_family_conjugate` 写成 $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$，而 $n$ 个观测按 $\nu\to\nu+\sum_i T(x_i)$ 与 $\kappa\to\kappa+n$ 更新它。
    1. 对泊松分布，$\eta=\log\lambda$ 且 $A(\eta)=e^\eta$。把变量从 $\eta$ 换成 $\lambda$，包括雅可比矩阵，并证明 $\lambda$ 上的先验是一个伽马分布。指出它的形状与速率，并核对这一更新再现 :numref:`subsec_mdl-other-conjugate-pairs` 的伽马后验。
    1. 对伯努利分布，$\eta=\log\frac{\theta}{1-\theta}$ 且 $A(\eta)=\log(1+e^\eta)$。证明 $\theta$ 上的先验是 $\mathrm{Beta}(\nu,\kappa-\nu)$，并找出使它可归一化的 $(\nu,\kappa)$ 值。
    1. 取 logit 上的平坦先验，$\nu=\kappa=0$。它在 $\theta$ 上诱导哪一个密度，该密度可归一化吗？在 $n$ 次抛掷中有 $x$ 次正面之后，后验何时可归一化，它的均值是什么？把它与 $\theta$ 上均匀先验 $\mathrm{Beta}(1,1)$ 下后验 :eqref:`eq_mdl-beta_posterior` 的均值比较。这一比较对“平坦先验”这一说法说明了什么？
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

[讨论](https://d2l.discourse.group/t/36862)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.4]{.kicker}

指数族：充分统计量、累积量、最大熵与共轭性（The Exponential Family: Sufficient Statistics, Cumulants, Maximum Entropy, and Conjugacy）<br>**典范形式 $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · 最大熵 · $\nabla A = \mathbb{E}[T]$ 与 $\nabla^2 A = \mathrm{Cov}(T)$ · 广义线性模型 · softmax 起源 · 共轭先验**
:::
:::

::: {.slide title="四种回归、四种损失、一个梯度（Four Regressions, Four Losses, One Gradient）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\mathbf{W}} \mathcal{L} = \mathbf{x}\bigl(\text{prediction} - \text{observation}\bigr)^\top$$

- **一条普遍的训练规则：** 线性、逻辑、softmax 与泊松回归共享完全相同的梯度公式，因为它们的目标分布属于**指数族**。
- **典范形式的四项回报：** 累积量导数（$\nabla A = \mathbb{E}[T]$，$\nabla^2 A = \mathrm{Cov}(T)$）、凸的矩匹配最大似然估计、最大熵，以及可加的共轭先验。
:::

::: {.col .fig}
@fig:ch36-prob-four-regressions
:::
:::
:::

::: {.slide title="把伯努利分布改写成指数形式（Rewriting the Bernoulli Into Exponential Form）"}
[对数几率与软加函数如何出现]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log P(X = x) = x\underbrace{\log\frac{p}{1 - p}}_{\eta} - \underbrace{\log(1 + e^\eta)}_{A(\eta)}$$

- **自然参数（logit）：** $\eta = \log\frac{p}{1-p} \in \mathbb{R}$，由逻辑 sigmoid $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$ 反演。
- **对数配分（软加函数）：** $A(\eta) = -\log(1-p) = \log(1 + e^\eta)$ 归一化 $P(X = x) = \exp(\eta x - A(\eta))$。
:::

::: {.col .fig}
@fig:ch36-prob-bernoulli-logit
:::
:::
:::

::: {.slide title="典范指数族（The Canonical Exponential Family）"}
[一般定义与充分统计量]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\,\exp\bigl(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})\bigr)$$

- **四个构件：** 不含参数的基测度 $h(\mathbf{x}) \ge 0$、充分统计量 $T(\mathbf{x}) \in \mathbb{R}^d$、自然参数 $\boldsymbol{\eta} \in \mathbb{R}^d$，以及对数配分归一化因子 $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$。
- **为什么 $T(\mathbf{x})$ 是充分的：** 在 $n$ 次独立同分布抽取上，$\boldsymbol{\eta}$ 只通过固定大小的和 $\sum_{i=1}^n T(\mathbf{x}_i)$ 与数据集相互作用。
:::

::: {.col .fig}
@fig:ch36-prob-exp-anatomy
:::
:::
:::

::: {.slide title="指数族成员目录（Catalog of Exponential Family Members）"}
[统一离散与连续分布]{.kicker}

下面每一行都写出 $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$：

| 分布 | 基测度 $h(\mathbf{x})$ | 充分统计量 $T(\mathbf{x})$ | 自然参数 $\boldsymbol{\eta}$ | 对数配分 $A(\boldsymbol{\eta})$ |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{Bernoulli}(p)$** | $1$ | $x \in \{0, 1\}$ | $\log\frac{p}{1-p}$ | $\log(1 + e^\eta)$ |
| **$\mathrm{Binomial}(n, p)$**（$n$ 固定） | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |
| **$\mathrm{Poisson}(\lambda)$** | $1/k!$ | $k \in \{0, 1, \dots\}$ | $\log \lambda$ | $e^\eta$ |
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | 独热 $\mathbf{y} \in \{0, 1\}^K$ | logit $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |
| **$\mathrm{Exp}(\lambda)$** | $\mathbf{1}_{x \ge 0}$ | $x$ | $-\lambda < 0$ | $-\log(-\eta)$ |
| **$\mathcal{N}(\mu, \sigma^2)$** | $1/\sqrt{2\pi}$ | $(x,\ x^2)^\top$ | $\left(\frac{\mu}{\sigma^2},\ -\frac{1}{2\sigma^2}\right)^\top$ | $-\frac{\eta_1^2}{4\eta_2} - \frac{1}{2}\log(-2\eta_2)$ |
| **$\mathrm{Laplace}(\mu, b)$**（$\mu$ 固定） | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |
:::

::: {.slide title="什么落在指数族之外？（What Lies Outside the Exponential Family?）"}
[移动支撑与重尾非凸性]{.kicker}

::: {.cols .vc}
::: {.col}
- **移动支撑（$\mathrm{Unif}(0, \theta)$）：** 因为支撑 $[0, \theta]$ 依赖 $\theta$，最大似然估计是样本极值 $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$，而不是一个矩匹配平均。
- **代数重尾（Student $t_\nu(\mu)$）：** 乘积 $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ 没有固定大小的充分统计量（Pitman–Koopman–Darmois 定理），使其负对数似然**非凸**，并有多个局部极小值。
:::

::: {.col .fig .big}
@fig:ch36-prob-outside-exp
:::
:::
:::

::: {.slide title="Jaynes 的灌铅骰子与最大熵（Jaynes's Loaded Die and Maximum Entropy）"}
[指数形式从何而来]{.kicker}

::: {.cols .vc}
::: {.col}
- **香农熵**度量平均惊奇（以奈特为单位）：
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$
- **Jaynes 的谜题：** 一枚六面骰子的平均点数是 $\mathbb{E}[k] = 4.5$ 而不是 $3.5$。把质量 $1/2$ 放在 $\{3, 6\}$ 上达到均值 $4.5$，但假定面 $\{1, 2, 4, 5\}$ 不可能（$H = \log 2 \approx 0.693$）。
- **最大熵原理：** 匹配 $\mathbb{E}[k] = 4.5$、作出承诺最少的分布是**指数倾斜**：
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$
:::

::: {.col .fig}
@fig:mdl-prob-maxent-die
:::
:::
:::

::: {.slide title="用二分法寻找最大熵倾斜（Finding the Maximum-Entropy Tilt by Bisection）"}
[均值统计量的单调性]{.kicker}

平均点数 $\sum_k k\,p_k(\eta)$ 随 $\eta$ 严格增长（导数 $\mathrm{Var}_\eta(k) > 0$），因此 $50$ 步二分法找到 $\eta \approx 0.371$：

@mdl-exponential-family-entropy-and-a-loaded-die

::: {.d2l-note}
**最小的熵牺牲：** 指数倾斜只交出 $\log 6 - 1.614 \approx 0.18\text{ nats}$ 的熵，就把均值从 $3.5$ 移到 $4.5$，而 $\{3, 6\}$ 上的两点分布损失 $1.10\text{ nats}$。
:::
:::

::: {.slide title="Gibbs 不等式：KL 散度非负（Gibbs' Inequality: KL Divergence Is Non-Negative）"}
[一条切线证明全局最优性]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\mathrm{KL}}(q \| p) = \sum_{\mathbf{x}:\,q(\mathbf{x}) > 0} q(\mathbf{x})\log\frac{q(\mathbf{x})}{p(\mathbf{x})} \ge 0$$

- **切线证明（$\log u \le u - 1$）：** 代入 $u = p(\mathbf{x})/q(\mathbf{x})$ 得到 $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$。
- **唯一性：** 等式 $\log u = u - 1$ 只在 $u = 1$ 处成立，迫使处处 $p(\mathbf{x}) = q(\mathbf{x})$。
:::

::: {.col .fig}
@fig:ch36-prob-gibbs-tangent
:::
:::
:::

::: {.slide title="最大熵定理及其推论（The Maximum-Entropy Theorem and Its Corollaries）"}
[为什么每一个矩约束的最大熵分布都是指数族]{.kicker}

把相对于基测度 $h(\mathbf{x})$ 的熵定义为 $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$。

**命题（最大熵）：** 设 $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$，并设 $q$ 是*任何*匹配其均值统计量的分布，$\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$。则：

$$H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p] \qquad (\text{with equality iff } q = p)$$

- **两行证明：** 拆开 $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$。第一个和是 $-D_{\mathrm{KL}}(q \| p) \le 0$。因为 $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ 对 $T$ 是线性的，第二个和只通过其受约束的均值依赖 $q$：$-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$。$\blacksquare$
- **著名推论：**
  - **无约束（$T \equiv 0$，在 $K$ 个结果上 $h \equiv 1$）：** 均匀分布（$H = \log K$）。
  - **$\mathbb{R}$ 上固定均值 $\mu$ 与方差 $\sigma^2$（$T(x) = (x, x^2)$，$h \equiv 1$）：** 高斯 $\mathcal{N}(\mu, \sigma^2)$。
  - **$\{0, 1, 2, \dots\}$ 上固定均值 $m$（$T(k) = k$）：** 当 $h(k) = 1/k!$ 时为 $\mathrm{Poisson}(m)$，当 $h(k) = 1$ 时为几何分布。
:::

::: {.slide title="矩性质：$A(\eta)$ 的导数（The Moment Property: Derivatives of A(η)）"}
[累积量生成与凸性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \mathbb{E}\bigl[T(\mathbf{x})\bigr], \qquad \nabla_{\boldsymbol{\eta}}^2 A(\boldsymbol{\eta}) = \mathrm{Cov}\bigl(T(\mathbf{x})\bigr) \succeq \mathbf{0}$$

- **用求导生成矩：** 对 $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ 求一次导得到 $T(\mathbf{x})$ 的均值；求两次导得到它的协方差矩阵。
- **普遍的凸性：** 因为每一个协方差矩阵都是半正定的，$A(\boldsymbol{\eta})$ 与负对数似然对 $\boldsymbol{\eta}$ **始终是凸的**。
:::

::: {.col .fig}
@fig:ch36-prob-cumulant-derivs
:::
:::
:::

::: {.slide title="用自动微分计算矩（Computing Moments via Automatic Differentiation）"}
[解析与自动微分核对]{.kicker}

- **伯努利（$A(\eta) = \log(1 + e^\eta)$）：** $A'(\eta) = \mathrm{sigmoid}(\eta) = p$，且 $A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$。
- **泊松（$A(\eta) = e^\eta$，其中 $\eta = \log\lambda$）：** 因为 $e^\eta$ 是它自己的导数，$A'(\eta) = A''(\eta) = e^\eta = \lambda$，用一行解释为什么泊松均值等于其方差。
:::

::: {.slide title="用自动微分计算矩（续）（Computing Moments via Automatic Differentiation (cont.)）"}
[解析与自动微分核对]{.kicker}

@distributions-exp-family
:::

::: {.slide title="作为凸矩匹配的最大似然（Maximum Likelihood as Convex Moment Matching）"}
[对数似然的全局优化]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $n$ 个独立同分布观测 $\mathbf{x}_1, \dots, \mathbf{x}_n$，负对数似然（negative log-likelihood, NLL）对 $\boldsymbol{\eta}$ 是凸的：
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$
- **矩匹配最优性条件（$\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$）：**
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$
- **硬币（$9/13$ 正面）：** $\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$。在 $\hat{\eta}$ 处，平均负对数似然等于拟合硬币的熵（$0.617\text{ nats/flip}$）。
:::

::: {.col .fig}
@fig:mdl-prob-log-partition
:::
:::
:::

::: {.slide title="边界发散与冗余 logit（Boundary Divergence and Redundant Logits）"}
[矩匹配何时没有有限解或唯一解]{.kicker}

::: {.cols .vc}
::: {.col}
- **不可达到的边界均值（$13/13$ 正面）：** 因为 $\mathrm{sigmoid}(\eta) \in (0, 1)$ 是开区间，$\bar{T} = 1$ 没有有限解（$\hat{\eta} \to +\infty$，正如没有权重衰减的线性可分逻辑回归）。
- **非最小的 softmax logit：** 因为独热坐标之和为 $\mathbf{1}^\top \mathbf{y} = 1$，平移 $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ 使概率不变——`logsumexp` 利用这一点（$c = \max_k z_k$）来防止溢出。
:::

::: {.col .fig .big}
@fig:ch36-prob-boundary-minimal
:::
:::
:::

::: {.slide title="广义线性模型与典范连接（Generalized Linear Models and Canonical Links）"}
[为什么每一个标准损失的梯度都是输入 ×（预测 − 目标）]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\mathbf{W}}\bigl(-\log p(y \mid \mathbf{x})\bigr) = \mathbf{x}\,\bigl(\boldsymbol{\mu}(\mathbf{x}) - T(y)\bigr)^\top$$

- **典范连接（$\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$）：** 链式法则穿过 $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$，对每一个指数族损失都得到输入乘以预测误差。
- **四个广义线性模型头：** 恒等 $\eta$（线性回归）、$\mathrm{sigmoid}(\eta)$（逻辑）、$\mathrm{softmax}(\boldsymbol{\eta})$（多类），以及 $e^\eta$（泊松计数回归）。
:::

::: {.col .fig}
@fig:ch36-prob-glm-head
:::
:::
:::

::: {.slide title="softmax 的起源：带噪声的效用与 Gumbel-Max（Origins of the Softmax: Noisy Utility & Gumbel-Max）"}
[离散选择理论与精确的类别抽样]{.kicker}

假设决策者挑选噪声扰动后得分最高的类别 $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$：

- **为什么高斯噪声（$\epsilon_k \sim \mathcal{N}(0, s^2)$）在 $K > 2$ 时卡住：** **probit** 模型 $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ 一旦 $K \ge 3$，就需要一个没有闭式的 $(K-1)$ 维数值积分。
- **命题（Gumbel 噪声给出 softmax）：** 若 $\epsilon_1, \dots, \epsilon_K$ 是独立同分布的标准 **Gumbel** 变量，CDF 为 $G(t) = \exp(-e^{-t})$，则 $z_j + \epsilon_j$ 的 CDF 是 $\exp(-e^{z_j}e^{-t})$。对获胜得分 $t = z_k + \epsilon_k$ 积分，取 $S = \sum_{j=1}^K e^{z_j}$ 与 $v = e^{-t}$，解析地闭合：
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$
- **作为光滑最大值的对数-求和-指数：** 获胜得分本身满足 $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$，并且它对 $\mathbf{z}$ 的梯度是 softmax 向量。
:::

::: {.slide title="Gumbel-Max 技巧与温度缩放（The Gumbel-Max Trick and Temperature Scaling）"}
[softmax 的三种汇合观点]{.kicker}

- **1. Gumbel-Max 抽样器：** 因为 $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$，加上尺度为 $T > 0$ 的 Gumbel 噪声并取 argmax，就从 $\mathrm{softmax}(\mathbf{z}/T)$ 抽出精确样本。
- **2. 统计物理（Boltzmann 定律）：** 在温度 $T$、状态能量 $E_k = -z_k$ 下，热平衡分配 $p_k \propto e^{-E_k/T} = e^{z_k/T}$（也是固定期望 logit $\sum_k p_k z_k$ 时的最大熵分布）。
- **3. Probit 与 logit 的尾部：** 尽管 $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$，在一个错标的离群点上（$m \gg 0$），logit 损失线性增长（$\sim m$），而 probit 损失二次增长（$\sim m^2/4s^2$）。
:::

::: {.slide title="Gumbel-Max 技巧与温度缩放（续）（The Gumbel-Max Trick and Temperature Scaling (cont.)）"}
[softmax 的三种汇合观点]{.kicker}

在 $\mathbf{z} = (2, 1, 0.1, -1)$ 上，于 $T = 1$ 与 $T = 2$ 做 $10^5$ 次试验，核对 Gumbel-max 抽样器：

@mdl-exponential-family-noisy-choices-and-gumbel-noise
:::

::: {.slide title="贝叶斯更新与 Beta 共轭先验（Bayesian Updating and the Beta Conjugate Prior）"}
[从点估计到后验分布]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{Beta}(\theta \mid a, b) \cdot \theta^x(1-\theta)^{n-x} \propto \mathrm{Beta}(\theta \mid a + x,\ b + n - x)$$

- **可加的伪计数：** 先验参数 $(a, b)$ 充当虚拟的正面与反面，直接加到观察到的计数 $(x, n-x)$ 上。
- **均值与众数：** 后验均值 $\frac{a+x}{a+b+n}$ 使用伪计数 $(a, b)$（在 $\mathrm{Beta}(1,1)$ 下给出拉普拉斯法则 $\frac{x+1}{n+2} = \frac{2}{3}$），而众数 $\frac{a+x-1}{a+b+n-2}$ 使用 $(a-1, b-1)$。
:::

::: {.col .fig}
@fig:ch36-prob-conjugate-add
:::
:::
:::

::: {.slide title="后验收缩与非共轭网格先验（Posterior Contraction and Non-Conjugate Grid Priors）"}
[解析 Beta 更新与一维数值积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **按速率 $1/\sqrt{n}$ 收缩：** 从 $\mathrm{Beta}(1, 1)$ 出发，$9/13$ 正面得到 $\mathrm{Beta}(10, 5)$（$\mathrm{sd} \approx 0.118$）；$90/130$ 正面得到 $\mathrm{Beta}(91, 41)$（$\mathrm{sd} \approx 0.040$，缩小 $\sqrt{133/16} \approx 2.9\times$）。
- **非共轭先验（对数几率上 $\eta \sim \mathcal{N}(0, 1)$）：** 由换元，$p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ 不是 Beta 密度，但在一维，一张细网格直接归一化 $p(\theta)P(x\mid\theta)$：

@!distributions-conjugate
:::

::: {.col .fig}
@fig:mdl-prob-beta-posterior
:::
:::
:::

::: {.slide title="普遍共轭性与狄利克雷平滑（Universal Conjugacy and Dirichlet Smoothing）"}
[一般的指数族先验]{.kicker}

**命题（普遍共轭先验）：** 每一个指数族似然 $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ 都承认一个共轭先验，由伪统计量和 $\boldsymbol{\nu} \in \mathbb{R}^d$ 与伪样本量 $\kappa > 0$ 参数化：

$$p(\boldsymbol{\eta} \mid \boldsymbol{\nu}, \kappa) \propto \exp\bigl(\boldsymbol{\nu}^\top \boldsymbol{\eta} - \kappa\,A(\boldsymbol{\eta})\bigr) \;\;\xrightarrow{n \text{ observations}}\;\; p(\boldsymbol{\eta} \mid \mathbf{x}_{1:n}) \propto \exp\!\left(\Bigl(\boldsymbol{\nu} + \sum_{i=1}^n T(\mathbf{x}_i)\Bigr)^\top \boldsymbol{\eta} - (\kappa + n)A(\boldsymbol{\eta})\right)$$

| 共轭对 | 先验密度 | 观察数据（$n$ 次抽取） | 后验更新 | 实用的机器学习应用 |
| :--- | :--- | :--- | :--- | :--- |
| **Beta–二项** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ 次正面，$n - x$ 次反面 | $\mathrm{Beta}(a + x,\ b + n - x)$ | 二元准确率与 A/B 点击率 |
| **伽马–泊松** | $\mathrm{Gamma}(\lambda \mid a, b)$ | 总计数 $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | 到达速率估计（$b$ 个窗口里 $a$ 次事件） |
| **狄利克雷–多项** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | 类别计数向量 $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **加一平滑：** 计数 $(3,0,1)$ 配 $\mathrm{Dir}(\mathbf{1})$ $\to$ 均值 $(4/7, 1/7, 2/7) \ne 0$ |
:::

::: {.slide title="概念检查：累积量、广义线性模型与共轭性（Concept Check: Cumulants, GLMs & Conjugacy）"}
[复习与练习]{.kicker}

用三道题检验你对指数族的掌握：

1. **从对数配分得到的矩：** 指数分布 $\mathrm{Exp}(\lambda)$ 有 $T(x) = x$，自然参数 $\eta = -\lambda < 0$，以及 $A(\eta) = -\log(-\eta)$。计算 $A'(\eta)$ 与 $A''(\eta)$ 以恢复 $\mathbb{E}[X]$ 与 $\mathrm{Var}(X)$。
2. **泊松广义线性模型的梯度步：** 一个典范连接的泊松回归模型（$\hat{\lambda} = e^\eta$，其中 $\eta = \mathbf{w}^\top\mathbf{x}$）对输入 $\mathbf{x}$ 预测 $\hat{\lambda} = 3$，并观察到计数 $y = 5$。负对数似然对 $\eta$ 与 $\mathbf{w}$ 的梯度是什么？
3. **狄利克雷加一平滑：** 一个四词词表的观察计数为 $\mathbf{x} = (5, 0, 1, 0)$（$n = 6$）。最大似然概率向量，与均匀先验 $\mathrm{Dir}(1, 1, 1, 1)$ 下的后验均值，分别是什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$，且 $A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$。
2. 由 $\nabla_\eta \mathcal{L} = \mu - T(y)$，对 $\eta$ 的梯度是 **$3 - 5 = -2$**，对 $\mathbf{w}$ 的梯度是 **$-2\mathbf{x}$**（因此梯度下降增大 $\eta$，并把 $\hat{\lambda}$ 推向 $5$）。
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ 给未见过的词分配零概率。$\mathrm{Dir}(1,1,1,1)$ 后验是 $\mathrm{Dir}(6, 1, 2, 1)$，后验均值为 **$(0.6, 0.1, 0.2, 0.1)$**。
:::
:::

::: {.slide title="小结：指数族（Summary: The Exponential Family）"}
[要点]{.kicker}

| 核心性质 | 数学陈述 | 硬币 / 基准结果 | 深度学习意义 |
| :--- | :--- | :--- | :--- |
| **典范形式** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | 伯努利：$\eta = \log\frac{p}{1-p}$，$A(\eta) = \log(1+e^\eta)$ | 统一伯努利、类别、高斯、泊松 |
| **充分统计量** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | 正面总数 $\sum_i x_i = 9$ 持有全部信息 | 把任意数据集压缩成固定大小的和 |
| **最大熵** | 当 $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ 时 $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$ | 灌铅骰子（$\mathbb{E}=4.5$）：倾斜 $p_k \propto e^{0.371k}$ | 解释为什么高斯、泊松与 Boltzmann 会出现 |
| **累积量导数** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$；$\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | 泊松 $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | 证明 $A(\boldsymbol{\eta})$ 与负对数似然全局凸 |
| **矩匹配与广义线性模型** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$；$\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$；若 $\bar{T} \in \{0, 1\}$ 则发散 | 跨损失的普遍输出层梯度 |
| **Softmax 与共轭性** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$；$\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$，均值 $2/3$ | Gumbel-max 抽样、温度与拉普拉斯平滑 |
:::

