# 集中不等式（Concentration Inequalities）
:label:`sec_mdl-concentration-generalization`

每当我们报告一个模型的测试准确率（test accuracy），我们报告的都是在一个有限样本（finite sample）上做出的测量。在 :numref:`sec_mdl-statistics` 里，我们借助中心极限定理（central limit theorem），给那次测量附上了误差条（error bar）$\pm1.96\,\hat\sigma/\sqrt n$。那个高斯（Gaussian）近似方便而且常常准确，但它只在极限 $n\to\infty$ 下才精确，并且依赖把估计出的标准差（standard deviation）$\hat\sigma$ 插入（plug-in）进去。更早，在 :numref:`sec_mdl-random_variables` 里，我们见过一个在每一个有限的 $n$ 上都无需任何近似就成立的界，即切比雪夫不等式（Chebyshev's inequality），可它弱得令人难受。这就留下一个自然的问题：如果我们想要一个在我们实际拥有的样本量上成立、并且即使要求它几乎从不失败也仍然有用的保证，测试集误差可以偏离真相多远？

为了把这个缺口说具体，考虑一个在 $10{,}000$ 张测试图像上犯了 $830$ 次错误的分类器（classifier），观测错误率（error rate）为 $8.3\%$。切比雪夫不等式把 $n$ 次独立（independent）抽取的平均值偏离其均值（mean）至少 $t$ 的概率，界定为至多 $\sigma^2/(nt^2)$。因为一个 $0/1$ 结果的方差（variance）至多 $\sigma^2\leq\tfrac14$，切比雪夫保证真实误差以 $95\%$ 的置信度（confidence）落在 $8.3\%$ 的 $\pm2.2\%$ 之内。这已经比高斯区间更宽；更糟的是，当我们要求高可靠性时它会崩掉：若要求一个只在一百万次里失败一次的保证，切比雪夫给出 $\pm500\%$，这什么也没告诉我们。然而，$0/1$ 结果的平均值远离其均值的真实概率，是随 $n$ *指数地*衰减的，而不是像 $1/n$ 那样。一个捕捉到这种指数衰减的界，在 $95\%$ 置信度下给出 $\pm1.4\%$，在百万分之一下给出 $\pm2.7\%$。

这些更锐利的界背后的关键技巧出人意料地简单：把马尔可夫不等式（Markov's inequality）不是用到平均值本身，而是用到它的指数上，这就把独立项的和变成了乘积。Sergei Bernstein 在二十世纪二十年代发展了这类界，Herman Chernoff 在 1952 年用这一方法度量统计检验变得可靠的速度，而 Wassily Hoeffding 在 1963 年给出了机器学习（machine learning）中通行的干净形式 :cite:`Hoeffding.1963`。

实践者为什么会要求一个只在一百万次里失败一次的保证？实践中，我们很少只评估一个模型：学习器（learner）会比较许多候选，并留下最好的那个。要保证它们*没有一个*是靠运气看起来很好，就要求每一个都有极小的失败概率（failure probability），而只有指数收缩的尾部，才能在现实的样本量下负担得起这一点；这一主题我们将在 :numref:`sec_mdl-generalization-bounds` 里充分展开。本节我们首先用指数尾部界，为所需的精度（precision）确定测试集（test set）规模。然后我们把完全相同的机制用到 $\mathbb{R}^d$ 中一个随机向量（random vector）的各个坐标上，揭示两个惊人的几何事实：$\mathbb{R}^{784}$ 中的一个标准高斯向量几乎总是具有与 $28$ 相差不过百分之几的长度，而两个独立的随机方向几乎正交。这两个事实都支撑着神经网络（neural network）的初始化（initialization）与高维嵌入（embedding）。

本节有三个结果值得记住：Chernoff 方法（Chernoff method） :eqref:`eq_mdl-chernoff`、Hoeffding 置信区间（confidence interval） :eqref:`eq_mdl-hoeffding-interval`，以及欧氏范数（Euclidean norm）的集中 :eqref:`eq_mdl-norm-concentration`。

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-concentration-generalization-concentration-and-generalization}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-concentration-generalization-concentration-inequalities-1}
rng = np.random.default_rng()
```

## 指数尾部界（Exponential Tail Bounds）

高斯置信区间之所以窄，是因为高斯尾部像 $e^{-z^2/2}$ 那样衰减，这一速率继承自中心极限定理，因而只在大 $n$ 的极限下才有保证。我们想要同样的快速衰减，再加上一个在每一个有限样本量上都成立的保证。在构造这样的界之前，先看看切比雪夫不等式离真相差得有多远。

### 切比雪夫的速率（Chebyshev's Rate）

切比雪夫的界不过是把马尔可夫不等式（:numref:`sec_mdl-random_variables`）用到平方偏差上。考虑 $n$ 次独立抽取的样本均值（sample mean）$\bar X$，每一次抽取的均值为 $\mu$、有限方差为 $\sigma^2$。因为期望（expectation）平方偏差是 $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar
X)=\sigma^2/n$，马尔可夫不等式给出

$$
P\bigl(|\bar X-\mu|\geq t\bigr)\leq\frac{\sigma^2}{nt^2}.
$$

这里偏离概率只像 $1/n$ 那样缩小。要把失败概率在固定偏离 $t$ 下从 $1$ 压到 $10^{-6}$，我们必须把样本量增大一百万倍。

实际的偏离概率有多小？我们能精确计算它的最简单情形是一枚公平硬币。令 $\hat p$ 表示 $n$ 次独立投掷中正面的比例，并问 $\hat p$ 偏离 $\tfrac12$ 至少 $t=0.1$ 的概率。每一次投掷的方差是 $\tfrac14$，所以切比雪夫的界是 $0.25/(0.01\,n)=25/n$。精确概率是二项概率之和，我们在对数空间（log space）里求值，以免 $n=5{,}000$ 下溢（underflow）到零。

```{.python .input #mdl-concentration-generalization-chebyshev-s-rate-1}
def exact_tail(n, t):
    """P(|p_hat - 1/2| >= t) for n fair flips, a binomial sum in log space."""
    k = np.arange(n + 1)
    log_pmf = n * np.log(0.5) + np.concatenate(
        ([0.0], np.cumsum(np.log((n - k[1:] + 1) / k[1:]))))
    in_tail = log_pmf[np.abs(k / n - 0.5) >= t - 1e-12]  # fp-safe boundary
    m = in_tail.max()
    return np.exp(m) * np.exp(in_tail - m).sum()  # stable log-sum-exp
```

在 $n=1{,}000$ 时，切比雪夫允许四十次实验里出现一次偏离。在读表之前，先猜一猜这样的偏离真正发生得有多频繁。

```{.python .input #mdl-concentration-generalization-chebyshev-s-rate-2}
t = 0.1
print(f'{"n":>6} {"exact":>10} {"Chebyshev":>10}')
for n in (10, 100, 1000, 5000):
    print(f'{n:6d} {exact_tail(n, t):10.2e} {0.25 / (n * t**2):10.2e}')
```

在 $n=10$ 时，精确尾部是 $0.75$，而界 $2.5$ 是平凡的。在 $n=100$ 时，界降到 $0.25$，大约是精确值 $0.057$ 的四倍。过了这一点，两条曲线急剧分道扬镳。在 $n=1{,}000$ 时，精确尾部是 $2.7\times10^{-10}$，而切比雪夫仍允许 $0.025$，大了八个数量级；到 $n=5{,}000$ 时，缺口已扩大到四十二个数量级。$n$ 每增大十倍，只是把切比雪夫的界除以十，而精确尾部每多一百次投掷就丢掉固定数目的小数位：在对数尺度上，它沿一条直线下降。

不幸的是，若不对方分布作更多假设，切比雪夫的界无法再收紧。如我们在 :numref:`sec_mdl-random_variables` 中所见，它对一个支撑在三个点上的分布以等式成立，因此任何只依赖均值与方差的界，一般都不能改进它。然而一次硬币投掷远比两个有限矩（moment）更有结构：它的取值有界，这也使它所有的高阶矩都保持很小。要同时驾驭所有的矩，我们转向矩母函数（moment generating function）。

### Chernoff 方法（The Chernoff Method）

要看如何使用高阶矩，先看马尔可夫不等式与切比雪夫不等式有何共同之处。假设一个函数 $g$ 处处位于指示变量（indicator）$\mathbf 1\{x\geq t\}$ 之上，也就是该指示变量的一个*控制函数*（majorant）。取期望立刻给出
$P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$。马尔可夫不等式对非负的 $X$ 选取线性控制函数 $g(x)=x/t$，而切比雪夫选取二次控制函数 $g(x)=(x/t)^2$（用到中心化偏差 $X-\mu$ 上）。现在注意，对任何 $\lambda>0$，指数 $e^{\lambda(x-t)}$ 也在整条实线上位于该指示变量之上。:numref:`fig_mdl-conc-majorants` 的面板 (a) 比较了非负 $X$ 的全部三个控制函数。因为界不过是 $g(X)$ 的平均，决定它有多紧的，是 $g$ 在 $X$ 的概率质量（probability mass）真正所在之处保持得多小。

![尾部界是位于指示变量之上的一个函数的期望。(a) 对阈值 $t=2$，指示变量 $\mathbf{1}\{x\geq t\}$（黑色）以及位于它之上的三个函数：马尔可夫的 $x/t$、切比雪夫的 $(x/t)^2$，以及 $\lambda=1.5$ 时 Chernoff 的 $e^{\lambda(x-t)}$。阴影隆起标出 $X$ 的质量所在之处；每一个界都是其函数在该质量下的平均，而增大 $\lambda$ 会使指数在那里变小。(b) $n=100$ 枚公平硬币的均值在 $t=0.1$ 时的 Chernoff 指数 $-\lambda nt+n\lambda^2/8$。每一个 $\lambda>0$ 都给出有效的界；最好的一个在抛物线的极小值 $\lambda=4t$ 处，等于 $e^{-2}$。](../img/mdl-prob-conc-majorants.svg)
:label:`fig_mdl-conc-majorants`

这个指数的期望有一个标准名称。$X$ 的*矩母函数*（moment generating function, MGF）是 $\mathbb{E}[e^{\lambda X}]$，在期望有限之处把它看作 $\lambda$ 的函数。对一枚中心化到零的公平硬币，$Z\in\{-\tfrac12,\tfrac12\}$，它不过是
$\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$。每当 $X$ 有界时，矩母函数对每一个 $\lambda$ 都有限；但当右尾只按多项式衰减时，例如 Student-$t$ 变量，它对每一个 $\lambda>0$ 都无穷。对这样的重尾（heavy-tailed）变量，下面的指数方法并不适用。

把马尔可夫不等式用到非负随机变量 $e^{\lambda X}$ 上，一行就得到这个界。因为对 $\lambda>0$，$x\mapsto e^{\lambda x}$ 严格递增，事件 $\{X\geq t\}$ 与 $\{e^{\lambda X}\geq e^{\lambda t}\}$ 相同，所以

$$
P(X \geq t)
 = P\bigl(e^{\lambda X} \geq e^{\lambda t}\bigr)
 \leq e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr],
\qquad\textrm{hence}\qquad
P(X \geq t) \leq \inf_{\lambda > 0}\, e^{-\lambda t}\,
\mathbb{E}\bigl[e^{\lambda X}\bigr].
$$
:eqlabel:`eq_mdl-chernoff`

每一个 $\lambda>0$ 的选择都给出有效的上界；取下确界（infimum）只是留下最紧的那一个。这个两步配方就是*Chernoff 方法*。

指数之所以是正确的控制函数，还有第二个同样决定性的理由。当 $S=X_1+\cdots+X_n$ 是独立随机变量之和时，$e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ 变成独立因子的乘积，而独立变量乘积的期望等于它们期望的乘积：

$$
\mathbb{E}\bigl[e^{\lambda S}\bigr]=\prod_{i=1}^n\mathbb{E}\bigl[e^{\lambda X_i}\bigr].
$$

于是，和的矩母函数分解为其各项矩母函数的乘积，因此 Chernoff 界的对数拆成 $n$ 块之和，并随 $n$ 线性缩放。没有任何多项式控制函数享有这一性质：$\mathbb{E}[S^4]$ 并不能分解成四阶矩的乘积。剩下的全部工作，就是给单个加项的矩母函数定界。

### 公平硬币（The Fair Coin）

让我们把公平硬币一路做到底，因为这个最简单的情形已经包含一般证明的每一步。一次中心化投掷 $Z=X-\tfrac12$ 以相等概率取值 $\pm\tfrac12$，所以它的矩母函数是 $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$。把 $\cosh u$ 与 $e^{u^2/2}$ 的泰勒级数（Taylor series）逐项比较，得到

$$
\cosh u=\sum_{k\geq0}\frac{u^{2k}}{(2k)!}
\leq\sum_{k\geq0}\frac{(u^2/2)^k}{k!}=e^{u^2/2},
$$

因为 $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$：仅 $(2k)!$ 的偶数因子就已经产生 $2^kk!$，而每一个奇数因子至少是 $1$。令 $u=\lambda/2$，我们看到单次中心化投掷对每一个 $\lambda$ 都满足 $\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$。相比之下，高斯 $\mathcal N(0,\sigma^2)$ 有 $\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$（通过对积分配方得到），所以一枚中心化硬币的矩母函数从不大于标准差为 $\tfrac12$ 的高斯的矩母函数。

现在考虑 $n$ 次独立投掷。事件 $\hat p-\tfrac12\geq t$ 与 $\sum_{i=1}^n Z_i\geq nt$ 相同，所以 Chernoff 方法与乘积法则给出

$$
P\bigl(\hat p-\tfrac12\geq t\bigr)
\leq e^{-\lambda nt}\prod_{i=1}^n\mathbb{E}\bigl[e^{\lambda Z_i}\bigr]
\leq\exp\Bigl(-\lambda nt+\frac{n\lambda^2}{8}\Bigr).
$$

指数是关于 $\lambda$ 的一条简单抛物线。:numref:`fig_mdl-conc-majorants` 的面板 (b) 对 $n=100$ 与 $t=0.1$ 画出它，此时它等于 $-10\lambda+12.5\lambda^2$。任何 $\lambda>0$ 都给出有效的界，例如在 $\lambda=0.1$ 时 $e^{-0.875}\approx0.42$。最紧的界位于抛物线的顶点 $\lambda=4t$，那里指数简化为 $-4nt^2+2nt^2=-2nt^2$。由对称性，下尾服从同样的界，把两个尾部相加得到

$$
P\bigl(|\hat p-\tfrac12|\geq t\bigr)\leq2e^{-2nt^2}.
$$

偏离 $t$ 的概率现在随 $nt^2$ 指数衰减。在 $n=100$ 与 $t=0.1$ 时这给出 $2e^{-2}\approx0.27$，而在 $n=1{,}000$ 时它降到 $2e^{-20}\approx4.1\times10^{-9}$，相对切比雪夫的 $0.025$ 是戏剧性的改进。

指数控制函数为什么工作得这么好？在阈值 $S=nt$ 处，函数 $e^{\lambda(S-nt)}$ 等于 $1$，而在均值 $S=0$ 处——几乎全部概率质量都坐落于此——它缩小到 $e^{-\lambda nt}$，随 $n$ 指数地小。阻止我们把 $\lambda$ 推到无穷的，是该函数在 $S>0$ 时陡峭增长，因此向上的涨落携带不成比例的权重。矩母函数的乘积，被 $e^{n\lambda^2/8}$ 所界定，度量了这一代价，而最优的 $\lambda=4t$ 恰好在两者之间取得平衡。

注意，整个推导只依赖硬币的一个性质：中心化投掷的矩母函数被 $e^{\lambda^2/8}$ 所界定，即标准差为 $\tfrac12$ 的高斯的矩母函数，而 $\tfrac12$ 是硬币取值范围的一半。Hoeffding 引理（Hoeffding's lemma）推广了这单独一步，表明*每一个*被限制在区间 $[a,b]$ 上的随机变量，都服从同样的界，只是用 $(b-a)/2$ 代替 $\tfrac12$。

### Hoeffding 引理与 Hoeffding 不等式（Hoeffding's Lemma and Hoeffding's Inequality）

测试集损失很少是一枚公平硬币。$8.3\%$ 的错误率表现得像一枚严重有偏的硬币，而截断损失取连续统上的值，而不只是 $0$ 与 $1$。我们希望公平硬币的指数界对*任何*有界随机变量都成立。给出这一点的引理是本节主要的技术步骤，其证明建立在关于方差的一个初等事实上。

**命题（有界变量的方差）。** *若 $Y$ 在 $[a,b]$ 上取值，则 $\textrm{Var}(Y)\leq(b-a)^2/4$，并且当 $Y$ 各以概率 $\tfrac12$ 取值 $a$ 与 $b$ 时等号成立。*

**证明。** 均值使期望平方偏差最小，因为对中心 $c$ 的每一种选择都有 $\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$。取 $c=(a+b)/2$，$[a,b]$ 的每一点都落在距中点 $(b-a)/2$ 之内，所以

$$
\textrm{Var}(Y)\leq\mathbb{E}\Bigl[\Bigl(Y-\frac{a+b}{2}\Bigr)^2\Bigr]
\leq\Bigl(\frac{b-a}{2}\Bigr)^2.
$$

当 $Y$ 把相等的质量放在两个端点 $a$ 与 $b$ 上时，两个不等式都变成等式。$\blacksquare$

$[0,1]$ 上的公平硬币正是这个极端情形，方差为 $\tfrac14$。有了这个方差界，我们就可以证明 Hoeffding 引理。

**命题（Hoeffding 引理）。** *设 $X$ 是满足 $\mathbb{E}[X]=0$、在 $[a,b]$ 上取值的随机变量。则对每一个 $\lambda\in\mathbb{R}$，*

$$
\mathbb{E}\bigl[e^{\lambda X}\bigr] \leq \exp\!\left(\frac{\lambda^2 (b-a)^2}{8}\right).
$$
:eqlabel:`eq_mdl-hoeffding-lemma`

**证明。** 我们要证明对数矩母函数 $\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ 增长得不比抛物线 $\lambda^2(b-a)^2/8$ 更快。因为 $X$ 有界，$\psi$ 处处有限且光滑，这允许我们在期望号下求导。在 $\lambda=0$ 处，我们有 $\psi(0)=\log 1=0$ 以及

$$
\psi'(\lambda) = \frac{\mathbb{E}[X e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]},
\qquad\textrm{so}\qquad
\psi'(0) = \mathbb{E}[X] = 0 .
$$

正如指数族（exponential family）的对数配分函数（log-partition function）（:numref:`sec_mdl-exponential-family`）那样，$\psi$ 的二阶导数是一个方差。通过用 $e^{\lambda x}$ 重新加权 $X$ 的分布并归一化，定义*倾斜*（tilted）分布 $q_\lambda$。在 $q_\lambda$ 下，$\psi'(\lambda)$ 是 $X$ 的均值，再求导一次得到

$$
\psi''(\lambda)
 = \frac{\mathbb{E}[X^2 e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]}
 - \left(\frac{\mathbb{E}[X e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]}\right)^{\!2}
 = \textrm{Var}_{q_\lambda}(X).
$$

关键在于，指数倾斜只重新加权各点；它从不把质量移出 $[a,b]$。因此我们的方差界对每一个 $\lambda$ 下的 $q_\lambda$ 都成立，给出 $\psi''(\lambda)\leq(b-a)^2/4$。带拉格朗日余项（Lagrange remainder）的泰勒定理（Taylor's theorem）现在完成证明：对某个介于 $0$ 与 $\lambda$ 之间的 $\xi$，

$$
\psi(\lambda)
 = \psi(0) + \lambda\,\psi'(0) + \frac{\lambda^2}{2}\,\psi''(\xi)
 \leq \frac{\lambda^2 (b-a)^2}{8},
$$

两边取指数即得 :eqref:`eq_mdl-hoeffding-lemma`。$\blacksquare$

用文字来说，任何有界、中心化的随机变量，其矩母函数都不大于标准差为 $(b-a)/2$ 的高斯的矩母函数。对一枚中心化硬币，$b-a=1$，所以该引理立刻恢复我们用泰勒级数证明过的界 $\cosh(\lambda/2)\leq e^{\lambda^2/8}$。有了这单独一块原料，我们对硬币的证明就可以原样搬到独立有界变量的任何平均上。

**命题（Hoeffding 不等式）。** *设 $X_1,\ldots,X_n$ 是满足 $X_i\in[a,b]$ 的独立随机变量，并令 $\bar X = \frac1n\sum_i X_i$。则对每一个 $t>0$，*

$$
P\bigl(|\bar X - \mathbb{E}[\bar X]| \geq t\bigr)
 \leq 2\exp\!\left(-\frac{2 n t^2}{(b-a)^2}\right).
$$
:eqlabel:`eq_mdl-hoeffding`

**证明。** 令 $Z_i = X_i - \mathbb{E}[X_i]$。每一个 $Z_i$ 均值为零，并落在长度为 $b-a$ 的区间内，所以 Hoeffding 引理适用于每一项。对任何 $\lambda>0$，Chernoff 方法 :eqref:`eq_mdl-chernoff` 与乘积法则给出

$$
\begin{aligned}
P(\bar X - \mathbb{E}[\bar X] \geq t)
 &= P\Bigl(\sum_i Z_i \geq nt\Bigr)
 \leq e^{-\lambda n t} \prod_{i=1}^n \mathbb{E}\bigl[e^{\lambda Z_i}\bigr] \\
 &\leq \exp\!\left(-\lambda n t + \frac{n\lambda^2 (b-a)^2}{8}\right).
\end{aligned}
$$

这就是我们为硬币最小化过的同一条抛物线，只是用 $(b-a)^2$ 代替 $1$。它的极小值出现在 $\lambda = 4t/(b-a)^2$，那里指数等于 $-2nt^2/(b-a)^2$。把同样的论证用到 $-Z_i$ 上，就把下尾界定为同一数量，再把两个尾部相加就产生因子 $2$。$\blacksquare$

于是，$n$ 个独立有界变量的样本均值偏离其期望 $t$ 的概率，随 $nt^2$ 指数衰减，其中 $t$ 以取值范围 $b-a$ 为单位来度量。注意这个界*不*要求什么：不要求高斯性，不要求方差估计，也不要求渐近极限。它只要求有界性与独立性，并且在每一个有限的 $n$ 上都成立。然而独立性是真正的要求：这个界不适用于马尔可夫链（Markov chain）的相关样本。

回头看证明，你会注意到我们其实从不需要所有区间具有相同长度。若独立的中心化变量满足 $Y_i\in[a_i,b_i]$，Hoeffding 引理各界的乘积就把 $n(b-a)^2$ 换成 $\sum_i(b_i-a_i)^2$，而同样的二次最小化给出

$$
P\Bigl(\Bigl|\sum_iY_i\Bigr|\geq s\Bigr)
\leq2\exp\Bigl(-\frac{2s^2}{\sum_i(b_i-a_i)^2}\Bigr).
$$
:eqlabel:`eq_mdl-hoeffding-unequal`

稍后当我们分析高维中的随机方向时，就会用上这个不等取值范围的版本。

让我们把 Hoeffding 不等式翻译成实用的测试集规模。对 $[0,1]$ 中的损失，我们有 $b-a=1$，所以一旦 $n\geq\log(2/\delta)/(2t^2)$，失败概率就至多为 $\delta$。要以失败概率 $\delta=0.05$ 把错误率估计到 $t=0.01$ 以内，我们需要 $n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$，即 $18{,}445$ 个测试样本。这就是 :numref:`chap_classification_generalization` 中引用的数字，大约是渐近高斯近似所建议的 $9{,}604$ 个样本的两倍。

等价地，令 :eqref:`eq_mdl-hoeffding` 的右边等于 $\delta$ 并对 $t$ 求解，就得到实践中使用的置信区间形式：以至少 $1-\delta$ 的概率，

$$
\bigl|\bar X - \mathbb{E}[\bar X]\bigr|
 \leq (b-a)\sqrt{\frac{\log(2/\delta)}{2n}} .
$$
:eqlabel:`eq_mdl-hoeffding-interval`

正如高斯区间 $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$ 那样，半宽以 $1/\sqrt n$ 的速率缩小，但它带有严格的有限样本保证。

回到我们那个在 $10{,}000$ 张图像上有 $830$ 次错误的分类器，在 $\delta=0.05$ 时，Hoeffding 给出 $\pm1.36\%$，而高斯区间是 $\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$。二者只在常数上不同：Hoeffding 用最坏情形值 $(b-a)/2=0.5$ 替换经验标准差 $\hat\sigma=0.28$，并用 $\sqrt{2\log(2/\delta)}=2.72$ 替换高斯分位数（quantile）$1.96$，使区间宽了 $2.5$ 倍。每当数据的实际散布远小于其取值范围时，Hoeffding 不可避免地保守；下面 Bernstein 不等式将填上这一缺口。

人们或许会问，Hoeffding 引理中的常数 $\tfrac18$ 能否再收紧。不能：一个在 $[a,b]$ 每个端点各放概率 $\tfrac12$ 的变量，在 $\lambda$ 的二阶上达到 $\tfrac18$（练习 :exref:`ex_mdl-concentration-generalization-random-signs`）。

### 数字中的公平硬币（The Fair Coin in Numbers）
:label:`subsec_mdl-tail-bounds-numerical`

让我们看看 Hoeffding 的界 $2e^{-2nt^2}$ 在 $t=0.1$ 时离公平硬币的精确尾部有多近。我们把二者连同它们的比值一起印出，并在对数尺度上把它们与切比雪夫的界一起对 $n$ 作图。

```{.python .input #mdl-concentration-generalization-the-tail-race-in-code}
print(f'{"n":>6} {"exact":>10} {"Hoeffding":>10} {"ratio":>8}')
for n in (10, 100, 1000, 5000):
    hoeffding = 2 * np.exp(-2 * n * t**2)
    print(f'{n:6d} {exact_tail(n, t):10.2e} {hoeffding:10.2e} '
          f'{hoeffding / exact_tail(n, t):8.1f}')

ns = np.arange(10, 701, 10)
d2l.plot(ns, [np.array([exact_tail(n, t) for n in ns]),
              0.25 / (ns * t**2), 2 * np.exp(-2 * ns * t**2)],
         'n', 'P(|p_hat - 1/2| >= 0.1)',
         legend=['exact', 'Chebyshev', 'Hoeffding'], yscale='log')
```

在 $n=10$ 时，两个界都超过 $1$，没有信息量。在 $n=100$ 时，切比雪夫的 $0.25$ 实际上比 Hoeffding 的 $0.27$ 略紧一点：在小样本量下，首项常数说了算，而切比雪夫受益于知道精确方差 $\tfrac14$。然而一旦 $n$ 增大，指数速率就完全接管。Hoeffding 在 $n=1{,}000$ 时保持在精确尾部的 $15$ 倍以内，在 $n=5{,}000$ 时保持在 $57$ 倍以内。

在对数图上，精确尾部与 Hoeffding 的界描出几乎平行的直线。Hoeffding 界的对数每次投掷下降 $2t^2=0.02$，而精确尾部每次投掷大约下降 $0.0201$。那个更陡的斜率，是概率为 $0.6$ 的有偏硬币与公平硬币之间的 KL 散度（Kullback–Leibler divergence）$D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$（:numref:`sec_mdl-divergences-distances`）。用伯努利（Bernoulli）变量的精确矩母函数来应用 Chernoff 方法，可以恢复这一精确速率（练习 :exref:`ex_mdl-concentration-generalization-chernoff-coins`）。

当然，当 $n$ 很小时，没有任何不等式能创造出并不存在的证据。回想本章引言里那枚在 $13$ 次投掷中正面朝上 $9$ 次的硬币，它偏离 $\tfrac12$ 的量为 $t=2.5/13$。Hoeffding 对这样一次偏离的界是 $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$，这什么也排除不了。即便精确的双侧二项概率也是 $0.27$：十三次投掷根本无法排除一枚公平硬币。

### 次高斯与次指数变量（Sub-Gaussian and Sub-Exponential Variables）

对我们那个 $8.3\%$ 分类器，Hoeffding 区间比高斯区间宽了 $2.5$ 倍，因为它只知道 $0/1$ 损失的取值范围，而忽略了它很小的方差。*Bernstein 不等式*（Bernstein's inequality）把二者都纳入。

**命题（Bernstein 不等式）。** *设 $X_1,\ldots,X_n$ 独立，满足 $\textrm{Var}(X_i)\leq\sigma^2$ 且 $|X_i-\mathbb{E}[X_i]|\leq M$。则对每一个 $t>0$，*

$$
P\bigl(|\bar X - \mathbb{E}[\bar X]| \geq t\bigr)
 \leq 2\exp\!\left(-\frac{n t^2}{2\bigl(\sigma^2 + M t/3\bigr)}\right).
$$
:eqlabel:`eq_mdl-bernstein`

证明仍然是 Chernoff 方法 :cite:`Boucheron.Lugosi.Massart.2013`，再配上一个同时跟踪方差与取值范围的矩母函数界（在练习 :exref:`ex_mdl-concentration-generalization-bernstein` 中完成）。看分母里的两种体制。当 $t$ 很小时，$\sigma^2$ 主导 $Mt/3$，界表现得像具有*真实*方差 $\sigma^2$ 的高斯尾。当 $t$ 很大时，线性项 $Mt/3$ 接管，尾部只随 $t$ 指数衰减，而不再像高斯那样随 $t^2$ 衰减。

把方差考虑进来，实践中能帮上多少？考虑一个在 $n=10{,}000$ 个测试样本上错误率为 $2\%$ 的分类器：每一个 $0/1$ 损失的方差是 $\sigma^2=0.02\cdot0.98$，而其中心化偏差满足 $M=1$。令 :eqref:`eq_mdl-bernstein` 的右边等于 $\delta$，得到关于 $t$ 的一个二次方程，即 $nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$。下面我们在 $\delta=0.05$ 下，对我们的 $8.3\%$ 与 $2\%$ 两种错误率求解这个二次方程，并与 Hoeffding 以及高斯区间并列，同时计算插入估计（plug-in estimate）（在方差中使用观测到的比率）以及一个完全有保证的版本，后者我们在输出之后立刻解释。

```{.python .input #mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables}
def half_widths(p, n, delta=0.05, z=1.96):
    """Hoeffding, Bernstein (plug-in, guaranteed), Gaussian half-widths."""
    L = np.log(2 / delta)
    hoeffding = np.sqrt(L / (2 * n))
    c = 2 * L / 3  # Bernstein with M = 1: n t^2 - c t - 2 L var = 0
    bernstein = lambda var: (c + np.sqrt(c**2 + 8 * n * L * var)) / (2 * n)
    plug_in = t = bernstein(p * (1 - p))
    for _ in range(20):  # true rate at most p + t: a fixed point in t
        t = bernstein((p + t) * (1 - p - t))
    return hoeffding, plug_in, t, z * np.sqrt(p * (1 - p) / n)
```

在 $8.3\%$ 与 $2.0\%$ 两种错误率下求值 `half_widths(p, 10000)`，比较四种方法得到的 $95\%$ 置信半宽：

```{.python .input #mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables-1}
for p in (0.083, 0.02):
    hoeffding, plug_in, bernstein, gauss = half_widths(p, 10000)
    print(f'error {p:.1%}: Hoeffding ±{hoeffding:.2%}, Bernstein '
          f'±{plug_in:.2%} (plug-in) ±{bernstein:.2%} (guaranteed), '
          f'Gaussian ±{gauss:.2%}')
```

在 $2\%$ 的错误率下，Bernstein 的插入半宽缩小到 $\pm0.39\%$，而 Hoeffding 是 $\pm1.36\%$：大约紧了三倍半，并且落在渐近高斯 $\pm0.27\%$ 的 $1.4$ 倍以内。在 $8.3\%$ 的错误率下，改进较小但仍然可观，把 $\pm1.36\%$ 收窄到 $\pm0.76\%$。

严格说来，那两个插入数字（$\pm0.39\%$ 与 $\pm0.76\%$）还不是真正的有限样本保证。代码把观测到的比率 $\hat p$ 代入了方差 $p(1-p)$，而 Bernstein 不等式要求对*真实*方差的一个上界，这正是我们针对高斯区间提出过的同一个插入异议。幸运的是，修补这一点并不昂贵。每当该界成立时，真实错误率至多为 $\hat p+t$，所以我们只需用最坏情形方差 $(\hat p+t)(1-\hat p-t)$ 求解同一个方程。迭代这个不动点（fixed-point）方程（正如该单元所做的）只把半宽略微推动一点，到达完全有保证的 $\pm0.43\%$ 与 $\pm0.79\%$。这给我们开篇问题一个锐利的回答：对那个在 $10{,}000$ 张图像上有 $830$ 次错误的分类器，其真实错误率以 $95\%$ 的置信度落在 $8.3\%$ 的大约 $0.8\%$ 之内。因为实用模型通常工作在百分之几的错误率上，考虑方差的界会带来真正的差别。

退一步看，Hoeffding 的证明只依赖加项的一个性质：它们的矩母函数被一个高斯的矩母函数所界定。给这一性质命名，使我们能把同一证明推广到无界随机变量，并澄清它究竟在何处不再有效。一个随机变量 $X$ 称为具有*方差代理*（variance proxy）$\sigma^2$ 的**次高斯**（sub-Gaussian），如果它的中心化矩母函数从不超出 $\mathcal N(0,\sigma^2)$ 的矩母函数：

$$
\mathbb{E}\bigl[e^{\lambda (X - \mathbb{E}[X])}\bigr] \leq \exp\!\left(\frac{\lambda^2\sigma^2}{2}\right)
\qquad\textrm{for all } \lambda\in\mathbb{R}.
$$
:eqlabel:`eq_mdl-subgaussian`

任何次高斯变量的尾部至少和高斯的尾部一样轻：用 $\lambda=t/\sigma^2$ 应用 Chernoff 方法，得到 $P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$。记住这里的 $\sigma^2$ 是一个*代理*，并不必然是真实方差。把 :eqref:`eq_mdl-subgaussian` 的两边比较到 $\lambda$ 的二阶，表明该代理从不小于 $\textrm{Var}(X)$，而且它可以大得多：一个错误率为 $2\%$ 的 $0/1$ 结果具有方差 $0.0196$，然而 Hoeffding 引理提供的代理是 $\tfrac14$，这正是 Hoeffding 区间如此之宽的原因。

三个标准族是次高斯的。高斯 $\mathcal N(\mu,\sigma^2)$ 具有代理 $\sigma^2$，并且以等式成立；由 Hoeffding 引理，$[a,b]$ 上的任何变量具有代理 $(b-a)^2/4$；而均匀随机符号 $\xi\in\{-1,+1\}$ 具有代理 $1$，因为由我们先前的级数比较，$\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$。最好的是，次高斯性在平均下得以保持：若 $X_1,\ldots,X_n$ 独立且具有代理 $\sigma^2$，乘积法则给 $\bar X$ 代理 $\sigma^2/n$，从而 $P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$。

然而，并非每一个行为良好的随机变量都是次高斯的，而我们接下来需要的那个量就不是。一个高斯向量的平方长度是标准高斯的平方之和，而对单个标准高斯 $x$，配方给出

$$
\mathbb{E}\bigl[e^{\lambda(x^2-1)}\bigr]=\frac{e^{-\lambda}}{\sqrt{1-2\lambda}}
\qquad\textrm{for }\lambda<\tfrac12,
$$

而对每一个 $\lambda\geq\tfrac12$，期望发散到无穷。因为矩母函数在 $\lambda=\tfrac12$ 处爆炸，:eqref:`eq_mdl-subgaussian` 对 $x^2$ 在任何方差代理下都不能成立：它的右尾像 $e^{-t/2}$ 那样衰减，对高斯界来说太慢了。

即便如此，一个高斯形状的矩母函数界*确实*在 $\lambda=0$ 附近的一个受限窗口上成立。我们说随机变量 $X$ 是具有参数 $(\nu,\alpha)$ 的**次指数**（sub-exponential），如果

$$
\mathbb{E}\bigl[e^{\lambda (X - \mathbb{E}[X])}\bigr] \leq \exp\!\left(\frac{\lambda^2\nu^2}{2}\right)
\qquad\textrm{for } |\lambda| \leq \frac{1}{\alpha}.
$$
:eqlabel:`eq_mdl-subexponential`

这里 $\nu^2$ 充当 $\lambda=0$ 附近的局部方差代理，而 $1/\alpha$ 设定容许窗口的半宽，限制 Chernoff 方法可以选择多大的 $\lambda$。在 :numref:`subsec_mdl-thin-shell` 里我们将看到 $x^2$ 是具有 $\nu=2$ 与 $\alpha=4$ 的次指数。当我们把 Chernoff 方法用到次指数变量的平均上时，优化自然在这个窗口的边界处分裂。初次阅读时可以跳过证明；下一小节只用到陈述。

**命题（次指数尾部界）。** *设 $X_1,\ldots,X_n$ 独立且为 $(\nu,\alpha)$-次指数。则对每一个 $t>0$，*

$$
P\bigl(|\bar X-\mathbb{E}[\bar X]|\geq t\bigr)
\leq2\exp\!\left(-\frac n2\min\Bigl(\frac{t^2}{\nu^2},\,\frac{t}{\alpha}\Bigr)\right).
$$
:eqlabel:`eq_mdl-subexponential-tail`

**证明。** 对任何 $0<\lambda\leq1/\alpha$，Chernoff 方法与乘积法则把 $P(\bar X-\mathbb{E}[\bar X]\geq t)$ 界定为 $\exp(-\lambda nt+n\lambda^2\nu^2/2)$。当 $t\leq\nu^2/\alpha$ 时，无约束极小化点 $\lambda=t/\nu^2$ 落在窗口内，并给出 $e^{-nt^2/(2\nu^2)}$。当 $t>\nu^2/\alpha$ 时，那个极小化点落在窗口之外，所以我们把 $\lambda$ 钳制到最大容许值 $\lambda=1/\alpha$。指数变成 $-nt/\alpha+n\nu^2/(2\alpha^2)$，因为 $\nu^2/\alpha<t$，它至多为 $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$。把两种体制合在一起，得到至多为 $-\tfrac n2\min(t^2/\nu^2,t/\alpha)$ 的指数。下尾用 $\lambda\in[-1/\alpha,0)$ 同样得出。$\blacksquare$

与次高斯平均的对比现在一清二楚。有界或次高斯变量的平均，在每一个尺度上都享有高斯型尾部 $e^{-ct^2}$。次指数平均在低于 $\nu^2/\alpha$ 的中等偏离上具有同样的高斯尾，然后在更远处过渡到更慢的指数尾 $e^{-nt/(2\alpha)}$。

## 高维中的概率（Probability in High Dimension）

到目前为止，我们的界保护的是单个样本平均。现在考虑 $\mathbb{R}^d$ 中一个具有 $d$ 个独立坐标的随机向量：它的平方长度以及它与其他向量的内积（inner product），都是对那 $d$ 个坐标的求和。因此集中不等式支配着高维空间的几何。如果你是从这里跳进来的，你只需要本节前半的两个结果：用于平方长度的次指数尾部界 :eqref:`eq_mdl-subexponential-tail`，以及用于内积的不等取值范围 Hoeffding 界 :eqref:`eq_mdl-hoeffding-unequal`。

### 薄壳（The Thin Shell）
:label:`subsec_mdl-thin-shell`

抽取一个标准高斯向量 $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$，它的坐标数与一张 $28\times28$ 图像一样多。它的概率密度（probability density）在原点最高。然而令人惊讶的是，$\mathbf x$ 落在距原点 $14$ 以内（其典型长度的一半）的概率大约是 $10^{-110}$，也就是 $784$ 个平方标准高斯之和至多为 $196$ 的机会。你在计算机上能抽出的任何样本，都不会包含靠近众数（mode）的点。相反，一次典型抽取的范数（norm）是 $28.0\pm0.7$。

解释是 $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ 是 $d$ 个独立项之和，每一项均值为 $1$，所以 $\|\mathbf x\|^2/d$ 不过是一个样本均值。因为 $x_i^2$ 无界，Hoeffding 不等式并不适用，但我们的次指数界干净地处理了它。

**命题（范数集中）。** *设 $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$。对每一个 $0<\varepsilon\leq 1$，*

$$
P\!\left(\Bigl|\frac{\|\mathbf x\|}{\sqrt d} - 1\Bigr| \geq \varepsilon\right)
 \leq 2\exp\!\left(-\frac{d\,\varepsilon^2}{8}\right).
$$
:eqlabel:`eq_mdl-norm-concentration`

**证明。** 论证分三个短步骤进行。首先，一次幂级数比较（练习 :exref:`ex_mdl-concentration-generalization-chi-square-tail`）表明，中心化平方的矩母函数 $e^{-\lambda}/\sqrt{1-2\lambda}$ 满足

$$
\mathbb{E}\bigl[e^{\lambda (x_i^2 - 1)}\bigr] \leq e^{2\lambda^2}
\qquad\textrm{for } |\lambda| \leq \tfrac14 .
$$
:eqlabel:`eq_mdl-chi2-mgf`

用 :eqref:`eq_mdl-subexponential` 的术语，$x_i^2$ 是具有 $\nu=2$ 与 $\alpha=4$ 的次指数。其次，以 $n=d$ 与 $t=\varepsilon$ 应用次指数尾部界 :eqref:`eq_mdl-subexponential-tail`，得到

$$
P\Bigl(\Bigl|\frac{\|\mathbf x\|^2}{d}-1\Bigr|\geq\varepsilon\Bigr)
\leq2\exp\Bigl(-\frac d2\min\Bigl(\frac{\varepsilon^2}{4},\frac{\varepsilon}{4}\Bigr)\Bigr)
=2e^{-d\varepsilon^2/8}
\qquad\textrm{for }\varepsilon\leq1.
$$

第三，我们从平方范数过渡到范数本身。令 $z=\|\mathbf x\|/\sqrt d\geq0$。每当 $|z-1|\geq\varepsilon$ 时，我们也有 $|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$，因为 $z+1\geq1$。于是范数的事件包含在平方范数的事件之中，并继承它的上界。$\blacksquare$

简言之，一个标准高斯向量的长度偏离 $\sqrt d$ 一个固定比例的概率，随维数 $d$ 指数衰减。注意限制 $\varepsilon\leq1$ 是给*平方*范数定界的附带产物，其在 $\varepsilon=1$ 之外的上尾只按 $e^{-d\varepsilon/8}$ 指数衰减（练习 :exref:`ex_mdl-concentration-generalization-chi-square-tail`）。范数本身在每一个尺度上都保持高斯尾：超过 $(1+\varepsilon)\sqrt d$ 迫使平方范数高于 $(1+2\varepsilon+\varepsilon^2)d$，其概率至多为 $e^{-d\min(s,s^2)/8}$，其中 $s=2\varepsilon+\varepsilon^2$；因为 $s\geq\varepsilon^2$ 且 $s^2\geq4\varepsilon^2$，这至多为 $e^{-d\varepsilon^2/8}$。

这个典型范数的壳有多厚？因为 $\mathbb{E}[x^4]=3$，每一个坐标平方有 $\textrm{Var}(x^2)=3-1=2$，给出 $\textrm{Var}(\|\mathbf x\|^2)=2d$。把平方根在 $d$ 附近线性化，得到 $\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$，所以 $\|\mathbf x\|$ 的标准差大约是 $\sqrt{2d}/(2\sqrt d)=1/\sqrt2
\approx0.71$，与维数无关。引人注目的是，$\mathbb{R}^d$ 中的标准高斯集中在半径为 $\sqrt d$ 的一个薄壳（thin shell）上，无论 $d$ 变得多大，其厚度都保持一阶。

为什么全部概率质量都坐落在离众数这么远的地方？联合密度 $(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ 仅通过半径 $r=\|\mathbf x\|$ 依赖于 $\mathbf x$，而半径为 $r$ 的球面表面积像 $r^{d-1}$ 那样增长。把密度乘以表面积，半径 $\|\mathbf x\|$ 的分布正比于 $r^{d-1}e^{-r^2/2}$。随着 $r$ 增长，体积因子 $r^{d-1}$ 爆炸，而密度 $e^{-r^2/2}$ 骤降；它们的乘积在 $(d-1)\log r-r^2/2$ 的导数为零处达到峰值，即在 $r=\sqrt{d-1}$。:numref:`fig_mdl-conc-shell` 的面板 (a) 在 $d=20$ 处说明体积与密度之间的这场竞争。

在范数为 $\sqrt d$ 的一个典型点处，逐点密度是原点处取值的 $e^{-d/2}$ 倍（当 $d=784$ 时是微小的 $10^{-170}$），然而半径 $\sqrt d$ 处的表面积如此之大，以至于几乎全部质量都住在那里。面板 (b) 显示从 $d=2$ 到 $d=512$ 时 $\|\mathbf x\|$ 的精确密度：峰值像 $\sqrt d$ 那样向外行进，而它们的宽度钉在 $1/\sqrt2$ 附近。

![薄壳。(a) 在 $d=20$ 时，高斯密度 $e^{-r^2/2}$ 随半径 $r$ 下降，半径 $r$ 处壳的体积 $r^{d-1}$ 增长，而它们的乘积，即 $\|\mathbf{x}\|$ 的密度，在 $\sqrt{d-1}$ 处达到峰值，远离密度最大的原点；每条曲线都缩放到最大值为 $1$。(b) $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ 且 $d=2,8,32,128,512$ 时 $\|\mathbf{x}\|$ 的精确密度。中心像 $\sqrt{d}$ 那样向外移动；宽度保持在 $1/\sqrt{2}$ 附近。](../img/mdl-prob-conc-shell.svg)
:label:`fig_mdl-conc-shell`

注意我们的界捕捉到了随 $d$ 的指数缩放，尽管没有捕捉到精确的数值。在 $d=784$ 时范数低于 $14$ 对应于 $\varepsilon=\tfrac12$，对此 :eqref:`eq_mdl-norm-concentration` 给出 $2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$，而精确值是 $10^{-110}$。分母中的常数 $8$ 是松的，但定性结论——随 $d$ 指数衰减——正中目标。

### 随机方向的近正交性（Near-Orthogonality of Random Directions）

在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 里，我们看到一个固定单位向量与 $\mathbb{R}^d$ 中一个随机方向之间夹角的余弦，具有方差 $1/d$。配上切比雪夫不等式，那给出一个 $1/(d\varepsilon^2)$ 阶的弱尾。集中把它锐化到指数尾，进而让我们能够计数有多少个随机方向可以同时近正交。

随机符号向量给出最干净的计算。固定任意单位向量 $\mathbf u$，并抽取独立的均匀符号 $x_i\in\{-1,+1\}$。内积 $\langle\mathbf x,\mathbf u\rangle$ 的每一项 $u_ix_i$ 均值为零，并落在 $[-|u_i|,|u_i|]$ 中，这是长度为 $2|u_i|$ 的区间。把这些取值范围代入我们的不等取值范围 Hoeffding 界 :eqref:`eq_mdl-hoeffding-unequal`，分母变成 $4\sum_i u_i^2=4$，留下

$$
P\bigl(|\langle\mathbf x,\mathbf u\rangle| \geq s\bigr)
 \leq 2 e^{-s^2/2}.
$$
:eqlabel:`eq_mdl-inner-product-tail`

一个随机符号向量与任何固定单位向量的内积，以高斯尾保持一阶，因为 $\pm|u_i|$ 的贡献大体上相互抵消。与此同时，$\mathbf x$ 的范数是 $\sqrt d$。令 $s=\varepsilon\sqrt d$ 立刻给出 $P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$。对标准高斯向量 $\mathbf x$，同样的行为成立：对每一个单位向量 $\mathbf u$，内积 $\langle\mathbf x,\mathbf u\rangle$ 本身就是标准高斯，所以它服从完全相同的尾部 $2e^{-s^2/2}$，而薄壳使 $\|\mathbf x\|$ 保持在 $\sqrt d$ 的百分之几以内。

有了指数尾，我们可以用一件额外的工具同时控制*许多*对：*联合界*（union bound），它说若干事件中至少一个发生的概率，至多是它们各自概率之和，无论这些事件是否独立。取 $m$ 个独立的随机符号向量。它们形成 $m(m-1)/2<m^2/2$ 个不同的对，而任何单独一对以至多 $2e^{-d\varepsilon^2/2}$ 的概率具有 $|\cos|\geq\varepsilon$。由联合界，*任何*一对超过 $\varepsilon$ 的概率至多为 $m^2e^{-d\varepsilon^2/2}$。因此，每当 $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$ 时，以至少 $1-\delta$ 的概率，所有成对余弦都保持在 $\varepsilon$ 以下。在高维中，你可以把*指数多个*近正交向量装进 $\mathbb{R}^d$。

让我们代入 $d=784$ 与 $\delta=0.05$。即便这个松的界也保证大约 $570$ 个方向，所有成对 $|\cos|<0.2$，以及大约 $10^7$ 个方向，所有成对 $|\cos|<0.3$。而且那些是对所有对的最坏情形保证；单独一个典型对的 $|\cos|$ 要小得多，大约 $\sqrt{2/(\pi d)}\approx0.028$，即标准差为 $1/\sqrt d$ 的高斯的平均绝对值。

当然，学到的神经网络嵌入并不是独立的随机向量，而这恰恰是这一计算有用的原因。在 $d=784$ 时，$0.3$ 的余弦相似度（cosine similarity）比独立随机方向所产生的高出八个多标准差（$1/\sqrt{784}=0.036$）。因此随机方向充当零模型（null model），用来度量训练后嵌入中真正的几何结构。

### 数字中的薄壳（The Thin Shell in Numbers）
:label:`subsec_mdl-measuring-shell`

因为我们的理论界具有松的常数，让我们直接测量真实数字。我们的切线论证预言，$\|\mathbf x\|$ 的标准差在每一个维数 $d$ 上都保持在 $1/\sqrt2\approx0.71$ 附近，而高斯近似预言平均 $|\cos|$ 为 $\sqrt{2/(\pi d)}$。下面我们在 $d=2,20,200,2000$ 处抽取 $10{,}000$ 对标准高斯向量来检验这两个预言；注意有一行不会吻合。

```{.python .input #mdl-distributions-multivariate-gaussian-1}
for d in (2, 20, 200, 2000):
    x, y = rng.standard_normal((2, 10000, d))
    nx = np.linalg.norm(x, axis=1)
    cos = (x * y).sum(1) / (nx * np.linalg.norm(y, axis=1))
    print(f'd = {d:4d}: mean ||x||/sqrt(d) = {(nx / np.sqrt(d)).mean():.3f}, '
          f'sd ||x|| = {nx.std():.2f}, mean |cos| = {np.abs(cos).mean():.4f}'
          f' vs {np.sqrt(2 / (np.pi * d)):.4f}')
```

如所预言，范数的标准差在 $d=2$ 时坐落在 $0.65$ 附近，此后稳定在 $0.7$ 左右，即便范数本身从大约 $1.3$ 爬升到 $45$。与渐近公式不相符的那一行是 $d=2$，那里平均 $|\cos|$ 大约是 $0.64$：在平面上，两个各向同性（isotropic）向量之间的角是均匀的，给出 $\mathbb{E}|\cos\theta|=2/\pi$，而 $\sqrt{2/(\pi d)}$ 是一个高维近似。从 $d=20$ 起，测得的值（大约 $0.18$、$0.057$ 与 $0.018$）与公式相符到百分之几以内。

两个后续问题使几何更加生动。第一，有多大比例的概率质量落在典型范数的 $10\%$ 以内，即壳 $(1\pm0.1)\sqrt d$ 之内？第二，欧氏距离是否仍能把附近的点与远处的点分开？为了度量分离，我们计算一个查询点的*对比度*（contrast），即它到 $200$ 个随机点的距离上的 $(d_{\max}-d_{\min})/d_{\min}$，并报告 $100$ 次查询上的中位对比度。

```{.python .input #mdl-concentration-generalization-measuring-the-shell}
eps = 0.1
for d in (2, 20, 200, 2000):
    x = rng.standard_normal((10000, d))
    ratio = np.linalg.norm(x, axis=1) / np.sqrt(d)
    shell = np.mean(np.abs(ratio - 1) <= eps)          # mass in the 10% shell
    query, points = x[:100], x[100:300]                # 100 queries, 200 points
    dist = np.linalg.norm(query[:, None] - points[None], axis=2)  # (100, 200)
    contrast = (dist.max(1) - dist.min(1)) / dist.min(1)
    print(f'd = {d:4d}: mass in (1 ± 0.1) sqrt(d) = {shell:6.1%}, '
          f'median contrast = {np.median(contrast):.3f}')
```

在 $d=2$ 时，$10\%$ 的壳只捕获大约 $15\%$ 的质量；到 $d=20$ 时它捕获大约 $47\%$，到 $d=200$ 时大约 $95\%$。那个 $95\%$ 与我们的切线估计相符：在 $d=200$ 时，比值 $\|\mathbf x\|/\sqrt d$ 的标准差是 $1/\sqrt{2d}=0.05$，所以 $\pm0.1$ 在均值两侧各跨越两个标准差。到 $d=2000$ 时，全部 $10{,}000$ 次抽取都落在壳内。与此同时，中位距离对比度从 $d=2$ 时的大约 $30$（各次运行之间在大约 $25$ 到 $40$ 之间波动）坍缩到大约 $1.2$、$0.27$，最后到 $0.08$。在 $d=2000$ 时，对一个典型查询，$200$ 个随机点中最远的那个，比最近的那个远不到 $10\%$。

### 对深度学习的后果（Consequences for Deep Learning）
:label:`subsec_mdl-concentration-dl`

深度学习中的三种标准做法，直接建立在这一高维几何之上。

**初始化。** LeCun 初始化（LeCun initialization） :cite:`LeCun.Bottou.Orr.ea.1998` 以方差 $1/d$ 独立抽取一个 $d\times d$ 权重矩阵的各项，而 He 初始化（He initialization） :cite:`He.Zhang.Ren.ea.2015` 对修正线性单元（rectified linear unit, ReLU）网络使用方差 $2/d$（:numref:`sec_numerical_stability`）。这些尺度的经典推导，是在权重的所有随机抽取上取期望：在 LeCun 的尺度下，每一个预激活（pre-activation）$\langle\mathbf w,\mathbf x\rangle$ 具有方差 $\|\mathbf x\|^2/d$，对具有单位方差坐标的输入，范数集中使它保持接近 $1$。然而实践中，我们初始化并训练的是*单个*网络，而不是对无穷多个网络的平均。集中告诉我们，那个期望何时真正描述我们的那一次抽取。

对一个宽度为 $d$、经 He 初始化的单个 ReLU 层，平方激活范数之比 $\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ 具有均值 $1$ 与方差 $5/d$（练习 :exref:`ex_mdl-concentration-generalization-depth-norms`），所以一层把平方范数扰动大约 $\sqrt{5/d}$，在 $d=512$ 时大约 $10\%$。跨 $K$ 层，这些乘性涨落在对数尺度上相加，给 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 大约 $5K/d$ 的方差。因此期望方差启发式只在 $K\ll d$ 时描述一个典型网络。在 $K=50$ 与 $d=512$ 时，对数方差达到大约 $0.5$，意味着一个典型初始化网络的平方范数已经在任一方向上偏了两倍。

**距离与最近邻。** 对两次独立的标准高斯抽取，差满足 $\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$，所以范数集中直接适用于 $(\mathbf x-\mathbf y)/\sqrt2$：每一个成对距离都落在 $(1\pm\varepsilon)\sqrt{2d}$ 中，例外概率为 $2e^{-d\varepsilon^2/8}$。应用我们用于方向的同一个联合界，一旦 $d\geq(8/\varepsilon^2)\log(n^2/\delta)$，$n$ 个点之间的*所有*成对距离就同时落在那条窄带之内；这一阈值只随 $n$ 对数增长。当每一个距离都几乎相同时，最近邻与最远邻只相差一个很小的相对差距，正如我们的对比度实验所示。真实的学到嵌入之所以仍保留有意义的距离对比度，只是因为真实数据靠近一个维数低得多的结构。另一方面，同一计算给出一件有力的工具：一旦 $k$ 为 $\log n$ 阶，降到 $k$ 维的随机投影（random projection）就保持 $n$ 个点之间的所有成对距离，无论环境维数（ambient dimension）如何（练习 :exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`）。

**潜码。** 在潜码（latent code）$\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ 上训练的生成式解码器（generative decoder），几乎只看到范数接近 $\sqrt d$ 的输入。先验均值（范数 $0$）以及连接两个独立码的直线弦的中点（范数接近 $\sqrt{d/2}$），都深深落在解码器从未训练过的空内部。因此，实践者通常沿球面弧而不是直线在潜码之间插值，如 :numref:`fig_mdl-conc-slerp-vs-lerp` 所示（练习 :exref:`ex_mdl-concentration-generalization-latent-interpolation`）。

![在潜码 $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ 之间插值的两种方式。(a) 两个码都位于半径 $\sqrt d$ 的薄壳中（阴影）并且近正交。直线弦（lerp）切过内部，其中点范数约为 $\sqrt{d/2}$；球面弧（slerp）留在壳中。(b) 在 $d=512$ 时，对一个随机对，沿每条路径的范数除以 $\sqrt d$。](../img/mdl-prob-conc-slerp-vs-lerp.svg)
:label:`fig_mdl-conc-slerp-vs-lerp`

还剩一个关键限制。本节的每一个界都保护一个在数据被抽取*之前*就固定的单一量。相比之下，学习算法检查数据，并在事后从许多候选中挑出最好的模型，而许多公平硬币中最好的那一枚总会看起来有偏。在 :numref:`sec_mdl-generalization-bounds` 里，我们说明如何扩展集中不等式，以计入那次选择。

## 小结

$n$ 个独立项的平均，在有限样本量 $n$ 上可以偏离其期望多远？切比雪夫不等式给出只像 $1/n$ 那样衰减的尾部概率，当我们需要一个几乎从不失败的保证时，这太慢了。Chernoff 方法把马尔可夫不等式用到 $e^{\lambda X}$ 上，把独立和的矩母函数变成乘积，然后对 $\lambda$ 优化。与 Hoeffding 引理结合，这对 $[0,1]$ 中的损失给出指数尾 $2e^{-2nt^2}$，以及半宽为 $\sqrt{\log(2/\delta)/(2n)}$ 的有限样本置信区间；每当方差相对取值范围很小时，Bernstein 不等式会大幅收紧这一区间。把同样的想法用到随机向量的 $d$ 个坐标上，表明标准高斯集中在半径为 $\sqrt d$、厚度约为 $1/\sqrt2$ 的薄壳上，并且指数多个随机方向两两近正交。合在一起，这些结果告诉我们如何确定测试集规模、初始化启发式何时对单个训练好的网络成立，以及如何评判高维嵌入中的余弦相似度与距离。

## 练习

1. **次高斯随机符号。** 一个随机符号 $\xi$ 各以概率 $\tfrac12$ 取值 $-1$ 与 $+1$，从而 $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$。
    1. 用 Chernoff 方法 :eqref:`eq_mdl-chernoff` 得出结论：$n$ 个独立随机符号的平均 $\bar\xi$ 满足 $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$。
    1. 取 $[a,b]=[-1,1]$ 的 Hoeffding 引理 :eqref:`eq_mdl-hoeffding-lemma` 也给出 $\xi$ 的一个方差代理。把它与界 $\cosh\lambda\leq e^{\lambda^2/2}$ 相比较。在 $\lambda=0$ 附近展开 $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$，并解释为什么对所有有界变量，没有任何小于 $\tfrac18$ 的常数可以替换 :eqref:`eq_mdl-hoeffding-lemma` 中的 $\tfrac18$。
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

1. **潜插值。** 一个生成式模型解码潜码 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$，其中 $d=512$。令 $\mathbf z_1,\mathbf z_2$ 为两个独立的码，并令 $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$（$\gamma\in[0,1]$）为它们的线性插值。
    1. 求 $\mathbf z(\gamma)$ 的分布以及 $\|\mathbf z(\gamma)\|$ 的近似值。范数在哪个 $\gamma$ 处最小？
    1. 用 :eqref:`eq_mdl-norm-concentration` 界定中点 $\mathbf z(\tfrac12)$ 的范数至少为 $0.9\sqrt d$ 的概率，也就是到达典型码所在的壳 $(1\pm 0.1)\sqrt d$。然后计算精确概率，对自由度为 $512$ 的卡方（chi-square）变量，它是 $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$（`scipy.stats.chi2.sf`）。该界松了多少个数量级？
    1. 球面插值（spherical interpolation） :cite:`White.2016` 用弧替换弦

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       其中 $\theta$ 是 $\mathbf z_1$ 与 $\mathbf z_2$ 之间的角。证明当 $\|\mathbf z_1\|=\|\mathbf z_2\|=r$ 时，对所有 $\gamma$ 都有 $\|\tilde{\mathbf z}(\gamma)\|=r$。对 $d=512$，$\theta$ 近似取什么值，为什么？
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

1. [code] **硬币的 Chernoff 界。** ● 令 $\hat p$ 为偏倚 $p$ 的硬币 $n$ 次独立投掷中正面的比例，并令 $a>p$。
    1. 把 Chernoff 方法 :eqref:`eq_mdl-chernoff` 用到 $n\hat p$ 上，其矩母函数是 $(1-p+pe^\lambda)^n$。对 $\lambda$ 优化，并证明 $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$，其中 $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$。
    1. 通过考察关于 $a$ 的二阶导数，证明 $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$，从而 (a) 的界从不弱于 Hoeffding 界的一侧。对 $p=\tfrac12$ 与 $a=0.6$ 求值两个指数。
    1. 把双侧界 $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ 作为一列加到 :numref:`subsec_mdl-tail-bounds-numerical` 的表中，对 $n\in\{10,100,1000,5000\}$。精确尾部与这个界的比值仍随 $n$ 下降。它如何随 $n$ 缩放，这一缩放对 Chernoff 方法丢掉的那个因子说明了什么？
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

1. **卡方尾。** ● :eqref:`eq_mdl-norm-concentration` 的证明建立在对 $x\sim\mathcal N(0,1)$ 的 $x^2-1$ 的界 :eqref:`eq_mdl-chi2-mgf` 之上，而证明陈述了它却没有推导。
    1. 通过对高斯积分配方，证明对 $\lambda<\tfrac12$ 有 $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$。
    1. 把 $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ 展开成关于 $2\lambda$ 的幂级数，并证明 :eqref:`eq_mdl-chi2-mgf`。该级数从二次项开始。
    1. :eqref:`eq_mdl-norm-concentration` 的证明取 $\lambda=\varepsilon/4$，这只对 $\varepsilon\leq 1$ 容许。对 $\varepsilon>1$，令 $\lambda=\tfrac14$ 并界定 $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$。结果随 $\varepsilon$ 是像 $e^{-c\varepsilon^2}$ 那样衰减，还是像 $e^{-c\varepsilon}$ 那样衰减，它属于 :eqref:`eq_mdl-subexponential-tail` 的哪一种体制？
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

1. [code] **穿过深度的激活范数。** ● 考虑一个宽度为 $d$、深度为 $K$、没有偏置（bias）的 ReLU 网络，$\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$，其权重是从 $\mathcal N(0,2/d)$ 独立抽取的（He 初始化，:numref:`sec_numerical_stability`）。令 $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$。这类范数如何随深度与宽度涨落，由 :citet:`Hanin.Nica.2020` 分析过。
    1. 证明，给定 $\mathbf h_{k-1}\ne\mathbf 0$，无论 $\mathbf h_{k-1}$ 的方向如何，比值 $\rho_k$ 都与 $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ 同分布，其中 $g_j\sim\mathcal N(0,1)$ 独立。利用 $\mathbb{E}[g^2]=1$ 与 $\mathbb{E}[g^4]=3$，得出 $\mathbb{E}[\rho_k]=1$ 与 $\textrm{Var}(\rho_k)=5/d$。
    1. 把 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 写成 $K$ 个独立项之和（每层 $\rho_k=0$ 的概率为 $2^{-d}$；忽略它）。把 $\log\rho$ 在 $1$ 附近展开到二阶，并用 $K/d$ 预言这个和的均值与方差。
    1. 对每个宽度 $d\in\{32,128\}$ 与深度 $K\in\{1,10,50\}$，模拟 $1{,}000$ 个网络，每个都带一个新的标准高斯输入。把 $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ 的均值与方差同 (b) 比较，并报告比值 $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$ 本身的均值与中位数。:numref:`sec_numerical_stability` 的方差计算给出在每一个深度上都有 $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$。在 $K=50$ 与 $d=32$ 处把运行重复若干次。为什么 $1{,}000$ 个网络上的样本均值会在 $1$ 附近散布得这么宽？为什么期望在那里并不描述一个典型网络？
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

1. [code] **随机投影保持距离。** ● 令 $\mathbf A\in\mathbb{R}^{k\times d}$ 具有独立的 $\mathcal N(0,1/k)$ 各项。
    1. 证明对固定的 $\mathbf v\neq\mathbf 0$，比值 $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ 具有 $\|\mathbf g\|^2/k$ 的分布，其中 $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$，从而由 :eqref:`eq_mdl-norm-concentration` 有 $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$。提示：旋转使 $\mathbf v$ 沿第一轴。
    1. 对 $n$ 个点，把 (a) 用到 $n(n-1)/2$ 个差以及一个联合界上。证明一旦 $k\geq(8/\varepsilon^2)\log(n^2/\delta)$，所有成对距离都以至少 $1-\delta$ 的概率保持在因子 $1\pm\varepsilon$ 之内；这个界不依赖 $d$。这就是 Johnson–Lindenstrauss 引理（Johnson–Lindenstrauss lemma）。对 $n=1{,}000$、$\varepsilon=0.3$ 与 $\delta=0.05$ 求值它。
    1. 在 $d=2{,}000$ 中的 $1{,}000$ 个标准高斯点上验证它。投影到 $k\in\{50,200,800\}$，并报告所有对上的最大畸变（distortion）$|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$，连同典型涨落 $1/\sqrt{2k}$。从格拉姆矩阵（Gram matrix）计算成对距离，$\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$，不要广播一个 $1{,}000\times1{,}000\times2{,}000$ 的数组。从对的数目解释这两个数之间的比值。已经在 $k=200$ 时，最大畸变就低于 $\varepsilon=0.3$，而 (b) 要求一个大得多的 $k$。界的哪一部分是松的：常数 $8$ 还是 $\log n$？
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

1. **Bernstein 不等式。** ● 设 $X$ 中心化，满足 $|X|\leq M$ 且 $\textrm{Var}(X)=\sigma^2$。
    1. 证明对 $k\geq2$ 有 $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$，从而对 $\lambda>0$ 有 $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$。
    1. 通过把 $u^k/k!$ 与 $(u^2/2)(u/3)^{k-2}$ 相比较，也就是利用 $k!\geq2\cdot3^{k-2}$，证明对 $0\leq u<3$ 有 $e^u-1-u\leq u^2/(2(1-u/3))$。用 $1+y\leq e^y$ 得出结论：对 $0<\lambda<3/M$ 有 $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$。
    1. 把 Chernoff 方法用到 $n$ 个这样的变量的平均上，取 $\lambda=t/c$，其中 $c=\sigma^2+Mt/3$。检查 $\lambda<3/M$ 以及 $1-\lambda M/3=\sigma^2/c$，并得出结论：指数恰好是 $-nt^2/(2c)$，这就证明了 :eqref:`eq_mdl-bernstein`。
    1. 证明 (b) 使 $X$ 在 :eqref:`eq_mdl-subexponential` 的意义下成为次指数，其中 $\nu^2=2\sigma^2$ 且 $\alpha=2M/3$。
    1. 取 $n=10{,}000$ 与 $\delta=0.05$，证明在 $0/1$ 结果的最坏情形方差 $\sigma^2=\tfrac14$ 处，Bernstein 的界弱于 Hoeffding 的界。它在哪个方差以下胜出，那对应于哪些错误率？
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

[讨论](https://d2l.discourse.group/t/36834)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.9]{.kicker}

集中不等式与高维测度（Concentration Inequalities and High-Dimensional Measure）<br>**Chernoff 方法 · Hoeffding 与 Bernstein 界 · 次高斯与次指数尾 · 高斯薄壳 · 近正交**
:::
:::

::: {.slide title="10,000 张图像中的 830 次错误：我们能信任这个平均吗？（830 Errors in 10,000 Images: Can We Trust the Average?）"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **渐近中心极限定理（central limit theorem, CLT）（$95\%$ 时 $\pm 0.54\%$）：** 窄，但只在 $n \to \infty$ 时精确，并且依赖插入的 $\hat{\sigma}$。
- **切比雪夫的多项式尾（$\sigma^2 / nt^2 \le \delta$）：** 在 $\delta = 0.05$ 时给出 $\pm 2.24\%$，并在 $\delta = 10^{-6}$ 时爆炸到无用的 **$\pm 500\%$**。
- **指数集中（Hoeffding 与 Bernstein）：** 在 $\delta = 0.05$ 时认证 **$\pm 1.36\%$**，在 $\delta = 10^{-6}$ 时认证 **$\pm 2.69\%$**（被考虑方差的 Bernstein 收紧到 **$\pm 0.79\%$** 与 **$\pm 1.66\%$**）。
:::

::: {.col .fig .big}
@fig:ch36-prob-three-intervals
:::
:::
:::

::: {.slide title="为什么切比雪夫的多项式尾不够（Why Chebyshev's Polynomial Tail Falls Short）"}
[多项式衰减与指数衰减]{.kicker}

把马尔可夫不等式用到平方偏差 $(\bar{X} - \mu)^2$ 上，得到切比雪夫不等式 $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$，它只像 $1/n$ 那样衰减。把切比雪夫的 $25/n$ 与 $n$ 次公平硬币投掷的精确二项尾 $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ 相比较，暴露出缺口：

@!mdl-concentration-generalization-chebyshev-s-rate-2

- **在 $n = 1{,}000$ 时松了八个数量级：** 精确尾部是 $2.7 \times 10^{-10}$，而切比雪夫允许 $2.5 \times 10^{-2}$；到 $n = 5{,}000$ 时，缺口达到 $42$ 个数量级。
- **为什么两个矩不够：** 切比雪夫对离散的三点分布是紧的；要胜过 $1/n$，需要通过矩母函数同时驾驭*所有*高阶矩。
:::

::: {.slide title="Chernoff 方法：指数控制函数（The Chernoff Method: Exponential Majorants）"}
[同时驾驭所有的矩]{.kicker}

::: {.cols .vc}
::: {.col}
- **控制阶跃指示变量：** 任何非负函数 $g(x) \ge \mathbf{1}\{x \ge t\}$ 都满足 $P(X \ge t) \le \mathbb{E}[g(X)]$。马尔可夫用 $x/t$，切比雪夫用 $(x/t)^2$，而 Chernoff 对 $\lambda > 0$ 用 $e^{\lambda(x-t)}$：
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$
- **独立和分解成乘积：** 对独立的 $X_1, \dots, X_n$ 且 $S = \sum_{i=1}^n X_i$，$\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$，把指数变成 $n$ 项之和。
:::

::: {.col .fig}
@fig:mdl-prob-conc-majorants
:::
:::
:::

::: {.slide title="完整推导：公平硬币的指数尾（Worked Derivation: The Fair Coin Exponential Tail）"}
[中心化硬币投掷上的 Chernoff]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(\lvert\hat{p} - \tfrac{1}{2}\rvert \ge t\bigr) \le 2\,e^{-2nt^2}$$

- **1. 单次投掷的矩母函数界：** 对 $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$，$\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$，因为 $(2k)! \ge 2^k k!$。
- **2. 分解并优化：** 对 $\sum_{i=1}^n Z_i \ge nt$ 应用 Chernoff，得到 $\exp(-\lambda nt + n\lambda^2/8)$，在顶点 $\lambda^* = 4t$ 处最小化，给出 $e^{-2nt^2}$。
:::

::: {.col .fig}
@fig:ch36-prob-fair-coin-mgf
:::
:::
:::

::: {.slide title="一般有界变量的 Hoeffding 引理（Hoeffding's Lemma for General Bounded Variables）"}
[给累积量母函数定界]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[e^{\lambda X}\bigr] \le \exp\!\left(\frac{\lambda^2(b-a)^2}{8}\right) \quad \text{for } X \in [a, b],\ \mathbb{E}[X] = 0$$

- **$[a, b]$ 上的最大方差：** $[a, b]$ 上的任何分布都满足 $\operatorname{Var}(Y) \le (b-a)^2/4$。
- **倾斜曲率界：** 对数矩母函数 $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ 有 $\psi(0) = \psi'(0) = 0$，以及二阶导数 $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$，所以泰勒定理给出 $\psi(\lambda) \le \lambda^2(b-a)^2/8$。
:::

::: {.col .fig}
@fig:ch36-prob-hoeffding-tilting
:::
:::
:::

::: {.slide title="有界独立和的 Hoeffding 不等式（Hoeffding's Inequality for Bounded Independent Sums）"}
[有限样本尾部保证]{.kicker}

把 Chernoff 方法与 Hoeffding 引理用到独立随机变量 $X_1, \dots, X_n \in [a, b]$ 上，并在 $\lambda^* = \frac{4t}{(b-a)^2}$ 处最小化 $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$，就建立 **Hoeffding 不等式**：

$$P\bigl(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t\bigr) \le 2\exp\!\left(-\frac{2nt^2}{(b-a)^2}\right)$$

- **除有界性与独立性之外零分布假设：** 在每一个有限样本量 $n$ 上都成立，无需知道真实方差，也无需援引中心极限定理。
- **不等取值范围的推广：** 当独立的中心化变量满足 $Y_i \in [a_i, b_i]$ 时，各个矩母函数界相乘，把 $n(b-a)^2$ 换成 $\sum_{i=1}^n (b_i - a_i)^2$：
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$
:::

::: {.slide title="用 Hoeffding 置信区间确定测试集规模（Sizing a Test Set with Hoeffding's Confidence Interval）"}
[评估的样本复杂度]{.kicker}

令失败概率 $2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$，并对半宽 $t$ 或样本量 $n$ 求解，就以至少 $1 - \delta$ 的概率给出严格的有限样本保证：

$$\bigl\lvert\bar{X} - \mathbb{E}[\bar{X}]\bigr\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}, \qquad n \ge \frac{(b-a)^2\log(2/\delta)}{2t^2}$$

- **基准测试集规模（$[a,b] = [0,1]$）：** 要以 $95\%$ 置信度（$\delta = 0.05$）认证错误率落在 $t = \pm 0.01$（$1\%$）以内，需要 $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ 个测试样本（大约是渐近高斯数字 $9{,}604$ 的两倍）。
- **极端置信的对数代价：** 把可靠性从 $\delta = 0.05$ 提高到 $\delta = 10^{-6}$，使 $\log(2/\delta)$ 增大不到 $4\times$（$n = 72{,}544$ 个样本），而切比雪夫的 $1/\delta$ 缩放会要求 $2.5 \times 10^9$ 个样本。
:::

::: {.slide title="代码中的尾部竞赛：精确二项对 Hoeffding（The Tail Race in Code: Exact Binomial vs. Hoeffding）"}
[经验验证]{.kicker}

::: {.cols .vc}
::: {.col}
- **平行的指数衰减：** 在对数轴上，Hoeffding 的界 $2e^{-2nt^2}$ 与精确二项尾描出几乎平行的直线。
- **每次投掷的衰减率：** Hoeffding 每次投掷下降 $2t^2 = 0.0200$ 奈特（nat），与精确的 Cramér–Chernoff KL 速率 $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ 奈特每次投掷相符到 $1\%$ 以内。
- **小 $n$ 体制（$n \le 13$）：** 对 $13$ 次投掷中 $9$ 次正面（$t = 2.5/13$），Hoeffding 给出 $0.77$，精确尾部是 $0.27$——没有任何不等式能从 $13$ 次投掷中制造出证据。
:::

::: {.col .fig}
@!mdl-concentration-generalization-the-tail-race-in-code
:::
:::
:::

::: {.slide title="次高斯随机变量与方差代理（Sub-Gaussian Random Variables and Variance Proxies）"}
[推广到有界支撑之外]{.kicker}

Hoeffding 的证明只要求中心化矩母函数被一个高斯矩母函数所界定。一个随机变量 $X$ 称为具有*方差代理* $\sigma^2$ 的**次高斯**，如果：

$$\mathbb{E}\bigl[e^{\lambda(X - \mathbb{E}[X])}\bigr] \le \exp\!\left(\frac{\lambda^2 \sigma^2}{2}\right) \qquad \text{for all } \lambda \in \mathbb{R}$$

- **典型的次高斯族：** (1) $\mathcal{N}(\mu, \sigma^2)$ 具有代理 $\sigma^2$，并且以等式成立；(2) 由 Hoeffding 引理，任何有界变量 $X \in [a,b]$ 具有代理 $\sigma^2 = (b-a)^2/4$；(3) 一个 Rademacher 符号（Rademacher sign）$\xi \in \{-1, +1\}$ 具有代理 $\sigma^2 = 1$。
- **平均下的保持：** 若 $X_1, \dots, X_n$ 独立且为 $\sigma^2$-次高斯，则 $\bar{X}$ 是 $(\sigma^2/n)$-次高斯，并满足 $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$。
- **为什么 $\sigma^2$ 是代理：** 把两边展开到 $O(\lambda^2)$，表明 $\operatorname{Var}(X) \le \sigma^2$；对一个错误率为 $2\%$ 的 $0/1$ 损失，$\operatorname{Var}(X) = 0.0196$，比 Hoeffding 的最坏情形代理 $1/4$ 小 $12.7\times$。
:::

::: {.slide title="为什么平方高斯只是次指数（Why Squared Gaussians Are Only Sub-Exponential）"}
[双体制矩母函数界]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t\bigr) \le 2\exp\!\left(-\frac{n}{2}\min\!\left(\frac{t^2}{\nu^2},\, \frac{t}{\alpha}\right)\right)$$

- **矩母函数在 $\lambda = 1/2$ 处的极点：** 对 $x_i \sim \mathcal{N}(0, 1)$，$\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ 在 $\lambda \ge 1/2$ 时爆炸，所以它只在 $|\lambda| \le 1/\alpha$ 内被 $e^{\lambda^2\nu^2/2}$ 所界定。
- **两种尾部体制：** 对小的 $t \le \nu^2/\alpha$，无约束高斯尾 $e^{-nt^2/(2\nu^2)}$；对大的 $t > \nu^2/\alpha$，边界钳制的指数尾 $e^{-nt/(2\alpha)}$。
:::

::: {.col .fig}
@fig:ch36-prob-subexp-window
:::
:::
:::

::: {.slide title="Bernstein 不等式：利用小方差（Bernstein's Inequality: Exploiting Small Variance）"}
[考虑方差的集中]{.kicker}

当有界变量 $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ 还具有小方差 $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$ 时，**Bernstein 不等式**跟踪两个矩，以衔接次高斯与次指数两种体制：

$$P\bigl(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t\bigr) \le 2\exp\!\left(-\frac{nt^2}{2\bigl(\sigma^2 + Mt/3\bigr)}\right)$$

@!mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables-1

- **缩小与中心极限定理的缺口：** 在 $n = 10{,}000$ 张图像上 $2\%$ 的错误率下，用最坏情形真实方差 $(\hat{p}+t)(1-\hat{p}-t)$ 求解不动点方程，给出严格有保证的半宽 **$\pm 0.43\%$**——比 Hoeffding 的 $\pm 1.36\%$ 紧了 $3\times$ 以上。
:::

::: {.slide title="高维悖论：高斯的空众数（High-Dimensional Paradox: The Empty Mode of a Gaussian）"}
[$\mathbb{R}^d$ 中的测度集中]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$ 住在哪里？** 尽管密度 $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ 在原点 $\mathbf{0}$ 最高，落在距原点距离 $14$ 以内的概率是 $\approx 10^{-110}$。
- **密度与球面体积：** 对半径 $r = \|\mathbf{x}\|$ 的球壳积分，把衰减的密度 $e^{-r^2/2}$ 乘以爆炸的表面积 $\propto r^{d-1}$：
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$
- **薄壳：** 径向密度在 $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$ 处达到峰值。在 $d = 784$ 时，几乎全部概率质量坐落在半径 $\sqrt{784} = 28.0 \pm 0.7$ 的薄壳中。
:::

::: {.col .fig}
@fig:mdl-prob-conc-shell
:::
:::
:::

::: {.slide title="定理：欧氏范数的集中（Theorem: Concentration of the Euclidean Norm）"}
[薄壳界]{.kicker}

把 $\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ 看作 $d$ 个独立平方高斯的样本平均，就把高维几何变成一个集中不等式：

$$P\!\left(\Biggl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\Biggr\rvert \ge \varepsilon\right) \le 2\exp\!\left(-\frac{d\varepsilon^2}{8}\right) \qquad \text{for all } 0 < \varepsilon \le 1$$

1. **次指数坐标：** 幂级数展开表明，对 $\lvert\lambda\rvert \le \frac{1}{4}$ 有 $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$，所以每一个 $x_i^2$ 都是 $(\nu = 2, \alpha = 4)$-次指数。
2. **平方范数的集中：** 以 $n = d$ 与 $t = \varepsilon \le 1$ 应用我们的次指数尾部界，得到 $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$。
3. **从平方范数到范数：** 记 $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$，每当 $\lvert z - 1\rvert \ge \varepsilon$ 时，我们有 $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$，因为 $z + 1 \ge 1$。
:::

::: {.slide title="所有维数上恒定的壳厚度（Constant Shell Thickness Across All Dimensions）"}
[半径 $\sqrt{d}$ 处的 $O(1)$ 宽度]{.kicker}

半径 $\sqrt{d}$ 周围的壳有多厚？因为 $\mathbb{E}[x_i^4] = 3$，每一个平方坐标具有方差 $\operatorname{Var}(x_i^2) = 3 - 1 = 2$，所以 $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$。把平方根在 $d$ 附近线性化，表明壳厚度与维数无关：

$$\|\mathbf{x}\| = \sqrt{\|\mathbf{x}\|^2} \approx \sqrt{d} + \frac{\|\mathbf{x}\|^2 - d}{2\sqrt{d}} \implies \operatorname{sd}\bigl(\|\mathbf{x}\|\bigr) \approx \frac{\sqrt{2d}}{2\sqrt{d}} = \frac{1}{\sqrt{2}} \approx 0.71$$

@!mdl-distributions-multivariate-gaussian-1
:::

::: {.slide title="高维随机向量的近正交性（Near-Orthogonality of High-Dimensional Random Vectors）"}
[高维中的角]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2 / 2}, \qquad \mathbb{E}\bigl[\lvert\cos(\mathbf{x}, \mathbf{y})\rvert\bigr] \approx \sqrt{\frac{2}{\pi d}}$$

- **不等取值范围的 Hoeffding：** 对单位向量 $\mathbf{u}$ 与随机符号 $\mathbf{x} \in \{\pm 1\}^d$，$Y_i = u_i x_i \in [-|u_i|, |u_i|]$ 有 $\sum (2|u_i|)^2 = 4$，使 $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$，而 $\|\mathbf{x}\| = \sqrt{d}$。
- **嵌入基线（$d = 784$）：** 随机向量有 $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$（$90^\circ \pm 2.1^\circ$），所以 $\cos = 0.30$ 是一个 $>8\sigma$ 的信号。
:::

::: {.col .fig}
@fig:ch36-prob-random-ortho
:::
:::
:::

::: {.slide title="装填指数多个准正交向量（Packing Exponentially Many Quasi-Orthogonal Vectors）"}
[$\mathbb{R}^d$ 中的联合界]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\Bigl(\max_{i < j} \lvert\cos(\mathbf{x}_i, \mathbf{x}_j)\rvert \ge \varepsilon\Bigr) < m^2 e^{-d\varepsilon^2 / 2} \le \delta \iff m \le \sqrt{\delta}\,\exp\!\left(\frac{d\varepsilon^2}{4}\right)$$

- **严格正交与准正交容量：** 严格正交（$\cos = 0$）在 $\mathbb{R}^d$ 中至多装下 $m = d$ 个向量。
- **$\mathbb{R}^{784}$ 中的指数空间：** 允许 $|\cos| < \varepsilon$，在 $\varepsilon = 0.2$ 时装下 $m \approx 570$ 个向量，在 $\varepsilon = 0.3$ 时装下 **$m \approx 10^7$ 个向量**（$\delta = 0.05$）。
:::

::: {.col .fig}
@fig:ch36-prob-exponential-packing
:::
:::
:::

::: {.slide title="成对欧氏距离对比度的坍缩（Collapse of Pairwise Euclidean Distance Contrast）"}
[最近邻的维数灾难]{.kicker}

对两个独立的高斯向量 $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$，它们的差服从 $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$，所以 $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ 以尾部 $2e^{-d\varepsilon^2/8}$ 集中在 $1$ 附近：

@!mdl-concentration-generalization-measuring-the-shell

- **所有随机点变得等距：** 通过对 $\binom{n}{2}$ 对作联合界，一旦 $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$，$n$ 个随机点之间的所有成对距离都落在 $(1 \pm \varepsilon)\sqrt{2d}$ 之内。在 $d = 2000$ 时，$200$ 个随机邻居中最远的那个，只比最近的那个远 $8\%$。
:::

::: {.slide title="后果 1：跨深度的权重初始化（Consequence 1: Weight Initialization Across Depth）"}
[LeCun 与 He 初始化涨落]{.kicker}

::: {.cols .vc}
::: {.col}
$$\rho_k = \frac{\|\mathbf{h}_k\|^2}{\|\mathbf{h}_{k-1}\|^2}, \qquad \mathbb{E}[\rho_k] = 1, \qquad \operatorname{Var}(\rho_k) = \frac{5}{d}$$

- **单层涨落：** 在 He 初始化（$W_{ij} \sim \mathcal{N}(0, 2/d)$）下，宽度为 $d$ 的 ReLU 层以 $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$ 涨落。
- **纵横比 $K/d$：** 跨深度 $K$，$\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$，需要 $K \ll d$（或层归一化（LayerNorm）/ 残差连接）以防止范数漂移。
:::

::: {.col .fig}
@fig:ch36-prob-depth-norm-drift
:::
:::
:::

::: {.slide title="Johnson–Lindenstrauss 与球面潜弧（Johnson–Lindenstrauss and Spherical Latent Arcs）"}
[随机投影与生成式插值]{.kicker}

::: {.cols .vc}
::: {.col}
- **Johnson–Lindenstrauss 投影：** 具有 $\mathcal{N}(0, 1/k)$ 各项的随机矩阵 $\mathbf{A} \in \mathbb{R}^{k \times d}$，一旦 $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$（与 $d$ 无关），就把 $n$ 个点之间的所有成对距离保持在 $1 \pm \varepsilon$ 之内。
- **球面插值（Slerp）对线性插值（Lerp）：** 因为 $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 具有范数 $\approx \sqrt{d}$ 与角 $\theta \approx 90^\circ$，它们的线性中点具有范数 $\sqrt{d/2} \approx 0.71\sqrt{d}$（落入空内部），而 Slerp 留在 $\sqrt{d}$ 的训练壳上。
:::

::: {.col .fig .big}
@fig:ch36-prob-slerp-vs-lerp
:::
:::
:::

::: {.slide title="陷阱：选择之后单平均界失效（Pitfall: Single-Average Bounds Fail After Selection）"}
[通向一致收敛的桥梁]{.kicker}

本节的每一个集中不等式（Hoeffding、Bernstein，以及次指数范数界）都建立在一个关键假设上：

::: {.d2l-note .warn}
**固定变量假设：** 被平均的随机变量（测试集上的分类器 $f$，或被投影的向量 $\mathbf{v}$）必须在随机样本 $S$ 被抽取**之前**选定并固定。
:::

- **训练与模型选择期间发生了什么？** 学习算法检查数据集 $S$，评估成千上万乃至无穷多个候选函数 $f \in \mathcal{F}$，并选出经验胜者 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$。
- **最小值的选择偏差：** 即便每一个候选的真实风险都是 $R(f) = 0.5$，$n = 100$ 个样本上 $1{,}000$ 个经验平均中最好的那个，也会系统地落在 $0.34$ 附近。要认证一个依赖数据的选择 $\hat{f}$，需要对整个类 $\mathcal{F}$ 的**一致收敛**（uniform convergence）（§{sec_mdl-generalization-bounds}）。
:::

::: {.slide title="比较集中尾部界（Comparing Concentration Tail Bounds）"}
[马尔可夫、切比雪夫、Hoeffding、Bernstein、次指数]{.kicker}

::: {.cols .vc}
::: {.col}
- **多项式与指数：** 马尔可夫（$1/\delta$）与切比雪夫（$1/(\delta t^2)$）只用一个或两个矩，并在小 $\delta$ 时爆炸。
- **矩母函数驱动的指数尾：** 次指数、Hoeffding 与 Bernstein 界通过 $e^{\lambda X}$ 驾驭所有的矩，使样本量按 $\log(2/\delta)$ 对数缩放。
- **方差意识：** Bernstein 用真实方差 $\sigma^2$ 替换 Hoeffding 的最坏情形取值范围 $(b-a)^2$。
:::

::: {.col .fig .big}
@fig:ch36-prob-tail-bounds-ladder
:::
:::
:::

::: {.slide title="概念检查：集中与高维（Concept Check: Concentration and High Dimensions）"}
[检验你的理解]{.kicker}

1. **$99\%$ 置信度的测试集规模：** 对 $0/1$ 分类损失使用 Hoeffding 不等式，需要多少个留出测试样本，才能以 $99\%$ 置信度（$\delta = 0.01$）保证经验准确率落在真实准确率的 $\pm 1\%$（$t = 0.01$）以内？
2. **潜弦中点与壳：** 两个独立的潜向量 $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ 被线性平均，形成中点 $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$。$\mathbf{z}_1$、$\mathbf{z}_2$ 与 $\mathbf{z}_{\mathrm{mid}}$ 的典型欧氏范数是多少？
3. **为什么 Bernstein 在低错误率下胜过 Hoeffding：** 对一个在 $n = 10{,}000$ 张图像上错误率为 $1\%$ 的分类器，为什么 Hoeffding 的置信区间比 Bernstein 的宽 $3\times$ 以上？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ 个测试样本。
2. 典型抽取有 $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$，而 $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ 具有典型范数 $\sqrt{256} = 16.0 \pm 0.5$，比训练壳低了 $9$ 个多壳标准差。
3. Hoeffding 用最坏情形方差代理 $\sigma^2 = 1/4 = 0.25$（只在 $p = 0.5$ 时达到）界定每一个 $[0,1]$ 变量，而 Bernstein 使用真实的伯努利方差 $\sigma^2 = 0.01 \times 0.99 \approx 0.01$，小了 $25\times$。
:::
:::

::: {.slide title="小结：集中与高维几何（Summary: Concentration and High-Dimensional Geometry）"}
[要点]{.kicker}

| 概念 | 数学形式 | 统计学与深度学习中的角色 |
| :--- | :--- | :--- |
| **Chernoff 方法** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | 把独立和变成矩母函数的乘积，以得到指数衰减 |
| **Hoeffding 不等式** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$，概率 $\ge 1-\delta$ | 无分布假设的有限样本误差条；$\log(1/\delta)$ 使联合界可行 |
| **Bernstein 不等式** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | 当误差方差 $\sigma^2 \ll (b-a)^2/4$ 时收紧置信区间 |
| **高斯薄壳** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$；$\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 住在半径 $\sqrt{d}$、厚度 $O(1)$ 的壳上；需要 Slerp |
| **近正交** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | 指数多个（$e^{d\varepsilon^2/4}$）准正交方向可装进 $\mathbb{R}^d$ |
| **深度与随机投影** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$；Johnson–Lindenstrauss（JL）$k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | 解释为什么 He 初始化需要 $K \ll d$，以及为什么 $O(\log n)$ 投影保持距离 |
:::

