# 一致收敛与泛化（Uniform Convergence and Generalization）
:label:`sec_mdl-generalization-bounds`

上一节说明了如何给由数据算出的平均附上误差条（error bar）。一个在 $10{,}000$ 张留出（held-out）图像上评估的分类器（classifier），其真实误差以 $95\%$ 的置信度（confidence）落在其测试误差（test error）的约 $1.4$ 个百分点之内。那个保证建立在一个容易被忽视的条件上：分类器必须在测试图像被抽取*之前*固定。实践中，我们很少这样工作。我们训练许多配置（configuration），检查它们的验证分数（validation score），并留下最好的那个。我们报告的分数属于一场竞赛的赢家，而赢家部分地就是在样本上运气最好的那个配置。

:numref:`chap_classification_generalization` 引入了这个问题，以及 Vapnik 与 Chervonenkis 的补救 :cite:`Vapnik.Chervonenkis.1971`：要求一个对每一个候选函数同时成立的保证，从而它自动覆盖学习器（learner）选出的那一个。当候选列表有限时，界只随候选个数的对数变宽。我们在此简要回顾那个有限类结果，并把它与一个具体实验配对，后者表明可供挑选的运气究竟有多少：把 $1{,}000$ 枚公平硬币各抛 $100$ 次，并留下正面最多的那一枚。它显示出多少次正面？

然而本节的核心，是我们实际训练的无穷函数类（function class）。对它们，一个后来的想法用一个类拟合纯粹抛硬币标签的能力，来度量它的丰富程度，即它的 *Rademacher 复杂度*（Rademacher complexity）。这一度量解释了为什么线性模型（linear model）的容量（capacity）依赖于它的权重范数（weight norm）而不是参数个数，并且它也揭示一致收敛（uniform convergence）在何处到达极限：在灵活到足以拟合随机标签的模型处，例如正文中的深度网络（deep network）。在最后一部分，我们在一个简单到可以闭式（closed form）算出机制每一块的模型里，重访 :numref:`subsec_double_descent` 的双下降（double descent）实验。

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-generalization-bounds-uniform-convergence-and-generalization-1}
rng = np.random.default_rng()
```

## 一致收敛（Uniform Convergence）

在测试集（test set）上评估一个固定模型，与训练一个学习器，只在两件事件的顺序上不同：选择函数与抽取样本。这里我们度量把那个顺序颠倒会把分数扭曲多少，以及一旦选择依赖于样本，我们还需要多少额外数据。

### 许多硬币中最好的一枚（The Best of Many Coins）
:label:`subsec_mdl-best-of-many-coins`

让我们先用本节将通篇使用的记号，陈述单函数保证。一个样本
$S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ 由从未知分布独立（independent）抽取的 $n$ 个点组成，而一个在 $[0,1]$ 上取值的损失（loss） $\ell$ 给每一次预测打分，例如 0-1 损失（0-1 loss），它对一次错误取 $1$，否则取 $0$。

函数 $f$ 的*经验风险*（empirical risk）是它在样本上的平均损失，
$\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$，而它的*风险*（risk）是它在一次新鲜抽取上的期望（expectation）损失，$R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$。
（对 0-1 损失，这些就是正文中的经验误差（empirical error） $\epsilon_\mathcal{S}(f)$
与总体误差（population error） $\epsilon(f)$。）当 $f$ 在 $S$ 被抽取之前固定时，$\hat R(f)$ 是 $n$ 个在
$[0,1]$ 中、均值为 $R(f)$ 的独立项的平均。因此 Hoeffding 不等式（Hoeffding's inequality）
（:numref:`sec_mdl-concentration-generalization`）把
$P(|\hat R(f)-R(f)|\ge t)$ 界定为 $2e^{-2nt^2}$。把这个失败概率（failure probability）设为 $\delta=0.05$ 并对 $t$ 求解，得到半宽（half-width）
$\sqrt{\log(2/\delta)/(2n)}$，正文称之为 Hoeffding 半径（Hoeffding radius）。对 $n=10{,}000$，这给出 $0.0136$，即上面引用的 $1.4$ 个百分点。

学习器把事件的顺序颠倒过来。它搜索一个函数类 $\mathcal F$，并返回在观测样本上经验风险
$\hat R$ 最小的预测器（predictor） $\hat f$。每一个 $\hat R(f)$ 都在其真实风险（true risk） $R(f)$ 周围涨落，而学习器自然会挑出一个随机涨落恰好有利的函数。因为 $\hat R(\hat f)$ 是许多涨落量的最小值，一条对每一个固定 $f$ 单独成立的不等式，不再覆盖它。

我们的抛硬币实验表明这一选择效应（selection effect）可以有多大。假设我们把 $k=1{,}000$ 枚公平硬币各抛 $m=100$ 次。对一枚事先点名的硬币，$\delta=0.05$ 处的 Hoeffding 不等式允许正面比例有 $\sqrt{\log 40/200}=0.136$ 的偏离，因此那枚硬币以至少 $95\%$ 的概率落在 $37$ 到 $63$ 次正面之间（精确概率是 $99.3\%$）。$1{,}000$ 枚硬币中最好的那一枚并不携带这样的保证。让我们把实验重复 $2{,}000$ 次，并度量获胜硬币偏离多远，以及它有多经常逃出单硬币带。

```{.python .input #mdl-generalization-bounds-the-best-of-many-coins}
k, m, repeats = 1000, 100, 2000          # coins, flips per coin, experiments
best = rng.binomial(m, 0.5, size=(repeats, k)).max(axis=1) / m
one = np.sqrt(np.log(2 / 0.05) / (2 * m))       # Hoeffding, one fixed coin
many = np.sqrt(np.log(2 * k / 0.05) / (2 * m))  # union bound over k coins
print(f'best of {k} coins: median {np.median(best):.2f}, 90% of experiments '
      f'in [{np.percentile(best, 5):.2f}, {np.percentile(best, 95):.2f}]')
print(f'95% half-width: one coin {one:.3f}, all {k} coins {many:.3f}')
print(f'experiments in which the best coin leaves the one-coin band: '
      f'{np.mean(best > 0.5 + one):.0%}')
```

在一次典型实验里，最好的硬币显示出 $66$ 次正面，并且在十次实验里有九次落在 $64$ 到 $69$ 之间。它在 $96\%$ 到 $97\%$ 的运行中逃出单硬币带，因此一条对每一枚事先点名的硬币都成立的保证，对事后选出的那一枚几乎每次都失败。没有一枚硬币是有偏（biased）的。赢家偏离 $16$ 个百分点，仅仅因为我们检查了 $1{,}000$ 次随机涨落并留下了最大的那一次。

:numref:`fig_mdl-gen-best-of-many` 使原因变得可见。任何单独一枚硬币以概率 $0.0033$ 越过带的上沿，单独看是一件稀有事件；然而在 $1{,}000$ 枚硬币里，期望大约有 $3.3$ 枚会这样做。一条一枚硬币几乎从不到达的尾部，一旦抛出一千枚硬币，就变得相当拥挤。

![1,000 枚公平硬币各抛 100 次后，正面比例的期望直方图（histogram），以对数尺度显示。尽管单硬币的 95% Hoeffding 带覆盖 99% 的硬币，仍期望约有 3.3 枚硬币落在其上沿之上，而最好的硬币典型地落在 0.66 附近。对全部 1,000 枚硬币的更宽联合界带覆盖了最好的硬币。](../img/mdl-prob-gen-best-of-many.svg)
:label:`fig_mdl-gen-best-of-many`

在验证集（validation set）上做模型选择（model selection），是贴上不同标签的完全同一实验：每一个配置是一枚硬币，每一个验证例子是一次抛掷。验证配置共享同一批例子，并且具有不同的真实误差，这与我们独立的公平硬币不同，然而我们接下来导出的界，既不要求候选之间独立，也不要求均值相等。

那么，我们如何得到一个仍然覆盖被选函数的保证？假设整个类上的最大偏离，

$$
\sup_{f\in\mathcal F}\ \bigl|\hat R(f) - R(f)\bigr|,
$$

至多为 $t$。那么每一个函数的经验风险都落在其真实风险的 $t$ 之内，特别地，学习器挑出的那个函数也是如此。对这个上确界（supremum）的界称为*一致收敛*界
:cite:`Vapnik.Chervonenkis.1971`。一旦保证在数据到来之前对所有候选成立，看见数据之后再选择就变得安全，因为无论我们挑哪一个候选，它都已经被覆盖
（:numref:`fig_mdl-gen-uniform-sup`）。

![一致收敛。经验风险 $\hat R(f)$（橙色）对类中每一个函数同时保持在真实风险 $R(f)$（蓝色）的 $t$ 之内。学习器挑出经验风险的极小化点 $\hat f$，它坐落在真实风险下方的一个向下凹陷里。这条带同样覆盖那个函数，因此 $R(\hat f)\le\hat R(\hat f)+t$。](../img/mdl-prob-gen-uniform-sup.svg)
:label:`fig_mdl-gen-uniform-sup`

### 有限类与联合界（Finite Classes and the Union Bound）
:label:`subsec_mdl-finite-class`

最简单的设定是一份事先固定的有限候选列表，例如一张预先指定的超参数（hyperparameter）配置网格。对这一情形，正文已经在
:numref:`chap_classification_generalization` 里陈述了结果，而它的证明只需要两行。Hoeffding 不等式把单个固定
$f$ 偏离 $t$ 或更多的概率界定为 $2e^{-2nt^2}$。把联合界（union bound）
（:numref:`sec_mdl-concentration-generalization`）用到全部 $|\mathcal F|$
个候选上，把*任何*一个偏离 $t$ 或更多的概率界定为
$2|\mathcal F|e^{-2nt^2}$。把这个总失败概率设为等于
$\delta$ 并对 $t$ 求解，得到我们的第一条一致收敛定理：
对一个在 $[0,1]$ 上取值的损失，以及一个样本量为 $n$ 的独立同分布（independent and identically distributed, i.i.d.）样本，以至少 $1-\delta$ 的概率，

$$
\bigl|\hat R(f) - R(f)\bigr|
 \le \sqrt{\frac{\log(2|\mathcal F|/\delta)}{2n}}
\qquad\textrm{simultaneously for every } f\in\mathcal F .
$$
:eqlabel:`eq_mdl-finite-class`

与评估单个固定函数相比，在
$|\mathcal F|$ 个候选中选择，只在平方根内部加上 $\log|\mathcal F|$，
再无其他。

在我们的硬币实验上，令 $|\mathcal F|=1{,}000$ 且 $n=100$，产生半宽 $\sqrt{\log(2{,}000/0.05)/200}=0.230$，因此以至少 $95\%$ 的概率，每一枚硬币，包括获胜硬币，都落在 $27$ 到 $73$ 次正面之间。必须承认这个界是保守的：某枚硬币落在 $27$ 到 $73$ 次正面之外的真实概率大约是 $0.17\%$，远低于 $5\%$ 的预算。
这一大约 $30$ 倍的松弛几乎全部来自单枚硬币上的 Hoeffding 不等式，它以概率 $1.7\times10^{-6}$ 离开那个范围，而 Hoeffding 允许 $5\times10^{-5}$；联合界本身对稀有独立事件几乎是紧的。无论保守与否，这条带是有效的，而单硬币带则不是。

对一个 $10{,}000$ 个例子的验证集，正文记录了半宽：单个函数为 $0.014$，一百万个为 $0.030$。
对样本量 $n$ 求解 :eqref:`eq_mdl-finite-class`，使搜索的代价更透明：

$$
n=\frac{\log(2/\delta)+\log|\mathcal F|}{2t^2}.
$$

$\log|\mathcal F|$ 每增加一个单位，需要多 $1/(2t^2)$ 个例子。在容差 $t=0.01$ 下，把候选模型个数加倍，代价是 $\log 2/(2\cdot 10^{-4})\approx3{,}500$ 个额外的验证例子。

这一对数依赖，是 Hoeffding 指数尾部的直接馈赠。如果我们改用切比雪夫不等式（Chebyshev's inequality）（注意一个 $[0,1]$ 取值的损失方差至多为 $\tfrac14$），同一联合界会给出
$t=\sqrt{|\mathcal F|/(4n\delta)}$。对 $10{,}000$ 个例子上的 $2{,}000$ 个配置、在 $\delta=0.05$ 处，切比雪夫给出 $t=1$，跨越损失的整个取值范围，什么也没告诉我们，而 Hoeffding 给出 $t=0.024$。

证明在其第一步就依赖一条关键假设：候选类 $\mathcal F$ 必须在样本被抽取之前固定。一份公开基准排行榜（leaderboard），每当每一次新提交都是在检查先前提交的测试分数之后选出时，就违反这一假设
:cite:`Dwork.Feldman.Hardt.ea.2015`。一旦候选适应留出集（holdout set），误差保证就从 $k$ 个固定候选的 $\sqrt{\log k/n}$ 阶，退化到由 $k$ 个随机猜测者构成的自适应多数表决（majority vote）的 $\sqrt{k/n}$ 阶（练习
:exref:`ex_mdl-concentration-generalization-leaderboard-attack`）。

## Rademacher 复杂度（Rademacher Complexity）

我们实际训练的函数类是无穷的。每一个权重向量
$\mathbf w\in\mathbb{R}^d$ 定义一个不同的线性分类器（linear classifier），而对无穷多个事件作联合界是空泛（vacuous）的。经典学习理论（learning theory）绕过这一点，要么用有限多个代表来逼近该类（覆盖数（covering number）），要么计数它能在 $n$ 个点上实现多少种不同的标记（VC 维（VC dimension），在
:numref:`chap_classification_generalization` 中勾勒）。这里我们采取一种更直接的办法 :cite:`Bartlett.Mendelson.2002`，它提出一个任何实践者都能检验的操作性（operational）问题：该类拟合纯噪声能有多好？

本节的两个核心结果都住在这一部分：一致收敛定理 :eqref:`eq_mdl-rademacher-bound`，以及范数有界线性模型的复杂度界 $Br/\sqrt n$，
:eqref:`eq_mdl-linear-rademacher`。唯一微妙的一步，是第一条证明里的对称化（symmetrization）论证。

### 与随机符号的相关（Correlation with Random Signs）
:label:`subsec_mdl-rademacher-definition`

如果一个函数类能拟合完全不携带信号的标签，它同样容易拟合真实标签里的噪声，于是它的经验风险几乎不能告诉我们关于其真实风险的什么。为了检验一个类记忆噪声的能力，我们给它喂虚构的随机标签。令
$\varepsilon_1,\ldots,\varepsilon_n$ 为独立的公平随机符号，每一个以概率 $\tfrac12$ 取值 $+1$ 或 $-1$；这些称为
*Rademacher 变量*（Rademacher variables）。对给定的符号向量 $\boldsymbol\varepsilon$，平均 $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ 度量 $f$ 在样本上与那些符号相关得有多好，而对 $f\in\mathcal F$ 的上确界度量该类能达到的最好相关。

**定义。** 一个在样本点
$S=(\mathbf x_1,\ldots,\mathbf x_n)$ 上取值实值的函数类
$\mathcal F$ 的*经验 Rademacher 复杂度*（empirical Rademacher complexity），是该类与随机符号达到的期望最好相关，

$$
\widehat{\mathfrak R}_S(\mathcal F)
 = \mathbb{E}_{\boldsymbol\varepsilon}\!\left[\,
   \sup_{f\in\mathcal F}\ \frac1n \sum_{i=1}^n \varepsilon_i\, f(\mathbf x_i)
 \right],
$$
:eqlabel:`eq_mdl-rademacher`

而它的 *Rademacher 复杂度*
$\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$
是这一量在样本量为 $n$ 的随机样本上的平均。

一个能匹配任何符号模式的类得分很高，而一个几乎没有自由的类得分接近零。精确的天花板依赖于函数的取值范围。如果每一个 $f\in\mathcal F$ 都在 $[-1,1]$ 上取值，那么每一个相关至多为 $1$，而映到
$[-1,1]$ 的*所有*函数构成的类，通过令
$f(\mathbf x_i)=\varepsilon_i$ 对每一种符号模式，在互异点上达到 $1$。对一个在 $[0,1]$ 上取值的类，最大可能复杂度是 $\tfrac12$：最好的选择在 $\varepsilon_i=+1$ 处令 $f(\mathbf x_i)=1$，在别处令 $0$，得分是正号的比例，其平均为 $\tfrac12$。
一个无界类，例如我们稍后研究的线性函数，没有这样的天花板：如果它能在样本上插值（interpolate）每一种符号模式，它的复杂度至少为 $1$，并且还可以更大。

为了对这些数有感觉，考虑最简单的非平凡类：两个常值函数 $\{+1,-1\}$。它与一个符号向量的最好相关是 $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$，其中
$\bar\varepsilon$ 是符号的样本平均。对 $n=2$，四种等可能模式 $(+,+),(+,-),(-,+),(-,-)$ 给出
$|\bar\varepsilon|=1,0,0,1$，因此 $\widehat{\mathfrak R}_S=\tfrac12$。对
$n=4$，符号之和以概率 $\tfrac2{16}$ 为 $\pm4$，以概率 $\tfrac8{16}$ 为 $\pm2$，否则为 $0$，给出
$\widehat{\mathfrak R}_S=\tfrac38$。对大的 $n$，$\bar\varepsilon$ 近似正态，均值为 $0$、方差为 $1/n$，因此
$\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$；在 $n=100$ 处，精确值是 $0.0796$，而正态近似给出 $0.0798$。即便一个只有两个函数的类，也以速率 $1/\sqrt n$ 与噪声相关，仅仅因为 $n$ 个随机符号的平均在那个尺度上涨落。相比之下，单点类 $\{f\}$ 的复杂度为 $0$：没有什么可选择的，$\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$。

对一个线性类，最好相关有一个干净的几何解释，在 :numref:`fig_mdl-gen-rademacher` 中预览：它是输入向量的带符号和的长度，再除以 $n$。我们稍后在 :numref:`subsec_mdl-linear-class` 里证明这一点。

![平面中八个单位向量以及单位范数线性函数类的线性类 Rademacher 复杂度。(a) 对单一符号模式，实心点表示 $+1$，空心点表示 $-1$。最好相关由与带符号和 $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$ 对齐的单位权重向量 $\mathbf w^*$ 达到，并等于 $\|\mathbf s\|/n=0.27$。(b) 最好相关在全部 256 种符号模式上的精确分布。它的均值，即经验 Rademacher 复杂度，是 0.316，而正文证明的界 $Br/\sqrt n=0.354$。](../img/mdl-prob-gen-rademacher.svg)
:label:`fig_mdl-gen-rademacher`

一个在 $[-1,1]$ 上取值的有限类满足 *Massart 引理*（Massart's lemma），
$\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$（练习
:exref:`ex_mdl-concentration-generalization-massart-l1`），因此它的复杂度只随函数个数对数增长。更一般地，Rademacher 复杂度捕捉一个类能在实际样本点上多么自由地变化，无论它有多少参数或成员。

### 一致收敛定理（The Uniform Convergence Theorem）
:label:`subsec_mdl-rademacher-theorem`

我们现在准备表明，Rademacher 复杂度控制整个类上经验风险与真实风险之间的最大间隙。先有一个小小的记账区分，因为预测与损失属于不同的函数类。*预测器类*（predictor class） $\mathcal F$ 包含我们拟合的模型，而我们比较其平均的量是损失。因此我们定义*损失类*（loss class）

$$
\mathcal G=\bigl\{(\mathbf x,y)\mapsto\ell(f(\mathbf x),y):f\in\mathcal F\bigr\},
$$

其函数在 $[0,1]$ 上取值。把 $z=(\mathbf x,y)$ 写成一个带标签例子，令 $R(g)=\mathbb{E}[g(z)]$ 且
$\hat R_S(g)=\frac1n\sum_ig(z_i)$，对 $g\in\mathcal G$。一个预测器的风险，不过是其对应损失函数的风险。

**命题（经由 Rademacher 复杂度的一致收敛）。**
:cite:`Bartlett.Mendelson.2002`。*设 $S=(z_1,\ldots,z_n)$ 是一个独立同分布样本，并设 $\mathcal G$ 是一个在 $[0,1]$ 上取值的函数类。则以至少 $1-\delta$ 的概率，*

$$
R(g) \le \hat R_S(g) + 2\,\mathfrak R_n(\mathcal G)
 + \sqrt{\frac{\log(1/\delta)}{2n}}
\qquad\textrm{simultaneously for every } g\in\mathcal G .
$$
:eqlabel:`eq_mdl-rademacher-bound`

注意这个界与有限类界具有完全相同的三部分解剖：训练样本上的经验风险、度量类的丰富程度的复杂度项，以及即便对单个固定函数也会出现的置信项。这里，丰富程度项是该类拟合随机符号的能力的两倍。

**证明。** 我们首先在三个步骤里界定期望最坏情形间隙，
$\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$；
高概率陈述随后由集中（concentration）得出。

I. *幽灵样本（ghost sample）。* 引入样本 $S$ 的一份独立副本
$S'=(z'_1,\ldots,z'_n)$，它在证明内部纯粹作为分析装置。因为
$R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$，并且因为期望的上确界总是至多为上确界的期望，我们得到

$$
\mathbb{E}_S\Bigl[\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)\Bigr]
 \le \mathbb{E}_{S,S'}\Bigl[\sup_{g\in\mathcal G}\ \frac1n\sum_{i=1}^n
 \bigl(g(z'_i)-g(z_i)\bigr)\Bigr].
$$
:eqlabel:`eq_mdl-symmetrization`

未知的总体风险已经被一份新鲜样本上的经验风险所替换。

II. *符号交换（sign swap）。* 把 $z_i$ 与 $z'_i$ 交换，使 $(S,S')$ 的联合分布（joint distribution）完全不变，因为两个点都是从同一分布独立抽取的。然而那次交换对每一个 $g\in\mathcal G$ 同时把第 $i$ 个差
$g(z'_i)-g(z_i)$ 取负。因此，对符号 $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$ 的任何固定选择，
把第 $i$ 个差乘以 $\varepsilon_i$ 并不改变 :eqref:`eq_mdl-symmetrization` 的右端。对随机符号取平均，也使它保持不变：

$$
\mathbb{E}_{S,S'}\Bigl[\sup_{g}\ \frac1n\sum_i\bigl(g(z'_i)-g(z_i)\bigr)\Bigr]
 = \mathbb{E}_{S,S',\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 \varepsilon_i\bigl(g(z'_i)-g(z_i)\bigr)\Bigr].
$$

III. *拆分（split）。* 因为和的上确界至多为上确界之和，右端被上界为

$$
\mathbb{E}_{S',\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 \varepsilon_i\,g(z'_i)\Bigr]
 + \mathbb{E}_{S,\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 (-\varepsilon_i)\,g(z_i)\Bigr]
 = 2\,\mathfrak R_n(\mathcal G),
$$

因为 $-\boldsymbol\varepsilon$ 与
$\boldsymbol\varepsilon$ 具有相同分布，使两个期望都等于
$\mathfrak R_n(\mathcal G)$。因子 $2$ 正是从这次拆分来的。

要从期望过渡到高概率界，定义
$\Phi(S)=\sup_g(R(g)-\hat R_S(g))$。替换单个样本点 $z_i$，至多把每一个经验风险 $\hat R_S(g)$ 改变 $1/n$（因为 $g$ 在 $[0,1]$ 上取值），因此至多把上确界 $\Phi(S)$ 改变
$1/n$。*McDiarmid 不等式*（McDiarmid's inequality） :cite:`McDiarmid.1989` 把 Hoeffding 不等式从和推广到任何单个输入都不能大幅移动的函数，于是给出 $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$
（练习 :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`）。
把右端设为 $\delta$，并与
$\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$ 结合，得到
:eqref:`eq_mdl-rademacher-bound`。$\blacksquare$

这一*对称化*论证背后的直觉异常干净。幽灵样本代表总体。因为真实点与幽灵点可交换，交换任何一对在分布上什么也不改变，而一旦那些交换被随机化，剩下的只有抛硬币：训练风险与总体风险之间的最坏情形间隙，由该类追逐随机符号的能力所支配。

还剩一个实践细节。定理用期望复杂度 $\mathfrak R_n(\mathcal G)$ 陈述界，而在真实数据集上我们只能在手头样本上评估经验复杂度 $\widehat{\mathfrak R}_S(\mathcal G)$。因为改动一个样本点也至多把
$\widehat{\mathfrak R}_S(\mathcal G)$ 移动 $1/n$，第二次应用
McDiarmid 不等式让我们在 :eqref:`eq_mdl-rademacher-bound` 中用
$\widehat{\mathfrak R}_S(\mathcal G)$ 替换 $\mathfrak R_n(\mathcal G)$，代价是把置信项加宽到 $3\sqrt{\log(2/\delta)/(2n)}$。下面的数值检查使用这一经验形式。

在定理的极端处检查它总是值得的。对一个单点类，$\mathfrak R_n=0$，而 :eqref:`eq_mdl-rademacher-bound` 直接退化为单侧 Hoeffding。对一个有限类，Massart 引理恢复 :eqref:`eq_mdl-finite-class` 的形状，尽管常数更松：对 $10{,}000$ 个例子上的 $2{,}000$ 个配置，仅复杂度项就是 $2\sqrt{2\log 2000/n}=0.078$，而联合界的整个半宽是 $0.024$。Rademacher 复杂度在有限类上付出一个常数因子的代价，换来毫不费力地处理无穷类。对二元分类器，计数在 $n$ 个点上可实现的标记，把 $\mathfrak R_n$ 界定为一个常数乘以
$\sqrt{d_{\mathrm{VC}}\log n/n}$ :cite:`boucheron2005theory`，其中
$d_{\mathrm{VC}}$ 是正文中的 VC 维，即该类能实现每一种可能标记的最大点数。

在相反的极端，任何在 $[0,1]$ 上取值的损失类都满足
$\mathfrak R_n(\mathcal G)\le\tfrac12$。当等号成立时，复杂度项 $2\mathfrak R_n(\mathcal G)$ 等于 $1$，界变得空泛，允许任何直到 $100\%$ 的风险。对在 0-1 损失 $g(\mathbf x,y)=(1-yf(\mathbf x))/2$ 下取值于
$\{-1,+1\}$ 的二元分类器，损失复杂度与预测器复杂度恰好成二倍关系。展开相关给出
$\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$。
第一项和均值为零且不依赖于 $f$，而对固定标签 $y_i\in\{-1,+1\}$，乘积 $-\varepsilon_iy_i$ 再次是独立的公平随机符号。取上确界与期望得到

$$
\widehat{\mathfrak R}_S(\mathcal G)=\tfrac12\,\widehat{\mathfrak R}_S(\mathcal F).
$$

因此，如果一个二元预测器类能在样本上拟合每一种符号模式，我们就有 $\widehat{\mathfrak R}_S(\mathcal F)=1$，损失复杂度的两倍是 $1$，而一致收敛定理承诺的，不过是错误率低于 $100\%$。

### 线性类（The Linear Class）
:label:`subsec_mdl-linear-class`

一条泛化定理的用处，只取决于我们能否在真正关心的类上评估其复杂度项。对权重范数有界的线性预测器，计算只需要四行，而它的答案出人意料地与输入维数无关。

**命题（范数有界线性类的 Rademacher 复杂度）。** *设
$\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\|\mathbf w\|_2\le B\}$，并假设每一个样本输入满足
$\|\mathbf x_i\|_2\le r$。则*

$$
\widehat{\mathfrak R}_S(\mathcal F)
 = \frac Bn\,\mathbb{E}_{\boldsymbol\varepsilon}\Bigl\|\sum_{i=1}^n\varepsilon_i\mathbf x_i\Bigr\|
 \le \frac{B\,r}{\sqrt n}.
$$
:eqlabel:`eq_mdl-linear-rademacher`

**证明。** 内部上确界有闭式。由内积（inner product）的线性与 Cauchy--Schwarz 不等式，最大值由长度为 $B$、指向带符号和方向的权重向量 $\mathbf w$ 达到：

$$
\sup_{\|\mathbf w\|\le B}\ \frac1n\sum_{i=1}^n
 \varepsilon_i \langle\mathbf w,\mathbf x_i\rangle
 = \sup_{\|\mathbf w\|\le B}\ \frac1n
   \Bigl\langle\mathbf w,\ \sum_i \varepsilon_i\mathbf x_i\Bigr\rangle
 = \frac Bn\,\Bigl\|\sum_{i=1}^n \varepsilon_i\mathbf x_i\Bigr\| .
$$

对 $\boldsymbol\varepsilon$ 取期望，得到命题中的等式。要得到上界，调用平方根的凹性（$\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$）并展开平方范数：

$$
\mathbb{E}_{\boldsymbol\varepsilon}\Bigl\|\sum_i\varepsilon_i\mathbf x_i\Bigr\|
 \le \sqrt{\sum_{i,j} \mathbb{E}[\varepsilon_i\varepsilon_j]\,
   \langle\mathbf x_i,\mathbf x_j\rangle}
 = \sqrt{\sum_i \|\mathbf x_i\|^2}
 \le r\sqrt n .
$$

所有交叉项消失，因为独立的公平符号满足 $i\ne j$ 时 $\mathbb{E}[\varepsilon_i\varepsilon_j]=0$。乘以
$B/n$ 给出 $Br/\sqrt n$。$\blacksquare$

:numref:`fig_mdl-gen-rademacher` 的面板 (a) 说明这一证明的第一步：对任何符号模式，最优权重向量不过是与输入的带符号和对齐。

值得注意的是，这一证明里只有一步引入了任何松弛。因为恒等式 $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$
是精确的，整个间隙来自用带符号和的均方根（root-mean-square）长度替换其平均长度。每当长度在符号模式之间变化很小时，那条不等式是紧的。对图中的八个点，松弛是 $11\%$（$0.316$ 对 $0.354$）。在二维里，许多铺开良好的单位向量的带符号和，表现得像一个二维高斯（Gaussian）向量，其平均长度是其均方根长度的 $\sqrt\pi/2\approx0.89$ 倍，因此无论 $n$ 如何，松弛都保持在 $11\%$ 附近。然而在二十维里，带符号和的长度由 :numref:`subsec_mdl-thin-shell` 的薄壳（thin shell）现象紧紧集中在其均方根周围，松弛降到大约 $1\%$。

注意 :eqref:`eq_mdl-linear-rademacher` 里缺少什么：输入维数 $d$ 根本没有出现。它只通过 $B$ 与 $r$ 间接进入。在这个界里，线性模型的容量由它的权重范数与输入半径之积支配，无论它在十个特征（feature）上还是在一百万个特征上运作。这给权重衰减（weight decay）（:numref:`sec_weight_decay`）一个干净的理论动机：保持 $\|\mathbf w\|$ 小，会缩小包含训练好模型的函数类。这种与维数无关的行为也不限于线性模型：一个输出权重 $\ell_1$ 范数至多为 $B_1$、隐藏权重向量 $\ell_2$ 范数至多为 $B_2$ 的两层 ReLU 网络，无论其宽度如何，Rademacher 复杂度至多为 $2B_1B_2r/\sqrt n$（练习
:exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`）。

细心的读者可能提出一个自然的异议：命题要求在看见数据*之前*固定半径 $B$，而训练好的权重向量的范数只在训练*之后*才知道。那个异议是有效的，而对一架半径梯子作联合界解决了它。把定理用到每一个半径 $B_j=2^j$，失败概率为
$\delta_j=\delta/(j(j+1))$（它们加起来等于 $\delta$），并在包含拟合权重向量的最小 $B_j$ 处评估界。对
$\|\mathbf w\|>1$，这在复杂度项里至多付出因子 $2$ 的代价，并加上一个温和的 $\sqrt{\log\log\|\mathbf w\|/n}$ 惩罚（练习
:exref:`ex_mdl-concentration-generalization-margin-bound`）。

在我们能把 :eqref:`eq_mdl-linear-rademacher` 变成线性分类器的泛化界之前，还剩一条联系。一致收敛定理需要*损失*类 $\mathcal G$ 的复杂度，而我们的命题界定的是*预测器*类 $\mathcal F$。一个 Lipschitz 损失把二者桥接起来。

**引理（收缩）。** :cite:`Boucheron.Lugosi.Massart.2013`。*设
$\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ 每一个都是 $L$-Lipschitz。则对任何函数类 $\mathcal F$ 与点 $\mathbf x_1,\ldots,\mathbf x_n$，*

$$
\mathbb{E}_{\boldsymbol\varepsilon}\Bigl[\sup_{f\in\mathcal F}\sum_{i=1}^n
 \varepsilon_i\,\phi_i\bigl(f(\mathbf x_i)\bigr)\Bigr]
 \le L\,\mathbb{E}_{\boldsymbol\varepsilon}\Bigl[\sup_{f\in\mathcal F}
 \sum_{i=1}^n\varepsilon_i\,f(\mathbf x_i)\Bigr].
$$
:eqlabel:`eq_mdl-contraction`

用平常的话说，把一个函数类与至多把距离拉伸 $L$ 倍的变换复合，至多把它的 Rademacher 复杂度乘以
$L$。允许每一个 $\phi_i$ 不同，恰恰是监督损失所需要的：在例子 $i$ 处，$\phi_i$ 是映射 $u\mapsto\ell(u,y_i)$，标签 $y_i$ 保持固定。不需要中心化条件，因为给 $\phi_i$ 加上常数 $c$，会把和移动 $c\,\varepsilon_i$，其期望为零。我们陈述收缩引理（contraction lemma）而不给出证明。

一致收敛定理还要求损失有界于 $[0,1]$。常见的训练损失如铰链损失（hinge loss）与逻辑损失（logistic loss）是无界的：在我们的范数有界线性类上它们大约可以达到 $1+Br$，因此直接应用定理需要除以那个最大值，并界定一个重新缩放的损失。对分析更干净的选择，是一个从一开始就有界的损失：施加在分类间隔（margin） $u=yf(\mathbf x)$ 上的*斜坡损失*（ramp loss），

$$
\phi_\gamma(u)=\min\bigl\{1,\max\{0,\,1-u/\gamma\}\bigr\}.
$$

斜坡损失在一次错误上等于 $1$（$u\le0$），一旦预测正确至少达到间隔 $\gamma$（$u\ge\gamma$）就降到 $0$，并在其间线性插值。它处处上界 0-1 损失，并且是 $(1/\gamma)$-Lipschitz，如 :numref:`fig_mdl-gen-ramp-margin` 所示。

![斜坡损失 $\phi_\gamma$（蓝色）作为间隔 $u=yf(\mathbf{x})$ 的函数，连同 0-1 损失 $\mathbf{1}\{u\le0\}$（虚线）。二者除了 $0<u<\gamma$（阴影）之外一致，那里预测正确但未达到间隔，斜坡以斜率 $-1/\gamma$ 下降。](../img/mdl-prob-gen-ramp-margin.svg)
:label:`fig_mdl-gen-ramp-margin`

把 $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$
写成样本上的经验斜坡损失。当每一个输入满足
$\|\mathbf x\|\le r$ 时，把收缩引理与我们的线性类命题结合，把损失类复杂度界定为 $Br/(\gamma\sqrt n)$。
把它代入 :eqref:`eq_mdl-rademacher-bound`，得到一条*间隔界*（margin bound）：
以至少 $1-\delta$ 的概率，对每一个满足 $\|\mathbf w\|\le B$ 的 $\mathbf w$ 同时成立，

$$
P\bigl(y\langle\mathbf w,\mathbf x\rangle\le0\bigr)
 \le \hat R_\gamma(\mathbf w) + \frac{2Br}{\gamma\sqrt n}
 + \sqrt{\frac{\log(1/\delta)}{2n}} .
$$
:eqlabel:`eq_mdl-margin-bound`

左端是真实分类错误率，而右端是训练斜坡损失加上两个可计算项。为了看见这些数的尺度，取一个说明性设定
$Br/\gamma=10$、$n=50{,}000$ 与 $\delta=0.05$（选择这个比值，而不是在某个具体数据集上测量它）。复杂度项是 $0.089$，置信项是 $0.005$，合计 $0.095$。因此，在事先固定 $B=10\gamma/r$ 时，类中任何一个以间隔 $\gamma$ 分开其训练集的线性分类器，都以 $95\%$ 置信度保证真实错误率低于 $9.5\%$。相比之下，强迫一个线性模型以间隔 $\gamma$ 拟合随机标签，会把 $Br/\gamma$ 向上推：过了
$Br/\gamma\approx10.6$，两个惩罚项超过 $0.1$，而在
$Br/\gamma\approx110$ 附近，仅复杂度项就达到 $1$，使界变得空泛。

### 数字中的 Rademacher 复杂度（Rademacher Complexity in Numbers）
:label:`subsec_mdl-coin-flips-code`

因为 :eqref:`eq_mdl-linear-rademacher` 把线性类的经验 Rademacher 复杂度表示为一个期望欧氏范数（Euclidean norm），我们可以通过对随机符号向量取平均来直接估计它。下面我们对 $d=2$、$20$ 与 $1{,}000$ 维中的 $50$ 个单位范数点这样做。我们的松弛分析预言，在二维里估计大约比界
$Br/\sqrt n=1/\sqrt{50}$ 低 $11\%$，而一旦到达二十维，就落在界的大约 $1\%$ 之内。

```{.python .input #mdl-concentration-generalization-coin-flips-in-code}
n, B, num_signs = 50, 1.0, 2000
signs = rng.choice([-1.0, 1.0], size=(num_signs, n))  # rows: sign vectors
for d in (2, 20, 1000):
    X = rng.standard_normal((n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)       # ||x_i|| = r = 1
    sup_corr = B * np.linalg.norm(signs @ X, axis=1) / n  # closed-form sup
    print(f'd = {d:4d}: Monte-Carlo R_S = {sup_corr.mean():.3f}, '
          f'bound B r / sqrt(n) = {B / np.sqrt(n):.3f}')
```

蒙特卡洛（Monte Carlo）估计在平面上落在 $0.125$ 附近，在 $20$ 与 $1{,}000$ 维落在
$0.139$ 与 $0.141$ 之间，紧贴 $0.141$ 的界，正如所预言。把维数从 $20$ 增加到 $1{,}000$，即五十倍，复杂度保持不变。

另一端，是一个丰富到足以*插值*的类，意思是它能在训练样本上精确再现任何标签指派。考虑在 $p=2n$ 个标准高斯特征上的最小二乘（least squares），其中特征矩阵 $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$
把 $n$ 个点的特征向量作为行。使用 :numref:`subsec_mdl-pseudoinverse` 的伪逆（pseudoinverse），解
$\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ 对每一个符号向量 $\boldsymbol\varepsilon$ 返回最小范数插值器（minimum-norm interpolant），按构造在每一种模式上达到相关 $1$。我们的命题告诉我们，需要多大的权重球才能装下所有这些拟合：任何插值每一种符号模式的类都必须有 $\widehat{\mathfrak R}_S\ge1$，
而 :eqref:`eq_mdl-linear-rademacher` 把它界定为 $Br/\sqrt n$，因此任何包含全部插值器的球都必须满足 $Br/\sqrt n\ge1$。实际拟合离这一下限有多近？接下来，我们拟合 $2{,}000$ 个随机符号向量，把它们的权重范数与理论预言
$\sqrt{n/(p-n-1)}$ 相比较（在练习
:exref:`ex_mdl-concentration-generalization-fitting-random-signs` 中导出），并评估包围它们的最小球的 $Br/\sqrt n$。

```{.python .input #mdl-generalization-bounds-rademacher-complexity-in-numbers-1}
p = 2 * n                                     # more features than points
Phi = rng.standard_normal((n, p))
W = np.linalg.pinv(Phi) @ signs.T             # min-norm fit of each sign vector
w_norm = np.linalg.norm(W, axis=0)
r = np.linalg.norm(Phi, axis=1).max()         # input radius: largest row norm
row_norm = np.linalg.norm(Phi, axis=1).mean()
print(f'mean ||w|| = {w_norm.mean():.2f} (predicted '
      f'{np.sqrt(n / (p - n - 1)):.2f}), largest {w_norm.max():.2f}')
print(f'typical fit: mean ||w|| * mean row norm / sqrt(n) = '
      f'{w_norm.mean() * row_norm / np.sqrt(n):.2f}')
print(f'r = {r:.1f}, B r / sqrt(n) with B = largest ||w||: '
      f'{w_norm.max() * r / np.sqrt(n):.1f}')
```

每一个拟合的权重范数接近 $1$，而 $\boldsymbol\Phi$ 的行平均长度接近 $\sqrt p=10$，把一个典型拟合放在
$\|\mathbf w\|r/\sqrt n\approx1.4$。在 $2{,}000$ 种符号模式上，最大权重范数落在 $1.3$ 与 $1.8$ 之间，最长的行落在 $11$ 与 $12.5$ 之间，因此包围全部 $2{,}000$ 个拟合的球具有介于
$2$ 与 $3$ 之间的 $Br/\sqrt n$。插值纯噪声因此只需要理论下限 $1.5$ 到 $3$ 倍的范数：线性类界 $Br/\sqrt n$ 即便在它不再提供信息的体制（regime）里，仍然几乎是紧的。

同样的算术直接适用于神经网络（neural network）。考虑一个给定架构所能表示的全部分类器构成的类。每当在随机符号 $\boldsymbol\varepsilon$ 上训练找到一个几乎在每一点都匹配它们的函数，:eqref:`eq_mdl-rademacher` 中的上确界对那个 $\boldsymbol\varepsilon$ 就接近
$1$；如果这对典型符号向量发生，Rademacher 复杂度本身就接近 $1$。在
:numref:`subsec_random_labels` 里，一个多层感知机（multilayer perceptron, MLP）以零误差拟合其训练图像上的随机标签，复现了 :citet:`zhang2021understanding` 的图像分类实验。（那些实验用十个类别测试了少数几种标记，因此它们是经验证据而不是形式证明。）损失类复杂度的两倍于是接近 $1$，而
:eqref:`eq_mdl-rademacher-bound` 允许任何测试误差。然而同一个网络在真实标签上训练时泛化良好。因此，无论什么支配它的测试误差，对整个函数类的任何最坏情形界都看不见：它依赖于数据、优化器（optimizer），以及训练到达的那个具体解。为了看见那是如何工作的，我们转向一个所学到的解可以闭式分析的模型。

## 插值与双下降（Interpolation and Double Descent）

在 :numref:`subsec_double_descent` 里，我们扫过一个网络的宽度 $h$，其隐藏层（hidden layer）保持冻结在随机初始化（initialization）。测试误差在 $h=n$ 处尖峰，那正是插值首次变得可能、并且隐藏表示的最小奇异值（singular value）坍缩的阈值，然后随着 $h$ 进一步增长再次下降。这里我们在合成数据（synthetic data）上重现那个构造，那里机制的每一块都可以显式计算，并给正文的叙述加上两样成分：拟合权重用奇异值表示的闭式公式，以及把测试误差分解为由真实目标引起的部分与由标签噪声引起的部分。特征是
$\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$，带一个冻结的随机矩阵 $\mathbf V$，称为*随机特征*（random-features）模型
:cite:`Rahimi.Recht.2007`，而我们只拟合线性输出头（linear output head）
$\mathbf w$。第一遍阅读的读者可以跳过这一部分，不会丢失本章的线索。

### 最小范数插值器（The Minimum-Norm Interpolant）
:label:`subsec_mdl-min-norm-interpolant`

为了理解为什么插值阈值（interpolation threshold） $p=n$ 表现得如此戏剧性，让我们把解写成闭式。有 $p$ 个特征与 $n$ 个训练点时，把训练特征向量堆成
$\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ 的行，并拟合
$\mathbf w=\boldsymbol\Phi^+\mathbf y$。在 $p=n$ 以下，这是普通最小二乘（ordinary least squares）；在 $p=n$ 以上，它是欧氏范数最小的插值器（interpolant）。

最小范数插值器并不是许多插值器中的任意选择：它是训练找到的那一个。平方损失的梯度（gradient），$\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$，是训练特征向量的组合，因此从
$\mathbf w=\mathbf 0$ 出发的梯度下降（gradient descent）从不离开 $\boldsymbol\Phi$ 的行空间（row space）。那个行空间里唯一的插值器是 $\boldsymbol\Phi^+\mathbf y$，而梯度下降收敛到它，不对范数加任何惩罚。优化器在许多同样好地拟合数据的解中偏好某一个，这称为它的*隐式偏置*（implicit bias）。

奇异值分解（singular value decomposition, SVD）照亮全部三种体制：阈值以下、阈值处与阈值以上。假设 $\boldsymbol\Phi$ 具有满秩
$q=\min(n,p)$ 以及奇异值分解
$\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$，其中
$\sigma_1\ge\cdots\ge\sigma_q>0$。则伪逆解是

$$
\mathbf w=\boldsymbol\Phi^+\mathbf y=\sum_{i=1}^{q}
 \frac{\langle\mathbf u_i,\mathbf y\rangle}{\sigma_i}\,\mathbf v_i .
$$
:eqlabel:`eq_mdl-svd-interpolant`

$\mathbf y$ 沿左奇异向量（left singular vector） $\mathbf u_i$ 的每一个分量被其奇异值 $\sigma_i$ 除，因此最小奇异值
$\sigma_{\min}=\sigma_q$ 充当最强的放大器。$\mathbf y$ 落在 $\mathbf u_q$ 上的任何分量，以 $1/\sigma_{\min}$ 放大进入 $\mathbf w$，而这种放大同时击中标签噪声，以及特征逼近得很差的那部分真实目标。

当 $p<n$ 时，拟合预测 $\boldsymbol\Phi\mathbf w$ 不过是把
$\mathbf y$ 投影到 $\mathbf u_i$ 的 $p$ 维张成上，把余下部分留作训练残差（residual）。然而在 $p=n$ 处，那 $n$ 个方向张成整个 $\mathbb{R}^n$：拟合变得精确，没有残差留下来吸收表示得很差的分量。一个方的随机 ReLU 特征矩阵几乎必然可逆，却很少*良态*（well conditioned）：它的最小奇异值典型地很小，并且由 :numref:`subsec_mdl-condition-number` 的条件数（condition number）分析，解沿 $\mathbf v_q$ 远远射出。把特征加到 $p=n$ 之外，给矩阵额外的空间去张成 $\mathbb{R}^n$，而 $\sigma_{\min}$ 重新爬升。

过了阈值，只要特征集是嵌套的（$(p+1)$-特征模型保留全部 $p$ 个先前特征并再追加一个），解的范数随着我们添加特征只能下降。这由 :numref:`subsec_double_descent` 的填充论证（padding argument）得出：给新特征赋权重零，把最小范数 $p$-特征插值器变成一个范数相同的有效 $(p+1)$-特征插值器，因此新的最小范数不能更大。注意这一单调性依赖于精确插值。
在 $p=n$ 以下，最小二乘拟合并不插值，而它的范数实际上随 $p$ *增长*：在下面的扫掠里，它从 $p=2$ 处大约 $0.5$ 爬到 $p=15$ 处接近 $2$。

我们的线性类界提示一个沿扫掠值得监视的自然量：*容量乘积*（capacity product）
$\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$，它对应包含拟合权重的最小球的 $Br/\sqrt n$。我们纯粹把它借来作为诊断（diagnostic），而不是作为形式界，因为这次扫掠在无界回归目标上使用平方损失，而不是有界分类损失。过了阈值，特征半径像 $\sqrt p$ 那样增长，而 $\|\mathbf w\|$ 收缩，因此乘积的净行为事先并不显然。

### 一次双下降扫掠（A Double-Descent Sweep）
:label:`subsec_mdl-double-descent-example`

让我们在一个具体问题上观看这些量一起移动。我们从一个 $d=15$ 维中的线性教师（teacher）
$y=\langle\boldsymbol\beta,\mathbf x\rangle$ 抽取 $n=40$ 个训练点，其中
$\|\boldsymbol\beta\|=1$，并带标准差（standard deviation） $0.1$ 的高斯标签噪声。我们构造嵌套的 ReLU 随机特征，并通过 `pinv` 拟合线性头，在 $p=40$ 以下给出最小二乘，在其上给出最小范数插值器。我们把 $p$ 从 $2$ 扫到 $400$，包括 $p=39$、$40$ 与 $41$，以便阈值峰被锐利地分辨。在每一个 $p$ 处，我们记录测试均方误差（mean squared error, MSE）、训练 MSE、$\|\mathbf w\|$、$\sigma_{\min}$ 与容量乘积，连同 :numref:`subsec_mdl-benign-overfitting` 中分析的测试误差的两个分量：*干净部分*（clean part）（拟合无噪声标签的测试误差）与*噪声部分*（noise part）（由标签噪声注入的额外测试误差）。跨 $20$ 次独立试验取中位数，使曲线保持可读。

```{.python .input #mdl-concentration-generalization-double-descent-in-twenty-five-lines}
n, n_test, d_in, p_max, trials, noise = 40, 500, 15, 400, 20, 0.1
p_grid = np.array([2, 5, 10, 15, 20, 25, 30, 35, 38, 39, 40, 41, 42, 45, 50,
                   60, 80, 120, 200, 400])
keys = ('test', 'train', 'norm', 's_min', 'capacity', 'clean', 'noise',
        'ratio_q', 'ratio')
stats = np.zeros((len(keys), trials, len(p_grid)))
ols = np.zeros(trials)                               # least squares on x itself
for tr in range(trials):
    beta = rng.standard_normal(d_in)
    beta /= np.linalg.norm(beta)                     # teacher: y = <beta, x>
    X, X_te = (rng.standard_normal((size, d_in)) for size in (n, n_test))
    y_clean, y_te = X @ beta, X_te @ beta
    y = y_clean + noise * rng.standard_normal(n)     # noisy training labels
    ols[tr] = np.mean((X_te @ np.linalg.lstsq(X, y, rcond=None)[0] - y_te) ** 2)
    V = rng.standard_normal((p_max, d_in)) / np.sqrt(d_in)
    Phi, Phi_te = np.maximum(X @ V.T, 0), np.maximum(X_te @ V.T, 0)
    for j, p in enumerate(p_grid):                   # nested feature prefixes
        F, F_te = Phi[:, :p], Phi_te[:, :p]
        P = np.linalg.pinv(F)                        # least squares / min norm
        w = P @ y
        r = np.linalg.norm(F, axis=1).max()          # feature radius
        _, S, Vt = np.linalg.svd(F, full_matrices=False)
        ratio = ((np.linalg.norm(F_te @ Vt.T, axis=0) ** 2 / n_test)
                 / (S ** 2 / n))                     # test/train feature power
        stats[:, tr, j] = (
            np.mean((F_te @ w - y_te) ** 2),                 # test MSE
            np.mean((F @ w - y) ** 2),                       # training MSE
            np.linalg.norm(w),                               # ||w||
            S.min(),                                         # sigma_min
            np.linalg.norm(w) * r / np.sqrt(n),              # capacity
            np.mean((F_te @ (P @ y_clean) - y_te) ** 2),     # clean part
            noise ** 2 * np.linalg.norm(F_te @ P) ** 2 / n_test,  # noise part
            ratio[-1], ratio.mean())                 # along v_q, average
med = dict(zip(keys, np.median(stats, axis=1)))
```

下面的图在对数轴上画出测试 MSE、解范数与容量乘积的中位数。

```{.python .input #mdl-generalization-bounds-a-double-descent-sweep-1}
d2l.plot([p_grid] * 3 + [[n, n]],
         [med['test'], med['norm'], med['capacity'], [1e-2, 1e2]],
         'number of random features p', 'median over 20 runs',
         legend=['test MSE', '||w||', 'capacity', 'p = n'], xscale='log',
         yscale='log', fmts=('-', 'm--', 'g-.', 'k:'), figsize=(6, 3.5))
```

下面的表在七个有代表性的特征个数处打印完整分解。它的最后两列属于
:numref:`subsec_mdl-benign-overfitting`，最后一行报告直接在原始输入上拟合最小二乘的经典基线（baseline）。

```{.python .input #mdl-generalization-bounds-a-double-descent-sweep-2}
print('   p ' + ' '.join(f'{key:>8}' for key in keys))
for p in (15, 38, 40, 42, 50, 80, 400):
    row = [med[key][p_grid == p][0] for key in keys]
    print(f'{p:4d} ' + ' '.join(f'{v:8.2g}' for v in row))
print(f'least squares on the {d_in} raw inputs: test MSE {np.median(ols):.4f}')
```

这张表最好按三种体制来读：阈值以下、阈值处与阈值以外。

*阈值以下*，模型表现得经典，参数少于训练点。它的测试误差先从 $p=2$ 处大约 $1$ 降到 $p=15$ 附近大约 $0.65$–$0.85$，然后随着 $p$ 接近
$40$ 再次爬升，描出熟悉的经典 U 形曲线。在我们把任何东西与这一体制相比较之前，有两条必要的告诫。第一，即便在它最好的时候，这一经典拟合也是弱的：目标具有方差（variance） $1$（总是预测零的误差），因此 U 形曲线的最小值至多去掉大约三分之一的方差。第二，存在一个好得多的经典模型。因为真实教师在 $15$ 个原始输入上是线性的，那些原始输入上的普通最小二乘具有期望测试误差
$0.01\cdot15/(40-15-1)\approx0.006$（噪声方差乘以 $d=15$ 时的 $d/(n-d-1)$），并由输出的最后一行确认。随机特征模型按设计就处于不利地位：它必须从 ReLU 脊重建一个线性函数，而四十个点对此远远不够。

*在阈值处*，三列齐步移动。训练误差从 $p=38$ 处几倍于 $10^{-3}$ 骤降到大约 $10^{-28}$，精确到浮点精度的插值。同时，最小奇异值降到大约 $0.01$–$0.04$，比 $p=38$ 或 $p=42$ 处小好几倍。因为 :eqref:`eq_mdl-svd-interpolant` 除以
$\sigma_{\min}$，解爆炸：$\|\mathbf w\|$ 跳到 $10$ 与 $30$ 之间，测试 MSE 尖峰到 $10$ 与 $70$ 之间，比 U 形曲线最小值高一到两个数量级（orders of magnitude）。那些范围很宽，因为峰是重尾（heavy-tailed）的，正如一个方的高斯矩阵有 $\mathbb{E}[1/\sigma_{\min}^2]=\infty$；即便 $20$ 次试验上的中位数，也会从一次运行到另一次运行明显涨落。

*阈值以外*，所有尖峰过的东西都回来了。最小奇异值在 $p=400$ 处恢复到大约 $2.8$。正如填充论证所保证的，$\|\mathbf w\|$ 在每一次试验里单调下降（不只是在中位数里），到达大约 $0.4$。测试 MSE 跟随它下降，到 $p=80$ 处大约 $0.2$，到 $p=400$ 处 $0.04$–$0.07$。与此同时，有一列完全沉默：训练误差在 $p=40$ 之后处处坐在零上（直到浮点），因此任何基于训练损失的准则都不能把
$p=42$ 与 $p=400$ 区分开，即便它们的测试误差相差超过一个数量级。解范数、$\sigma_{\min}$ 与容量乘积都清楚地把它们区分开。

那么，这次扫掠实际证明了什么？比戏剧性曲线乍看可能暗示的要少。在嵌套的随机特征族内部，最宽的模型胜过每一个更窄的模型，包括最好的欠参数化（underparameterized）模型，大约十倍，即便远远过了它记住全部标签噪声的那一点。那是一个真实而令人惊讶的现象。然而它仍然以另外十倍输给原始输入上的普通最小二乘。一个插值模型能否胜过一个设定正确的小模型，是一个单独的问题，而这里答案是否定的。

容量乘积在 $p=40$ 处峰值接近 $10$ 到 $35$，并在 $p=400$ 处回落到大约 $1.2$–$1.3$。它跟随测试曲线的形状，但我们不应把它误当成一张泛化证书（generalization certificate）：本节没有定理覆盖无界平方损失，乘积对重新缩放目标并不不变，而 $B$ 是从拟合解读出的，而不是在看见数据之前固定的。

最后，注意标签噪声*并不是*造成峰的原因。用 `noise = 0` 重跑扫掠，产生几乎同样高度的峰，而表表明了为什么：在 $p=40$ 处，测试误差的干净部分已经大于噪声部分，典型地大好几倍。因为线性教师不能写成 ReLU 特征的有限组合，沿 $\mathbf u_q$ 的逼近误差正是 $\sigma_{\min}$ 所除的东西。如果我们把教师换成前十个特征的精确线性组合并去掉噪声，峰就完全消失（练习
:exref:`ex_mdl-generalization-bounds-square-case`）。

### 良性过拟合（Benign Overfitting）
:label:`subsec_mdl-benign-overfitting`

还剩一个谜。在 $p=400$ 处，模型以零残差插值每一个带噪声的训练标签，然而它达到扫掠中最低的测试误差。为什么在那里拟合噪声造成的损害如此之小？

我们可以通过把测试误差拆成两个可计算部分来回答这一点。把带噪声的训练标签写成 $\mathbf y=\mathbf y_0+\boldsymbol\xi$，
其中 $\mathbf y_0$ 是无噪声标签，$\boldsymbol\xi$ 是每个例子方差 $\sigma_\xi^2=0.01$ 的独立噪声。由伪逆的线性，
$\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$，
因此测试预测拆成
$\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$。
因为 $\boldsymbol\xi$ 均值为零，交叉项在期望中消失，留下 $n_{\mathrm{te}}$ 个测试点上期望测试 MSE 的精确分解：

$$
\begin{aligned}
\mathbb{E}_{\boldsymbol\xi}\bigl[\textrm{test error}\bigr]
 &= \underbrace{\frac{1}{n_{\mathrm{te}}}\bigl\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0-\mathbf y_{\mathrm{te}}\bigr\|^2}_{\textrm{clean part}} \\
 &\quad + \underbrace{\frac{\sigma_\xi^2}{n_{\mathrm{te}}}\bigl\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\bigr\|_F^2}_{\textrm{noise part}} .
\end{aligned}
$$

我们表中的 `clean` 与 `noise` 列打印这两项。在
$p=40$ 处，噪声部分大约是 $1$ 到 $4$（标签噪声方差 $0.01$ 的一百倍或更多），而干净部分更大。到
$p=42$ 噪声部分降到几分之一，在 $p=80$ 降到大约 $0.02$，在 $p=400$ 降到略低于 $0.01$。在同一段上，干净部分从峰处大约 $8$–$60$ 降到 $p=400$ 处大约 $0.05$，因此过了阈值的大部分改进来自更好地逼近目标。

为什么除以小奇异值——正是在 $p=40$ 处造成尖峰的机制——在 $p=400$ 处变得几乎无害？由
:eqref:`eq_mdl-svd-interpolant`，沿 $\mathbf u_i$ 的一个噪声分量以 $1/\sigma_i$ 缩放沿 $\mathbf v_i$ 进入权重，并以与测试特征沿 $\mathbf v_i$ 的分量成比例的方式移动一次测试预测。使用
$\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$
连同 $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$，对 $p\ge n$ 的噪声部分取如下有启发的形式

$$
\sigma_\xi^2\cdot\frac1n\sum_{i=1}^{n}
 \frac{\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/n_{\mathrm{te}}}
      {\|\boldsymbol\Phi\mathbf v_i\|^2/n} ,
$$

即噪声方差乘以沿每一个右奇异方向（right singular direction） $\mathbf v_i$ 的均方测试特征能量与均方训练特征能量之比的平均。一个很小的奇异值 $\sigma_i$ 只有在测试输入在同一方向上携带可观能量时才造成麻烦。在 $p=n$ 处，一个很小的 $\sigma_{\min}$ 是四十个训练点的偶然：沿 $\mathbf v_q$，测试特征在均方上典型地比训练特征大数千倍。相比之下，在 $p=400$ 处，一个小的 $\sigma_i$ 标记一个特征对训练点与测试点都很小的方向。表的最后两列确认这一点：`ratio_q`（沿 $\mathbf v_q$）只有大约 $2$，而 `ratio`（对所有方向平均）坐在略低于
$1$，因此小分母被小分子抵消。这就是过拟合（overfitting）被称为*良性*（benign）的意义。注意良性意味着*有界*，而不是零：在 $p=400$ 处，预测仍然携带大约一个带噪声训练标签的方差。

:citet:`Bartlett.Long.Lugosi.Tsigler.2020` 通过输入协方差矩阵（covariance matrix）的两个有效秩（effective rank），使这一现象对线性回归（linear regression）变得精确，练习
:exref:`ex_mdl-concentration-generalization-benign-spectra` 直接计算它们。
在深度神经网络里，特征本身是学到的，它们的谱（spectrum）在整个训练过程中演化，因此一个从第一原理预言训练好网络测试误差的理论仍然遥不可及。本节的每一条形式界，都覆盖一个在看见数据之前选定的类中最坏的函数，而我们部署的预测器，是优化器找到的那个具体解。弥合那个缺口，用依赖于算法与数据、而不仅仅依赖于函数类的保证，是本节留下的核心开放问题。

## 小结

对一个在数据之前固定的单一函数的集中界，并不覆盖一个因为在样本上得分最好而被选中的模型。一致收敛通过同时界定类中每一个函数的估计误差，闭合那个缺口。对一个有限类 $\mathcal F$，
Hoeffding 不等式与联合界以容差 $t$ 下 $\log|\mathcal F|/(2t^2)$ 个额外例子的代价做到这一点。对无穷类，用幽灵样本作对称化，把最坏情形间隙归结为与随机符号的相关，把损失类 Rademacher 复杂度的两倍加到经验风险上。对范数有界线性模型（$\|\mathbf w\|_2\le B$，$\|\mathbf x_i\|_2\le r$），这一复杂度至多为 $Br/\sqrt n$，与维数无关。一致收敛在灵活到足以插值任意符号模式的类上到达边界，例如拟合随机标签的深度网络，那里界变得空泛。我们的随机特征扫掠说明为什么泛化在那一体制里仍能成功：测试误差在 $\sigma_{\min}$ 坍缩处尖峰，并随着最小范数插值器收缩而下降，这些是所学到的解的性质，而不是整个函数类的性质。

## 练习

1. **McDiarmid 不等式。** ● :citet:`McDiarmid.1989` 的不等式把 Hoeffding 的不等式从和推广到具有*有界差分*（bounded differences）的函数。
   假设只改动 $g(x_1,\ldots,x_n)$ 的第 $i$ 个自变量，至多把它的值移动 $c_i$，并且 $X_1,\ldots,X_n$ 独立。则

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   并且同一界对下尾成立。请先接受这一陈述；它的证明使用鞅（martingale）。
    1. 从它恢复独立项 $X_i\in[a_i,b_i]$ 的平均的 Hoeffding 不等式。
    1. 对一个在 $[0,1]$ 上取值的损失类 $\mathcal G$，令 $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$。证明 $\Phi$ 具有有界差分 $c_i=1/n$。把 McDiarmid 不等式与正文的对称化界 $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$ 结合，并导出 :eqref:`eq_mdl-rademacher-bound`。
    1. 对 $[0,1]$ 中的数据，样本均值具有有界差分 $1/n$。构造一个 $[0,1]$ 中奇数样本量 $n$ 的样本，其中改动一个点把样本中位数（sample median）移动 $1$。这对用 McDiarmid 不等式给 :numref:`sec_mdl-statistics` 中中位数的自助法（bootstrap）估计附上误差条，意味着什么？
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

1. **Massart 引理与 $\ell_1$ 球。** ● 有限类的 Massart 引理，以及 $\ell_1$ 有界线性类的 Rademacher 复杂度，都建立在次高斯（sub-Gaussian）变量期望最大值的一条界上。
    1. 设 $Z_1,\ldots,Z_N$ 中心化且为次高斯，方差代理（variance proxy）为 $\sigma^2$，也就是对所有 $\lambda$ 有 $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$，但不一定独立。通过把 $e^{\lambda \mathbb{E}[\max_j Z_j]}$ 界定为 $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ 并对 $\lambda>0$ 优化，证明 $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$。由此推出 Massart 引理，
       $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$，
       对一个在 $[-1,1]$ 上取值的有限类。
    1. 设 $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$，并且对所有 $i$ 有 $\|\mathbf x_i\|_\infty\le r$。
       跟随 :eqref:`eq_mdl-linear-rademacher` 的证明，用对偶 $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$ 代替 Cauchy--Schwarz，并证明
       $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$。
       为什么维数 $d$ 现在进入，并且为什么只是对数地进入？
    1. 令输入落在 $\{-1,+1\}^d$ 中，并令目标权重向量有 $k$ 个非零项，每一项等于 $\pm1$。把 (b) 的界与 :eqref:`eq_mdl-linear-rademacher` 相比较，每一个都用包含目标的最小半径 $B$。当 $d=10^4$ 时，对哪些 $k$，$\ell_1$ 界更小？
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

1. **间隔界。** ● 设 $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$，其中 $\|\mathbf x\|_2\le r$，
   令标签为 $y\in\{-1,+1\}$，并令斜坡损失
   $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ 以固定的 $\gamma>0$
   作用在间隔 $u=yf(\mathbf x)$ 上。
    1. 证明 $\phi_\gamma(yf(\mathbf x))$ 至少是 0-1 损失
       $\mathbf 1\{yf(\mathbf x)\le 0\}$，并且 $\phi_\gamma$ 是
       $(1/\gamma)$-Lipschitz。证明把每一个预测
       $f(\mathbf x_i)$ 乘以固定标签 $y_i$，使
       $\widehat{\mathfrak R}_S(\mathcal F)$ 保持不变。
    1. 把 (a)、收缩引理 :eqref:`eq_mdl-contraction`、
       :eqref:`eq_mdl-rademacher-bound` 与
       :eqref:`eq_mdl-linear-rademacher` 组合成 :eqref:`eq_mdl-margin-bound`。
       对 $n=50{,}000$ 与 $\delta=0.05$，找出使复杂度项与置信项合在一起仍低于
       $0.1$ 的最大比值 $Br/\gamma$。
    1. 界对一个在数据被抽取之前固定的半径 $B$ 成立，而训练好的权重向量的范数只在之后才知道。
       对每一个 $j\ge1$，以半径 $B_j=2^j$ 与置信
       $\delta_j=\delta/(j(j+1))$ 应用界，并对 $j$ 作联合界。
       陈述对一个在看见数据之后选出、满足 $\|\mathbf w\|>1$ 的权重向量成立的界。证明选择半径的自由，在复杂度项里至多付出因子 $2$ 的代价，以及一个阶为 $\sqrt{\log\log\|\mathbf w\|/n}$ 的附加项。
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

1. [code] **拟合随机符号。** ● :numref:`subsec_mdl-coin-flips-code` 的第二个单元在 $p=2n$ 个标准高斯特征上，用
   $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ 拟合 $2{,}000$ 个符号向量
   $\boldsymbol\varepsilon\in\{-1,+1\}^n$，并测量拟合的范数。
    1. 设 $p<n$，并设 $\boldsymbol\Phi$ 具有满列秩。证明相关 $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$
       对符号的期望为 $p/n$。矩阵
       $\boldsymbol\Phi\boldsymbol\Phi^+$ 是一个投影（projection）。
    1. 设 $p>n$，令 $r$ 为 $\boldsymbol\Phi$ 的最大行范数，并令 $B$ 大到使类 $\{\|\mathbf w\|\le B\}$
       包含每一个符号向量的一个插值器。解释为什么 $Br/\sqrt n$ 那时不能小于 $1$。对一个 $p>n+1$ 的标准高斯
       $\boldsymbol\Phi$，
       $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$。
       用这一恒等式预言典型的 $\|\mathbf w\|$，以及典型的 $\|\mathbf w\|$ 乘以 $\boldsymbol\Phi$ 的典型行范数再除以 $\sqrt n$，作为 $p$ 与
       $n$ 的函数。
    1. 对 $p\in\{10,25,45,55,100,400,1000\}$ 用 $n=50$ 重跑该单元
       （对 $p<n$ 打印相关而不是范数），并与 (a) 和 (b) 相比较。当 $p\to\infty$ 时，(b) 的容量值发生什么，为什么使用最大行范数的版本保持在 $1$ 以上？
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

1. [code] **排行榜攻击。** ●● 一份排行榜报告每一个提交的标签向量在 $n=4{,}000$ 个例子的留出集上的 0-1 损失，标签为 $\mathbf y\in\{0,1\}^n$。:citet:`Blum.Hardt.2015` 的*提升攻击*（boosting attack）不使用任务的任何知识：提交 $k$ 个均匀随机标签向量，留下报告损失至多为 $\tfrac12$ 的那些，并提交它们的逐坐标多数表决。在新鲜数据上，多数表决的损失为 $\tfrac12$。
    1. 对均匀随机的 $\mathbf y$ 以及
       $k\in\{10,30,100,300,1000,3000\}$ 实现该攻击，并记录多数表决的报告损失。把它与 $\tfrac12$ 的距离，同 :eqref:`eq_mdl-finite-class` 对一个预先登记的 $k+1$ 个模型池、在 $\delta=0.05$ 处允许的偏离相比较。从哪个 $k$ 起攻击超过这一偏离，它违反了命题的哪一条假设？
    1. :citet:`Blum.Hardt.2015` 证明报告损失是
       $\tfrac12-\Omega(\sqrt{k/n})$，但没有给出常数。用高斯近似启发式地导出它：估计一个被留下的向量与 $\mathbf y$ 的期望超额一致，然后估计大约 $k/2$ 个这样的向量的多数在一个坐标上正确的概率。把常数与 (a) 的测量相比较。
    1. :citet:`Blum.Hardt.2015` 的 *Ladder* 机制只在一次提交把已发布的最好分数提高超过一步 $\eta$ 时才发布新分数，把它四舍五入到 $\eta$ 的倍数，否则重复先前的分数。对抗 Ladder，攻击者只能留下那些降低了已发布分数的向量。对
       $\eta\in\{0.005,0.01\}$ 与 $k\in\{100,1000,3000\}$ 实现二者。多数表决现在能降到 $\tfrac12$ 以下多远，这与 (a) 的偏离相比如何？
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

1. [code] **方阵情形。** ● 使用 :numref:`subsec_mdl-double-descent-example` 中双下降实验的扫掠。
    1. 从存储的范数表明，嵌套单调性在阈值以下失败，并解释为什么填充论证在那里不适用。
    1. 在 $p=n$ 处，沿 :eqref:`eq_mdl-svd-interpolant` 分解 $\mathbf w$。
       作为试验上的中位数，报告最小奇异方向的系数
       $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$，紧挨着 $\|\mathbf w\|$。这一个方向携带范数的哪一份？
    1. 用 `noise = 0` 重跑扫掠。然后把教师换成目标
       $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$，它是前十个特征的精确组合，其中 $\|\mathbf c\|=1$
       且没有噪声。描述两条曲线。在每一种情形里，$\sigma_{\min}$ 除的是什么？当目标只用十个特征时，为什么最小范数插值器随着特征被添加而变得*更差*？
    1. 给 (c) 的目标加上标准差 $0.1$ 的标签噪声。
       测试误差现在在哪里最高，峰与噪声方差相比如何，误差在哪里最低？
   :exlabel:`ex_mdl-generalization-bounds-square-case`

1. [extended] **良性谱。** ●●
   :citet:`Bartlett.Long.Lugosi.Tsigler.2020` 刻画线性回归中最小范数插值器何时具有小的超额风险（excess risk），即 :numref:`subsec_mdl-benign-overfitting` 用文字描述的机制。令
   $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$，其中
   $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ 且
   $\lambda_1\ge\lambda_2\ge\cdots$，令
   $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$，其中
   $\xi\sim\mathcal N(0,\sigma^2)$，把 $n<p$ 个训练输入堆成
   $\mathbf X\in\mathbb R^{n\times p}$，并令
   $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$。超额风险是
   $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$。
    1. 证明它对噪声的期望是偏差（bias）项
       $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$ 与方差项
       $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$ 之和，其中
       $\mathbf P=\mathbf X^+\mathbf X$。实现这两项；不需要测试集。
    1. 论文的有效秩是
       $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ 与
       $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$。以
       $k^*$ 为满足 $\rho_k\ge bn$ 的最小 $k$，方差项在常数以内是 $\sigma^2(k^*/n+n/\varrho_{k^*})$ 阶；取 $b=1$。使用
       $n=100$、$\sigma=1$、五个 $\lambda_i=1$ 的强方向（其中包含一个单位范数的 $\boldsymbol\theta^*$），以及 $q$ 个弱方向，每一个 $\lambda_i=1/q$，对 $q\in\{100,300,10^3,3\cdot10^3,10^4\}$。
       把测得的方差与 $\sigma^2(k^*/n+n/\varrho_{k^*})$ 相比较。在 $q=100$ 处发生什么，为什么？
    1. 用在 $p=40n$ 处截断的幂律谱 $\lambda_i=i^{-\alpha}$ 重复，对 $\alpha\in\{0.5,1,2\}$、$\boldsymbol\theta^*=\mathbf e_1$
       与 $n\in\{50,100,200,400\}$。对哪些谱，超额风险随 $n$ 下降？对其余的，是偏差还是方差失败，并且 $\rho_0/n$、$k^*/n$ 与 $n/\varrho_{k^*}$ 如何表明这一点？
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

1. **范数，而不是宽度：一个两层网络。** ●● 设
   $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$
   且
   $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$，
   在满足 $\|\mathbf x_i\|\le r$ 的点上。
    1. 证明 $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$。
    1. 证明 $\mathcal F_2$ 包含在 $\mathcal F_1\cup(-\mathcal F_1)$ 的凸包（convex hull）的 $B_1$ 倍之内，并且取一个类的凸包并不改变它的经验 Rademacher 复杂度。提示：
       $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$。
    1. 利用 $0\in\mathcal F_1$，证明
       $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$，
       并得出 $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$。
    1. 宽度 $h$ 不出现在界中。关于两层上的权重衰减，这个界说了什么？为什么它不能解释 :numref:`subsec_random_labels` 的随机标签实验？
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

[讨论](https://d2l.discourse.group/t/36863)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.10]{.kicker}

泛化界、对称化与 Rademacher 复杂度（Generalization Bounds, Symmetrization, and Rademacher Complexity）<br>**一致收敛 · 联合界 · 幽灵样本对称化 · Rademacher 复杂度 · 间隔界 · 双下降与良性过拟合**
:::
:::

::: {.slide title="1,000 枚公平硬币中最好的一枚显示出 66 次正面（The Best of 1,000 Fair Coins Shows 66 Heads）"}
[动机与选择偏差]{.kicker}

::: {.cols .vc}
::: {.col}
- **事先点名的一枚硬币（$m = 100$ 次抛掷）：** 由 Hoeffding 不等式，一枚公平硬币以至少 $95\%$ 的概率（精确为 $99.3\%$）落在 $50 \pm 13.6$ 次正面（$[37, 63]$）之内。
- **选出 $k = 1{,}000$ 枚公平硬币的赢家：** 尽管每一枚单独硬币超过 $63$ 次正面的概率只有 $0.0033$，在 $1{,}000$ 枚硬币里大约期望有 $3.3$ 枚越过那个阈值。
- **纯粹涨落看起来像信号：** 获胜硬币典型地显示出 **$66$ 次正面**（$90\%$ 的试验里为 $[64, 69]$），即便每一枚硬币都完全公平。
:::

::: {.col .fig}
![](../img/mdl-prob-gen-best-of-many.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在模型选择中模拟赢家诅咒（Simulating the Winner's Curse in Model Selection）"}
[经验验证]{.kicker}

把 $1{,}000$ 枚硬币的实验重复 $2{,}000$ 次表明，单硬币 $95\%$ 置信带一旦用到事后赢家上，几乎每次都失败（$96\%\text{--}97\%$）：

@!mdl-generalization-bounds-the-best-of-many-coins

- **验证集是抛硬币锦标赛：** 每一个超参数配置或训练检查点（checkpoint）是一枚硬币，每一个验证例子是一次抛掷。
- **颠倒选择与抽样的顺序：** 当我们在看见样本 $S$ *之后*挑选 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ 时，我们系统地收获最有利的向下涨落。
:::

::: {.slide title="从逐点集中到一致收敛（From Pointwise Concentration to Uniform Convergence）"}
[函数类上的上确界]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bigl\lvert\hat{R}_S(\hat{f}) - R(\hat{f})\bigr\rvert \le \sup_{f \in \mathcal{F}} \bigl\lvert\hat{R}_S(f) - R(f)\bigr\rvert$$

- **为什么逐点界失败：** 因为 $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ 依赖于 $S$，它系统地挑出经验风险中最大的向下凹陷。
- **一致收敛的补救：** 同时界定全部 $f \in \mathcal{F}$ 上的上确界，认证每一个候选，包括 $\hat{f}(S)$。
:::

::: {.col .fig}
@fig:ch36-prob-uniform-sup
:::
:::
:::

::: {.slide title="有限函数类与联合界（Finite Function Classes and the Union Bound）"}
[搜索的对数代价]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sup_{f \in \mathcal{F}} \bigl\lvert\hat{R}_S(f) - R(f)\bigr\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$$

- **搜索的对数惩罚：** 在 Hoeffding 的指数尾部下，在 $n = 10{,}000$ 个例子上搜索 $\lvert\mathcal{F}\rvert$ 个固定模型，把 $95\%$ 带温和地从 $\pm 1.36\%$（$1$ 个模型）加宽到 $\pm 2.38\%$（$2{,}000$ 个模型）与 $\pm 2.96\%$（$10^6$ 个模型）。
- **多项式尾部崩塌：** 在切比雪夫的 $1/n$ 尾部下，对 $2{,}000$ 个模型作联合界给出空泛的 $\pm 100\%$ 界。
:::

::: {.col .fig}
@fig:ch36-prob-union-log-cost
:::
:::
:::

::: {.slide title="陷阱：自适应排行榜打破联合界（Pitfall: Adaptive Leaderboards Break the Union Bound）"}
[非自适应查询对自适应查询]{.kicker}

::: {.cols .vc}
::: {.col}
- **非自适应池（$\sqrt{\log k / n}$）：** 在看见留出分数*之前*固定全部 $k$ 个候选，即便对 $k = 10^6$ 也保持对数联合界。
- **自适应 Blum–Hardt 攻击（$\sqrt{k / n}$）：** 每次查询之后检查排行榜，让攻击者提交 $k$ 个随机抛硬币向量，留下误差 $\le 1/2$ 的那些，并取它们的多数表决——把留出误差驱到 $\frac{1}{2} - \Omega(\sqrt{k/n})$，而真实误差保持 $50\%$。
:::

::: {.col .fig .big}
@fig:ch36-prob-leaderboard-attack
:::
:::
:::

::: {.slide title="Rademacher 复杂度：与抛硬币噪声的相关（Rademacher Complexity: Correlation with Coin-Flip Noise）"}
[度量无穷函数类]{.kicker}

::: {.cols .vc}
::: {.col}
$$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_{i=1}^n \varepsilon_i\,f(\mathbf{x}_i)\Biggr]$$

- **操作性丰富程度度量：** 度量 $\mathcal{F}$ 能在观测输入 $S$ 上与随机抛硬币符号 $\varepsilon_i \in \{\pm 1\}$ 对齐得有多好。
- **三个容量档：** 单点 $\{f\}$ 有 $\widehat{\mathfrak{R}}_S = 0$；两个常数 $\{\pm 1\}$ 有 $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$；一个在 $[-1, 1]$ 中打散（shatter）的类有 $\widehat{\mathfrak{R}}_S = 1.0$。
:::

::: {.col .fig}
@fig:ch36-prob-rademacher-noise
:::
:::
:::

::: {.slide title="各类上的 Rademacher 复杂度谱（The Rademacher Complexity Spectrum Across Classes）"}
[从单点到打散类]{.kicker}

Rademacher 复杂度从一个固定函数的零，平滑地缩放到一个在 $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$ 上记忆任意符号模式的类的 $1$：

| 函数类 $\mathcal{F}$ | 经验 Rademacher 复杂度 $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | 随样本量 $n$ 的缩放 |
| :--- | :--- | :--- |
| **单点类** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | 恒为 $0$（没有选择） |
| **两个常数** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | 以速率 $O(n^{-1/2})$ 收缩 |
| **有限类** 在 $[-1, 1]$ 中 | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$（**Massart 引理**） | 对 $\lvert\mathcal{F}\rvert$ 对数，$O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |
| **VC 二元类** 在 $\{-1, +1\}$ 中 | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | 由 VC 维 $d_{\mathrm{VC}}$ 控制 |
| **所有函数** 映到 $[0, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | 常数 $\frac{1}{2}$（没有泛化） |
| **所有函数** 映到 $[-1, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$（在互异的 $\mathbf{x}_i$ 上） | 常数 $1$（完全记忆） |
:::

::: {.slide title="定理：经由 Rademacher 复杂度的一致收敛（Theorem: Uniform Convergence via Rademacher Complexity）"}
[无穷类的泛化界]{.kicker}

为了界定泛化风险，我们把 Rademacher 复杂度用到 **$[0, 1]$ 取值的损失类** $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$ 上。在样本量为 $n$ 的独立同分布样本 $S$ 上，以至少 $1 - \delta$ 的概率，对每一个 $g \in \mathcal{G}$ 同时成立：

$$R(g) \le \hat{R}_S(g) + 2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$$

- **依赖数据的经验形式：** 第二次应用 McDiarmid 不等式，用可计算的样本统计量 $\widehat{\mathfrak{R}}_S(\mathcal{G})$ 替换总体平均 $\mathfrak{R}_n(\mathcal{G})$，代价是把置信项加宽到 $3\sqrt{\frac{\log(2/\delta)}{2n}}$。
- **二元 $0\text{--}1$ 分类的精确关系：** 对预测器 $f(\mathbf{x}) \in \{-1, +1\}$ 与标签 $y \in \{-1, +1\}$，$0\text{--}1$ 损失是 $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$。因为 $-\varepsilon_i y_i$ 与 $\varepsilon_i$ 具有完全相同的分布，$\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$ 且 $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$。
:::

::: {.slide title="对称化证明：幽灵样本与符号交换（Proof by Symmetrization: Ghost Sample and Sign Swaps）"}
[三步对称化论证]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_S\Bigl[\sup_{g \in \mathcal{G}}\bigl(R(g) - \hat{R}_S(g)\bigr)\Bigr] \le 2\,\mathfrak{R}_n(\mathcal{G})$$

- **1. 幽灵样本 $S'$：** 由 Jensen 不等式（Jensen's inequality），把期望 $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ 拉到上确界之外。
- **2. 可交换的符号交换（$z_i \leftrightarrow z'_i$）：** 把每一个差 $g(z'_i) - g(z_i)$ 乘以独立的 Rademacher 符号 $\varepsilon_i \in \{\pm 1\}$，并把上确界拆成 $2\,\mathfrak{R}_n(\mathcal{G})$。
:::

::: {.col .fig}
@fig:ch36-prob-symmetrization-ghost
:::
:::
:::

::: {.slide title="线性模型 Rademacher 复杂度的几何（Geometry of Rademacher Complexity for Linear Models）"}
[范数有界线性预测器]{.kicker}

::: {.cols .vc}
::: {.col}
- **范数有界线性类：** 考虑 $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$，样本输入满足 $\|\mathbf{x}_i\|_2 \le r$。
- **经由 Cauchy–Schwarz 的精确内部上确界：** 由内积的线性，$\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$，当 $\mathbf{w}^*$ 沿带符号向量和 $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ 指向时达到最大：
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$
:::

::: {.col .fig}
![](../img/mdl-prob-gen-rademacher.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="与维数无关的线性 Rademacher 复杂度（Dimension-Free Linear Rademacher Complexity）"}
[证明 $R_S(\mathcal F)\le Br/\sqrt n$]{.kicker}

经由 Jensen 不等式（$\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$），用均方根范数界定 $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ 的期望欧氏范数，得到一个闭式上界：

$$\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr] \le \sqrt{\sum_{i=1}^n \sum_{j=1}^n \mathbb{E}[\varepsilon_i \varepsilon_j]\,\langle\mathbf{x}_i, \mathbf{x}_j\rangle} = \sqrt{\sum_{i=1}^n \|\mathbf{x}_i\|_2^2} \le r\sqrt{n} \implies \widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$$

- **独立符号的正交性：** 每一个交叉项 $i \neq j$ 消失，因为 $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$，而 $\varepsilon_i^2 = 1$。
- **环境维数 $d$ 完全缺席：** 无论 $\mathbf{x}_i$ 住在 $\mathbb{R}^{10}$ 还是 $\mathbb{R}^{10^6}$，复杂度只由范数乘积 $Br$ 支配，这为 **$L_2$ 权重衰减**提供理由。
- **推广到两层 ReLU 网络：** 对 $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$，其中 $\|\mathbf{w}\|_1 \le B_1$ 且 $\|\mathbf{v}_j\|_2 \le B_2$，$\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$，与隐藏宽度 $h$ 无关。
:::

::: {.slide title="Talagrand 收缩引理与间隔界（Talagrand's Contraction Lemma and Margin Bounds）"}
[从实值得分到分类风险]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl(y\langle\mathbf{w}, \mathbf{x}\rangle \le 0\bigr) \le \hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$$

- **斜坡损失 $\phi_\gamma(u)$：** 处处上界 $0\text{--}1$ 阶跃损失，并且在 $[0, \gamma]$ 上是 $(1/\gamma)$-Lipschitz。
- **Talagrand 收缩：** 把线性 Rademacher 复杂度 $Br/\sqrt{n}$ 乘以 $1/\gamma$，证明大间隔 $\gamma / B$ 在任何维数 $d$ 下都认证低测试误差。
:::

::: {.col .fig}
@fig:ch36-prob-ramp-margin
:::
:::
:::

::: {.slide title="与维数无关复杂度的蒙特卡洛验证（Monte Carlo Verification of Dimension-Free Complexity）"}
[代码中的经验 Rademacher 复杂度]{.kicker}

对 $n = 50$ 个单位向量（$B = r = 1$），在维数 $d \in \{2, 20, 1000\}$ 上，把精确上确界 $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$ 对 $2{,}000$ 个随机符号向量取平均，确认我们的理论：

@!mdl-concentration-generalization-coin-flips-in-code

- **为什么界在高维变得更锐：** 我们证明里唯一的不等式是 Jensen 的 $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$。在 $d = 2$ 时，二维高斯的平均长度是其均方根长度的 $\frac{\sqrt{\pi}}{2} \approx 0.89$（$0.125$ 对 $0.141$）；在 $d \ge 20$ 时，薄壳范数集中（§{sec_mdl-concentration-generalization}）使 $\|\mathbf{s}\|_2$ 在符号模式之间几乎恒定，把松弛降到 $< 1\%$。
:::

::: {.slide title="一致收敛在何处停止：拟合随机标签（Where Uniform Convergence Stops: Fitting Random Labels）"}
[插值边界]{.kicker}

当一个模型族过参数化（overparameterized）（$p = 2n = 100$ 个标准高斯特征作用在 $n = 50$ 个点上），并能经由 $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$ 插值每一个随机符号向量 $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ 时，会发生什么？

@!mdl-generalization-bounds-rademacher-complexity-in-numbers-1

- **插值噪声迫使 $Br/\sqrt{n} \ge 1$：** 因为 $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ 在每一种符号模式上达到相关 $1$，任何包含这些插值器的权重球 $\|\mathbf{w}\|_2 \le B$ 都有 $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ 以及 $Br/\sqrt{n} \approx 2.4 > 1$。
- **Zhang 等人（2017）的随机标签谜题：** 因为深度神经网络能以零训练误差拟合随机标签，对无约束架构类有 $2\mathfrak{R}_n(\mathcal{G}) \approx 1$，使对整个类的一致收敛界变得空泛：泛化依赖于优化器选出的那个具体解。
:::

::: {.slide title="最小范数插值与 SVD 谱（Minimum-Norm Interpolation and the SVD Spectrum）"}
[双下降的解析机制]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^{\min(n,p)} \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\,\mathbf{v}_i$$

- **为什么 $p = n$ 爆炸：** 在插值阈值 $p = n$ 处，残差消失，而一个方的随机矩阵具有很小的奇异值 $\sigma_n \ll 1$，把 $1/\sigma_n$ 与 $\|\mathbf{w}\|_2$ 吹大。
- **为什么 $p \gg n$ 恢复：** 添加特征抬升 $\sigma_n$，并单调收缩最小范数插值器（$\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$）。
:::

::: {.col .fig}
@fig:ch36-prob-svd-interpolant
:::
:::
:::

::: {.slide title="在随机 ReLU 特征上模拟双下降（Simulating Double Descent on Random ReLU Features）"}
[代码中的三种体制]{.kicker}

::: {.cols .vc}
::: {.col}
- **设定（$n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$）：** 跨 $20$ 次试验扫过 $p \in [2, 400]$ 个嵌套随机 ReLU 特征，描出完整的双下降曲线。
- **欠参数化（$p < 40$）：** 经典 U 形曲线在 $p = 15$ 附近下探（$\mathrm{MSE} \approx 0.7$），然后在 $\|\mathbf{w}\|_2$ 增长的同时朝阈值上升。
- **插值峰（$p = n = 40$）与第二次下降（$p > 40$）：** 测试 MSE 在 $p = 40$ 处尖峰到大约 $10\text{--}70$，比 U 形曲线最小值高一到两个数量级，然后随着 $\|\mathbf{w}\|_2$ 收缩到 $0.4$，单调降到 $p = 400$ 处的 $\approx 0.06$。
:::

::: {.col .fig}
@!mdl-generalization-bounds-a-double-descent-sweep-1
:::
:::
:::

::: {.slide title="解剖双下降扫掠表（Dissecting the Double-Descent Sweep Table）"}
[奇异值、范数与基线]{.kicker}

检查 $p \in \{15, 38, 40, 42, 50, 80, 400\}$ 上全部九个诊断量，揭示三个必要的细微之处：

@!mdl-generalization-bounds-a-double-descent-sweep-2

- **训练误差在 $p = 40$ 之后失明：** 对每一个 $p \ge 40$，训练 MSE 是浮点零（$\sim 10^{-28}$），然而测试 MSE 从 $p = 40$ 到 $400$ 下降超过 $100\times$，由 $\sigma_{\min}$（$0.02 \to 2.8$）与 $\|\mathbf{w}\|_2$（$10$–$30 \to 0.4$）跟踪。
- **仅目标设定错误就触发尖峰：** 即便在 $p = 40$ 处，无噪声的 `clean` 误差也超过 `noise` 误差，因为线性教师被 $40$ 个 ReLU 脊沿 $\mathbf{u}_n$ 逼近得很差。
- **设定正确的小模型仍然胜出：** 尽管 $p = 400$ 胜过每一个更小的 ReLU 模型，直接在 $15$ 个原始输入上的普通最小二乘达到 $\mathrm{MSE} \approx 0.006$，又低 $10\times$。
:::

::: {.slide title="插值拟合的偏差–方差分解（Bias–Variance Decomposition of Interpolating Fits）"}
[干净误差对噪声误差]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\boldsymbol{\xi}}\bigl[\mathrm{MSE}_{\mathrm{test}}\bigr] = \frac{1}{n_{\mathrm{te}}}\bigl\|\boldsymbol{\Phi}_{\mathrm{te}}\boldsymbol{\Phi}^+\mathbf{y}_0 - \mathbf{y}_{\mathrm{te}}\bigr\|_2^2 + \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|_2^2 / n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|_2^2 / n}$$

- **$\boldsymbol{\Phi}^+$ 的线性：** 写成 $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$，把无噪声目标逼近误差与标签噪声放大分开。
- **平均能量比：** 对 $p \ge n$，噪声误差等于 $\sigma_\xi^2$ 乘以 $n$ 个奇异方向上测试对训练特征能量比的平均。
:::

::: {.col .fig}
@fig:ch36-prob-clean-vs-noise
:::
:::
:::

::: {.slide title="为什么过拟合在大宽度处变得良性（p >> n）（Why Overfitting Becomes Benign at Large Width (p >> n)）"}
[测试对训练特征能量比]{.kicker}

::: {.cols .vc}
::: {.col}
- **阈值 $p = n = 40$（灾难性）：** $\mathbf{v}_n$ 是 $40$ 个训练点上的一次偶然夹紧（$\sigma_{\min}^2/n \approx 10^{-5}$），而测试输入携带 $O(1)$ 能量，给出 $\sim 10^4\times$ 的能量比。
- **宽极限 $p = 400$（良性过拟合）：** 标签噪声被吸收到低方差方向里，那里测试输入*也*具有小投影，使平均能量比保持 $\approx 0.9\times$。
:::

::: {.col .fig .big}
@fig:ch36-prob-benign-directions
:::
:::
:::

::: {.slide title="诊断对证书：一致界的极限（Diagnostic vs. Certificate: Limits of Uniform Bounds）"}
[理论认证什么，以及什么仍然开放]{.kicker}

我们如何把 Rademacher 间隔界 $\frac{Br}{\gamma\sqrt{n}}$ 与经验双下降扫掠调和起来？

- **为什么 $B$ 不能简单地事后插入：** 线性 Rademacher 界要求范数半径 $B$ 在观测 $S$ *之前*固定。为了覆盖一个依赖数据的范数 $\|\hat{\mathbf{w}}\|_2$，**结构风险最小化**（structural risk minimization）对一架几何半径梯子 $B_j = 2^j$ 作联合界，失败预算为 $\delta_j = \frac{\delta}{j(j+1)}$（$\sum_{j=1}^\infty \delta_j = \delta$），在 $\|\hat{\mathbf{w}}\|_2$ 上至多付出因子 $2$，外加一个 $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$ 的置信项。
- **容量乘积何时是诊断而不是界：** 在我们的回归扫掠里，$\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ 跟踪测试 MSE 的峰与下降（$15 \to 1.2$），解释最小范数插值器落在*哪一个*子类里，即便无界平方损失落在 $[0, 1]$ 损失定理之外。
- **深度学习理论的开放前沿：** 一致收敛界定预先指定的类 $\mathcal{F}$ 中*最坏*的函数，而现代过参数化训练依赖**优化器的隐式偏置**（例如最小范数或最大间隔），从一个大到足以拟合噪声的类中选出一个良性解。
:::

::: {.slide title="比较泛化框架（Comparing Generalization Frameworks）"}
[单一模型、有限池、线性间隔、插值体制]{.kicker}

| 设定 | 复杂度度量 | 泛化间隙界 / 缩放 | 关键要求或限制 |
| :--- | :--- | :--- | :--- |
| **单一固定模型** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$ 必须在抽取测试集 $S$ *之前*固定 |
| **有限候选池** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | 池 $\mathcal{F}$ 必须非自适应（没有排行榜反馈） |
| **一般无穷类** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 需要损失有界于 $[0, 1]$ 以及独立同分布数据 |
| **线性间隔分类器** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 与维数无关；一旦 $Br/\gamma \gtrsim \sqrt{n}$ 就空泛 |
| **两层 ReLU 网络** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | 由 $\ell_1 \times \ell_2$ 路径范数（path norm）控制 | 与宽度无关，但训练后的范数常常超过 $\sqrt{n}$ |
| **最小范数插值器** | $\sigma_{\min}(\boldsymbol{\Phi})$ 与有效秩 | 噪声误差 $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | 依赖算法；在 $p = n$ 处尖峰，对 $p \gg n$ 良性 |
:::

::: {.slide title="概念检查：一致收敛与双下降（Concept Check: Uniform Convergence and Double Descent）"}
[检验你的理解]{.kicker}

1. **把超参数网格加倍的样本代价：** 使用有限类联合界 $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$，每当你把候选模型个数 $\lvert\mathcal{F}\rvert$ 加倍时，需要多少额外验证例子才能保持容差 $t = 0.01$？
2. **插值分类器的 Rademacher 复杂度：** 假设一个二元分类器族 $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ 能打散（拟合训练集 $S$ 上的每一种符号模式 $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$）。$\widehat{\mathfrak{R}}_S(\mathcal{F})$ 以及由此得到的 Rademacher $0\text{--}1$ 风险界是什么？
3. **区分两个零训练误差拟合：** 在我们的随机特征扫掠里，$p = 42$ 与 $p = 400$ 都达到训练 MSE $\approx 10^{-28}$。说出 SVD 分析中把它们的泛化行为分开的三个量。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 把 $\lvert\mathcal{F}\rvert$ 加倍，给 $\log\lvert\mathcal{F}\rvert$ 加上 $\log 2 \approx 0.693$，需要 $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ 个额外验证例子，无论当前池的大小如何。
2. 因为 $\mathcal{F}$ 精确匹配每一个 $\boldsymbol{\varepsilon}$，$\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$。对 $0\text{--}1$ 损失类 $\mathcal{G}$，$\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$，因此复杂度惩罚 $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$（$100\%$）使界变得空泛。
3. 从 $p = 42$ 到 $p = 400$：(1) 解范数 $\|\mathbf{w}\|_2$ 从 $\sim 5$ 降到 $0.4$；(2) 最小奇异值 $\sigma_{\min}$ 从 $\sim 0.08$ 升到 $2.8$；(3) 沿 $\mathbf{v}_{\min}$ 的测试对训练特征能量比从 $\sim 500$–$800$ 降到 $\sim 2$。
:::
:::

::: {.slide title="小结：泛化与双下降（Summary: Generalization and Double Descent）"}
[要点]{.kicker}

| 概念 | 数学形式 | 统计学与深度学习中的角色 |
| :--- | :--- | :--- |
| **一致收敛** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | 保护依赖数据的模型选择 $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ |
| **有限类联合界** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | 搜索 $\lvert\mathcal{F}\rvert$ 个固定模型只花费 $\log\lvert\mathcal{F}\rvert$，多亏指数尾部 |
| **Rademacher 复杂度** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | 幽灵样本对称化把泛化间隙归结为拟合随机符号 |
| **线性与间隔界** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$；$R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | 容量依赖于范数乘积 $Br/\gamma$，而不是维数 $d$ |
| **SVD 插值峰** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | $p = n$ 处 $\sigma_{\min}$ 的坍缩使 $\|\mathbf{w}\|_2$ 与测试误差爆炸 |
| **良性过拟合** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | 对 $p \gg n$，噪声被吸收到低能量方向里，那里测试特征也小 |
:::
