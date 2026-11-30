```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 分类中的泛化（Generalization in Classification）
:label:`chap_classification_generalization`

我们的 Fashion-MNIST 分类器（classifier）在 $10{,}000$ 张验证（validation）图像上达到大约 $83\%$ 的准确率（accuracy）。若把这个数字当作对未来服装表现的保证，可以信任到什么程度？有两道根本的障碍：

1. **有限样本不确定性与测试集复用（finite-sample uncertainty and test-set reuse）：**即便一份全新的测试集（test set）只有 $n = 10{,}000$ 张图像，它也不过是一次有限的随机样本；更糟的是，在真实的开发中，我们比较模型（model）、调节超参数（hyperparameter）时，会反复查阅同一份评估划分（evaluation split）。
2. **记忆与学习（memorization vs. learning）：**在高维情形下，每一张训练（training）图像都互不相同，查找表记忆器（lookup-table memorizer）可以达到 $100\%$ 的训练准确率，却在每一张新图像上随机猜测。为什么一个*线性*分类器较低的训练误差（training error）能够保证较低的总体误差（population error），而记忆器为零的训练误差却什么也保证不了？

:numref:`sec_generalization_basics` 曾对回归（regression）中的过拟合（overfitting）与验证划分（validation split）作过定性介绍。本节则把分类（classification）中的泛化（generalization）做成定量的：我们为大小为 $n$ 的测试集推导精确的与渐近（asymptotic）的置信区间（confidence interval），量化选择偏差（selection bias）与自适应过拟合（adaptive overfitting）在测试集复用下如何抬高分数，并从统计学习理论（statistical learning theory）引入 VC 维（VC dimension）与一致收敛（uniform convergence）。

```{.python .input #generalization-classification-the-test-set-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #generalization-classification-the-test-set-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #generalization-classification-the-test-set-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #generalization-classification-the-test-set-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

## 测试集（The Test Set）

### 经验误差与总体误差（Empirical and Population Error）

在抽取一份独立的测试集 *之前*，先固定单个分类器 $f$。该测试集 $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ 独立同分布（independent and identically distributed, i.i.d.）地来自总体分布（population distribution）$P(X, Y)$。它在 $\mathcal{D}$ 上的*经验误差*（empirical error）与真实的*总体误差*分别是

$$\epsilon_\mathcal{D}(f) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\left(f(\mathbf{x}^{(i)}) \neq y^{(i)}\right), \qquad \epsilon(f) = P\left(f(X) \neq Y\right).$$

因为 $f$ 是事先固定的，每一个误差指示 $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ 都是一枚独立的 $\mathrm{Bernoulli}(\epsilon(f))$ 硬币，均值为 $\epsilon(f)$，方差（variance）为 $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$。因此，测试误差（test error）$\epsilon_{\mathcal{D}}(f)$ 是无偏估计量（unbiased estimator）（$\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$），其标准误（standard error）为

$$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \leq \frac{0.5}{\sqrt{n}}.$$

对我们的 Fashion-MNIST 分类器（$\epsilon(f) \approx 0.17$），在 $n = 10{,}000$ 张测试图像上，标准误是 $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$（$0.38$ 个百分点）。注意 $1/\sqrt{n}$ 这一缩放定律（scaling law）：要把测量的不确定性减半，需要*四倍*数量的测试样本。

### 置信区间与 Hoeffding 不等式（Confidence Intervals and Hoeffding's Inequality）

要把标准误换成一个 $95\%$ 置信区间 $\epsilon_{\mathcal{D}}(f) \pm r$，我们有两件工具：

1. **渐近正态区间（asymptotic normal interval）：**由中心极限定理（Central Limit Theorem），当 $n$ 很大时，$\epsilon_{\mathcal{D}}(f)$ 近似为正态（normal），以概率 $\approx 0.95$ 落在 $\epsilon(f)$ 的 $1.96$ 个标准误之内：
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   在 $\epsilon \approx 0.17$ 且 $n = 10{,}000$ 时，$95\%$ 正态半径是 $1.96 \times 0.0038 \approx 0.007$（$\pm 0.7$ 个百分点）；在最坏情形（$\epsilon = 1/2$）下，要保证 $95\%$ 半径 $\leq 0.01$，需要 $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ 个样本。这是解读 MNIST、Fashion-MNIST 与 CIFAR-10 那些 $10{,}000$ 样本测试集的一种有用方式：它们把准确率钉在大约一个百分点以内。
2. **有限样本 Hoeffding 区间：**因为当 $\epsilon(f)$ 非常接近 $0$ 时，正态近似（normal approximation）会严重覆盖不足（undercoverage）（一份小测试集可能观测到零个错误，使代入（plug-in）正态半径塌缩为 $0$），Hoeffding 不等式（Hoeffding's inequality） :cite:`Hoeffding.1963` 只用每个误差落在 $[0, 1]$ 这一事实，给出对每一个 $n$ 都成立、且与分布无关（distribution-free）的精确界（:numref:`sec_mdl-concentration-generalization`）：
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   把右端设为 $\delta = 0.05$，便得到 $95\%$ Hoeffding 半径 $r = \sqrt{\log(2/\delta)/(2n)}$（要让 $r \leq 0.01$，需要 $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ 个样本，大约是正态近似所要求样本量的两倍：两者都假定最坏情形的方差 $1/4$，但 Hoeffding 的指数尾界（exponential tail bound）对每一个 $n$ 都成立，并且比精确的正态分位数（quantile）更松）。

让我们对两个分类器（一个 $\epsilon = 0.17$，一个 $\epsilon = 0.01$）在规模 $n \in [100, 10{,}000]$ 上模拟 $10{,}000$ 份独立的测试集，并画出两种 $95\%$ 区间的经验覆盖率（empirical coverage）：

```{.python .input #generalization-classification-the-test-set-2}
rng = np.random.default_rng()
num_sets = 10000
ns = np.array([100, 200, 500, 1000, 2000, 5000, 10000])
curves, legend = [], []
for eps in [0.17, 0.01]:
    # The number of errors on a test set of size n is Binomial(n, eps)
    errs = [rng.binomial(n, eps, num_sets) / n for n in ns]
    normal = [1.96 * np.sqrt(e * (1 - e) / n) for e, n in zip(errs, ns)]
    hoeffding = [np.sqrt(np.log(2 / 0.05) / (2 * n)) for n in ns]
    for name, radii in [('normal', normal), ('Hoeffding', hoeffding)]:
        curves.append([np.mean(np.abs(e - eps) <= r)  # coverage
                       for e, r in zip(errs, radii)])
        legend.append(rf'{name}, $\epsilon = {eps}$')
d2l.plot(ns, curves + [[0.95] * len(ns)], 'test set size n', 'coverage',
         legend=legend + ['0.95'], xscale='log', ylim=(0.5, 1.02),
         fmts=('C0-', 'C0--', 'C1-', 'C1--', 'k:'), figsize=(4.5, 3))
```


在 $\epsilon = 0.17$ 时，代入正态区间在每一个 $n$ 上都贴近 $95\%$ 的覆盖率；在 $\epsilon = 0.01$ 且 $n$ 较小时，一旦出现零误差的测试集，正态区间的覆盖率就降到 $\sim 63\%$，而 Hoeffding 的保守区间则处处超过 $95\%$ 的覆盖率。

## 测试集复用（Test Set Reuse）

### 在多个分类器之中做选择（Selection Among Many Classifiers）

当我们在*同一份*测试集 $\mathcal{D}$ 上评估 $k$ 个事先固定的候选分类器 $f_1, \ldots, f_k$ 并报告胜者时，会发生什么？即便全部 $k$ 个候选都在抽取 $\mathcal{D}$ 之前已经固定，挑选最高分，就是择优挑选（cherry-pick）在 $\mathcal{D}$ 上最走运的那个候选。把*联合界*（union bound）（$k$ 个坏事件中至少发生一个的概率，至多是它们各自概率之和）用到 :eqref:`eq_generalization-classification-hoeffding` 上，得到

$$
P\left(\max_{j=1,\ldots,k} |\epsilon_\mathcal{D}(f_j) - \epsilon(f_j)| \geq t\right) \leq 2k\exp\left(-2nt^2\right).
$$
:eqlabel:`eq_generalization-classification-union`

把右端设为 $\delta$，便表明：要让全部 $k$ 个模型同时具有 $1 - \delta$ 的保证，置信半径（confidence radius）会加宽到 $\sqrt{\log(2k/\delta)/(2n)}$。注意 $\sqrt{\log k}$ 这种温和的增长：比较 $k = 1{,}000$ 个固定模型，半径只增加一个对数因子；然而在 $n = 1{,}000$ 个抛硬币得到的测试标签（label）上，由 $k = 10{,}000$ 个纯粹随机抛硬币的猜测器来打分（每一个的真实准确率都是 $0.50$），最走运的猜测器的测试准确率会沿着 $0.5 + \sqrt{\log(k)/(2n)}$ 稳步爬升到 $\sim 0.56$：

```{.python .input #generalization-classification-test-set-reuse-1}
n, k = 1000, 10000
labels = rng.random(n) < 0.5            # one test set with coin-flip labels
guesses = rng.random((k, n)) < 0.5      # k classifiers that guess at random
accuracy = (guesses == labels).mean(axis=1)
ks = np.arange(1, k + 1)
d2l.plot(ks, [np.maximum.accumulate(accuracy),
              0.5 + np.sqrt(np.log(ks) / (2 * n))],
         'number of classifiers k', 'best test accuracy',
         legend=['best of k', r'$0.5 + \sqrt{\log(k) / (2n)}$'], xscale='log',
         ylim=(0.4, 0.6))
```


### 自适应过拟合（Adaptive Overfitting）

当新的候选*自适应地*根据先前的测试分数来选取时，选择偏差会危险得多 :cite:`Dwork.Feldman.Hardt.ea.2015`。一旦测试反馈指导模型设计，这些分类器就不再独立于 $\mathcal{D}$，联合界 :eqref:`eq_generalization-classification-union` 便彻底失效。仿照 :citet:`Blum.Hardt.2015`，看看下面会发生什么：只取上面前 $1{,}000$ 个随机抛硬币的猜测器，仅留下那些碰巧在测试集上得分高于 $0.50$ 的，再对每个测试样本取它们的多数投票（majority vote）：

```{.python .input #generalization-classification-adaptive-overfitting}
kept = guesses[:1000][accuracy[:1000] > 0.5]  # guessers that scored above 0.5
vote = kept.mean(axis=0) > 0.5                # their majority vote
print(f'majority vote: {(vote == labels).mean():.3f}, '
      f'best single guesser: {accuracy[:1000].max():.3f}')
```


从不查看任何一个单独的测试标签，只用 $1{,}000$ 次标量（scalar）准确率查询（query），纯粹抛硬币者的多数投票就把测试准确率抬到 $\sim 70\%$，而在任何新数据上的总体准确率仍是 $50\%$。（事实上，$O(n)$ 次查询就能重构每一个测试标签；见练习 :exref:`ex_generalization-classification-leaking-test-set`。）这就是为什么超参数调节与架构（architecture）探索应当放在验证划分上（练习 :exref:`ex_generalization-classification-validation-split`），把测试集留给一次性的最终评估。

十年的复用对标准基准（benchmark）造成了多大的损害？当 :citet:`Recht.Roelofs.Schmidt.ea.2019` 为 CIFAR-10 与 ImageNet 收集了全新的测试集时，准确率下降了 $3$ 到 $15$ 个百分点，然而模型的排名几乎没有改变。上面的最坏情形是可能的，但日常的模型开发对这些测试集的过拟合，远没有理论所允许的那么严重。下降本身更好地由数据分布的微小变化来解释，这正是 :numref:`sec_environment-and-distribution-shift` 的主题。

## 统计学习理论（Statistical Learning Theory）

### 一致收敛（Uniform Convergence）

如何才能*先验*（a priori）地保证：从假设类（hypothesis class）$\mathcal{F}$ 中，通过在大小为 $n$ 的训练集（training set）$\mathcal{S}$ 上最小化训练误差 $\epsilon_{\mathcal{S}}(f)$ 而选出的分类器 $f_{\mathcal{S}}$，会泛化到总体？既然学习器（learner）是在检视 $\mathcal{S}$ 之后才挑出 $f_{\mathcal{S}} \in \mathcal{F}$，我们就需要训练误差对每一个 $f \in \mathcal{F}$ *同时*贴近总体误差（*一致收敛*）。若 $\mathcal{F}$ 有限（$|\mathcal{F}| < \infty$），把联合界 :eqref:`eq_generalization-classification-union` 用到 $\mathcal{S}$ 上全部 $k = |\mathcal{F}|$ 个假设上，便以至少 $1 - \delta$ 的概率得到

$$
|\epsilon_\mathcal{S}(f) - \epsilon(f)| \leq \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}} \quad \textrm{for every } f \in \mathcal{F}.
$$
:eqlabel:`eq_generalization-classification-finite`

### VC 维与 VC 界（The VC Dimension and the VC Bound）

对 $\mathbb{R}^d$ 上形如 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ 的线性半空间（linear halfspace）这类连续的参数（parameter）族而言，$|\mathcal{F}| = \infty$，使 :eqref:`eq_generalization-classification-finite` 变得毫无内容。然而 :citet:`Vapnik.Chervonenkis.1971` 观察到，在任意有限的 $n$ 个点上，两个给出完全相同的二元 $\pm 1$ 标注（labeling）的分类器，在 $\mathcal{S}$ 上无法区分。若 $\mathcal{F}$ 中的函数能实现某 $m$ 个点全部 $2^m$ 种可能的二元标注，我们就说 $\mathcal{F}$ *打散*（shatter）了这 $m$ 个点。*VC 维* $v = \mathrm{VC}(\mathcal{F})$ 是 $\mathcal{F}$ 所能打散的最大点集的大小：

- **平面（$\mathbb{R}^2$）上的直线，VC 维为 $3$（:numref:`fig_mdl-clf-shattering`）：**任意三个不共线（non-collinear）的点，都可以被一条直线以全部 $2^3 = 8$ 种方式打散；而 $\mathbb{R}^2$ 中任何四个点都永远无法被打散（要分开一个凸四边形相对的两角，对角线必须交叉；包含三角形三个顶点的半平面（halfplane）会自动包含其内部的任意一点）。
- **$\mathbb{R}^d$ 中的线性半空间，VC 维为 $d + 1$（练习 :exref:`ex_generalization-classification-linear-vc`）：**它们打散原点与 $d$ 个标准基向量（standard basis vector），并且由 Radon 定理（Radon's theorem），$\mathbb{R}^d$ 中任何 $d + 2$ 个点都无法被打散。
- **不受约束的查找表记忆器具有 $v = \infty$：**它们打散每一个由互不相同的点组成的有限集。

![$\mathbb{R}^2$ 中的直线打散三个不共线的点（左，全部 $2^3 = 8$ 种标注），但无法打散任何四个点（中与右）。](../img/mdl-clf-shattering.svg)
:label:`fig_mdl-clf-shattering`

由 *Sauer 引理*（Sauer's lemma），一旦 $n \geq v$，VC 维为 $v$ 的类在 $n$ 个点上所能诱导的不同标注数只按多项式（polynomial）增长——至多 $(en/v)^v$，而不是 $2^n$。在这些标注上做一次对称化（symmetrized）的联合界（:numref:`sec_mdl-generalization-bounds`），便得到 *VC 界*（VC bound）：对某个绝对常数 $c$，在训练抽取 $\mathcal{S}$ 上以至少 $1 - \delta$ 的概率，

$$
\epsilon(f) \leq \epsilon_\mathcal{S}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}} \quad \textrm{for every } f \in \mathcal{F}.
$$
:eqlabel:`eq_generalization-classification-vc`

这条定理回答了我们概念上的疑惑：因为 $\mathbb{R}^d$ 中的线性分类器具有有限的 VC 维 $v = d + 1$，当 $n \gg d$ 时把训练误差压低，就对*任意*分布 $P$ 保证了较低的总体误差；而 VC 维无限的记忆器则根本没有任何界。与此同时，因为最坏情形的一致收敛界即便对对抗分布（adversarial distribution）也必须成立，:eqref:`eq_generalization-classification-vc` 在自然图像上数值上是松的（对单个一对多（one-vs-rest）半空间，$\sqrt{785 / 60{,}000} \approx 0.11$，这还没有乘上常数 $c$，而全部十个类别（class）合在一起的容量（capacity）还要更大，对照我们在 Fashion-MNIST 上经验的 $0.01$ 训练–测试差距），并且对能够记住随机标签的过参数化（overparameterized）深度神经网络（deep neural network）会变得毫无内容（$v \geq n$） :cite:`zhang2021understanding`。我们在 :numref:`sec_generalization_deep` 回到这一疑惑，同时依靠留出（held-out）的测试集来做尖锐的经验测量。

## 小结

在一份未被触碰的、含 $n$ 个样本的测试集上，固定分类器的经验误差 $\epsilon_{\mathcal{D}}(f)$ 具有标准误 $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$，因此在正态近似下，要以 $95\%$ 的置信把准确率钉到一个百分点以内，大约需要 $10{,}000$ 个测试样本，在 Hoeffding 的有限样本界下则大约需要 $18{,}500$ 个。复用同一份测试集，以便在 $k$ 个固定模型中做选择，会使这一不确定性按 $\sqrt{\log(2k/\delta)/(2n)}$ 缓慢变宽；而由过去的测试分数指导的自适应设计，可以在少得多的查询中过拟合一份测试集。若只从训练误差出发来界定泛化，统计学习理论用 VC 维 $v$ 度量假设类的容量——该类所能打散的最大点集（对 $\mathbb{R}^d$ 中的线性半空间，$v = d + 1$）——从而给出一个一致的 $O(\sqrt{v/n})$ 界。它解释了为什么线性模型无法记住大型数据集，而对过参数化的深度网络则毫无内容。

## 练习

1. **两个模型，一份测试集。**一篇论文报告，模型 A 在 10,000 张图像的测试集上达到 91.2%，模型 B 达到 91.6%。
    1. 计算每个准确率的标准误，以及正态近似的 95% 半径。若两个模型是在两份这个规模的独立测试集上评估的，0.4 个百分点的差别有意义吗？
    1. 事实上两个模型评估的是同样的 10,000 张图像。解释为什么此时的问题变成了两个模型判定不一致的那些图像，并说明：若论文对每一张测试图像都报告了哪些模型判对，你将如何决定。
    1. 测试集要有多大，才能使两个独立评估的模型之间 0.4 个百分点的差别落在该半径之外？


1. **测试集上没有误差。**一个分类器在含 $n$ 个样本的测试集上不犯错误。
    1. 写出正态近似在用 $\epsilon_\mathcal{D}(f)$ 代替 $\epsilon(f)$ 时所报告的区间，以及 Hoeffding 区间。
    1. 证明总体误差为 $\epsilon$ 的分类器，在 $n$ 个独立测试样本上不犯错误的概率为 $(1 - \epsilon)^n \leq e^{-n\epsilon}$。由此得出：若 $\epsilon \geq 3/n$，一份没有误差的测试集出现的概率低于 0.05（「三倍法则」（rule of three））。
    1. 对 $n = 100$ 与 $n = 10{,}000$，比较 $3/n$ 与 Hoeffding 半径，并解释其中的差别。

1. **泄漏一份测试集。**别人持有一份含 $n$ 个样本、标签为二元的测试集 $\mathcal{D}$，并且只公布输入。你可以提交任意模型 $f$，对模型类没有限制，而你收到的只有它的测试误差 $\epsilon_\mathcal{D}(f)$。
    1. 给出一种能恢复每一个测试标签的策略，从而得到测试误差为 $0$ 的模型，无论其总体误差是多少，并数一数该策略用了多少次提交。
    1. 每一个回答 $\epsilon_\mathcal{D}(f)$ 取 $n+1$ 个值之一。用这一点，为任何策略要区分全部 $2^n$ 种标注所需要的提交次数给出下界。
   :exlabel:`ex_generalization-classification-leaking-test-set`

1. [code] **为 Fashion-MNIST 留出一份验证划分。**本章在 10,000 张测试图像上选择了模型。改为从 60,000 张训练图像中留出 10,000 张作为验证划分，并在其余 50,000 张上训练 softmax 回归（softmax regression）。
    1. 按其在验证划分上的准确率，从 $\{0.01, 0.03, 0.1, 0.3, 1\}$ 中选择学习率（learning rate）。
    1. 把选出的模型在测试图像上评估一次，并比较它的测试准确率与验证准确率。差别是否落在 10,000 个样本的 95% 区间半径之内？
    1. 解释为什么在做出选择之后只测量一次的测试准确率，对所选模型而言是无偏估计，而最好的验证准确率则不是。
   :exlabel:`ex_generalization-classification-validation-split`

1. **线性分类器的 VC 维。** ● 考虑 $\mathbb{R}^d$ 上的线性分类器 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$。
    1. 证明它们打散 $d+1$ 个点 $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$。给定任意标签 $y_0, y_1, \ldots, y_d \in \{\pm 1\}$，构造能产生这些标签的 $b$ 与 $\mathbf{w}$。提示：$f(\mathbf{0})$ 只依赖于 $b$，因此先选定 $b$。
    1. 设 $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$。证明这 $d + 2$ 个向量 $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$（每个 $\mathbf{x}_i$ 末尾添上一个 1）线性相关（linearly dependent），因此存在不全为零的 $a_i$，使得 $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$。令 $I$ 为 $a_i > 0$ 的那些指标，$J$ 为 $a_i < 0$ 的那些指标。证明二者皆非空，并且没有任何线性分类器能把 $I$ 中的点标为 $+1$、把 $J$ 中的点标为 $-1$。提示：用两种方式计算 $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$。
    1. 由此得出 VC 维为 $d + 1$，并证明 $\{\mathbf{x}_i : i \in I\}$ 与 $\{\mathbf{x}_j : j \in J\}$ 的凸包（convex hull）相交。
   :exlabel:`ex_generalization-classification-linear-vc`


1. **多项式的 VC 维。**分类器类 $f(x) = \operatorname{sign}(p(x))$ 的 VC 维是多少？其中 $p$ 是 $x \in \mathbb{R}$ 上次数至多为五的多项式。对 $\mathbf{x} \in \mathbb{R}^d$ 又是多少？提示：这样的分类器是 $\mathbf{x}$ 的单项式（monomial）上的线性分类器。接着说明，VC 界对 Fashion-MNIST 上一个五次多项式分类器的训练误差预告了什么，以及为什么没有人去训练它。

[讨论](https://d2l.discourse.group/t/6829)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.5]{.kicker}

分类中的泛化：误差条（error bar）、测试集复用与 VC 理论<br>**经验误差与总体误差 · 中心极限定理与 Hoeffding 区间 · 联合界 · 自适应过拟合 · 打散与 VC 维**
:::
:::

::: {.slide title="测量准确率与真实准确率之间的两道障碍（Two Obstacles Between Measured and True Accuracy）"}
[为什么泛化需要定量理论]{.kicker}

::: {.cols .vc}
::: {.col}
我们的 Fashion-MNIST 分类器在 $10{,}000$ 张验证图像上约为 $\sim 83\%$，在 $60{,}000$ 张训练图像上约为 $\sim 84\%$。这两个数字对未来的服装可以信任到什么程度？

- **有限样本的不确定性与测试复用：**即便一份未被触碰的、规模为 $n = 10{,}000$ 张图像的测试集也带有统计误差条，而反复查询该划分来选择模型，会侵蚀这些保证。
- **记忆与学习：**查找表记忆器达到 $100\%$ 的训练准确率（误差为 $0\%$），却在新图像上随机猜测。为什么较低的训练误差能够保证一个*线性*模型，而记忆器为零的误差却什么也保证不了？
:::

::: {.col .fig .big}
@fig:ch03-cls-gen-obstacles
:::
:::
:::

::: {.slide title="固定分类器的经验误差与总体误差（Empirical vs. Population Error of a Fixed Classifier）"}
[测试误差是一次二项（binomial）平均]{.kicker}

::: {.cols .vc}
::: {.col}
在抽取独立同分布的测试集 *之前*，先固定单个分类器 $f$，其中 $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$：

$$\epsilon_{\mathcal{D}}(f) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\left(f(\mathbf{x}^{(i)}) \neq y^{(i)}\right), \qquad \epsilon(f) = P\!\left(f(X) \neq Y\right)$$

- **无偏的 Bernoulli 平均：**每一个指示都是一次独立的 $\mathrm{Bernoulli}(\epsilon(f))$ 试验，满足 $\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$，标准误为：
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$
- **基准（$\epsilon \approx 0.17, n = 10\text{k}$）：**$\mathrm{SE} \approx 0.38\%$；要把它减半，需要 $4\times$ 的测试数据。
:::

::: {.col .fig}
@fig:ch03-cls-bernoulli-se
:::
:::
:::

::: {.slide title="经由中心极限定理的渐近 95% 区间（Asymptotic 95% Intervals via the Central Limit Theorem）"}
[n = 10,000 个测试样本量出了什么]{.kicker}

::: {.cols .vc}
::: {.col}
由中心极限定理，$\epsilon_{\mathcal{D}}(f)$ 以概率 $\approx 0.95$ 落在 $\epsilon(f)$ 的 $1.96$ 个标准误之内：

$$P\!\left(\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95$$

- **Fashion-MNIST 的半径（$\epsilon = 0.17, n = 10\text{k}$）：**$r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$。
- **解读 $n = 10{,}000$：**最坏情形（$\epsilon = 1/2$）下，半径 $\le \pm 1\%$ 需要 $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ 张测试图像，因此 MNIST、Fashion-MNIST 与 CIFAR-10 的 $10{,}000$ 张图像测试集把准确率钉在大约一个百分点。
:::

::: {.col .fig}
@fig:ch03-cls-clt-10k
:::
:::
:::

::: {.slide title="经由 Hoeffding 不等式的有限样本保证（Finite-Sample Guarantees via Hoeffding's Inequality）"}
[与分布无关的集中]{.kicker}

::: {.cols .vc}
::: {.col}
当一份小测试集上 $\epsilon_{\mathcal{D}}(f) = 0$ 时，代入正态半径会塌缩为 $0$。**Hoeffding 不等式**对每一个 $n$ 与每一个 $\epsilon(f) \in [0, 1]$ 给出精确的有限样本界：

$$P\!\left(\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \ge t\right) \le 2\exp\!\left(-2nt^2\right)$$

- **精确的 $(1 - \delta)$ 置信半径：**
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$
- **有限样本保证的代价：**在 $95\%$ 置信（$\delta = 0.05$）且 $r \le 0.01$ 时，Hoeffding 需要 $n \ge 18{,}445$（约为正态样本量 $9{,}604$ 的 $\approx 2\times$；两者都假定方差 $1/4$，但指数尾界比正态分位数更松）。
:::

::: {.col .fig}
@fig:ch03-cls-hoeffding-vs-clt
:::
:::
:::

::: {.slide title="经验覆盖率：正态区间与 Hoeffding 区间（Empirical Coverage: Normal vs. Hoeffding Intervals）"}
[跨测试集规模的蒙特卡洛（Monte Carlo）模拟]{.kicker}

在每一个规模 $n \in [100, 10{,}000]$ 上模拟 $10{,}000$ 份独立测试集，对 $\epsilon = 0.17$ 与 $\epsilon = 0.01$ 比较实际的 $95\%$ 区间覆盖率：

::: {.cols .vc}
::: {.col}
- **中等误差（$\epsilon = 0.17$，蓝色）：**代入正态区间（实线）在每一个 $n$ 上都贴近 $95\%$ 的覆盖率，而 Hoeffding（虚线）偏于保守（覆盖率高于 $99.9\%$）。
- **接近于零的误差（$\epsilon = 0.01$，橙色）：**当 $n \le 200$ 时，约有 $\sim 13\%\text{--}37\%$ 的测试集观测到零个错误（$\epsilon_{\mathcal{D}} = 0$），使代入正态区间的覆盖率一直降到 $\sim 63\%$。
- **Hoeffding 处处成立：**始终待在 $0.95$ 这条点线之上。
:::

::: {.col .fig}
@!generalization-classification-the-test-set-2
:::
:::
:::

::: {.slide title="比较 k 个固定分类器：联合界（Comparing k Fixed Classifiers: The Union Bound）"}
[同一份测试集上的选择偏差]{.kicker}

::: {.cols .vc}
::: {.col}
在*同一份*测试集 $\mathcal{D}$ 上评估 $k$ 个固定模型 $f_1, \ldots, f_k$，失败概率至多乘以 $k$（Boole 的**联合界**）：

$$P\!\left(\max_{1 \le j \le k} \big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \ge t\right) \le 2k\exp\!\left(-2nt^2\right)$$

把右端设为 $\delta$，得到同时成立的置信半径：

$$r(k, n, \delta) = \sqrt{\frac{\log(2k/\delta)}{2n}}$$

- **温和的 $\sqrt{\log k}$ 增长：**在 $n = 10{,}000, \delta = 0.05$ 时，半径从 $1.36\%$（$k = 1$）缓缓增到 $2.30\%$（$k = 10^3$）与 $2.96\%$（$k = 10^6$）。
:::

::: {.col .fig}
@fig:ch03-cls-union-bound
:::
:::
:::

::: {.slide title="选择偏差如何抬高 k 个抛硬币者中的最优者（How Selection Bias Inflates the Best of k Coin Flippers）"}
[摘取最走运的模型]{.kicker}

即便全部 $k$ 个模型都在检视 $\mathcal{D}$ 之前已经固定，报告 $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ 仍然是在摘取最走运的那一次抽取：

::: {.cols .vc}
::: {.col}
- **实验（$n = 1{,}000$ 个标签，$k = 10{,}000$ 个随机猜测器）：**每一个分类器都独立地抛一枚公平硬币（真实的总体准确率 $= 0.50$）。
- **对数式的抬升：**前 $k$ 个随机猜测器中的最佳测试分数沿着 $0.5 + \sqrt{\frac{\log k}{2n}}$ 稳步爬升，在 $k = 10{,}000$ 处达到 **$\approx 0.56$**，而实际上没有学到任何信号（signal）。
:::

::: {.col .fig}
@!generalization-classification-test-set-reuse-1
:::
:::
:::

::: {.slide title="自适应过拟合打破联合界（Adaptive Overfitting Breaks the Union Bound）"}
[当过去的测试分数指导新模型]{.kicker}

::: {.cols .vc}
::: {.col}
当工程师用测试集的反馈来设计下一个模型（*自适应复用*）时，过拟合会打破 $\sqrt{\log k}$ 这一界：

@generalization-classification-adaptive-overfitting

- **用 $1{,}000$ 次查询从 $50\%$ 到 $\sim 70\%$：**把在测试集上得分 $> 0.50$ 的抛硬币者拿来做多数投票，测试准确率达到 **$\sim 70\%$**，而在新数据上仍是 $50\%$。
- **三路划分的纪律：**在 `train` 上训练，在 `val` 上选择，`test` **只**碰一次。
:::

::: {.col .fig}
@fig:ch03-cls-adaptive-overfit
:::
:::
:::

::: {.slide title="假设类上的一致收敛（Uniform Convergence Over a Hypothesis Class）"}
[统计学习理论]{.kicker}

::: {.cols .vc}
::: {.col}
因为训练得到的模型 $f_{\mathcal{S}} \in \mathcal{F}$ 依赖于训练集 $\mathcal{S}$，要认定 $\epsilon(f_{\mathcal{S}})$，就必须*同时*界定*全体* $f \in \mathcal{F}$ 上最坏情形的差距（**一致收敛**）：

$$\sup_{f \in \mathcal{F}} \big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big|$$

- **有限假设类（$|\mathcal{F}| < \infty$）：**对 $k = |\mathcal{F}|$ 用联合界，便以概率 $\ge 1 - \delta$ 对所有 $f \in \mathcal{F}$ 成立：
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$
:::

::: {.col .fig}
@fig:ch03-cls-uniform-conv
:::
:::
:::

::: {.slide title="从无限函数类到有限标注（From Infinite Function Classes to Finite Labelings）"}
[为什么记忆器失败，而线性模型能够泛化]{.kicker}

::: {.cols .vc}
::: {.col}
若 $|\mathcal{F}| = \infty$，例如 $\mathbb{R}^d$ 上连续的线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$，会怎样？

- **$n$ 个点上的有限二分（dichotomy）：**在任意 $n$ 个点 $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$ 上，二元 $\pm 1$ 标注至多有 $2^n$ 种（Vapnik 与 Chervonenkis，1971）。
- **打散与 VC 维：**若 $\mathcal{F}$ 能实现 $m$ 个点上的全部 $2^m$ 种二元标注，就说它**打散**了这些点；**VC 维** $v = \mathrm{VC}(\mathcal{F})$ 是 $\mathcal{F}$ 所能打散的最大 $m$（不受限制的记忆器有 $v = \infty$）。
:::

::: {.col .fig .big}
@fig:ch03-cls-dichotomies
:::
:::
:::

::: {.slide title="平面上的打散：直线的 VC 维为 3（Shattering in the Plane: Lines Have VC Dimension 3）"}
[VC 维的几何直觉]{.kicker}

考虑 $\mathbb{R}^2$ 中有向（oriented）的线性半平面 $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$：

![](../img/mdl-clf-shattering.svg){.nostretch width=78% fig-align="center"}

- **$\mathrm{VC} \ge 3$（左）：**$\mathbb{R}^2$ 中任意 $3$ 个不共线的点，都可以被一条直线以全部 $2^3 = 8$ 种方式分开。
- **$\mathrm{VC} < 4$（中与右）：**$\mathbb{R}^2$ 中*没有*任何 $4$ 个点的集合能被打散。若这 $4$ 个点构成凸四边形（中），一条直线无法分开相对的两个对角（`+` 对 `-`）；若一个点落在其余三点构成的三角形内部（右），任何包含这三个顶点的半平面都包含该内部点。因此 $\mathrm{VC} = 3$。
:::

::: {.slide title="d 维线性分类器的 VC 维（VC Dimension of Linear Classifiers in d Dimensions）"}
[容量，而不是盲目地数参数]{.kicker}

::: {.cols .vc}
::: {.col}
在 $\mathbb{R}^d$ 中，线性半空间 $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ 的 VC 维恰好是：

$$\mathrm{VC}\big(\text{linear halfspaces in }\mathbb{R}^d\big) = d + 1$$

- **下界（$v \ge d + 1$）：**原点 $\mathbf{0}$ 与 $d$ 个标准基向量 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 可以被各自独立地打散。
- **上界（$v \le d + 1$，Radon 定理）：**任意 $d + 2$ 个提升后的点 $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ 都线性相关，分成两个凸包相交的子集，任何超平面（hyperplane）都无法将它们分开。
- **VC $\neq$ 参数个数：**$f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ 只有 $1$ 个参数，但 $v = \infty$。
:::

::: {.col .fig}
@fig:ch03-cls-radon-vc
:::
:::
:::

::: {.slide title="Sauer 引理与 VC 泛化界（Sauer's Lemma and the VC Generalization Bound）"}
[二分的多项式增长]{.kicker}

::: {.cols .vc}
::: {.col}
为什么有限的 VC 维 $v < \infty$ 能保证一致收敛？

- **Sauer–Shelah 引理：**当 $n \ge v$ 时，$\mathcal{F}$ 在*任意* $n$ 个点上所能诱导的不同二元标注数，以 $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$ 为界，而不是 $2^n$。
- **VC 泛化界：**以概率 $\ge 1 - \delta$，对**每一个** $f \in \mathcal{F}$ 同时成立：
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$
:::

::: {.col .fig}
@fig:ch03-cls-sauer-growth
:::
:::
:::

::: {.slide title="VC 理论在深度学习中的力量与限度（Strengths and Limits of VC Theory in Deep Learning）"}
[与分布无关的松界，对照留出评估]{.kicker}

::: {.cols .vc}
::: {.col}
VC 界对 Fashion-MNIST、以及对深度网络，告诉了我们什么？

- **为什么线性模型无法死记（$n \gg d$）：**对一个半空间，$d = 784, v = 785, n = 60{,}000$，$\sqrt{v/n} \approx 0.114$ 在*任意*分布下都界定了差距，至多再乘上常数 $c$（观测到的差距更紧，$\sim 0.01$）。
- **对深度网络毫无内容：**过参数化的网络可以在 $n$ 个点上拟合随机标签（$v \ge n, \sqrt{v/n} \ge 1$），因此深度学习（deep learning）里尖锐的证书来自训练*之后*一份未被触碰的留出测试集（$n = 10{,}000$ 时为 $\pm 0.7\%$）。
:::

::: {.col .fig .big}
@fig:ch03-cls-vc-vs-heldout
:::
:::
:::

::: {.slide title="概念检查：样本量、零误差与 VC 理论（Concept Check: Sample Sizing, Zero Errors & VC Theory）"}
[概念检查]{.kicker}

用下面三个问题检验你对测试集统计与 VC 理论的掌握：

1. **把置信半径减半：**在最坏情形（$\epsilon = 1/2$）下，要保证 $95\%$ 置信半径至多为 $\pm 0.5$ 个百分点（$t = 0.005$），正态近似与 Hoeffding 不等式分别需要多少个测试样本 $n$？
2. **零测试误差的「三倍法则」（练习 2）：**若一个分类器在 $n = 100$ 个样本的测试集上犯了 **$0$ 个错误**，为什么代入正态区间 $0 \pm 0$ 会误导，以及总体误差 $\epsilon$ 在什么范围内才有 $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$？
3. **二次（quadratic）决策边界（decision boundary）：**平面 $\mathbb{R}^2$ 上的二次分类器 $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ 的 VC 维是多少？

::: {.d2l-note .fragment .fade-up}
**答案：** **（1）** 把半径从 $0.01$ 减半到 $0.005$，会把 $n$ 乘以 $4$：正态需要 $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ 个样本；Hoeffding 需要 $\log(40)/(2 \times 0.005^2) \approx 73{,}778$。**（2）** 观测到的误差为 $0$ 时，代入方差消失；解 $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$，便得到 **$[0,\; 3/n]$ 三倍法则**（$n = 100$ 时为 $[0, 3\%]$，比 Hoeffding 的 $O(1/\sqrt{n})$ 界 $\approx 13.6\%$ 更紧）。**（3）** 它是 $5$ 维提升特征（feature）映射 $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$ 中的线性半空间，外加偏置（bias）$w_0$，因此 $\mathrm{VC} = 5 + 1 = 6$。
:::
:::

::: {.slide title="小结：分类中的泛化保证（Summary: Generalization Guarantees in Classification）"}
[本节小结]{.kicker}

| 情形 / 设定 | 误差界 / 半径（$95\%$ 置信，$\delta = 0.05$） | 规模规律与实际教训 |
|:--|:--|:--|
| **单个固定模型（正态中心极限定理）** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | Fashion-MNIST 上为 $\pm 0.7\%$（$n = 10\text{k}$）；最坏情形的 $\pm 1\%$ 需要 $n \ge 9{,}604$ |
| **单个固定模型（Hoeffding）** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | 对所有 $n, \epsilon \in [0, 1]$ 精确成立；$\pm 1\%$ 需要 $n \ge 18{,}445$（约为正态所需 $n$ 的 $\approx 2\times$） |
| **$k$ 个固定模型中的最优（联合界）** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | 按 $\sqrt{\log k}$ 缓慢增长；$10\text{k}$ 个公平硬币猜测器中的最优达到 $\approx 0.56$ |
| **自适应的测试集复用** | 打破联合界（$O(n)$ 次查询内即可过拟合） | $1\text{k}$ 个筛选后的猜测器做多数投票达到 $\sim 0.70$；只在验证划分上调节 |
| **有限假设类 $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | 在全体 $f \in \mathcal{F}$ 上一致收敛，包括训练得到的 $f_{\mathcal{S}}$ |
| **VC 维 $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $\mathbb{R}^d$ 中线性分类器为 $v = d + 1$；记忆器为 $v = \infty$；对深度网络毫无内容 |
:::
