```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 环境与分布偏移（Environment and Distribution Shift）
:label:`sec_environment-and-distribution-shift`

:numref:`chap_classification_generalization` 里的每一条保证，都倚着一个没有说出口的假设：部署时见到的数据，与训练集（training set）和测试集（test set）抽自完全相同的分布（distribution）。在真实世界里，这个假设不断地失效。扫描仪和相机会被升级，季节性流感可以在一夜之间改变疾病有多常见，地区俚语也在演变；更糟的是，把模型（model）部署出去*本身*就会让人群改变行为。设想一家银行从历史记录里发现，穿牛津鞋的贷款申请人比穿运动鞋的更常还款，于是部署一个分类器（classifier），穿牛津鞋的予以批准，穿运动鞋的予以拒绝。不出几周，每位申请人身着牛津鞋前来，底层的违约率却纹丝不动——这正是 *Goodhart 定律*（Goodhart's law）的教科书式例子（一旦某个统计相关量被当成决策目标，它就不再是有效的相关量）。

本节讨论如何检测并校正*源分布*（source distribution）$p_S(\mathbf{x}, y)$（这里我们有带标签（label）的训练（training）数据）与*目标分布*（target distribution）$p_T(\mathbf{x}, y)$（这里我们只观测到无标签的部署输入 $\mathbf{x}$）之间的分布偏移。被动偏移（passive shift）有三种典型类型，划分依据是联合分布（joint distribution）里哪一个因子保持不变（invariant）。我们推导并实现协变量偏移（covariate shift）的*重要性加权*（importance-weighted）校正，以及标签偏移（label shift）的*混淆矩阵*（confusion matrix）校正，最后讨论概念偏移（concept shift）和反馈循环（feedback loop）。

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

## 分布偏移的类型（Types of Distribution Shift）

若没有*某种*把 $p_S(\mathbf{x}, y)$ 与 $p_T(\mathbf{x}, y)$ 联系起来的结构性假设（structural assumption），要适应一个无标签的目标域（domain）在数学上就是不可能的：假如 $p_T(\mathbf{x}) = p_S(\mathbf{x})$ 保持相同，而猫和狗的标签却在一夜之间被悄悄对调（$p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$），那么任何只看无标签目标图像的算法，都永远检测不到这次对调。

每一个联合分布都可以按两种方式分解：

$$p(\mathbf{x}, y) = p(\mathbf{x})\, p(y \mid \mathbf{x}) = p(y)\, p(\mathbf{x} \mid y).$$

让其中一个条件因子保持不变、而让边缘分布（marginal distribution）漂移，就定义了分布偏移的三种经典情形（:numref:`fig_mdl-clf-shift-types`）：

| 偏移情形 | 改变的量 | 保持不变的量 | 自然的因果设定 |
|:--|:--|:--|:--|
| **协变量偏移** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | 特征（feature）$\mathbf{x}$ 导致标签 $y$ |
| **标签偏移** | $p(y)$ | $p(\mathbf{x} \mid y)$ | 标签 $y$ 导致特征 $\mathbf{x}$ |
| **概念偏移** | $p(y \mid \mathbf{x})$ | 通常是 $p(\mathbf{x})$ | 标签的定义随时间或空间漂移 |

![一维输入 $x$、两个类别（class）下的三种分布偏移（上：源 $p_S$；下：目标 $p_T$；虚线：最优决策边界（optimal decision boundary））。协变量偏移移动 $p(x)$，同时令 $p(y \mid x)$ 与真实边界保持不变；标签偏移改变类别先验（class prior）$p(y)$，同时保持 $p(x \mid y)$ 不变（把贝叶斯（Bayes）边界推向更稀有的类别）；概念偏移则直接改变 $p(y \mid x)$。](../img/mdl-clf-shift-types.svg)
:label:`fig_mdl-clf-shift-types`

### 协变量偏移、标签偏移与概念偏移（Covariate Shift, Label Shift, and Concept Shift）

1. **协变量偏移（$p(y \mid \mathbf{x})$ 不变）：** 每当 $\mathbf{x}$ 导致 $y$，这种情形就是自然的。设想我们在真实照片上训练一个猫对狗的分类器（:numref:`fig_cat-dog-train`），再把它部署到卡通上（:numref:`fig_cat-dog-test`）。卡通猫仍然是猫（$p(y \mid \mathbf{x})$ 没有改变），但边缘输入分布 $p(\mathbf{x})$ 已经移进像素空间的一块新区域。即便真实的贝叶斯边界没有移动，一个在源照片上拟合出来的、误设（misspecified）或容量受限（capacity-limited）的模型，也会把准确率（accuracy）集中在 $p_S(\mathbf{x})$ 稠密的地方，而在 $p_T(\mathbf{x})$ 所在之处可能严重失败。
2. **标签偏移（$p(\mathbf{x} \mid y)$ 不变）：** 每当 $y$ 导致 $\mathbf{x}$，这种情形就是自然的。例如疾病导致症状，因此在流感疫情期间，流感的流行率（prevalence）$p(y)$ 飙升，而一名流感患者的症状分布 $p(\mathbf{x} \mid y)$ 保持不变。由贝叶斯定理，$p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$，所以类别先验一变，最优决策边界就跟着移动。校正标签偏移只需要估计 $q$ 个类别先验之比，而不是 $\mathbf{x}$ 上的高维密度比（density ratio）。
3. **概念偏移（$p(y \mid \mathbf{x})$ 在变）：** 标签本身的含义随地域或时间改变，无论是美国各县对软饮料的不同叫法（:numref:`fig_popvssoda`）、不断演变的诊断标准，还是随季节变化的购物意图。

![猫与狗分类的源训练图像：照片（插图：Lafeez Hossain / 500px / Getty Images；ilkermetinkursova / iStock / Getty Images Plus；GlobalP / iStock / Getty Images Plus；Musthafa Aboobakuru / 500px / Getty Images）。](../img/cat-dog-train.png)
:label:`fig_cat-dog-train`

![猫与狗分类的目标部署图像：卡通（插图：SIBAS_minich / iStock / Getty Images Plus；Ghrzuzudu / iStock / Getty Images Plus；id-work / DigitalVision Vectors / Getty Images；Yime / iStock / Getty Images Plus）。](../img/cat-dog-test.png)
:label:`fig_cat-dog-test`

![地理上的概念偏移：美国各县对加糖碳酸饮料最常用的词（“pop”、“soda” 或 “coke”）（CC-BY：Alan McConchie，PopVsSoda.com）。](../img/popvssoda.png)
:label:`fig_popvssoda`

## 协变量偏移校正（Covariate Shift Correction）
:label:`subsec_covariate-shift-correction`

### 重要性权重（Importance Weights）

部署时我们希望最小化*目标风险*（target risk）$R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$。在协变量偏移下（$p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$），只要源的支撑（support）覆盖目标（$p_S(\mathbf{x}) > 0$ 在一切 $p_T(\mathbf{x}) > 0$ 的地方都成立），把目标风险乘上再除以 $p_S(\mathbf{x})$，就可以把它改写成对*源*分布的期望（expectation）:cite:`Shimodaira.2000`：

$$
\begin{aligned}
R_T[f] &= \sum_{y} \int l(f(\mathbf{x}), y)\, p(y \mid \mathbf{x})\, p_T(\mathbf{x}) \;d\mathbf{x} \\
&= \sum_{y} \int l(f(\mathbf{x}), y)\, p(y \mid \mathbf{x})\, p_S(\mathbf{x})\, \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \;d\mathbf{x} \\
&= \mathbb{E}_{(\mathbf{x}, y) \sim p_S}\left[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)\right],
\end{aligned}
$$
:eqlabel:`eq_covariate-shift-identity`

其中 $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ 就是输入 $\mathbf{x}$ 的*重要性权重*。在我们的 $n$ 个带标签源样本（sample）上近似 :eqref:`eq_covariate-shift-identity`，就得到*加权经验风险最小化*（weighted empirical risk minimization）：

$$
\begin{aligned}
\mathop{\mathrm{minimize}}_f \; &\frac{1}{n} \sum_{i=1}^n \beta_i\, l(f(\mathbf{x}^{(i)}), y^{(i)}), \\
\textrm{where } &\beta_i = \frac{p_T(\mathbf{x}^{(i)})}{p_S(\mathbf{x}^{(i)})}.
\end{aligned}
$$
:eqlabel:`eq_weighted-empirical-risk-min`

*支撑重叠*（$p_S(\mathbf{x}) > 0$ 在一切 $p_T(\mathbf{x}) > 0$ 的地方都成立）是没有商量余地的。假如一家医疗初创公司从老年患者那里采集患病血样，健康对照样本却只来自 20 岁的大学生，那么任何再加权都无法在 $p_S(\mathbf{x}) = 0$ 的地方制造出健康的老年对照。即便支撑是重叠的，极端的右尾比值（:numref:`fig_mdl-clf-density-ratio`）也会让少数几个点主导求和，使*有效样本量*（effective sample size）$n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$ 塌缩；把权重在上限 $\min(\beta_i, c)$ 处截断（clipping），是用一点点偏差换取大得多的 $n_{\textrm{eff}}$。

![源密度 $p_S = \mathcal{N}(0, 1)$ 与平移后的目标密度 $p_T = \mathcal{N}(2, 1)$（上），以及由此得到的重要性权重 $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$，画在对数尺度上，截断阈值为 $c = 5$（下）。](../img/mdl-clf-density-ratio.svg)
:label:`fig_mdl-clf-density-ratio`

### 用域分类器估计权重（Estimating Weights with a Domain Classifier）

怎样才能估计 $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$，而不必分别估计高维密度 $p_S$ 和 $p_T$？把 $n$ 个源输入（指定域标签 $z = 0$）与 $m$ 个无标签目标输入（指定域标签 $z = 1$）合在一起，训练一个二元逻辑回归（logistic regression）*域分类器*（domain classifier）$P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$，其 logit 为 $h(\mathbf{x})$。由贝叶斯定理，

$$
\begin{aligned}
\frac{P(z = 1 \mid \mathbf{x})}{P(z = 0 \mid \mathbf{x})} &= \frac{m}{n}\,\frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} = \exp(h(\mathbf{x})), \\
\textrm{so} \quad \beta(\mathbf{x}) &= \frac{n}{m}\exp(h(\mathbf{x})).
\end{aligned}
$$

丢掉常数因子 $n/m$（它缩放目标函数（objective），却不移动最小值点），我们只需把每个源样本的权重取为 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$（或 $\min(\exp(h(\mathbf{x}^{(i)})), c)$）。

域分类器还有第二个用途：它告诉我们有没有偏移需要校正。如果 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，就没有任何东西能把源输入和目标输入分开；在它没有训练过的合并输入上，域分类器会停在随机猜测的水平（当 $n = m$ 时为 $1/2$）。准确率明显高于随机水平，因此就是输入已经发生偏移的证据。这一检验称为*分类器两样本检验*（classifier two-sample test）:cite:`Lopez-Paz.Oquab.2017`。标签偏移有一个更省事的检验：在无标签目标输入上运行已经部署的分类器，把它预测各个类别的频率，与源验证（validation）数据上的同一批频率相比较。已经部署的系统应当同时盯住这两个数，因为偏移必须先被注意到，然后才可能被校正。

### 一个二维例子（A Two-Dimensional Example）

让我们看域分类器的再加权如何在一个二维问题上挽救线性分类器。这里 $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$，$p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$，真实标签是 $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$。因为真实的抛物线边界向上弯曲，$(0, 0)$ 附近最好的线性边界几乎是水平的，到了 $(2, 0)$ 附近就一败涂地。我们生成 $n = 1{,}000$ 个源点和 $1{,}000$ 个目标点，拟合逻辑回归域分类器 $h(\mathbf{x})$ 来估计 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$，并比较未加权、重要性加权以及截断（$c = 5$）的逻辑回归：

```{.python .input #environment-and-distribution-shift-covariate-shift-correction-1}
rng = np.random.default_rng()
n = 1000
X_src = rng.normal(0, 1, (n, 2))            # source p_S: centered at (0, 0)
X_tgt = rng.normal(0, 1, (n, 2)) + [2, 0]   # target p_T: centered at (2, 0)
label = lambda X: (X[:, 1] > 0.5 * X[:, 0]**2 - 1).astype(float)
y_src, y_tgt = label(X_src), label(X_tgt)   # one labeling rule for both
```

我们唯一用到的学习基本操作，是用梯度下降（gradient descent）训练的加权逻辑回归。由 :numref:`subsec_softmax_and_derivatives`，交叉熵（cross-entropy）关于 logit 的梯度（gradient）就是残差（residual）$\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$，因此用 $\beta_i$ 给样本 $i$ 加权，不过是把它的残差乘上 $\beta_i$。

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-2}
def fit_logreg(X, y, weights=None, lr=0.1, steps=2000):
    """Logistic regression by gradient descent on the weighted mean loss."""
    w, b = np.zeros(X.shape[1]), 0.0
    v = np.ones(len(y)) if weights is None else weights / weights.mean()
    for _ in range(steps):
        r = v * (1 / (1 + np.exp(-(X @ w + b))) - y)   # weighted error
        w -= lr * X.T @ r / len(y)
        b -= lr * r.mean()
    return w, b
```

首先，把 `X_src`（域标签 $z = 0$）和 `X_tgt`（$z = 1$）合并，经由 `fit_logreg` 训练域分类器 `(w_h, b_h)`，把学到的 logit $h(\mathbf{x})$ 与解析形式的高斯（Gaussian）对数比（log-ratio）$2x_1 - 2$ 相比较，并查看得到的源重要性权重 `beta` 及其有效样本量 `ess`。最后几行抽取新的源输入和目标输入，度量域分类器把它们区分开的频率：

```{.python .input #environment-and-distribution-shift-covariate-shift-correction-2}
z = np.concatenate([np.zeros(n), np.ones(n)])      # domain label: 1 = target
w_h, b_h = fit_logreg(np.concatenate([X_src, X_tgt]), z)
beta = np.exp(X_src @ w_h + b_h)                   # weights of source examples
ess = lambda v: v.sum()**2 / (v**2).sum()          # effective sample size
print(f'learned h(x) = {w_h[0]:.2f} x1 {w_h[1]:+.2f} x2 {b_h:+.2f}'
      f'   (true log-ratio: 2 x1 - 2)')
print(f'largest weight: {beta.max():.0f}; effective sample size: '
      f'{ess(beta):.0f} of {n}, {ess(np.minimum(beta, 5)):.0f} if clipped at 5')
X_out = np.concatenate([rng.normal(0, 1, (n, 2)),          # fresh source and
                        rng.normal(0, 1, (n, 2)) + [2, 0]])  # target inputs
print(f'domain classifier accuracy on held-out inputs: '
      f'{((X_out @ w_h + b_h > 0) == (z == 1)).mean():.2f} (chance: 0.50)')
```

在新的输入上，域分类器以大约 $0.84$ 的准确率把源和目标分开，而随机猜测只有 $0.50$，因此这次偏移很容易被检测出来。这里没有任何分类器能做得更好：两个高斯只在 $x_1$ 的均值（mean）上不同，最佳规则是 $x_1 > 1$，它正确的概率（probability）为 $\Phi(1) \approx 0.84$，其中 $\Phi$ 是标准正态（standard normal）分布函数。

接下来，在带标签的源数据 `(X_src, y_src)` 上，用三种加权方案训练 `fit_logreg`（`'unweighted'`、原始重要性权重 `'weighted'`，以及在 $5$ 处截断的权重 `'clipped'`），并在 `X_tgt` 和 `X_src` 上评估每个分类器的准确率：

```{.python .input #environment-and-distribution-shift-covariate-shift-correction-3}
acc = lambda wb, X, y: ((X @ wb[0] + wb[1] > 0) == (y == 1)).mean()
models = {name: fit_logreg(X_src, y_src, v) for name, v in [
    ('unweighted', None), ('weighted', beta), ('clipped', np.minimum(beta, 5))]}
for name, wb in models.items():
    print(f'{name:10s}  target accuracy {acc(wb, X_tgt, y_tgt):.3f}'
          f'   source accuracy {acc(wb, X_src, y_src):.3f}')
print(f'always predicting the most common target class: '
      f'{max(y_tgt.mean(), 1 - y_tgt.mean()):.3f}')
```

为了看清再加权为何帮助如此之大，我们把目标点云和源点云画在一起（每个源标记的面积按 `beta` 缩放），并画上真实抛物线 $x_2 = \frac{1}{2}x_1^2 - 1$，以及 `'unweighted'` 和 `'weighted'` 的线性决策边界：

```{.python .input #environment-and-distribution-shift-a-two-dimensional-example-3}
x1 = np.linspace(-2.5, 4.5, 50)
d2l.set_figsize((4.5, 3.5))
d2l.plt.scatter(*X_tgt.T, s=2, c='C1', label='target')
d2l.plt.scatter(*X_src.T, s=np.clip(beta, 0.2, 20), c='C0',
                label=r'source, area $\propto \beta$')
d2l.plt.plot(x1, 0.5 * x1**2 - 1, 'k--', label='true boundary')
for name, fmt in [('unweighted', 'C2'), ('weighted', 'C3')]:
    (w1, w2), b = models[name]
    d2l.plt.plot(x1, -(w1 * x1 + b) / w2, fmt, label=name)
d2l.plt.xlabel('$x_1$'), d2l.plt.ylabel('$x_2$'), d2l.plt.ylim(-3, 5)
d2l.plt.legend();
```


看这个结果：在平移后的目标点云上，未加权训练的准确率只有 $\sim 50\%$–$60\%$（还不如始终猜测多数类（majority class）时的 $\sim 70\%$），而重要性再加权让线性决策边界顺着抛物线的右支倾斜，把目标准确率提升到 $\sim 95\%$，并且*一个目标标签都不用*。

若由此断定协变量偏移下应当总是再加权，那就错了。再加权在这里有帮助，是因为直线跟不上抛物线：模型是误设的，于是必须选择在哪里保持准确。一个灵活到只要源有数据就能拟合 $p(y \mid \mathbf{x})$ 的模型并不会有所收获，因为加权目标与未加权目标此时共享同一个最小值点 :cite:`Shimodaira.2000`。深度网络（deep network）接近这一情形。一旦它们被训练到很低的训练损失（loss），重要性权重的作用就会消退 :cite:`Byrd.Lipton.2019`；在汇集真实世界偏移的 WILDS 数据集（dataset）上，专为分布偏移设计的方法很少能胜过直接的经验风险最小化 :cite:`Koh.Sagawa.Marklund.ea.2021`。实践中，协变量偏移主要靠在更广的数据上训练，以及在少量带标签的目标样本上微调（fine-tuning）来处理。

## 标签偏移校正（Label Shift Correction）
:label:`subsec_label-shift-correction`

在标签偏移下（$p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$，而类别比例 $p_T(y) \neq p_S(y)$ 发生了变化），完全同一条重要性加权恒等式用类别先验之比 $\beta(y) = p_T(y) / p_S(y)$ 给类别 $y$ 的每个源样本加权。由于 $p_S(y)$ 可以从训练标签得知，剩下的困难只是从*无标签*的目标数据估计目标类别比例 $\mathbf{p}_T \in \mathbb{R}^q$。

### 用混淆矩阵估计目标比例（Estimating Target Proportions via the Confusion Matrix）

设 $\mathbf{C} \in \mathbb{R}^{q \times q}$ 为我们的源分类器经列归一化（column-normalized）之后的混淆矩阵，取自 :numref:`sec_softmax_scratch`，其元素 $C_{ij} = P_S(\hat{c} = i \mid y = j)$ 在带标签的源验证数据上估计。因为 $\hat{c}$ 只是 $\mathbf{x}$ 的函数，而 $p(\mathbf{x} \mid y)$ 在标签偏移下不变，所以 $P_T(\hat{c} = i \mid y = j) = C_{ij}$ 在目标域上同样成立。由全概率定律（law of total probability），无标签目标输入上各类预测频率组成的向量 $\boldsymbol{\mu} \in \mathbb{R}^q$ 满足 :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`

$$
\begin{aligned}
\mu_i &= \sum_{j=1}^q P(\hat{c} = i \mid y = j)\, p_T(y = j) = \sum_{j=1}^q C_{ij}\, p_T(y = j), \\
\textrm{or} \quad \mathbf{C}\, \mathbf{p}_T &= \boldsymbol{\mu}.
\end{aligned}
$$
:eqlabel:`eq_label-shift-system`

只要 $\mathbf{C}$ 可逆（若分类器把每个类别都判对一半以上，即 $C_{jj} > 1/2$，则可逆性就有保证；见练习 :exref:`ex_environment-and-distribution-shift-label-shift-system`），求解这个 $q \times q$ 线性方程组 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$，不需要任何一个目标标签，就能恢复未知的目标类别比例。此外，若源分类器给出的概率近似源后验（posterior）$p_S(y \mid \mathbf{x})$（这比 :numref:`sec_classification` 中的最高类校准（calibration）更强），贝叶斯法则不必重新训练，就能立刻把预测适应到目标域：把对数先验偏移（log-prior shift）$\log(\hat{p}_T(y) / p_S(y))$ 加到每个类别的 logit 上。

让我们在 Fashion-MNIST 上检验混淆矩阵求逆和贝叶斯 logit 调整（Bayes logit adjustment）。先在均衡的训练划分上训练 `d2l.SoftmaxRegression`，并收集它的验证 logit `O`、标签 `y` 和预测类别 `pred = O.argmax(axis=1)`：

```{.python .input #environment-and-distribution-shift-label-shift-on-fashion-mnist}
data = d2l.FashionMNIST(batch_size=256)
model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.display = False
trainer.fit(model, data)
O, y = [], []
for X, Y in data.val_dataloader():
    O.append(d2l.numpy(model(X)))
    y.append(d2l.numpy(Y))
O, y = np.concatenate(O), np.concatenate(y)
pred = O.argmax(axis=1)
```

接下来，把 $10{,}000$ 个验证样本随机划分成一个有 $5{,}000$ 张图像的源验证集 `src`（用来估计列归一化的 $10 \times 10$ 混淆矩阵 `C`）和一个目标池 `pool`，再从中抽取偏斜的目标集 `tgt`，其中全部服装的 $50\%$ 是衬衫（$400$ 件衬衫，其余每个类别 $45$ 件），然后由无标签目标的预测频率 `mu` 求解 `p_hat = np.linalg.solve(C, mu)`：

```{.python .input #environment-and-distribution-shift-label-shift-on-fashion-mnist-2}
perm = rng.permutation(len(y))
src, pool = perm[:5000], perm[5000:]  # Source validation set; target pool
C = np.zeros((10, 10))
np.add.at(C, (pred[src], y[src]), 1)  # The confusion matrix of the source
C /= C.sum(axis=0, keepdims=True)     # Each column sums to 1
counts = np.full(10, 45)
counts[6] = 400                       # Half of the target images are shirts
p_T = counts / counts.sum()
tgt = np.concatenate([rng.choice(pool[y[pool] == j], counts[j], replace=False)
                      for j in range(10)])
mu = np.bincount(pred[tgt], minlength=10) / len(tgt)  # Needs no labels
p_hat = np.linalg.solve(C, mu)
for j, name in enumerate(data.text_labels(range(10))):
    print(f'{name:10s} true {p_T[j]:.2f}, predicted {mu[j]:.3f}, '
          f'estimated {p_hat[j]:.3f}')
```

最后，把对数先验偏移 `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` 加到目标 logit `O[tgt]` 上，使分类器的预测适应估计得到的目标分布，并比较调整前后的目标准确率：

```{.python .input #environment-and-distribution-shift-label-shift-on-fashion-mnist-3}
log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)  # log p_T(y) - log p_S(y)
accuracy = lambda O: (O.argmax(axis=1) == y[tgt]).mean()
print(f'target accuracy: {accuracy(O[tgt]):.3f} as trained, '
      f'{accuracy(O[tgt] + log_w):.3f} adapted to the estimated proportions')
```


尽管原始分类器只在目标图像的 $\sim 20\%$–$40\%$ 上预测“衬衫”（其余溢进相貌相近的上衣），$\mathbf{C}^{-1}\boldsymbol{\mu}$ 仍能解开这种混淆，恢复出接近真实值 $0.50$ 的衬衫比例（通常只差几个百分之一，偶尔会偏出将近十分之一）；把 $\log(\hat{\mathbf{p}}_T / 0.1)$ 加到 logit 上，则在零个目标标签、零次梯度步的条件下，把目标准确率提升大约 5 到 15 个百分点。

## 概念偏移与反馈（Concept Shift and Feedback）

当*概念偏移*改变的是 $p(y \mid \mathbf{x})$ 本身时，历史标签已经过时，对旧数据做任何重要性再加权都教不会新的标注规则；必须在持续到来的一小批新标注样本上不断监测，并定期微调或重新训练。

当模型的预测会触发*重塑未来训练数据的行动*时（*表演性预测*（performative prediction）与*反馈循环*），就需要格外小心。在预测性警务（predictive policing）里（:numref:`fig_mdl-clf-feedback-loop`），向预测犯罪较高的社区增派巡逻，会让那里被记录下来的事件变多；把这些有偏的逮捕记录送回下一轮训练，会在一个失控的循环里强化原来的预报。要打破或审计这样的循环，需要随机化的探索或独立的数据采集，从而从被动的监督学习（supervised learning）跨入*强化学习*（reinforcement learning）（:numref:`chap_reinforcement_learning`）。

![预测性警务中失控的反馈循环：模型预测引导巡逻如何分配，巡逻出现在哪里决定事件在哪里被观测到，而记录下来的事件成为下一份训练数据集。](../img/mdl-clf-feedback-loop.svg)
:label:`fig_mdl-clf-feedback-loop`

## 小结

若没有一条把源 $p_S(\mathbf{x}, y)$ 与目标 $p_T(\mathbf{x}, y)$ 联系起来的结构性不变性（invariance），就不可能适应无标签的部署环境。联合分布或者是协变量偏移（$p(y \mid \mathbf{x})$ 固定而 $p(\mathbf{x})$ 漂移），或者是标签偏移（$p(\mathbf{x} \mid y)$ 固定而 $p(y)$ 漂移），或者是概念偏移（$p(y \mid \mathbf{x})$ 漂移）。在支撑重叠的协变量偏移下，用 $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$ 给源损失加权——该权重由一个把源输入与无标签目标输入分开的逻辑回归域分类器估计——就能让误设的模型对齐目标风险。在标签偏移下，经由 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 对源混淆矩阵求逆，可以从无标签的目标预测中恢复目标类别比例，并直接把 $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$ 加到已校准的 logit 上完成适应。当概念偏移或由决策驱动的反馈循环改变环境本身时，被动再加权就不够了：已经部署的系统需要新的目标标签，以及独立的探索。

## 练习

1. **缺失的支撑。** 设在输入的某个区域
   $\mathcal{A}$ 上 $p_S(\mathbf{x}) = 0$，该区域在目标下的概率为 $\pi > 0$，并且在其余任何地方 $p_S(\mathbf{x}) > 0$。在
   $\mathcal{A}$ 之外定义
   $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$。
    1. 证明加权源风险
       $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$
       等于去掉 $\mathcal{A}$ 的贡献之后的目标风险。把缺失的那一项写成 $\pi$ 乘以一个条件期望（conditional expectation）。
    1. 解释为何无论怎样选择源样本上的权重，都无法恢复这个缺失项。构造两个模型，它们在
       $\mathcal{A}$ 之外一致，加权源风险相同，但目标风险不同。

1. [code] **再加权何时失败。**
   :numref:`subsec_covariate-shift-correction` 的代码（`fit_logreg`、`X_src`、`X_tgt`、`label`）把目标均值放在 $(2, 0)$。让目标均值扫过 $(s, 0)$，其中 $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$，保持 $n = 1000$，标注规则不变。
    1. 对每个 $s$，报告域分类器 $h$ 在留出的合并数据上的准确率，并从其随 $s$ 的增长解释这次偏移有多容易被检测出来。
    1. 对每个 $s$，记录未加权、加权和截断（$c = 5$）模型的目标准确率，以及始终预测目标里最常见类别的准确率。解释为何在 $s$ 很大时，单看目标准确率无法说明再加权是否起了作用。
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

1. **标签偏移方程组。** 设 $\mathbf{C}$ 为 :eqref:`eq_label-shift-system` 中列归一化的混淆矩阵。
    1. 证明只要每个类别 $j$ 都满足 $C_{jj} > \frac{1}{2}$，$\mathbf{C}$ 就可逆。提示：假设对某个 $\mathbf{v} \neq \mathbf{0}$ 有 $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$，考察 $|v_j|$ 最大的那一列 $j$，并利用该列的元素和为 1。
    1. 举出一个使 $\mathbf{C}$ 奇异的分类器例子，并说明此时 $\boldsymbol{\mu}$ 仍能揭示 $\mathbf{p}_T$ 的哪些信息。
    1. 对两个类别，证明阳性预测所占比例 $\mu_1$ 上的误差 $\delta$ 会把阳性比例的估计改变 $\delta/(C_{11} - C_{10})$。利用从 $m$ 个目标输入估计的比例的标准误（standard error）$\sqrt{\mu_1 (1 - \mu_1)/m}$，求筛查例子需要多少个目标输入，才能使患病者估计比例的标准误为 0.01。对同一总体（population），用较弱的检验 $C_{11} = 0.6$ 与 $C_{10} = 0.4$ 再做一次。
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`


1. [code] **学到的权重与真实权重。** ● 复用练习
   :exref:`ex_environment-and-distribution-shift-when-reweighting-fails`
   里对目标均值 $(s, 0)$ 的扫描。
    1. 把真实对数比 $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ 推导为 $s$ 的函数，并在每个 $s$ 上与学到的 $h$ 比较。解释域分类器何以在很大的 $s$ 上达到很高的准确率，同时 $h$ 却远离真实对数比。
    1. 证明在源分布下，真实权重满足
       $\mathbb{E}[\beta(\mathbf{x})] = 1$ 与 $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$，因此当 $n$ 很大时，它们的有效样本量大约是
       $n e^{-s^2}$。对 $n = 1000$ 与 $s = 1, 2, 3$ 计算该值。
    1. 对每个 $s$，在实际的源样本上计算真实权重与学到的权重的有效样本量。解释为何在 $s = 2$ 时，这个样本值通常远大于
       $1000\, e^{-4} \approx 18$，以及这意味着不能只凭样本来判断一次再加权拟合是否可靠。在 $c = 5$ 处截断能否补上这一不足？
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

1. **由无标签数据判断偏移假设。** ● 在一个二元的源域中，
   $p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$，标量输入满足
   $x \mid y = 1 \sim \mathcal{N}(1, 1)$ 与
   $x \mid y = 0 \sim \mathcal{N}(-1, 1)$。因此
   $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$。无标签的目标输入服从混合分布

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. 假设发生的是标签偏移。给出 $p_T(y = 1)$，以及贝叶斯最优目标分类器在 $x$ 上的阈值。
    1. 改为假设协变量偏移，且 $p_T(x)$ 相同。用数值方法计算 $p_T(y = 1)$，并给出贝叶斯最优阈值。
    1. 用你的结果解释：为何无标签目标样本的任何统计量，都不能判定本节的两种校正究竟哪一种适用。


[讨论](https://d2l.discourse.group/t/105)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.6]{.kicker}

环境与分布偏移：协变量偏移、标签偏移与概念偏移<br>**联合分解 · 协变量偏移 · 密度比重要性加权 · 域分类器 · 标签偏移求逆 · 反馈循环**
:::
:::

::: {.slide title="测试准确率为何在部署中崩塌"}
[部署缺口]{.kicker}

§{chap_classification_generalization} 中的每一条统计保证都假定，部署数据与我们的训练划分和测试划分来自完全相同的分布 $p_S(\mathbf{x}, y)$。实践中，部署分布 $p_T(\mathbf{x}, y)$ 在不断地漂移：

::: {.cols .vc}
::: {.col}
![](../img/cat-dog-train.png){.nostretch width=100%}
:::

::: {.col}
![](../img/cat-dog-test.png){.nostretch width=100%}
:::
:::

- **被动偏移与主动偏移（active shift）：** 相机和医院扫描仪被升级（照片 $\to$ 卡通），季节性疫情会在一夜之间改变疾病流行率，而已部署的决策规则会引发人的策略性适应（*Goodhart 定律*：批准牛津鞋的贷款申请，会让申请人换鞋，却并不降低违约风险）。
:::

::: {.slide title="为何无标签适应需要不变性假设"}
[没有假设就无法迁移]{.kicker}

::: {.cols .vc}
::: {.col}
部署时，我们观测到带标签的**源**样本 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$，以及**无标签目标**输入 $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$：

- **对抗性的标签对调反例：** 设 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，而条件标签在一夜之间被悄悄对调（$p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$）。
- **无标签输入下的不可识别性（unidentifiability）：** 因为 $p_T(\mathbf{x}) = p_S(\mathbf{x})$，对无标签目标输入做的任何检验都永远检测不到这次对调（$100\%$ 的源准确率 $\to 0\%$ 的目标准确率）。
:::

::: {.col .fig .big}
@fig:ch03-cls-label-swap-trap
:::
:::
:::

::: {.slide title="两种分解定义三种偏移情形"}
[分布偏移的分类]{.kicker}

::: {.cols .vc}
::: {.col}
每一个联合分布 $p(\mathbf{x}, y)$ 都可以沿两个因果方向分解：

$$p(\mathbf{x}, y) = p(\mathbf{x})\,p(y \mid \mathbf{x}) = p(y)\,p(\mathbf{x} \mid y)$$

- **协变量偏移（$\mathbf{x} \to y$）：** $p(\mathbf{x})$ 漂移，而 $p(y \mid \mathbf{x})$ 保持不变（例如照片 $\to$ 卡通）。
- **标签偏移（$y \to \mathbf{x}$）：** $p(y)$ 漂移，而 $p(\mathbf{x} \mid y)$ 保持不变（例如冬季流感暴发）。
- **概念偏移：** 条件规则 $p(y \mid \mathbf{x})$ 本身随地域或时间漂移（“soda” 与 “pop”）。
:::

::: {.col .fig}
@fig:ch03-cls-causal-factorizations
:::
:::
:::

::: {.slide title="从几何上比较三种偏移情形"}
[一维输入密度与最优贝叶斯边界]{.kicker}

源（上）与目标（下）的联合密度 $p(x, y)$；虚线是贝叶斯最优边界：

![](../img/mdl-clf-shift-types.svg){.nostretch width=50% fig-align="center"}

- **协变量偏移（左）：** $p(x)$ 向右移动，而 $p(y \mid x)$ 与贝叶斯边界保持不变——然而在 $p_S(x)$ 稠密处拟合的误设模型，可能在 $p_T(x)$ 所在之处失败。
- **标签偏移（中）与概念偏移（右）：** 改变 $p(y)$ 会经由 $p(y \mid x) \propto p(x \mid y)p(y)$ 把边界推向更稀有的类别；概念偏移则直接改变 $p(y \mid x)$。
:::

::: {.slide title="协变量偏移与标签偏移的细节"}
[为何误设的模型需要再加权]{.kicker}

::: {.cols .vc}
::: {.col}
- **协变量偏移（$p(y \mid \mathbf{x})$ 固定）：** 若 $\mathcal{F}$ 包含真实的 $p(y \mid \mathbf{x})$，在无限的源数据上拟合就会处处最优。能力有限的模型（用一条直线去拟合弯曲的边界）则会牺牲 $p_S(\mathbf{x})$ 很小之处的准确率。
- **标签偏移（$p(\mathbf{x} \mid y)$ 固定）：** 适应只需要 **$q$ 个类别比例** $p_T(y)$，而不需要 $\mathbb{R}^d$ 上的密度比。
:::

::: {.col .fig}
![](../img/mdl-clf-shift-covariate.svg){.nostretch width=76%}
:::
:::
:::

::: {.slide title="概念偏移：标注规则在移动"}
[地理上与时间上的漂移]{.kicker}

::: {.cols .vc}
::: {.col}
- **标签语义在偏移：** 在概念偏移中，条件分布 $p(y \mid \mathbf{x})$ 本身在改变——同样的产品特征或饮料描述，在中西部对应 `"pop"`，在东北部对应 `"soda"`，在南部对应 `"coke"`。
- **为何无标签输入修复不了概念偏移：** 当 $p(y \mid \mathbf{x})$ 漂移而 $p(\mathbf{x})$ 不变时，历史标签已经过时；适应需要收集一小批新的目标标签，并持续微调或重新训练。
:::

::: {.col .fig}
![](../img/popvssoda.png){.nostretch width=100%}
:::
:::
:::

::: {.slide title="协变量偏移下的重要性加权"}
[让源上的训练对齐目标风险]{.kicker}

::: {.cols .vc}
::: {.col}
在协变量偏移下（$p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$），只要支撑重叠（凡 $p_T(\mathbf{x}) > 0$ 处都有 $p_S(\mathbf{x}) > 0$），目标风险就可以改写成关于 $p_S$ 的加权期望（Shimodaira，2000）：

$$R_T[f] = \mathbb{E}_{(\mathbf{x}, y)\sim p_S}\!\Big[\beta(\mathbf{x})\,l(f(\mathbf{x}), y)\Big], \qquad \beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})}$$

- **加权经验风险最小化：** 在 $n$ 个带标签的源样本上，最小化 $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$。
:::

::: {.col .fig}
@fig:ch03-cls-importance-reweight
:::
:::
:::

::: {.slide title="支撑重叠、右尾爆炸与权重截断"}
[方差（variance）与有效样本量]{.kicker}

重要性加权面临两个根本的统计隐患：

::: {.cols .vc}
::: {.col}
- **缺失的支撑（在 $p_T(\mathbf{x}) > 0$ 处 $p_S(\mathbf{x}) = 0$）：** 如果源对照只有 20 岁的人，而目标患者是 70 岁的人，则 $\beta(\mathbf{x})$ 没有定义，对 20 岁的人再加权也造不出 70 岁的数据。
- **权重爆炸与有效样本量（$n_{\text{eff}}$）：** 当 $p_S = \mathcal{N}(0,1)$、$p_T = \mathcal{N}(2,1)$ 时，$\beta(x_1) = e^{2x_1 - 2}$ 在 $x_1 = 3$ 处达到 $55$，有效样本量于是塌缩：
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$
- **权重截断：** 把 $\tilde{\beta}_i = \min(\beta_i, c)$ 封顶（例如 $c = 5$），用很小的偏差换取方差的大幅下降。
:::

::: {.col .fig}
![](../img/mdl-clf-density-ratio.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用域分类器估计密度比"}
[避开高维密度估计]{.kicker}

::: {.cols .vc}
::: {.col}
不必在 $\mathbb{R}^d$ 里分别估计 $p_S(\mathbf{x})$ 和 $p_T(\mathbf{x})$，而是把 $n$ 个源输入（$z = 0$）与 $m$ 个无标签目标输入（$z = 1$）合并，训练一个逻辑回归**域分类器** $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$：

$$\frac{P(z = 1 \mid \mathbf{x})}{P(z = 0 \mid \mathbf{x})} = \frac{m}{n}\,\frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} = \exp\!\big(h(\mathbf{x})\big)$$

- **直接的密度比公式：** $\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$，**一个目标标签都不需要**。
:::

::: {.col .fig}
@fig:ch03-cls-domain-classifier
:::
:::
:::

::: {.slide title="二维协变量偏移基准：设定"}
[平移高斯之下的抛物线真实边界]{.kicker}

设 $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$，$p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$，不变的真实规则为 $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$：

@-environment-and-distribution-shift-covariate-shift-correction-1
:::

::: {.slide title="训练域分类器与重要性权重"}
[平移高斯之下的抛物线真实边界]{.kicker}

把 `X_src`（$z = 0$）与 `X_tgt`（$z = 1$）合并，即可估计对数密度比 $h(\mathbf{x})$、源权重 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ 以及它们的有效样本量：

@-environment-and-distribution-shift-covariate-shift-correction-2
:::

::: {.slide title="域分类器恢复出对数比"}
[平移高斯之下的抛物线真实边界]{.kicker}

::: {.cols .vc}
::: {.col}
@!environment-and-distribution-shift-covariate-shift-correction-2

- **对数比与截断：** 学到的 $h(\mathbf{x}) \approx 2x_1 - 2$ 与 $\log(p_T/p_S)$ 吻合，而把 $\beta_i \le 5$ 截断可以把 $n_{\mathrm{eff}}$ 提升到 $\sim 200$。
- **偏移已被检出：** 留出数据上的域准确率 $\approx 0.84$，达到贝叶斯上限 $\Phi(1) \approx 0.84$（随机猜测为 $0.50$）。
:::

::: {.col .fig}
@fig:ch03-cls-ess-clipping
:::
:::
:::

::: {.slide title="重要性加权的逻辑回归"}
[未加权、重要性加权与截断的经验风险最小化]{.kicker}

::: {.cols .vc}
::: {.col}
在 `fit_logreg` 内部，把每个源样本的梯度残差乘以 $\beta_i = \exp(h(\mathbf{x}^{(i)}))$：

@-environment-and-distribution-shift-a-two-dimensional-example-2
:::

::: {.col .fig}
@fig:ch03-cls-weighted-grad
:::
:::
:::

::: {.slide title="加权逻辑回归抬高目标准确率"}
[未加权、重要性加权与截断的经验风险最小化]{.kicker}

再加权把目标准确率从 $\sim 50\%$–$60\%$ 提升到 $\sim 95\%$，而且一个目标标签都不用：

@environment-and-distribution-shift-covariate-shift-correction-3
:::

::: {.slide title="重要性权重如何让线性决策边界倾斜"}
[协变量偏移校正的几何效果]{.kicker}

把源点云（圆的面积 $\propto \beta_i$）、平移后的目标点云（橙色）以及拟合得到的线性边界画出来，就解释了准确率跃升的 $35$ 到 $45$ 个点：

::: {.cols .vc}
::: {.col}
- **未加权的线性边界（绿色）：** 在 $(0, 0)$ 附近用一条几乎水平的直线（$x_2 \approx -0.6$）去拟合抛物线的底部，把 $(2, 0)$ 附近将近一半的目标点云分错。
- **重要性加权的边界（红色）：** 压低 $x_1 \le 0$ 附近的点，并强调右尾里的源点（$x_1 > 1$），让直线贴向目标数据所在的抛物线右支。
:::

::: {.col .fig}
@!environment-and-distribution-shift-a-two-dimensional-example-3
:::
:::
:::

::: {.slide title="用混淆矩阵校正标签偏移"}
[黑盒偏移估计（Black-Box Shift Estimation, BBSE / Saerens 等）]{.kicker}

::: {.cols .vc}
::: {.col}
在**标签偏移**下（$p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$，$p_T(y) \neq p_S(y)$），如何从**无标签**的目标输入估计未知的目标先验 $\mathbf{p}_T \in \mathbb{R}^q$？

- **列归一化混淆矩阵 $\mathbf{C}$ 的不变性：** 因为 $p(\mathbf{x} \mid y)$ 不变，$C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ 在源和目标上相同。
- **目标预测 $\boldsymbol{\mu}$ 上的全概率定律：**
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$
:::

::: {.col .fig}
@fig:ch03-cls-bbse-pipeline
:::
:::
:::

::: {.slide title="对 C 求逆以恢复目标类别比例"}
[临床算例与可逆条件]{.kicker}

::: {.cols .vc}
::: {.col}
只要 $\mathbf{C}$ 可逆（若每个类别的召回率（recall）$C_{jj} > 1/2$ 就有保证），求解 $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ 就能在零个目标标签的情况下恢复目标类别先验：

- **临床算例（灵敏度（sensitivity）$90\%$，假阳性率（false positive rate, FPR）$5\%$）：** 当冬季诊所看到的阳性标记为 $\mu_2 = 13.5\%$ 时：
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  从而把 $10\%$ 的真实流感流行率从 $4.5\%$ 的假警报和 $1\%$ 的漏诊里解开。
:::

::: {.col .fig}
@fig:ch03-cls-clinical-bbse
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上解开标签偏移"}
[衬衫升至 50% 与即时的贝叶斯 logit 调整]{.kicker}

在 $5{,}000$ 张均衡的验证图像上估计 $\mathbf{C}$，并在一个无标签目标集上测试，其中**衬衫从 $10\%$ 升到 $50\%$**：

@!environment-and-distribution-shift-label-shift-on-fashion-mnist-2

@environment-and-distribution-shift-label-shift-on-fashion-mnist-3
:::

::: {.slide title="即时的贝叶斯 logit 调整"}
[衬衫升至 50% 与即时的贝叶斯 logit 调整]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时的贝叶斯 logit 调整：** 把 $\log\frac{\hat{p}_T(y)}{p_S(y)}$ 加到每个类别的 logit 上，在零次梯度步里把目标准确率提升 $\sim 5\text{--}15$ 个点。
- **无需重新训练：** 源的权重保持不动；移动的只是类别先验。
:::

::: {.col .fig}
@fig:ch03-cls-logit-prior-shift
:::
:::
:::

::: {.slide title="概念偏移与表演性反馈循环"}
[当模型重塑自身所处的环境]{.kicker}

在已经部署的社会技术系统里，预测并不只是在观察世界——它们会触发**行动**，从而改变未来的数据分布（*表演性预测*）：

::: {.cols .vc}
::: {.col}
- **预测性警务中失控的反馈循环：** 社区 $A$ 的预测犯罪较高，就会向 $A$ 增派巡逻；巡逻增加之后，$A$ 里更多轻微违法行为被记录下来，而社区 $B$ 无人巡逻；在记录到的逮捕上重新训练，会强化最初的偏差。
- **打破反馈循环：** 被动的重要性再加权无法修复被模型自身决策审查掉的数据；审计需要随机化探索（赌博机（bandit）/ 强化学习）或独立的结果测量。
:::

::: {.col .fig}
![](../img/mdl-clf-feedback-loop.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：诊断并修正分布偏移"}
[概念检查]{.kicker}

检验你对分布偏移的诊断能力和数学理解：

1. **给偏移分类：** 判断下面每个情景是*协变量偏移*、*标签偏移*还是*概念偏移*：*(a)* 把高速公路收费相机升级到更高的对比度；*(b)* 夏日热浪使网店里凉鞋订单所占的份额变成原来的三倍；*(c)* 一本精神病学手册修订了某种病情的诊断标准。
2. **重要性权重之比：** 在我们的二维高斯例子里，$\beta(\mathbf{x}) = \exp(2x_1 - 2)$，源上位于 $(3, 0)$ 的点比起位于 $(1, 0)$ 的点，权重大多少倍？偏移距离为 $s = 2$ 时，理论上大 $n$ 的有效样本量之比 $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$ 是多少（$\mathbb{E}_S[\beta^2] = e^{s^2}$）？
3. **没有因果知识时不可识别（练习 5）：** 如果无标签目标输入 $x$ 向正值方向偏移，对无标签目标输入做的任何统计检验，能否告诉你发生的是*协变量偏移*还是*标签偏移*？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** *(a)* 协变量偏移（$p(\mathbf{x})$ 改变，车辆身份 $p(y\mid\mathbf{x})$ 保持不变）；*(b)* 标签偏移（$p(y)$ 改变，产品照片 $p(\mathbf{x}\mid y)$ 保持不变）；*(c)* 概念偏移（$p(y\mid\mathbf{x})$ 改变）。**(2)** $\beta(3,0) = e^4 \approx 54.6$，而 $\beta(1,0) = e^0 = 1$（前者是后者的 $54.6\times$）；理论上 $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ 个有效样本。**(3)** 不能：完全相同的目标边缘 $p_T(x)$，既可以来自 $p_T(x)$ 偏移而 $p(y\mid x)$ 固定（此时最优阈值保持不变），也可以来自 $p_T(y=1)$ 上升而 $p(x\mid y)$ 固定（此时最优阈值会移动）。选对校正方法，需要关于域的因果知识。
:::
:::

::: {.slide title="小结：分布偏移的情形与校正"}
[本节小结]{.kicker}

| 偏移情形 | 不变因子 | 校正算法 | 关键要求与陷阱 |
|:--|:--|:--|:--|
| **协变量偏移** | $p(y \mid \mathbf{x})$ 固定（$p(\mathbf{x})$ 偏移） | 用来自逻辑回归域分类器的 $\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$ 做加权经验风险最小化 | 需要支撑重叠（$p_S > 0$ 在 $p_T > 0$ 处成立）；截断 $\min(\beta_i, c)$ 以保住 $n_{\mathrm{eff}}$ |
| **标签偏移** | $p(\mathbf{x} \mid y)$ 固定（$p(y)$ 偏移） | 求解 $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ 得到目标先验；按 $\hat{p}_T(y)/p_S(y)$ 再加权，或把 logit 加上 $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ | 需要可逆的源混淆矩阵 $\mathbf{C}$（若每个类别的召回率 $C_{jj} > 1/2$ 则有保证） |
| **概念偏移** | 两者都不是（$p(y \mid \mathbf{x})$ 漂移） | 在新标注的目标数据上持续监测，并定期微调 / 重新训练 | 当 $p(\mathbf{x})$ 不变时，无标签目标输入检测不到概念偏移 |
| **反馈循环** | 表演性的：模型的行动改变 $p_T(\mathbf{x}, y)$ | 收集未被模型决策过滤的独立留出数据；使用随机化探索 | 在被模型审查过的日志上重新训练，会造成自我确认的失控循环 |
:::
