```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 泛化（Generalization）
:label:`sec_generalization_basics`

想象两位大学生 Ellie 与 Irene，正靠做往年试卷准备一场统计学（statistics）期末考试。Ellie 把每一道往年题目及其精确的数值答案逐字背下；拿这些练习卷来评分，她得到 100%。Irene 则致力于理解底层的概念与公式；由于偶尔的算术失误，她在练习题上得到 92%，然而当真正的期末考试带着全新的题目到来时，Irene 得到 90%，Ellie 却答得一塌糊涂。

机器学习（machine learning）模型（model）面对的是同样的分界。我们的最终目标从来不是仅仅在已经拥有的有限*训练集*（training set）上取得好分数，而是要对从更广的总体（population）中抽取的未见样本（example）做出准确预测，这一性质称为*泛化*（generalization）。在前面的合成线性回归（linear regression）里，我们用 1,000 个样本拟合 3 个参数（parameter），死记硬背并无可能，训练损失（loss）紧随着验证（validation）损失。然而，一旦模型类（model class）丰富到能够绕着个别数据点弯曲，把训练误差（training error）压到零，反而会使新数据上的预测*更差*。在本节中，我们形式化训练误差与泛化误差的区别，通过多项式（polynomial）曲线拟合（curve fitting）演示*欠拟合*（underfitting）与*过拟合*（overfitting），拆开*偏差–方差分解*（bias–variance decomposition），并引入*验证集*（validation set）与*$K$ 折交叉验证*（$K$-fold cross-validation），以便有原则地做模型选择（model selection）。

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #generalization-polynomial-curve-fitting-1}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

## 训练误差与泛化误差（Training Error and Generalization Error）
:label:`subsec_empirical-risk-and-risk`

在监督学习（supervised learning）中，我们假定训练样本以及部署（deployment）时将遇到的未来测试样本，都独立地抽自同一个底层概率分布（probability distribution）$P(\mathbf{x}, y)$——这就是*独立同分布*（independent and identically distributed, i.i.d.）假设。

给定从 $P$ 中独立同分布抽取的 $n$ 个样本所组成的有限训练数据集（dataset）$\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$，预测器（predictor）$f$ 在损失 $l$ 下的*训练误差*（或*经验风险*（empirical risk））是 $\mathcal{D}$ 上的样本平均：

$$R_{\textrm{emp}}[f] = \frac{1}{n} \sum_{i=1}^n l\left(\mathbf{x}^{(i)}, y^{(i)}, f(\mathbf{x}^{(i)})\right).$$
:eqlabel:`eq_empirical-risk-min`

与此相对，*泛化误差*（或*真实风险*（true risk）/ *总体风险*（population risk））是从 $P$ 中新抽的一个样本 $(\mathbf{x}, y)$ 上的期望（expectation）损失：

$$R[f] = \mathbb{E}_{(\mathbf{x}, y) \sim P}\Big[l\big(\mathbf{x}, y, f(\mathbf{x})\big)\Big] = \int l\big(\mathbf{x}, y, f(\mathbf{x})\big)\, dP(\mathbf{x}, y).$$
:eqlabel:`eq_true-risk`

我们希望找到使真实风险 $R[f]$ 最小的函数 $f$，却无法直接接触分布 $P$：能观测到的只有有限样本 $\mathcal{D}$，因此训练算法（algorithm）转而最小化 $R_{\textrm{emp}}[f]$（*经验风险最小化*（empirical risk minimization））。

为什么 $R_{\textrm{emp}}[\hat{f}]$ 会如此严重地低估 $R[\hat{f}]$？倘若在看到 $\mathcal{D}$ 之前就预先选定一个*固定*的函数 $f$，那么根据大数定律（law of large numbers），$R_{\textrm{emp}}[f]$ 会是 $R[f]$ 的无偏估计（unbiased estimate），涨落的量级为 $1/\sqrt{n}$。然而，训练得到的模型 $\hat{f}$ *并不是*独立于 $\mathcal{D}$ 而固定的：它是为了最小化 $\mathcal{D}$ 上的误差，从整个模型类 $\mathcal{F}$ 中专门挑出来的。只要 $\mathcal{F}$ 灵活到能够抓住 $\mathcal{D}$ 里偶然的噪声（noise）巧合，训练误差 $R_{\textrm{emp}}[\hat{f}]$ 相对于真实风险 $R[\hat{f}]$ 就会乐观地偏低（练习 :exref:`ex_generalization-optimism`）。要如实地度量 $R[\hat{f}]$，必须在一份独立的、留出（held-out）的*测试集*（test set）（或验证集）$\mathcal{D}'$ 上评估 $\hat{f}$，而这份数据在拟合其参数时没有起过任何作用。

## 欠拟合与过拟合（Underfitting and Overfitting）

把训练误差与验证误差加以比较，可以诊断两种相反的失效模式：

- **欠拟合（高偏差）：**模型过于刚硬，捕捉不到数据中真实的底层趋势，于是训练误差与验证误差*都*居高不下，并且彼此接近。
- **过拟合（高方差）：**相对于数据集的规模，模型灵活到在信号（signal）之外还拟合了训练样本里的随机噪声；训练误差变得极小，验证误差却升得高得多，从而拉开很大的*泛化差距*（generalization gap）$R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$。

### 多项式曲线拟合（Polynomial Curve Fitting）
:label:`subsec_polynomial-curve-fitting`

不必离开线性回归，就能看到欠拟合、匹配得当的拟合，以及灾难性的过拟合如何展开。设标量（scalar）输入 $x$ 从 $[-1, 1]$ 上均匀抽取，真实标签（label）由一条光滑曲线加上高斯噪声（Gaussian noise）生成，

$$y = f^*(x) + \epsilon, \qquad f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3, \qquad \epsilon \sim \mathcal{N}(0, \sigma^2),$$

其中 $\sigma = 0.1$。注意，平方误差（squared error）$(\hat{y} - y)^2$ 的不可约（irreducible）总体噪声底是 $\sigma^2 = 0.01$：即便真实函数 $f^*(x)$，也会因为不可预测的噪声 $\epsilon$ 而承担 $0.01$ 的期望平方误差。

要用线性回归去拟合一条弯曲的函数，我们把标量输入 $x$ 映射成单项式（monomial）*多项式特征*（polynomial features）组成的向量 $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$。一个 $k$ 次多项式

$$\hat{y} = \sum_{j=0}^k w_j x^j$$

对 $x$ 是非线性的，但**对权重（weight）$\mathbf{w} = (w_0, \ldots, w_k)^\top$ 是线性的**。因此，构造元素为 $X_{ij} = (x^{(i)})^j$ 的 Vandermonde 设计矩阵（Vandermonde design matrix）$\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$，再调用 `lstsq`（正如 :numref:`subsec_linear-regression-analytic-solution` 中所做的那样），就可以在 $n$ 个训练点上拟合任意的 $k$ 次多项式。让我们生成 $n = 20$ 个训练点和 $1{,}000$ 个测试点（多到足以准确估计测试误差），然后比较三个次数：$k = 1$（一条直线）、$k = 3$（一条三次曲线），以及 $k = 19$（一个 19 次多项式，用 $20$ 个参数对应 $20$ 个点）：

```{.python .input #generalization-polynomial-curve-fitting-2}
def target(x):
    """The cubic f* that generates the labels."""
    return 5 + 1.2 * x - 3.4 * x**2 + 5.6 * x**3

def make_data(rng, n, sigma):
    """Draw n inputs uniformly from [-1, 1] and label them by the noisy cubic."""
    x = rng.uniform(-1, 1, n)
    return x, target(x) + rng.normal(0, sigma, n)

sigma = 0.1                               # standard deviation of the noise
rng = np.random.default_rng()             # a new random draw on every run
x_train, y_train = make_data(rng, 20, sigma)  # few, so high degrees overfit
x_test, y_test = make_data(rng, 1000, sigma)
```

下面，`features(x, d)` 构造设计矩阵 $[1, x, \ldots, x^d]$，`fit_degree` 求出精确的最小二乘（least squares）权重，`mse` 计算普通的均方误差（mean squared error）（省去 $\frac{1}{2}$ 这一因子，使噪声底恰好落在 $\sigma^2 = 0.01$）：

```{.python .input #generalization-polynomial-curve-fitting-3}
def features(x, d):
    """Design matrix whose columns are the powers x^0, x^1, ..., x^d."""
    return x.reshape(-1, 1) ** np.arange(d + 1)

def fit_degree(x, y, d):
    """Least-squares weights of the degree-d polynomial fitted to (x, y)."""
    return np.linalg.lstsq(features(x, d), y, rcond=None)[0]

def mse(w, x, y):
    """Mean squared error of the polynomial with weights w on (x, y)."""
    return ((features(x, len(w) - 1) @ w - y) ** 2).mean()
```

让我们把次数为 $1$、$3$ 和 $19$ 的拟合，与 $20$ 个带噪声的训练点以及真实的三次曲线对照着画出来：

```{.python .input #generalization-polynomial-curve-fitting-6}
xs = np.linspace(-1, 1, 200)
_, axes = d2l.plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, d in zip(axes, (1, 3, 19)):
    w = fit_degree(x_train, y_train, d)
    d2l.plot([xs, xs, x_train], [target(xs), features(xs, d) @ w, y_train],
             xlabel='x', ylim=(-7, 11), fmts=('--', '-', 'o'),
             legend=['cubic', 'fit', 'training data'] if d == 1 else None,
             axes=ax)
    ax.set_title(f'degree {d}')
```

这三幅图讲完了监督学习两种经典失效模式的全部故事：

- **次数 $k = 1$（欠拟合）：**直线无法弯曲去追随 S 形的三次曲线；训练点和测试点它都对不准。
- **次数 $k = 3$（匹配得当）：**三次多项式恰好具有 $f^*$ 的灵活程度；其拟合与真实曲线几乎无法区分。
- **次数 $k = 19$（过拟合）：**当 $k + 1 = 20$ 个参数面对 $n = 20$ 个互不相同的训练点时，该多项式有足够的自由度（degrees of freedom），可以插值（interpolate）每一个训练点（练习 :exref:`ex_generalization-exact-polynomial`）。然而在数据点之间，曲线剧烈振荡，使测试误差跃升若干个数量级。

多项式过拟合时，学到的权重 $w_j$ 本身会怎样？让我们对这三个次数分别打印训练误差、测试误差，以及最大的权重幅度 $\max_j |\hat{w}_j|$：

```{.python .input #generalization-polynomial-curve-fitting-4}
for d in (1, 3, 19):
    w = fit_degree(x_train, y_train, d)
    print(f'degree {d:2d}: train {mse(w, x_train, y_train):.2g}, '
          f'test {mse(w, x_test, y_test):.2g}, '
          f'largest |weight| {np.abs(w).max():.2g}')
```

尽管确切的数字会随每一次随机抽取略有变化，对照却非常悬殊。次数 $1$ 在两份划分上误差都很大（测试均方误差大约为 $2$，约为噪声底 $\sigma^2 = 0.01$ 的 $200$ 倍）。次数 $3$ 把训练误差和测试误差都压到 $\sigma^2 = 0.01$ 这一噪声底，其最大权重接近真实的首项系数（leading coefficient）$5.6$。次数 $19$ 把训练误差压到远低于噪声底——实质上为零——而其测试误差则爆炸许多个数量级。看看它的权重便知道机制：次数 $19$ 依赖巨大的正系数与负系数，它们在 $20$ 个训练输入上精巧地抵消，而在其余任何地方都爆炸。

把每一个次数从 $1$ 扫到 $19$，便在对数尺度（logarithmic scale）上画出完整的过渡：

```{.python .input #generalization-polynomial-curve-fitting-5}
degrees = list(range(1, 20))
weights = [fit_degree(x_train, y_train, d) for d in degrees]
train_err = [mse(w, x_train, y_train) for w in weights]
test_err = [mse(w, x_test, y_test) for w in weights]
d2l.plot(degrees, [train_err, test_err], xlabel='polynomial degree',
         ylabel='mean squared error', legend=['train', 'test'],
         yscale='log', ylim=(1e-4, 1e3))
```

随着 $k$ 增大，训练误差单调下降（因为添上 $x^{k+1}$ 只会扩大最小二乘所能使用的函数子空间（subspace）），到 $k = 19$ 时已远低于 $\sigma^2$。测试误差则走出一条经典的 **U 形曲线**：随着欠拟合消失，它陡降到 $k = 3$（或邻近的次数）处的最小值，随后又因 $x$ 的额外幂次去拟合我们那 20 个训练点中的随机噪声而攀升若干个数量级。由于 $x^{17}$ 与 $x^{19}$ 在 $[-1, 1]$ 上几乎一模一样，高次拟合用其中一者的巨大正倍数去抵消另一者的巨大负倍数，从而穿过这 20 个带噪声的点；这种不稳定性，我们在 :numref:`sec_weight_decay` 中用权重衰减（weight decay）直接加以克服。

### 偏差与方差（Bias and Variance）

为什么模型复杂度（complexity）会制造出一条 U 形的泛化曲线？让我们分解在随机数据集 $\mathcal{D}$ 上训练得到的模型 $\hat{f}_{\mathcal{D}}$ 于测试点 $x$ 处的期望平方误差，该处 $y = f^*(x) + \epsilon$（其中 $\mathbb{E}[\epsilon] = 0$，$\mathrm{Var}(\epsilon) = \sigma^2$，且 $\epsilon$ 独立于 $\mathcal{D}$）。把 $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ 写成全部大小为 $n$ 的可能训练集上的平均预测器。在 $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$ 内部加上再减去 $f^*(x)$ 与 $\bar{f}(x)$，并注意到交叉项（cross term）消失，便得到著名的*偏差–方差分解*：

$$
\begin{aligned}
\mathbb{E}_{\mathcal{D}, \epsilon}\!\left[\big(\hat{f}_{\mathcal{D}}(x) - y\big)^2\right] &= \underbrace{\big(\bar{f}(x) - f^*(x)\big)^2}_{\textrm{bias}^2(x)} \\
&\quad + \underbrace{\mathbb{E}_{\mathcal{D}}\!\left[\big(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x)\big)^2\right]}_{\textrm{variance}(x)} + \underbrace{\sigma^2}_{\textrm{noise}}.
\end{aligned}
$$
:eqlabel:`eq_generalization-bias-variance`

每个模型的期望测试误差都是三块非负项之和：

1. **平方偏差 $(\bar{f}(x) - f^*(x))^2$：**即便在无穷多个训练数据集上取平均，*平均*拟合模型距离真实函数 $f^*(x)$ 有多远。刚硬的模型（例如在三次曲线上使用直线 $k = 1$）具有很高的偏差。
2. **方差 $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$：**拟合模型从一个随机训练样本 $\mathcal{D}$ 到下一个波动得有多敏感。过于灵活的模型（$k = 12$）会随着 20 个点的每一次新抽取而剧烈摇摆，承受巨大的方差。
3. **不可约噪声 $\sigma^2$：**标签 $y$ 围绕 $f^*(x)$ 本身的方差，没有任何预测器能够胜过它。

在这个多项式实验里，三项都可以直接测量。让我们保持 $20$ 个训练输入固定，只重抽它们的标签噪声。因为最小二乘权重线性地依赖于 $\mathbf{y}$，而且噪声的均值为零，平均拟合 $\bar{f}$ 就是对无噪声标签 $f^*(x^{(i)})$ 的拟合，这恰好给出平方偏差；在训练噪声的 $200$ 次独立抽取上重新拟合，则估计出每一个测试点处的方差：

```{.python .input #generalization-bias-variance-decomposition}
noise = rng.normal(0, sigma, (len(x_train), 200))   # 200 draws of the noise
bias2, var = [], []
for d in degrees:
    w_avg = fit_degree(x_train, target(x_train), d)               # average fit
    W = fit_degree(x_train, target(x_train)[:, None] + noise, d)  # fit per draw
    bias2.append(mse(w_avg, x_test, target(x_test)))
    var.append((features(x_test, d) @ W).var(axis=1).mean())
d2l.plot(degrees, [bias2, var, [sigma**2] * len(degrees),
                   np.add(bias2, var) + sigma**2],
         xlabel='polynomial degree', ylabel='mean squared error',
         fmts=('-', 'C1-.', 'g:', 'm--'), yscale='log', ylim=(1e-4, 1e3))
d2l.plt.legend(['bias$^2$', 'variance', r'noise $\sigma^2$',
                'expected test error'], ncol=2, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1));  # above the plot
```

看这些曲线如何干净地解释测试误差的 U 形：平方偏差在次数 $1$ 和 $2$ 上很大，然后在次数 $3$（第一个丰富到能够包含这条三次曲线的函数族）处塌缩为零。与此同时，方差随着每一个新增的次数攀升，大约从 $\sigma^2(k+1)/n$ 起步（也就是按每个样本的参数个数缩放之后的噪声方差；见练习 :exref:`ex_generalization-optimism`），最终升到比噪声底高出若干个数量级。欠拟合是由*偏差*主导的误差；过拟合是由*方差*主导的误差。:numref:`fig_capacity_vs_error` 中画出的理想化权衡，在经典统计学与机器学习里反复出现：训练误差随复杂度稳步下降，而测试误差在一个中间的最佳位置达到最小（永远不会降到 $\sigma^2$ 以下）。

![训练误差与测试误差随模型复杂度的变化。在最佳复杂度的左侧，模型欠拟合，两种误差都高；在右侧，模型过拟合，其训练误差落到噪声水平以下，泛化差距变宽。](../img/mdl-gen-capacity-error.svg)
:label:`fig_capacity_vs_error`


### 模型复杂度（Model Complexity）

正如 :numref:`fig_capacity_vs_error` 用示意图所总结的，提高模型复杂度，也就是容量（capacity），会降低偏差，同时增大方差。最优的泛化表现坐落在平方偏差与方差之和达到最小的那个最佳位置。在经典的参数模型中，复杂度由参数个数 $p$ 以及权重的幅度 $\|\mathbf{w}\|$ 支配；到了深度学习（deep learning）（:numref:`sec_generalization_deep`），我们将看到正则化（regularization）、架构（architecture）设计与数据集规模如何重塑这条曲线。

### 数据集规模（Dataset Size）

除了限制模型复杂度，压低方差最直接的办法是收集*更多的训练数据*。对固定的多项式次数 $k$，拟合 $n = 1{,}000$ 个点而不是 $n = 20$ 个点，会把随机噪声平均掉，并把即便是高次的系数也干净地确定下来（估计方差按 $(k + 1)\sigma^2 / n$ 衰减）。让我们观察，当一份新的训练集从 $n = 20$ 增长到 $n = 1{,}000$ 个样本时，次数 $1$、$3$ 和 $19$ 各自如何响应：

```{.python .input #generalization-dataset-size}
for n in (20, 50, 100, 1000):
    x, y = make_data(rng, n, sigma)          # a fresh training set of size n
    errs = [mse(fit_degree(x, y, d), x_test, y_test) for d in (1, 3, 19)]
    print(f'n = {n:4d}: test error of degrees 1, 3, 19:',
          ', '.join(f'{e:.2g}' for e in errs))
```

看看这一对照。扩大数据集，戏剧性地挽救了那个过拟合的 19 次多项式：到 $n = 100$ 时，它的测试误差已跃降若干个数量级，到 $n = 1{,}000$ 时它与真实的三次曲线不相上下。与此同时，欠拟合的直线几乎纹丝不动（它的测试误差一直卡在 $2$ 附近）：收集更多数据会缩小*方差*，却永远治不好*偏差*。一个模型不会孤立地“过于复杂”；它只是相对于*能够约束它的信号与数据*才过于复杂。这一随数据规模变化的原则，是海量数字化数据集变得寻常之后深度学习得以兴起的一大原因，尽管深度网络还会在 :numref:`sec_generalization_deep` 中给这条经典曲线添上重要的转折。

## 模型选择（Model Selection）
:label:`subsec_generalization-model-selection`

### 验证集（Validation Sets）

在合成实验里，我们知道 $f^*(x)$，也可以随意生成 1,000 个测试点。在真实问题中，应当如何选择超参数（hyperparameter），例如多项式次数 $k$、学习率（learning rate）$\eta$，或者权重衰减的强度 $\lambda$？

绝不能靠最小化训练误差来选择超参数，因为训练误差总是偏向最复杂、最倾向于死记硬背的模型（$k = 19$）。也不应当通过反复查阅最终的*测试集*来调节超参数，那会把测试集的噪声泄漏（leakage）进我们的设计选择（:numref:`chap_classification_generalization`）。我们把可用数据划分成三份互不相交的部分：

1. **训练集：**用来对每一组候选超参数拟合模型参数 $(\mathbf{w}, b)$。
2. **验证集：**用来比较各组候选超参数并选出胜者（*模型选择*）。
3. **测试集：**封存起来，到最后*只*评估一次，以报告所选模型泛化误差的一份无偏估计。

### 交叉验证（Cross-Validation）

当数据集很小（比方说 $n = 20$ 或 $n = 100$ 份临床记录）时，切出固定的 20% 当作验证集，会让剩下的样本既不够用来训练，也不够用来可靠地验证。*$K$ 折交叉验证*（:numref:`fig_kfold_cv`）让每一个样本承担双重职责。我们把数据集随机划分成 $K$ 个大小相等、互不相交的子集（*折*（fold））$\mathcal{D}_1, \ldots, \mathcal{D}_K$（通常 $K = 5$ 或 $K = 10$）。在第 $i$ 轮（$i \in \{1, \ldots, K\}$）里，我们在 $K - 1$ 折 $\mathcal{D} \setminus \mathcal{D}_i$ 上从头训练模型，并在留出的那一折 $\mathcal{D}_i$ 上评估它的验证损失。把这 $K$ 个留出损失加以平均，就得到 $K$ 折交叉验证的得分；一旦选出获胜的超参数，再在全部 $n$ 个样本上重新训练模型。（极端情形 $K = n$ 称为*留一交叉验证*（leave-one-out cross-validation），每一折只有一个数据点；对线性最小二乘而言，一条出色的代数恒等式可以从*一次*拟合算出全部 $n$ 个留一残差（residual），而不必重新训练 $n$ 次——见练习 :exref:`ex_generalization-leave-one-out-shortcut`。）

![在 $K$ 折交叉验证中（图中 $K = 5$），数据集被划分成 $K$ 折；每一轮留出一折用于验证（橙色），并在其余 $K - 1$ 折上训练。](../img/mdl-mlp-kfold.svg)
:label:`fig_kfold_cv`

这些折必须来自一次*随机*置换（permutation），因为真实的数据集往往是排好序送来的，而每一折只有四个点时，单次划分的噪声会很大。因此下面的 `kfold_splits` 抽取十次相互独立的随机划分，每次分成 $K = 5$ 折（*重复交叉验证*（repeated cross-validation）），`cv_error` 则把多项式拟合在所有这些折上的验证误差取平均：

```{.python .input #generalization-cross-validation-1}
def kfold_splits(rng, n, K=5, repeats=10):
    """Random partitions of the indices 0, ..., n-1 into K folds."""
    return [np.array_split(rng.permutation(n), K) for _ in range(repeats)]

def cv_error(x, y, d, splits):
    """Validation error of the degree-d fit, averaged over all folds."""
    return np.mean([mse(fit_degree(np.delete(x, f), np.delete(y, f), d),
                        x[f], y[f]) for folds in splits for f in folds])
```

让我们严格只用这 $20$ 个训练样本来选择多项式的次数，在同一批折上评估每一个次数，以便公平比较，并检查这个选择与真实的测试集最优值（交叉验证永远看不到它）靠近到什么程度：

```{.python .input #generalization-cross-validation-2}
splits = kfold_splits(rng, len(x_train))  # the same folds for every degree
cv_err = [cv_error(x_train, y_train, d, splits) for d in degrees]
print('cross-validation picks degree:', degrees[np.argmin(cv_err)])
print('lowest test error at degree:  ', degrees[np.argmin(test_err)])
```

让我们把 5 折交叉验证曲线与测试误差曲线并排画在全部 19 个次数上：

```{.python .input #generalization-cross-validation-3}
d2l.plot(degrees, [test_err, cv_err], xlabel='polynomial degree',
         ylabel='mean squared error', fmts=('m--', 'g-.'), yscale='log',
         ylim=(1e-4, 1e3))
d2l.plt.legend(['test', '5-fold cross-validation'], ncol=2, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1));  # above the plot
```

哪怕从不看一眼测试集，重复的 5 折交叉验证也能可靠地找到测试误差那只碗的碗底，通常选出次数 $3$，偶尔选出一个测试误差几乎无法区分的邻近次数。在最小值附近，两条曲线相差不超过一个不大的因子；交叉验证天然更吵一些，因为它平均的是 $20$ 个点，而不是 $1{,}000$ 个。到了高次，两条曲线都跃升若干个数量级。交叉验证有理由比测试误差更早上升：每一折只在 $16$ 个点而不是 $20$ 个点上训练，因此次数 $15$ 已经插值了全部 $16$ 个训练点，而任何一个靠近 $[-1, 1]$ 两端的验证点都会落在拟合范围之外，高次多项式在那里会爆炸。不过，只抽取一次 $20$ 个点时，两条曲线里的任何一条都可能先上升。

应当如何选取 $K$？因为每一折只在数据集的一个比例 $(K - 1) / K$ 上训练，它拟合出的模型比在全部 $n$ 个样本上训练的模型稍差，这使 $K$ 折交叉验证带有轻微的悲观偏差（练习 :exref:`ex_generalization-fold-cross-validation` 把它精确地算了出来）。把 $K$ 推到 $n$（*留一*交叉验证）几乎消除这一偏差。然而对一般的学习器（learner）来说，每一个候选都需要 $n$ 次单独的拟合。而对决策树（decision tree）这类不稳定的学习器，去掉一个样本就可能改变整个模型，它那 $n$ 份几乎相同的训练集反而会使估计比更粗的划分更吵。因此，当每一次拟合都很贵时，通常的默认是 $K = 5$ 或 $K = 10$ :cite:`Kohavi.1995`。最小二乘既不贵，也不不稳定：一次拟合就给出全部 $n$ 个留一残差，而且拟合随着数据光滑地变化。

让我们来测量这条三次曲线上的偏差与噪声。在 500 份各含 20 个点的新训练集上，我们把三次多项式拟合到全部 20 个点并记录它的测试误差，同时给出只用这 20 个点做出的三种误差估计：留一（$K = 20$，每折一个点）、单次随机划分上的 5 折，以及在十次划分上重复的 5 折：

```{.python .input #generalization-cross-validation-4}
loo = kfold_splits(rng, 20, K=20, repeats=1)  # K = n: one point per fold
est = {'test error': [], 'leave-one-out': [], '5-fold, 1 split': [],
       '5-fold, 10 splits': []}
for _ in range(500):                          # 500 fresh training sets
    x, y = make_data(rng, 20, sigma)
    est['test error'].append(mse(fit_degree(x, y, 3), x_test, y_test))
    est['leave-one-out'].append(cv_error(x, y, 3, loo))
    est['5-fold, 1 split'].append(
        cv_error(x, y, 3, kfold_splits(rng, 20, repeats=1)))
    est['5-fold, 10 splits'].append(cv_error(x, y, 3, kfold_splits(rng, 20)))
for name, e in est.items():
    print(f'{name:18s} mean {np.mean(e):.4f}   std {np.std(e):.4f}')
```

平均而言，留一法落在离测试误差很近的地方，差距大约在测试误差的十分之一以内。两种 5 折估计都高于留一估计，这反映了在 16 个点而不是 19 个点上训练所带来的悲观偏差。在这三种交叉验证估计里，留一法在 500 次抽取上的标准差（standard deviation）也是最小的，因此“留一法是更吵的那种估计”这则经验之谈在这里并不成立。把 5 折划分重复十次会收窄它的散布，但收不到留一法那么窄：散布的很大一部分来自抽到的是哪 20 个点这一运气，而不是它们如何被划分。因此对最小二乘而言，留一法既便宜，又是三者之中最准确的；对后面各章的网络来说，一次拟合就要花上数分钟乃至数小时，较粗的划分仍然是实际的选择。

这里能够选出一个离散的多项式次数，是因为我们的特征有着天然的层次 $1, x, x^2, \ldots, x^k$。当一份数据集带着数百个没有顺序的特征到来，又没有显而易见的办法把列一个一个丢掉时，应当怎么办？在 :numref:`sec_weight_decay` 中，我们用加在权重范数（norm）上的连续惩罚（penalty），取代离散的特征选择（feature selection）。

## 小结

监督学习在有限的训练样本上最小化经验风险 $R_{\textrm{emp}}[f]$，同时追求未见数据上较低的总体风险 $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$。因为优化（optimization）专门挑选 $\hat{f}$ 去拟合训练集，只要模型类灵活到能够吸收标签噪声，$R_{\textrm{emp}}[\hat{f}]$ 就会乐观地偏低。期望的平方测试误差分解为平方偏差、估计方差以及不可约噪声 $\sigma^2$：刚硬的模型以高偏差欠拟合，小样本上过于灵活的模型以高方差过拟合，而收集更多训练数据会按 $1/n$ 缩小方差，却不降低偏差。因为训练误差总是偏向死记硬背，反复查询又会污染最终的测试集，超参数必须在留出的验证划分上选择，或者经由 $K$ 折交叉验证来选择。

## 练习

1. **当独立同分布失效时。**给出三个例子，说明相依（dependent）的观测使得不宜把一份数据集当作独立同分布来对待。对每一个例子，说明随机的训练/验证划分会高估还是低估泛化误差，并描述一种能避开该问题的划分。

1. **精确的多项式回归。**证明：当 $n$ 个训练输入 $x^{(1)}, \ldots, x^{(n)}$ 互不相同时，$n-1$ 次多项式精确地拟合这 $n$ 个标签，并说明“互不相同”这一条件用在何处。当两个输入重合、但它们的标签不同时，最小二乘会返回什么？
   :exlabel:`ex_generalization-exact-polynomial`

1. [code] **次数 19 的一组更好的基底。**高次幂 $x^{17}$ 与 $x^{19}$ 在 $[-1, 1]$ 上任何一处相差都不到 0.05，因此 `features(x, 19)` 的各列近乎平行。切比雪夫多项式（Chebyshev polynomials）$T_0, \ldots, T_{19}$ 张成同样的函数，但在该区间上停留在 $-1$ 与 $1$ 之间。
    1. 先做预测：若在切比雪夫基底（basis）上把次数 19 拟合到这 20 个训练点，训练误差、测试误差和最大的权重之中，哪些会改变，改变多少？
    1. 用若干次运行来检验你的预测：对训练输入和测试输入，都把 `features(x, 19)` 替换成 `np.polynomial.chebyshev.chebvander(x, 19)`，并比较两个设计矩阵的条件数（condition number）（`np.linalg.cond`）、训练误差与测试误差，以及最大的权重。
    1. 解释为什么在精确算术（exact arithmetic）下两个拟合是同一个多项式，以及你的哪些数字在 float64 中并不相同、为什么不同。更好的基底能否在 20 个点上挽救次数 19？你的答案对于“把权重的大小当作复杂度的度量”说明了什么？
   :exlabel:`ex_generalization-chebyshev-basis`

1. **训练误差的乐观性。** ● 考虑最小二乘，其设计矩阵 $\mathbf{X}$ 是固定的 $n \times p$ 矩阵，且列满秩（full column rank），标签为 $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$，噪声项相互独立、均值为零、方差为 $\sigma^2$。拟合得到的预测是 $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$，其中 $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$。
    1. 证明期望训练误差为 $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$。提示：$\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$，且 $\mathbf{I} - \mathbf{H}$ 的迹（trace）为 $n - p$。
    1. 在同一组输入上抽取新的标签 $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$。证明 $\hat{\mathbf{y}}$ 在这些新标签上的期望误差为 $\sigma^2 (n + p)/n$，因此训练误差把它低估了 $2\sigma^2 p/n$。证明 $\sigma^2 p/n$ 是这些预测的方差，并且已经在 $n$ 个输入上取了平均。
    1. 对 :numref:`subsec_polynomial-curve-fitting` 中的三次拟合（$n = 20$，$p = 4$，$\sigma = 0.1$）计算这两个表达式，并与该实验若干次运行里次数 3 的训练误差和测试误差相比较。解释其中的差别：单次运行的训练误差在其期望周围散开多大，以及为什么 (b) 的公式在训练输入上成立，却不能精确地用到测试输入上？
   :exlabel:`ex_generalization-optimism`

1. **$K$ 折交叉验证。**
    1. 设一个在 $m$ 个样本上训练的模型具有期望泛化误差 $R(m) = R_\infty + c/m$，其中 $c > 0$。每一折的模型在 $(K-1)n/K$ 个样本上训练。计算 $K$ 折估计相对于 $R(n)$ 的偏差，这里 $R(n)$ 是在全部 $n$ 个样本上训练的那个模型的误差。把该偏差表示成 $R(n) - R_\infty$ 的一个比例，并对 $K = 2$、$5$、$10$ 以及 $n$ 算出这个比例。
    1. 用交叉验证选出超参数之后，最终的模型会在全部 $n$ 个样本上重新训练。解释为什么一个其最佳值依赖于训练集大小的超参数会使这一步变复杂，并给出一个例子。
   :exlabel:`ex_generalization-fold-cross-validation`

1. **留一法的捷径。** ● 对一般的学习器，留一交叉验证需要 $n$ 次模型拟合。考虑设计矩阵为 $\mathbf{X}$ 的最小二乘，它的各行是 $\mathbf{x}^{(i)\top}$。令 $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$，并假设去掉 $\mathbf{X}$ 的任意一行之后它仍然可逆。令 $\hat{y}^{(i)}$ 为在全部 $n$ 个样本上的拟合于 $\mathbf{x}^{(i)}$ 处的预测，令 $\hat{y}^{(-i)}$ 为省略样本 $i$ 的那个拟合于 $\mathbf{x}^{(i)}$ 处的预测，并令 $h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$。利用 Sherman–Morrison 恒等式（:numref:`sec_mdl-linear-maps`）

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   取 $\mathbf{u} = \mathbf{x}^{(i)}$，证明

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   说明与一次拟合相比，最小二乘的留一交叉验证此时的代价是什么。
   :exlabel:`ex_generalization-leave-one-out-shortcut`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/96)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/97)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/234)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17978)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2.6]{.kicker}

泛化、偏差–方差与模型选择<br>
**经验风险与总体风险 · 欠拟合与过拟合 · 偏差–方差分解 · 交叉验证**
:::
:::

::: {.slide title="死记样本，还是学习总体中的模式"}
[监督学习的核心问题]{.kicker}

把一条三次曲线上 20 个带噪声的点，拿去拟合 20 个多项式权重，会把训练损失压到零，同时在新的输入上灾难性地失败：

@!generalization-polynomial-curve-fitting-6

- **次数 1（左——欠拟合）：**过于刚硬，弯不过来；那些点对不准，真实曲线也对不准。
- **次数 3（中——平衡）：**与三次多项式这一族相配，并贴着虚线画出的真实曲线。
- **次数 19（右——过拟合）：**$20$ 个参数穿过全部 $20$ 个带噪声的点，在它们之间剧烈振荡。
:::

::: {.slide title="经验风险（训练误差）与总体风险"}
[统计基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$R_{\textrm{emp}}[f] = \frac{1}{n} \sum_{i=1}^n l\bigl(f(\mathbf{x}^{(i)}), y^{(i)}\bigr), \quad R[f] = \mathbb{E}_{(\mathbf{x}, y) \sim P}\Bigl[l\bigl(f(\mathbf{x}), y\bigr)\Bigr]$$

- **经验风险（$R_{\textrm{emp}}[f]$）：**$n$ 个训练样本 $\mathcal{D}$ 上的平均损失；在训练过程中被最小化。
- **总体风险（$R[f]$）：**从 $P(\mathbf{x}, y)$ 抽取的未见样本上的期望损失；它支配部署时的准确率（accuracy）。
- **泛化差距（$R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$）：**度量 $\hat{f}$ 在新数据上比在 $\mathcal{D}$ 上差多少。
:::

::: {.col .fig}
@fig:ch02-lr-emp-vs-pop-risk
:::
:::
:::

::: {.slide title="为什么训练误差会乐观地偏低"}
[经验风险最小化的乐观性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[R_{\textrm{emp}}\bigr] = \sigma^2\Bigl(1 - \frac{p}{n}\Bigr), \qquad \mathbb{E}\bigl[R_{\textrm{in-sample}}\bigr] = \sigma^2\Bigl(1 + \frac{p}{n}\Bigr)$$

- **优化的选择偏差（selection bias）：**因为 $\hat{f}$ 被选来最小化*$\mathcal{D}$ 上*的损失，每一个拟合出来的参数都吸收了 $\sigma^2/n$ 的训练噪声。
- **$p = n = 20$ 处的精确插值：**即便拟合的是纯噪声，期望的训练均方误差也会消失（$\sigma^2(1 - 20/20) = 0$）。
:::

::: {.col .fig}
@fig:ch02-lr-erm-optimism
:::
:::
:::

::: {.slide title="多项式回归：在单项式上做线性拟合"}
[容量受控的基准]{.kicker}

::: {.cols .vc}
::: {.col}
@generalization-polynomial-curve-fitting-3

- **对权重 $\mathbf{w}$ 是线性的：**把 $x \in [-1, 1]$ 映射到 $[1, x, x^2, \ldots, x^d]$，就把 $d$ 次多项式的拟合变成 $n = 20$ 个点上的线性最小二乘 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$，这些点来自 $f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3$（$\sigma = 0.1$）。
:::

::: {.col .fig}
@fig:ch02-lr-vandermonde
:::
:::
:::

::: {.slide title="次数 1、3 与 19：误差与权重爆炸"}
[定量诊断]{.kicker}

::: {.cols .vc}
::: {.col}
@!generalization-polynomial-curve-fitting-4

- **次数 19 处权重为何会爆炸：**高次幂 $x^{17}$ 与 $x^{19}$ 在 $[-1, 1]$ 上近乎共线（collinear），于是最小二乘用巨大的、正负交替的系数（$|\hat{w}_j| > 10^6$）相互抵消，以穿过这 20 个点。
:::

::: {.col .fig}
@fig:ch02-lr-weight-explosion
:::
:::
:::

::: {.slide title="从次数 1 到 19 的 U 形测试误差曲线"}
[训练与泛化的轨迹]{.kicker}

把多项式次数 $d$ 从 $1$ 扫到 $19$，训练误差的单调下降与测试误差的 U 形轨迹形成对照：

::: {.cols .vc}
::: {.col}
- **单调的训练误差：**因为次数 $d+1$ 严格包含次数 $d$（只要令 $w_{d+1} = 0$），增加单项式*永远不会*提高最小二乘的训练误差。
- **测试误差的最佳位置（$d = 3$）：**测试均方误差从 $d = 1$ 到 $d = 3$ 下降两个数量级，然后随着额外的参数去拟合噪声而持续攀升。
- **诊断规则：**训练误差高，表示**欠拟合**；训练误差低、同时泛化差距大，表示**过拟合**。
:::

::: {.col .fig .big}
@!generalization-polynomial-curve-fitting-5
:::
:::
:::

::: {.slide title="期望测试误差的偏差–方差分解"}
[理论分解]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\mathcal{D}, \epsilon}\Bigl[\bigl(y - \hat{f}_{\mathcal{D}}(x)\bigr)^2\Bigr] = \bigl(f^*(x) - \bar{f}(x)\bigr)^2 + \operatorname{Var}_{\mathcal{D}}\bigl(\hat{f}_{\mathcal{D}}(x)\bigr) + \sigma^2$$

- **平方偏差：**即便拥有无穷的数据，模型族仍然存在的系统性逼近误差（在刚硬的模型 $d = 1, 2$ 中占主导）。
- **方差与噪声 $\sigma^2$：**$\hat{f}_{\mathcal{D}}$ 对训练样本中随机噪声的敏感程度（在灵活的模型 $d \gg 3$ 中占主导），位于不可约的底 $\sigma^2$ 之上。
:::

::: {.col .fig}
@fig:ch02-lr-bias-var-bullseye
:::
:::
:::

::: {.slide title="各多项式次数上的经验平方偏差与方差"}
[测量这一分解]{.kicker}

在固定的输入上把 20 个点的训练噪声重抽 $200$ 次，我们在每一个次数上计算 $\textrm{bias}^2$（来自无噪声的平均拟合）和 $\textrm{variance}$（来自这 200 次拟合的散布）：

::: {.cols .vc}
::: {.col}
- **平方偏差在 $d = 3$ 处塌缩：**在 $d = 1, 2$ 处非常大（直线和抛物线（parabola）无法匹配一条三次曲线），然后对所有 $d \geq 3$ 降到零，因为每一个族 $d \geq 3$ 都包含 $f^*(x)$。
- **方差单调攀升：**在低次数处大约按 $\sigma^2 (d + 1) / n$ 缩放，然后在 Vandermonde 矩阵于 $d = 19$ 附近近乎奇异（singular）时爆炸。
- **最优的权衡：**和 $\textrm{bias}^2 + \textrm{variance} + \sigma^2$ 在 $d = 3$ 处达到最小。
:::

::: {.col .fig}
@!generalization-bias-variance-decomposition
:::
:::
:::

::: {.slide title="模型复杂度与经典的容量曲线"}
[偏差–方差权衡]{.kicker}

在经典的参数模型族里，提高容量会把误差从偏差转移到方差：

::: {.cols .vc}
::: {.col}
- **最优点的左侧（欠拟合）：**模型容量太低；高偏差使训练风险和总体风险都居高不下。
- **最优点的右侧（过拟合）：**容量超出了 $n$ 个样本里的信息；训练误差降到噪声底 $\sigma^2$ 以下，方差则把测试风险推高。
- **权重范数作为连续的容量：**即便在次数 19，系数 $\|\mathbf{w}\|_2$ 很小的函数也无法剧烈振荡——这正是下一节引入权重衰减的动机。
:::

::: {.col .fig .big}
![](../img/mdl-gen-capacity-error.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="数据集规模：更多数据治好方差，治不了偏差"}
[样本复杂度（sample complexity）]{.kicker}

::: {.cols .vc}
::: {.col}
@!generalization-dataset-size

- **方差按 $O(p / n)$ 衰减：**把 $n$ 从 $20$ 增到 $1{,}000$，会把次数 19 的测试均方误差一直压到噪声底 $\sigma^2 = 0.01$，而欠拟合的次数 1 那条直线仍然卡在 $2$ 附近。
:::

::: {.col .fig}
@fig:ch02-lr-sample-scale
:::
:::
:::

::: {.slide title="有原则的模型选择：三路数据划分"}
[防止测试集泄漏]{.kicker}

::: {.cols .vc}
::: {.col}
- **不要根据训练误差来选择：**训练误差总是偏向最复杂、最倾向于死记硬背的模型（$d = 19$）。
- **不要在测试集上调节：**反复查询测试集，会把超参数拟合到测试集的噪声上。
- **三路划分：**在**训练划分**上拟合 $(\mathbf{w}, b)$，在**验证划分**上选择超参数 $(d, \eta, \lambda)$，再在**测试划分**上对胜者**只**评估一次。
:::

::: {.col .fig .big}
@fig:ch02-lr-three-way-split
:::
:::
:::

::: {.slide title="数据稀缺时的 K 折交叉验证"}
[省样本的验证]{.kicker}

当数据总量稀缺（$n = 20$）时，单独切出一份验证划分会浪费宝贵的训练样本。**$K$ 折交叉验证**把 $n$ 个样本划分成 $K$ 个大小相等的折：

::: {.cols .vc}
::: {.col}
- **轮换留出的那一折：**在第 $k$ 轮（$k \in \{1, \ldots, K\}$）里，在 $K - 1$ 折（$\frac{K-1}{K}n$ 个样本）上从头训练，并在留出的第 $k$ 折上验证；再对 $K$ 个验证得分取平均。
- **重新拟合胜者：**一旦选出最佳超参数 $d^*$，就在全部 $n$ 个样本上重新训练最终的模型。
- **如何选择 $K$（$5$ 或 $10$，对比 $K = n$）：**较小的 $K$ 使每一折在更少的样本上训练（带有轻微的悲观偏差）；留一（$K = n$）几乎无偏，但对一般的学习器要付出 $n$ 次拟合的代价（最小二乘只需要一次）。
:::

::: {.col .fig}
![](../img/mdl-mlp-kfold.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用 5 折交叉验证选择次数"}
[代码中的交叉验证]{.kicker}

严格只用 $n = 20$ 个训练样本（$K = 5$，因此每一折在 $16$ 个点上训练、在 $4$ 个点上验证），5 折交叉验证就能找到测试误差曲线的底部，而永远看不到测试集：

::: {.cols .vc}
::: {.col}
@!generalization-cross-validation-2

- **准确的模型选择：**交叉验证始终选出次数 $3$（或者一个相邻的次数，其测试均方误差与最优只差极小的一个比例）。
- **为什么高次处交叉验证可能更早上升：**每一折在 $16$ 个点而不是 $20$ 个点上训练，因此次数 $15$ 已经插值了这一折，并在留出的边界点上爆炸。
:::

::: {.col .fig}
@!generalization-cross-validation-3
:::
:::
:::

::: {.slide title="概念检查：风险差距、样本量与交叉验证的代价"}
[检查你的理解]{.kicker}

把泛化与模型选择的原则用到下面三个问题上：

1. **差距的统计显著性（statistical significance）：**一个模型在 $n' = 400$ 个留出样本上达到训练损失 $0.020$、验证损失 $0.030$，其中逐个样本的损失具有标准差 $\sigma_l = 0.04$。这个 $0.010$ 的差距，会不会只是验证集的一次随机波动？
2. **何时去收集更多数据：**模型 A 的训练误差为 $1.9$，验证误差为 $2.0$。模型 B 的训练误差为 $10^{-14}$，验证误差为 $10^4$。对哪个模型而言，再收集 $10$ 倍的训练样本会改善验证表现？
3. **留一法的捷径：**在 $n = 20$ 个点上，对 $19$ 个多项式次数做朴素的留一交叉验证，需要 $19 \times 20 = 380$ 次拟合。利用恒等式 $y^{(i)} - \hat{y}^{(-i)} = (y^{(i)} - \hat{y}^{(i)}) / (1 - H_{ii})$，其中 $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$，需要多少次拟合？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 标准误（standard error）为 $\sigma_l / \sqrt{n'} = 0.04 / 20 = 0.002$，因此 $0.010$ 的差距相当于 $5$ 个标准误：这是真正的差距。
2. **模型 B**（过拟合，方差很高；更多的数据会压低方差）。模型 A 欠拟合（偏差很高）：更多的数据仍让它停在 $2.0$ 附近，因此它需要一个更丰富的模型类。
3. 只需要 **$19$ 次拟合**（每个次数一次）：一次拟合的残差与对角线 $H_{ii}$，就能以 $O(n)$ 次算术运算给出精确的留一残差。
:::
:::

::: {.slide title="小结与要点"}
[小结]{.kicker}

| 概念 / 现象 | 数学表达式 | 规模规律 / 行为 | 实际做法 / 补救 |
|---|---|---|---|
| **经验风险与真实风险** | $R_{\textrm{emp}}[f] = \frac{1}{n}\sum_i l_i$ 对比 $R[f] = \mathbb{E}[l]$ | $\mathbb{E}[R_{\textrm{emp}}] = \sigma^2(1 - p/n) < \mathbb{E}[R]$ | 不要根据训练误差评估或选择模型 |
| **欠拟合（高偏差）** | $\textrm{bias}^2(x) = (\bar{f}(x) - f^*(x))^2 \gg \sigma^2$ | 训练误差与验证误差都高（$d=1$） | 提高模型容量 / 增加特征（更多数据没有帮助） |
| **过拟合（高方差）** | $\operatorname{Var}(\hat{f}_{\mathcal{D}}(x)) \approx \sigma^2 p / n \gg \sigma^2$ | 训练误差 $\to 0$，验证误差爆炸（$d=19$） | 增加训练数据（$n \uparrow$），减小 $p$，或使用权重衰减（§{sec_weight_decay}） |
| **偏差–方差恒等式** | $\mathbb{E}[(y - \hat{f}(x))^2] = \textrm{bias}^2 + \operatorname{Var} + \sigma^2$ | U 形的测试风险在中间的 $d^*$ 处达到最小 | 在逼近容量与样本量 $n$ 之间取得平衡 |
| **验证与 $K$ 折交叉验证** | 对 $K$ 个留出折 $\mathcal{D}_k$ 上的损失取平均 | 每一折在 $\frac{K-1}{K}n$ 个点上训练（$K=5$ 或 $10$） | 在验证或交叉验证上调节全部超参数；测试集只使用一次 |
:::
