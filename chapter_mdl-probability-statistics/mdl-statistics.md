# 统计学（Statistics）
:label:`sec_mdl-statistics`

本书里的每一个模型，最终都由一个在留出数据（held-out data）上算出的数来评判：测试准确率（test accuracy）、验证损失（validation loss），或一项基准（benchmark）分数。我们往往把这个数当成模型的内在性质，可它也反映了碰巧落入测试集（test set）的那些具体例子。假设一个分类器（classifier）在 $1{,}000$ 道测试题里答对了 $912$ 道，准确率（accuracy）为 $91.2\%$。若换同一来源的另外 $1{,}000$ 道题，它的分数会略高或略低，因此 $91.2\%$ 其实只是一个随机变量（random variable）的一次实现（realization）。再假设第二个模型在同样这些题上答对了 $921$ 道。它真的更好，还是这一批题碰巧更偏向它？

统计学（statistics）回答这类问题的办法，是追问一个估计在我们从未抽到的所有替代样本（sample）上会如何起伏。这些起伏服从一个分布，即该估计的*抽样分布*（sampling distribution），而本节的每一件工具，都是为了描述它或用它来推理而建立的。它的中心与散布告诉我们，一个估计是否系统地偏离目标，以及它散开得有多宽。假设检验（hypothesis test）检查观测到的差别，是否舒适地落在单凭偶然就会产生的散布之内。置信区间（confidence interval）收集数据无法排除的全部参数（parameter）值。而当没有闭式（closed-form）公式描述抽样分布时，自助法（bootstrap）直接从手头的数据把它模拟出来。

在深度学习（deep learning）里，这些工具之所以要紧，是因为几乎每一项工程决定都建立在比较带噪声的数上：部署哪个模型、哪个超参数（hyperparameter）胜出，或者一个新想法是否有帮助。依据一个小于自身噪声的差距来行动，并不比抛硬币更好。本章前面各节描述的是底层分布已知时数据如何表现；本节则朝相反方向走，把观测数据变成带有诚实误差条（error bar）的估计。数据甚至不必来自外部世界。当我们用计算机生成的样本求平均来近似一个期望（expectation）（一次蒙特卡洛（Monte Carlo）估计）时，结果不过是又一个样本均值（sample mean），因此同一套理论给出它的误差条（:numref:`subsec_mdl-monte-carlo`）。同样，测试准确率表现得像每道题抛一次的硬币，所以前面各节的那枚硬币（$13$ 次投掷里 $9$ 次正面）会在途中再次出现，作为一次健全性检查。

若本节你只记住三个想法，就记住这些：均方误差（mean squared error）干净地拆成偏差（bias）的平方加上方差（variance）；当原假设（null hypothesis）为真时，$p$ 值（$p$-value）服从均匀分布（uniform distribution）；而置信区间不过是假设检验未能拒绝的那些参数值的集合。初读时，你可以安心略读关于相合性（consistency）与 delta 方法（delta method）的讨论。请始终记住一条告诫：下面的每一项保证，都假定估计量（estimator）或检验是在*看数据之前*选定的。本节末尾，我们会看到一旦并非如此，这些保证垮得多么容易。

```{.python .input #statistics-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #statistics-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #statistics-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #statistics-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-statistics-statistics-1}
from scipy.stats import norm
```

```{.python .input #mdl-statistics-statistics-2}
rng = np.random.default_rng()
```

## 估计量及其抽样分布（Estimators and Their Sampling Distribution）

在我们能够决定该对那个 $91.2\%$ 的准确率信任多少之前，需要给产生它的那条规则一个精确的名字，并给测试题如何到来一个简单的概率（probability）模型。

### 估计量与样本比例（Estimators and the Sample Proportion）

*估计量*是任何把样本 $x_1,\ldots,x_n$ 变成一个数 $\hat\theta_n$、意在近似未知参数 $\theta$ 的规则。样本均值、样本中位数（sample median），以及测试集上答对题目的比例，都是估计量。因为数据是随机的，$\hat\theta_n$ 也是随机的，而它在样本量为 $n$ 的重复样本上的分布，就是它的*抽样分布*。

为了给我们分类器的测试准确率建模，若模型答对第 $i$ 道题，令 $x_i=1$，否则令 $x_i=0$。假定测试题是从一个大题库里独立抽取的，在该题库上分类器的真实准确率为 $\theta$，则指示变量（indicator） $x_i$ 是均值（mean）为 $\theta$ 的独立同分布（independent and identically distributed, i.i.d.）伯努利（Bernoulli）随机变量。我们的估计是 $n$ 道题里答对题目的样本比例（sample proportion） $\hat\theta$。由期望的线性，$\mathbb{E}[\hat\theta]=\theta$，并且如 :numref:`sec_prob` 所示，其方差为 $\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$。换句话说，样本比例正好以真实准确率为中心，而它的典型误差以 $1/\sqrt n$ 的速率缩小。代入 $\theta=0.912$ 与 $n=1{,}000$，得到标准差（standard deviation）
$\sqrt{0.912\cdot0.088/1000}\approx0.0090$，即大约 $0.9$ 个百分点。由中心极限定理（central limit theorem），抽样分布被一条高斯（Gaussian）曲线紧密近似，因此大约 $95\%$ 的测试集会给出落在 $\theta$ 的 $\pm1.8$ 个百分点之内的准确率。

与其只依赖公式，我们也可以直接观察这个抽样分布。让我们为一个真实准确率为 $0.912$ 的分类器，模拟 $10{,}000$ 个各含 $1{,}000$ 道题的独立测试集，并检查所得准确率的均值与散布。

```{.python .input #statistics-estimator-metrics}
theta, n = 0.912, 1000
acc = rng.binomial(n, theta, 10000) / n      # accuracy on 10,000 test sets
print(f'mean {acc.mean():.4f}, std {acc.std():.4f}, '
      f'formula {np.sqrt(theta * (1 - theta) / n):.4f}')
```

正如公式所预言的，模拟得到的准确率聚集在 $0.912$ 附近，标准差为 $0.0090$。那一团 $10{,}000$ 个数，代表着我们从未抽到的假想测试集上的准确率，正是本节每一件工具所推理的对象。

现在回到我们的第二个模型，它答对了 $921$ 道题。若它的分数是在另一份独立的、含 $1{,}000$ 道题的测试集上测得的，两个准确率之间观测到的 $0.009$ 差距，其标准差将是 $\sqrt{0.0090^2+0.0085^2}\approx0.012$，其中 $0.0085$ 来自在 $0.921$ 处求同一公式的值。$0.009$ 的差距只有其自身标准误（standard error）的大约 $0.7$ 倍，远不足以把两个模型分开。然而这里两个模型是在*同一* $1{,}000$ 道题上评估的。在 :numref:`subsec_mdl-paired-comparisons` 里，我们会看到一旦利用这份共享的测试集，比较会变得锐利多少。

### 偏差与方差（Bias and Variance）

一个估计量可以以两种截然不同的方式错过真相：它可以在平均上瞄偏中心，也可以围绕自身的平均广泛散开。$\hat\theta_n$ 的*偏差*度量第一种误差，即估计量的平均值与真实参数之间的系统偏移，

$$
\textrm{Bias}(\hat\theta_n) = \mathbb{E}[\hat\theta_n] - \theta ,
$$
:eqlabel:`eq_mdl-bias`

其中期望是对样本的随机抽取来取的。当偏差对 $\theta$ 的每一个可能取值都为零时，我们称该估计量是*无偏*（unbiased）的。*方差*度量第二种误差，即 $\hat\theta_n$ 围绕自身中心起伏得有多宽，而它的平方根是*标准误*，

$$
\textrm{Var}(\hat\theta_n) = \mathbb{E}\bigl[(\hat\theta_n - \mathbb{E}[\hat\theta_n])^2\bigr],
\qquad
\textrm{se}(\hat\theta_n) = \sqrt{\textrm{Var}(\hat\theta_n)} .
$$
:eqlabel:`eq_mdl-var_est`

简单地说，偏差告诉我们估计平均落在哪里，而标准误告诉我们一次典型抽取离那个平均有多远。在我们的准确率例子里，样本比例的偏差为 $0$，标准误为 $0.009$。注意，方差是围绕估计量自身的均值来度量的，而不是围绕 $\theta$：一条完全忽略数据、始终输出 $0.5$ 的固执规则，方差为零，因此它的全部误差都来自偏差。

### 样本方差（The Sample Variance）

样本比例是无偏的，这或许会让人觉得无偏性是自动的。然而一旦我们试图从数据计算标准误，有偏的估计量立刻就会出现。样本均值的标准误依赖于总体方差 $\sigma^2$，它几乎从不已知，必须从同一样本估计出来。最自然的选择是*插入方差*（plug-in variance），即相对样本均值 $\bar x$ 的平均平方偏差，

$$
s_0^2 = \frac1n\sum_{i=1}^n (x_i-\bar x)^2 .
$$

令人惊讶的是，$s_0^2$ 系统地偏小。为什么？因为 $\bar x$ 是使*这一*特定样本的平方偏差之和最小的唯一点。相对真实均值 $\mu$ 这个不同的点来度量偏差，总会得到更大的和，因此用 $\bar x$ 替换 $\mu$ 会缩小分子。

最小的非平凡样本 $n=2$，使这种收缩的大小变得一目了然。这里样本均值就是 $x_1$ 与 $x_2$ 的中点，因此两个偏差都等于 $\pm(x_1-x_2)/2$，从而

$$
\sum_{i=1}^2 (x_i-\bar x)^2 = \frac{(x_1-x_2)^2}{2} .
$$

因为 $x_1$ 与 $x_2$ 独立，均值为 $\mu$、方差为 $\sigma^2$，它们的差 $x_1-x_2$ 均值为 $0$、方差为 $2\sigma^2$。因此右端的期望是 $\sigma^2$。若我们除以 $n=2$，平均得到 $\sigma^2/2$，只有真实方差的一半。改除以 $n-1=1$，则平均恢复 $\sigma^2$。值得注意的是，同一个 $n-1$ 校正对每一个样本量（sample size） $n$ 都去掉了偏差。

**命题（无偏样本方差）。** *设 $x_1,\ldots,x_n$ 独立同分布，均值为 $\mu$，方差 $\sigma^2$ 有限，并设 $n\ge2$。则*

$$
s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i-\bar x)^2
\qquad\textrm{satisfies}\qquad
\mathbb{E}[s^2] = \sigma^2 .
$$
:eqlabel:`eq_mdl-unbiased-var`

**证明。** 为比较围绕 $\bar x$ 与围绕 $\mu$ 的偏差，写出 $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ 并展开平方。用 $\sum_i(x_i-\mu)=n(\bar x-\mu)$ 化简交叉项，得到

$$
\begin{aligned}
\sum_{i=1}^n (x_i-\bar x)^2
 &= \sum_{i=1}^n (x_i-\mu)^2 - 2(\bar x-\mu)\cdot n(\bar x-\mu) + n(\bar x-\mu)^2 \\
 &= \sum_{i=1}^n (x_i-\mu)^2 - n(\bar x-\mu)^2 .
\end{aligned}
$$

交叉项是末项的两倍且符号相反，因此把中心取在 $\bar x$ 而不是 $\mu$，会从平方和里减去 $n(\bar x-\mu)^2$。现在对两边取期望。每一项 $\mathbb{E}[(x_i-\mu)^2]$ 等于 $\sigma^2$，因此第一个和的期望是 $n\sigma^2$。同时，样本均值的方差是 $\sigma^2/n$，所以 $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$。于是平方偏差之和的期望是 $(n-1)\sigma^2$，再除以 $n-1$ 便得到 $\mathbb{E}[s^2]=\sigma^2$。 $\blacksquare$

记住这个因子的一个有用办法，是通过*自由度*（degrees of freedom）。$n$ 个偏差 $x_i-\bar x$ 被约束为和为零，因此其中只有 $n-1$ 个可以自由变化：从数据估计 $\bar x$ 用掉了一个自由度。插入方差 $s_0^2$ 的偏差为
$\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$，这在 $n$ 小时要紧，并随样本增大而消失。

有一条告诫值得记下：无偏性经不起非线性变换。把 Jensen 不等式（Jensen's inequality）用于凹的平方根函数，得到 $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$，并且只要 $s$ 不是常数，不等式就是严格的。对 $n=2$ 的高斯数据，样本标准差是 $s=|x_1-x_2|/\sqrt2$，其期望为
$\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$。因此，对一个无偏的方差估计取平方根，仍会平均把标准差低估 $20\%$。

在数值库里，你用一个“delta 自由度”标志在这两个分母之间选择：`np.var(x, ddof=0)` 除以 $n$，而 `np.var(x, ddof=1)` 除以 $n-1$。

### 偏差–方差分解（The Bias–Variance Decomposition）
:label:`subsec_mdl-bias-variance-decomposition`

为了看见偏差与方差如何相互作用，让我们构造一个有意用一方换另一方的估计量。假设我们观测到 $n=30$ 个带噪声的测量 $x_i\sim\mathcal N(\theta,\sigma^2)$，其中 $\theta=1$、$\sigma=4$。普通的样本均值 $\bar x$ 是无偏的，方差为 $\sigma^2/n=16/30\approx0.533$（标准误 $0.73$）。现在考虑因子 $0<c<1$ 的*收缩均值*（shrunk mean） $c\,\bar x$，它把样本均值拉向 $0$。拉向零引入偏差 $c\theta-\theta=(c-1)\theta$，但也把方差压缩到 $c^2\sigma^2/n$。在 $c=0.65$ 处，偏差为 $-0.35$，而标准误从 $0.73$ 急剧降到 $0.47$。:numref:`fig_mdl-sampling-distribution` 把两个抽样分布并排画出。

![由 $\mathcal N(1,16)$ 的 $30$ 次抽取得到的、$\theta=1$ 的两个估计量的抽样分布。左：样本均值 $\bar x$，偏差为 $0$，标准误为 $0.73$。右：收缩均值 $0.65\,\bar x$，偏差为 $-0.35$，标准误为 $0.47$。偏差是中心相对 $\theta$ 的偏移；标准误是宽度。](../img/mdl-prob-sampling-distribution.svg)
:label:`fig_mdl-sampling-distribution`

哪一个估计量实际上更好？收缩均值系统地偏离目标，可因为它散开得少得多，从它抽出的任何一次往往比 $\bar x$ 更接近 $\theta$。要裁定这场比较，我们需要一个同时计入两种误差的单一分数。*均方误差*（mean squared error, MSE）是估计量到真实参数的平均平方距离，

$$
\textrm{MSE}(\hat\theta_n) = \mathbb{E}\bigl[(\hat\theta_n-\theta)^2\bigr] .
$$
:eqlabel:`eq_mdl-mse_est`

方便的是，均方误差干净地分解成我们刚刚定义的那两个量。

**命题（偏差–方差分解）。** *若 $\hat\theta_n$ 的方差有限，则*

$$
\textrm{MSE}(\hat\theta_n) = \textrm{Bias}(\hat\theta_n)^2 + \textrm{Var}(\hat\theta_n) .
$$
:eqlabel:`eq_mdl-bias-variance`

**证明。** 令 $m=\mathbb{E}[\hat\theta_n]$ 为估计量的中心，并在平方内部加上再减去 $m$：

$$
(\hat\theta_n-\theta)^2 = (\hat\theta_n-m)^2 + 2(\hat\theta_n-m)(m-\theta) + (m-\theta)^2 .
$$

现在逐项取期望。第一项给出 $\textrm{Var}(\hat\theta_n)$，第三项是常数 $\textrm{Bias}(\hat\theta_n)^2$。交叉项消失，因为 $m-\theta$ 是常数，并且由 $m$ 的定义 $\mathbb{E}[\hat\theta_n-m]=0$。
$\blacksquare$

有一种漂亮的几何方式来描画这个恒等式：它是伪装起来的 Pythagoras 定理。若我们把随机变量当作配备内积（inner product） $\langle U,V\rangle=\mathbb{E}[UV]$ 的向量，则零均值起伏 $\hat\theta_n-m$ 与每一个常数 $a$ 正交（orthogonal），因为
$\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$。于是把总误差 $\hat\theta_n-\theta$ 写成这个起伏与常数偏差 $m-\theta$ 之和，就把它拆成两条互相垂直的直角边，长度分别为 $\textrm{se}$ 与 $|\textrm{Bias}|$，它们的长度平方之和等于斜边平方 $\textrm{MSE}$。从这个观点看，$\mathbb{E}[X]$ 是 $X$ 到常数子空间（subspace）上的正交投影（orthogonal projection），也就是我们在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 里遇到的同一个投影，只是期望扮演了点积（dot product）的角色。
:numref:`fig_mdl-stat-mse-triangle` 画出这个直角三角形。

![偏差–方差分解，作为由 $\mathcal N(1,16)$ 的 $30$ 次抽取得到的、$\theta=1$ 的估计量的 Pythagoras 定理。每个估计量位于水平坐标 $|\textrm{bias}|$ 与竖直坐标 $\textrm{se}$ 处，因此它到原点的距离是 $\sqrt{\textrm{MSE}}$。把 $\bar x$ 收缩到 $0.65\,\bar x$，加上一条长度为 $0.35$ 的水平直角边，却把竖直直角边从 $0.73$ 切到 $0.47$，使斜边减到 $0.59$，并把它放到与 $\bar x$ 同样准确的估计量所成的虚线圆之内。样本中位数是无偏的，但落在圆外。](../img/mdl-prob-stat-mse-triangle.svg)
:label:`fig_mdl-stat-mse-triangle`

有了分解在手，我们可以定量地给估计量排序。对我们这个 $30$ 个观测的问题，公式预言样本均值的均方误差为 $0.533$（全部来自方差），收缩均值 $0.65\,\bar x$ 的均方误差为 $0.123+0.225=0.348$。样本中位数呢？由高斯分布的对称性它是无偏的，尽管我们还没有它方差的公式。让我们模拟 $10{,}000$ 个大小为 $30$ 的数据集，并经验地比较全部三个估计量。

```{.python .input #statistics-sampling-distribution}
theta, sigma, n = 1.0, 4.0, 30
data = rng.normal(theta, sigma, (10000, n))   # 10,000 data sets of size 30
estimates = {'mean': data.mean(axis=1),
             '0.65 * mean': 0.65 * data.mean(axis=1),
             'median': np.median(data, axis=1)}
```

对 `estimates` 里的每一个估计量，我们现在计算它在 $10{,}000$ 个模拟数据集上的经验偏差平方、方差与总均方误差，并把和 $\textrm{Bias}^2 + \textrm{Var}$ 与我们的解析预言相比较：

```{.python .input #statistics-verify-decomposition}
predicted = {'mean': sigma**2 / n,            # bias^2 + variance, by formula
             '0.65 * mean': (0.35 * theta)**2 + 0.65**2 * sigma**2 / n,
             'median': None}                  # no formula yet
print(f'{"estimator":>12} {"bias^2":>7} {"var":>6} {"MSE":>6} {"predicted":>9}')
for name, est in estimates.items():
    bias2 = (est.mean() - theta) ** 2
    var = est.var()                           # a plain average: divides by the count
    mse = ((est - theta) ** 2).mean()
    pred = '-' if predicted[name] is None else f'{predicted[name]:.3f}'
    print(f'{name:>12} {bias2:7.3f} {var:6.3f} {mse:6.3f} {pred:>9}')
```

模拟确认了公式：样本均值的均方误差接近 $0.53$，而收缩均值落在 $0.12+0.23=0.35$。样本中位数落后，大约在 $0.80$；即便它是无偏的，其方差仍大约是 $\bar x$ 方差的一倍半。注意这个要点：一个有偏的估计量可以明显胜过一个无偏的估计量，而无偏并不能保证准确。

### 收缩均值与权衡（The Shrunk Mean and the Trade-off）

这场比较立刻提出一个实际问题：为了换取更低的方差，我们应当接受多大的偏差？对收缩均值 $c\,\bar x$，我们可以用闭式解出这个权衡。把它的偏差与方差代入 :eqref:`eq_mdl-bias-variance`，得到

$$
\textrm{MSE}(c) = (1-c)^2\theta^2 + c^2\frac{\sigma^2}{n} .
$$

当我们把 $c$ 向零收缩时，偏差的平方增大，而方差下降。对 $c$ 求导并令
$-2(1-c)\theta^2+2c\,\sigma^2/n=0$，得到最优收缩因子及其最小误差，

$$
c^\star = \frac{\theta^2}{\theta^2+\sigma^2/n},
\qquad
\textrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2+\sigma^2/n} < \frac{\sigma^2}{n} .
$$

注意，最优收缩总是胜过未收缩的样本均值，并且当噪声 $\sigma^2/n$ 相对信号 $\theta^2$ 很大时帮助最大。对我们一路使用的数字（$\theta=1$、$\sigma=4$、$n=30$），公式给出 $c^\star=1/1.533\approx0.65$，也就是我们先前选定的那个因子，并把均方误差从 $0.533$ 降到 $0.348$。
:numref:`fig_mdl-bias-variance-u-curve` 把两个误差分量及其和对 $c$ 画出。这里经典的 U 形曲线是精确的，因为它不过是一条递减抛物线与一条递增抛物线之和。

![收缩均值 $c\,\bar x$ 的偏差平方与方差作为 $c$ 的函数，其中 $\theta=1$、$\sigma=4$、$n=30$。它们的和，即均方误差，在 $c^\star\approx0.65$ 处达到最小，降到 $0.35$，相比之下未收缩的样本均值在 $c=1$ 处为 $0.53$。](../img/mdl-prob-bias-variance-u-curve.svg)
:label:`fig_mdl-bias-variance-u-curve`

当然，有一个陷阱：$c^\star$ 依赖于未知参数 $\theta$，因此我们无法直接从数据算出它。更糟的是，在不知道 $\theta$ 的情况下挑选一个固定的收缩因子，可能严重适得其反。若真实均值是 $\theta=10$，使用同一个 $c=0.65$ 会招致 $-3.5$ 的偏差以及 $12.25+0.23\approx12.5$ 的均方误差，比 $\bar x$ 的 $0.533$ 差二十多倍。向 $0$ 收缩，只在真相确实靠近 $0$ 时才有帮助。练习 :exref:`ex_mdl-statistics-shrinking-mean` 探讨当我们把 $\theta$ 的一个估计代入 $c^\star$ 时会发生什么，而练习 :exref:`ex_mdl-statistics-stein` 揭示一个著名的意外：在三维或更高维，一种类似的、由数据驱动的收缩对 $\theta$ 的*每一个*取值都胜过样本均值。

同样的偏差–方差权衡（bias–variance trade-off）支配着监督预测（supervised prediction）。在任何固定输入 $x$ 处，在随机数据集上训练得到的模型的预测 $\hat f(x)$，是真实回归函数（regression function） $f^*(x)$ 的一个估计量。它在一个新标签上的期望平方误差，等于该估计量的均方误差加上标签噪声的不可约方差（:numref:`sec_generalization_basics`）。在许多模型族里，增加灵活性会降低偏差同时增大方差，而正则化（regularization）的作用很像收缩因子 $c$ :cite:`Geman.Bienenstock.Doursat.1992`。不过请记住，现代过参数化（overparameterized）模型里的测试误差并不总是描出一条简单的 U 形：越过模型恰好拟合其训练数据的插值阈值（interpolation threshold）之后，测试误差可以第二次下降（:numref:`subsec_mdl-double-descent-example`）。

### 相合性与有效性（Consistency and Efficiency）

偏差与方差在固定样本量 $n$ 处评估一个估计量。一个单独的问题是，当我们收集越来越多的数据时会发生什么：估计最终会锁定到真相上吗？我们说估计量 $\hat\theta_n$ 是*相合*的，如果它*依概率收敛*（converges in probability）到 $\theta$，意思是

$$
P\bigl(|\hat\theta_n-\theta|>\varepsilon\bigr)\to 0
\quad\textrm{as } n\to\infty,\ \textrm{for every } \varepsilon>0 ,
$$

记作 $\hat\theta_n\xrightarrow{P}\theta$。直观上，对任何容差 $\varepsilon>0$，错过 $\theta$ 超过 $\varepsilon$ 的概率随样本增大而缩到零。

偏差–方差分解给我们一种快速检查相合性的办法。把马尔可夫不等式（Markov's inequality）（:numref:`sec_mdl-random_variables`）用于非负随机变量 $(\hat\theta_n-\theta)^2$，阈值取 $\varepsilon^2$，就把一次大误差的概率直接用均方误差界住：

$$
P\bigl(|\hat\theta_n-\theta|>\varepsilon\bigr)
\le \frac{\textrm{MSE}(\hat\theta_n)}{\varepsilon^2}
= \frac{\textrm{Bias}(\hat\theta_n)^2+\textrm{Var}(\hat\theta_n)}{\varepsilon^2} .
$$

因此，若偏差与方差都随 $n\to\infty$ 消失，估计量就被保证是相合的。两个条件单独都不够。只保留第一个观测，$\hat\theta_n=x_1$，对每一个 $n$ 都是无偏的，可它的方差卡在 $\sigma^2$，因此从不收敛。反过来，$\bar x+1$ 的方差 $\sigma^2/n\to0$，可它收敛到错误的值。插入方差 $s_0^2$ 说明了那块愉快的中间地带：即便它在每一个有限的 $n$ 处都有偏，它的偏差 $-\sigma^2/n$ 与方差（假定四阶矩（fourth moment）有限）都随 $n$ 增大而消失，因此它是相合的。

把这个界用于样本均值，得到使求平均得以成立的那个奠基结果。

**命题（弱大数定律）。** *若 $x_1,\ldots,x_n$ 独立同分布，均值为 $\mu$，方差 $\sigma^2$ 有限，则样本均值 $\bar x_n=\frac1n\sum_{i=1}^n x_i$ 满足*

$$
P\bigl(|\bar x_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2}
\quad\textrm{for every } \varepsilon > 0,
\qquad\textrm{so}\qquad
\bar x_n \xrightarrow{P} \mu .
$$
:eqlabel:`eq_mdl-lln`

**证明。** 由期望的线性，$\mathbb{E}[\bar x_n]=\mu$，因此偏差为零。因为变量独立，它们之和的方差等于方差之和，从而 $\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$。把 $\textrm{MSE}=\sigma^2/n$ 代入上面的马尔可夫界，便得到该不等式，其右端随 $n\to\infty$ 趋于零。 $\blacksquare$

事实上，这条定律在更弱的假设下也成立，即均值有限 $\mathbb{E}|x_1|<\infty$，尽管证明更长 :cite:`Wasserman.2013`。这条简单定理支撑着机器学习（machine learning）的许多内容：它解释了为什么积分的蒙特卡洛估计会收敛，为什么大型测试集上的准确率反映真实准确率，以及为什么平均训练损失跟踪期望损失。话虽如此，这个界本身相当松。对我们那个在 $1{,}000$ 道题上准确率为 $91.2\%$ 的分类器，它只保证测试准确率错过 $\theta$ 超过 $3$ 个百分点的概率至多为
$0.0803/(1000\cdot0.03^2)\approx0.09$，而高斯近似把那个概率放在 $0.001$ 附近。它真正的力量在于一般性：除了方差有限之外，它什么也不假定。在 :numref:`sec_mdl-concentration-generalization` 里，当更强的尾部假设成立时，我们将导出紧得多的界。

相合性只是一条基线；它并不区分两个相合的估计量。在无偏估计量之中，方差更小的那个更*有效*（efficient），意思是它用更少的样本达到同样的精度。对高斯数据，样本均值与样本中位数对 $\mu$ 都是无偏的，但对大的 $n$，中位数的方差大约是
$\frac{\pi}{2}\,\sigma^2/n$（练习 :exref:`ex_mdl-statistics-median-se`）。
因此中位数需要大约 $\pi/2\approx1.57$ 倍的数据，才能匹配均值的标准误，从而其有效性（efficiency）为
$2/\pi\approx64\%$。我们 $n=30$ 的模拟已经暗示了这个比率：$0.80$ 对 $0.53$。相比之下，样本比例达到了伯努利参数的任何无偏估计量所能有的最小方差，这个基本下界称为 Cramér–Rao 界（Cramér–Rao bound）
（:numref:`subsec_mdl-cramer-rao`）。

### 蒙特卡洛估计（Monte Carlo Estimation）
:label:`subsec_mdl-monte-carlo`

到目前为止，我们的样本来自外部数据：测试题、带噪声的测量，或训练运行。然而大数定律（law of large numbers）并不关心样本从哪里来，这把样本均值变成一件强大的计算工具。我们在深度学习里遇到的大多数期望（一个期望损失、一个归一化常数，或二者之一的梯度（gradient））都是没有闭式的积分，常常跨越数千维，在那里数值网格昂贵得毫无希望。即便我们建不成网格，通常仍能抽取样本。这个想法可以追溯到最早的电子计算机
:cite:`Metropolis.Ulam.1949`：要近似密度（density）为 $p$ 的随机变量 $X$ 的 $\mathbb{E}[g(X)]$，从 $p$ 抽取独立样本 $x_1,\dots,x_n$，并平均函数值，

$$
\mathbb{E}[g(X)] \approx \frac{1}{n}\sum_{i=1}^n g(x_i).
$$
:eqlabel:`eq_mdl-monte-carlo`

你可以把一次**蒙特卡洛**估计想成一个黎曼和（Riemann sum），其求值点以相等权重 $1/n$ 随机选取，从而自动在密度 $p$ 高的地方放更多点。由大数定律
:eqref:`eq_mdl-lln`，这个平均是无偏的，并随 $n\to\infty$ 收敛到
$\mathbb{E}[g(X)]$。它的收敛速率由它的方差支配：若 $X_1,\dots,X_n$ 独立同分布、密度为 $p$，并且
$\sigma^2=\textrm{Var}(g(X))$ 有限，则

$$
\textrm{Var}\Bigl(\frac1n\sum_{i=1}^ng(X_i)\Bigr)=\frac{\sigma^2}{n}.
$$
:eqlabel:`eq_mdl-mc-variance`

这里没有任何数学上的新东西：这不过是大数定律里样本均值的 $\sigma^2/n$ 方差，只是 $g(X_i)$ 扮演了 $x_i$ 的角色（:numref:`sec_mdl-joint-distributions`）。值得注意的是其后果。
均方根误差（root-mean-square error）按 $\sigma/\sqrt n$ 缩小。表面上看这很慢：多获得一位小数的精度，需要 $100$ 倍的样本。然而 $x$ 的维数从不出现在指数里，而这种与维数无关的性质，正是抽样在高维里行得通的全部理由。唯一必不可少的要求是方差有限；正如我们在
:numref:`sec_mdl-random_variables` 里看到的，重尾（heavy-tailed）可以使平均出轨（见练习 :exref:`ex_mdl-random-variables-heavy-tail-averages`）。

把这与确定性网格相比较。在 $d$ 维里达到网格间距 $\epsilon$，需要 $N=\epsilon^{-d}$ 个求值点。:numref:`sec_mdl-integral_calculus` 的左端点法则（left-endpoint rule）误差与
$\epsilon=N^{-1/d}$ 成正比，而像*中点法则*（midpoint rule）这样的二阶法则（在每个格子的中心求值）把这改进到 $\epsilon^2=N^{-2/d}$。
与此同时，蒙特卡洛在每一个维数里都保持其 $N^{-1/2}$ 速率。在一维，中点网格轻易胜出；在 $d=4$，指数打平；到
$d=10$，网格慢到 $N^{-1/5}$，而蒙特卡洛仍以
$N^{-1/2}$ 收敛。尽管分子 $\sigma$ 仍可能随 $d$ 增长，指数从不退化（练习
:exref:`ex_mdl-integral-calculus-grids-monte-carlo`）。

让我们在一个具体积分上看看这个 $1/\sqrt n$ 速率如何运作：
$\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$，其中 $U$ 在 $[0,1]$ 上均匀。它的精确值是 $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$。下面我们跟踪十的幂次上的运行平均，把实际误差与预言尺度 $\sigma/\sqrt n$ 相比较，其中 $\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$
是从样本估计出来的。

```{.python .input #integral-monte-carlo}
exact = math.sqrt(math.pi) / 2 * math.erf(1)
g = np.exp(-rng.uniform(size=10**5)**2)             # g(U), U uniform on [0, 1]
running = np.cumsum(g) / np.arange(1, 10**5 + 1)    # average of the first n
sigma = g.std()
for n in [10, 100, 1000, 10000, 100000]:
    print(f'n={n:<6}  estimate={running[n - 1]:.5f}  '
          f'error={abs(running[n - 1] - exact):.1e}  sigma/sqrt(n)={sigma / n**0.5:.1e}')
print(f'exact (sqrt(pi)/2) erf(1) = {exact:.6f}')
```

观测到的误差紧密跟踪预言的 $\sigma/\sqrt n$ 尺度，尽管每一行仍只是一次随机实现：单次误差很少超过
$\sigma/\sqrt n$ 两到三倍，偶尔也会落到远低于它。为了看见误差如何随样本量连续变化，让我们在 $200$ 个对数间隔的 $n$ 值上画出一条运行平均，同时画出 $200$ 次独立运行上的均方根误差，后者正是 :eqref:`eq_mdl-mc-variance` 所预言的那个精确量。

```{.python .input #mdl-integral-calculus-monte-carlo-estimation-1}
n = np.unique(np.logspace(1, 5, 200).astype(int))
sq = np.zeros(len(n))
for _ in range(200):                                # 200 independent runs
    g_run = np.exp(-rng.uniform(size=10**5)**2)
    sq += (np.cumsum(g_run)[n - 1] / n - exact)**2
rms = np.sqrt(sq / 200)                             # root-mean-square error
ratio = rms * np.sqrt(n) / sigma
print(f'RMS error / (sigma/sqrt(n)) over all n: {ratio.min():.2f} to {ratio.max():.2f}')
d2l.plot(n, [np.abs(running[n - 1] - exact), rms, sigma / np.sqrt(n)],
         'samples n', 'error', xscale='log', yscale='log',
         legend=['one run', 'RMS over 200 runs', 'sigma / sqrt(n)'])
```

注意两条曲线之间的差别。一条单独的运行平均会在理论线上下游荡，因为它在邻近 $n$ 处的值几乎共享全部同样的样本，并且每当误差穿过零时就会急剧下探。相比之下，在 $200$ 次独立运行上平均的均方根误差，在每一个 $n$ 处都保持在 $\sigma/\sqrt n$ 的大约 $20\%$ 之内，并在全部四个数量级上以斜率 $-\tfrac12$ 稳定下降。

## 假设检验（Hypothesis Testing）

误差条告诉我们单个估计有多不确定，但机器学习里的大多数决定是在比较两个估计：一种新架构（architecture）、优化器（optimizer）或正则化技巧，是否真的胜过基线（baseline）？在这一小节里，我们先用模拟从零搭起一个比较检验，再导出它的闭式对应物，最后追问一次实验需要多少数据，才能可靠地检出一次真实的增益。

### 两个模型的比较（Comparison of Two Models）

训练一个神经网络（neural network）本质上是随机的：权重初始化（weight initialization）、数据打乱，以及暂退法（dropout）掩码（mask），都随随机种子（seed）而变，因此把完全相同的训练脚本跑两次，会得到略有不同的测试准确率。假设我们在各 $20$ 个种子上训练模型 A 与模型 B，并记录它们的测试准确率。设想种子到种子的噪声把单次运行大约挪动一个百分点，而模型 B 真正好 $0.8$ 个百分点。
只凭那 $40$ 个数，我们能看出 B 更好吗？自然的概括是两个平均准确率之差，它将充当我们的*检验统计量*（test statistic）。

每一次假设检验都从表述它试图推翻的那条怀疑主张开始。这里，*原假设* $H_0$ 断言两列准确率来自同一分布，因此两个模型平均表现一样好。*备择假设*（alternative hypothesis） $H_A$ 断言它们的分布不同。然后我们问：若 $H_0$ 为真，看见一个至少和我们一样大的差距会有多令人惊讶？若该差距在单凭偶然时非常不可能，我们就*拒绝*（reject） $H_0$；否则，我们*不拒绝*它。这种不对称的措辞是有意的：不拒绝 $H_0$ 并不能证明两个模型相等，正如法庭上“无罪”的裁决并不能证明无辜。

### 置换检验（The Permutation Test）
:label:`subsec_mdl-permutation-test`

要判断一个观测到的差距在 $H_0$ 下是否令人惊讶，我们需要知道当 $H_0$ 成立时它的分布，称为*原假设分布*（null distribution）。值得注意的是，我们可以直接从数据构造这个分布，而不假定高斯性或任何其他参数形式，所用的是*置换检验*（permutation test）
:cite:`Fisher.1935`。逻辑很简单：若两列确实来自同一分布，则标签“A”与“B”完全不携带信息。把这 $40$ 个数重新分到两个大小为 $20$ 的组里，任何一种分法都会和我们观测到的分割同样可能。通过打乱标签、重新计算均值差距，并重复 $R$ 次，我们描出纯粹偶然所产生的差距范围。下面的辅助函数一次向量化全部 $R$ 次打乱，并计数打乱后的差距在绝对值上至少和观测到的一样大的次数。

```{.python .input #mdl-statistics-the-permutation-test-1}
def perm_p(acc_a, acc_b, rng, R=2000):
    """Two-sided permutation p-value and the R shuffled gaps."""
    k = len(acc_a)
    observed = acc_b.mean() - acc_a.mean()
    pooled = np.tile(np.concatenate([acc_a, acc_b]), (R, 1))
    shuffled = rng.permuted(pooled, axis=1)    # R relabelings
    gaps = shuffled[:, k:].mean(1) - shuffled[:, :k].mean(1)
    p = (1 + (np.abs(gaps) >= abs(observed)).sum()) / (R + 1)
    return p, gaps
```

把观测到的标注算作 $R+1$ 次打乱之一，得到
*$p$ 值*，

$$
p = \frac{1+\#\{r:\ |\textrm{gap}_r|\ge|\textrm{gap}_{\textrm{obs}}|\}}{R+1} ,
$$

它估计在 $H_0$ 下观测到一个至少和我们实际看见的一样极端的差距的概率。一个很小的 $p$ 值意味着，若标签毫无意义，如此大的差距很少会发生。注意这个 $p$ 值是*双侧*（two-sided）的：任一方向上的大差距都不利于 $H_0$。
（若我们只问 B 是否胜过 A，单侧检验只会计数至少和观测到的正差距一样大的打乱差距。）

在看数据之前，我们承诺一个*显著性水平*（significance level） $\alpha$，惯例是 $\alpha=0.05$，并同意每当 $p\le\alpha$ 就拒绝 $H_0$。
让我们用上面的数字跑一次模拟实验，看看这个检验如何运作。

```{.python .input #statistics-permutation-test}
k = 20                                       # training seeds per model
acc_a = rng.normal(0.850, 0.010, k)          # per-seed accuracy, model A
acc_b = rng.normal(0.858, 0.010, k)          # model B: a true gap of 0.008
p, gaps = perm_p(acc_a, acc_b, rng, R=10000)
observed = acc_b.mean() - acc_a.mean()
print(f'observed gap {observed:.4f}, permutation p-value {p:.3f}')
```

因为每次实验抽取新的种子，观测到的差距会围绕真实的 $0.008$ 在运行之间起伏。在大多数运行里，$p$ 降到 $0.05$ 以下，检验拒绝 $H_0$，可在一个可察觉的少数运行里它未能拒绝，正如这里可能发生的那样。在种子噪声整整一个百分点的情况下，每个模型 $20$ 个种子并不总能抓住 $0.8$ 个百分点的增益。稍后，我们将精确度量这发生得有多频繁，并看到它反映的是实验的样本量，而不是检验的缺陷。

把打乱差距的直方图（histogram）与观测到的差距（及其负的镜像）一起画出，让我们从视觉上看到原假设分布。

```{.python .input #mdl-statistics-the-permutation-test-2}
counts, edges = np.histogram(gaps, bins=50)
centers = (edges[:-1] + edges[1:]) / 2
top = counts.max()
d2l.plot([centers, [observed] * 2, [-observed] * 2],
         [counts, [0, top], [0, top]], 'gap under label shuffling', 'count',
         legend=['shuffled gaps', '±observed gap'],
         fmts=('-', 'm--', 'm--'))
```

即便置换检验对数据的形状什么也没有假定，打乱后的差距仍安顿成一条以零为中心的整齐钟形曲线，而观测到的差距通常落在某一条尾巴里。最好的是，这同一套配方对*任何*两组概括统计量都有效：中位数之差、错误率，或验证损失。（当用闭式比较均值时，它的经典对应物是 Welch $t$ 检验（Welch's $t$-test）。）每一次假设检验都遵循同一套纪律：陈述 $H_0$ 与 $H_A$，固定 $\alpha$ 并选择足以检出有意义效应的样本量，然后才收集数据、计算 $p$ 值，并在 $p\le\alpha$ 时拒绝 $H_0$。

### $z$ 检验（The $z$-Test）

打乱以经验方式建立原假设分布，而假定方差已知的高斯数据，则给我们 $p$ 值与检出率二者的闭式公式。假设 $x_1,\ldots,x_n$ 是独立同分布的
$\mathcal N(\mu,\sigma^2)$，其中 $\sigma$ 已知，并且我们希望检验
$H_0\!:\mu=0$。我们用样本均值的标准误把它标准化，形成检验统计量

$$
T = \frac{\sqrt n\,\bar x}{\sigma} .
$$

在 $H_0$ 下，$\bar x\sim\mathcal N(0,\sigma^2/n)$，因此 $T$ 服从标准正态分布。记 $\Phi$ 为标准正态的累积分布函数（cumulative distribution function, c.d.f.），并记 $z_q$ 为它的 $q$ 分位数（quantile），由 $\Phi(z_q)=q$ 定义（例如
$z_{0.975}\approx1.96$）。双侧 $p$ 值是 $2(1-\Phi(|T|))$，因此条件 $p\le\alpha$ 等价于 $|T|\ge z_{1-\alpha/2}$。在
$\alpha=0.05$ 时，每当样本均值落到离 $0$ 超过 $1.96$ 个标准误处，我们就拒绝 $H_0$。:numref:`fig_mdl-statistical_significance`
突出这两条拒绝尾巴。

![$\alpha=0.05$ 时双侧 $z$ 检验的拒绝域（rejection region）。在 $H_0$ 下，标准化统计量服从标准正态分布：中心区域持有概率 $1-\alpha=0.95$，而 $\pm1.96$ 之外的两条尾巴合计持有 $\alpha$。在 $H_0$ 下，在任一条尾巴里观测到统计量都会很少见，因此我们拒绝 $H_0$。](../img/mdl-prob-significance.svg)
:label:`fig_mdl-statistical_significance`

我们的两模型比较有这个检验的一个直接双样本版本。每个模型有 $k$ 个独立种子、每个种子的标准差为 $\sigma$ 时，均值差距 $\bar x_B-\bar x_A$ 的方差为 $2\sigma^2/k$，因此
$T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ 在 $H_0$ 下是标准正态的。
代入 $\sigma=0.01$ 与 $k=20$，得到差距的标准误为 $0.0032$。因此一次 $0.008$ 的真实改进位于零上方 $2.5$ 个标准误，越过了 $1.96$ 的阈值，尽管余量并不宽裕。

### 两类错误与功效（Two Kinds of Error and Power）
:label:`subsec_mdl-power`

任何假设检验都可能以两种方式失误，而好的实验设计把二者都控制住。当我们拒绝一个为真的 $H_0$、声称一次并不存在的改进时，发生*第一类错误*（type I error）（或假阳性（false positive））。当我们未能拒绝一个为假的 $H_0$、错过一次真正的改进时，发生*第二类错误*（type II error）
（或假阴性（false negative））。它们的概率是

$$
\alpha = P(\textrm{reject } H_0 \mid H_0 \textrm{ true}),
\qquad
\beta = P(\textrm{fail to reject } H_0 \mid H_0 \textrm{ false}),
$$

其中 $\beta$ 是在一个具体备择处求值的，例如 $0.8$ 个百分点的真实差距。补 $1-\beta$ 称为检验的*功效*（power）：
实验实际检出那个真实效应的概率。
:numref:`fig_mdl-type-i-ii-matrix` 概括四种可能结果。

![假设检验的 $2\times 2$ 决策矩阵，对角线上是正确决定，对角线外是第一类错误（比率 $\alpha$）与第二类错误（比率 $\beta$），正确拒绝那一格里是统计功效（$1-\beta$）。](../img/mdl-prob-type-i-ii-matrix.svg)
:label:`fig_mdl-type-i-ii-matrix`

为什么简单规则“当 $p\le\alpha$ 时拒绝”保证第一类错误率恰好为 $\alpha$？因为在 $H_0$ 下，$p$ 值在 $[0,1]$ 上均匀分布。这个事实值得证明：它不仅解释显著性水平意味着什么，也是稍后理解多重检验（multiple testing）的关键。

**命题（原假设下 $p$ 值服从均匀分布）。** *设检验统计量 $T$ 在 $H_0$ 下有连续的累积分布函数 $F$，并设 $p=1-F(T)$
（单侧）或 $p=2\min\{F(T),1-F(T)\}$（双侧）。则对每一个 $\alpha\in[0,1]$，有
$P_{H_0}(p\le\alpha)=\alpha$。*

**证明。** 我们先证明 $U=F(T)$ 在 $[0,1]$ 上均匀。对任何
$u\in(0,1)$，令 $t_u$ 为满足 $F(t)=u$ 的最大 $t$ 值；这样的值存在，因为 $F$ 连续并从 $0$ 跑到 $1$。由于 $F$ 非减，$F(T)\le u$ 成立当且仅当 $T\le t_u$，从而
$P(U\le u)=F(t_u)=u$。对单侧 $p$ 值，立刻得到
$P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$。对双侧 $p$ 值，事件 $2\min\{U,1-U\}\le\alpha$ 意味着或者 $U\le\alpha/2$，或者
$U\ge1-\alpha/2$；这两个不相交事件各有概率 $\alpha/2$，因此它们的并有概率 $\alpha$。 $\blacksquare$

对置换 $p$ 值，一个更简单的计数论证给出同样的保证。在 $H_0$ 下，观测到的标注与 $R$ 次随机打乱完全可交换（exchangeable），因此观测到的差距等可能地落在 $R+1$ 个秩的任何一个上。因此，$p\le\alpha$ 只在观测到的差距按绝对值排进最大的 $\lfloor\alpha(R+1)\rfloor$ 个时发生，从而
$P_{H_0}(p\le\alpha)\le\alpha$（并列只会增大 $p$）。这就是为什么分子与分母里的 $+1$ 要紧：它保证一个水平为 $\alpha$ 的检验，拒绝一个为真的原假设的次数至多为时间的 $\alpha$ 份。

当 $H_0$ 为假时，$p$ 值的分布会发生什么？为看见对照，让我们模拟 $2{,}000$ 次双样本 $z$ 检验，每个模型 $20$ 个种子，先没有真实差距，然后带上我们 $0.008$ 的真实差距，并把所得 $p$ 值直方图化到十个等宽箱里。

```{.python .input #mdl-statistics-two-kinds-of-error-and-power-1}
se = 0.010 * np.sqrt(2 / k)                  # se of the gap, k seeds per model
for gap in (0.0, 0.008):
    acc_a = rng.normal(0.850, 0.010, (2000, k))
    acc_b = rng.normal(0.850 + gap, 0.010, (2000, k))
    T = (acc_b.mean(axis=1) - acc_a.mean(axis=1)) / se
    p = 2 * norm.sf(np.abs(T))                # two-sided z-test p-values
    hist = np.histogram(p, bins=10, range=(0, 1))[0] / 2000
    print(f'gap {gap:.3f}:', ' '.join(f'{h:.2f}' for h in hist),
          f'  p <= 0.05: {np.mean(p <= 0.05):.2f}')
```

当 $H_0$ 成立时（差距 $0.000$），直方图是平的：大约十分之一的 $p$ 值落入每一个箱，并且大约 $5\%$ 落在 $0.05$ 或以下。当存在 $0.008$ 的真实差距时，$p$ 值急剧堆在零附近：
大约 $80\%$ 落到 $0.1$ 以下，并且 $70\%$ 到 $74\%$ 落到 $0.05$ 或以下。那个拒绝比例就是检验的功效，我们下面的闭式公式预言它为 $0.72$。

在导出那个公式之前，值得提防对 $p$ 值的两种经典误读 :cite:`Wasserstein.Lazar.2016`。第一，$p$ 值是*假定 $H_0$ 为真*时看见至少这么极端的数据的概率；它*不是* $H_0$ 为真的概率（那需要一个先验（prior）与贝叶斯法则（Bayes' rule））。第二，一个大的 $p$ 值并不能证明 $H_0$ 成立；它只告诉我们实验未能检出一个效应，也许是因为它缺乏这样做的功效。

让我们对单样本 $z$ 检验显式计算那个功效。当真实均值为 $\mu\ne0$ 时，统计量 $T$ 是正态的，均值为 $\sqrt n\,\mu/\sigma$、方差为 $1$。定义*标准化效应*（standardized effect） $\delta=|\mu|/\sigma$（以噪声为单位度量的效应大小），检验每当
$|T|\ge z_{1-\alpha/2}$ 就拒绝，这发生的概率为

$$
1-\beta \approx \Phi\bigl(\delta\sqrt n - z_{1-\alpha/2}\bigr) ,
$$

在丢掉可忽略的对侧尾巴 $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$ 之后。
因此功效随效应大小 $\delta$ 与 $\sqrt n$ 上升。对一个大效应 $\delta=1$，即便 $n=8$ 个观测也给出功效
$\Phi(2.83-1.96)\approx0.81$。

在我们的双样本模型比较里，统计量的均值为 $\delta\sqrt{k/2}$，其中 $\delta=0.008/0.010=0.8$，因此每个模型 $k$ 个种子时 $z$ 检验的功效是 $\Phi(0.8\sqrt{k/2}-1.96)$：用 $20$ 个种子大约 $0.72$，用 $5$ 个种子只有 $0.24$。因为那个公式假定我们事先知道 $\sigma$，让我们检查置换检验——它事先什么也不估计——在每个种子预算下、跨 $400$ 次新鲜模拟实验表现如何。

```{.python .input #mdl-statistics-two-kinds-of-error-and-power-2}
def power(k, gap, rng, num_experiments=400):
    """Fraction of fresh experiments in which the permutation test rejects."""
    rejections = 0
    for _ in range(num_experiments):
        acc_a = rng.normal(0.850, 0.010, k)
        acc_b = rng.normal(0.850 + gap, 0.010, k)
        rejections += perm_p(acc_a, acc_b, rng)[0] <= 0.05
    return rejections / num_experiments

for k in (20, 5):
    print(f'{k:2d} seeds: rejects in {power(k, 0.008, rng):.2f} of runs, '
          f'formula {norm.cdf(0.8 * np.sqrt(k / 2) - 1.96):.2f}')
```

在 $400$ 次运行里，置换检验在 $20$ 个种子时大约 $70\%$ 的实验中拒绝，在 $5$ 个种子时只有大约 $20\%$（每个比率从一次运行到下一次大约起伏两个百分点）。两个数都略低于 $z$ 检验公式，因为置换检验实际上从数据估计噪声，这要付出一小点功效。即便有 $20$ 个种子，我们的实验大约十次里有三次会错过一次真正的 $0.8$ 个百分点增益；只有 $5$ 个种子时，它五次里有四次会错过。在功效为 $0.2$ 时未能拒绝，几乎什么也告诉我们不了。实践中，实验者通常瞄准至少 $0.8$ 的功效。

### 样本量（Sample Size）

与其事后发现一次实验功效不足，我们可以事先规划样本量。令功效公式等于
$1-\beta$，得到 $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$，并对 $n$ 求解，得到在显著性水平 $\alpha$、功效 $1-\beta$ 下检出标准化效应 $\delta$ 所需的样本量：

$$
n = \frac{\bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr)^{2}}{\delta^{2}} .
$$
:eqlabel:`eq_mdl-power-sample-size`

注意陡峭的 $1/\delta^2$ 缩放：把目标效应大小减半，需要四倍的数据。对 $\alpha=0.05$ 与功效 $0.8$ 这一标准基准，我们有 $z_{0.975}\approx1.960$ 与 $z_{0.8}\approx0.842$，
这化简成方便的经验法则 $n\approx7.85/\delta^2$。
:numref:`fig_mdl-power` 画出跨效应大小的所得功效曲线。

![$\alpha=0.05$ 时双侧 $z$ 检验的功效对样本量 $n$，每个标准化效应 $\delta$ 一条曲线。每条曲线从 $\alpha$ 附近（点线）起步，那里检验只因偶然拒绝，并爬向 $1$。虚线标出 $0.8$ 的功效目标，在 $n\propto 1/\delta^2$ 处达到：$\delta=1$ 时大约 $8$ 个观测，升到 $\delta=0.01$ 时大约 $78{,}500$。](../img/mdl-prob-power.svg)
:label:`fig_mdl-power`

当比较两个各含 $k$ 个观测、共同标准差为 $\sigma$ 的独立组时，差的方差加倍到
$\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$。相应地，每组所需样本量也加倍：

$$
k = \frac{2\bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr)^{2}}{\delta^{2}},
\qquad \delta = \frac{|\mu_B-\mu_A|}{\sigma} .
$$
:eqlabel:`eq_mdl-two-sample-size`

对我们 $\delta=0.8$ 的模型比较，达到 $80\%$ 功效需要每个模型 $k=2\cdot7.85/0.64\approx25$ 个种子，这解释了为什么 $20$ 个种子刚好差一点。

### 配对比较（Paired Comparisons）
:label:`subsec_mdl-paired-comparisons`

现在让我们回到开篇的谜题：两个分类器在 $1{,}000$ 道题里分别得了 $912$ 与 $921$。先前我们注意到，把它们的分数当作独立的，会把差距埋进噪声。然而关键在于，两个模型回答的是*同一* $1{,}000$ 道题。有些题对两个模型都容易，另一些对两个模型都难，而未配对的分析把所有这些共享的题目难度都归进噪声。

*配对*比较通过直接处理逐题差 $d_i\in\{-1,0,1\}$ 来剥掉那种共享变异，其中 $d_i$ 定义为模型 B 在第 $i$ 题上的正确性减去模型 A 的。每当两个模型一致时，$d_i=0$。假设它们在 $41$ 道题上意见不合：只有模型 B 对的有 $25$ 道，只有模型 A 对的有 $16$ 道，给出净领先 $+9$（$0.9$ 个百分点）。在两个模型可互换的原假设下，每一次意见不合都像一次公平抛硬币，等可能地偏向 A 或 B。因此适当的原假设模拟，是随机翻转每一个非零 $d_i$ 的符号，这一手续称为*符号翻转置换检验*（sign-flip permutation test）。让我们在这 $41$ 次意见不合上运行它。

```{.python .input #mdl-statistics-paired-comparisons}
d = np.r_[np.ones(25), -np.ones(16), np.zeros(959)]   # B only, A only, agree
nonzero = d[d != 0]                                    # agreements never change
signs = rng.choice([-1, 1], size=(100000, len(nonzero)))
flipped = (signs * nonzero).sum(axis=1) / len(d)       # gaps under H_0
p = (1 + (np.abs(flipped) >= abs(d.mean())).sum()) / (len(flipped) + 1)
print(f'gap {d.mean():.3f}, sign-flip p-value {p:.2f}')
```

符号翻转检验返回 $p\approx0.21$（用精确二项概率替换随机符号翻转，得到 McNemar 检验（McNemar's test））。把这与对完全相同计数的一次未配对分析相比较，后者给出只有 $0.7$ 个标准误的差距以及 $p\approx0.47$。配对把差距的标准误减半，从 $0.012$ 降到 $\sqrt{41}/1000\approx0.006$，因为两个模型一致的那 $959$ 道题不再注入噪声。即便如此，$41$ 次意见不合里 $25$ 对 $16$ 的分裂仍然太小，不足以令人信服：在一份 $1{,}000$ 道题的测试上，九道题的领先并不能确立模型 B 更好。

当你从零设计一次评估时，配对最为要紧。
假设两个模型的真实准确率为 $90\%$ 与 $91\%$，并在 $4\%$ 的题上意见不合（只有 B 对的 $2.5\%$，只有 A 对的 $1.5\%$）。则 $d_i$ 的均值为 $0.01$、方差为 $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$，给出标准化效应 $\delta=0.01/\sqrt{0.0399}\approx0.050$。由
:eqref:`eq_mdl-power-sample-size`，配对检验用大约
$7.85\cdot0.0399/0.01^2\approx3{,}100$ 道题达到 $80\%$ 功效。相比之下，在分开的、独立的测试集上评估两个模型，留下每对题目 $0.9\cdot0.1+0.91\cdot0.09=0.1719$ 的未配对方差，需要大约
$7.85\cdot0.1719/0.01^2\approx13{,}500$ 道题*每个模型*。

在这个例子里，配对把每个测试集缩小四倍以上，并把总标注工作量减少将近九倍，而当两个模型更频繁地一致时，节省还会更大。实际规则很清楚：始终在同一测试集上评估竞争模型，并分析逐题差。同一原则也适用于随机种子：当两个模型共享同样的训练种子时，翻转逐种子差的符号（练习 :exref:`ex_mdl-statistics-paired-comparisons`）。

### 多重检验（Multiple Testing）

到目前为止的每一项显著性保证，$P(\textrm{reject}\mid H_0)=\alpha$，都假定我们运行一次*事先选定的单一*检验。然而在机器学习里，超参数扫掠（hyperparameter sweep）例行地一次运行几十次比较。假设你把 $20$ 个新配置与一个基线相比较，而它们实际上没有一个更好，每一个都在 $\alpha=0.05$ 下检验。若检验独立，至少一个配置虚假地显得显著的概率是
$1-0.95^{20}\approx0.64$。只挑出赢家，或反复改动分析直到 $p\le\alpha$（*$p$ 值操纵*（$p$-hacking）），会可靠地把纯粹噪声变成看起来可发表的增益。

最简单的防护是 *Bonferroni 校正*（Bonferroni correction） :cite:`Bonferroni.1936`：
当运行 $m$ 次检验时，把每一个单独阈值降到 $\alpha/m$。记
$A_j$ 为检验 $j$ 虚假地拒绝一个为真原假设的事件，联合界（union bound）给出

$$
P\Bigl(\bigcup_{j=1}^m A_j\Bigr) \le \sum_{j=1}^m P(A_j) = m\cdot\frac{\alpha}{m} = \alpha .
$$

注意这个界有多么一般：它把作出*任何*一次虚假发现的概率封顶在 $\alpha$，而不对 $m$ 次检验如何相关作任何假定。对在 $0.05/20$ 下运行的 $20$ 次独立检验，至少一次假阳性的机会从 $0.64$ 降到
$1-(1-0.0025)^{20}\approx0.049$。

不幸的是，当 $m$ 达到数百或数千时，除以 $m$ 使 Bonferroni 阈值严格到把真正的发现埋掉。
在大规模筛查里，统计学家转而控制*错误发现率*（false discovery rate），即我们拒绝的假设之中假阳性的期望比例。
Benjamini–Hochberg 手续 :cite:`Benjamini.Hochberg.1995` 在 $p$ 值独立或正相依时，把这个比率保持在 $\alpha$ 或以下；练习 :exref:`ex_mdl-statistics-multiple-comparisons` 引入该规则并在模拟中检验它。

## 置信区间（Confidence Intervals）
:label:`subsec_mdl-confidence-intervals`

$p$ 值回答关于单个候选参数值的一个二元问题。
实践中，我们通常想要更多：与数据一致的全部参数值范围，直接报告为我们估计周围的一条误差条。

### 定义与解释（Definition and Interpretation）

*置信区间*由一条规则产生，该规则保证在重复实验的一个指定比例里捕获那个固定的、未知的参数
:cite:`Neyman.1937`。形式上，一个 $1-\alpha$ 置信区间是一个从数据算出的随机区间 $C_n$，满足

$$
P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \textrm{for every } \theta .
$$
:eqlabel:`eq_mdl-confidence`

我们有意写成 $C_n\ni\theta$ 而不是 $\theta\in C_n$，以强调随机性坐落在哪里：$\theta$ 是一个固定的数，而区间 $C_n$ 从一个数据集到下一个会移动。概率 $1-\alpha$ 是*手续*的一个性质。跨许多独立实验，所得 $95\%$ 置信区间里至少有 $95\%$ 会覆盖（coverage） $\theta$。你算出的任何一个单独区间，要么包含 $\theta$，要么错过它，而区间本身并不携带哪一种发生了的任何暗示。:numref:`fig_mdl-prob-coverage`
用从 $100$ 个独立样本画出的 $100$ 个区间说明这一点。实践中使用的许多区间只在大样本极限下满足这项保证：一个*渐近*（asymptotic） $1-\alpha$ 区间对每一个 $\theta$ 满足
$\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$。

![一百个 $95\%$ 置信区间，每一个由它自己的独立样本构造，对着固定的真实均值（虚线）画出。大多数区间覆盖真相，而橙色的那些错过。$95\%$ 的保证描述的是手续的长期命中率；单个区间并不给出它是否成功的任何迹象。](../img/mdl-prob-coverage.svg)
:label:`fig_mdl-prob-coverage`

### 高斯区间（The Gaussian Interval）

让我们从最干净的情形开始，那里每一步都是精确的。假设
$x_1,\ldots,x_n$ 是独立同分布的 $\mathcal N(\mu,\sigma^2)$，其中 $\sigma$ 已知。
因为 $\bar x\sim\mathcal N(\mu,\sigma^2/n)$，把半宽取为
$h=z_{1-\alpha/2}\,\sigma/\sqrt n$，保证 $\bar x$ 以概率 $1-\alpha$ 落在 $\mu$ 的 $h$ 之内。现在把那个不等式翻转过来，使它读成关于 $\mu$ 的陈述：

$$
|\bar x-\mu|\le h
\quad\Longleftrightarrow\quad
\mu\in[\bar x-h,\ \bar x+h] .
$$

因此对每一个 $\mu$，有 $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$。那个简单的代数翻转，就是置信区间背后的全部想法。在
$\alpha=0.05$ 时，区间是 $\bar x\pm1.96\,\sigma/\sqrt n$。

在真实问题里 $\sigma$ 很少已知，因此我们代入来自 :eqref:`eq_mdl-unbiased-var` 的样本标准差 $s$。一旦 $s$ 从数据估计出来，学生化（studentized）统计量 $T=(\bar x-\mu)/(s/\sqrt n)$ 就不再是正态的。对高斯数据，它服从自由度为 $n-1$ 的 Student $t$ 分布（Student's $t$ distribution） :cite:`Student.1908`，其尾部比正态分布更重，以计入 $s$ 里额外的随机性。（我们在这里把这个分布当作可信的；练习 :exref:`ex_mdl-distributions-student-t`
把它导出为一个带随机精度的高斯。）把 $z_{1-\alpha/2}$ 换成 $t$ 分位数 $t_{n-1,1-\alpha/2}$，得到

$$
\left[\bar x - t_{n-1,1-\alpha/2}\,\frac{s}{\sqrt n},\; \bar x + t_{n-1,1-\alpha/2}\,\frac{s}{\sqrt n}\right] ,
$$
:eqlabel:`eq_mdl-t-interval`

它对高斯数据在每一个 $n\ge2$ 处达到覆盖 $1-\alpha$。在小样本量下，这个区分极为要紧：$t_{n-1,0.975}$ 在 $n=2$ 时为 $12.71$，在 $n=5$ 时为 $2.776$，在 $n=100$ 时为 $1.984$，并随 $n$ 增大而收敛向 $1.96$。应用工作里到处使用的那条主力区间，只是代入大样本极限，

$$
\left[\bar x - 1.96\,\frac{s}{\sqrt n},\; \bar x + 1.96\,\frac{s}{\sqrt n}\right] ,
$$
:eqlabel:`eq_mdl-gauss_confidence`

这是一个渐近 $95\%$ 区间，在每一个有限的 $n$ 处都略窄。对高斯数据，它的实际覆盖是 $P(|t_{n-1}|\le1.96)$，在 $n=100$ 时接近名义值（$0.947$），但在 $n=5$ 时降到 $0.878$。

若数据不是高斯的呢？由中心极限定理
（:numref:`subsec_mdl-gaussian-clt`），只要方差有限，$\sqrt n(\bar x-\mu)/\sigma$ 就收敛到标准正态，并且由大数定律 $s$ 收敛到 $\sigma$。因此，
:eqref:`eq_mdl-gauss_confidence` 对*任何*方差有限的分布的均值，仍然是一个渐近 $95\%$ 区间。$n$ 需要多大，取决于数据的形状：偏斜分布需要更多样本
（练习 :exref:`ex_mdl-statistics-coverage-small-n`），而接近 $100\%$ 的准确率需要多得多，因为许多测试集给出完美分数、样本方差为零
（练习 :exref:`ex_mdl-statistics-delta-boundary`）。在所有情形里，半宽按 $1/\sqrt n$ 缩放，因此把一条误差条减半需要四倍的数据。

因为测试准确率是 $0/1$ 指示变量的均值，且
$s^2\approx\hat\theta(1-\hat\theta)$，同一公式给出
$\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$，称为 *Wald 区间*（Wald interval）。让我们对我们那个 $1{,}000$ 道题的分类器，以及我们一路使用的硬币例子（$13$ 次投掷里 $9$ 次正面）求它的值。

```{.python .input #statistics-confidence-interval}
for n_correct, n in ((912, 1000), (9, 13)):
    theta_hat = n_correct / n
    half = 1.96 * np.sqrt(theta_hat * (1 - theta_hat) / n)
    print(f'{n_correct:3d} of {n:4d}: '
          f'({theta_hat - half:.3f}, {theta_hat + half:.3f})')
```

对分类器，我们得到 $91.2\%\pm1.8$ 个百分点。对硬币，区间 $(0.44,0.94)$ 舒适地包含 $\tfrac12$，确认 $13$ 次投掷远远不够断定硬币有偏。要把它的偏差钉到 $\pm0.05$，大约需要 $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ 次投掷。

把这与同一枚硬币的贝叶斯*可信区间*（credible interval）对照，是有启发的。贝叶斯分析把 $\theta$ 本身当作随机的，给它放一个先验，并报告一个在给定观测投掷后包含后验（posterior）概率 $1-\alpha$ 的区间。在均匀先验下，后验是
$\mathrm{Beta}(10,5)$（:numref:`sec_mdl-exponential-family`），其中心 $95\%$ 可信区间（介于 $2.5\%$ 与 $97.5\%$ 后验分位数之间）是
$(0.42,0.87)$。尽管这里数字看起来相似，两个区间作出的主张根本不同。可信区间说，在所选先验下，$\theta$ 以概率 $0.95$ 落在 $(0.42,0.87)$ 里。置信区间说，它的构造手续在重复实验的至少 $95\%$ 里困住固定的真实 $\theta$，无论 $\theta$ 是什么。也请记住，Wald 区间只在渐近意义上达到它的保证：用 $13$ 次投掷，它在 $\theta=\frac12$ 处的实际覆盖大约是 $91\%$，并在 $\theta=0.05$ 处降到 $50\%$ 以下。

因为覆盖是跨重复实验的一个频率，我们可以直接用模拟检验它。让我们抽取 $1{,}000$ 个独立数据集，每个含 $n=100$ 个标准正态观测，在每一个上计算渐近区间
:eqref:`eq_mdl-gauss_confidence`，并计数有多少个覆盖真实均值 $0$。

```{.python .input #mdl-statistics-a-gaussian-example-1}
mu, n, trials = 0.0, 100, 1000
data = rng.normal(mu, 1.0, (trials, n))           # one row = one data set
mu_hat = data.mean(axis=1)
se = data.std(axis=1, ddof=1) / np.sqrt(n)
hits = np.abs(mu_hat - mu) <= 1.96 * se           # does the interval contain mu?
print(f'first interval ({mu_hat[0] - 1.96 * se[0]:.3f}, '
      f'{mu_hat[0] + 1.96 * se[0]:.3f}) contains 0: {hits[0]}')
print(f'{hits.sum()} of {trials} intervals contain the true mean '
      f'(nominal 950, exact 947)')
```

第一个区间在大约 $95\%$ 的运行里覆盖 $0$，而总命中计数以 $947$ 为中心（通常在 $\pm14$ 之内），而不是 $950$。那三个命中的短缺并不是随机噪声。在 $n=100$ 时，精确的 $t$ 分位数是
$t_{99,0.975}=1.984$ 而不是 $1.96$，因此 $1.96$ 区间的真实覆盖是 $P(|t_{99}|\le1.96)=0.947$。围绕 $947$ 的 $\pm14$ 散布，不过是两个二项标准差，
$2\sqrt{1000\cdot0.947\cdot0.053}\approx14$。同一套配方给出跨 $k$ 个训练种子的平均准确率上的误差条：取种子到种子的标准差除以 $\sqrt k$，再乘以适当的分位数。

### 检验与区间（Tests and Intervals）

你也许已经注意到，数 $1.96$ 刚刚出现了两次：一次作为 $z$ 检验的拒绝阈值，再次作为高斯置信区间里的乘数。那并非巧合；检验与置信区间是同一枚硬币的两面。

考虑方差 $\sigma$ 已知的高斯数据。对 $H_0\!:\mu=\mu_0$ 的双侧 $z$ 检验，恰好在
$|T|\le z_{1-\alpha/2}$ 时未能拒绝 $H_0$，其中 $T=\sqrt n(\bar x-\mu_0)/\sigma$。重排那个不等式得到 $|\bar x-\mu_0|\le h$，其中
$h=z_{1-\alpha/2}\,\sigma/\sqrt n$，这不过是陈述
$\mu_0\in[\bar x-h,\,\bar x+h]$。简言之，*一个 $95\%$ 置信区间，就是一次 $5\%$ 假设检验所保留的那些原假设值的集合*。它的覆盖保证立刻从检验的第一类错误率得出：对每一个 $\mu$，
$P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$。

使这种对偶（duality）如此有用的，是它对*任何*假设检验族都有效。若对每一个候选 $\theta_0$，我们都有一个水平为 $\alpha$ 的 $H_0\!:\theta=\theta_0$ 检验，则收集检验不拒绝的全部 $\theta_0$ 值，由同一条一行论证，自动形成一个 $1-\alpha$ 置信集（confidence set）。每当显式公式失败或表现失常时，我们可以转而反演一个检验。例如，若一个模型在 $30$ 道题里答对 $29$ 道，Wald 区间荒谬地延伸过准确率 $1$，而反演一个精确二项检验则产生落在 $[0,1]$ 之内的有效区间
（练习 :exref:`ex_mdl-statistics-delta-boundary`）。

这种对偶也提示比较两个模型时更好的习惯：报告差的一个置信区间，例如跨 $k$ 个种子的
$\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$。它排除 $0$ 当且仅当假设检验拒绝，同时还向你展示改进实际上可能有多大。

### delta 方法（The Delta Method）
:label:`subsec_mdl-delta-method`

常常我们关心的不是 $\hat\theta$ 本身，而是它的一个光滑函数 $g(\hat\theta)$：一个准确率的对数几率（log-odds）、两个损失之比，或一次相对误差缩减。我们如何把误差条传播过 $g$？
当 $g$ 在 $\theta$ 处可微时，一阶泰勒展开（Taylor expansion）给出

$$
g(\hat\theta)\approx g(\theta)+g'(\theta)\,(\hat\theta-\theta) .
$$

在 $\theta$ 附近局部地，函数 $g$ 只是用它的斜率（slope） $|g'(\theta)|$ 重新缩放小偏差。取标准差，并在 $g'$ 里用 $\hat\theta$ 代入未知的 $\theta$，得到 *delta 方法*
:cite:`Wasserman.2013`：

$$
\textrm{se}\bigl(g(\hat\theta)\bigr) \approx \bigl|g'(\hat\theta)\bigr|\,\textrm{se}(\hat\theta) .
$$
:eqlabel:`eq_mdl-delta-method`

让我们在一个具体数字上试它。在 $n=1{,}000$ 道题上准确率 $\hat\theta=0.90$，标准误为
$\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$。它的对数几率
$g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ 的导数为
$g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$，因此对数几率的标准误大约是 $11.1\cdot0.0095\approx0.105$。

同样的线性化直接扩展到带协方差矩阵（covariance matrix） $\boldsymbol\Sigma$ 的估计向量 $\hat{\boldsymbol\theta}$，给出
$\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$。
注意 $\boldsymbol\Sigma$ 里的非对角协方差要紧：若你取在同一测试集上测得的两个损失之比，分子与分母会一起起伏。

像任何线性近似（linear approximation）一样，delta 方法有清楚的限度。第一，它要求 $g'(\theta)\ne0$：在诸如
$g(\theta)=(\theta-\frac12)^2$ 在 $\theta=\frac12$ 处求值这样的驻点（stationary point）处，线性项消失，而 $g(\hat\theta)$ 以更快的速率 $1/n$ 而不是 $1/\sqrt n$ 起伏。第二，$\hat\theta$ 必须停留在 $g$ 几乎线性的一个区域之内，这对非常接近 $100\%$ 的准确率会垮掉（练习
:exref:`ex_mdl-statistics-delta-boundary`）。而当一个统计量根本没有方便的导数时，我们需要一种完全不同的办法：重抽样（resampling）。

## 自助法（The Bootstrap）
:label:`subsec_mdl-bootstrap`

到目前为止我们算出的每一个标准误，都来自一个解析公式。
然而实践中我们关心的许多量，例如样本中位数、AUC，或 BLEU 分数，会像准确率一样从一个测试集到下一个测试集起伏，却并不提供它们方差的整齐公式。自助法通过直接从数据模拟抽样分布来解决这一点。下面，我们先在一个答案已知的情形上验证该方法，再把它用于没有简单公式可用的地方，最后考察它可能失效的两种有教益的方式。

### 插入原则（The Plug-in Principle）

若我们知道真实的数据生成分布 $F$，找到*任何*统计量的抽样分布都会毫不费力：只需从 $F$ 抽取数千个新鲜数据集，并在每一个上重新计算该统计量。当然，我们并不知道 $F$。*自助法* :cite:`Efron.1979` 作出一次大胆的替换：它用*经验分布*（empirical distribution） $\hat F_n$ 替换未知的 $F$，后者在 $n$ 个观测数据点的每一个上放置概率 $1/n$。从 $\hat F_n$ 抽取一个样本量为 $n$ 的新样本，不过是从我们的数据*有放回*（with replacement）地抽取 $n$ 个点。整个算法分三步：

1. 从观测样本有放回地抽取 $n$ 个点，以创建一个*自助法重抽样*（bootstrap resample）（有些原始点出现多次，另一些完全不出现）。
2. 在该重抽样上重新计算统计量 $\hat\theta^*$。
3. 重复 $R$ 次，以收集复制 $\hat\theta^*_1,\ldots,\hat\theta^*_R$。

那 $R$ 个复制的标准差估计 $\textrm{se}(\hat\theta)$，而它们的 $\alpha/2$ 与 $1-\alpha/2$ 分位数形成*百分位置信区间*（percentile confidence interval）。:numref:`fig_mdl-bootstrap` 说明这一工作流。在它的简单背后，有两条关键假定：观测是独立同分布的，并且统计量在数据的小扰动下光滑变化。

![普通自助法。从一个观测样本（左上）出发，我们有放回地抽取许多同样大小的重抽样（左下，那里刻度高度计数每个观测被选中的次数），并重新计算统计量，这里是中位数。复制的直方图（右）近似 $\hat\theta$（虚线）周围的抽样分布：它的标准差估计标准误，它的中心分位数形成一个百分位区间。直方图看起来参差，因为任何重抽样的中位数都必须等于少数几个观测值之一；这种轻度的块状，对最大值会变成彻底失效。](../img/mdl-prob-bootstrap.svg)
:label:`fig_mdl-bootstrap`

### 自助法标准误（Bootstrap Standard Errors）

在把自助法信任到一个困难统计量上之前，让我们对照一个我们已经知道的公式来检查它。我们开篇的测试集有 $912$ 个正确答案与 $88$ 个错误答案，理论标准误为 $0.0090$。让我们把那 $1{,}000$ 个二元指示变量重抽样 $5{,}000$ 次，看看自助法是否恢复同一个数。

```{.python .input #statistics-bootstrap-contrast}
correct = np.r_[np.ones(912), np.zeros(88)]          # the opening's test set
idx = rng.integers(0, len(correct), (5000, len(correct)))  # 5,000 resamples
boot = correct[idx].mean(axis=1)                     # accuracy of each resample
print(f'bootstrap se {boot.std(ddof=1):.4f}, '
      f'formula {np.sqrt(0.912 * 0.088 / 1000):.4f}')
```

两个估计相符到百分之几以内。现在让我们转向一个没有实用闭式标准误的统计量：均值为 $1$ 的指数分布（exponential distribution）的 $200$ 次抽取的中位数，这是一个右偏（right-skewed）分布，其真实中位数 $\log2\approx0.69$ 坐落在均值之下。中位数标准误的一个渐近公式确实存在，即 $1/(2f(m)\sqrt n)$，其中 $f(m)$ 是在中位数 $m$ 处求值的密度（练习
:exref:`ex_mdl-statistics-median-se`），但在现实生活里我们并不知道 $f(m)$。
在我们的合成实验里我们*确实*知道它，$f(m)=e^{-\log2}=\frac12$，给出理论基准 $1/\sqrt{200}\approx0.071$，我们可以据此评判自助法。

```{.python .input #statistics-bootstrap}
data = rng.exponential(1.0, 200)    # its median's se formula needs the unknown density
theta_hat = np.median(data)
idx = rng.integers(0, len(data), (10000, len(data)))  # resample with replacement
boot = np.median(data[idx], axis=1)                   # one median per resample
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f'median {theta_hat:.3f}, bootstrap se {boot.std(ddof=1):.3f}, '
      f'95% percentile interval ({lo:.3f}, {hi:.3f})')
```

在从未被告知密度的情况下，自助法通常落在 $0.07$ 附近。
跨不同数据集，样本中位数围绕 $\log2$ 起伏（通常在 $0.15$ 之内），而自助法标准误本身大约在 $0.05$ 与 $0.11$ 之间变化。为什么有这么大的变化？因为任何重抽样的中位数都必须等于坐落在样本中部附近的少数几个原始数据点之一，使自助法分布呈块状，并对那些点之间的随机间隙敏感。因此，百分位区间有些粗糙，偶尔勉强覆盖 $\log2$。即便如此，中位数仍然足够光滑，使自助法保持有效，因为中位数处的底层密度严格为正。

### 自助法的失效（Failures of the Bootstrap）

知道自助法何时垮掉同样重要。它的两条核心假定，光滑性与独立性，在实践中都可能失败。

第一，当一个统计量过于尖锐地依赖于极端数据点时，自助法失效。经典反例是样本最大值。设
$x_1,\ldots,x_n$ 是 $[0,\theta]$ 上独立同分布的均匀变量，估计量为
$\hat\theta=\max_i x_i$。任何自助法重抽样都达到完全相同的最大值 $\hat\theta$，除非全部 $n$ 次抽取碰巧都错过那一个最大观测，这给出

$$
P(\hat\theta^*=\hat\theta)=1-\Bigl(1-\frac1n\Bigr)^n \;\to\; 1-\frac1e\approx0.63 .
$$

因此，自助法分布把其概率质量（probability mass）的 $63\%$ 堆到单独一个点上，即便 $\hat\theta$ 的真实抽样分布是连续的。
更糟的是，没有任何重抽样能超过 $\hat\theta$，而 $\hat\theta$ 严格小于 $\theta$，因此百分位区间包含 $\theta$ 的机会为零。

第二，当你重抽样的单位并不独立时，自助法失效，这是现代自然语言处理（natural language processing, NLP）与视觉基准里一个常见陷阱。考虑一份阅读理解（reading comprehension）基准，含 $G$ 篇文章、每篇文章 $m$ 道题。若一个模型误解一篇文章，它往往一次错过其中好几道题。假设同一篇文章上两道题的正确性指示变量相关系数（correlation）为 $\rho$，而不同文章独立。则总体准确率的方差为

$$
\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr) ,
$$

与 $Gm$ 道独立题目相比，被因子 $1+(m-1)\rho$ 放大。一个朴素的、重抽样单道题的自助法忽略这种文章内相关，并把标准误低估
$\sqrt{1+(m-1)\rho}$。即便在 $m=20$ 且相关仅为 $\rho=0.1$ 时，那也会把误差条低估因子 $\sqrt{2.9}\approx1.7$
:cite:`Miller.2024`。修复很直接：重抽样整篇文章，而不是单道题（练习 :exref:`ex_mdl-statistics-clustered`）。

我们以两个仍未解决的重要问题结束本节。第一，我们已经研究了如何评估一个给定估计量并给它加上误差条，但我们还没有问如何首先*构造*一个好的估计量，或任何估计量能把一个参数钉得多紧；
:numref:`sec_mdl-maximum_likelihood` 通过似然函数（likelihood function）及其曲率（curvature）回答这两个问题。第二，本节的每一项保证都假定一个在*看见数据之前*固定的单一估计量或假设检验。
一个因为在验证集（validation set）上取得最高分而被选中的模型，并不满足那项假定：从许多候选里挑出赢家，是伪装起来的多重检验。在 :numref:`sec_mdl-generalization-bounds` 里，我们将追问需要多大的样本，才能使我们的保证在整个模型族上同时成立。

## 小结

从随机数据算出的任何一个数，本身就是一个随机变量，而它跨假想替代数据集的抽样分布，决定我们能信任它到多远。因为均方误差拆成偏差的平方加上方差，像收缩均值这样的有偏估计量可以胜过无偏的样本均值。把积分看成期望，把样本均值变成蒙特卡洛估计，其 $\sigma/\sqrt n$ 误差速率从不随维数退化，与确定性网格不同。当观测到的差别在偶然下会很少见时，假设检验拒绝原假设；由于 $p$ 值在原假设下均匀，当 $p\le\alpha$ 时拒绝把假阳性率控制在 $\alpha$，而统计功效随标准化效应乘以 $\sqrt n$ 增长，并且当竞争模型在同一批题上配对时急剧增大。置信区间不过是假设检验未能拒绝的那些参数值的集合。最后，当不存在解析标准误时，自助法通过重抽样数据来模拟抽样分布，对独立观测的光滑统计量工作良好，而对像最大值这样的极端量以及成簇的测试集则垮掉。

## 练习

1. [code] **收缩样本均值。** 正文发现，$x_1,\ldots,x_n$ 独立同分布 $\mathcal N(\theta,\sigma^2)$ 的收缩均值 $c\,\bar x$，在 $c^\star=\theta^2/(\theta^2+\sigma^2/n)$ 处有最小均方误差。
    1. 把正文对样本均值、收缩均值与中位数的模拟，扩展到 $\theta=1$、$\sigma=4$、$n=30$ 时因子 $c\in[0,1]$ 的一个网格。用 `d2l.plot` 把偏差平方、方差与均方误差对 $c$ 画出，并把经验极小化点与 $c^\star$ 相比较。
    1. 向点 $a$ 而不是 $0$ 收缩，估计量为 $a+c(\bar x-a)$。计算它的均方误差与最优因子。你会选择哪个 $a$，这个答案对正文里选择 $0$ 说明了什么？
    1. $c^\star$ 不是一个估计量，因为它含有 $\theta$。用 $\bar x$ 代入 $\theta$、用 $s^2$ 代入 $\sigma^2$，得到 $\hat c=\bar x^2/(\bar x^2+s^2/n)$，并在 $\theta\in\{0,1,3,10\}$ 处用模拟度量 $\hat c\,\bar x$ 的均方误差。它在哪里胜过 $\bar x$，在哪里输掉？练习 :exref:`ex_mdl-statistics-stein` 表明，在三维或更高维，一种类似的替换对每一个 $\theta$ 都胜出。

   *（c）的提示：* 在 $\theta=0$ 处，插入因子本身是带噪声的；看看它的分布。
   :exlabel:`ex_mdl-statistics-shrinking-mean`

1. [code] **多重比较。** 一次超参数扫掠把许多配置与一个基线相比较，因此它一次运行许多检验。
    1. 二十个模型，没有一个比基线更好，各自用一次独立检验在 $\alpha=0.05$ 下与它比较。计算至少一次比较显著的概率，以及在 Bonferroni 阈值 $\alpha/20$ 下的同一概率。证明即便检验相依，Bonferroni 校正仍把至少一次假阳性的概率保持在 $\alpha$ 或以下。
    1. Benjamini–Hochberg 手续 :cite:`Benjamini.Hochberg.1995` 把 $m$ 个 $p$ 值排序，$p_{(1)}\le\cdots\le p_{(m)}$，找出满足 $p_{(k)}\le k\alpha/m$ 的最大 $k$，并拒绝 $p$ 值最小的那 $k$ 个假设。模拟一次 $m=200$ 个配置的扫掠，其中 $m_0=180$ 个没有效应。对这些从 $\mathcal N(0,1)$ 抽取 $z$ 统计量，对其余 $20$ 个从 $\mathcal N(3,1)$ 抽取，并计算双侧 $p$ 值 `2 * norm.sf(np.abs(z))`。在 $1{,}000$ 次重复上，报告未校正阈值 $0.05$、Bonferroni 与 Benjamini–Hochberg 的真实发现与虚假发现的平均数，以及平均错误发现比例（拒绝之中为假的比例，或在没有拒绝时为 $0$）。对独立检验，Benjamini–Hochberg 保证期望错误发现比例至多为 $\alpha m_0/m$。模拟是否同意？
   :exlabel:`ex_mdl-statistics-multiple-comparisons`

1. [code] **小 $n$ 时的覆盖。** 区间 :eqref:`eq_mdl-gauss_confidence` 用高斯分位数 $1.96$ 代替 $t$ 分位数，并假定样本均值近似高斯。
    1. 用 $n\in\{2,5,10,30,100\}$ 与 $100{,}000$ 次试验，运行正文的覆盖模拟（来自标准正态数据集的 $1{,}000$ 个区间），并记录区间的覆盖。然后把 $1.96$ 换成自由度为 $n-1$ 的 $t$ 分布的 $97.5\%$ 分位数，对这些 $n$ 分别为 $12.71$、$2.776$、$2.262$、$2.045$ 与 $1.984$，并再次记录覆盖。
    1. 令 $n=2$，并把 $1.96$ 换成 $1.0$，即自由度为 $1$ 的 $t$ 分布的 $75\%$ 分位数，使区间有 $50\%$ 覆盖。分别对短于和长于中位宽度的区间计算覆盖。这个差别是否与 :eqref:`eq_mdl-confidence` 矛盾？你会把一个短区间读成精确估计的迹象吗？
    1. 在 $n=10$ 时从均值为 $1$ 的指数分布抽取数据，保持 $t$ 分位数 $2.262$。度量覆盖，并分别计数完全落在真实均值之下与完全落在真实均值之上的区间。从分布的形状解释这种不对称。
   :exlabel:`ex_mdl-statistics-coverage-small-n`

1. [code] **边界附近的 delta 方法。** 由 :eqref:`eq_mdl-delta-method`，在 $n=1{,}000$ 个测试例子上测得的准确率 $\hat\theta=0.90$，其对数几率 $\log\frac{\hat\theta}{1-\hat\theta}$ 的标准误大约为 $0.105$。
    1. 从二项分布（binomial distribution）抽取正确预测的个数来模拟 $100{,}000$ 个测试集，其中 $n=1{,}000$、$\theta=0.9$。把对数几率的标准差与 delta 方法的值相比较。
    1. 用 $\theta=0.999$ 重复。估计 $\hat\theta=1$ 的测试集比例，把它与其精确值相比较，并陈述这样一个测试集的对数几率。
    1. 一阶展开背后的哪一条假定在 $\theta=0.999$ 处失败？对 $\theta$ 的两个取值计算错误答案的期望个数 $n(1-\theta)$，并解释为什么是这个计数、而不是单独的 $n$，决定 delta 方法与 Wald 区间能否被信任。
    1. 一份基准有 $30$ 道题，一个模型答对其中 $29$ 道。计算 Wald 区间 $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$，并注意它在哪里结束。然后反演一个检验：对 $[0.5,1]$ 上一个细网格里的每一个 $\theta_0$，计算 $H_0\!:\theta=\theta_0$ 的精确双侧 $p$ 值 $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$，其中 $K\sim\mathrm{Binomial}(30,\theta_0)$，并收集它在 $\alpha=0.05$ 下保留的那些 $\theta_0$。比较两个区间，以及它们在 $\theta=0.95$ 处、跨 $100{,}000$ 次模拟基准的覆盖。
   :exlabel:`ex_mdl-statistics-delta-boundary`

1. [code] **配对比较。** ● 在同一批测试例子或同一种子上评估的两个模型，共享它们噪声的一部分，而配对检验把它去掉。
    1. 在正文里，两个模型在 $41$ 道题上意见不合，$25$ 对 $16$。在 $H_0$ 下，只有 B 答对的题目个数是 $\mathrm{Binomial}(41,\tfrac12)$。计算精确双侧 $p$ 值，并把它与 :numref:`subsec_mdl-paired-comparisons` 里符号翻转单元的蒙特卡洛值相比较。然后把净差距固定为 $9$，并改变意见不合的个数：对 $9$ 对 $0$、$17$ 对 $8$、$25$ 对 $16$ 与 $55$ 对 $46$ 计算 $p$。决定裁决的是差距，还是意见不合的个数？
    1. 用两个模型共享的一个种子效应来建模逐种子准确率：对种子 $s$，准确率为 $0.850+u_s+e_{A,s}$ 与 $0.858+u_s+e_{B,s}$，其中 $u_s\sim\mathcal N(0,0.01^2)$，并且 $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ 独立。把逐种子差上的符号翻转检验实现为一个精确检验：用 $k$ 个种子，枚举全部 $2^k$ 种符号模式，而不是抽取随机的。在 $1{,}000$ 次、$10$ 个种子的实验上，把它的功效与未配对置换检验 `perm_p` 的功效相比较。
    1. 用 $5$ 个种子重复。精确符号翻转检验能返回的最小双侧 $p$ 值是多少，它在 $\alpha=0.05$ 下意味着什么？一个抽取 $999$ 种随机符号模式的蒙特卡洛版本，正如 `perm_p` 抽取随机打乱那样，在这些实验的百分之几里拒绝。为什么？
   :exlabel:`ex_mdl-statistics-paired-comparisons`

1. **中位数的标准误。** ● 设 $x_1,\ldots,x_n$ 独立同分布，累积分布函数为 $F$，中位数为 $m$，并且中位数处密度 $f(m)>0$。样本中位数 $\hat m$ 至多为 $m+t$，恰好当至少一半观测至多为 $m+t$。
    1. 经验累积分布函数 $\hat F_n(m+t)$ 的均值为 $F(m+t)$、方差为 $F(m+t)\bigl(1-F(m+t)\bigr)/n$。用中心极限定理证明，对小的 $t$ 有 $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$，并得出 $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$。把因子 $1/f(m)$ 与 :eqref:`eq_mdl-delta-method` 里的斜率 $g'$ 联系起来。
    1. 对均值为 $1$ 的指数分布、在 $n=200$ 处求该近似的值，并把它与你运行正文对中位数的自助法所打印的自助法标准误相比较。把该单元重跑几次：打印值在大约 $0.05$ 与 $0.11$ 之间移动。为什么中位数标准误的自助法估计从一个数据集到另一个数据集变化这么大，而均值标准误的自助法估计却不这样？
    1. 对高斯数据与拉普拉斯（Laplace）数据，计算大 $n$ 时的比率 $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$。对重尾数据，你会选择哪一个位置估计量？

   *（b）的提示：* 一次重抽样的中位数是 $\hat m$ 附近少数几个观测值之一，而这些值的间距是随机的。
   :exlabel:`ex_mdl-statistics-median-se`

1. [code] **网格对蒙特卡洛。** ●
   :numref:`subsec_mdl-monte-carlo` 比较指数：在 $d$ 维里用 $N$ 次求值，二阶网格的误差为 $N^{-2/d}$ 阶，蒙特卡洛为 $N^{-1/2}$ 阶。在 $[0,1]^d$ 上对 $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ 检验这一比较，由 Fubini 乘积法则，其积分为 $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$
   （:numref:`sec_mdl-integral_calculus`）。
    1. 在 $m^d$ 个立方体的完整网格上实现中点法则，并在 $N=m^d$ 个均匀样本上实现蒙特卡洛平均 :eqref:`eq_mdl-monte-carlo`。对 $d\in\{1,2,4,5,6\}$ 以及直到大约 $10^6$ 的 $N$，在对数–对数轴上把相对误差对 $N$ 画出，对蒙特卡洛使用 $20$ 次重复上的均方根误差。斜率是否匹配预言的指数？
    1. 在 $d=4$，指数打平。那里哪一种方法更准确？每一个速率前面的常数由什么设定，每一个常数如何随 $d$ 变化？
    1. 两种误差都可以预言。$f$ 的中点和是一维中点和的乘积。由 :eqref:`eq_mdl-mc-variance`，蒙特卡洛的均方根误差是 $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$，其中 $\mathbf U$ 在 $[0,1]^d$ 上均匀，而乘积法则把 $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$ 分解成一维积分。对 $d\in\{4,5,6\}$、在 $N\approx 10^5$ 处计算两个预言的相对误差，并与你的测量相比较。在哪个 $d$ 两种方法打平？在那个 $d$ 处，$20$ 次重复能多可靠地裁定这场比较？
   :exlabel:`ex_mdl-integral-calculus-grids-monte-carlo`

1. [code] **成簇的测试集。** ● 评估集常常由相关条目的簇（cluster）组成，例如关于同一篇文章的若干道题，于是独立同分布自助法会低估标准误
   :cite:`Miller.2024`。一个测试集有 $G$ 个簇，每个簇 $m$ 个条目，其期望准确率为 $\theta$，同一簇里两个条目的正确性指示变量相关系数为 $\rho$，不同簇里的条目独立。
    1. 证明 $m$ 个共同方差为 $v$、两两相关为 $\rho$ 的变量的平均，方差为 $v\bigl(1+(m-1)\rho\bigr)/m$，并得出测试集上的准确率 $\hat\theta$ 的方差为
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. 模拟 $G=100$ 与 $m=20$，为每个簇抽取一个簇准确率 $\theta_g\sim\mathrm{Beta}(6.3,2.7)$，并在给定 $\theta_g$ 下抽取条件独立（conditionally independent）的条目。这些选择给出 $\theta=0.7$ 与 $\rho=1/(6.3+2.7+1)=0.1$。在 $300$ 个测试集上，把 $\hat\theta$ 的标准差与平均的独立同分布自助法标准误相比较——后者像正文对准确率的自助法那样重抽样条目——并与平均的簇自助法标准误相比较——后者重抽样整个簇——每一次都用 $R=1{,}000$ 个重抽样。独立同分布自助法把标准误低估了多少倍？把该因子与（a）的预言相比较。
   :exlabel:`ex_mdl-statistics-clustered`

1. [code] **Stein 悖论。** ●● 观测 $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$，并用其风险（risk） $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$ 度量一个估计量，即把平方换成平方范数（norm）的均方误差。估计量 $\mathbf x$ 对每一个 $\boldsymbol\theta$ 的风险为 $d$。:citet:`James.Stein.1961` 表明，对 $d\ge3$，估计量
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   对每一个 $\boldsymbol\theta$ 都有更小的风险。
    1. 证明 Stein 引理 :cite:`Stein.1981`：若 $z\sim\mathcal N(\theta,1)$，并且 $h$ 可微且 $\mathbb{E}|h'(z)|<\infty$，则 $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$。分部积分。
    1. 对一个估计量 $\mathbf x+\mathbf g(\mathbf x)$，其中 $\mathbf g$ 弱可微（这里：在原点之外可微，且 $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$），证明它的风险是
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       用这个恒等式证明 $\hat{\boldsymbol\theta}_{\textrm{JS}}$ 的风险为 $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$。论证在哪里需要 $d\ge3$？
    1. 对 $d=10$ 与 $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$，模拟 $\mathbf x$、$\hat{\boldsymbol\theta}_{\textrm{JS}}$ 以及正部估计量（positive-part estimator） $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ 的风险，并把它们对 $\|\boldsymbol\theta\|$ 画出。
    1. 写出 $d$ 维里 $c\,\mathbf x$ 的最优因子 $c^\star$，即正文 $c^\star$ 的类似物。数据的哪一个函数替换了 $\hat{\boldsymbol\theta}_{\textrm{JS}}$ 里的未知量，为什么这个替代随 $d$ 增大而变得准确？与练习 :exref:`ex_mdl-statistics-shrinking-mean`c 相比较。
   :exlabel:`ex_mdl-statistics-stein`

1. [extended] **窥视一次正在进行的检验。** ●● 一次 A/B 检验，或训练期间的一次评估，常常在数据到来时被注视，并在结果看起来显著时立刻停止
   :cite:`Johari.Koomen.Pekelis.ea.2017`。设 $x_1,x_2,\ldots$ 独立同分布 $\mathcal N(\mu,1)$，设 $H_0\!:\mu=0$，并设 $S_n=\sum_{i\le n}x_i$。时刻 $n$ 的 $z$ 检验在 $|S_n|/\sqrt n\ge1.96$ 时拒绝。
    1. 在 $H_0$ 下模拟 $4{,}000$ 次长度为 $N=10{,}000$ 的运行。对 $K\in\{1,2,5,10,100,1000,10000\}$，估计 $K$ 次等间隔查看里至少有一次拒绝的概率。重对数律（law of the iterated logarithm）意味着，若监测无限继续，这个概率趋于一。在你的表里它增长得多快？
    1. 给 $\mu$ 放上先验 $\mathcal N(0,\tau^2)$，并定义混合似然比（mixture likelihood ratio）
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       证明 $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$，并且在 $H_0$ 下它是一个鞅（martingale）：
       $\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$。
    1. Ville 不等式（我们把它当作可信的）陈述，一个非负鞅且 $\Lambda_0=1$ 满足 $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$。得出结论：在第一个满足 $\Lambda_n\ge1/\alpha$ 的 $n$ 处拒绝，无论数据被检查多少次，第一类错误至多为 $\alpha$。导出 $|S_n|$ 的拒绝边界，并把它在 $n$ 上的增长与固定边界 $1.96\sqrt n$ 的增长相比较。
    1. 对 $\tau^2\in\{0.01,0.1,1\}$，用模拟检查序贯检验（sequential test）的第一类错误。然后令 $\mu=0.2$，并把其 $n$ 由 :eqref:`eq_mdl-power-sample-size` 对功效 $0.8$ 得出的固定样本 $z$ 检验作为参照。对 $\tau^2$ 的三个取值中的每一个，报告序贯检验到那个 $n$ 的功效、它的中位停时（stopping time），以及它到 $N$ 的功效。$\tau^2$ 的选择如何影响这些数？一个在每一次查看都有效的检验放弃了什么，又获得了什么？
   :exlabel:`ex_mdl-statistics-peeking`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/419)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1102)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1103)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1103)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.5]{.kicker}

点估计（point estimation）、假设检验、置信区间与自助法（Point Estimation, Hypothesis Testing, Confidence Intervals, and the Bootstrap）<br>**抽样分布 · 偏差–方差三角形 · 蒙特卡洛 · 置换检验与 $z$ 检验 · 统计功效 · 置信区间 · 自助法**
:::
:::

::: {.slide title="921/1,000 真的比 912/1,000 更好吗？（Is 921/1,000 Truly Better Than 912/1,000?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **那份 $1{,}000$ 道题的测试集：** 分类器 A 得 $912/1000$（$91.2\%$），分类器 B 得 $921/1000$（$92.1\%$），单模型标准误 $\mathrm{se} \approx 0.90\%$。
- **未配对与配对比较：** 当作两份独立测试集时，$+0.9\%$ 的差距埋在 $\mathrm{se} = 1.24\%$ 之内；在*同一*批题上配对会抵消共享的题目难度，而对一对在 $4\%$ 的题上意见不合的 $90\%$ 对 $91\%$，它把所需标注大约削减 $9\times$。
:::

::: {.col .fig .big}
@fig:ch36-prob-paired-vs-unpaired
:::
:::
:::

::: {.slide title="估计量及其抽样分布（Estimators and Their Sampling Distribution）"}
[跨假想数据集的起伏]{.kicker}

一个**估计量** $\hat{\theta}_n = T(x_1, \dots, x_n)$ 是任何把样本量为 $n$ 的随机样本映到一个参数估计的规则。它在整个数据集的重复抽取上的分布，就是它的**抽样分布**：

- **作为样本比例的测试准确率：** 令 $x_i \in \{0, 1\}$ 指示第 $i$ 道题是否答对（$x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(\theta)$）。样本准确率 $\hat{\theta}_n = \frac{1}{n}\sum_{i=1}^n x_i$ 有精确的矩（moment）：
  $$\mathbb{E}[\hat{\theta}_n] = \theta, \qquad \mathrm{Var}(\hat{\theta}_n) = \frac{\theta(1 - \theta)}{n}, \qquad \mathrm{se}(\hat{\theta}_n) = \sqrt{\frac{\theta(1 - \theta)}{n}}$$
- 在真实准确率 $\theta = 0.912$ 下，模拟 $10{,}000$ 个大小为 $n = 1{,}000$ 的独立测试集：

@!statistics-estimator-metrics

::: {.d2l-note}
**频率派（frequentist）统计学的基本心智模型：** 我们实际只观测到*一个*测试集，但我们通过分析我们的规则如何在那 $10{,}000$ 个我们没有抽到的假想测试集上散开，来评估它的可信程度。
:::
:::

::: {.slide title="偏差与标准误：偏移对散布（Bias and Standard Error: Offset vs. Scatter）"}
[估计误差的两种截然不同的模式]{.kicker}

::: {.cols .vc}
::: {.col}
- **偏差（中心相对 $\theta$ 的系统偏移）：**
  $$\mathrm{Bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta \quad (\text{unbiased if } \mathrm{Bias} = 0\ \forall\theta)$$
- **方差与标准误（围绕 $\mathbb{E}[\hat{\theta}_n]$ 的宽度）：**
  $$\mathrm{Var}(\hat{\theta}_n) = \mathbb{E}\Bigl[\bigl(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\bigr)^2\Bigr], \quad \mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}(\hat{\theta}_n)}$$
- **基准（来自 $\mathcal{N}(1, 16)$ 的 $n = 30$ 次抽取）：**
  - 样本均值 $\bar{x}$：$\mathrm{Bias} = 0$，$\mathrm{se} = 4/\sqrt{30} \approx 0.73$。
  - 收缩均值 $0.65\,\bar{x}$：$\mathrm{Bias} = -0.35$，$\mathrm{se} = 0.65(0.73) \approx 0.47$。
:::

::: {.col .fig}
@fig:mdl-prob-sampling-distribution
:::
:::
:::

::: {.slide title="为什么除以 n 会低估方差（Why Dividing by n Underestimates Variance）"}
[Bessel 的 $n − 1$ 校正与自由度]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\!\left[\sum_{i=1}^n (x_i - \bar{x})^2\right] = n\sigma^2 - n\,\mathrm{Var}(\bar{x}) = (n - 1)\sigma^2$$

- **为什么 $\bar{x}$ 缩小残差（residual）：** 样本均值 $\bar{x}$ 使手头样本的 $\sum_i (x_i - c)^2$ 最小，从而使 $\sum_i (x_i - \bar{x})^2$ 恰好比 $\sum_i (x_i - \mu)^2$ 小 $n(\bar{x} - \mu)^2$。
- **Bessel 校正（`ddof=1`）：** 除以 $n - 1$ 个自由度，使 $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ 无偏（$\mathbb{E}[s^2] = \sigma^2$）。
:::

::: {.col .fig}
@fig:ch36-prob-bessel-dof
:::
:::
:::

::: {.slide title="作为 Pythagoras 的偏差–方差分解（The Bias–Variance Decomposition as Pythagoras）"}
[正交误差分解]{.kicker}

::: {.cols .vc}
::: {.col}
- **均方误差（MSE）** 度量到真相 $\theta$ 的总平方距离：
  $$\mathrm{MSE}(\hat{\theta}_n) = \mathbb{E}\bigl[(\hat{\theta}_n - \theta)^2\bigr] = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$$
- **证明与几何：** 令 $m = \mathbb{E}[\hat{\theta}_n]$，并把 $\hat{\theta}_n - \theta = (\hat{\theta}_n - m) + (m - \theta)$ 拆开。在内积 $\langle U, V \rangle = \mathbb{E}[UV]$ 下，零均值起伏 $\hat{\theta}_n - m$ 与常数偏差 $m - \theta$ 正交：
  $$\mathbb{E}\bigl[(\hat{\theta}_n - m)(m - \theta)\bigr] = (m - \theta)\,\underbrace{\mathbb{E}[\hat{\theta}_n - m]}_{0} = 0$$
- **Pythagoras 斜边：** $\sqrt{\mathrm{MSE}} = \sqrt{\mathrm{Bias}^2 + \mathrm{se}^2}$（$0.65\bar{x}$ 的斜边为 $0.59 < 0.73$）。
:::

::: {.col .fig}
![](../img/mdl-prob-stat-mse-triangle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经验排序：有偏收缩胜过无偏（Empirical Ranking: Biased Shrinkage Beats Unbiased）"}
[无偏并不等于准确]{.kicker}

在来自 $\mathcal{N}(1, 16)$ 的 $n = 30$ 次抽取的 $10{,}000$ 个数据集上，比较样本均值 $\bar{x}$、收缩均值 $0.65\,\bar{x}$ 与样本中位数：

@!statistics-verify-decomposition

::: {.d2l-note .rule}
**中位数相对均值的有效性：** 对高斯数据，样本中位数由对称性是无偏的，但它的渐近方差是 $\frac{\pi}{2}\frac{\sigma^2}{n} \approx 1.57\frac{\sigma^2}{n}$（在 $n=30$ 时 $0.80$ 对 $0.53$），从而其有效性为 $2/\pi \approx 64\%$。
:::
:::

::: {.slide title="最优收缩与偏差–方差权衡（Optimal Shrinkage and the Bias–Variance Trade-Off）"}
[微型正则化]{.kicker}

::: {.cols .vc}
::: {.col}
- 对收缩估计量 $c\,\bar{x}$（$0 < c < 1$），均方误差是 $c$ 上两条抛物线之和：
  $$\mathrm{MSE}(c) = (1 - c)^2\theta^2 + c^2\frac{\sigma^2}{n}$$
- 令 $\frac{d}{dc}\mathrm{MSE}(c) = 0$ 得到最优收缩：
  $$c^\star = \frac{\theta^2}{\theta^2 + \sigma^2/n} < 1, \quad \mathrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2 + \sigma^2/n} < \frac{\sigma^2}{n}$$
- **陷阱：** $c^\star$ 依赖于未知的 $\theta$（在 $\theta=1$ 时，$c^\star \approx 0.65$ 给出 $\mathrm{MSE} = 0.35$；若 $\theta=10$，$c=0.65$ 给出 $\mathrm{MSE} = 12.5 \gg 0.53$）。在 $d \ge 3$ 维，由数据驱动的 **James–Stein 收缩** $\left(1 - \frac{d-2}{\|\mathbf{x}\|^2}\right)\mathbf{x}$ 对 $\boldsymbol{\theta}$ 的*每一个*取值都胜过 $\mathbf{x}$。
:::

::: {.col .fig}
@fig:mdl-prob-bias-variance-u-curve
:::
:::
:::

::: {.slide title="相合性与弱大数定律（Consistency and the Weak Law of Large Numbers）"}
[当 $n \to \infty$ 时的渐近收敛]{.kicker}

估计量 $\hat{\theta}_n$ 是**相合**的（$\hat{\theta}_n \xrightarrow{P} \theta$），如果对每一个容差 $\varepsilon > 0$，当 $n \to \infty$ 时 $P(|\hat{\theta}_n - \theta| > \varepsilon) \to 0$。把马尔可夫不等式用于 $(\hat{\theta}_n - \theta)^2 > \varepsilon^2$，把相合性直接与均方误差联系起来：

$$P\bigl(|\hat{\theta}_n - \theta| > \varepsilon\bigr) \le \frac{\mathrm{MSE}(\hat{\theta}_n)}{\varepsilon^2} = \frac{\mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)}{\varepsilon^2}$$

- **相合性的充分条件：** 若当 $n \to \infty$ 时 $\mathrm{Bias}(\hat{\theta}_n) \to 0$ 且 $\mathrm{Var}(\hat{\theta}_n) \to 0$，则 $\hat{\theta}_n \xrightarrow{P} \theta$。
  - *尽管有限 $n$ 偏差仍相合：* 插入方差 $s_0^2 = \frac{n-1}{n}s^2$ 的偏差 $-\sigma^2/n \to 0$，方差 $O(1/n) \to 0$。
  - *尽管零偏差仍不相合：* 第一个观测 $\hat{\theta}_n = x_1$ 有 $\mathrm{Bias} = 0$，但 $\mathrm{Var} = \sigma^2 \not\to 0$。
- **命题（弱大数定律）：** 对独立同分布的 $x_1, \dots, x_n$，均值为 $\mu$、方差 $\sigma^2 < \infty$，$\bar{x}_n$ 有 $\mathrm{Bias} = 0$ 与 $\mathrm{Var}(\bar{x}_n) = \sigma^2/n$，因此
  $$P\bigl(|\bar{x}_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2} \xrightarrow{n \to \infty} 0 \implies \bar{x}_n \xrightarrow{P} \mu$$
:::

::: {.slide title="蒙特卡洛估计对确定性网格（Monte Carlo Estimation vs. Deterministic Grids）"}
[战胜维数灾难（curse of dimensionality）]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{I}_N = \frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i), \qquad \mathrm{RMSE}(\hat{I}_N) = \frac{\sigma}{\sqrt{N}} = O\bigl(N^{-1/2}\bigr)$$

- **网格上的维数灾难：** $N = \epsilon^{-d}$ 个点的二阶中点网格误差为 $O(\epsilon^2) = O(N^{-2/d})$，在高维里崩塌。
- **与维数无关的蒙特卡洛：** 平均 $N$ 次独立同分布抽取，在*每一个*维数 $d$ 都以 $\sigma N^{-1/2}$ 收敛，在 $d = 4$ 与中点网格打平，并对所有 $d > 4$ 胜出。
:::

::: {.col .fig}
@fig:ch36-prob-mc-vs-grid
:::
:::
:::

::: {.slide title="蒙特卡洛收敛：单次运行对均方根误差（Monte Carlo Convergence: Single Run vs. RMS Error）"}
[$\sigma / \sqrt{n}$ 的经验验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 $U \sim \mathrm{Unif}(0, 1)$ 估计 $\int_0^1 e^{-x^2}\,dx = \mathbb{E}[e^{-U^2}] = \frac{\sqrt{\pi}}{2}\mathrm{erf}(1) \approx 0.746824$（$\sigma = \mathrm{sd}(e^{-U^2}) \approx 0.201$）：
  - $n = 10^2$：$\sigma/\sqrt{n} \approx 2.0 \times 10^{-2}$
  - $n = 10^4$：$\sigma/\sqrt{n} \approx 2.0 \times 10^{-3}$
- **单次运行对集合均方根：** 一条单独的运行平均会游荡，并每当其误差穿过零时急剧下探，而 $200$ 次独立运行上的均方根误差则锁定到斜率为 $-1/2$ 的理论 $\sigma/\sqrt{n}$ 线，跨越四个数量级。
:::

::: {.col .fig}
@!mdl-integral-calculus-monte-carlo-estimation-1
:::
:::
:::

::: {.slide title="假设检验：原假设分布与 p 值（Hypothesis Testing: Null Distribution & p-Values）"}
[跨随机种子比较模型]{.kicker}

假设我们在各 $k = 20$ 个随机种子上训练模型 A 与模型 B（种子标准差 $\sigma = 1.0\%$，真实改进 $\mu_B - \mu_A = +0.8\%$）。我们能从那 $40$ 个数看出模型 B 更好吗？

::: {.cols .vc}
::: {.col}
- **原假设（$H_0$）：** 两组准确率来自同一分布（$\mu_A = \mu_B$）。
- **备择假设（$H_A$）：** 分布不同（$\mu_A \ne \mu_B$）。
- **置换检验（Fisher, 1935）：** 在 $H_0$ 下，组标签 `"A"` 与 `"B"` 毫无意义。把全部 $40$ 个分数汇合，在 $R$ 次置换里把它们打乱成两个大小为 $20$ 的组，并计算双侧 **$p$ 值**：
  $$p = \frac{1 + \#\bigl\{r : |\text{gap}_r| \ge |\text{gap}_{\text{obs}}|\bigr\}}{R + 1}$$
:::

::: {.col .fig}
@!mdl-statistics-the-permutation-test-2
:::
:::
:::

::: {.slide title="代码里的向量化置换检验（Vectorized Permutation Testing in Code）"}
[与分布无关的模型比较]{.kicker}

向量化汇合准确率的 $R$ 次随机重新标注，并检验每个模型 $k = 20$ 个种子：

@mdl-statistics-the-permutation-test-1

@!statistics-permutation-test

::: {.d2l-note}
**为什么分子与分母里的 $+1$ 要紧：** 把观测到的标注当作 $H_0$ 下 $R + 1$ 个可交换次序之一，保证观测差距的秩在 $\{1, \dots, R+1\}$ 上均匀，从而保证 $P_{H_0}(p \le \alpha) \le \alpha$。
:::
:::

::: {.slide title="参数化 $z$ 检验与拒绝域（The Parametric z-Test and Rejection Regions）"}
[闭式假设检验]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ 且 $\sigma$ 已知，检验 $H_0 : \mu = 0$ 使用标准化统计量：
  $$T = \frac{\bar{x}}{\sigma / \sqrt{n}} = \frac{\sqrt{n}\,\bar{x}}{\sigma} \;\underset{H_0}{\sim}\; \mathcal{N}(0, 1)$$
- **双侧 $p$ 值与临界阈值：**
  $$p = 2\bigl(1 - \Phi(|T|)\bigr) \le \alpha \iff |T| \ge z_{1 - \alpha/2}$$
  在 $\alpha = 0.05$ 时，$z_{0.975} \approx 1.96$：每当 $\bar{x}$ 落到离 $0$ 超过 $1.96$ 个标准误处，我们就拒绝 $H_0$。
- **双样本种子比较：** $T = \frac{\bar{x}_B - \bar{x}_A}{\sigma\sqrt{2/k}}$ 有 $\mathrm{se} = 0.01\sqrt{2/20} \approx 0.00316$（$+0.008$ 是 $2.53\,\mathrm{se}$）。
:::

::: {.col .fig}
@fig:mdl-prob-significance
:::
:::
:::

::: {.slide title="第一类错误、第二类错误与统计功效（Type I Error, Type II Error, and Statistical Power）"}
[一次实验的 $2\times 2$ 决策矩阵]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一类错误（假阳性，比率 $\alpha$）：** 当 $H_0$ 为真时拒绝 $H_0$（声称一次虚假的改进）。
- **第二类错误（假阴性，比率 $\beta$）：** 当 $H_A$ 为真时未能拒绝 $H_0$（错过一次真实增益）。
- **统计功效（$1 - \beta$）：** 检出大小为 $\delta$ 的真实效应的概率：
  $$1 - \beta = P(\text{reject } H_0 \mid H_A \text{ true})$$
- **要避免的两种经典 $p$ 值谬误：**
  1. $p$ 是 $P(\text{data this extreme} \mid H_0)$，**而不是** $P(H_0 \mid \text{data})$。
  2. $p > 0.05$ **并不能**证明 $H_0$ 为真：一次功效不足的检验（$k = 5$ 个种子）例行地错过真实增益。
:::

::: {.col .fig}
@fig:mdl-prob-type-i-ii-matrix
:::
:::
:::

::: {.slide title="为什么 p 值在原假设下均匀（Why p-Values Are Uniform Under the Null）"}
[假阳性率的精确校准（calibration）]{.kicker}

**命题：** 若 $T$ 在 $H_0$ 下有连续的累积分布函数 $F$，则单侧 $p$ 值 $p = 1 - F(T)$ 与双侧 $p$ 值 $p = 2\min\{F(T), 1 - F(T)\}$ 在 $H_0$ 下都服从 $\mathrm{Unif}(0, 1)$，因此 $P_{H_0}(p \le \alpha) = \alpha$。

- **证明：** 由逆变换采样（inverse-transform sampling）的逆命题，$U = F(T)$ 满足 $P(U \le u) = P(T \le F^{-1}(u)) = F(F^{-1}(u)) = u$，因此 $U \sim \mathrm{Unif}(0, 1)$。于是 $P(2\min\{U, 1-U\} \le \alpha) = P(U \le \alpha/2) + P(U \ge 1 - \alpha/2) = \alpha/2 + \alpha/2 = \alpha$。 $\blacksquare$

@!mdl-statistics-two-kinds-of-error-and-power-1
:::

::: {.slide title="功效分析与样本量规划（Power Analysis and Sample-Size Planning）"}
[为什么 $5$ 个种子错过真实增益，以及 $1/\delta^2$ 缩放律]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $H_A$ 下，标准化效应 $\delta = |\mu|/\sigma$，$T \sim \mathcal{N}(\delta\sqrt{n}, 1)$ 在 $T \ge z_{1-\alpha/2}$ 时拒绝，给出功效：
  $$1 - \beta \approx \Phi\bigl(\delta\sqrt{n} - z_{1-\alpha/2}\bigr)$$
- **达到目标功效 $1 - \beta$ 的样本量（$\alpha = 0.05$，功效 $0.80$ $\implies$ $z_{0.975} + z_{0.80} = 1.96 + 0.842 = 2.802$）：**
  $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} \approx \frac{7.85}{\delta^2}$$
  （对双样本检验，每组加倍到 $k \approx \frac{15.7}{\delta^2}$）。
- 在 $\delta = 0.8$，$80\%$ 功效需要每个模型 $k = 25$ 个种子（$k = 20$ 给出 $72\%$ 功效；$k = 5$ 只给出 $24\%$）。
:::

::: {.col .fig}
@fig:mdl-prob-power
:::
:::
:::

::: {.slide title="配对比较：剥掉共享噪声（Paired Comparisons: Stripping Out Shared Noise）"}
[为什么竞争模型必须共享同一测试集]{.kicker}

在*同一* $1{,}000$ 道题上评估分类器 A（$912/1000$）与分类器 B（$921/1000$），让我们能够分析逐题差 $d_i = x_{B,i} - x_{A,i} \in \{-1, 0, +1\}$。当 $959$ 次一致有 $d_i = 0$、只有 $41$ 道题意见不合（B 为 $25$，A 为 $16$）时，**符号翻转置换检验**翻转那 $41$ 次意见不合上的符号：

@!mdl-statistics-paired-comparisons

- **巨大的样本量节省（标注少 $9\times$）：** 因为 $\mathrm{Var}(X_B - X_A) = \mathrm{Var}(X_B) + \mathrm{Var}(X_A) - 2\,\mathrm{Cov}(X_B, X_A)$，共享题目上的正相关大幅削减噪声。当模型在 $4\%$ 的题上意见不合（$\mathrm{Var}(d_i) \approx 0.0399$）时，检出 $91\%$ 对 $90\%$ 的准确率需要 **$n \approx 3{,}100$ 道配对题**，对比 **每个模型 $13{,}500$ 道未配对题**（合计 $27{,}000$）。
:::

::: {.slide title="多重检验、p 值操纵与 Bonferroni（Multiple Testing, p-Hacking, and Bonferroni）"}
[在超参数扫掠里控制虚假发现]{.kicker}

::: {.cols .vc}
::: {.col}
- **假阳性膨胀：** 在 $\alpha = 0.05$ 下检验 $m = 20$ 个原假设模型，以概率 $1 - 0.95^{20} \approx \mathbf{64.2\%}$ 产生至少一次虚假发现。
- **Bonferroni 校正（$\alpha/m$）：** 只在 $p_j \le \alpha/m$ 时拒绝，经由联合界保证族错误率（family-wise error rate, FWER） $\mathrm{FWER} \le m(\alpha/m) = \alpha$，即便检验相关也成立。
- **Benjamini–Hochberg（错误发现率 FDR $\le \alpha$）：** 把 $p_{(1)} \le \dots \le p_{(m)}$ 排序，并找出满足 $p_{(k)} \le \frac{k}{m}\alpha$ 的最大 $k$，在大规模扫掠（$m \gg 100$）里保全功效。
:::

::: {.col .fig .big}
@fig:ch36-prob-bonferroni-fdr
:::
:::
:::

::: {.slide title="置信区间：手续命中率对真相（Confidence Intervals: Procedure Hit Rate vs. Truth）"}
[频率派覆盖保证]{.kicker}

::: {.cols .vc}
::: {.col}
- 一个 **$1 - \alpha$ 置信区间**是一个随机区间 $C_n = [L(x_{1:n}), U(x_{1:n})]$，其构造手续以至少 $1 - \alpha$ 的概率困住固定参数 $\theta$：
  $$P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \text{for every } \theta$$
- **随机性住在哪里：** $\theta$ 是固定的；区间 $C_n$ 从一个样本到下一个会移动。在 $100$ 次独立实验里，$\sim 95$ 个区间覆盖 $\theta$，$\sim 5$ 个错过。
- **置信对可信（$9/13$ 硬币）：**
  - *频率派 $95\%$ Wald 置信区间 $(0.44, 0.94)$：* 手续瞄准在重复实验上对固定 $\theta$ 的 $95\%$ 覆盖，但只在渐近意义上：用 $13$ 次投掷，它在 $\theta = 1/2$ 处大约 $91\%$ 的时间覆盖。
  - *贝叶斯 $95\%$ 可信区间 $(0.42, 0.87)$：* 在 $\mathrm{Beta}(1,1)$ 先验下，$P(\theta \in (0.42, 0.87) \mid x=9) = 0.95$。
:::

::: {.col .fig}
@fig:mdl-prob-coverage
:::
:::
:::

::: {.slide title="高斯、Student-t 与 Wald 置信区间（Gaussian, Student-t, and Wald Confidence Intervals）"}
[反演抽样分布]{.kicker}

翻转概率陈述 $|\bar{x} - \mu| \le h \iff \mu \in [\bar{x} - h, \bar{x} + h]$，得到置信区间：

- **已知 $\sigma$ 对估计的 $s$：** 已知 $\sigma$ 时，$h = z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$（$95\%$ 时为 $1.96\frac{\sigma}{\sqrt{n}}$）。用样本标准差 $s$ 替换 $\sigma$ 引入额外的分母噪声，因此 $(\bar{x} - \mu)/(s/\sqrt{n}) \sim t_{n-1}$ 需要尾部更重的 **Student-$t$ 分位数** $t_{n-1, 0.975}$（$n=2$ 时 $12.71$；$n=5$ 时 $2.776$；$1.984$ 在 $n=100 \to 1.96$）。
- **准确率的 Wald 区间（$\hat{\theta} \pm 1.96\sqrt{\hat{\theta}(1-\hat{\theta})/n}$）** 以及 $n = 100$ 时跨 $1{,}000$ 次试验的经验覆盖：

@!statistics-confidence-interval

@!mdl-statistics-a-gaussian-example-1
:::

::: {.slide title="检验–区间对偶与 delta 方法（Test–Interval Duality and the Delta Method）"}
[反演检验，并把误差条传播过函数]{.kicker}

::: {.cols}
::: {.col}
**1. 检验与置信集的对偶**

- 对 $H_0 : \mu = \mu_0$ 的双侧水平为 $\alpha$ 的检验，未能拒绝 $H_0$ 当且仅当 $|\bar{x} - \mu_0| \le 1.96\frac{\sigma}{\sqrt{n}} \iff \mu_0 \in [\bar{x} - h, \bar{x} + h]$。
- **普适反演定理：** 对 $H_0 : \theta = \theta_0$ 的*任何*水平为 $\alpha$ 的检验，收集全部未被拒绝的参数值
  $$C_n = \bigl\{\theta_0 : \text{test of } H_0:\theta=\theta_0 \text{ does not reject}\bigr\}$$
  自动形成一个精确的 $1 - \alpha$ 置信集。
- **修复边界溢出（$29/30$ 正确）：** Wald 区间 $(0.90, 1.03)$ 溢出过 $1.0$，而反演精确二项检验则保留 $(0.83, 0.999) \subset [0, 1]$。
:::

::: {.col}
**2. 光滑函数 $g(\hat{\theta})$ 的 delta 方法**

- $\hat{\theta}$ 里的不确定性如何传播到 $g(\hat{\theta})$（例如对数几率）？线性化 $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ 用局部斜率重新缩放标准误：
  $$\mathrm{se}\bigl(g(\hat{\theta})\bigr) \approx \bigl|g'(\hat{\theta})\bigr|\,\mathrm{se}(\hat{\theta})$$
  （或对向量，$\mathrm{Var}(g(\hat{\boldsymbol{\theta}})) \approx \nabla g^\top \boldsymbol{\Sigma}\nabla g$）。
- **$\hat{\theta} = 0.90$ 的对数几率（$n = 1{,}000$，$\mathrm{se} = 0.0095$）：**
  由于 $g(\theta) = \log\frac{\theta}{1-\theta}$ 的导数为 $g'(0.9) = \frac{1}{0.9 \times 0.1} \approx 11.11$，$\mathrm{se}(\text{log-odds}) \approx 11.11 \times 0.0095 \approx \mathbf{0.105}$。
:::
:::
:::

::: {.slide title="非参数自助法：插入重抽样（The Non-Parametric Bootstrap: Plug-In Resampling）"}
[没有闭式公式处的误差条]{.kicker}

::: {.cols .vc}
::: {.col}
- **Efron 的插入原则（1979）：** 用经验分布 $\hat{F}_n$（在每个观测点 $x_i$ 上质量 $1/n$）替换未知的真实分布 $F$。
- **三步算法：**
  1. 从 $\{x_1, \dots, x_n\}$ **有放回**地抽取 $n$ 个点。
  2. 在重抽样 $r$ 上重新计算统计量 $\hat{\theta}^*_r$。
  3. 重复 $R$ 次；用 $\mathrm{sd}(\hat{\theta}^*_{1:R})$ 作为 $\mathrm{se}(\hat{\theta})$，并用 $2.5\%$ 与 $97.5\%$ 分位数作为 $95\%$ 百分位置信区间。
- 当观测独立同分布且泛函（functional）光滑时，对复杂指标（中位数、AUC、F1、BLEU）自动有效。
:::

::: {.col .fig}
@fig:mdl-prob-bootstrap
:::
:::
:::

::: {.slide title="自助法验证与两种经典失效（Bootstrap Verification and Two Classic Failures）"}
[重抽样何时成功、何时垮掉]{.kicker}

::: {.cols .vc}
::: {.col}
- **在光滑统计量上成功：** 恢复精确的 $0.0090$ 准确率标准误，并在不知道密度 $f(m)$ 的情况下估计 $\mathrm{Exp}(1)$ 中位数标准误（$\approx 0.071$）：

@!statistics-bootstrap-contrast

@!statistics-bootstrap
:::

::: {.col}
- **失效 1：非光滑极端（$U(0, \theta)$ 上 $\hat{\theta} = \max_i x_i$）：** 每一次重抽样都有 $\hat{\theta}^* \le \hat{\theta} < \theta$（置信区间覆盖 $0\%$），并把质量堆在样本最大值处：
  $$P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.632$$
- **失效 2：成簇基准（$G$ 篇文章 $\times$ $m$ 道题，文章内相关 $\rho$）：**
  $$\mathrm{Var}(\hat{\theta}) = \frac{\theta(1 - \theta)}{Gm}\bigl(1 + (m - 1)\rho\bigr)$$
  在 $m = 20, \rho = 0.1$ 时，重抽样单道题把 $\mathrm{se}$ 低估 $\sqrt{2.9} \approx \mathbf{1.7\times}$。**修复：** 对整篇文章做簇自助法。
:::
:::
:::

::: {.slide title="概念检查：Bessel 校正、功效与自助法（Concept Check: Bessel's Correction, Power & Bootstrap）"}
[检查你的理解]{.kicker}

在三个实际的统计设计问题上检验你的理解：

1. **针对目标效应的样本量：** 用 $n \approx 7.85/\delta^2$（$\alpha = 0.05$，$80\%$ 功效），检出标准化效应 $\delta = 0.5$ 需要多少个独立观测？若 $\delta$ 缩小五倍到 $\delta = 0.1$，又需要多少？
2. **成簇基准的误差条：** 一份视觉基准有 $G = 200$ 段视频，每段 $m = 16$ 帧。同一视频内的帧预测相关系数为 $\rho = 0.2$。一个朴素的帧级自助法把真实标准误低估多少倍？
3. **为什么单个样本最大值在 $63.2\%$ 的重抽样里重复：** 在一个含 $n$ 个互异点的样本里，当 $n \to \infty$ 时，某个特定观测 $x_i$ 在一次样本量为 $n$ 的自助法重抽样里*从未*被选中的概率是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在 $\delta = 0.5$，$n \approx 7.85 / 0.25 \approx \mathbf{32}$ 个观测。把 $\delta$ 缩小 $5\times$ 到 $0.1$，需要 $5^2 = 25\times$ 更多数据：$n \approx 7.85 / 0.01 = \mathbf{785}$ 个观测。
2. 方差放大因子是 $1 + (m - 1)\rho = 1 + 15(0.2) = 4.0$，因此朴素的帧级自助法把真实标准误低估 **$\sqrt{4.0} = 2.0\times$**。
3. $n$ 次抽取的每一次都以概率 $1 - 1/n$ 错过 $x_i$，因此全部 $n$ 次抽取都错过 $x_i$ 的概率为 **$(1 - 1/n)^n \to e^{-1} \approx 36.8\%$**（意味着每次重抽样大约包含原始互异点的 $\approx 63.2\%$）。
:::
:::

::: {.slide title="小结：统计估计与检验（Summary: Statistical Estimation and Testing）"}
[要点]{.kicker}

| 统计工具 | 数学公式 / 规则 | §{sec_mdl-statistics} 里的基准值 | 深度学习工程角色 |
| :--- | :--- | :--- | :--- |
| **样本比例 $\hat{\theta}_n$** | $\mathbb{E}[\hat{\theta}_n] = \theta$，$\mathrm{se}(\hat{\theta}_n) = \sqrt{\theta(1-\theta)/n}$ | $912/1000 \implies 91.2\% \pm 0.90\%$（$\mathrm{se}$） | 分类测试准确率上的误差条 |
| **无偏方差 $s^2$** | $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$（`ddof=1`） | 除以 $n$ 的偏差为 $-\sigma^2/n$ | 在小 $k$ 时估计种子到种子的方差 |
| **偏差–方差三角形** | $\mathrm{MSE}(\hat{\theta}_n) = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$ | 收缩均值 $0.65\bar{x}$（$0.35$）胜过 $\bar{x}$（$0.53$） | 正则化、收缩与模型复杂度 |
| **蒙特卡洛积分** | $\mathrm{RMSE}(\frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i)) = \sigma / \sqrt{N}$ | 对 $d > 4$ 胜过二阶网格（$N^{-2/d}$） | 高维损失、ELBO 与梯度估计 |
| **置换检验与配对检验** | $p = \frac{1 + \#\{\|\text{gap}_r\| \ge \|\text{gap}_{\text{obs}}\|\}}{R+1}$；$P_{H_0}(p \le \alpha) \le \alpha$ | 配对把 $90\%\text{ vs. }91\%$ 的预算削减 $9\times$ | 在共享测试集 / 种子上比较模型 |
| **功效与样本量** | $1 - \beta \approx \Phi(\delta\sqrt{n} - z_{1-\alpha/2})$；$n \approx 7.85/\delta^2$ | $\delta = 0.8$：$k=25$ 个种子（$80\%$），$k=5$（$24\%$） | 确定消融（ablation）预算与 Bonferroni（$\alpha/m$） |
| **置信区间与自助法** | $P_\theta(C_n \ni \theta) \ge 1-\alpha$；有放回地重抽样 $n$ 个 | $\bar{x} \pm t_{n-1, 0.975}s/\sqrt{n}$；对组做簇重抽样 | 准确率、对数几率与 F1/BLEU 的有效不确定性 |
:::
