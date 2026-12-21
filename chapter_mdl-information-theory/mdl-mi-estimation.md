# 估计互信息（Estimating Mutual Information）
:label:`sec_mdl-mi-estimation`

迄今为止我们算出的每一个互信息（mutual information），都来自闭式（closed form）的联合密度（joint density）。实践中，数据从不附带一份密度。
相反，我们拿到的是一堆成对样本，例如带转写的口语句子，或搜索查询与回答它们的文档；仅凭这些样本，我们想量化一对中的一方能揭示另一方多少信息。
表征学习（representation learning）更进一步：它训练模型（model），使这份共享信息变大，从而把估计本身变成训练（training）目标。

一个熟悉的对比学习（contrastive learning）损失把这一挑战说具体。SimCLR 与 CLIP 这类系统，在同一例子的成对*视图*（view）上训练，
例如一张照片的两次随机裁剪，或一张图像与它的说明文字。给定一个视图，模型学会在一个批量（batch）的候选里认出它的真正搭档，比方说 $128$ 个，
办法是最小化一种称为 InfoNCE 损失的交叉熵（cross-entropy）损失（loss）。论文常常从 $\ln 128 = 4.85$ 里减去这个损失，
并把差值报告为两个视图之间的互信息。然而，无论两个视图实际共享多少信息，这个差值都不能超过 $4.85$ 奈特（nat）：一个每次都挑中正确搭档的模型，
只证明了它能区分 $128$ 个候选。因为我们既用这类量训练模型，又把它们解释为测量，我们需要把真正的测量与下界（lower bound）分开，并把一个界的松弛（slack）
与一个学到的模型的误差分开。

从样本估计互信息，主要有两条路。直接的做法是计数样本，或落在直方图（histogram）的箱里，或落在最近邻（nearest neighbor）区域里；
它对低维变量之间少量的信息有效，对向量则失效。第二条路用一个学到的模型替换未知密度（density），安排得使所得期望（expectation）是 $I(X; Y)$ 的下界，
然后再最大化这个界。有两条结果锚定本节余下部分：任何估计量（estimator）在无分布假设（distribution-free）
时所能保证的根本极限（:numref:`subsec_mdl-mi-distribution-free`），
以及 InfoNCE 损失背后的变分下界（variational lower bound）连同它的对数天花板（:numref:`sec_mdl-infonce`）。

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-mi-estimation-estimating-mutual-information-3}
from scipy.spatial.distance import cdist
from scipy.special import digamma, logsumexp
```

## 一对已知信息的变量（A Pair with Known Information）

要公正地评判一个估计量，我们需要一个基准（benchmark），它的精确互信息我们已经知道。
本节始终使用 :numref:`subsec_mdl-mi-gaussian` 里相关系数为 $\rho$ 的标准二元高斯对，它共享

$$I(X; Y) = -\tfrac{1}{2}\log\left(1 - \rho^2\right)$$

奈特：$\rho = 0.9$ 时为 $0.83$ 奈特，$\rho = 0.99$ 时为 $1.96$ 奈特。本节所有对数都是自然对数。

我们将推导的变分界依赖*点互信息*（pointwise mutual information）（:numref:`subsec_mdl-pmi`），
$\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$，
它度量一对具体的 $(x, y)$ 在联合分布（joint distribution）下比在独立时更可能多少。对我们的标准高斯对，点互信息是一个简单的二次函数：

$$\textrm{pmi}(x, y) = -\tfrac{1}{2}\log(1 - \rho^2) - \frac{x^2 - 2\rho x y + y^2}{2(1 - \rho^2)} + \frac{x^2 + y^2}{2}.$$

由这个定义立刻得到两条恒等式。第一，把 $\textrm{pmi}(x, y)$ 对从联合分布抽出的对取平均，得到 $I(X; Y)$。第二，
把它的指数 $e^{\textrm{pmi}(x, y)}$ 对 $x$ 与 $y$ 的*独立*抽取取平均，得到 $1$，因为
$p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ 积分为 $1$。让我们在样本上核验这两条恒等式。对第二条，
我们把每个 $x$ 与数组里下一个样本的 $y$ 配对，从而打断依赖。我们称这些为*错配对*；每一个都是从 $P_X \otimes P_Y$ 的一次独立抽取，
每当一个界需要独立对时，我们都会重用这个简单技巧。

```{.python .input #mdl-mi-estimation-estimating-mutual-information-2}
def gauss_pair(rng, rho, n):
    """Samples of the standard Gaussian pair; n is a count or a shape."""
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return x, y

def mi_gauss(rho):
    """I(X;Y) of the pair, in nats."""
    return -0.5 * np.log(1 - rho**2)

def pmi_gauss(x, y, rho):
    """Pointwise mutual information pmi(x, y) of the pair, in nats."""
    c = 1 - rho**2
    return (-0.5 * np.log(c) - (x**2 - 2 * rho * x * y + y**2) / (2 * c)
            + (x**2 + y**2) / 2)

rng = np.random.default_rng()
x, y = gauss_pair(rng, 0.9, 200_000)
print(f'I(X;Y) = {mi_gauss(0.9):.3f} nats, mean pmi over pairs = '
      f'{pmi_gauss(x, y, 0.9).mean():.3f}')
print(f'mean exp(pmi) over independent pairs = '
      f'{np.exp(pmi_gauss(x, np.roll(y, 1), 0.9)).mean():.3f}')
```

两个样本平均都与它们的理论值相符到大约 $0.01$ 以内。本节每一个变分界都建立在这两条恒等式上，而几乎全部统计麻烦都来自第二条。在
$\rho = 0.9$ 时，$e^{\textrm{pmi}}$ 表现良好：它在独立对上的方差（variance）
是 $e^{2I} - 1$（练习 :exref:`ex_mdl-mi-estimation-heavy-tails`），
这里只有 $4.3$。然而在 $I = 6$ 时，那个方差爆炸到
$160{,}000$，使同样 $200{,}000$ 个样本的平均大约不确定 $0.9$。

## 非参数估计（Nonparametric Estimation）
:label:`sec_mdl-mi-hard`

从数据估计一个概率分布（probability distribution）最直接的办法，是计数有多少样本落入空间的每一个区域。关键的设计选择是如何定义那些区域。
我们从最简单的选择开始：一张固定网格。

### 直方图（Histograms）
:label:`subsec_mdl-mi-high-dim`

直方图估计量把每个变量的取值范围分成 $b$ 个等宽区间，计数有多少样本落入 $b \times b$ 个格子中的每一个，再把所得经验频率代入互信息的离散公式。尽管简单，
这个估计量承受两种方向相反的竞争偏差（bias）。

第一种偏差把估计往*下*拉。用箱编号替换一个连续值，是对 $X$ 施加一个确定性函数，而由数据处理不等式（data-processing inequality）
（:numref:`subsec_mdl-dpi`），$X$ 的任何函数与 $Y$ 共享的信息至多与 $X$ 本身一样多。因此分箱只能毁掉信息，而当依赖窄于一个箱时，损失很严重。
例如在 $\rho = 0.99$ 时，给定 $x$ 后 $y$ 的条件标准差是 $\sqrt{1 - \rho^2} = 0.14$。把大约跨越
$[-4.5, 4.5]$ 的样本分成 $10$ 个箱，得到宽度 $0.9$ 的格子，比条件散布宽六倍以上。

第二种偏差把估计往*上*拉。插入估计（plug-in estimate）是经验联合表与它的行、列边缘之积之间的 KL 散度（KL divergence）。因此它总是非负，
并且仅当该表恰好分解时等于零。即便 $X$ 与 $Y$ 完全独立，随机抽样涨落也阻止精确分解，于是噪声伪装成依赖。每个格子里的样本越少，这种向上偏差就越糟。

在这两种误差之上，直方图还有一个硬天花板。它的估计不能超过分箱后 $X$ 的熵（entropy），而 $b$ 个箱至多携带 $\log b$
奈特：十个箱只有 $2.30$ 奈特，无论 $X$ 与 $Y$ 连得多紧。本节每一个估计量里，我们都会遇到这个天花板的一个版本：
任何方法都不能报告比它所能区分的状态数的对数更多的信息。

让我们把这个估计量实现为 `binned_mi`，并在来自四个分布的 $200{,}000$
个样本上、用 $b = 10$、$40$ 和 $160$ 测试它：一对独立变量、$\rho = 0.9$ 与 $\rho = 0.99$ 的高斯对，以及来自
:numref:`sec_mdl-mi-nonlinear-correlation` 的抛物线对 $Y = X^2 + 0.3\,\epsilon$，它的线性相关为零，却共享 $1.141$ 奈特。

```{.python .input #mutual-information-gaussian-binned}
def binned_mi(x, y, bins):
    """Plug-in MI of the bins x bins histogram of (x, y), in nats."""
    p = np.histogram2d(x, y, bins=bins)[0] / len(x)       # cell frequencies
    q = p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)
    nz = p > 0                                            # occupied cells
    return float((p[nz] * np.log(p[nz] / q[nz])).sum())

mi_parabola = 1.141  # by quadrature, sec_mdl-mi-nonlinear-correlation
n = 200_000
x = rng.standard_normal(n)
pairs = {'rho = 0': (gauss_pair(rng, 0.0, n), 0.0),
         'rho = 0.9': (gauss_pair(rng, 0.9, n), mi_gauss(0.9)),
         'rho = 0.99': (gauss_pair(rng, 0.99, n), mi_gauss(0.99)),
         'parabola': ((x, x**2 + 0.3 * rng.standard_normal(n)), mi_parabola)}
print('pair        truth  b = 10  b = 40  b = 160')
for name, ((u, v), truth) in pairs.items():
    print(f'{name:10}  {truth:5.3f}'
          + ''.join(f'  {binned_mi(u, v, b):6.3f}' for b in (10, 40, 160)))
```

两种偏差在表里都清楚可见。在 $b = 10$ 时，每一对有依赖的变量都读得偏低：$\rho = 0.9$ 时大约 $0.6$ 而不是 $0.83$ 奈特，而在
$\rho = 0.99$ 以及对抛物线，只有真值的大约一半。在 $b = 160$ 时，独立对被记上百分之几奈特，而
$\rho = 0.9$ 的那一对实际上超过了真值，单靠粗分箱绝不会造成这一点。在 $\rho = 0.99$、$b = 160$ 时，估计落在真值大约 $0.01$ 以内，
但这只是因为相反误差碰巧相消；紧挨着的上一行显示同一张网格超过了真值。当真值未知时，表里没有任何东西告诉我们该信任哪一列。

第三个弱点是对坐标敏感。对任一变量施加可逆变换，互信息保持不变
（:numref:`sec_mdl-mi-nonlinear-correlation`），却会扭曲一张固定宽度的网格。
假设我们在 $\rho = 0.9$ 的高斯对里把 $x$ 换成 $x^3$。
$200{,}000$ 次标准正态抽取里最大的大约在 $\pm 4.5$，因此 $x^3$
大约跨越 $\pm 90$。于是 $40$ 个等宽箱每一个大约宽 $4.5$，把大约十个样本里的九个挤进零附近的两三个箱。一个干净的修补是对*秩次*（rank）分箱，
也就是每个值在排序样本里的位置。任何严格递增的映射都保持秩次，而每个秩次箱自动装有同样数目的样本。

```{.python .input #mdl-mutual-information-mutual-information-as-nonlinear-correlation-2}
x, y = gauss_pair(rng, 0.9, n)
rank = lambda a: np.argsort(np.argsort(a))       # position in sorted order
print(f'true I = {mi_gauss(0.9):.3f} nats; histograms with b = 40:')
for name, u in (('x', x), ('x**3', x**3)):
    print(f'{name:4}: correlation {np.corrcoef(u, y)[0, 1]:.3f}, '
          f'raw {binned_mi(u, y, 40):.3f}, '
          f'ranks {binned_mi(rank(u), rank(y), 40):.3f} nats')
```

尽管真正的互信息仍是 $0.830$ 奈特，把 $x$ 立方使线性相关从 $0.90$ 降到大约 $0.7$，
并把原始直方图估计砍到 $0.3$ 与 $0.5$ 奈特之间（精确值取决于决定箱跨度的那几次极端抽取）。相比之下，对秩次分箱给出 $x$ 与 $x^3$ 完全相同的估计，逐位相同，
并且保持在真值 $0.02$ 奈特以内。

秩次修好了坐标问题，但没有任何东西能把直方图从高维里救出来。一对五维向量需要一张十维网格；沿每一轴只放十个箱就产生 $10^{10}$ 个格子，对任何现实的样本量，
几乎全部都会是空的。要处理向量，估计量必须让数据自己设定分辨率：样本稠密处用小区域，稀疏处用较大区域。

### KSG 估计量（The KSG Estimator）
:label:`subsec_mdl-ksg`

:citet:`Kraskov.Stogbauer.Grassberger.2004` 的估计量，称为 KSG 估计量（KSG estimator），用围绕每个数据点的自适应最近邻区域替换固定的直方图格子。它是低维变量对的标准非参数（nonparametric）工具。（这一小节与下一小节在第一次阅读时可以跳过。）

KSG 用最大坐标差（Chebyshev 距离，即 $\ell_\infty$ 距离）度量距离，因此半径为 $r$ 的球在二维是正方形，在更高维是超立方体。围绕每个样本点 $i$，
我们在联合 $(x, y)$ 空间里画出到达它第 $m$ 个最近邻的最小盒子，并令 $r_i$ 表示该盒子的半宽。按构造，这个盒子包含 $n$ 个样本中的比例 $m/n$，
从而给出 $(x_i, y_i)$ 附近联合概率质量的一个局部估计。

接下来，我们在完全相同的尺度 $r_i$ 上度量两个边缘概率。令 $n_x^{(i)}$ 为严格落在竖直条带 $|x - x_i| < r_i$ 内的其他样本数，
令 $n_y^{(i)}$ 为严格落在水平条带 $|y - y_i| < r_i$ 内的数目。共享半宽
$r_i$，正是让原始计数可以代替概率密度的原因：若密度在盒子上大致恒定，盒子持有的概率质量大约是
$p(x_i, y_i)\,(2r_i)^2$，而两个条带分别持有大约
$p(x_i)\,2r_i$ 与 $p(y_i)\,2r_i$。当我们把盒子比例除以两个条带比例之积时，几何因子 $2r_i$ 相消。
取对数就得到一个纯粹靠计数算出的点互信息局部估计。:numref:`fig_mdl-ksg-box` 画出了单个点上的这三个计数。

![KSG 在一个样本点 $i$（星号）处的计数，$m = 3$。半宽为 $r_i$ 的盒子到达联合平面上的第三个最近邻（它左边缘上的圆环，落在水平条带里，只计入 $n_y^{(i)}$），同时有两个邻居严格落在内部。同一半宽的竖直条带持有 $n_x^{(i)}$ 个其他样本，水平条带持有 $n_y^{(i)}$ 个（蓝点和绿点只落在一个条带里）。估计量的每一项大约是 $\log\frac{m/n}{(n_x/n)(n_y/n)}$，即由计数算出的点互信息。](../img/mdl-it-ksg-box.svg)
:label:`fig_mdl-ksg-box`

把这些局部对数比在全部 $n$ 个点上取平均，就估计 $I(X; Y)$，并带一项有限样本修正。对一个小计数取对数，是对数概率的有偏估计：
对到达 $n - 1$ 个邻居中第 $m$ 个的盒子，期望对数概率质量是
$\mathbb{E}[\log p] = \psi(m) - \psi(n)$，而不是 $\log(m/n)$，其中
$\psi = (\log \Gamma)'$ 是双伽马函数（digamma function）（我们略去推导）。
用 $\psi$ 替换对数，得到 KSG 估计量：

$$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \frac{1}{n} \sum_{i=1}^{n} \left(\psi\left(n_x^{(i)} + 1\right) + \psi\left(n_y^{(i)} + 1\right)\right).$$
:eqlabel:`eq_mdl-ksg`

因为对大的 $j$ 有 $\psi(j) \approx \log j$，每一项大约是
$\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$，与盒子比例对两个条带比例之积的局部对数比相符。条带项里的 $+1$ 使它们与盒子对齐：
$\psi(m)$ 对应一个边界穿过其第 $m$ 个邻居的盒子，因此一个严格内部含有 $n_x^{(i)}$ 个点的条带，被当作边界穿过第
$(n_x^{(i)} + 1)$ 个点。两个条带计数都用严格不等式，并排除点 $i$ 本身，因此正好落在条带边界上的邻居不被计入。因为每个半径 $r_i$ 自动适应局部样本密度，
没有箱宽或核带宽（kernel bandwidth）需要调节。

我们可以用 `cdist` 从 $x$ 与 $y$ 上的 $n \times n$ 个 Chebyshev 距离矩阵一次算出全部邻居计数，再对它们取逐元素（elementwise）
最大值作为联合距离。

```{.python .input #mdl-mutual-information-the-curse-of-estimation}
def ksg_counts(x, y, m=5):
    """Strip counts n_x, n_y of every sample point; x, y are (n, d)."""
    dx, dy = cdist(x, x, 'chebyshev'), cdist(y, y, 'chebyshev')
    d = np.maximum(dx, dy)                       # joint Chebyshev distance
    np.fill_diagonal(d, np.inf)
    r = np.partition(d, m - 1, axis=1)[:, m - 1]  # half-width: m-th neighbor
    n_x = (dx < r[:, None]).sum(axis=1) - 1      # strict, self excluded
    n_y = (dy < r[:, None]).sum(axis=1) - 1
    return n_x, n_y

def ksg_mi(x, y, m=5):
    """KSG nearest-neighbor estimate of I(X;Y) in nats; x, y are (n, d)."""
    n_x, n_y = ksg_counts(x, y, m)
    return float(digamma(m) + digamma(len(x))
                 - (digamma(n_x + 1) + digamma(n_y + 1)).mean())
```

因为 :eqref:`eq_mdl-ksg` 里的每一项只依赖邻居计数，单靠计数就给 KSG 能报告的东西加上一个硬天花板。

**命题（KSG 的样本量天花板）。** *对任何 $n$ 个点的样本，其中从同一点出发的任何两个联合距离都不相等，*

$$\hat{I}_{\textrm{KSG}} \leq \psi(n) - \psi(m),$$
:eqlabel:`eq_mdl-ksg-ceiling`

*当 $Y = X$ 时取等。*

**证明。** 没有距离并列时，恰好有 $m - 1$ 个样本严格比点 $i$ 的第 $m$ 个邻居更近。因为联合 Chebyshev 距离是两个坐标距离中较大的那个，
这 $m - 1$ 个点每一个都满足 $|x_j - x_i| < r_i$ 与 $|y_j - y_i| < r_i$，因此它落在两个条带里：
$n_x^{(i)} \geq m - 1$ 且 $n_y^{(i)} \geq m - 1$。因为 $\psi$
严格递增，每一项至多是
$\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$。当 $Y = X$ 时，联合距离与边缘距离重合，
因此两个条带只含盒子内部严格的那 $m - 1$ 个点，每一项都达到该界。$\blacksquare$

对 $n = 2{,}000$ 与 $m = 5$，这个天花板是 $\psi(2000) - \psi(5) = 6.09$
奈特，接近 $\log(n/m) = 5.99$。即便对连续的 $X$ 取 $Y = X$，那里真正的互信息是无穷，KSG 也只报告 $6.1$ 奈特，
而把样本量加倍只把那个天花板抬高大约 $\log 2$。我们又一次看到直方图的 $\log b$ 天花板，只是用自适应邻域代替了箱：
一个邻居计数估计量至多能报告样本所提供的不同邻域数的对数，大约 $n/m$。

### 高维中的 KSG（KSG in High Dimension）
:label:`subsec_mdl-ksg-dimension`

不幸的是，在更高维里，KSG 远在它的样本量天花板之下就失效，而且原因是几何的。考虑我们高斯对的 $d$ 个独立副本，每一个 $\rho = 0.9$，
于是 $X$ 与 $Y$ 是 $d$ 维向量。因为对数密度比拆成 $d$ 个独立项之和，互信息在独立坐标上可加，真正的值是 $d \times 0.83$ 奈特。

KSG 依赖联合密度与边缘密度在每个邻居盒子上几乎恒定，这一假设随维数增长而崩溃。在
$n = 2{,}000$ 与 $m = 5$ 时，每个盒子捕获样本的比例 $m/n = 0.0025$。若点在 $2d$ 维上均匀铺开，
这样一个盒子会沿每一轴跨越数据宽度的比例 $(m/n)^{1/(2d)}$：
$d = 1$ 时为 $0.05$，到 $d = 4$ 跳到 $0.47$，到 $d = 16$ 为 $0.83$。然而依赖活在 $y = \rho x$ 附近的一条薄带里：
给定 $x$，$y$ 的每个坐标的标准差是 $\sqrt{1 - \rho^2} = 0.44$，大约是样本总跨度（大约 $-3.3$ 到 $3.3$）的 $0.07$。
一个比那条带宽许多倍的盒子，会像过粗的直方图箱一样把依赖抹开。让我们对 $d = 1, 2, 4, 8, 16$ 在 $2{,}000$ 个样本上运行 KSG，
同时记录估计与平均条带计数，以及达到天花板的 $Y = X$ 情形。

```{.python .input #mdl-mi-estimation-ksg-in-dimension}
n, rho = 2000, 0.9
print(' d  true I    KSG  mean strip count')
for dim in (1, 2, 4, 8, 16):
    x, y = gauss_pair(rng, rho, (n, dim))        # dim independent pairs
    n_x, n_y = ksg_counts(x, y)
    print(f'{dim:2d}  {dim * mi_gauss(rho):6.2f}  {ksg_mi(x, y):5.2f}  '
          f'{(n_x.mean() + n_y.mean()) / 2:16.1f}')
x = rng.standard_normal((n, 1))
print(f'Y = X:  KSG = {ksg_mi(x, x):.2f}, '
      f'ceiling psi(n) - psi(m) = {digamma(n) - digamma(5):.2f} nats')
```

在一维和二维，KSG 保持在真值大约 $0.1$ 奈特以内。到
$d = 4$，它降到大约 $2.5$ 奈特，而真值是 $3.3$，几乎低了整整一奈特。此后它停滞：在 $d = 8$ 与 $d = 16$，
即便真正的互信息从 $6.6$ 加倍到
$13.3$，KSG 也只报告略低于 $3$ 奈特。注意这里拦住它的并不是样本量天花板，因为
$3$ 奈特不到为 $Y = X$ 印出的 $6.1$ 奈特天花板的一半。

平均条带计数暴露了估计为何停滞。每一项大约是 $\log\frac{m\,n}{n_x n_y}$，因此估计只有在边缘条带变空时才能爬升。
它们从 $d = 1$ 时大约 $70$ 个点降到
$d = 4$ 时大约 $31$ 个，然后在 $26$ 附近持平。要让 $d = 16$ 的盒子与 $d = 1$ 时一样局部，我们需要 $m/n = 0.05^{32}$，
大约需要
$10^{42}$ 个点的样本。维持局部邻域所需的样本量随维数指数增长。

### 无分布假设估计的极限（Limits of Distribution-Free Estimation）
:label:`subsec_mdl-mi-distribution-free`

或许一个更聪明的估计量能绕过这个瓶颈。为检验这一希望，让我们要求比精确测量更弱的东西：一个*下界*。具体地，我们寻求 $n$ 个样本的一个函数 $B$，使得
$B \leq I(X; Y)$ 以至少 $0.95$ 的概率成立，*对变量对 $(X, Y)$ 的每一个分布*都如此。（任何高于 $1/2$ 的置信水平同样可用。）
下界也正是表征学习想要的，因为我们希望确信两个视图共享大量信息。

最简单的情形已经揭示根本障碍。对离散变量 $X$ 令
$Y = X$，于是 $I(X; Y) = H(X)$。若一个估计量把离散符号当作没有内在度量或次序的任意标签，它就不能利用*哪些*符号出现了。它能检查的只有重复的模式：
有多少个不同的值出现一次，有多少个出现两次，如此等等。这一摘要称为样本的*型*（type），我们假定 $B$ 只依赖它。四个短步骤确立这个极限，其中第三步做了真正的工作：

1. 令 $X$ 在 $M$ 个符号上均匀，并抽取 $n$ 个样本。任何给定的一对抽取以概率 $1/M$ 碰撞，因此由联合界（union bound），$n(n-1)/2$ 对中*某*两对重合的概率至多是 $n(n-1)/(2M)$。
1. 把 $0.95$ 保证用到 $M = n^2$ 个符号上的均匀分布，其熵是 $2 \log n$：在从*这个*分布抽出的样本上，
   $B \leq 2 \log n$ 以至少 $0.95$ 的概率成立。
1. 由第一步，从 $M = n^2$ 个符号抽出的大小为 $n$ 的样本，以大于 $\tfrac{1}{2}$ 的概率由 $n$ 个不同的值组成。因为两个概率之和大于 $1$ 的事件必须重叠，至少存在一个全不同的样本，其上 $B \leq 2 \log n$。
1. 每一个由 $n$ 个不同值组成的样本都有完全相同的型，因此 $B$ 必须在*每一个*全不同样本上返回同一个值（至多 $2 \log n$），无论实际生成它的是什么分布。

现在在 $M = 2^{256}$ 个符号上的均匀分布上检验这个界，其熵是 $256 \ln 2 = 177$ 奈特。在 $n = 10^6$ 个样本时，
全部抽取以至少 $1 - 4.3 \times 10^{-66}$ 的概率互不相同，而在那个样本上 $B$ 至多能认证 $2 \log 10^6 = 27.6$ 奈特。
一百万个样本不能保证 $177$ 奈特；事实上，它们甚至不能保证 $30$。练习
:exref:`ex_mdl-mutual-information-entropy-bounds-samples` 收紧常数，并问需要多少样本。

:citet:`McAllester.Stratos.2020` 证明了一般定理，而不把估计量限制为只依赖样本的型：

> **定理（McAllester–Stratos，非正式）。** 任何无分布假设（distribution-free）、从 $n$ 个样本以固定置信度成立的 $I(X; Y)$ 下界，都是 $O(\log n)$。

互信息的不变性位于这一障碍背后。因为对 $X$ 或 $Y$ 的任何可逆重新标记都使 $I(X; Y)$ 不变
（:numref:`sec_mdl-mi-nonlinear-correlation`），一个不对坐标作任何假设的估计量，必须在每一种可能的重新标记下行为一致，
只剩下重复的模式可用。要突破 $O(\log n)$，估计量必须对数据作某种假设。KSG
假定坐标距离有意义且密度光滑，得到一个没有有限样本保证的估计。:numref:`sec_mdl-mi-variational-bounds` 的变分界可以报告大于
$\log n$ 的数，而在 :numref:`subsec_mdl-exact-critics` 里我们将看到，当它们这样做时，我们究竟能信任它们多少。

### 压缩阶段之争（The Compression-Phase Debate）
:label:`subsec_mdl-compression-debate`

我们刚刚看到的两个限制——依赖坐标的直方图，以及对数样本量天花板——照亮了深度学习（deep learning）里一场著名的争论。
:citet:`Shwartz-Ziv.Tishby.2017` 在 $12$ 比特（bit）的 $4{,}096$
个二元模式上训练一个小分类器（classifier），在整个训练过程中对每个隐藏层（hidden layer） $Z$ 的激活分箱，并画出输入
$X$ 与标签（label） $Y$ 的 $I(X; Z)$ 与 $I(Y; Z)$ 的估计。他们观察到一个短暂的*拟合*（fitting）阶段，两个量都上升，
随后是一个漫长的*压缩*（compression）阶段，$I(X; Z)$
下降而 $I(Y; Z)$ 保持很高，并提出这种压缩解释了深度网络为何泛化（generalization）。后来，
:citet:`Saxe.Bansal.Dapello.ea.2018` 表明，这个压缩阶段在 $\tanh$ 这类饱和激活下出现，但在 ReLU
激活下消失，尽管 ReLU 网络泛化得同样好。

直方图实际在度量什么？在确定性网络里，分箱后的激活 $Z_{\textrm{bin}}$ 是输入
$X$ 的确定性函数。因此，$H(Z_{\textrm{bin}} \mid X) = 0$，
分箱估计简化为 $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$，不过是分箱激活的熵。那个量永远不能超过输入个数的对数，
$\ln 4096 = 8.3$ 奈特，并且每当不同输入塌进同一个直方图格子时它就下降，而这正是训练把饱和的 $\tanh$ 单元推进 $\pm 1$ 附近两个外侧箱时所发生的。
真正的互信息 $I(X; Z)$ 本身从不移动：只要不同输入产生不同激活，对有限输入集就有 $I(X; Z) = H(X)$，
而对连续输入 $I(X; Z)$ 是无穷
（:numref:`subsec_mdl-mi-gaussian`）。画出的曲线跟踪激活如何在固定箱上聚集，这是估计量的性质，而不是网络真正互信息的性质（练习
:exref:`ex_mdl-mutual-information-compression-phase`）。

## 变分下界（Variational Lower Bounds）
:label:`sec_mdl-mi-variational-bounds`

因为计数不能在高维度量大的互信息，变分方法改变了目标。我们不直接估计 $\log\frac{p(x, y)}{p(x)\,p(y)}$ 里的未知密度，而是引入一个辅助模型，
安排得使它的期望得分（score）保证是 $I(X; Y)$ 的*下界*，无论模型有多不完善。训练模型去最大化那个期望，会收紧这个界，而从不越过
$I(X; Y)$。于是估计变成优化（optimization）。它的输出携带两种不同的误差来源：来自辅助模型的近似误差，它可能达不到最优模型；以及抽样误差，
因为我们必须用有限的批量平均替换总体期望。

我们依次考察四个变分界，它们由
:citet:`Poole.Oord.Alemi.ea.2019` 统一在一个框架里。第一个使用归一化的解码器（decoder）（Barber–Agakov）。接下来两个使用未归一化（unnormalized）的打分函数，得到
Donsker–Varadhan（DV）界，以及 Nguyen、Wainwright 与 Jordan
的界（NWJ）。第四个，InfoNCE，重要到值得单独一节。每一个证明都依赖一件工具，Gibbs 不等式（Gibbs' inequality）
（:numref:`sec_mdl-information_theory`）：KL 散度总是非负。

### Barber–Agakov 界（The Barber–Agakov Bound）

最简单的变分界用一个易处理的模型 $q(x \mid y)$ 替换未知后验（posterior） $p(x \mid y)$。

**命题（Barber–Agakov 界）。** *对任何条件密度
$q(x \mid y)$，*

$$I(X; Y) \geq H(X) + \mathbb{E}_{(x,y) \sim P_{X,Y}}\left[\log q(x \mid y)\right],$$
:eqlabel:`eq_mdl-ba_bound`

*等号成立当且仅当 $q(x \mid y) = p(x \mid y)$。对连续的
$X$，微分熵（differential entropy） $h(X)$ 替换 $H(X)$。*

**证明。** 从 $I(X; Y) = H(X) - H(X \mid Y)$ 出发，我们减去 :eqref:`eq_mdl-ba_bound` 的右边：

$$
\begin{aligned}
I(X; Y) - H(X) - \mathbb{E}\left[\log q(x \mid y)\right]
&= \mathbb{E}\left[\log \frac{p(x \mid y)}{q(x \mid y)}\right] \\
&= \mathbb{E}_{y}\left[D_{\textrm{KL}}\big(p(\cdot \mid y) \,\|\, q(\cdot \mid y)\big)\right]
\geq 0.
\end{aligned}
$$

不等式来自对每个 $y$ 应用 Gibbs 不等式，再对 $P_Y$ 取平均。等号成立当且仅当 KL 散度对每个
$y$ 都消失，也就是 $q(x \mid y) = p(x \mid y)$。$\blacksquare$

Barber–Agakov 界 :cite:`Barber.Agakov.2003` 给出编码器–解码器（encoder–decoder）的一种信息论读法：
若一个解码器 $q(x \mid y)$
以低交叉熵从 $Y$ 重建 $X$，则 $X$ 与 $Y$ 必须共享大量信息。它的实际限制是项 $H(X)$，它通常未知。幸好 $H(X)$ 不依赖 $q$，
因此对 $q$ *最大化*这个界从不需要知道它。写下
$H(X) = -\mathbb{E}[\log p(x)]$ 得到等价的比值形式
$I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$，
这将是证明 InfoNCE 界的关键一步。

本节始终说，一个模型*认证*它的界的值。请记住，这种认证在总体期望的层次上成立；有限的批量平均只估计被认证的值，并且可以在它之上或之下涨落。

标准分类器是一个熟悉的特例。由互信息的对称性，我们可以交换 $X$ 与 $Y$，并把分类器 $q(y \mid x)$ 当作标签的解码器。这恢复了
:numref:`subsec_mdl-loss-certificate` 的损失证书：对 $k$ 个平衡类别与留出交叉熵 $L$，$I(X; Y) \geq \log k - L$。因为 $L \geq 0$，一个 $10$ 类分类器永远不能认证超过 $\ln 10 = 2.30$ 奈特。InfoNCE 将取完全相同的形式。

我们的高斯对说明一个不匹配的解码器能损失多少。仅用平方误差训练一个预测器，对应单位方差的高斯解码器 $q(x \mid y) = \mathcal{N}(x; a y, 1)$。
因为
$h(X) = \tfrac{1}{2}\log(2\pi e)$，Barber–Agakov 界求值为
$\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 -
2a\rho + a^2)$，
在 $a = \rho$ 处达到峰值，值为 $\rho^2/2$。在 $\rho = 0.9$ 时，这个解码器只认证真正 $0.83$ 中的 $0.41$ 奈特，并且无论
$\rho$ 多么接近 $1$，它永远不能认证超过 $\tfrac{1}{2}$ 奈特。缺失的信息，是把解码器方差固定在 $1$、
而不是匹配真正条件方差 $1 - \rho^2$ 的代价（练习
:exref:`ex_mdl-mutual-information-ba-gaussian-decoder`）。

### Donsker–Varadhan 界（The Donsker–Varadhan Bound）

我们的第二个界去掉了 Barber–Agakov 的两项要求：它既不需要
$H(X)$，也不需要归一化密度 $q$。因为互信息是从联合分布到其边缘之积的 KL 散度
（:numref:`sec_mdl-mutual-information`），KL 散度的任何下界立刻给出 $I(X; Y)$ 的界。
Donsker–Varadhan 界用一个任意打分函数 $T$ 做到这一点，称为*评论家*（critic）（如
:numref:`sec_mdl-f-gan-dual`），完全没有归一化约束。

**命题（Donsker–Varadhan 界）。** *对分布 $P$ 与 $Q$，以及任何使 $\mathbb{E}_P[T]$ 有定义且
$\mathbb{E}_Q[e^T] < \infty$ 的函数 $T$，*

$$D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \log \mathbb{E}_Q\left[e^{T}\right],$$
:eqlabel:`eq_mdl-dv_bound`

*等号成立当且仅当对某个常数
$c$ 有 $T = \log \frac{dP}{dQ} + c$。当 $P \ll Q$ 且散度有限时，
对 $T$ 的上确界达到 $D_{\textrm{KL}}(P \| Q)$，给出 KL 散度的 Donsker–Varadhan
表示* :cite:`Donsker.Varadhan.1983`。

**证明。** 若 $P$ 关于 $Q$ 不是绝对连续（absolutely continuous）的，左边是无穷，不等式平凡。否则，用评论家对 $Q$ 重新加权：
定义*倾斜分布*（tilted distribution） $\tilde{Q}$，密度为 $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$，
其中 $Z = \mathbb{E}_Q[e^T]$ 是归一化常数。则

$$
\begin{aligned}
D_{\textrm{KL}}(P \| Q) - \left(\mathbb{E}_P[T] - \log Z\right)
&= \mathbb{E}_P\left[\log \frac{p}{q} - T + \log Z\right] \\
&= \mathbb{E}_P\left[\log \frac{p}{\tilde{q}}\right]
= D_{\textrm{KL}}(P \| \tilde{Q}) \geq 0
\end{aligned}
$$

由 Gibbs 不等式。等号成立当且仅当 $P = \tilde{Q}$，这意味着 $p/q = e^{T}/Z$，或等价地 $T = \log(p/q) + \log Z$。
$\blacksquare$

界的松弛不过是 $D_{\textrm{KL}}(P \| \tilde{Q})$，因此评论家准确，当且仅当用 $e^T$ 倾斜 $Q$ 能重现 $P$。还要注意，
把 $T$ 平移任何常数 $c$，在两项之间相消。令
$P = P_{X,Y}$ 且 $Q = P_X \otimes P_Y$，对任何评论家 $T(x, y)$ 给出互信息的一个下界：

$$
I(X; Y) \geq \mathbb{E}_{P_{X,Y}}[T] - \log \mathbb{E}_{P_X \otimes P_Y}\left[e^{T}\right],
$$

其最优评论家是 $\textrm{pmi}(x, y)$，相差一个任意加性常数。实践中，我们通过对观测对平均 $T$ 来估计第一个期望，通过对同一小批量（minibatch）
的错配对平均 $e^T$ 来估计第二个。用神经网络参数化 $T$，得到 *MINE*（mutual information neural estimation，互信息神经估计）
:cite:`Belghazi.Baratin.Rajeshwar.ea.2018`。

### NWJ 界（The NWJ Bound）

尽管 Donsker–Varadhan 界在期望上是紧的，$\mathbb{E}_Q[e^T]$ 外面的对数在小批量上造成一种微妙的偏差。因为
$\log$ 是凹的，Jensen 不等式（Jensen's inequality）意味着批量平均的对数平均小于真正期望的对数。减去一个更小的数，把批量估计
$\overline{T} - \log \overline{e^T}$ 平均往*上*推，这对一个下界的估计量是不受欢迎的性质。

我们可以用初等的切线不等式
$\log z \leq z/e$ 消去对数，它对所有 $z > 0$ 成立，并在 $z = e$ 处取等。
把它用到 :eqref:`eq_mdl-dv_bound` 里的 $Z = \mathbb{E}_Q[e^T]$，对每个评论家 $T$ 得到

$$I(X; Y) \geq \mathbb{E}_{P_{X,Y}}[T] - e^{-1}\, \mathbb{E}_{P_X \otimes P_Y}\left[e^{T}\right].$$
:eqlabel:`eq_mdl-nwj_bound`

这就是 *NWJ 界* :cite:`Nguyen.Wainwright.Jordan.2010`。对任何固定评论家 $T$，NWJ 从不大于 DV，
仅当 $Z = e$ 时与它相符。它在 $T^* = 1 + \textrm{pmi}$ 处是紧的：DV 对给评论家加常数不变，而 NWJ 把那个常数钉在 $1$。
写下
$e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ 表明，
NWJ 不过是 :numref:`sec_mdl-f-gan-dual` 的一般 $f$-散度对偶界专门化到 KL 散度，
$D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$，
那里由 $u \log u$ 的凸共轭（convex conjugate）导出。对 KL 散度，Donsker–Varadhan 严格收紧那个一般界。

因为没有对数包住第二个期望，在小批量上求值
:eqref:`eq_mdl-nwj_bound` 得到下界的一个*无偏*（unbiased）估计。然而无偏并不意味着可靠。在最优评论家处，
$e^{T^*-1} = e^{\textrm{pmi}}$ 是密度比 $p(x,y)/(p(x)p(y))$。它在独立对上的期望是 $1$，但当 $X$ 与 $Y$ 强烈依赖时，
那个期望被混在许多接近零的值里的一小部分巨大值所支配。任何碰巧错过那些稀有尖峰的批量，都会严重低估第二项，从而越过该界。我们将在
:numref:`subsec_mdl-exact-critics` 里量化并测量这一行为。

## InfoNCE（InfoNCE）
:label:`sec_mdl-infonce`

### 对比损失（The Contrastive Loss）

因为 DV 与 NWJ 界里的指数项 $e^T$ 未归一化，一对极端的对就能支配整个批量。InfoNCE 通过在批量*内部*归一化来避免这种不稳定，迫使候选彼此竞争。具体地，
我们抽取一个*正例*（positive）对
$(x, y^+) \sim P_{X,Y}$，称 $x$ 为*锚点*（anchor），连同 $N - 1$ 个从边缘 $P_Y$ 独立抽出的*负例*（negative）
$y_2, \ldots, y_N$。我们用评论家 $T(x, y)$ 给全部 $N$ 个候选打分，并把得分送进 softmax，以预测哪个候选是真正的搭档。
*InfoNCE 损失*
:cite:`Oord.Li.Vinyals.2018` 就是所得的交叉熵：

$$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\left[\log \frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^{N} e^{T(x, y_j)}}\right],$$
:eqlabel:`eq_mdl-infonce_def`

其中期望既对正例对也对 $N - 1$ 个负例。相应的互信息估计从这个损失里减去 $\log N$：

$$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}.$$
:eqlabel:`eq_mdl-infonce_est`

有些论文把分母写成平均
$\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$，这时期望对数比直接等于 $\hat{I}_{\textrm{NCE}}$。概念上，
$\mathcal{L}_{\textrm{NCE}}$
不过是一个 $N$ 类交叉熵，其类别是批量里的其他例子，而不是固定标签。这就是对比预测编码（contrastive predictive coding, CPC）、
SimCLR 与 CLIP 背后的训练目标
:cite:`Oord.Li.Vinyals.2018,Chen.Kornblith.Norouzi.ea.2020,radford2021learning`，
其中 $x$ 与 $y$ 是同一例子的两个视图或两种模态（modality），批量里其余例子充当负例。

![InfoNCE 任务。左：锚点 $x$ 由评论家对照它的正例搭档 $y^+$（与它联合抽出）以及从边缘独立抽出的 $N-1$ 个负例打分；射线携带得分 $T(x, y_j)$。右：对 $N$ 个得分的 softmax 必须认出正例。所得交叉熵认证 $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$，这个界永远不能超过 $\log N$。](../img/mdl-it-infonce-pos-neg.svg)
:label:`fig_mdl-infonce-pos-neg`

:numref:`fig_mdl-infonce-pos-neg` 画出这一设置。在最小的非平凡情形 $N = 2$，模型面对单个负例，损失化为二元交叉熵（binary cross-entropy）：把真正的搭档与一个干扰项（distractor）区分开。即便一个完美模型，那时也只能证明它从两个选项里选对了，因此估计被封顶在 $\ln 2 = 0.69$ 奈特。

### InfoNCE 界（The InfoNCE Bound）

下面的命题确认，最小化 InfoNCE 损失认证互信息的一个下界，并表明 $\log N$ 天花板从何而来 :cite:`Poole.Oord.Alemi.ea.2019`。

**命题（InfoNCE 界）。** *对任何可测（measurable）评论家 $T$ 以及任何
$N \geq 1$，*

$$I(X; Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}.$$
:eqlabel:`eq_mdl-infonce_bound`

*此外，右边至多是 $\log N$。*

**证明。** 把候选标为 $y_1 = y^+, y_2, \ldots, y_N$，并把它们收进一个随机袋（bag） $V = (Y_1, \ldots, Y_N)$，
其中负例
$Y_{2:N}$ 独立于 $(X, Y_1)$。策略是用袋 $V$ 替换 $Y$，构造给定 $X$ 时袋上的一个归一化条件分布，并援引 Barber–Agakov 界。

*步骤 1：独立负例不增加信息。* 由互信息的链式法则（chain rule）
（:numref:`sec_mdl-mutual-information`），
$I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$。因为 $Y_{2:N}$
独立于 $(X, Y_1)$，给定 $Y_1$ 后它仍独立于 $X$。因此第二项是 $0$，得到 $I(X; V) = I(X; Y)$。

*步骤 2：softmax 比定义一个归一化模型。* 这是关键计算。定义重新缩放的 softmax 得分

$$
\gamma(x, v) = \frac{e^{T(x, y_1)}}{\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}},
$$

它取值于 $(0, N]$。令 $p(v)$ 为从 $P_Y$ 独立抽取 $N$ 次（包括第一个槽位）所成袋的分布。因为全部 $N$ 个条目独立同分布（i.i.d.），
置换它们不改变 $p(v)$。因此，全部 $N$ 个比 $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x,
Y_j)}\right)$ 在 $p(v)$ 下有相同期望，并且对每个固定的 $x$ 我们有

$$
\begin{aligned}
\mathbb{E}_{p(v)}\left[\gamma(x, V)\right]
&= \frac{1}{N}\sum_{i=1}^{N} \mathbb{E}_{p(v)}\left[\frac{e^{T(x, Y_i)}}{\frac{1}{N}\sum_{j} e^{T(x, Y_j)}}\right] \\
&= \mathbb{E}_{p(v)}\left[\frac{\frac{1}{N}\sum_{i} e^{T(x, Y_i)}}{\frac{1}{N}\sum_{j} e^{T(x, Y_j)}}\right] = 1.
\end{aligned}
$$

于是 $q(v \mid x) = p(v)\, \gamma(x, v)$ 是袋上一个有效的条件概率分布。

*步骤 3：对袋应用 Barber–Agakov。* 因为 $Y_1$ 有边缘 $P_Y$ 且独立于 $Y_{2:N}$，$V$ 的边缘分布也是 $p(v)$。
把 :eqref:`eq_mdl-ba_bound` 的比值形式用到 $(X, V)$，并交换两个变量的角色（用 $I$ 的对称性），得到

$$
I(X; V) \geq \mathbb{E}_{p(x, v)}\left[\log \frac{q(v \mid x)}{p(v)}\right]
= \mathbb{E}\left[\log \gamma(X, V)\right]
= \log N - \mathcal{L}_{\textrm{NCE}}.
$$

最后的等式成立，因为 $\log \gamma$ 等于 $\log N$ 加上赋给正例的对数 softmax 概率。把它与步骤 1 合在一起，就证明了该界。最后，
因为正例的 softmax 概率不能超过 $1$，我们有 $\mathcal{L}_{\textrm{NCE}} \geq 0$，从而右边至多是 $\log N$。
$\blacksquare$

直观上，即便零误差地从 $N$ 个候选里挑出真正的搭档，也至多证明 $\log N$ 奈特：在 $N$ 个备选中作一次选择所含的信息。没有任何评论家能从那个任务里挤出更多信息，
正如一个 $10$ 类分类器永远不能认证超过
$\ln 10$ 奈特。增大 $N$ 抬高天花板，这是 CPC、SimCLR 与 CLIP 这类对比方法使用大批量的一个动机。这不是全部故事：正如我们将在本节末尾看到的，
更紧的界并不是使表征变好的原因。任何形如 $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$ 的评论家都最小化该损失，
其中 $c(x)$ 是只依赖锚点的任意函数（练习
:exref:`ex_mdl-mutual-information-optimal-critic`）。

### 精确评论家下的天花板（The Ceiling with an Exact Critic）
:label:`subsec_mdl-infonce-ceiling`

人们自然会期望，在精确评论家 $T = \textrm{pmi}$ 下，
$\hat{I}_{\textrm{NCE}}$ 一路跟踪真正的 $I(X; Y)$ 直到 $\log N$，然后在一个尖角处持平。
把 $T = \textrm{pmi}$ 代入
:eqref:`eq_mdl-infonce_est`，揭示一种更软、也更清醒的行为：

$$\hat{I}_{\textrm{NCE}} = I(X; Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

估计等于真正的互信息减去一个松弛项，由命题它是非负的。我们可以用一次快速的粗略估算来估计这份松弛的大小。对数里面坐着 $N$ 项的平均：$N - 1$ 个负例独立于 $x$，
因此每一个的均值是 $1$（本节开头核验过的第二条恒等式），对平均贡献大约 $1$；同时，正例贡献
$e^{\textrm{pmi}(x, y^+)}/N$，对典型的一对大约是 $e^I / N$。
用这个典型值替换随机平均，得到

$$\hat{I}_{\textrm{NCE}} \approx I - \log\left(1 + \frac{e^I}{N}\right) = -\log\left(e^{-I} + \frac{1}{N}\right).$$
:eqlabel:`eq_mdl-infonce-smooth-min`

右边是 $I$ 与 $\log N$ 的一个光滑最小值（smooth minimum）。当 $e^I \ll N$ 时它紧跟 $I$，
当 $e^I \gg N$ 时它接近 $\log N$，而在过渡区它弯到两者之下很远：正好在 $I = \log N$ 处，它读作
$\log N - \log 2$，短了 $0.69$ 奈特。我们最初的猜测忘了正例坐在它自己的分母里，旁边还有平均为 $1$ 的负例；只有当 $e^I$ 大大超过 $N$ 时，
正例才支配分母。

因为用均值替换一个重尾（heavy-tailed）平均是粗糙的启发式，我们应该经验地检查 :eqref:`eq_mdl-infonce-smooth-min`。
对 $N = 128$ 与
$I = 4$，它预测 $3.6$ 奈特，尽管天花板 $\ln 128 = 4.85$ 看起来仍然舒适地远。下面，我们同时给一个批量里全部 $N \times N$ 对打分：
第 $i$ 行把锚点 $x_i$ 与每一个 $y_j$ 配对，因此它的对角元是正例，$N - 1$ 个非对角元是它的负例。尽管各行共享候选，
该界仍然有效（练习
:exref:`ex_mdl-mi-estimation-in-batch-negatives`）。让我们对 $N = 16$、$128$ 与 $1024$（天花板 $2.77$、$4.85$ 与 $6.93$ 奈特）扫过 $I(X; Y)$，并把经验估计与真值比较。

```{.python .input #mutual-information-log-n-ceiling}
def infonce_bound(f):
    """log N minus the InfoNCE loss of an N x N score matrix f[i, j]."""
    return np.log(len(f)) + np.mean(np.diag(f) - logsumexp(f, axis=1))

def exact_scores(x, y, rho):
    """The exact critic T = pmi on all N x N pairs (x_i, y_j) of a batch."""
    return pmi_gauss(x[:, None], y[None, :], rho)

true_mi = np.array([0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7])
rhos = np.sqrt(1 - np.exp(-2 * true_mi))                 # invert mi_gauss
Ns = (16, 128, 1024)
ests = np.array([[np.mean([infonce_bound(exact_scores(*gauss_pair(rng, r, N), r))
                            for _ in range(200 if N <= 128 else 50)])
                  for r in rhos] for N in Ns])              # (N, level)
ceilings = [[np.log(N)] * len(true_mi) for N in Ns]
d2l.plot(true_mi, [*ests, true_mi, *ceilings], 'true I(X;Y) (nats)',
         'InfoNCE estimate (nats)',
         legend=[f'N = {N}' for N in Ns] + ['truth'] + [f'ln {N}' for N in Ns],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'C0:', 'C1:', 'C2:'),
         figsize=(5.5, 3), legend_loc='outside')
for I in (1, 4, 7):
    k = list(true_mi).index(I)
    print(f'I = {I}:  ' + '   '.join(f'N = {N}: {e:.2f}'
                                     for N, e in zip(Ns, ests[:, k])))
```

没有一条曲线有尖角。每一条都早早离开对角线，并光滑地弯向它的天花板，九个印出的值全部落在 :eqref:`eq_mdl-infonce-smooth-min` 的 $0.1$
奈特以内。在 $I = 1$ 时，每个批量大小都落在真值大约 $0.1$ 奈特以内。到 $I = 4$，大小为 $128$ 的批量只报告 $3.7$ 奈特，
即便 $N = 1024$ 也开始略微落后。在
$I = 7$，刚过它 $6.93$ 的天花板，$N = 1024$ 只报告 $6.3$。

两个精确事实解释了为何如此。第一，对数里面的平均至少是正例自己的项 $e^{\textrm{pmi}(x, y^+)}/N$，
因此松弛至少是 $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$，
恢复了 $\log N$ 天花板。第二，松弛只在极限
$N \to \infty$ 时消失（练习 :exref:`ex_mdl-mutual-information-optimal-critic`）。
硬天花板 $\log N$ 不过是这种有限批量松弛最粗糙的症状。

这种光滑压缩也使估计难以反演。在
$N = 128$ 时，读数 $3.7$ 对应 $4$ 奈特，而接近 $4.75$ 的读数对应 $7$ 奈特，把从 $4$ 奈特到无穷的每一个真值，
挤进尺度顶端的 $1.2$ 奈特。

图像分类（image classification）把这些数字放进视野。假设一张图像的两个视图各自在 $1{,}000$ 个平衡类别中确定它的类别。因为标签是任一视图的函数，
数据处理不等式
（:numref:`subsec_mdl-dpi`）意味着两个视图至少共享标签的熵，$\ln 1000 = 6.91$ 奈特。带 $N = 128$
个候选的 InfoNCE 损失永远不能认证接近那个值的任何东西，即便 $N = 1024$，当真共享信息是 $7$ 时估计也只读作 $6.3$。
两个视图是否保留了足够信息以做细粒度分类，并不能从这样一个数读出来。

### 精确评论家的比较（Exact Critics Compared）
:label:`subsec_mdl-exact-critics`

现在我们可以在同等条件下比较 DV、NWJ 与 InfoNCE：批量大小 $N = 128$，
每一个都给定精确最优评论家 $T^* = 1 + \textrm{pmi}$（加一个常数不改变 InfoNCE）。DV 与 NWJ 从批量的 $N$ 个错配对抽取它们的独立对，
而我们先前注意到的重尾行为，让我们在运行任何一行代码之前就能预测会发生什么。

典型的联合对有接近 $I$ 的点互信息。在乘积分布
$P_X \otimes P_Y$ 下，这样一对以大约 $e^{-I}$ 的概率出现，因为
$p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$。换句话说，大约每 $e^I$ 个错配对里有一个看起来足够可信，可以冒充真正的对。
这些*稀有对*每一个都携带巨大权重 $e^{\textrm{pmi}} \approx e^I$，
合在一起它们占满整个期望 $\mathbb{E}[e^{\textrm{pmi}}] = 1$。
大小为 $N$ 的批量平均大约含有 $N e^{-I}$ 个这样的对：在 $I = 3$ 时大约六个，在 $I = 4$ 时两个，在 $I = 6$ 时只有 $0.3$。

只要一个批量含有若干稀有对，它对 $e^{\textrm{pmi}}$ 的样本平均就停在 $1$ 附近，三个界应当一致。一旦期望计数 $N e^{-I}$ 降到 $1$ 以下，
大多数批量根本不含稀有对。称这样的批量为*饥饿*（starved）。在饥饿批量上，$e^{\textrm{pmi}}$ 的平均接近零：
于是 NWJ 报告 $T^*$ 的批量均值减去几乎什么都没有（大约 $I + 1$，高了一奈特），而 DV 减去一个很小的数的对数，越过许多奈特。

因为 NWJ 是无偏的，必须有什么来平衡那些饥饿批量。那个配重是一个*命中*（hit）批量，它碰巧含有一个 $e^{\textrm{pmi}} \geq N$ 的错配对。
单独这样一个对至少给 $e^{\textrm{pmi}}$ 的批量均值加上 $1$，并把 NWJ 往下拖至少一奈特，使它停在 $I$ 附近，或偶尔远低于它。在 $I = 6$ 时，
一个稀有对有
$e^{\textrm{pmi}} \approx e^6 = 403 > N$，因此每一个含有它的批量都是命中批量。平均每个批量 $0.3$ 个稀有对，
大约四个批量里有一个应当命中，而其余大多数批量是饥饿的。

InfoNCE 的行为完全不同。因为它在批量内部归一化，一个令人信服的负例至多影响 softmax 的一行。
它应当稳稳停在 :eqref:`eq_mdl-infonce-smooth-min` 所预测的地方，在 $I = 6$ 时大约 $4.6$
奈特。注意交叉点 $N e^{-I} \approx 1$ 出现在
$I \approx \ln N$。批量大小的对数限制 DV 与 NWJ，正如它限制 InfoNCE 一样；DV 与 NWJ 只是把那个限制藏在爆炸的方差后面，
而不是一个可见的天花板。

让我们在每个 $I$ 水平上抽取 $200$ 个批量来检验这些预测。因为重尾分布会扭曲样本均值与标准差，我们对每个界报告中位数（median）
与四分位距（interquartile range），并对 NWJ 报告样本均值。
最后两列跟踪饥饿批量的比例（错配对上 $e^{\textrm{pmi}}$ 的均值 $< 0.1$）与命中批量的比例
（$\max e^{\textrm{pmi}} \geq N$），图则比较三个中位数。

```{.python .input #mutual-information-perfect-critic-bounds}
def quartiles(a):
    """Median and quartiles of a list of batch values, as text."""
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return f'{med:5.2f} [{q1:5.2f}, {q3:5.2f}]'

N, true_mi = 128, np.array([0.5, 1, 2, 3, 4, 5, 6])
medians = []
# Last two columns: share of batches whose mean e^pmi over mismatched pairs
# is below 0.1, and share holding a mismatched pair with e^pmi >= N.
print(f'{"I":>3}  {"DV median [IQR]":20}  {"NWJ median [IQR]":20}  '
      f'{"NWJ mean":>8}  {"InfoNCE median [IQR]":20}  {"<0.1":>4}  {">=N":>4}')
for I in true_mi:
    rho, batches = np.sqrt(1 - np.exp(-2 * I)), []
    for _ in range(200):
        x, y = gauss_pair(rng, rho, N)
        T_joint = 1 + pmi_gauss(x, y, rho)               # T* on true pairs
        T_prod = 1 + pmi_gauss(x, np.roll(y, 1), rho)    # T* on mismatched
        e_pmi = np.exp(T_prod - 1)                       # e^pmi, mismatched
        batches.append((T_joint.mean() - (logsumexp(T_prod) - np.log(N)),  # DV
                        T_joint.mean() - e_pmi.mean(),                     # NWJ
                        infonce_bound(exact_scores(x, y, rho)),
                        e_pmi.mean() < 0.1, e_pmi.max() >= N))
    dv, nwj, nce, low, rare = np.array(batches).T
    medians.append([np.median(a) for a in (dv, nwj, nce)])
    print(f'{I:3.1f}  {quartiles(dv)}  {quartiles(nwj)}  {nwj.mean():8.2f}'
          f'  {quartiles(nce)}  {low.mean():4.0%}  {rare.mean():4.0%}')
d2l.plot(true_mi, [*np.array(medians).T, true_mi, [np.log(N)] * len(true_mi)],
         'true I(X;Y) (nats)', 'median batch value (nats)',
         legend=['DV', 'NWJ', 'InfoNCE', 'truth', 'ln N'], ylim=[0, 8],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'k:'), figsize=(5.5, 3),
         legend_loc='outside')
```

直到 $I = 3$，三个中位数都保持在真值大约 $0.2$ 奈特以内，几乎没有批量饥饿或命中，而 InfoNCE 显示最紧的散布。过了那一点，饥饿批量准时出现：
在 $I = 4$ 时至多大约十个里有一个，在 $I = 5$ 时大约三分之一，在 $I = 6$ 时超过一半。

在 $I = 6$ 那一行，NWJ 的中位数爬到大约 $7 = I + 1$，其上四分位数正好坐在它上面，意味着全部批量的一半大约越过整整一奈特。
大约四分之一的命中批量把样本均值拉回到 $6$ 的大约半奈特以内。DV 更糟：它的中位数坐在真值之上好几个奈特，其上四分位数伸进几十，把它的曲线直接送出图的顶端。相比之下，
InfoNCE 读作稳如磐石的 $4.6$ 奈特，四分位距低于 $0.1$。

我们也可以解析地计算 NWJ 的散布。它的错配对项是 $e^{\textrm{pmi}}$ 的批量平均，其方差是 $(e^{2I} - 1)/N$。在
$I = 6$ 与 $N = 128$ 时，这算出标准差 $36$ 奈特，由如此稀有的极端命中批量驱动，以至于 $200$ 次抽取很少含有一个
（练习 :exref:`ex_mdl-mi-estimation-heavy-tails`）。

这一切都不与变分不等式矛盾，那些不等式对总体期望成立。相反，它表明变分界如何与 :numref:`subsec_mdl-mi-distribution-free`
的无分布假设极限调和。
InfoNCE 不能超过 $\log N$（$N$ 至多是样本量），因此它按构造服从对数极限。DV 与 NWJ 可以报告更大的数，但每当它们这样做时，
它们的批量估计就不再是可靠的下界。

### 训练一个评论家（Training a Critic）
:label:`subsec_mdl-infonce-learned-critic`

在真实应用里我们不知道真正的点互信息，因此评论家必须从数据中学到。当一个对比损失报告的值低于真正的互信息时，我们如何分辨缺口来自不完善的评论家，还是来自界本身的松弛？为回答这一点，
让我们训练一个 CLIP 与 SimCLR 所用精确形式的双编码器（dual-encoder）评论家：
两个小网络 $g, h : \mathbb{R} \to \mathbb{R}^{16}$ 把 $x$ 与 $y$ 映成嵌入（embedding），
评论家是它们的内积（inner product） $T(x, y) = g(x)^\top h(y)$。于是计算一个批量的全部
$N \times N$ 个得分，只需两个嵌入矩阵的一次矩阵乘法，把 $N^2$ 次网络求值降到 $2N$。我们在 $\rho = 0.99$（真正信息 $1.96$ 奈特）
生成两池互不相交的 $4{,}096$ 对，一池用于训练，一池用于评估。

```{.python .input #mdl-mi-estimation-training-a-critic-1}
rho, n_pool = 0.99, 4096
x_tr, y_tr = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
x_ev, y_ev = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
```

每个编码器是一个多层感知机（multilayer perceptron），有两个 $64$ 个 ReLU
单元的隐藏层，以及 Glorot 均匀初始化（Glorot-uniform initialization）。在所得 $N \times N$ 得分矩阵上，
InfoNCE 损失不过是标准的多类交叉熵，其中第 $i$ 行的目标类别是 $i$，即它对角正例对的编号。

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab mxnet
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    net = gluon.nn.HybridSequential()
    net.add(gluon.nn.Dense(hidden, activation='relu'),
            gluon.nn.Dense(hidden, activation='relu'), gluon.nn.Dense(d_out))
    net.initialize(init.Xavier())
    net.hybridize()
    return net

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return mnp.dot(g(x.reshape(-1, 1)), h(y.reshape(-1, 1)).T)

cross_entropy = gluon.loss.SoftmaxCrossEntropyLoss()

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return cross_entropy(f, mnp.arange(len(f))).mean()

g, h = encoder(), encoder()
```

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab pytorch
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, d_out))
    for layer in net[::2]:                          # the Linear layers
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    return net

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return g(x[:, None]) @ h(y[:, None]).T

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return torch.nn.functional.cross_entropy(f, torch.arange(len(f)))

g, h = encoder(), encoder()
```

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab tensorflow
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    return tf.keras.Sequential([
        tf.keras.Input((1,)), tf.keras.layers.Dense(hidden, activation='relu'),
        tf.keras.layers.Dense(hidden, activation='relu'),
        tf.keras.layers.Dense(d_out)])

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return tf.matmul(g(x[:, None]), h(y[:, None]), transpose_b=True)

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(
        tf.range(tf.shape(f)[0]), f, from_logits=True))

g, h = encoder(), encoder()
```

```{.python .input #mdl-mi-estimation-training-a-critic-2}
#@tab jax
def init_encoder(key, sizes=(1, 64, 64, 16)):
    """Glorot-uniform weights and zero biases of an MLP with these widths."""
    glorot = jax.nn.initializers.glorot_uniform()
    keys = jax.random.split(key, len(sizes) - 1)
    return [(glorot(k, (a, b)), jnp.zeros(b))
            for k, a, b in zip(keys, sizes[:-1], sizes[1:])]

def encode(params, x):
    """Embed each scalar of x with the MLP."""
    z = x[:, None]
    for W, b in params[:-1]:
        z = jax.nn.relu(z @ W + b)
    W, b = params[-1]
    return z @ W + b

def scores(params, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    params_g, params_h = params
    return encode(params_g, x) @ encode(params_h, y).T

def infonce_loss(params, x, y):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    f = scores(params, x, y)
    return optax.softmax_cross_entropy_with_integer_labels(
        f, jnp.arange(len(f))).mean()

key_g, key_h = jax.random.split(jax.random.key(int(rng.integers(2**31))))
params = (init_encoder(key_g), init_encoder(key_h))
```

我们在从训练池抽出的 $N = 128$ 对的小批量上，以学习率（learning rate） $10^{-3}$ 训练 $1{,}000$ 步 Adam，
然后把训练好的模型包成 `critic_np`，使它像 `exact_scores` 一样接受 NumPy 数组。

```{.python .input #mutual-information-infonce-train}
#@tab mxnet
trainer = gluon.Trainer(
    list(g.collect_params().values()) + list(h.collect_params().values()),
    'adam', {'learning_rate': 1e-3})
N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    with autograd.record():
        loss = infonce_loss(scores(g, h, mnp.array(x_tr[idx]),
                                   mnp.array(y_tr[idx])))
    loss.backward()
    trainer.step(1)

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    return scores(g, h, mnp.array(a), mnp.array(b)).asnumpy()
```

```{.python .input #mutual-information-infonce-train}
#@tab pytorch
opt = torch.optim.Adam([*g.parameters(), *h.parameters()], lr=1e-3)
N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    loss = infonce_loss(scores(g, h, torch.tensor(x_tr[idx]),
                               torch.tensor(y_tr[idx])))
    opt.zero_grad()
    loss.backward()
    opt.step()

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    with torch.inference_mode():
        return scores(g, h, torch.tensor(a), torch.tensor(b)).numpy()
```

```{.python .input #mutual-information-infonce-train}
#@tab tensorflow
opt = tf.keras.optimizers.Adam(1e-3)
params = g.trainable_variables + h.trainable_variables

@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        loss = infonce_loss(scores(g, h, x, y))
    opt.apply_gradients(zip(tape.gradient(loss, params), params))

N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    train_step(tf.constant(x_tr[idx]), tf.constant(y_tr[idx]))

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    return scores(g, h, tf.constant(a), tf.constant(b)).numpy()
```

```{.python .input #mutual-information-infonce-train}
#@tab jax
opt = optax.adam(1e-3)
state = opt.init(params)

@jax.jit
def train_step(params, state, x, y):
    grads = jax.grad(infonce_loss)(params, x, y)
    updates, state = opt.update(grads, state)
    return optax.apply_updates(params, updates), state

N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    params, state = train_step(params, state, x_tr[idx], y_tr[idx])

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    return np.asarray(scores(params, a, b))
```

为干净地分开评论家误差与界的松弛，我们在*同一批*留出批量上评估学到的评论家与精确评论家。下面，
我们把评估池分成大小为 $N \in \{2, 8, 32, 128\}$ 的互不相交批量，并对它们平均 InfoNCE 界。注意，
在 $N = 128$ 训练的评论家可以在任何其他批量大小上评估，因为最优评论家
$\textrm{pmi}(x, y) + c(x)$ 不依赖 $N$。

```{.python .input #mdl-mi-estimation-training-a-critic-3}
def infonce_eval(score, x, y, N):
    """Mean InfoNCE bound over the disjoint batches of N pairs in (x, y)."""
    return np.mean([infonce_bound(score(x[i:i + N], y[i:i + N]))
                    for i in range(0, len(x), N)])

exact_np = lambda a, b: exact_scores(a, b, rho)   # the exact critic T = pmi

print('   N   ln N   learned   exact')
for N_ev in (2, 8, 32, 128):
    print(f'{N_ev:4d}  {np.log(N_ev):5.2f}  '
          f'{infonce_eval(critic_np, x_ev, y_ev, N_ev):7.2f}  '
          f'{infonce_eval(exact_np, x_ev, y_ev, N_ev):6.2f}')
print(f'true I(X;Y) = {mi_gauss(rho):.2f} nats')
```

在每一个批量大小上，学到的评论家都与精确评论家相符到百分之几奈特以内。因此，到真正 $1.96$ 奈特的剩余缺口完全属于该界，并随 $N$ 增大逐渐合拢，
直到两个评论家在 $N = 128$ 时都达到大约 $1.9$ 奈特。仔细看 $N = 8$：天花板 $\ln 8 = 2.08$ 已经坐在真值 $1.96$ 之上，
因此大约 $0.55$ 奈特的缺口并不是撞上天花板造成的。它是该界的光滑最小值松弛，:eqref:`eq_mdl-infonce-smooth-min`
预测大约 $0.6$ 奈特。当然，标量高斯对给评论家一个容易的任务；在高维，评论家近似误差不再可以忽略，而没有已知的真实值，两种误差来源无法拆开。

SimCLR 这类对比系统稍微改动评论家：它们把嵌入 $z_x$ 与 $z_y$ 归一化到单位长度，并把它们的余弦相似度（cosine similarity）
除以一个*温度*（temperature） $\tau$，令
$T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ :cite:`Chen.Kornblith.Norouzi.ea.2020`。
温度控制 softmax 把候选分开得有多锐，并且它自己引入第二个天花板。因为余弦相似度落在
$[-1, 1]$，任何两个得分之差不能超过 $2/\tau$，因此余弦评论家无论 $N$ 多大，永远不能认证 $2/\tau$ 奈特或更多
（练习 :exref:`ex_mdl-mutual-information-temperature`）：这在 $\tau = 0.5$ 时把该界封在 $4$ 奈特以下，
在 $\tau = 0.1$ 时封在 $20$ 奈特以下。因此，大的温度可以远在批量大小之前就把该界堵住。

实践中，我们该选哪个估计量？对共享至多几个奈特的一对一维或二维变量，最近邻计数是正确的工具：KSG 在那个区间里落在真值大约 $0.1$ 奈特以内。对高维向量，
本节没有一个估计量能准确测量大的互信息，因此问题从两个视图共享*多少*信息，转到*至少多少*。InfoNCE 可靠地回答那个问题：用内存允许的尽可能多的负例训练它，
并把 $\log N - \mathcal{L}_{\textrm{NCE}}$ 严格解释为下界。一个落在 $\log N$ 大约一奈特以内的读数，只告诉我们视图至少共享那么多，
而一个低读数可能只是反映一个弱评论家。至于
DV 与 NWJ，它们没有自己的甜点：在 $\log N$ 以下若干奈特、它们的批量估计仍然可信的地方，InfoNCE 几乎同样准确且稳定得多；再往上，它们典型的小批量会越过真值。

最后，更紧的下界并不自动产生更好的表征。:citet:`Tschannen.Djolonga.Rubenstein.ea.2020` 表明，下游（downstream）
任务表现与正在被最大化的互信息界的紧度相关很差：更松的界常常给出更强的表征，而编码器与评论家的架构选择至少与估计出的信息同样重要。于是两个根本问题仍然开放：
如何在高维可靠地估计大的互信息，以及为何最大化松的变分界仍然产生如此有效的表征。

## 小结

仅从有限样本，互信息只有在变量低维且共享信息不多时才能直接测量。超出那个区间，每个估计量都受它所能区分的结果数的对数约束：带 $b$ 个箱的直方图是 $\log b$，
KSG 最近邻计数大约是 $\log(n/m)$（在高维甚至远在那个天花板之下就饱和），而任何无分布假设下界是 $O(\log n)$。
变分方法通过最大化由解码器或评论家参数化的下界，绕开密度估计（density estimation）。InfoNCE，对比学习的交叉熵目标，方差低且表现良好，
在精确评论家下给出大约 $-\log(e^{-I} + 1/N)$，并且对 $N$ 个候选从不
超过 $\log N$。Donsker–Varadhan 与 NWJ 没有硬天花板，但它们的小批量估计只有在 $\log N$ 以下一两奈特时才仍然可靠。在我们的高斯基准上，
学到的双编码器评论家与精确点互信息评论家相符到百分之几奈特以内，确认观察到的缺口属于界本身。即便如此，一个信息界的紧度本身并不预测学到的表征的质量。

## 练习

1. **指数化点互信息的重尾。** ● 设 $(X, Y)$ 是相关系数为 $\rho$ 的高斯对，$I = -\tfrac{1}{2}\log(1 - \rho^2)$，且
   $Q = P_X \otimes P_Y$。在 $Q$ 下，$e^{\textrm{pmi}}$ 的均值对每个 $\rho$ 都是 $1$，
   尽管当 $\rho$ 接近 $1$ 时，典型的独立对有接近 $0$ 的
   $e^{\textrm{pmi}}$。
    1. 证明
       $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$，
       从而 $e^{\textrm{pmi}}$ 在 $Q$ 下的方差是 $e^{2I} - 1$。
       *提示：* 被积函数正比于一个精度矩阵（precision matrix）为 $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$ 的高斯密度，其中
       $\boldsymbol{\Sigma}$ 是该对的协方差（covariance），并且
       $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$。
    1. 一个批量的随机置换平均留下一个 $y$ 与它自己的 $x$ 配对。证明这样一个不动点（fixed point）给置换对上 $e^{\textrm{pmi}}$ 的批量均值加上 $e^{\textrm{pmi}}/N$，期望为 $e^{2I}/N$：在 $I = 2, 4, 6$、$N = 128$ 时为 $0.43$、$23$ 与 $1270$。为什么 `np.roll` 能避开这一点？
    1. 对 NWJ 评论家 $T^* = 1 + \textrm{pmi}$，证明当错配对是独立抽取时，批量估计的均值是 $I$，并且那时它的错配对项的方差是 $(e^{2I} - 1)/N$：在 $I = 2, 4, 6$、$N = 128$ 时标准差为 $0.65$、$4.8$ 与 $36$ 奈特。证明该单元的滚动对 $(x_j, y_{j+1})$ 在 $N \geq 3$ 时给出相同方差，尽管相邻项共享一个变量。*提示：* 对共享的那一对取条件。
   :exlabel:`ex_mdl-mi-estimation-heavy-tails`

1. **带高斯解码器的 Barber–Agakov。** 取相关系数为 $\rho$ 的标准二元高斯对，其信息是
   $-\tfrac{1}{2}\log(1 - \rho^2)$，以及解码器
   $q(x \mid y) = \mathcal{N}(x; a y, s^2)$，参数 $a \in \mathbb{R}$
   与 $s^2 > 0$。在界 :eqref:`eq_mdl-ba_bound` 里，使用微分熵 $h(X) = \tfrac{1}{2}\log(2\pi e)$。
    1. 把 :eqref:`eq_mdl-ba_bound` 的右边求值为 $a$ 与 $s^2$ 的函数。对两个参数最大化它，并证明最大值是真正的信息。
    1. 正文固定 $s^2 = 1$，这正是仅用平方误差训练所相当于的，并找到最好的界 $\rho^2/2$。证明它到真正信息的缺口是
       $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$，
       正如命题的证明所说它必须如此。当 $\rho \to 1$ 时，这个缺口如何变化？
    1. 设 $\hat{x}(y)$ 是 $X$ 的任何预测器，均方误差（mean squared error）为 $D$。用解码器 $\mathcal{N}(x; \hat{x}(y), D)$ 证明
       $I(X; Y) \geq -\tfrac{1}{2}\log D$。当 $X \sim \mathcal{N}(0, v)$ 时，相应的界是什么？把它与 :numref:`subsec_mdl-rate-distortion` 里 $D < v$ 时的高斯率失真（rate–distortion）函数 $R(D) = \tfrac{1}{2}\log(v/D)$ 比较，那是 $X$ 的任何描述要达到平方误差 $D$ 所需的最少信息。
   :exlabel:`ex_mdl-mutual-information-ba-gaussian-decoder`

1. **余弦评论家的温度。** SimCLR 风格的系统用 $T(x, y) = s(x, y)/\tau$ 给候选打分，其中
   $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ 是余弦相似度，$\tau > 0$ 是温度。对一个锚点 $x$，写下
   $s_j = s(x, y_j)$，其中 $y_1 = y^+$ 是正例，并令 $\ell$ 为期望 :eqref:`eq_mdl-infonce_def` 里面的损失。
    1. 证明
       $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$，
       从而对每个 $N$ 有 $\hat{I}_{\textrm{NCE}} < 2/\tau$。对 $N = 4096$
       与 $\tau \in \{1, 0.5, 0.1\}$ 求值天花板 $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$（你应当得到大约 $2.0$、$4.0$ 与
       $8.3$ 奈特）。何时是温度而不是批量大小限制该界？
    1. 证明对每个负例
       $j \geq 2$ 有 $\partial \ell / \partial s_j = p_j/\tau$，其中 $p_j$ 是候选 $j$ 的 softmax 概率。
       用 $p_j$ 表示 $\partial \ell / \partial s_1$。
    1. 证明当 $\tau \to 0$ 时 $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$，并且

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       在每个极限里，哪些负例驱动梯度（gradient）
       :cite:`Wang.Liu.2021`？
   :exlabel:`ex_mdl-mutual-information-temperature`

1. **来自样本的熵界。** ●
   :numref:`subsec_mdl-mi-distribution-free` 非正式地陈述了
   :citet:`McAllester.Stratos.2020` 的定理，并对熵证明了它的一个版本；本题收紧并应用那个证明。
   从一个离散分布 $p$ 抽取 $n$ 个独立同分布值的样本
   $S$。$S$ 的*型*记录，对每个 $i \geq 1$，$S$ 里有多少个不同的值恰好出现
   $i$ 次；它忘掉这些值是哪些。令 $B$ 为型的一个函数，它是每个离散分布的下置信界：
   $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$ 对每个
   $p$ 成立。令 $\mathcal{T}_0$ 为 $n$ 个不同值的样本的型。
    1. 正文把保证用到 $n^2$ 个值上的均匀分布。证明任何整数 $M \geq n^2/1.9$ 同样可用，从而
       $B(\mathcal{T}_0) \leq \log M$。这比 $2 \log n$ 改进了多少？
    1. 令 $p$ 在 $M = 2^{256}$ 个值上均匀。$n$ 必须多大，$2 \log n$ 才能达到 $H(p)$？这对从样本测量密码学密钥的熵说明什么？
   :exlabel:`ex_mdl-mutual-information-entropy-bounds-samples`

1. **最优 InfoNCE 评论家。** ● 对一个锚点 $x$ 与一个袋
   $v = (y_1, \ldots, y_N)$，其中 $y_1 = y^+$，写下
   $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$，
   于是 :eqref:`eq_mdl-infonce_def` 的 $\mathcal{L}_{\textrm{NCE}}$ 是它的期望。
    1. 证明把 $T(x, y)$ 换成 $T(x, y) + c(x)$，对任何函数
       $c$，都不改变 $\mathcal{L}_{\textrm{NCE}}$。
    1. 打乱袋，使正例坐在均匀随机的位置 $J$，其余 $N - 1$ 个位置放负例。证明

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       用 Gibbs 不等式得出，每个评论家
       $T(x, y) = \textrm{pmi}(x, y) + c(x)$ 都最小化
       $\mathcal{L}_{\textrm{NCE}}$。
    1. 对这个评论家，证明

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       用大数定律论证，当 $I(X;Y)$ 有限时，修正随 $N \to \infty$ 趋于零。在 $\rho = 0.99$ 与 $N = 8$ 用蒙特卡洛（Monte Carlo）求值该修正，并把它与 :numref:`subsec_mdl-infonce-learned-critic` 里精确评论家的值（大约 $1.4$）与真值（$1.96$）之间的缺口比较。
    1. 近似 :eqref:`eq_mdl-infonce-smooth-min` 把负例在平均中的份额换成 $1$，并把 $\textrm{pmi}(x, y^+)$ 换成
       $I$。用 Jensen 不等式证明第一次替换降低估计，第二次抬高它。在 :numref:`subsec_mdl-infonce-ceiling` 的表里，两者中哪一个胜出？
   :exlabel:`ex_mdl-mutual-information-optimal-critic`

1. **批量内负例与对称损失。**
   :numref:`subsec_mdl-infonce-learned-critic` 的单元给 $N$ 个独立对 $(x_i, y_i)$ 的一个批量的全部 $N \times N$ 对打分，并用第 $i$ 行的非对角元作为锚点 $x_i$ 的负例。
    1. 证明每一行满足 InfoNCE
       命题的假设：它的候选 $y_j$，$j \neq i$，是从 $P_Y$ 抽出、且独立于 $(x_i, y_i)$ 的。得出平均行损失
       $\mathcal{L}$ 在期望上认证 $I(X; Y) \geq \log N - \mathcal{L}$。
    1. 各行共享候选，因此它们的损失是相依的。这是否影响该界的有效性、平均行损失的期望，或它的方差？
    1. CLIP 使用对称损失，即按行与按列交叉熵的平均。证明它以同样方式给出 $I(X; Y)$ 的界，并有相同的天花板 $\log N$。
    1. 联合评论家 $T(x, y)$，即施加到拼接对上的网络，对一个批量的得分需要 $N^2$ 次网络求值，而可分离评论家 $g(x)^\top h(y)$ 需要 $2N$。对 CLIP 的 $N = 32{,}768$ 批量求值这两个计数。可分离评论家不能表示该对的每一个函数。证明高斯对的点互信息可用三维嵌入分离，而对 InfoNCE 两维就够。
   :exlabel:`ex_mdl-mi-estimation-in-batch-negatives`

1. **作为移位 PMI 的负采样。** ● 带负采样（negative sampling）的跳元模型（skip-gram），即 word2vec 的训练方法，用中心词（center word） $w$ 与上下文词（context word） $o$ 的向量内积
   $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ 给它们打分。它学会把语料库（corpus）里出现的对，
   与上下文词是从分布 $P$ 抽出的 $K$ 个噪声词（noise word）之一的对区分开。令 $p(w, o)$ 为该对在语料库全部（中心，上下文）对中的频率，
   边缘为 $p(w)$ 与 $p(o)$。对语料库取平均，损失是

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   其中 $\sigma(s) = 1/(1 + e^{-s})$ 是 sigmoid。假定嵌入有足够维数，使每个得分 $s(w, o)$ 可以独立选取。
    1. 证明 $\ell$ 在
       $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$ 处最小，当 $P$ 是一元语法（unigram）分布
       $p(o)$ 时，它等于 $\textrm{pmi}(w, o) - \log K$ :cite:`Levy.Goldberg.2014`。
    1. word2vec 以正比于计数的 $0.75$ 次幂的概率抽取噪声词。证明那时 $s^*$ 与
       $\textrm{pmi}(w, o) - \log K$ 相差一个只依赖 $o$ 的项。
       对哪些上下文词这一项为负？它如何作用于稀有词对，例如 :numref:`sec_mdl-mutual-information` 的练习
       :exref:`ex_mdl-mutual-information-rare-pairs` 里的 “sri lanka”？
    1. 把 $s^*$ 与练习
       :exref:`ex_mdl-mutual-information-optimal-critic`b 的最优 InfoNCE 评论家比较。为什么负采样的二分类（binary classification）固定了 InfoNCE 留下自由的那个加性项？
   :exlabel:`ex_mdl-mutual-information-negative-sampling-pmi`

1. [extended] **小规模上的压缩阶段。** ●●
   :citet:`Shwartz-Ziv.Tishby.2017` 在 $12$ 比特的 $4096$ 个二元输入模式上，
   研究宽度为 12-10-7-5-4-3-2 的全连接（fully connected） tanh 网络。对每个隐藏层 $Z$，
   他们把每个单元的激活分进 $[-1, 1]$ 的 $30$
   个等区间，并从分箱值计算 $I(X;Z)$ 与 $I(Y;Z)$。:numref:`subsec_mdl-compression-debate`
   描述了关于他们所报告压缩阶段的争论。
    1. 令 $X$ 在 $4096$ 个模式上均匀，并令 $Z_{\textrm{bin}}$
       为确定性网络的分箱层。证明 $I(X;Z)$ 的分箱估计等于 $H(Z_{\textrm{bin}})$，并且从不
       超过 $\ln 4096 \approx 8.32$ 奈特。它在训练中何时下降？
    1. 固定一个随机向量 $\mathbf{w} \in \mathbb{R}^{12}$，并当 $\mathbf{w}^\top \mathbf{x}$ 超过它在 $4096$
       个模式上的中位数时令 $Y = 1$。用 SGD 与交叉熵损失，在模式的随机 $85\%$ 上训练该 tanh 网络，对其两个输出单元做 softmax。画出每个隐藏层在训练过程中于信息平面（information plane） $\big(I(X;Z), I(Y;Z)\big)$ 上的轨迹。
    1. 用 ReLU 隐藏单元重复 (b)，把每个单元分进 $0$ 与该次运行中它最大激活之间的 $30$ 个等区间。
    1. 记录训练中 $|z| > 0.99$ 的 tanh 单元的比例。(b) 里分箱 $I(X;Z)$ 的下降是否跟踪这一比例？在 (c) 里更换激活后，关于压缩的哪些结论仍然成立
       :cite:`Saxe.Bansal.Dapello.ea.2018`？
   :exlabel:`ex_mdl-mutual-information-compression-phase`

[讨论](https://d2l.discourse.group/t/36866)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.7]{.kicker}

从样本估计互信息（Estimating Mutual Information from Samples）
<br>**直方图与秩次 · KSG 最近邻 · McAllester–Stratos 天花板 · DV 与 NWJ 界 · InfoNCE**
:::
:::

::: {.slide title="InfoNCE 为何至多报告 ln N 奈特（Why InfoNCE Reports at Most ln N Nats）"}
[动机：对比学习与测量（Motivation: Contrastive Learning vs. Measurement）]{.kicker}

在自监督学习（self-supervised learning）的对比学习（SimCLR、CLIP、CPC）里，
网络用 $N$ 路交叉熵损失 $\mathcal{L}_{\textrm{NCE}} \ge 0$，
给锚点视图 $x$ 对照它的正例搭档 $y^+$ 与 $N - 1$ 个负例干扰项打分：

$$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le \log N$$

- **$\log N$ 的批量大小天花板：** 在 $N = 128$ 个候选时，$\hat{I}_{\textrm{NCE}}$ 永远不能超过 $\ln 128 = 4.85\text{ 奈特}$，即便两个视图共享 $50\text{ 奈特}$ 的信息——从 $128$ 个候选里认出 $1$ 个搭档，至多证明 $\ln 128\text{ 奈特}$。
- **基于样本的互信息的两种不同范式：**
  1. **直接的非参数计数（直方图与 KSG）：** 在箱或自适应邻居盒子里计数点；对小的 $I$，在 $1\text{--}2$ 维准确，但在高维失效。
  2. **变分下界（Barber–Agakov、DV、NWJ、InfoNCE）：** 训练一个辅助解码器或评论家 $T(x, y)$，
去最大化 $I(X; Y)$ 的一个有保证的总体下界。
:::

::: {.slide title="基准：高斯对与指数点互信息的尾（Benchmark: The Gaussian Pair and Exp-PMI Tails）"}
[真实值与重尾比值（Ground Truth & Heavy-Tailed Ratios）]{.kicker}

为对照精确真实值测试估计量，我们使用相关系数为 $\rho$ 的标准二元高斯对 $(X, Y)$，其中 $I(X; Y) = -\tfrac12\log(1 - \rho^2)$，
点互信息是二次的：

$$\textrm{pmi}(x, y) = \log\frac{p(x, y)}{p(x)p(y)} = -\frac{1}{2}\log(1 - \rho^2) - \frac{x^2 - 2\rho xy + y^2}{2(1 - \rho^2)} + \frac{x^2 + y^2}{2}$$

- **两条基本恒等式：** 在联合抽取 $(x, y) \sim P_{X,Y}$ 下，$\mathbb{E}_{P_{X,Y}}[\textrm{pmi}(x, y)] = I(X; Y)$。在独立抽取 $(x, y) \sim P_X \otimes P_Y$ 下（通过把 $y$ 滚动一个编号形成），$\mathbb{E}_{P_X \otimes P_Y}[e^{\textrm{pmi}(x, y)}] = 1$，但它的方差 $\textrm{Var}_{P_X \otimes P_Y}(e^{\textrm{pmi}}) = e^{2I} - 1$ 随 $I$ 爆炸。

@!mdl-mi-estimation-estimating-mutual-information-2
:::

::: {.slide title="插入直方图：两种竞争偏差（Plug-In Histograms: Two Competing Biases）"}
[粗分箱与有限样本噪声（Coarse Binning vs. Finite-Sample Noise）]{.kicker}

把每一轴分成 $b$ 个等宽箱，并对 $b \times b$ 经验频率表应用离散互信息，触发两种方向相反的误差，外加一个硬的 $\log b$ 天花板：

- **向下的数据处理偏差（粗箱）：** 由数据处理不等式，$I(X_{\textrm{bin}}; Y_{\textrm{bin}}) \le I(X; Y)$。当箱宽（$\approx 9/b$）超过条件散布 $\sqrt{1 - \rho^2}$（$\rho = 0.99$ 时为 $0.14$）时，分箱毁掉精细依赖。
- **向上的有限样本偏差（细箱）：** 经验格子频率在独立附近随机涨落，而因为 $D_{\textrm{KL}} \ge 0$，抽样噪声总是伪装成正的互信息。

@!mutual-information-gaussian-binned
:::

::: {.slide title="坐标敏感与基于秩次的分箱（Coordinate Sensitivity and Rank-Based Binning）"}
[修好一维里的网格扭曲（Fixing Grid Distortion in 1D）]{.kicker}

尽管真正的 $I(X; Y)$ 对任何双射 $X \mapsto \phi(X)$ 不变，把 $X$ 立方成 $X \mapsto X^3$ 把样本范围拉到 $\pm 90$，
并把 $90\%$ 的点挤进 $2$–$3$ 个等宽箱。对排序后的**秩次**分箱，恢复单调映射下的精确不变性：

@!mdl-mutual-information-mutual-information-as-nonlinear-correlation-2

::: {.d2l-note .warn}
**直方图为何停在 $d = 2$：** 对两个 $d$ 维向量、每轴 $b = 10$ 个箱，
联合网格有 $b^{2d} = 10^{2d}$ 个格子（$d = 5$ 时 $10^{10}$ 个格子），几乎每个格子都是空的。
:::
:::

::: {.slide title="KSG 自适应最近邻估计量（The KSG Adaptive Nearest-Neighbor Estimator）"}
[局部 Chebyshev 盒子与条带（Local Chebyshev Boxes & Strips）]{.kicker}

**Kraskov–Stögbauer–Grassberger（KSG）** 估计量用适应样本密度的局部盒子替换固定网格：

::: {.cols .vc}
::: {.col}
- **联合 Chebyshev（$\ell_\infty$）盒子：** 围绕点 $i$，在 $\max(\|x - x_i\|_\infty, \|y - y_i\|_\infty)$ 下找到到它第 $m$ 个最近邻的距离 $r_i$，围住联合质量的比例 $\approx m/n$。
- **完全相同半径 $r_i$ 上的边缘条带：** 计数满足 $\|x_j - x_i\|_\infty < r_i$ 的点 $n_x^{(i)}$，以及满足 $\|y_j - y_i\|_\infty < r_i$ 的 $n_y^{(i)}$。边长 $(2r_i)$ 在比值 $\frac{m/n}{(n_x/n)(n_y/n)}$ 里相消。
- **双伽马偏差修正（$\psi = \Gamma'/\Gamma$）：**
  $$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \overline{\psi(n_x + 1) + \psi(n_y + 1)}$$
:::

::: {.col .fig}
@fig:mdl-it-ksg-box
:::
:::
:::

::: {.slide title="实现 KSG 并证明它的样本天花板（Implementing KSG and Proving Its Sample Ceiling）"}
[精确的双伽马上界（Exact Digamma Upper Bound）]{.kicker}

因为半宽为 $r_i$ 的联合 $\ell_\infty$ 盒子内部严格的每个点都满足 $\|x_j - x_i\|_\infty < r_i$ 与 $\|y_j -
y_i\|_\infty < r_i$，两个边缘条带都至少持有 $m - 1$ 个点（$n_x^{(i)}, n_y^{(i)} \ge m - 1$）。因为 $\psi$ 递增：

$$\hat{I}_{\textrm{KSG}} \le \psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m) \approx \log\frac{n}{m} \quad (\text{attained when } Y = X)$$

@mdl-mutual-information-the-curse-of-estimation
:::

::: {.slide title="KSG 为何在更高维失效（Why KSG Breaks Down in Higher Dimensions）"}
[维数灾难（The Curse of Dimensionality）]{.kicker}

在 $\rho = 0.9$ 高斯对的 $d$ 个独立副本上（真正的 $I = 0.830\,d\text{ 奈特}$），KSG（$n = 2{,}000, m = 5$）
在 $d \le 2$ 时准确，但对 $d \ge 8$ 停滞在 $3\text{ 奈特}$ 以下——远低于它 $6.09$ 奈特的样本天花板：

@!mdl-mi-estimation-ksg-in-dimension

- **局部恒定的几何失效：** 在 $2d$ 维捕获样本比例 $m/n = 0.0025$，需要一个沿每一轴跨越 $(m/n)^{1/(2d)}$ 的盒子（$d = 1$ 时 $5\%$，到 $d = 16$ 跳到 $83\%$），把宽 $7\%$ 的条件带抹开。
:::

::: {.slide title="McAllester–Stratos 无分布假设极限（The McAllester–Stratos Distribution-Free Limit）"}
[四步碰撞证明（Four-Step Collision Proof）]{.kicker}

::: {.cols .vc}
::: {.col}
- **定理（McAllester 与 Stratos，2020）：** 任何满足对所有分布 $\Pr(B(S_n) \le I(X; Y)) \ge 0.95$ 的无分布假设估计量 $B(S_n)$，都被封顶在 $\mathcal{O}(\log n)$（$\approx 2\log n$）。
- **生日碰撞证明：** 在 $M = n^2$ 个均匀符号上（$H = 2\log n$），全部 $n$ 次抽取以概率 $> 1/2$ 互不相同，迫使任何对标签不变的界在*每一个*无碰撞样本上输出 $\le 2\log n$。
:::

::: {.col .fig .big}
@fig:ch37-info-mcallester-stratos-wall
:::
:::
:::

::: {.slide title="化解深度网络压缩之争（Resolving the Deep Network Compression Debate）"}
[分箱激活实际在度量什么（What Binned Activations Actually Measure）]{.kicker}

::: {.cols .vc}
::: {.col}
在确定性网络里，分箱激活 $Z_{\textrm{bin}} = f_{\textrm{bin}}(X)$ 有 $H(Z_{\textrm{bin}} \mid X) = 0$，
因此：

$$I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}}) - H(Z_{\textrm{bin}} \mid X) = H(Z_{\textrm{bin}})$$

- **饱和与真正的互信息：** 随着权重增长，$\tanh(z)$ 在 $\pm 1$ 附近饱和，把输入塌进两个极端直方图箱并降低 $H(Z_{\textrm{bin}})$，而 ReLU 不饱和，真正未分箱的 $I(X; Z)$ 从不下降。
:::

::: {.col .fig}
@fig:ch37-info-tishby-tanh-binning
:::
:::
:::

::: {.slide title="变分下界：估计即优化（Variational Lower Bounds: Estimation as Optimization）"}
[Poole 等人的统一框架（Poole et al. Unified Framework）]{.kicker}

::: {.cols .vc}
::: {.col}
- **Barber–Agakov（BA）：** 用归一化解码器 $q(x \mid y)$ 认证 $I(X; Y) \ge H(X) + \mathbb{E}[\log q(x \mid y)]$。
- **Donsker–Varadhan（DV / MINE）与 NWJ：** 使用无约束的标量评论家 $T(x, y)$（$T^* = \textrm{pmi} + c$），但承受 $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$。
- **InfoNCE（对比）：** 在 $N$ 个批量内候选上归一化 $e^{T(x,y)}$，用一个光滑的 $\log N$ 天花板换取低方差。
:::

::: {.col .fig .big}
@fig:ch37-info-variational-mi-bounds
:::
:::
:::

::: {.slide title="Barber–Agakov 变分解码器界（The Barber–Agakov Variational Decoder Bound）"}
[重建认证信息（Reconstruction Certifies Information）]{.kicker}

在 $I(X; Y) = H(X) - H(X \mid Y) = H(X) + \mathbb{E}[\log p(x \mid y)]$ 里，
用任何易处理的解码器 $q(x \mid y)$ 替换未知的真正后验 $p(x \mid y)$，得到 **Barber–Agakov 界**（2003）：

$$I(X; Y) \ge H(X) + \mathbb{E}_{(x, y) \sim P_{X,Y}}\big[\log q(x \mid y)\big] = \mathbb{E}_{(x, y) \sim P_{X,Y}}\!\left[\log\frac{q(x \mid y)}{p(x)}\right]$$

- **精确松弛：** 从 $I(X; Y)$ 减去该界，留下 $\mathbb{E}_{y \sim P_Y}\big[D_{\textrm{KL}}(p(\cdot \mid y) \,\|\, q(\cdot \mid y))\big] \ge 0$，它消失当且仅当 $q(x \mid y) = p(x \mid y)$。
- **固定方差均方误差解码器的代价：** 在我们的单位方差高斯对上（$h(X) = \tfrac12\log(2\pi e)$），固定方差的高斯解码器 $q(x \mid y) = \mathcal{N}(x; ay, 1)$ 在 $a^* = \rho$ 处认证 $\tfrac12 - \tfrac12\mathbb{E}[(X - aY)^2] = \rho^2/2$——在 $\rho = 0.9$ 时只捕获 $0.830\text{ 奈特}$ 中的 $0.405$，并且当 $\rho \to 1$ 时从不
  超过 $0.5\text{ 奈特}$。
:::

::: {.slide title="Donsker–Varadhan（DV）与 MINE 评论家界（The Donsker–Varadhan (DV) and MINE Critic Bound）"}
[没有 H(X) 的指数倾斜（Exponential Tilting Without H(X)）]{.kicker}

::: {.cols .vc}
::: {.col}
在倾斜密度 $\tilde{q}(x) = q(x)e^{T(x)} / Z$（$Z = \mathbb{E}_Q[e^T]$）下，
DV 缺口等于 $D_{\textrm{KL}}(P \| \tilde{Q}) \ge 0$：

$$D_{\textrm{KL}}(P \| Q) \ge \mathbb{E}_{P}[T] - \log \mathbb{E}_{Q}\big[e^T\big]$$

- **MINE 专门化：** 令 $P = P_{X,Y}$ 且 $Q = P_X \otimes P_Y$，在 $T^*(x, y) = \textrm{pmi}(x, y) + c$ 处达到 $I(X; Y)$。
- **NWJ 线性化：** 应用 $\log Z \le Z/e$ 得到 $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$（在小批量上无偏，在 $T^* = 1 + \textrm{pmi}$ 处紧）。
:::

::: {.col .fig}
@fig:ch37-info-dv-nwj-tilting
:::
:::
:::

::: {.slide title="NWJ 界：无偏的批量估计（The NWJ Bound: Unbiased Batch Estimates）"}
[把对数线性化（Linearizing the Logarithm）]{.kicker}

在 Donsker–Varadhan 里，$-\log \mathbb{E}_Q[e^T]$ 中外面的对数使小批量估计 $\overline{T} - \log
\overline{e^T}$ **向上有偏**（由 Jensen 不等式，$\mathbb{E}[\log \overline{e^T}] < \log
\mathbb{E}[e^T]$）。应用切线不等式 $\log Z \le Z/e$（在 $Z = e$ 处紧），把第二项线性化成 **NWJ 界**（Nguyen、
Wainwright 与 Jordan，2010）：

$$I(X; Y) \ge \mathbb{E}_{P_{X,Y}}\big[T(x, y)\big] - e^{-1}\mathbb{E}_{P_X \otimes P_Y}\big[e^{T(x, y)}\big]$$

- **与 §{sec_mdl-divergences-distances} 的 $f$-GAN 对偶的联系：** 写下 $e^{-1}\mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ 表明，NWJ 恰好是 $f(u) = u\log u$（$f^*(t) = e^{t-1}$）的 Fenchel–Young 评论家界 $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$。
- **钉住的加性常数：** 与 DV 不同，平移 $T$ 会改变 $\log Z - Z/e$；NWJ 唯一地在 $T^*(x, y) = 1 + \textrm{pmi}(x, y)$ 处达到等式 $I(X; Y)$（那里 $Z = \mathbb{E}_Q[e^{1+\textrm{pmi}}] = e$）。
- **无偏但重尾：** 因为没有 $\log$ 包住期望，NWJ 的小批量平均严格无偏，却承受爆炸的方差 $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$。
:::

::: {.slide title="InfoNCE：作为互信息界的对比检索（InfoNCE: Contrastive Retrieval as an MI Bound）"}
[批量内 softmax 分类（In-Batch Softmax Classification）]{.kicker}

InfoNCE（van den Oord 等人，2018）不对未归一化的指数 $e^{T(x, y)}$ 取平均，
而是在 $N$ 个候选的一个袋*内部*归一化 $e^{T}$——一个从 $p(y \mid x)$ 抽出的正例搭档 $y_1 = y^+$，
以及从 $P_Y$ 独立同分布抽出的 $N - 1$ 个负例 $y_{2:N}$：

::: {.cols .vc}
::: {.col}
- **对比交叉熵损失：**
  $$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\!\left[\log\frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^N e^{T(x, y_j)}}\right]$$
- **互信息下界：**
  $$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le I(X; Y)$$
- 自归一化的 softmax 使每个批量项至多是 $\log N$（比值 $\gamma$ 落在 $(0, N]$）。
:::

::: {.col .fig}
@fig:mdl-it-infonce-pos-neg
:::
:::
:::

::: {.slide title="InfoNCE 下界的三步证明（Three-Step Proof of the InfoNCE Lower Bound）"}
[对 N 个候选的袋应用 Barber–Agakov（Barber–Agakov on a Bag of N Candidates）]{.kicker}

::: {.cols .vc}
::: {.col}
对袋 $V = (Y_1, \ldots, Y_N)$，其中 $Y_1 = Y^+$ 且 $Y_{2:N} \sim P_Y^{\otimes(N-1)}$：

$$I(X; Y) = I(X; V) \ge \mathbb{E}\!\left[\log\frac{q(V \mid X)}{p(V)}\right] = \log N - \mathcal{L}_{\textrm{NCE}}$$

- **为何有效：** 独立负例增加零互信息（$I(X; V) = I(X; Y_1)$），并且由 $p(v) = \prod_j p_Y(y_j)$ 的置换对称性，$q(v \mid x) = p(v)\frac{N e^{T(x,y_1)}}{\sum_j e^{T(x,y_j)}}$ 积分为 $1$。
:::

::: {.col .fig}
@fig:ch37-info-infonce-bag-proof
:::
:::
:::

::: {.slide title="InfoNCE 为何光滑地弯到它的 ln N 天花板之下（Why InfoNCE Bends Smoothly Below Its ln N Ceiling）"}
[精确评论家的松弛分析（Exact Critic Slack Analysis）]{.kicker}

任何评论家 $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$ 都最小化 InfoNCE。
把 $T = \textrm{pmi}$ 代入 $\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}$，
揭示它的精确总体松弛：

$$\hat{I}_{\textrm{NCE}} = I(X; Y) - \mathbb{E}\!\left[\log\!\left(\frac{1}{N}e^{\textrm{pmi}(x, y^+)} + \frac{1}{N}\sum_{j=2}^N e^{\textrm{pmi}(x, y_j)}\right)\right]$$

- **光滑最小值近似：** 在分母平均里，$N - 1$ 个独立负例每一个的期望是 $\mathbb{E}[e^{\textrm{pmi}(x, y_j)}] = 1$，而典型的正例对贡献 $\frac{1}{N}e^{\textrm{pmi}(x, y^+)} \approx \frac{e^I}{N}$：
  $$\hat{I}_{\textrm{NCE}} \approx I - \log\!\left(1 + \frac{e^I}{N}\right) = -\log\!\left(e^{-I} + \frac{1}{N}\right)$$
- **InfoNCE 为何早早弯曲：** 正好在 $I = \log N$（那里 $e^I/N = 1$）时，正例与 $N-1$ 个负例对分母贡献相等，留下 $\hat{I}_{\textrm{NCE}} \approx \log N - \ln 2$（落到天花板之下 $0.69\text{ 奈特}$）。
:::

::: {.slide title="在不同 N 上模拟光滑的 InfoNCE 天花板（Simulating the Smooth InfoNCE Ceiling Across N）"}
[批量大小 N = 16、128、1024（Batch Sizes N = 16, 128, 1024）]{.kicker}

用精确评论家 $T^* = \textrm{pmi}$，对 $N \in \{16, 128, 1024\}$ 扫过真正的 $I(X; Y) \in [0.25, 7]$，
确认每条曲线都在 $0.1\text{ 奈特}$ 以内跟随光滑最小值 $-\log(e^{-I} + 1/N)$：

@!mutual-information-log-n-ceiling
:::

::: {.slide title="DV 与 NWJ 界里的饥饿批量与命中批量（Starved vs. Hit Batches in DV and NWJ Bounds）"}
[未归一化评论家为何在 ln N 之上爆炸（Why Unnormalized Critics Explode Above ln N）]{.kicker}

::: {.cols .vc}
::: {.col}
- **$P_X \otimes P_Y$ 下的稀有对抽奖：** 一个可信的对（$\textrm{pmi} \approx I$，权重 $e^I$）以概率 $\sim e^{-I}$ 偶然出现，因此 $N$ 个负例的批量平均看到 $N e^{-I}$ 次命中。
- **饥饿批量与命中批量（$I > \log N \implies N e^{-I} < 1$）：** 大多数批量是*饥饿*的（$\overline{e^{\textrm{pmi}}} \ll 1$），使 DV 与 NWJ 狂野地越过 $I$，而稀有的*命中*批量以标准差 $\sqrt{(e^{2I}-1)/N}$ 爆炸。
:::

::: {.col .fig .big}
@fig:ch37-info-starved-vs-hit-batches
:::
:::
:::

::: {.slide title="在精确评论家上比较 DV、NWJ 与 InfoNCE（Comparing DV, NWJ, and InfoNCE on Exact Critics）"}
[200 个批量的四分位实验（200-Batch Quartile Experiment）]{.kicker}

用精确评论家评估 $200$ 个大小为 $N = 128$ 的批量，显示 DV 与 NWJ 一旦 $I > 3$ 就不稳定，
而 InfoNCE 保持四分位距低于 $0.1\text{ 奈特}$：

@!mutual-information-perfect-critic-bounds[out=2]
:::

::: {.slide title="在精确评论家上比较 DV、NWJ 与 InfoNCE（续）（Comparing DV, NWJ, and InfoNCE on Exact Critics (cont.)）"}
[200 个批量的四分位实验（200-Batch Quartile Experiment）]{.kicker}

图背后的中位数与四分位距；最后两列给出错配对上 $e^{\textrm{pmi}}$ 均值 $< 0.1$ 的批量比例，
以及持有一个 $e^{\textrm{pmi}} \ge N$ 的错配对的批量比例：

@!mutual-information-perfect-critic-bounds[out=1]
:::

::: {.slide title="训练一个双编码器对比评论家（Training a Dual-Encoder Contrastive Critic）"}
[可分离内积架构（Separable Inner-Product Architecture）]{.kicker}

实践中 $\textrm{pmi}(x, y)$ 未知。SimCLR 与 CLIP 这类系统训练一个**可分离双编码器评论家** $T(x, y) = g(x)^\top
h(y)$，嵌入 $g, h : \mathcal{X} \to \mathbb{R}^d$，
通过一次矩阵乘积计算全部 $N \times N$ 个批量内得分（$2N$ 次编码器前向，而不是 $N^2$ 次）：
:::

::: {.slide title="训练一个双编码器对比评论家（续）（Training a Dual-Encoder Contrastive Critic (cont.)）"}
[可分离内积架构（Separable Inner-Product Architecture）]{.kicker}

@mdl-mi-estimation-training-a-critic-2
:::

::: {.slide title="用 InfoNCE 训练双编码器评论家（Training the Dual-Encoder Critic With InfoNCE）"}
[可分离内积架构（Separable Inner-Product Architecture）]{.kicker}

@mutual-information-infonce-train
:::

::: {.slide title="把评论家误差与界的松弛拆开（Disentangling Critic Error from Bound Slack）"}
[学到的评论家与精确评论家跨批量大小（Learned vs. Exact Critic Across Batch Sizes）]{.kicker}

在 $\rho = 0.99$（$I = 1.96\text{ 奈特}$）的留出批量上，把我们训练好的双编码器评论家与精确点互信息评论家一起评估，把网络近似误差与界的松弛分开：

@!mdl-mi-estimation-training-a-critic-3

- **界的松弛与温度天花板：** 学到的评论家在每个 $N$ 上都与精确评论家相符到 $0.02\text{ 奈特}$ 以内，证明 $N = 8$（$\ln 8 = 2.08 > 1.96$）时大约 $1.4\text{ 奈特}$ 的读数是纯粹的光滑最小值松弛。此外，对余弦相似度 $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau \in [-1/\tau, 1/\tau]$，得分缺口至多是 $2/\tau$，施加第二个天花板 $\hat{I}_{\textrm{NCE}} < 2/\tau$。
:::

::: {.slide title="互信息估计与学习的实用指南（Practical Guidelines for MI Estimation & Learning）"}
[何时计数、何时给界（When to Count vs. When to Bound）]{.kicker}

在研究与工程里，你该如何选择并解释一个互信息估计量？

- **低维（$d \le 2$）与中等依赖（$I \lesssim 4\text{ 奈特}$）：** 用 **KSG 最近邻**（或一维的秩次直方图）做直接、无需调节的非参数测量，误差在 $\sim 0.1\text{ 奈特}$ 以内。
- **高维表征（$d \gg 2$）：** 由于 $\mathcal{O}(\log n)$ 的 McAllester–Stratos 障碍以及盒子的指数增长，直接估计不可能。用带大负例池 $N$ 的 **InfoNCE**，并把 $\log N - \mathcal{L}_{\textrm{NCE}}$ 严格解释为认证的下界。
- **当 $I \gtrsim \log N - 2$ 时避免未归一化的指数评论家（DV / NWJ）：** 它们在小批量上显得能报告高于 $\log N$ 的值，是饥饿批量向上偏差以及 $\mathcal{O}(e^I/\sqrt{N})$ 标准差的假象。
- **更多互信息并不总是更好的表征（Tschannen 等人，2020）：** 下游线性探针（linear probe）准确率强烈依赖编码器的归纳偏置（inductive bias）与评论家温度 $\tau$，常常在更松的互信息界下达到峰值。
:::

::: {.slide title="概念检查：KSG、温度与界的松弛（Concept Check: KSG, Temperature, and Bound Slack）"}
[检验你的理解（Check Your Understanding）]{.kicker}

检验你对互信息估计与对比界的掌握：

1. **确定性副本上的 KSG：** 你在连续对 $Y = X \sim \mathcal{N}(0, 1)$（真正的 $I(X; Y) = \infty$）的 $n = 2{,}000$ 个样本上，用 $m = 5$ 个邻居运行 KSG。KSG 返回什么数值，为什么？
2. **余弦温度天花板：** 在批量大小 $N = 256$、余弦评论家 $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau$、其中 $\mathrm{sim} \in [-1, 1]$ 的 SimCLR 里，无约束评论家与温度 $\tau = 0.5$ 时，$\hat{I}_{\textrm{NCE}}$ 最大可能是多少？
3. **诊断对比缺口：** 在真正 $I(X; Y) = 1.96\text{ 奈特}$ 的数据集上，你训练好的 InfoNCE 评论家在 $N = 8$（$\ln 8 = 2.08\text{ 奈特}$）报告 $\hat{I}_{\textrm{NCE}} = 1.40\text{ 奈特}$。尽管 $\ln 8 > 1.96$，它为何短了 $0.56\text{ 奈特}$？
:::

::: {.slide title="概念检查：KSG、温度与界的松弛（续）（Concept Check: KSG, Temperature, and Bound Slack (cont.)）"}
[检验你的理解（Check Your Understanding）]{.kicker}

::: {.d2l-note}
**答案：**

1. **KSG 天花板：** 当 $Y = X$ 时，联合 Chebyshev 距离等于边缘距离，因此每个边缘条带只持有盒子内部的 $m - 1 = 4$ 个点，返回 $\psi(2000) - \psi(5) = 6.09\text{ 奈特} \approx \ln(400)$。
2. **温度与批量天花板：** 无约束评论家被封顶在 $\ln 256 = 5.55\text{ 奈特}$。在 $\mathrm{sim} \in [-1, 1]$ 与 $\tau = 0.5$ 时，得分之差至多 $2/\tau = 4$，因此 $\mathcal{L}_{\textrm{NCE}} \ge \ln(1 + 255 e^{-4}) = 1.74$，且 $\hat{I}_{\textrm{NCE}} \le 5.55 - 1.74 = 3.81 < 2/\tau = 4\text{ 奈特}$（温度先于批量大小起约束）。
3. **光滑最小值松弛：** 即便用精确评论家 $T^* = \textrm{pmi}$，正例也坐在它自己的分母里，旁边还有平均为 $1$ 的 $N-1$ 个负例，给出 $-\ln(e^{-1.96} + 1/8) = 1.33\text{ 奈特}$——缺口是界固有的松弛，不是评论家失败。
:::
:::

::: {.slide title="小结：互信息估计量与界（Summary: Mutual Information Estimators & Bounds）"}
[要点（Key Takeaways）]{.kicker}

| 估计量 / 界 | 数学公式 | 天花板 / 方差缩放 | 最佳区间与主要陷阱 |
|:--|:---|:---|:---|
| **直方图 / 秩次** | 在 $b \times b$ 网格上 $\sum_{i,j} \hat{p}_{ij}\log\frac{\hat{p}_{ij}}{\hat{p}_i\hat{p}_j}$ | $\le \log b$；在 $\mathbb{R}^{2d}$ 中 $b^{2d}$ 个格子 | 一维秩次直方图对坐标不变；对 $d > 2$ 失效 |
| **KSG 邻居** | $\psi(m) + \psi(n) - \overline{\psi(n_x+1) + \psi(n_y+1)}$ | $\le \psi(n) - \psi(m) \approx \log(n/m)$ | $d \le 2$ 的金标准；盒子跨越 $(m/n)^{1/(2d)}$，在高维失效 |
| **McAllester–Stratos** | 任何无分布假设的 95% 下界 $B(S_n)$ | $B(S_n) \le \mathcal{O}(\log n)$（$\approx 2\log n$） | 证明没有模型假设就不能认证高的 $I$ |
| **Barber–Agakov** | $H(X) + \mathbb{E}_{P_{X,Y}}[\log q(x \mid y)]$ | 松弛 $\mathbb{E}_y[D_{\textrm{KL}}(p(\cdot\mid y) \| q(\cdot\mid y))]$ | 对分类器认证 $I \ge \log k - L$；需要已知的 $H(X)$ |
| **DV（MINE）与 NWJ** | $\mathbb{E}_P[T] - \log \mathbb{E}_Q[e^T]$；$\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ | 无天花板，但 $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I}-1$ | 每当 $I \gtrsim \log N$，饥饿小批量狂野地越过 |
| **InfoNCE** | $\log N + \mathbb{E}\big[\log\frac{e^{T(x,y^+)}}{\sum_{j=1}^N e^{T(x,y_j)}}\big]$ | $\le \min(\log N, 2/\tau)$；$\approx -\log(e^{-I}+1/N)$ | SimCLR/CLIP 的低方差主力；在 $\log N$ 处光滑饱和 |
:::
