# 测试函数与传输（Test Functions and Transport）
:label:`sec_mdl-test-functions-transport`

样本（sample）落不到数据（data）上的模型（model），从 f-散度（f-divergence）里学不到任何东西：在不相交的支撑（support）上，这一族里的每一个成员都退化成常数（:numref:`sec_mdl-f-divergences`），而常数的梯度（gradient）为零。这个诊断来自一个极端例子，两个点质量（point mass）。真实分布（distribution）通常有铺开：两个高斯（Gaussian）处处重叠，因为它们的尾部永远达不到零。一点点重叠能把梯度带回来吗？f-散度还留给我们一个实际负担：它们依赖密度比（density ratio）$p/q$，而原始样本并不提供这个比，所以我们不得不训练一个评论家（critic）网络（network），只为估计散度（divergence）（:numref:`sec_mdl-f-gan-dual`）。我们能否只凭样本比较两个分布，完全不用评论家？

要用数字回答第一个问题，令数据分布为
$P = \mathcal{N}(0, 1)$，模型为 $Q = \mathcal{N}(d, 1)$，即同一条钟形曲线平移了 $d$ 个标准差（standard deviation），其中 $d$ 是模型的唯一参数（parameter）。下面，在导入所需的库之后，我们在这一对分布上计算 :numref:`tab_mdl-point-mass-table` 里的五种比较，以及它们对 $d$ 的斜率（slope），也就是模型在训练（training）中会收到的梯度。代码里用到的公式，在上一节与本节推导；眼下只关注印出的数字，后文把它们称作开篇表格。

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-2}
from scipy import optimize
from scipy.stats import norm
```

```{.python .input #mdl-test-functions-transport-test-functions-and-transport-3}
def js(d, x=np.linspace(-12, 20, 6401)):
    """JS divergence of N(0, 1) and N(d, 1) by quadrature on the grid x."""
    log_p, log_q = norm.logpdf(x), norm.logpdf(x, loc=d)
    log_m = np.logaddexp(log_p, log_q) - math.log(2)    # log of the mixture
    terms = np.exp(log_p) * (log_p - log_m) + np.exp(log_q) * (log_q - log_m)
    return terms.sum() * (x[1] - x[0]) / 2

comparisons = {                       # N(0, 1) against N(d, 1), RBF ell = 1
    'KL': lambda d: d ** 2 / 2,
    'JS': js,
    'TV': lambda d: 2 * norm.cdf(d / 2) - 1,
    'MMD^2': lambda d: 2 / math.sqrt(3) * (1 - math.exp(-d ** 2 / 6)),
    'W1': lambda d: d}
h = 1e-3                              # step of the central difference
print('   d' + ''.join(f'{name:>8s} {"slope":>7s}' for name in comparisons))
for d in (0.5, 1.0, 2.0, 4.0, 8.0):
    print(f'{d:4.1f}' + ''.join(
        f'{f(d):8.3f} {(f(d + h) - f(d - h)) / (2 * h):7.1e}'
        for f in comparisons.values()))
```

当两个高斯相距半个标准差时，五个斜率都落在 $0.1$ 与 $1$ 之间，因此这些目标中的任何一个都能有效地训练模型。然而到 $d = 8$ 时，Jensen–Shannon 散度（Jensen–Shannon divergence）已经饱和在 $0.693$，全变差（total variation）饱和在 $1.000$（正是我们在不相交点质量上看到的常数 $\log 2$ 与 $1$），并且两者的斜率都落到大约 $10^{-4}$。重叠的尾部救不了它们。KL 散度（KL divergence）仍有健康的斜率，等于 $d$ 本身，但这只是因为高斯模型给每一个数据点都赋予正的密度（density）；一个样本落在低维曲面上的隐式生成器（implicit generator）没有这样的密度。于是只剩下对点质量仍然有信息的那两个距离。最大均值差异（maximum mean discrepancy, MMD）的平方 $\textrm{MMD}^2$ 起初增长，但到 $d = 8$ 时停滞，达到 $1.155$，斜率低于 $10^{-4}$。只有 $W_1$ 保持线性，在每一个间隔上都等于 $d$，斜率为 $1$。

MMD 与 $W_1$ 都不依赖密度比 $p/q$。MMD 比较的是 $P$ 与 $Q$ 如何*平均*一类函数：平均值可以直接从样本估计，而函数类的选择决定了两个分布可以相距多远，却仍能产生有用的信号。$W_1$ 从一个几何问题出发：要把一个分布重塑成另一个，概率质量必须走多远？令人惊讶的是，它原来也是一种平均值的比较。两个结果组织本节余下的内容。在一组固定特征（feature）上，平均值的比较有闭式（closed form），不必训练辅助网络。与此同时，移动质量的最小代价，等于斜率至多为 $1$ 的函数上平均值的最大间隙，这正是 Wasserstein GAN（WGAN）背后的对偶性（duality）（:numref:`sec_gan_objectives`）。通篇，$P$ 表示数据，$Q$ 表示模型，我们在实直线上用具体例子工作。

## 积分概率度量与 MMD（Integral Probability Metrics and MMD）
:label:`sec_mdl-ipm-mmd`

### 测试函数类（Classes of Test Functions）

全变差是真正的度量（metric），却仍在开篇表格里变平。它的变分形式（variational form）既解释了为何如此，也说明如何补救：全变差是 $P$ 与 $Q$ 在任意事件（event）$A$ 的概率上的最大分歧（:numref:`sec_mdl-tv-pinsker`），即
$\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$。由于事件的概率不过是其示性函数（indicator function）的期望（expectation），全变差是在一类函数上，对两个平均值之差取上确界（supremum）。没有任何理由把我们限制在示性函数上。给定任意一类*测试函数*（test function）$g$ 所成的类 $\mathcal{G}$，**积分概率度量**（integral probability metric, IPM）:cite:`Muller.1997` 定义为

$$
\textrm{IPM}_{\mathcal{G}}(P, Q)
= \sup_{g \in \mathcal{G}} \,\big( \mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{x \sim Q}[g(x)] \big).
$$
:eqlabel:`eq_mdl-ipm-def`

把 $\mathcal{G}$ 想成一组审计员（auditor），每一个都给空间中的点打分；积分概率度量报告这组审计员中任何一个能揭出的平均得分（score）的最大间隙。我们考虑的每一个类都是对称的，意思是只要 $g$ 属于 $\mathcal{G}$，$-g$ 也属于 $\mathcal{G}$，因此间隙总是非负的，并且对 $P$ 与 $Q$ 对称。积分概率度量是否只在 $P = Q$ 时消失，正如“度量”一词所承诺的，取决于 $\mathcal{G}$ 是否丰富到足以区分任何两个不同的分布。:numref:`sec_mdl-f-gan-dual` 的评论家扮演了类似的审计角色，但有一个关键差别：在变分界
$D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ 里，凸共轭（convex conjugate）
$f^*$ 自动把无约束的评论家 $T$ 管住。在积分概率度量里，$g$ 直接在 $P$ 与 $Q$ 下被平均，因此除了属于 $\mathcal{G}$ 之外，没有任何东西约束 $g$。于是一切都取决于选对类。

这里有三类函数占据中心：

- 满足 $|g| \leq \tfrac{1}{2}$ 的有界函数恢复全变差。示性函数减去 $\tfrac{1}{2}$ 满足这个界，常数在平均值之差里消去，而 $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ 达到上确界。
- 在一组固定特征上线性的函数给出**最大均值差异**（maximum mean discrepancy, MMD）:cite:`Gretton.Borgwardt.Rasch.ea.2012`，我们接下来构造它。
- 斜率至多为 $1$ 的函数给出 Wasserstein 距离（Wasserstein distance），详见 :numref:`sec_mdl-optimal-transport`。

为什么不干脆每次都选最大可能的类 $\mathcal{G}$？一个有用的类必须满足两条相互竞争的要求，而把 $\mathcal{G}$ 取得过大就会破坏第一条。第一，样本平均必须跟上真实期望。样本让我们不必密度比就能直接估计期望，但过于丰富的一组审计员总会在有限样本之间找到虚假的间隙。例如，从*同一个*连续分布抽出的两份独立的 $1{,}000$ 个点的样本，完全没有共同点。第一份样本的示性函数在第一份样本上平均为 $1$，在第二份上为 $0$，因此经验全变差是 $1$，无论 $P$ 与 $Q$ 是否相同。要避免这一点，$\mathcal{G}$ 必须足够小或足够光滑，以排除这类尖峰函数。

第二，当 $P$ 与 $Q$ 越离越远时，间隙应当继续增长，这就要求 $\mathcal{G}$ 包含随距离增长的函数。全变差没有这样的函数：因为它的测试函数被 $\tfrac{1}{2}$ 界住，其间隙永远不能超过 $1$。最大分歧发生在事件
$\{p > q\}$ 上，对开篇表格里的两个高斯，这就是半直线
$x < d/2$。在两个高斯下计算该半直线的概率，得到 $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$，其中 $\Phi$ 是标准正态的累积分布函数（cumulative distribution function, CDF）。这个值在 $d = 4$ 时达到
$0.954$，在 $d = 8$ 时与 $1$ 相差不到 $10^{-4}$。一旦一个阶跃函数几乎完全把两条钟形曲线分开，再把它们推得更远，得分几乎不变。全变差两条要求都失败，我们将用这两条来评判接下来的两类。

### 均值特征与核（Mean Features and Kernels）

让我们从最小可能的一组审计员出发，自下而上构造一个更好的类，并在单独一对分布上检验每一步：
$P = \mathcal{N}(0, 1)$ 对 $Q = \mathcal{N}(0, 4)$，它们均值相同，方差（variance）不同。

从最简单的选择开始，线性测试函数 $g(x) = w\, x$，其中
$|w| \leq 1$。这里
$\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$，因此
在 $|w| \leq 1$ 上取上确界得到 $|\mathbb{E}_P X - \mathbb{E}_Q X|$，
即两个均值之间的距离。这一组审计员对方差是盲的，在我们的测试对上报告 $0$。

要同时看见铺开与位置，再加一个特征。定义特征映射（feature map）$\boldsymbol{\varphi}(x) = (x, x^2)$，并取线性组合
$g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$，其中 $\|\mathbf{w}\| \leq 1$。
把 $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ 记为 $P$ 的*均值特征*（mean feature）（对 $Q$ 类似地记 $\mathbf{m}_Q$），平均值的间隙是
$\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$。
由 Cauchy–Schwarz 不等式（Cauchy–Schwarz inequality），线性函数在单位球（unit ball）上的最大值，就是其系数向量的欧几里得范数（norm）：

$$
\textrm{MMD}(P, Q) = \sup_{\|\mathbf{w}\| \leq 1} \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)
= \|\mathbf{m}_P - \mathbf{m}_Q\|.
$$
:eqlabel:`eq_mdl-mmd-features`

因此 MMD 是 $P$ 与 $Q$ 的均值特征向量之间的距离，上确界已经完全消失。在我们的测试对上，均值特征是
$\mathbf{m}_P = (0, 1)$ 与 $\mathbf{m}_Q = (0, 4)$，给出
$\textrm{MMD}^2 = 0^2 + 3^2 = 9$：比较现在同时检测到均值与二阶矩的差异。

接下来展开范数的平方。因为两个期望的乘积等于对独立抽取的乘积的期望，我们可以写
$\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$，
其中 $x, x' \sim P$ 独立。对独立的 $y, y' \sim Q$ 做同样的事，并处理交叉项，得到
$\|\mathbf{m}_P - \mathbf{m}_Q\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$。
注意特征 $\boldsymbol{\varphi}(x)$ 从不单独出现；出现的只有它们的内积（inner product）。定义**核**（kernel）
$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$，
我们得到

$$
\textrm{MMD}^2(P, Q)
= \mathbb{E}_{x, x' \sim P}[k(x, x')] + \mathbb{E}_{y, y' \sim Q}[k(y, y')]
- 2\, \mathbb{E}_{x \sim P, y \sim Q}[k(x, y)].
$$
:eqlabel:`eq_mdl-mmd2`

这个表达式有直接的几何读法：前两项度量 $P$ *内部*与 $Q$ *内部*的平均相似度，第三项度量它们*之间*的相似度。当来自 $P$ 与 $Q$ 的抽取相互掺混时，样本内与样本间的相似度匹配，三项消去；当它们分成不同的簇时，样本内的项占主导。我们的第一步对应*线性核*（linear kernel）$k(x, x') = x x'$，第二步对应*二次核*（quadratic kernel）$k(x, x') = x x' + x^2 x'^2$。

即便二次核仍有盲区：任何两个均值与方差都相同的分布，距离为零。再加 $x^3$，再加 $x^4$，如此下去永远不会结束。因此决定性的一步是直接把核选成相似度度量，而不写下有限的特征列表。*RBF / 高斯核*（RBF / Gaussian kernel）$k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ 在两点大约落在彼此的一个*长度尺度*（length scale）$\ell$ 之内时，把它们当作相似。尽管我们是直接选的，它仍是特征的内积：把它分解为
$e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$，并把最后一项展开成幂级数，就揭示出无穷多个特征上的内积
$\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$，
$j = 0, 1, 2, \ldots$，它们是每一阶的衰减单项式，权重迅速衰减。我们的审计员小组现在包含无穷多个审计员，然而评估其裁决仍只需 :eqref:`eq_mdl-mmd2` 里的三个平均。在 $\mathbb{R}^n$ 中，我们只需把 $(x - x')^2$ 换成
$\|x - x'\|^2$，其余不变。

有了这个核，盲区不再存在：$\textrm{MMD}(P, Q) = 0$ 当且仅当
$P = Q$ :cite:`Gretton.Borgwardt.Rasch.ea.2012`，从而使 RBF-MMD 成为真正的度量。具有这一性质的核称为*特征核*（characteristic kernel）；线性核与二次核都不是。

对高斯，我们可以用闭式计算 RBF 期望。若
$Z \sim \mathcal{N}(\mu, s^2)$，一个标准的高斯积分（Gaussian integral）给出

$$
\mathbb{E}\big[e^{-Z^2/(2\ell^2)}\big]
= \Big(1 + \frac{s^2}{\ell^2}\Big)^{-1/2} \exp\!\Big(-\frac{\mu^2}{2(\ell^2 + s^2)}\Big).
$$
:eqlabel:`eq_mdl-rbf-gaussian-integral`

因为两个独立高斯之差仍是高斯，方差为二者之和，我们可以立刻读出 :eqref:`eq_mdl-mmd2` 的三项。在测试对 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(0, 4)$、$\ell = 1$ 时，差 $x - x'$、$y - y'$ 与 $x - y$ 的均值都是
零，方差分别为 $2$、$8$ 与 $5$，得到
$\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$。对开篇表格里两个平移的高斯，同一个积分给出
$\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$（练习
:exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a）。对 :numref:`tab_mdl-point-mass-table` 的点质量，根本没有平均可做，
:eqref:`eq_mdl-mmd2` 立刻给出 $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$，
与该表第四行相符。在两种情形下，只有交叉项依赖 $d$，并且一旦 $d$ 超过几个长度尺度，它就迅速衰减。因此间隙变平，未能满足我们的第二条要求：RBF 审计员是光滑的，却是近视的。

### 从样本估计（Estimation from Samples）

核真正发光的地方是我们的第一条要求：从样本可靠地估计。给定来自 $P$ 与 $Q$ 的有限样本，:eqref:`eq_mdl-mmd2` 里的每一个期望都变成对点对的平均。为得到无偏估计量（unbiased estimator）:cite:`Gretton.Borgwardt.Rasch.ea.2012`，我们去掉把一个点与自身配对的对角项，否则它们会把样本内平均向上偏。下面，我们在从 $\mathcal{N}(0, 1)$ 抽出的 $N = 1{,}000$ 个点与从 $\mathcal{N}(0, 4)$ 抽出的 $1{,}000$ 个点上，用线性核、二次核与 RBF 核计算这个估计量；我们刚刚算出它们的总体值（population value）分别为 $0$、$9$ 与 $0.094$。对 RBF 核，我们还检验另外两对：从 $\mathcal{N}(0, 1)$ 再抽一份独立样本（总体值 $0$），以及从 $\mathcal{N}(0.5, 1)$ 抽出的平移样本（开篇表格中的总体值 $0.047$）。目标是看样本估计跟这些总体值跟得有多紧。

```{.python .input #divergences-distances-mmd}
def mmd2_unbiased(x, y, k):
    """Unbiased MMD^2 between samples x and y for the kernel k(a, b)."""
    kxx = k(x[:, None], x[None, :])
    kyy = k(y[:, None], y[None, :])
    n, m = len(x), len(y)
    return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
            + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
            - 2 * k(x[:, None], y[None, :]).mean())

linear = lambda a, b: a * b                         # features phi(x) = x
quadratic = lambda a, b: a * b + a ** 2 * b ** 2    # features (x, x^2)
rbf = lambda a, b: np.exp(-(a - b) ** 2 / 2)        # RBF kernel, ell = 1

rng = np.random.default_rng()
n = 1000
x_p = rng.standard_normal(n)                # P = N(0, 1)
y_var = 2 * rng.standard_normal(n)          # N(0, 4)
y_same = rng.standard_normal(n)             # N(0, 1) again
y_shift = rng.standard_normal(n) + 0.5      # N(0.5, 1)
for name, y, k, pop in [
        ('linear,    N(0,1) vs N(0,4)', y_var, linear, 0.0),
        ('quadratic, N(0,1) vs N(0,4)', y_var, quadratic, 9.0),
        ('RBF,       N(0,1) vs N(0,4)', y_var, rbf,
         3 ** -0.5 + 9 ** -0.5 - 2 * 6 ** -0.5),
        ('RBF,       N(0,1) vs N(0,1)', y_same, rbf, 0.0),
        ('RBF,       N(0,1) vs N(0.5,1)', y_shift, rbf,
         2 / np.sqrt(3) * (1 - np.exp(-1 / 24)))]:
    print(f'{name:30s} MMD^2 = {mmd2_unbiased(x_p, y, k):+.4f}  '
          f'(population {pop:.4f})')
```

线性核返回一个接近零的数，因为两个均值相符。具体地说，它的无偏估计等于两个样本均值之差的平方，再减去对该差的方差的一个估计，大约
$(1 + 4)/1{,}000 = 0.005$；因此它很少跌到远低于 $-0.005$，而大约二十次运行里有一次超过 $+0.015$。二次核落在 $9$ 附近，上下差 $3$，因为四次方放大了抽样噪声。在 RBF 核下，对方差平移的那一对，估计大约是 $0.094 \pm 0.03$，对均值平移的那一对大约是 $0.047 \pm 0.02$，因此抽样误差可以是信号的可观一部分。然而，在来自*同一个* $\mathcal{N}(0, 1)$ 分布的两份独立样本之间，RBF 估计出奇地紧，保持在零的千分之几以内（偶尔略低于零），因为三个平均里的一阶抽样误差相互消去。全变差在来自同一分布的两份样本之间报告了虚假的间隙 $1$，RBF 核却看不见任何间隙。

简言之，RBF 估计量在度量非零间隙时误差相对较大，而在 $P = Q$ 时精度极高。这使它成为一个有力的*两样本检验*（two-sample test）：每份样本 $1{,}000$ 个点时，即便只有百分之几的 RBF $\textrm{MMD}^2$，也是两个分布不同的强证据，并且不必训练评论家，也不必计算任何一个密度。

### 见证函数（The Witness）

因为积分概率度量定义为上确界，自然要问究竟是哪个测试函数达到了最大间隙。对 MMD，:eqref:`eq_mdl-mmd-features` 里的上确界由
$\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$ 达到。由此得到的测试函数称为**见证函数**（witness），即
$g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$，
它同样只需要核的求值。对我们平移的高斯
$\mathcal{N}(0, 1)$ 与 $\mathcal{N}(0.5, 1)$，两条密度关于 $x = 0.25$ 互为镜像，因此总体见证函数恰好在 $0.25$ 处变号。下面，我们在网格上从样本估计见证函数，并把它与两条密度一起画出。我们还打印未缩放见证函数
$g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$ 的 $\mathbb{E}_P g - \mathbb{E}_Q g$，
它等于 $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$，这里的估计包含自身配对。

```{.python .input #mdl-divergences-distances-integral-probability-metrics-and-mmd-1}
g = lambda s: (rbf(s[:, None], x_p[None, :]).mean(axis=1)    # the unscaled
               - rbf(s[:, None], y_shift[None, :]).mean(axis=1))  # witness
grid = np.linspace(-4.0, 4.5, 400)
witness = g(grid)
print(f'witness changes sign at x = {grid[np.argmax(witness < 0)]:.2f}')
print(f'E_P g - E_Q g = {g(x_p).mean() - g(y_shift).mean():.4f}')
d2l.plot(grid, [witness / np.abs(witness).max(), norm.pdf(grid),
                norm.pdf(grid, loc=0.5)], 'x', '',
         legend=['witness (scaled)', 'p = N(0, 1)', 'q = N(0.5, 1)'],
         figsize=(5, 3))
```

正如预期，见证函数在 $P$ 密度更高处为正，在 $Q$ 密度更高处为负，并在 $x = 0.25$ 附近穿过零（每份样本 $1{,}000$ 个点时，穿越点在各次运行之间会有一两个十分位的波动）。印出的间隙与上一单元的无偏估计相差约 $0.001$，这点小差异来自自身配对。

见证函数图的尾部揭示了比穿越点更重要的事情。要缩小间隙 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$，生成模型必须把它的每一个样本沿 $g$ 向上推，因此见证函数在模型样本处的斜率，就是该样本收到的梯度信号。在两条钟形曲线之间，见证函数很陡，提供朝向数据的强拉力。然而在尾部再往外几个长度尺度，见证函数变平到零，使任何远处的模型样本几乎收不到梯度。我们正从一个样本的视角，看见开篇表格里 $\textrm{MMD}^2$ 那一列。

因此，固定核的 MMD 在实践中扮演两个不同角色：作为非参数两样本检验，以及作为避开对抗优化（adversarial optimization）的生成模型训练目标 :cite:`Li.Swersky.Zemel.2015`。例如，用来评估图像生成器（generator）的核 Inception 距离（kernel inception distance）（:numref:`sec_dcgan`），不过是把无偏 MMD 估计量用到带三次核的深度图像特征上。仔细选择长度尺度 $\ell$ 至关重要：在 $\ell = 1$ 时，$d = 8$ 处的斜率塌到
$7 \times 10^{-5}$（练习
:exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b 探讨更大的尺度）。实践中，人们常把 $\ell$ 设为样本之间成对距离的中位数，或把多个长度尺度上的 RBF 核加起来，这正是 :numref:`sec_gan_objectives` 里用 MMD 训练 GAN *生成器*时所用的策略。

## 最优传输与 Wasserstein 距离（Optimal Transport and the Wasserstein Distance）
:label:`sec_mdl-optimal-transport`

开篇表格里有一列从未变平。$W_1$ 保持常数斜率 $1$，因为它纳入了底层空间的几何，而 f-散度忽略这一点，固定核也只在局部看见它。在
$W_1$ 下，点质量 $\delta_{0.01}$ 靠近 $\delta_0$，只是因为它的质量只需走 $0.01$ 的距离。这个想法可以追溯到 1781 年，当时 Gaspard Monge 追问如何以最少的总功，把一堆土移进体积相等的坑。那个最小功，是两个分布相距多远的自然度量。

### 传输计划（Transport Plans）

考虑支撑在实直线上六个点
$0, 1, \ldots, 5$ 的两个离散分布，$P$ 集中在左边，$Q$ 集中在右边，如 :numref:`fig_mdl-ot-transport-plan` 左上图所示。要把 $P$ 重塑成 $Q$，我们必须指定从每个源 $x$ 到每个目的地 $y$ 移动多少质量。这样的*传输计划*（transport plan）是对 $(x, y)$ 上的联合分布 $\gamma$，其边缘（marginal）为 $P$ 与 $Q$：离开每个 $x$ 的总质量等于 $P(x)$，到达每个 $y$ 的总质量等于 $Q(y)$。在概率论里，传输计划也称为 $P$ 与 $Q$ 的*耦合*（coupling）。**Wasserstein-1 距离**（Wasserstein-1 distance）（也称为推土机距离（earth mover's distance））是在所有有效计划上，所走距离的最小期望。把 $\Pi(P, Q)$ 记为 $\mathbb{R}^n$ 上具有有限一阶矩（first moment）的 $P$ 与 $Q$ 的全部耦合所成的集合，

$$
W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(x, y) \sim \gamma}\big[ \|x - y\| \big].
$$
:eqlabel:`eq_mdl-w1-primal`

下标 $1$ 指距离的一次幂；我们很快会遇到平方距离版本 $W_2$。在两个点质量 $\delta_0$ 与 $\delta_d$ 之间，只有一个可能的计划，把全部质量从 $0$ 移到 $d$，因此 $W_1(\delta_0, \delta_d) = |d|$，并且对 $d \neq 0$ 梯度为 $\pm 1$。对开篇表格里两个平移的高斯，把每一点平移 $d$ 是代价为 $d$ 的有效计划，并且没有任何计划能做得更好，因为对每一个耦合 $\gamma$ 都有
$\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$。在两种情形下，$W_1$ 都恢复间隔 $d$ 本身，提供 f-散度所缺少的干净梯度信号。

![直线上的传输。左上：六个点上两个分布之间的传输计划；每条带子把质量从 $P$ 的一个点（上）运到 $Q$ 的一个点（下），宽度与所运质量成正比。左下：$P$ 与 $Q$ 的 CDF；它们之间的阴影面积是 $1.7$。右：对相距 $d$ 的两个点质量，Jensen–Shannon 散度（以奈特（nat）计）保持平坦在 $\log 2$，而 $W_1$（以 $x$ 为单位）随 $d$ 线性增长。](../img/mdl-it-ot-transport-plan.svg)
:label:`fig_mdl-ot-transport-plan`

### Kantorovich–Rubinstein 对偶性（Kantorovich--Rubinstein Duality）

作为计算配方，:eqref:`eq_mdl-w1-primal` 看起来令人生畏：它在联合分布 $\gamma$ 上取最小，而联合分布即便从样本参数化也很别扭。然而在有限点集上，它是一个熟悉的优化问题：线性规划（linear program）。未知量是计划的各个条目，传输代价与边缘约束对这些条目都是线性的。每一个线性规划都有一个*对偶*（dual）问题，在其约束的乘子（multiplier）上取最大（:numref:`subsec_mdl-dual-problem`）。对最优传输（optimal transport），对偶把对联合分布的搜索换成对单个函数的最大化，而正是这一改写使 $W_1$ 在深度学习（deep learning）里变得实用。

**命题（Kantorovich–Rubinstein 对偶性）。** *对 $\mathbb{R}^n$ 上具有有限一阶矩的分布 $P$ 与 $Q$，*

$$
W_1(P, Q) = \sup_{\|g\|_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{y \sim Q}[g(y)] \big),
$$
:eqlabel:`eq_mdl-kr-dual`

*其中上确界遍历所有 1-Lipschitz 函数 $g$，意思是对一切 $x, y$ 有 $|g(x) - g(y)| \leq \|x - y\|$。*

对耦合的下确界（infimum）变成了对单个测试函数的上确界：$W_1$ 恰好就是斜率至多为 $1$ 的函数上的积分概率度量 :eqref:`eq_mdl-ipm-def`，也就是我们先前承诺的第三类。1-Lipschitz 审计员不能突然跳跃，因此不能像示性函数那样记住单个样本点。然而与有界函数或 RBF 核不同，它可以无限制地增长，满足我们的第二条要求。例如，在开篇表格的两个平移高斯上，$g(x) = -x$ 是 1-Lipschitz 的，在 $P$ 下期望为 $0$，在 $Q$ 下期望为 $-d$，达到间隙 $d = W_1(P, Q)$。更好的是，无论模型样本离数据多远，它的梯度处处指向数据，大小为 $1$。

因为神经网络可以逼近这样的测试函数，**WGAN**
:cite:`Arjovsky.Chintala.Bottou.2017` 直接训练对偶目标
:eqref:`eq_mdl-kr-dual`，用一个被约束为近似 1-Lipschitz 的神经评论家充当 $g$。:numref:`sec_gan_objectives` 把这个目标与其他对抗损失比较，并训练这样一个评论家，其斜率被梯度惩罚（gradient penalty）拉向 $1$。
:numref:`sec_gan_convergence` 说明为什么后来的配方把惩罚中心放在零：偏好单位斜率的惩罚，会继续推动已经匹配数据的生成器，而中心在零的惩罚只让评论家在样本处的梯度保持很小，并不强制任何 Lipschitz 约束。请记住，当评论家只是近似 Lipschitz，并且被限制在神经架构里时，它报告的得分不再是精确的 $W_1$。

### 直线上的传输（Transport on the Line）

我们在一维证明 Kantorovich–Rubinstein 对偶性，那里的论证还给出一个完全不需要优化的闭式公式；:citet:`Peyre.Cuturi.2019` 给出更高维的证明。直觉不过是数一数有多少质量穿过每个点 $t \in \mathbb{R}$。在 $t$ 的左侧（包括 $t$），$P$ 持有质量 $F_P(t)$，$Q$ 持有质量
$F_Q(t)$，因此任何有效传输计划都必须把至少 $|F_P(t) - F_Q(t)|$ 的质量移过 $t$。此外，从 $x$ 移到 $y$ 的一份质量会穿过 $x$ 与 $y$ 之间的每一个 $t$，因此它的距离 $|x - y|$ 等于它所穿过的那些点构成的区间的长度。对所有份额求和，总传输代价就是对 $t$ 积分穿过 $t$ 的总质量。

**命题（直线上的 $W_1$）。** *对 $\mathbb{R}$ 上具有 CDF $F_P$、$F_Q$ 以及有限一阶矩的分布 $P$ 与 $Q$，*

$$
W_1(P, Q) = \int_{-\infty}^{\infty} \lvert F_P(t) - F_Q(t) \rvert \, dt
= \sup_{\|g\|_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}_P[g] - \mathbb{E}_Q[g] \big),
$$
:eqlabel:`eq_mdl-w1-cdf`

*因此 Kantorovich–Rubinstein 对偶性在实直线上成立。*

**证明。** *第 1 步：每一个计划的代价至少是两条 CDF 之间的面积。* 对
$(X, Y) \sim \gamma$，写
$|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$。
因为被积函数非负，我们可以交换期望与积分：

$$
|\begin{aligned}
\mathbb{E}_\gamma|X - Y|
&= \int \Big( \gamma(X \leq t < Y) + \gamma(Y \leq t < X) \Big)\, dt \\
&\geq \int \big| \gamma(X \leq t < Y) - \gamma(Y \leq t < X) \big|\, dt.
\end{aligned}
$$

关键一步是化简最后一个积分里的差。加上并减去
$\gamma(X \leq t, Y \leq t)$，得到
$\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$，
因为 $\gamma$ 的边缘是 $P$ 与 $Q$。因此每一个传输计划的代价至少是 $\int |F_P - F_Q|$。

*第 2 步：有一个计划达到这个下界。* 直接匹配分位数（quantile）：把 $P$ 最低的十分之一送到 $Q$ 最低的十分之一，如此沿直线向上。形式上，令 $U$ 在 $(0, 1)$ 上均匀，并设 $X = F_P^{-1}(U)$ 与
$Y = F_Q^{-1}(U)$，其中分位数函数（quantile function）
$F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$（$\lambda \in (0, 1)$）满足 $F^{-1}(\lambda) \leq t$ 当且仅当 $\lambda \leq F(t)$。这定义了一个有效耦合，因为 $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$，
对 $Y$ 类似。我们称它为*单调计划*（monotone plan），因为 $X$ 与 $Y$ 一起增加。在这个耦合下，
$\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ 且
$\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$。在每一个 $t$，这两个概率至少有一个为零，意思是单调计划从不在同一点上向两个方向送质量。因此第 1 步的不等式以等式成立，所以最小传输代价等于两条 CDF 之间的面积。

*第 3 步：没有任何 1-Lipschitz 测试函数能胜过任何一个计划。* 这个*弱对偶*（weak duality）论证在每一维都成立。对任何 1-Lipschitz 函数 $g$ 与任何耦合 $\gamma$，逐点有 $g(x) - g(y) \leq \|x - y\|$；在 $\gamma$ 下取期望立刻得到
$\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$（比较 :numref:`subsec_mdl-dual-problem` 的弱对偶）。

*第 4 步：有一个 1-Lipschitz 测试函数达到这块面积。* 只需考虑形如 $g(x) = g(0) + \int_0^x g'(t)\, dt$ 且
$|g'| \leq 1$ 的函数：每一个这样的 $g$ 都是 1-Lipschitz 的，而第 3 步已经界住了其余所有函数。常数 $g(0)$ 在 $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ 里消去。改写
$\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$，
并交换期望与积分（由 :numref:`sec_mdl-integral_calculus` 的 Fubini 定理（Fubini's theorem）保证，给定有限一阶矩），得到

$$
\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^{\infty} g'(t)\, \big( F_Q(t) - F_P(t) \big)\, dt.
$$

选择 $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$，就把右边变成 $\int |F_P(t) - F_Q(t)|\, dt$。把四步合在一起，1-Lipschitz 函数上的上确界至少是这块面积（第 4 步），至多是最小计划代价（第 3 步），而后者等于这块面积（第 1 步与第 2 步）。
$\blacksquare$

于是在实直线上，$W_1$ 不过是两条 CDF 之间的面积，而对两份同样大小的样本，它归结为排序后数值的平均绝对差（练习
:exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a）。一个完整的线性规划如此干净地塌缩，令人惊叹。让我们在 :numref:`fig_mdl-ot-transport-plan` 的六点例子上核验这一塌缩。在相邻原子之间的五个区间上，CDF 间隙是 $0.25$、$0.35$、$0.5$、$0.35$ 与 $0.25$，加起来是 $1.7$，即图中的阴影面积。下面的代码用三种方式计算 $W_1$：把五个 CDF 间隙加起来；求解 $6 \times 6$ 传输矩阵上的 $36$ 变量线性规划，行和为 $p$、列和为 $q$；以及构造第 2 步的单调计划（每条路线携带相应分位数区间的重叠）并计算其代价。最后，它检查线性规划是否返回了单调计划。

```{.python .input #divergences-distances-w1}
atoms = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
p_w = np.array([0.30, 0.20, 0.25, 0.10, 0.10, 0.05])
q_w = np.array([0.05, 0.10, 0.10, 0.25, 0.20, 0.30])

F_p, F_q = np.cumsum(p_w), np.cumsum(q_w)
w1_cdf = np.sum(np.abs(F_p - F_q)[:-1] * np.diff(atoms))

C = np.abs(atoms[:, None] - atoms[None, :])      # cost matrix |x_i - y_j|
n_atoms = len(atoms)
A_eq = np.zeros((2 * n_atoms, n_atoms * n_atoms))
for i in range(n_atoms):
    A_eq[i, i * n_atoms:(i + 1) * n_atoms] = 1   # row sums    = p
    A_eq[n_atoms + i, i::n_atoms] = 1            # column sums = q
res = optimize.linprog(C.ravel(), A_eq=A_eq,
                       b_eq=np.concatenate([p_w, q_w]), method='highs')
plan_lp = res.x.reshape(n_atoms, n_atoms)
# Monotone plan (Step 2): source i holds the quantiles (F_p[i-1], F_p[i]],
# destination j holds (F_q[j-1], F_q[j]]; route i -> j carries their overlap
lo_p, lo_q = F_p - p_w, F_q - q_w
mono = np.clip(np.minimum(F_p[:, None], F_q[None, :])
               - np.maximum(lo_p[:, None], lo_q[None, :]), 0, None)
print(f'W1 from the CDF gaps     : {w1_cdf:.4f}')
print(f'W1 from the LP           : {res.fun:.4f}')
print(f'cost of the monotone plan: {np.sum(mono * C):.4f}')
print(f'LP plan = monotone plan  : {np.allclose(plan_lp, mono)}, '
      f'mass the LP plan moves leftward: {np.tril(plan_lp, -1).sum():.2f}')
```

三种方法都同意 $W_1 = 1.7$：把五个 CDF 间隙加起来，与求解一个 $36$ 变量线性规划给出完全相同的答案。然而最后一行藏着一个小意外：线性规划没有返回单调计划。它找到了另一个代价完全相同的计划，同样把零质量移向左边。

因此这里最优的 $W_1$ 计划并不唯一，原因容易看出。因为处处 $F_P \geq F_Q$，质量从不需要向左移动。对*任何*只把质量严格向右移动（$y \geq x$）的计划，我们有
$|x - y| = y - x$，因此其总代价等于两个均值之差，
$3.35 - 1.65 = 1.7$，无论路线如何交叉。图中画出的单调计划，不过是许多同样好的计划之一。

书中别处出现的两件工具，把绝对距离换成它的平方：用来评估图像生成器的 Fréchet Inception 距离（Fréchet inception distance）（:numref:`sec_dcgan`），以及流匹配（flow matching）里的小批量最优传输，它通过最小化平方距离把噪声与数据配对（:numref:`sec_mdl-flow-matching-transport`）。**Wasserstein-2 距离**（Wasserstein-2 distance）先平均平方距离，再取平方根：
$W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$。
在平方代价下，交叉两条传输带子总是严格贵于把它们解开，因此在直线上单调计划成为*唯一*最优（练习
:exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d）。在两个一维高斯之间，均值为 $\mu_1, \mu_2$、标准差为
$\sigma_1, \sigma_2$，它干净地算出
$W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$（练习
:exref:`ex_mdl-test-functions-transport-w2-gaussians`a）。Fréchet Inception 距离是这个公式的多元对应，作用在拟合到图像特征的高斯上，协方差矩阵（covariance matrix）取代方差。

### 熵正则化与 Sinkhorn 迭代（Entropic Regularization and Sinkhorn Iterations）
:label:`subsec_mdl-sinkhorn`

初读时可以跳过本小节。超出一维之后，一般没有闭式 CDF 公式，而每侧 $N$ 个点上的线性规划有 $N^2$ 个变量。使最优传输又快又可微的标准办法是**熵正则化**（entropic regularization）
:cite:`Cuturi.2013`：给定代价矩阵（cost matrix）$\mathbf{C}$ 与正则化强度 $\varepsilon > 0$，我们把
$\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$ 加到传输代价 $\sum_{ij} \gamma_{ij} C_{ij}$ 上。因为任何有效计划都满足
$\sum_{ij}\gamma_{ij} = 1$，这个额外项等于 $-\varepsilon$ 乘以 $\gamma$ 的熵（entropy）再加上一个常数；它抑制把全部质量集中在少数尖锐路线上的计划。熵正则化把最优传输变成深度学习里实用的损失函数（loss function），使生成模型可以直接在正则化的传输代价上训练
:cite:`Genevay.Peyre.Cuturi.2018`。

令人瞩目的是，正则化问题几乎可以闭式求解。用乘子 $\xi_i$ 对应每一个行和约束 $\sum_j \gamma_{ij} = p_i$，用乘子 $\zeta_j$ 对应每一个列和约束 $\sum_i \gamma_{ij} = q_j$，构造拉格朗日函数（Lagrangian）（:numref:`subsec_mdl-dual-problem`），并把对 $\gamma_{ij}$ 的导数设为零，我们得到
$C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$，或
$\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$。每条路线携带的质量，随其代价 $C_{ij}$ 超出
$\xi_i + \zeta_j$ 的程度指数衰减，并以 $\varepsilon$ 为单位度量。写成矩阵形式，

$$
\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\, \mathbf{K}\, \textrm{diag}(\mathbf{b}),
\qquad \mathbf{K} = e^{-\mathbf{C}/\varepsilon} \textrm{ (entrywise)},
$$
:eqlabel:`eq_mdl-sinkhorn-form`

其中 $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ 与
$\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ 是正的缩放向量。正则化计划不过是 *Gibbs 核*（Gibbs kernel）$\mathbf{K}$（一个正权重矩阵，与 MMD 的核无关），再逐行、逐列重新缩放。只剩下 $\mathbf{a}$ 与 $\mathbf{b}$ 待求，而每一组边缘约束决定其中一个：固定 $\mathbf{b}$ 时，令 $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$
（逐元素）强制行和为 $\mathbf{p}$；固定 $\mathbf{a}$ 时，令 $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ 强制列和为 $\mathbf{q}$。

**Sinkhorn 迭代**（Sinkhorn iterations）交替这两次更新，先更新 $\mathbf{b}$ 再更新 $\mathbf{a}$，直到两个边缘都匹配。在 $\mathbf{a}$ 更新之后行和是精确的，因此一旦列和与 $\mathbf{q}$ 相差不到 $10^{-9}$ 我们就停止。每一步只需要两次矩阵–向量积，使算法在 GPU 上很快，并且求导也平凡。下面我们报告*熵代价*（entropic cost），意思是正则化计划的传输代价
$\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$（不含熵惩罚）。当 $\varepsilon \to 0$ 时，这个代价趋近精确的未正则化最优，但收敛急剧变慢
:cite:`Peyre.Cuturi.2019`，并且 $\mathbf{K}$ 的条目可能下溢（underflow）；因此生产实现在 $\log \mathbf{a}$ 与 $\log \mathbf{b}$ 的对数空间（log-space）里工作（练习
:exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b）。

要看 $\varepsilon$ 必须小到什么程度，以及小的 $\varepsilon$ 会变得多贵，我们把 Sinkhorn 用到六点例子上，平方代价为 $C_{ij} = (x_i - x_j)^2$，此时 :numref:`fig_mdl-ot-transport-plan` 的单调计划是唯一最优，其十条活跃路线的代价为 $W_2^2 = 3.5$。下面的单元用线性规划核验这个最优，并在三个 $\varepsilon$ 值上运行 Sinkhorn，报告迭代次数、熵代价，以及携带质量超过 $10^{-3}$ 的路线数。

```{.python .input #divergences-distances-sinkhorn}
def sinkhorn(p, q, C, eps, tol=1e-9, max_iters=10 ** 6):
    """Entropic OT by Sinkhorn iterations, stopped once the column sums are
    within tol of q (L1); returns the plan, its cost and the iterations."""
    K = np.exp(-C / eps)                         # the Gibbs kernel
    a = np.ones_like(p)
    for it in range(1, max_iters + 1):
        b = q / (K.T @ a)                        # match the column sums
        a = p / (K @ b)                          # match the row sums ...
        if np.abs(b * (K.T @ a) - q).sum() < tol:  # ... columns still right?
            break
    plan = a[:, None] * K * b[None, :]
    return plan, np.sum(plan * C), it

C2 = (atoms[:, None] - atoms[None, :]) ** 2      # squared cost (x_i - y_j)^2
res2 = optimize.linprog(C2.ravel(), A_eq=A_eq,
                        b_eq=np.concatenate([p_w, q_w]), method='highs')
print(f'squared cost, LP optimum : {res2.fun:.5f}')
plans, eps_values = [], (2.0, 0.5, 0.1)
for eps in eps_values:
    plan, cost, iters = sinkhorn(p_w, q_w, C2, eps)
    plans.append(plan)
    print(f'epsilon = {eps}: {iters:6d} iterations, entropic cost = '
          f'{cost:.5f}, routes above 1e-3 = {(plan > 1e-3).sum()}')
d2l.show_heatmaps(d2l.tensor(np.stack(plans)[None]), 'destination j',
                  'source i', titles=[f'epsilon = {e}' for e in eps_values],
                  figsize=(9, 2.8), cmap='Blues')
```

线性规划确认 $W_2^2 = 3.5$。在 $\varepsilon = 2$ 时，正则化计划把每个源的质量涂抹到许多目的地（$36$ 条路线中有 $25$ 条携带超过 $10^{-3}$），把代价推高到 $4.06$。在
$\varepsilon = 0.5$ 时，计划收紧到 $14$ 条活跃路线，代价 $3.57$。到 $\varepsilon = 0.1$ 时，只剩下单调计划的十条路线，代价达到 $3.50002$，与精确最优相差不到 $2 \times 10^{-5}$。在热图里，一条模糊的带子锐化成干净的阶梯。$\varepsilon$ 的自然尺度是相互竞争的路线之间的代价间隙，在这个网格上是 $1$ 的量级；把 $\varepsilon$ 设为该尺度的十分之一，就能准确恢复最优。

迭代次数揭示了代价。Sinkhorn 在 $\varepsilon = 2$ 时大约需要 $50$ 次迭代，在 $\varepsilon = 0.5$ 时大约 $190$ 次，但在 $\varepsilon = 0.1$ 时大约
$150{,}000$ 次。把 $\varepsilon$ 缩小五倍，工作量增加了八百多倍。只有当你负担得起模糊的传输计划时，Sinkhorn 迭代才快（练习
:exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b 定量追踪这一增长）。

## 固定核与训练出的评论家（Fixed Kernels and Trained Critics）

MMD 与 $W_1$ 把我们的两条要求正好从中间切开。固定核定义一个小而光滑的函数类：MMD 归结为三个样本平均，并且它从 $N$ 个点得到的估计误差在*任何*维都以 $O(N^{-1/2})$ 衰减
:cite:`Gretton.Borgwardt.Rasch.ea.2012`。不幸的是，核并不能因此逃脱维数灾难（curse of dimension）。误差速率与维数无关，但信号的大小并非如此：对固定核，两个给定分布之间的总体 MMD 通常随维数增长而缩小
:cite:`Ramdas.Reddi.Poczos.ea.2015`，这就是为什么核 Inception 距离与 MMD 损失是在学到的特征上计算，而不是在原始像素上。固定核在超出几个长度尺度之后也会看不见数据。相比之下，1-Lipschitz 函数在每一个间隔上都提供稳定的梯度，这正是远离其数据的模型所需要的。然而，即便它们不能像示性函数那样跳跃，全部 1-Lipschitz 函数所成的类在高维仍然巨大：对维数 $n > 2$ 的两份样本，经验 $W_1$ 误差只以
$O(N^{-1/n})$ 衰减 :cite:`Weed.Bach.2019`。在 $100$ 维，要把估计误差减半，需要 $2^{100}$ 倍的数据。没有人用这种方式直接从高维样本估计 $W_1$。相反，WGAN 评论家在小得多的神经网络类上搜索，而 Sinkhorn 迭代处理较小的离散匹配问题。

核与对抗评论家都从模型抽取样本开始。对某些生成模型，采样本身就是瓶颈，而 :numref:`sec_mdl-scores` 追问我们如何在完全不抽取模型样本的情况下比较两个分布。

## 小结

重叠的尾部救不了 f-散度：当两个单位高斯相距八个标准差时，Jensen–Shannon 散度与全变差的斜率都接近 $10^{-4}$。积分概率度量通过比较 $P$ 与 $Q$ 如何平均一类测试函数，绕开密度比，而类的选择同时决定样本效率以及度量能看多远。在固定特征上线性的测试函数给出 MMD，即均值特征向量之间的距离：它以三个核平均闭式求值，不必训练评论家，并且无论维数如何都以速率 $O(N^{-1/2})$ 估计，尽管 MMD 本身往往随维数增长而缩小，RBF 核在超出几个长度尺度后也会变盲。斜率至多为 $1$ 的函数给出 $W_1$，即把 $P$ 传输成 $Q$ 的最小质量乘距离代价，它在每一个间隔上都保持斜率 $1$，并支撑 Wasserstein GAN 评论家。在一维，$W_1$ 塌缩成两条 CDF 之间的面积；在更高维，它需要训练出的评论家，或在小型离散问题上，带熵正则化的 Sinkhorn 迭代。

## 练习

1. [code] **闭式 MMD。** 对长度尺度为 $\ell$ 的 RBF 核，使用高斯积分
   :eqref:`eq_mdl-rbf-gaussian-integral`，其中 $P = \mathcal{N}(0, 1)$，$Q = \mathcal{N}(d, 1)$。
    1. 证明
       $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$，并核验 $\ell = 1$
       给出开篇表格的 $\textrm{MMD}^2$ 列。对小的平移 $d$，哪个长度尺度使 $\textrm{MMD}^2$ 最大？当 $\ell \to 0$ 以及当 $\ell \to \infty$ 时会发生什么？
    1. 对 $\ell = 1$、$4$ 与 $16$，在 $d = 8$ 处计算对 $d$ 的斜率。这三个值对一个从远离其数据处出发的模型，关于长度尺度说明了什么？
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

1. [code] **一维传输。** ● 在实直线上，$W_1$ 是两条 CDF 之间的面积 :eqref:`eq_mdl-w1-cdf`。
    1. 对同样大小的样本 $x_1, \ldots, x_N$ 与
       $y_1, \ldots, y_N$ 上的两个经验分布，用证明中的单调计划证明 $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$，即排序后数值的平均绝对差。在六点例子的线性规划上，用两份大小为 $7$ 的随机样本核验这一点。
    1. 计算 MMD 实验中 `x_p` 与 `y_shift` 之间、以及 `x_p` 与 `y_same` 之间的排序样本 $W_1$。然后对来自 $\mathcal{N}(0, 1)$、大小为 $N$ 的 $20$ 对独立样本求平均，其中 $N \in \{10^2, 10^3, 10^4\}$，并找出它下降的速率。估计从不取负值。为什么这排除了 $P = Q$ 时的无偏性？
    1. 把 `q_w` 改成 $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$，使两条 CDF 交叉，并重新运行计算 $W_1$ 的单元。构造测试函数 $g$，使 $g(0) = 0$，并且在相邻原子之间斜率为
       $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$，如证明第 4 步，并核验
       $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ 等于线性规划的值。对线性规划解 `plan_lp` 中携带质量的每一条路线 $(i, j)$，比较
       $g(x_i) - g(x_j)$ 与 $|x_i - x_j|$。为什么对任何最优计划与任何最优测试函数，两者必须在每一条这样的路线上相符？
    1. *平方代价下的唯一性。* 假设一个计划把质量从 $x$ 移到 $y'$，并从 $x'$ 移到 $y$，其中 $x < x'$ 且 $y < y'$，于是两条带子交叉。证明在平方代价下，把同样的质量从 $x$ 送到 $y$、从 $x'$ 送到 $y'$，每单位质量节省
       $2(x' - x)(y' - y)$，并由此推出单调计划是唯一最优的。当四次移动都向右时，同样的交换在代价 $|x - y|$ 下节省多少？在 `plan_lp`（线性规划为六点例子返回的计划）里找出两条交叉的带子，并在它们上核验你的答案。
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

1. **直线上的最优评论家。** :eqref:`eq_mdl-w1-cdf` 证明的第 4 步表明，斜率为
   $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ 的测试函数达到 $W_1$。
    1. 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(d, 1)$，$d > 0$，证明处处 $F_P > F_Q$，因此第 4 步返回
       $g(x) = -x$，即正文通过观察找到的那个评论家。
    1. 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，证明两条 CDF 只在 $0$ 处交叉，$g(x) = -|x|$ 是最优的，并且
       $W_1 = \sqrt{2/\pi} \approx 0.80$。（对
       $X \sim \mathcal{N}(0, \sigma^2)$，$\mathbb{E}|X| = \sigma\sqrt{2/\pi}$。）线性核在这一对上报告了 $0$。评论家把 $Q$ 的样本往哪边移动？
    1. 令 $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$，
       $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$。求 $W_1(P, Q)$，并描述第 4 步所用形式的每一个最优评论家。然后一般地证明，这样的评论家是最优的，当且仅当在几乎每一个满足 $F_P(t) \neq F_Q(t)$ 的 $t$ 处（即质量必须穿过的那些点）有
       $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$，而它在别处的斜率是自由的。
    1. WGAN 评论家常常在数据与生成样本之间的点 $x$ 上，用对
       $(|g'(x)| - 1)^2$ 的惩罚来训练 :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`。用 (c) 解释这一选择。当 $P = Q$ 时哪些评论家是最优的，惩罚偏好其中哪些？:numref:`sec_gan_convergence` 说明这对训练意味着什么。
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

1. [code] **高斯之间的 $W_2$ 与 Fréchet 距离。** 在直线上，单调计划 $X = F_P^{-1}(U)$、$Y = F_Q^{-1}(U)$ 对平方代价是最优的。
    1. 证明对 $P = \mathcal{N}(\mu_1, \sigma_1^2)$ 与
       $Q = \mathcal{N}(\mu_2, \sigma_2^2)$，单调计划是
       $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$，并由此推出
       $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$。用同一个计划，对相等方差恢复 $W_1 = |\mu_1 - \mu_2|$，即开篇表格的 $W_1$ 列。
    1. 令两个标准差都是 $\sigma$，均值相距 $d$。则对每一个 $\sigma$ 都有 $W_2^2 = d^2$，而两个高斯之间的 KL 散度是 $d^2/(2\sigma^2)$。当 $\sigma \to 0$、高斯变成 :numref:`tab_mdl-point-mass-table` 的点质量时，两者分别报告什么？
    1. 在 $\mathbb{R}^n$ 中，$\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ 与
       $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ 之间的平方 $W_2$ 是平方 *Fréchet 距离*（Fréchet distance）
       $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$
       :cite:`Dowson.Landau.1982`。核验它对 $n = 1$ 归结为 (a)，并且对对角协方差矩阵，归结为各坐标上 (a) 之和。直接证明对角情形：平方代价是对各坐标求和，因此没有任何计划的代价低于各坐标最优之和，而各坐标的单调计划合在一起达到它。
    1. Fréchet Inception 距离把一个高斯拟合到两个特征分布中的每一个，并报告两个拟合之间的平方 Fréchet 距离。令 $P$ 为混合
       $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$，
       $Q = \mathcal{N}(-0.8, 3.72)$，它有相同的均值与方差。两个拟合之间的 Fréchet 距离是多少？从各自 $10^5$ 个排序抽取估计
       $W_2^2(P, Q)$（你应当得到大约 $0.63$）。Fréchet 距离为零认证了什么，又没有认证什么？
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

1. [code] **熵传输与 Sinkhorn 散度。** ●● 用对独立计划的散度，正则化六点例子的传输线性规划，

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   其中 $\gamma$ 遍历行和为 $p$、列和为 $q$ 的计划。
    1. 证明对每一个这样的计划，
       $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$，
       其中 $H$ 表示熵，因此 `sinkhorn` 返回极小化者。证明当 $\varepsilon \to \infty$ 时
       $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$，
       并且除非 $P$ 是点质量，对每一个 $\varepsilon > 0$ 都有
       $\textrm{OT}_\varepsilon(P, P) > 0$。取 $C_{ij} = |x_i - x_j|$，证明在原子上使极限
       $\sum_{i, j} p_i q_j C_{ij}$ 最小的分布 $P$，把全部质量放在 $Q$ 的中位数上；对 `q_w`，即原子 $3$ 与 $4$。一个在大 $\varepsilon$ 的 $\textrm{OT}_\varepsilon$ 上训练的模型会学到什么？
    1. Sinkhorn 散度（Sinkhorn divergence）
       $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ 去掉这一偏差
       :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`。
       对 `p_w` 与 `q_w`，用绝对代价 `C`，在 $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$ 上计算 $S_\varepsilon(P, Q)$。在
       $\varepsilon = 10^{-3}$ 时 $\mathbf{K}$ 的条目会下溢，因此在那里用 `scipy.special.logsumexp`，在 $\log \mathbf{a}$ 与 $\log \mathbf{b}$ 上执行 Sinkhorn 更新。核验当 $\varepsilon \to 0$ 时 $S_\varepsilon$ 趋近 $W_1$，当 $\varepsilon \to \infty$ 时趋近
       $\tfrac{1}{2} \mathcal{E}(P, Q)$，其中
       $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$
       是能量距离（energy distance）:cite:`Szekely.Rizzo.2013`，即把核换成 $-|x - y|$ 的表达式 :eqref:`eq_mdl-mmd2`。从 (a) 推导第二个极限。
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

1. [code] **小 $\varepsilon$ 下的 Sinkhorn 迭代。** ● 使用六点例子的 `sinkhorn`、`p_w` 与 `q_w`。
    1. *提前停止。* 用平方代价 `C2`，在 $\varepsilon = 0.1$ 且 `max_iters=5000` 时调用 `sinkhorn`，使循环在列和尚未稳定之前结束。它返回的代价低于最优 $3.5$。打印返回矩阵的列和减去 `q_w`。哪些目的地收到的太少，为什么这会降低代价？为什么任何行和为 `p_w`、列和为 `q_w` 的矩阵，代价都不能低于 $3.5$？
    1. *迭代次数。* 统计 `sinkhorn` 用 `C2` 在
       $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$ 时所需的迭代次数，并画出次数的对数对 $1/\varepsilon$。小 $\varepsilon$ 处的点显示出哪一种增长，它对 $\varepsilon = 0.05$ 预测多少次？
    1. *并列。* 在绝对代价 `C` 下，每一个只把质量向右移动的计划，对 `p_w` 与 `q_w` 都是最优的。用 `C` 在 $\varepsilon = 0.1$ 与 $0.02$ 运行 `sinkhorn`。有多少条路线携带质量？证明极限计划的形式是：对 $j \geq i$ 有 $\gamma_{ij} = a_i b_j$，否则为 $0$。在计划上，正则化项是 $-\varepsilon$ 乘以熵再加上一个常数。用这一点解释为什么极限是最优计划中熵最大的那个。
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

[讨论](https://d2l.discourse.group/t/36895)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.4]{.kicker}

测试函数与最优传输<br>**积分概率度量 · 核 MMD · 见证函数 · Wasserstein-1 · Kantorovich–Rubinstein · Sinkhorn**
:::
:::

::: {.slide title="尾部重叠能拯救密度比损失吗？（Does Tail Overlap Rescue Density-Ratio Losses?）"}
[动机：平移高斯诊断]{.kicker}

::: {.cols .vc}
::: {.col}
比较重叠的平移高斯 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(d, 1)$，相距 $d = 8$ 个标准差：

- **光滑尾部救不了 JS、TV 或局部 MMD：** 到 $d = 8$ 时，$\textrm{JS} \approx \log 2$ 与 $\textrm{TV} \approx 1$ 已经饱和，使 $\partial\textrm{JS}/\partial d$、$\partial\textrm{TV}/\partial d$ 与 $\partial\textrm{MMD}^2/\partial d$（$\ell = 1$）塌到 $\sim 10^{-4}$。
- **Wasserstein-1（$W_1$）保持稳定：** 在每一个距离 $d$ 上都保持单位斜率 $\partial W_1/\partial d = 1.00$，并且不需要显式的模型密度 $q(x)$。
:::

::: {.col .fig .big}
@fig:ch37-info-shifted-gaussian-slopes
:::
:::
:::

::: {.slide title="在间隔 d 处计算数值与梯度（Evaluating Values and Gradients at Separation d）"}
[平移高斯上的五种比较]{.kicker}

计算全部五种比较及其对 $d$ 的中心差分导数，揭示有界比与局部核多么迅速地看不见远处的数据：

@!mdl-test-functions-transport-test-functions-and-transport-3
:::

::: {.slide title="积分概率度量：一组审计员（Integral Probability Metrics: A Panel of Auditors）"}
[统一测试函数比较]{.kicker}

::: {.cols .vc}
::: {.col}
**积分概率度量（IPM）** 在对称的测试函数（“审计员”）$g$ 所成的类 $\mathcal{G}$ 上比较 $P$ 与 $Q$：

$$\textrm{IPM}_{\mathcal{G}}(P, Q) = \sup_{g \in \mathcal{G}}\Big(\mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{y \sim Q}[g(y)]\Big)$$

- **$\mathcal{G}$ 的三种选择：** 有界 $|g| \le \tfrac12$ 给出 **TV**；再生核希尔伯特空间（reproducing kernel Hilbert space, RKHS）单位球 $\|\mathbf{w}\|_2 \le 1$ 给出 **MMD**（闭式）；1-Lipschitz $\textrm{Lip}_1$ 给出 **Wasserstein $W_1$**（WGAN）。
:::

::: {.col .fig}
@fig:ch37-info-ipm-auditor-classes
:::
:::
:::

::: {.slide title="测试类 G 上的两条竞争要求（Two Competing Requirements on Test Class G）"}
[样本效率对远视梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **失败 1（$\mathcal{G}$ 过于丰富 / 尖峰）：** 对 $|g(x)| \le \tfrac12$，来自 $\mathcal{N}(0, 1)$ 的两份独立 $N$-样本几乎必然没有共同点，因此 $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ 给出经验 $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$，即便 $P = Q$。
- **失败 2（$\mathcal{G}$ 高度有界）：** 任何满足 $|g(x)| \le M$ 的类都把间隙封顶在 $2M$，在远处的模式上饱和且梯度为零。
- **1-Lipschitz 的解决：** 有界斜率 $|\nabla g| \le 1$ 既防止记住样本，*又*随距离 $d$ 线性增长。
:::

::: {.col .fig .big}
@fig:ch37-info-test-class-goldilocks
:::
:::
:::

::: {.slide title="从线性与二次特征到均值映射（From Linear and Quadratic Features to Mean Maps）"}
[构造最大均值差异]{.kicker}

::: {.cols .vc}
::: {.col}
有了特征映射 $\boldsymbol{\varphi}(x)$ 与核均值嵌入（kernel mean embedding）$\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$，Cauchy–Schwarz 解析地解出 $\|\mathbf{w}\|_2 \le 1$ 上的上确界：

$$\textrm{MMD}(P, Q) = \sup_{\|\mathbf{w}\|_2 \le 1} \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q) = \|\mathbf{m}_P - \mathbf{m}_Q\|_2$$

- **特征丰富程度：** 线性 $\varphi(x) = x$ 在 $\mathcal{N}(0,1)$ 对 $\mathcal{N}(0,4)$ 上看不见方差，而 $\boldsymbol{\varphi}(x) = (x, x^2)$ 把它们分开（$\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$），特征 RBF 核则嵌入全部矩 $j = 0, \ldots, \infty$。
:::

::: {.col .fig}
@fig:ch37-info-mmd-mean-embedding
:::
:::
:::

::: {.slide title="核技巧消去上确界（The Kernel Trick Eliminates the Supremum）"}
[闭式成对期望]{.kicker}

::: {.cols .vc}
::: {.col}
经由 $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ 展开 $\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$，得到三个成对核期望：

$$\textrm{MMD}^2(P, Q) = \mathbb{E}_{P}[k(x, x')] + \mathbb{E}_{Q}[k(y, y')] - 2\mathbb{E}_{P, Q}[k(x, y)]$$

- **不必训练评论家：** 组内相似度减去两倍组间相似度，当且仅当 $P = Q$ 时消去为 $0$（对特征核）。
:::

::: {.col .fig}
@fig:ch37-info-mmd-kernel-expansion
:::
:::
:::

::: {.slide title="特征核与闭式 RBF MMD（Characteristic Kernels and Closed-Form RBF MMD）"}
[无穷维特征空间]{.kicker}

任何有限多项式核（例如 $k(x, x') = xx' + x^2 x'^2$）都看不见更高阶矩。选择长度尺度 $\ell > 0$ 的 **RBF / 高斯核** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$，同时比较全部矩：

- **无穷特征展开：** 分解 $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$，揭示无穷多个衰减单项式特征 $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$ 上的内积。
- **特征性质：** 因为这些特征分开所有分布，$\textrm{MMD}(P, Q) = 0 \iff P = Q$，使 RBF-MMD 成为概率分布上的真正度量（Gretton et al., 2012）。
- **高斯上的闭式（$\ell = 1$）：** 对 $Z \sim \mathcal{N}(\mu, s^2)$ 使用 $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$：
  - 在 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(0, 4)$ 上，$x - x' \sim \mathcal{N}(0, 2)$，$y - y' \sim \mathcal{N}(0, 8)$，$x - y \sim \mathcal{N}(0, 5)$，给出 $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$。
  - 在平移高斯 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, 1)$ 上，$\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$，当 $d \gg \ell$ 时饱和。
:::

::: {.slide title="从样本的无偏 U 统计量估计（Unbiased U-Statistic Estimation from Samples）"}
[没有评论家的两样本检验]{.kicker}

给定有限样本 $\{x_i\}_{i=1}^n \sim P$ 与 $\{y_j\}_{j=1}^m \sim Q$，去掉对角自身配对（$i = j$，否则会把样本内相似度向上偏 $k(x_i, x_i)/n = 1/n$），得到无偏 U 统计量（U-statistic）估计量：

@!divergences-distances-mmd
:::

::: {.slide title="见证函数与尾部梯度消失（The Witness Function and Tail Gradient Vanishing）"}
[为什么固定带宽的 MMD 是近视的]{.kicker}

哪一个测试函数 $g^\star \in \mathcal{G}$ 达到 $\textrm{MMD}(P, Q)$ 的最大间隙？

::: {.cols .vc}
::: {.col}
- **闭式见证函数：** 由 Cauchy–Schwarz，$\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$，因此最优审计员（**见证函数**）是：
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$
- **变号穿越：** 在 $P$ 占优处为正，在 $Q$ 占优处为负（对 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(0.5, 1)$，在 $x = 0.25$ 处穿过 $0$）。
- **尾部梯度消失：** 生成器沿 $\nabla g^\star(y)$ 把样本向上推，但在尾部超出几个长度尺度 $\ell$ 之后，$g^\star(x)$ 变平到 $0$。
:::

::: {.col .fig}
@!mdl-divergences-distances-integral-probability-metrics-and-mmd-1
:::
:::
:::

::: {.slide title="最优传输与 Wasserstein-1 距离（Optimal Transport and Wasserstein-1 Distance）"}
[移动概率质量]{.kicker}

要在*每一个*距离 $d$ 上保持稳定梯度，我们必须纳入空间的底距离 $\|x - y\|$。**传输计划**（或*耦合*）$\gamma \in \Pi(P, Q)$ 是 $(x, y)$ 上的联合分布，其边缘为 $P$ 与 $Q$：

$$W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(x, y) \sim \gamma}\big[\|x - y\|\big]$$

- **物理含义（Monge, 1781）：** $\gamma(x, y)$ 指定有多少土从源 $x$ 移到坑 $y$；$W_1(P, Q)$ 是把 $P$ 重塑成 $Q$ 所需的最小总 **质量 $\times$ 距离** 功。
- **在每一个间隔 $d$ 上精确恢复距离：**
  - **不相交点质量（$\delta_0$ 对 $\delta_d$）：** 唯一耦合把全部质量放在 $(0, d)$ 上，给出 $W_1(\delta_0, \delta_d) = |d|$，梯度为 $\pm 1$。
  - **平移高斯（$\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, 1)$）：** 平移 $y = x + d$ 代价为 $d$，并且由 Jensen 不等式（Jensen's inequality）$\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$，因此对一切 $d > 0$ 有 $W_1 = |d|$，斜率为常数 $1$。
:::

::: {.slide title="可视化传输计划与一维 CDF 面积（Visualizing Transport Plans and 1D CDF Areas）"}
[Monge–Kantorovich 几何]{.kicker}

在实直线上，把左重的分布 $P$ 重塑成右重的分布 $Q$，支撑在原子 $\{0, 1, 2, 3, 4, 5\}$ 上，会把质量移过若干区间，其竖直间隙 $|F_P(t) - F_Q(t)|$ 加起来是 $W_1 = 1.7$：

@fig:mdl-it-ot-transport-plan
:::

::: {.slide title="Kantorovich–Rubinstein 对偶性：1-Lipschitz 评论家（Kantorovich–Rubinstein Duality: 1-Lipschitz Critics）"}
[从原始线性规划到对偶积分概率度量]{.kicker}

::: {.cols .vc}
::: {.col}
线性规划的强对偶，把耦合 $\gamma \in \Pi(P, Q)$ 上的原始最优传输下确界，转换成 **1-Lipschitz 评论家**上的对偶积分概率度量上确界：

$$W_1(P, Q) = \inf_{\gamma \in \Pi(P,Q)}\mathbb{E}_\gamma[\|x - y\|] = \sup_{\|g\|_{\textrm{Lip}} \le 1}\big(\mathbb{E}_P[g(x)] - \mathbb{E}_Q[g(y)]\big)$$

- **一行弱对偶：** 因为对 $\|g\|_{\textrm{Lip}} \le 1$ 逐点有 $g(x) - g(y) \le \|x - y\|$，取 $\mathbb{E}_\gamma$ 得到 $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$。
:::

::: {.col .fig}
@fig:ch37-info-kr-duality-bridge
:::
:::
:::

::: {.slide title="精确的一维最优传输：CDF 之间的面积（Exact 1D Optimal Transport: Area Between CDFs）"}
[实直线上的四步证明]{.kicker}

在一维，Kantorovich–Rubinstein 对偶性与原始最优传输都塌缩成累积分布函数 $F_P(t) = \Pr(X \le t)$ 与 $F_Q(t) = \Pr(Y \le t)$ 之间的面积：

$$W_1(P, Q) = \int_{-\infty}^\infty \big|F_P(t) - F_Q(t)\big|\,dt$$

- **第 1 步（任何计划的下界）：** 写出 $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ 并取 $\mathbb{E}_\gamma$，表明穿过 $t$ 的净质量至少是 $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$。
- **第 2 步（单调分位数耦合达到这块面积）：** 令 $U \sim \mathrm{Unif}(0, 1)$，并配对分位数 $X = F_P^{-1}(U)$、$Y = F_Q^{-1}(U)$。因为 $X$ 与 $Y$ 从不在任何 $t$ 上向相反方向送质量，其代价等于 $\int |F_P(t) - F_Q(t)|\,dt$。
- **第 3 步与第 4 步（最优 1-Lipschitz 对偶评论家）：** 由 Fubini 定理，$\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$，它在斜率 $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$ 处达到 $\int |F_P(t) - F_Q(t)|\,dt$。$\blacksquare$
:::

::: {.slide title="核验一维传输：CDF 面积对 36 变量线性规划（Verifying 1D Transport: CDF Area vs. 36-Var LP）"}
[六点算例]{.kicker}

在六点基准上，把五个 CDF 间隙加起来（$0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$）、求解 36 变量线性规划，以及计算单调分位数耦合，都返回 $W_1 = 1.7000$：

@!divergences-distances-w1
:::

::: {.slide title="平方代价 W₂ 与 Fréchet Inception 距离（Squared Cost W₂ and Fréchet Inception Distance）"}
[严格凸性与高斯闭式]{.kicker}

::: {.cols .vc}
::: {.col}
把 $|x - y|$ 换成平方距离 $\|x - y\|^2$，定义 **Wasserstein-2（$W_2$）**：

$$W_2^2\big(\mathcal{N}(\mu_1, \sigma_1^2), \mathcal{N}(\mu_2, \sigma_2^2)\big) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$$

- **严格的一维解交叉：** 对 $x < x'$ 与 $y < y'$，解开交叉节省 $2(x' - x)(y' - y) > 0$，使单调分位数耦合严格唯一。
- **Fréchet Inception 距离（FID）：** 多元高斯 $W_2^2$ 在特征空间里评估图像生成器。
:::

::: {.col .fig}
@fig:ch37-info-w2-uncrossing-fid
:::
:::
:::

::: {.slide title="熵正则化与 Gibbs 核（Entropic Regularization and the Gibbs Kernel）"}
[快速可微传输]{.kicker}

在维数 $n \ge 2$ 时，没有一维 CDF 公式，求解 $N^2$ 变量线性规划的代价是 $\mathcal{O}(N^3 \log N)$。**熵最优传输**（entropic optimal transport）（Cuturi, 2013）加上强度为 $\varepsilon > 0$ 的熵惩罚，以鼓励光滑计划：

$$\min_{\boldsymbol{\gamma} \in \Pi(\mathbf{p}, \mathbf{q})} \sum_{i,j=1}^N \gamma_{ij} C_{ij} + \varepsilon \sum_{i,j=1}^N \gamma_{ij}(\log \gamma_{ij} - 1)$$

- **拉格朗日对角缩放解：** 引入乘子 $\xi_i$ 对应行和 $\sum_j \gamma_{ij} = p_i$，乘子 $\zeta_j$ 对应列和 $\sum_i \gamma_{ij} = q_j$，并令 $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$，得到：
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$
- 最优正则化耦合不过是逐元素 **Gibbs 核** $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$，再由正的行、列向量 $\mathbf{a}, \mathbf{b} > \mathbf{0}$ 重新缩放。
:::

::: {.slide title="Sinkhorn 矩阵缩放与 ε 权衡（Sinkhorn Matrix Scaling and the ε Trade-Off）"}
[交替边缘投影]{.kicker}

::: {.cols .vc}
::: {.col}
要在 $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$ 上强制 $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ 与 $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$，**Sinkhorn–Knopp** 交替两次 $\mathcal{O}(N^2)$ 的矩阵–向量除法：

$$\mathbf{b} \leftarrow \frac{\mathbf{q}}{\mathbf{K}^\top \mathbf{a}}, \qquad \mathbf{a} \leftarrow \frac{\mathbf{p}}{\mathbf{K}\mathbf{b}}$$

- **在 GPU 上可微：** 梯度直接穿过展开的 Sinkhorn 步反向传播。
- **$\varepsilon$ 权衡：** 大 $\varepsilon$ 收敛快，但把 $\boldsymbol{\gamma}_\varepsilon$ 变模糊；小 $\varepsilon \to 0$ 恢复精确线性规划，但步数增长很快（从 $\varepsilon = 0.5$ 到 $0.1$ 超过 $800\times$）。
:::

::: {.col .fig}
@fig:ch37-info-sinkhorn-gibbs-scaling
:::
:::
:::

::: {.slide title="六点网格上 Sinkhorn 随 ε 的收敛（Sinkhorn Convergence Across ε on the 6-Point Grid）"}
[锐度对迭代预算]{.kicker}

在平方代价 $C_{ij} = (x_i - x_j)^2$（十条单调路线上 $W_2^2 = 3.50000$）下，把 $\varepsilon$ 从 $2.0$ 降到 $0.1$，热图锐化成精确阶梯，同时迭代次数从 $50$ 增加到 $\sim 150{,}000$：

@!divergences-distances-sinkhorn
:::

::: {.slide title="固定核与评论家：维数灾难（Fixed Kernels vs. Critics: Curse of Dimension）"}
[统计与计算上的权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定核 MMD：** 闭式 $\mathcal{O}(N^2)$ U 统计量，在任何维数 $n$ 上都有**与维数无关的样本误差 $\mathcal{O}(N^{-1/2})$**，但对 $d \gg \ell$ 尾部梯度消失。
- **Wasserstein-1（$W_1$）：** 在所有距离 $d$ 上都有单位梯度，但经验的样本对样本 $W_1$ 在 $n > 2$ 时遭受**维数灾难 $\mathcal{O}(N^{-1/n})$**（因此 WGAN 需要把评论家限制在神经网络上）。
:::

::: {.col .fig .big}
@fig:ch37-info-mmd-vs-w1-dimension
:::
:::
:::

::: {.slide title="概念检查：经验 TV、一维 W₁ 与评论家（Concept Check: Empirical TV, 1D W₁, and Critics）"}
[检查你的理解]{.kicker}

检验你对积分概率度量与最优传输的理解：

1. **经验全变差的失败：** 你从 $\mathcal{N}(0, 1)$ 抽出两份独立样本，每份 $N = 1{,}000$ 个点。两个经验分布 $\hat{P}_N$ 与 $\hat{Q}_N$ 之间的精确全变差距离是多少，无偏 RBF-$\textrm{MMD}^2$ 估计量报告什么？
2. **缩放下一维 Wasserstein 与 TV：** 对支撑在原子 $\{0, 1, 2\}$ 上的 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$，计算 $\textrm{TV}(P, Q)$ 与 $W_1(P, Q)$。若把原子拉伸到 $\{0, 2, 4\}$，这两个量分别怎样变化？
3. **方差平移的最优评论家：** 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，一维单调耦合把 $X \mapsto Y = 2X$。用这个耦合计算 $W_1(P, Q)$，并找出最优 1-Lipschitz 评论家 $g^\star(x)$。
:::

::: {.slide title="概念检查：经验 TV、一维 W₁ 与评论家（续）（Concept Check: Empirical TV, 1D W₁, and Critics (cont.)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **经验 TV：** 因为连续抽取几乎必然没有共同点，第一份样本的示性函数给出 $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$，而无偏 RBF-$\textrm{MMD}^2$ 消去一阶噪声，报告 $\approx 0.000 \pm 0.002$。
2. **三个原子上的一维 $W_1$：** $\textrm{TV} = 0.4$。CDF 为 $F_P = (0.6, 0.9, 1.0)$ 与 $F_Q = (0.2, 0.7, 1.0)$，在单位区间上间隙 $|F_P - F_Q| = (0.4, 0.2)$，因此 $W_1 = 0.4(1) + 0.2(1) = 0.6$。把原子拉伸到 $\{0, 2, 4\}$ 使区间宽度加倍（$\Delta x = 2$），于是 $W_1$ 加倍到 $1.2$，而 $\textrm{TV} = 0.4$ 保持不变。
3. **高斯方差平移：** 在 $Y = 2X$ 下，$|X - Y| = |X|$，因此 $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$。因为对 $t < 0$ 有 $F_P(t) < F_Q(t)$，对 $t > 0$ 有 $F_P(t) > F_Q(t)$，最优评论家的斜率为 $g'(t) = -\textrm{sign}(t)$，给出 $g^\star(x) = -|x|$（把宽的样本向内拉）。
:::
:::

::: {.slide title="小结：积分概率度量与传输（Summary: Integral Probability Metrics & Transport）"}
[要点]{.kicker}

| 方法 / 距离 | 数学定义 | 样本复杂度 / 计算 | 几何范围与深度学习角色 |
|:--|:---|:---|:---|
| **IPM 模板** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | 由审计员类 $\mathcal{G}$ 的丰富程度决定 | 统一 TV（$|g|\le 1/2$）、MMD（RKHS 球）与 $W_1$（$\textrm{Lip}_1$） |
| **核 MMD** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | 任何维数 $n$ 上都是 $\mathcal{O}(N^{-1/2})$；闭式 U 统计量 | 对 RBF 核是特征的；适合两样本检验，对 $d \gg \ell$ 变平 |
| **Wasserstein-1（$W_1$）** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 一维：$\int |F_P - F_Q|\,dt$；$n$ 维：经验速率 $\mathcal{O}(N^{-1/n})$ | 在所有距离 $d$ 上单位斜率恒定；WGAN 的基础 |
| **Wasserstein-2（$W_2$）** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | 一维唯一单调计划；闭式高斯 Fréchet 距离 | 惩罚交叉路径；支撑 FID 评估与流匹配最优传输 |
| **Sinkhorn 熵最优传输** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$；每步 $\mathcal{O}(N^2)$ | 快速、GPU 可微的传输；用模糊（$\varepsilon$）换迭代次数 |
:::
