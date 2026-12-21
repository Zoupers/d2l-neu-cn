# f-散度（f-Divergences）
:label:`sec_mdl-divergences-distances`

贯穿本书，每当我们用最大似然（maximum likelihood）拟合一个模型（model）时，
我们都用单独一个数来度量它与数据匹配得有多好：KL 散度（KL divergence）。然而，正如我们在
:numref:`sec_mdl-information_theory` 末尾所见，KL 散度有一个
刺眼的盲点：一旦模型给一个实际发生的事件赋予零
概率（probability），它就跳到无穷。分类器（classifier）很少碰到这个
问题，因为 softmax 层（layer）从不输出精确的零。一个把
低维噪声向量（noise vector）映到图像空间的生成网络（generative network）会立刻碰到它，
因为它的样本落在图像空间里一张很薄的曲面上，完全可能
错过真实数据。我们还能怎样比较两个分布（distribution），
哪些比较仍能把一个几乎正确的模型与一个
差得很远的模型区分开？

最简单的例子已经揭示会出什么问题。假设
数据坐在单独一点上，$P = \delta_0$，而模型把全部质量
放在距离 $d$ 之外的单独一点上，$Q = \delta_d$。直观上，
$d = 0.01$ 的模型几乎正确，$d = 100$ 的模型差得很远，因此一个有用的损失（loss）
应当把它们分开。:numref:`tab_mdl-point-mass-table` 给出五种
标准比较所报告的结果。

:点质量（point mass） $\delta_0$ 与 $\delta_d$ 的五种比较。最大均值差异（maximum mean discrepancy, MMD）一行使用长度尺度（length scale）为 $1$ 的 RBF 核（RBF kernel）。
:label:`tab_mdl-point-mass-table`

| 比较 | $d = 0.01$ | $d = 1$ | $d = 100$ |
|:----|----:|----:|----:|
| KL 散度 $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |
| Jensen–Shannon 散度（Jensen--Shannon divergence） | $\log 2$ | $\log 2$ | $\log 2$ |
| 全变差距离（total variation distance） | $1$ | $1$ | $1$ |
| 最大均值差异 $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |
| Wasserstein 距离（Wasserstein distance） $W_1$ | $0.01$ | $1$ | $100$ |

仔细看这张表：五行里有三行在 $d$ 变化时纹丝不动。用
这三种比较中任何一种训练的模型，在 $d = 0.01$ 与
$d = 100$ 处收到同样的损失，因而对 $d$ 的梯度（gradient）为零。:numref:`chap_gans` 里最初的
生成对抗网络（generative adversarial network, GAN）就处在这种
困境中，因为它的目标在相差常数的意义下归结为 Jensen–Shannon 那一行。

那三行冻住的比较属于同一个家族。KL 散度通过密度（density）之比 $p/q$ 来比较 $P$
与 $Q$。若我们保住这个密度比（density ratio），而改变作用在它上面的凸（convex）函数，
就得到一个宽广的家族，
称为 *f-散度*（f-divergence）。它的每一个成员共享同一条非负性证明、同一种从样本估计的方法，以及同一个对距离 $d$ 视而不见的结构性
理由。其余两行确实随 $d$ 移动，它们完全避开密度比；我们将在
:numref:`sec_mdl-test-functions-transport` 里研究它们。

家族一旦就位，我们将处理深度学习（deep learning）里反复出现的三个问题。第一，KL 里哪一个分布放在前面是否要紧：像最大似然那样把数据放在前面，还是像变分推断（variational inference）那样把模型放在前面
（:numref:`sec_mdl-fwd-vs-rev-kl`）？第二，一个小的
散度，对试图把 $P$ 与 $Q$ 区分开的人，究竟保证了什么
（:numref:`sec_mdl-tv-pinsker`）？第三，当两个
分布都只能通过样本得知时，我们还能计算什么（:numref:`sec_mdl-f-gan-dual`）？
:numref:`sec_mdl-coding-compression` 结束在最后一个问题上，而对抗训练（adversarial training）建立在它的答案上。

本节全程，所有对数都是自然对数，因此 KL 散度与 Jensen–Shannon
散度以奈特（nat）度量。我们用 $P$ 表示数据或目标
分布，用 $Q$ 表示模型，用 $p$ 与 $q$ 表示它们的概率质量
函数（probability mass function）或密度，并用 $u = p/q$ 表示它们的*密度比*。

```{.python .input #divergences-distances-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #divergences-distances-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #divergences-distances-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #divergences-distances-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-divergences-distances-divergences-and-distances-between-distributions-2}
from scipy import integrate, optimize
```

我们可以直接用代码核对 :numref:`tab_mdl-point-mass-table` 的每一个条目。
下一个单元把 $\delta_0$ 与 $\delta_d$ 表示成两点支撑集（support） $\{0, d\}$ 上的概率向量
$(1, 0)$ 与 $(0, 1)$，并按定义求每一种
比较的值。这些定义里有三个在本节随后给出，另外两个在下一节给出。

```{.python .input #mdl-divergences-distances-divergences-and-distances-between-distributions-1}
def kl_div(p, q):
    """D_KL(P||Q) on a finite support: 0 log 0 = 0, and inf if q = 0 < p."""
    s = p > 0
    with np.errstate(divide='ignore'):
        return np.sum(p[s] * np.log(p[s] / q[s]))

def five_comparisons(atoms, p, q, ell=1.0):
    """KL, JS, TV, RBF MMD^2 and W1 between pmfs p, q on sorted atoms."""
    m = (p + q) / 2                                   # the mixture for JS
    K = np.exp(-(atoms[:, None] - atoms[None, :]) ** 2 / (2 * ell ** 2))
    F_gap = np.abs(np.cumsum(p) - np.cumsum(q))[:-1]  # |F_P - F_Q| between atoms
    return {'KL': kl_div(p, q), 'JS': (kl_div(p, m) + kl_div(q, m)) / 2,
            'TV': np.abs(p - q).sum() / 2, 'MMD^2': (p - q) @ K @ (p - q),
            'W1': np.sum(F_gap * np.diff(atoms))}

delta_0, delta_d = np.array([1.0, 0.0]), np.array([0.0, 1.0])  # on atoms (0, d)
for d in (0.01, 1.0, 100.0):
    vals = five_comparisons(np.array([0.0, d]), delta_0, delta_d)
    print(f'd = {d:6}: ' + '  '.join(f'{k} {v:.4g}' for k, v in vals.items()))
```

## f-散度族（The f-Divergence Family）

在推广 KL 散度之前，让我们先钉死任何两个分布之间的比较至少应当满足的性质。当我们追问 KL 的非负性证明真正用到了哪些成分时，f-散度族便自然出现。

### 散度与度量（Divergences and Metrics）
:label:`sec_mdl-what-is-a-divergence`

至少，“分布之间的距离”应当在两个
分布重合时消失，并在它们不同时保持严格为正。一个
**散度**（divergence）是任何具有这一性质的、两个分布的函数：

$$
D(P, Q) \geq 0, \qquad D(P, Q) = 0 \quad \textrm{if and only if} \quad P = Q.
$$

此外别无要求。一个**度量**（metric），例如两个向量之间的欧氏距离（Euclidean distance）
$\|\mathbf{x} - \mathbf{y}\|$
（:numref:`sec_linear-algebra`），还必须是对称的，
$D(P, Q) = D(Q, P)$，并服从三角不等式（triangle inequality），
$D(P, R) \leq D(P, Q) + D(Q, R)$。KL 散度是一个散度：Gibbs
不等式（Gibbs' inequality）（:numref:`sec_mdl-information_theory`）保证
$D_{\textrm{KL}}(P\|Q) \geq 0$，等号仅当 $P = Q$ 时成立。然而它两条
度量公理都不满足，而一对一元高斯（univariate Gaussian）立刻同时展示这两种失败。正如我们在那一节所算，两个
高斯之间的 KL 散度是

$$
D_{\textrm{KL}}\big(\mathcal{N}(\mu_1, \sigma_1^2) \,\big\|\, \mathcal{N}(\mu_2, \sigma_2^2)\big)
= \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.
$$
:eqlabel:`eq_mdl-dd-gaussian-kl`

对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，这个公式给出一个方向上
$D_{\textrm{KL}}(P\|Q) \approx 0.318$ 奈特，另一个方向上
$D_{\textrm{KL}}(Q\|P) \approx 0.807$ 奈特，因此 KL 不是
对称的。三角不等式因另一个理由失败。取三个
单位方差、分别以 $0$、$1$ 与 $2$ 为中心的高斯：公式对每一对相邻分布给出
$D_{\textrm{KL}} = \tfrac{1}{2}$，对外侧一对却给出 $2$，而 $2 > \tfrac{1}{2} + \tfrac{1}{2}$。因为 KL 像均值之间距离的*平方*
那样增长，它表现得像一个平方欧氏距离，
而不是一段真正的长度。

这两种失败都不需要修补。最小化一个散度既不用对称性，也不用
三角不等式，而 KL 的非对称性原来是一项真正的
建模选择（:numref:`sec_mdl-fwd-vs-rev-kl`）。不过，每当一条证明
需要把从 $P$ 到 $Q$、再从 $Q$ 到 $R$ 的比较串起来时，三角
不等式就变得必不可少。幸运的是，我们即将构造的家族
也包含真正的度量。

### f-散度模板（The f-Divergence Template）
:label:`sec_mdl-f-divergences`

使 KL 成为一个有效散度的，是 Gibbs 不等式。让我们仔细检视它的证明，因为任何共享同样两条性质的其他函数，也会给出一个散度。

第一，把 KL 改写成在 $Q$ 下、密度比 $u(x) = p(x)/q(x)$ 的一个函数的期望（expectation）：

$$
D_{\textrm{KL}}(P\|Q) = \sum_x p(x) \log\frac{p(x)}{q(x)}
= \sum_x q(x)\, \frac{p(x)}{q(x)} \log\frac{p(x)}{q(x)}
= \mathbb{E}_{x \sim Q}\big[u(x) \log u(x)\big].
$$

这样看来，KL 用 $Q$ 给每一个结果加权，并通过函数 $u \log u$ 惩罚它的密度比。让我们在 :numref:`sec_mdl-information_theory` 的贯穿例子上核对这个公式，即离散对
$P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$。这里的比值是 $u = 3$、
$0.6$ 与 $\tfrac13$，分别由 $0.2$、$0.5$ 与 $0.3$ 加权：

$$
\begin{aligned}
0.2\,(3 \log 3) &+ 0.5\,(0.6 \log 0.6) + 0.3\,\big(\tfrac13 \log \tfrac13\big) \\
&= 0.659 - 0.153 - 0.110 = 0.396 \textrm{ nats},
\end{aligned}
$$

与我们先前找到的 KL 散度相符。

第二，看非负性的证明。在
:numref:`sec_mdl-information_theory` 里，我们对 $P$ 下的
$-\log(q/p)$ 用了一次 Jensen 不等式（Jensen's inequality）。若改为在 $Q$ 下对函数 $u \log u$ 运行，那同一步论证只用到两个事实：函数是凸的，并且它在 $u = 1$ 处等于零。没有任何东西阻止我们把 $u \log u$ 换成任何具有这两条性质的函数。设 $f : (0, \infty) \to \mathbb{R}$ 是
凸的，且 $f(1) = 0$，并定义 $f(0) = \lim_{u \downarrow 0} f(u)$，它
可以是 $+\infty$。暂时假定凡是 $q(x) = 0$ 的地方都有 $p(x) = 0$，记作
$P \ll Q$，即 $P$ 关于 $Q$ 绝对连续（absolutely continuous），使得在 $Q$ 下的期望能看见全部的 $P$。$P$ 相对于 $Q$ 的
**f-散度**是 :cite:`Csiszar.1967`

$$
D_f(P\|Q) = \mathbb{E}_{x \sim Q}\!\left[ f\!\left( \frac{p(x)}{q(x)} \right) \right].
$$
:eqlabel:`eq_mdl-f-div-def`

逐点地，比值 $u = p/q$ 度量 $P$ 相对于 $Q$ 对 $x$ 高估或低估了多少，而 $f$ 赋予一个在 $u = 1$ 时消失的惩罚。我们称 $f$ 为*散度函数*（divergence function）。许多文献
称它为散度的生成元（generator），我们下面的代码把这些
函数存在一个名为 `generators` 的字典里。然而在正文里，我们把
*生成器*（generator）一词留给产生样本的网络，如
:numref:`sec_gan_objectives`。

要钉死散度何时等于零，我们需要凸性的一条温和加强：若存在一条过 $(1, 0)$ 的直线，在其余各处都严格位于 $f$ 下方，也就是对一切
$u \neq 1$ 以及某个斜率（slope） $c$ 有 $f(u) > c\,(u - 1)$，我们就称 $f$ *在 $1$ 处严格凸*。

**命题（非负性）。** *对任何满足 $f(1) = 0$ 的凸函数 $f$，以及
$P \ll Q$，*

$$
D_f(P\|Q) \geq 0,
$$

*并且若 $f$ 在 $1$ 处严格凸，则 $D_f(P\|Q) = 0$ 当且仅当
$P = Q$。*

**证明。** Jensen 不等式（:numref:`subsec_mdl-jensen`）说，对任何凸函数 $f$ 与随机变量（random variable）
$U$，都有
$\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$。把它用到 $x \sim Q$ 时的 $U = u(x)$。一切都落在单独一个
恒等式上：密度比在 $Q$ 下平均为 $1$，因为
$\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$。因此

$$
D_f(P\|Q) = \mathbb{E}_Q[f(u)] \geq f(\mathbb{E}_Q[u]) = f(1) = 0.
$$

对等号情形，取那条在离开 $1$ 处严格位于 $f$ 下方的支撑线（supporting line） $c\,(u - 1)$。于是 $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$，
而间隙是 $f(u) - c\,(u - 1)$ 的期望，它在 $u \neq 1$ 的各处都严格
为正。因此 $D_f(P\|Q) = 0$ 迫使在每一个
$q(x) > 0$ 的 $x$ 处都有 $u(x) = 1$，也就是 $P = Q$。$\blacksquare$

驱动这条证明的恒等式 $\mathbb{E}_Q[u] = 1$ 还有第二个我们会反复使用的方便
推论：给 $f$ 加上任何倍数 $c\,(u - 1)$
都使每一个散度保持不变，因为 $\mathbb{E}_Q[c\,(u - 1)] = 0$。例如，
函数 $u \log u$ 与 $u \log u - u + 1$ 定义同一个 KL
散度。

到目前为止我们假定了 $P \ll Q$，然而开篇的点质量例子违反
这一条件。一个生成模型开始训练时也处在同一情形，它的
样本与数据占据不相交的区域，因此我们必须把 $D_f$ 推广到
能处理 $q$ 中的零。满足 $p(x) = q(x) = 0$ 的结果毫无贡献。在
$p(x) = 0 < q(x)$ 处，贡献就是 $q(x)\, f(0)$，正如定义
已经所说。在 $q(x) = 0 < p(x)$ 处，比值爆炸，因此我们把
贡献定义为 $q\, f(p/q)$ 当 $q \downarrow 0$ 时的极限。代入
$t = p/q$ 把它改写成 $p\, f(t)/t$，其极限是 $p(x)\, f'(\infty)$，
其中 $f'(\infty) := \lim_{t \to \infty} f(t)/t$。对一个凸函数 $f$，割线（secant） $f(t)/t$ 与导数 $f'(t)$ 在无穷远处共享同一个极限，
这就解释了这个记号。$f(0)$ 或 $f'(\infty)$ 都可以是 $+\infty$。

现在把这条规则用到任意
$d \neq 0$ 的点质量 $\delta_0$ 与 $\delta_d$ 上。在 $x = 0$ 处我们有 $q = 0 < p = 1$，在 $x = d$ 处我们有
$p = 0 < q = 1$，因此

$$
D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \qquad \textrm{for every } d \neq 0.
$$

注意 $d$ 已经从右端消失。这告诉我们一件比 :numref:`tab_mdl-point-mass-table` 单独展示的更强的事：*每一个*
f-散度在不相交的支撑集上都是常数。它无法区分一次近失与一次远失，因此用它训练的模型从分开支撑集的距离那里得到零梯度。对 KL，$f(u) = u \log u$ 给出 $f(0) = 0$
以及 $f'(\infty) = \lim_{t \to \infty} \log t = \infty$，再现了
:numref:`tab_mdl-point-mass-table` 的第一行。另外两行冻住的比较，一旦我们写下它们的散度函数，也就随之而来。

### 常见散度函数（Common Divergence Functions）

:numref:`tab_mdl-f-div-generators` 的每一行对应一种 $f$ 的选择，而 :numref:`fig_mdl-f-div-generators` 把其中六条曲线并排画出来。记录 $u = 1$ 处曲率（curvature）的那一列 $f''(1)$，将在下一小节扮演核心角色。

:常见散度函数。每一行给出一种散度的函数 $f$、它在 $u = 1$ 处的曲率、该散度是否对称，以及它（或它的平方根）是否为度量。
:label:`tab_mdl-f-div-generators`

| 散度 | $f(u)$ | $f''(1)$ | 对称？ | 度量？ |
|:----|:----|:----|:----|:----|
| 正向 KL（forward KL） | $u \log u$ | $1$ | 否 | 否 |
| 反向 KL（reverse KL） | $-\log u$ | $1$ | 否 | 否 |
| Pearson 卡方散度（chi-squared divergence） $\chi^2$ | $(u - 1)^2$ | $2$ | 否 | 否 |
| 平方 Hellinger $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | 是 | $d_{\mathrm{H}}$ 是度量 |
| 全变差 | $\tfrac{1}{2}\lvert u - 1 \rvert$ | 无（折点） | 是 | 是 |
| Jensen–Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | 是 | $\sqrt{\textrm{JS}}$ 是度量 |
| $\alpha$-散度（$\alpha \neq 0, 1$） | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | 仅当 $\alpha = \tfrac{1}{2}$ | $\alpha = \tfrac{1}{2}$ 时的平方根 |

![六个散度函数，光滑曲线已按 $f'(1)(u-1)$ 平移，使每一条都在 $u=1$ 处与零相切而不改变它的散度。在 $u=1$ 附近，光滑曲线是抛物线，曲率为表中所列的 $1, 1, 2, \tfrac12, \tfrac14$，而全变差则有一个尖锐的折点。离开 $u=1$ 之后，它们对分歧的惩罚非常不同：反向 KL 在 $u \to 0$ 时爆炸，KL 与 $\chi^2$ 超线性增长，而全变差线性增长。](../img/mdl-it-f-div-generators.svg)
:label:`fig_mdl-f-div-generators`

**反向 KL**使用 $f(u) = -\log u$，因为
$\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$。
因此交换 KL 的两个自变量只是另一种 $f$ 的选择，两个
方向便并排出现在同一张表里。练习
:exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`a 给出交换任何 f-散度两个自变量的一般
配方。

**全变差**（total variation）使用 $f(u) = \tfrac{1}{2}|u - 1|$，它简化为
$\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$。
我们把它写成 $\textrm{TV}(P, Q)$。它是概率向量之间 $\ell_1$ 距离的一半；在我们贯穿的一对分布上，
$\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$。我们将在 :numref:`sec_mdl-tv-pinsker` 里展开这个数对区分 $P$ 与 $Q$ 意味着什么。
在点质量上，它的散度函数给出
$f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$，解释了
:numref:`tab_mdl-point-mass-table` 的第三行。

**Pearson 卡方散度**使用抛物线 $f(u) = (u - 1)^2$，给出
$\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$。在贯穿的一对分布上，它求值为
$0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$。注意在 $Q$ 很小的地方，失配被加权得有多重：仅第一个结果，那里 $q = 0.2$，
就贡献了总量的 $0.8$。

**Jensen–Shannon 散度** :cite:`Lin.1991` 通过把两个分布都与它们的均匀混合 $M = \tfrac{1}{2}(P + Q)$（质量函数为 $m$）比较，把 KL 对称化：

$$
\textrm{JS}(P, Q)
= \frac{1}{2} D_{\textrm{KL}}(P \,\|\, M)
+ \frac{1}{2} D_{\textrm{KL}}(Q \,\|\, M).
$$
:eqlabel:`eq_mdl-js-def`

因为 $M$ 在 $P$ 或 $Q$ 有质量的任何地方都放质量，比值 $p/m$ 与
$q/m$ 永远不会爆炸：$p/m = 2p/(p + q) \leq 2$，因此每一项 KL 至多是
$\log 2$。于是 JS 是对称且有界的，$0 \leq \textrm{JS}(P, Q) \leq \log 2$，
并且它只在 $P$ 与 $Q$ 有不相交支撑集时（那里凡是 $p > 0$ 都有 $p/m = 2$）才碰到天花板 $\log 2$。引人注目的是，它的平方根是一个真正的
度量 :cite:`Endres.Schindelin.2003`。用比值 $u$ 写出 :eqref:`eq_mdl-js-def`，就得到表中的散度函数（练习
:exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`c），它满足
$f(0) = f'(\infty) = \tfrac12 \log 2$。它们的和是 $\log 2$，即
:numref:`tab_mdl-point-mass-table` 的第二行。我们那条单独的恒等式
$D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ 现在已经解释了全部三行
冻住的比较。

**平方 Hellinger 散度**（squared Hellinger divergence）是
$d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$。它的
平方根 $d_{\mathrm{H}}$ 就是向量 $\sqrt{p}$ 与 $\sqrt{q}$ 之间的欧氏距离，这立刻使 $d_{\mathrm{H}}$ 成为一个
度量（练习
:exref:`ex_mdl-divergences-distances-prove-that-total-variation`b）。

表的最后一行是家族内部的一个连续家族，即
**$\alpha$-散度**（$\alpha$-divergence） :cite:`Amari.2016`，由

$$
f_\alpha(u)=\frac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}.
$$
:eqlabel:`eq_mdl-alpha-generator`

生成。对每一个 $\alpha \neq 0, 1$，这个函数是凸的，满足 $f_\alpha(1) = 0$，
且曲率 $f_\alpha''(1) = 1$。当 $\alpha \to 1$ 时它趋近
$u\log u - u + 1$，当 $\alpha \to 0$ 时它趋近 $-\log u + u - 1$。由于
加上 $u - 1$ 的倍数不改变任何散度，这两个极限恢复
正向 KL 与反向 KL。在它们正中间，在 $\alpha = \tfrac12$ 处，我们得到
$2(\sqrt{u} - 1)^2$（平方 Hellinger 的两倍），而 $\alpha = 2$ 给出
$\chi^2$ 的一半。因此单独一个参数 $\alpha$ 从
反向 KL 经 Hellinger 光滑地插值到正向 KL，再继续到 $\chi^2$（练习
:exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d 把这个
家族接到 Rényi 散度（Rényi divergence）上）。

让我们在贯穿的一对分布上，按两种自变量顺序求前六行的值。KL 应当印出 $0.396$ 与 $0.365$ 奈特，与
:numref:`sec_mdl-information_theory` 相符，而 TV 与 $\chi^2(P\|Q)$ 应当与上面的手算相符。

```{.python .input #divergences-distances-f-table}
def f_divergence(f, p, q):
    """D_f(P||Q) = sum_x q(x) f(p(x)/q(x)); nats for KL/JS, else unitless."""
    return np.sum(q * f(p / q))

generators = {
    'KL':          lambda u: u * np.log(u),
    'reverse KL':  lambda u: -np.log(u),
    'chi^2':       lambda u: (u - 1) ** 2,
    'Hellinger^2': lambda u: (np.sqrt(u) - 1) ** 2,
    'TV':          lambda u: 0.5 * np.abs(u - 1),
    'JS':          lambda u: u / 2 * np.log(u) - (u + 1) / 2 * np.log((u + 1) / 2),
}

p = np.array([0.6, 0.3, 0.1])
q = np.array([0.2, 0.5, 0.3])
for name, f in generators.items():
    print(f'{name:12s} D_f(P||Q) = {f_divergence(f, p, q):.4f}   '
          f'D_f(Q||P) = {f_divergence(f, q, p):.4f}')
```

如所预期，KL 那一行是非对称的，而反向 KL 那一行只是把 KL
那一行的两列对调。$\chi^2$ 那一行也是非对称的（$1.0133$
对 $0.8000$）。对照之下，平方 Hellinger（$0.1862$）、TV（$0.4$）与
JS 是对称的，JS 在 $0.0911$ 奈特，远低于它的天花板
$\log 2 \approx 0.693$。六个散度看了同一对
分布，返回的值跨越一个数量级，从 $0.09$
到 $1.01$。然而若我们把 KL 乘以 $2$，把平方 Hellinger 乘以 $4$，把 JS 乘以
$8$，三个重新缩放后的值是 $0.79$、$0.74$ 与 $0.73$。为什么三个
相当不同的密度比函数几乎一致，而因子 $2$、$4$ 与 $8$ 又从哪里来？

### 局部二次（The Local Quadratic）

:numref:`fig_mdl-f-div-generators` 里的曲线在远离
$u = 1$ 处表现非常不同。然而在 $u = 1$ 附近，它们在相差一个常数因子的意义下塌缩成同一个函数，这或许是整个家族最令人惊讶的性质。本节后面没有任何内容依赖这一小节，因此初读时可以跳过。

因为加上线性项 $c\,(u - 1)$ 使每一个散度保持不变，
值 $f(1) = 0$ 与斜率 $f'(1)$ 都不影响 $D_f$。区分一个光滑散度函数与另一个的第一条性质，是它的
曲率 $f''(1)$。在 $u = 1$ 附近，每一个光滑的 $f$ 看起来都像抛物线
$\tfrac12 f''(1)(u - 1)^2$，而 $(u - 1)^2$ 在 $Q$ 下的期望
正是 $\chi^2$ 散度，
$\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$。令
$r = \max_x |u(x) - 1|$ 度量密度比偏离 $1$ 有多远。

**命题（局部二次）。** *设 $P \ll Q$，设 $0 < r < 1$，设 $f$ 在 $[1 - r, 1 + r]$ 上三次可微，且在那里 $|f'''| \leq B$，并设对每一个 $q(x) > 0$ 的 $x$ 都有 $|u(x) - 1| \leq r$。则*

$$
\left| D_f(P\|Q) - \frac{f''(1)}{2}\, \chi^2(P\|Q) \right|
\leq \frac{B r}{6}\, \chi^2(P\|Q).
$$
:eqlabel:`eq_mdl-f-div-local`

**证明。** 因为 $f(1) = 0$，带余项的泰勒定理（Taylor's theorem）给出
$f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$，其中
$|R(u)| \leq B |u - 1|^3 / 6$。逐项取 $\mathbb{E}_Q$。线性
项消失，因为 $\mathbb{E}_Q[u - 1] = 0$，从而消去一个 $f$ 与另一个之间唯一的
一阶差别。二次项变成
$\tfrac12 f''(1)\, \chi^2(P\|Q)$，而余项满足
$\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$。
$\blacksquare$

简言之，$D_f \approx \tfrac12 f''(1)\, \chi^2$，相对误差（relative error）
与 $r$ 成正比：每当 $P$ 靠近 $Q$，所有光滑的 f-散度都是彼此的标量倍数。我们施加到
KL、平方 Hellinger 与 JS 上的因子 $2$、$4$ 与 $8$，就是 $2/f''(1)$，而这三个
乘积所逼近的目标是 $\chi^2(P\|Q) = 1.013$。在我们贯穿的一对分布上，它们仍
大约短缺四分之一，这并不奇怪：最大的比值是 $3$，因此
$r = 2$，落在命题的假设 $r < 1$ 之外。为了观看二次
近似收紧，让我们沿线段
$P_t = Q + t\,(P - Q)$ 把 $P$ 滑向 $Q$。这把每一个 $u - 1$ 按 $t$ 缩放，给出 $r = 2t$。对
四个光滑散度，我们印出比值
$D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$，它应当
以与 $t$ 成正比的速率收敛到 $1$。

```{.python .input #mdl-divergences-distances-the-local-quadratic}
curvature = {'KL': 1.0, 'reverse KL': 1.0, 'Hellinger^2': 0.5, 'JS': 0.25}
for t in (0.5, 0.1, 0.01):
    p_t = q + t * (p - q)                     # moves P_t toward Q as t -> 0
    chi2 = f_divergence(generators['chi^2'], p_t, q)
    ratios = [f_divergence(generators[name], p_t, q) / (c / 2 * chi2)
              for name, c in curvature.items()]
    print(f't = {t:4}: ' + '  '.join(f'{name} {r:.3f}'
                                     for name, r in zip(curvature, ratios)))
```

在 $t = 0.5$ 处，四个散度大约落在它们二次近似的 $75\%$ 到 $85\%$；在 $t = 0.1$ 处它们超过 $91\%$，在 $t = 0.01$ 处
它们超过 $99\%$。在最后两行之间，$t$ 下降十倍，每一个
短缺也几乎下降十倍，与命题里的线性因子 $r$ 相符。界本身是保守的：对 $t = 0.1$ 处的 KL，我们有
$r = 0.2$ 以及 $|f'''(u)| = 1/u^2 \leq 1/0.8^2$，这允许大约 $10\%$ 的相对误差，而实际间隙只有 $4\%$。对
优化的要点是实际的：光滑的 f-散度只在相距很远的分布上才有意义地不一致，而这正是训练早期、模型仍远离数据时的情形。

在一个参数族（parametric family）内部，这个共同的局部二次由 :numref:`sec_mdl-maximum_likelihood` 的费舍尔信息矩阵（Fisher information matrix）
$\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ 支配。对
一个小的参数步 $\mathbf{h}$，
$q_{\boldsymbol{\theta} + \mathbf{h}}$ 对 $q_{\boldsymbol{\theta}}$ 的密度比展开为
$u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$。
因此
$\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$，所以每一个光滑的 $D_f$ 在 $\mathbf{h} = \mathbf{0}$ 处有海森矩阵（Hessian）
$f''(1)\, \mathbf{I}(\boldsymbol{\theta})$。:numref:`sec_mdl-adaptive-stochastic-methods` 的自然梯度（natural gradient），虽然
通常由 KL 散度来动机，在任何光滑的 f-散度下都会给出同样的更新。全变差是我们表中唯一的例外：它的
散度函数在 $u = 1$ 处有一个折点，那里没有二阶导数，而
练习 :exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`b
探讨这如何改变它在 $P$ 趋近 $Q$ 时的行为。

## 正向 KL 与反向 KL（Forward and Reverse KL）
:label:`sec_mdl-fwd-vs-rev-kl`

最大似然，本书大多数模型背后的训练准则，
最小化把数据放在第一个自变量里的 KL 散度。变分
推断最小化把模型放在第一个自变量里的 KL 散度。两种
顺序在 :numref:`tab_mdl-f-div-generators` 里作为分开的行出现，并且当我们把模型 $Q_{\boldsymbol{\theta}}$（密度为 $q_{\boldsymbol{\theta}}$）
拟合到一个落在模型族之外的目标 $P$ 时，它们把模型推向
相反的方向：

* **正向 KL**，$D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$，
  在*真实*分布上取期望。每当在 $p(x) > 0$ 的点上
  $q_{\boldsymbol{\theta}}(x) \to 0$，散度就爆炸。因此正向 KL 是
  *回避零的*（zero-avoiding），或*覆盖模式的*（mode-covering）：模型必须伸展开来覆盖数据的每一个
  模式，也就是 $p$ 集中的每一个区域，即使那
  迫使它把质量洒到 $P$ 从不访问的空区域上。
* **反向 KL**，$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$，
  在*模型*上取期望。这里，模型因把质量放在真实分布没有质量的地方而受到重罚，而模型忽略的任何模式
  对目标毫无贡献。因此反向 KL 是*迫使为零的*（zero-forcing），
  或*寻找模式的*（mode-seeking）：模型锁住目标中它能
  解释得好的那一部分。

在实践中，方向的选择常常由我们实际能
计算什么来决定。正向 KL 需要来自 $P$ 的样本以及模型的密度，而
最小化它就是最大似然：:numref:`subsec_mdl-nll-crossentropy`
表明，平均负对数似然（negative log-likelihood）等于从
经验分布（empirical distribution）到模型的交叉熵（cross-entropy），它与正向 KL 只差一个与 $\boldsymbol{\theta}$ 无关的常数。反向 KL 需要来自
模型的样本以及目标的密度，并且即使目标
密度只知道到一个归一化常数（normalizing constant），它也能工作。变分推断
（:numref:`sec_mdl-latent-em-elbo`）处在这一设定中：它的目标 $P$ 是一个
带有难以处理的归一化因子的后验（posterior），因此它在可处理的近似
$Q_{\boldsymbol{\theta}}$ 上最小化
$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$。

然而，当两边都有样本和密度时，方向
就成为一项真正的设计选择。从一个教师蒸馏（distillation）出来的学生网络
[(:numref:`sec_lm_distillation`)]{.content-visible when-profile="staging"}，在教师放在前面时会铺开来覆盖教师
可能说的一切，而在学生放在前面时会集中在教师
最可能的输出上。类似地，:numref:`sec_regularized` 里的 KL 惩罚把学到的策略（policy）放在前面，使它远离
参考策略从不采取的动作。

若模型族包含 $P$，两个方向都恢复 $P$。当模型被*误设*（misspecified）时，它们分道扬镳，最清楚的例证是把一个
单高斯拟合到一个双峰混合（bimodal mixture）上。对正向 KL，甚至不需要
优化。因为正向 KL 等于一个常数减去 $\mathbb{E}_P[\log q(X)]$，
它的极小点是用 $P$ 替换经验分布的最大似然高斯，而指数族（exponential family）里的最大似然匹配
期望充分统计量（sufficient statistics）（:numref:`subsec_mdl-moment-matching`）：
$\mu^* = \mathbb{E}_P[X]$ 且 $(\sigma^*)^2 = \textrm{Var}_P(X)$，只要
方差有限。反向 KL 没有这样的闭式（closed form）解，并且它可以在每一个模式附近各有一个局部极小值。

对双峰混合
$P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$，我们可以事先预测
正向拟合。它的均值是 $0.7(-2) + 0.3(2) = -0.8$。它的方差
是分量内方差加上分量间方差，对
权重 $w_1$、$w_2$ 以及相隔 $\Delta$ 的均值，后者等于 $w_1 w_2 \Delta^2$，
给出 $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$。对反向拟合，我们从
两个起点，一次在原点、一次靠近较小的模式，对 $\boldsymbol{\theta} = (\mu, \log\sigma)$ 运行一个无导数优化器（derivative-free optimizer），
并在网格上用数值求积（numerical quadrature）求每一个 KL。对每一次拟合，下一个
单元报告均值、标准差（standard deviation）以及两个散度。

```{.python .input #divergences-distances-fwd-rev-kl}
w, mus, sigmas = np.array([0.7, 0.3]), np.array([-2.0, 2.0]), np.array([0.6, 0.6])
x = np.linspace(-8.0, 8.0, 4001)

def log_components(x, w, mus, sigmas):
    """log(w_k N(x; mu_k, sigma_k^2)) for every component k; shape (k, len(x))."""
    return (np.log(w)[:, None] - 0.5 * np.log(2 * np.pi * sigmas[:, None] ** 2)
            - (x - mus[:, None]) ** 2 / (2 * sigmas[:, None] ** 2))

def log_mix(x, w, mus, sigmas):
    """Log-density of the mixture sum_k w_k N(mu_k, sigma_k^2), computed stably."""
    c = log_components(x, w, mus, sigmas)
    c_max = c.max(axis=0)
    return c_max + np.log(np.exp(c - c_max).sum(axis=0))

log_p = lambda x: log_mix(x, w, mus, sigmas)

def log_q(x, theta):
    mu, log_sigma = theta
    return (-0.5 * np.log(2 * np.pi) - log_sigma
            - (x - mu) ** 2 / (2 * np.exp(2 * log_sigma)))

def kl(log_a, log_b, x):
    """D_KL(A||B) by quadrature on the grid x; in nats."""
    return integrate.trapezoid(np.exp(log_a) * (log_a - log_b), x)

fwd = lambda th: kl(log_p(x), log_q(x, th), x)     # D_KL(P || Q_theta)
rev = lambda th: kl(log_q(x, th), log_p(x), x)     # D_KL(Q_theta || P)

th_fwd = optimize.minimize(fwd, x0=[0.0, 0.0], method='Nelder-Mead').x
th_rev = optimize.minimize(rev, x0=[0.0, 0.0], method='Nelder-Mead').x
th_rev2 = optimize.minimize(rev, x0=[2.5, -0.5], method='Nelder-Mead').x

print(f'{"fit":26s}{"mu":>8s}{"sigma":>7s}'
      f'{"forward KL":>12s}{"reverse KL":>12s}')
for name, th in [('forward-KL fit', th_fwd), ('reverse-KL fit', th_rev),
                 ('reverse-KL fit, 2nd start', th_rev2)]:
    print(f'{name:26s}{th[0]:+8.3f}{np.exp(th[1]):7.3f}'
          f'{fwd(th):12.3f}{rev(th):12.3f}')

d2l.plot(x, [np.exp(log_p(x)), np.exp(log_q(x, th_fwd)),
             np.exp(log_q(x, th_rev))], 'x', 'density',
         legend=['target P (mixture)', 'forward-KL fit', 'reverse-KL fit'],
         figsize=(6, 3))
```

正向拟合与我们的计算相符：$\mu = -0.800$ 且
$\sigma = 1.929 \approx \sqrt{3.72}$。它是一条披在两个
模式上的宽钟形曲线，把可观的质量放在它们之间的谷里，而 $P$ 在那里几乎
没有质量。第一次反向拟合落在 $\mu = -1.998$、$\sigma = 0.603$：它贴住
主导分量，几乎不把质量留在次要分量上。它的反向
KL，$0.356$ 奈特，接近 $\log(1/0.7) \approx 0.357$，即把
$70\%$ 的分量当作整个分布来对待的代价。当从靠近
次要模式处出发时，优化器改为停在 $\mu = +1.995$，反向
KL 为 $1.202$ 奈特，接近 $\log(1/0.3) \approx 1.204$。因此一个变分
近似捕获哪一个模式，取决于它的初始化。

因为反向 KL 在模型下取平均，模型未能访问的任何模式
都从未被检查。目标只注意到所选模式携带
权重 $0.7$（或 $0.3$）而不是 $1$。这就是变分后验
出了名地低估不确定性（uncertainty）的原因：这里反向拟合的标准差是 $0.60$，而目标的是 $1.93$。

最后两列突出显示两个准则在同一个模型上分歧有多尖锐。正向 KL，即最大似然准则，以 $5.98$ 奈特惩罚
主导模式拟合（超过宽拟合的 $0.558$ 奈特的十倍），并以 $14.5$ 奈特惩罚次要模式拟合。在两种情形下，被丢掉的
模式都离模型均值超过六个模型标准差，
那里 $\log q$ 深深为负（练习
:exref:`ex_mdl-divergences-distances-mode-dropping`c）。反向 KL 把
前两次拟合按相反顺序排列，$0.356$ 奈特对 $1.27$：它
不能原谅的，是宽拟合的质量坐在两个模式之间的空谷里。

我们对消失密度的边界规则在极限中捕获这一对照。
对正向 KL，$f(u) = u \log u$ 有 $f'(\infty) = \infty$，因此在 $P$ 有正质量的地方放置零模型质量，代价是无穷，而 $f(0) = 0$ 意味着
在 $P$ 没有质量的地方放置模型质量，完全不增加边界项。对
反向 KL，$f(u) = -\log u$，这两个值互换位置。

## 全变差、Pinsker 不等式与数据处理（Total Variation, Pinsker's Inequality, and Data Processing）
:label:`sec_mdl-tv-pinsker`

知道一个散度等于 $0.4$，本身告诉我们的很少，直到我们
知道那个数实际保证了什么。对全变差，操作
含义完全透明，而 Pinsker 不等式（Pinsker's inequality）把这一含义的大部分
传给 KL 散度。

### 全变差（Total Variation）

散度函数 $\tfrac12|u - 1|$ 是
:numref:`tab_mdl-f-div-generators` 里最简单的条目：它只惩罚比值离 $1$ 的绝对距离。它的散度，即 $p$ 与
$q$ 之间 $\ell_1$ 距离的一半，承认第二种等价形式，使这个数立刻
可解释。全变差是 $P$ 与 $Q$ 赋予任何事件 $A$ 的概率之间的最大间隙：

$$
\textrm{TV}(P, Q) = \frac{1}{2} \sum_x \lvert p(x) - q(x) \rvert
= \sup_{A} \,\lvert P(A) - Q(A) \rvert.
$$
:eqlabel:`eq_mdl-tv-def`

若 $\textrm{TV}(P, Q) = 0.03$，任何事件都不能把两个
分布分开超过三个百分点。上确界（supremum）由事件 $A^\star = \{x : p(x) > q(x)\}$ 达到，即 $P$ 比 $Q$ 更偏好的那些结果。
要验证这一点，任取一个事件 $A$。则
$P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$，
因为从 $A$ 换到 $A^\star$ 只加入非负项并丢掉
非正项。因为 $\sum_x (p(x) - q(x)) = 0$，$p - q$ 的正部与负部
有相等的总幅度，因此右端等于
$\tfrac12 \sum_x |p(x) - q(x)|$；同样的界适用于 $Q(A) - P(A)$。

在我们贯穿的一对分布上，$A^\star$ 只由第一个结果组成，给出
$\textrm{TV} = 0.6 - 0.2 = 0.4$，正如我们先前找到的。:numref:`fig_mdl-tv-area`
对两个连续密度画出同样的几何。全变差
也是一个真正的度量：两种形式都明显对称，而三角
不等式直接从 $\ell_1$ 公式得出（练习
:exref:`ex_mdl-divergences-distances-prove-that-total-variation`a）。

![两个等方差密度，以及它们不一致的区域。$p > q$ 的那一瓣与 $q > p$ 的那一瓣面积相等，而那块共同面积就是全变差距离。达到上确界的事件是 $A^\star = \{p > q\}$，这里是交叉点左侧的半直线：在那里猜 $P$、在别处猜 $Q$，是最优的单样本检验。](../img/mdl-it-tv-area.svg)
:label:`fig_mdl-tv-area`

上确界形式给 TV 一个具体的统计含义。想象把一个
单独样本交给检验者，该样本以相等概率 $\tfrac12$ 从 $P$ 或
从 $Q$ 抽出，并询问是哪一个分布生成了它。任何确定性检验
在样本落入某个区域 $A$ 时回答“$P$”，否则回答“$Q$”，
成功概率为

$$
\tfrac12 P(A) + \tfrac12 \big(1 - Q(A)\big)
= \tfrac12 \big(1 + P(A) - Q(A)\big) \leq \tfrac12 \big(1 + \textrm{TV}(P, Q)\big),
$$

等号在 $A = A^\star$ 处成立。每一个检验对某个 $A$ 都取这种形式（一个
随机化检验只是对确定性检验取平均，并不能做得更好），因此
即使最优检验者也至多比公平抛硬币多赢 $\textrm{TV}/2$。在
我们贯穿的一对分布上，最优检验在第一个结果上回答“$P$”，并且
$70\%$ 的时候是对的。GAN 的判别器（discriminator）（试图把真实
数据与生成样本区分开）以及机器生成文本的检测器，都是
这类检验者，而全变差为二者从单独一个样本能有多准确，设了一道硬天花板。

### Pinsker 不等式（Pinsker's Inequality）

全变差给每一个统计检验定界，而 KL 散度是我们
在实践中通常能计算或控制的量，因为神经网络损失
由对数概率搭建。Pinsker 不等式把二者桥接起来：一个小的 KL
散度认证没有任何检验能可靠地把 $P$ 与 $Q$ 区分开。:numref:`sec_ppo` 里的策略信任域（trust region）是一个经典例子：单调改进
保证是用全变差证明的，却通过 KL 上的一个界来强制执行。

**命题（Pinsker 不等式）。** :cite:`Pinsker.1964,Csiszar.1967`
*对有限集或可数集上的分布 $P$ 与 $Q$，*

$$
\textrm{TV}(P, Q) \;\leq\; \sqrt{ \tfrac{1}{2}\, D_{\textrm{KL}}(P\|Q) }.
$$
:eqlabel:`eq_mdl-pinsker`

**证明。** *第 1 步：两个结果。* 用 $\textrm{Ber}(a)$ 表示正面概率为 $a$ 的一枚硬币。对 $a \in [0, 1]$ 与 $b \in (0, 1)$，我们有
$D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$
以及 $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$。因此我们
需要证明
$\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ 是
非负的。固定 $b$。显然 $\rho(b) = 0$，一阶导数
$\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ 也在
$a = b$ 处消失，并且对 $0 < a < 1$，二阶导数是

$$
\rho''(a) = \frac{1}{a(1-a)} - 4 \geq 0,
$$

因为 $a(1-a) \leq \tfrac{1}{4}$。一个在 $a = b$ 处值与斜率都为零的凸函数，在 $(0, 1)$ 上处处非负，并且由连续性（取
$0 \log 0 = 0$）在端点 $a = 0$ 与 $a = 1$ 处也非负。若 $b$ 是 $0$ 或
$1$，则除非 $a = b$，否则 KL 散度是无穷，因此不等式平凡地
成立。

*第 2 步：约化到两个结果。* 令 $A^\star = \{p > q\}$，并设
$a = P(A^\star)$ 与 $b = Q(A^\star)$，使得 $\textrm{TV}(P, Q) = a - b$。
把 $A^\star$ 内的所有结果合并成一个桶、把 $A^\star$ 外的所有结果合并成另一个桶，从而粗化（coarsen）空间，只能*减小* KL。那
从对数和不等式（log-sum inequality）得出：对非负数 $v_i$ 与 $w_i$，

$$
\sum_i v_i \log\frac{v_i}{w_i} \geq \big(\sum_i v_i\big) \log \frac{\sum_i v_i}{\sum_i w_i},
$$

它本身就是对 $t \mapsto t\log t$ 用一次 Jensen 不等式。
分别把它用到 $A^\star$ 及其补集，得到

$$
D_{\textrm{KL}}(P\|Q) \;\geq\; D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) \;\geq\; 2(a - b)^2
= 2\,\textrm{TV}(P, Q)^2,
$$

整理即得 :eqref:`eq_mdl-pinsker`。$\blacksquare$

在我们贯穿的一对分布上，Pinsker 不等式读作
$0.4 \leq \sqrt{0.396/2} = 0.445$，并且我们可以用手追踪第 2 步。合并
第二个与第三个结果，把这对分布塌缩成两枚硬币，$(0.6, 0.4)$ 与
$(0.2, 0.8)$。它们的 TV 距离仍是 $0.4$，它们的 KL 散度从
$0.396$ 降到 $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ 奈特，而第 1 步把
它下界为 $2\,(0.4)^2 = 0.32$。

对一枚正面概率为 $0.6$ 的硬币与一枚公平硬币比较，KL 是
$0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ 奈特，而 $2\,(0.1)^2 = 0.02$：对
几乎相等的硬币，Pinsker 不等式几乎是紧的。然而关键的是，
没有有用的逆命题。一个在单独一个稀有结果上放置 $q = 0$ 的模型，即使它的 TV 距离很小，KL 也是无穷。对分得很开的分布，这个界也变得空洞，因为 TV 永远不能超过 $1$：两个
相隔 $50$ 的单位方差高斯有 $\textrm{TV} \approx 1$，而
:eqref:`eq_mdl-dd-gaussian-kl` 给出 KL $= 50^2/2 = 1250$ 奈特。

Pinsker 的界在典型分布上有多紧，常数
$\tfrac12$ 能否改进？为检查第一个问题，我们从单纯形（simplex）上均匀抽取 $10{,}000$
对五个结果上的随机分布。为
检查第二个问题，我们让两枚硬币在 $a = b = \tfrac12$ 处彼此靠近：
第 1 步在那里到二阶什么也没丢掉，因此比值
$\textrm{TV}/\sqrt{\textrm{KL}/2}$ 应当一直爬到 $1$。

```{.python .input #divergences-distances-pinsker}
rng = np.random.default_rng()
pr, qr = rng.dirichlet(np.ones(5), 10000), rng.dirichlet(np.ones(5), 10000)
tv = 0.5 * np.abs(pr - qr).sum(axis=1)
kl_pq = np.sum(pr * np.log(pr / qr), axis=1)
ratio = tv / np.sqrt(kl_pq / 2)
print(f'TV / sqrt(KL/2) over 10,000 random pairs: median {np.median(ratio):.2f}, '
      f'max {ratio.max():.3f}')
for delta in (0.1, 0.01, 0.001):
    a, b = np.array([0.5, 0.5]), np.array([0.5 + delta, 0.5 - delta])
    print(f'coins 1/2 vs 1/2 + {delta:5}: TV / sqrt(KL/2) = '
          f'{delta / np.sqrt(kl_div(a, b) / 2):.6f}')
grid = np.linspace(0, 3, 100)
d2l.plot([kl_pq[:2000], grid], [tv[:2000], np.sqrt(grid / 2)], 'KL (nats)',
         'TV', legend=['random pairs', 'sqrt(KL/2)'], fmts=('.', '-'),
         xlim=[0, 3], figsize=(4.5, 3))
```

散点图里的每一个点都落在曲线 $\sqrt{\textrm{KL}/2}$ 之下。
中位数那一对坐在界的大约 $0.8$ 处，而 $10{,}000$
对随机分布里最紧的一对离 $1$ 只差百分之几。一旦 $\textrm{KL} > 2$，
曲线升到 $1$ 以上，界就变得空洞。对几乎公平的硬币，
比值爬过 $0.9899$、$0.9999$ 与 $0.999999$，确认常数
$\tfrac{1}{2}$ 不能再收紧（练习
:exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`c）。
Pinsker 原来的证明有一个更弱的常数；尖锐因子 $\tfrac{1}{2}$
归功于 :citet:`Csiszar.1967`，并独立地归功于 Kullback 与 Kemperman。

### 数据处理（Data Processing）
:label:`subsec_mdl-f-div-data-processing`

一个特征提取器（feature extractor）、一个量化器（quantizer），或任何其他后处理步骤，能否使
两个分布更容易区分？在 Pinsker 的证明里，合并结果
只能减小 KL，而
:numref:`subsec_mdl-kl-chain-rule` 的链式法则（chain rule）表明，丢掉一对变量中的一个也是如此。
同一原则对每一个 f-散度以及
每一种处理形式都成立。一个*信道*（channel） $\kappa(y \mid x)$ 是任何规则，
确定性的或随机化的，把输入 $x$ 变换成输出 $y$。
把 $P$ 通过信道，产生输出分布
$(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$，把 $Q$ 通过则类似地产生
$Q\kappa$。

**命题（f-散度的数据处理）。** *对任何信道 $\kappa$、
满足 $f(1) = 0$ 的凸函数 $f$，以及有限集或可数集上的 $P \ll Q$，*

$$
D_f(P\kappa \,\|\, Q\kappa) \;\leq\; D_f(P\|Q).
$$
:eqlabel:`eq_mdl-f-div-dpi`

**证明。** 因为 $\sum_y \kappa(y \mid x) = 1$，我们可以展开
$D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$。固定
一个满足 $(Q\kappa)(y) > 0$ 的输出 $y$。归一化权重
$\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ 对 $x$ 求和为 $1$，而在这些权重下对
密度比 $p(x)/q(x)$ 取平均，得到
$(P\kappa)(y)/(Q\kappa)(y)$。因此对内层和应用 Jensen 不等式，把它
下界为
$(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$，这正是
$D_f(P\kappa\|Q\kappa)$ 的第 $y$ 项。任何满足 $(Q\kappa)(y) = 0$ 的输出 $y$，必须在
$q(x) > 0$ 的各处都有
$\kappa(y \mid x) = 0$，因而也有 $(P\kappa)(y) = 0$，
对两边都毫无贡献。对 $y$ 求和完成证明。
$\blacksquare$

无论我们挑选哪一个散度函数，处理数据都不能使两个
分布更容易区分。在深度学习里，这个不等式常常
倒过来读：在学到的特征、量化输出，
或数据的任何其他摘要上度量的散度，永远是原始输入之间散度的一个下界。Pinsker 证明里合并结果，只是
确定性信道 $x \mapsto \mathbf{1}(x \in A^\star)$。在我们贯穿的
一对分布上，它把 KL 从 $0.396$ 降到 $0.382$，并把 $\chi^2$ 从
$1.013$ 降到 $0.16/0.2 + 0.16/0.8 = 1$。KL 这一特例也是
:numref:`subsec_mdl-dpi` 里互信息（mutual information）的数据处理不等式（data processing inequality）背后的引擎。

一个可逆变换在两个方向上都充当信道，迫使
:eqref:`eq_mdl-f-div-dpi` 中的等号成立：每一个 f-散度对
重新标记结果或重新缩放坐标轴都不变。对照之下，
:numref:`tab_mdl-point-mass-table` 的最后两行在你重新缩放坐标轴时确实会变。那些距离在对 $d$ 的几何敏感性上得到的，它们在尺度
不变性（scale invariance）上失去。

## Fenchel 共轭与评论家界（The Fenchel Conjugate and the Critic Bound）
:label:`sec_mdl-f-gan-dual`

假设我们有一个从分布
$Q$ 产生样本的生成网络，旁边还有一份来自真实分布 $P$ 的样本数据集。两
堆样本都不能让我们访问 :eqref:`eq_mdl-f-div-def` 所需的密度比 $p(x)/q(x)$。我们仍能只从样本估计 $D_f$ 吗？
结果是，我们可以只用 $P$ 与 $Q$ 下的期望来给任何 f-散度定下界，而那个下界把任何散度变成一个
对抗训练目标。

### 界的推导（Derivation of the Bound）

关键工具是 :numref:`subsec_mdl-convex-conjugate` 里的凸共轭（convex conjugate）。
对一个凸函数 $f$，它的共轭定义为

$$
f^*(t) = \sup_{u}\, \big( ut - f(u) \big),
$$

使得 $-f^*(t)$ 是 $f$ 的斜率为 $t$ 的切线的纵截距
（:numref:`fig_mdl-f-gan-tangent-bound`）。对 $f(u) = u \log u$，
上确界出现在 $\log u + 1 = t$ 处，给出 $f^*(t) = e^{t-1}$。因为一个
凸函数永远位于它的每一条切线上方，我们得到
Fenchel–Young 不等式（Fenchel--Young inequality）：

$$
f(u) \geq ut - f^*(t) \quad \textrm{for all } t,
$$
:eqlabel:`eq_mdl-fenchel-young`

等号在 $t$ 匹配 $f$ 在 $u$ 处的斜率时成立，即
$t = f'(u)$。

![一个凸散度函数，这里是 $f(u)=u\log u$，是它的切线的上包络。斜率为 $t$ 的切线有纵截距 $-f^*(t)$，这里是 $-e^{t-1}$。保住单独一条切线给出 Fenchel–Young 下界，而对斜率取上确界恢复 $f(u)$。把这个不等式逐点用到密度比上，就得到评论家界。](../img/mdl-it-f-gan-tangent-bound.svg)
:label:`fig_mdl-f-gan-tangent-bound`

现在把 :eqref:`eq_mdl-fenchel-young` *逐点用在散度内部*，
让斜率随 $x$ 变化。具体地，任取一个函数 $T(x)$，称为
**评论家**（critic），并代入 $u = p(x)/q(x)$ 与 $t = T(x)$。

**命题（评论家界）。** *设 $f$ 凸且可微，满足
$f(1) = 0$，设 $P \ll Q$，并设 $T$ 是任何满足
$\mathbb{E}_P|T| < \infty$ 与 $\mathbb{E}_Q|f^*(T)| < \infty$ 的评论家。则*

$$
D_f(P\|Q) \;\geq\; \mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))].
$$
:eqlabel:`eq_mdl-f-gan-bound`

*此外，右端对所有评论家的上确界等于
$D_f(P\|Q)$，并且它由 $T^\star(x) = f'\big(p(x)/q(x)\big)$ 达到，
凡是 $T^\star$ 有限的地方*
:cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`。

**证明。** 把 :eqref:`eq_mdl-fenchel-young` 在 $u = p(x)/q(x)$ 与
$t = T(x)$ 处乘以 $q(x) \geq 0$：

$$
q(x)\, f\!\left(\frac{p(x)}{q(x)}\right)
\;\geq\; p(x)\, T(x) - q(x)\, f^*(T(x)).
$$

对 $x$ 求和（或积分）得到 :eqref:`eq_mdl-f-gan-bound`。因为
Fenchel–Young 在 $t = f'(u)$ 处等号成立，选择
$T^\star(x) = f'(p(x)/q(x))$ 把不等式在每一个
$x$ 处变成等式，因而在期望中也如此。$\blacksquare$

:eqref:`eq_mdl-f-gan-bound` 右端的两项都是简单的
期望，一项是 $T$ 在真实数据上的期望，一项是 $f^*(T)$ 在生成样本上的期望，
完全不需要显式密度。因此我们可以把 $T$ 参数化为一个
神经网络，并在小批量（minibatch）上训练它来最大化这个界。对 KL
散度，这个界读作
$D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$，对
每一个评论家 $T$ 都成立。:citet:`Nowozin.Cseke.Tomioka.2016` 的 **f-GAN**（:eqref:`eq_mdl-f-gan-bound` 也因此被称为 f-GAN 界）把这种
变分形式变成一场双人博弈：评论家最大化这个界，使它
跟踪散度，而产生 $Q$ 的生成器最小化它。
:numref:`sec_gan_objectives` 实现并训练这样的配对。

### 最初的 GAN（The Original GAN）

:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 的最初 GAN 在我们选择 $f(u) = u\log u - (u+1)\log(u+1)$ 时，正好从这一框架里掉出来。它的
凸共轭是 $f^*(t) = -\log(1 - e^t)$，对 $t < 0$。若我们把
评论家写成一个判别器 $D(x) \in (0, 1)$ 的对数，令
$T = \log D$，评论家界就变成熟悉的二元交叉熵（binary cross-entropy）博弈：

$$
\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]
= \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))].
$$

最优评论家 $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ 对应于
贝叶斯最优（Bayes-optimal）判别器 $D^\star = p/(p + q)$。与
:numref:`tab_mdl-f-div-generators` 里的 Jensen–Shannon 散度函数 $f_{\textrm{JS}}$ 比较，我们发现
$f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$：Jensen–Shannon 函数的两倍，加上一个 $u - 1$ 的线性项（它不改变任何
散度）以及常数 $f(1) = -\log 4$（它只平移数值）。在
$D^\star$ 处，这场极小极大博弈（minimax game）因此达到 $2\,\textrm{JS}(P, Q) - \log 4$，
在我们贯穿的一对分布上等于 $2(0.0911) - 1.386 = -1.204$。

### 界的局限（Limits of the Bound）

在实践中，评论家界碰到两个局限，而我们可以直接度量
第一个。因为这个界只在 $T^\star$ 处是紧的，一个
训练不足的评论家报告的值小于真实散度。让我们观看一个
评论家在训练时如何合上那个间隙。

在我们离散的贯穿一对分布上，期望是简单的求和，而一个评论家只是
一个三个数的向量，每个结果一个。取 $\chi^2$ 散度，其中
$f(u) = (u-1)^2$，共轭 $f^*(t) = t + t^2/4$，以及最优评论家
$T^\star = 2(p/q - 1)$。（这里共轭对所有实数
$u$ 取上确界；练习 :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`a
推导它，并核对这在 $T^\star$ 处什么也没丢掉。）从
$T = 0$ 出发，那里界是 $0$，我们以步长（step size） $1$ 对这个界做梯度上升（gradient ascent），
它对 $T(x)$ 的导数是
$p(x) - q(x)\,\big(1 + T(x)/2\big)$。由命题，上升必须从下方爬向 $\chi^2(P\|Q) = 1.0133$。作为健全性检查，最后一行
还求值一个过于自信的评论家 $2T^\star$，它指向正确
方向，但以因子二冲过头。

```{.python .input #divergences-distances-f-gan-bound}
def fgan_bound(T, p, q, f_star):
    """E_P[T] - E_Q[f*(T)]: a lower bound on D_f(P||Q) for any critic T."""
    return np.sum(p * T) - np.sum(q * f_star(T))

chi2_star = lambda t: t + t ** 2 / 4    # conjugate of f(u) = (u - 1)^2
exact = f_divergence(generators['chi^2'], p, q)
T, bounds = np.zeros(3), []             # untrained critic: one number per outcome
for step in range(51):
    bounds.append(fgan_bound(T, p, q, chi2_star))
    T = T + (p - q * (1 + T / 2))       # ascent step 1 along p - q f*'(T)
shown = (0, 1, 2, 5, 10, 20, 50)
print(f'exact chi^2(P||Q) = {exact:.4f}')
print('steps ' + ''.join(f'{s:8d}' for s in shown))
print('bound ' + ''.join(f'{bounds[s]:8.4f}' for s in shown))
T_star = 2 * (p / q - 1)                # the optimal critic f'(p/q)
print(f'overconfident critic 2 T*: bound = '
      f'{fgan_bound(2 * T_star, p, q, chi2_star):.4f}')
d2l.plot(np.arange(51), [bounds, [exact] * 51], 'ascent steps', 'value',
         legend=['bound', 'chi^2(P||Q)'], figsize=(4.5, 2.8))
```

五步之后，评论家认证 $1.01$ 中的 $0.70$（大约是
真实散度的 $70\%$）；十步之后它达到 $90\%$，二十步之后达到 $99\%$。这个界在任何时刻都不冲过真实值。即使
过于自信的评论家 $2T^\star$ 也报告零，并不比一个未训练的
评论家更好。在精确期望下，任何对抗散度估计都是一个
低估，而这个数本身从不揭示缺了多少。当
期望被有限样本平均替换时，它只在未用来训练
评论家的新鲜样本上，仍是一个有效的下界（在期望意义下）。

梯度更新也揭示缺失的散度藏在哪里。因为
$T(x)$ 以与 $q(x)$ 成正比的速率移动，评论家在
模型样本最稀少的地方学得最慢。在我们贯穿的一对分布上，那是第一个结果，
那里密度比最大，并且大部分散度住在那里
（练习 :exref:`ex_mdl-divergences-distances-derive-convex-conjugate`b）。

第二个局限把我们带回不相交的支撑集，现在从
评论家的视角来看。把 $T^\star = f'(p/q)$ 形式地推广到
假设 $P \ll Q$ 之外，比值在数据支撑集上等于 $\infty$，在
模型支撑集上等于 $0$，因此 $T^\star$ 在一边取常数值 $f'(\infty)$，
在另一边取 $f'(0)$。因为生成器用
在它自己样本处求值的评论家梯度来更新参数，一个在那里局部为常数的评论家提供零梯度。生成器收不到任何信号
告诉它该往哪边移动。

两个局限都源于同一个根：密度比 $p/q$。有限
样本从不直接把 $p/q$ 交给我们，并且每当支撑集分开，
比值就塌缩到 $0$ 或 $\infty$，抹掉分布相距多远的一切痕迹。在 :numref:`sec_mdl-test-functions-transport` 里，我们转向
完全不依赖密度比的比较。

## 小结

KL 散度是一个宽广家族的一个成员：一个 f-散度在 $Q$ 下对密度比 $p/q$ 的一个凸函数取平均。Jensen 不等式
保证每一个成员的非负性，所有光滑成员在 $P$ 与 $Q$ 靠近时直到它们的曲率 $f''(1)$ 都一致，并且对数据的任何后处理都不能增大任何 f-散度。选择 KL 的方向是一项
建模决定：正向 KL（最大似然）伸展开来覆盖每一个
模式，而反向 KL（变分推断）可以锁住单独一个模式。
在操作上，区分 $P$ 与 $Q$ 的最佳单样本检验以概率 $\tfrac12(1 + \textrm{TV})$ 成功，而 Pinsker 不等式用 $\sqrt{D_{\textrm{KL}}/2}$ 给
TV 定界。利用凸共轭，任何评论家
只用 $P$ 与 $Q$ 上的期望就能给 $D_f$ 定下界，这就是
对抗训练如何从样本估计散度。然而每一个成员
都共享密度比的同一个盲点：在不相交的支撑集上，$D_f$
冻在常数 $f(0) + f'(\infty)$，无论支撑集相距多近或多远。

## 练习

1. **散度函数与自变量顺序。**
   :numref:`tab_mdl-f-div-generators` 的每一行是模板 :eqref:`eq_mdl-f-div-def` 里 $f$ 的一种选择。
    1. 对一个散度函数 $f$，定义 $f^\diamond(u) = u\, f(1/u)$。证明
       $f^\diamond$ 是凸的，满足 $f^\diamond(1) = 0$，并且
       $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$。对 KL
       函数 $u \log u$ 以及 $\chi^2$ 函数 $(u - 1)^2$ 计算 $f^\diamond$，并把
       第二个所定义的散度写成对 $x$ 的求和。
    1. 给 $f$ 加上 $c\,(u - 1)$ 不改变散度。
       证明：每当对某个常数 $c$ 有
       $f^\diamond(u) = f(u) + c\,(u - 1)$ 时，$D_f$ 就是对称的。对
       :numref:`tab_mdl-f-div-generators` 里标为对称的那些行核对该
       条件，并证明对函数 :eqref:`eq_mdl-alpha-generator` 有
       $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$。用这个恒等式
       确认 $\alpha$-散度那一行在“对称？”
       一列中的条目。
    1. 用比值 $u = p/q$ 展开 :eqref:`eq_mdl-js-def`，并
       恢复 :numref:`tab_mdl-f-div-generators` 的 Jensen–Shannon
       函数。
    1. *Rényi 散度。* 对 $\alpha > 0$，$\alpha \neq 1$，定义
       $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ :cite:`Renyi.1961`。证明
       $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$，并且 $D_\alpha$ 是
       $D_{f_\alpha}$ 的增函数。由此推出 $D_\alpha \geq 0$，并且 $D_\alpha$
       满足数据处理不等式 :eqref:`eq_mdl-f-div-dpi`。
       求 $\lim_{\alpha \to 0} D_\alpha(P\|Q)$，并解释为什么每当 $p$ 与 $q$ 在相同结果上为正时它就是 $0$。为什么
       Rényi 家族因此在 $\alpha \to 0$ 时*到不了*反向 KL，而
       $D_{f_\alpha}$ 却能？
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

1. **散度中的度量。**
   :numref:`tab_mdl-f-div-generators` 的最后一列记录哪些散度是
   度量。
    1. 从 TV 的半 $\ell_1$ 形式证明三角不等式。
    1. 证明 Hellinger 距离（Hellinger distance） $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$
       是向量
       $\big(\sqrt{p(x)}\big)_x$ 与 $\big(\sqrt{q(x)}\big)_x$ 之间的欧氏距离，从而
       $d_{\mathrm{H}}$ 是一个度量。找出两个结果上的三个分布，
       使得 $d_{\mathrm{H}}^2$ 与 JS 都违反三角
       不等式。
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

1. **丢掉一个模式的代价。** 一个模型 $Q$ 错过数据
   分布 $P$ 的一部分。
    1. 设 $P = (1 - w)\, Q + w R$，其中 $0 < w < 1$，而 $R$ 是
       一个集合上的分布，$Q$ 对该集合赋予概率零。把
       $D_{\textrm{KL}}(P\|Q)$、$D_{\textrm{KL}}(Q\|P)$、
       $\textrm{TV}(P, Q)$ 与 $d_{\mathrm{H}}^2(P, Q)$ 计算成 $w$ 的函数。
       KL 的哪一个方向惩罚缺失的质量？当 $w \to 0$ 时，那些有限
       散度如何表现？
    1. 现在设
       $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$，
       间隔 $\Delta = |m_2 - m_1|$，并设模型
       $Q = \mathcal{N}(m_1, s^2)$ 只保留第一个分量。证明对每一个 $\Delta$ 都有
       $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$，
       等号在极限 $\Delta \to \infty$ 中成立，并把该极限与
       (a) 联系起来。用这个界解释把一个高斯拟合到混合上所印出的两个反向 KL 值，$0.356$ 与
       $1.202$ 奈特。
    1. 假定分量分得很开，使得几乎每一个
       $x$ 至多在其中一个分量下有不可忽略的密度。证明
       $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$。对该实验的混合求这个近似的值，并用
       `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)` 核对它。该实验
       在它的正向 KL 一列印出两个值可供比较：
       反向 KL 拟合处的 $5.981$ 奈特，其参数
       $(-1.998, 0.603)$ 并不恰好是 $(-2, 0.6)$，以及正向拟合处的 $0.558$ 奈特。
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

1. **局部二次区域。** 命题
   :eqref:`eq_mdl-f-div-local` 给 $D_f$ 与
   $\tfrac12 f''(1)\, \chi^2$ 之间的间隙定界。
    1. :numref:`sec_mdl-information_theory` 的练习 :exref:`ex_mdl-information-theory-gaussian-kl`b
       找出高斯 KL 散度的两个
       方向最先开始不同的阶。KL 与反向 KL 函数的哪一条性质解释那个阶？把
       证明的泰勒展开再推进一项，并证明局部二次实验所印出的比值是
       $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$，其中
       $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$，对贯穿的一对分布大约是 $0.49$。对四个函数计算 $f'''(1)/f''(1)$。
       为什么反向 KL 在 $t = 0.01$ 处的短缺是 KL 的两倍，并且
       为什么平方 Hellinger 与 JS 在那里印出相同的值？
    1. 全变差函数 $\tfrac{1}{2}|u - 1|$ 在 $1$ 处没有二阶
       导数。对
       $t \in (0, 1]$，令 $P_t = Q + t\,(P - Q)$。$\textrm{TV}(P_t, Q)$ 与
       $\chi^2(P_t\|Q)$ 如何随 $t$ 缩放？由此解释为什么 Pinsker
       不等式 :eqref:`eq_mdl-pinsker` 用 KL 的平方根给 TV 定界，而不是用 KL 的一个倍数。
    1. 设 $P$ 与 $Q$ 是正面概率为 $b$ 与
       $b + \delta$ 的硬币。用命题证明
       $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$。
       :numref:`sec_mdl-coding-compression` 的练习 :exref:`ex_mdl-information-theory-two-part-coin`a
       直接从 Bernoulli KL 散度得到同样的展开。因子
       $1/\big(b(1-b)\big)$ 是这枚硬币的费舍尔信息
       （:numref:`sec_mdl-maximum_likelihood`）。求
       $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ 当 $\delta \to 0$ 时的极限，以及使 Pinsker 不等式在这个极限中是紧的那些 $b$ 的值。
       Pinsker 不等式之后的硬币实验取
       $b = \tfrac{1}{2}$，并在
       $\delta = 10^{-3}$ 处印出比值 $0.999999$。为什么比值以速率
       $\delta^2$ 而不是 $\delta$ 趋近 $1$？
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

1. **Hellinger 界与检验。** ● 一旦 $D_{\textrm{KL}} > 2$，Pinsker 不等式就是空洞的。设
   $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$
   是 Bhattacharyya 系数（Bhattacharyya coefficient）。
    1. 用 $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$，证明 $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$。
    1. 用
       :numref:`sec_mdl-geometry-linear-algebraic-ops` 的 Cauchy–Schwarz 不等式，证明
       $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$，
       并把这个界改写成 $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$。
    1. 用 Jensen 不等式证明
       $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$，并得出
       Bretagnolle–Huber 不等式（Bretagnolle--Huber inequality）
       $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$
       :cite:`Bretagnolle.Huber.1978,Canonne.2022`。对哪些
       $D_{\textrm{KL}}$ 的值，它比 :eqref:`eq_mdl-pinsker` 更紧？
    1. 一个检验看见 $n$ 个独立样本，全部来自 $P$ 或全部来自 $Q$，
       每种情形概率为 $\tfrac{1}{2}$。用 (c) 以及
       :numref:`subsec_mdl-kl-chain-rule` 里 KL 对独立样本的可加性，证明每一个检验
       以至少 $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$ 的概率出错。
       错误概率至多为 $\eta$ 需要多少样本？为什么 Pinsker 不等式给不出这类界？
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

1. **共轭与评论家。** 评论家界 :eqref:`eq_mdl-f-gan-bound`
   需要散度函数的共轭 $f^*$。
    1. 推导 $\chi^2$ 函数
       $f(u) = (u - 1)^2$ 的共轭 $f^*(t) = t + t^2/4$，对 $u \in \mathbb{R}$ 取上确界，以及
       它的最优评论家 $T^\star = 2(p/q - 1)$。在该函数的定义域 $u \in (0, \infty)$ 上重做计算，并证明
       上确界对 $t \geq -2$ 是 $t + t^2/4$，对 $t \leq -2$ 是 $-1$。
    1. 使用 $\mathbb{R}$ 上的共轭。证明对每一个评论家 $T$，
       $\chi^2(P\|Q)$ 与这个界之间的间隙等于
       $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$。由此推出一个缩放后的评论家 $T = c\,T^\star$ 认证
       $\chi^2(P\|Q)\,(2c - c^2)$，这就解释了实验对 $2T^\star$ 所印出的值。证明实验的一步上升把 $T(x) - T^\star(x)$ 乘以 $1 - q(x)/2$。十步之后，贯穿一对分布的哪一个结果解释了间隙的大部分，为什么？对哪些步长，上升收敛？
    1. 在 $u \in (0, \infty)$ 上计算全变差函数
       $f(u) = \tfrac{1}{2}|u - 1|$ 的共轭。证明
       取值在 $[-\tfrac{1}{2}, \tfrac{1}{2}]$ 里的评论家足以
       最大化这个界，并得出
       $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$，
       对所有满足 $|g| \leq \tfrac{1}{2}$ 的函数 $g$，这是
       :numref:`sec_mdl-ipm-mmd` 所研究的那类上确界。哪一个 $g$ 达到
       它？
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

[讨论](https://d2l.discourse.group/t/36835)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.3]{.kicker}

f-散度与变分对偶（f-Divergences and Variational Duals）<br>**密度比 · 正向 KL 对反向 KL · 全变差 · Pinsker 不等式 · Fenchel 对偶 · f-GAN**
:::
:::

::: {.slide title="不相交支撑集为何破坏密度比损失（Why Disjoint Supports Break Density-Ratio Losses）"}
[动机：点质量诊断]{.kicker}

::: {.cols .vc}
::: {.col}
比较两个相距 $d > 0$ 的点质量 $P = \delta_0$ 与 $Q = \delta_d$：

- **冻住的 $f$-散度（$u = p/q$）：** 对每一个 $d > 0$，$D_{\textrm{KL}} = \infty$，$\textrm{JS} = \log 2 \approx 0.693$，以及 $\textrm{TV} = 1.000$，提供**零梯度**把 $Q$ 拉向 $P$。
- **感知几何的度量：** RBF $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ 提供局部梯度，而 Wasserstein $W_1(\delta_0, \delta_d) = |d|$ 在所有距离上都提供单位梯度 $\pm 1$。
:::

::: {.col .fig .big}
@fig:ch37-info-disjoint-point-masses
:::
:::
:::

::: {.slide title="用代码核对点质量诊断（Checking the Point-Mass Diagnostic in Code）"}
[不相交原子上的五种比较]{.kicker}

把 $\delta_0$ 与 $\delta_d$ 表示成原子 $\{0, d\}$ 上的概率向量 $(1, 0)$ 与 $(0, 1)$，直接再现这张表：

@!mdl-divergences-distances-divergences-and-distances-between-distributions-1

- 本节研究密度比家族（**$f$-散度**）以回答三个问题：（1）正向 KL 与反向 KL 在误设模型上如何不同，（2）全变差与 Pinsker 不等式为统计检测器保证了什么，以及（3）凸对偶如何经由一个评论家网络从样本估计任何 $D_f$。
:::

::: {.slide title="散度与真正的概率度量（Divergences Versus True Probability Metrics）"}
[数学基础]{.kicker}

::: {.cols .vc}
::: {.col}
- **散度公理：** $D(P, Q) \ge 0$ 且 $D(P, Q) = 0 \iff P = Q$。
- **真正的度量公理：** 还要求对称性 $D(P, Q) = D(Q, P)$ 以及三角不等式 $D(P, R) \le D(P, Q) + D(Q, R)$（由 TV、$d_{\mathrm{H}}$、$\sqrt{\textrm{JS}}$、MMD、$W_1, W_2$ 满足）。
- **为什么 KL 不是度量：** 非对称（在 $\mathcal{N}(0,1)$ 对 $\mathcal{N}(0,4)$ 上 $0.318 \neq 0.807$），并且表现得像一个*平方*距离 $\tfrac12(\mu_1 - \mu_2)^2$，违反三角不等式（$2 > \tfrac12 + \tfrac12$）。
:::

::: {.col .fig .big}
@fig:ch37-info-divergence-vs-metric
:::
:::
:::

::: {.slide title="f-散度模板与非负性（The f-Divergence Template and Non-Negativity）"}
[统一密度比散度]{.kicker}

把 KL 散度改写成 $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$，其中 $u(x) = p(x)/q(x)$ 是密度比，就揭示一个一般模板：把 $u \log u$ 换成任何满足 $f(1) = 0$ 的凸函数 $f : (0, \infty) \to \mathbb{R}$（假定 $P \ll Q$）：

$$D_f(P \| Q) = \mathbb{E}_{x \sim Q}\!\left[f\!\left(\frac{p(x)}{q(x)}\right)\right]$$

- **非负性的一行证明（Jensen 不等式）：** 因为密度比在 $Q$ 下平均为 $1$（$\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$），$f$ 的凸性立刻给出：
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$
- **严格正性与仿射不变性：** 若 $f$ 在 $u = 1$ 处严格凸（对一切 $u \neq 1$ 有 $f(u) > c(u-1)$），则 $D_f(P \| Q) = 0 \iff u(x) = 1$ 处处成立（$P = Q$）。此外，给 $f(u)$ 加上 $c(u - 1)$ 不改变任何散度，因为 $\mathbb{E}_Q[c(u - 1)] = 0$。
:::

::: {.slide title="常见散度函数及其性质（Common Divergence Functions and Their Properties）"}
[f-散度目录]{.kicker}

::: {.cols .vc}
::: {.col}
- **非对称生成元：** 正向 KL（$u\log u$，$f''(1)=1$）、反向 KL（$-\log u$，$f''(1)=1$），以及 Pearson $\chi^2$（$(u-1)^2$，$f''(1)=2$）。
- **对称且为度量的生成元：** 平方 Hellinger（$(\sqrt{u}-1)^2$，$f''(1)=1/2$）、Jensen–Shannon（$f''(1)=1/4$，$\sqrt{\textrm{JS}} \le \sqrt{\log 2}$），以及全变差（$\tfrac12|u-1|$，在 $u=1$ 处有 V 形折点）。
:::

::: {.col .fig .big}
@fig:ch37-info-f-divergence-catalog
:::
:::
:::

::: {.slide title="u = 1 附近散度生成元的几何（Geometry of Divergence Generators Near u = 1）"}
[比较惩罚形状]{.kicker}

把每一个光滑生成元按 $f'(1)(u - 1)$ 平移，使所有曲线都在 $u = 1$ 处与零相切，就揭示它们如何在局部一致、却在尾部散开：

::: {.cols .vc}
::: {.col}
- **在 $u = 1$ 附近（局部一致）：** 每一条光滑曲线都是抛物线 $\tfrac12 f''(1)(u - 1)^2$，而全变差有一个 V 形折点。
- **当 $u \to 0$（$p \ll q$，模型把质量放在空区域）：** 反向 KL（$-\log u$）爆炸到 $+\infty$，重罚虚假的模型模式。
- **当 $u \to \infty$（$p \gg q$，模型错过数据）：** 正向 KL（$u \log u$）与 $\chi^2$（$(u-1)^2$）超线性增长，而 TV 与 JS 只线性增长。
:::

::: {.col .fig}
@fig:mdl-it-f-div-generators
:::
:::
:::

::: {.slide title="边界规则：不相交支撑集为何冻住 D_f（Boundary Rules: Why Disjoint Supports Freeze D_f）"}
[奇异测度与不相交支撑集]{.kicker}

当 $P$ 与 $Q$ 把质量放在对方消失的区域上时，$D_f(P \| Q)$ 会发生什么？

- **在 $p = 0$ 与 $q = 0$ 处的边界极限：**
  - 在 $p(x) = 0 < q(x)$（$u = 0$）处，贡献是 $q(x)\,f(0)$，其中 $f(0) = \lim_{u \downarrow 0} f(u)$。
  - 在 $q(x) = 0 < p(x)$（$u \to \infty$）处，取 $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$，给出 $p(x)\,f'(\infty)$，其中 $f'(\infty) = \lim_{t \to \infty} f(t)/t$。
- **不相交点质量上的普适常数（$d \neq 0$）：** 在 $x = 0$（$p=1, q=0$）与 $x = d$（$p=0, q=1$）处：
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  - **正向 KL（$u\log u$）：** $f(0) = 0$，$f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$。
  - **Jensen–Shannon：** $f(0) = \tfrac12\log 2$，$f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$。
  - **全变差（$\tfrac12|u-1|$）：** $f(0) = \tfrac12$，$f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$。
:::

::: {.slide title="在贯穿一对分布上求六个 f-散度（Evaluating Six f-Divergences on the Running Pair）"}
[数值比较]{.kicker}

在 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$ 上，六个散度跨越一个数量级（$0.091$ 到 $1.013$），然而按 $2/f''(1)$ 重新缩放后，$2\,\textrm{KL} = 0.79$、$4\,d_{\mathrm{H}}^2 = 0.74$ 与 $8\,\textrm{JS} = 0.73$ 几乎重合：

@!divergences-distances-f-table
:::

::: {.slide title="局部二次定理：所有光滑 D_f 一致（Local Quadratic Theorem: All Smooth D_f Agree）"}
[二阶泰勒展开]{.kicker}

::: {.cols .vc}
::: {.col}
把 $f(u)$ 在 $u = 1$ 附近展开并取 $\mathbb{E}_Q$，就消去一阶项 $f'(1)\mathbb{E}_Q[u - 1] = 0$：

$$D_f(P \| Q) \approx \frac{f''(1)}{2}\,\chi^2(P \| Q)$$

- **普适的局部几何：** 在 $P = Q$ 附近，$2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$。
- **费舍尔信息度量：** 对 $q_{\boldsymbol{\theta}+\mathbf{h}}$ 对 $q_{\boldsymbol{\theta}}$，$D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$。
:::

::: {.col .fig}
@fig:ch37-info-local-chi2-collapse
:::
:::
:::

::: {.slide title="用代码验证局部二次收敛（Verifying Local Quadratic Convergence in Code）"}
[渐近一致]{.kicker}

把 $P_t = Q + t(P - Q)$ 滑向 $Q$，就把 $r = 2t$ 缩放；当 $t$ 从 $0.1$ 十倍下降到 $0.01$ 时，$D_f(P_t \| Q)$ 与 $\tfrac12 f''(1)\chi^2(P_t \| Q)$ 之间的相对间隙也十倍下降到 $< 1\%$：

@!mdl-divergences-distances-the-local-quadratic
:::

::: {.slide title="正向 KL 对反向 KL：覆盖模式对寻找模式（Forward vs. Reverse KL: Mode-Covering vs. Seeking）"}
[非对称性作为建模选择]{.kicker}

::: {.cols .vc}
::: {.col}
- **正向 KL $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$（回避零 / 覆盖模式）：** 当数据上 $q_{\boldsymbol{\theta}}(x) \to 0$ 时爆炸（$f'(\infty) = \infty$），伸展覆盖 $P$ 的所有模式（最大似然）。
- **反向 KL $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$（迫使为零 / 寻找模式）：** 当模型样本上 $p(x) \to 0$ 时爆炸（$f(0) = \infty$），以代价 $-\log w_k$ 锁住 $P$ 的单独一个模式（变分推断，基于人类反馈的强化学习（reinforcement learning from human feedback, RLHF））。
:::

::: {.col .fig .big}
@fig:ch37-info-forward-vs-reverse-kl
:::
:::
:::

::: {.slide title="把一个单高斯拟合到双峰混合（Fitting a Single Gaussian to a Bimodal Mixture）"}
[误设模型的行为]{.kicker}

考虑把 $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ 拟合到非对称双峰混合 $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$：

- **精确的正向 KL 拟合（矩匹配（moment matching））：** 最小化 $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ 匹配 $P$ 的均值与方差：
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$
- **反向 KL 的局部极小值（模式丢弃（mode dropping））：** 若 $Q_{\boldsymbol{\theta}}$ 匹配携带混合权重 $w_k$ 的单独一个分量 $\mathcal{N}(\mu_k, 0.6^2)$，则在该模式上 $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$，因此：
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  - 锁住 $70\%$ 的模式（$\mu \approx -2, \sigma \approx 0.6$）代价为 $\ln(1/0.7) \approx 0.357\text{ nats}$；锁住 $30\%$ 的模式（$\mu \approx +2$）代价为 $\ln(1/0.3) \approx 1.204\text{ nats}$。
:::

::: {.slide title="可视化覆盖模式与寻找模式的拟合（Visualizing Mode-Covering and Mode-Seeking Fits）"}
[数值优化演示]{.kicker}

注意反向 KL 如何把目标标准差低估超过 $3$ 倍（$\sigma = 0.603$ 对 $1.929$），并收敛到离初始化更近的那个模式：

@!divergences-distances-fwd-rev-kl
:::

::: {.slide title="全变差与最优单样本检验（Total Variation and Optimal Single-Sample Tests）"}
[TV 的操作含义]{.kicker}

全变差距离 $\textrm{TV}(P, Q) = 0.4$ 在物理上保证了什么？

::: {.cols .vc}
::: {.col}
- **最坏情形的事件差异：**
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$
- **最优分离事件：** 上确界由 $A^\star = \{x : p(x) > q(x)\}$ 达到，因为 $p - q$ 的正瓣与负瓣面积相等。
- **假设检验天花板：** 给定一次从 $P$ 或 $Q$ 等可能抽出的样本，*任何*检测器（GAN 判别器或 AI 文本检测器）成功的概率至多为 $\tfrac12(1 + \textrm{TV}(P, Q))$。
:::

::: {.col .fig}
@fig:mdl-it-tv-area
:::
:::
:::

::: {.slide title="Pinsker 不等式：用 KL 给 TV 定界（Pinsker's Inequality: Bounding TV via KL）"}
[经由对数和的两步证明]{.kicker}

::: {.cols .vc}
::: {.col}
**Pinsker 不等式**用对数概率散度给最坏情形的事件移位定界：

$$\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$$

- **第 1 步（粗化到 $A^\star = \{p > q\}$）：** 取 $a = P(A^\star), b = Q(A^\star)$（$a - b = \textrm{TV}$），数据处理给出 $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$。
- **第 2 步（Bernoulli 曲率 $\ge 4$）：** $\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$。
:::

::: {.col .fig}
@fig:ch37-info-pinsker-coarsening-proof
:::
:::
:::

::: {.slide title="Pinsker 不等式的尖锐性与局限（Sharpness and Limits of Pinsker's Inequality）"}
[蒙特卡洛验证]{.kicker}

在 $10{,}000$ 对随机的五结果分布上，$\textrm{TV}/\sqrt{\textrm{KL}/2}$ 的中位数大约是 $0.78$，并且从不越过 $1$，而几乎公平的硬币（$\delta \to 0$）证明常数 $\tfrac12$ 不能改进：

@!divergences-distances-pinsker
:::

::: {.slide title="f-散度的数据处理不等式（The Data-Processing Inequality for f-Divergences）"}
[信道下的单调性]{.kicker}

一个特征提取器、量化器，或随机化变换，能否使两个分布 $P$ 与 $Q$ 更容易区分？

- **马尔可夫信道变换：** 设 $\kappa(y \mid x)$ 是任何把 $x \mapsto y$ 的转移核（transition kernel），产生输出分布 $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ 与 $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$。
- **普适收缩定理：** 对每一个输出 $y$，在后验权重 $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ 下应用 Jensen 不等式，证明对*每一个* $f$-散度：
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$
- **对深度学习的两条关键推论：**
  1. 在提取特征 $\phi(x)$ 上度量的任何散度，都是原始空间散度 $D_f(P \| Q)$ 的一个*下界*。
  2. 任何可逆变换 $\phi$ 在两个方向上都充当信道，迫使 $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$（**坐标尺度不变性**）。
:::

::: {.slide title="Legendre–Fenchel 共轭与切线界（Legendre–Fenchel Conjugate and Tangent Bounds）"}
[凸对偶基础]{.kicker}

当我们只有来自 $P$ 与 $Q$ 的样本、无法求值 $p(x)/q(x)$ 时，如何估计 $D_f(P \| Q)$？

::: {.cols .vc}
::: {.col}
- **凸共轭：** 每一个凸函数 $f(u)$ 是它的斜率为 $t$、截距为 $-f^*(t)$ 的切线的上包络：
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$
- **Fenchel–Young 不等式：** 对每一个 $u$ 与斜率 $t$：
  $$f(u) \ge ut - f^*(t)$$
  等号在 $t = f'(u)$ 处成立。
- **例子：** $f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$；$f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$。
:::

::: {.col .fig}
@fig:mdl-it-f-gan-tangent-bound
:::
:::
:::

::: {.slide title="变分评论家界与 f-GAN 训练（The Variational Critic Bound and f-GAN Training）"}
[从样本估计散度]{.kicker}

::: {.cols .vc}
::: {.col}
应用 $f(p/q) \ge (p/q)T(x) - f^*(T(x))$ 并在 $Q$ 下取平均，就消去未知的密度比：

$$D_f(P \| Q) \ge \mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}\big[f^*(T(x))\big]$$

- **最优评论家：** 在 $T^\star(x) = f'(p(x)/q(x))$ 处达到等号（对 KL 是 $1 + \log(p/q)$；对 $\chi^2$ 是 $2(p/q - 1)$）。
- **最初的 GAN：** $T(x) = \log D(x)$ 与 $-f^*(T) = \log(1 - D(x))$ 恢复 $2\,\textrm{JS}(P, Q) - \log 4$。
:::

::: {.col .fig}
@fig:ch37-info-fgan-variational-game
:::
:::
:::

::: {.slide title="把最初的 GAN 恢复为 JS 对偶（Recovering the Original GAN as a JS Dual）"}
[二元交叉熵判别器]{.kicker}

Goodfellow 等人（2014）的最初 GAN 目标是 $f$-GAN 评论家界的一个特例：

- **1. 选择生成元与共轭：** 取 $f(u) = u\log u - (u+1)\log(u+1)$，它在 $t < 0$ 上的共轭是 $f^*(t) = -\log(1 - e^t)$。
- **2. 经由 sigmoid 判别器 $D(x) \in (0, 1)$ 参数化评论家：** 令 $T(x) = \log D(x)$ 把 $-f^*(T(x))$ 变成 $\log(1 - D(x))$，得到二元交叉熵博弈：
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$
- **3. 最优判别器与 JS 值：** 令 $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ 给出贝叶斯最优判别器 $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$。因为 $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$，在 $D^\star$ 处的值恰好是 $2\,\textrm{JS}(P, Q) - \log 4$。
:::

::: {.slide title="对抗评论家界的实际陷阱（Practical Pitfalls of Adversarial Critic Bounds）"}
[低估与梯度消失]{.kicker}

在 $P = (0.6, 0.3, 0.1)$ 对 $Q = (0.2, 0.5, 0.3)$（$\chi^2 = 1.0133$）上用梯度上升训练一个 $\chi^2$ 评论家，暴露变分界的两个结构性局限：

@!divergences-distances-f-gan-bound
:::

::: {.slide title="对抗评论家界的实际陷阱（续）（Practical Pitfalls of Adversarial Critic Bounds (cont.)）"}
[低估与梯度消失]{.kicker}

- **向下偏差与不相交支撑集饱和：** 任何次优评论家（$T \neq T^\star$，包括 $2T^\star$）都以 $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$ 低估 $D_f$；在不相交支撑集上，$T^\star$ 是常数（数据上为 $f'(\infty)$，模型样本上为 $f'(0)$），给生成器零梯度。
:::

::: {.slide title="概念检查：f-散度、Pinsker、评论家（Concept Check: f-Divergences, Pinsker, Critics）"}
[检查你的理解]{.kicker}

完成这三项计算：

1. **手算：** 对 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$，计算 $\textrm{TV}(P, Q)$ 与 Pearson 的 $\chi^2(P \| Q)$。哪一个结果支配 $\chi^2(P \| Q)$，为什么？
2. **AI 文本检测器天花板：** 假设人类文本 $P$ 与 LLM 文本 $Q$ 满足 $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$。任何单样本检测器在 $50/50$ 混合上能达到的最高准确率是多少？把文本通过一个特征提取器有帮助吗？
3. **解读一个评论家分数：** 一个用 $\chi^2$ 共轭 $f^*(t) = t + t^2/4$ 训练的评论家，在一份新鲜的留出测试集上报告 $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$。你能对真实的 $\chi^2(P \| Q)$ 得出什么结论？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **TV 与 $\chi^2$：** $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$（在 $A^\star = \{1\}$ 上达到）。$\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$；结果 $1$ 贡献 $0.80$，因为 $\chi^2$ 除以 $q_1 = 0.2$。
2. **检测器天花板：** 由 Pinsker，$\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$，因此最大准确率是 $\tfrac12(1 + \textrm{TV}) \le 55\%$。由数据处理，任何特征提取器都不能增大 $D_{\textrm{KL}}$ 或 $\textrm{TV}$。
3. **评论家界：** 在新鲜样本上，期望意义下 $\chi^2(P \| Q) \ge 0.70$——它是一个认证的下界，但若 $T \neq T^\star$ 则可能大得多（正如我们上升的第 5 步，那里真实值是 $1.0133$）。
:::
:::

::: {.slide title="小结：f-散度族与对偶（Summary: The f-Divergence Family and Duals）"}
[要点]{.kicker}

| 概念 / 工具 | 数学形式 | 关键性质 / 定理 | 深度学习角色与注意 |
|:--|:---|:---|:---|
| **$f$-散度** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | 由 Jensen 有 $D_f \ge 0$；局部有 $D_f \approx \tfrac12 f''(1)\chi^2$ | 统一 KL、反向 KL、$\chi^2$、Hellinger、TV、JS；在不相交支撑集上冻在 $f(0)+f'(\infty)$ |
| **正向 KL 对反向 KL** | $\mathbb{E}_P[\log(p/q)]$ 对 $\mathbb{E}_Q[\log(q/p)]$ | $f'(\infty) = \infty$（正向）对 $f(0) = \infty$（反向） | 正向 KL（最大似然估计（maximum likelihood estimation, MLE））覆盖所有模式；反向 KL（变分推断（variational inference, VI））锁住一个模式并低估方差 |
| **全变差（TV）** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | 最优单样本检验准确率是 $\tfrac12(1 + \textrm{TV})$ | $[0, 1]$ 上的真正度量；在不相交支撑集上饱和于 $1$ |
| **Pinsker 不等式** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | 当 $P \to Q$ 时尖锐常数 $1/2$；没有逆命题 | 把 KL 信任域（近端策略优化（proximal policy optimization, PPO））转化成最坏情形事件界 |
| **数据处理** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | 在任何信道 $\kappa(y \mid x)$ 下收缩 | 特征散度给输入散度定下界；尺度不变性 |
| **Fenchel 评论家界** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | 在 $T^\star = f'(p/q)$ 处是紧的；对 GAN 是 $2\,\textrm{JS} - \log 4$ | 使仅凭样本的对抗训练（$f$-GAN）成为可能，但对不完美的 $T$ 向下有偏 |
:::
