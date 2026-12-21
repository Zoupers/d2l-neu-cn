# 基于得分的比较（Score-Based Comparisons）
:label:`sec_mdl-scores`

一层 softmax 把十个 logit 变成概率：先对它们取指数，再除以它们的和，而几乎没有人会再去想那个和。现在设想让一个神经网络（neural network）给的不是十个类别，而是每一个可能的输入都打一个分。按约定，符号是反过来的：网络输出一个能量（energy）$E(\mathbf{x})$，对合理的输入它低（那里 logit 会高），对不合理的输入它高，从而定义一份与 $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ 成正比的密度（density）。对十个类别的求和，变成对所有可能输入的积分 $Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$，这个积分在高维里完全难以处理，称为配分函数（partition function）。这样的*基于能量的模型*（energy-based model）能告诉我们一个输入相对另一个有多合理，却给不出它的实际概率。

到目前为止我们发展过的分布比较，没有一种能处理这种情形。最大似然（maximum likelihood）需要归一化密度 $q = \tilde{q}/Z$。基于样本的方法，无论是由评论家（critic）（:numref:`sec_mdl-f-gan-dual`）、核（kernel），还是传输方案（transport plan）（:numref:`sec_mdl-test-functions-transport`）构成，都避开了 $Z$，但它们需要从模型里抽取样本，而一个能量函数并不交出样本。每一个样本都必须由一次漫长的随机游走生成：朝更低能量走许多小的带噪声步，每一步都需要对网络求梯度（gradient）。这种手续称为 Langevin 采样（Langevin sampling）（:numref:`sec_mdl-langevin-sampling`）。

然而，计算一次梯度很便宜：它只花一次反向传播（backward pass），而且结果证明这就是我们所需的全部。$\log \tilde{q}$ 对输入 $\mathbf{x}$ 的梯度度量对数密度的斜率，它把 $Z$ 完全消去，因为常数的斜率为零。这个梯度称为*得分*（score），本节我们只用得分来比较分布。两个得分之间的均方差给出得分匹配（score matching）的目标，而得分匹配是扩散模型（diffusion model）的基础（:numref:`chap_diffusion`）。不过，比较斜率带有一个重要盲点，任何训练基于得分的模型（score-based model）的人都应当理解：因为斜率纯粹是局部的，它无法看出概率质量如何在相距很远的模式（mode）之间分配。我们会度量它究竟有多盲。

与前面各节一样，$P$ 表示数据分布，我们只通过样本观察它；$Q$ 表示模型，现在我们只通过它的得分 $s_Q$ 认识它。我们问两个中心问题：斜率之差关于两个分布告诉我们什么（又漏掉了什么），以及当数据只是有限个点、根本没有斜率时，我们究竟如何比较斜率？:numref:`sec_mdl-score-matching` 直接建立在这两个答案上。我们还探讨第三个问题：如何检验一个样本是否来自一个我们无法从中抽样的模型；第一次阅读时可以跳过。最后，我们把本章的全部比较收进一张训练目标表，并给出在它们之间做选择的实用指引。

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-scores-score-based-comparisons-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-scores-score-based-comparisons-2}
from scipy import integrate
```

我们的贯穿例子是一维高斯以及两个高斯的混合。我们从三个小辅助函数开始：`log_components` 与 `log_mix` 稳定地求高斯混合（Gaussian mixture）的对数密度，做法是提出最大项，使尾部不下溢（:numref:`subsec_mdl-stable-softmax`）；`kl` 在网格上以奈特（nat）为单位计算两份密度之间的 KL 散度（KL divergence）。

```{.python .input #mdl-scores-score-based-comparisons-3}
def log_components(x, w, mus, sigmas):
    """log(w_k N(x; mu_k, sigma_k^2)) for every component k; shape (k, len(x))."""
    return (np.log(w)[:, None] - 0.5 * np.log(2 * np.pi * sigmas[:, None] ** 2)
            - (x - mus[:, None]) ** 2 / (2 * sigmas[:, None] ** 2))

def log_mix(x, w, mus, sigmas):
    """Log-density of the mixture sum_k w_k N(mu_k, sigma_k^2), computed stably."""
    c = log_components(x, w, mus, sigmas)
    c_max = c.max(axis=0)
    return c_max + np.log(np.exp(c - c_max).sum(axis=0))

def kl(log_a, log_b, x):
    """D_KL(A||B) by quadrature on the grid x; in nats."""
    return integrate.trapezoid(np.exp(log_a) * (log_a - log_b), x)
```

## 得分与费舍尔散度（The Score and the Fisher Divergence）
:label:`sec_mdl-fisher-divergence`

### 得分（The Score）

在空间的每一点，得分回答一个简单的几何问题：密度朝哪个方向上升，上升得有多陡？形式上，对一个具有可微密度 $p$ 的分布 $P$，**得分**是对数密度*对数据点*的梯度：

$$
s_P(\mathbf{x}) = \nabla_{\mathbf{x}} \log p(\mathbf{x}).
$$
:eqlabel:`eq_mdl-score-def`

小心不要把它与经典统计学里的“得分”混淆：那里的得分指对数似然对*参数*的梯度（:numref:`sec_mdl-maximum_likelihood`）；这里我们对 $\mathbf{x}$ 求导。对一维高斯 $\mathcal{N}(\mu, \sigma^2)$，得分就是

$$
s(x) = -\frac{x - \mu}{\sigma^2},
$$

它像一根弹簧，以刚度 $1/\sigma^2$ 把 $x$ 拉回均值 $\mu$。对混合 $p = \sum_k w_k\, p_k$，应用链式法则（chain rule）得到 $s(x) = \sum_k r_k(x)\, s_k(x)$，其中 $r_k(x) = w_k p_k(x) / p(x)$ 是 $x$ 来自分量 $k$ 的后验概率，或称*责任*（responsibility）。因此每一点感受到的是各分量弹簧的加权组合。在任何一个模式附近，该模式的责任接近 $1$，于是这一点只感到该模式的弹簧；沿着模式之间的谷地，责任把控制从一个吸引子平滑地交给下一个，如 :numref:`fig_mdl-score-field` 所示。我们在下面直接实现这个公式，并在对数空间里计算责任以保证数值稳定性。

![双分量高斯混合的得分场。箭头表示对数密度的梯度：在每个模式附近，场像一根弹簧，把点拉向该模式的均值；沿着模式之间的谷地，责任把点从一个吸引子交给另一个。密度等高线作为参照垫在下方。](../img/mdl-it-score-field.svg)
:label:`fig_mdl-score-field`

```{.python .input #divergences-distances-score}
def mix_score(x, w, mus, sigmas):
    """Score of a Gaussian mixture: responsibility-weighted component scores."""
    r = np.exp(log_components(x, w, mus, sigmas) - log_mix(x, w, mus, sigmas))
    return np.sum(r * -(x - mus[:, None]) / sigmas[:, None] ** 2, axis=0)
```

得分对基于能量的模型如此有用，是因为它忽略任何归一化常数。若 $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$，则

$$
\nabla_{\mathbf{x}} \log q(\mathbf{x})
= \nabla_{\mathbf{x}} \log \tilde{q}(\mathbf{x})
- \nabla_{\mathbf{x}} \log Z
= \nabla_{\mathbf{x}} \log \tilde{q}(\mathbf{x}),
$$

因为 $Z$ 不依赖于 $\mathbf{x}$。例如，未归一化（unnormalized）的四次密度 $\tilde{q}(x) = e^{-x^4/4}$ 的得分是 $-x^3$，我们可以在各处求它，而始终不必知道 $Z \approx 2.56$。

### 费舍尔散度（The Fisher Divergence）

因为得分丢掉了 $Z$，任何由得分构成的比较都直接适用于未归一化模型。最自然的选择是两个得分场之间的均方差，在数据下取平均，称为**费舍尔散度**（Fisher divergence）：

$$
D_{\textrm{F}}(P\|Q) = \frac{1}{2}\, \mathbb{E}_{\mathbf{x} \sim P}\!\left[
\big\| s_P(\mathbf{x}) - s_Q(\mathbf{x}) \big\|^2 \right].
$$
:eqlabel:`eq_mdl-fisher-div-def`

显然 $D_{\textrm{F}}(P\|Q) \geq 0$，并且它是真正的散度（divergence）：在两份密度都在同一连通区域上严格为正的前提下，它为零当且仅当 $P = Q$（:numref:`sec_mdl-what-is-a-divergence`）。在连通区域上，匹配得分迫使 $\log p - \log q$ 为常数，又因为两份密度都必须积分为 $1$，那个常数必须为零。

比较两个高斯，会揭示费舍尔散度与 KL 散度之间的一个重要差别。当两个分布的方差都是 $\sigma^2$、均值相距 $\Delta$ 时，它们的得分在每一个 $x$ 处都相差常数 $\Delta/\sigma^2$，因此

$$
D_{\textrm{F}} = \frac{\Delta^2}{2\sigma^4}
\qquad \textrm{whereas} \qquad
D_{\textrm{KL}} = \frac{\Delta^2}{2\sigma^2},
$$

这里用了 :numref:`sec_mdl-information_theory` 里的高斯 KL 公式。当 $\sigma = 1$ 时，两个值相符。现在把坐标 $x$ 按因子 $2$ 重新缩放，使 $\Delta$ 与 $\sigma$ 都加倍：KL 散度保持不变，而费舍尔散度降到原先的四分之一。与无量纲（以奈特度量）的 KL 散度不同，费舍尔散度带有 $1/x^2$ 的单位，正如平方斜率所必须的那样。因此它的数值依赖于数据如何被缩放，所以一个数据集上的得分匹配损失不能直接与另一个数据集上的损失比较，也不能解释成以奈特计的编码预算。练习 :exref:`ex_mdl-divergences-distances-fisher-stein`a 处理方差不相等的情形。

### 远距离模式的混合权重（Mixing Weights of Distant Modes）

:eqref:`eq_mdl-fisher-div-def` 里的期望，是在数据分布 $P$ 上对斜率之差取平均。当数据有多个彼此充分分离的模式时，这两样东西合在一起会出问题。考虑两个由完全相同的高斯分量构成、但混合权重（mixing weight）对调的混合：

$$
P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1),
\qquad w = 0.7 \textrm{ against } w = 0.3.
$$

作为分布，这两个混合相距很远。一旦模式充分分离，它们的 KL 散度就接近离散权重向量 $(0.7, 0.3)$ 与 $(0.3, 0.7)$ 的 KL 散度，即 $0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ 奈特，无论 $m$ 变得多大。

然而它们的得分几乎完全没有差别。在任一模式附近，该模式的责任在*两个*混合里都接近 $1$，因此两个得分场都退化成该模式的弹簧。显式地（推导见练习 :exref:`ex_mdl-divergences-distances-score-blindness`b），$P_w$ 的得分是

$$
s_w(x) = -x + m \tanh(m x - c_w), \qquad c_w = \tfrac{1}{2} \log\frac{w}{1 - w}.
$$

这个表达式在很远的左边表现得像弹簧 $-(x + m)$，在很远的右边像弹簧 $-(x - m)$，并在 $x = c_w/m$ 附近在两者之间过渡。注意混合权重 $w$ *只*通过那次过渡的位置进入。在 $m = 5$ 处，对 $w = 0.7$ 过渡位于 $x = 0.085$，对 $w = 0.3$ 位于 $x = -0.085$，正好落在两个模式之间那条空谷的中间，那里的密度是 $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$。数据几乎从不造访两个得分意见不合的那一处。让我们在 $m$ 增大时用求积计算两个散度；我们预期 KL 散度停留在 $0.339$ 奈特附近，而费舍尔散度大致按 $e^{-m^2/2}$ 坍塌。

```{.python .input #mdl-divergences-distances-the-score-and-the-fisher-divergence-1}
xs = np.linspace(-14.0, 14.0, 14001)
w_a, w_b, unit = np.array([0.7, 0.3]), np.array([0.3, 0.7]), np.ones(2)
for m in (1.0, 3.0, 5.0):
    mus_m = np.array([-m, m])
    log_a, log_b = log_mix(xs, w_a, mus_m, unit), log_mix(xs, w_b, mus_m, unit)
    score_gap = mix_score(xs, w_a, mus_m, unit) - mix_score(xs, w_b, mus_m, unit)
    fisher = 0.5 * integrate.trapezoid(np.exp(log_a) * score_gap ** 2, xs)
    print(f'm = {m:.0f}: KL = {kl(log_a, log_b, xs):.3f} nats, '
          f'Fisher = {fisher:.1e}')
```

正如所预期的，KL 散度稳定在 $0.339$ 奈特，而费舍尔散度下跌超过四个数量级，从大约 $0.1$ 降到大约 $4 \times 10^{-6}$。在 $m = 5$ 处，它的量级是 $e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$，正如几乎空着的谷地所预言的。纯粹由得分构成的损失，看不见概率质量如何在远距离模式之间分配。这就是我们先前坚持要*连通*区域的原因：在两个互不相连的区域上，相同的得分允许 $\log p - \log q$ 在每个区域上取不同的常数。因此，通过最小化费舍尔散度训练的模型，可以把每一个模式的位置和形状都做对，却仍把 $30\%$ 的质量放在数据放置 $70\%$ 的地方 :cite:`Wenliang.Kanagawa.2020`。

幸运的是，加入噪声会填满谷地。若我们给两个混合都加上标准差为 $2$ 的独立高斯噪声，每个分量的方差从 $1$ 长到 $5$。原先相距十个标准差的模式，现在只相距 $4.5$ 个标准差，谷地里的密度从 $1.5 \times 10^{-6}$ 升到大约 $0.015$。现在数据确实会造访两个得分意见不合的区域（练习 :exref:`ex_mdl-divergences-distances-score-blindness`c 量化了这份收益）。这是扩散模型在匹配得分之前、用许多尺度的噪声扰动数据的一个主要原因；:numref:`sec_diffusion-denoising` 在训练好的神经网络上度量这个确切的盲点。

## Stein 恒等式（Stein's Identity）
:label:`sec_mdl-stein-discrepancy`

费舍尔散度还有第二个、甚至更直接的障碍：它依赖于 $s_P$，即数据分布的得分，而我们只把数据观察为样本。有限个点没有斜率。为了看清 $s_P$ 从哪里进入，让我们在一维里把平方展开：

$$
D_{\textrm{F}}(P\|Q) = \tfrac{1}{2}\, \mathbb{E}_P\big[s_P^2\big]
- \mathbb{E}_P\big[s_P\, s_Q\big] + \tfrac{1}{2}\, \mathbb{E}_P\big[s_Q^2\big].
$$
:eqlabel:`eq_mdl-fisher-expanded`

第三项是对数据、对一个由模型提供的函数取期望，因此我们可以直接从样本估计它。第一项完全不依赖于 $Q$，所以在拟合或给模型排序时它是一个无关的常数。全部麻烦都坐在中间的交叉项里，那里未知的数据得分乘上模型得分。值得注意的是，每一份光滑密度都满足的一条恒等式，把那个交叉项完全消去。我们对一维密度陈述并证明它，然后让它工作两次：先用在数据分布上以去掉交叉项，再用在模型分布上以检验一个样本是否来自 $Q$。

**命题（Stein 恒等式）。** *设 $p > 0$ 是 $\mathbb{R}$ 上的可微密度，得分为 $s = (\log p)'$，并设 $g$ 可微，且当 $x \to \pm\infty$ 时 $g(x)\, p(x) \to 0$，$\mathbb{E}_p|g'| < \infty$，以及 $\mathbb{E}_p|g\, s| < \infty$。则*

$$
\mathbb{E}_{x \sim p}\big[ g'(x) + g(x)\, s(x) \big] = 0.
$$
:eqlabel:`eq_mdl-stein-identity`

**证明。** 按定义 $s = p'/p$，因此 $p' = s\, p$。分部积分（integration by parts）（:numref:`subsec_mdl-integration-by-parts`）给出

$$
\int g'\, p\, dx = \big[ g\, p \big]_{-\infty}^{\infty} - \int g\, p'\, dx
= -\int g\, s\, p\, dx,
$$

其中边界项消失，并且由关于 $g$ 的假设，两个积分都收敛。$\blacksquare$

对标准正态分布，$s(x) = -x$，Stein 恒等式读作 $\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$。例如取 $g(x) = x$，立刻得到 $\mathbb{E}[X^2] = 1$。这个高斯情形是 Stein 引理（Stein's lemma）:cite:`Stein.1981`，一般形式归于 :cite:`Stein.1986`。这条恒等式之所以如此有力，是因为它把关于斜率的知识转化成一条关于期望的方程，而期望正是样本所能估计的。

### 得分匹配（Score Matching）

假定数据分布 $P$ 有一份光滑密度，尽管我们只看见从它抽出的样本。把 Stein 恒等式用到 $P$ 上（取 $s = s_P$），并选择模型的得分作为测试函数（test function）（$g = s_Q$），得到 $\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$。因此 :eqref:`eq_mdl-fisher-expanded` 里的交叉项变成 $-\mathbb{E}_P[s_Q']$，把 $s_P$ 完全消去：

$$
D_{\textrm{F}}(P\|Q) = \mathbb{E}_{x \sim P}\Big[ \tfrac{1}{2}\, s_Q(x)^2 + s_Q'(x) \Big]
+ \tfrac{1}{2}\, \mathbb{E}_P\big[s_P^2\big].
$$
:eqlabel:`eq_mdl-score-matching-line`

分部积分把导数从没有导数的数据上挪走，挪到了模型上。由于尾项 $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$ 对每一个模型都相同，最小化费舍尔散度等价于最小化第一个期望：对数据点平均那些由模型自己提供的量，既不需要 $Z$，也不需要 $s_P$。这一手续称为*得分匹配*；:citet:`Hyvarinen.2005` 专门为拟合未归一化模型引入了它，并在自然图像块上做了演示。

:numref:`sec_mdl-fisher-divergence` 里那个未归一化的四次密度，说明这在实践中工作得有多干净。通过 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ 引入尺度参数 $\theta > 0$，得到 $s_Q(x) = -\theta x^3$ 与 $s_Q'(x) = -3\theta x^2$。用横杠表示对数据的样本平均，:eqref:`eq_mdl-score-matching-line` 中依赖于模型的部分由一个关于 $\theta$ 的简单二次式估计：

$$
\overline{\tfrac{1}{2}\, s_Q^2 + s_Q'}
= \tfrac{1}{2}\, \theta^2\, \overline{x^6} - 3\, \theta\, \overline{x^2},
\qquad \textrm{which is minimized at} \qquad
\hat\theta = \frac{3\, \overline{x^2}}{\overline{x^6}}.
$$

只要两个样本矩就能拟合参数，而始终不必积分 $e^{-\theta x^4/4}$。最大似然需要 $Z(\theta)$，并通向一个不同的估计（练习 :exref:`ex_mdl-scores-unnormalized-quartic`），尽管对高斯模型这两个估计重合（练习 :exref:`ex_mdl-scores-gaussian-score-matching`）。

在一维里，$s_Q'$ 只是多一次导数。然而在 $\mathbb{R}^n$ 里，它变成雅可比矩阵（Jacobian）的迹，即 $n$ 个二阶导数之和（每个坐标一个），把算出得分的那一次反向传播变成 $n$ 次反向传播，这对图像来说太贵了。:numref:`sec_mdl-score-matching` 把得分匹配推广到 $\mathbb{R}^n$，说明给数据加噪声如何避免计算这些二阶导数，并从结果导出扩散模型的训练损失。

### 对样本的检验（A Test for Samples）

Stein 恒等式也朝相反方向工作：检验一个给定样本是否来自模型 $Q$。用到模型自身上，该恒等式说，对每一个有效的测试函数 $g$，量 $g' + g\, s_Q$ 在 $Q$ 下的均值为零。把 $g$ 映到 $g' + g\, s_Q$ 的线性算子称为 $Q$ 的 *Stein 算子*（Stein operator）。若对某个 $g$，$g' + g\, s_Q$ 的样本平均远离零，我们就有证据表明样本不是从 $Q$ 抽出的。注意这项检查需要什么：只需要模型的得分在样本点上求值，既没有归一化常数 $Z$，也没有来自模型的样本。

单个测试函数能抓住多少？设模型为 $Q = \mathcal{N}(0, 1)$，其得分是 $-x$，因此 Stein 算子把 $g$ 映到 $g'(x) - x\, g(x)$。取 $g(x) = 1$ 得到 $-x$，它检查样本均值；取 $g(x) = x$ 得到 $1 - x^2$，它对照 $1$ 检查二阶矩。作为没有简单矩解释的第三种选择，让我们试试 $g(x) = \sin x$。下面我们从三个来源各抽 $200{,}000$ 个点：真模型 $\mathcal{N}(0, 1)$、平移后的分布 $\mathcal{N}(0.5, 1)$，以及加宽后的分布 $\mathcal{N}(0, 4)$，并打印每个检验平均及其标准误。仅从一阶矩与二阶矩，我们预期平移样本上是 $-0.5$ 与 $1 - 1.25 = -0.25$，加宽样本上是 $0$ 与 $1 - 4 = -3$。

```{.python .input #divergences-distances-stein}
rng = np.random.default_rng()
n = 200_000
# Stein operator of the model Q = N(0, 1), whose score is -x:  g'(x) - x g(x)
tests = [('g = 1', np.ones_like, np.zeros_like),
         ('g = x', lambda t: t, np.ones_like),
         ('g = sin x', np.sin, np.cos)]
samples = [('N(0, 1)', rng.normal(0.0, 1.0, n)),
           ('N(0.5, 1)', rng.normal(0.5, 1.0, n)),
           ('N(0, 4)', rng.normal(0.0, 2.0, n))]
print(f'{"sample":10s}' + ''.join(f'{name:>18s}' for name, _, _ in tests))
for s_name, x in samples:
    vals = [g_prime(x) - x * g(x) for _, g, g_prime in tests]
    print(f'{s_name:10s}' + ''.join(f'{v.mean():+10.3f} ± {v.std() / np.sqrt(n):.3f}'
                                    for v in vals))
```

在模型自己的样本上，每一个平均都落在零的几个标准误之内。三个测试函数都轻易抓住了平移样本，分别报告大约 $-0.50$、$-0.25$ 与 $-0.15$。加宽样本讲的是另一个故事：因为它的均值仍是零，$g = 1$ 报告一个接近零的值（大约在百分之一以内），完全漏掉了方差上的四倍误差。只有 $g(x) = x$（接近 $-3$）与 $g(x) = \sin x$（接近 $-0.4$）标出了这份失配。任何一个单独的测试函数只探测样本的一个方面，而一个错误的分布很容易在那个方面与模型相符。

要看清为什么 $g = 1$ 抓住平移却漏掉方差，注意任何光滑的数据分布 $P$ 都满足它自己的 Stein 恒等式 $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$。把它代入模型的 Stein 期望，得到

$$
\mathbb{E}_P\big[ g' + g\, s_Q \big] = \mathbb{E}_P\big[ (s_Q - s_P)\, g \big].
$$
:eqlabel:`eq_mdl-stein-score-diff`

因此检验平均不过是两个得分之差，再由 $g$ 加权。对平移样本，那个得分间隙是常数 $-x + (x - 0.5) = -0.5$，$g = 1$ 把它完全抓住。对加宽样本，得分间隙是 $-x + x/4 = -\tfrac{3}{4}x$，这是一个奇函数，当用 $g = 1$ 加权时，它对任何对称密度的积分都是零。没有单个测试函数能与每一种可能的得分差都相关。

## 核 Stein 差异（The Kernel Stein Discrepancy）
:label:`sec_mdl-ksd`

既然一个测试函数只检查一个性质，我们就做 :numref:`sec_mdl-ipm-mmd` 对最大均值差异（maximum mean discrepancy, MMD）所做的事：一次在整个函数族上检验，即再生核特征空间（reproducing kernel feature space）单位球里的全部函数，并取最大的违反。值得注意的是，这个对无穷多个测试函数的上确界，再次化成由数据点对上的核求值构成的闭式。

设 $\mathcal{A}_Q$ 表示 $Q$ 的 Stein 算子，定义为 $(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$。Stein 恒等式说 $\mathbb{E}_Q[\mathcal{A}_Q g] = 0$，因此我们用 $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$ 度量 $P$ 违反模型恒等式的程度。

考虑形如 $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ 的测试函数，其中 $\boldsymbol{\varphi}$ 是特征映射（feature map），且 $\|\mathbf{w}\| \leq 1$。由线性性，Stein 算子直接作用在特征上：$(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$，其中 $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$。由 Cauchy–Schwarz 不等式，$\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ 在单位球上的上确界就是 $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$。把这个范数平方，对两次独立抽取 $x, x' \sim P$ 得到 $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$。展开内积产生四项，每一项都用核 $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ 及其偏导数表示：

$$
\begin{aligned}
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}(x') \rangle &= \partial_x k, \qquad
\langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}'(x') \rangle = \partial_{x'} k, \\
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}'(x') \rangle &= \partial_x \partial_{x'} k.
\end{aligned}
$$

把这四项连同得分权重收集起来，就定义了 $Q$ 的 **Stein 核**（Stein kernel）：

$$
\begin{aligned}
k_Q(x, x') &= s_Q(x)\, s_Q(x')\, k(x, x') + s_Q(x)\, \partial_{x'} k(x, x') \\
&\quad + \partial_x k(x, x')\, s_Q(x') + \partial_x \partial_{x'} k(x, x').
\end{aligned}
$$
:eqlabel:`eq_mdl-stein-kernel`

平方的**核 Stein 差异**（kernel Stein discrepancy, KSD）于是是 Stein 核对来自数据的两次独立抽取的期望：

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[ k_Q(x, x') \big].
$$
:eqlabel:`eq_mdl-ksd-def`

因为这个期望只依赖于 $P$，来自 $P$ 的样本 $x_1, \ldots, x_N$ 给出无偏估计

$$
\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)} \sum_{i \neq j} k_Q(x_i, x_j),
$$

即 MMD 所用的同一个非对角成对平均。在统计学里，这种对互异元组的平均称为 U 统计量（U-statistic），因此下面的函数名叫 `ksd2_ustat`。

要理解 KSD 实际在度量什么，把 :eqref:`eq_mdl-stein-score-diff` 用到 $\boldsymbol{\varphi}$ 的每一个坐标上。这给出 $\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$，把范数平方得到

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[ (s_Q - s_P)(x)\, k(x, x')\, (s_Q - s_P)(x') \big].
$$
:eqlabel:`eq_mdl-ksd-score-diff`

因此 KSD 是费舍尔散度 $D_{\textrm{F}}(P\|Q)$ 的一个经核平滑的近亲：它并不在每一点单独把得分间隙平方，而是把数据点对上的得分间隙相乘，再由 $k(x, x')$ 加权。不幸的是，这意味着 KSD 继承了模式权重的盲点，并且使它更糟。对 :numref:`sec_mdl-fisher-divergence` 里那些分离的混合，一对里的*两个*点现在都必须落进得分不同的那条空谷，因此 $\mathrm{KSD}^2$ 大致按 $e^{-m^2}$ 衰减，即费舍尔散度衰减率的平方（练习 :exref:`ex_mdl-divergences-distances-score-blindness`e）。

当两个得分都已知时，:eqref:`eq_mdl-ksd-score-diff` 让我们预测精确的总体值。设数据为 $P = \mathcal{N}(0, 1)$，并对照三个候选模型检验它。对照真模型 $\mathcal{N}(0, 1)$，得分间隙消失，$\mathrm{KSD}^2 = 0$。对照平移模型 $\mathcal{N}(1, 1)$，得分间隙处处是 $-(x - 1) - (-x) = 1$，因此 $\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$。对长度尺度（length scale）为 $\ell$ 的 RBF 核 $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$，这就是我们在 :numref:`sec_mdl-ipm-mmd` 里遇见的同一个高斯积分：因为 $X - X' \sim \mathcal{N}(0, 2)$，期望等于 $(1 + 2/\ell^2)^{-1/2}$，在 $\ell = 1$ 处给出 $\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$。

我们的第三个候选是 :numref:`sec_mdl-fisher-divergence` 里那个未归一化的四次密度 $\tilde{q}(x) = e^{-x^4/4}$，我们始终不需要它的归一化常数。它的得分是 $-x^3$，使得分间隙为 $x - x^3$；:eqref:`eq_mdl-ksd-score-diff` 里由此得到的二重积分没有初等闭式，因此下面的 `ksd2_population` 在网格上用求积求它（我们在这里能这样做，只是因为对我们的合成基准我们知道真数据密度）。

对一维 RBF 核，:eqref:`eq_mdl-stein-kernel` 里的导数是 $\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$，$\partial_x k = -\frac{x - x'}{\ell^2}\, k$，以及 $\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$。在下面的代码里，`dk_dy` 是对第二个自变量的导数，`kappa` 存放取值 $k_Q(x_i, x_j)$ 的矩阵。我们用从 $\mathcal{N}(0, 1)$ 抽出的一份 $2{,}000$ 个点的样本，对照全部三个模型做检验，传给 `ksd2_ustat` 的不过是每个模型的得分函数（score function）。

```{.python .input #divergences-distances-ksd}
def ksd2_ustat(x, score, ell=1.0):
    """U-statistic KSD^2 with the RBF kernel exp(-(a-b)^2 / (2 ell^2))."""
    d = x[:, None] - x[None, :]
    k = np.exp(-d ** 2 / (2 * ell ** 2))
    dk_dx = -d / ell ** 2 * k
    dk_dy = d / ell ** 2 * k
    d2k = (1 / ell ** 2 - d ** 2 / ell ** 4) * k
    s = score(x)
    kappa = (s[:, None] * s[None, :] * k + s[:, None] * dk_dy
             + dk_dx * s[None, :] + d2k)
    n = len(x)
    return (kappa.sum() - np.trace(kappa)) / (n * (n - 1))

def ksd2_population(score, ell=1.0):
    """KSD^2 of the data P = N(0, 1) against a model with this score, from
    the score difference s_Q - s_P weighted by the kernel, by quadrature."""
    t = np.linspace(-10.0, 10.0, 2001)
    h = np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi) * (score(t) + t)
    k = np.exp(-(t[:, None] - t[None, :]) ** 2 / (2 * ell ** 2))
    return h @ k @ h * (t[1] - t[0]) ** 2

x_p = rng.standard_normal(2000)          # the data sample, P = N(0, 1)
for name, s in [('true model  N(0,1)', lambda t: -t),
                ('wrong model N(1,1)', lambda t: -(t - 1)),
                ('quartic exp(-x^4/4)', lambda t: -t ** 3)]:
    print(f'KSD^2 vs the {name:19s}: {ksd2_ustat(x_p, s):+.4f}  '
          f'(population {ksd2_population(s):.4f})')
```

对照真模型，估计落在零的千分之几以内（甚至可能略为负，正如任何对零的无偏估计都可能如此）。对照平移模型，它落在我们预测的 $1/\sqrt{3} \approx 0.58$ 附近，通常相差大约 $0.1$。对照四次密度，它是零点几，明显远离零。这里总体值是 $0.32$，不过单份样本很容易偏出 $0.1$ 或更多，因为三次得分 $-x^3$ 在尾部增长很快，让少数极端点主导平均。

注意在全部三次检验里，改变的只有得分函数。数据样本是固定的，我们从未从任何模型抽样，四次密度的归一化常数 $Z \approx 2.56$ 也从未出现在代码里。

对 RBF 核，总体值为零是可信的：对光滑的数据密度，并在得分满足温和正则条件时，$\mathrm{KSD}^2(P, Q) = 0$ 当且仅当 $P = Q$ :cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`。不过，我们的双混合例子是一个有用的告诫：“理论上非零”并不能阻止这个值对相距很远的分布变得天文数字般地小。

把 KSD 推广到 $\mathbb{R}^n$ 只改变记号：$g$ 变成向量场，Stein 算子变成 $s_Q^\top g + \nabla \cdot g$，:eqref:`eq_mdl-stein-kernel` 里的标量积变成向量内积，最后一项变成 $\sum_i \partial_{x_i} \partial_{x'_i} k$。在实践中，KSD 用作未归一化模型的拟合优度（goodness-of-fit）检验，以及 MCMC（Markov chain Monte Carlo）采样器的诊断。把 Stein 算子用到核本身上，还给出一个把粒子推向 $Q$ 的确定性更新方向，该算法称为 Stein 变分梯度下降（Stein variational gradient descent）:cite:`Liu.Wang.2016`。本书里的训练目标没有一个直接使用 KSD。

## 训练目标及其散度（Training Objectives and Their Divergences）
:label:`sec_mdl-divergence-objective-map`

在前面两节里，我们建立了分布比较的三个主要家族，本节又加上两种基于得分的比较。:numref:`fig_mdl-divergence-taxonomy` 画出这三个家族以及它们共享的散度。它略去了费舍尔散度，因为它落在三个家族之外；也略去了 KSD：尽管 KSD 具有积分概率度量（integral probability metric）（对测试函数取上确界）的形式，它的测试类依赖于模型的得分，因而随 $Q$ 改变。

![比率、测试函数与传输三个家族及其共享成员。$f$-散度（$f$-divergence）对密度比的一个凸函数取平均，积分概率度量在一类测试函数上最大化均值差，最优传输（optimal transport）距离度量搬移质量的最小代价。全变差（total variation）属于前两个家族，Wasserstein-1 属于后两个家族。（全变差也是一种传输代价：把质量搬移任何非零距离都收费 $1$；为清晰起见，图中略去这一点。）加框的名字是度量；JS 与平方 Hellinger 散度 $d_{\mathrm{H}}^2$ 是度量的平方。](../img/mdl-it-divergence-taxonomy.svg)
:label:`fig_mdl-divergence-taxonomy`

:numref:`tab_mdl-divergence-objectives` 整理了建立在这些比较上的训练目标。对每一个目标，表中列出它从模型与数据需要什么，以及在期望精确的理想极限下它最小化的散度；对对抗目标，还列出最优评论家（在 :numref:`sec_mdl-f-gan-dual` 里训练来区分真实样本与生成样本的辅助网络）。第四列重访打开 :numref:`sec_mdl-divergences-distances` 的那个诊断测试情形：数据集中在单点 $P = \delta_0$，模型样本在相距 $d$ 的 $Q = \delta_d$。任何在 $d$ 变化时保持常数的比较，都会让这样的模型没有指向数据的梯度。

:按所需信息排序的训练目标，以及当平均精确且评论家最优时它们所最小化的散度。点质量一列是 $\delta_0$ 对 $\delta_d$（$d \neq 0$）的值；$f(0)$ 与 $f'(\infty)$ 分别是 $f(u)$ 在 $0$ 处与 $f(u)/u$ 在无穷远处的极限，MMD 条目使用长度尺度为 $\ell$ 的 RBF 核。
:label:`tab_mdl-divergence-objectives`

| 目标需要什么 | 目标 | 散度 | 相距 $d$ 的两个点质量 | 见 |
|:----|:----|:----|:----|:----|
| 数据点上的模型密度 | 最大似然（自回归模型（autoregressive model）、流） | 正向 KL（forward KL） | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |
| 双方的样本，经由评论家 | 原始生成对抗网络（generative adversarial network, GAN） | Jensen–Shannon | $\log 2$，常数 | :numref:`sec_mdl-f-gan-dual` |
| 双方的样本，经由评论家 | f-GAN | 所选的 $D_f$ | $f(0) + f'(\infty)$，常数 | :numref:`sec_mdl-f-gan-dual` |
| 双方的样本，固定核无需评论家 | 矩匹配（moment matching）、双样本检验（two-sample test） | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$，超过几个 $\ell$ 后变平 | :numref:`sec_mdl-ipm-mmd` |
| 双方的样本，一个 1-Lipschitz 评论家 | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |
| 模型样本、模型在这些样本上的密度、未归一化目标 | 变分推断（variational inference）、变分自编码器（variational autoencoder, VAE）后验 | 反向 KL（reverse KL） | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |
| 模型得分、数据样本 | 得分匹配、扩散模型 | 费舍尔 | 未定义（点质量没有得分） | :numref:`sec_mdl-fisher-divergence` |
| 模型得分、数据样本 | 拟合优度检验、采样器质量 | KSD | 未定义（点质量没有得分） | :numref:`sec_mdl-ksd` |

从上往下读，这张表充当实用的决策指南，因为它的行按模型能提供什么来排序。每当你能求模型的归一化密度，并且它在数据可能出现的地方保持为正，就用最大似然训练：正向 KL 只需要数据，给出无偏的样本估计，并惩罚留下任何未被覆盖的数据模式。当模型只能生成样本时，你有三种选择。像 GAN（:numref:`sec_basic_gan`）那样训练一个学到的评论家，是只能采样的复杂数据模型（例如图像）的标准选择，因为我们事先并不知道哪些特征能把真实样本与生成样本区分开。今天这些大多是从扩散模型蒸馏出来的单步生成器，以及潜在自编码器的解码器。学到的评论家的缺点是，估计出的散度向下有偏，并且当模型远离数据时会变平（:numref:`sec_mdl-f-gan-dual`）。最优的 1-Lipschitz 评论家没有这样的平坦段，因为 $W_1$ 在每一个距离上都保持恒定斜率。不过，训练出来的评论家不必表现得像它们的最优版本：在 :numref:`subsec_gan_objectives_separated_start` 的实验里，一个训练好的 logistic 评论家在远处的生成样本上仍然有斜率，而一个由通常的双侧梯度惩罚（gradient penalty）维持在单位斜率附近的 $W_1$ 评论家，会把它的生成器带到数据处，然后越过数据。固定核完全避免训练第二个网络，并在任意维数达到 $O(N^{-1/2})$ 的估计误差（:numref:`sec_mdl-ipm-mmd`），使它成为双样本检验与样本评估的理想选择。它通常用在学到的特征上，因为固定核的 MMD 随原始数据维数增长而变弱，并且它的梯度在超过几个长度尺度后消失。

最后三行覆盖归一化常数未知的设定。当*目标*密度未归一化、而*模型*同时提供样本与可处理的密度时（如变分推断），反向 KL 适用，代价是有坍塌到单个模式的风险。当模型本身只通过它的得分被认识时，费舍尔散度（经由得分匹配）是自然的选择，前提是我们跨尺度加噪声，使它不至于看不见远距离的模式权重，正如扩散模型所做的那样（:numref:`sec_diffusion-denoising`）。

这张表告诉我们每个目标瞄准*哪一种*比较，却不告诉我们从有限数据估计它有多可靠。最近三节里每一个基于样本的估计（评论家界、$\textrm{MMD}^2$ 与 $\mathrm{KSD}^2$）都带着估计误差，而且评论家界还向下有偏。接下来的两节从比较两个分布，转向度量两个随机变量之间的依赖：:numref:`sec_mdl-mutual-information` 用 KL 散度定义一个变量告诉我们另一个变量多少，:numref:`sec_mdl-mi-estimation` 则问 $n$ 对样本实际能认证多少依赖。

## 小结

即使模型的归一化常数难以处理，我们仍可以通过它的得分——对数密度对输入的梯度——把它与数据比较，因为常数在求导时消失。费舍尔散度对数据得分与模型得分之间的平方间隙取平均，Stein 恒等式经由一次分部积分消去未知的数据得分，从而得到得分匹配。然而，因为得分纯粹是局部的，它们看不见概率质量如何在远距离模式之间分割：对两个相距十个标准差的混合，费舍尔散度降到 $4 \times 10^{-6}$，而 KL 散度仍是 $0.339$ 奈特。反过来把 Stein 恒等式用到模型上，得到核 Stein 差异，它只用模型的得分来检验样本。最终，正确的训练目标由你的模型能提供什么来决定：归一化密度、样本，或得分。

## 练习

1. **费舍尔散度与 Stein 矩。** 回忆 $\mathcal{N}(\mu, \sigma^2)$ 的得分是 $-(x - \mu)/\sigma^2$。
    1. 以闭式计算 $\mathcal{N}(\mu_1, \sigma_1^2)$ 与 $\mathcal{N}(\mu_2, \sigma_2^2)$ 之间的费舍尔散度 :eqref:`eq_mdl-fisher-div-def`，并验证当方差相等时它退化成 $(\mu_1 - \mu_2)^2 / (2\sigma^4)$。费舍尔散度对称吗？
    1. 把 $\mathcal{N}(0, 1)$ 的 Stein 恒等式 :eqref:`eq_mdl-stein-identity` 用到 $g(x) = x^k$ 上，推导递归 $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$，并用它计算 $\mathbb{E}[X^4]$ 与 $\mathbb{E}[X^6]$。对任何满足该恒等式条件的密度，$g(x) = 1$ 给出什么？
    1. 假定 $\mathbb{R}$ 上的分布 $P$ 有一切阶的有限矩，并且对每一个多项式 $g$ 都满足 $\mathbb{E}_P[g'(X) - X g(X)] = 0$。利用正态分布由其矩唯一确定这一事实，解释为什么 $P = \mathcal{N}(0, 1)$。现在设 $P(X = 1) = P(X = -1) = \tfrac{1}{2}$，并证明它对每一个次数至多为 $2$ 的多项式 $g$ 都满足该恒等式，却对 $g(x) = x^3$ 失败。这对只在次数不超过某个固定值的多项式上检查 Stein 恒等式的拟合优度检验意味着什么？
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

1. [code] **得分对混合权重的盲视。** ● 设 $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$。
    1. 正文对 $m \in \{1, 3, 5\}$ 计算了 $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ 与 $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$。把计算扩展到 $m \in \{1, \ldots, 6\}$。证明 KL 散度接近 $0.4 \log\tfrac{7}{3} \approx 0.339$，并通过把 $\log D_{\textrm{F}}$ 对 $m^2$ 拟合来确定费舍尔散度的衰减率。
    1. 从分量责任推导得分公式 $s_w(x) = -x + m \tanh(m x - c_w)$。证明 $s_{0.7}$ 与 $s_{0.3}$ 在 $x = 0$ 处相差最大，差为 $0.8\,m$，并把 $u = m x$ 代入费舍尔散度积分，证明对大的 $m$ 它按 $C\, m\, e^{-m^2/2}$ 缩放，其中 $C$ 只依赖于权重。把这与你在 (a) 里拟合的速率比较。这对得分匹配所学到的混合权重意味着什么 :cite:`Wenliang.Kanagawa.2020`？
    1. 给两个混合的样本都加上独立的 $\mathcal{N}(0, \sigma^2)$ 噪声，使每个分量变成 $\mathcal{N}(\pm m, 1 + \sigma^2)$。在 $m = 5$ 处对 $\sigma \in \{0, 0.5, 1, 2\}$ 重复 (a)。加噪声如何影响每一个散度？重噪声揭示混合权重，却模糊每个模式的形状，而轻噪声则相反。为什么一个在多个噪声水平上匹配得分的模型能把两者都恢复 :cite:`song2019generative`？
    1. 设 $P_t$ 与 $Q_t$ 表示给两者都加上独立 $\mathcal{N}(0, t)$ 噪声之后的两个分布。对两个方差相等为 $\sigma^2$ 的高斯（被噪声抬到 $\sigma^2 + t$），从正文的闭式验证 $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$。这条恒等式对每一对光滑密度都成立。对 $m = 5$ 的两个混合以及 $t \in \{1, 4, 9\}$，用有限差分确认它，并得出 $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$。费舍尔散度在哪个噪声水平上最大？这个积分关于在单一噪声水平上匹配得分、与在所有噪声水平上匹配得分，告诉我们什么 :cite:`Song.Durkan.Murray.ea.2021`？
    1. 核 Stein 差异共享同一个盲点。对两个混合，用 $\ell = 1$ 的 RBF 核以及 $m \in \{1, 3, 5\}$，在网格上用求积求 :eqref:`eq_mdl-ksd-score-diff`，并与正文里的费舍尔散度比较（在 $m = 5$ 处你应当得到大约 $10^{-11}$）。改编正文里的 `ksd2_population`，把数据分布从 $\mathcal{N}(0, 1)$ 换成 $P_{0.7}$。一对里的两个点必须落在哪里才有贡献，那个区域相对 $\ell$ 有多宽？得出 $\mathrm{KSD}^2$ 按 $e^{-m^2}$ 衰减。选择更小的长度尺度会有帮助吗？
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

1. **高斯模型的得分匹配。** 设数据分布 $P$ 的均值为 $a$、方差为 $v$，取模型 $Q = \mathcal{N}(\mu, \sigma^2)$，并写下 $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ 表示 :eqref:`eq_mdl-score-matching-line` 中依赖于模型的部分。
    1. 证明 $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$，并验证它在 $\mu = a$ 与 $\sigma^2 = v$ 处最小，无论 $P$ 的其余部分如何。把这与最小化正向 KL 散度的那个高斯比较（:numref:`sec_mdl-fwd-vs-rev-kl`）。
    1. 在最小值处，$J = -1/(2v)$，因此从 $P$ 到它的最佳高斯近似的费舍尔散度是 $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$。把 $P$ 的 Stein 恒等式用到 $g(x) = x - a$ 上，再接 Cauchy–Schwarz 不等式，证明 $\mathbb{E}_P[s_P^2] \geq 1/v$，等号成立当且仅当 $P$ 是高斯。给定方差的哪一份密度具有最小的均方得分？
    1. 把模型重参数化为 $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$。证明 $J$ 是 $\boldsymbol{\theta}$ 的二次函数，因此得分匹配化成求解数据矩的两个线性方程。证明对任何指数族模型 $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$ 同样成立。最大似然则需要计算什么？
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

1. [code] **未归一化的四次密度。** 设 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$，$\theta > 0$。
    1. 计算得分。分别用 $g(x) = x$ 与 $g(x) = x^3$ 应用 Stein 恒等式，证明在该模型下 $\mathbb{E}[X^4] = 1/\theta$ 以及 $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$，而不计算归一化常数。带多项式 $g$ 的 Stein 恒等式也能确定 $\mathbb{E}[X^2]$ 吗？
    1. 正文导出了得分匹配估计 $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$，其中横杠表示样本平均。证明归一化常数按 $Z(\theta) = \theta^{-1/4} Z(1)$ 缩放，并且最大似然给出 $\hat\theta = 1 / \overline{x^4}$。用 (a) 论证：即使这两个估计是数据的不同函数，在来自该模型的大样本上它们都收敛到真 $\theta$。
    1. 若 $U$ 服从形状 $\tfrac{1}{4}$、尺度 $1$ 的 Gamma 分布，则带随机符号的 $(4U/\theta)^{1/4}$ 具有密度 $\tilde{q}_\theta / Z(\theta)$。在 $\theta = 1$ 处抽取 $1{,}000$ 个点，计算两个估计，并重复 $2{,}000$ 次。哪个估计的标准差更小，小多少倍？得分匹配为了避开 $Z$ 而换掉了什么？
    1. 现在假定数据是标准正态（如 KSD 实验），因此没有四次模型是精确的。在大样本上，(b) 里的两个估计分别收敛到 $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ 与 $1/\mathbb{E}[X^4] = \tfrac{1}{3}$。在两个拟合的得分上求 `ksd2_population`，并找出使它最小的 $\theta$。三个准则选出了三个不同的四次密度。为什么这不是矛盾，在什么条件下三者会一致？
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

1. [code] **Stein 核的长度尺度。** 设数据为 $P = \mathcal{N}(0, 1)$，如 KSD 实验，并使用长度尺度为 $\ell$ 的 RBF 核。
    1. 对模型 $\mathcal{N}(\mu, 1)$，用 :eqref:`eq_mdl-ksd-score-diff` 证明 $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$。当 $\ell \to \infty$ 时它的极限是什么？哪一个单独的测试函数 $g$ 把同一个极限作为 $\mathbb{E}_P[g' + g\, s_Q]$ 的平方产生出来？
    1. 对模型 $\mathcal{N}(0, 4)$，其得分是 $-x/4$，证明 $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$。（提示：用独立变量 $X + X'$ 与 $X - X'$ 改写 $X X'$。）证明这个值在 $\ell = 1$、即数据的标准差处最大，并在 $\ell \to \infty$ 时趋于零。用你对 (a) 的回答解释这个极限。
    1. 在 $\ell \in \{0.25, 1, 4, 16\}$ 处用 `ksd2_population` 检查两个公式，并对得分为 $-x^3$ 的四次模型计算对应的四个值。为什么没有单一长度尺度能对每一个错误模型都最优？
   :exlabel:`ex_mdl-scores-ksd-length-scale`

[讨论](https://d2l.discourse.group/t/36896)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.5]{.kicker}

基于得分的比较<br>**Stein 得分函数 · 费舍尔散度 · 模式权重盲视 · Stein 恒等式 · 得分匹配 · KSD**
:::
:::

::: {.slide title="基于能量的模型那难以处理的归一化常数（The Intractable Normalizer of Energy-Based Models）"}
[动机：未归一化密度]{.kicker}

::: {.cols .vc}
::: {.col}
**基于能量的模型（energy-based model, EBM）**定义 $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$，归一化积分为 $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$：

$$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}}\log q_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}(\mathbf{x})$$

- **为什么最大似然估计（maximum likelihood estimation, MLE）与 GAN 吃力：** MLE 需要难以处理的 $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$，而 GAN/MMD/$W_1$ 需要从 $Q_{\boldsymbol{\theta}}$ 做昂贵的 Langevin MCMC 样本。
- **得分的逃生口：** 对输入 $\mathbf{x}$ 求导，一次反向传播就杀掉 $\log Z(\boldsymbol{\theta})$。
:::

::: {.col .fig}
@fig:ch37-info-ebm-score-escape
:::
:::
:::

::: {.slide title="得分函数消去归一化常数 Z（The Score Function Eliminates the Normalizer Z）"}
[对数密度梯度]{.kicker}

在每一点 $\mathbf{x} \in \mathbb{R}^n$，**（Stein）得分**指向对数密度最陡上升的方向：

::: {.cols .vc}
::: {.col}
- **定义与对 $Z$ 的不变性：** 因为 $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$：
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$
- **高斯的恢复弹簧：** 对 $\mathcal{N}(\mu, \sigma^2)$，$s(x) = -\frac{x - \mu}{\sigma^2}$ 以刚度 $1/\sigma^2$ 把 $x$ 拉向 $\mu$。
- **混合的交接：** 对 $p(x) = \sum_k w_k p_k(x)$，链式法则用后验责任 $r_k(x) = \frac{w_k p_k(x)}{p(x)}$ 给每个分量的得分加权：
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$
:::

::: {.col .fig}
@fig:mdl-it-score-field
:::
:::
:::

::: {.slide title="代码里稳定的混合得分（Stable Mixture Scores in Code）"}
[对数域的责任加权]{.kicker}

减去最高的对数分量 $c_{\max}(x)$，阻止混合的对数密度与得分在尾部下溢：

@mdl-scores-score-based-comparisons-3

@divergences-distances-score
:::

::: {.slide title="费舍尔散度比较得分场（The Fisher Divergence Compares Score Fields）"}
[均方得分差异]{.kicker}

**费舍尔散度**度量数据得分 $s_P(\mathbf{x})$ 与模型得分 $s_Q(\mathbf{x})$ 之间的期望平方欧氏距离，并在数据分布 $P$ 下取平均：

$$D_{\textrm{F}}(P \| Q) = \frac{1}{2}\mathbb{E}_{\mathbf{x} \sim P}\Big[\big\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\big\|_2^2\Big]$$

- **连通支撑上的不可分辨者同一：** 显然 $D_{\textrm{F}}(P \| Q) \ge 0$。若 $p$ 与 $q$ 在一个**连通**区域上严格为正且光滑，则 $s_P = s_Q$ $\implies$ $\nabla(\log p - \log q) = \mathbf{0}$ $\implies$ $p(\mathbf{x}) = c\,q(\mathbf{x})$，而 $\int p = \int q = 1$ 迫使 $c = 1$（$P = Q$）。
- **坐标尺度依赖（$1/x^2$ 单位对无量纲奈特）：**
  对两个相距 $\Delta = |\mu_1 - \mu_2|$ 的高斯 $\mathcal{N}(\mu_1, \sigma^2)$ 与 $\mathcal{N}(\mu_2, \sigma^2)$，得分差恒等于 $\Delta/\sigma^2$，给出：
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  把坐标尺度加倍（$x \mapsto 2x$）使 $D_{\textrm{KL}}$ 不变，却把 $D_{\textrm{F}}$ 除以 $4$。
:::

::: {.slide title="得分比较的模式权重盲点（The Mode-Weight Blind Spot of Score Comparisons）"}
[为什么连通支撑要紧]{.kicker}

::: {.cols .vc}
::: {.col}
在分离 $m = 5$ 处比较 $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ 的 $P_{0.7}$ 与 $P_{0.3}$：

$$s_w(x) = -x + m\tanh(mx - c_w), \qquad c_w = \tfrac12\log\frac{w}{1 - w}$$

- **在两个模式内部相同：** 在 $x \approx \pm m$ 附近，对 $w = 0.7$ 与 $w = 0.3$ 都有 $\tanh(\pm m^2 - c_w) \approx \pm 1$，因此 $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$。
- **分歧藏在空谷里：** 在 $x \approx 0$ 处，$p(0) \approx 1.5 \times 10^{-6}$，使 $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$。
:::

::: {.col .fig}
@fig:ch37-info-fisher-mode-blindness
:::
:::
:::

::: {.slide title="度量费舍尔散度的指数坍塌（Measuring Exponential Collapse of Fisher Divergence）"}
[求积演示]{.kicker}

当模式分离 $m$ 从 $1$ 增到 $5$ 时，$D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ 收敛到离散权重散度 $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$，而 $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ 坍塌四个数量级（$\sim e^{-m^2/2}$）：

@!mdl-divergences-distances-the-score-and-the-fisher-divergence-1
:::

::: {.slide title="多尺度噪声如何修复模式权重盲视（How Multi-Scale Noise Fixes Mode-Weight Blindness）"}
[为什么扩散模型扰动数据]{.kicker}

::: {.cols .vc}
::: {.col}
- **干净混合（$\sigma_{\textrm{noise}} = 0$）：** $\pm 5$ 处的模式相距 $10\sigma$，谷地密度 $p(0) = 1.5 \times 10^{-6}$，使 $D_{\textrm{F}}$ 对混合权重 $w$ 失明。
- **加噪混合（$\sigma_{\textrm{noise}} = 2$）：** 与 $\mathcal{N}(0, 2^2)$ 卷积把方差加宽到 $\sigma_{\textrm{tot}}^2 = 5$（分离 $4.47\sigma$），并把谷地密度提升 $10{,}000\times$ 到 $1.5 \times 10^{-2}$。
- **多尺度扩散配方（Song 与 Ermon，2019）：** 高噪声桥接谷地以学习全局模式权重；低噪声分辨局部形状。
:::

::: {.col .fig .big}
@fig:ch37-info-multiscale-noise-bridge
:::
:::
:::

::: {.slide title="展开费舍尔散度：未知的数据得分（Expanding Fisher Divergence: The Unknown Data Score）"}
[样本估计的障碍]{.kicker}

即使在单个连通模式上，当我们只把数据 $P$ 观察为有限样本 $\{x_i\}_{i=1}^N$、并且没有数据得分 $s_P(x)$ 的公式时，如何最小化 $D_{\textrm{F}}(P \| Q)$？

- **在一维里展开平方得分间隙：**
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$
- **孤立障碍：** 只有中间的交叉项 $-\mathbb{E}_P[s_P(x)s_Q(x)]$ 同时涉及未知的数据斜率 $s_P(x) = p'(x)/p(x)$ 与模型 $Q$。
- **关键洞见：** 因为 $p(x) s_P(x) = p'(x)$，交叉项就是积分 $-\int p'(x) s_Q(x)\,dx$，从而邀请分部积分。
:::

::: {.slide title="Stein 恒等式：对密度做分部积分（Stein's Identity: Integration by Parts on Densities）"}
[消去未知导数]{.kicker}

::: {.cols .vc}
::: {.col}
对任何光滑密度 $p(x) > 0$ 以及在 $\pm\infty$ 处满足 $g(x)p(x) \to 0$ 的测试函数 $g(x)$：

$$\mathbb{E}_{x \sim p}\big[g'(x) + g(x)\,s_p(x)\big] = 0$$

- **一行分部积分证明：** 因为 $p'(x) = p(x)s_p(x)$，$\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$。
- **高斯 Stein 引理（$s_p(x) = -x$）：** 对 $X \sim \mathcal{N}(0, 1)$ 有 $\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$。
:::

::: {.col .fig}
@fig:ch37-info-stein-ibp-identity
:::
:::
:::

::: {.slide title="经由 Stein 恒等式的 Hyvärinen 得分匹配（Hyvärinen Score Matching via Stein's Identity）"}
[训练未归一化模型]{.kicker}

::: {.cols .vc}
::: {.col}
在 Stein 恒等式里取 $g(x) = s_Q(x)$，把未知交叉项 $-\mathbb{E}_P[s_P s_Q]$ 换成 $+\mathbb{E}_P[s_Q'(x)]$：

$$J(Q) = \mathbb{E}_{\mathbf{x} \sim P}\!\left[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))\right]$$

- **既不需要 $Z$ 也不需要 $s_P$：** 最小化 $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$，直接在数据样本上训练未归一化模型。
- **两项的几何：** $\tfrac12\|s_Q\|^2$ 把数据点上的斜率拉到 $\mathbf{0}$，而 $\textrm{tr}(\nabla s_Q) < 0$ 把对数密度向下弯成一个峰。
:::

::: {.col .fig}
@fig:ch37-info-hyvarinen-two-terms
:::
:::
:::

::: {.slide title="算例：拟合未归一化的四次密度（Worked Example: Fitting an Unnormalized Quartic）"}
[闭式得分匹配]{.kicker}

考虑把未归一化四次密度 $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$（$\theta > 0$）拟合到数据 $x_1, \ldots, x_N$，而始终不计算 $Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$：

- **第 1 步（计算模型得分及其导数）：**
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$
- **第 2 步（形成经验得分匹配目标）：** 写下 $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$：
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$
- **第 3 步（求解关于 $\theta$ 的二次式）：** 令 $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$，由两个经验矩得到闭式估计 $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$。
  *（注：在 $\mathbb{R}^n$ 里，计算 $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ 需要 $n$ 次反向传播，从而引出第 §{num:chap_diffusion} 章与 §{sec_mdl-score-matching-diffusion-flow} 里的切片得分匹配（sliced score matching）与去噪得分匹配（denoising score matching）。）*
:::

::: {.slide title="作为拟合优度诊断的 Stein 算子（Stein's Operator as a Goodness-of-Fit Diagnostic）"}
[对照得分检验样本]{.kicker}

若我们把角色反过来，把 Stein 恒等式用到*模型* $Q$ 而不是数据 $P$ 上呢？定义模型 $Q$ 的线性 **Stein 算子** $\mathcal{A}_Q$：

$$(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\,g(x) \implies \mathbb{E}_{x \sim Q}\big[(\mathcal{A}_Q g)(x)\big] = 0 \quad \text{for all test functions } g$$

- **无需 $Z$ 或模型样本的拟合优度检验：** 给定数据样本 $x_1, \ldots, x_N \sim P$，若经验平均 $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ 显著偏离 $0$，我们就可以只用 $s_Q(x_i)$ 拒绝 $P = Q$。
- **$\mathbb{E}_P[\mathcal{A}_Q g]$ 实际在度量什么：** 因为 $P$ 满足它自己的 Stein 恒等式 $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$，代入 $\mathbb{E}_P[g' + s_Q g]$ 得到：
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  每个测试函数 $g(x)$ 探测得分间隙 $s_Q - s_P$ 在 $g$ 上的投影。
:::

::: {.slide title="在代码里探测平移与加宽的样本（Probing Shifted and Widened Samples in Code）"}
[单个测试函数有盲点]{.kicker}

在从 $\mathcal{N}(0, 1)$、$\mathcal{N}(0.5, 1)$ 与 $\mathcal{N}(0, 4)$ 抽出的 $200{,}000$ 个点上检验 $Q = \mathcal{N}(0, 1)$（$s_Q(x) = -x$，因此 $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$），说明为什么没有单个测试函数 $g$ 够用：

@!divergences-distances-stein

- 因为 $P = \mathcal{N}(0, 4)$ 有奇的得分间隙 $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$，偶函数 $g(x) = 1$ 积分为 $0$，完全漏掉 $4\times$ 的方差误差。
:::

::: {.slide title="核 Stein 差异（KSD）与 Stein 核（Kernel Stein Discrepancy (KSD) and Stein Kernel）"}
[对再生核希尔伯特空间（reproducing kernel Hilbert space, RKHS）球取上确界]{.kicker}

::: {.cols .vc}
::: {.col}
在 RKHS 单位球 $\|\mathbf{w}\|_2 \le 1$ 上最大化 $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$，得到**核 Stein 差异**：

$$\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[k_Q(x, x')\big] = \mathbb{E}_{x, x' \sim P}\big[\Delta s(x)\,k(x, x')\,\Delta s(x')\big]$$

- **Stein 核 $k_Q(x, x')$：** 只用模型得分 $s_Q(x)$ 与 $k(x, x')$ 的导数——仅从数据样本检验拟合优度，既不需要 $Z$，也不需要从 $Q$ 抽样。
:::

::: {.col .fig}
@fig:ch37-info-ksd-stein-kernel
:::
:::
:::

::: {.slide title="在代码里求无偏 KSD 的 U 统计量（Evaluating Unbiased KSD U-Statistics in Code）"}
[无需从 Q 抽样的拟合优度]{.kicker}

用来自 $P = \mathcal{N}(0, 1)$ 的一份 $N = 2{,}000$ 个数据点的样本，非对角 U 统计量 $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ 仅用它们的得分 $s_Q$，就把真模型与平移模型和四次模型干净地分开：

@!divergences-distances-ksd
:::

::: {.slide title="分布比较家族的分类（Taxonomy of Distribution Comparison Families）"}
[比率、测试函数、传输、得分]{.kicker}

在 §§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores} 里，我们构造了四个分布比较家族：

::: {.cols .vc}
::: {.col}
- **$f$-散度（$\mathbb{E}_Q[f(p/q)]$）：** KL、反向 KL、$\chi^2$、Hellinger、JS、TV。尺度不变，但在不相交支撑上冻结。
- **积分概率度量（$\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$）：** TV（$|g| \le 1/2$）、MMD（RKHS 球）、$W_1$（$\textrm{Lip}_1$）。可直接从样本估计。
- **最优传输（$\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$）：** $W_1$、$W_2$（Fréchet Inception 距离，Fréchet Inception distance, FID）、Sinkhorn。在所有距离上都感知几何。
- **基于得分（$D_{\textrm{F}}, \mathrm{KSD}$）：** 比较 $\nabla_{\mathbf{x}} \log q$ 而不需要归一化常数 $Z$，但对远距离模式权重失明。
:::

::: {.col .fig}
@fig:mdl-it-divergence-taxonomy
:::
:::
:::

::: {.slide title="总决策指南：选择训练损失（Master Decision Guide: Choosing a Training Loss）"}
[让目标匹配模型能力]{.kicker}

::: {.cols .vc}
::: {.col}
- **显式归一化密度 $q_{\boldsymbol{\theta}} > 0$：** 最大似然最小化**正向 KL**（覆盖模式）。
- **可处理的 $q_{\boldsymbol{\theta}}$ + 未归一化目标 $\tilde{p}$：** 变分推断（证据下界，evidence lower bound, ELBO）最小化**反向 KL**（寻找模式）。
- **隐式样本生成器或 EBM：** 使用 **MMD**（闭式双样本检验）、**WGAN / Sinkhorn $W_1$**（尾部梯度不消失），或**得分匹配 / KSD**（没有归一化常数 $Z$）。
:::

::: {.col .fig .big}
@fig:ch37-info-master-loss-guide
:::
:::
:::

::: {.slide title="概念检查：费舍尔缩放、KSD、归一化常数（Concept Check: Fisher Scaling, KSD, Normalizers）"}
[检验你的理解]{.kicker}

检验你对基于得分的比较的理解：

1. **坐标重新缩放（$D_{\textrm{F}}$ 对 $D_{\textrm{KL}}$）：** 对 $P = \mathcal{N}(0, 1)$ 对 $Q = \mathcal{N}(1, 1)$ 计算 $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ 与 $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$，再对坐标加倍的一对 $P = \mathcal{N}(0, 4)$ 对 $Q = \mathcal{N}(2, 4)$ 计算。为什么一个变了而另一个没变？
2. **闭式 KSD 预测：** 用 $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$，在 RBF 核 $k(x, x') = e^{-(x-x')^2/2}$（$\ell = 1$）下，计算数据 $P = \mathcal{N}(0, 1)$ 与平移模型 $Q = \mathcal{N}(1, 1)$ 之间精确的总体 $\mathrm{KSD}^2$。
3. **基于能量的模型审计：** 给定一个 EBM $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$，其 $Z$ 难以处理且没有 MCMC 采样器，外加数据集 $\{\mathbf{x}_i\}_{i=1}^N \sim P$，在 $D_{\textrm{KL}}(P \| Q)$、$\textrm{JS}$、$\textrm{MMD}$、$W_1$、$D_{\textrm{F}}$ 与 $\mathrm{KSD}$ 之中，你能计算或优化哪些？
:::

::: {.slide title="概念检查：费舍尔缩放、KSD、归一化常数（续）（Concept Check: Fisher Scaling, KSD, Normalizers (cont.)）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **重新缩放：** 在 $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$ 上（$\Delta=1, \sigma^2=1$），两者都等于 $1/2$。在 $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$ 上（$\Delta=2, \sigma^2=4$），$D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ 不变，而 $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ 下降 $4\times$，因为得分带有 $1/x$ 的单位。
2. **平移的 KSD：** 因为 $s_P(x) = -x$ 且 $s_Q(x) = -(x-1)$，得分间隙处处是 $s_Q(x) - s_P(x) = 1$。因此 $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$（因为 $X - X' \sim \mathcal{N}(0, 2)$）。
3. **EBM 审计：** $\mathrm{KSD}^2(P, Q)$ 可以直接计算，$D_{\textrm{F}}(P \| Q)$ 可以经由 Hyvärinen 得分匹配优化到只差数据常数 $\tfrac12\mathbb{E}_P[s_P^2]$。正向 KL 需要 $Z$，而 JS、MMD 与 $W_1$ 需要来自 $Q$ 的样本。
:::
:::

::: {.slide title="小结：基于得分的比较与目标（Summary: Score-Based Comparisons and Objectives）"}
[要点]{.kicker}

| 概念 / 方法 | 数学公式 | 关键性质 / 要求 | 深度学习中的角色与局限 |
|:--|:---|:---|:---|
| **Stein 得分** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | 丢掉归一化常数 $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ | 指向高密度模式的恢复力向量场 |
| **费舍尔散度** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | 单位 $1/x^2$；在连通支撑上 $0 \iff P = Q$ | 在权重对调的孤立模式上按 $\sim e^{-m^2/2}$ 衰减 |
| **Stein 恒等式** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | 在 $g(x)p(x) \to 0$ 的假定下做分部积分 | 把未知的密度导数转化成样本期望 |
| **得分匹配** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | 等于 $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ | 无需 $Z$ 训练 EBM 与扩散模型（带多尺度噪声） |
| **核 Stein（KSD）** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | 经核平滑的得分间隙 $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | 只需 $s_Q$ 与数据样本的非参数拟合优度检验 |
:::
