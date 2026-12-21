# 自适应方法（Adaptive Methods）
:label:`sec_mdl-adaptive-stochastic-methods`

本书里的 Transformer，和大多数大型神经网络（neural network）一样，用 Adam 或其变体 AdamW（:numref:`sec_adamw`）训练，而不是用普通的随机梯度下降（stochastic gradient descent, SGD）。一个主要原因是步长（step size）。:numref:`sec_mdl-stochastic-gradient-methods` 的方法对每一个坐标（coordinate）使用同一个步长，只随时间调整它。然而现代网络有 $10^7$ 到 $10^{11}$ 个参数（parameter），它们的曲率（curvature）相差若干个数量级（order of magnitude），并且事先未知。当所有坐标共用一个步长时，最陡的方向给这一步设上限，平坦的方向几乎不动。本节要问：优化器（optimizer）如何仅凭梯度（gradient）为每个坐标选择各自的步长——以及这一策略在何处失效。

我们的贯穿例子说明利害有多大。考虑窄山谷（valley）$f(\mathbf{x}) = \tfrac12\bigl(x_1^2 + 1000\, x_2^2\bigr)$，从 $(1, 1)$ 出发。用最优单一
步长 $\eta = 2/1001$ 的梯度下降（gradient descent），要把 $f$ 压到 $10^{-8}$ 以下需要 $6{,}160$ 步，因为小到足以让 $x_2$ 保持稳定的一步，对 $x_1$ 来说小了一千倍。:numref:`sec_mdl-gradient-based-optimization` 的重球法（heavy-ball method）把上一步的一部分加到每一步新步上，把步数降到 $296$。（这两个计数都略低于那里引用的 $6{,}908$ 与 $315$ 步，因为那一节按到极小化点（minimizer）的距离停止，而本节按 $f$ 的值停止。）一个给每个坐标各自步长、并且只从它观察到的梯度来估计该步长的优化器，只需要几十步。更引人注目的是这个计数并不依赖什么：把山谷再收窄一百倍，迭代（iteration）次数也只增加六步。

像这样的标题式计数容易产生，也容易误读，因此本节很大一部分用来使比较公平。我们将在理论上最优的设置下运行重球，给 Adam 一个简单的步长扫描，并把山谷旋转（rotate）$45^\circ$。在这项更公平的检验下，Adam 的优势看起来与第一次计数所暗示的很不相同。

底层机制很简单：把每个坐标的步除以它过去梯度的均方根（root mean square），正如 AdaGrad、RMSProp 和 Adam 所做的那样。我们首先证明，这种归一化（normalization）使 Adam 对每个坐标的尺度（scale）视而不见，然后沿着这一对称性（symmetry）走到它失效的边界：山谷的一次旋转、一列周期的凸（convex）损失（loss）、权重衰减（weight decay）、训练（training）的开头几步，以及一层（layer）的矩阵（matrix）结构。两项结果分量最重：尺度不变性（scale invariance）命题，以及 AdamW 的不动点（fixed point）分析。AdaGrad 的遗憾（regret）界与文末的结构化预条件子（structured preconditioner），初读时可以跳过。贯穿全文，$t$ 给优化器步编号，$h_i$ 表示坐标 $i$ 的曲率，$\lambda$ 是权重衰减系数。

```{.python .input #adaptive-stochastic-methods-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #adaptive-stochastic-methods-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #adaptive-stochastic-methods-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #adaptive-stochastic-methods-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 逐坐标步长（Per-Coordinate Step Sizes）
:label:`subsec_mdl-per-coordinate`

### 对角二次函数（A Diagonal Quadratic）

二次函数上的梯度下降所需步数与条件数（condition number）$\kappa = h_{\max}/h_{\min}$ 成正比，因为它的单一
步长必须保持在 $2/h_{\max}$ 以下
（:numref:`sec_mdl-gradient-based-optimization`）。补救办法变得可见的最简单设定，是两变量的对角（diagonal）二次函数，

$$
f(\mathbf{x}) = \tfrac12\bigl(h_1 x_1^2 + h_2 x_2^2\bigr),
\qquad
\frac{\partial f}{\partial x_i} = h_i x_i .
$$

因为每个偏导数（partial derivative）只依赖它自己的坐标，没有任何东西迫使两个坐标共用一个步长。给每个坐标单独的步 $\eta_i$，$x_i$ 更新为
$x_i - \eta_i h_i x_i = (1 - \eta_i h_i)\, x_i$，而选择
$\eta_i = 1/h_i$ 会在一步之内把每个坐标送到零。对
$h = (1, 1000)$，理想步长是 $1$ 与 $10^{-3}$。这是对角海森矩阵（Hessian）上的牛顿法（Newton's method），条件数从迭代次数中消失。

理想与实用优化器之间隔着两个障碍：曲率 $h_i$ 未知，并且在训练过程中漂移；我们观察到的梯度是带噪声的小批量（minibatch）估计。因此我们必须仅凭梯度推断每个坐标的步长，用梯度幅度（magnitude）作为代理（proxy）。在对角二次函数上，梯度分量
$g_i = h_i x_i$ 的幅度是 $h_i |x_i|$。只要各坐标大小相当，梯度大的坐标也有高曲率，因此除以它的梯度幅度实际上就是除以它的曲率。然而当各坐标尺度相差悬殊时，$g_i/|g_i|$ 仍有单位幅度：归一化把每步走过的距离固定为 $\eta$，而不是走出真正的牛顿步 $x_i$。

### AdaGrad 方法（AdaGrad）

变化的曲率是给每个坐标各自步长的一个理由。第二个独立的理由是，各坐标以非常不同的频率被更新。像 $\eta/\sqrt{t}$ 这样的全局衰减步长——在线与非光滑（nonsmooth）凸优化里的经典选择——对每个坐标一视同仁。假设坐标 1 每一步都收到梯度 $\pm 1$，而坐标 2 每 $10^4$ 步才收到一次，就像词袋（bag-of-words）模型（model）里一个稀有词的权重（weight）那样。到 $t = 10^4$ 时，全局调度（schedule）把两个步长都降到 $\eta/100$，因此关于稀有坐标的那一条证据只把它移动了 $\eta$ 的百分之一。如果改为每个坐标累积自己的平方梯度，运行和就是 $10^4$ 与 $1$，用它们的平方根去除 $\eta$，繁忙坐标得到 $\eta/100$，而稀有坐标仍停在 $\eta$。

这就是 **AdaGrad** :cite:`Duchi.Hazan.Singer.2011`。把
$\mathbf{g}_t \odot \mathbf{g}_t$ 写成平方梯度分量的向量（vector）（此后简写为 $\mathbf{g}_t^2$），向量的平方根与除法同样逐元素（elementwise）施加。AdaGrad 维护平方梯度的运行和 $\mathbf{s}_t$，并用它的平方根去除这一步：

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\, \mathbf{g}_t,
$$
:eqlabel:`eq_mdl-opt-adagrad`

从 $\mathbf{s}_0 = \mathbf{0}$ 出发，其中小常数 $\epsilon$
防止除以零（正文 :numref:`sec_adam` 把
$\epsilon$ 放在平方根里面，这在这里没有定性差别）。每个坐标的步长现在按它自己的梯度历史衰减，而不是按全局步数。

*度量观点。* 最速下降（steepest descent）取决于我们如何度量步长。在加权范数（norm）
$\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$
下，对正定（positive definite）矩阵 $\mathbf{P}$，最速下降方向是 $-\mathbf{P}^{-1}\nabla f$（练习
:exref:`ex_mdl-gradient-based-optimization-show-that-is-de`，:numref:`sec_mdl-gradient-based-optimization`）。AdaGrad 是对角度量 $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ 下的最速下降：沿坐标 $i$ 移动，会按累积证据 $\sqrt{\sum_{\tau \le t} g_{\tau,i}^2}$ 成比例地受到惩罚，该证据表明它的梯度曾经很大。像 $\mathbf{P}_t$ 这样在迈步之前重新缩放梯度的矩阵，称为**预条件子（preconditioner）**。牛顿法使用真正的曲率 $\mathrm{diag}(h_i)$，AdaGrad 则代入梯度历史（练习
:exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`）。

*遗憾观点。* AdaGrad 最初是为**在线凸优化（online convex optimization）**设计的：凸损失 $f_1, f_2, \ldots$ 一次到来一个，学习者必须在看到 $f_t$ 之前选择 $\mathbf{x}_t$。$T$ 轮上的性能由**遗憾**度量，
$\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$：
相对于事后选出的最佳不动点的累积额外损失（excess loss）。当平均遗憾（遗憾除以 $T$）趋于零时，算法在这一框架下学习。

在欧氏直径（Euclidean diameter）为 $D_2$、梯度有界
$\|\mathbf{g}_t\| \le G$ 的凸集上，调好全局步长的在线梯度下降达到 $D_2 G \sqrt{T}$ 阶的遗憾
（在练习 :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd` 中证明）。
相比之下，AdaGrad 达到 :cite:`Duchi.Hazan.Singer.2011`

$$
D_\infty \sum_{i=1}^{d} \sqrt{\textstyle\sum_{t=1}^{T} g_{t,i}^2} ,
$$

阶的遗憾，其中 $D_\infty$ 是该集合在 $\ell_\infty$ 范数下的直径。$d$ 个坐标中的每一个只为自己的梯度历史付账，而不是为所有坐标上最坏情形的梯度范数付账。

在盒子 $[-1, 1]^d$ 上，我们有 $D_2 = \sqrt{d}\, D_\infty$。当梯度质量集中在一小部分坐标上时，AdaGrad 的界最多小一个 $\sqrt{d}$ 因子；当质量在各坐标上均匀铺开时，两个界相符。对以概率 $p_i$ 击中坐标
$i$ 的独热（one-hot）梯度，两个界的期望（expectation）之比至多为
$\sum_i \sqrt{p_i}/\sqrt{d}$
（练习 :exref:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`）。
对均匀的 $p_i$，这个比是 $1.00$，尽管每一个单独的梯度都是稀疏的；而对 $d = 10^4$、指数为
$1$ 的 Zipf 定律（Zipf's law）词频，它降到 $0.63$。因此 AdaGrad 的优势来自梯度质量在某些坐标上的*集中*，而不是来自稀疏性（sparsity）本身。

:eqref:`eq_mdl-opt-adagrad` 里的平方根并非任意：它正是在遗憾证明里平衡两个相互竞争的项的那个精确指数
（练习 :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`c）。

然而在在线凸优化之外，无界累积成为
AdaGrad 的主要弱点。在方差（variance）为
$\sigma^2$ 的持续梯度噪声下，和按 $s_{t,i} \approx \sigma^2 t$ 增长，因此有效
步长按 $\eta/(\sigma\sqrt{t})$ 缩小。AdaGrad 因而带着一份
内建的衰减调度，它绑在步数上，而不是绑在优化进展上。那个 $1/\sqrt{t}$ 速率对凸遗憾是最优的，但在漫长的
非凸训练运行上，它会使步长不停衰减，无论
损失是否仍在改进，等到
优化器到达后期平台（plateau）时几乎不剩步长。

### RMSProp 方法（RMSProp）

**RMSProp** :cite:`Tieleman.Hinton.2012` 用指数移动平均（exponential moving average, EMA）替换全程之和，从而修正这一衰减，使尺度估计
对近期梯度保持响应：

$$
\mathbf{v}_t = \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t} + \epsilon}\, \mathbf{g}_t .
$$
:eqlabel:`eq_mdl-opt-rmsprop`

展开递推可见，$\mathbf{v}_t$ 给 $k$ 步之前的平方
梯度赋予权重 $(1 - \beta_2)\beta_2^k$，因此旧
梯度大约每 $\log 2/(1 - \beta_2)$ 步权重减半——在 RMSProp 惯用的 $\beta_2 = 0.9$ 下每
$7$ 步，在
$\beta_2 = 0.999$ 下每 $693$ 步。步长不再因构造而消失。代价是，任何一次大梯度都在同一
时间尺度（timescale）上被遗忘，下文一个反例将利用这一弱点。

### Adam 与其偏差校正（Adam and Its Bias Correction）

**Adam** :cite:`Kingma.Ba.2014` 把 RMSProp 的二阶矩（second-moment）估计
与梯度本身的指数移动平均合在一起，并对两个
平均都校正它们从零开始的初始化。按 :numref:`sec_adam` 的记号，
更新写作

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1\, \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t,
\qquad &
\hat{\mathbf{m}}_t &= \mathbf{m}_t / (1 - \beta_1^t), \\
\mathbf{v}_t &= \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad &
\hat{\mathbf{v}}_t &= \mathbf{v}_t / (1 - \beta_2^t), \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\; \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon},
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-adam`

其中 $\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$，标准默认值是
$\beta_1 = 0.9$、$\beta_2 = 0.999$ 以及 $\epsilon = 10^{-8}$。一阶
矩（first moment）$\mathbf{m}_t$ 是
:numref:`subsec_mdl-momentum-acceleration` 的重球速度（velocity），再乘以 $1 - \beta_1$，这
把运行和变成加权平均，并平滑普通 RMSProp 直接沿之迈步的小批量噪声。

除以 $1 - \beta_2^t$ 补偿从
$\mathbf{v}_0 = \mathbf{0}$ 起步。展开递推得到
$\mathbf{v}_t = (1 - \beta_2) \sum_{\tau \le t} \beta_2^{\,t-\tau}\, \mathbf{g}_\tau^2$。
若平方梯度尺度是平稳的，对每个 $\tau$ 都有
$\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$，
对几何级数求和得到

$$
\mathbb{E}[\mathbf{v}_t]
= (1 - \beta_2)\, \overline{\mathbf{g}^2} \sum_{\tau=1}^{t} \beta_2^{\,t-\tau}
= \left(1 - \beta_2^t\right) \overline{\mathbf{g}^2} .
$$
:eqlabel:`eq_mdl-opt-bias-correction`

因此在平稳性下，$\hat{\mathbf{v}}_t$ 在每一步 $t$ 都是 $\overline{\mathbf{g}^2}$ 的无偏（unbiased）估计，而对 $\beta_1$ 做同样的计算
表明 $\hat{\mathbf{m}}_t$ 对平均梯度是无偏的。

没有这一校正，初始化亏空既大又
持久：在默认的 $\beta_2 = 0.999$ 下，$\mathbf{v}_{10}$ 只捕获
其平稳目标的大约 $1\%$，即便到 $t = 1000$ 也只
达到 $63\%$（:numref:`sec_adam`）。更引人注目的是误差
如何随时间演化。丢掉两项偏差校正（bias correction），会把更新
$\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ 误缩放一个因子
$(1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$，它在 $t = 1$ 时从 $3.16$ 起步，
并且或许令人意外地，在 $t = 12$ 时爬升到峰值 $6.6$。一阶矩平均大约十步填满，而二阶矩
平均需要大约一千步。:numref:`fig_mdl-opt-bias-correction` 画出
亏空以及由此产生的步长膨胀。

![Adam 中的偏差校正。左：从零起步，运行平均 $\mathbf{v}_t$ 只捕获平方梯度尺度的份额 $1-\beta_2^t$（$\beta_2=0.999$ 时在 $t=1000$ 为 $63\%$）；除以 $1-\beta_2^t$ 在每一步恢复完整尺度。右：没有偏差校正时，更新 $\mathbf{m}_t/\sqrt{\mathbf{v}_t}$ 被 $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ 放大，在 $t=1$ 从 $3.16$ 起步，在 $t=12$ 达到峰值 $6.6$，因为分子十步填满而分母要一千步，并且只在 $1/(1-\beta_2)$ 时间尺度上回到 $1$。未经校正的 Adam 因而在其预条件子所依据的梯度最少时走出最大的步。](../img/mdl-opt-bias-correction.svg)
:label:`fig_mdl-opt-bias-correction`

即便无偏的 $\hat{\mathbf{v}}_t$ 也不能使步长本身
无偏。因为 Adam 除以 $\sqrt{\hat{\mathbf{v}}_t}$ 而不是
$\hat{\mathbf{v}}_t$，平方根的凹性使分母
向下偏：由 Jensen 不等式（Jensen's inequality），
$\mathbb{E}\sqrt{\hat{v}_t} < \sqrt{\mathbb{E}[\hat{v}_t]}$，除非
$\hat{v}_t$ 是常数。第一步是极端情形。在 $t = 1$，
$\hat{m}_1 = g_1$ 且 $\sqrt{\hat{v}_1} = |g_1|$，因此比值是
$\mathrm{sign}(g_1)$，这一步在每个坐标上的幅度都是 $\eta$，
无论梯度如何，而不是对尺度为 $\sigma$ 的梯度取 $\eta\,|g_1|/\sigma$。我们在
:numref:`subsec_mdl-schedules-warmup` 考察这有多要紧。

### 尺度不变性（Scale Invariance）

在我们开头的例子里，$h_2 = 1000\, h_1$，然而 Adam 穿过山谷，
仿佛那个千倍之比并不存在。原因是更新的一个精确对称性，并且它是本节的核心结果。

**命题（Adam 忽略每个坐标的尺度）。** *设
$\epsilon = 0$，并设 $\mathbf{C} = \mathrm{diag}(c_1, \ldots, c_d)$，其中
每个 $c_i > 0$。假定两个问题的梯度在每个
$\mathbf{x}$ 处由
$\nabla \tilde{f}(\mathbf{x}) = \mathbf{C}\, \nabla f(\mathbf{x})$ 相联系。那么使用相同的 $\beta_1$、$\beta_2$、步长调度
与起点的 Adam，在两个问题上产生相同的迭代点（iterate），只要
更新仍有定义。*

换句话说，第二个问题是第一个问题把坐标 $i$ 的
梯度按正常数 $c_i$ 重新缩放。我们用波浪号标记它的量。

**证明。** 我们对 $t$ 作归纳。假定迭代点直到
$\mathbf{x}_t$ 都一致。那么对每个 $\tau \le t$ 有 $\tilde{\mathbf{g}}_\tau = \mathbf{C}\mathbf{g}_\tau$。因为 $\mathbf{m}$ 与
$\mathbf{v}$ 的递推对 $\mathbf{g}_\tau$ 与 $\mathbf{g}_\tau^2$ 是线性的，我们
得到 $\tilde{m}_{t,i} = c_i m_{t,i}$ 与 $\tilde{v}_{t,i} = c_i^2 v_{t,i}$。
偏差校正的分母在两个问题里是相同的标量（scalar），因此
第二个问题校正后的比值 $\hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$ 是
$c_i \hat{m}_{t,i}/(c_i \sqrt{\hat{v}_{t,i}}) = \hat{m}_{t,i}/\sqrt{\hat{v}_{t,i}}$。
于是更新重合，给出 $\tilde{\mathbf{x}}_{t+1} = \mathbf{x}_{t+1}$。 $\blacksquare$

在对角二次函数上，$\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$
就是圆碗（round bowl）$\tfrac12\|\mathbf{x}\|^2$ 的梯度
再乘以 $\mathbf{C} = \mathrm{diag}(h)$。因此，Adam 在
$1000{:}1$ 山谷上一步对一步地描出与 Adam
在圆碗上完全相同的轨迹——而在碗上，从相等值起步的两个坐标
永远保持相等。每个坐标都跟随 $\tfrac12 x^2$ 上同一条一维
迭代，

$$
x_{t+1} = x_t \Bigl(1 - \frac{\eta}{\sqrt{\hat{v}_t}}\Bigr)
\qquad (\beta_1 = 0),
$$

其中 $\hat{v}_t$ 对 $\tau \le t$ 平均过去的平方 $x_\tau^2$。
因为更早的迭代点更大，从第二步起 $\sqrt{\hat{v}_t}$ 超过 $|x_t|$，因此每次更新移动不到 $\eta$，并
按因子 $1 - \eta/\sqrt{\hat{v}_t}$ 几何收缩。在
$\eta = 0.1$ 时，随着 $\hat{v}_t$ 追上不断缩小的迭代点，这个因子从 $t = 1$ 的 $0.9$ 收紧到
$t = 48$ 的 $0.67$。迭代点
本身完全不依赖 $h_2/h_1$。只有停止检验
依赖曲率比，因为
$f(\mathbf{x}_t) = \tfrac12(h_1 + h_2)\, x_t^2$ 用曲率给公共迭代点
加权。因此把山谷收窄得多，应当只再加
少数几步几何收缩，而绝不会乘上一个 $\kappa$ 因子。

步数*确实*依赖的，是以 $\eta$ 为单位度量的起始距离，因为早期各步无论曲率如何，每个坐标的长度都大约是 $\eta$。下一小节的一个实验
直接核对这两项预言。

简言之，Adam 用每个坐标自己的梯度大小作为单位来度量它，使逐坐标缩放对它不可见。三项告诫给这一
不变性划界。第一，一旦某个坐标的
梯度缩小到 $\epsilon$ 的量级，$\epsilon > 0$ 就打破对称性。第二，该
命题对混合坐标的换基什么也没说，
我们接下来在旋转后的山谷上检验这一点。第三，Adam 一般并不是符号下降（sign descent）：它的更新只在三种特殊情形下化为**符号步（sign step）**
$\eta\,\mathrm{sign}(\mathbf{g}_t)$——在 $t = 1$；
当 $\beta_1 = \beta_2 = 0$（练习
:exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d）；以及，对
$\beta_1 = 0$，每当每个坐标的梯度幅度在 $\hat{\mathbf{v}}$ 的记忆期内保持恒定。

## 坐标缩放及其限度（Coordinate Scaling and Its Limits）

### 对齐与旋转的山谷（Aligned and Rotated Valleys）

仅靠坐标缩放能消去梯度下降 $6{,}160$ 步中的多少，并且当山谷被旋转时这项增益是否还在？为了
把逐坐标缩放与动量（momentum）分开，我们比较四种方法：
在其最优单一
步长下的梯度下降；在其最优
步长与动量下的重球；$\beta_1 = 0$、只做重新缩放的 Adam；以及
带默认动量 $\beta_1 = 0.9$ 的 Adam。要把问题旋转一个
角 $\theta$，我们把 $\mathrm{diag}(h)$ 换成
$\mathbf{A}_\theta = \mathbf{R}_\theta\, \mathrm{diag}(h)\, \mathbf{R}_\theta^\top$，
其中 $\mathbf{R}_\theta$ 是 $2 \times 2$ 旋转矩阵，并把
起点一并旋转，$\mathbf{x}_0 = \mathbf{R}_\theta (1, 1)^\top$，
使初始点沿两条曲率
轴仍保留相同的分量。在 $\theta = \pi/4$ 时，这给出
$\mathbf{A} = \left(\begin{smallmatrix}500.5 & -499.5\\ -499.5 & 500.5\end{smallmatrix}\right)$。
下面的代码定义山谷、一个计数达到
目标容差所需步数的循环，以及三个优化器更新。

```{.python .input #adaptive-stochastic-methods-adam-vs-gd}
h = np.array([1.0, 1000.0])                      # curvatures h_i, kappa = 1000

def rotated(theta):
    """A = R diag(h) R^T and the start R (1, 1): the valley turned by theta."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag(h) @ R.T, R @ np.ones(2)

def run(step, A, x0, K=40000, tol=1e-8):
    """First t with f(x_t) = x_t^T A x_t / 2 < tol, or None within K steps."""
    x, state = x0.copy(), {}
    for t in range(1, K + 1):
        x = step(x, A @ x, t, state)
        if 0.5 * x @ A @ x < tol:
            return t
    return None

def gd(eta):
    return lambda x, g, t, state: x - eta * g

def heavy_ball(eta, beta):
    def step(x, g, t, state):
        state['d'] = beta * state.get('d', 0.0) - eta * g    # velocity
        return x + state['d']
    return step

def adam(eta, beta1=0.9, beta2=0.999, eps=1e-8):
    def step(x, g, t, state):
        state['m'] = beta1 * state.get('m', 0.0) + (1 - beta1) * g
        state['v'] = beta2 * state.get('v', 0.0) + (1 - beta2) * g * g
        m_hat, v_hat = state['m'] / (1 - beta1**t), state['v'] / (1 - beta2**t)
        return x - eta * m_hat / (np.sqrt(v_hat) + eps)
    return step
```

在阅读步数之前，注意每种方法被给予了什么信息。梯度下降与重球在其理论上最优的
设置下运行，这些设置由真实曲率 $1$ 与 $1000$ 以闭式（closed form）算出。
这是一份慷慨的让步，因为实践中没有人知道神经网络的极端
曲率。Adam 没有闭式公式，因此我们给
它实践者会用的东西：从 $0.002$ 到 $2$ 的七个步长的对数间隔（log-spaced）扫描（大约按三倍间隔），并在每一行读取
其最佳条目。网格故意跳过 $\eta = 1$：因为 Adam 的第一步在每个坐标上的长度是 $\eta$
（:numref:`subsec_mdl-schedules-warmup`），从 $(1, 1)$ 以
$\eta = 1$ 起步会一步直接落到原点。那会是
起点的巧合，而不是对优化器速度的公平度量。

```{.python .input #mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-1}
mu, L = h.min(), h.max()
rho = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
tuned = {'GD, eta = 2/(mu + L)': gd(2 / (mu + L)),
         'heavy ball, tuned': heavy_ball(4 / (np.sqrt(L) + np.sqrt(mu))**2,
                                         rho**2)}
valleys = {'aligned': rotated(0.0), 'rotated 45': rotated(np.pi / 4)}
print(f'{"steps to f < 1e-8":28s}{"aligned":>9s}{"rotated 45":>12s}')
for name, step in tuned.items():
    hits = [run(step, *problem) for problem in valleys.values()]
    print(f'{name:28s}{hits[0] or "never":>9}{hits[1] or "never":>12}')
etas = np.geomspace(0.002, 2.0, 7)              # step sizes for Adam
print(f'\n{"Adam, eta =":28s}' + ''.join(f'{eta:>7.2g}' for eta in etas))
for beta1 in (0.0, 0.9):
    for name, problem in valleys.items():
        hits = [run(adam(eta, beta1=beta1), *problem) for eta in etas]
        print(f'{f"beta1 = {beta1}, {name}":28s}'
              + ''.join(f'{k or "never":>7}' for k in hits))
```

先考虑对齐的山谷。仅靠逐坐标缩放（$\beta_1 = 0$）
在其最佳步长下只需 $22$ 步，相比之下梯度
下降要 $6{,}160$ 步、重球要 $296$ 步——比一个同时被告知两项真实曲率的重球法少十三倍的步数，而这个优化器两项都没被告知。那一行
也澄清了调 Adam 实际调整的是什么。迭代次数大约按 $1/\eta$ 缩放，因为早期各步长度大约是 $\eta$，而
总计数主要反映以
步长为单位度量的到极小化点的距离。然而在两个最大步长上，仅靠缩放从不
收敛：迭代点越过最小值，并安定进一个循环，把每个坐标在 $+\eta/2$ 与 $-\eta/2$ 之间来回弹。Adam 因而
用一个未知量（曲率）换了另一个：以 $\eta$ 为单位的到极小化点的距离。

加上 Adam 的默认动量（$\beta_1 = 0.9$），在从 $0.02$ 到 $2$ 的整个步长范围内，计数落到
$165$ 到 $205$ 步之间。
有两个特征突出。第一是稳健性：$\eta$ 改变一百倍，迭代次数只移动四分之一，并且没有动量时永远循环的两个最大
步长现在干净地收敛，因为
动量平均阻尼了交替的符号。重球没有这样的
余量：它的最优步长落在其稳定性极限
$(2 + 2\beta)/\lambda_{\max}$ 的 $0.1\%$ 以内（练习
:exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a，:numref:`sec_mdl-gradient-based-optimization`），因此它的 $296$ 步结果
预设了对最大曲率近乎精确的知识。第二个
特征是这份稳健性的代价：动量使 Adam 大约比仅靠缩放慢七
倍。原因是 :numref:`subsec_mdl-momentum-acceleration` 里的 $\sqrt\beta$ 收缩
极限：带动量 $\beta$ 的迭代对任何具有复根的模态（mode），每步以速率 $\sqrt\beta$
收缩，并且不能更快。逐坐标缩放之后，两个坐标
实际上都在条件数为一的圆碗上运行，那里最优
动量是零。在 $\beta_1 = 0.9$ 时，收缩因子是
每步 $\sqrt{0.9} \approx 0.95$，这预言大约 $230$ 步达到
容差，与观察到的计数密切相符。在病态条件（ill-conditioned）山谷上加速进展的动量，在
圆碗上充当刹车，然而 Adam 的默认值无条件地施加它。

现在转向旋转后的山谷。梯度下降与重球需要与先前完全相同的步数，因为它们的更新是
旋转不变的，并且只是随问题一起旋转。Adam 的更新则
不是。仅靠缩放在网格上每一个步长都达不到容差。带动量的 Adam 确实收敛，但只在
网格的上端：它的最佳计数是 $\eta = 2$ 时的 $559$，几乎是重球
$296$ 的两倍，而在最小步长上它需要 $12{,}862$ 步——是
普通梯度下降的两倍。它的步长稳健性也消失了，计数
现在在网格上跨越二十倍以上的范围。

因此公平的裁决有两半。当坐标轴与主曲率方向对齐时，逐坐标缩放以一个数量级胜过
完全调好的重球，同时所需的先验知识少得多。当山谷被旋转时，对角
缩放的好处完全消失；剩下的收敛来自动量，而调好的重球把那件事做得快一倍。让
我们更仔细地考察这两半。

在对齐的山谷上，我们的尺度不变性命题预言两个
坐标跟随相同的迭代点，而刚性坐标收到一个
小一千倍的有效步。下面，我们打印仅缩放 Adam
（$\epsilon = 0$，$\eta = 0.1$）的迭代点与有效步长 $\eta/\sqrt{\hat{\mathbf{v}}_t}$。最后两行随后检验究竟是什么
控制迭代次数：把曲率比在五个
数量级上变化，并把起点移到离原点远一百倍。

```{.python .input #mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-2}
A, x = rotated(0.0)
step, state, eta, gap = adam(0.1, beta1=0.0, eps=0.0), {}, 0.1, 0.0
for t in range(1, 49):
    x = step(x, A @ x, t, state)
    gap = max(gap, abs(x[0] - x[1]))
    if t in (1, 10, 48):
        eff = eta / np.sqrt(state['v'] / (1 - 0.999**t))
        print(f't = {t:2d}: x = {x[0]:.3g}, {x[1]:.3g};  '
              f'eta/sqrt(v_hat) = {eff[0]:.3g}, {eff[1]:.3g}')
print(f'largest |x_1 - x_2| over the run: {gap:.1e}')
counts = [run(adam(0.1, beta1=0.0), np.diag([1.0, r]), np.ones(2))
          for r in (1.0, 1e3, 1e5)]
print('steps to f < 1e-8 at curvature ratios 1, 1e3, 1e5:', *counts)
print('steps from (100, 100) at ratio 1e3:',
      run(adam(0.1, beta1=0.0), A, 100 * np.ones(2)))
```

从第一步起，有效步长就处于精确的比
$1000{:}1$——仅从梯度幅度恢复出的真实曲率比，
从未形成海森矩阵。两个坐标全程在浮点
精度上一致，并且平坦坐标上的有效步从 $0.1$ 长到 $0.33$，因为 $\hat{v}_t$ 适应不断缩小的梯度。把曲率比从 $1$ 升到 $10^3$ 再到 $10^5$，步数
只从 $40$ 增到 $48$ 再到 $54$：条件性恶化十万倍
只多花十四步。然而把起点移远
一百倍，计数推到 $4{,}145$。迭代次数以 $\eta$ 为单位度量起始距离，并且几乎
感觉不到曲率。

为什么 $45^\circ$ 旋转对这一切是致命的？旋转后的矩阵对角元接近 $500$，其陡方向 $(-1, 1)/\sqrt{2}$
同等投影（project）到两条坐标轴上。因此每个坐标的梯度都被陡模态主导，两个坐标累积几乎
相同的尺度估计（在各次运行中，它们的 $\hat{v}$ 值一致到
百分之一以内）。因为逐坐标预条件子只给每个坐标分配
一个标量，它不能在同等缩小某个坐标梯度的平坦分量的情况下，单独缩小其陡分量。两个坐标尺度相等时，预条件子化为单位矩阵的一个标量
倍数。仅缩放的 Adam（$\beta_1 = 0$）因而退回
步长由陡模态支配的梯度下降，留下
平坦模态去爬行。$\beta_1 = 0.9$ 的 Adam 退回重球：它的
动量接近最优的 $0.88$，但其有效步
$\eta/\sqrt{\hat{v}_t}$ 由梯度历史而不是
曲率支配，使即便最佳网格点也比重球慢一倍。

没有动量时，旋转后的运行以振荡结束。随着陡
分量起初缩小，$\hat{\mathbf{v}}$ 下降，有效
步长增长，直到越过陡模态的稳定性极限 $2/h_{\max}$。在 $\eta = 0.2$——对齐
山谷的最优步长——损失在大约 $t = 1{,}700$ 降到约 $10^{-3}$，此时
陡模态开始振荡。那份稳定振荡把
梯度幅度锁在原处，驱使 $\hat{\mathbf{v}}_t \to \mathbf{g}_t^2$，
从而使更新坍缩为长度 $\eta\sqrt{2}$、横跨
山谷的符号步
$\eta\,\mathrm{sign}(\mathbf{g}_t)$。迭代点永远困在振幅
$\eta/\sqrt{2}$、损失 $f = 250\,\eta^2 = 10$ 的二周期（two-cycle）里（练习
:exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity` 在步长网格上核验
这一公式）。动量把这些
交替步平均掉，这就是为什么 $\beta_1 = 0.9$ 的运行最终达到
目标容差。:numref:`fig_mdl-opt-per-coordinate` 在一条浅到足以清楚画出的山谷上展示全部
三种行为。

![在同一起点上，对一条二维山谷的比较（$\kappa=20$；正文的运行用 $\kappa=10^3$，其等高线细到无法画出）。(a) 单一
步长接近稳定性极限的梯度下降，沿陡方向振荡，同时沿平坦方向爬行。(b) 逐坐标归一化（$\beta_1=0$ 的 Adam）使两个坐标以相同速度移动，并平滑地弯入最小值。(c) 把山谷与起点旋转 $45^\circ$，使坐标轴与曲率方向错位，留下迭代点沿谷底爬行（$40$ 步后 $f=0.19$，而 (b) 中为 $4\times10^{-7}$）。](../img/mdl-opt-per-coordinate.svg)
:label:`fig_mdl-opt-per-coordinate`

**逐坐标缩放消去病态条件，当且仅当
坐标轴与曲率的特征向量（eigenvector）对齐。** 缩放
用一个对角矩阵改变度量，而任何对角矩阵都不能捕获
沿混合坐标的方向的曲率。由
外积（outer product）$\mathbf{g}_\tau\mathbf{g}_\tau^\top$ 建成的满矩阵随
问题旋转并避开这一缺陷，但存储并求逆它对大型神经网络来说太贵。本节末尾的结构化预条件子针对权重矩阵处理这一限度，办法是使用
混合坐标的紧凑因子。

### Adam 的一个凸反例（A Convex Counterexample to Adam）
:label:`subsec_mdl-adam-counterexample`

RMSProp 与 Adam 遗忘过去的梯度，而 AdaGrad 无限期地记住它们。这种遗忘能否使即便一个简单的凸问题
也无法求解？:citet:`Reddi.Kale.Kumar.2019` 表明它可以，所用的是
一列一维周期的凸损失。

**命题（Adam 不必收敛）。** *设 $C > 2$，并考虑在 $x \in [-1, 1]$ 上、带周期损失的在线
优化*

$$
f_t(x) =
\begin{cases}
C\,x, & t \bmod 3 = 1, \\
-x, & \textrm{otherwise}.
\end{cases}
$$
:eqlabel:`eq_mdl-opt-reddi`

*运行不带偏差校正的 Adam，取 $\beta_1 = 0$、
$\beta_2 = 1/(1 + C^2)$、满足
$\eta < \sqrt{1 - \beta_2}$ 的步长 $\eta_t = \eta/\sqrt{t}$，并把每个迭代点投影回
$[-1, 1]$，从 $x_1 = 1$ 起步。那么对每个 $t$ 有 $x_t > 0$，并且
对每个 $k \ge 0$ 有 $x_{3k+1} = 1$。每个三步周期至少给遗憾加上
$2C - 4 > 0$，因此平均遗憾永不趋于零。*
:cite:`Reddi.Kale.Kumar.2019`

这里，到 $[-1, 1]$ 上的投影（projection）就是裁剪（clipping）
（:numref:`sec_mdl-constrained-optimization-duality` 一般地处理投影）。因为每个三步周期上的梯度之和为
$C - 2 > 0$，事后最佳不动点是 $x^\star = -1$。然而 Adam
在每个周期开始时回到 $x = +1$，即区间上最坏的点。每个周期至少使 Adam 付出 $C - 2$（它在第一步于 $x = 1$ 付出 $C$，并在另外两步各至少付出 $-1$），而
$x^\star = -1$ 付出 $-(C - 2)$，产生每周期至少
$2C - 4$ 的遗憾增量。证明按周期作归纳；练习
:exref:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand` 走过
关键一步，其中 $\eta < \sqrt{1 - \beta_2}$ 保证向下的一步
留在 $(0, 1]$ 内。这一失败也不是设置
$\beta_1 = 0$ 的人为产物：同一篇论文对每一对满足
$\beta_1 < \sqrt{\beta_2}$ 的固定值，都构造了一列在线凸序列和一个随机
凸问题，Adam 在其上不能收敛。

一旦 $v$ 安定进其稳定的周期循环，我们可以在 $C = 4$ 与
$\beta_2 = 1/17$ 的单个周期里直接看到这一机制。
跟随梯度 $+4, -1, -1$，二阶矩估计 $v$ 取
值 $15.12$、$1.83$ 与 $1.05$，因此 $\sqrt{v}$ 是 $3.89$、$1.35$ 与
$1.02$。由此产生的三个位移 $-\eta g_t/\sqrt{v_t}$ 是

$$
-1.03\,\eta, \qquad +0.74\,\eta, \qquad +0.98\,\eta,
$$

得到每周期朝 $+1$ 的净漂移 $+0.69\,\eta$。归一化
把稀有的大梯度 $+C$ 封顶为大约 $\eta$ 的移动——几乎不大于
大小为 $1$ 的梯度所产生的移动——并且 $v$ 在两步内忘掉 $C^2$ 尖峰。合在一起，两个 $-1$ 梯度因此把 $x$
向上推得比单个 $+C$ 梯度把它向下拉得更远。相比之下，
步长为 $\eta g_t/C$ 的普通随机梯度下降（SGD）移动 $-\eta$、$+0.25\,\eta$ 与
$+0.25\,\eta$，净 $-0.5\,\eta$ 朝向最优。与恒定步长 SGD 的噪声底（noise floor）（:numref:`sec_mdl-stochastic-gradient-methods`）不同，
Adam 的反向漂移并不随步长缩小而消失：它
在每一个步长上都指向 $+1$。

为修补这一缺陷，:citet:`Reddi.Kale.Kumar.2019` 提出 **AMSGrad**，
它把分母中的 $\mathbf{v}_t$ 换成未经校正平均的运行最大值
$\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$。有效步 $\eta_t/\sqrt{\tilde{v}_t}$ 于是
非增，因此大梯度永不被遗忘。在我们的周期
例子里，$\tilde{v}$ 全程钉在 $15.12$，把
三个位移改成 $-1.03\,\eta$、$+0.26\,\eta$ 与 $+0.26\,\eta$——净
$-0.51\,\eta$ 朝向最优。因此 Adam 应当收敛到 $+1$，
而 AMSGrad 与 SGD 收敛到 $-1$。下面的单元用相同的 $1/\sqrt{t}$ 衰减、从 $x = 0$（区间中点）起步检验全部三者，使 Adam 甚至没有被初始化在坏的端点上。

```{.python .input #adaptive-stochastic-methods-reddi}
def online(update, C=4.0, T=15000, alpha=0.5):
    """Projected iterates on the periodic losses; beta_1 = 0, no bias correction."""
    beta2 = 1 / (1 + C * C)
    x, v, vmax, xs = 0.0, 0.0, 0.0, []
    for t in range(1, T + 1):
        g = C if t % 3 == 1 else -1.0            # rare +C, frequent -1
        v = beta2 * v + (1 - beta2) * g * g
        vmax = max(vmax, v)                      # running maximum (AMSGrad)
        x = min(1.0, max(-1.0, x - alpha / np.sqrt(t) * update(g, v, vmax, C)))
        xs.append(x)
    return xs

updates = {'adam': lambda g, v, vmax, C: g / (np.sqrt(v) + 1e-8),
           'amsgrad': lambda g, v, vmax, C: g / (np.sqrt(vmax) + 1e-8),
           'sgd': lambda g, v, vmax, C: g / C}
print('x_t at t =        30      300     3000    15000   (x* = -1)')
for name, update in updates.items():
    xs = online(update)
    print(f'{name:9s}' + ''.join(f'{xs[t - 1]:9.3f}' for t in (30, 300, 3000, 15000)))
```

这里 `alpha` 扮演命题中 $\eta$ 的角色，并且
$\eta = 0.5 < \sqrt{16/17}$，因此步长假设成立。即便从
区间中点出发，Adam 仍径直走向 $+1$：从
$t \approx 300$ 起，它在每个周期回到 $+1$，并且从不跌到 $0.97$ 以下。与此同时，AMSGrad 与 SGD 稳步接近最优 $-1$，
并一致到两位小数。这一反例证明 Adam 缺少
一般的凸收敛保证，不过它应当被读作一个
存在性结果，而不是对典型深度学习（deep learning）问题上失败的预言。

## 解耦权重衰减（Decoupled Weight Decay）
:label:`subsec_mdl-decoupled-weight-decay`

### 耦合与解耦衰减（Coupled and Decoupled Decay）

几乎每一套现代训练配方都包含权重衰减，这迫使
自适应优化器做一个设计选择：衰减项是否应当穿过预条件子？在 SGD 下，这一区分并不存在。
把 $\ell_2$ 惩罚（penalty）$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 加进损失，
会在梯度上加上 $\lambda \mathbf{w}$，而由此得到的更新
$\mathbf{w}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{w}_t) = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\, \mathbf{g}_t$
同时是损失上的一步梯度，以及对
权重的均匀收缩（:numref:`sec_adamw`，那里用
$\mathbf{x}$ 表示权重）。然而在 Adam 内部，这两种机制
分道扬镳。把带惩罚的梯度送进 :eqref:`eq_mdl-opt-adam` 并
分离出衰减项（为清晰起见设 $\beta_1 = 0$，因此更新
是 $-\eta\,(\mathbf{g}_t + \lambda\mathbf{w}_t)/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$），
坐标 $i$ 的每步收缩变成

$$
\textrm{coupled ($\ell_2$ through Adam):}\quad
\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; w_{t,i}
\qquad \textrm{versus} \qquad
\textrm{decoupled:}\quad \eta\,\lambda\, w_{t,i} .
$$
:eqlabel:`eq_mdl-opt-adamw`

在耦合的 Adam 里，预条件子既除损失梯度也除
惩罚梯度，因此一个坐标的收缩速率与其梯度尺度成反比：梯度大的权重几乎不被衰减，
而安静的权重被重度衰减。**AdamW**
:cite:`Loshchilov.Hutter.2019` 把两项操作解耦，使只有
损失梯度穿过预条件子，而权重衰减直接作用在参数上：

$$
\mathbf{w}_{t+1} = (1 - \eta\lambda)\, \mathbf{w}_t - \eta\; \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.
$$
:eqlabel:`eq_mdl-opt-adamw-decoupled`

每个坐标现在每步按同一因子 $1 - \eta\lambda$ 收缩，
正如 SGD 那样，而矩平均只跟踪损失梯度。

:begin_tab:`pytorch`
`torch.optim.Adam(weight_decay=...)` 把 $\lambda\mathbf{w}$ 加到梯度上：
它实现耦合规则。`torch.optim.AdamW` 实现解耦
规则 :eqref:`eq_mdl-opt-adamw-decoupled`。
:end_tab:

:begin_tab:`mxnet`
`mx.optimizer.Adam(wd=...)` 把 $\lambda\mathbf{w}$ 加到梯度上：它
实现耦合规则。`mx.optimizer.AdamW` 在预条件子之外施加权重衰减。
:end_tab:

:begin_tab:`tensorflow`
在 Keras 里，`weight_decay` 是每个优化器的一个参数，并在预条件子之外施加到
权重上，因此
`keras.optimizers.Adam(weight_decay=...)` 与 `keras.optimizers.AdamW` 都
实现解耦规则。耦合规则需要把显式的
$\ell_2$ 惩罚加进损失。
:end_tab:

:begin_tab:`jax`
`optax.adam` 没有权重衰减参数；`optax.adamw` 实现
解耦规则。耦合规则需要损失里的显式惩罚，
或 `optax.chain(optax.add_decayed_weights(lam), optax.adam(eta))`，它
在 Adam 看到梯度之前把 $\lambda\mathbf{w}$ 加到梯度上。
:end_tab:

对 :eqref:`eq_mdl-opt-adamw` 最尖锐的检验，是一个损失
梯度为纯零均值噪声的权重，使权重衰减成为唯一的
系统漂移。若噪声的标准差（standard deviation）为 $\sigma$，则
$\sqrt{\hat{v}} \approx \sigma$，因此我们预期耦合 Adam 在 $T$ 步后把
权重收缩到大约 $e^{-\eta\lambda T/\sigma}$，而 AdamW
应当把每个权重收缩到 $(1 - \eta\lambda)^T$，无论 $\sigma$ 如何。
下面，我们用噪声尺度 $\sigma = 10$ 初始化 $10^4$ 个权重，并用 $\sigma = 0.1$ 初始化
$10^4$ 个，全部在 $w = 1$，对每种方法跑 $4{,}000$ 步，
取 $\eta = 10^{-3}$ 与 $\lambda = 0.1$，并把组均值与
这些预言相比较。

```{.python .input #adaptive-stochastic-methods-adamw}
sigma, eta, lam, T, n = np.array([[10.0], [0.1]]), 1e-3, 0.1, 4000, 10_000
rng = np.random.default_rng()

def decay(decoupled, beta1=0.9, beta2=0.999, eps=1e-8):
    """Mean of w over n weights per noise scale after T Adam steps from w = 1."""
    w, m, v = np.ones((2, n)), np.zeros((2, n)), np.zeros((2, n))
    for t in range(1, T + 1):
        g = sigma * rng.standard_normal((2, n))     # loss gradient: pure noise
        if decoupled:
            w = (1 - eta * lam) * w                 # decay outside the preconditioner
        else:
            g = g + lam * w                         # l2 penalty inside the gradient
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        w = w - eta * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + eps)
    return w.mean(axis=1)

print('per-step decay rates: coupled', eta * lam / sigma.ravel(), ' AdamW', eta * lam)
print('mean w, coupled:', decay(False).round(3),
      '  predictions exp(-eta lam T / sigma):', np.exp(-eta * lam * T / sigma.ravel()).round(3))
print('mean w, AdamW:  ', decay(True).round(3),
      '  prediction (1 - eta lam)^T:', round((1 - eta * lam)**T, 3))
```

单一的 $\lambda$ 值给两组耦合衰减速率
每步 $10^{-5}$ 与 $10^{-3}$——相差一百倍。嘈杂权重
如预言那样保留其初始幅度的 $0.96$，而安静
权重降到大约 $0.03$，略高于 $0.018$ 的估计。那
一点不足有一个直截了当的原因：在 $w = 1$ 附近，安静权重上的惩罚
梯度 $\lambda w = 0.1$ 与其噪声相当，并
抬高它自己的 $\hat{v}$，减慢其初始衰减。相比之下，在 AdamW 下
两组都正好停在 $0.67 = (1 - \eta\lambda)^{4000}$。对
AdamW，这一预言在期望意义下是精确的，因为归一化噪声
步的均值为零，并且乘法衰减在每一步都相同。

### 不动点（Fixed Points）

纯噪声实验没有驻点（stationary point），因为它的梯度
从不安定。然而在精确梯度下，优化器可以停下来，
并且在不动点处 $\lambda$ 呈现出一个令人意外地不同的含义。

**命题（耦合与解耦衰减的不动点）。** *设损失 $\ell$ 的
梯度 $\mathbf{g}(\mathbf{w}) = \nabla\ell(\mathbf{w})$
是精确的（无噪声），设 $\epsilon > 0$，并且若更新在矩估计
安定之后于 $\mathbf{w}$ 处消失，则称 $\mathbf{w}$ 为该更新的不动点。(a) 在 $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 上的 Adam 在
$\mathbf{w}$ 处有不动点，当且仅当
$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$，即与带惩罚损失上的 SGD 相同的
驻点。(b) AdamW 在 $\mathbf{w}$ 处有不动点，当且仅当对每个坐标 $i$，*

$$
\lambda\, w_i \bigl(|g_i| + \epsilon\bigr) = -g_i ,
\qquad g_i = \partial_i \ell(\mathbf{w}).
$$
:eqlabel:`eq_mdl-opt-adamw-fixed-point`

*因此 AdamW 的每一个不动点都严格位于盒子
$|w_i| < 1/\lambda$ 之内，并且当 $\epsilon \to 0$ 时条件化为一个
二分：要么 $g_i = 0$，要么 $|w_i| = 1/\lambda$ 且 $w_i$ 与 $g_i$ 符号相反。*

**证明。** 在不动点处，送进矩
平均的向量 $\mathbf{u}$ 是常数，因此 $\hat{\mathbf{m}}_t \to \mathbf{u}$ 且
$\hat{\mathbf{v}}_t \to \mathbf{u}^2$。(a) 对耦合 Adam，
$\mathbf{u} = \mathbf{g} + \lambda\mathbf{w}$，坐标 $i$ 的更新
趋近 $-\eta\, u_i/(|u_i| + \epsilon)$，它消失当且仅当
$u_i = 0$。(b) 对 AdamW，$\mathbf{u} = \mathbf{g}$，因此坐标 $i$ 的
更新趋近 $-\eta\lambda w_i - \eta\, g_i/(|g_i| + \epsilon)$；
令其为零并通乘 $(|g_i| + \epsilon)/\eta$
得到 :eqref:`eq_mdl-opt-adamw-fixed-point`。取绝对值给出
$|w_i| = |g_i|/\bigl(\lambda(|g_i| + \epsilon)\bigr) < 1/\lambda$。令
$\epsilon \to 0$ 把条件变成 $\lambda w_i |g_i| = -g_i$，它
恰好在 $g_i = 0$ 或 $\lambda w_i = -\mathrm{sign}(g_i)$ 时成立。
$\blacksquare$

这一命题刻画不动点；它并不断言存在一个
不动点，也不断言迭代点收敛到它。那个二分也并非仅仅是
极限上的好奇：由于 $1 - \lambda|w_i| = \epsilon/(|g_i| + \epsilon)$，
在 $\epsilon = 10^{-8}$ 时每个坐标要么落在盒子边界的一个份额
$\epsilon/|g_i|$ 之内，要么梯度具有 $\epsilon$ 的量级。

一个一维例子使对照具体化。考虑
$\ell(w) = \tfrac12 (w - 3)^2$，其无约束极小化点是 $w = 3$。
取 $\lambda = \tfrac14$，耦合 Adam 停在带惩罚的极小化点
$3/(1 + \lambda) = 2.4$，而 AdamW 停在 $3.0$：盒子 $|w| \le 4$
并不起约束作用，因此解耦衰减让极小化点不受触动。取
$\lambda = 1$，耦合 Adam 停在 $1.5$，而 AdamW 被钉在 $1.0$，
正好在盒子的边界上。

因此 $\lambda$ 的两种解读完全不同。在
训练的噪声主导体制里，AdamW 对所有坐标施加均匀的每步收缩，而耦合 Adam 按梯度尺度扭曲它。在
精确梯度不动点处，角色翻转：耦合 Adam 保留
权重上高斯先验（Gaussian prior）的最大后验（maximum a posteriori, MAP）解
（:numref:`sec_mdl-maximum_likelihood`），而 AdamW 把 $\lambda$ 变成
一个 $\ell_\infty$ 约束盒子的半径 $1/\lambda$
:cite:`Xie.Li.2024`。练习
:exref:`ex_mdl-adaptive-stochastic-methods-adamw-linf` 把这个盒子
直接联系到约束优化。

## 预热（Warmup）
:label:`subsec_mdl-schedules-warmup`

在第 $t = 1$ 步，Adam 偏差校正后的矩是
$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 与
$\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此更新就是
$\eta\,\mathrm{sign}(\mathbf{g}_1)$——每个坐标上大小为完整 $\eta$ 的一步。梯度为 $10^{-6}$ 的坐标与
梯度为 $10^3$ 的坐标移动得一样远，依据只是单个小批量。
**预热**在训练开头若干步把步长从接近零抬升
:cite:`Goyal.Dollar.Girshick.ea.2017`，使这些早期更新
保持很小。人们很容易把这种早期不稳定性归咎于预条件子
$\hat{\mathbf{v}}_t$，它在 $t = 1$ 只依据单个样本。一个简单
实验表明另有机制在起作用。

大小为 $\eta$ 的一步是否真的太大？对梯度
一致的坐标并非如此，其稳态步也是 $\eta$。然而对
梯度为纯噪声的坐标，它是浪费的运动。为
度量那份浪费运动有多大，我们在每一步从 $\mathcal{N}(0, 1)$ 抽取 $2 \times 10^4$ 个独立
梯度坐标，运行默认
Adam，并以 $\eta$ 为单位跟踪均方根更新。我们比较
四条曲线：标准 Adam；把 $\hat{\mathbf{v}}_t$ 换成
精确方差 $\sigma^2 = 1$ 的 Adam（完全消去预条件子估计误差）；去掉两项偏差校正的 Adam；以及在前 $20$ 步乘上
线性预热的 Adam。

```{.python .input #mdl-adaptive-stochastic-methods-warmup}
n, T, beta1, beta2, eps, T_w = 20_000, 3000, 0.9, 0.999, 1e-8, 20
m, v = np.zeros(n), np.zeros(n)
rms = {'Adam': [], 'exact variance': [], 'no bias correction': [],
       f'warmup over {T_w} steps': []}
for t in range(1, T + 1):
    g = rng.standard_normal(n)                      # pure noise, sigma = 1
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
    step = m_hat / (np.sqrt(v_hat) + eps)          # Adam's update / eta
    for r, u in zip(rms.values(), (step, m_hat, m / (np.sqrt(v) + eps),
                                   min(1.0, t / T_w) * step)):
        r.append(np.sqrt(np.mean(u**2)))
d2l.plot(np.arange(1, T + 1), list(rms.values()), 't', 'RMS update / eta',
         legend=list(rms), xscale='log')
ts = (1, 2, 3, 10, 20, 30, 100, 1000, 3000)
print(f'{"t:":24s}' + ''.join(f'{t:>6d}' for t in ts))
for name, r in rms.items():
    print(f'{name + ":":24s}' + ''.join(f'{r[t - 1]:6.2f}' for t in ts))
```

标准 Adam 以均方根更新 $1.00\,\eta$ 起步，到 $t = 10$ 降到
$0.33\,\eta$，并在大约五十步内安定在
$\sqrt{(1 - \beta_1)/(1 + \beta_1)}\,\eta = 0.23\,\eta$——独立单位噪声的指数移动平均的稳态
大小。因此在纯
噪声坐标上，Adam 的开头各步大约是其稳态大小的四倍，并且这一瞬态持续大约十
步。

该怪嘈杂的预条件子吗？第二条曲线说不。把
$\hat{\mathbf{v}}_t$ 换成精确方差，使均方根更新在每一步都保持不变到 $0.01$ 以内（$2 \times 10^4$
个坐标的采样噪声）。四倍膨胀来自*动量*平均，
它需要大约 $1/(1 - \beta_1) = 10$ 步来平均掉独立
噪声。预条件子在 $t = 1$ 实际做的，是把不同尺度的坐标拉齐，而当每个坐标
共用 $\sigma = 1$ 时这一效应被隐藏。

偏差校正要紧得多。没有它，开头更新跳到
$3.16\,\eta$——与 :numref:`fig_mdl-opt-bias-correction` 中的因子 $(1 - \beta_1)/\sqrt{1 - \beta_2}$ 相符——并且瞬态从十
步拉长到数百步：更新在 $t = 100$ 仍大约是 $0.75\,\eta$，在 $t = 1000$ 是
$0.29\,\eta$，因为未经校正的 $\mathbf{v}_t$ 在缓慢的 $1/(1 - \beta_2) = 1000$ 时间尺度上填满。未经校正的优化器
仅仅为了抵消自己的零初始化，就需要一千步预热。有
偏差校正时，仅仅 $20$ 步的线性抬升就驯服
剩下的部分，使预热曲线全程保持在 $0.26\,\eta$ 以下。

这解释了数十步的预热，而不是大规模训练里常用的数千步。更长的预热回应这一噪声模型里没有的第二种机制：曲率。步长只在最陡曲率方向所施加的上限 $2/\lambda_{\max}$ 之下才稳定
（:numref:`subsec_mdl-quadratic-model`）。紧接随机
初始化之后，那个曲率可以异常地大并且迅速漂移，因此
训练后期安全的步长起初可能不稳定。
:numref:`subsec_scheduler-warmup` 在真实神经网络上重访这两种机制，并直接测量开头的步长。

## 结构化预条件子（Structured Preconditioners）
:label:`subsec_mdl-preconditioning-ladder`

### 克罗内克因子（Kronecker Factors）

我们旋转后的山谷击败了每一个对角预条件子。本节所有
方法都共享预条件形式
$\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \mathbf{P}_t^{-1} \mathbf{g}_t$，
对正定矩阵 $\mathbf{P}_t$：梯度下降用
$\mathbf{P} = \mathbf{I}$，牛顿法用海森矩阵 $\nabla^2 f$，
Adam 用从过去梯度估计出的对角矩阵。满
曲率矩阵捕获沿任何方向的陡峭——无论是否与
轴对齐——但它大到无法存储。单个 $4096 \times 4096$
权重矩阵已经有 $1.7 \times 10^7$ 个参数；其满曲率
矩阵会包含 $2.8 \times 10^{14}$ 个元素，双精度（double precision）下大约需要两
拍字节（petabyte）。

使中间地带成为可能的，是神经网络参数被
组织成矩阵。考虑线性层（linear layer）
$\mathbf{y} = \mathbf{W}\mathbf{a}$，权重矩阵
$\mathbf{W} \in \mathbb{R}^{m \times n}$，输入 $\mathbf{a} \in \mathbb{R}^n$，
以及输出梯度
$\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$。
关于 $\mathbf{W}$ 的梯度是秩一（rank-one）外积
$\boldsymbol{\delta}\mathbf{a}^\top$。把 $\mathrm{vec}(\mathbf{V})$
写成把矩阵 $\mathbf{V}$ 的各列堆叠得到的向量，我们
有
$\mathrm{vec}(\boldsymbol{\delta}\mathbf{a}^\top) = \mathbf{a} \otimes \boldsymbol{\delta}$，
其中**克罗内克积（Kronecker product）** $\mathbf{B} \otimes \mathbf{D}$ 是分块
矩阵，其 $(i, j)$ 块是 $b_{ij}\mathbf{D}$。

这一层的外积曲率——费舍尔
信息矩阵（Fisher information matrix）$\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$（我们将在 :numref:`sec_mdl-maximum_likelihood` 研究它）中对应于 $\mathbf{W}$ 的那一块——因此是
$\mathbb{E}\bigl[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)\bigr]$。
**K-FAC**（克罗内克因子近似曲率，Kronecker-factored approximate curvature） :cite:`Martens.Grosse.2015` 用克罗内克积 $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ 近似这一期望，
其中 $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top]$
是 $n \times n$，而
$\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top]$
是 $m \times m$。若输入与输出
梯度统计独立，这一分解将是精确的；没有人指望它在
训练好的网络里成立，但这一近似被采用，因为它可以
便宜地求逆。

具体地，克罗内克积的逆直接作用在
未堆叠的梯度矩阵上。对对称可逆因子，

$$
\bigl(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\bigr)^{-1} \mathrm{vec}(\mathbf{V})
= \mathrm{vec}\bigl(\mathbf{S}_{\mathrm{out}}^{-1}\, \mathbf{V}\, \mathbf{S}_{\mathrm{in}}^{-1}\bigr).
$$
:eqlabel:`eq_mdl-opt-kronecker`

为核验这一恒等式，把乘积
$\mathbf{D}\mathbf{V}\mathbf{B}$ 的第 $j$ 列写成 $\sum_k b_{kj}\, \mathbf{D}\mathbf{v}_k$，
其中 $\mathbf{v}_k$ 是 $\mathbf{V}$ 的第 $k$ 列。堆叠这些列
产生分块乘积 $(\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$，
因此 $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$。
利用 $(\mathbf{B} \otimes \mathbf{D})^{-1} = \mathbf{B}^{-1} \otimes \mathbf{D}^{-1}$
以及因子的对称性，令
$\mathbf{B} = \mathbf{S}_{\mathrm{in}}^{-1}$ 与
$\mathbf{D} = \mathbf{S}_{\mathrm{out}}^{-1}$ 得到
:eqref:`eq_mdl-opt-kronecker`。这样，一个有
$(mn)^2$ 个元素的曲率矩阵，通过两个大小为 $n$ 与 $m$ 的适度求逆被求逆并施加。下面的单元比较我们 $4096 \times 4096$ 层的存储与运算次数。

```{.python .input #mdl-adaptive-stochastic-methods-kronecker-factors}
m = n = 4096
print(f'stored entries: full {(m * n)**2:.1e}, two factors {m**2 + n**2:.1e}')
print(f'flops to invert: full {(m * n)**3:.1e}, two factors {m**3 + n**3:.1e}')
```

分解把存储从 $2.8 \times 10^{14}$ 个元素降到
$3.4 \times 10^7$，并把求逆代价从 $4.7 \times 10^{21}$
次运算降到大约 $1.4 \times 10^{11}$。

### K-FAC、Shampoo 与 Muon（K-FAC, Shampoo and Muon）

克罗内克恒等式留下两个选择：对哪些矩阵做分解，
以及对它们施加什么指数。现代结构化优化器共享
双侧预条件形式
$\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-a}$，
作用在一层的梯度矩阵 $\mathbf{G}$ 上（黑体，以区别于
遗憾分析里的标量梯度界 $G$）。合在一起，它们
构成从 Adam 的对角缩放走向矩阵级
归一化的一条自然递进。

K-FAC 从层输入与
输出梯度的二阶矩构造其因子，指数 $a = 1$。它用
费舍尔信息矩阵近似预条件——即**自然梯度（natural gradient）** :cite:`Amari.1998`，
也就是以费舍尔矩阵为度量的 AdaGrad 度量观点。
对 softmax 交叉熵（cross-entropy）与平方损失，费舍尔矩阵（标签
从模型抽样）与高斯–牛顿矩阵（Gauss–Newton matrix）重合，后者是海森矩阵的一个半正定（positive semidefinite）近似，丢掉了涉及
网络二阶导数的项。对这些损失，K-FAC 因此
近似真正的曲率。

**Shampoo** :cite:`Gupta.Koren.Singer.2018` 则以 AdaGrad 的精神，直接从累积梯度矩阵构造其左、
右因子，令
$\mathbf{P}_{\mathrm{l}} = \sum_t \mathbf{G}_t\mathbf{G}_t^\top$ 与
$\mathbf{P}_{\mathrm{r}} = \sum_t \mathbf{G}_t^\top\mathbf{G}_t$，并取
$a = \tfrac14$。**Muon** :cite:`Jordan.Jin.Boza.ea.2024` 可以看作
无记忆（memoryless）的 Shampoo：只用当前矩阵
$\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$（假定方阵
且可逆），

$$
\bigl(\mathbf{G}\mathbf{G}^\top\bigr)^{-1/4}\, \mathbf{G}\, \bigl(\mathbf{G}^\top\mathbf{G}\bigr)^{-1/4}
= \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\, \boldsymbol{\Sigma}\, \boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top
= \mathbf{U}\mathbf{V}^\top ,
$$

这是 $\mathbf{G}$ 的极因子（polar factor）。它保留 $\mathbf{G}$ 的奇异向量（singular vector），同时把每个奇异值（singular value）设为 $1$。Adam
拉齐更新的各个坐标，Muon 则拉齐其奇异
方向——并且与逐坐标归一化不同，这一映射与行和列的正交（orthogonal）旋转可交换（练习
:exref:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`d）。作为
实用优化器的 Muon，把这一正交化施加到动量
矩阵上，在正文中讨论（:numref:`sec_muon`），而只用矩阵
乘法计算极因子的
牛顿–舒尔茨（Newton–Schulz）迭代则在
:numref:`subsec_mdl-orthogonalized-updates` 中分析。

这三种方法没有一种再现完整的牛顿法。Muon 不存储
二阶矩矩阵，每步只需要少数几次矩阵乘积，而 K-FAC 与 Shampoo 对其两个
因子求逆或取矩阵根，通常把那份代价摊到若干步上。此外，本节每一个
正面结果都假定曲率要么与
坐标轴对齐，要么与各层的克罗内克结构对齐。
因为深度神经网络的真实曲率既不是对角的也不是
固定的，解释这些自适应方法为何在
实践中表现得如此之好，仍然是一个活跃的开放问题。

## 小结

把每个坐标的更新除以它过去
梯度的均方根——连接 AdaGrad、RMSProp 与 Adam 的共同线索——在曲率与坐标轴对齐时消去
条件数。取
$\epsilon = 0$，Adam 的迭代点对逐坐标
重新缩放严格不变，使仅靠缩放就能在对齐山谷上以一个数量级胜过最优调好的重球
法。然而把山谷旋转
$45^\circ$，那项优势就消失：仅靠缩放从不
收敛，而带动量的 Adam 大约比重球多走一倍的步数。

遗忘过去的梯度引入进一步的微妙之处。在一列周期的
凸损失上，Adam 短暂的二阶矩记忆可以把它驱到
定义域的最坏点，这一失败由 AMSGrad 的运行最大值修补。
带权重衰减时，把 $\ell_2$ 惩罚穿过 Adam，会按梯度大小的倒数缩放每个
坐标的收缩，同时保留
MAP 不动点；AdamW 把衰减解耦，使每个坐标每步
均匀收缩，并在精确梯度不动点处把 $\lambda$ 变成
一个 $\ell_\infty$ 盒子的半径 $1/\lambda$。

最后，Adam 在纯噪声坐标上的开头更新大约是其稳态大小的四
倍，原因是动量平均
而不是预条件子，并且丢掉偏差校正会把它们
进一步放大数百步；更长的实用预热则针对早期
曲率。在对角缩放之外，诸如 K-FAC、Shampoo 与 Muon 这样的克罗内克因子
预条件子，用两个紧凑因子捕获权重矩阵内部的跨坐标
结构，其中 Muon
拉齐一层更新的奇异方向。

## 练习

1. **从度量观点看 AdaGrad（AdaGrad from the metric view）。** 练习
   :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b（:numref:`sec_mdl-gradient-based-optimization`）
   表明，在范数
   $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P} \mathbf{d}}$
   下的最速下降方向与 $-\mathbf{P}^{-1}\nabla f$ 成正比。
    1. 令 $\mathbf{P}_t = \mathrm{diag}\bigl(\sqrt{\mathbf{s}_t}\bigr) + \epsilon \mathbf{I}$，
       其中 $\mathbf{s}_t = \sum_{\tau \le t} \mathbf{g}_\tau^2$，并
       恢复 :eqref:`eq_mdl-opt-adagrad`。
    1. 把目标 $f$ 换成 $cf$，其中常数 $c > 0$，并令
       $\epsilon = 0$。AdaGrad 更新如何变化？若 $\mathbf{P}_t$ 由 $\mathbf{s}_t$ 而不是
       $\sqrt{\mathbf{s}_t}$ 建成，它又会如何
       变化？把二者与梯度下降以及
       牛顿法相比较。
    1. 设一个坐标的梯度是独立同分布（independent and identically distributed, i.i.d.）的，且
       $\mathbb{E}[g_{t,i}^2] = \sigma^2$。在两种选择下，该坐标的有效步
       随 $t$ 衰减得多快，并且它如何
       依赖 $\sigma$？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`

1. **集中的梯度与 AdaGrad 的界（Concentrated gradients and AdaGrad's bound）。** 在常数因子之内，
   带调好全局步长的投影在线梯度下降，在欧氏直径为 $D_2$ 的凸集上、当
   $\|\mathbf{g}_t\| \le G$ 时，有遗憾
   $D_2 G \sqrt{T}$
   （练习 :exref:`ex_mdl-adaptive-stochastic-methods-regret-ogd`）。
   对角 AdaGrad 有遗憾
   $D_\infty \sum_{i=1}^{d} \sqrt{\sum_{t=1}^{T} g_{t,i}^2}$，其中
   $D_\infty$ 是该集合在 $\ell_\infty$ 范数下的直径
   :cite:`Duchi.Hazan.Singer.2011`。取盒子 $[-1, 1]^d$ 与独热
   梯度：每一步，一个以概率 $p_i$ 独立抽出的坐标 $i$ 收到梯度 $+1$ 或 $-1$，所有其他
   坐标收到 $0$。
    1. 计算两个界。对 AdaGrad，用 Jensen 不等式给每个平方
       根的期望定界，并证明 AdaGrad
       界与梯度下降界之比至多为 $\sum_i \sqrt{p_i}/\sqrt{d}$。
    1. 对均匀的 $p_i$，以及对 Zipf 频率
       $p_i \propto i^{-\alpha}$，在 $d = 10^4$ 与 $\alpha \in \{1, 2, 3\}$ 下求这个比。
    1. 自然文本中的词频服从 $\alpha \approx 1$ 的 Zipf 定律，那里你的比大约是 $0.63$。词袋模型获得了 :numref:`subsec_mdl-per-coordinate` 中因子 $\sqrt{d}$ 的多少？哪种梯度质量分布会
       获得全部？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-concentrated-gradients`

1. **用手做 Reddi 例子（The Reddi example by hand）。** 取 $C = 4$、$\beta_1 = 0$、
   命题中的 $\beta_2 = 1/(1 + C^2) = 1/17$，并且没有偏差校正，如同
   `online`。
    1. 假定固定步长 $\eta$、迭代点在 $[-1, 1]$ 的内部，
       并且 $v_t$ 已安定进其周期模式。用 $v_a$ 表示 $+C$ 步之后 $v$ 的值，以闭式求解 $v_a$ 的三步递推，并导出正文中的周期值 $15.12$、$1.83$、$1.05$
       以及三个位移。计算 SGD 的三步
       $\eta g_t/C$。相对于 SGD，Adam 放大了哪些步，为什么？
    1. AMSGrad 把 $v_t$ 换成
       $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$。证明每当
       $\eta_t$ 非增时，其有效
       步 $\eta_t/\sqrt{\tilde{v}_t}$ 对 $t$ 非增。计算周期体制下它的三个位移，并证明净位移是 $-0.51\,\eta$。
    1. 命题对步长
       $\eta_t = \eta/\sqrt{t}$ 需要 $\eta < \sqrt{1 - \beta_2}$。说明这在何处被用到：从 $x = 1$ 开始一个周期，利用 $+C$ 梯度之后 $v \ge (1-\beta_2)C^2$，证明
       该周期的第一步落在 $(0, 1)$，因此
       投影不对它起作用。
   :exlabel:`ex_mdl-adaptive-stochastic-methods-reddi-by-hand`

1. **在线梯度下降的遗憾（Regret of online gradient descent）。** ● 投影在线梯度
   下降走出
   $\mathbf{x}_{t+1} = \Pi_{\mathcal{C}}(\mathbf{x}_t - \eta_t \mathbf{g}_t)$，
   其中 $\mathbf{g}_t = \nabla f_t(\mathbf{x}_t)$，$\Pi_{\mathcal{C}}$
   是到直径为 $D$ 的闭凸集 $\mathcal{C}$ 上的欧氏投影，$\|\mathbf{g}_t\| \le G$，并且步长 $\eta_t$
   非增 :cite:`Zinkevich.2003`。
    1. 证明遗憾满足

       $$\sum_{t=1}^{T} f_t(\mathbf{x}_t) - \min_{\mathbf{x} \in \mathcal{C}} \sum_{t=1}^{T} f_t(\mathbf{x}) \;\le\; \frac{D^2}{2\eta_T} + \frac{G^2}{2} \sum_{t=1}^{T} \eta_t.$$

       从 $f_t(\mathbf{x}_t) - f_t(\mathbf{x}) \le \mathbf{g}_t^\top(\mathbf{x}_t - \mathbf{x})$
       出发，并利用投影不会增大到 $\mathcal{C}$ 中点的距离。
    1. 证明 $\eta_t = D/(G\sqrt{t})$ 给出至多
       $\tfrac32 DG\sqrt{T}$ 的遗憾，并且对 $\eta_t = c/t$，该界对每个 $c > 0$ 都随 $T$ 线性增长。
    1. 把这两个界与练习
       :exref:`ex_mdl-adaptive-stochastic-methods-adagrad-metric-view`c 的衰减速率合在一起，
       解释为什么 AdaGrad 除以 $\sqrt{\mathbf{s}_t}$ 而不是
       除以 $\mathbf{s}_t$。
   :exlabel:`ex_mdl-adaptive-stochastic-methods-regret-ogd`

1. [code] **旋转敏感性（Rotation sensitivity）。** ● 使用 `#adaptive-stochastic-methods-adam-vs-gd` 单元的 `rotated`、`run` 与更新
   工厂。
    1. 证明梯度下降与重球在
       $\mathbf{A}_\theta$ 上从 $\mathbf{R}_\theta(1, 1)^\top$ 出发的迭代点，是它们在对齐山谷上迭代点的
       $\mathbf{R}_\theta$ 倍，因此
       它们的步数不依赖 $\theta$。
    1. 对 $\theta = \pi/4$ 下的 $\beta_1 = 0$，打印表中网格每个 $\eta$ 在 $40{,}000$
       步之后的 $f$，并与正文的值 $250\,\eta^2$ 相比较。Adam 的哪个分量提供了它相对梯度下降所剩优势中仍存的那一部分？
    1. 打印 $\theta = \pi/16$ 时 Adam 的逐坐标有效步。
       为什么即便这一小旋转也去掉了 Adam 在对齐山谷上建立的步长比的大部分？
    1. 练习
       :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms`（:numref:`sec_mdl-gradient-based-optimization`）
       把
       $-\mathrm{sign}(\mathbf{g})$ 识别为 $\ell_\infty$ 范数下的最速方向，并把 $-\mathbf{U}\mathbf{V}^\top$ 识别为谱范数（spectral norm）下的最速
       方向，其中
       $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$。证明
       $\beta_1 = \beta_2 = 0$ 且 $\epsilon = 0$ 的 Adam 沿
       $-\mathrm{sign}(\mathbf{g}_t)$ 迈步。然后令 $\mathbf{Q}_1$ 与
       $\mathbf{Q}_2$ 正交，证明映射
       $\mathbf{G} \mapsto \mathbf{U}\mathbf{V}^\top$ 与
       $\mathbf{G} \mapsto \mathbf{Q}_1 \mathbf{G} \mathbf{Q}_2$ 可交换，并给出一个
       $2 \times 2$ 例子，其中符号映射并不如此。这对 Muon 相对 Adam 的旋转敏感性暗示了什么？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-rotation-sensitivity`

1. [extended] **AdamW 的隐式 $\ell_\infty$ 约束（AdamW's implicit $\ell_\infty$ constraint）。** ●● :numref:`subsec_mdl-decoupled-weight-decay` 的
   命题发现 AdamW 的
   不动点位于盒子 $|w_i| < 1/\lambda$ 内，并且当
   $\epsilon \to 0$ 时，在梯度不消失处位于其边界上。
   :citet:`Xie.Li.2024` 证明，若全批量（full-batch）AdamW 在
   $\beta_1 \le \beta_2$ 以及和发散的非增步长调度下收敛，其极限是
   $\min_{\mathbf{w}} \ell(\mathbf{w})$ 在
   $\|\mathbf{w}\|_\infty \le 1/\lambda$ 约束下的一个 KKT 点。
    1. 一个可行的 $\mathbf{w}$ 是该问题的 KKT 点
       （:numref:`sec_mdl-constrained-optimization-duality` 一般地导出这些
       条件），当每个
       坐标满足：若
       $|w_i| < 1/\lambda$ 则 $\partial_i \ell(\mathbf{w}) = 0$，并且若
       $|w_i| = 1/\lambda$ 则 $w_i\, \partial_i \ell(\mathbf{w}) \le 0$。证明在这样一个
       点上，没有任何可行方向使 $\ell$ 一阶下降。
    1. 在 AdamW
       条件 :eqref:`eq_mdl-opt-adamw-fixed-point` 中令 $\epsilon = 0$，即定理的设定。证明
       $\partial_i \ell \ne 0$ 的坐标满足 KKT 条件。为什么仅凭该条件不能对梯度消失的坐标证明 $|w_i| \le 1/\lambda$？
    1. 生成线性可分（linearly separable）的逻辑回归（logistic regression）数据，取 $n = 100$、
       $d = 5$、标准正态特征（feature），以及标签
       $y_i = \mathrm{sign}(\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}})$，
       使未正则化损失没有有限极小化点。运行
       全批量 AdamW，取 $\epsilon = 10^{-16}$，跑 $5 \times 10^4$
       步，$\eta$ 按余弦调度（cosine schedule）从 $10^{-2}$ 衰减到 $0$，并对 $\lambda \in \{0.05, 0.1, 0.2\}$。把结果
       与由投影梯度下降（projected gradient descent）算出的盒子约束问题的解相比较——这里投影梯度下降在每一步梯度之后把每个坐标裁剪到
       $[-1/\lambda, 1/\lambda]$——并与在
       $\ell + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 上的 Adam 相比较。
    1. 用大小为 $10$ 与 $50$ 的小批量梯度重复 AdamW 运行。
       迭代点相对盒子停在何处，为什么？
    1. 根据这些结果，$\lambda$ 在 AdamW 中控制什么，并且
       这与 :numref:`sec_mdl-maximum_likelihood` 中对 $\lambda$ 的高斯先验解读有何不同？
   :exlabel:`ex_mdl-adaptive-stochastic-methods-adamw-linf`

1. **克罗内克恒等式及其代价（The Kronecker identity and its cost）。** 对
   $\mathrm{vec}$ 使用按列堆叠。
    1. 通过写出乘积的第 $j$ 列，证明 $\mathrm{vec}(\mathbf{D}\mathbf{V}\mathbf{B}) = (\mathbf{B}^\top \otimes \mathbf{D})\,\mathrm{vec}(\mathbf{V})$，并证明
       $(\mathbf{B} \otimes \mathbf{D})(\mathbf{B}' \otimes \mathbf{D}') = (\mathbf{B}\mathbf{B}') \otimes (\mathbf{D}\mathbf{D}')$。
    1. 对对称可逆
       因子推出 :eqref:`eq_mdl-opt-kronecker`。对非
       对称因子，哪一个公式取代它？对按行堆叠呢？
    1. 对 $m \times n$ 层，计数求逆满
       $mn \times mn$ 矩阵并施加它所需的运算，对照求逆两个
       因子并按 :eqref:`eq_mdl-opt-kronecker` 施加它们
       （$O(m^3 + n^3 + mn(m + n))$）。在 $m = n = 4096$
       以及 $m = 4096$、$n = 16384$ 处求这两个计数。
    1. 对单个梯度 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，
       令 $\mathbf{P}_{\mathrm{l}} = \mathbf{G}\mathbf{G}^\top$ 与
       $\mathbf{P}_{\mathrm{r}} = \mathbf{G}^\top\mathbf{G}$。证明
       Shampoo 步 $\mathbf{P}_{\mathrm{l}}^{-1/4}\mathbf{G}\,\mathbf{P}_{\mathrm{r}}^{-1/4}$
       等于 $\mathbf{U}\mathbf{V}^\top$。当 $\mathbf{G}$ 不是方阵时，逆四次根必须意味着什么，并且结果保留哪些奇异向量？

[讨论](https://d2l.discourse.group/t/36829)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.5]{.kicker}

自适应方法（Adaptive Methods）<br>**AdaGrad · RMSProp · Adam 与偏差校正 · 尺度不变性 · 旋转敏感性 · AdamW · 预热 · K-FAC 与 Muon**
:::
:::

::: {.slide title="为什么一个全局学习率（learning rate）会卡住网络（Why One Global Learning Rate Bottlenecks Networks）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
现代神经网络有 $10^7$ 到 $10^{11}$ 个参数，其曲率在各层与各坐标之间相差若干个数量级。在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上，从 $(1, 1)$ 到 $f(\mathbf{x}) < 10^{-8}$：

- **最优单步梯度下降（$\eta = 2/1001$）：** $6{,}160$ 步。
- **调好的重球动量：** $296$ 步。
- **逐坐标均方根缩放（对齐）：** **$22$ 步**，并且把 $\kappa$ 从 $10^3$ 增到 $10^5$ 只再加 $6$ 步。
- **旋转 $45^\circ$：** 仅靠缩放**从不**达到 $10^{-8}$。
:::

::: {.col .fig}
@fig:mdl-opt-per-coordinate
:::
:::
:::

::: {.slide title="理想对角预条件与梯度代理（Ideal Diagonal Preconditioning vs. Gradient Proxies）"}
[逐坐标缩放]{.kicker}

::: {.cols .vc}
::: {.col}
在对角碗 $f(\mathbf{x}) = \tfrac12\sum_i h_i x_i^2$ 上，每个坐标按 $x_{t+1,i} = (1 - \eta_i h_i)x_{t,i}$ 更新：

- **对角牛顿理想：** 选择 $\eta_i = 1/h_i$ 一步到达零，并消去 $\kappa = h_{\max}/h_{\min}$。
- **未知且带噪声的曲率：** 在深度学习里，$h_i$ 未知，并被小批量噪声掩盖。
- **梯度均方根代理：** 因为 $|g_i| = h_i|x_i|$，把每一步除以过去梯度的运行均方根 $\sqrt{v_{t,i}}$，会自动给更陡的轴分配更小的步。
:::

::: {.col .fig .big}
@fig:ch35-opt-diagonal-precond-proxy
:::
:::
:::

::: {.slide title="AdaGrad：累积的逐坐标归一化（AdaGrad: Cumulative Per-Coordinate Normalization）"}
[AdaGrad]{.kicker}

::: {.cols .vc}
::: {.col}
**AdaGrad** 逐元素累积平方梯度之和 $\mathbf{s}_t$，并把每一步除以 $\sqrt{s_{t,i}}$：

$$\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t \odot \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\,\mathbf{g}_t$$

- **稀有对常见特征：** $10^4$ 步之后，繁忙特征（$g_{t,1} = \pm 1$）收到步 $\eta/100$，而只触发一次的稀有词元（token）嵌入（embedding）收到完整的一步 $\eta$。
- **对角度量：** 在 $\mathbf{P}_t = \mathrm{diag}(\sqrt{\mathbf{s}_t})$ 下的最速下降。
:::

::: {.col .fig}
@fig:ch35-opt-adagrad-rare-frequent
:::
:::
:::

::: {.slide title="在线凸遗憾与 AdaGrad 的内建衰减（Online Convex Regret and AdaGrad's Built-In Decay）"}
[AdaGrad]{.kicker}

AdaGrad 是为**在线凸优化**设计的，极小化累积遗憾 $\sum_{t=1}^T f_t(\mathbf{x}_t) - \min_{\mathbf{x}} \sum_{t=1}^T f_t(\mathbf{x})$：

- **坐标自适应遗憾界：** 在 $\ell_\infty$ 直径为 $D_\infty$ 的盒子上（$D_2 = \sqrt{d}\,D_\infty$），在线梯度下降达到遗憾 $O(D_2 G\sqrt{T})$，而 AdaGrad 达到：
  $$\text{Regret}_T(\text{AdaGrad}) = O\!\left(D_\infty \sum_{i=1}^d \sqrt{\sum_{t=1}^T g_{t,i}^2}\right)$$
  当梯度质量集中在一小部分坐标上时（例如 Zipf 词频），AdaGrad 的界最多小 $\sqrt{d}$。
- **为什么 AdaGrad 在深度网络上停滞：** 在方差为 $\sigma^2$ 的持续小批量噪声下，累积和线性增长（$s_{t,i} \approx \sigma^2 t$），迫使有效步长 $\eta/(\sigma\sqrt{t})$ 不停衰减到零，即便优化器离最小值还很远。
:::

::: {.slide title="RMSProp：平方的指数移动平均（RMSProp: Exponential Moving Average of Squares）"}
[RMSProp]{.kicker}

::: {.cols .vc}
::: {.col}
**RMSProp** 用平方梯度的指数移动平均（EMA）替换 AdaGrad 的全程之和：

$$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t} + \epsilon}\,\mathbf{g}_t$$

- **有限记忆窗口：** 过去的平方梯度每 $k_{1/2} = \frac{\log 2}{1 - \beta_2}$ 步权重减半（$\beta_2 = 0.9$ 时 $\approx 7$ 步，$\beta_2 = 0.999$ 时 $\approx 693$ 步）。
- **不会消失的步：** 在平稳噪声下，有效步长保持远离零，并跟踪变化的曲率。
:::

::: {.col .fig}
@fig:ch35-opt-rmsprop-ema-window
:::
:::
:::

::: {.slide title="Adam：把动量与均方根归一化合在一起（Adam: Combining Momentum with RMS Normalization）"}
[Adam]{.kicker}

::: {.cols .vc}
::: {.col}
**Adam** 把 RMSProp 的二阶矩指数移动平均 $\mathbf{v}_t$ 与一阶矩动量指数移动平均 $\mathbf{m}_t$ 配对，并对二者都校正零初始化：

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

- **标准默认值：** $\beta_1 = 0.9$（半衰期（half-life）$\approx 7$ 步），$\beta_2 = 0.999$（半衰期 $\approx 693$ 步），$\epsilon = 10^{-8}$。
- **双重作用：** $\hat{\mathbf{m}}_t$ 在按 $\sqrt{\hat{\mathbf{v}}_t}$ 重新缩放之前，先平均掉高频振荡。
:::

::: {.col .fig}
@fig:ch35-opt-adam-dual-moment-flow
:::
:::
:::

::: {.slide title="为什么零初始化要求偏差校正（Why Zero Initialization Demands Bias Correction）"}
[Adam]{.kicker}

::: {.cols .vc}
::: {.col}
若平方梯度尺度是平稳的（$\mathbb{E}[\mathbf{g}_\tau^2] = \overline{\mathbf{g}^2}$），对几何级数求和给出：

$$\mathbb{E}[\mathbf{v}_t] = (1 - \beta_2)\,\overline{\mathbf{g}^2}\sum_{\tau=1}^t \beta_2^{t-\tau} = \big(1 - \beta_2^t\big)\,\overline{\mathbf{g}^2}$$

- 在 $\beta_2 = 0.999$ 时，$\mathbf{v}_{10}$ 只持有 $\overline{\mathbf{g}^2}$ 的 $1\%$，而 $\mathbf{v}_{1000}$ 只持有 $63\%$。
- **没有校正时的步长膨胀：** 丢掉两项校正，会把更新乘上 $\frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}}$，从 $3.16\times$（$t=1$）起步，并在 **$6.6\times$**（$t=12$）达到峰值，因为 $\mathbf{m}_t$ 比 $\mathbf{v}_t$ 填满快 $100\times$。
:::

::: {.col .fig}
@fig:mdl-opt-bias-correction
:::
:::
:::

::: {.slide title="Adam 的精确坐标尺度不变性（Exact Coordinate Scale Invariance of Adam）"}
[尺度不变性]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\epsilon = 0$ 且 $\nabla\tilde{f}(\mathbf{x}) = \mathrm{diag}(c_1, \ldots, c_d)\nabla f(\mathbf{x})$（$c_i > 0$）时，指数移动平均的线性给出 $\tilde{m}_{t,i} = c_i m_{t,i}$ 与 $\tilde{v}_{t,i} = c_i^2 v_{t,i}$：

$$\frac{\hat{\tilde{m}}_{t,i}}{\sqrt{\hat{\tilde{v}}_{t,i}}} = \frac{c_i\,\hat{m}_{t,i}}{\sqrt{c_i^2\,\hat{v}_{t,i}}} = \frac{\hat{m}_{t,i}}{\sqrt{\hat{v}_{t,i}}}$$

- **相同轨迹：** 从 $(1, 1)$ 出发，Adam 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上跟随与在圆球 $\tfrac12(x_1^2 + x_2^2)$ 上完全相同的路径 $x_{t,1} = x_{t,2}$。
:::

::: {.col .fig}
@fig:ch35-opt-adam-scale-invariance
:::
:::
:::

::: {.slide title="尺度不变性的后果与限度（Consequences and Limits of Scale Invariance）"}
[尺度不变性]{.kicker}

把尺度不变性定理用到 $f(\mathbf{x}) = \tfrac12\sum_{i=1}^d h_i x_i^2$，既解释 Adam 在对齐山谷上的力量，也解释其结构边界：

- **每一条对齐山谷都是圆碗：** 因为 $\nabla f(\mathbf{x}) = \mathrm{diag}(h)\,\mathbf{x}$ 是各向同性（isotropic）球 $\tfrac12\|\mathbf{x}\|^2$ 的梯度再按 $c_i = h_i$ 重新缩放，从 $(1, 1)$ 出发，Adam 在 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上跟随与 Adam 在 $\tfrac12(x_1^2 + x_2^2)$ 上*完全相同的轨迹* $x_{t,1} = x_{t,2}$。
- **距离取代曲率：** 因为早期各步无论 $h_i$ 如何都把每个坐标移动大约 $\pm\eta$，迭代次数随初始距离 $\|\mathbf{x}_0\|_\infty / \eta$ 缩放，而不是随 $\kappa = h_{\max}/h_{\min}$。
- **不变性的三条边界：**
  1. 一旦 $|g_{t,i}| \lesssim \epsilon$，$\epsilon > 0$ 就打破不变性。
  2. Adam 一般*不是*符号下降：它只在 $t=1$、当 $\beta_1 = \beta_2 = 0$，或当 $|g_{t,i}|$ 在 $\hat{v}_t$ 的记忆期内恒定时，化为 $-\eta\,\mathrm{sign}(\mathbf{g}_t)$。
  3. 不变性只对*对角*坐标重新缩放成立，在正交旋转下失效。
:::

::: {.slide title="公平基准：对齐对 45° 旋转山谷（Fair Benchmark: Aligned vs. 45° Rotated Valley）"}
[旋转敏感性]{.kicker}

我们在对齐山谷与旋转 $\theta = 45^\circ$ 的山谷上，把最优调好的梯度下降与重球（被告知精确特征值（eigenvalue）$\mu = 1, L = 1000$）对照 Adam 的 $7$ 点学习率（learning rate）扫描（$\beta_1 = 0$ 仅缩放对 $\beta_1 = 0.9$）：

@!mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-1
:::

::: {.slide title="拆解基准：稳健性对旋转（Dissecting the Benchmark: Robustness vs. Rotation）"}
[旋转敏感性]{.kicker}

::: {.cols .vc}
::: {.col}
- **对齐（$\theta = 0^\circ$）：** 仅缩放 Adam（$\beta_1 = 0$）在 **$22$ 步**内完成，默认 Adam（$\beta_1 = 0.9$）在 $\eta$ 的 $100\times$ 范围内于 $165$–$205$ 步完成。
- **旋转（$\theta = 45^\circ$）：** 梯度下降（$6{,}160$ 步）与重球（$296$ 步）是旋转不变的，而仅缩放 Adam 锁进一个二周期，默认 Adam 放慢到 $559$–$12{,}862$ 步。
- **为什么 $45^\circ$ 打破对角缩放：** 陡模态 $(-1, 1)/\sqrt{2}$ 同等投影到两条轴上，使 $\hat{v}_{t,1} \approx \hat{v}_{t,2}$，对角预条件子坍缩为一个标量。
:::

::: {.col .fig .big}
@fig:ch35-opt-rotated-valley-failure
:::
:::
:::

::: {.slide title="跨曲率比的有效步长（Effective Step Sizes Across Curvature Ratios）"}
[旋转敏感性]{.kicker}

在对齐山谷上（$\beta_1 = 0, \eta = 0.1, \epsilon = 0$），Adam 在第 $1$ 步仅从梯度幅度发现 $1000{:}1$ 的曲率比：

@!mdl-adaptive-stochastic-methods-the-running-example-aligned-and-rotated-2

- 把 $\kappa$ 增大 $10^5\times$（$1$ $\to$ $10^3$ $\to$ $10^5$）只再加 $14$ 步（$40$ $\to$ $48$ $\to$ $54$），而把 $\mathbf{x}_0$ 移远 $100\times$（$1$ $\to$ $100$）把步数乘上 $\approx 86\times$（$48$ $\to$ $4{,}145$）。
:::

::: {.slide title="Reddi 的凸反例：Adam 何时发散（Reddi's Convex Counterexample: When Adam Diverges）"}
[收敛限度]{.kicker}

::: {.cols .vc}
::: {.col}
在 $x \in [-1, 1]$ 上，考虑 $3$ 周期凸损失 $(+4x, -x, -x)$，其斜率在每个周期上之和为 $+2$，唯一最优为 $x^\star = -1$：

- **短指数移动平均记忆（$\beta_2 = 1/17, \beta_1 = 0$）：** 跨 $(+4, -1, -1)$，$\sqrt{v_t}$ 安定到 $(3.89, 1.35, 1.02)$，产生归一化步 $-1.03\eta, +0.74\eta, +0.98\eta$（净漂移 **$+0.69\eta > 0$** 朝向最坏点 $x = +1$）。
- **AMSGrad 修补：** 使用运行最大值 $\tilde{v}_t = \max(\tilde{v}_{t-1}, v_t)$ 把 $\sqrt{\tilde{v}_t} = 3.89$ 钉住，恢复净漂移 $-0.51\eta$ 到 $x^\star = -1$。
:::

::: {.col .fig .big}
@fig:ch35-opt-reddi-cycle-drift
:::
:::
:::

::: {.slide title="AMSGrad 经由运行最大值恢复收敛（AMSGrad Restores Convergence via Running Maxima）"}
[收敛限度]{.kicker}

**AMSGrad** 通过把分母中的 $\mathbf{v}_t$ 换成其运行最大值 $\tilde{\mathbf{v}}_t = \max(\tilde{\mathbf{v}}_{t-1}, \mathbf{v}_t)$，修补 Reddi 反例，保证有效步 $\eta_t / \sqrt{\tilde{\mathbf{v}}_t}$ 非增：

@!adaptive-stochastic-methods-reddi

- 当 $\tilde{v}_t$ 钉在 $15.12$ 时，三步变成 $-1.03\eta, +0.26\eta, +0.26\eta$（净漂移 $-0.51\eta$ 朝向 $x^\star = -1$），与 SGD 相符，而标准 Adam 锁在 $x = +1$。
:::

::: {.slide title="自适应方法中的权重衰减：耦合对 AdamW（Weight Decay in Adaptive Methods: Coupled vs. AdamW）"}
[解耦权重衰减]{.kicker}

在普通 SGD 里，把 $\ell_2$ 惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 加进损失（$\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{w}_t$），等同于每一步把权重乘以 $(1 - \eta\lambda)$。在 Adam 里，把 $\lambda\mathbf{w}_t$ 穿过预条件子 $\sqrt{\hat{\mathbf{v}}_t}$，会把衰减耦合到梯度尺度：

$$\text{Coupled ($\ell_2$ inside Adam):}\quad \Delta w_{t,i}^{\mathrm{decay}} = -\frac{\eta\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\,w_{t,i} \qquad \text{vs.} \qquad \text{Decoupled (AdamW):}\quad \Delta w_{t,i}^{\mathrm{decay}} = -\eta\lambda\,w_{t,i}$$

- **耦合 $\ell_2$ 衰减的缺陷：** 历史梯度大的坐标（$\sqrt{\hat{v}_{t,i}} \gg 1$）几乎收不到权重衰减，而安静坐标（$\sqrt{\hat{v}_{t,i}} \ll 1$）被猛烈收缩。
- **AdamW 更新（Loshchilov 与 Hutter，2019）：**
  $$\mathbf{w}_{t+1} = (1 - \eta\lambda)\,\mathbf{w}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$
  只有数据损失梯度进入 $\mathbf{m}_t$ 与 $\mathbf{v}_t$，而乘法收缩 $(1 - \eta\lambda)$ 均匀作用在所有参数上。
:::

::: {.slide title="耦合衰减如何在噪声下扭曲收缩（How Coupled Decay Distorts Shrinkage Under Noise）"}
[解耦权重衰减]{.kicker}

模拟两组各 $10^4$ 个权重，初始化在 $w_0 = 1$，在尺度 $\sigma_1 = 10$ 与 $\sigma_2 = 0.1$ 下接收纯零均值高斯梯度噪声，共 $T = 4{,}000$ 步（$\eta = 10^{-3}, \lambda = 0.1$）：

@!adaptive-stochastic-methods-adamw

- 耦合 Adam 使安静权重衰减快 $100\times$（每步 $10^{-3}$ 对 $10^{-5}$，结束时大约 $0.03$ 对 $0.96$），而 AdamW 把两组均匀收缩到 $(1 - \eta\lambda)^T \approx \exp(-0.4) \approx 0.670$。
:::

::: {.slide title="精确梯度不动点：MAP 对 ℓ∞ 盒子（Exact-Gradient Fixed Points: MAP vs. ℓ∞ Box）"}
[解耦权重衰减]{.kicker}

::: {.cols .vc}
::: {.col}
当精确梯度安定时（$\hat{\mathbf{m}}_t \to \mathbf{u}, \hat{\mathbf{v}}_t \to \mathbf{u}^2$），耦合 Adam 与 AdamW 收敛到不同的驻点：

$$\lambda\,w_i\big(|g_i| + \epsilon\big) = -g_i \implies |w_i| = \frac{|g_i|}{\lambda(|g_i| + \epsilon)} < \frac{1}{\lambda}$$

- **耦合 Adam：** 消失当且仅当 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$（高斯 MAP）。
- **解耦 AdamW（$\epsilon \to 0$）：** 施加隐式 $\ell_\infty$ 盒子约束 $\min_{\|\mathbf{w}\|_\infty \le 1/\lambda} \ell(\mathbf{w})$ 的 KKT 条件。
:::

::: {.col .fig}
@fig:ch35-opt-adamw-linf-box
:::
:::
:::

::: {.slide title="开头各步与学习率预热的解剖（Anatomy of Opening Steps and Learning-Rate Warmup）"}
[预热动力学]{.kicker}

在第 $t = 1$ 步，偏差校正给出 $\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 与 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此 Adam 的第一次更新是每个坐标上的完整符号步：

$$\mathbf{x}_2 = \mathbf{x}_1 - \eta\,\frac{\mathbf{g}_1}{|\mathbf{g}_1| + \epsilon} \approx \mathbf{x}_1 - \eta\,\mathrm{sign}(\mathbf{g}_1)$$

- **为什么纯噪声坐标在 $t = 1$ 跳出 $4\times$ 更远：** 在梯度为独立零均值噪声 $g_t \sim \mathcal{N}(0, \sigma^2)$ 的坐标上，$t = 1$ 的步有均方根幅度 $1.00\,\eta$。
- **动量指数移动平均的稳态方差：** 一旦 $\mathbf{m}_t = (1 - \beta_1)\sum_{\tau \le t}\beta_1^{t-\tau}g_\tau$ 平均了 $\sim \frac{1}{1-\beta_1} = 10$ 个独立样本，其方差降到 $\frac{1 - \beta_1}{1 + \beta_1}\sigma^2$，因此稳态均方根更新只有：
  $$\text{RMS}\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\right) \to \sqrt{\frac{1 - \beta_1}{1 + \beta_1}} = \sqrt{\frac{0.1}{1.9}} \approx 0.23$$</
:::

::: {.slide title="分解早期不稳定性：动量对偏差（Decomposing Early Instability: Momentum vs. Bias）"}
[预热动力学]{.kicker}

在 $20{,}000$ 个独立噪声坐标上跟踪均方根更新（以 $\eta$ 为单位），把动量窗口、偏差校正与线性预热的角色分开：

@!mdl-adaptive-stochastic-methods-warmup
:::

::: {.slide title="分解早期不稳定性：动量对偏差（续）（Decomposing Early Instability: Momentum vs. Bias (cont.)）"}
[预热动力学]{.kicker}

- 把 $\hat{\mathbf{v}}_t$ 换成精确方差 $\sigma^2 = 1$，使 $1.00 \to 0.23$ 曲线保持不变：嘈杂坐标上的早期步长膨胀来自 $10$ 步动量窗口（由 $20$ 步预热驯服），而深度网络里更长的预热则防护高的初始海森锐度（sharpness）$\lambda_{\max}$。
:::

::: {.slide title="超越对角缩放：克罗内克因子度量（Beyond Diagonal Scaling: Kronecker-Factored Metrics）"}
[结构化预条件子]{.kicker}

为处理曲率混合坐标的旋转山谷，而又不为满 $d \times d$ 预条件子支付 $O(d^2)$ 存储，结构化方法利用神经网络层的**矩阵形状**：

- **秩一层梯度：** 对线性层 $\mathbf{y} = \mathbf{W}\mathbf{a}$，其中 $\mathbf{W} \in \mathbb{R}^{m \times n}$，输入 $\mathbf{a} \in \mathbb{R}^n$，输出梯度 $\boldsymbol{\delta} = \partial\ell/\partial\mathbf{y} \in \mathbb{R}^m$，权重梯度是 $\mathbf{G} = \boldsymbol{\delta}\mathbf{a}^\top$，或以堆叠向量形式 $\mathrm{vec}(\mathbf{G}) = \mathbf{a} \otimes \boldsymbol{\delta}$。
- **克罗内克分解：** 用 $\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}$ 近似 $(mn) \times (mn)$ 外积曲率 $\mathbb{E}[(\mathbf{a}\mathbf{a}^\top) \otimes (\boldsymbol{\delta}\boldsymbol{\delta}^\top)]$（其中 $\mathbf{S}_{\mathrm{in}} = \mathbb{E}[\mathbf{a}\mathbf{a}^\top] \in \mathbb{R}^{n \times n}$ 且 $\mathbf{S}_{\mathrm{out}} = \mathbb{E}[\boldsymbol{\delta}\boldsymbol{\delta}^\top] \in \mathbb{R}^{m \times m}$），使我们能经由两个小矩阵乘积求逆并施加预条件子：
  $$\big(\mathbf{S}_{\mathrm{in}} \otimes \mathbf{S}_{\mathrm{out}}\big)^{-1}\mathrm{vec}(\mathbf{V}) = \mathrm{vec}\big(\mathbf{S}_{\mathrm{out}}^{-1}\,\mathbf{V}\,\mathbf{S}_{\mathrm{in}}^{-1}\big)$$
:::

::: {.slide title="克罗内克分解的存储与浮点运算节省（Storage and FLOP Savings of Kronecker Factoring）"}
[结构化预条件子]{.kicker}

对单个 $4096 \times 4096$ 的 Transformer 权重矩阵（$d = mn \approx 1.68 \times 10^7$ 个参数），比较满 $(mn) \times (mn)$ 曲率矩阵与两个 $4096 \times 4096$ 克罗内克因子：

@!mdl-adaptive-stochastic-methods-kronecker-factors

- 克罗内克分解把存储减少 **$8.4 \times 10^6\times$**（从 $2.8 \times 10^{14}$ 个元素到 $3.4 \times 10^7$），并把求逆代价减少 **$3.4 \times 10^{10}\times$**（从 $4.7 \times 10^{21}$ 次浮点运算（FLOP）到 $1.4 \times 10^{11}$ 次浮点运算）。
:::

::: {.slide title="预条件阶梯：K-FAC、Shampoo、Muon（The Preconditioning Ladder: K-FAC, Shampoo, Muon）"}
[结构化预条件子]{.kicker}

::: {.cols .vc}
::: {.col}
现代矩阵优化器对 $m \times n$ 的梯度/动量矩阵 $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 施加双侧预条件 $\mathbf{G} \mapsto \mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$：

$$\big(\mathbf{G}\mathbf{G}^\top\big)^{-1/4}\,\mathbf{G}\,\big(\mathbf{G}^\top\mathbf{G}\big)^{-1/4} = \mathbf{U}\mathbf{V}^\top$$

- **K-FAC（$a = 1$）与 Shampoo（$a = 1/4$）：** 经由行与列协方差（covariance）近似费舍尔 / 矩阵 AdaGrad 因子。
- **Muon（极因子 $\mathbf{U}\mathbf{V}^\top$）：** 经由快速牛顿–舒尔茨迭代把所有奇异值拉齐到 $1$，并与任意正交旋转可交换。
:::

::: {.col .fig}
@fig:ch35-opt-preconditioning-ladder
:::
:::
:::

::: {.slide title="概念检查：尺度不变性、AdamW 与 Muon（Concept Check: Scale Invariance, AdamW, and Muon）"}
[概念检查]{.kicker}

检验你对自适应与矩阵预条件优化器的理解：

1. 在第 $t = 1$ 步，偏差校正后的 Adam（$\epsilon = 10^{-8}$）把梯度为 $g_{1,i} = 10^{-6}$ 的坐标移动多远？$\beta_2 = 0.999$ 经过多少步把一个旧平方梯度的权重减半？
2. 在一维损失 $\ell(w) = \tfrac12(w - 3)^2$ 上，取精确梯度与 $\lambda = 1$，耦合 Adam（$\ell_2$ 惩罚）与解耦 AdamW（$\epsilon \to 0$）的平稳不动点分别是什么？
3. 为什么把 $1000{:}1$ 山谷旋转 $45^\circ$ 会击败 Adam 的对角缩放，却让 Muon 的极因子 $\mathbf{U}\mathbf{V}^\top$ 保持等变？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 在 $t = 1$，$\hat{m}_{1,i}/\sqrt{\hat{v}_{1,i}} = \mathrm{sign}(g_{1,i})$，因此步长是 $\eta \frac{10^{-6}}{10^{-6} + 10^{-8}} \approx \mathbf{0.99\,\eta}$。$\beta_2 = 0.999$ 的半衰期是 $\frac{\log 2}{1 - 0.999} \approx \mathbf{693\text{ steps}}$。 **(2) 耦合 Adam** 求解 $(w - 3) + \lambda w = 0 \implies w^\star = \frac{3}{1+1} = \mathbf{1.5}$。**AdamW** 把无约束极小化点 $w = 3$ 裁剪到 $\ell_\infty$ 盒子 $|w| \le 1/\lambda = 1$，停在 $w^\star = \mathbf{1.0}$。 **(3)** $45^\circ$ 旋转混合坐标，使两条轴都看到陡模态（$\hat{v}_1 \approx \hat{v}_2$），把 Adam 的对角预条件子化为标量单位。相比之下，在正交旋转 $\mathbf{Q}_1\mathbf{G}\mathbf{Q}_2^\top = (\mathbf{Q}_1\mathbf{U})\boldsymbol{\Sigma}(\mathbf{Q}_2\mathbf{V})^\top$ 下，极因子映到 $\mathbf{Q}_1(\mathbf{U}\mathbf{V}^\top)\mathbf{Q}_2^\top$，干净地随基旋转。
:::
:::

::: {.slide title="小结：自适应与结构化预条件子（Summary: Adaptive and Structured Preconditioners）"}
[要点]{.kicker}

| 优化器 | 预条件子 / 更新形式 | 不变性性质 | 内存开销 | 主要力量与限度 |
| :--- | :--- | :--- | :--- | :--- |
| **AdaGrad** | $\mathbf{s}_t = \sum_{\tau \le t}\mathbf{g}_\tau^2$，步 $\propto \mathbf{s}_t^{-1/2}\mathbf{g}_t$ | 对角坐标尺度 | $1$ 个向量（$d$） | 最优稀疏凸遗憾；$1/\sqrt{t}$ 衰减在深度网络上停滞 |
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | 对角坐标尺度 | $1$ 个向量（$d$） | 不会消失的步；没有动量平滑时带噪声 |
| **Adam / AMSGrad** | 偏差校正后的 $\hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | 精确对角尺度（$\epsilon=0$） | $2$ 个向量（$2d$） | 在轴对齐山谷上快且稳健；在 $45^\circ$ 旋转下失败 |
| **AdamW** | 解耦的 $(1-\eta\lambda)\mathbf{w}_t - \eta\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$ | 跨尺度均匀衰减 | $2$ 个向量（$2d$） | Transformer 的默认；不动点位于 $\ell_\infty$ 盒子 $\|\mathbf{w}\|_\infty \le 1/\lambda$ |
| **K-FAC / Shampoo** | 双侧 $\mathbf{P}_{\mathrm{l}}^{-a}\mathbf{G}\mathbf{P}_{\mathrm{r}}^{-a}$（$m \times n$ 层） | 层的行/列变换 | 每层 $m^2 + n^2$ | 捕获跨坐标相关；周期性矩阵根/求逆 |
| **Muon** | $\mathbf{M}_t$ 的正交极因子 $\mathbf{U}\mathbf{V}^\top$ | 正交行/列旋转 | $1$ 个矩阵（$mn$） | 经由快速牛顿–舒尔茨矩阵乘法拉齐奇异值 |
:::
