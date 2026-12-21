# 互信息（Mutual Information）
:label:`sec_mdl-mutual-information`

前面几节比较的是同一个变量上的两个分布（distribution），
例如一个数据分布与一个模型（model）。深度学习（deep learning）里的许多问题
关心的却是一对变量：一幅图像与它的说明文字、同一张照片的两块裁剪，
或一个句子与它的译文。一个变量能告诉我们关于另一个变量的多少信息（information）？

依赖（dependence）的标准度量是相关系数（correlation coefficient），它只检测
线性关系。考虑 $X\sim\mathcal N(0,1)$，并令
$Y=X^2+0.3\,\epsilon$，其中 $\epsilon\sim\mathcal N(0,1)$ 是独立（independent）
噪声。因为 $X^3$ 关于零对称，
$\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$，所以 $X$ 与 $Y$ 之间的相关（correlation）
为零。然而 $X$ 几乎决定了 $Y$：一旦我们知道 $X$，$Y$ 只剩下
标准差（standard deviation）为 $0.3$ 的噪声，而 $Y$ 独自大约从
$0$ 散布到 $9$。本节定义的量很容易抓住这种依赖——事实上，它给这一对
记上的共享信息，比相关系数为 $0.9$ 的二元高斯（bivariate Gaussian）还多。

我们想要的度量应当满足：当且仅当两个变量独立时等于零，
随依赖增强而增大，并且在任一变量改用不同坐标重新表达时保持不变。
构造它所需要的工具我们已经有了：:numref:`sec_mdl-information_theory` 里的
KL 散度（KL divergence）$D_{\textrm{KL}}(P\|Q)$，由 Gibbs 不等式（Gibbs' inequality）可知它总是
非负，并且只在 $P=Q$ 时消失。取 $P$ 为这一对的真实联合分布（joint distribution），
取 $Q$ 为这一对在各分量独立时会服从的乘积分布，
便得到*互信息*（mutual information）
$I(X;Y)$。

定义互信息并不难；它真正的价值在于由此推出的结论。
我们建立三条基本结果。第一，对一个变量做处理，不能增加它与任何其他量的互信息，
因此神经网络（neural network）的任何一层（layer）所携带的关于输入（input）的信息，
都不会多于它下面那一层。第二，除非输入携带关于标签（label）的最低限度信息，
分类器（classifier）达不到给定的错误率（error rate）。第三，任何概率模型（probabilistic model）的
测试损失（test loss）都直接认证该信息的一个下界（lower bound）。随后我们转向 Shannon 的两个奠基问题
（一条有噪信道（noisy channel）能携带多少信息，以及做有损压缩（lossy compression）时必须留下多少），
以及从压缩里长出来的第三个问题：一个学到的表征（representation）应当留下什么？
本节始终假定底层分布已知；仅凭样本估计互信息是更难的问题，
我们在 :numref:`sec_mdl-mi-estimation` 再讨论。

与前面一样，我们以奈特（nat）为单位，其中 $1$ 比特（bit）$=\ln 2\approx0.693$ 奈特。所有
对数都是自然对数；一般公式里写 $\log$，求数值时写 $\ln$。我们把二元熵（binary entropy）记为
$H_b(p)=-p\log p-(1-p)\log(1-p)$。

```{.python .input #mutual-information-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mutual-information-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mutual-information-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mutual-information-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 依赖的度量（Measures of Dependence）
:label:`sec_mdl-mi-recap`

为了让每一个定义都具体，我们先在一张单独的
$2 \times 2$ 概率表上求值，它将作为贯穿本节的运行例子
反复出现。

### 联合熵与条件熵（Joint and Conditional Entropy）

设 $X$ 是一个公平比特（fair bit），并设 $Y$ 是 $X$ 的一份拷贝，以
概率 $\delta=0.1$ 被翻转。我们可以把 $X$ 读成经一条有噪线路送出的比特，把
$Y$ 读成收到的比特，也可以把 $Y$ 读成一个二元标签，把 $X$ 读成一个有噪
特征（feature），它有 $90\%$ 的时间与标签一致。因为这张表是对称的，
下面的内容与我们选哪一种解释无关。以行索引
$x\in\{0,1\}$、列索引 $y\in\{0,1\}$，联合分布是

$$
p_{X,Y}=\begin{pmatrix}0.45&0.05\\0.05&0.45\end{pmatrix},
$$

对行与列求和得到边缘（marginal）$p_X=p_Y=(\tfrac12,\tfrac12)$。
我们把这一对称为*翻转比特*（flipped bit）。全文中，下标标明一个分布的变量，
当自变量已经把分布说清楚时我们省略下标，例如条件分布 $p(y\mid x)$。

除了各自的熵（entropy）$H(X)$ 与 $H(Y)$ 之外，一对随机变量（random variable）
还有两种自然的熵，二者都在
:numref:`subsec_mdl-joint-conditional-entropy` 引入。*联合熵*（joint entropy）是把这一对
看成单个随机变量时的熵——这里是一个有四种
结果的变量：

$$H(X, Y) = -\mathbb{E}_{(x, y) \sim P_{X,Y}} [\log p_{X, Y}(x, y)].$$
:eqlabel:`eq_mdl-joint_ent_def`

对我们这张表，$H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ 奈特。这
大于单个公平比特的 $0.693$ 奈特，但小于两个独立公平比特的 $1.386$
奈特。

*条件熵*（conditional entropy）度量一旦 $X$ 已知，$Y$ 里剩下的惊异度（surprise）。
它是条件行
$p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$ 的平均熵：

$$H(Y \mid X) = - \mathbb{E}_{(x, y) \sim P_{X,Y}} [\log p(y \mid x)] = \sum_x p_X(x)\, H(Y \mid X = x).$$
:eqlabel:`eq_mdl-cond_ent_def`

对翻转比特，两行分别是 $(0.9,0.1)$ 与 $(0.1,0.9)$，每一行的
熵都是 $H_b(0.1)=0.325$ 奈特，因此 $H(Y\mid X)=0.325$ 奈特。即使已经观测到
$X$，$Y$ 仍保留其原先 $0.693$ 奈特惊异度中的 $0.325$。

注意这三个数满足 $1.018=0.693+0.325$。这就是
:numref:`subsec_mdl-joint-conditional-entropy` 里的链式法则（chain rule）
$H(X,Y)=H(X)+H(Y\mid X)$：这一对的惊异度等于
$X$ 的惊异度，加上一旦 $X$ 已知之后 $Y$ 的额外惊异度。

### 互信息（Mutual Information）

条件熵抓住的是 $Y$ 的惊异度里 $X$ 无法
解释的那一部分。我们现在要的是两个变量共享的那一部分。若 $X$ 与 $Y$
独立，它们的联合分布就会是边缘的乘积
$P_X \otimes P_Y$，每一格里放的是 $p_X(x)\,p_Y(y)$。
*互信息*是从实际联合分布到
那个独立乘积的 KL 散度：

$$I(X; Y) = D_{\textrm{KL}}\big(P_{X,Y} \,\|\, P_X \otimes P_Y\big) = \mathbb{E}_{(x, y) \sim P_{X,Y}} \left[ \log\frac{p_{X, Y}(x, y)}{p_X(x)\, p_Y(y)} \right].$$
:eqlabel:`eq_mdl-mut_ent_def`

对翻转比特，边缘的乘积在每一格里放 $0.25$。
因此联合概率与独立乘积之比，在对角线上
（$X$ 与 $Y$ 一致处）是 $0.45/0.25=1.8$，在非对角线上
（二者不一致处）是 $0.05/0.25=0.2$。在联合分布下对对数比取平均，得到

$$
I(X;Y)=0.9\ln1.8+0.1\ln0.2=0.529-0.161=0.368\textrm{ nats}.
$$

一致出现的次数是独立性所预测的 $1.8$ 倍，
不一致则只有五分之一；互信息不过是这个因子的期望（expectation）
对数。因为 KL 散度也度量使用错误模型所多付的码长
（:numref:`sec_mdl-coding-compression`），
$I(X;Y)$ 就是一份把 $X$ 与
$Y$ 当作独立来处理的码，每一对所浪费的奈特数。我们在
:numref:`sec_diffusion-discrete` 会遇到完全相同的惩罚：那时一个网络独立地预测两个被掩码（mask）的词元（token）。

我们也可以一次读 :eqref:`eq_mdl-mut_ent_def` 的一行。
把分子与分母同除以 $p_X(x)$，比值变成
$p(y\mid x)/p_Y(y)$，从而把对成对结果的期望改写成对
$x$ 取平均的、$Y$ 的条件分布与边缘分布之间的 KL 散度：

$$I(X;Y)=\mathbb{E}_{x\sim P_X}\Big[D_{\textrm{KL}}\big(p(y\mid x)\,\|\,p_Y(y)\big)\Big].$$
:eqlabel:`eq_mdl-mi-conditional-form`

在这种形式下，互信息度量的是：平均而言，观测到 $x$
把 $Y$ 的分布推离其边缘有多远。对翻转比特，
每一条条件行 $(0.9,0.1)$ 或 $(0.1,0.9)$，距离边缘 $(0.5,0.5)$
都是 $0.9\ln1.8+0.1\ln0.2=0.368$ 奈特。这种
不对称的视角，在两个变量扮演不同角色时尤其自然，例如一个输入与一个有噪编码器（encoder）的输出，
我们将在 :numref:`sec_mdl-information-bottleneck` 回到它。

**命题（互信息的性质）。** *对任意一对 $(X,Y)$，
$I(X;Y)=I(Y;X)\ge0$，等号成立当且仅当 $X$ 与 $Y$
独立。当所涉及的熵有限时，*

$$
I(X;Y)=H(X)+H(Y)-H(X,Y)=H(X)-H(X\mid Y)=H(Y)-H(Y\mid X).
$$

**证明。** 交换 $X$ 与 $Y$ 不改变 :eqref:`eq_mdl-mut_ent_def` 里的比值，
这就证明了对称性。非负性与等号条件
立刻由把 Gibbs 不等式用到 $P_{X,Y}$ 与
$P_X \otimes P_Y$ 得出：KL 散度非负，并且当且仅当处处
$p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ 时消失，而这正是
独立性的定义。要得到熵的恒等式，把比值的对数拆成三项并取期望：

$$
I(X; Y) = \mathbb{E}\left[\log p_{X,Y}(x,y)\right] - \mathbb{E}\left[\log p_X(x)\right] - \mathbb{E}\left[\log p_Y(y)\right] = -H(X,Y) + H(X) + H(Y).
$$

把链式法则按两种顺序代入，
$H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$，便得到其余两种形式。
$\blacksquare$

因此 $X$ 关于 $Y$ 所说的，恰好与 $Y$ 关于 $X$ 所说的一样多。最后一条
恒等式把互信息解释为不确定性的减少：观测到
$X$ 把 $Y$ 的惊异度从 $H(Y)$ 降到 $H(Y\mid X)$——对翻转比特，
从 $0.693$ 降到 $0.325$ 奈特。非负性还蕴含
次可加界 $H(X,Y)\le H(X)+H(Y)$，等号只在独立时成立：
一对变量所携带的惊异度，从不会多于其分量各自单独携带的。
:numref:`fig_mdl-mi-overlap` 直观地画出这些关系；命题里的每一条
恒等式，不过是读出重叠面积的一种不同方式。

![互信息 $I(X;Y)$ 作为熵 $H(X)$ 与 $H(Y)$ 的重叠：两弯新月是条件熵 $H(X\mid Y)$ 与 $H(Y\mid X)$，并集是联合熵 $H(X,Y)$，而 $I(X;Y)$ 的三种等价表达式都由读出面积得到。](../img/mdl-it-mi-overlap.svg)
:label:`fig_mdl-mi-overlap`

下面的函数 `mutual_information` 对任何
离散联合表实现散度形式，本节将反复使用它。这一格
还通过对行熵取平均，检查恒等式 $I(X;Y) = H(Y) - H(Y\mid X)$。

```{.python .input #mutual-information-joint-conditional}
p_xy = np.array([[0.45, 0.05],    # rows x, columns y: a fair bit X and
                 [0.05, 0.45]])   # its copy Y, flipped with probability 0.1

def entropy(p):
    """Entropy of a p.m.f. of any shape, in nats (0 log 0 = 0)."""
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())

def mutual_information(p_xy):
    """I(X;Y) of a discrete joint p.m.f. (rows x, columns y), in nats."""
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    m = p_xy > 0                                  # 0 log 0 = 0
    return float((p_xy[m] * np.log(p_xy[m] / (p_x * p_y)[m])).sum())

p_x, p_y = p_xy.sum(axis=1), p_xy.sum(axis=0)     # marginals from the joint
H_rows = sum(p_x[i] * entropy(p_xy[i] / p_x[i]) for i in range(2))   # H(Y|X)
I = mutual_information(p_xy)
print(f'I(X;Y) = {I:.4f} nats (KL form) = {entropy(p_y) - H_rows:.4f} '
      f'(H(Y) - H(Y|X)) = {I / np.log(2):.3f} bits')
```

两种表达式都返回 $0.3681$ 奈特，或 $0.531$ 比特：一份十次里翻转一次的拷贝，
仍然传达关于原比特的略多于半个比特。

### 高斯对（The Gaussian Pair）
:label:`subsec_mdl-mi-gaussian`

到目前为止我们处理的是离散表，而深度学习里的大多数变量
（激活（activation）、梯度（gradient）与嵌入（embedding））是连续的。有一种连续
情形可以完全用手算完：二元高斯。它将作为
我们的第二个运行例子，并构成本节稍后率–失真（rate–distortion）曲线与信息瓶颈（information bottleneck）的基础。对
连续密度（density），离散熵被
:numref:`subsec_mdl-differential-entropy` 的微分熵（differential entropy）$h$ 取代，它可以
为负，并且依赖测量单位。互信息的 KL 定义
没有这两处缺点。因为链式法则的代数从未
依赖离散性，只要这些量有限，就有
$I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$，其中 $h(Y\mid X)$ 表示条件密度
$p(y\mid x)$ 的微分熵再对 $x$ 取平均。

**命题（高斯互信息）。** *若 $(X, Y)$ 是二元高斯，方差为
$\sigma_X^2,\sigma_Y^2>0$，相关系数为
$\rho$，且 $\rho^2<1$，则*

$$I(X; Y) = -\tfrac{1}{2} \log\left(1 - \rho^2\right).$$
:eqlabel:`eq_mdl-gaussian_mi`

**证明。** 我们使用 $I(X;Y)=h(Y)-h(Y\mid X)$。方差为
$\sigma^2$ 的高斯变量，其微分熵是 $\tfrac12\log(2\pi e\sigma^2)$
（:numref:`subsec_mdl-gaussian-max-entropy`），因此
$h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$。在 $X=x$ 的条件下，$Y$ 仍是
方差为 $\sigma_Y^2(1-\rho^2)$ 的高斯，与 $x$ 无关。这是
从 $Y$ 减去由 $X$ 作出的最佳线性预测之后所剩残差的方差，
而对二元高斯，该残差与 $X$ 独立
（:numref:`subsec_mdl-mvn-conditioning`）。因此
$h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$，相减
得到 $-\tfrac12\log(1-\rho^2)$。$\blacksquare$

这个结果只依赖 $1-\rho^2$，即 $Y$ 的方差里未被
$X$ 解释的那一部分。注意 $Y$ 的单位已经消去——这是我们第一次
瞥见 :numref:`sec_mdl-mi-nonlinear-correlation` 所证明的坐标不变性。

当 $\rho = 0$ 时，变量独立且 $I(X;Y) = 0$。当
$\rho \to \pm 1$ 时，联合密度坍缩到一条直线上，并且
$I(X;Y) \to \infty$。在这两个极端之间，$\rho = 0.5$ 给出 $0.144$ 奈特，
$\rho = 0.9$ 给出 $0.830$ 奈特，$\rho = 0.99$ 给出 $1.959$ 奈特。边缘为标准正态、
$\rho=0.9$ 的二元高斯将在本节反复出现；我们称它为
*$\rho=0.9$ 的高斯对*。

正如极限 $\rho \to \pm 1$ 所示，互信息确实可以是无穷。
这一现象稍后会出现两次——一次是神经网络的确定性（deterministic）层，
一次是信息瓶颈的编码器。若对一个
连续随机变量 $X$ 有 $Y=X$，知道 $X$ 就把 $Y$ 钉到无穷多位
小数，并且每当 $Y$ 是 $X$ 的一个确定性函数、且没有任何单点以正概率被取到时，
同样如此。相比之下，当 $Y$ 离散且熵有限时，无穷
互信息不可能：那时无论 $X$ 如何，
$I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$，其中 $H(Y\mid X)$ 是对 $x$ 平均
$p(\cdot\mid x)$ 的熵。例如，对标准正态的 $X$，
$X$ 的符号恰好携带 $\ln 2$ 奈特。同一道天花板把
:numref:`sec_basic_gan` 的 Jensen–Shannon 散度封顶在 $\ln 2$：如那里所示，
它等于一个样本与标明其来源的二元标签之间的互信息。

### 点互信息（Pointwise Mutual Information）
:label:`subsec_mdl-pmi`

互信息对所有成对结果取平均，这会掩盖究竟是哪些
具体的对在驱动依赖。我们常常关心的正是单独一对：
看见词 *new* 是否使下一个词 *york* 比偶然更可能得多？
:eqref:`eq_mdl-mut_ent_def` 里的求和项直接回答这一点。
它就是*点互信息*（pointwise mutual information），

$$\textrm{pmi}(x, y) = \log\frac{p_{X, Y}(x, y)}{p_X(x)\, p_Y(y)},$$
:eqlabel:`eq_mdl-pmi_def`

它比较具体的一对 $(x, y)$ 出现的频繁程度，与若 $X$ 与 $Y$
独立时它会出现的频繁程度。正的 pmi 表示两个结果相互吸引
（它们共现的次数多于偶然所预测的），
负的 pmi 表示它们相互排斥，而
$I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ 是它们的平均
吸引。对翻转比特，两条一致的格子上 pmi 是 $\ln1.8=+0.588$，
两条不一致的格子上是 $\ln0.2=-1.609$——正是我们先前取平均的那些对数。

点互信息是自然语言处理（natural language processing）里的经典工具
:cite:`Church.Hanks.1990`，它把*搭配*（collocation），即天然属于一起的词对，
与仅仅因为二者都很常见而共现的词分开。
假定我们在一个小语料库（corpus）里计数连续词对（二元语法（bigram）），
并统计 *new*、*machine* 与 *the* 各自后面跟着 *york*、
*learning* 或 *day* 的次数：

| 计数 | york | learning | day |
| :-- | --: | --: | --: |
| **new** | 38 | 3 | 9 |
| **machine** | 1 | 46 | 3 |
| **the** | 11 | 21 | 168 |

原始计数在这里会误导人。"The day" 远是最频繁的一对
（出现 $168$ 次，而 "new york" 为 $38$ 次），仅仅因为 *the* 与 *day*
都是高频词。下面的代码把每一个联合频率除以
它的两个边缘词频之积，印出四对所得的 pmi，
并报告整张表的互信息。

```{.python .input #mutual-information-pmi-corpus}
counts = np.array([[38., 3., 9.],      # new york / new learning / new day
                   [1., 46., 3.],      # machine ...
                   [11., 21., 168.]])  # the ...
first, second = ['new', 'machine', 'the'], ['york', 'learning', 'day']

p = counts / counts.sum()
pmi = np.log(p / (p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)))
for (i, j) in [(0, 0), (1, 1), (2, 2), (2, 0)]:
    print(f'pmi({first[i]}, {second[j]}) = {pmi[i, j]:6.3f} nats '
          f'(count {counts[i, j]:.0f})')
print(f'I(first; second) = {float((p * pmi).sum()):.4f} nats')
```

一旦我们校正了边缘，真正的搭配就升到顶端：
"new york" 得 $1.52$ 奈特，"machine learning" 得 $1.37$，而
频繁的一对 "the day" 只达到 $0.34$。与此同时，"the york" 为负，
是 $-1.11$ 奈特，出现次数大约只有独立性所预测的三分之一。
这张表的互信息 $0.41$ 奈特，概括了第一个词平均而言
对第二个词约束得有多强。同一套边缘
校正会在学到的词嵌入（word embedding）里再次出现
([:numref:`sec_word2vec`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_word_embeddings`]{.content-visible when-profile="staging"})：通过训练一个跳元模型（skip-gram）去
区分观测到的相邻词对与 $K$ 个随机对，我们
隐式地分解了移位后的点互信息矩阵
$\textrm{pmi}(x,y)-\log K$ :cite:`Levy.Goldberg.2014`，正如
:numref:`sec_mdl-mi-estimation` 的练习
:exref:`ex_mdl-mutual-information-negative-sampling-pmi` 所推导的。

### 互信息与相关（Mutual Information and Correlation）
:label:`sec_mdl-mi-nonlinear-correlation`

:numref:`sec_mdl-joint-distributions` 的相关系数
$\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$
只检测线性依赖：$\rho(X,Y)=0$ 并不蕴含独立。
相比之下，互信息当且仅当变量独立时消失。回到我们开头的
例子，这一差别就变得具体。

设 $X \sim \mathcal{N}(0, 1)$ 且 $Y = X^2 + 0.3\,\epsilon$，其中独立的
$\epsilon \sim \mathcal{N}(0,1)$，这一对的相关是 $\rho=0$。写成
$I(X;Y)=h(Y)-h(Y\mid X)$，我们就可以用一维积分来求互信息。
在 $X=x$ 的条件下，$Y$ 里剩下的唯一随机性
是加性噪声，而把一个分布平移已知常数
$x^2$ 不改变微分熵，因此
$h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ 奈特。在
数值计算 $h(Y)$ 之前，我们可以解析地给它定界：$Y$ 的方差是
$\textrm{Var}(X^2)+0.09=2.09$，而在给定方差的所有密度中
高斯使微分熵最大
（:numref:`subsec_mdl-gaussian-max-entropy`），给出
$h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ 奈特，从而
$I(X;Y)\le1.79-0.215=1.57$ 奈特。因为 $Y$ 的边缘密度是
对 $x$ 的连续混合，
$p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$，没有闭式（closed form），
我们用数值积分得到 $h(Y)$。

```{.python .input #mdl-mutual-information-mutual-information-as-nonlinear-correlation-1}
normal = lambda t, var: np.exp(-t**2 / (2 * var)) / np.sqrt(2 * np.pi * var)
xs = np.linspace(-6, 6, 6001)              # quadrature grid for X
ys = np.linspace(-2.5, 30, 6501)           # grid for Y = X^2 + 0.3 eps
dx, dy = xs[1] - xs[0], ys[1] - ys[0]
p_Y = np.concatenate([                     # p_Y(y) = int N(x;0,1) N(y;x^2,0.09) dx
    (normal(xs, 1) * normal(c[:, None] - xs**2, 0.09)).sum(axis=1) * dx
    for c in np.array_split(ys, 13)])      # 13 chunks keep memory small
h_Y = float(-(p_Y[p_Y > 0] * np.log(p_Y[p_Y > 0])).sum() * dy)
h_noise = 0.5 * np.log(2 * np.pi * np.e * 0.09)   # h(Y|X) = h(0.3 eps)
print(f'h(Y) = {h_Y:.3f}, h(Y|X) = {h_noise:.3f}, '
      f'I(X;Y) = h(Y) - h(Y|X) = {h_Y - h_noise:.3f} nats')
```

这一对共享 $1.141$ 奈特。这远低于我们的高斯上界
$1.57$ 奈特，因为 $Y$ 的密度——集中在零附近并带一条长的右
尾——离高斯很远。与此同时，它超过了
$\rho=0.9$ 的高斯对的 $0.830$ 奈特，尽管它的线性相关为零。
:numref:`fig_mdl-mi-corr-vs-mi` 把三种情形并排比较。

![用相关与用互信息比较的三对。(a) 相关系数为 $0.9$ 的高斯对。(b) $Y=X^2+0.3\epsilon$，尽管 $X$ 几乎决定 $Y$，其相关仍因对称性而消失；注意 (b) 的纵轴尺度不同。(c) 一对独立变量。相关无法把 (b) 与 (c) 区分开，而互信息把 (b) 排在 (a) 之上。](../img/mdl-it-mi-corr-vs-mi.svg)
:label:`fig_mdl-mi-corr-vs-mi`

相关与互信息还有第二处根本差别：它们在
坐标改变下的行为。用华氏而不是摄氏测量温度，
或在对数尺度上记录价格，并不改变该变量关于任何其他量
有多信息化，因此一个有原则的依赖度量应当保持不变。

**命题（重参数化不变性）。** *设 $\phi$ 与 $\psi$ 分别是
$X$ 与 $Y$ 取值上的可逆映射。则
$I(\phi(X);\psi(Y))=I(X;Y)$。*

**证明。** 对离散变量，可逆映射不过是给结果重新贴标签：
$(\phi(X), \psi(Y))$ 的联合分布，对重新贴标签后的结果赋予与
$(X, Y)$ 相同的概率，从而使
:eqref:`eq_mdl-mut_ent_def` 里的和保持不变。对连续变量，我们在这里证明
光滑情形以展示机制；:numref:`subsec_mdl-dpi` 去掉
光滑性假设。假定 $\phi$ 与 $\psi$ 连续可微，且逆也连续可微，
并经由 $(x, y) \mapsto (\phi(x), \psi(y))$ 换元。变换后这一对在
$(\phi(x),\psi(y))$ 处的联合密度是
$p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$，而两个
边缘密度分别拾起因子 $|\det D\phi(x)|^{-1}$ 与
$|\det D\psi(y)|^{-1}$。那些雅可比矩阵（Jacobian）因子在密度比里消去，因此
:eqref:`eq_mdl-mut_ent_def` 的被积函数在对应点上取相同的值，
其期望也不变。概率为零的例外点集，例如
$x\mapsto x^3$ 的原点，不影响积分。$\blacksquare$

微分熵没有这种不变性，因为它的雅可比因子
没有可消去的对象，这就是 $h$ 依赖单位的原因。相关只被
仿射变换（affine transformation，至多差一个符号）保持。例如，把可逆映射
$x\mapsto x^3$ 用到 $\rho=0.9$ 的高斯对的第一个坐标上，
互信息仍固定在 $0.830$ 奈特，而
相关从 $0.9$ 降到 $3\rho/\sqrt{15}=0.697$（因为对标准正态的 $X$，
$\mathbb{E}[X^3Y]=3\rho$ 且 $\textrm{Var}(X^3)=15$）。
互信息问的是两个变量在*任何*坐标下是否携带关于彼此的信息，
而不是它们是否碰巧落在一条直线上。

## 处理与预测（Processing and Prediction）

我们现在建立引言里许诺的三条结果。前两条
是基本极限：处理数据不能创造信息，而
准确预测需要最低限度的信息。二者都来自同一条
恒等式，即互信息的链式法则。第三条结果把任何概率模型的
交叉熵（cross-entropy）损失，变成其输入所携带信息的直接下界。

### 条件互信息与链式法则（Conditional Mutual Information and the Chain Rule）

让我们把翻转比特再延伸一步。假定 $Z$ 由把
$Y$ 再独立翻转一次得到，概率为 $0.2$——一个公平比特依次穿过两条
有噪线路，或一个标签后面跟着一个有噪特征以及该特征的一份有噪拷贝
（:numref:`fig_mdl-it-bsc-chain`）。两次串联的翻转相当于
一次翻转：该比特到达时被反转，当且仅当两条线路中恰好有一条
把它翻转，这以概率 $0.1\cdot0.8+0.9\cdot0.2=0.26$ 发生。
因此 $(X,Z)$ 是 $\delta=0.26$ 的翻转比特，给出
$I(X;Z)=\ln2-H_b(0.26)=0.120$ 奈特。第二条有噪线路已经抹掉了
$Y$ 所携带的 $0.368$ 奈特中的三分之二。

![两次串联翻转：公平比特 $X$ 以概率 $0.1$ 被翻转得到 $Y$，$Y$ 再以概率 $0.2$ 被翻转得到 $Z$；两次翻转合成一次概率为 $0.26$ 的翻转。第二次翻转去掉三分之二的信息，而 $I(X;Z\mid Y)=0$ 表示 $Z$ 关于 $X$ 所知道的，没有超出 $Y$ 已经知道的。](../img/mdl-it-bsc-chain.svg)
:label:`fig_mdl-it-bsc-chain`

有了三个变量，一个新问题出现：$Z$ 已经已知之后，$X$ 与
$Y$ 还共享多少信息？正如熵有条件版本，
互信息也有：

$$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z),$$
:eqlabel:`eq_mdl-cond_mi_def`

其中 $H(X\mid Y,Z)$ 是给定一对 $(Y,Z)$ 时 $X$ 的条件熵。
把每一个条件熵写成期望并把对数合在一起，
得到散度形式
$I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$，
它不过是对每一个 $z$ 的条件分布取平均的普通互信息。因为它是 KL
散度的期望，$I(X; Y \mid Z)$ 总是非负，并且当且仅当
给定 $Z$ 时 $X$ 与 $Y$ 条件独立，它才等于零。

这个定义让我们把一对 $(Y,Z)$ 关于 $X$ 所携带的信息
拆成两块。在
$I(X;Y,Z)=H(X)-H(X\mid Y,Z)$ 里减去并加上 $H(X\mid Z)$，得到

$$
I(X; Y, Z) = \underbrace{H(X) - H(X \mid Z)}_{I(X;\, Z)}
+ \underbrace{H(X \mid Z) - H(X \mid Y, Z)}_{I(X;\, Y \mid Z)}.
$$

这条恒等式是*互信息的链式法则*，并且当每一项都写成 KL 形式时，
它完全一般地成立。用话说，$(Y,Z)$ 关于
$X$ 告诉我们的，等于 $Z$ 告诉我们的，加上一旦 $Z$ 已知之后 $Y$ 再增加的。我们
同样可以先以 $Y$ 为条件。对我们两次串联的翻转，两种
顺序以两种方式分解同一个总量。因为 $Z$ 由
$Y$ 与独立噪声生成，一旦 $Y$ 已知，$Z$ 关于
$X$ 不再增加任何东西：$I(X;Z\mid Y)=0$，因此先放 $Y$ 给出
$I(X;Y,Z)=I(X;Y)+0=0.368$ 奈特。先放 $Z$ 则把同样的 $0.368$ 奈特
拆成 $I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$，留下 $I(X;Y\mid Z)=0.248$ 奈特。
这里以 $Z$ 为条件减少了 $Y$ 关于 $X$ 所揭示的，因为 $Z$
已经持有那份信息的一部分。不过，正如我们将在下一小节看到的，
取条件也可以*增加*互信息。

### 数据处理不等式（The Data-Processing Inequality, DPI）
:label:`subsec_mdl-dpi`

在神经网络里，每一个隐藏层（hidden layer）都由它下面的层算出，
而后者又由输入算出。这样的处理能否创造出
更早那一层尚未包含的、关于输入的信息？对
两条有噪线路，答案是否定的，而理由与
比特本身毫无关系。

三个随机变量 $X, Y, Z$ 构成一条*马尔可夫链*（Markov chain），记作 $X \to Y \to Z$，
当 $Z$ 仅通过 $Y$ 依赖 $(X, Y)$，即
$p(z \mid x, y) = p(z \mid y)$。这抓住了顺序处理的确切结构：
$Y$ 由 $X$ 产生（一次测量、一张特征图（feature map）或一个隐藏层），
然后 $Z$ 仅由 $Y$ 算出，或许带有新的
随机性。等价地，给定 $Y$ 时 $X$ 与 $Z$ 条件独立，
因此 $I(X; Z \mid Y) = 0$。

**命题（数据处理不等式，DPI）。** *若 $X \to Y \to Z$ 是一条
马尔可夫链，并且所涉及的熵有限，则*

$$
I(X; Z) \leq I(X; Y),
$$

*等号成立当且仅当 $I(X; Y \mid Z) = 0$，也就是当且仅当
$X \to Z \to Y$ 也是一条马尔可夫链* :cite:`Cover.Thomas.1999`。

**证明。** 用链式法则按两种顺序展开 $I(X; Y, Z)$：

$$
I(X; Z) + I(X; Y \mid Z) = I(X; Y, Z) = I(X; Y) + I(X; Z \mid Y).
$$

由马尔可夫性质，最后一项消失，留下
$I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$，因为条件互信息
非负。等号成立当且仅当
$I(X; Y \mid Z) = 0$。$\blacksquare$

对 $Y$ 的任何处理，无论是确定性的还是随机化的，都不能增加
它关于 $X$ 所携带的信息。对我们两次串联的翻转，该不等式
不过是 $0.120 \le 0.368$。

注意这条不等式严格依赖马尔可夫链结构，而不是
一般的取条件：在马尔可夫链之外，取条件可以在原先没有依赖的地方
创造出依赖。假定 $X$ 与 $Y$ 是独立的公平比特，
并且 $Z = X \oplus Y$ 是它们的异或（exclusive or）。边缘上 $X$ 与 $Y$ 共享零
信息，然而一旦 $Z$ 被揭示，$Y$ 就完全决定 $X$。下面的
代码对两次串联翻转以及这个异或三元组都计算互信息。

```{.python .input #mutual-information-dpi-check}
def cond_mi(p_abc):
    """I(A;B|C) of a joint p.m.f. indexed [a, b, c], in nats."""
    p_ac, p_bc, p_c = p_abc.sum(1), p_abc.sum(0), p_abc.sum((0, 1))
    m = p_abc > 0                                  # 0 log 0 = 0
    ratio = ((p_abc * p_c[None, None, :])[m]
             / (p_ac[:, None, :] * p_bc[None, :, :])[m])
    return float((p_abc[m] * np.log(ratio)).sum())

flip = lambda d: np.array([[1 - d, d], [d, 1 - d]])   # p(output | input)
p_xyz = 0.5 * flip(0.1)[:, :, None] * flip(0.2)[None, :, :]   # X -> Y -> Z
I_xy, I_xz = mutual_information(p_xyz.sum(2)), mutual_information(p_xyz.sum(1))
I_xz_y, I_xy_z = cond_mi(p_xyz.transpose(0, 2, 1)), cond_mi(p_xyz)
print(f'I(X;Y) = {I_xy:.4f}, I(X;Z) = {I_xz:.4f}, '
      f'I(X;Z|Y) = {I_xz_y:.4f}, I(X;Y|Z) = {I_xy_z:.4f}')
print(f'I(X;Y,Z) by the chain rule: {I_xz + I_xy_z:.4f} = {I_xy + I_xz_y:.4f}')
p_xor = np.zeros((2, 2, 2))
for a, b in np.ndindex(2, 2):
    p_xor[a, b, a ^ b] = 0.25          # independent fair bits, Z = X xor Y
print(f'XOR: I(X;Y) = {mutual_information(p_xor.sum(2)):.4f}, '
      f'I(X;Y|Z) = {cond_mi(p_xor):.4f} nats')
```

对两次翻转，$I(X; Z \mid Y) = 0$ 在数值上确认了马尔可夫性质，
并且 $I(X; Y, Z)$ 的两种链式法则分解都得到 $0.3681$
奈特。对异或，以 $Z$ 为条件把 $X$ 与 $Y$ 之间的互信息
从 $0$ 提升到一个比特的全部 $\ln2=0.693$ 奈特。

处理何时完全不丢失信息？由命题，等号
成立当且仅当 $X\to Z\to Y$ 也是一条马尔可夫链，这意味着 $Z$ 保留了
$Y$ 关于 $X$ 告诉我们的一切。一个可逆变换 $Z=g(Y)$
当然能做到这一点，因为可以从 $Z$ 恢复 $Y$。然而一个映射也可以
丢掉 $Y$ 的一部分而不丢失关于 $X$ 的信息，只要
它所丢掉的与 $X$ 无关。例如，一列抛硬币中正面的总数
保留了该序列关于硬币偏倚所说的一切，
因为翻转的顺序关于该偏倚不携带信息。任何具有这一性质的摘要 $T(Y)$
（使得 $p(x \mid y)$ 仅通过 $T(y)$ 依赖 $y$，从而
$I(X;T(Y))=I(X;Y)$）称为一个
*充分统计量*（sufficient statistic）。指数族（exponential family）
（:numref:`sec_mdl-exponential-family`）的充分统计量正是这类摘要，
其中 $Y$ 扮演数据的角色，$X$ 扮演参数 $\theta$
（配上一个先验（prior），使 $I(\theta;Y)$ 有定义）。

数据处理不等式本身既不要求有限的熵，也不要求
密度。因为互信息是一个 KL 散度，而对数据的任何映射，
无论随机还是确定性，都不能增大一个 KL 散度
（:numref:`subsec_mdl-f-div-data-processing` 对可数集证明了这一点，
并且它完全一般地成立），练习
:exref:`ex_mdl-mutual-information-dpi-from-f-divergence` 把这一事实变成
该不等式的一般证明。把不等式一次用到一个可逆
映射、一次用到它的逆，也得到
:numref:`sec_mdl-mi-nonlinear-correlation` 的重参数化不变性，而不需要光滑性。

用到深度网络时，数据处理不等式很容易被
误读。网络的各层构成一条马尔可夫链
$X \to Z_1 \to Z_2 \to \cdots$，因此 $I(X; Z_\ell)$ 不能随深度
$\ell$ 增加。从这里到本部分结束，令 $Y$ 表示一个预测标签，
而不是链的中间变量。网络关于标签所知道的一切
都必须经过输入，因此 $Y \to X \to Z_1 \to Z_2 \to \cdots$
也是一条马尔可夫链，并且 $I(Y; Z_\ell)$ 也不能随 $\ell$ 增加。没有任何
架构（architecture）能凭空变出输入里本来没有的标签信息，
也没有任何更晚的层能恢复更早一层丢掉的信息。

这*并不*意味着深度没有用处。隐藏层并不增加关于
标签的信息；它们重新组织已有的信息，使一个简单的
最后一层能够读出它。假定标签 $Y$ 是一个公平比特，并且当 $Y=0$ 时输入
$X \in \mathbb{R}^2$ 在半径为 $1$ 的圆上均匀，当 $Y=1$ 时在
半径为 $2$ 的圆上均匀。输入精确决定标签，因此
$I(Y;X)=\ln2$，然而没有任何直线能分开两个同心圆。最佳
线性分类器把决策边界（decision boundary）放在与内圆相切的位置：它
把整个内圆分类正确，连同外圆上落在直线之外的三分之一，
达到 $2/3$ 的准确率（accuracy）。现在
施加一个非线性特征 $Z=\|X\|^2$，它只取值 $1$
与 $4$。它们之间的一个简单阈值把每一个点都分类完美，即使
$I(Y;Z)=\ln2$ 并不大于 $I(Y;X)$。该变换没有增加
信息，却使全部信息都变得线性可读。练习
:exref:`ex_mdl-mutual-information-usable-information` 形式化了一种
可用信息（usable information）的概念，它只计入一个受限的分类器族能够
提取的部分。

最后一条告诫适用于输入链 $X \to Z_1 \to Z_2 \to \cdots$。
对一个确定性层，$H(Z_\ell\mid X)=0$。若表征是
离散的或量化的，$I(X;Z_\ell)$ 就直接化为熵
$H(Z_\ell)$；若它是连续的，$I(X;Z_\ell)$ 通常是无穷
（:numref:`subsec_mdl-mi-gaussian`）。作为一层关于其输入保留了多少的度量，
$I(X;Z_\ell)$ 因此只有在该层
注入噪声或产生离散输出时才有意义。

### Fano 不等式（Fano's Inequality）
:label:`subsec_mdl-fano`

准确预测需要互信息。一个在 $1{,}000$ 个类别上达到
$5\%$ 错误的分类器，必须收到携带了标签熵绝大部分的输入，
而 Fano 不等式（Fano's inequality）精确告诉我们需要多少。

**命题（Fano 不等式）。** *设 $Y$ 在一个有 $k$ 个
元素的集合中取值，设 $\hat Y=g(X)$ 是由 $X$ 算出的 $Y$ 的任何估计，
并在同一集合中取值，并设 $P_e=P(\hat Y\ne Y)$ 是它的错误
概率。则*

$$H_b(P_e) + P_e \log(k - 1) \geq H(Y \mid X) = H(Y) - I(X; Y).$$
:eqlabel:`eq_mdl-fano`

左边有一个干净的编码解释，即修复估计 $\hat Y$ 的代价：
需要 $H_b(P_e)$ 奈特来说明 $\hat Y$ 是否
错了，并且每当它错了（概率为 $P_e$），至多需要 $\log(k-1)$
奈特来说明剩下的 $k-1$ 个标签里哪一个是正确的。任何同时持有
估计与修复的人都能精确知道 $Y$，因此修复的代价不能
低于 $\hat Y$ 留下的关于 $Y$ 的不确定性——而由数据处理，
这至少是 $X$ 留下的不确定性。

证明用一个装置把这一直觉变成精确的界：一个
指示是否发生错误的变量。其余只是链式
法则。

**证明。** 设 $W = \mathbf{1}\{\hat Y \neq Y\}$ 是错误指示量。我们
用两种方式展开 $H(W, Y \mid \hat Y)$，即给定估计之后关于错误与
真实标签二者剩下的不确定性。第一，$W$ 完全由
$(Y,\hat Y)$ 决定，因此不增加熵，所以
$H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$。第二，链式法则给出
$H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$，我们对
每一项分别定界：

* 取条件不能增加熵，因为
  $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$。因此
  $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$。
* 当 $W=0$ 时，标签等于 $\hat Y$，不确定性为零。当 $W=1$
  （以概率 $P_e$ 发生）时，标签必须是除 $\hat Y$ 以外的 $k-1$
  个值之一，因此其熵至多为 $\log(k-1)$。对 $W$ 取平均
  给出 $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$。

把两个界合在一起得到 $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$。
最后，因为 $\hat Y$ 仅由 $X$ 算出，三元组
$Y \to X \to \hat Y$ 构成一条马尔可夫链，数据处理不等式
给出 $I(Y; \hat Y) \leq I(Y; X)$，或等价地
$H(Y \mid \hat Y) \geq H(Y \mid X)$。$\blacksquare$

注意第二步里剩下 $k-1$ 个标签的计数，依赖
$\hat Y$ 在同一标签集内取值。若允许分类器
回答“弃权”，则必须用 $\log k$ 替换 $\log(k-1)$，所述
不等式便不再成立：对一个与 $X$ 独立的公平比特 $Y$，以及一个
总是弃权的分类器，$P_e=1$，左边变成 $H_b(1)+\ln1=0$，
它低于 $H(Y\mid X)=\ln2$。

在最简单的情形，Fano 界是精确的。对估计为
$\hat Y=X$ 的翻转比特，我们有 $P_e=0.1$ 且 $k=2$，因此左边等于
$H_b(0.1)+0.1\ln1=0.325$，与 $H(Y\mid X)$ 精确相符。

任何分类器，无论架构或训练（training）过程如何，都不能胜过
Fano 界。对 $1{,}000$ 个平衡类别，$H(Y)=\ln1000=6.91$ 奈特；
把 :eqref:`eq_mdl-fano` 对 $I(X;Y)$ 重排，就得到达到每一个目标错误率
所需的最小互信息。

```{.python .input #mutual-information-fano}
H_b = lambda p: -p * np.log(p) - (1 - p) * np.log(1 - p)   # binary entropy
k = 1000
for p_e in (0.01, 0.05, 0.2, 0.5):
    need = np.log(k) - H_b(p_e) - p_e * np.log(k - 1)
    print(f'P_e = {p_e:4.2f}: I(X;Y) >= {need:.3f} of log k = {np.log(k):.3f} nats')
```

达到 $5\%$ 错误至少需要标签熵 $6.91$ 奈特中的 $6.36$
（总量的 $92\%$），即使一个一半时间都错的分类器
也需要 $2.76$ 奈特，即总量的五分之二。

### 损失证书（The Loss Certificate）
:label:`subsec_mdl-loss-certificate`

Fano 不等式把一个分类错误率变成互信息的下界。
然而语言模型（language model）并不按硬错误率来评价；
几乎每一个用最大似然（maximum likelihood）训练的模型一样，它报告的是
交叉熵损失。该损失同样给出互信息的下界，
并且证明只需三行。

**命题（损失认证信息）。** *设 $q(y\mid x)$ 是给定输入时
标签的任何模型，在 $P_{X,Y}$ 下交叉熵损失为
$L=\mathbb{E}[-\log q(Y\mid X)]$。则*

$$I(X;Y)\;\ge\;H(Y)-L,$$
:eqlabel:`eq_mdl-info-certificate`

*并且对 $k$ 个平衡类别，$I(X;Y)\ge\log k-L$。*

**证明。** 由定义，$I(X;Y)=H(Y)-H(Y\mid X)$。对每一个 $x$，
$q(\cdot\mid x)$ 在 $p(\cdot\mid x)$ 下的交叉熵，比
$p(\cdot\mid x)$ 的真实条件熵多出
$D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$
（:numref:`sec_mdl-information_theory`）。对 $x$ 取平均得到
$H(Y\mid X)\le L$，再从 $H(Y)$ 减去即完成证明。
$\blacksquare$

因为留出测试损失估计 $L$，任何分类器或
语言模型的测试损失都直接认证其输入所携带信息的一个下界。
例如，一个在平衡标签上的 $10$ 类分类器，若测试
损失为 $0.3$ 奈特，就认证其输入至少携带标签的 $2.30$ 奈特中的
$\ln10-0.3=2.0$。即使模型校准（calibration）很差或训练得很差，该界仍然成立；
更弱的模型只是认证一个更小的下界。这就是
:citet:`Barber.Agakov.2003` 的变分界，其中分类器充当解码器（decoder），
而 :numref:`sec_mdl-mi-variational-bounds` 把它发展成更广的一族
互信息估计器（estimator）。

该证书紧，当且仅当 $q(y\mid x)$ 匹配真实
条件分布 $p(y\mid x)$。在翻转比特上，一个以置信度（confidence）$c$
预测 $\hat Y=X$ 的模型，其期望损失为
$L=-0.9\log c-0.1\log(1-c)$，我们在下面于四个置信度
水平上求值。

```{.python .input #mdl-mutual-information-fano-s-inequality-1}
for c in (0.6, 0.8, 0.9, 0.99):
    L = -(0.9 * np.log(c) + 0.1 * np.log(1 - c))   # cross-entropy of q
    print(f'confidence {c:4.2f}: loss {L:.4f}, '
          f'certifies I(X;Y) >= {np.log(2) - L:.4f} nats')
```

只有校准过的模型（$c=0.9$）认证全部 $0.368$ 奈特。一个
过度自信的模型（$c=0.99$）每当出错都付出陡峭的惩罚，
只认证 $0.22$ 奈特，而不够自信的一个（$c=0.6$）认证
$0.14$ 奈特。然而这四个模型作出完全相同的硬预测，并且 $10\%$
的时间出错，因此只看见错误率的 Fano 不等式，对它们每一个都认证
全部 $0.368$ 奈特。交叉熵损失还看见预测
概率，并惩罚校准失配。两条结果都给同一个条件熵
$H(Y\mid X)$ 定上界（Fano 经由错误率，证书经由损失），
从而把每一个上界变成 $I(X;Y)$ 的下界。
事实上，二者的联系比表面看起来更紧：练习
:exref:`ex_mdl-mutual-information-certificate-and-fano` 表明 Fano 界
本身就是某一个特定模型的损失证书，并且一个知道自己何时不确定的、
校准良好的分类器可以认证严格更多。

## 通信与压缩（Communication and Compression）

Shannon 提出了两个奠基性的工程问题，其答案原来
分别是互信息的一个最大值与一个最小值：一条有噪信道能可靠携带多少信息，
以及一个有损压缩器必须留下多少信息。
关注表征学习（representation learning）的读者第一次阅读时可以略读信道容量（channel capacity），
而率–失真理论则必不可少，因为本节最后一部分
直接建立在它之上。

### 信道容量（Channel Capacity）
:label:`subsec_mdl-channel-capacity`

一条以概率 $\delta$ 独立翻转每一个比特的通信线路，能有多少信息存活下来？
一个无记忆（memoryless）*信道*（channel）由一个条件分布 $p(y\mid x)$ 指定，
它对每一个输入符号独立施加，每一个发送的符号计为信道的一次使用。我们的
翻转比特恰好就是这样一个信道，输入为 $X$、输出为 $Y$。尽管
信道噪声是固定的，发送者仍可自由选择输入分布
$p(x)$。信道的*容量*（capacity）是在所有输入分布选择上
可达到的最大互信息，以每次使用的奈特计：

$$
C=\max_{p(x)} I(X;Y).
$$
:eqlabel:`eq_mdl-channel-capacity`

一个主要发送零的发送者没有充分利用信道，因为这样的输入
一开始就几乎不携带熵。Shannon 的信道编码定理给
这个量以操作含义。把一个码的*率*（rate）定义为它每次信道使用所交付的
消息奈特数，Shannon 证明：通过对长块符号编码，
可以在任何低于 $C$ 的率上可靠传输——错误
概率要多小有多小——而在任何高于 $C$ 的率上，可靠
通信不可能
:cite:`Shannon.1948,Cover.Thomas.1999`。我们陈述这一定理而不给证明。

对这个比特翻转信道，即所谓的*二元对称信道*（binary symmetric channel），
计算容量只需一行。写下 $I(X;Y)=H(Y)-H(Y\mid X)$。
$p(y\mid x)$ 的每一行至多差一个次序都是 $(1-\delta,\delta)$，因此
无论输入分布如何，$H(Y\mid X)=H_b(\delta)$。与此同时，
$H(Y)\le\ln2$，等号成立当且仅当 $Y$ 均匀。因为
$P(Y=1)=\delta+P(X=1)(1-2\delta)$，只要 $\delta\ne\tfrac12$，输出
均匀当且仅当输入均匀。因此

$$C=\ln 2-H_b(\delta)\quad\textrm{nats per use},$$
:eqlabel:`eq_mdl-bsc-capacity`

由均匀输入达到。在 $\delta=0.1$ 时，这恢复了我们翻转比特的 $0.368$ 奈特
（其输入本来就是均匀的）；对两条串联线路
（$\delta=0.26$），容量降到 $0.120$ 奈特。在 $\delta=\tfrac12$ 时，
输出与输入独立，容量消失。在 $\delta=1$ 时，
容量回到全部 $\ln2$ 奈特，因为知道每一个比特都被反转的接收者
只需把它翻回去：噪声毁掉信息，仅限于
接收者无法预测它的程度。下面的代码先对
$\delta=0.1$ 的信道扫过输入分布，然后在均匀输入下扫过翻转
概率 $\delta$。

```{.python .input #mdl-mutual-information-channel-capacity}
inputs = (0.1, 0.3, 0.5, 0.7, 0.9)
I_in = [mutual_information(np.array([[1 - a], [a]]) * flip(0.1)) for a in inputs]
print('P(X=1):', '  '.join(f'{a:6.2f}' for a in inputs))
print('I(X;Y):', '  '.join(f'{v:6.4f}' for v in I_in))
deltas = (0.0, 0.1, 0.26, 0.5, 1.0)
C = [np.log(2) - entropy(np.array([d, 1 - d])) for d in deltas]
print('delta: ', '  '.join(f'{d:6.2f}' for d in deltas))
print('C:     ', '  '.join(f'{c:6.4f}' for c in C))
```

一个只有 $10\%$ 的时间发送 $1$ 的输入，只有 $H_b(0.1)=0.325$
奈特可提供，并且其中有 $0.146$ 通过——是均匀
输入所达到的五分之二。:numref:`fig_mdl-it-capacity-rd` 的左图把
容量作为 $\delta$ 的函数画出。神经网络自身也含有信道：
暂退法（dropout）以概率 $\alpha$ 抹掉一个特征，否则让它通过，
练习 :exref:`ex_mdl-information-theory-binary-channels`
表明一个二元特征至多能把 $(1-\alpha)\ln2$ 奈特推过它。

![Shannon 的两条操作曲线，以奈特计。左：二元对称信道的容量 $C=\ln2-H_b(\delta)$，标出翻转比特（$\delta=0.1$）与两次串联翻转（$\delta=0.26$）；以概率 $1/2$ 翻转的信道什么也不携带，而总是翻转的信道携带全部 $\ln2$。右：方差为 $\sigma_X^2=1$ 的信源的高斯率–失真函数；当 $D\to0$ 时率发散，一旦 $D$ 达到信源方差，率降到零。](../img/mdl-it-capacity-rd.svg)
:label:`fig_mdl-it-capacity-rd`

### 率–失真（Rate–Distortion）
:label:`subsec_mdl-rate-distortion`

无损压缩（lossless compression）每个符号需要 $H(X)$ 奈特
（:numref:`sec_mdl-coding-compression`），这意味着对一个
连续信源（source），精确的无损码将需要无穷多奈特。在实践中，我们通常只需要
近似重建：图像编解码器可以轻微扰动
像素，而一个学到的表征可以有意丢掉
无关细节。假定我们选择一个非负的*失真*（distortion）度量
$d(x,\hat x)\ge0$，给 $\hat x$ 重建 $x$ 的好坏打分，并允许
平均失真至多为 $D$。每个样本最少需要多少奈特？
*率–失真函数*把这一点回答为：一个编码器
$p(\hat x\mid x)$ 为了留在失真预算之内所必须保留的最小互信息：

$$
R(D)=\inf_{p(\hat x\mid x):\;\mathbb{E}[d(X,\hat X)]\le D} I(X;\hat X).
$$
:eqlabel:`eq_mdl-rate-distortion`

更紧的失真预算要求更多信息。Shannon 的率–失真
定理与信道编码定理相对，只是这里的率度量一个码
每个信源样本所花费的奈特：在任何高于
$R(D)$ 的率上运行的分组码（block code）可以达到平均失真 $D$，而任何低于 $R(D)$ 的码都不能
:cite:`Shannon.1959`。

在实践中，通常更容易把硬失真约束换成
一个惩罚，对乘子 $\lambda>0$ 在所有编码器上最小化
$I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$。每一个编码器对应失真–率平面上
位于曲线 $R(D)$ 之上或之上的一点，而
带惩罚的目标沿斜率为 $-\lambda$ 的直线保持常数。
因为 $R(D)$ 是凸的，最小值出现在一条斜率为 $-\lambda$ 的直线
从下方触及曲线之处：更大的 $\lambda$ 选择更低的失真与
更高的率。:numref:`sec_mdl-information-bottleneck` 的信息瓶颈
正是以这种拉格朗日形式表述的。

**命题（高斯率–失真）。** *对信源
$X\sim\mathcal N(0,\sigma_X^2)$，在平方误差
$d(x,\hat x)=(x-\hat x)^2$ 下，*

$$
R(D)=\frac12\log\frac{\sigma_X^2}{D}
\quad (0<D<\sigma_X^2),
\qquad R(D)=0\quad(D\ge\sigma_X^2).
$$
:eqlabel:`eq_mdl-gaussian-rd`

把这个公式对失真反解得到 $D=\sigma_X^2 e^{-2R}$：每增加
一比特的率（$\ln2$ 奈特），就把平方误差砍到四分之一。

**证明。** 下界是主要步骤，它依赖
:numref:`subsec_mdl-gaussian-max-entropy` 的一个事实：在方差为
$s^2$ 的所有密度中，高斯使微分熵最大，为 $\tfrac12\log(2\pi e s^2)$，
它随 $s^2$ 增大。取任何满足
$\mathbb{E}[(X-\hat X)^2]\le D$ 的编码器。则

$$
\begin{aligned}
I(X;\hat X)&=h(X)-h(X\mid\hat X)=h(X)-h(X-\hat X\mid\hat X)\\
&\ge h(X)-h(X-\hat X)\\
&\ge \tfrac12\log(2\pi e\sigma_X^2)-\tfrac12\log(2\pi eD)=\tfrac12\log\frac{\sigma_X^2}{D}.
\end{aligned}
$$

第二个等号成立，因为减去已知值 $\hat X$ 只是
平移条件密度而不改变其熵。第一个
不等式用到取条件不能增加熵，第二个
应用高斯最大熵界，因为重建
误差 $X-\hat X$ 的方差至多为 $\mathbb{E}[(X-\hat X)^2]\le D$。当
$D\ge\sigma_X^2$ 时，一个什么也不发送、总是输出均值 $0$ 的常数编码器
已经满足预算，因此 $R(D)=0$。

剩下要构造一个在 $D<\sigma_X^2$ 时达到该界的编码器。
设 $\sigma_X^2=1$ 并加上独立高斯噪声：$Z=X+\sigma\epsilon$，
其中 $\epsilon\sim\mathcal N(0,1)$ 且 $\sigma>0$。则
$\textrm{Cov}(X,Z)=1$ 且 $\textrm{Var}(Z)=1+\sigma^2$，给出平方
相关 $\rho_{XZ}^2=1/(1+\sigma^2)$。应用 :eqref:`eq_mdl-gaussian_mi`
得到这个编码器所保留的互信息：

$$I(X;X+\sigma\epsilon)=\tfrac12\log\left(1+\sigma^{-2}\right).$$
:eqlabel:`eq_mdl-gaussian-channel`

现在用条件均值
$\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$ 重建 $X$，这是
$X$ 对 $Z$ 的最优线性回归，斜率为 $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$。它的均方误差（mean squared error）
是条件方差 $D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$，
当 $\sigma$ 变化时扫过整个区间 $(0,1)$。因为
$\hat X$ 是 $Z$ 的一个可逆缩放，我们有
$I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$。对一般的
方差 $\sigma_X^2$，只需把 $X$ 与 $\hat X$ 重新缩放。$\blacksquare$

这个证明里用到的编码器——被独立高斯噪声污染的信号——
称为信噪比（signal-to-noise ratio）为
$\sigma^{-2}$ 的*高斯信道*（Gaussian channel），而 :eqref:`eq_mdl-gaussian-channel` 是它的容量（练习
:exref:`ex_mdl-mutual-information-gaussian-channel`）。扩散模型（diffusion model）的前向加噪
过程（:numref:`chap_diffusion`）恰好就是这样一个
信道：无论数据分布如何，一个被加噪到
信噪比 $s$ 的坐标，关于其干净值至多携带 $\tfrac12\log(1+s)$ 奈特。下面的代码在
$\sigma^2=1/9$、$1$ 与 $3$（对应 $D=0.1$、$0.5$ 与 $0.75$）上，
用一百万个样本模拟这个编码器，并核对其平方误差。

```{.python .input #mdl-mutual-information-rate-distortion}
rng = np.random.default_rng()
x = rng.standard_normal(1_000_000)
for s2 in (1 / 9, 1.0, 3.0):                              # sigma^2
    z = x + np.sqrt(s2) * rng.standard_normal(x.size)     # encoder
    x_hat = z / (1 + s2)                                  # E[X | Z]
    D = s2 / (1 + s2)
    mse = np.mean((x - x_hat)**2)
    print(f'sigma^2 = {s2:5.3f}: D = {D:.3f}, MSE {mse:.3f}, '
          f'I(X;Z) = R(D) = {0.5 * np.log(1 + 1 / s2):.3f} nats')
```

经验平方误差与 $D$ 相符到千分之几以内：
失真 $D=0.1$ 每个样本花费 $1.15$ 奈特，$D=0.5$ 花费 $0.35$ 奈特
（半个比特），$D=0.75$ 花费 $0.14$ 奈特。

记住，这个有噪编码器是作为互信息达到 $R(D)$ 的，
还不是作为实际文件大小。一个实用的码必须把样本映射到离散
比特串，并且只有通过对长块样本联合编码，它才接近率–失真曲线。任何一次量化一个样本的标量码
都严格停在曲线之上。最简单的例子只保留
$X$ 的符号：它花费 $\ln2=0.693$ 奈特，并重建 $\pm\sqrt{2/\pi}$（$|X|$ 的均值），
招致平方误差 $1-2/\pi=0.363$，而
率–失真曲线对那份失真只要求 $0.506$ 奈特。

:numref:`fig_mdl-it-capacity-rd` 的右图给出完整曲线。当
$D\to0$ 时，所需的率无界攀升——反映一个连续变量的精确拷贝里有无穷
信息——并且一旦
$D$ 达到 $\sigma_X^2$，率降到 $0$。$D=0$ 附近那次陡峭攀升解释了为什么现代图像
生成器在建模之前先压缩图像：最精细、几乎
不可察觉的像素细节消耗了绝大部分比特，因此
:numref:`sec_diffusion-latent` 把它们交给一个自编码器（autoencoder）。

## 信息瓶颈（The Information Bottleneck）
:label:`sec_mdl-information-bottleneck`

一个好的表征应当留下能预测标签的部分，并丢掉其余。
乍看之下，丢掉任何东西似乎都适得其反，因为
数据处理不等式告诉我们，扔掉信息从不能
改进贝叶斯最优（Bayes-optimal）预测器。然而在实践中，无关细节
有真实的代价。一张狗的照片也编码了光照、草坪，
以及狗碰巧站在画面里的位置。存储所有这些细微差别
要多花奈特，而在有限多张图像上训练的分类器很容易
把它们误当成标签的真正线索。信息瓶颈
用两个互信息形式化这一取舍：它是一个
率–失真问题，其中标签本身定义失真。

### 瓶颈目标（The Bottleneck Objective）

设 $Z$ 是由随机编码器
$p(z\mid x)$ 生成的输入 $X$ 的一个表征，并设 $Y$ 是目标标签。当 $Z$ 连续时，
编码器必须是随机的，因为一个确定性映射通常会给出
$I(X;Z)=\infty$（:numref:`subsec_mdl-mi-gaussian`）。*信息瓶颈*
:cite:`Tishby.Pereira.Bialek.1999` 寻求一个表征 $Z$，它
尽可能少地保留 $X$，同时尽可能多地保留关于 $Y$ 的信息：

$$\min_{p(z \mid x)}\; I(X; Z) - \beta\, I(Y; Z).$$
:eqlabel:`eq_mdl-ib_lagrangian`

这里 $I(X;Z)$ 是率——表征关于输入保留了多少信息——
而由 $\beta>0$ 加权的 $I(Y;Z)$，是它关于标签保留的信息。
因为编码器只看见 $X$，这些变量构成一条马尔可夫
链 $Y\to X\to Z$，数据处理不等式约束
$I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$。一个表征关于标签所知道的，
从不能多于输入，也不能在不保留输入信息的情况下预测得好。

乘子 $\beta$ 支配这一取舍，它的两个极端很容易
理解。每当 $\beta\le1$，什么也不保留就是最优的：由上面的不等式，
$I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$，而一个完全忽略 $X$ 的常数编码器
达到 $I(X;Z)=I(Y;Z)=0$。当常数
编码器最优时，我们说瓶颈*坍缩*。反过来，当 $\beta$
变大时，标签项占主导，编码器保留任何有助于
预测 $Y$ 的东西。在那个极限下，$I(Y;Z)$ 接近其天花板 $I(X;Y)$，并且
表征接近一个*最小充分统计量*（minimal sufficient statistic）：仍能像 $X$ 本身一样好地预测 $Y$ 的、
$X$ 的最粗摘要。当然，当
编码器被限制在一个参数族里——每一个神经网络都是如此——
它可能停在那道天花板之前。

**命题（作为率–失真问题的瓶颈）。** *若
$Y\to X\to Z$ 是一条马尔可夫链，则*

$$
I(Y;Z)=I(X;Y)-\mathbb{E}_{(x,z)\sim P_{X,Z}}\Big[D_{\textrm{KL}}\big(p(y\mid x)\,\|\,p(y\mid z)\big)\Big].
$$
:eqlabel:`eq_mdl-ib-as-rd`

**证明。** 用链式法则按两种顺序展开 $I(Y;X,Z)$：
$I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$。马尔可夫性质给出
$I(Y;Z\mid X)=0$。把剩下的条件互信息写成 KL
形式得到
$I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$，
而马尔可夫性质把 $p(y\mid x,z)$ 简化为 $p(y\mid x)$。
$\blacksquare$

把 :eqref:`eq_mdl-ib-as-rd` 代入目标，就把
:eqref:`eq_mdl-ib_lagrangian` 变成
$I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$，其中失真为
$d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$。因为最后一项
$\beta I(X;Y)$ 不依赖编码器，信息瓶颈
恰好是一个率–失真问题的拉格朗日形式。它不要求
设计者手工打造一个失真度量，标签自动提供它：
每当码 $z$ 像 $x$ 一样准确地预测 $Y$，$z$ 就是 $x$ 的忠实表征。
不过，与普通率–失真不同，
这个失真通过 $p(y\mid z)$ 依赖编码器本身，
使优化困难得多。

### 高斯信息瓶颈（The Gaussian Information Bottleneck）
:label:`subsec_mdl-gaussian-bottleneck`

在一种特殊设定里，信息瓶颈中的每一个量都可以
用闭式解出 :cite:`Chechik.Globerson.Tishby.ea.2005`。取 $(X, Y)$
为我们 $\rho = 0.9$ 的高斯对，对此 $I(X; Y) = 0.830$ 奈特，并
使用 :numref:`subsec_mdl-rate-distortion` 的加性噪声编码器：

$$
Z = X + \sigma\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1),
$$

仅由噪声尺度 $\sigma$ 参数化。率 $I(X;Z)$ 已经由
:eqref:`eq_mdl-gaussian-channel` 给出。对标签，
$\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$ 且 $\textrm{Var}(Z)=1+\sigma^2$，
因此 $\rho_{YZ}^2=\rho^2/(1+\sigma^2)$。应用 :eqref:`eq_mdl-gaussian_mi`
得到两个互信息：

$$
I(X; Z) = \tfrac{1}{2}\log\left(1 + \sigma^{-2}\right), \qquad
I(Y; Z) = -\tfrac{1}{2}\log\left(1 - \frac{\rho^2}{1 + \sigma^2}\right).
$$
:eqlabel:`eq_mdl-gaussian-ib-info`

当 $\sigma$ 从 $\infty$ 降到 $0$ 时，表征光滑地
从对 $X$ 一无所知走到精确知道 $X$，并且它的标签
信息从 $0$ 升到数据处理天花板 $0.830$ 奈特。

为了直接看见这一取舍，写下 $u=I(X;Z)$ 表示率（把
$R$ 留给率–失真函数 $R(D)$）。反解
:eqref:`eq_mdl-gaussian-ib-info` 得到 $\sigma^{-2}=e^{2u}-1$，从而
$1/(1+\sigma^2)=1-e^{-2u}$，把标签信息直接表示成率的函数：

$$
I(Y;Z)=-\tfrac12\log\big(1-\rho^2(1-e^{-2u})\big),\qquad
\frac{d\,I(Y;Z)}{du}=\frac{\rho^2}{\rho^2+(1-\rho^2)\,e^{2u}}.
$$

该导数从 $u=0$ 处的 $\rho^2$ 单调下降趋向 $0$，因此
曲线严格凹。以斜率 $\rho^2=0.81$ 离开原点，
第一奈特的输入信息至多买到 $0.81$ 奈特的标签信息，
并且随后每一奈特的收益递减，因为 $I(Y;Z)$ 接近
$I(X;Y)$。:citet:`Chechik.Globerson.Tishby.ea.2005` 证明，对一个高斯
对，没有任何编码器，无论线性还是非线性，能超过这条曲线，因此它是精确的
最优前沿；我们使用该结果而不给证明。对任何选定的 $\beta$，
拉格朗日量的极小化者沿这条
前沿选出单独一个*工作点*（operating point）。

**命题（工作点与坍缩）。** *在 $\rho^2<1$ 的高斯瓶颈里，
拉格朗日量 $u-\beta\,I(Y;Z)$ 关于 $u$ 是凸的，在
$u=0$ 处导数为 $1-\beta\rho^2$。对 $\beta\le1/\rho^2$，其最小值是
$u=0$，即常数编码器。对 $\beta>1/\rho^2$，极小化者及其标签
信息是*

$$
u^*=\frac12\log\frac{\rho^2(\beta-1)}{1-\rho^2},\qquad I(Y;Z)^*=\frac12\log\frac{\beta-1}{\beta(1-\rho^2)}.
$$
:eqlabel:`eq_mdl-ib-threshold`

**证明。** 因为 $I(Y;Z)$ 关于 $u$ 是凹的，拉格朗日量 $u-\beta I(Y;Z)$
是凸的，导数为 $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$。在 $u=0$ 处，
该导数等于 $1-\beta\rho^2$。每当 $\beta\rho^2\le1$，
导数在 $u=0$ 处非负并且严格递增，因此在
$u\ge0$ 上的最小值出现在 $u=0$。否则，令导数为零得到
$\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$，或
$e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$。把
$\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ 代入
$I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ 得到第二个表达式。
$\blacksquare$

先前，一般的数据处理论证保证了
$\beta\le1$ 时的坍缩。对 $\rho=0.9$ 的高斯对，坍缩实际上一直延伸到
$\beta\le1/\rho^2=1.235$。低于该阈值时，每一奈特的率
给目标加上 $1$，同时至多把它减少 $\beta\rho^2\le1$，
因为前沿的斜率从不超过其初始值 $\rho^2$。高于
该阈值时，增大 $\beta$ 使工作点沿前沿向上滑向天花板：
$\beta=2$ 给出 $u^*=\tfrac12\ln(0.81/0.19)=0.725$ 奈特的
率与 $0.484$ 奈特的标签信息，而 $\beta=16$ 达到 $2.079$
与 $0.798$ 奈特。:numref:`fig_mdl-ib-tradeoff` 在*信息平面*（information plane）里画出这条前沿及其
工作点，横轴为率 $I(X;Z)$，
纵轴为标签信息 $I(Y;Z)$。

![$\rho = 0.9$ 的高斯瓶颈的信息平面。凹前沿描出每一个率 $I(X;Z)$ 上可达到的最大 $I(Y;Z)$；其上的阴影区域不可行，虚线天花板是数据处理极限 $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ 奈特。前沿以斜率 $\rho^2$ 离开原点，乘子选出斜率等于 $1/\beta$ 的点；对 $\beta\le1/\rho^2\approx1.23$，该点坍缩到原点。](../img/mdl-it-ib-tradeoff.svg)
:label:`fig_mdl-ib-tradeoff`

如此尖锐的相变（phase transition）值得数值核对：命题
预测最优编码器在 $\beta=1.2$ 时什么也不保留，而在 $\beta=1.25$ 时已经保留
信息。下面，我们在 $4{,}001$ 个噪声尺度的网格上直接最小化拉格朗日量，
而不调用闭式解。

```{.python .input #mutual-information-ib-plane}
rho = 0.9
sigma = np.logspace(-2, 2, 4001)                  # encoder Z = X + sigma eps
I_xz = 0.5 * np.log(1 + sigma**-2)
I_yz = -0.5 * np.log(1 - rho**2 / (1 + sigma**2))
for beta in (1.2, 1.25, 1.5, 2, 4, 16):
    i = np.argmin(I_xz - beta * I_yz)             # Lagrangian on the grid
    u = (0.5 * np.log(rho**2 * (beta - 1) / (1 - rho**2))
         if beta * rho**2 > 1 else 0.0)           # closed-form optimum
    print(f'beta = {beta:5.2f}: I(X;Z) grid {I_xz[i]:.3f}, closed form {u:.3f};'
          f' I(Y;Z) = {I_yz[i]:.3f}')
```

网格搜索与闭式解相符到千分之一奈特，
确认坍缩阈值恰好落在命题所预测之处：在
$\beta=1.2$ 时常数编码器最优，而到 $\beta=1.25$ 时
编码器已经保留 $0.032$ 奈特。注意，这个噪声尺度为 $\sigma$ 的同一编码器，
也在平方误差 $D=\sigma^2/(1+\sigma^2)$ 处达到率–失真曲线 $R(D)$。
率–失真按它重建 $X$ 的好坏来评判编码器，
而信息瓶颈按它预测 $Y$ 的好坏来评判。

### 变分信息瓶颈（The Variational Information Bottleneck）
:label:`subsec_mdl-variational-bottleneck`

对一个高斯对，我们可以解析地计算瓶颈目标里的两个互信息。
在真实数据上二者都算不出来，因为真实
联合分布未知：我们观测到的只是样本 $(x,y)$，配上
我们自己选择的编码器 $p(z\mid x)$。*变分信息瓶颈*
:cite:`Alemi.Fischer.Dillon.ea.2017` 通过把每一个互信息换成
一个可从样本估计的、可处理的界，使目标变得可训练。

对标签项，我们所需的界已经有了。引入一个解码器
$q(y\mid z)$（一个从表征预测标签的分类器），其
交叉熵损失为 $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$。把损失
证书 :eqref:`eq_mdl-info-certificate` 用到一对 $(Z,Y)$，立刻
得到 $I(Y;Z)\ge H(Y)-L_Z$。

因为我们想*最小化*率 $I(X;Z)$，我们需要的是它的一个上界。
把率写成条件形式
:eqref:`eq_mdl-mi-conditional-form`，
$I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$。虽然
编码器 $p(z\mid x)$ 已知，聚合边缘 $p(z)$ 却未知，因为它
把 $p(z\mid x)$ 对未知的数据分布取平均。用我们任选的
任何固定先验密度 $r(z)$ 替换 $p(z)$，例如标准正态。利用恒等式
$\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$
并对 $x$ 与 $z$ 取期望，得到

$$\mathbb{E}_x\Big[D_{\textrm{KL}}\big(p(z\mid x)\,\|\,r(z)\big)\Big]=I(X;Z)+D_{\textrm{KL}}\big(p(z)\,\|\,r(z)\big)\;\ge\;I(X;Z).$$
:eqlabel:`eq_mdl-vib-rate-bound`

我们所选先验 $r$ 与真实边缘 $p(z)$ 之间的任何失配，只会
抬高率的界；练习 :exref:`ex_mdl-mutual-information-vae-rate`
对一个高斯编码器显式计算这一间隙。把两个界合在一起
表明，:eqref:`eq_mdl-vib-rate-bound` 左边的 KL 项
加上 $\beta L_Z$，在相差常数 $\beta H(Y)$ 的意义下给瓶颈目标
:eqref:`eq_mdl-ib_lagrangian` 定上界。因为两项
都是对训练例子的简单期望，神经网络可以用随机梯度下降（stochastic gradient descent）直接最小化这个界。

任何训练过变分自编码器（variational autoencoder）的人都会立刻认出
:eqref:`eq_mdl-vib-rate-bound` 的左边。变分自编码器
（:numref:`sec_diffusion-latent`）恰好就是同一套构造，只是
输入充当它自己的标签：一个编码器 $p(z\mid x)$、一个固定先验 $r(z)$，
以及一个从 $z$ 重建 $x$、而不是预测单独类别标签的解码器。
它的训练损失是重建误差加上一个加权的 KL
惩罚。从我们的视角看，那个 KL 惩罚是率的一个上界，
给潜在码关于输入能存储多少奈特封顶，而
重建误差扮演失真的角色。只有取舍权重的放置
不同：:eqref:`eq_mdl-ib_lagrangian` 把保留的信息乘以 $\beta$，
而变分自编码器把权重放在 KL 率项上，因此那里大的 KL 权重
对应这里小的 $\beta$。

解码器的交叉熵损失以及对先验的 KL 散度，是本节里
仅凭样本就能求值的仅有的量——给出一个互信息的下界，
以及另一个的上界。我们计算过的每一个
其他数字，都依赖知道联合分布，而对真实图像或文本我们
从来没有它。在 :numref:`sec_mdl-mi-estimation`，我们追问
仅凭样本能估计出关于互信息的多少。

## 小结

互信息是联合分布与其边缘乘积之间的 KL 散度，
$I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$；它当且仅当
$X$ 与 $Y$ 独立时消失，并且在任一变量的可逆
重参数化下保持不变。与线性相关不同，它检测
非线性依赖——即使 $X$ 与 $Y=X^2+0.3\epsilon$ 的相关为零，
仍给它们记上 $1.14$ 奈特。由数据处理不等式，顺序
处理不能创造信息，尽管神经网络的层可以
重新排列已有信息，使分类器更容易读出。
Fano 不等式把任何目标错误率变成对
互信息的最低要求，而任何概率模型的交叉熵损失 $L$
认证 $I(X;Y)\ge H(Y)-L$。Shannon 的信道容量与率–失真
函数分别作为互信息对输入的最大值、以及对有损编码器的最小值而出现。
最后，信息瓶颈
$\min I(X;Z)-\beta I(Y;Z)$ 把表征学习写成一个率–失真
问题，其失真由标签提供：对一个高斯对，它
一直坍缩到 $\beta$ 超过 $1/\rho^2$，而在其变分形式里，它的
率惩罚变成变分自编码器熟悉的 KL 正则项。

## 练习

1. [code] **稀有对与点互信息（PMI）。** 点互信息
   :eqref:`eq_mdl-pmi_def` 用两个词的频率校正共现计数
   （:numref:`subsec_mdl-pmi`）。
    1. 证明
       $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$。这两个界
       各自何时达到？
    1. 把 `counts` 扩展第四个第一个词 *sri* 与第四个第二个词
       *lanka*，它们只出现在二元语法 "sri lanka" 里，计数为 $2$。
       重新计算 "new york"、"machine learning"、"the day" 与
       "sri lanka" 的 pmi，并以计数 $1$ 再做一遍。零计数给出
       $\textrm{pmi} = -\infty$，并使 `(p * pmi).sum()` 返回 `nan`，因此
       像 `mutual_information` 那样，把求和限制在非零格子上。
    1. 比较 "new
       york" 与 "sri lanka" 对 $I(X;Y)$ 的贡献 $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$。然后给每一个计数加 $1$，
       并重新计算两个 pmi 值。你会用这些分数中的哪一个来给
       搭配排序，为什么？
   :exlabel:`ex_mdl-mutual-information-rare-pairs`

1. **信息与可用信息。** 标签 $Y$ 是一个公平比特。
   给定 $Y = 0$ 时，输入 $X \in \mathbb{R}^2$ 在半径为
   $1$ 的圆上均匀；给定 $Y = 1$ 时，它在半径为 $2$ 的圆上均匀。
   一个表征计算 $Z = \|X\|^2$。
    1. 证明 $I(Y;Z) = I(Y;X) = \ln 2$，尽管 $x \mapsto \|x\|^2$
       不可逆。:numref:`subsec_mdl-dpi` 的数据处理
       不等式中，哪一条等号条件成立？
    1. 证明没有任何线性分类器
       $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ 能把
       每一个输入都分类正确，而对 $Z$ 的一个阈值可以。
    1. 网络的各层构成一条马尔可夫链
       $X \to Z_1 \to Z_2 \to \cdots$。证明任何种类的、读取 $Z_\ell$ 的最佳
       分类器的错误，不能随 $\ell$
       增大而下降。拟合到 $Z_\ell$ 的线性分类器的准确率却常常
       随 $\ell$ 上升。为什么没有矛盾？
    1. :citet:`Xu.Zhao.Song.ea.2020` 度量一族
       预测器 $q(y \mid x)$ 所能提取的信息。设
       $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$，
       并设 $H_{\mathcal{V}}(Y)$ 是对 $\mathcal{V}$ 中忽略其输入的预测器
       取的同一下确界。*可用信息*是

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       设 $\mathcal{V}$ 是在给定输入上的逻辑回归（logistic regression）。证明
       $I_{\mathcal{V}}(X \to Y) = 0$ 且 $I_{\mathcal{V}}(Z \to Y) = \ln 2$。
       对 $X$，利用期望逻辑损失关于
       $(\mathbf{w}, b)$ 是凸的，并且当 $\mathbf{w}$ 被旋转时不变。$I_{\mathcal{V}}$ 违反了
       :numref:`subsec_mdl-dpi` 的哪一条不等式？
   :exlabel:`ex_mdl-mutual-information-usable-information`

1. **协同与韦恩图。** 设 $X$ 与 $Y$ 是独立的公平
   比特，并设 $Z = X \oplus Y$ 是它们的异或，对此本节
   算出了 $I(X;Y) = 0$ 与 $I(X;Y \mid Z) = \ln 2$。
    1. 马尔可夫链 $X \to Z \to Y$、$X \to Y \to Z$ 与
       $Y \to X \to Z$ 中哪些成立？数据处理不等式
       因此对这个三元组说了什么？
    1. 在 :numref:`fig_mdl-mi-overlap` 的三变量版本里，三个圆盘
       共有的面积将是*交互信息*（interaction information）
       $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$。证明
       $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$，
       并推出 $I(X;Y;Z)$ 关于它的三个自变量对称。
    1. 对 (a) 的三元组，以及对一个公平比特的三份拷贝
       $X = Y = Z$，求 $I(X;Y;Z)$。这两个值对熵的
       三圆盘图意味着什么？

   *改编自 Thomas M. Cover 与 Joy A. Thomas，
   [Elements of Information Theory, 2nd ed.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959)，
   练习 2.25，以及 David J. C. MacKay，
   [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf)，
   练习 8.8。*
   :exlabel:`ex_mdl-mutual-information-synergy-conditioning-can-create`

1. [code] **由 $f$-散度（$f$-divergence）得到数据处理。** 对任何把输入映射到随机输出的信道
   $\kappa$，以及输入的任何两个
   分布 $P$ 与 $Q$，输出分布对每一个 $f$-散度（$f$-divergence）都满足
   $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$
   （:numref:`subsec_mdl-f-div-data-processing`）。KL 散度与
   $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ 是其中两个。
    1. 设 $X\to Y\to Z$ 是一条马尔可夫链。取 $P=P_{X,Y}$、
       $Q=P_X\otimes P_Y$，以及把 $(x,y)$ 映射到
       $(x,z)$、其中 $z\sim p(z\mid y)$ 的信道 $\kappa$。证明 $P\kappa=P_{X,Z}$ 且
       $Q\kappa=P_X\otimes P_Z$，并推出 $I(X;Z)\le I(X;Y)$。
    1. 这条路线没有给出本节数据处理命题的哪一部分？
    1. 对概率为 $0.1$ 与 $0.2$ 的两次串联翻转，
       在第二次翻转之前与之后，计算每一张联合
       表相对其边缘乘积的 KL 散度与 $\chi^2$ 散度。
    1. 证明对一个公平输入穿过概率为
       $\delta$ 的翻转信道，$\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$，并
       核对你在 (c) 里的数字。推出再以
       概率 $\delta'$ 翻转一次，会把这个散度乘以
       $(1-2\delta')^2$，这里是 $0.36$。(c) 里的比值 $I(X;Z)/I(X;Y)$
       是同一个因子吗？
   :exlabel:`ex_mdl-mutual-information-dpi-from-f-divergence`

1. **Fano 与一个逆命题。** ● Fano 不等式 :eqref:`eq_mdl-fano` 从下方给
   任何对有 $k$ 个取值的标签 $Y$ 的估计 $\hat Y = g(X)$ 的错误定界。
    1. 设 $\hat Y(x) = \arg\max_y p(y \mid x)$ 是最可能的标签。
       证明它的错误满足 $P_e \leq 1 - e^{-H(Y \mid X)}$。用
       $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$ 从下方给
       $\max_y p(y \mid x)$ 定界，然后对
       $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$ 用一次
       Jensen 不等式（Jensen's inequality）。
    1. 一个观测 $X$ 关于一个平衡的
       $10{,}000$ 类标签 $Y$ 携带 $I(X;Y) = 9$ 奈特。用 :eqref:`eq_mdl-fano` 与 (a)
       把最佳分类器的错误夹在一个区间里。不等式
       :eqref:`eq_mdl-fano` 对 $P_e$ 没有闭式解，因此用数值
       求解。这个区间的宽度，对从互信息预测下游错误率
       说明了什么？
   :exlabel:`ex_mdl-mutual-information-fano-converse`

1. **损失证书与 Fano。** 一个 $k=10$ 个平衡
   类别的分类器，测试错误为 $P_e=0.08$，测试损失为 $L=0.30$ 奈特。
    1. Fano 不等式 :eqref:`eq_mdl-fano`
       认证多少奈特的 $I(X;Y)$，损失证书
       :eqref:`eq_mdl-info-certificate` 又认证多少？
    1. 对任何错误概率为 $P_e$ 的估计 $\hat Y=g(X)$，令
       模型 $q(y\mid x)$ 把概率 $1-P_e$ 放在 $y=g(x)$ 上，并把
       $P_e$ 均匀摊到其余 $k-1$ 个标签上。证明它的交叉熵
       损失是 $H_b(P_e)+P_e\log(k-1)$，并推出 Fano 不等式
       就是这个模型的损失证书。:numref:`subsec_mdl-loss-certificate` 里求值的四个模型中，
       它是哪一个？
    1. (a) 的分类器报告的损失，小于 (b)
       由其决策构造的模型。它的置信度必须怎样，才会
       发生这种情况？给出一对二元标签的 $(X,Y)$，以及一个错误率为
       $P_e$、认证多于 Fano 不等式的模型。
   :exlabel:`ex_mdl-mutual-information-certificate-and-fano`

1. **二元信道。** ● 以奈特为单位，使用二元熵 $H_b$。
    1. 一个 *Z 信道*（Z-channel）让 $0$ 原样通过，并以概率 $\tfrac12$ 把 $1$ 变成 $0$。
       把 $I(X;Y)=H(Y)-H(Y\mid X)$ 作为
       $a=P(X=1)$ 的函数计算，并证明它在 $a=\tfrac25$ 处最大，那里它
       等于 $\ln\tfrac54$ 奈特。为什么最佳输入发送那个不可靠
       符号的时间少于一半，又为什么不是从不发送？
    1. 一个特征取值 $\pm 1$，并以比率 $\alpha$ 穿过暂退法，
       暂退法以概率 $\alpha$ 把它换成 $0$，
       否则重新缩放。证明这个*二元擦除信道*（binary erasure channel）
       的容量是 $(1 - \alpha)\ln2$ 奈特。
    1. 找出使二元对称
       信道与 $\alpha = 0.5$ 的暂退法具有相同容量的翻转概率 $\delta$。为什么
       一个被翻转的比特比一个被擦除的比特更耗费容量？
   :exlabel:`ex_mdl-information-theory-binary-channels`

1. **高斯信道。** 设 $Y=X+N$，其中噪声
   $N\sim\mathcal N(0,\sigma_N^2)$ 与 $X$ 独立，并设输入
   服从功率约束 $\mathbb{E}[X^2]\le P$。
    1. 证明对任何有密度的输入，$I(X;Y)=h(Y)-h(N)$。
    1. 在方差为 $s^2$ 的密度中，高斯有最大的
       微分熵 $\tfrac12\log(2\pi e s^2)$。用这一点证明
       $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$，并推出
       容量是 $C=\tfrac12\log(1+P/\sigma_N^2)$，由一个
       高斯输入达到。
    1. 在信噪比 $P/\sigma_N^2=1,10,100$ 处求 $C$，
       分别以奈特与比特计。证明在高信噪比时，每一次
       把 $P$ 加倍大约增加 $\tfrac12\ln2$ 奈特，即半个比特。
    1. 一个扩散模型把数据的一个坐标 $X$（已缩放使
       $\mathbb{E}[X^2]=1$）换成 $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$，其中
       $0<a<1$，并且独立的 $\epsilon\sim\mathcal N(0,1)$。证明无论 $X$ 的分布如何，
       加噪后的坐标关于 $X$ 至多携带 $\tfrac12\log\frac{1}{1-a}$ 奈特，
       并在 $a=0.5$ 与 $a=0.01$ 处求该界。对哪些数据它被达到？
   :exlabel:`ex_mdl-mutual-information-gaussian-channel`

1. **变分自编码器的率界。** 设
   $X\sim\mathcal N(0,1)$，设编码器为 $Z=X+\sigma\epsilon$，如
   :numref:`subsec_mdl-gaussian-bottleneck`，从而
   $p(z\mid x)=\mathcal N(z;x,\sigma^2)$，并设先验为
   $r=\mathcal N(0,1)$。使用
   $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$。
    1. 计算 :eqref:`eq_mdl-vib-rate-bound` 的三项并核对该恒等式。在 $\sigma=1$ 时，
       KL 惩罚把率高估了多少奈特？
    1. 把码重新缩放为 $Z'=Z/\sqrt{1+\sigma^2}$。证明
       $I(X;Z')=I(X;Z)$，并且该界现在成为等式。
    1. 率不依赖码的单位，而界依赖。
       对给定的编码器，哪一个先验 $r$ 使该界成为等式？因此，
       最小化 KL 惩罚除了降低码的率之外，还对码做了什么？
   :exlabel:`ex_mdl-mutual-information-vae-rate`

[讨论](https://d2l.discourse.group/t/36836)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.6]{.kicker}

互信息与信息瓶颈（Mutual Information and the Information Bottleneck）<br>**依赖 · 点互信息（PMI） · 数据处理 · Fano 不等式 · 信道容量 · 率–失真 · 信息瓶颈（IB）**
:::
:::

::: {.slide title="相关为何错过非线性依赖（Why Correlation Misses Nonlinear Dependence）"}
[动机：零相关，高信息（Motivation: Zero Correlation, High Information）]{.kicker}

线性相关 $\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ 只检测直线关系。考虑 $X \sim \mathcal{N}(0, 1)$ 以及有噪抛物线 $Y = X^2 + 0.3\epsilon$，其中 $\epsilon \sim \mathcal{N}(0, 1)$：

![](../img/mdl-it-mi-corr-vs-mi.svg){width=100%}

- 因为 $X^3$ 关于零对称，$\textrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$ $\implies$ $\rho(X, Y) = 0$，然而知道 $X$ 就把 $Y$ 钉在标准差 $0.3$ 之内，并共享 **$1.14\text{ nats}$**——多于 $\rho = 0.9$ 的二元高斯（$0.83\text{ nats}$）。
:::

::: {.slide title="翻转比特上的联合熵与条件熵（Joint and Conditional Entropy on the Flipped Bit）"}
[运行基准：二元对称信道（Running Benchmark: Binary Symmetric Channel）]{.kicker}

::: {.cols .vc}
::: {.col}
设 $X \in \{0, 1\}$ 是一个公平比特（$H(X) = \ln 2 \approx 0.693\text{ nats}$），以概率 $\delta = 0.1$ 被翻转得到 $Y$：

$$p_{X,Y} = \begin{pmatrix} 0.45 & 0.05 \\ 0.05 & 0.45 \end{pmatrix}, \qquad H(X, Y) = H(X) + H(Y \mid X)$$

- **条件熵与联合熵：** 每一行有 $H(Y \mid X = x) = H_b(0.1) = 0.325\text{ nats}$，因此 $H(X, Y) = 0.693 + 0.325 = 1.018\text{ nats}$ 且 $I(X; Y) = 0.693 - 0.325 = 0.368\text{ nats}$。
:::

::: {.col .fig}
@fig:ch37-info-bsc-flipped-bit
:::
:::
:::

::: {.slide title="互信息：相对独立性的 KL 散度（Mutual Information: KL Divergence from Independence）"}
[核心定义（Core Definition）]{.kicker}

若 $X$ 与 $Y$ 独立，它们的联合分布就会是边缘的乘积 $P_X \otimes P_Y$。**互信息**是从真实联合分布到独立乘积的 KL 散度：

$$I(X; Y) = D_{\textrm{KL}}\big(P_{X,Y} \,\|\, P_X \otimes P_Y\big) = \mathbb{E}_{(x, y) \sim P_{X,Y}}\!\left[\log\frac{p_{X,Y}(x, y)}{p_X(x)\,p_Y(y)}\right]$$

- **在翻转比特上的计算（$\delta = 0.1$）：** 独立乘积在每一格里放 $0.25$，因此 $p_{X,Y}/(p_X p_Y)$ 在一致的对角线上（权重 $0.9$）等于 $0.45/0.25 = 1.8$，在非对角线上（权重 $0.1$）等于 $0.05/0.25 = 0.2$：
  $$I(X; Y) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.529 - 0.161 = 0.368\text{ nats} \approx 0.531\text{ bits}$$
- **条件 KL 视角（逐行）：** 因为 $\frac{p_{X,Y}(x, y)}{p_X(x)p_Y(y)} = \frac{p(y \mid x)}{p_Y(y)}$，$I(X; Y) = \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(p(y \mid x) \,\|\, p_Y(y))\big]$ 度量观测到 $x$ 把 $Y$ 推离其边缘先验 $p_Y$ 有多远。
:::

::: {.slide title="对称性、非负性与熵的重叠（Symmetry, Non-Negativity, and Entropy Overlap）"}
[基本恒等式（Fundamental Identities）]{.kicker}

互信息如何与各自的熵、联合熵与条件熵相连？

::: {.cols .vc}
::: {.col}
- **非负性与独立性：** 由 Gibbs 不等式，$I(X; Y) = I(Y; X) \ge 0$，并且 $I(X; Y) = 0 \iff P_{X,Y} = P_X \otimes P_Y$（$X$ 与 $Y$ 独立）。
- **三种等价的熵分解：** 展开 $\log\frac{p(x,y)}{p(x)p(y)}$ 得到：
  $$I(X; Y) = H(X) + H(Y) - H(X, Y)$$
  $$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$
- **不确定性减少：** 在翻转比特上，观测到 $X$ 把 $Y$ 的不确定性削减 $0.693 - 0.325 = 0.368\text{ nats}$。
:::

::: {.col .fig}
![](../img/mdl-it-mi-overlap.svg){width=100%}
:::
:::
:::

::: {.slide title="在代码里核对离散互信息（Verifying Discrete Mutual Information in Code）"}
[KL 形式对熵的减少（KL Form vs. Entropy Reduction）]{.kicker}

在 $2 \times 2$ 翻转比特表上同时求 KL 散度公式与条件熵减少 $H(Y) - H(Y \mid X)$，确认 $I(X; Y) = 0.3681\text{ nats}$（$0.531\text{ bits}$）：

@-mutual-information-joint-conditional[1-14]
:::

::: {.slide title="在代码里核对离散互信息（续）（Verifying Discrete Mutual Information in Code (cont.)）"}
[KL 形式对熵的减少（KL Form vs. Entropy Reduction）]{.kicker}

联合表与两个辅助函数就位之后，边缘给出 $H(Y \mid X)$，通往 $I(X; Y)$ 的两条路线一致：

@mutual-information-joint-conditional[16-]
:::

::: {.slide title="二元高斯对的互信息（Mutual Information of a Bivariate Gaussian Pair）"}
[连续空间里的精确闭式（Exact Closed Form in Continuous Space）]{.kicker}

::: {.cols .vc}
::: {.col}
对相关系数 $\rho \in (-1, 1)$ 的二元高斯对 $(X, Y)$，以 $X$ 为条件把 $Y$ 的方差从 $\sigma_Y^2$ 削减到 $\sigma_Y^2(1 - \rho^2)$：

$$I(X; Y) = h(Y) - h(Y \mid X) = -\frac{1}{2}\log(1 - \rho^2)$$

- **未解释方差定律：** 只依赖 $1 - \rho^2$（$\rho = 0$ 时 $0$ 奈特，$\rho = 0.9$ 时 $0.830$ 奈特，$\rho = 0.99$ 时 $1.959$ 奈特，并且当 $\rho \to \pm 1$ 时为 $\infty$）。
:::

::: {.col .fig}
@fig:ch37-info-bivariate-gaussian-mi
:::
:::
:::

::: {.slide title="点互信息与搭配（Pointwise Mutual Information and Collocations）"}
[局部吸引对排斥（Local Attraction vs. Repulsion）]{.kicker}

$I(X; Y)$ 对所有成对结果取平均，而单独一对 $(x, y)$ 的对数比是**点互信息**：

$$\textrm{pmi}(x, y) = \log\frac{p_{X,Y}(x, y)}{p_X(x)\,p_Y(y)}, \qquad I(X; Y) = \mathbb{E}_{(x, y) \sim P_{X,Y}}\big[\textrm{pmi}(x, y)\big]$$

- 除以边缘频率 $p_X(x)p_Y(y)$，把真正的词搭配（*new york*、*machine learning*）与仅仅因为二者都很常见而共现的词（*the day*）分开：

@!mutual-information-pmi-corpus
:::

::: {.slide title="在有噪抛物线上求非线性互信息（Evaluating Nonlinear MI on the Noisy Parabola）"}
[一维求积对高斯上界（1D Quadrature vs. Gaussian Upper Bound）]{.kicker}

对 $X \sim \mathcal{N}(0, 1)$ 与 $Y = X^2 + 0.3\epsilon$（$\rho = 0$），以 $X = x$ 为条件只留下加性高斯噪声 $0.3\epsilon$，因此 $h(Y \mid X) = \tfrac12\ln(2\pi e \cdot 0.09) = 0.215\text{ nats}$，而对 $p_Y(y)$ 的一维数值求积给出 $h(Y) = 1.356\text{ nats}$ 与 $I(X; Y) = 1.141\text{ nats}$：

@!mdl-mutual-information-mutual-information-as-nonlinear-correlation-1
:::

::: {.slide title="双射下的重参数化不变性（Reparameterization Invariance Under Bijections）"}
[坐标无关（Coordinate Independence）]{.kicker}

与微分熵 $h(X)$（随单位平移）或线性相关 $\rho(X, Y)$（在非线性拉伸下改变）不同，互信息在变量的任何可逆变换下保持不变：

$$I\big(\phi(X); \psi(Y)\big) = I(X; Y) \quad \text{for all bijections } \phi, \psi$$

- **雅可比为何消去：** 对光滑双射 $\tilde{x} = \phi(x)$ 与 $\tilde{y} = \psi(y)$，联合密度按 $p_{\tilde{X},\tilde{Y}}(\tilde{x}, \tilde{y}) = p_{X,Y}(x, y)|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$ 变换，而边缘之积 $p_{\tilde{X}}(\tilde{x})p_{\tilde{Y}}(\tilde{y})$ 拾起完全相同的两个雅可比因子，它们在比值 $\frac{p_{\tilde{X},\tilde{Y}}}{p_{\tilde{X}}p_{\tilde{Y}}}$ 里消去。
- **在 $\rho = 0.9$ 高斯对上的具体演示：** 施加三次双射 $X \mapsto X^3$ 使 $I(X^3; Y) = I(X; Y) = 0.830\text{ nats}$ 完全不变，而线性相关从 $\rho = 0.900$ 降到 $\frac{\mathbb{E}[X^3 Y]}{\sqrt{\textrm{Var}(X^3)\textrm{Var}(Y)}} = \frac{3\rho}{\sqrt{15}} = 0.697$。
:::

::: {.slide title="条件互信息与链式法则（Conditional Mutual Information and the Chain Rule）"}
[三变量分解（Three-Variable Decompositions）]{.kicker}

一旦观测到第三个变量 $Z$，$X$ 与 $Y$ 还共享多少信息？

::: {.cols .vc}
::: {.col}
- **条件互信息：**
  $$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) \ge 0$$
  它等于 $\mathbb{E}_z[D_{\textrm{KL}}(P_{X,Y\mid z} \| P_{X\mid z}\otimes P_{Y\mid z})]$，并且当且仅当 $X \perp Y \mid Z$ 时消失。
- **互信息的链式法则：**
  $$I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y)$$
- **两次串联翻转（$\delta_1 = 0.1, \delta_2 = 0.2 \implies \delta = 0.26$）：** $I(X; Y, Z) = 0.368 = 0.120 + 0.248\text{ nats}$。
:::

::: {.col .fig}
![](../img/mdl-it-bsc-chain.svg){width=100%}
:::
:::
:::

::: {.slide title="数据处理不等式（DPI）（The Data-Processing Inequality (DPI)）"}
[顺序处理不能创造信息（Sequential Processing Cannot Create Information）]{.kicker}

若 $Z$ 仅通过 $Y$ 依赖 $(X, Y)$（$p(z \mid x, y) = p(z \mid y)$，或等价地 $I(X; Z \mid Y) = 0$），三个变量构成一条**马尔可夫链** $X \to Y \to Z$。

::: {.d2l-note .rule}
**定理（数据处理不等式）：** 若 $X \to Y \to Z$ 是一条马尔可夫链，则
$$I(X; Z) \le I(X; Y)$$
等号成立当且仅当 $I(X; Y \mid Z) = 0$（这意味着 $X \to Z \to Y$ 也是一条马尔可夫链）。
:::

- **由链式法则的两行证明：** 按两种顺序展开 $I(X; Y, Z)$：
  $$\begin{aligned} I(X; Z) + I(X; Y \mid Z) &= I(X; Y, Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov)}} \\ \implies I(X; Z) &= I(X; Y) - \underbrace{I(X; Y \mid Z)}_{\ge 0} \le I(X; Y) \quad \blacksquare \end{aligned}$$
- **充分统计量：** 等号 $I(X; T(Y)) = I(X; Y)$ 成立，当且仅当 $T(Y)$ 保留了 $Y$ 关于 $X$ 所揭示的一切（$p(x \mid y) = p(x \mid T(y))$，例如硬币偏倚的正面总数）。
:::

::: {.slide title="取条件不是处理：异或协同（Conditioning Is Not Processing: The XOR Synergy）"}
[取条件何时增加互信息（When Conditioning Increases MI）]{.kicker}

不等式 $I(X; Y \mid Z) \le I(X; Y)$ 在马尔可夫链 $X \to Y \to Z$ 内部成立，但一般*并不*成立。若 $X, Y$ 是独立的公平比特且 $Z = X \oplus Y$，观测到 $Z$ 使它们的共享信息从 $0$ 跳到 $\ln 2 = 0.693\text{ nats}$：

@!mutual-information-dpi-check
:::

::: {.slide title="深度网络的层做什么：可用信息（What Deep Network Layers Do: Usable Information）"}
[在深度学习里解读 DPI（Interpreting DPI in Deep Learning）]{.kicker}

::: {.cols .vc}
::: {.col}
沿一个前馈网络 $Y \to X \to Z_1 \to Z_2 \to \cdots$，数据处理不等式保证：

$$I(Y; Z_\ell) \le \cdots \le I(Y; Z_1) \le I(Y; X)$$

- **深度为何有帮助：** 隐藏层不能创造新的 Shannon 信息，但它们解开同心流形（例如 $Z_1 = \|X\|_2^2 \in \{1, 4\}$），使一个受限的线性读出 $\mathcal{V}$ 能提取全部 $\ln 2$ 奈特（**可用信息**）。
:::

::: {.col .fig}
@fig:ch37-info-dpi-usable-info
:::
:::
:::

::: {.slide title="Fano 不等式：预测需要信息（Fano's Inequality: Prediction Requires Information）"}
[给分类错误定下界（Lower-Bounding Classification Error）]{.kicker}

输入 $X$ 关于一个 $k$ 类标签 $Y$ 必须携带多少互信息 $I(X; Y)$，才能使*任何*分类器 $\hat{Y} = g(X) \in \{1, \ldots, k\}$ 达到错误概率 $P_e = \Pr(\hat{Y} \neq Y)$？

::: {.d2l-note .rule}
**定理（Fano 不等式）：** 对任何 $k$ 类目标 $Y$ 以及任何错误率为 $P_e = \Pr(\hat{Y} \neq Y)$ 的估计器 $\hat{Y} = g(X) \in \{1, \ldots, k\}$，
$$H_b(P_e) + P_e \log(k - 1) \ge H(Y \mid X) = H(Y) - I(X; Y)$$
:::

- **编码直觉（修复 $\hat{Y}$）：** 要从 $\hat{Y}$ 重建 $Y$，我们发送 $H_b(P_e)$ 奈特说明 $\hat{Y}$ 是否出错，并且每当它出错（概率 $P_e$）时，至多再发送 $\log(k-1)$ 奈特指出其余 $k-1$ 个类别里哪一个发生了。

@!mutual-information-fano
:::

::: {.slide title="Fano 不等式的三步证明（Three-Step Proof of Fano's Inequality）"}
[错误指示量与链式法则（Error Indicator & Chain Rule）]{.kicker}

设 $W = \mathbf{1}\{\hat{Y} \neq Y\} \in \{0, 1\}$ 是二元错误指示量（$P(W = 1) = P_e$）。按两种顺序展开条件熵 $H(W, Y \mid \hat{Y})$：

- **第 1 步（$W$ 是 $Y$ 与 $\hat{Y}$ 的确定性函数）：**
  $$H(W, Y \mid \hat{Y}) = H(Y \mid \hat{Y}) + \underbrace{H(W \mid Y, \hat{Y})}_{= 0} = H(Y \mid \hat{Y})$$
- **第 2 步（先用 $W$ 展开并对两项定界）：**
  $$H(W, Y \mid \hat{Y}) = \underbrace{H(W \mid \hat{Y})}_{\le H(W) = H_b(P_e)} + \underbrace{H(Y \mid W, \hat{Y})}_{= (1-P_e)\cdot 0 + P_e H(Y \mid W=1, \hat{Y}) \le P_e \log(k-1)}$$
- **第 3 步（把数据处理用到 $Y \to X \to \hat{Y}$）：** 因为 $I(Y; \hat{Y}) \le I(Y; X)$，我们有 $H(Y \mid X) \le H(Y \mid \hat{Y}) \le H_b(P_e) + P_e \log(k - 1)$。$\blacksquare$
:::

::: {.slide title="测试损失证书：I(X; Y) ≥ H(Y) − L（The Test-Loss Certificate: I(X; Y) ≥ H(Y) − L）"}
[Barber–Agakov 变分证书（Barber–Agakov Variational Certificate）]{.kicker}

Fano 不等式使用硬错误率 $P_e$，而任何留出交叉熵损失为 $L = \mathbb{E}_{(x,y) \sim P_{X,Y}}[-\log q(y \mid x)]$ 的概率预测器 $q(y \mid x)$，都直接认证 $I(X; Y)$ 的一个下界：

$$I(X; Y) = H(Y) - H(Y \mid X) \ge H(Y) - L \quad \Big(\text{with gap } \mathbb{E}_x\big[D_{\textrm{KL}}(p(\cdot \mid x) \,\|\, q(\cdot \mid x))\big] \ge 0\Big)$$

@!mdl-mutual-information-fano-s-inequality-1
:::

::: {.slide title="Shannon 的两条曲线：容量与率–失真（Shannon's Two Curves: Capacity & Rate–Distortion）"}
[对互信息取极值（Extremizing Mutual Information）]{.kicker}

Shannon 关于通信与有损压缩的两个基本操作极限，是对互信息的一对对偶极值问题：

![](../img/mdl-it-capacity-rd.svg){width=100%}

- **信道容量（左）：** 固定有噪信道 $p(y \mid x)$，并对发送者的输入分布*最大化*：$C = \max_{p(x)} I(X; Y)$。
- **率–失真（右）：** 固定信源 $p(x)$，并在失真预算 $D$ 下对有损编码器 $p(\hat{x} \mid x)$ *最小化*：$R(D) = \inf_{p(\hat{x} \mid x): \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})$。
:::

::: {.slide title="二元对称信道的容量（Capacity of the Binary Symmetric Channel）"}
[对输入分布最大化（Maximizing Over Input Distributions）]{.kicker}

对一个以概率 $\delta \in [0, 1]$ 独立翻转每一个发送比特的二元对称信道，$p(y \mid x)$ 的每一行熵都是 $H_b(\delta)$，因此当 $Y$（从而 $X$）均匀（$\tfrac12, \tfrac12$）时，$I(X; Y) = H(Y) - H_b(\delta)$ 最大：

$$C(\delta) = \max_{p(x)} I(X; Y) = \ln 2 - H_b(\delta)\text{ nats per channel use}$$

@!mdl-mutual-information-channel-capacity
:::

::: {.slide title="高斯率–失真：1 比特把均方根误差减半（Gaussian Rate–Distortion: 1 Bit Halves RMS Error）"}
[对有损编码器最小化（Minimizing Over Lossy Encoders）]{.kicker}

对高斯信源 $X \sim \mathcal{N}(0, \sigma_X^2)$，在平方误差失真 $\mathbb{E}[(X - \hat{X})^2] \le D < \sigma_X^2$ 下，率–失真函数是：

$$R(D) = \frac{1}{2}\log\frac{\sigma_X^2}{D} \iff D(R) = \sigma_X^2 e^{-2R} \quad \text{(each extra bit } \ln 2\text{ nats cuts MSE by } 4\times\text{)}$$

- **下界证明：**
  $$\begin{aligned} I(X; \hat{X}) &= h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \\ &\ge \tfrac12\log(2\pi e\sigma_X^2) - \tfrac12\log(2\pi e D) = \tfrac12\log(\sigma_X^2/D). \end{aligned}$$
- **经由加性高斯信道达到该界：** 编码 $Z = X + \sigma\epsilon$，并重建后验均值 $\hat{X} = \mathbb{E}[X \mid Z] = \frac{\sigma_X^2}{\sigma_X^2 + \sigma^2}Z$：

@!mdl-mutual-information-rate-distortion
:::

::: {.slide title="作为率–失真的信息瓶颈（The Information Bottleneck as Rate–Distortion）"}
[与任务相关的表征学习（Task-Relevant Representation Learning）]{.kicker}

::: {.cols .vc}
::: {.col}
沿 $Y \to X \to Z$，**信息瓶颈**（Tishby 等，1999）在压缩率与保留的标签信息之间取舍：

$$\min_{p(z \mid x)}\; I(X; Z) - \beta\,I(Y; Z) \qquad (\beta > 0)$$

- **率–失真恒等式：** $I(Y; Z) = I(X; Y) - \mathbb{E}[D_{\textrm{KL}}(p(y \mid x) \| p(y \mid z))]$，并且每当 $\beta \le 1$ 时编码器总是坍缩（$I(X; Z) = 0$）。
:::

::: {.col .fig}
@fig:ch37-info-ib-rate-distortion
:::
:::
:::

::: {.slide title="高斯瓶颈的闭式解（Closed-Form Solution of the Gaussian Bottleneck）"}
[凹前沿与相变（Concave Frontier & Phase Transition）]{.kicker}

对相关系数 $\rho = 0.9$（$I(X; Y) = 0.830\text{ nats}$）的二元高斯对 $(X, Y)$ 以及加性编码器 $Z = X + \sigma\epsilon$，写下率 $u = I(X; Z) = \tfrac12\log(1 + \sigma^{-2})$ 得到精确的最优前沿：

::: {.cols .vc}
::: {.col}
- **凹的信息平面曲线：**
  $$I(Y; Z) = -\frac{1}{2}\log\Big(1 - \rho^2\big(1 - e^{-2u}\big)\Big)$$
- **在 $\beta_c = 1/\rho^2$ 处的相变：** 前沿以斜率 $\frac{dI(Y;Z)}{du}\big|_{u=0} = \rho^2 = 0.81$ 离开 $(0, 0)$。对所有 $\beta \le 1/\rho^2 \approx 1.235$，最优编码器**坍缩**（$u^* = 0$）。
- **$\beta > 1/\rho^2$ 时的工作点：**
  $$u^* = \frac{1}{2}\log\frac{\rho^2(\beta - 1)}{1 - \rho^2}$$
:::

::: {.col .fig}
![](../img/mdl-it-ib-tradeoff.svg){width=100%}
:::
:::
:::

::: {.slide title="核对瓶颈相变与变分信息瓶颈（Verifying the Bottleneck Phase Transition & VIB）"}
[网格搜索与变分自编码器（Grid Search & Variational Autoencoders, VAE）]{.kicker}

在 $4{,}001$ 个噪声尺度 $\sigma$ 上的网格搜索确认 $\beta = 1.20$ 时坍缩、$\beta = 1.25$ 时开启：

@!mutual-information-ib-plane

- **变分信息瓶颈（variational information bottleneck, VIB）与变分自编码器（VAE）：** 当 $p(z)$ 未知时，用先验 $r(z) = \mathcal{N}(0, I)$ 替换它，经由 $\mathbb{E}_x[D_{\textrm{KL}}(p(z \mid x) \| r(z))] = I(X; Z) + D_{\textrm{KL}}(p(z) \| r(z)) \ge I(X; Z)$ 给率定上界——这正是变分自编码器的 KL 正则项。
:::

::: {.slide title="概念检查：级联信道、容量、信息瓶颈（Concept Check: Cascaded Channels, Capacity, IB）"}
[检查你的理解（Check Your Understanding）]{.kicker}

做完这三道题：

1. **两条串联的有噪线路：** 公平比特 $X$ 穿过 $\delta_1 = 0.1$ 的翻转信道得到 $Y$，$Y$ 再穿过独立的 $\delta_2 = 0.2$ 翻转信道得到 $Z$。$I(X; Y)$、$I(X; Z)$、$I(X; Z \mid Y)$ 与 $I(X; Y \mid Z)$ 各是多少？
2. **二元对称信道容量：** 为什么翻转概率 $\delta = 1.0$ 的二元对称信道（BSC）与无噪信道（$\delta = 0$）有相同容量（$\ln 2\text{ nats}$），而 $\delta = 0.5$ 的容量为 $0$？
3. **高斯瓶颈工作点：** 对 $\rho = 0.9$（$\rho^2 = 0.81$）的高斯对，在取舍乘子 $\beta = 2$ 处计算最优率 $u^* = I(X; Z)^*$ 以及保留的标签信息 $I(Y; Z)^*$。
:::

::: {.slide title="概念检查：级联信道、容量、信息瓶颈（续）（Concept Check: Cascaded Channels, Capacity, IB (cont.)）"}
[检查你的理解（Check Your Understanding）]{.kicker}

::: {.d2l-note}
**答案：**

1. **级联翻转：** $I(X; Y) = \ln 2 - H_b(0.1) = 0.368\text{ nats}$。合成翻转概率是 $0.1(0.8) + 0.9(0.2) = 0.26$，因此 $I(X; Z) = \ln 2 - H_b(0.26) = 0.120\text{ nats}$。由马尔可夫链 $X \to Y \to Z$，$I(X; Z \mid Y) = 0$，链式法则给出 $I(X; Y \mid Z) = 0.368 - 0.120 = 0.248\text{ nats}$。
2. **BSC 容量：** $C(\delta) = \ln 2 - H_b(\delta)$。在 $\delta = 1$ 时，每一个比特都被确定性反转（$H_b(1) = 0$），接收者只需把它翻回去；在 $\delta = 0.5$ 时，输出是与输入独立的公平硬币（$H_b(0.5) = \ln 2 \implies C = 0$）。
3. **$\beta = 2$ 的高斯信息瓶颈：** 因为 $\beta = 2 > 1/0.81 = 1.235$，$u^* = \tfrac12\ln\frac{0.81(1)}{0.19} = 0.725\text{ nats}$，并且 $I(Y; Z)^* = \tfrac12\ln\frac{1}{2(0.19)} = 0.484\text{ nats}$。
:::
:::

::: {.slide title="小结：互信息与瓶颈（Summary: Mutual Information and Bottlenecks）"}
[要点（Key Takeaways）]{.kicker}

| 概念 / 定理 | 数学公式 | 关键不变性 / 界 | 深度学习角色 |
|:--|:---|:---|:---|
| **互信息** | $I(X; Y) = D_{\textrm{KL}}(P_{X,Y} \| P_X \otimes P_Y)$ | 对双射有 $I(\phi(X); \psi(Y)) = I(X; Y)$ | 以奈特度量任意非线性依赖 |
| **高斯互信息** | $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ | 只依赖未解释方差 $1-\rho^2$ | 精确基准；当 $\rho \to \pm 1$（$Y = X$）时发散 |
| **点互信息（PMI）** | $\textrm{pmi}(x, y) = \log\frac{p(x,y)}{p(x)p(y)}$ | $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}] = I(X; Y)$；$\mathbb{E}_{P_X\otimes P_Y}[e^{\textrm{pmi}}] = 1$ | 自然语言处理（NLP）搭配排序；Word2Vec 与 InfoNCE 的最优评论家（critic） |
| **数据处理（DPI）** | $X \to Y \to Z \implies I(X; Z) \le I(X; Y)$ | 间隙是 $I(X; Y \mid Z) \ge 0$（当且仅当充分统计量时为 0） | 层不能创造标签信息；它们使它线性可读 |
| **Fano 与损失证书** | $H_b(P_e) + P_e\log(k-1) \ge H(Y \mid X)$；$I \ge H(Y) - L$ | 对任何分类器 $\hat{Y} = g(X)$ 或模型 $q(y \mid x)$ 成立 | 由测试准确率或负对数似然（NLL）认证最低输入信息 |
| **容量与率–失真** | $C = \max_{p(x)} I(X; Y)$；$R(D) = \min_{\mathbb{E}d \le D} I(X; \hat{X})$ | BSC：$\ln 2 - H_b(\delta)$；高斯率–失真：$\tfrac12\log(\sigma_X^2/D)$ | 有噪信道与有损自编码器的基本极限 |
| **信息瓶颈** | $\min_{p(z\mid x)} I(X; Z) - \beta I(Y; Z)$ | 高斯在 $\beta \le 1/\rho^2$ 时坍缩；VIB 率 $\le \mathbb{E}[D_{\textrm{KL}}(p \| r)]$ | 针对任务的压缩；解释 VAE 的 KL 正则项 |
:::
