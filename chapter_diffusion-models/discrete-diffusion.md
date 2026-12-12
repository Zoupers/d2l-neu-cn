# 离散扩散（Discrete Diffusion）
:label:`sec_diffusion-discrete`

前几节的每一个模型都靠给连续向量加上高斯噪声（Gaussian noise）：$\mathbb{R}^2$ 中的点、像素强度，或自编码器（autoencoder）的潜变量（latent）。文本词元（token）、源代码，或量化后的图像词元这类离散序列，不能用小小的加性实数去扰动。自回归（autoregressive）模型（:numref:`sec_gpt`）用 $L$ 次从左到右的顺序前向计算（forward pass）生成 $L$ 个词元；离散扩散模型则在每一次网络求值（network evaluation）中，带着双向上下文（bidirectional context）并行生成多个词元。

要在有限词表（vocabulary）上定义扩散，:citet:`Hoogeboom.Nielsen.Jaini.ea.2021` 与 :citet:`Austin.Johnson.Ho.ea.2021` 用转移矩阵（transition matrix）$\mathbf{Q}_t$ 所支配的离散状态马尔可夫链（Markov chain），替换了高斯扰动。在文本和离散码上，最有效的腐蚀过程是*吸收（掩码）核*（absorbing (masking) kernel）：它独立地把词元换成掩码符号 $[\textrm{M}]$，直到序列被完全擦除。在这条吸收链下，:numref:`sec_diffusion-design-space` 的变分下界（variational lower bound）简化为一个加权的掩码交叉熵（cross-entropy）目标 :cite:`Sahoo.Arriola.Schiff.ea.2024,Shi.Han.Wang.ea.2024`。本节推导这条吸收马尔可夫链及其变分界，分析在三模式（mode）混合的量化两词元版本上、以及在二值 Fashion-MNIST 图像上，并行去掩码（unmasking）多个词元所带来的独立性误差（independence error），并把掩码扩散与自回归模型、掩码语言模型（masked language model）联系起来（:numref:`sec_transformer` 与 :numref:`sec_gpt`）。

```{.python .input #discrete-diffusion}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #discrete-diffusion}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #discrete-diffusion-1}
%%tab pytorch, jax
from scipy.special import ndtr, xlogy
```

```{.python .input #discrete-diffusion-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 腐蚀词元（Corrupting Tokens）

我们要求词元的前向过程（forward process）提供 :numref:`sec_diffusion-gaussian-paths` 的高斯链所提供的东西：闭式（closed form）的边际（marginal）与后验（posterior），以及一个不含数据信息的终态。

### 转移矩阵（Transition Matrices）

先改一下记号。为了与离散扩散的论文一致，$t = 1, \ldots, T$ 现在是一个整数，用来数步，也就是高斯链里 $k$ 的角色。网络收到的仍然是 $t/T$，即本章时钟上的时间。

设一个词元取 $K$ 个值之一，写成独热（one-hot）行向量 $\mathbf{x} \in \{0, 1\}^K$。词元上的噪声是它的取值的一次随机改变，由*转移矩阵* $\mathbf{Q}_t \in [0, 1]^{K \times K}$ 给出，各行和为 1：$[\mathbf{Q}_t]_{ij}$ 是第 $t$ 步从取值 $i$ 走到取值 $j$ 的概率。它们就是马尔可夫链蒙特卡洛（Markov chain Monte Carlo）（:numref:`sec_mdl-bayes-mcmc`）里的行随机（row-stochastic）矩阵：分布是行向量，从右边乘上 $\mathbf{Q}_t$。于是

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathrm{Cat}(\mathbf{x}_t;\ \mathbf{x}_{t-1} \mathbf{Q}_t),
$$
:eqlabel:`eq_diffusion-discrete-forward`

其中 $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ 是概率向量为 $\mathbf{p}$ 的分类分布（categorical distribution），这里就是当前取值所选定的 $\mathbf{Q}_t$ 的那一行。长度为 $L$ 的词元序列，靠在每一个位置上独立地跑这条链来腐蚀。两次转移复合起来就是把它们的矩阵相乘，因此对 $t$ 作归纳，走 $t$ 步之后的边际是

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathrm{Cat}(\mathbf{x}_t;\ \mathbf{x}_0 \bar{\mathbf{Q}}_t),
\qquad \bar{\mathbf{Q}}_t = \mathbf{Q}_1 \mathbf{Q}_2 \cdots \mathbf{Q}_t.
$$
:eqlabel:`eq_diffusion-discrete-marginal`

一步的后验，在它的两端都给定时，由贝叶斯公式（Bayes' rule）和马尔可夫性（Markov property）得到，

$$
\begin{aligned}
q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)
&= \frac{q(\mathbf{x}_t \mid \mathbf{x}_{t-1})\, q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)}{q(\mathbf{x}_t \mid \mathbf{x}_0)} \\
&= \mathrm{Cat}\!\left(\mathbf{x}_{t-1};\ \frac{\mathbf{x}_t \mathbf{Q}_t^\top \odot \mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0 \bar{\mathbf{Q}}_t \mathbf{x}_t^\top}\right),
\end{aligned}
$$
:eqlabel:`eq_diffusion-discrete-posterior`

其中 $\odot$ 是逐元素积（elementwise product）：每一个可能的前驱，都按它在起点条件下的概率、以及它通向观测到的 $\mathbf{x}_t$ 的概率来加权。

一个每一步都以概率 $0.1$ 翻转的二元词元，可以让后验动起来看。这里 $\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$。从第一个取值 $\mathbf{x}_0 = (1, 0)$ 出发，设两步之后词元呈现第二个取值 $\mathbf{x}_2 = (0, 1)$。这件事发生的概率是 $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$，也就是分母。对中间状态，$\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$，$\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$。二者的逐元素积是 $(0.09, 0.09)$，除以 $0.18$ 得到 $(1/2, 1/2)$。词元翻转了一次；给定两端，这次翻转发生在第一步或第二步是等可能的。

### 吸收核（The Absorbing Kernel）

这个界需要 $\bar{\mathbf{Q}}_t$ 的闭式，采样器（sampler）需要一个已知的起始状态。:citet:`Austin.Johnson.Ho.ea.2021` 的*吸收核*两者都给。它把词表扩大一个取值，即*掩码*（mask）$[\textrm{M}]$，并在第 $t$ 步以概率 $\beta_t$ 把每个词元移到那里；已经掩码的词元保持掩码：

$$
\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \mathbf{1} \mathbf{e}_{\textrm{M}}^\top,
$$
:eqlabel:`eq_diffusion-absorbing-kernel`

其中 $\mathbf{1}$ 是全 1 列向量，$\mathbf{e}_{\textrm{M}}$ 是掩码的独热列向量，因此 $\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ 的每一行都把全部质量放在掩码上。

这类矩阵的乘积会坍缩。记 $\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$。由于 $\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$，有 $\mathbf{P}^2 = \mathbf{P}$，因而 $(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$。当 $a + b = c + d = 1$ 时，第二个系数等于 $1 - ac$，于是 $\mathbf{I}$ 的系数沿链相乘。令 $\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$，与 :numref:`sec_diffusion-gaussian-paths` 的高斯链是同一个乘积。在那里它是干净点（clean point）的权重的平方；这里它的含义更直接，是一个词元走过 $t$ 步仍未被掩码的概率。于是

$$
\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \mathbf{1}\mathbf{e}_{\textrm{M}}^\top.
$$
:eqlabel:`eq_diffusion-discrete-qbar`

这条链从不把一个词元和另一个词元搞混；它只做擦除。满足 $\bar{\alpha}_T = 0$ 的调度（schedule）结束在完全掩码的序列（:numref:`fig_diffusion-masking`），其中不含关于数据的信息，正如高斯链结束在纯噪声。另一种常见选择是*均匀核*（uniform kernel），它从词表中均匀地重新抽取一个词元 :cite:`Hoogeboom.Nielsen.Jaini.ea.2021`（练习 :exref:`ex_discrete-diffusion-uniform-kernel`）。

![九个词元上的吸收链。前向时，每个词元以每步概率 $\beta_t$ 独立地被掩码替换（图中画作 ?），并保持掩码；$T$ 步之后每个词元都被掩码。逆向时，模型根据部分掩码的序列预测被掩码的词元，已经揭示的词元永不改变。](../img/mdl-diffusion-masking.svg)
:label:`fig_diffusion-masking`

此后我们使用吸收核。在 Austin 等人的比较里，它在文本上给出了最好的似然（likelihood），它的后验也已经简单到后验所能简单的程度。它也有所放弃。逆向时这条链只做揭示，因此采样器对它写下的每一个词元都做出承诺，正如从左到右的模型那样。会重新抽取词元的链，例如均匀核，以及会把已揭示的词元再次掩码的采样器，例如 ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025`，可以改正早期的错误（:numref:`sec_diffusion-further-reading`）。

## 掩码界（The Masked Bound）

要训练一条逆向链，需要一个损失（loss），:numref:`sec_diffusion-design-space` 的变分界（variational bound）提供了一个。

### 同一个界，不同的目标（The Same Bound, a Different Target）

逆向模型是一条马尔可夫链 $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$，从全掩码序列出发。:numref:`sec_diffusion-design-space` 把这样一条链的负对数似然（negative log-likelihood）界为

$$
\begin{aligned}
-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0) \leq L_{\textrm{VLB}}
&= D_{\textrm{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0)\, \|\, p(\mathbf{x}_T)\big) \\
&\quad + \sum_{t=2}^{T} \mathbb{E}_q\Big[D_{\textrm{KL}}\big(q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)\, \|\, p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)\big)\Big] \\
&\quad + \mathbb{E}_q\big[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)\big].
\end{aligned}
$$

这是 :numref:`sec_mdl-latent-em-elbo` 的证据下界（evidence lower bound, ELBO）取负，以前向链为变分分布（variational distribution）。它的推导只用了马尔可夫性和贝叶斯公式，因此原样适用于词元。

变的是目标。对高斯噪声，网络预测的是噪声、速度（velocity）或干净点，每一个都是一个后验均值（posterior mean）$\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射（affine）函数（:numref:`sec_diffusion-denoising`）。对独热词元，那个后验均值是干净词元可能取的各个值的概率向量，因此预测这个分布，就是本章起步时那个去噪器（denoiser）的离散形式。沿用 :citet:`Austin.Johnson.Ho.ea.2021`，网络对每个位置 $i$ 输出一个分布 $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$，即给定整条被腐蚀序列时干净取值上的分布；逆向转移则把真实后验对这个预测取平均，

$$
p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)
= \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \hat{\mathbf{x}}_0)\, p_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t),
$$
:eqlabel:`eq_diffusion-x0-parameterization`

逐个位置进行，未掩码位置上的预测取为观测到的词元。对单个词元，完美的预测使它成为真实的逆向转移（练习 :exref:`ex_discrete-diffusion-two-forms`a）。对一条序列，它在一个方面不够：同一步里还原的那些位置是彼此独立抽取的，而真实的逆向转移是联合抽取它们。本节的很大一部分，就是在问这个缺口要付出什么代价。

### 吸收链的后验（The Posterior of the Absorbing Chain）

**命题（吸收链的后验）。** *在 $\beta_1 > 0$ 的吸收核下，从而对每一个 $t \geq 1$ 都有 $\bar{\alpha}_t < 1$，考虑一个干净值 $\mathbf{x}_0 \neq [\textrm{M}]$ 的位置。若 $\mathbf{x}_t = \mathbf{x}_0$，则 $\mathbf{x}_{t-1} = \mathbf{x}_0$ 的概率为 1。若 $\mathbf{x}_t = [\textrm{M}]$，则*

$$
\begin{aligned}
q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid \mathbf{x}_t = [\textrm{M}], \mathbf{x}_0) &= \frac{\bar{\alpha}_{t-1} - \bar{\alpha}_t}{1 - \bar{\alpha}_t}, \\
q(\mathbf{x}_{t-1} = [\textrm{M}] \mid \mathbf{x}_t = [\textrm{M}], \mathbf{x}_0) &= \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t},
\end{aligned}
$$
:eqlabel:`eq_diffusion-masked-posterior`

*且没有其他取值具有正概率。*

**证明（Proof）。** 对 :eqref:`eq_diffusion-discrete-posterior` 代入 :eqref:`eq_diffusion-absorbing-kernel` 与 :eqref:`eq_diffusion-discrete-qbar` 求值。向量 $\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ 把质量 $\bar{\alpha}_{t-1}$ 放在 $\mathbf{x}_0$ 上、把 $1 - \bar{\alpha}_{t-1}$ 放在掩码上，因此只有这两个前驱是可能的。若 $\mathbf{x}_t = \mathbf{x}_0$，向量 $\mathbf{x}_t \mathbf{Q}_t^\top$ 在 $\mathbf{x}_0$ 处的分量为 $1 - \beta_t$，在掩码处的分量为 $0$，因为掩码从不回到词元，后验是一个点质量（point mass）。若 $\mathbf{x}_t = [\textrm{M}]$，分量在 $\mathbf{x}_0$ 处为 $\beta_t$、在掩码处为 $1$，因此未归一化的后验在 $\mathbf{x}_0$ 上是 $\bar{\alpha}_{t-1}\beta_t$，在掩码上是 $1 - \bar{\alpha}_{t-1}$。二者之和 $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$ 就是分母 $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$，且 $\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$。$\blacksquare$

往回走一步，一个被掩码的词元要么保持掩码，要么回到它的干净值。因此逆向模型 :eqref:`eq_diffusion-x0-parameterization` 抄下 $\mathbf{x}_t$ 的未掩码位置，并独立地、以还原的概率，把每一个被掩码的位置换成从 $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ 中的一次抽取。

### 加权交叉熵（A Weighted Cross-Entropy）
:label:`subsec_diffusion-masked-ce`

逆向模型抄下可见的部分，只填掩码，因此界里只有被掩码的位置可能产生代价。下一个结果由 :citet:`Sahoo.Arriola.Schiff.ea.2024` 与 :citet:`Shi.Han.Wang.ea.2024` 写成这个形式，是本节的核心：它们的代价是交叉熵。

**命题（掩码扩散界）。** *对满足 $\bar{\alpha}_0 = 1$、对 $t \geq 1$ 有 $\bar{\alpha}_t < 1$、且 $\bar{\alpha}_T = 0$ 的吸收核，以及刚刚描述的逆向模型，*

$$
\begin{aligned}
L_{\textrm{VLB}}
&= \sum_{t=1}^{T} \frac{\bar{\alpha}_{t-1} - \bar{\alpha}_t}{1 - \bar{\alpha}_t}\;
\mathbb{E}_{q(\mathbf{x}_t \mid \mathbf{x}_0)}\Big[ \sum_{i \,:\, \mathbf{x}_t^i = [\textrm{M}]} -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t) \Big].
\end{aligned}
$$
:eqlabel:`eq_diffusion-masked-loss`

**证明。** 先验项消失：$\bar{\alpha}_T = 0$ 使 $q(\mathbf{x}_T \mid \mathbf{x}_0)$ 成为全掩码序列上的点质量，而 $p(\mathbf{x}_T)$ 也是它。$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ 与 $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ 都按位置分解，因此每一个散度（divergence）都是各位置散度之和。在未掩码的位置上，两个分布是同一个点质量，散度为零。在被掩码的位置上，记 $w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$。真实后验把 $1 - w_t$ 放在掩码上、把 $w_t$ 放在 $\mathbf{x}_0^i$ 上；模型把 $1 - w_t$ 放在掩码上、把 $w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ 放在各词元上；于是

$$
\begin{aligned}
D_{\textrm{KL}}
&= (1 - w_t) \log \frac{1 - w_t}{1 - w_t}
+ w_t \log \frac{w_t}{w_t\, p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)} \\
&= -w_t \log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t).
\end{aligned}
$$

这就处理了 $t = 2, \ldots, T$。重构项是 $\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$。由于 $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$，模型把第 $1$ 步被掩码的每一个位置都换成从 $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ 中的一次抽取，并抄下其余位置，因此这一项等于被掩码位置上 $-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ 之和，也就是和式中 $t = 1$ 的那一项。$\blacksquare$

这就是掩码语言模型的损失，只改了两处：掩码率走遍从全无到全部的各个水平，而不是停在一个值上，并且每个水平带着自己的权重。除以 $\log 2$ 和词元数，这个界就是以每词元比特（bits per token）计的码长（code length）（:numref:`sec_mdl-coding-compression`），我们在图像上读它时用的就是这个单位。

在*线性调度*（linear schedule）$\bar{\alpha}_t = 1 - t/T$ 下，第 $t$ 步有比例 $t/T$ 的词元被掩码，且 $w_t = (1/T)/(t/T) = 1/t$。一条重度掩码序列上的误差，比一条轻度掩码序列上同样的误差算得更轻。由于被掩码位置的数目与 $t$ 成比例增长，每一步所携带的被掩码位置的期望加权计数都相同，对 $L$ 个词元就是 $L/T$；各步的差别只在于它们的被掩码词元有多难预测。

这个和也是一个黎曼和（Riemann sum）。把 $\ell(\mathbf{x}_0, \mathbf{x})$ 写成 $\mathbf{x}$ 的被掩码位置上的交叉熵，即 :eqref:`eq_diffusion-masked-loss` 的内层和，并令 $T \to \infty$，其中 $\bar{\alpha}_t = \bar{\alpha}(t/T)$，右端是本章时钟上的一个递减函数，数据在时刻 $0$，全掩码序列在时刻 $1$。由于 $t$ 现在用来数步，我们把时间写成 $\tau = t/T$。于是 $w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$。它的因子 $1/T$ 就是一步的宽度 $d\tau$，因此这个界趋于

$$
\int_0^1 \frac{-\bar{\alpha}'(\tau)}{1 - \bar{\alpha}(\tau)}\, \mathbb{E}\big[\ell(\mathbf{x}_0, \mathbf{x}_\tau)\big]\, d\tau .
$$

现在作替换，令掩码概率 $u = 1 - \bar{\alpha}(\tau)$（本节里 $u$ 是概率，不是速度）。由于 $du = -\bar{\alpha}'(\tau)\, d\tau$，积分变成

$$
\int_0^1 \frac{1}{u}\, \mathbb{E}_u\big[\ell(\mathbf{x}_0, \mathbf{x})\big]\, du,
$$

其中 $\mathbb{E}_u$ 以概率 $u$ 独立地掩码每一个词元。对于被告知掩码概率而不是时间的网络，这个极限不依赖于调度，这是高斯界的调度不变性（schedule invariance）的离散对应（:numref:`sec_diffusion-design-space`）:cite:`Kingma.Salimans.Poole.ea.2021`。

事实上最好的网络两者都不需要。哪些位置被掩码，由从不看词元的抛硬币决定。一旦输入表明哪些位置被掩码、其余位置持有什么，时间对隐藏的词元就不再添加任何信息。被掩码位置上的最佳预测，即给定可见词元时该词元的条件分布，因此完全不依赖于时间 :cite:`Ou.Nie.Xue.ea.2025`（练习 :exref:`ex_discrete-diffusion-time-agnostic`）。

近期论文的读者会以另一种形式遇到这个极限：一条*连续时间马尔可夫链*（continuous-time Markov chain），以速率 $-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$ 掩码每一个尚未被掩码的词元 :cite:`Campbell.Benton.DeBortoli.ea.2022`，并借助只差一个词元的序列之间的概率比把它逆转 :cite:`Lou.Meng.Ermon.2024`。对吸收核，这样一个比是时间的一个已知函数，乘以我们的网络所预测的干净条件分布 :cite:`Ou.Nie.Xue.ea.2025`，因此两种看法训练的是同一个对象。

函数 `masked_loss` 用每条序列一步 $t$ 来估计这个界，给定调度 `alpha_bar`（取值 $\bar{\alpha}_0, \ldots, \bar{\alpha}_T$）和掩码的下标 `mask_id`；因子 $T$ 使均匀抽取的一步对步上的求和无偏（unbiased）。求和走第一维之后的每一个轴，因此词元对和图像共用这个函数。我们的网络仍然接收 $t/T$，以保持本章的接口；练习 :exref:`ex_discrete-diffusion-time-agnostic` 度量训练好的词元对模型用到它的程度有多小。

```{.python .input #discrete-diffusion-a-weighted-cross-entropy}
%%tab pytorch
def masked_loss(model, x0, t, alpha_bar, mask_id):
    """One-draw estimate of the masked bound per sequence, in nats."""
    T = len(alpha_bar) - 1
    shape = (-1,) + (1,) * (x0.dim() - 1)      # broadcast over positions
    masked = (torch.rand(x0.shape, device=x0.device)
              < (1 - alpha_bar[t]).view(shape))  # with prob. 1 - abar_t
    logits = model(torch.where(masked, mask_id, x0), t / T)
    nll = -torch.log_softmax(logits, -1).gather(-1, x0[..., None])[..., 0]
    w = (alpha_bar[t - 1] - alpha_bar[t]) / (1 - alpha_bar[t])  # 1/t if linear
    return (T * w.view(shape) * nll * masked).flatten(1).sum(1)
```

```{.python .input #discrete-diffusion-a-weighted-cross-entropy}
%%tab jax
def masked_loss(model, x0, t, alpha_bar, mask_id, key):
    """One-draw estimate of the masked bound per sequence, in nats."""
    T = len(alpha_bar) - 1
    shape = (-1,) + (1,) * (x0.ndim - 1)       # broadcast over positions
    masked = (jax.random.uniform(key, x0.shape)
              < (1 - alpha_bar[t]).reshape(shape))  # with prob. 1 - abar_t
    logits = model(jnp.where(masked, mask_id, x0), t / T)
    nll = -jnp.take_along_axis(jax.nn.log_softmax(logits), x0[..., None],
                               -1)[..., 0]
    w = (alpha_bar[t - 1] - alpha_bar[t]) / (1 - alpha_bar[t])  # 1/t if linear
    return (T * w.reshape(shape) * nll * masked).reshape(len(x0), -1).sum(1)
```

## 用去掩码采样（Sampling by Unmasking）

训练好的网络在每一个被掩码的位置给出一个分布。生成必须决定填哪些位置，以及何时填。

### 并行揭示与独立性误差（Parallel Reveals and the Independence Error）

生成从全掩码序列出发。在第 $t$ 步，一次前向计算在每一个被掩码的位置给出 $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$；每个被掩码的位置抽取一个候选词元，并以概率 $w_t$ 接受它。和 :numref:`sec_diffusion-samplers` 的高斯采样器一样，我们不愿花上 $T$ 次网络求值，因此选取水平 $T = t_0 > t_1 > \cdots > t_S = 0$，并在它们之间跳跃。跳过一些水平就是把核复合起来，而由上面所表明的坍缩，吸收核的乘积仍是吸收核。因此这条较粗的链在它的各个水平上具有边际 :eqref:`eq_diffusion-discrete-qbar`，命题对它原样适用：函数 `unmask` 从 $t_k$ 跳到 $t_{k+1}$，以概率 $(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$ 揭示每一个被掩码的词元。

揭示的决定从不看网络，因此我们可以事先说出每个词元何时出现。保持掩码的概率 $(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$ 沿各次跳跃相乘并裂项（telescope）：一个词元在水平 $t_k$ 仍被掩码的概率是 $1 - \bar{\alpha}_{t_k}$，与前向链下相同。因此它在第 $k$ 次跳跃中被揭示，$k = 0, \ldots, S - 1$，概率为 $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$，与其他位置独立。

```{.python .input #discrete-diffusion-parallel-reveals-and-the-independence-error}
%%tab pytorch
@torch.inference_mode()
def unmask(model, shape, steps, alpha_bar, mask_id):
    """Reveal tokens from the all-mask state in `steps` jumps."""
    T = len(alpha_bar) - 1
    levels = torch.linspace(T, 0, steps + 1).round().long().tolist()
    z = torch.full(shape, mask_id, device=alpha_bar.device)
    for t, s in zip(levels[:-1], levels[1:]):
        logits = model(z, torch.full(shape[:1], t / T, device=z.device))
        draw = torch.distributions.Categorical(logits=logits).sample()
        p = (alpha_bar[s] - alpha_bar[t]) / (1 - alpha_bar[t])  # reveal prob.
        reveal = (z == mask_id) & (torch.rand(shape, device=z.device) < p)
        z = torch.where(reveal, draw, z)
    return z
```

```{.python .input #discrete-diffusion-parallel-reveals-and-the-independence-error}
%%tab jax
@nnx.jit
def reveal(model, z, t, s, alpha_bar, mask_id, key):
    """One jump of the sampler, from level t down to level s."""
    T, (k1, k2) = len(alpha_bar) - 1, jax.random.split(key)
    draw = jax.random.categorical(k1, model(z, jnp.full(z.shape[:1], t / T)))
    p = (alpha_bar[s] - alpha_bar[t]) / (1 - alpha_bar[t])  # reveal prob.
    accept = (z == mask_id) & (jax.random.uniform(k2, z.shape) < p)
    return jnp.where(accept, draw, z)

def unmask(model, shape, steps, alpha_bar, mask_id, key):
    """Reveal tokens from the all-mask state in `steps` jumps."""
    T = len(alpha_bar) - 1
    levels = [round(l) for l in np.linspace(T, 0, steps + 1)]
    z = jnp.full(shape, mask_id)
    for t, s, k in zip(levels[:-1], levels[1:], jax.random.split(key, steps)):
        z = reveal(model, z, t, s, alpha_bar, mask_id, k)
    return z
```

网络的预测是各位置上的一个乘积。因此同一次跳跃里揭示的词元彼此独立地抽取，各自来自自己的预测分布，而不同跳跃里揭示的词元则一个接一个地抽取，每一个都以已经揭示的那些为条件。这种独立性要付出什么代价？让我们从它可能付出任何代价的最小情形开始：两个词元。

本章贯穿始终的例子提供了它们。它是平面上三个高斯的混合，均值 $(-2.5, -1.5)$、$(2.5, -1.5)$ 与 $(0, 2.5)$，权重 $0.5$、$0.3$ 与 $0.2$，标准差（standard deviation）$0.5$（:numref:`sec_diffusion-denoising`）。把平面量化到 $[-5, 5]^2$ 上的 $32 \times 32$ 网格，就把每个样本变成一对词元，即它的格子沿两轴的下标。对的表 $p$ 有三个团块（blob），每个模式一个。它的边际 $p^1$ 与 $p^2$ 沿第一轴有三个峰，沿第二轴只有两个，因为两个模式共用一个高度。边际的乘积 $p^1 \otimes p^2$ 独立地抽取两个词元，并在一个轴的峰与另一个轴的峰的每一个交叉处放上一个团块：六个团块，其中三个处在没有数据的地方。

现在取一个*精确*网络，它在每个被掩码位置上的预测，是给定未掩码词元时该词元的真实条件分布。在线性调度下作 $S$ 次相等的跳跃，每一次 $\Delta_k = 1/S$，因此两个词元在同一次跳跃中被揭示的概率是 $S \cdot (1/S)^2 = 1/S$，而在那个事件里，这一对来自 $p^1 \otimes p^2$。否则一个词元从其边际抽取，另一个稍后从其条件分布抽取，这一对来自 $p$。采样器从下面的混合中抽取

$$
\left(1 - \tfrac{1}{S}\right) p + \tfrac{1}{S}\, p^1 \otimes p^2 .
$$

以总变差（total variation）计，即两张概率表的绝对差之和的一半，这个混合离 $p$ 的距离是 $\mathrm{TV}(p^1 \otimes p^2, p)/S$。误差按步数的倒数下降，并随词元之间的依赖而增大。

一步的误差可以在计算任何东西之前就预言出来。乘积的三个幻影（phantom）团块得到质量 $0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$，若没有团块重叠，这就是总变差。格子概率分解成一维高斯积分，因此下面的单元格精确地算出 $p$，以及它的熵（entropy）、两个词元的互信息（mutual information），和精确网络的采样器在四种步数下的误差。

```{.python .input #discrete-diffusion-parallel-reveals-and-the-independence-error-2}
%%tab pytorch, jax
mix = d2l.GaussianMixture.three_modes()
means, weights = np.float64(mix.means), np.float64(mix.weights)
K, T = 32, 32                 # vocabulary of each token; number of steps
edges = np.linspace(-5, 5, K + 1)
cdf = ndtr((edges - means[:, :, None]) / mix.std)  # (modes, axes, K + 1)
cdf[:, :, 0], cdf[:, :, -1] = 0, 1      # edge cells extend to infinity
cell = np.diff(cdf, axis=2)             # mass of each cell, per mode, axis
table = np.einsum('m,mi,mj->ij', weights, cell[:, 0], cell[:, 1])
p1, p2 = table.sum(1), table.sum(0)     # marginals of the two tokens
product = np.outer(p1, p2)
H = lambda p: -xlogy(p, p).sum()        # entropy in nats
tv = lambda p, q: np.abs(p - q).sum() / 2
mutual = H(p1) + H(p2) - H(table)
print(f'entropy {H(table):.3f} nats, mutual information {mutual:.3f} nats')
for S in (1, 2, 8, 32):
    print(f'{S:>2} steps, exact network: TV {tv(product, table) / S:.3f}')
```

一步采样器放错了 $0.314$ 的质量，比预言的 $0.32$ 略小，因为相邻的团块略有重叠；三十二步把误差降到 $0.010$。

### 按置信度排序的揭示（Confidence-Ordered Reveals）

许多实用的采样器并不随机揭示。MaskGIT :cite:`Chang.Zhang.Jiang.ea.2022` 与扩散语言模型（diffusion language model）LLaDA :cite:`Nie.Zhu.You.ea.2025` 在每一个被掩码的位置抽取一个候选，保留在各自预测分布下最可能的那些候选，并把其余的再次掩码。这种*置信度重新掩码*（confidence remasking）根据它已经抽到的值来选择揭示哪些词元。这比随机顺序更好吗？两词元的表不经任何训练就能回答。对两个词元，置信度重新掩码从它们的边际抽取两者，$A \sim p^1$、$B \sim p^2$，保留在自己的边际下更可能的那一次抽取，并把另一个从其在被保留者条件下的条件分布中重新抽取。它的输出表是

$$
\begin{aligned}
q(a, b) &= p^1(a)\, P\big(p^2(B) \leq p^1(a)\big)\, p(b \mid a) \\
&\quad + p^2(b)\, P\big(p^1(A) < p^2(b)\big)\, p(a \mid b),
\end{aligned}
$$

其中第一项保留第一个词元的抽取 $a$，第二项保留第二个词元的抽取 $b$。这个单元格把这张表与一步、两次随机跳跃，以及一个固定顺序（第一个词元来自其边际，第二个来自其条件分布）的表相比较。

```{.python .input #discrete-diffusion-diffusion-language-models-in-practice}
%%tab pytorch, jax
c2 = table / p1[:, None]                # p(x2 | x1); each row sums to one
c1 = table / p2[None, :]                # p(x1 | x2); each column sums to one
keep1 = p1[:, None] >= p2[None, :]      # the draw of x1 is the likelier one
confidence = ((product * keep1).sum(1)[:, None] * c2
              + (product * ~keep1).sum(0)[None, :] * c1)
centers = (edges[:-1] + edges[1:]) / 2
grid = np.stack(np.meshgrid(centers, centers, indexing='ij'), -1)
mode = ((grid[:, :, None] - means) ** 2).sum(-1).argmin(-1)  # nearest mode
orders = {'one step': product, 'two random jumps': (product + table) / 2,
          'fixed order': p1[:, None] * c2, 'confidence': confidence}
print(f'{"order":>16} {"TV":>6} {"entropy":>8}  mass near the modes')
for name, q in orders.items():
    masses = ' '.join(f'{q[mode == k].sum():.3f}' for k in range(3))
    print(f'{name:>16} {tv(q, table):6.3f} {H(q):8.3f}  {masses}')
```

在精确条件分布下，词元被抽取之前就固定的顺序，无论从左到右还是随机，只要每步揭示一个词元就是精确的，固定顺序那一行表明了这一点。两次随机跳跃有一半的时间把两个词元一起揭示，并把一步误差减半。出人意料的是，置信度重新掩码同样每步揭示一个词元，但根据它所抽取的值来选择顺序，它离 $p$ 比两次随机跳跃更远，$0.179$ 对 $0.157$。公式说明了原因。来自小模式的一次抽取，边际概率很小，因此倾向于在比较中输掉，于是成为被重新抽取的那一个，而给定胜者的条件分布很少回到这个小模式。采样器追逐模式：最小的模式从 $0.2$ 降到大约 $0.07$，熵从 $4.84$ 降到 $4.41$ 奈特（nat）。在文本上，较低的熵常常读起来像流畅，对一个不完美的网络，先揭示容易的位置也会有帮助。但这个界并不描述这个采样器，也检测不到它的偏差（bias）。它在随机掩码下给预测打分，也就是说，它描述的是随机顺序的采样器。

## 训练好的去噪器（Trained Denoisers）

到目前为止每一个数都来自一张精确的表。现在我们训练网络，先在词元对上，那里每一项误差都可以归因，再到图像上。

### 量化混合（The Quantized Mixture）

词元对的网络接收两个词元的独热编码，掩码是下标 $K$ 处的第三十三个值，再加上时间 $t/T$，并在每个位置上输出 $32$ 个干净值上的 logit。调度是线性的，$T = 32$ 步。

```{.python .input #discrete-diffusion-the-quantized-mixture}
%%tab pytorch
class MaskedMLP(nn.Module):
    """Logits of both clean tokens of a pair, given the masked pair and t."""
    def __init__(self, K, hidden=256):
        super().__init__()
        self.K = K
        self.net = d2l.make_mlp([2 * (K + 1) + 1, hidden, hidden, 2 * K],
                                nn.SiLU())

    def forward(self, z, t):  # z: (n, 2) in {0, ..., K}, where K is the mask
        h = F.one_hot(z, self.K + 1).float().flatten(1)
        return self.net(torch.cat([h, t[:, None]], 1)).view(-1, 2, self.K)

def quantize(x):  # points in the plane to pairs of tokens in {0, ..., K - 1}
    return ((x + 5) / 10 * K).floor().long().clamp(0, K - 1)

alpha_bar = 1 - torch.arange(T + 1) / T     # the linear schedule
```

```{.python .input #discrete-diffusion-the-quantized-mixture}
%%tab jax
class MaskedMLP(nnx.Module):
    """Logits of both clean tokens of a pair, given the masked pair and t."""
    def __init__(self, K, hidden=256, *, rngs):
        self.K = K
        self.net = d2l.make_mlp([2 * (K + 1) + 1, hidden, hidden, 2 * K],
                                nnx.silu, rngs=rngs)

    def __call__(self, z, t):  # z: (n, 2) in {0, ..., K}, where K is the mask
        h = jax.nn.one_hot(z, self.K + 1).reshape(len(z), -1)
        return self.net(jnp.concatenate([h, t[:, None]], 1)).reshape(
            -1, 2, self.K)

def quantize(x):  # points in the plane to pairs of tokens in {0, ..., K - 1}
    return jnp.clip(jnp.floor((x + 5) / 10 * K), 0, K - 1).astype(jnp.int32)

alpha_bar = 1 - jnp.arange(T + 1) / T       # the linear schedule
```

我们用 `d2l.train_regression`（:numref:`sec_diffusion-denoising`）在混合的新抽取上训练它，每批量（batch）512 对，每一对带一个均匀抽取的步，学习率（learning rate）在 6,000 次更新上沿余弦衰减。

```{.python .input #discrete-diffusion-the-quantized-mixture-2}
%%tab pytorch
torch.manual_seed(0)
batch_fn = lambda: (quantize(mix.sample(512)), torch.randint(1, T + 1, (512,)))
loss_fn = lambda model, batch: masked_loss(model, *batch, alpha_bar,
                                           mask_id=K).mean()
_, pair_model, _ = d2l.train_regression(MaskedMLP(K), loss_fn, batch_fn,
                                        6000, cosine=True)
```

```{.python .input #discrete-diffusion-the-quantized-mixture-2}
%%tab jax
def batch_fn(key):
    k1, k2 = jax.random.split(key)
    return (quantize(mix.sample(k1, 512)),
            jax.random.randint(k2, (512,), 1, T + 1))

loss_fn = lambda model, batch, key: masked_loss(model, *batch, alpha_bar,
                                                mask_id=K, key=key).mean()
_, pair_model, _ = d2l.train_regression(
    MaskedMLP(K, rngs=nnx.Rngs(0)), loss_fn, batch_fn, 6000,
    jax.random.key(0), cosine=True)
```

有两个位置时，界里的期望可以精确计算。每一步有三种至少含一个掩码的掩码图案。含 $m$ 个掩码的图案概率为 $u^m (1 - u)^{2 - m}$，其中 $u = 1 - \bar{\alpha}_t$，而 1,024 个对按这张表加权。这个平均不能降到表的熵以下，那是任何模型所能达到的最小平均负对数似然（:numref:`sec_mdl-information_theory`）。网络能接近到什么程度？

让我们对一个精确网络把它算出来，用 $X^1$ 与 $X^2$ 表示从表中抽出的一对里的两个词元。界在逆向链揭示每个词元的那一步给它打分：权重 $w_t$ 乘以该词元在第 $t$ 步被掩码的概率 $1 - \bar{\alpha}_t$，等于 $\bar{\alpha}_{t-1} - \bar{\alpha}_t$，也就是逆向链在第 $t$ 步揭示它的概率。当两个词元在不同的步被揭示时，第一个由其边际预测，第二个由其在第一个条件下的条件分布预测；合在一起的代价是 $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$，别无其他。同一步被揭示的两个词元由其边际独立预测，代价是 $H(X^1) + H(X^2)$ 而不是 $H(X^1, X^2)$，多出来的是互信息 $I(X^1; X^2)$（:numref:`sec_mdl-mutual-information`）。在线性调度下，每个词元在给定的一步被揭示的概率是 $1/T$，因此两者在同一步被揭示的概率是 $T \cdot (1/T)^2 = 1/T$，精确网络达到

$$
H(X^1, X^2) + \frac{I(X^1; X^2)}{T}
$$

（练习 :exref:`ex_discrete-diffusion-revealed-together` 把这个论证变成对每一种调度的证明）。任何独立预测各位置的网络都不能降到这个下限（floor）以下，$4.840 + 0.479/32 \approx 4.855$ 奈特。当 $T \to \infty$ 时，没有两个词元在同一步被揭示，下限降到熵。

```{.python .input #discrete-diffusion-the-quantized-mixture-3}
%%tab pytorch
@torch.inference_mode()
def exact_bound(model, table, alpha_bar, mask_id):
    """The bound averaged over the table, summed exactly over t and masks."""
    T, K = len(alpha_bar) - 1, len(table)
    pairs = torch.cartesian_prod(torch.arange(K), torch.arange(K))
    p, total = torch.tensor(table.flatten(), dtype=torch.float32), 0.0
    for t in range(1, T + 1):
        u = 1 - alpha_bar[t]
        w = (alpha_bar[t - 1] - alpha_bar[t]) / u
        for masked in torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.bool):
            z, m = torch.where(masked, mask_id, pairs), masked.sum()
            logp = torch.log_softmax(model(z, torch.full((K * K,), t / T)), -1)
            nll = -(logp.gather(-1, pairs[..., None])[..., 0] * masked).sum(1)
            total += u ** m * (1 - u) ** (2 - m) * w * (p @ nll)
    return float(total)

bound = exact_bound(pair_model, table, alpha_bar, mask_id=K)
print(f'exact bound {bound:.3f} nats; '
      f'entropy {H(table):.3f}, floor {H(table) + mutual / T:.3f}')
```

```{.python .input #discrete-diffusion-the-quantized-mixture-3}
%%tab jax
def exact_bound(model, table, alpha_bar, mask_id):
    """The bound averaged over the table, summed exactly over t and masks."""
    T, K = len(alpha_bar) - 1, len(table)
    pairs = jnp.stack(jnp.meshgrid(jnp.arange(K), jnp.arange(K),
                                   indexing='ij'), -1).reshape(-1, 2)
    p, total = jnp.asarray(table.flatten(), jnp.float32), 0.0
    for t in range(1, T + 1):
        u = 1 - alpha_bar[t]
        w = (alpha_bar[t - 1] - alpha_bar[t]) / u
        for masked in jnp.array([[1, 0], [0, 1], [1, 1]], dtype=bool):
            z, m = jnp.where(masked, mask_id, pairs), masked.sum()
            logp = jax.nn.log_softmax(model(z, jnp.full(K * K, t / T)))
            nll = -(jnp.take_along_axis(logp, pairs[..., None], -1)[..., 0]
                    * masked).sum(1)
            total += u ** m * (1 - u) ** (2 - m) * w * (p @ nll)
    return float(total)

bound = exact_bound(pair_model, table, alpha_bar, mask_id=K)
print(f'exact bound {bound:.3f} nats; '
      f'entropy {H(table):.3f}, floor {H(table) + mutual / T:.3f}')
```

这个界高出熵不到百分之二奈特：模型已经学会了每个词元的边际，以及给定另一个词元时它的条件分布。差距几乎全部是下限；网络自己高出下限的超出量在千分之一奈特的量级。下限不只是界的松弛：精确网络的三十二步采样器所建模的是 $(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$，而不是 $p$。界和采样器对失去了什么是一致的。

训练出的采样器失去的是不是同样的东西？有两个词元时，它的输出表可以求和而不是抽样。每个词元在第 $k$ 次跳跃中被揭示的概率是 $\Delta_k$（代码里的 `pi`），与另一个独立。一起被揭示的词元从网络在该水平上的两个边际中抽取，稍后被揭示的词元从其在第一个条件下的条件分布中抽取。`conditionals` 从一个词元对模型读出这些预测，`sampler_table` 对跳跃求和；喂进真实的边际和条件分布时，它必须复现前面印出的精确网络的误差。

```{.python .input #discrete-diffusion-the-quantized-mixture-4}
%%tab pytorch
@torch.inference_mode()
def conditionals(model, tau):
    """A pair model's predictions at time tau: both marginals with both
    tokens masked, then c2[a, b] = q(x2 = b | x1 = a), c1[a, b] = q(x1 = a |
    x2 = b)."""
    K = model.K                                   # also the mask index
    a, m = torch.arange(K), torch.full((K,), K)
    z = torch.cat([torch.tensor([[K, K]]),        # both masked
                   torch.stack([a, m], 1),        # x1 = a revealed
                   torch.stack([m, a], 1)])       # x2 = a revealed
    q = torch.softmax(model(z, torch.full((2 * K + 1,), tau)), -1)
    q = q.double().numpy()                        # (2K + 1, 2, K)
    return q[0, 0], q[0, 1], q[1:K + 1, 1], q[K + 1:, 0].T
```

```{.python .input #discrete-diffusion-the-quantized-mixture-4}
%%tab jax
def conditionals(model, tau):
    """A pair model's predictions at time tau: both marginals with both
    tokens masked, then c2[a, b] = q(x2 = b | x1 = a), c1[a, b] = q(x1 = a |
    x2 = b)."""
    K = model.K                                   # also the mask index
    a, m = jnp.arange(K), jnp.full(K, K)
    z = jnp.concatenate([jnp.array([[K, K]]),     # both masked
                         jnp.stack([a, m], 1),    # x1 = a revealed
                         jnp.stack([m, a], 1)])   # x2 = a revealed
    q = jax.nn.softmax(model(z, jnp.full(2 * K + 1, tau)))
    q = np.float64(q)                             # (2K + 1, 2, K)
    return q[0, 0], q[0, 1], q[1:K + 1, 1], q[K + 1:, 0].T
```

给定一个签名与 `conditionals` 相同的函数 `cond`，`sampler_table` 对所有跳跃组合求和，形成 $S$ 步去掩码采样器的精确输出分布；我们对 `pair_model` 与 `exact`、在 $S \in \{32, 8, 2, 1\}$ 上，把它与真实联合 `table` 比较：

```{.python .input #discrete-diffusion-the-quantized-mixture-1}
%%tab pytorch, jax
def sampler_table(cond, steps, alpha_bar):
    """Exact output table of `unmask` on a pair; cond(t / T) returns the
    predictions at level t in the order of `conditionals`."""
    T = len(alpha_bar) - 1
    levels = [round(l) for l in np.linspace(T, 0, steps + 1)]
    pi = np.float64([float(alpha_bar[s] - alpha_bar[t])  # P(revealed in jump)
                     for t, s in zip(levels[:-1], levels[1:])])[:, None]
    q1, q2, c2, c1 = map(np.stack, zip(*[cond(t / T) for t in levels[:-1]]))
    before1 = np.cumsum(pi * q1, 0) - pi * q1     # revealed in earlier jumps
    before2 = np.cumsum(pi * q2, 0) - pi * q2
    return (np.einsum('j,ja,jb->ab', pi[:, 0] ** 2, q1, q2)   # same jump
            + np.einsum('ja,jab->ab', pi * before1, c2)       # x1 first
            + np.einsum('jb,jab->ab', pi * before2, c1))      # x2 first

exact = lambda tau: (p1, p2, c2, c1)  # the true marginals and conditionals
print('TV to the table: trained and exact network; TV between the two')
for S in (32, 8, 2, 1):
    q = sampler_table(lambda tau: conditionals(pair_model, tau), S, alpha_bar)
    q_exact = sampler_table(exact, S, alpha_bar)
    print(f'{S:>2} steps: trained {tv(q, table):.3f}, exact '
          f'{tv(q_exact, table):.3f}, between {tv(q, q_exact):.3f}')
```

精确那一列复现 $0.314/S$，训练出的采样器在每一种步数上都跟着它。网络自己的误差，即训练出的表与精确表之间的距离，对每一个 $S$ 大约都是 $0.01$。这个误差使三十二步处的距离加倍，$0.020$ 对 $0.010$，而在一步或两步时几乎无所谓。更多的步去不掉它；只有更好的网络才行。

下面的面板显示 2,000 个数据对，以及每个采样器用 `unmask` 抽出的 2,000 对，每一个随机放在自己的格子内部。一步采样器填上三个幻影团块，也就是一个模式的列与另一个模式的行交叉的地方。

```{.python .input #discrete-diffusion-the-quantized-mixture-5}
%%tab pytorch
torch.manual_seed(1)
pairs = [quantize(mix.sample(2000))] + [
    unmask(pair_model, (2000, 2), S, alpha_bar, mask_id=K) for S in (32, 1)]
decode = lambda z: (z + torch.rand(len(z), 2)) / K * 10 - 5  # inside cell
d2l.scatter_panels([decode(z) for z in pairs], ['data', '32 steps', '1 step']);
```

```{.python .input #discrete-diffusion-the-quantized-mixture-5}
%%tab jax
k0, k32, k1, *kc = jax.random.split(jax.random.key(1), 6)
pairs = [quantize(mix.sample(k0, 2000))] + [
    unmask(pair_model, (2000, 2), S, alpha_bar, mask_id=K, key=k)
    for S, k in ((32, k32), (1, k1))]
decode = lambda z, k: (z + jax.random.uniform(k, z.shape)) / K * 10 - 5
d2l.scatter_panels([decode(z, k) for z, k in zip(pairs, kc)],
                   ['data', '32 steps', '1 step']);
```

### 作为二值词元的图像（Images as Binary Tokens）
:label:`subsec_diffusion-binary-images`

两个词元展示机制；一幅图像把它展示到规模上。图像上的掩码扩散作用在学到的分词器（tokenizer）的离散码上 :cite:`Chang.Zhang.Jiang.ea.2022`。二值像素在这里代替这种码，因为它们不需要分词器。把 Fashion-MNIST 在一半强度处取阈值，就使每个像素成为一个有两个取值的词元，被掩码的像素则有第三个。一幅图像于是是网格上 784 个词元的序列，因此网络可以是本章的 U-Net（:numref:`sec_diffusion-images`）；它把独热编码当作三个输入通道（channel），并返回干净像素的 logit，作为两个输出通道。损失和采样器就是词元对的那些，线性调度为 $T = 100$ 步，掩码在下标 2。

```{.python .input #discrete-diffusion-images-as-binary-tokens}
%%tab pytorch
X, _, X_test, _ = d2l.load_fashion_mnist_pm1(binary=True)  # (n, 28, 28)
T_img = 100                                   # steps of the image chain
alpha_bar_img = 1 - torch.arange(T_img + 1, device=X.device) / T_img

class MaskedUNet(nn.Module):
    """d2l.UNet on one-hot pixels (black, white, mask); clean-pixel logits."""
    def __init__(self):
        super().__init__()
        self.unet = d2l.UNet(in_channels=3, out_channels=2)

    def forward(self, z, t):  # z: (n, 28, 28) in {0, 1, 2}
        x = F.one_hot(z, 3).float().permute(0, 3, 1, 2)
        return self.unet(x, t).permute(0, 2, 3, 1)  # (n, 28, 28, 2)
```

```{.python .input #discrete-diffusion-images-as-binary-tokens}
%%tab jax
X, _, X_test, _ = d2l.load_fashion_mnist_pm1(binary=True)  # (n, 28, 28)
T_img = 100                                   # steps of the image chain
alpha_bar_img = 1 - jnp.arange(T_img + 1) / T_img

class MaskedUNet(nnx.Module):
    """d2l.UNet on one-hot pixels (black, white, mask); clean-pixel logits."""
    def __init__(self, *, rngs):
        self.unet = d2l.UNet(in_channels=3, out_channels=2, rngs=rngs)

    def __call__(self, z, t):  # z: (n, 28, 28) in {0, 1, 2}
        return self.unet(jax.nn.one_hot(z, 3), t)  # (n, 28, 28, 2)
```

训练在 128 幅图像的批量上做 6,000 次更新，学习率恒定，并对权重做移动平均（moving average），半衰期（half-life）为 1,000 次更新。

```{.python .input #discrete-diffusion-images-as-binary-tokens-2}
%%tab pytorch
torch.manual_seed(2)
def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    return X[i], torch.randint(1, T_img + 1, (128,), device=X.device)

loss_fn = lambda model, batch: masked_loss(  # per pixel
    model, *batch, alpha_bar_img, mask_id=2).mean() / (28 * 28)
_, unet, _ = d2l.train_regression(MaskedUNet().to(X.device), loss_fn,
                                  batch_fn, 6000)
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-2}
%%tab jax
def batch_fn(key):
    k1, k2 = jax.random.split(key)
    return (X[jax.random.randint(k1, (128,), 0, len(X))],
            jax.random.randint(k2, (128,), 1, T_img + 1))

loss_fn = lambda model, batch, key: masked_loss(  # per pixel
    model, *batch, alpha_bar_img, mask_id=2, key=key).mean() / (28 * 28)
_, unet, _ = d2l.train_regression(MaskedUNet(rngs=nnx.Rngs(2)), loss_fn,
                                  batch_fn, 6000, jax.random.key(2))
```

我们在 1,000 幅留出（held-out）图像上估计这个界，每幅图像、每个水平一次随机掩码，并与一个把像素当作独立的模型的交叉熵比较，后者用训练集里每个位置上白色的频率。

```{.python .input #discrete-diffusion-images-as-binary-tokens-3}
%%tab pytorch
X_eval = X_test[:1000]
with torch.inference_mode():
    bound = sum(masked_loss(unet, X_eval, torch.full_like(X_eval[:, 0, 0], t),
                            alpha_bar_img, mask_id=2).mean()
                for t in range(1, T_img + 1)) / T_img
white = X.float().mean(0).clamp(1e-6, 1 - 1e-6)  # frequency of white
indep = -torch.where(X_eval == 1, white.log(), (1 - white).log()).sum((1, 2))
bits = lambda nats: f'{nats / math.log(2) / (28 * 28):.3f} bits per pixel'
print(f'bound {bits(bound)}, independent pixels {bits(indep.mean())}')
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-3}
%%tab jax
X_eval, keys = X_test[:1000], jax.random.split(jax.random.key(3), T_img)
term = nnx.jit(lambda model, x0, t, key: masked_loss(
    model, x0, jnp.full(len(x0), t), alpha_bar_img, mask_id=2,
    key=key).mean())
bound = sum(term(unet, X_eval, t, k)
            for t, k in zip(range(1, T_img + 1), keys)) / T_img
white = jnp.clip(X.mean(0), 1e-6, 1 - 1e-6)  # frequency of white
indep = -jnp.where(X_eval == 1, jnp.log(white), jnp.log(1 - white)).sum((1, 2))
bits = lambda nats: f'{nats / math.log(2) / (28 * 28):.3f} bits per pixel'
print(f'bound {bits(bound)}, independent pixels {bits(indep.mean())}')
```

这个界大约是每像素 0.17 比特，独立像素大约是 0.70：按码长来读，一幅留出的服装大约 135 比特，而不是大约 550。独立像素诚然是一把很弱的标尺，因为几乎任何看一个像素的邻居的模型都能以很大的幅度胜过它们。这次运行所确立的是差距的大小：一个刻画像素之间依赖的模型，至少省下独立像素码长的四分之三，而网络已经学到足够多的这种依赖来做到这一点。公平的对手会是一个同样大小的模型，按光栅顺序（raster order）一次揭示一个像素。我们这里不训练这样一个模型；:numref:`subsec_diffusion-autoregression` 报告掩码扩散与从左到右的模型在文本上如何比较。

采样器以一百步抽取 1,000 幅图像；网格显示前 48 幅。

```{.python .input #discrete-diffusion-images-as-binary-tokens-4}
%%tab pytorch
torch.manual_seed(3)
z100 = unmask(unet, (1000, 28, 28), T_img, alpha_bar_img, mask_id=2)
d2l.show_gray(z100[:48], 6, 8, scale=0.8);
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-4}
%%tab jax
z100 = unmask(unet, (1000, 28, 28), T_img, alpha_bar_img, mask_id=2,
              key=jax.random.key(4))
d2l.show_gray(z100[:48], 6, 8, scale=0.8);
```

大多数样本是认得出的二值服装，比前面几节的灰度样本更粗糙；大约五分之一是碎片或近乎空白。六千次更新让 U-Net 训练不足，这在这里可以接受：实验关心的是界和步数，不是最好的服装。一百次跳跃的每一次揭示大约八个像素，抽取所依据的预测看得到此前各次跳跃里揭示的每一个像素。下一张网格用四次跳跃，每次大约 200 个像素。

```{.python .input #discrete-diffusion-images-as-binary-tokens-6}
%%tab pytorch
z4 = unmask(unet, (1000, 28, 28), 4, alpha_bar_img, mask_id=2)
d2l.show_gray(z4[:48], 6, 8, scale=0.8);
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-6}
%%tab jax
z4 = unmask(unet, (1000, 28, 28), 4, alpha_bar_img, mask_id=2,
            key=jax.random.key(5))
d2l.show_gray(z4[:48], 6, 8, scale=0.8);
```

没有一件服装留下来。第一次跳跃从对全掩码图像的预测中独立地抽取它的像素，这些预测只知道服装倾向于出现在哪里，此后每一次跳跃都以这份噪声为条件。剩下来的是一件服装的轮廓，更常常是一件平均服装的轮廓，而不是某一件特定服装的，里面填着纹理。

为了度量四步失去了什么，我们数*麻点*（speckle），即与四个邻居全都不同的像素，在每一种的 1,000 幅图像里数，并把每个比例连同它在这 1,000 幅图像上的标准误（standard error）印出来。第三批走 784 次跳跃，平均每次跳跃一个像素，以表明一百步仍然失去什么。这条链的一百个水平装不下那么多次跳跃：`unmask` 把它的水平舍入到链的水平上，而两个相等水平之间的跳跃什么也不揭示。因此这些跳跃跑在它们自己的、有 784 个水平的线性调度上。它们的时间 $k/784$ 大多数落在网络受训的那一百个时间之间（最后七个低于最小的那个），而被掩码像素的数目无论如何都把时间告诉了它。

```{.python .input #discrete-diffusion-images-as-binary-tokens-7}
%%tab pytorch
def speckles(z):
    """Per image, the fraction of interior pixels unlike all four neighbors."""
    c = z[:, 1:-1, 1:-1]
    unlike = ((c != z[:, :-2, 1:-1]) & (c != z[:, 2:, 1:-1])
              & (c != z[:, 1:-1, :-2]) & (c != z[:, 1:-1, 2:]))
    return unlike.float().mean((1, 2))

alpha_bar_784 = 1 - torch.arange(785, device=X.device) / 784  # 784 levels
z784 = unmask(unet, (1000, 28, 28), 784, alpha_bar_784, mask_id=2)
for name, z in (('data', X[:1000]), ('784 steps', z784), ('100 steps', z100),
                ('4 steps', z4)):
    per_image = speckles(z)
    print(f'{name:>9}: speckles {per_image.mean():.4f}, standard error over '
          f'the 1,000 images {per_image.std() / len(z) ** 0.5:.5f}')
```

```{.python .input #discrete-diffusion-images-as-binary-tokens-7}
%%tab jax
def speckles(z):
    """Per image, the fraction of interior pixels unlike all four neighbors."""
    c = z[:, 1:-1, 1:-1]
    unlike = ((c != z[:, :-2, 1:-1]) & (c != z[:, 2:, 1:-1])
              & (c != z[:, 1:-1, :-2]) & (c != z[:, 1:-1, 2:]))
    return unlike.mean((1, 2))

alpha_bar_784 = 1 - jnp.arange(785) / 784          # 784 levels
z784 = unmask(unet, (1000, 28, 28), 784, alpha_bar_784, mask_id=2,
              key=jax.random.key(6))
for name, z in (('data', X[:1000]), ('784 steps', z784), ('100 steps', z100),
                ('4 steps', z4)):
    per_image = speckles(z)
    print(f'{name:>9}: speckles {per_image.mean():.4f}, standard error over '
          f'the 1,000 images {per_image.std(ddof=1) / len(z) ** 0.5:.5f}')
```

数据在每千个内部像素里大约有四个麻点，四步样本大约是九倍：这是一步词元对的幻影团块在图像上的对应物。一百步样本大约是数据计数的两倍，那里有两个原因混在一起：每次跳跃仍然出现大约八个像素，而且网络在 6,000 次更新之后并不完美。784 步那一行把它们拆开。更多的跳跃缩小独立性误差，并把网络自己的误差留在原处，正如在词元对上那样，而每次跳跃一个像素去掉一百步超出量的三分之二到四分之三。单是图像的抽取会不会造成那次下降？两行来自同一个网络，因此每一种的 1,000 幅图像是比较里唯一的机会。每一个计数都是独立图像上的均值，标准误为 0.00016 到 0.0002，两个这样的均值之差的标准误大约是 0.00026；下降大约是它的十倍。因此一百步所失去的大部分是独立性误差，不是网络。其余的部分使 784 步样本的麻点大约是数据的 1.3 倍，仍然比数据高出一个差值的大约四个标准误，那是网络自己的误差，加上一个像素很少与邻居共用同一次跳跃时残留的那一点独立性；练习 :exref:`ex_discrete-diffusion-pairs-revealed`e 把两者分开。

## 近邻与回顾（Neighbors and Retrospect）

本节按掩码扩散自己的方式处理了它。它在书中的近邻是 :numref:`sec_gpt` 与 :numref:`sec_transformer` 的语言模型，它的来源是本章前面的各节。

### 扩散与自回归（Diffusion and Autoregression）
:label:`subsec_diffusion-autoregression`

训练过 :numref:`sec_gpt` 的语言模型的读者会想知道它与这里的模型有什么关系。两词元的表给出回答，只要我们按采样器每步揭示的词元数来给它们分类。

按固定顺序、从左到右、每步揭示一个词元，采样器就具有 :numref:`sec_gpt` 的语言模型的形式。它的条件分布是网络在未掩码前缀（prefix）加掩码其余部分的输入上的预测。在词元对上，这就是四种顺序那张表里的固定顺序一行，离 $p$ 的距离是 $0.000$：在精确条件分布下，一条每次揭示一个词元的链是精确的，它的损失就是熵。

按均匀随机的顺序、每步揭示一个词元，采样器就是一个*顺序无关自回归模型*（order-agnostic autoregressive model）:cite:`Uria.Murray.Larochelle.2014`，它的损失对所有顺序的负对数似然取平均。:citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` 表明，这个损失就是 :numref:`subsec_diffusion-masked-ce` 里一个忽略时间的网络的连续时间界（练习 :exref:`ex_discrete-diffusion-order-agnostic` 用一个 Beta 积分（Beta integral）把它推导出来），:citet:`Ou.Nie.Xue.ea.2025` 则表明忽略时间毫无损失，因为被掩码词元的最佳预测只依赖于已经揭示的词元。因此一个掩码扩散模型是作为同时覆盖所有顺序的语言模型来训练的。对精确网络，每一种顺序给出同一个联合似然，即数据的熵，所以它的连续时间界是紧的。这就是从顺序一侧看到的词元对的下限：当 $T \to \infty$ 时没有两个词元被一起揭示，超出量 $I/T$ 消失。

每步揭示若干个词元，采样器就招致独立性误差：在词元对上，$S$ 次跳跃从边际的乘积中抽取 $1/S$ 的质量，$T$ 步的界上升 $I/T$。作为交换，$S$ 次网络求值生成 $L$ 个词元，而从左到右的模型需要 $L$ 次。

不过这两种求值的大小并不相同。一个缓存其键与值的从左到右模型（:numref:`sec_kv-cache`）每步处理一个新词元。去噪器没有因果掩码（causal mask），因此一个被揭示的词元会改变每一个位置上的激活（activation），没有什么可以缓存，每一次求值都是对全部 $L$ 个位置的完整一遍。按词元遍数来计，代价大约是 $L$ 对 $S L$。因此并行解码（parallel decoding）省下的是顺序的步，以及随之而来的延迟（latency），而它的总算术量通常更高。Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` 靠跨步复用近似缓存收回一部分，分块扩散（block diffusion）:cite:`Arriola.Gokaslan.Chiu.ea.2025` 则靠一块接一块地解码，并对已经完成的块保持精确缓存。

最远的一端站着 BERT :cite:`Devlin.Chang.Lee.ea.2018`，它藏起一段文本中 15% 的词元，并从两侧预测它们；:numref:`sec_transformer` 的掩码语言模型做同样的事，以概率 15% 掩码每一个字节。限制在这单独一个掩码水平上，损失 :eqref:`eq_diffusion-masked-loss` 就变成它们的掩码词元目标，即隐藏词元的负对数似然之和，差别只在于 BERT 会把一部分掩码换成随机词元或保持不变的词元。因此掩码语言模型是一步的离散扩散模型 :cite:`Austin.Johnson.Ho.ea.2021`，尽管它只见过一个掩码水平；从全掩码序列出发的采样器会给它看远离任何训练输入的输入。

介于这些极端之间的，是今天的扩散语言模型，它的去噪器是一个没有因果掩码的 Transformer，词表里多一个 $[\textrm{M}]$ 的条目，并且没有时间输入 :cite:`Nie.Zhu.You.ea.2025`。它们得到了什么？在数据充裕的地方不是似然：从头到尾都是新数据时，掩码扩散要达到同样的损失，需要比自回归模型多一个常数因子的计算量 :cite:`Nie.Zhu.Du.ea.2025`。当数据稀缺并被重复许多次时，它可以领先 :cite:`Prabhudesai.Wu.Zadeh.ea.2025`，作者把这归因于随机掩码充当了数据增广（data augmentation）。这些模型的理由在于并行解码，它每次网络求值写下许多词元，因此需要更少的顺序步，以及填空（infilling），它以一段空隙两侧的文本为条件。

### 回顾中的扩散模型（Diffusion Models in Retrospect）
:label:`subsec_diffusion-retrospect`

除延伸阅读之外，本章到此结束，进阶（Advanced）部分也随之结束，因此让我们回顾一次。贯穿每一节的是一个想法：一个在每一个噪声水平（noise level）上从含噪点预测干净点的网络就是一个生成器（generator），采样器则把这些预测积分成数据。对词元，含噪点变成一条部分擦除的序列，预测变成被擦除的取值上的一个分布，积分变成一串揭示；界原样带了过来。

这个回答的每一部分都有一个缺点，实践者会全部遇到。密度（density）以一个界的形式到来，给出最好的界的加权并不是给出最好样本的加权（:numref:`sec_diffusion-design-space`）。回归替换了 :numref:`chap_gans` 的对抗博弈（adversarial game），但采样要多次调用网络：原始 DDPM 链要一千次，好的求解器（solver）要几十次（:numref:`sec_diffusion-samplers`），只有在第二轮训练蒸馏出一个学生（student）之后才是少数几次（:numref:`sec_diffusion-few-step`）。潜在空间（latent space）使大图像变得负担得起，但增加了第二个模型，即自编码器，先训练再冻结（:numref:`sec_diffusion-latent`）。而对文本，每次求值许多词元带来独立性误差，采样器也不能收回它已经写下的东西。

若干问题仍未解决。沿其教师（teacher）的轨迹训练的少步（few-step）学生仍然落后于教师。能与教师持平或超过教师的学生，给分布匹配（distribution matching）加上一个评论家（critic），并放弃从噪声到样本的映射（:numref:`sec_diffusion-few-step`）。还没有一种单一加权已知能同时给出最好的似然和最好的样本。掩码扩散与自回归在文本上的计算量差距，在最大规模上是否持续，正由尺度远超书中任何已有实验的实验所决定，而这些实验的尺度远超本书[；语言模型部分会在它所综述的架构中回到扩散语言模型（:numref:`sec_lm_architectures_fr`）]{.content-visible when-profile="staging"}。

## 小结

离散扩散经由行随机转移矩阵 $\mathbf{Q}_t$ 腐蚀分类词元；在吸收核下，每个词元以概率 $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ 度过 $t$ 步，否则被换成 $[\textrm{M}]$。它对负对数似然的变分界简化为掩码词元交叉熵的加权和，权重 $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$（线性调度下为 $1/t$），连续时间极限是 $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$，其中独立掩码使被掩码位置上最优的干净词元分布成为时间无关（time-agnostic）的。因为逆向模型在每一步内按位置分解，同时去掩码多个词元会招致独立性误差：在两词元分布 $p$ 上，$S$ 次相等的线性跳跃从 $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ 中抽样，总变差误差正比于 $1/S$，而 $T$ 步界的下限高出熵 $H(X^1, X^2)$ 的量是 $I(X^1; X^2)/T$。从去掩码的调度看过去，掩码扩散把经典序列模型连在一起：从左到右每步揭示一个词元恢复自回归建模（:numref:`sec_gpt`），按随机顺序每步揭示一个词元恢复顺序无关的自回归，而在单一掩码率 $u = 0.15$ 上训练则恢复 BERT（:numref:`sec_transformer`）。

## 练习

1. **均匀核。** 设前向链使用均匀核 $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$，且每一步 $\beta_t > 0$。
    1. 证明 $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$，且 $\mathbf{x}_t = \mathbf{x}_0$ 的概率为 $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$。因此，在第 $t$ 步呈现出某个取值的词元，可能是被重新抽取得到的。在这个核下，网络必须对每一个位置回答哪个问题，而在吸收核下不必回答？
    1. 由 :eqref:`eq_diffusion-discrete-posterior` 推导后验 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$，把 $\mathbf{x}_t = \mathbf{x}_0$ 与 $\mathbf{x}_t \neq \mathbf{x}_0$ 两种情形分开处理。证明当 $t \geq 2$ 时，$K$ 个取值中的每一个都有正概率，与两点后验 :eqref:`eq_diffusion-masked-posterior` 不同。
    1. 界的散度项在每一个位置上把这个后验与逆向模型比较。为什么它们比 :eqref:`eq_diffusion-masked-loss` 的被加项更费计算？
   :exlabel:`ex_discrete-diffusion-uniform-kernel`

1. [code] **一起被揭示的对。** 设采样器使用水平 $T = t_0 > t_1 > \cdots > t_S = 0$，调度满足 $\bar{\alpha}_0 = 1$ 与 $\bar{\alpha}_T = 0$，并记 $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ 为 $\bar{\alpha}$ 在第 $k$ 次跳跃中的增量，其中 $k = 0, \ldots, S - 1$。
    1. 在水平 $t_k$ 上的较粗链里，一个词元在第 $k$ 次跳跃中被揭示的概率是 $\Delta_k$，与其他位置独立。证明两个词元在同一次跳跃中被揭示的概率是 $\rho = \sum_k \Delta_k^2$，并且在所有和为 1 的 $S$ 个增量中，相等增量 $\Delta_k = 1/S$ 使 $\rho$ 最小。
    1. 证明在精确网络下，采样器从 $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$ 中抽取量化混合的两个词元。
    1. 对一条 $L$ 个词元的序列和相等的增量，计算在同一次跳跃中被揭示的词元对的期望数目。对 $L = 1024$，多少步能把它保持在 1 以下？为什么这个计数高估了采样器在文本上的误差？
    1. 一次不揭示任何词元的跳跃，使下一次跳跃的输入保持不变。一个其网络忽略时间的采样器，正如精确网络按练习 :exref:`ex_discrete-diffusion-time-agnostic`a 所做的那样，因此可以先抽取揭示的决定，并且只在至少揭示一个词元的跳跃里对网络求值。证明在线性调度下作 $S$ 次相等跳跃时，对 $L$ 个词元，期望求值次数是 $S\, (1 - (1 - 1/S)^L)$。对词元对取 $S = 32$、对二值图像取 $S = 100$ 与 $S = 784$、以及对 $L = S = 1024$ 求它的值。
    1. :numref:`subsec_diffusion-binary-images` 的 784 步样本保留了百步麻点超出量的四分之一到三分之一。证明在 $S$ 次相等跳跃下，一个内部像素与它的四个邻居中至少一个共用同一次跳跃的概率是 $1 - (1 - 1/S)^4$，并对 $S = 4$、$100$ 与 $784$ 求值。然后把 `unet` 的更新次数加倍，再数一次 100 次跳跃与 784 次跳跃处的麻点。哪一个计数下降，这关于剩余超出量里属于网络的那一份说明了什么？
   :exlabel:`ex_discrete-diffusion-pairs-revealed`

1. **两种逆向参数化。** ● 逆向模型 :eqref:`eq_diffusion-x0-parameterization` 把后验对网络的预测取平均。:citet:`Austin.Johnson.Ho.ea.2021` 则令

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   对网络输出 $\tilde{p}_{\boldsymbol{\theta}}$，它按 $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ 重新加权每一个候选。对大多数核，两种形式并不相同。令 $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ 与 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ 表示前向过程从数据出发时的条件分布。
    1. 取单个词元。证明若 :eqref:`eq_diffusion-x0-parameterization` 中的预测等于 $q(\mathbf{x}_0 \mid \mathbf{x}_t)$，则逆向模型就是真实的逆向转移 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$，对每一个核都成立。
    1. 证明在吸收核下，权重 $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ 对一个被掩码位置上的每一个候选都相同，因此两种形式一致。
   :exlabel:`ex_discrete-diffusion-two-forms`

1. [code] **时间无关的预测。** ● 本节论证了，在吸收核下，被掩码位置上的最佳预测不依赖于 $t$ :cite:`Ou.Nie.Xue.ea.2025`。
    1. 把这个论证写成一个短证明。它用到吸收前向过程的哪一条性质？对均匀核是否同样成立？
    1. :numref:`sec_transformer` 的掩码语言模型以概率 15% 独立地掩码每一个词元。由 (a)，它的精确预测就是采样器在那种密度的掩码图案上所需要的预测。对 $L = 512$ 个词元的序列，求这样一个模型在训练中见到的被掩码比例的范围，比如说在 15% 的三个标准差之内。从全掩码序列出发、在线性调度下取 $S = 512$ 个等间距水平的一次运行，有多大比例的步向网络展示这个范围内的被掩码比例？
    1. `MaskedMLP` 把时间当作输入。固定第一个词元被掩码、第二个词元被观测到的图案，并计算 `pair_model` 在第二个词元的全部 32 个取值上、$t \in \{1, 16, 31\}$ 即时间输入 $t/32$ 处的预测。然后计算两种 Kullback–Leibler 散度（Kullback–Leibler divergence），每一种都对第二个词元的边际取平均：$t = 16$ 与 $t = 31$ 处的预测相对于 $t = 1$ 处预测的散度，以及每个 $t$ 处的预测相对于 `table` 的精确条件分布的散度（把概率截断（clamp）在 $10^{-12}$）。两种散度的大小，关于训练好的网络如何使用它的时间输入说明了什么？
   :exlabel:`ex_discrete-diffusion-time-agnostic`

1. [code] **精确网络的下限。** ● 设满足 $\bar{\alpha}_0 = 1$ 与 $\bar{\alpha}_T = 0$ 的调度具有增量 $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$，并考虑量化混合的两个词元。
    1. 证明精确网络的界 :eqref:`eq_diffusion-masked-loss` 在真实表上取平均后为

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       写出第 $t$ 步的项，用上三种掩码图案及其概率；$(1 - \bar{\alpha}_t)^2$ 的一个裂项和给出对 $t$ 的求和。核验线性调度给出 $H(X^1, X^2) + I(X^1; X^2)/T$。
    1. 对调度 $\bar{\alpha}_t = 1 - (t/T)^2$ 求出这个和的闭式，并在 $T = 32$ 处求值，把下限与线性调度的下限比较。为什么当 $T \to \infty$ 时调度的选择不再要紧？
    1. 写一个调用签名与 `MaskedMLP` 相同的函数，返回由 `table` 算出的精确条件分布的对数，以及两个词元都被掩码时的边际的对数（把概率截断在 $10^{-12}$）。把它传给 `exact_bound`，两种调度分别作为 `alpha_bar`。
    1. 在 (b) 的调度下用 `masked_loss` 训练 `MaskedMLP`，设置与 `pair_model` 所用的相同，并把它的精确界与它的下限、以及与 `pair_model` 的精确界比较。
   :exlabel:`ex_discrete-diffusion-revealed-together`

1. **顺序无关界。** ● 设网络忽略时间，正如精确网络按练习 :exref:`ex_discrete-diffusion-time-agnostic`a 所做的那样，并把它在位置 $i$ 上、恰好集合 $U$ 中的位置未被掩码时的损失写成 $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$。:numref:`subsec_diffusion-masked-ce` 中界的连续时间极限，写成对掩码概率 $u$ 的积分，于是是损失 $\ell(i, U)$ 在 $i \notin U$ 上的一个加权和。:citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` 与 :citet:`Ou.Nie.Xue.ea.2025` 表明，它等于一个顺序无关自回归模型的期望负对数似然 :cite:`Uria.Murray.Larochelle.2014`，

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   其中 $\sigma$ 是 $L$ 个位置的一个均匀随机置换（permutation）。
    1. 当 $|U| = L - m$ 时，求 $\ell(i, U)$ 在积分中的权重。Beta 积分 $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$ 给出它的值。
    1. 求一个随机顺序先揭示 $U$ 的位置、紧接着揭示位置 $i$ 的概率，并得出两个表达式一致。
    1. 对精确网络，每一种顺序给出同一个值。它是哪个值？当 $T \to \infty$ 时与练习 :exref:`ex_discrete-diffusion-revealed-together`a 比较。
    1. 用 Jensen 不等式（Jensen's inequality）证明，这个表达式也是下面这个模型的负对数似然的一个界：该模型均匀随机地抽取一个顺序，然后按这个顺序抽样词元。
   :exlabel:`ex_discrete-diffusion-order-agnostic`

1. [extended] **一个掩码扩散语言模型。** ●● :citet:`Prabhudesai.Wu.Zadeh.ea.2025` 报告，掩码扩散模型比自回归模型更好地利用重复的数据。本题有意重复数据。使用 :numref:`sec_text-sequence` 的字符级窗口 `d2l.TimeMachine(batch_size=64, num_steps=128, tokenization='char', num_train=100000, num_val=3000)`，它的 100,000 个训练窗口从《时间机器》（*The Time Machine*）的前 100,000 个位置开始；在 64 个、每个 128 字符的窗口的小批量（minibatch）上做 2,000 次更新，于是大约 160 次经过这些位置。
    1. 用它的配方 `LMOptimizer`，在这些窗口上把 :numref:`sec_gpt` 的 `GPT` 训练 2,000 次更新，并每 200 次更新记录一次训练损失与验证（validation）损失。验证损失在哪一次更新达到最小，此后两种损失做什么？
    1. 把去噪器建成 `d2l.GPT` 的一个子类，词元数为 `vocab_size + 1`，最后一个是掩码，前向计算接受时间并忽略它，正如本节的论证所允许的。（提示：要去掉因果掩码，覆盖嵌套类 `CausalAttention`，并调用框架的融合注意力（fused attention）且不带掩码。）用 `masked_loss` 和 $T = 128$ 步的线性 `alpha_bar` 把它训练 2,000 次更新。
    1. 每 200 次更新，在验证窗口上以每字符比特估计它的界，每个窗口若干次掩码。把它画在 `GPT` 的验证损失旁边，单位都是每字符比特。比较每条曲线的最佳值以及达到它的那次更新。预期在 `GPT` 开始过拟合（overfitting）之前的每一次更新上，去噪器的界都远高于 `GPT` 的损失：这个差距是缩放研究所度量的代价，不是缺陷。
    1. 若去噪器的界在第 2,000 次更新时仍在下降，就把它继续训练到 8,000 次更新。哪一个模型更晚开始过拟合？在随机掩码的窗口上训练，怎样改变去噪器能从一扇它见过许多次的窗口里记住什么？
    1. 用 $S \in \{128, 32, 8\}$ 步抽样窗口，并与 `GPT` 的样本比较。少步样本在哪里失败？把这些失败与练习 :exref:`ex_discrete-diffusion-pairs-revealed`c 联系起来。
   :exlabel:`ex_discrete-diffusion-language-model`

[讨论](https://d2l.discourse.group/t/36825)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.9]{.kicker}

离散与掩码扩散模型（Discrete and Masked Diffusion Models）<br>**转移矩阵 Q_t · 吸收（掩码）核 · 加权交叉熵证据下界 · 并行去掩码与独立性误差 · BERT 对 GPT**
:::
:::

::: {.slide title="为什么离散词元需要非高斯腐蚀（Why Discrete Tokens Need a Non-Gaussian Corruption）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有连续的向量加法：** 给词元下标 `412`（*"cat"*）加上 $0.3\,\boldsymbol\epsilon$ 没有意义——分类编号没有欧氏度量（Euclidean metric）结构。
- **GPT 的顺序瓶颈（bottleneck）：** 自回归解码 $L = 1{,}024$ 个词元需要 $1{,}024$ 次顺序调用，每一次都是对一个新词元的带缓存的一遍。
- **离散扩散（Austin 等人，2021；Sahoo 等人，2024）：** 经由马尔可夫链把词元腐蚀成掩码 $[\textrm{M}]$，并训练一个双向去噪器，并行地去掩码。
:::

::: {.col .fig .big}
@fig:ch17-diff-discrete-motivation
:::
:::
:::

::: {.slide title="经由转移矩阵的离散前向链（Discrete Forward Chains via Transition Matrices）"}
[有限词表上的马尔可夫链]{.kicker}

::: {.cols .vc}
::: {.col}
$$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathrm{Cat}\big(\mathbf{x}_t;\; \mathbf{x}_0\bar{\mathbf{Q}}_t\big), \qquad \bar{\mathbf{Q}}_t = \mathbf{Q}_1\mathbf{Q}_2\cdots\mathbf{Q}_t$$

- **行随机转移：** 对独热行向量 $\mathbf{x} \in \{0, 1\}^K$，$[\mathbf{Q}_t]_{ij} = P(i \to j)$ 独立地腐蚀每一个位置。
- **精确的贝叶斯后验：** 给定 $(\mathbf{x}_0, \mathbf{x}_t)$，前驱分布是向后概率与向前概率的逐元素积（$\odot$）：
  $$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathrm{Cat}\!\left(\frac{\mathbf{x}_t\mathbf{Q}_t^\top \odot \mathbf{x}_0\bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0\bar{\mathbf{Q}}_t\mathbf{x}_t^\top}\right)$$
:::

::: {.col .fig}
@fig:ch17-diff-transition-matrix
:::
:::
:::

::: {.slide title="算例：两步二元翻转的后验（Worked Example: Two-Step Binary Flip Posterior）"}
[手算离散前向后验]{.kicker}

::: {.cols .vc}
::: {.col}
- **对称的 $10\%$ 二元翻转（$\mathbf{Q}_1 = \mathbf{Q}_2$）：** 从 $\mathbf{x}_0 = (1, 0)$ 出发，两步之后观测到 $\mathbf{x}_2 = (0, 1)$，意味着恰好发生了一次翻转。
- **前向先验 $\odot$ 向后似然：** $\mathbf{x}_0\bar{\mathbf{Q}}_1 = (0.9, 0.1)$ 与 $\mathbf{x}_2\mathbf{Q}_2^\top = (0.1, 0.9)$ 逐元素相乘得到 $(0.09, 0.09)$，边际证据为 $0.18$。
- **归一化后验 $(0.50, 0.50)$：** 这一次翻转等可能发生在第 1 步（$\mathbf{x}_1 = 1$）或第 2 步（$\mathbf{x}_1 = 0$）。
:::

::: {.col .fig .big}
@fig:ch17-diff-binary-flip-bayes
:::
:::
:::

::: {.slide title="吸收（掩码）核（The Absorbing (Masking) Kernel）"}
[作为词元擦除的噪声]{.kicker}

在文本和离散图像码上，**吸收核**（Austin 等人，2021）用掩码词元 $[\textrm{M}]$（下标 $K$）扩大词表。在第 $t$ 步，每一个未掩码的词元以概率 $\beta_t$ 独立地被换成 $[\textrm{M}]$，而已掩码的词元永远保持掩码：

::: {.cols .vc}
::: {.col}
$$\mathbf{Q}_t = (1 - \beta_t)\,\mathbf{I} + \beta_t\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$

- **幂等（idempotent）投影的坍缩：** 因为 $\mathbf{P} = \mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ 满足 $\mathbf{P}^2 = \mathbf{P}$，$t$ 步乘积 $\bar{\mathbf{Q}}_t$ 以存活概率 $\bar\alpha_t = \prod_{s=1}^t (1 - \beta_s)$ 解析地坍缩：
  $$\bar{\mathbf{Q}}_t = \bar\alpha_t\,\mathbf{I} + (1 - \bar\alpha_t)\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$
- **纯掩码终态（$\bar\alpha_T = 0$）：** 在 $t = T$，每一个词元都以概率 $1$ 为 $[\textrm{M}]$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-masking.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="吸收链的两点后验（Two-Point Posterior of the Absorbing Chain）"}
[为什么可见词元在逆向中永不改变]{.kicker}

::: {.cols .vc}
::: {.col}
$$q\big(\mathbf{x}_{t-1} = \mathbf{x}_0 \,\big|\, [\textrm{M}], \mathbf{x}_0\big) = \frac{\bar\alpha_{t-1} - \bar\alpha_t}{1 - \bar\alpha_t} =: w_t, \quad q\big(\mathbf{x}_{t-1} = [\textrm{M}] \,\big|\, [\textrm{M}], \mathbf{x}_0\big) = 1 - w_t$$

- **若 $\mathbf{x}_t^i \neq [\textrm{M}]$（可见）：** 从未被腐蚀，因此 $\mathbf{x}_{t-1}^i = \mathbf{x}_t^i$ 的概率为 $1$（已揭示的词元永不修订）。
- **若 $\mathbf{x}_t^i = [\textrm{M}]$（被掩码）：** 只存在两个前驱——以概率 $1 - w_t$ 保持 $[\textrm{M}]$，或以概率 $w_t$ 去掩码 $\mathbf{x}_{t-1}^i \sim p_{\boldsymbol\theta}(\cdot \mid \mathbf{x}_t)$。
:::

::: {.col .fig}
@fig:ch17-diff-absorbing-posterior
:::
:::
:::

::: {.slide title="掩码扩散的证据下界是加权交叉熵（The Masked Diffusion ELBO Is Weighted Cross-Entropy）"}
[简化变分界（Sahoo 等人，2024；Shi 等人，2024）]{.kicker}

::: {.cols .vc}
::: {.col}
$$L_{\textrm{VLB}}(\mathbf{x}_0) = \sum_{t=1}^T w_t\;\mathbb{E}_{q(\mathbf{x}_t \mid \mathbf{x}_0)}\!\left[\sum_{i \,:\, \mathbf{x}_t^i = [\textrm{M}]} -\log p_{\boldsymbol\theta}\big(\mathbf{x}_0^i \mid \mathbf{x}_t\big)\right]$$

- **$D_{\textrm{KL}}$ 内部的精确相消：** 未掩码的散度消失（$0$），而 $(1-w_t)\log\frac{1-w_t}{1-w_t} = 0$ 在被掩码的位置上留下 $-w_t\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)$。
- **线性调度（$\bar\alpha_t = 1 - t/T$）：** 比例 $t/T$ 的词元被掩码，权重 $w_t = 1/t$，使每一步的期望加权掩码计数恒为 $L/T$。
:::

::: {.col .fig}
@fig:ch17-diff-masked-elbo-ce
:::
:::
:::

::: {.slide title="调度不变性与时间无关的最优性（Schedule Invariance and Time-Agnostic Optimality）"}
[连续时间马尔可夫链极限（T → ∞）]{.kicker}

::: {.cols .vc}
::: {.col}
$$L_{\textrm{VLB}}(\mathbf{x}_0) \xrightarrow{T \to \infty} \int_0^1 \frac{-\bar\alpha'(\tau)}{1 - \bar\alpha(\tau)}\,\mathbb{E}\big[\ell(\mathbf{x}_0, \mathbf{x}_\tau)\big]\,d\tau = \int_0^1 \frac{1}{u}\,\mathbb{E}_u\big[\ell(\mathbf{x}_0, \mathbf{x})\big]\,du$$

- **调度不变性：** 把变量换成掩码率 $u(\tau) = 1 - \bar\alpha(\tau) \in [0, 1]$，就完全消去调度 $\bar\alpha(\tau)$。
- **时间无关的最优性（Ou 等人，2025）：** 一旦 $\mathbf{x}_t$ 表明哪些位置被掩码，步指标 $t$ 就不再携带关于 $\mathbf{x}_0$ 的额外信息，因此 $p^\star(\mathbf{x}_0^i \mid \mathbf{x}_t)$ 不需要 $t$。
:::

::: {.col .fig}
@fig:ch17-diff-time-agnostic
:::
:::
:::

::: {.slide title="实现掩码扩散的损失与采样器（Implementing the Masked Diffusion Loss and Sampler）"}
[向量化交叉熵与跳跃去掩码]{.kicker}

因为吸收核复合起来仍是吸收核，`unmask` 可以在 $S$ 次求值中跳过任意粗网格 $T = t_0 > t_1 > \cdots > t_S = 0$，以概率 $(\bar\alpha_s - \bar\alpha_t)/(1 - \bar\alpha_t)$ 揭示每一个被掩码的词元：

@discrete-diffusion-a-weighted-cross-entropy

- **裂项的揭示概率：** 在 $S$ 次跳跃中，每个位置 $i$ 在第 $k$ 次跳跃中被去掩码的概率是 $\Delta_k = \bar\alpha_{t_{k+1}} - \bar\alpha_{t_k}$（均匀线性网格上为 $1/S$），与所有其他位置独立。
:::

::: {.slide title="两个词元上的并行独立性误差（The Parallel Independence Error on Two Tokens）"}
[量化 32×32 混合上的解析推导]{.kicker}

::: {.cols .vc}
::: {.col}
$$q_S = \left(1 - \frac{1}{S}\right)p + \frac{1}{S}\,p^1 \otimes p^2 \quad \Longrightarrow \quad \mathrm{TV}(q_S, p) = \frac{\mathrm{TV}(p^1 \otimes p^2, p)}{S} = \frac{0.314}{S}$$

- **顺序揭示（概率 $1 - 1/S$）：** $X^1$ 与 $X^2$ 在不同的跳跃中去掩码（先边际、后条件），从 $p$ 中抽出一个精确样本。
- **同时碰撞（概率 $S \cdot (1/S)^2 = 1/S$）：** 两者在同一次跳跃中从 $([\textrm{M}], [\textrm{M}])$ 去掩码，独立地从 $p^1 \otimes p^2$ 中抽取，并造出幻影模式。
:::

::: {.col .fig}
@fig:ch17-diff-parallel-indep-error
:::
:::
:::

::: {.slide title="边际乘积中的幻影模式（Phantom Modes in the Product of Marginals）"}
[核验 0.314 / S 的总变差定律]{.kicker}

因为我们的三个高斯模式中有两个共用同一个纵向均值（$y = -1.5$），边际 $p^1$ 有 $3$ 个峰而 $p^2$ 有 $2$ 个峰——因此独立乘积 $p^1 \otimes p^2$ 造出 **$3 \times 2 = 6$ 个团块**（$3$ 个真实模式 + $3$ 个幻影模式，携带 $0.32$ 的质量）：

@!discrete-diffusion-parallel-reveals-and-the-independence-error-2
:::

::: {.slide title="随机顺序与按置信度排序的重新掩码（Random Order vs. Confidence-Ordered Remasking）"}
[为什么 MaskGIT / LLaDA 的置信度排序追逐模式]{.kicker}

实践中，MaskGIT（Chang 等人，2022）与 LLaDA（Nie 等人，2025）在所有被掩码的位置抽取候选词元，并**保留最有置信度的那一次抽取**（预测边际概率最高），将其余的重新掩码。在我们精确的两词元表上检验这一点，会露出一个隐藏的偏差：

@!discrete-diffusion-diffusion-language-models-in-practice

- **固定顺序（每步 1 个词元）：** 独立性误差为零（$\mathrm{TV} = 0.000$），恢复精确熵 $4.840$ 奈特和模式权重 $[0.500, 0.300, 0.200]$。
- **置信度重新掩码（$\mathrm{TV} = 0.179$，比两次随机跳跃的 $0.157$ 更差）：** 因为来自最轻模式（$\pi_3 = 0.20$）的抽取边际概率更低，它们在置信度比较中输掉并被覆盖——模式 3 的权重从 **$0.200$ 坍缩到 $0.072$**，熵降到 $4.41$ 奈特。
:::

::: {.slide title="任何因子化去噪器的证据下界下限（The ELBO Floor of Any Factorized Denoiser）"}
[为什么有限 T 的离散证据下界高出真实熵 I / T]{.kicker}

我们在量化混合的对上把 `MaskedMLP`（$K = 32, T = 32$）训练 $6{,}000$ 次更新，并对全部 $T = 32$ 步和掩码图案求和，求精确的离散证据下界：

@!discrete-diffusion-the-quantized-mixture-3

- **$H(X^1, X^2) + I(X^1; X^2)/T$ 下限的解析推导：**
  - 当 $X^1$ 与 $X^2$ 在不同的步被去掩码（概率 $1 - 1/T$）时，它们的期望交叉熵是 $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$。
  - 当两者在同一步被去掩码（概率 $1/T$）时，从 $([\textrm{M}], [\textrm{M}])$ 独立预测它们的代价是 $H(X^1) + H(X^2) = H(X^1, X^2) + I(X^1; X^2)$。
  - 因此没有任何因子化的逆向网络能得到低于 $H + I/T = 4.840 + 0.479/32 = \mathbf{4.855\text{ nats}}$ 的分数（我们训练的 MLP 达到 **$4.856\text{ nats}$**，离理论下限在 $0.001$ 奈特以内）。
:::

::: {.slide title="不同步数预算下训练出的去掩码与精确去掩码（Trained vs. Exact Unmasking Across Step Budgets）"}
[把并行独立性误差与网络误差分开]{.kicker}

对训练好的 `pair_model` 与精确表神谕（oracle），在 $S \in \{32, 8, 2, 1\}$ 步上把 `unmask` 的精确输出分布求和，就把 $1/S$ 的并行误差与网络的近似误差分开：

::: {.cols .vc}
::: {.col}
@!discrete-diffusion-the-quantized-mixture-1

- **1 步（$\mathrm{TV} = 0.315$）：** 完全由并行独立性误差（$0.314$）主导；散点图明显填上了模式的列与行交叉处的**三个幻影模式**。
- **32 步（$\mathrm{TV} = 0.020$）：** 并行误差下降 $32\times$ 到 $0.010$，留下网络固定的 $\approx 0.010$ 近似误差。
:::

::: {.col .fig}
@!discrete-diffusion-the-quantized-mixture-5
:::
:::
:::

::: {.slide title="扩展到 784 个词元的二值 Fashion-MNIST 服装（Scaling to 784-Token Binary Fashion-MNIST Garments）"}
[每像素比特的界与 100 步去掩码]{.kicker}

把 Fashion-MNIST 取阈值成二值像素 $\{0, 1\}$，掩码词元 $[\textrm{M}] = 2$，就把每幅图像变成 $L = 784$ 个词元。我们把一个 3 通道输入、2 通道输出的 `MaskedUNet`（$T = 100$）训练 $6{,}000$ 次更新：

::: {.cols .vc}
::: {.col}
@!discrete-diffusion-images-as-binary-tokens-3

- **相对独立像素 $4\times$ 的压缩：** 变分界达到 **$\approx 0.170\text{ bits/pixel}$**（每幅服装图像 $\approx 133$ 比特），独立像素边际则是 $0.702\text{ bits/pixel}$（$\approx 550$ 比特）。
- **100 步生成（每次跳跃去掩码 $\approx 8$ 个像素）：** 产生连贯的二值服装轮廓。
:::

::: {.col .fig}
@!discrete-diffusion-images-as-binary-tokens-4
:::
:::
:::

::: {.slide title="诊断图像上并行去掩码的失败（Diagnosing Parallel Unmasking Failure on Images）"}
[为什么 4 次跳跃把服装打成麻点]{.kicker}

把 $L = 784$ 个二值像素在 $S = 4$ 次跳跃（每次 $\approx 196$ 个）中去掩码，对照 $S = 100$ 或 $784$ 次跳跃（每次 $\approx 1$ 个）：

::: {.cols .vc}
::: {.col}
@!discrete-diffusion-images-as-binary-tokens-7

- **4 步（麻点为真实数据的 $9\times$）：** 在第 1 次跳跃中，$\approx 196$ 个像素从全掩码边际中独立抽取，造成不相关的椒盐噪声（salt-and-pepper noise），此后的跳跃擦不掉。
- **100 步对 784 步（麻点下降 $10\,\mathrm{SE}$）：** 从 $100$ 步细化到 $784$ 步，用*完全同一个训练好的 U-Net* 消去了超出麻点的 $70\%$——证明 100 步的瑕疵是并行独立性误差。
:::

::: {.col .fig}
@!discrete-diffusion-images-as-binary-tokens-6
:::
:::
:::

::: {.slide title="统一 GPT、顺序无关自回归与 BERT（Unifying GPT, Order-Agnostic AR, and BERT）"}
[作为掩码扩散特例的序列模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **自回归（GPT）与顺序无关自回归：** 每次调用去掩码 $1$ 个词元（共 $L$ 次调用，$\mathrm{TV} = 0$），沿因果的从左到右前缀，或沿随机置换 $\sigma$，在 $u \sim U(0, 1)$ 上以权重 $1/u$ 训练。
- **掩码扩散语言模型（MDLM / LLaDA）：** 在 $u \sim U(0, 1)$ 上以权重 $1/u$ 训练，但每次调用并行揭示 $\approx L/S$ 个词元——用 $\propto 1/S$ 的独立性误差，换取少 $L/S\times$ 的顺序调用（每一次都是对全部 $L$ 个位置的完整一遍，没有键值缓存（key–value cache, KV cache））。
- **掩码语言模型（BERT）：** 单一固定的掩码切片 $u = 0.15$；不能从 $u = 1.0$ 的全掩码起点生成。
:::

::: {.col .fig .big}
@fig:ch17-diff-sequence-unification
:::
:::
:::

::: {.slide title="第 §{num:chap_diffusion} 章回顾：长处与未决前沿（Chapter §{num:chap_diffusion} in Retrospect: Strengths and Open Frontiers）"}
[在设计空间中比较扩散与流模型]{.kicker}

贯穿全部九节，一个原则驱动了每一个连续的和离散的生成器——**在所有腐蚀水平上回归到干净点，再从纯噪声或掩码反向积分**：

| 生成能力 | 扩散 / 流匹配（flow matching）如何实现 | 固有的工程权衡与未决前沿 |
| :--- | :--- | :--- |
| **稳定的单网络训练** | 对 $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \mathbf{u}_t$ 或 $\log p(\mathbf{x}_0^i \mid \mathbf{x}_t)$ 做最小二乘回归（least-squares regression） | 消除了 GAN 的极小极大（minimax）不稳定，但推理时需要多步积分 |
| **精确似然与模式覆盖** | 连续证据下界（$w(\lambda) \equiv 1$）与常微分方程（ordinary differential equation, ODE）的变量替换 | 最好的似然加权（$w \equiv 1$）不同于最好的感知（perceptual）样本加权（$e^{-\lambda/2}$） |
| **快速的 $20$–$50$ 步常微分方程采样** | 确定性 DDIM、二阶 Heun 与多步求解器 | 若无第二阶段的流映射（flow map）蒸馏，仍比一步生成器慢 $20$–$50\times$ |
| **高分辨率缩放（$512^2+$）** | 潜在扩散（变分自编码器，VAE）+ 零初始化自适应层归一化（`adaLN-Zero`）扩散 Transformer | 增加一个两阶段流水线，自编码器的可建模性（modelability）成为样本 Fréchet 距离（Fréchet distance, FD）的瓶颈 |
| **并行的离散词元生成** | 吸收掩码扩散（$w_t = (\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$） | 同时揭示招致 $\propto 1/S$ 的独立性误差，并且不能修订已经承诺的词元 |
:::

::: {.slide title="概念检查：吸收后验与并行误差（Concept Check: Absorbing Posteriors & Parallel Error）"}
[检查你的理解]{.kicker}

检验你对离散扩散与掩码扩散机制的掌握：

1. **吸收核与均匀核的可见性：** 在均匀腐蚀核 $\mathbf{Q}_t = (1 - \beta_t)\mathbf{I} + (\beta_t/K)\mathbf{1}\mathbf{1}^\top$ 下，即便在未掩码的位置，每一个词元取值都有正的后验概率。在均匀核下，网络必须对每一个可见词元回答哪个问题，而在吸收核下永远不必回答？
2. **线性调度的证据下界权重：** 对一对词元（$L = 2$），在 $T = 32$ 步的线性调度 $\bar\alpha_t = 1 - t/T$ 下，步权重 $w_1$ 与 $w_{32}$ 是什么，任意一步 $t$ 上被掩码词元的期望加权计数是什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在均匀核下，网络必须推断**每一个可见词元是真正的干净数据，还是被噪声随机重新抽取过**；在吸收核下，任何可见词元（$\neq [\textrm{M}]$）保证 $100\%$ 干净。
2. 由于 $w_t = 1/t$，有 **$w_1 = 1$** 与 **$w_{32} = 1/32$**。在第 $t$ 步，被掩码词元的期望数目是 $L(t/T) = 2t/32$，因此期望加权计数是 $(2t/32) \cdot (1/t) = \mathbf{1/16 = L/T}$，对每一步 $t$ 都如此。
:::
:::

::: {.slide title="概念检查：吸收后验与并行误差（续）（Concept Check: Absorbing Posteriors & Parallel Error (cont.)）"}
[检查你的理解]{.kicker}

3. **把并行误差与网络误差拆开：** 在我们的量化混合词元对上，精确神谕采样器的总变差误差是 $0.314 / S$，而训练好的 `pair_model` 在 $S = 32$ 步有 $\mathrm{TV} = 0.020$。把采样预算增加到 $S = 1{,}024$ 步，会不会把训练好的网络的总变差误差压到 $0.005$ 以下？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **不会：** 在 $S = 32$，并行独立性误差是 $0.314/32 \approx 0.010$，训练好的网络自己的条件近似误差是 $\approx 0.010$。取 $S = 1{,}024$ 消去 $0.314/S$ 这一项，但 $\approx 0.010$ 的网络误差不随步数改变。
:::
:::

::: {.slide title="小结：离散与掩码扩散模型（Summary: Discrete and Masked Diffusion Models）"}
[要点]{.kicker}

| 概念 / 公式 | 数学表达式 | 关键性质 / 缩放 | 在离散扩散中的角色 |
| :--- | :--- | :--- | :--- |
| **吸收前向链** | $\bar{\mathbf{Q}}_t = \bar\alpha_t\mathbf{I} + (1 - \bar\alpha_t)\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ | 词元以概率 $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$ 度过 $t$ 步 | 在 $\bar\alpha_T = 0$ 把任何序列映到全掩码 $[\textrm{M}]^L$ |
| **吸收步后验** | $q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid [\textrm{M}], \mathbf{x}_0) = w_t = \frac{\bar\alpha_{t-1}-\bar\alpha_t}{1-\bar\alpha_t}$ | 未掩码词元照抄（$\mathbf{x}_t$）；掩码以概率 $w_t$ 还原 | 把全部 KL 散度集中到被掩码的位置 |
| **掩码扩散证据下界** | $\sum_{t=1}^T w_t\,\mathbb{E}_q\!\big[\sum_{i:\mathbf{x}_t^i=[\textrm{M}]} -\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)\big]$ | 连续极限 $\int_0^1 \frac{1}{u}\mathbb{E}_u[\ell]\,du$；线性时 $w_t = 1/t$ | 调度不变的界；最优预测器是时间无关的 |
| **因子化证据下界下限** | $H(X^1, X^2) + \frac{1}{T}I(X^1; X^2)$ | 高出熵的超出量随 $1/T \to 0$ 而消失 | 训练出的两词元 MLP 在 $0.001$ 奈特以内达到理论下限 |
| **并行独立性误差** | $q_S = (1 - \frac{1}{S})p + \frac{1}{S}p^1 \otimes p^2$ | $\mathrm{TV}(q_S, p) = \mathrm{TV}(p^1 \otimes p^2, p)/S \propto 1/S$ | 同时揭示从边际的乘积中抽取（麻点 / 幻影） |
:::
