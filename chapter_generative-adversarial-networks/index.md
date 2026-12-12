# 生成对抗网络（Generative Adversarial Networks）
:label:`chap_gans`

设我们抽取一个 $100$ 维随机向量 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，并让它通过神经网络（neural network）$G(\mathbf{z})$ 生成一幅图像。写下这样一个生成器（generator）网络只需几行代码；训练它才是难点。分类器（classifier）或自回归（autoregressive）语言模型（language model）最大化的是所观测标签（label）或词元（token）的对数似然（log-likelihood），而直接的生成器在图像上定义一个隐式（implicit）分布（distribution），并没有显式密度（density）$q(\mathbf{x})$ 可供最大化。当我们可以从一个生成模型（generative model）中抽样、却无法计算它的似然（likelihood）时，该如何训练它？

我们已经看到，分类器可以仅凭样本（sample）比较两个分布。在 :numref:`subsec_covariate-shift-correction` 中校正协变量偏移（covariate shift）时，我们训练一个二元分类器（binary classifier），用以区分训练输入与测试输入，它的最优 logit 恢复出这两个分布之间的对数密度比（log density ratio）。:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 把这种两样本（two-sample）比较变成一条生成式训练原则：在*生成对抗网络*（generative adversarial network, GAN）中，*判别器*（discriminator）（或*评论家*（critic））$D$ 被训练来把真实数据与生成样本区分开，而*生成器* $G$ 被训练去产生判别器无法与真实数据分辨的样本。经由判别器的梯度（gradient），生成器得知自己的样本相对于数据分布在何处过多、何处过少，而这两个密度都不必被显式写下来。

尽管扩散（diffusion）与流匹配（flow matching）模型（:numref:`chap_diffusion`）在通用图像合成上已在很大程度上取代了单独使用的 GAN，对抗目标（adversarial objective）仍然是现代生成系统的核心组成部分，用以训练潜在扩散（latent diffusion）模型背后的潜在自编码器（autoencoder）、神经音频声码器（vocoder），以及从多步扩散教师蒸馏（distillation）出的一步生成器。

本章分三个阶段展开对抗建模（adversarial modeling）。我们从目标与散度（divergence）入手：:numref:`sec_basic_gan` 推导最优的对数损失（log loss）判别器、它的 Jensen--Shannon 散度，以及非饱和（non-saturating）生成器损失；:numref:`sec_gan_objectives` 把这一框架推广到 $f$-散度（$f$-divergence）与积分概率度量（integral probability metric）（最大均值差异（Maximum Mean Discrepancy, MMD）和 Wasserstein-1 距离）；:numref:`sec_gan_relativistic` 引入基于 Bradley--Terry 排序的相对（relativistic）配对（pairing）评论家（RpGAN）。接下来，:numref:`sec_gan_convergence` 在 Dirac-GAN 上研究极小极大（minimax）训练的动力学（dynamics），说明不加正则的更新为何会打转或向外旋出，以及零中心的梯度惩罚（zero-centered gradient penalty）（$R_1$ 与 $R_2$）如何稳住 R3GAN 的配方 :cite:`Huang.Gokaslan.Kuleshov.ea.2024`。最后，:numref:`sec_dcgan` 与 :numref:`sec_gan_conditional` 把卷积（convolutional）架构和投影条件（projection-conditioned）架构扩展到图像合成，并辅以特征空间（feature space）的评价指标（FID、KID，以及 $k$-近邻精确率（precision）与召回率（recall）），而 :numref:`sec_gan_beyond` 说明对抗评论家如何在扩散蒸馏、图像分词器（image tokenizer）和语音声码器中避免条件均值模糊（conditional-mean blurring）。

```toc
:maxdepth: 2

gan
objectives
relativistic
convergence
dcgan
conditional
adversarial-losses
further-reading
```

## 符号（Notation） {.unnumbered}

:numref:`tab_gan_notation` 汇总本章所用的符号。散度与熵（entropy）以奈特（nat）计量，并遵循 :numref:`chap_mdl-information-theory`：$D_{\textrm{KL}}$ 表示 Kullback--Leibler 散度，$\mathrm{JS}$ 表示 Jensen--Shannon 散度，$H$ 表示微分熵（differential entropy）或离散熵，$H_b(t)$ 表示参数为 $t$ 的 Bernoulli 分布的二元熵（binary entropy）。

:本章使用的符号。
:label:`tab_gan_notation`

| 符号 | 含义 | 首次使用 | 常见的其他记法 |
|:--|:--|:--|:--|
| $p$, $q$, $m = \tfrac12(p + q)$ | 数据、生成器与等权混合（balanced mixture）的密度 | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | 真实样本、生成样本，以及来源标签（source label）（$1$ = 真实） | :numref:`sec_basic_gan` | |
| $z \in \mathbb{R}^{d_z}$, $G$ | 潜在向量（latent vector）与生成器网络（$x' = G(z)$） | :numref:`sec_basic_gan` | |
| $D$; $V(D)$ | 评论家/判别器的真实度（realness）logit；极小极大价值函数（value function） | :numref:`sec_basic_gan` | |
| $\rho = p/q$, $\lambda = \log(p/q)$ | 密度比（density ratio）与对数密度比 | :numref:`sec_basic_gan` | |
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | 逐样本的生成器梯度权重（饱和（saturating）、非饱和、相对的） | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |
| $\eta = p/(p + q)$ | 贝叶斯类别后验（Bayes class posterior）$P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | 间隔收益（margin payoff）、条件贝叶斯风险（conditional Bayes risk）与贝叶斯风险差（Bayes-risk gap） | :numref:`sec_gan_objectives` | |
| $D_f(p \,\|\, q)$; $k(x, x')$ | 由凸函数 $f$ 给出的 $f$-散度；正定核（positive-definite kernel） | :numref:`sec_gan_objectives` | |
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | 相对配对目标与配对散度（pairing divergence） | :numref:`sec_gan_relativistic` | |
| $R_1$, $R_2$; $\gamma$ | 在真实样本与生成样本处的零中心梯度惩罚；惩罚权重（penalty weight） | :numref:`sec_gan_convergence` | |
| $c$, $e_c$, $\phi(x)$ | 条件变量（conditioning variable）、条件嵌入（condition embedding）与特征表示（feature representation） | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16]{.kicker}

生成对抗网络<br>**隐式密度估计 · 极小极大两样本博弈 · $f$-散度与积分概率度量 · 旋转动力学与梯度惩罚 · 条件生成与感知评论家**
:::
:::

::: {.slide title="在没有似然时训练隐式生成器（Training Implicit Generators Without a Likelihood）"}
[核心问题]{.kicker}

一个**隐式生成器**抽取潜在向量 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$（$d_z = 100$），并在一次前向传播（forward pass）中产生图像 $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$——它定义了一套抽样程序，却没有可供最大化的易处理（tractable）密度 $q(\mathbf{x})$：

::: {.cols .vc}
::: {.col}
- **低维流形（manifold）上的支撑：** 把 $100$ 个潜在坐标映到 $784$（Fashion-MNIST）或 $12{,}288$（$64 \times 64$ RGB）个像素上，会使生成样本集中在一张没有 Lebesgue 密度的薄曲面上。
- **为什么似然会误导（Theis et al., 2016）：** 把真实密度与 $99\%$ 的噪声混合，$\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$，满足 $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$——与最优模型相差至多 $4.6$ 奈特（图像上的对数似然有数千奈特），同时发出的却有 $99\%$ 是纯噪声。
- **核心想法：** 用一个直接查看生成样本的、学到的**两样本评论家** $D$ 取代对似然的计算。
:::

::: {.col .fig}
![](../img/mdl-gan-dcgan.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="作为密度比估计的两样本分类（Two-Sample Classification as Density-Ratio Estimation）"}
[核心机制]{.kicker}

Goodfellow et al. (2014) 把两样本二元分类变成一条生成式训练原则，让**生成器** $G$ 与**判别器（评论家）** $D$ 对峙：

::: {.cols .vc}
::: {.col}
- **等权的两样本博弈：** 给真实抽样 $x \sim p$ 标上 $y = 1$，给生成抽样 $x' = G(z) \sim q$ 标上 $y = 0$，各自的先验概率（prior probability）为 $\frac{1}{2}$。
- **最优评论家恢复对数密度比：** 最小化二元对数损失得到贝叶斯后验 $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$，因此最优 logit 为：
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$
- **没有密度也能得到梯度：** 穿过 $D$ 做反向传播（backpropagation），会把生成样本 $x' = G(z)$ 沿 $\nabla_x D(x')$ 往上推，把概率质量从表示过多的区域（$q > p \implies D^\star < 0$）挪向表示不足的区域（$p > q \implies D^\star > 0$）。
:::

::: {.col .narrow}
![](../img/mdl-gan-architecture.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="每一个对抗博弈的三根设计轴（Three Design Axes of Every Adversarial Game）"}
[统一框架]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么经典极小极大会饱和：** 当生成样本落在数据支撑（support）之外时，$\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ 在 $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ 奈特处变平，梯度消失。
- **三个彼此正交的改动：** 每一个 GAN 目标都会改变评论家所估计的对象（$D^\star(\lambda)$ 相对于见证函数（witness）$T$）、样本的打分方式（单样本相对于 Bradley--Terry 配对），或评论家梯度如何被正则化（$R_1 + R_2$）。
- **现代化的 R3GAN 配方（Huang et al., 2024）：** 把成对排序（`RpGAN`）与零中心惩罚 $R_1 + R_2$ 合在一起，从而在不用批量归一化（BatchNorm）的情况下阻尼旋转动力学。
:::

::: {.col .fig .big}
@fig:ch16-gan-three-axes
:::
:::
:::

::: {.slide title="第 §{num:chap_gans} 章路线图：理论、动力学与系统（Chapter §{num:chap_gans} Roadmap: Theory, Dynamics, and Systems）"}
[架构与数学路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一部分：目标与散度（§§{sec_basic_gan}–§{num:sec_gan_relativistic}）：** 从对数损失下的密度比估计（$D^\star = \log(p/q)$）与非饱和权重（$2\,D_{\textrm{KL}}(m \,\|\, p)$），到 $f$-散度、积分概率度量（$W_1$、MMD）以及相对配对（$d_{\mathrm{Rp}}$）。
- **第二部分：动力学与收敛（§{sec_gan_convergence}）：** 为什么不加惩罚的极小极大步在 Dirac-GAN 上会绕圈或向外旋出，以及零中心惩罚 $R_1 + R_2$ 如何把雅可比（Jacobian）特征值（eigenvalue）移进开左半平面。
- **第三部分：图像、条件与应用（§§{sec_dcgan}–§{num:sec_gan_beyond}）：** DCGAN 相对于免归一化的骨干（backbone）、FID/KID 与 $K$-近邻精确率/召回率、投影评论家，以及扩散蒸馏（ADD/DMD2）。
:::

::: {.col .fig .big}
@fig:ch16-gan-roadmap
:::
:::
:::

::: {.slide title="贯穿的基准与学习指南（Running Benchmarks and Study Guide）"}
[教学主线]{.kicker}

::: {.cols .vc}
::: {.col}
- **有精确密度的二维高斯与混合（§{sec_basic_gan}–§{num:sec_gan_relativistic}）：** 用解析的 $\lambda(x) = \log(p(x)/q(x))$ 核对评论家的 logit，并以 $D_{\textrm{KL}}(q \,\|\, p)$ 与 $\mathrm{JS}(p, q)$ 的精确奈特数衡量生成器拟合得如何。
- **$25$ 个高斯排成的 $5 \times 5$ 网格（§{sec_gan_convergence}）：** 单独看成对排序，或 $R_1 + R_2$ 梯度惩罚，能否消除模式丢弃（mode dropping）。
- **图像与条件合成（§{sec_basic_gan}、§{sec_dcgan}–§{num:sec_gan_conditional}）：** Fashion-MNIST（$28 \times 28$）、Pokémon 精灵（sprite）（$64 \times 64$），以及 $10$ 类的 CIFAR-10（$32 \times 32$）。
- **双峰回归与蒸馏（§{sec_gan_beyond}）：** 双带（bimodal）基准 $x = c \pm 1 + 0.05\,\xi$，配有精确的闭式去噪（denoising）教师。
:::

::: {.col .fig}
![](../img/mdl-gan-weights.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：在对抗表述中定位（Concept Check: Navigating Adversarial Formulation）"}
[检查你的理解]{.kicker}

用本章概述中的三个基本情形检验你的直觉：

1. **读最优评论家的 logit：** 最优对数损失评论家在点 $x_1$ 处返回 $D^\star(x_1) = 1.2$，在点 $x_2$ 处返回 $D^\star(x_2) = -2.0$。每一点的密度比 $p(x)/q(x)$ 是多少？生成器应当在哪一点附近降低自己的样本密度？
2. **诊断三种失效：** 训练中你观察到：(a) 生成样本离数据很远，生成器梯度近于零；(b) 两边的损失都停在均衡（equilibrium）附近，生成样本却沿一个环打转；(c) 每当要求一只 *“bird”*，返回的总是完全同一只典型的鸟。本章的哪一种机制分别针对这些症状？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 因为 $D^\star(x) = \log(p(x)/q(x))$，所以 $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$（真实数据密 $3.3\times$），$p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$（生成器大约密了 $7.4\times$）。生成器必须把概率质量从 **$x_2$** 挪向 **$x_1$**。
2. **(a)** 使用**非饱和生成器损失**（§{sec_basic_gan}），或使用光滑的、带惩罚的评论家（§{sec_gan_objectives}），使被拒绝的样本（$D(x') \ll 0$）仍保留单位梯度权重。**(b)** 加上**零中心梯度惩罚 $R_1 + R_2$**（§{sec_gan_convergence}）和指数移动平均（exponential moving average, **EMA**，§{sec_dcgan}），以阻尼旋转的极小极大动力学。**(c)** 度量**按类的 $K$-近邻召回率**（§{sec_gan_conditional}），以抓住被分类器高对齐度掩盖的类内模式坍塌（mode collapse）。
:::
:::

::: {.slide title="小结：核心符号与全章综合（Summary: Core Notation and Chapter Synthesis）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **两样本区域与对数比：** 真实抽样 $x \sim p$ 与生成抽样 $x' = G(z) \sim q$ 构成等权混合 $m = \frac{1}{2}(p + q)$，最优评论家的目标是 $\lambda(x) = \log(p(x)/q(x))$，贝叶斯后验是 $\eta(x) = \sigma(\lambda(x))$。
- **逐样本的生成器权重：** 用 $w_{\textrm{sat}} = \sigma(D(x'))$、$w_{\textrm{ns}} = \sigma(-D(x'))$，或移位不变（shift-invariant）的 $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$ 去缩放 $\nabla_\theta D(G_\theta(z))$。
- **均衡处的阻尼：** 零中心惩罚 $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ 在 $q = p$ 时消失（$\nabla_x D^\star = \mathbf{0}$），同时稳住极小极大轨迹。
:::

::: {.col .fig .big}
@fig:ch16-gan-notation-map
:::
:::
:::
