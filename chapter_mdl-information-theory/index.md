# 信息论与散度（Information Theory and Divergences）
:label:`chap_mdl-information-theory`

本书中的大多数模型（model）都通过最小化交叉熵（cross-entropy）损失（loss）来训练：它把“给观测到的结果赋予高概率（probability）”这一非正式目标，变成梯度下降（gradient descent）可用的光滑目标。然而，那个损失数值究竟在度量什么？当一个语言模型（language model）报告每个字符 $1.2$ 奈特（nat）时，它最低能降到哪里？当我们把交叉熵换成变分自编码器（variational autoencoder）的 KL 惩罚，或换成生成对抗网络（generative adversarial network）的评论家（critic）时，我们又在比较什么？

Claude Shannon 在 1948 年回答了这些问题，当时他追问一条消息能以多高的效率穿过一条有噪声的线路。他用来度量不可预测性的量，*熵*（entropy），给出了一条硬地板：任何模型的交叉熵都不能落到它下面（:numref:`subsec_info_theory_basics`）。有三条推论贯穿深度学习（deep learning）。第一，交叉熵超出数据熵的部分，正是从数据到模型的 *KL 散度*（KL divergence）；只有二者重合时，这一部分才消失。第二，一个模型以比特（bit）计的总损失，在最多两个开销比特之内，字面上就是一份压缩文件的大小，从而给语言模型的困惑度（perplexity）（:numref:`subsec_perplexity`）一个直接的操作含义。第三，学到的评论家只给出散度与共享信息的下界：在对比学习（contrastive learning）里，从 $N$ 个候选中认出一个搭档，至多认证 $\log N$ 奈特；而弱的对抗评论家（:numref:`sec_gan_objectives`）会让相距很远的分布显得很近。

本章分三部分展开。第一部分发展熵与交叉熵（:numref:`sec_mdl-information_theory`），并把对数损失（log-loss）直接接到无损压缩（lossless compression）与困惑度（:numref:`sec_mdl-coding-compression`）。第二部分处理密度比散度的一个关键失效（:numref:`sec_mdl-divergences-distances`）：一旦模型样本与数据不再重叠，KL 散度发散，而有界的 $f$-散度（$f$-divergence）饱和且梯度（gradient）为零。比较光滑测试函数（test function）的期望（expectation），或比较最优传输（optimal transport）的代价（:numref:`sec_mdl-test-functions-transport`），能恢复有信息的梯度；匹配对数密度的斜率（:numref:`sec_mdl-scores`）则可以在没有难以处理的配分函数（partition function）时比较未归一化（unnormalized）模型。第三部分通过互信息（mutual information）、数据处理（data processing）、Fano 不等式（Fano's inequality）与信息瓶颈（information bottleneck）（:numref:`sec_mdl-mutual-information`）研究随机变量（random variable）对，最后落到基于样本的估计与 InfoNCE（:numref:`sec_mdl-mi-estimation`）；这两节在 :numref:`sec_mdl-information_theory` 之后即可独立阅读，若你愿意，可以把传输与得分留到 :numref:`chap_gans` 与 :numref:`chap_diffusion` 再读。

我们假定读者熟悉 Jensen 不等式（Jensen's inequality）（:numref:`chap_mdl-optimization`）、条件分布（conditional distribution）以及最大似然（maximum likelihood）（:numref:`chap_mdl-probability-statistics`）。纠错码（error-correcting code）、Kolmogorov 复杂度（Kolmogorov complexity）与信息几何（information geometry）的综述见 :numref:`sec_mdl-information-theory-further-reading`。

```toc
:maxdepth: 2

mdl-information-theory
mdl-coding-compression
mdl-divergences-distances
mdl-test-functions-transport
mdl-scores
mdl-mutual-information
mdl-mi-estimation
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37]{.kicker}

信息论与散度（Information Theory and Divergences）<br>**熵 · 交叉熵 · 信源编码（source coding） · $f$-散度 · 最优传输 · 得分（score） · 互信息**
:::
:::

::: {.slide title="我们为什么用交叉熵训练模型？（Why Do We Train Models with Cross-Entropy?）"}
[第 §{num:chap_mdl-information-theory} 章的核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **一个损失数值在度量什么？** 每一个交叉熵损失都拆成一块不可约的数据地板，加上一个非负的散度间隙：$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$。
- **对数损失为什么字面上就是文件大小？** 算术编码（arithmetic coding）在 $q(x_i \mid x_{<i})$ 下把 $n$ 个符号压成 $n\,\textrm{CE}_2(P, Q) + 2$ 比特。
- **KL 散度爆炸时怎么办？** 最优传输（$W_1$）、核最大均值差异（kernel MMD）与得分匹配（score matching）只凭样本或斜率就能比较分布。
:::

::: {.col .fig .big}
@fig:ch37-info-ce-decomposition
:::
:::
:::

::: {.slide title="每位实践者都需要的三条核心定理（Three Core Theorems Every Practitioner Needs）"}
[核心数学支柱]{.kicker}

::: {.cols .vc}
::: {.col}
- **Gibbs 不等式（Gibbs' inequality）（§{sec_mdl-information_theory}）：** $D_{\textrm{KL}}(P \| Q) \ge 0$（$= 0 \iff P = Q$），因此没有任何分类器（classifier）能胜过条件标签熵 $H(Y \mid X)$。
- **信源编码（§{sec_mdl-coding-compression}）：** Kraft 不等式（Kraft's inequality）（$\sum_i 2^{-\ell_i} \le 1$）与算术编码把任何一个因果大语言模型变成无损压缩器。
- **变分评论家（variational critic）（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}）：** $f$-GAN 与 InfoNCE 从样本给出散度与互信息的下界；对批量大小 $N$，InfoNCE 界被封顶在 $\log N$ 奈特。
:::

::: {.col .fig .big}
@fig:ch37-info-three-pillars
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-information-theory} 章路线图：七个相连的节（Chapter §{num:chap_mdl-information-theory} Roadmap: Seven Connected Sections）"}
[章节架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **路线 1：对数损失、编码与困惑度（§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}）：** 惊异度（surprisal）、Shannon 熵、Gibbs 地板、标签平滑（label smoothing）、蒸馏（distillation）、Kraft 不等式、算术编码、最小描述长度（minimum description length, MDL）、渐近均分性（asymptotic equipartition property, AEP），以及困惑度。
- **路线 2：散度、传输与得分（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}）：** $f$-散度、Pinsker 不等式（Pinsker's inequality）、$f$-GAN、积分概率度量（integral probability metric, IPM）、核最大均值差异、Wasserstein $W_1$、Sinkhorn 最优传输、Stein 恒等式（Stein's identity）、得分匹配，以及核 Stein 差异（kernel Stein discrepancy, KSD）。
- **路线 3：依赖与对比界（§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}）：** 互信息、数据处理不等式（data processing inequality, DPI）、Fano 不等式、信息瓶颈、KSG 近邻、McAllester–Stratos 上限，以及 InfoNCE。
:::

::: {.col .fig .big}
@fig:ch37-info-chapter-roadmap
:::
:::
:::

::: {.slide title="按可获得的信息选择分布比较（Choosing a Distribution Comparison by Access）"}
[实用决策指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **归一化密度 $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$：** 通过最大似然最小化**正向 KL**（forward KL）$D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$（覆盖模式，mode-covering）。
- **未归一化目标 $\tilde{p}(\mathbf{z}, \mathbf{x})$，且 $q_{\boldsymbol{\theta}}$ 可处理：** 通过变分推断（variational inference）/ 证据下界（evidence lower bound, ELBO）最小化**反向 KL**（reverse KL）$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$（寻找模式，mode-seeking）。
- **隐式样本生成器或基于能量的模型（energy-based model, EBM）：** 对只能采样的生成器（generator）使用**核最大均值差异** / **Wasserstein $W_1$**；当只有得分 $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ 可处理时，使用**费舍尔散度**（Fisher divergence）/ **核 Stein 差异**。
:::

::: {.col .fig .big}
@fig:ch37-info-access-decision-tree
:::
:::
:::

::: {.slide title="运行基准与学习路径（Running Benchmarks and Study Paths）"}
[如何阅读本章]{.kicker}

本章的每一条理论界，都在具体、可复现的基准上检验过：

- **离散基准：** 二进信源（dyadic source）$(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$、非对称对 $P = (0.6, 0.3, 0.1)$ 对 $Q = (0.2, 0.5, 0.3)$、翻转比特（$\delta = 0.1$），以及对《时间机器》（*The Time Machine*）的字符级压缩。
- **连续基准：** 平移并按方差缩放的高斯 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(d, \sigma^2)$、双峰高斯混合（$70/30$ 分割），以及相关系数 $\rho = 0.9$ 与 $\rho = 0.99$ 的相关二元高斯对。
- **三条模块化路线：**
  1. **对数损失与语言模型（§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}）：** 为监督学习（supervised learning）与困惑度从头读到尾。
  2. **生成建模比较（§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}）：** 生成对抗网络、流匹配（flow matching）与扩散模型（diffusion model）的必要背景。
  3. **依赖与对比学习（§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}）：** 在 §{sec_mdl-information_theory} 之后即可独立阅读；为变分自编码器、SimCLR 与 CLIP 直接阅读。
:::
