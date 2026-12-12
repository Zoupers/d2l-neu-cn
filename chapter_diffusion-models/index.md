# 扩散模型（Diffusion Models）
:label:`chap_diffusion`

:numref:`chap_gans` 的对抗生成器需要第二个网络，判别器（discriminator）或评论家（critic），因为把噪声映射到数据的生成器（generator）没有直接的回归（regression）目标。扩散（diffusion）与流匹配（flow matching）模型用高斯噪声逐步腐蚀每个训练样本，从而造出一个回归目标。要逆转一小步高斯噪声，就得估计在含噪观测条件下干净数据的条件期望（conditional expectation）。

这一视角把三条线索收在一起：非平衡热力学（non-equilibrium thermodynamics）与去噪扩散概率模型（denoising diffusion probabilistic models, DDPM） :cite:`sohl2015deep,ho2020denoising`，基于得分（score）的生成建模 :cite:`song2019generative,song2021score`，以及流匹配或随机插值（stochastic interpolant） :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`。三种表述里，都是同一个神经网络（neural network）在每一个噪声水平（noise level）$t \in [0, 1]$ 上学着预测干净数据（等价地，也可以预测加入的噪声、得分 $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$，或沿路径的速度（velocity）），再由一个数值采样器（sampler）把这些预测从 $t = 1$ 的纯噪声积分回 $t = 0$ 的数据。

用回归换掉对抗的极小极大（minimax）目标，生成对抗网络（generative adversarial network, GAN）的三处局限就解开了：训练只需要一个用平方误差（squared error）优化的网络；加权回归损失给出对数似然（log-likelihood）的一个变分界（variational bound）（再经由概率流常微分方程（probability-flow ordinary differential equation, ODE）得到精确的对数似然）；似然目标会惩罚被丢掉的模式（mode）。本章默认的做法，是沿线性路径（linear path）$\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ :cite:`Esser.Kulal.Blattmann.ea.2024` 回归速度，并与 DDPM 在方差保持（variance-preserving）路径上的噪声预测器并列。

前三节在一个二维、三个高斯分量的混合上，把数学和算法的核心一次写完：真实密度（density）、得分、后验均值（posterior mean）和速度场（velocity field）都有闭式。:numref:`sec_diffusion-images` 转到 Fashion-MNIST 图像，引入按时间调节的 U-Net、Fréchet 距离（Fréchet distance, FD）评估，以及无分类器引导（classifier-free guidance, CFG）。后面四节依次看采样器（:numref:`sec_diffusion-samplers`）、似然界与设计空间（design space）（:numref:`sec_diffusion-design-space`）、潜在扩散（latent diffusion）与 Transformer 骨干（:numref:`sec_diffusion-latent`），以及经由流映射（flow map）的少步蒸馏（few-step distillation）（:numref:`sec_diffusion-few-step`）。最后，:numref:`sec_diffusion-discrete` 用词元掩码（token masking）换掉高斯噪声，把扩散推广到离散词元（token）。较长的数学证明放在 :numref:`chap_mdl-dynamics`，外部教程、课程和参考实现收在 :numref:`sec_diffusion-further-reading`。

```toc
:maxdepth: 2

denoising
gaussian-paths
integration
image-diffusion
samplers
design-space
latent-diffusion
few-step
discrete-diffusion
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17]{.kicker}

扩散与基于流的生成模型（Diffusion and Flow-Based Generative Models）<br>**去噪与得分 · 高斯概率路径 · 常微分方程与随机微分方程积分 · U-Net 与扩散 Transformer（DiT） · 快速采样器 · 离散掩码**
:::
:::

::: {.slide title="为什么扩散取代对抗的极小极大博弈（Why Diffusion Replaces the Adversarial Minimax Game）"}
[动机]{.kicker}

把随机噪声映射到数据的生成器没有直接的监督目标，GAN 只好再训练一个与之竞争的判别器。逐步的高斯腐蚀在每一个噪声水平上都给出明确的回归目标：

::: {.cols .vc}
::: {.col}
- **单网络回归：** 把训练样本 $\mathbf{x}_0$ 腐蚀成 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，一个网络就能用平方误差直接回归干净点、加入的噪声、得分或速度。
- **精确似然与界：** 加权去噪损失给负对数似然 $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$ 一个上界，而确定性的概率流常微分方程则用变量替换（change of variables）给出精确的对数密度。
- **模式覆盖的保证：** 极小化期望负对数似然 $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ 会重罚丢掉任何一个数据模式。
:::

::: {.col .fig}
![](../img/mdl-diffusion-forward-reverse.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="高斯路径与共用的对数信噪比时钟（Gaussian Paths and the Shared Log-SNR Clock）"}
[前向腐蚀与时间约定]{.kicker}

本章每一个连续模型，都在 $t = 0$ 的干净数据与 $t = 1$ 的标准高斯噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间插值：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$$

- **线性路径（流匹配的默认）：** $\alpha_t = 1 - t$、$\sigma_t = t$，每一对训练样本以恒定的条件速度（conditional velocity）$\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$ 移动。
- **方差保持（VP）路径（DDPM）：** $\alpha_t^2 + \sigma_t^2 = 1$，在 $T = 1{,}000$ 个离散前向步上保持单位方差。
- **典范的对数信噪比（log signal-to-noise ratio, log-SNR）时钟：** $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 从 $t = 0$ 的 $+\infty$ 降到 $t = 1$ 的 $-\infty$；采样器始终从 $t = 1$ 反向积分到 $t = 0$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-paths.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="一个后验均值统一四个回归目标（One Posterior Mean Unifies Four Regression Targets）"}
[数学核心]{.kicker}

平方误差的最小值是给定输入时的条件期望，所以在逐样本目标上训练，恢复的是后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$：

::: {.cols .vc}
::: {.col}
- **Tweedie 恒等式：** 干净点的后验均值，以及噪声的后验均值 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$，共同决定边际密度（marginal density）$p_t$ 的得分：
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$
- **仿射目标等价：** 由于 $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$，干净预测 $\hat{\mathbf{x}}_0$、噪声 $\hat{\boldsymbol\epsilon}$、得分 $\nabla \log p_t$ 与边际速度 $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ 彼此只是仿射重参数化（affine reparameterization）。
- **逆向时间积分：** 数值常微分方程或随机微分方程（stochastic differential equation, SDE）求解器把 $\mathbf{u}_t(\mathbf{x})$ 从 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 积到 $\mathbf{x}_0$。
:::

::: {.col .fig}
![](../img/mdl-dyn-tweedie.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在文献之间换算时间约定（Translating Time Conventions Across the Literature）"}
[读扩散论文与流匹配论文]{.kicker}

扩散论文把干净数据放在 $t = 0$，许多流匹配论文把时钟反过来，把噪声放在 $t = 0$：

::: {.cols .vc}
::: {.col}
- **本书约定（扩散的标准）：** 干净数据在 $t = 0$（$\mathbf{x}_0$），纯噪声在 $t = 1$（$\mathbf{x}_1 = \boldsymbol\epsilon$），生成从 $t = 1$ 积到 $t = 0$。
- **换算流匹配论文：** 把它们的时间 $t_{\textrm{FM}}$ 换成 $1 - t$，把它们的初始噪声 $\mathbf{x}_0^{\textrm{FM}}$ 读成 $\boldsymbol\epsilon$、目标数据 $\mathbf{x}_1^{\textrm{FM}}$ 读成 $\mathbf{x}_0$，并把每一个速度向量变号（$\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$）。
- **用对数信噪比做核对：** 务必确认一篇论文里的 $t = 0.8$ 对应的是高信噪比（signal-to-noise ratio, SNR）（$\lambda > 0$，大部分是数据）还是低信噪比（$\lambda < 0$，大部分是噪声）。
:::

::: {.col .fig}
![](../img/mdl-dyn-time-conventions.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="贯穿第 §{num:chap_diffusion} 章的具体运行基准（Concrete Running Benchmarks Across Chapter §{num:chap_diffusion}）"}
[实证落点]{.kicker}

每一条理论论断和每一处架构选择，都在有精确参照或经过校准的特征度量的受控基准（benchmark）上检验：

::: {.cols .vc}
::: {.col}
- **二维三模式高斯混合（§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}、§{sec_diffusion-design-space}、§{sec_diffusion-few-step}）：** 权重 $(0.5, 0.3, 0.2)$、宽度 $s = 0.5$，密度、得分、后验均值、速度和熵（entropy）（$\approx 2.5$ 奈特（nat））都有闭式。
- **Fashion-MNIST 像素与潜变量（§{sec_diffusion-images}–§{num:sec_diffusion-few-step}）：** $[-1, 1]$ 上的 $28 \times 28$ 图像，以及 $7 \times 7 \times 4$ 的变分自编码器（variational autoencoder, VAE）潜变量，用 Fréchet 距离对照有限样本的真实对真实参考底来评估。
- **离散词元序列（§{sec_diffusion-discrete}）：** 量化的 $32 \times 32$ 网格对，以及 784 个词元的二值服装，由词元掩码 $[\textrm{M}]$ 腐蚀。
:::

::: {.col .fig}
![](../img/mdl-diffusion-score-field.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="第 §{num:chap_diffusion} 章路线图：从得分匹配到词元（Chapter §{num:chap_diffusion} Roadmap: From Score Matching to Tokens）"}
[学习指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} 核心理论：** 去噪得分匹配（denoising score matching）、Tweedie 公式、高斯路径（$\lambda_t$），以及逆向常微分方程 / 随机微分方程输运（训练好的多层感知机（multilayer perceptron, MLP）与精确二维参照权重相差不超过 $0.004$）。
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} 图像、快速求解器与设计空间：** U-Net 加无分类器引导（类别一致约 $90\%$）、20 次函数求值（number of function evaluations, NFE）的 Heun 与多步求解器、连续证据下界（evidence lower bound, ELBO）（$w(\lambda) \equiv 1$），以及 EDM 预条件（preconditioning）。
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} 潜变量、少步与离散词元：** KL 自编码器加 `adaLN-Zero` DiT（浮点运算次数（FLOPs）少一个数量级以上）、双时间的流映射蒸馏（$2$ 次跳跃比得上 $15$ 步 Euler）、吸收式掩码扩散（$0.17$ bpp）。
:::

::: {.col .fig .big}
@fig:ch17-diff-roadmap
:::
:::
:::
