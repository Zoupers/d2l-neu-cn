# 延伸阅读（Further Reading）
:label:`sec_gan-further-reading`

本节把这一章的核心概念——密度比估计（density-ratio estimation）、散度（divergence）表述、相对目标（relativistic objective）、梯度惩罚（gradient penalty），以及对抗式后训练（adversarial post-training）——接到更广的文献和开源实现上。

## 推荐的入口与代码库（Recommended Entry Points and Codebases）

1. **局部收敛与梯度惩罚：** :citet:`Mescheder.Geiger.Nowozin.2018` 证明了 :numref:`sec_gan_convergence` 所引的局部收敛（local convergence）定理，表明零中心的梯度惩罚（$R_1$ 与 $R_2$）能在均衡（equilibrium）附近稳住交替梯度更新，而权重裁剪（weight clipping）和一中心的惩罚（WGAN-GP）做不到。他们关于生成对抗网络（generative adversarial network, GAN）稳定性的[仓库](https://github.com/LMescheder/GAN_stability)包含 Dirac-GAN 以及 $R_1$/$R_2$ 正则项（regularizer）的实现。
2. **现代化的 GAN 基线（R3GAN）：** :citet:`Huang.Gokaslan.Kuleshov.ea.2024` 把相对配对损失（relativistic pairing loss）与 $R_1 + R_2$ 惩罚以及现代卷积块合在一起，表明一个正则化得当的目标可以去掉早期 GAN 里许多临时的架构稳定器（[R3GAN 官方仓库](https://github.com/brownvc/R3GAN)）。
3. **评价指标（精确率、召回率、FID、KID）：** :citet:`Kynkaanniemi.Karras.Laine.ea.2019` 提出 :numref:`subsec_gan_precision_recall` 的 $k$ 近邻精确率（precision）与召回率（recall），把样本保真度（sample fidelity）和模式覆盖（mode coverage）分开。[StyleGAN3 仓库](https://github.com/NVlabs/stylegan3) :cite:`Karras.Aittala.Laine.ea.2021` 给出全尺度弗雷歇起始距离（Fréchet Inception Distance, FID）、核起始距离（Kernel Inception Distance, KID）、精确率与召回率的参考实现。
4. **对抗扩散蒸馏（adversarial diffusion distillation）：** DMD2 :cite:`Yin.Gharbi.Park.ea.2024` 把分布匹配的得分蒸馏（distribution-matching score distillation）和一个对着真实图像训练的判别器（discriminator）合在一起，使一步学生生成器（generator）超过它的多步扩散（diffusion）教师。
5. **交互可视化与历史综述：** [NIPS 2016 教程](https://arxiv.org/abs/1701.00160) :cite:`Goodfellow.2016` 和 [ganhacks 清单](https://github.com/soumith/ganhacks) 记下了早期 GAN 训练的经验法则，而 [GAN Lab](https://poloclub.github.io/ganlab/) :cite:`Kahng.Thorat.Chau.ea.2018` 在浏览器里把二维生成器和判别器的动力学画出来。在一次大规模基准测试里，:citet:`Lucic.Kurach.Michalski.ea.2018` 表明，许多对抗目标（:numref:`sec_gan_objectives`）在同样的超参数（hyperparameter）调优预算下，FID 彼此相当。

## 目标与极小极大动力学（Objectives and Minimax Dynamics）

- **最小二乘 GAN（least-squares GAN, LSGAN）的编码方案：** :numref:`sec_gan_objectives` 表明，0–1 最小二乘判别器求的是 $\tfrac14 \chi^2(p \,\|\, m)$。:citet:`Mao.Li.Xie.ea.2017` 分析了一般的目标标签 $b$（真实）、$a$（假）和 $c$（生成器的目标），表明在最优评论家（critic）处，生成器目标化为 $\tfrac14 (a + b - 2c)^2 + \tfrac14 (b - a)^2 \chi^2(p \,\|\, m)$——只要 $b \neq a$，这就是同一个 $\chi^2$ 散度的正倍数。
- **$f$-GAN 的输出激活：** 为了让评论家输出 $t$ 落在凸共轭（convex conjugate）$f^*(t)$ 有限的定义域里（:numref:`sec_gan_objectives`），:citet:`Nowozin.Cseke.Tomioka.2016` 对网络的原始输出 $v$ 施加随定义域而变的输出激活 $t(v)$：前向 KL 用恒等，反向 KL 用 $-e^{-v}$（$t < 0$），Jensen–Shannon 用 $\log 2 - \mathrm{softplus}(-v)$（$t < \log 2$）。
- **一般的相对散度：** :citet:`Jolicoeur-Martineau.2020` 证明，相对配对目标（:numref:`sec_gan_relativistic`）经校准后的最优值，对任何满足 $\ell(0) = 0$、$\ell'(0) \neq 0$ 且 $\sup_{t > 0} \ell(t) > 0$ 的凹收益 $\ell$，都定义一个合法的散度。
- **双线性极小极大问题的优化算法：** 在双线性问题 $\min_\theta \max_\psi \theta\psi$ 上，步长为 $h$ 的同步梯度下降每一步把到原点的距离放大 $\sqrt{1 + h^2}$。*外梯度*（extragradient）法 :cite:`Korpelevich.1976` 在一个前瞻的试探点上求梯度，当 $0 < h < 1$ 时把距离收缩为 $\sqrt{1 - h^2 + h^4} < 1$。*乐观梯度下降*（optimistic gradient descent）:cite:`Daskalakis.Ilyas.Syrgkanis.ea.2018` 用上一步的梯度近似这个前瞻，负动量（negative momentum）:cite:`Gidel.Askari-Hemmat.Pezeshki.ea.2019` 则稳住交替更新。这些方法改的是优化器；大规模图像 GAN 则改目标，用的是 $R_1$/$R_2$ 梯度惩罚（:numref:`sec_gan_convergence`）。

## 固定的差异与学到的差异（Fixed versus Learned Discrepancies）

生成器能不能不用评论家网络，直接对着一个固定的两样本距离来训练？生成矩匹配网络 :cite:`Li.Swersky.Zemel.2015` 最小化固定核的最大均值差异（maximum mean discrepancy, MMD）（:numref:`sec_gan_objectives`），隐式最大似然估计（Implicit Maximum Likelihood Estimation, IMLE）:cite:`Li.Malik.2018` 把每个真实样本配到最近的生成样本，以防止模式丢弃（mode dropping），切片 Wasserstein 生成器 :cite:`Deshpande.Zhang.Schwing.2018` 则把随机投影上的一维最优传输距离取平均。可是在自然图像上，固定的像素空间核和随机投影很难抓住感知上的差别，这才促使 MMD-GAN 去对抗地学习核 :cite:`Li.Chang.Cheng.ea.2017,Binkowski.Sutherland.Arbel.ea.2018`。

## 架构、特征空间与数据效率（Architectures, Feature Spaces, and Data Efficiency）

- **架构的演变（2015–2021）：** 从 DCGAN :cite:`Radford.Metz.Chintala.2015` 到 R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`，架构上的进展针对的是训练稳定性和高分辨率合成：渐进式生长（progressive growing）:cite:`Karras.Aila.Laine.ea.2017`，SAGAN 与 BigGAN 里的谱归一化（spectral normalization）和自注意力（self-attention）:cite:`Miyato.Kataoka.Koyama.ea.2018,Zhang.Goodfellow.Metaxas.ea.2019,Brock.Donahue.Simonyan.2019`，以及 StyleGAN 的潜映射网络（latent mapping network）、风格调制/解调（style modulation/demodulation），和无混叠重采样（alias-free resampling） :cite:`Karras.Laine.Aila.2019,Karras.Laine.Aittala.ea.2020,Karras.Aittala.Laine.ea.2021`。
- **特征空间与指标的陷阱：** :citet:`Kynkaanniemi.Karras.Aittala.ea.2023` 表明，Inception-v3 特征被 ImageNet 的类别边界塑造得很重，而自监督的 DINOv2 特征与人的感知判断更对齐 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Karras.Aittala.Kynkaanniemi.ea.2024`。此外，有混叠的图像缩放会扭曲 FID :cite:`Parmar.Zhang.Zhu.2022`，有限样本的 FID 偏差按 $O(1/n)$ 缩放，斜率还依赖模型 :cite:`Chong.Forsyth.2020`。
- **评论家里的预训练特征：** Projected GAN :cite:`Sauer.Chitta.Muller.ea.2021` 和 StyleGAN-T :cite:`Sauer.Karras.Laine.ea.2023` 在冻结的预训练视觉骨干上加轻量的判别器头，从而加快收敛；这样做的时候，评估应当始终使用一个独立的特征提取器。
- **把梯度惩罚摊薄：** 因为 $R_1$ 与 $R_2$ 要对评论家做二阶反向传播，StyleGAN2 只每 16 个小批量（minibatch）算一次惩罚（*懒正则*，lazy regularization，:citet:`Karras.Laine.Aittala.ea.2020`），而大规模视频扩散的后训练则在很小的高斯输入扰动下用有限差分来近似 $R_1$ :cite:`Lin.Xia.Ren.ea.2025`。
- **不泄漏的数据增广：** 数据集一小，评论家很快就会记住训练图像（:numref:`sec_dcgan`）。自适应判别器增广（Adaptive Discriminator Augmentation, ADA）:cite:`Karras.Aittala.Hellsten.ea.2020` 和 DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` 在梯度路径内部，对真实图像和生成图像都施加可逆的、*不泄漏*（non-leaking）的变换，既防止评论家过拟合（overfitting），又不污染目标分布。

## 条件、翻译与现代混合系统（Conditioning, Translation, and Modern Hybrid Systems）

- **特征调制层：** :numref:`sec_gan_conditional` 里的逐通道仿射调制 $a(c) \odot h + b(c)$ 分别以条件批量归一化（conditional batch normalization）:cite:`De-Vries.Strub.Mary.ea.2017`、FiLM :cite:`Perez.Strub.De-Vries.ea.2018`、用于风格迁移的自适应实例归一化（Adaptive Instance Normalization, AdaIN）:cite:`Huang.Belongie.2017`，以及用于语义图像合成的空间变化 SPADE :cite:`Park.Liu.Wang.ea.2019` 的形式出现。
- **成对与不成对的图像到图像翻译：** Pix2pix :cite:`Isola.Zhu.Zhou.ea.2017` 把一个 U-Net 生成器和一个图像块级判别器（PatchGAN）配在一起，把 $L_1$ 重建磨锐。CycleGAN :cite:`Zhu.Park.Isola.ea.2017` 用循环一致性（cycle consistency）（$F(G(x)) \approx x$）把翻译推广到不成对的域；不过当两个域的熵不同时，循环一致的映射可以把源信息藏进高频的隐写扰动 :cite:`Chu.Zhmoginov.Sandler.2017`。
- **分词器、少步蒸馏与声码器（vocoder）：** 在视觉分词器（visual tokenizer）（VQGAN、ViTok）里，对抗的解码器损失用像素级峰值信噪比（peak signal-to-noise ratio, PSNR）换感知上的重建质量 :cite:`Esser.Rombach.Ommer.2021,Hansen-Estruch.Yan.Chung.ea.2025,Hansen-Estruch.Chen.Ramanujan.ea.2026`。在扩散蒸馏里，LADD :cite:`Sauer.Boesel.Dockhorn.ea.2024`（用于 FLUX.1-schnell，:citet:`BlackForestLabs.2024`）和 SDXL-Lightning :cite:`Lin.Wang.Yang.2024` 直接在潜在空间或图像块空间里用判别器，而 MeanFlow :cite:`Geng.Deng.Bai.ea.2025` 和连续时间一致性模型 :cite:`Lu.Song.2025` 则探索不带评论家的少步回归目标。在语音合成里，RAF :cite:`Lee.Choi.2026` 用 :numref:`sec_gan_relativistic` 的相对配对目标升级了 BigVGAN :cite:`Lee.Ping.Ginsburg.ea.2023`。
- **作为隐式评论家的似然模型（DDO）：** 直接判别优化（Direct Discriminative Optimization）:cite:`Zheng.Chen.Chen.ea.2025` 用一个冻结的参考副本 $q_{\textrm{ref}}$ 来微调似然模型或扩散模型 $q_\theta$，把评论家本身参数化成对数似然比 $D_\theta(x) = \beta \log(q_\theta(x) / q_{\textrm{ref}}(x))$，从而去掉单独的判别器网络（练习 :exref:`ex_adversarial-losses-ddo-plays-log-loss`）。

[讨论](https://d2l.discourse.group/t/36874)
