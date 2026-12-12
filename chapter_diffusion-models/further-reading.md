# 延伸阅读（Further Reading）
:label:`sec_diffusion-further-reading`

本节汇集专著、教程、参考实现，以及延伸本章方法的原始文献。

## 专著、课程与代码（Monographs, Courses and Code）

- [*《扩散模型原理》（The Principles of Diffusion Models）*](https://arxiv.org/abs/2510.21890) :cite:`Lai.Song.Kim.ea.2025` 沿变分（variational）、基于得分（score-based）和基于流（flow-based）三条路线推导扩散模型（diffusion model），并指出它们在何处会合。
- MIT 课程 6.S184 的[笔记、讲义和实验](https://diffusion.csail.mit.edu/) :cite:`Holderrieth.Erives.2025` 涵盖流匹配（flow matching）、潜在扩散 Transformer（latent diffusion transformer）和离散扩散（discrete diffusion）。
- [*《扩散遇见流匹配》（Diffusion Meets Flow Matching）*](https://diffusionflow.github.io/) :cite:`Gao.Hoogeboom.Heek.ea.2024` 用交互式图示说明，在调度重缩放之下，DDIM 与 Euler 流匹配采样器是等价的。
- [*《流匹配指南与代码》（Flow Matching Guide and Code）*](https://arxiv.org/abs/2412.06264) :cite:`Lipman.Havasi.Holderrieth.ea.2024` 及其[程序库](https://github.com/facebookresearch/flow_matching)为 :numref:`sec_diffusion-gaussian-paths` 提供完整证明和参考代码。
- [*《逐步扩散》（Step-by-Step Diffusion）*](https://arxiv.org/abs/2406.08929) :cite:`Nakkiran.Bradley.Zhou.ea.2025` 从初等概率出发、不用随机分析，推导确定性采样器与随机采样器（:numref:`sec_diffusion-integration` 与 :numref:`sec_diffusion-samplers`）。
- Sander Dieleman 的[博客](https://sander.ai/)考察频率空间去噪（frequency-space denoising）:cite:`Dieleman.2024`、潜在表示（latent representation）:cite:`Dieleman.2025`、流映射（flow map）:cite:`Dieleman.2026`，以及语言上连续扩散与离散扩散之别 :cite:`Dieleman.2026b`。
- 参考实现包括[官方 DDPM 仓库](https://github.com/hojonathanho/diffusion) :cite:`ho2020denoising`、[得分随机微分方程仓库](https://github.com/yang-song/score_sde_pytorch) :cite:`song2021score`，以及 [MDLM 仓库](https://github.com/kuleshov-group/mdlm) :cite:`Sahoo.Arriola.Schiff.ea.2024`。
- [*《深度生成模型》（Deep Generative Models）* 课程](https://kuleshov-group.github.io/dgm-website/) :cite:`Kuleshov.2023`、Yang Song 的[基于得分的教程](https://yang-song.net/blog/2021/score/) :cite:`Song.2021`、Lilian Weng 的 [*《什么是扩散模型？》（What Are Diffusion Models?）*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) :cite:`Weng.2021`，以及 :citet:`Luo.2022`，都给出得分匹配（score matching）与变分扩散的入门综述。

五篇特别奠基的原始论文：:citet:`Karras.Aittala.Aila.ea.2022`（EDM）把采样器、预条件（preconditioning）和噪声调度（noise schedule）拆开；:citet:`Esser.Kulal.Blattmann.ea.2024`（Stable Diffusion 3）把整流流（rectified flow）与多模态扩散 Transformer 结合起来；:citet:`Lu.Zhou.Bao.ea.2025`（DPM-Solver++）分析引导（guidance）下的高阶求解器；:citet:`Lu.Song.2025`（sCM）在大规模上稳住连续时间的一致性模型（consistency model）；:citet:`Sahoo.Arriola.Schiff.ea.2024`（MDLM）给出掩码离散扩散的干净表述。相邻的题目见 :numref:`sec_gan-further-reading`（对抗蒸馏与分布匹配蒸馏、FID 评估）和 :numref:`sec_mdl-dynamics-further-reading`（指数积分器、得分误差界，以及 Schrödinger 桥（Schrödinger bridge））。

## 基于能量的模型与得分匹配（Energy-Based Models and Score Matching）

**训练基于能量的模型。** :citet:`Song.Kingma.2021` 综述未归一化密度的最大似然（maximum likelihood）训练。对比散度（contrastive divergence）把短的马尔可夫链蒙特卡洛（Markov chain Monte Carlo, MCMC）链初始化在数据上 :cite:`Hinton.2002`，因而无法在彼此分开的模式（mode）之间混合（:numref:`sec_diffusion-denoising`）；持久对比散度则把链的状态跨参数更新保留下来 :cite:`Tieleman.2008,Du.Mordatch.2019`。

**噪声对比估计。** :citet:`Gutmann.Hyvarinen.2012` 并不靠求导消掉归一化常数，而是把它当作可学习的参数，对照一个已知的噪声分布，用逻辑回归（logistic regression）训练模型。

**得分匹配的限度。** Fisher 散度（Fisher divergence）对低密度谷地两侧模式权重的盲目（:numref:`sec_diffusion-denoising`），由 :citet:`Wenliang.Kanagawa.2020` 分析；:citet:`Koehler.Heckett.Risteski.2022` 用等周常数给出得分匹配统计效率的界。

**噪声阶梯的经验法则。** :citet:`Song.Ermon.2020` 为几何噪声阶梯（:numref:`sec_diffusion-gaussian-paths`）给出四条实用规则：把最大噪声尺度设成训练集里最大的成对距离；让相邻层级靠得足够近，使高概率壳层重叠（:numref:`sec_diffusion-gaussian-paths` 的练习 :exref:`ex_gaussian-paths-ladder-spacing`）；调节 Langevin 步长；并对权重做指数移动平均（exponential moving average）。

**经验贝叶斯。** Tweedie 公式源于经验贝叶斯（empirical Bayes）估计 :cite:`Robbins.1956`；:citet:`Efron.2011` 推广了用它校正高维估计中选择偏差的做法。

## 图像网络与引导（Image Networks and Guidance）

**大规模上的 U-Net 架构。** :citet:`Dhariwal.Nichol.2021`（ADM）为 DDPM 的 U-Net 加上多分辨率注意力、残差重采样和自适应组归一化（adaptive group normalization）。:citet:`Karras.Aittala.Lehtinen.ea.2024`（EDM2）重新设计 U-Net，以保持激活与权重的幅度，并引入从事后周期性检查点（checkpoint）重建指数移动平均的做法。

**不饱和的引导。** 大的引导尺度会使像素强度饱和（:numref:`sec_diffusion-images` 的练习 :exref:`ex_image-diffusion-thresholding`）。:citet:`Sadat.Hilliges.Weber.2025` 把引导更新分解成平行于条件预测和正交于条件预测的分量，并阻尼平行分量以防止饱和。

**空间条件。** ControlNet :cite:`Zhang.Rao.Agrawala.2023` 用编码器的一份可训练副本，经零初始化的层接上，把预训练的文本生成图像（text-to-image）模型条件化在空间图（边缘、深度、姿态）上。

## 评估、记忆与泛化（Evaluation, Memorization and Generalization）

**提示对齐。** Fréchet 距离（Fréchet distance）度量的是分布相似而不是对提示（prompt）的依从，因此 CLIPScore :cite:`Hessel.Holtzman.Forbes.ea.2021` 在联合嵌入里度量图像与图注的相似度，GenEval :cite:`Ghosh.Hajishirzi.Schmidt.2023` 则用目标检测器核验物体的数目、位置和属性。

**记忆。** :citet:`Carlini.Hayes.Nasr.ea.2023` 从大型文本生成图像模型里抽出与训练图像近乎重复的样本；:citet:`Biroli.Bonnaire.deBortoli.ea.2024` 在逆向过程（reverse process）中辨出不同的动力学区间，分别对应类别承诺（物种形成，speciation）和训练点记忆（坍缩，collapse）。

**去噪器的泛化。** 去噪（denoising）目标的精确经验极小化会记住有限的训练集，但 :citet:`Bertrand.Gagneux.Massias.ea.2025` 表明，单靠目标噪声解释不了泛化（generalization）。在不相交子集上训练的去噪器（denoiser）学到近乎相同的得分场 :cite:`Kadkhodaie.Guth.Simoncelli.ea.2024`，这在很大程度上由卷积的局部性与等变性支配 :cite:`Kamb.Ganguli.2025`；综述见 :citet:`Massias.Bertrand.2026`。

## 采样器、编辑与逆问题（Samplers, Editing and Inverse Problems）

**引导采样的求解器。** 大的引导尺度会让高阶的噪声预测求解器失稳（:numref:`sec_diffusion-samplers` 的练习 :exref:`ex_samplers-dpm-solver`）。DPM-Solver++ :cite:`Lu.Zhou.Bao.ea.2025` 改用干净图像的估计来参数化多步更新，UniPC :cite:`Zhao.Bai.Rao.ea.2023` 则加上一步零额外开销的校正。

**常微分方程求解器里的随机性。** :citet:`Karras.Aittala.Aila.ea.2022` 在每一步 Heun 之前注入少量噪声；Restart 采样 :cite:`Xu.Deng.Cheng.ea.2023` 则把确定性的常微分方程积分与更大的前向噪声跳跃交替进行，以收缩累积的离散化误差。

**精确反演。** 无分类器引导（classifier-free guidance）下，DDIM 反演（:numref:`sec_diffusion-samplers`）会累积离散化误差，因此空文本反演 :cite:`Mokady.Hertz.Aberman.ea.2023` 围绕一条无引导的轨迹去优化无条件嵌入，而 EDICT :cite:`Wallace.Gokul.Naik.2023` 用耦合的仿射变换做到精确可逆。

**无需重新训练的逆问题。** 对去模糊或超分辨率这类线性逆问题（inverse problem），扩散后验采样（Diffusion Posterior Sampling, DPS）:cite:`Chung.Kim.Mccann.ea.2023` 在后验均值（posterior mean）$\hat{\mathbf{x}}_0(\mathbf{x}_t)$ 处近似测量似然的梯度，DDRM :cite:`Kawar.Elad.Ermon.ea.2022` 则在测量算子的谱域里操作。

## 调度、加权与似然（Schedules, Weighting and Likelihood）

**学到的逆向方差。** 在余弦调度（:numref:`sec_diffusion-gaussian-paths`）之外，:citet:`Nichol.Dhariwal.2021` 把逆向方差参数化为 $\tilde\beta_k$ 与 $\beta_k$ 之间的一种可学习插值，并在变分界上训练。

**最小信噪比加权。** :citet:`Hang.Gu.Li.ea.2023` 用 $\min(\mathrm{SNR}_t, \gamma)$ 给干净图像的平方误差加权（等价地，用 $\min(1, \gamma e^{-\lambda})$ 给噪声误差加权），以免低噪声步主导梯度更新。

**似然优化。** 变分扩散模型（variational diffusion model, VDM）:cite:`Kingma.Salimans.Poole.ea.2021` 优化噪声调度，以减小证据下界（evidence lower bound, ELBO）估计量的方差；:citet:`Song.Durkan.Murray.ea.2021` 推导连续时间得分匹配的似然加权调度；:citet:`Zheng.Lu.Chen.ea.2023` 改进概率流常微分方程（probability-flow ODE）上精确似然的训练与评估。

## 潜变量、文本与视频（Latents, Text and Video）

**文本条件。** 大型文本生成图像模型条件化在冻结的 CLIP :cite:`radford2021learning` 或 T5 :cite:`raffel2020exploring` 文本编码器上，途径是交叉注意力（cross-attention）（:numref:`sec_diffusion-latent`）或图像与文本的联合自注意力（self-attention）:cite:`Esser.Kulal.Blattmann.ea.2024`；:citet:`saharia2022photorealistic` 表明，放大文本编码器对提示对齐的改善，大于放大 U-Net。

**表示对齐与自编码器。** REPA :cite:`Yu.Kwak.Jang.ea.2025` 把中间隐藏状态与一个预训练的视觉编码器对齐，从而加速潜在扩散 Transformer（Diffusion Transformer, DiT）的训练。深度压缩自编码器（Deep Compression Autoencoder, DC-AE）:cite:`Chen.Cai.Chen.ea.2025` 把空间下采样（downsampling）提高到 $8\times$ 以上，而表示自编码器 :cite:`Zheng.Ma.Tong.ea.2026` 把一个冻结的语义编码器（例如 DINO）与一个学到的解码器配对。

**视频生成。** 视频扩散模型使用三维时空自编码器，以及在空间与时间上分解或联合的注意力 :cite:`Ho.Salimans.Gritsenko.ea.2022,Blattmann.Dockhorn.Kulal.ea.2023,Polyak.Zohar.Brown.ea.2024`。

## 少步生成（Few-Step Generation）

**渐进蒸馏与引导蒸馏。** 渐进蒸馏（progressive distillation）:cite:`Salimans.Ho.2022` 迭代地把教师的步数减半，并引入 $\mathbf{v}$ 预测，以在低信噪比（signal-to-noise ratio, SNR）下保持数值稳定。:citet:`Meng.Rombach.Gao.ea.2023` 把无分类器引导蒸馏进以引导尺度 $\gamma$ 为条件的单次前向。

**大规模上的一致性与流映射。** 改进的一致性训练（improved consistency training, iCT）:cite:`Song.Dhariwal.2024` 在离散时间里去掉教师，而 sCM :cite:`Lu.Song.2025` 用三角路径和切向归一化，在 ImageNet 规模上稳住连续时间的一致性训练。改进的平均流（MeanFlow）:cite:`Geng.Lu.Wu.ea.2026` 直接回归到瞬时速度上，:citet:`Boffi.Albergo.VandenEijnden.2025` 则分析 Euler、Lagrange 与组合这三种流映射恒等式上的自蒸馏。

## 离散扩散（Discrete Diffusion）

**其他核与重新掩码。** 离散流匹配 :cite:`Gat.Remez.Shaul.ea.2024` 用单纯形上的概率路径（probability path）表述离散生成。均匀腐蚀核允许词元（token）在任一步被改写，:citet:`Sahoo.Deschenaux.Gokaslan.ea.2025` 把均匀离散扩散接到阈值化的高斯扩散上。ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025` 把重新掩码（remasking）引入吸收扩散，:citet:`Kim.Shah.Kontonis.ea.2025` 则表明，按置信度排序的去掩码对数独这类推理任务影响很大。

**扩散语言模型。** LLaDA :cite:`Nie.Zhu.You.ea.2025` 从零训练一个 80 亿参数的掩码扩散语言模型，Dream :cite:`Ye.Xie.Zheng.ea.2025` 则从一个自回归（autoregressive）检查点初始化。分块扩散 :cite:`Arriola.Gokaslan.Chiu.ea.2025` 把块与块之间的自回归生成和块内的并行扩散结合起来，Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` 加上键值缓存（key–value cache, KV cache）的复用（:numref:`sec_kv-cache`）。:citet:`Zheng.Chen.Mao.ea.2025` 提醒，32 位的 Gumbel-max 采样会人为降低采样温度，使报告的生成困惑度（perplexity）看起来好于实际，代价是样本熵。

## 后训练以及视觉与文本之外的应用（Post-Training and Applications Beyond Vision and Text）

**强化学习与偏好优化。** DDPO :cite:`Black.Janner.Du.ea.2024` 与 Flow-GRPO :cite:`Liu.Liu.Liang.ea.2025` 把策略梯度（policy gradient）更新（:numref:`sec_rl_sequences`）用到扩散模型与流模型的随机逆向转移上。Diffusion-DPO :cite:`Wallace.Dang.Rafailov.ea.2024` 改写直接偏好优化（direct preference optimization），用扩散的证据下界代替难以计算的模型对数似然。

**音频、机器人与蛋白质。** DiffWave :cite:`Kong.Ping.Huang.ea.2021` 把扩散用到原始音频波形上。扩散策略 :cite:`Chi.Feng.Du.ea.2023` 在视觉观测的条件下为多模态的机器人动作轨迹建模，从而避开直接均方误差（mean squared error）策略回归的模式平均（mode averaging）失败。多模态蛋白质模型 :cite:`Campbell.Yim.Barzilay.ea.2024` 同时扩散连续的三维原子坐标和离散的氨基酸序列。

[讨论](https://d2l.discourse.group/t/36894)
