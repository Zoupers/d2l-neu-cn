# 延伸阅读（Further Reading）
:label:`sec_optimization-further-reading`

本节汇集基础教材、综述（survey）论文，以及延伸本章方法的近期研究。正文所引收敛率（convergence rate）的数学证明见 :numref:`chap_mdl-optimization`（更多理论文献见 :numref:`sec_mdl-optimization-further-reading`），自动化超参数（hyperparameter）优化见 :numref:`chap_hyperopt`，分布式（distributed）多设备（multi-device）训练（training）系统见 :numref:`chap_performance`。

## 基础教材、综述与实操手册（Foundational Textbooks, Surveys, and Playbooks）

* **凸优化（convex optimization）与数值优化（numerical optimization）：** :citet:`Boyd.Vandenberghe.2004`（[*《凸优化》（Convex Optimization）*](https://web.stanford.edu/~boyd/cvxbook/)）是条件数（conditioning）、梯度下降（gradient descent）、牛顿法（Newton's method）（:numref:`sec_gd`）以及一般范数（norm）下最速下降（steepest descent）（:numref:`sec_muon`）的标准参考文献。:citet:`Nocedal.Wright.2006`（《数值优化》（*Numerical Optimization*））系统论述牛顿法、拟牛顿（quasi-Newton）、线搜索（line search）和信任域（trust region）方法。
* **随机优化（stochastic optimization）：** :citet:`Bottou.Curtis.Nocedal.2018`（[*《大规模机器学习的优化方法》（Optimization Methods for Large-Scale Machine Learning）*](https://arxiv.org/abs/1606.04838)）综述了随机梯度噪声球（stochastic gradient noise ball）、步长衰减（step-size decay）（:numref:`sec_sgd`）和方差约减（variance reduction）。
* **交互式指南与从业者手册（Interactive Guides and Practitioner Playbooks）：** Gabriel Goh 的 [*《动量为何真正有效》（Why Momentum Really Works）*](https://distill.pub/2017/momentum/)（Distill，2017）用交互式可视化讲解临界阻尼（critical damping）和 $\sqrt{\kappa}$ 加速定律（acceleration law）（:numref:`sec_momentum`）；Jeremy Bernstein 的 [*《推导 Muon》（Deriving Muon）*](https://jeremybernste.in/writing/deriving-muon) 与 :citet:`Bernstein.Newhouse.2024` 把各个范数球（norm ball）上的最速下降统一起来（:numref:`sec_muon`）；EleutherAI 的 [*《极大更新参数化从业者指南》（Practitioner's Guide to Maximal Update Parameterization）*](https://blog.eleuther.ai/mutransfer/) 详述极大更新参数化 $\mu\text{P}$ 的坐标检查（coordinate check）（:numref:`sec_scaling`）；Google Research 的 [*《深度学习调参手册》（Deep Learning Tuning Playbook）*](https://github.com/google-research/tuning_playbook) :cite:`Godbole.Dahl.Gilmer.ea.2023` 形式化了贯穿 :numref:`sec_test_models` 与 :numref:`sec_practice` 的科学（scientific）、讨厌（nuisance）与固定（fixed）超参数之分。

## 损失曲面（The Loss Surface）

### 可视化高维损失曲面与模式连通性（Visualizing High-Dimensional Loss Landscapes and Mode Connectivity）
:label:`subsec_optimization-fr-connected-minima`

神经网络（neural network）损失曲面（loss surface）的低维截面，除非把扰动方向（perturbation direction）按滤波器（filter）逐个归一化（normalization），以去掉正齐次性（positive homogeneity）带来的尺度不变性（scale invariance）（$c\,\mathbf{W}_1$ 与 $c^{-1}\mathbf{W}_2$ 算出的是同一个修正线性单元（rectified linear unit, ReLU）网络），否则很容易误导。采用这种按滤波器归一化的切片，:citet:`Li.Xu.Taylor.ea.2018` 表明，残差连接（residual connection）（:numref:`sec_resnet`）把锯齿状的非凸（non-convex）曲面变成光滑（smooth）的盆地（basin）。

尽管两个独立训练的网络之间的线性插值（linear interpolation）会越过一道高损失障碍（high-loss barrier），:citet:`Garipov.Izmailov.Podoprikhin.ea.2018` 与 :citet:`Draxler.Veschgini.Salmhofer.ea.2018` 发现了**模式连通性（mode connectivity）**：只带一个弯折的简单分段线性（piecewise-linear）曲线，能沿训练损失与测试损失都始终较低的路径，把彼此独立的极小值（minimum）连接起来。:citet:`Entezari.Sedghi.Saukh.ea.2022` 与 :citet:`Ainsworth.Hayase.Srinivasa.2023` 表明，借助置换对称性（permutation symmetry）对齐隐藏单元（hidden unit）之后（:numref:`sec_gd`），宽网络之间的线性障碍几乎消失。

### 平坦极小值与锐度感知最小化（Flat Minima and Sharpness-Aware Minimization, SAM）
:label:`subsec_optimization-fr-flat-minima`

受更平坦的极小值（flat minimum）泛化（generalization）得更好这一假说推动，**锐度感知最小化（sharpness-aware minimization, SAM）** :cite:`Foret.Kleiner.Mobahi.ea.2021` 在评估下降梯度之前先做一步梯度上升（gradient ascent）扰动，从而最小化当前权重（weight）周围 $\ell_2$ 球内的最坏情况（worst-case）损失（每次更新的梯度代价为 $2\times$）。不过要注意，原始的海森（Hessian）锐度（sharpness）对逐层重参数化（layerwise reparametrization）并不具有不变性 :cite:`Dinh.Pascanu.Bengio.ea.2017`。

## 经典二阶与方差约减方法（Classical Second-Order and Variance-Reduced Methods）

### 拟牛顿、线搜索与信任域方法（Quasi-Newton, Line Search, and Trust-Region Methods）
:label:`subsec_optimization-fr-quasi-newton`

**拟牛顿方法**仅凭一阶梯度（first-order gradient）近似逆海森 $\mathbf{H}^{-1}$，依据是相继的割线对（secant pair）$(\mathbf{x}_{t+1} - \mathbf{x}_t, \mathbf{g}_{t+1} - \mathbf{g}_t)$。有限内存 BFGS（limited-memory BFGS, **L-BFGS**，:citet:`Liu.Nocedal.1989`）存储最近的 $m$ 对，内存为 $O(md)$，是确定性（deterministic）光滑问题的首选方法（:numref:`subsec_mdl-quasi-newton`），但对小批量（minibatch）梯度差很敏感。**线搜索**（用 Armijo 充分下降检验（sufficient-decrease check）动态选择 $\eta_t$）和**信任域方法**（:numref:`subsec_mdl-trust-region`；Muon 的信任域分析见 :citet:`Kovalev.2025`）在确定性优化中同样出色。

### 无海森与无鞍牛顿方法（Hessian-Free and Saddle-Free Newton Methods）
:label:`subsec_optimization-fr-hessian-free`

要把二阶（second-order）方法用于深度网络（deep network），而又不形成 $d \times d$ 的海森，**无海森（Hessian-free）优化** :cite:`Martens.2010` 用共轭梯度（conjugate gradient），借助正半定（positive-semidefinite）高斯–牛顿（Gauss–Newton）矩阵上的海森–向量积（Hessian–vector product）（:numref:`subsec_mdl-hvp`），近似求解 $\mathbf{H}\mathbf{d} = -\mathbf{g}$；**无鞍牛顿（saddle-free Newton）** :cite:`Dauphin.Pascanu.Gulcehre.ea.2014` 则在低维 Krylov 子空间（Krylov subspace）上用 $|\mathbf{H}|^{-1}$ 做预条件（precondition），使负曲率（negative curvature）方向排斥迭代点（iterate），而不是吸引它们。

### 随机收敛率与方差约减（Stochastic Convergence Rates and Variance Reduction）

对一般的凸目标函数（objective），小批量随机梯度下降（stochastic gradient descent, SGD）达到极小极大最优（minimax-optimal）的 $O(1/\sqrt{T})$ 收敛率 :cite:`Nemirovski.Yudin.1983`（:numref:`subsec_mdl-fixed-budget-rates`）；在非凸光滑目标函数上，它保证 $\min_{t \le T} \mathbb{E}[\|\nabla f(\mathbf{x}_t)\|^2] = O(1/\sqrt{T})$ :cite:`Ghadimi.Lan.2013`（:numref:`subsec_mdl-nonconvex-sgd`）。Polyak–Ruppert 迭代平均（iterate averaging） :cite:`Polyak.Juditsky.1992` 达到最优的渐近协方差（asymptotic covariance）（:numref:`subsec_practice-weight-averaging`）。在有限数据集（dataset）上，**SVRG**（随机方差约减梯度，stochastic variance-reduced gradient） :cite:`Johnson.Zhang.2013`（:numref:`sec_mdl-variance-reduction`）用周期性的全数据集控制变量（control variate）消除平稳噪声球（stationary noise ball），不过数据增广（data augmentation）和迅速变化的特征（feature）限制了它在深度学习（deep learning）中的效果。

## 矩阵优化器与结构优化器（Matrix and Structural Optimizers）

* **自然梯度（natural gradient）、K-FAC 与 SOAP：** **自然梯度** :cite:`Amari.1998` 用 Fisher 信息矩阵（Fisher information matrix）的逆对更新做预条件，从而在输出分布（output distribution）空间中度量步长。**K-FAC**（Kronecker 因子近似曲率，Kronecker-factored approximate curvature） :cite:`Martens.Grosse.2015` 把逐层 Fisher 块近似为输入协方差（covariance）与输出梯度协方差的 Kronecker 积（Kronecker product）（:numref:`subsec_mdl-preconditioning-ladder`），**SOAP** :cite:`Vyas.Morwani.Zhao.ea.2024` 则在 Shampoo 左、右预条件子（preconditioner）的特征基（eigenbasis）上运行 Adam :cite:`Gupta.Koren.Singer.2018`。
* **理解并扩展 Muon（Understanding and Scaling Muon）：** :citet:`Wang.Zhang.Li.ea.2025` 把 Muon 相对 AdamW 的加速追溯到尾部特征上的联想记忆投影（associative-memory projection），即注意力（attention）的值（value）/输出矩阵和多层感知机（multilayer perceptron, MLP）矩阵，这与 Adam 相对 SGD 在稀有词元（token）上的优势相呼应 :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`；:citet:`Shah.Polloreno.Stratos.ea.2025` 发现，Muon 在比 AdamW 更大的批量下仍然数据高效（data-efficient）。**Scion** :cite:`Pethick.Xie.Antonakopoulos.ea.2025` 把算子范数（operator norm）下的最速下降推广到每一层（layer），包括嵌入（embedding）和读出头（readout head），而不退回到 AdamW。
* **高效与分布式正交化（orthogonalization）：** **Polar Express** :cite:`Amsel.Persson.Musco.ea.2026` 与 :citet:`Cesista.You.Jordan.2025` 优化每一步牛顿–舒尔茨（Newton–Schulz）多项式的系数（:numref:`fig_opt_ns_maps`）；:citet:`Kim.Oh.2026` 分析不精确 $q$ 步正交化下的收敛；**Dion** :cite:`Ahn.Xu.Abreu.ea.2025` 对低秩（low-rank）动量近似做正交化，以减少分片训练（sharded training）中的跨设备通信（cross-device communication）。

## 调度、平均与大规模基准（Schedules, Averaging, and Large-Scale Benchmarks）

* **热重启（warm restart）、免调度优化（schedule-free optimization）与模型汤（model soup）：** 余弦退火（cosine annealing）最初与周期性热重启一并引入（**SGDR**，带热重启的随机梯度下降，:citet:`Loshchilov.Hutter.2016`），因而可以做**快照集成（snapshot ensemble）** :cite:`Huang.Li.Pleiss.ea.2017`，对各周期的预测取平均；**模型汤** :cite:`Wortsman.Ilharco.Gadre.ea.2022` 则对从共享初始化（initialization）微调（fine-tuning）而来的模型权重取平均。**免调度 SGD 与 AdamW** :cite:`Defazio.Yang.Mehta.ea.2024` 在实时迭代点（live iterate）与运行迭代平均（running iterate average）之间的插值处评估梯度，从而去掉事先规定的视野（horizon）调度 $T$。
* **批量递增（batch-size ramp）与缩放定律（scaling law）：** :citet:`Malladi.Lyu.Panigrahi.ea.2022` 推导了批量增大时 Adam 矩（moment）$(\beta_1, \beta_2, \epsilon)$ 的完整随机微分方程（stochastic differential equation, SDE）缩放规则；:citet:`Zhang.Morwani.Vyas.ea.2024` 与 :citet:`Merrill.Arora.Groeneveld.ea.2025` 表明，临界批量（critical batch size）主要随已处理的词元增长，而不是随模型规模增长；:citet:`Dey.Gosal.Chen.ea.2023`、:citet:`Bi.Chen.Chen.ea.2024` 与 :citet:`Meta.2025` 记录了生产级语言模型（language model）中超参数的跨尺度迁移（hyperparameter transfer）。
* **优化器基准与协议（Optimizer Benchmarks and Protocols）：** 新优化器（如 LARS/LAMB :cite:`You.Gitman.Ginsburg.2017` 或 NorMuon :cite:`Li.Liu.Liang.ea.2026`）表面上的收益，一旦基线（baseline）的讨厌超参数以同等努力调好，往往会缩小甚至消失 :cite:`Nado.Gilmer.Shallue.ea.2021,Schmidt.Schneider.Hennig.2021,Wen.Hall.Ma.ea.2025`。**AlgoPerf** :cite:`Dahl.Schneider.Nado.ea.2023,Kasimbeg.Schneider.Eschenhagen.ea.2025` 这类标准化基准、语言模型基准套件 :cite:`Semenov.Pagliardini.Jaggi.2025`，以及 **NanoGPT 竞速**（speedrun）优化赛道 :cite:`Jordan.2024,Jordan.2026`，都规定了明确的调参预算（tuning budget）和统计显著性（statistical significance）阈值。最后，公开的 **OPT-175B 训练日志**（training logbook） :cite:`zhang2022opt` 提供了一份未经过滤的逐日记录，写下大规模训练中途的损失尖峰、检查点（checkpoint）回退和硬件恢复。

[讨论](https://d2l.discourse.group/t/36851)
