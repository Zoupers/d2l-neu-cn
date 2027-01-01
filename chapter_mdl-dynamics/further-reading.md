# 进一步阅读（Further Reading）
:label:`sec_mdl-dynamics-further-reading`

七节把我们从一个点的轨迹（trajectory）带到把噪声变成数据的流，途中有不少问题没有停下来回答。哪一种随机积分（stochastic integral）描述物理系统里的噪声？当模型本身就是随机微分方程（stochastic differential equation, SDE）时，伴随（adjoint）会变成什么？下面每一则都接起这样一个问题，并指出答案在哪里。

扩散模型（diffusion model）的实践属于 :numref:`chap_diffusion` 及其进一步阅读（:numref:`sec_diffusion-further-reading`），因此那里已经处理过的方法这里只给一个指针。剩下的是数学。我们会先读三则：指数积分器（exponential integrator），这是扩散采样器（sampler）能用很少步数过关的一个原因；Wasserstein 梯度流（Wasserstein gradient flow），它说明扩散中的密度（density）在下降什么；以及 Schrödinger 桥（Schrödinger bridge），最优配对（optimal pairing）的随机对应物。其余各则回答读者或许有、或许没有的问题。停在 :numref:`sec_mdl-flow-matching-transport` 的读者，不会错过本书其余部分用到的任何东西。

## 求解器（Solvers）

### 指数积分器（Exponential Integrators）

带有学到的得分（score）的方差保持（variance-preserving, VP）过程的概率流常微分方程（probability-flow ODE）（:numref:`sec_mdl-score-based-generative-modeling`），
$\dot{\mathbf x}=-\tfrac12\beta\,\mathbf x-\tfrac12\beta\,\mathbf s_{\boldsymbol\theta}(\mathbf x,t)$，
是半线性的：一项闭式已知的线性项，加上一项学到的部分。Runge–Kutta 步把两者都离散化，因此线性项会给它的误差添上一笔，并且通过 :numref:`sec_mdl-stiffness-implicit` 的稳定性极限限制它的步长（step size），无论学到的部分有多光滑。这是浪费，因为线性项可以求解。指数积分器把学到的部分当作受驱动线性方程（:numref:`subsec_mdl-ode-driven-linear`）的输入：常数变易公式（variation-of-constants formula）把状态精确地带过线性项，只有学到的部分的积分被近似。

在一步之内把学到的部分保持固定，结果就是该小节的零阶保持（zero-order hold），网络的输出充当输入。若该输出不变，这一步本会精确；它是一阶的，正因为输出会变。本章已经在没有这个名字的情况下走过这一步：:numref:`sec_mdl-ddim-guidance` 里除以 $\sqrt{\bar\alpha_t}$ 去掉了线性项，而 DDIM 在一个跨步上把噪声预测保持固定。DDIM 就是一阶的指数积分器。

这一族采样器的差别在于它们保持哪一种输出（得分、噪声预测，或干净点的预测），以及用哪一只时钟。更高阶的方法用穿过若干次预测的多项式替换常数。:citet:`Hochbruck.Ostermann.2010` 综述了这一理论。建立在它之上的扩散采样器包括 DEIS :cite:`Zhang.Chen.2023` 与 DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022`。后者是 :numref:`sec_diffusion-samplers` 练习 :exref:`ex_samplers-dpm-solver` 的主题，其后继列在 :numref:`sec_diffusion-further-reading`。对随机微分方程，同一想法给出 :numref:`sec_mdl-sdes` 练习 :exref:`ex_mdl-sdes-exact-vp-discretization` 的指数 Euler–Maruyama 步。

### 几何积分与蛙跳（Geometric Integration and Leapfrog）

在无摩擦振子上，前向 Euler 每一步都获得能量，后向 Euler 每一步都失去能量，因此长时间运行时前者飞走，后者停住。更高阶的方法只是推迟这件事。*几何积分*（geometric integration）对方法另有所求：无论它是否紧跟精确流，都要保持精确流的某种结构。*辛*（symplectic）方法，例如辛 Euler 或蛙跳（leapfrog），在位置与动量的平面里保持面积，正如精确流所做的（坐标更多时，面积变成体积）。

后向误差分析（backward error analysis）随后表明，这样的方法跟随的是一个略有不同的能量的精确流，误差在 $1/h$ 上指数地小。因此它在真实能量上的误差在很长时间内保持有界，而不会随时域（horizon）增长。:numref:`sec_mdl-euler-runge-kutta` 的练习 :exref:`ex_mdl-odes-solvers-symplectic-euler` 找出振子上辛 Euler 的那个不同能量：它的水平集（level set）是靠近真实能量那些圆的椭圆。梯度下降（gradient descent）有同样的分析，只是用损失（loss）代替能量，而它给损失加上的那一项，就是 :citet:`Barrett.Dherin.2021` 的隐式梯度正则化子（implicit gradient regularizer）（同一节的练习 :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`）。:citet:`Hairer.Lubich.Wanner.2006` 发展了这一理论。

蛙跳也是哈密顿蒙特卡洛（Hamiltonian Monte Carlo）内部的积分器 :cite:`Duane.Kennedy.Pendleton.ea.1987,Neal.2011`。这个采样器通过模拟一个无摩擦粒子来提出一次远距离移动，该粒子的势能是目标负对数密度，再按 Metropolis 规则接受或拒绝它（:numref:`sec_mdl-bayes-mcmc`）。这次移动可以被接受，因为蛙跳的能量误差保持有界。又因为蛙跳步可逆且保持体积，该规则只比较两个能量，不需要雅可比矩阵（Jacobian）。

## 连续时间模型（Continuous-Time Models）

### 行列式便宜的流（Flows with Cheap Determinants）

离散归一化流（normalizing flow）限制每一层，使它的雅可比矩阵的行列式（determinant）便宜，而 :numref:`sec_mdl-continuous-normalizing-flows` 点出了通常的限制——三角雅可比矩阵——却没有说一层怎样得到它。耦合层（coupling layer）:cite:`dinh2014nice,dinh2017density` 让一半坐标保持不变，并用前一半的函数去平移和缩放另一半。它的雅可比矩阵是三角的，这一层用一次减法和一次除法就能反演。一层只改变状态的一半，因此要堆叠许多层，并且两半从一层到下一层互换位置。

可逆残差网络（invertible residual network）:cite:`Behrmann.Grathwohl.Chen.ea.2019` 限制的是另一样东西。残差块（residual block）是一步 Euler 步（:numref:`sec_mdl-neural-odes`），而 Lipschitz 常数（Lipschitz constant）小于一的分支使这一步可逆，正如 Lipschitz 场的流可逆（:numref:`subsec_mdl-ode-flow-map`）。雅可比矩阵保持一般形状，它的对数行列式由 :numref:`sec_mdl-neural-odes-cnf` 练习 :exref:`ex_mdl-odes-solvers-residual-logdet` 的幂级数估计。:citet:`Papamakarios.Nalisnick.Rezende.ea.2021` 综述了这些家族以及各自放弃了什么。

### 可逆求解器与正则化流（Reversible Solvers and Regularized Flows）

:numref:`sec_mdl-adjoint-method` 的伴随方法（adjoint method）通过在回程上重建前向状态来节省内存，而收缩的流会放大这次重建的舍入误差。重建还有第二种误差，它不需要收缩。求解器的一步后向步接近一步前向步的逆，但并不是那个逆。因此回来的状态并不是出去的那些，梯度（gradient）也不是实际跑过的那次计算的梯度。可逆求解器被构造成每一步都能用代数撤销，从而去掉这第二种误差。舍入仍会被放大，因此对刚性场（stiff field），检查点（checkpointing）仍是更稳妥的选择；:citet:`Kidger.2022`（第 5 章）比较了二者。

用似然（likelihood）训练的流没有理由积分起来便宜：似然取决于每个点最终落到哪里，而不取决于它走了哪条路。:citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` 因此在训练中惩罚动能 $\int\mathbb{E}\|\mathbf f_{\boldsymbol\theta}\|^2\,dt$。在两个固定端点之间，匀速直线路径的动能最小，因此这一惩罚把路径拉直，而求解器穿过一条直线路径只需很少步。流匹配（flow matching）通过它的直线回归目标和噪声与数据的配对，追求同一目标（:numref:`sec_mdl-ot-connection`）。

### 潜在微分方程与受控微分方程（Latent and Controlled Differential Equations）

本章的模型把一个初始状态映到一个最终状态。时间序列，例如病人的记录，在不规则时刻到来，而它的模型应当在每次观测到来时把它收进来。潜在常微分方程（latent ODE）:cite:`Rubanova.Chen.Duvenaud.2019` 做了这件事的一半。它把观测编码成一个初始状态，并在任意一组时刻解码轨迹，因此事后到来的观测无法改变航向。

神经受控微分方程（neural controlled differential equation）:cite:`Kidger.Morrill.Foster.ea.2020` 让每一次观测都起作用。它用插值后的数据路径 $\mathbf X_t$ 本身驱动状态，$d\mathbf z=\mathbf f_{\boldsymbol\theta}(\mathbf z)\,d\mathbf X_t$，其中 $\mathbf f_{\boldsymbol\theta}$ 取值于矩阵。该方程的形式是把布朗路径换成数据的随机微分方程，但插值路径是光滑的，因此积分就是普通积分。它的 Euler 步 $\mathbf z_{n+1}=\mathbf z_n+\mathbf f_{\boldsymbol\theta}(\mathbf z_n)(\mathbf X_{n+1}-\mathbf X_n)$ 是一个读取数据增量的循环网络。

### 作为相互作用粒子的 Transformer（Transformers as Interacting Particles）

残差网络用 Euler 步移动一个状态（:numref:`sec_mdl-neural-odes`）。Transformer 一次移动一个序列的全部词元（token），而注意力（attention）使每个词元的速度依赖于其他词元在哪里。这些词元是相互作用的粒子。:citet:`Geshkovski.Letrouit.Polyanskiy.ea.2023` 在一个理想化模型里研究这个系统，其中层归一化（layer normalization）把每个词元保持在单位球面上，并表明随着深度增长，词元聚成簇。与本章的唯一差别是场依赖于它所移动的密度，因此连续性方程（continuity equation）对密度不再是线性的。

## 噪声（Noise）

### Wasserstein 梯度流（Wasserstein Gradient Flows）

梯度流（gradient flow）上的一个点下降它的损失（:numref:`sec_mdl-gd-as-solver`）。扩散的密度也按确定性方式移动，遵循 Fokker–Planck 方程（Fokker–Planck equation）。它是否在下降什么？当漂移（drift）是一个梯度 $\mathbf f=-\nabla V$，并且 $g$ 恒定时，它确实在下降。此时密度下降自由能（free energy）$\mathcal F(p)=\int Vp\,d\mathbf x+\tfrac{g^2}2\int p\log p\,d\mathbf x$。第一项是平均势能，当全部质量坐在 $V$ 的底部时最低。第二项是负熵（entropy），当质量铺开时最低。漂移服务于第一项，噪声服务于第二项，二者在平稳密度处平衡，该密度正比于 $e^{-2V/g^2}$。

最速下降（steepest descent）取决于距离如何度量，而这里两个密度之间的距离必须是 Wasserstein-2 距离，它度量把一个输运成另一个的代价。:numref:`sec_mdl-gd-as-solver` 的后向 Euler 步表明距离从何处进入：对凸损失，它最小化 $\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$。JKO 格式 :cite:`Jordan.Kinderlehrer.Otto.1998` 就是这一步，只是用密度代替点、用传输代价代替平方距离，$p_{k+1}=\arg\min_p\,\mathcal F(p)+\tfrac1{2\eta}W_2^2(p,p_k)$。当 $\eta\to0$ 时，它的步收敛到 Fokker–Planck 方程的解。

Langevin 动力学（Langevin dynamics）是应当记住的情形。它的漂移是其目标得分的一半，噪声有 $g=1$（:numref:`sec_mdl-langevin-sampling`）。把目标写作 $p_\infty$，把 $p$ 留给云的密度。于是 $V=-\tfrac12\log p_\infty$，自由能是 $\tfrac12D_{\textrm{KL}}(p\,\|\,p_\infty)$。一团 Langevin 粒子在它对目标的 KL 散度（KL divergence）上跑梯度下降，距离由传输度量。这就是为什么传输——从连续性方程到 Benamou–Brenier :cite:`Benamou.Brenier.2000`——在本章一再出现。

### 物理噪声与 Wong–Zakai 定理（Physical Noise and the Wong–Zakai Theorem）

:numref:`sec_mdl-ito-integral` 用左端点定义 Itô 积分，并指出定义 Stratonovich 积分的中点法则保持普通链式法则（chain rule）。二者之中哪一个描述物理系统？物理系统里的噪声并不是布朗路径。它有短记忆和光滑路径，而对光滑路径只有一种积分，就是普通积分。:citet:`Wong.Zakai.1965` 证明，当这样的路径逼近布朗路径时，普通方程的解收敛到 Stratonovich 解。在一维里，$dX=f\,dt+g\,dW$ 的 Stratonovich 读法是漂移为 $f+\tfrac12g\,\partial_xg$ 的 Itô 方程。

对扩散模型的加性噪声，两种读法一致。对乘性噪声它们不同，而该定理说明如何选择。把光滑物理噪声理想化的方程读作 Stratonovich。在离散时间里建成的模型，其系数看不见它所乘的增量，读作 Itô，而随机梯度下降（stochastic gradient descent）的一步属于这一类。

### 作为随机微分方程的随机梯度下降（Stochastic Gradient Descent as an SDE）

梯度下降是梯度流上的前向 Euler（:numref:`sec_mdl-gd-as-solver`）。随机梯度下降是什么的离散化（discretization）？小批量（minibatch）梯度是完整梯度加上噪声，协方差（covariance）$\boldsymbol\Sigma$ 随批量大小 $B$ 按 $1/B$ 收缩。:citet:`Li.Tai.E.2017` 提出随机微分方程 $d\boldsymbol\theta=-\nabla\mathcal L\,dt+\sqrt{\eta}\,\boldsymbol\Sigma^{1/2}d\mathbf W$。取长度为 $\eta$ 的一步 Euler–Maruyama。它再把噪声系数乘上一个 $\sqrt\eta$，结果就是学习率（learning rate）为 $\eta$ 的一步随机梯度下降。

因此学习率出现两次：作为步长，以及在噪声里面。当 $\boldsymbol\Sigma$ 处处是单位矩阵的同一倍数 $c\,\mathbf I$ 时，上面的自由能适用，其中 $V=\mathcal L$、$g^2=\eta c$，它把熵与损失相权衡。在这个意义上，学习率是一个温度。在二次损失上，迭代点（iterate）安顿进 OU 过程的平稳高斯（:numref:`sec_mdl-ornstein-uhlenbeck`），其方差随比值 $\eta/B$ 增长。:citet:`Mandt.Hoffman.Blei.2017` 用这一点把随机梯度下降当作近似后验采样器来跑。该模型需要小学习率和近似高斯的梯度噪声，而这两条假设在实践中都可能失败。

### 神经随机微分方程（Neural SDEs）

当学到的模型本身就是随机微分方程，带有学到的漂移和学到的噪声幅度 $g$ 时，伴随会变成什么？它变成由同一条布朗路径驱动的后向随机微分方程，这条路径必须存储，或从它的随机种子（seed）重新生成 :cite:`Li.Wong.Chen.ea.2020`。损失也变了。这样一个模型的输出是随机的，因此一个端点不能与一个目标比较。训练信号是整条路径的律之间的散度，或比较它们的判别器（discriminator）:cite:`Kidger.2022`。

Girsanov 定理 :cite:`Oksendal.2003` 对具有相同 $g$、漂移分别为 $\mathbf f$ 与 $\mathbf f'$ 的两个过程，以闭式给出这一散度。它们路径律之间的 KL 散度，等于它们起始律之间的 KL 散度加上 $\tfrac12\int\mathbb{E}\|\mathbf f-\mathbf f'\|^2/g^2\,dt$，期望（expectation）取在第一个过程的路径上。关于 $g$ 的条件不能去掉：具有不同 $g$ 的两个过程可以从单条路径、凭它的二次变差（quadratic variation）区分开（:numref:`sec_mdl-quadratic-variation`），而它们路径律之间的 KL 散度是无穷。

由 :numref:`subsec_mdl-f-div-data-processing` 的数据处理不等式（data processing inequality），端点的律相差不能超过路径的律。把 Girsanov 公式用到扩散模型的精确逆向漂移与学到的逆向漂移上，因此给出 :numref:`sec_mdl-score-matching-diffusion-flow` 练习 :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound` 在不用路径律的情况下推导出的似然界。

## 学到的生成器（Learned Generators）

本章之后朝这个方向的大部分内容在 :numref:`chap_diffusion` 里讲授。预测目标、损失加权与调度在 :numref:`sec_diffusion-design-space`，那里信噪比的对数——按 :numref:`sec_mdl-ddim-guidance` 的记号是 $-2\log\bar\sigma_t$——给这些选择排序 :cite:`Kingma.Salimans.Poole.ea.2021`。一步或少步生成在 :numref:`sec_diffusion-few-step`。有四个主题超出这两章。

### 切片得分匹配（Sliced Score Matching）

:numref:`sec_mdl-score-matching` 因为迹（trace）的代价而把隐式得分匹配（implicit score matching）搁置，并提到一条它没有走的出路：Hutchinson 估计，每个随机方向一次向量–雅可比积（vector–Jacobian product, VJP）。用该估计训练时，这个方法叫做切片得分匹配（sliced score matching）:cite:`Song.Garg.Shi.ea.2019`。它学习数据本身的得分，没有噪声水平（noise level）要选。扩散模型用不上这一优势。它需要每个水平上含噪数据的得分，而去噪得分匹配（denoising score matching）无需迹就能交出这些得分，这就是去噪成为标准的原因。

### 得分误差与采样误差（Score Error and Sampling Error）

本章几乎每一个采样器都跑在精确得分上，而训练出的得分在任何地方都不精确。它必须有多好？平均意义上好，仅此而已。:citet:`Chen.Chewi.Li.ea.2023` 用三项之和给数据与离散化逆向随机微分方程输出之间的全变差（total variation）定界，而本章已经单独遇见过其中每一项。$p_T$ 与采样器起步的高斯之间的距离按 $e^{-T}$ 衰减，离散化误差随维数增长、随步长下降；:numref:`sec_mdl-time-reversal` 测量了二者。第三项是得分在含噪数据下的均方根误差，这正是去噪损失在其地板之上所度量的。该定理说没有别的东西进入，并且它要求很少：数据有有限二阶矩，含噪密度的得分是 Lipschitz 的。并不要求单一模态（mode），因此 :numref:`sec_mdl-langevin-sampling` 里击败 Langevin 动力学的那两个模态也被覆盖。

### Schrödinger 桥与熵传输（Schrödinger Bridges and Entropic Transport）

1931 年 Schrödinger 问了一个关于粒子的问题。一团自由扩散的云现在被看到是一种形状，后来被看到是另一种不大可能的形状：它最可能是怎样到达那里的？对一大团独立粒子，看到云跟随某条别的路径律的概率指数下降，速率由该律相对自由扩散的 KL 散度给出。因此答案是：在具有两个给定边缘分布的那些路径律中，KL 散度上最接近自由扩散的那一条。它叫做 *Schrödinger 桥*。

把这座桥放在 :numref:`sec_mdl-ot-connection` 的小批量配对旁边。那个配对是每个批量上的精确指派，它训练出的生成器（generator）是常微分方程（ordinary differential equation, ODE）。这座桥按熵正则化最优传输（optimal transport）的计划配对两端，该计划由 :numref:`subsec_mdl-sinkhorn` 的 Sinkhorn 迭代算出 :cite:`Cuturi.2013,Peyre.Cuturi.2019`，而它的生成器是随机微分方程。当自由扩散的噪声收缩时，该计划趋于一个最优计划。

放在扩散模型旁边，这座桥是更难的问题。扩散模型固定它的前向过程，只学习逆向，并且只近似地到达它的先验（prior）。这座桥在有限时间内连接两个给定的律，因此两个方向都必须学习。:citet:`DeBortoli.Thornton.Heng.ea.2021` 交替拟合前向与后向扩散，而交替的第一轮就是扩散模型的训练。:citet:`Albergo.Boffi.VandenEijnden.2023` 无需求解桥问题就能到达两类生成器，常微分方程与随机微分方程。取任意两个分布的样本 $\mathbf x_0$ 与 $\mathbf x_1$，以及一个独立高斯 $\mathbf w$。路径 $a_t\mathbf x_0+b_t\mathbf x_1+c_t\mathbf w$，其中 $c_t$ 在两端为零，具有常微分方程或一族随机微分方程能够生成的边缘分布（:numref:`sec_mdl-flow-matching-transport` 的练习 :exref:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`）。

### 直线耦合与最优耦合（Straight Couplings and Optimal Couplings）

Reflow 保持不变的配对具有互不相交的直线路径，而在多于一维时它不必是最优的。:numref:`sec_mdl-ot-connection` 的例子把一团高斯云的每个点与它的四分之一转配对。这些线段从不相交，它们的代价是 $4$，而 $W_2^2=0$。那个配对有而最优配对没有的，是旋转。最优流的速度场（velocity field）是一个梯度 :cite:`Benamou.Brenier.2000`，而绕原点转动一团云的场不是。

:citet:`Liu.2022` 因此把速度场限制为梯度 $\nabla\phi_t$，并论证这种受限 Reflow 保持不变的配对就是最优配对。这一陈述需要的比它假定的更多。:citet:`Hertrich.Chambolle.Delon.2025` 在运输中的云于每一时刻覆盖全空间时证明了它，并给出云由分离的块组成的反例。因此这一限制并没有解决 :numref:`sec_mdl-ot-connection` 留下的问题：怎样只靠训练找到最优配对。

## 一般动力学与生成流资源（General Dynamics and Generative Flow Resources）

打开下面的参考文献之前有一条警告：MIT 讲义与课程、Flow Matching Guide，以及两篇流匹配论文，把时间从 $0$ 处的噪声跑到 $1$ 处的数据，而本章把时间反过来跑（:numref:`fig_mdl-dyn-time-conventions`）。

**书籍与讲义**

- [Nonlinear Dynamics and Chaos — Steven Strogatz](https://www.stevenstrogatz.com/books/nonlinear-dynamics-and-chaos-with-applications-to-physics-biology-chemistry-and-engineering)：对流、不动点（fixed point）及其稳定性的几何入门，即 :numref:`sec_mdl-odes-solvers` 的材料。
- [On Neural Differential Equations — Patrick Kidger (2022)](https://arxiv.org/abs/2202.02435)：对神经常微分方程（neural ODE）、受控微分方程与随机微分方程的书篇幅处理，完整铺开 :numref:`sec_mdl-neural-odes-cnf` 的伴随机制，并就如何在 :numref:`sec_mdl-euler-runge-kutta` 的求解器中做选择给出建议。
- [Applied Stochastic Differential Equations — Särkkä & Solin](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf)：面向应用的 Itô 微积分、随机微分方程与 Fokker–Planck 方程处理，对应 :numref:`sec_mdl-sdes` 与 :numref:`sec_mdl-fokker-planck-probability-flow`；作者提供完整 PDF。
- [Stochastic Differential Equations: An Introduction with Applications — Bernt Øksendal](https://link.springer.com/book/10.1007/978-3-642-14394-6)：布朗运动（Brownian motion）、Itô 积分与存在性理论的严格参考，支撑 :numref:`sec_mdl-sdes`。
- [Numerical Solution of Stochastic Differential Equations — Kloeden & Platen](https://link.springer.com/book/10.1007/978-3-662-12616-5)：关于 Euler–Maruyama、Milstein 与更高阶格式及其强阶与弱阶的参考，对应 :numref:`sec_mdl-sdes` 的模拟部分。
- [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes) — Holderrieth & Erives](https://diffusion.csail.mit.edu/docs/lecture-notes.pdf)：从随机微分方程与连续性方程推导扩散与流匹配的自足讲义，是 :numref:`sec_mdl-score-matching-diffusion-flow` 与 :numref:`sec_mdl-flow-matching-transport` 的同伴。

**课程与教程**

- [MIT 6.S184: Generative AI with Stochastic Differential Equations](https://diffusion.csail.mit.edu/)：从第一原理建造扩散模型的讲座、幻灯片与实验，沿 :numref:`sec_mdl-fokker-planck-probability-flow` 到 :numref:`sec_mdl-flow-matching-transport` 的路线；开放许可。
- [Understanding Diffusion Models: A Unified Perspective — Calvin Luo (2022)](https://arxiv.org/abs/2208.11970)：并排推导扩散的变分观点与基于得分的观点，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。
- [Flow Matching Guide and Code — Lipman et al. (2024)](https://arxiv.org/abs/2412.06264)：关于流匹配的详细参考，对应 :numref:`sec_mdl-flow-matching-transport`，并配有 [`facebookresearch/flow_matching`](https://github.com/facebookresearch/flow_matching) PyTorch 库。

**奠基论文**

- [Neural Ordinary Differential Equations — Chen et al. (NeurIPS 2018)](https://arxiv.org/abs/1806.07366)：把网络的动力学参数化为常微分方程，并用伴随方法训练，如 :numref:`sec_mdl-neural-odes-cnf`。
- [Generative Modeling by Estimating Gradients of the Data Distribution — Song & Ermon (NeurIPS 2019)](https://arxiv.org/abs/1907.05600)：用去噪得分匹配与退火 Langevin 采样（annealed Langevin sampling）做基于得分的生成，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。
- [Denoising Diffusion Probabilistic Models — Ho, Jain & Abbeel (NeurIPS 2020)](https://arxiv.org/abs/2006.11239)：:numref:`sec_mdl-score-matching-diffusion-flow` 读作离散化随机微分方程的离散时间 DDPM 表述。
- [Score-Based Generative Modeling through SDEs — Song et al. (ICLR 2021)](https://arxiv.org/abs/2011.13456)：把得分匹配与扩散统一为正向与逆向随机微分方程，并引入 :numref:`sec_mdl-fokker-planck-probability-flow` 的概率流常微分方程。
- [Denoising Diffusion Implicit Models — Song, Meng & Ermon (ICLR 2021)](https://arxiv.org/abs/2010.02502)：:numref:`sec_mdl-score-matching-diffusion-flow` 的确定性采样器，以更少步数复用训练好的 DDPM。
- [Flow Matching for Generative Modeling — Lipman et al. (ICLR 2023)](https://arxiv.org/abs/2210.02747)：通过对条件向量场（vector field）回归来无模拟地训练连续流，即 :numref:`sec_mdl-flow-matching-transport` 的方法。
- [Flow Straight and Fast: Rectified Flow — Liu, Gong & Liu (ICLR 2023)](https://arxiv.org/abs/2209.03003)：用于少步采样的直线插值路径与 Reflow，对应 :numref:`sec_mdl-flow-matching-transport`。

**博客与可视化讲解**

- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/)：作者本人把得分匹配、Langevin 动力学与 :numref:`sec_mdl-score-matching-diffusion-flow` 的随机微分方程图景连起来的讲解，带图。
- [What are Diffusion Models? — Lilian Weng](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)：从 DDPM 经得分随机微分方程到引导（guidance）的扩散综述，更新至 2024，对应 :numref:`sec_mdl-score-matching-diffusion-flow`。
- [Perspectives on Diffusion — Sander Dieleman](https://sander.ai/2023/07/20/perspectives.html)：表明扩散模型同时是去噪器、得分估计器、逆向随机微分方程求解器与流，即 :numref:`sec_mdl-score-velocity-dictionary` 的词典。
- [The Annotated Diffusion Model — Hugging Face](https://huggingface.co/blog/annotated-diffusion)：DDPM 的逐行 PyTorch 实现，把 :numref:`sec_mdl-score-matching-diffusion-flow` 的数学接到可运行代码。

[Discussions](https://d2l.discourse.group/t/36870)
