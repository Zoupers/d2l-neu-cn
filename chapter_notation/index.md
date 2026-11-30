# 符号（Notation）
:label:`chap_notation`

清晰、一致的符号，使人更容易在全书范围内把数学想法对应到代码；这本书横跨线性代数（linear algebra）、微积分（calculus）、概率（probability）、优化（optimization）和现代神经网络（neural network）架构。全书遵守统一的排版层次：小写斜体字母（$x$）表示标量（scalar），粗体小写字母（$\mathbf{x}$）表示向量（vector），粗体大写字母（$\mathbf{X}$）表示矩阵（matrix），无衬线大写字母（$\mathsf{X}$）表示高阶张量（tensor），花体字母（$\mathcal{X}$）表示集合，大写斜体字母（$X$）表示随机变量（random variable）。

在下面的参照列表里，不定冠词 *“a”* 表示一般的排版约定（例如，“$x$：一个标量”表示小写斜体字母通常代表标量），而定冠词 *“the”* 表示该符号有特定的固定含义，例如“$\mathbb{R}$：实数集”。

由于字母表是有限的，少数标准字母在不同子领域里会承担不止一种含义。在每一种情况下，符号的句法形式和上下文都能把这些含义区分开：例如，sigmoid 函数（sigmoid function）$\sigma(\cdot)$ 在括号里接收自变量，标准差（standard deviation）$\sigma_X$ 用下标带上一个随机变量，奇异值（singular value）$\sigma_i(\mathbf{X})$ 带有下标并作用于一个矩阵，而扩散模型（diffusion model）的噪声调度（noise schedule）$\sigma_t$ 则以时间 $t$ 为下标。可能的歧义会在下文明确指出。引入较多领域专用词汇的各章，也会用一张专门的符号表来开篇，其中包括优化（:numref:`tab_mdl-opt-notation`）、信息论（information theory）（:numref:`tab_mdl-it-notation`）、动力学（dynamics）（:numref:`tab_mdl-dyn-notation`）、强化学习（reinforcement learning）（:numref:`tab_rl_notation`）、生成对抗网络（generative adversarial network）（:numref:`tab_gan_notation`）和扩散模型（:numref:`tab_diffusion-notation`）。本章最后几节概括若干进阶主题的核心符号。

## 数值对象（Numerical Objects）

* $x$：一个标量
* $\mathbf{x}$：一个向量（默认是列向量（column vector））
* $(x_1, \ldots, x_n)$：写成一行的列向量，其分量为 $x_1, \ldots, x_n$；矩阵的一行在行文中也这样写，例如“行 $(0, 1, 2)$ 与 $(3, 4, 5)$”
* $\mathbf{X}$：一个矩阵
* $\mathsf{X}$：轴数多于两个的张量
* $\mathbf{I}$：维数由上下文确定的单位矩阵（identity matrix），即主对角线（main diagonal）上为 $1$、其余各处为 $0$ 的方阵（square matrix）
* $\mathbf{0}$、$\mathbf{1}$：维数由上下文确定的全零向量与全一向量
* $x_i$：第 $i^\textrm{th}$ 个元素，属于向量 $\mathbf{x}$
* $x_{ij}$、$[\mathbf{X}]_{i,j}$：矩阵 $\mathbf{X}$ 位于第 $i$ 行、第 $j$ 列的元素

## 集合论（Set Theory）

* $\mathcal{X}$：一个集合
* $\mathbb{R}$：实数集
* $\mathbb{R}^n$：$n$ 维实向量的集合
* $\mathbb{R}^{a\times b}$：有 $a$ 行、$b$ 列的实矩阵的集合
* $|\mathcal{X}|$：集合 $\mathcal{X}$ 的基数（cardinality），即元素个数
* $\mathcal{A}\cup\mathcal{B}$：集合 $\mathcal{A}$ 与 $\mathcal{B}$ 的并集（union）
* $\mathcal{A}\cap\mathcal{B}$：集合 $\mathcal{A}$ 与 $\mathcal{B}$ 的交集（intersection）
* $\mathcal{A}\setminus\mathcal{B}$：差集（set difference），即属于 $\mathcal{A}$ 而不属于 $\mathcal{B}$ 的那些元素

## 函数与算子（Functions and Operators）

* $f(\cdot)$：一个函数
* $\log(\cdot)$：自然对数（natural logarithm），以 $e$ 为底
* $\log_2(\cdot)$：以 $2$ 为底的对数
* $\exp(\cdot)$：指数函数（exponential function）
* $\sigma(\cdot)$：逻辑斯谛 sigmoid 函数（logistic sigmoid function），$\sigma(x) = 1/(1 + e^{-x})$
* $\mathrm{softmax}(\mathbf{o})$：softmax 向量，其分量为 $\exp(o_i) / \sum_j \exp(o_j)$
* $\mathbf{1}(\cdot)$：指示函数（indicator function），当其布尔（Boolean）自变量为真时等于 $1$，否则等于 $0$（凭它带有自变量这一点，与全一向量 $\mathbf{1}$ 区分开）
* $\operatorname{argmax}_x f(x)$、$\operatorname{argmin}_x f(x)$：一个 $x$ 的取值，它使 $f(x)$ 最大或最小
* $\sum$：对一组元素求和
* $\prod$：对一组元素求积
* $O(\cdot)$：至多相差一个常数因子的渐近上界（asymptotic upper bound），例如运算代价为 $O(n^2)$
* $\propto$：正比于（proportional to）（两边相差一个与所关心的变量无关的常数因子）
* $\stackrel{\textrm{def}}{=}$：由左端符号的定义所给出的相等

## 线性代数（Linear Algebra）

* $(\cdot)^\top$：向量或矩阵的转置（transpose）
* $\mathbf{X}^{-1}$：方阵 $\mathbf{X}$ 的逆（inverse）
* $\mathbf{X}^{+}$：矩阵 $\mathbf{X}$ 的 Moore–Penrose 伪逆（Moore–Penrose pseudoinverse）
* $\langle \mathbf{x}, \mathbf{y} \rangle$：向量 $\mathbf{x}$ 与 $\mathbf{y}$ 的内积（inner product），也称点积（dot-product），亦可写作 $\mathbf{x}^\top \mathbf{y}$
* $\odot$：Hadamard 积（Hadamard product），即逐元素（elementwise）积
* $[\cdot, \cdot]$：向量或矩阵的拼接（concatenation）
* $\|\cdot\|_p$：$\ell_p$ 向量范数（norm）
* $\|\cdot\|$：欧几里得范数（Euclidean norm）（即 $\ell_2$ 范数）
* $\|\mathbf{X}\|_2$：矩阵 $\mathbf{X}$ 的谱范数（spectral norm），即算子范数（operator norm），等于它最大的奇异值
* $\|\mathbf{X}\|_F$：矩阵 $\mathbf{X}$ 的 Frobenius 范数（Frobenius norm），等于其元素的 $\ell_2$ 范数
* $\|\mathbf{X}\|_*$：矩阵 $\mathbf{X}$ 的核范数（nuclear norm），即迹范数（trace norm），等于其奇异值之和
* $\operatorname{diag}(\mathbf{x})$：以向量 $\mathbf{x}$ 的各分量为主对角线元素的对角矩阵（diagonal matrix）
* $\operatorname{rank}\mathbf{X}$、$\operatorname{tr}\mathbf{X}$、$\det\mathbf{X}$：矩阵 $\mathbf{X}$ 的秩（rank）、迹（trace）与行列式（determinant）
* $\lambda_i$、$\lambda_{\max}(\mathbf{X})$：方阵的一个特征值（eigenvalue），以及对称矩阵（symmetric matrix）$\mathbf{X}$ 的最大特征值
* $\sigma_i(\mathbf{X})$：第 $i^\textrm{th}$ 大的奇异值，属于矩阵 $\mathbf{X}$（不要与 sigmoid 函数 $\sigma(\cdot)$ 混淆）
* $\kappa(\mathbf{X})$：矩阵 $\mathbf{X}$ 的条件数（condition number），等于其最大奇异值与最小非零奇异值之比
* $\rho(\mathbf{X})$：方阵 $\mathbf{X}$ 的谱半径（spectral radius），等于其各特征值的绝对值（模（modulus））中的最大者（不要与下文的相关系数（correlation coefficient）$\rho(X, Y)$ 混淆）
* $\mathbf{X}\succeq 0$、$\mathbf{X}\succ 0$：对称矩阵 $\mathbf{X}$ 是半正定（positive semidefinite）的（$\mathbf{X}\succeq 0$）或正定（positive definite）的（$\mathbf{X}\succ 0$）

## 微积分（Calculus）

* $\frac{dy}{dx}$、$f'(x)$：$y$ 对 $x$ 的导数（derivative），以及 $f$ 在 $x$ 处求得的导数
* $\frac{\partial y}{\partial x}$：$y$ 对 $x$ 的偏导数（partial derivative）
* $\nabla_{\mathbf{x}} y$：标量 $y$ 关于向量 $\mathbf{x}$ 的梯度（gradient）
* $\mathbf{J}$、$\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$：向量值函数（vector-valued function）$\mathbf{f}$ 关于 $\mathbf{x}$ 的雅可比矩阵（Jacobian matrix）
* $\nabla^2 f$：$f$ 的黑塞矩阵（Hessian matrix），由它的二阶偏导数组成
* $\nabla \cdot \mathbf{f}$、$\Delta f$：向量场（vector field）$\mathbf{f}$ 的散度（divergence），以及标量函数 $f$ 的拉普拉斯算子（Laplacian）
* $\int_a^b f(x) \,dx$：$f$ 从 $a$ 到 $b$ 对 $x$ 的定积分（definite integral）
* $\int f(x) \,dx$：$f$ 对 $x$ 的不定积分（indefinite integral）（即原函数（antiderivative））

## 概率与信息论（Probability and Information Theory）

* $X$：一个随机变量
* $P$：一个概率分布（probability distribution）
* $X \sim P$：随机变量 $X$ 服从分布 $P$
* $P(X=x)$：赋予“随机变量 $X$ 取值 $x$”这一事件的概率
* $P(X \mid Y)$：$X$ 在给定 $Y$ 时的条件概率分布（conditional probability distribution）
* $p(\cdot)$：与分布 $P$ 相联系的概率密度函数（probability density function, PDF）或概率质量函数（probability mass function, PMF）
* $\mathbb{E}[X]$：随机变量 $X$ 的期望（expectation）
* $\mathbb{E}_{x \sim P}[f(x)]$：$f(x)$ 的期望，其中 $x$ 抽自分布 $P$
* $X \perp Y$：随机变量 $X$ 与 $Y$ 统计独立（statistically independent）
* $X \perp Y \mid Z$：随机变量 $X$ 与 $Y$ 在给定 $Z$ 时条件独立（conditionally independent）
* $\sigma$、$\sigma_X$：一般意义上的标准差，以及特指随机变量 $X$ 的标准差
* $\textrm{Var}(X)$：随机变量 $X$ 的方差（variance），等于 $\sigma^2_X$
* $\textrm{Cov}(X, Y)$：随机变量 $X$ 与 $Y$ 的协方差（covariance）
* $\boldsymbol{\Sigma}$：一个协方差矩阵
* $\rho(X, Y)$：$X$ 与 $Y$ 的皮尔逊（Pearson）相关系数，等于 $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$
* $\mathcal{N}(\mu, \sigma^2)$：均值（mean）为 $\mu$、方差为 $\sigma^2$ 的一元高斯（正态）分布（univariate Gaussian (normal) distribution）；$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 表示它的多元（multivariate）形式
* $H(X)$、$h(X)$：离散随机变量 $X$ 的香农熵（Shannon entropy），以及连续随机变量 $X$ 的微分熵（differential entropy）
* $I(X; Y)$：随机变量 $X$ 与 $Y$ 之间的互信息（mutual information）
* $D_{\textrm{KL}}(P\|Q)$：从分布 $P$ 到分布 $Q$ 的 Kullback–Leibler 散度（Kullback–Leibler divergence, KL），即相对熵（relative entropy）

## 数据、模型与训练（Data, Models, and Training）

* $n$：数据集（dataset）中的样本个数
* $d$：输入特征（feature）的个数（一个样本的维数）
* $\mathbf{x}^{(i)}$、$y^{(i)}$：第 $i^\textrm{th}$ 个样本的特征向量与目标标签（label）
* $\mathcal{D}$：一个数据集，例如 $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$
* $\mathbf{X} \in \mathbb{R}^{n \times d}$：设计矩阵（design matrix）或小批量（minibatch）矩阵，每行一个样本
* $\mathcal{B}$：由样本组成的一个小批量，大小为 $|\mathcal{B}|$
* $\hat{y}$：模型（model）对目标 $y$ 的预测
* $\mathbf{w}$、$b$：线性模型的权重（weight）向量与标量偏置（bias）
* $\mathbf{W}^{(\ell)}$、$\mathbf{b}^{(\ell)}$：第 $\ell$ 层（layer）的权重矩阵与偏置向量，例如 $\mathbf{W}^{(1)}$
* $\theta$、$\boldsymbol{\theta}$：模型的参数（parameter）（汇成单个向量时写成粗体 $\boldsymbol{\theta}$）
* $l$、$\ell$：逐样本的损失函数（loss function）
* $L$：在数据集或小批量上取平均得到的经验损失（empirical loss）
* $\eta$：基于梯度的优化器（optimizer）的学习率（learning rate）（即步长（step size））
* $\lambda$：$\ell_2$ 权重衰减（weight decay）惩罚 $\frac{\lambda}{2}\|\mathbf{w}\|^2$ 的正则化（regularization）强度
* $t$、$T$：离散或连续的时间步（time step）$t$，以及序列（sequence）的总长度 $T$
* $\mathbf{x}_t$、$\mathbf{h}_t$：时间步 $t$ 的输入与隐藏状态（hidden state）

## 注意力与 Transformer（Attention and Transformers）

这些符号在 :numref:`chap_attention` 中引入，并在 :numref:`chap_transformers` 以及建立在它之上的各章中一直使用。

* $\mathbf{q}$、$\mathbf{k}_i$、$\mathbf{v}_i$：一个查询（query）向量，以及条目 $i$ 的键（key）向量与值（value）向量（:numref:`sec_queries-keys-values`）
* $a(\mathbf{q}, \mathbf{k})$：一个注意力（attention）打分函数，例如缩放点积注意力（scaled dot-product attention）所用的 $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$
* $\alpha(\mathbf{q}, \mathbf{k}_i)$：分配给键 $i$ 的注意力权重（attention weight），是把 softmax 函数用到全部键的得分（score）上而得到的
* $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$：$n$ 个查询、$m$ 个键和 $m$ 个值按行堆叠而成的矩阵（每行一个）；缩放点积注意力把它们映射为 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$（:numref:`sec_attention-scoring-functions`）
* $d$、$d_v$：查询与键的维度（宽度）$d$，以及值的维度 $d_v$
* $H$、$d_h$：注意力头（attention head）的个数，以及每个头的维度，$d_h = d/H$（:numref:`sec_multihead-attention`）

## 状态空间模型（State Space Models）

这些符号在 :numref:`chap_modern_rnn` 中引入。

* $\mathbf{A}$、$\mathbf{B}$、$\mathbf{C}$、$D$：状态空间模型（state space model）的状态转移矩阵（state transition matrix）、输入投影（input projection）、输出读出（output readout），以及直通（跳跃）项（feedthrough (skip) term）（:numref:`subsec_state-space`）
* $N$：每个通道（channel）的潜在状态（latent state）维数
* $\lambda_n$：对角状态矩阵的第 $n^\textrm{th}$ 个对角元，即速率（rate），其对应的状态分量每一步按因子 $e^{\Delta \lambda_n}$ 衰减
* $\Delta$、$\Delta_t$：离散化步长（discretization step size）（:numref:`subsec_zoh`），以及它在 Mamba 里依赖于输入的（选择性（selective））对应量（:numref:`sec_mamba`）
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$：一个取矩阵值的循环状态（recurrent state），经外积（outer product）$\mathbf{v}_t \mathbf{k}_t^\top$ 更新，并用查询 $\mathbf{q}_t$ 来读取（:numref:`sec_matrix-state`）；这里键的维度写成 $d_k$，与值的维度 $d_v$ 并列
* $\beta_t$：delta 更新规则（delta update rule）的写入强度（write strength）（即学习率）（:numref:`sec_deltanet`）

## 强化学习（Reinforcement Learning）

这些符号通用于 :numref:`chap_reinforcement_learning` 和 :numref:`chap_deep_rl`；:numref:`tab_rl_notation` 给出完整清单，并注明每个符号是在哪一节定义的。

* $\mathcal{S}$、$\mathcal{A}$：状态空间（state space）与动作空间（action space）
* $s_t$、$a_t$、$r_t$：时间步 $t$ 的状态、动作，以及标量奖励（reward）
* $P(s' \mid s, a)$：马尔可夫转移核（Markov transition kernel），给出转移到状态 $s'$ 的概率，起点为状态 $s$，动作为 $a$
* $r(s, a)$：采取动作 $a$、处于状态 $s$ 时所得到的期望即时奖励（immediate reward）
* $\gamma$：折扣因子（discount factor），$\gamma \in [0, 1)$
* $\tau$、$R(\tau)$：一条轨迹（trajectory）$(s_0, a_0, r_0, s_1, \ldots)$，以及它的折扣回报（discounted return）$R(\tau) = \sum_t \gamma^t r_t$
* $\pi(a \mid s)$：随机策略（stochastic policy），给出选择动作 $a$、处于状态 $s$ 的概率；对于确定性策略（deterministic policy），$\pi(s)$ 表示被选中的那个动作
* $\pi_\theta$、$J(\theta)$：以参数 $\theta$ 参数化的策略，以及它的期望折扣回报
* $V^\pi(s)$、$Q^\pi(s, a)$：策略 $\pi$ 下的状态价值函数（state-value function）与动作价值函数（action-value function）（从状态 $s$ 出发的期望回报，以及在状态 $s$ 采取动作 $a$ 之后再出发的期望回报）
* $V^*$、$Q^*$：最优的状态价值函数与动作价值函数
* $A^\pi(s, a)$：优势函数（advantage function），$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$
* $\delta_t$：第 $t$ 步的时序差分误差（temporal-difference error, TD）
* $\epsilon$：$\epsilon$-贪心（epsilon-greedy）动作选择里的探索概率（exploration probability）

## 生成对抗网络（Generative Adversarial Networks）

这些符号属于 :numref:`chap_gans`；:numref:`tab_gan_notation` 列出每一个符号、定义该符号的那一节，以及文献中常见的其他记法。

* $p$、$q$、$m$：真实的数据密度（density）、生成器（generator）的模型密度，以及二者等权混合而成的 $m = \tfrac12(p + q)$
* $x \sim p$、$x' \sim q$：从数据分布中抽取的真实样本，以及从生成器抽取的合成（synthetic）样本
* $y$：样本的二元（binary）来源标签（真实数据取 $y = 1$，生成样本取 $y = 0$）
* $z$、$G$：潜在的噪声变量与生成器网络，其输出为 $x' = G(z)$
* $D$：评判器（critic）（或判别器（discriminator））给出的真实度（realness）logit，因而 $\sigma(D(x))$ 表示样本 $x$ 为真实样本的估计概率
* $V$：极小极大对数损失博弈（minimax log-loss game）的价值函数（value function）
* $\rho = p/q$、$\lambda = \log \rho$：似然比（likelihood ratio）（即密度比（density ratio））与对数密度比（log-density ratio）
* $\eta = p/(p + q)$：一个样本属于真实类的贝叶斯最优（Bayes-optimal）类别后验概率（posterior）（请注意，在 :numref:`chap_gans` 里，优化器的步长写成 $h$，而不是 $\eta$）
* $f$、$D_f$：一个散度函数，以及它所对应的 $f$-散度（f-divergence）
* $\Phi$、$d_{\mathrm{Rp}}$：配对（相对化）目标（pairing (relativistic) objective），以及它在最优评判器处的取值
* $\gamma$、$R_1$、$R_2$：梯度惩罚（gradient penalty）的权重，以及在真实数据上计算的零中心（zero-centered）梯度惩罚（$R_1$）和在生成样本上计算的零中心梯度惩罚（$R_2$）
* $c$：一个条件变量（conditioning variable），例如类别标签或文本提示（text prompt）

## 扩散模型（Diffusion Models）

这些符号属于 :numref:`chap_diffusion`，并与 :numref:`chap_mdl-dynamics` 的约定一致（:numref:`tab_mdl-dyn-notation`）。全书采用单一、统一的时间方向：干净数据位于 $t = 0$，纯噪声位于 $t = 1$，生成采样器从 $t = 1$ 反向积分到 $t = 0$。（请注意，有些流匹配（flow matching）论文把这个约定反过来；见 :numref:`sec_diffusion-gaussian-paths`。）该章把这些符号，连同论文用来表示它们的记法，汇总在 :numref:`tab_diffusion-notation`。

* $\mathbf{x}_0$、$\boldsymbol{\epsilon}$：一个干净的数据点，以及一个独立的标准高斯噪声向量，$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$：沿一条高斯概率路径（Gaussian probability path），时间 $t \in [0, 1]$ 处的含噪状态（noisy state）
* $\alpha_t$、$\sigma_t$：沿这条路径的信号（signal）系数与噪声调度系数（不同于学习率，也不同于数据的标准差）
* $\bar\alpha_t = \alpha_t^2$、$\beta(t)$：方差保持（variance-preserving）路径上信号系数的平方，以及它的速率（:numref:`sec_diffusion-gaussian-paths`）
* $k$、$T$、$\beta_k$：DDPM 链的一步、步数，以及第 $k$ 步加入的方差（:numref:`sec_diffusion-gaussian-paths`）
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$：对数信噪比（log signal-to-noise ratio, log-SNR），从 $+\infty$（干净数据，$t=0$）单调下降到 $-\infty$（纯噪声，$t=1$）
* $p_t$、$\nabla \log p_t$：$\mathbf{x}_t$ 在时间 $t$ 的边际密度（marginal density），以及它的得分函数
* $\hat{\mathbf{x}}_0$、$\hat{\boldsymbol{\epsilon}}$：去噪网络（denoising network）所预测的后验期望 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 与 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$
* $\mathbf{u}_t$、$\mathbf{u}_{\boldsymbol{\theta}}$、$\hat{\mathbf{u}}$：沿该路径输运样本的概率流速度场（probability-flow velocity field）；一个以 $\boldsymbol{\theta}$ 为参数、经训练（training）用来逼近这个速度场的神经网络；以及该网络所预测的速度
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$、$\bar\sigma = \sigma_t / \alpha_t$：在这组坐标里，每一条高斯路径都写成 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$，采样器也在此步进（:numref:`sec_diffusion-integration`）；这里的上划线表示除以 $\alpha_t$，而不是它在 $\bar\alpha_t = \alpha_t^2$ 里所表示的那个平方
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$：$\mathbf{v}$-预测（v-prediction）里的目标向量（:numref:`sec_diffusion-gaussian-paths`）
* $\tilde{\mathbf{u}}$：无分类器引导（classifier-free guidance）下的速度场（:numref:`subsec_diffusion-images-guided`）
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$、$\mathbf{u}_{\textrm{ref}}$：时间 $t$ 与 $s$ 之间的平均速度，以及少步蒸馏（few-step distillation）损失里用到的参考速度（reference velocity）（可以是教师模型（teacher model）的预测 $\hat{\mathbf{u}}$，也可以是条件速度（conditional velocity）$\boldsymbol{\epsilon} - \mathbf{x}_0$）（:numref:`sec_diffusion-few-step`）
* $c$、$\gamma$：条件信号（conditioning signal）与引导尺度（guidance scale）（:numref:`subsec_diffusion-images-guided`）

[讨论](https://d2l.discourse.group/t/25)
