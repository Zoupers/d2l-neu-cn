# 概率与统计学习（Probability and Statistical Learning）
:label:`chap_mdl-probability-statistics`

贯穿正文，我们用平方误差（squared error）训练回归模型（regression model），用交叉熵（cross-entropy）训练分类器（classifier）（:numref:`sec_linear_regression`，:numref:`sec_softmax`），在有限的测试集（test set）上报告准确率（accuracy），并通过比较验证分数（validation score）来挑选模型（:numref:`sec_generalization_basics`）。这些步骤中的每一步，都是从一份有限样本作出推断。设想一枚硬币在 $13$ 次抛掷中有 $9$ 次正面朝上：它的经验偏差（empirical bias）是 $9/13 \approx 0.69$，然而一枚公平硬币出现至少九次正面的概率大于八分之一。测试准确率就是同一枚硬币，对每个测试样本各抛一次；本章展开的数学，说明有限样本何时支持可靠的结论，何时又会误导我们。

理清样本不确定性，依靠四个彼此不同的想法：一份描述结果如何变化的*分布*（distribution）；一个把样本映射成一个数的*估计量*（estimator），它在假想样本上的散布，不同于以眼前这一份样本为条件的*后验*（posterior）；以及一条*泛化界*（generalization bound），它证明有限样本上的低误差何时保证新数据上的低误差。

我们按顺序处理这四个想法。首先，我们建立连续密度（density）（:numref:`sec_mdl-random_variables`）、联合分布（joint distribution）与雅可比变换（Jacobian transformation）（:numref:`sec_mdl-joint-distributions`）、标准的具名分布（:numref:`sec_mdl-distributions`），以及它们在指数族（exponential family）中的统一（:numref:`sec_mdl-exponential-family`）；后者解释了为什么线性回归（linear regression）、逻辑回归（logistic regression）与 softmax 回归（softmax regression）共享同一个梯度（gradient）“预测减去观测”。接着，:numref:`sec_mdl-statistics` 展开误差条（error bar）、假设检验（hypothesis test）、置信区间（confidence interval）与自助法（bootstrap），而 :numref:`sec_mdl-maximum_likelihood` 从最大似然（maximum likelihood）推出我们的训练损失（loss），并把参数方差（variance）与费舍尔曲率（Fisher curvature）联系起来。隐藏变量（hidden variable）引出证据下界（evidence lower bound, ELBO）与期望最大化（expectation--maximization, EM）（:numref:`sec_mdl-latent-em-elbo`）；随后，当后验没有闭式（closed form）时，我们转向拉普拉斯（Laplace）、蒙特卡洛（Monte Carlo）、马尔可夫链蒙特卡洛（Markov chain Monte Carlo）与变分近似（variational approximation）（:numref:`sec_mdl-bayesian-computation`）。最后，:numref:`sec_mdl-concentration-generalization` 证明有限样本的尾界（tail bound）与高维球壳集中（shell concentration），:numref:`sec_mdl-generalization-bounds` 把它们推广到选择之后的一致收敛（uniform convergence）（:numref:`chap_classification_generalization`），而 :numref:`sec_mdl-naive_bayes` 把分布、平滑（smoothing）与校准（calibration）用到图像分类（image classification）上。

熟悉 :numref:`sec_prob` 的读者可以略读开头的矩代数（moment algebra），而 :numref:`sec_mdl-bayesian-computation` 与 :numref:`sec_mdl-naive_bayes` 在第一遍可以跳过，不会打断后面的依赖。完整的熵（entropy）与散度（divergence）理论在 :numref:`chap_mdl-information-theory` 继续；测度论（measure theory）、时间序列（time series）与非参数（nonparametric）推广则在 :numref:`sec_mdl-probability-statistics-further-reading` 综述。

```toc
:maxdepth: 2

mdl-random-variables
mdl-joint-distributions
mdl-distributions
mdl-exponential-family
mdl-statistics
mdl-maximum-likelihood
mdl-latent-em-elbo
mdl-bayesian-computation
mdl-concentration-generalization
mdl-generalization-bounds
mdl-naive-bayes
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36]{.kicker}

概率与统计学习：不确定性下推断的基础（Probability and Statistical Learning: Foundations of Inference Under Uncertainty）<br>**密度与雅可比矩阵（Jacobian） · 指数族 · 估计与检验 · 最大似然与证据下界 · 贝叶斯计算（Bayesian computation） · 集中与泛化**
:::
:::

::: {.slide title="为什么深度学习需要统计学基础（Why Deep Learning Needs Statistical Foundations）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **贯穿全章的硬币（$13$ 次抛掷中 $9$ 次正面）：** $\hat{\theta} = 9/13 \approx 0.692$，然而一枚公平硬币（$\theta = 0.5$）出现 $\ge 9$ 次正面的时间占 $13.3\%$——正如有限留出集上的测试准确率。
- **正向推理与反向推理：** *概率*（probability）（§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}）把已知模型映射到结果频率；*统计学*（statistics）（§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}）把有限数据反向映射到估计、误差条与后验。
- **选择之后的保证（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-generalization-bounds}）：** 在多次验证运行中挑出最好的模型，是伪装起来的多重检验（multiple testing），需要一致收敛界。
:::

::: {.col .fig .big}
@fig:ch36-prob-coin-thread
:::
:::
:::

::: {.slide title="概率学习的四根支柱（Four Pillars of Probabilistic Learning）"}
[本章结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 分布与统一形式（§{sec_mdl-random_variables}–§{num:sec_mdl-exponential-family}）：** 密度、雅可比矩阵、具名分布，以及指数族 $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$。
- **2. 估计、检验与似然（§{sec_mdl-statistics}–§{num:sec_mdl-maximum_likelihood}）：** 偏差–方差权衡（bias–variance trade-off）、$p$ 值（$p$-value）、置信区间、作为 KL 投影的最大似然估计（maximum likelihood estimation, MLE），以及费舍尔信息（Fisher information）。
- **3. 潜变量模型与后验（§{sec_mdl-latent-em-elbo}–§{num:sec_mdl-bayesian-computation}）：** 边缘似然（marginal likelihood） $\log p(\mathbf{x})$、Jensen 不等式（Jensen's inequality）、证据下界、期望最大化、拉普拉斯近似、变分推断（variational inference, VI），以及马尔可夫链蒙特卡洛（Markov chain Monte Carlo, MCMC）。
- **4. 集中与泛化（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}）：** Chernoff/Hoeffding 界、高维球壳几何、Rademacher 复杂度（Rademacher complexity），以及朴素贝叶斯（Naive Bayes）。
:::

::: {.col .fig .big}
@fig:ch36-prob-four-pillars
:::
:::
:::

::: {.slide title="路线图：从分布到后验（Roadmap: Distributions to Posteriors）（§{sec_mdl-random_variables}–§{num:sec_mdl-bayesian-computation}）"}
[分节指南（第一部分）]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions}（连续微积分）：** $F'(x) = p(x)$、逆变换采样（inverse-transform sampling） $X = F^{-1}(U)$、Eve 定律（Eve's law），以及雅可比体积拉伸 $|\det J_g|^{-1}$。
- **§{sec_mdl-distributions}–§{num:sec_mdl-exponential-family}（目录与指数族）：** 从二项到泊松的极限与中心极限定理（central limit theorem, CLT）、Schur 高斯条件化、累积量导数 $\nabla A = \mathbb{E}[T]$，以及共轭更新（conjugate update）。
- **§{sec_mdl-statistics}–§{num:sec_mdl-bayesian-computation}（推断与潜变量）：** $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$、配对检验（paired test）、自助法、费舍尔曲率 $nI(\theta)$、经由证据下界的期望最大化，以及马尔可夫链蒙特卡洛/变分推断后验。
:::

::: {.col .fig .big}
@fig:ch36-prob-roadmap-p1
:::
:::
:::

::: {.slide title="路线图：保证与综合（Roadmap: Guarantees and Synthesis）（§{sec_mdl-concentration-generalization}–§{num:sec_mdl-naive_bayes}）"}
[分节指南（第二部分）]{.kicker}

::: {.cols .vc}
::: {.col}
- **§{sec_mdl-concentration-generalization} 集中不等式（Concentration Inequalities）：** 经由 Chernoff/Hoeffding，把切比雪夫（Chebyshev）的 $1/(n\varepsilon^2)$ 界升级为指数衰减 $\exp(-2n\varepsilon^2)$，并证明高维高斯为何集中在半径 $\sqrt{d}$ 的薄壳上。
- **§{sec_mdl-generalization-bounds} 泛化界（Generalization Bounds）：** 经由联合界（union bound）、Rademacher 复杂度与良性过拟合（benign overfitting），给模型搜索上最坏情形的泛化误差 $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ 定界。
- **§{sec_mdl-naive_bayes} 朴素贝叶斯分类器（Naive Bayes Classifier）：** 把类别分布/伯努利似然与拉普拉斯加一平滑（Laplace add-one smoothing）合成一个端到端的生成式图像分类器。
:::

::: {.col .fig .big}
@fig:ch36-prob-roadmap-p2
:::
:::
:::

::: {.slide title="如何阅读第 §{num:chap_mdl-probability-statistics} 章（How to Navigate Chapter §{num:chap_mdl-probability-statistics}）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **核心理论主干：** 按顺序阅读 **§{sec_mdl-random_variables}–§{num:sec_mdl-maximum_likelihood}**，看连续密度与指数族如何统一正文里的每一个监督损失与统计误差条。
- **快速通道：** 若你已经熟悉 §{sec_prob}（预备知识里的离散概率），略读 §{sec_mdl-random_variables}–§{num:sec_mdl-joint-distributions} 里的基本矩代数，把注意力放在逆变换采样、Eve 定律、雅可比行列式与高斯条件化上。
:::

::: {.col}
- **可拆开的进阶主题：** **§{sec_mdl-bayesian-computation}（贝叶斯计算）** 与 **§{sec_mdl-naive_bayes}（朴素贝叶斯）** 自成一体，第一遍可以跳过，不会打断后面的依赖。
- **与其他数学章的联系：** 线性代数的谱与正定性来自**第 §{num:chap_mdl-linear-algebra} 章**，多元雅可比矩阵与凸性来自**第 §{num:chap_mdl-calculus}–§{num:chap_mdl-optimization} 章**，完整的熵/KL 理论在**第 §{num:chap_mdl-information-theory} 章**继续。
:::
:::

::: {.d2l-note}
**接下来（§{sec_mdl-random_variables} 随机变量（Random Variables））：** 连续结果为何具有零点概率、密度与累积分布函数（cumulative distribution function）如何经由 $F'(x) = p(x)$ 相连，以及重尾（heavy tail）为何会破坏样本平均。
:::
:::
