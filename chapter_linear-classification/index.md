# 线性分类（Linear Classification）
:label:`chap_classification`

在 :numref:`chap_regression` 中，我们的目标是预测连续的量，例如一套房屋的售价。许多任务要的却是离散的类别（class）：在线商品目录里的一张照片画的是衬衫、外套或凉鞋，绝不会是任何东西的「5.5」。若只是把类别编号为 1 到 10，再套用线性回归（linear regression），就会严重失败，因为这样做强加了一种任意的顺序，仿佛套头衫正好落在裤子与连衣裙的正中间，而模型（model）也无从表达经过校准（calibration）的不确定性（「最可能是衬衫，也可能是套头衫」）。

好在，回归训练（training）的几乎整套机制——小批量（minibatch）数据加载器（data loader）、向量化（vectorized）的前向传播（forward pass）、自动微分（automatic differentiation），以及小批量随机梯度下降（stochastic gradient descent, SGD）——都可以直接用于*分类*。改变的只有三个成分：用*独热*（one-hot）向量（vector）表示无序类别；为每个类别计算一个线性得分（*logit*），再经由 *softmax* 函数把它们归一化成概率分布（probability distribution）；并把平方误差（squared error）替换为*交叉熵损失*（cross-entropy loss）（它由类别标签（label）模型下的最大似然（maximum likelihood）导出，正如平方误差来自高斯（Gaussian）噪声（noise））。本书中几乎每一个神经分类器（classifier），直至大语言模型（language model），都以这一 softmax 层（layer）结束，并在该损失下训练。

我们首先建立 softmax 回归（softmax regression）与交叉熵损失，推导其残差（residual）梯度（gradient）$\hat{\mathbf{y}} - \mathbf{y}$，并把它与 Shannon 的信息论（information theory）联系起来（:numref:`sec_softmax`）。接着，我们构建一条可复用的 `FashionMNIST` 图像流水线（pipeline）（:numref:`sec_fashion_mnist`），既从零开始（from scratch）、也以简洁方式实现 softmax 回归（:numref:`sec_softmax_scratch`），用混淆矩阵（confusion matrix）和学到的 $28 \times 28$ 模板诊断错误，同时用融合（fused）的对数求和指数（log-sum-exp）损失消除浮点（floating-point）上溢（overflow）与下溢（underflow）。

分类与回归截然分道之处，在于*评估*（evaluation）与*部署*（deployment），二者构成本章的后半部分。只要正例（positive example）稀少，或不同错误的代价并不相等，原始准确率（accuracy）就会误导，因而引出精确率（precision）、召回率（recall）、代价敏感阈值（cost-sensitive threshold）以及校准诊断（:numref:`sec_classification`）。即便类别彼此平衡，有限的测试集（test set）仍带有统计误差棒（error bar），反复使用会使其不断削弱；由此我们讨论 Hoeffding 界（Hoeffding bound）、自适应过拟合（adaptive overfitting）以及 Vapnik--Chervonenkis（VC）理论（:numref:`chap_classification_generalization`）。最后，:numref:`sec_environment-and-distribution-shift` 追问部署数据偏离训练分布时会发生什么，并发展出按重要性权重（importance weight）加权的协变量偏移（covariate shift）校正（correction）、基于混淆矩阵的标签偏移（label shift）估计（estimation），以及对失控反馈回路（feedback loop）的防御。

```toc
:maxdepth: 2

softmax-regression
image-classification-dataset
softmax-regression-scratch
classification
generalization-classification
environment-and-distribution-shift
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3]{.kicker}

用于分类的线性神经网络（neural network）：从 logit 到可信的决策<br>**独热标签 · softmax · 交叉熵 · Fashion-MNIST · 校准 · 泛化（generalization） · 分布偏移（distribution shift）**
:::
:::

::: {.slide title="分类为何需要自己的损失与诊断（Why Classification Needs Its Own Loss and Diagnostics）"}
[核心挑战]{.kicker}

::: {.cols .vc}
::: {.col}
预测一个无序的离散类别（$y \in \{1, \ldots, q\}$），与连续回归的差别体现在三个根本方面：

- **任意的整数编码会扭曲几何（geometry）：** 在平方损失下把十件服装编号为 $1$ 到 $10$，对 T 恤（$1$）$\to$ 靴子（$10$）的惩罚是 $81\times$，大于 T 恤（$1$）$\to$ 裤子（$2$）。
- **原始准确率掩盖不对称的失败：** 在疾病患病率（prevalence）为 $1\%$ 时，总是预测*健康*，准确率可达 $99\%$，却检出 $0\%$ 的患者。
- **测试集只为其自身的分布担保：** 线性模型在源域（domain）上的准确率为 $85\%$，到了部署时的分布偏移下可能跌到 $\sim 50\%$。
:::

::: {.col .fig .big}
@fig:ch03-cls-why-classification
:::
:::
:::

::: {.slide title="从回归到分类：改变了什么（From Regression to Classification: What Changes）"}
[建模配方]{.kicker}

::: {.cols .vc}
::: {.col}
我们的回归训练流水线——小批量加载器、向量化的通用矩阵乘（general matrix multiply, GEMM）、自动微分与 SGD——只需三处有针对性的升级即可沿用：

- **独热目标与多 logit 输出头（output head）：** 把标量（scalar）$y \in \mathbb{R}$ 和 $\hat{y}$ 换成独热的 $\mathbf{y} \in \{0, 1\}^q$，以及 $q$ 个仿射（affine）logit $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$，并经由 $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ 归一化。
- **交叉熵似然损失：** 用类别上的负对数似然（negative log-likelihood）$l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ 取代高斯平方误差。
- **残差梯度的形式相同：** logit 的梯度简化为 $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$（预测（prediction）减去目标（target））。
:::

::: {.col .fig .big}
@fig:ch03-cls-reg-vs-cls
:::
:::
:::

::: {.slide title="第 §{num:chap_classification} 章的架构与路线图（Architecture and Roadmap of Chapter §{num:chap_classification}）"}
[本章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
六节内容从数学表述和基准（benchmark）数据依次推进到实现、决策指标、统计保证以及部署时的稳健性（robustness）：

- **模型与流水线（§{sec_softmax}–§{sec_softmax_scratch}）：** softmax 概率、交叉熵损失、Fashion-MNIST 的 `DataModule`（$60\text{k} + 10\text{k}$ 件服装）、`Classifier` 基类（base class）、$10\times 10$ 的混淆矩阵，以及融合的 LogSumExp 损失。
- **决策、界与偏移（§{sec_classification}–§{sec_environment-and-distribution-shift}）：** 精确率/召回率、Bayes 代价阈值、期望校准误差（expected calibration error, ECE）、测试集误差棒（$\le 0.5/\sqrt{n}$）、自适应过拟合、VC 维（VC dimension），以及协变量偏移与标签偏移的校正。
:::

::: {.col .fig .big}
@fig:ch03-cls-roadmap
:::
:::
:::

::: {.slide title="贯穿每一节的具体运行基准（Concrete Running Benchmarks Across Every Section）"}
[实证锚点]{.kicker}

::: {.cols .vc}
::: {.col}
本章的每一个概念都锚定在具体的数字和可复现的实验上：

- **核心模型（§{sec_softmax}–§{sec_softmax_scratch}）：** $2\times 2$ 的玩具 logit $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$（$0.37\text{ nats}$）；含 $7{,}850$ 个参数（parameter）的 Fashion-MNIST 分类器达到 $\sim 83\%$ 的验证（validation）准确率，历时 $10$ 轮（epoch）。
- **审计与偏移（§{sec_classification}–§{sec_environment-and-distribution-shift}）：** 患病率为 $1\%$ 的筛查（召回率 $90\%$ $\to 15.4\%$ 精确率，$\tau^* \approx 1\%$，代价为 $100:1$）；正态近似（normal approximation）为 $\pm 0.7\%$，Hoeffding 半径为 $\pm 1.4\%$（$n=10\text{k}$）；重要性加权（$\sim 55\% \to 95\%$），以及借助 $\mathbf{C}^{-1}\boldsymbol{\mu}$ 恢复标签偏移。
:::

::: {.col .fig .big}
@fig:ch03-cls-benchmarks
:::
:::
:::

::: {.slide title="概念检查与本章学习指南（Concept Check & Chapter Study Guide）"}
[自我评估]{.kicker}

在深入 §{sec_softmax} 之前，先用三个引出本章的基础问题检验你的直觉：

1. **输出个数：** 为什么在 $28 \times 28$ 的图像上，一个 10 类线性分类器需要 $7{,}850$ 个参数，而不是线性回归所用的 $785$ 个？
2. **数值范围：** 在单精度（single-precision）浮点（`float32`）下，为什么计算 $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ 会返回 `NaN`，尽管该比值在数学上等于 $1$？
3. **评估的分辨力：** 若两个模型相差 $0.3$ 个百分点，测试集有 $10{,}000$ 张图像、准确率约为 $83\%$，这一差距在统计上能否与抽样噪声（sampling noise）区分开？

::: {.d2l-note .fragment .fade-up}
**答案：** **（1）** $q = 10$ 个类别各自需要一条 $784$ 像素的权重（weight）向量 $\mathbf{w}_j$ 和偏置（bias）$b_j$，以便为类别 $j$ 相对其余各类打分（$784 \times 10 + 10 = 7{,}850$）。**（2）** `float32` 大约在 $\exp(88.7) \approx 3.4 \times 10^{38}$ 处上溢为 `inf`，使该比值变成 $\infty / \infty = \texttt{NaN}$；先减去 $\max_k o_k = 1000$，即可令所有指数 $\le 0$。**（3）** 不能：在 $\epsilon = 0.17$ 且 $n = 10{,}000$ 时，单个模型的标准误（standard error）为 $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ 个百分点（$95\%$ 半径 $\pm 0.74$ 个百分点）。
:::
:::
