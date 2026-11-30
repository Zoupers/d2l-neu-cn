# 预备知识（Preliminaries）
:label:`chap_preliminaries`

要为深入深度学习（deep learning）做好准备，你需要几项必不可少的基本功：（i）在内存中存储并操作多维数据的技术（:numref:`sec_ndarray`）；（ii）从原始文件读入并清洗表格数据的工具，这些数据往往带有缺失条目和类别（categorical）文本字段（:numref:`sec_pandas`）；（iii）熟练运用那些变换高维表示并度量其大小的线性代数（linear algebra）运算（:numref:`sec_linear-algebra`）；（iv）用微积分（calculus）判断应沿哪个方向调整每个参数（parameter），才能降低损失函数（loss function）（:numref:`sec_calculus`）；（v）自动微分（automatic differentiation），让框架（framework）替你在数百万个参数上处理链式法则（chain rule）（:numref:`sec_autograd`）；（vi）切实掌握概率（probability）与统计学（statistics），也就是我们在不确定性下推理、并把真实信号与抽样噪声区分开来的主要语言（:numref:`sec_prob`）。

深度学习在经典的线性代数、微积分和概率之上增加的是*规模*：我们把它们用到数百万乃至数十亿个变量上，手算完全不可行。做到这一点，靠的是此后每一章都视为理所当然的两根软件支柱：*张量（tensor）库*，在 CPU 与 GPU 上把编译好的运算并行地作用于整片数值数组；以及*自动微分*，机械地对任意数值程序求导。

本章是这些预备知识的一门快速、动手的速成课。如果你已经熟悉 NumPy、线性代数和多元微积分，可以略读熟悉的部分；不过我们仍建议阅读 :numref:`sec_autograd` 中的自动微分，以及 :numref:`sec_prob` 中的标准误（standard error）与统计估计（statistical estimation），因为后面的章节会不断地依赖这两者。若需要带有完整证明与推导的更深入理论根基，我们的*深度学习数学*（Mathematics for Deep Learning）附录完整地展开线性代数（:numref:`chap_mdl-linear-algebra`）、微积分（:numref:`chap_mdl-calculus`）以及概率与统计学（:numref:`chap_mdl-probability-statistics`）。

```toc
:maxdepth: 2

ndarray
pandas
linear-algebra
calculus
autograd
probability
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1]{.kicker}

深度学习的数学基础与软件支柱<br>**张量 · 数据预处理（data preprocessing） · 线性代数 · 微积分 · 自动微分 · 概率**
:::
:::

::: {.slide title="深度学习为何需要两根新的软件支柱（Why Deep Learning Needs Two New Software Pillars）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **规模压垮标量（scalar）代码：** 一个含 256 张图像的 Fashion-MNIST 批量（batch）拥有 $200{,}704$ 个像素；基础模型（foundation model）每一步更新 $10^9\text{--}10^{12}$ 个权重（weight）。
- **支柱 1——连续的张量计算核（kernel）：** 把数据装入未装箱的内存（RAM）/显存（VRAM）缓冲区，并在单指令多数据（SIMD）与 GPU 的并行通道上变换整个批量。
- **支柱 2——反向模式（reverse-mode）自动微分：** 记录执行的有向无环图（directed acyclic graph, DAG），从而在一次反向扫描中得到全部参数梯度（gradient）$\nabla_{\mathbf{w}} L$。
- **统计基础：** 给测试集（test set）的不确定性定界（$\sigma/\sqrt{n}$），并经由贝叶斯法则（Bayes' rule）更新信念。
:::

::: {.col .fig .big}
@fig:prelim-pillars
:::
:::
:::

::: {.slide title="一次完整机器学习迭代的构成（Anatomy of a Complete Machine Learning Iteration）"}
[学习循环]{.kicker}

::: {.cols .vc}
::: {.col}
- **从数据到张量：** 解析原始表格，在避免数据泄漏（data leakage）的前提下填补空缺，并把批量装入连续的 `float32` / `bfloat16` 缓冲区。
- **前向传播（forward pass）：** 经由批量矩阵乘积 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 把输入投影到类别 logit。
- **损失（loss）与反向扫描：** 计算标量损失 $L$，并向后传播向量–雅可比积（vector–Jacobian product），以计算 $\nabla_{\mathbf{W}} L$。
- **步进与统计评估：** 更新参数，并量化有限样本的误差棒（error bar）。
:::

::: {.col .fig .big}
@fig:prelim-ml-loop
:::
:::
:::

::: {.slide title="锚定各节的具体运行示例（Concrete Running Examples Anchoring Each Section）"}
[教学主线]{.kicker}

::: {.cols .vc}
::: {.col}
- **张量与线性代数（`images` 批量）：** Fashion-MNIST 小批量（minibatch）`(256, 1, 28, 28)` 被展平为 $\mathbf{X} \in \mathbb{R}^{256 \times 784}$，再乘以 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$。
- **数据预处理（`house_tiny.csv`）：** 10 套住宅，含缺失的房间数、类别型屋顶，以及 $500\times$ 的尺度差距。
- **微积分与自动微分（直线损失与控制流）：** 在 3 个点上拟合 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$，并穿过 Python 的控制流（control flow）求导。
- **概率（抛硬币与筛查）：** $1/\sqrt{n}$ 的置信带（confidence band），以及两阶段的贝叶斯医学诊断。
:::

::: {.col .fig .big}
@fig:prelim-running-example
:::
:::
:::

::: {.slide title="如何穿行于预备知识与数学附录（How to Navigate the Preliminaries and the Math Appendix）"}
[学习指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **动手的系统重点：** 每个概念都直接配有可执行的框架代码，涵盖形状、数据类型（dtype）、内存别名（memory aliasing）和梯度。
- **必读各节：** 即便你已经懂 NumPy 和微积分，也要学习**自动微分一节**的有向无环图语义（`detach`、原地操作（in-place）的风险），以及**概率一节**中有限样本的标准误。
- **深入的理论证明：** 跳转到**第 §{num:chap_mdl-linear-algebra}、§{num:chap_mdl-calculus} 与 §{num:chap_mdl-probability-statistics} 章（数学附录）**，阅读奇异值分解（singular value decomposition, SVD）、矩阵微积分（matrix calculus）恒等式，以及最大似然（maximum likelihood, MLE）的渐近理论。
:::

::: {.col .fig .big}
@fig:prelim-study-roadmap
:::
:::
:::
