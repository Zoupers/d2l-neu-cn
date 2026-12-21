# 朴素贝叶斯（Naive Bayes）
:label:`sec_mdl-naive_bayes`

在 :numref:`sec_softmax_concise` 中，我们通过对给定图像的标签（label）概率（probability）直接运行梯度下降（gradient descent），在 Fashion-MNIST 上训练了 softmax 回归（softmax regression）。这次拟合产生了 7,850 个参数（parameter）（每个像素与每个类别（class）各一个权重（weight），外加十个偏置（offset）），达到大约 83% 的准确率（accuracy），并通过了 :numref:`sec_classification` 的校准（calibration）检查。然而梯度下降并不是构建分类器（classifier）的唯一途径。我们也可以描述每个类别如何生成它的图像，捕捉一件典型外套或凉鞋的样子，再让贝叶斯法则（Bayes' rule）把这份描述反演成一次预测。这条替代路径效果如何，选择它我们又放弃了什么？

眼前的障碍是规模。描述外套长什么样，意味着要给每一张可能的图片分配一个概率。即便我们把每个像素简化成一位（着墨或空白），可能的 $28\times28$ 图片也远远多于可观测宇宙中的原子，而我们只有 60,000 张训练图像。*朴素贝叶斯*（naive Bayes）分类器用一条大胆的假设绕开这一障碍：一旦类别已知，各个特征（feature）彼此之间就不再提供任何信息。

这一想法可以追溯到 Maron 按所含词语给文档分类的早期工作 :cite:`Maron.1961`，并支撑了 1990 年代的垃圾邮件过滤器（spam filter） :cite:`Sahami.Dumais.Heckerman.ea.1998`。在独立性（independence）假设下，垃圾邮件过滤器只需知道每个词在垃圾邮件与普通邮件中各出现得多频繁，服装分类器也只需知道每个像素在每个类别里着墨得多频繁。训练化为计数，预测化为相乘。

朴素贝叶斯是最简单的*生成式*（generative）分类器，由每个类别如何产生其输入的模型（model）构成。它对数据做一遍扫描即可拟合，无需优化器（optimizer），并且通过丢掉相应因子，干净地处理缺失特征。它对图像的独立性假设显然为假，对大多数真实世界数据也一样；没有别的模型能如此清楚地说明，一条错误的独立性假设会对分类器的决策与概率做什么。

本节充当本章的案例研究。在 :numref:`sec_mdl-generalization-bounds` 的泛化（generalization）界之后，这里的数学较轻；价值在于把本章的工具汇到一个具体模型上。最大似然（maximum likelihood）拟合它的参数，一个 Beta 后验（posterior）对它们做平滑（smoothing），自助法（bootstrap）给它的准确率加上误差条（error bar），一次可靠性检查则检验它的概率。

下面的实现使用普通的 NumPy；深度学习（deep learning）框架（framework）只提供数据加载器（data loader）。

```{.python .input #naive-bayes-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #naive-bayes-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #naive-bayes-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #naive-bayes-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-naive-bayes-naive-bayes-1}
d2l.use_svg_display()
```

## 用于分类的贝叶斯法则（Bayes' Rule for Classification）

给定输入后，标签的概率有两条路径。本书前面我们直接学习了这份概率。这里我们走间接路径，经由一个关于输入的模型，看清它在完全一般的情形下为何难以处理，再用那条给分类器命名的假设使它变得可行。

### 生成式路径（The Generative Route）

分类器给输入 $\mathbf x$ 指派一个标签 $y\in\{1,\ldots,K\}$。
若我们知道真实后验 $p(y\mid\mathbf x)$（给定输入时每个标签的概率），则最常正确的决策规则（decision rule）只需挑出最可能的标签，

$$\hat y=\operatorname*{argmax}_y\,p(y\mid\mathbf x).$$

对 Fashion-MNIST，$K=10$。若 784 个像素各自记为着墨或空白，则 $\mathbf x$ 是 $2^{784}$ 种二值（binary）图案之一。因为
$784\log_{10}2=236.0$，这大约相当于 $10^{236}$ 张不同的图像。一张
$p(y\mid\mathbf x)$ 的查找表（lookup table）需要为每一种图案准备一行，而
60,000 张训练图像几乎把它们全部留空。

贝叶斯法则（:numref:`sec_mdl-joint-distributions`）把后验改写成
$p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$。由于分母
$p(\mathbf x)$ 不依赖于 $y$，它不能改变哪一个类别达到最大：

$$\hat y=\operatorname*{argmax}_y\,p(\mathbf x\mid y)\,p(y).$$

对每个类别，分类器把该图像在该类别下有多可能，乘以该类别总体上有多常见。我们把这个乘积
$p(\mathbf x\mid y)\,p(y)$ 称为*贝叶斯分子*（Bayes numerator）。把 $K$ 个
分子除以它们的和，就恢复 $p(\mathbf x)$，并取回完整后验。

这把分类分成两大族。*生成式分类器*（generative classifier）对每个类别的输入如何产生建模，把类条件分布（class-conditional distribution） $p(\mathbf x\mid y)$ 与先验（prior） $p(y)$ 结合起来，再
应用贝叶斯法则。*判别式分类器*（discriminative classifier）直接对 $p(y\mid\mathbf x)$
建模，从不描述输入本身如何生成；
softmax 回归（:numref:`sec_softmax`）是典型例子。

你或许会合理地反驳：贝叶斯法则并没有解决规模问题：$p(\mathbf x\mid y)$ 仍然是 $2^{784}$
种图案上的一个分布。这一反驳是对的，而概率的链式法则（chain rule of probability）指出
组合爆炸（combinatorial explosion）发生在何处。一次展开一个特征，

$$p(\mathbf x\mid y)=p(x_1\mid y)\,p(x_2\mid x_1,y)\cdots p(x_d\mid x_1,\ldots,x_{d-1},y).$$

每个因子都以先前全部特征的历史为条件，因此仅最后一个因子就需要一张覆盖 $2^{d-1}$ 种历史的表。下一
小节把这些历史全部丢掉。

### 朴素假设（The Naive Assumption）

要从一份现实的数据集（dataset）估计 $p(\mathbf x\mid y)$，我们需要少得多的
参数。朴素假设用白话说就是：一旦我们知道
服装类别，得知某一个像素着墨，并不能再告诉我们
关于任何其他像素的更多信息。用符号写，特征在*给定标签时条件独立*（conditionally
independent given the label），因此链式法则里的每一个因子都忘掉它的
历史：

$$p(\mathbf x\mid y) = \prod_{i=1}^d p(x_i\mid y).$$
:eqlabel:`eq_mdl-naive_assumption`

对二值像素，每个因子由一个数决定：像素 $i$ 在类别 $y$ 中着墨的
概率。一个不受限制的
$p(\mathbf x\mid y)$ 每个类别需要 $2^{784}-1$ 个自由概率，
而因子化（factorized）模型只需要 $784$ 个。这 784 个数中的每一个
都是普通频率，每个类别 6,000 张训练图像以
至多 $0.5/\sqrt{6000}\approx0.0065$ 的标准误（standard error）估计它们
（:numref:`sec_mdl-statistics`）。两个模型还都需要 $K-1=9$ 个数来表示
类别先验。

注意，这一假设是对全部 $d$ 个特征同时成立的联合条件；
检查特征对并不足以验证它。在单个
类别内，设 $x_1$ 与 $x_2$ 是独立的公平比特，且
$x_3=x_1\oplus x_2$ 在恰好其中一个为 $1$ 时等于 $1$。每一对
特征都独立，然而第三个特征完全由
另外两个决定。结果，图案 $(1,1,1)$ 的真实概率为
$0$，而三个边缘（marginal）概率的乘积却给它 $\tfrac18$
（练习 :exref:`ex_mdl-naive-bayes-xor`）。

画成有向图（directed graph），从每个变量指向它
直接影响的那些变量，这一因子化形成一颗星：标签 $y$ 是
每个特征的父节点，特征之间没有边相连
（:numref:`fig_mdl-naive-independence`，左）。一个保留特征之间
条件依赖（conditional dependence）的更丰富模型，会在它们之间加上边（右）。

![条件独立结构。左：在朴素贝叶斯中，标签 $y$ 是每个特征的父节点，特征之间没有边，表示 $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$。右：保留特征之间条件依赖的模型在它们之间加上边。](../img/mdl-prob-naive-independence.svg)
:label:`fig_mdl-naive-independence`

把因子化 :eqref:`eq_mdl-naive_assumption` 代入贝叶斯
法则，得到*朴素贝叶斯规则*（naive Bayes rule） :cite:`Maron.1961`：

$$\hat{y} = \operatorname*{argmax}_y \; p(y) \prod_{i=1}^d p(x_i\mid y).$$
:eqlabel:`eq_mdl-naive_bayes`

对图像，这一假设显然为假。一件服装上相邻的像素
要么一起着墨，要么一起空白，因为它们属于同一只
袖子或同一条下摆。下面我们将度量这一假设在 Fashion-MNIST 上
失败得有多严重，以及这一失败对分类器做了什么。

### 一个两词垃圾邮件过滤器（A Two-Word Spam Filter）

在放大到 784 个像素之前，让我们用手算完最小可能的
例子。考虑一个只检查两个二值
特征的邮件过滤器：一封信是否含有词 "free"，以及是否含有
"meeting"。设我们的训练集（training set）有十封信（4 封垃圾邮件和 6 封
普通邮件），计数如下：

| | 垃圾邮件（4 封） | 普通邮件（6 封） |
|---|---|---|
| 含有 "free" | 3 | 1 |
| 含有 "meeting" | 0 | 4 |

简单计数就给出模型所需的每一个数。先验是
$\hat p(\text{spam})=4/10=0.4$。词 "free" 出现在 $3/4$ 的垃圾邮件
和 $1/6$ 的普通邮件中，而 "meeting" 出现在 $0/4$ 的
垃圾邮件和 $4/6$ 的普通邮件中。现在设一封新信含有
"free" 而不含 "meeting"。它的两个贝叶斯分子是

$$
\text{spam: } 0.4\cdot\tfrac34\cdot\bigl(1-\tfrac04\bigr)=0.30,\qquad
\text{ordinary: } 0.6\cdot\tfrac16\cdot\bigl(1-\tfrac46\bigr)=\tfrac1{30}\approx0.033,
$$

从而得到后验垃圾邮件概率 $0.30/(0.30+0.033)=0.90$。同一
计算用几率（odds）来写甚至更透明。每个观测到的
特征把先验几率乘以它的似然比（likelihood ratio）——我们在垃圾邮件下看到的
概率，除以它在普通邮件下的概率：

$$
\begin{aligned}
\frac{p(\text{spam}\mid\mathbf x)}{p(\text{ordinary}\mid\mathbf x)}
&=\underbrace{\frac{0.4}{0.6}}_{\text{prior}}\cdot
\underbrace{\frac{3/4}{1/6}}_{\text{"free"}}\cdot
\underbrace{\frac{1}{2/6}}_{\text{no "meeting"}} \\
&=\frac23\cdot4.5\cdot3=9.
\end{aligned}
$$

$9$ 比 $1$ 的几率对应概率 $9/10$。下面我们构建的 784 像素
分类器做的正是同一计算，只是用
784 个似然比而不是两个。我们还会再回到这个小过滤器
三次：当某个计数碰到零时，当我们改用对数时，以及
当某个特征被计数两次时。

## 靠计数学习（Learning by Counting）

朴素贝叶斯规则需要类别先验，以及每个类别、每个特征各一个概率。这些估计从哪里来，计算机又如何
在不把 785 个概率乘到数值下溢（numerical underflow）里丢掉它们的情况下，
求这个乘积？

### 最大似然与平滑（Maximum Likelihood and Smoothing）

在我们的垃圾邮件过滤器里，我们只是把观测频率插了进去。最大
似然为这一选择提供依据，也揭示它在何处失效。
记 $\theta_{iy}=p(x_i=1\mid y)$ 为特征 $i$ 在类别 $y$ 中
激活的概率。设类别 $y$ 在 $n$ 个
训练样本中出现 $n_y$ 次，并且特征 $i$ 在其中 $n_{iy}$ 个样本里激活。
在朴素贝叶斯因子化下，整个
训练集的对数似然（log-likelihood）分解成类别先验的一项，以及每个类别与每个特征各自独立的一项：

$$\sum_y n_y\log p(y)+\sum_{y}\sum_{i=1}^d\Bigl[n_{iy}\log\theta_{iy}+(n_y-n_{iy})\log(1-\theta_{iy})\Bigr].$$

每个括号里的项，不过是一枚偏差（bias）为 $\theta_{iy}$ 的硬币在 $n_y$ 次抛掷中看到 $n_{iy}$ 次正面的对数似然，因此每个参数都可以
单独拟合。由于一枚硬币偏差的最大似然估计就是
它的观测频率（:numref:`sec_mdl-maximum_likelihood`），我们得到
$\hat\theta_{iy}=n_{iy}/n_y$ 与 $\hat p(y)=n_y/n$。

然而原始频率带着严重的隐患。若特征 $i$ 从未
出现在类别 $y$ 的训练样本中，则 $\hat\theta_{iy}=0$，并且
任何未来带有激活特征 $i$ 的样本，对类别 $y$ 都会得到贝叶斯分子 $0$，
无论它所有其他特征说什么。一个特征
否决整个类别。我们的两词垃圾邮件过滤器已经有这样一个零：
"meeting" 从未出现在四封训练垃圾邮件中，因此一封同时
含有 "free" 与 "meeting" 的信得到垃圾邮件分子
$0.4\cdot\frac34\cdot0=0$，并以完全的确定性被判为普通邮件。
下面我们将检查 Fashion-MNIST 的一个像素在给定类别中从未着墨的频率有多高。

标准补救是*拉普拉斯平滑*（Laplace smoothing） :cite:`Laplace.1814`：加上一个
特征激活的假想样本，再加一个特征未激活的假想样本，得到

$$\hat\theta_{iy}=\frac{n_{iy}+1}{n_y+2}.$$

这把每一个估计都轻轻推向 $\tfrac12$，并保证没有任何
估计概率会是 $0$ 或 $1$。

拉普拉斯平滑还有一个干净的贝叶斯解释。在 $\theta$ 上的均匀
先验下，在 $n_y$ 次试验中观测到 $n_{iy}$ 次成功，得到
后验 $\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$，其均值（mean）恰好是
$(n_{iy}+1)/(n_y+2)$（:numref:`sec_mdl-exponential-family`）；Laplace 把
这称为相继律（rule of succession）。

回到两词垃圾邮件过滤器，平滑把 "free" 与 "meeting" 的估计
概率在垃圾邮件中改成 $4/6$ 与 $1/6$，在普通邮件中改成
$2/8$ 与 $5/8$，同时把先验留在 $0.4$。现在同时含有两个词的
信件具有贝叶斯分子
$0.4\cdot\frac46\cdot\frac16=0.044$ 与
$0.6\cdot\frac28\cdot\frac58=0.094$，给出垃圾邮件概率 $0.32$
而不是 $0$。与此同时，第一封信（有 "free" 而无 "meeting"）
从 $0.90$ 降到 $0.80$，反映四封垃圾邮件只是
适度的证据，说明垃圾邮件从不提到会议。

### 对数空间中的得分（Scores in Log Space）

即便有平滑，直接求朴素贝叶斯规则仍要把
$d+1$ 个介于 $0$ 与 $1$ 之间的数相乘，而对一张图像，这个乘积
小到几乎消失。若每个因子都是 $\tfrac12$，784 个
因子的乘积将是 $2^{-784}\approx10^{-236}$。最小的正
单精度（single-precision）浮点数大约是 $1.4\cdot10^{-45}$，最小的正
双精度（double-precision）数大约是 $4.9\cdot10^{-324}$，因此
该乘积在单精度下立刻下溢到 $0$。双
精度能撑过 $2^{-784}$，却撑不过我们下面将计算的真实图像得分，
其中有些落到 $10^{-1000}$ 附近。

取对数把乘积变成求和。因为 $\log$ 严格
递增，它不改变获胜类别
（:numref:`sec_mdl-numerical-stability-conditioning` 一般地讨论这一技巧）。把*类别得分*（class score） $s_y(\mathbf x)$ 定义为
贝叶斯分子的对数，决策规则变成

$$\hat{y} = \operatorname*{argmax}_y \; s_y(\mathbf x),\qquad s_y(\mathbf x)=\log p(y) + \sum_{i=1}^d \log p(x_i\mid y).$$
:eqlabel:`eq_mdl-naive_bayes_log`

785 个对数之和取代 785 个概率之积，并且只要没有概率为 $0$，每一项都保持有限，而平滑
保证了这一点。对未平滑的垃圾邮件过滤器，第一封
信的对数得分是 $\log0.30=-1.20$ 与 $\log\frac1{30}=-3.40$；它们的差
$2.20=\log 9$，不过是我们手算的后验几率的对数。

### 线性决策边界（Linear Decision Boundaries）

对二值特征，类别得分简化成一种异常熟悉的
形式，而这一形式揭示朴素贝叶斯能表示哪些分类器。一个
二值特征在激活时贡献 $\log\theta_{iy}$，在未激活时贡献
$\log(1-\theta_{iy})$，因此
$\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$。把
乘以 $x_i$ 的项与其余项归在一起，得到

$$
s_y(\mathbf x)=\mathbf w_y^\top\mathbf x+b_y,\qquad
w_{iy}=\log\frac{\theta_{iy}}{1-\theta_{iy}},\qquad
b_y=\log p(y)+\sum_{i=1}^d\log(1-\theta_{iy}).
$$
:eqlabel:`eq_mdl-naive_bayes_affine`

每个着墨像素加上 $w_{iy}$，即像素 $i$ 在类别 $y$ 中着墨的对数几率（log-odds），而偏置 $b_y$ 是一张完全空白图像的得分。
因为每个类别得分对 $\mathbf x$ 都是仿射（affine）的，任意两个类别之间、
它们得分打平之处的决策边界（decision boundary），是一张超平面（hyperplane）
:cite:`Bishop.2006`。这是本节两条值得记住的结果中的第一条：伯努利（Bernoulli）朴素贝叶斯是一个线性分类器（linear classifier），与 softmax 回归同属
一族，参数数组的形状也完全相同（$784\times10$ 个权重与 $10$ 个偏置）。两种方法只在
如何选择这些数上不同：靠计数频率，或靠对 $p(y\mid\mathbf x)$ 运行
梯度下降。对两个类别，后验
化为得分差的 sigmoid，
$p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$，
形式上与逻辑回归（logistic regression）相同
（练习 :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`）。

边界是否保持线性，取决于特征分布。
高斯（Gaussian）朴素贝叶斯把类别 $y$ 中每个连续特征 $x_i$ 建模为
均值为 $\mu_{iy}$、方差（variance）为 $\sigma_{iy}^2$ 的高斯，对类别得分贡献
$-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$。若每个特征
在所有类别中共享同一方差，则 $x_i^2$ 项在每个得分里都相同，
在每一次成对比较中相消，留下一条线性
边界。若方差因类别而异，$x_i^2$ 项会留下来，
边界在每个 $x_i$ 上变成二次的，尽管仍然没有交叉项
$x_ix_j$（练习 :exref:`ex_mdl-naive-bayes-gaussian-boundaries`）。

高斯情形让我们得以看见拟合方法有多要紧。在
:numref:`fig_mdl-naive-genvdisc` 中，两个特征在每个类别内都强烈相关，
把两团点云都沿对角线倾斜。朴素贝叶斯用
轴对齐的高斯拟合每个类别（两类方差相等，
因此它的边界是一条直线）。因为轴对齐的椭圆忽略
倾斜，所得边界横穿两团点云，并把
19% 的点分错。右图显示用足够数据直接拟合
$p(y\mid\mathbf x)$ 得到的线性边界。它与倾斜对齐，
并达到 7% 的错误率（error rate），这对本问题是最优的：任何种类的
分类器都不能做得更好。

![同一数据上通往线性分类器的两条路径，其中两个特征在每个类别内相关。左：朴素生成式拟合把每个类别建模为特征独立的高斯（一个与两个标准差处的椭圆），并经由贝叶斯法则导出边界。右：直接拟合到 $p(y\mid\mathbf x)$ 的线性边界。错误率是等先验下的总体值（population values）。](../img/mdl-prob-naive-genvdisc.svg)
:label:`fig_mdl-naive-genvdisc`

历史上，文本而非像素才是朴素贝叶斯的旗舰应用：一个真实的垃圾邮件过滤器，不过是我们的两词例子放大到数
万个词 :cite:`Manning.Raghavan.Schutze.2008`。一份文档可以
用哪些词出现来表示，也可以用每个词出现多少次来表示，
而类别得分在两种情形下都是线性的。这里我们停留在
像素上；练习 :exref:`ex_mdl-naive-bayes-two-event-models` 展开两种
文本事件模型（event model），并说明它们如何能在同一份文档上给出不同答案。

## 靠计数做 Fashion-MNIST（Fashion-MNIST by Counting）

一个两词垃圾邮件过滤器很容易用手检查。同样简单的
计数在 784 个明显相关的像素上是否仍然有效，只能靠
试一试来判定，而 Fashion-MNIST 让我们能在完全相同的图像上，把结果直接与
softmax 回归相比较。

### 二值像素（Binary Pixels）

Fashion-MNIST :cite:`Xiao.Rasul.Vollgraf.2017` 由 60,000 张训练
图像和 10,000 张测试图像组成，分属十个服装类别，每张都是 $28\times28$
的灰度（grayscale）网格（:numref:`sec_fashion_mnist`）。因为背景像素
严格为 $0$，我们可以通过在像素 $i$ 为正（属于服装）处令 $x_i=1$、
在背景上令 $x_i=0$，把每张图像变成一个二值向量。加载器为两个划分都提供原始图像，我们把它们
展平成 784 个二值特征的向量。

```{.python .input #naive-bayes-load}
#@tab mxnet
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

X, Y = (a.asnumpy() for a in data.read(train=True))
X_test, Y_test = (a.asnumpy() for a in data.read(train=False))
X, X_test = binarize(X), binarize(X_test)
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

```{.python .input #naive-bayes-load}
#@tab pytorch
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

X, Y = binarize(data.train.data.numpy()), data.train.targets.numpy()
X_test, Y_test = binarize(data.val.data.numpy()), data.val.targets.numpy()
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

```{.python .input #naive-bayes-load}
#@tab tensorflow
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

(X, Y), (X_test, Y_test) = data.train, data.val
X, X_test = binarize(X), binarize(X_test)
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

```{.python .input #naive-bayes-load}
#@tab jax
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

(X, Y), (X_test, Y_test) = data.train, data.val
X, X_test = binarize(X), binarize(X_test)
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

大约一半的像素着墨。每个类别有 6,000 张训练图像
和 1,000 张测试图像，因此估计的先验是均匀的 $0.1$，并给每个类别得分加上
同一个常数；我们在代码里保留先验项，
以便实现保持一般。

### 模板与样本（Templates and Samples）

训练只需两个计数：每个类别中的图像数
$n_y$，以及这些图像中每个像素着墨的图像数
$n_{iy}$。下面的单元把拉普拉斯平滑后的估计
$\hat\theta_{iy}$ 存进 `P_xy`，每个类别一行。与此同时，它回答
我们关于平滑提出的实际问题：一个类别的训练图像中有多少像素从未
着墨，又有多少测试图像碰巧
把其中某一个着了墨？

```{.python .input #naive-bayes-train}
n_y = np.bincount(Y, minlength=10)              # images per class
n_x = np.stack([X[Y == y].sum(axis=0) for y in range(10)])
P_y = n_y / n_y.sum()                           # prior p(y)
P_xy = (n_x + 1) / (n_y + 2)[:, None]           # smoothed theta_iy
print('prior:', P_y)
print('never-inked pixels per class:', (n_x == 0).sum(axis=1))
unseen = (X_test * (n_x[Y_test] == 0)).sum(axis=1) > 0
print('test images inking one of their class:', unseen.sum())
```

这里零计数相当少见：十个类别中有四个完全没有，
裤子有 13 个，运动鞋有 57 个（因为运动鞋是扁平的，画面顶部留白）。在整个测试集（test set）上，只有 5 张图像把一个
其真实类别在训练期间从未着墨的像素着了墨。若没有平滑，
这五张图像中的每一张都会对其真实
类别得到得分 $-\infty$，并且无论另外 783 个像素多么强烈地
支持它，都会被分错。

因为 `P_xy` 的每一行记录每个像素在训练图像中着墨的比例，我们可以把十行重新排成 $28\times28$
图像，看看模型为每个服装类别学到了什么。

```{.python .input #naive-bayes-templates}
d2l.show_images(P_xy.reshape(10, 28, 28), 2, 5,
                titles=data.text_labels(range(10)), cmap='gray');
```

所得模板（template）看起来像十件服装柔软、模糊的轮廓。因为每个模板不过是其
类别的逐像素平均，这种模糊反映的是服装形状与
位置上的真实变化。任何匹配数据逐像素频率的模型，
无论是否假设独立性，都会产生完全相同的模板；
模糊属于数据，而不属于假设。朴素
假设所加上的，是声称这些平均连同先验
就是全部可知的东西。要看这一声称意味着什么，我们可以从模型抽取
合成图像：对每个像素抛一枚概率为
$\hat\theta_{iy}$ 的独立硬币。

```{.python .input #mdl-naive-bayes-templates-and-samples-1}
rng = np.random.default_rng()
samples = (rng.random((1000, 10, 784)) < P_xy).astype(np.float32)
d2l.show_images(samples[0].reshape(10, 28, 28), 2, 5,
                titles=data.text_labels(range(10)), cmap='gray');
```

每个样本抓住了正确的整体轮廓（silhouette），但边缘参差
且带斑点，因为每个边界像素都由它自己的独立
抛硬币决定。我们可以直接量化这一视觉差异。沿着
一张真实图像的一行扫描，着墨与背景只切换几次；在
模型样本里，它们应当切换得频繁得多。下面我们比较
训练集上以及每个类别 1,000 个生成样本上的
总体着墨比例，以及每行着墨到背景的平均
切换次数。

```{.python .input #mdl-naive-bayes-templates-and-samples-2}
def switches(images):  # ink/background changes along a row, mean per row
    return np.abs(np.diff(images.reshape(-1, 28, 28), axis=2)).sum(axis=2).mean()

print(f'ink fraction: data {X.mean():.3f}, samples {samples.mean():.3f}')
print('switches per row, data:   ',
      np.round([switches(X[Y == y]) for y in range(10)], 1))
print('switches per row, samples:',
      np.round([switches(samples[:, y]) for y in range(10)], 1))
```

样本携带与真实数据相同的总体着墨量，它们
必须如此，因为每个像素都有正确的边缘概率。然而它们在
着墨与背景之间跳跃得频繁得多：套衫大约每行 5 次切换
而不是 3 次，凉鞋与包大约 8 次而不是 3 次。
真实服装有光滑的轮廓，因为相邻像素倾向于一致，
而这一局部一致，恰恰是独立性假设
所丢掉的。

### 检验假设（Checking the Assumption）

生成的样本显示独立性假设在整张图像上
整体失败；一对像素则用具体数字把它钉住。
考虑套衫底部下摆上两个相邻像素，位于第 26
行、第 14 与 15 列。若这两个像素在给定类别时条件独立，
则两者都着墨的套衫比例应等于
它们各自着墨比例的乘积。让我们把该乘积与
训练套衫以及 1,000 张
抽样套衫中的实际联合频率相比较。

```{.python .input #mdl-naive-bayes-checking-the-assumption}
i, j = 26 * 28 + 14, 26 * 28 + 15     # two neighbouring hem pixels
for name, Z in (('data', X[Y == 2]), ('model', samples[:, 2])):
    p_i, p_j, both = Z[:, i].mean(), Z[:, j].mean(), (Z[:, i] * Z[:, j]).mean()
    print(f'{name:5s}: P(i)={p_i:.2f}  P(j)={p_j:.2f}  '
          f'P(i)P(j)={p_i * p_j:.2f}  P(i,j)={both:.2f}')
```

每个像素大约在 55% 的套衫中着墨。在独立性下，
两者应在 $0.55\times0.55\approx30\%$ 的套衫中一起着墨。在
实际数据中，两者在 54% 的套衫中着墨——几乎与任一
像素单独着墨一样频繁。套衫的下摆要么到达第 26 行，要么停在它之前，因此
这两个相邻像素几乎像被记录了两次的同一个特征。模型的样本按构造与乘积相符。

### 测试准确率（Test Accuracy）

要对测试集分类，我们使用仿射形式
:eqref:`eq_mdl-naive_bayes_affine`。我们从 `P_xy` 与 `P_y` 计算权重 $w_{iy}$ 与
偏置 $b_y$，用一次矩阵乘法给每张测试图像对全部十个
类别打分，并保存预测以供
随后分析。softmax 回归用完全相同形式的得分达到大约 83% 的准确率；改用计数，我们放弃了多少？

```{.python .input #naive-bayes-predict}
W = np.log(P_xy) - np.log1p(-P_xy)              # w_iy, log-odds per pixel
b = np.log1p(-P_xy).sum(axis=1) + np.log(P_y)   # b_y, score of a blank image
s = X_test @ W.T + b                            # s_y(x), shape (10000, 10)
pred = s.argmax(axis=1)
print(f'test accuracy {(pred == Y_test).mean():.4f}, training accuracy '
      f'{((X @ W.T + b).argmax(axis=1) == Y).mean():.4f}')
```

朴素贝叶斯把大约 71% 的测试图像分对，远高于
随机猜测的 10% 基线（baseline）。因为计数不含随机性，
这个数在各次运行之间完全确定；我们很快会给它的
抽样不确定性加上误差条。

训练准确率同样有信息量。在用来拟合它的 60,000 张图像上，
模型有 72% 的时候是对的——只比未见过的测试图像高一个百分点。一个过拟合（overfitting）了训练集的模型会
在两者之间露出很宽的缺口；这里几乎没有。因此这些错误
并不是由训练数据短缺造成的。模型在自己的训练集上犯的错误，与在新图像上犯的相同，因为它的
假设过于严格：用
:numref:`sec_mdl-statistics` 的语言，误差由偏差（bias）主导，而不是由
方差主导。再收集更多图像几乎不会推动这个数。我们需要的
是更好的一组参数，而下面与 softmax 回归的比较
将确认，在完全相同的模型族里，存在一个好得多的线性分类器。

这些对数得分还让我们检查：若直接求
原始乘积 :eqref:`eq_mdl-naive_bayes`，会发生什么。由于每个得分是
一个贝叶斯分子的自然对数，除以 $\log 10$ 就得到它的
以 10 为底的指数。让我们把这些分子与最小的
正单精度数，以及最小的*正规*（normal）双精度
数相比较；低于后者时，双精度开始丢失精度。

```{.python .input #mdl-naive-bayes-test-accuracy-1}
log10 = s / np.log(10)                     # decimal exponent of each numerator
print(f'log10 of the numerators: largest {log10.max():.0f}, smallest '
      f'{log10.min():.0f}, median best {np.median(log10.max(axis=1)):.0f}')
f32 = -149 * np.log(2)     # log of 2**-149, the smallest positive float32
f64 = -1022 * np.log(2)    # log of 2**-1022, the smallest normal float64
print(f'images whose best numerator underflows float32: '
      f'{(s.max(axis=1) < f32).mean():.2f}')
print(f'numerators below the smallest normal float64: {(s < f64).mean():.2f}, '
      f'images whose best one is: {(s.max(axis=1) < f64).mean():.4f}')
print(f'accuracy of the raw float64 product: '
      f'{(np.exp(s).argmax(axis=1) == Y_test).mean():.4f}')
```

贝叶斯分子大约从 $10^{-32}$ 铺到 $10^{-1000}$，一张典型图像的
获胜类别坐在 $10^{-81}$ 附近。对 96% 的测试
图像，十个分子中最大的那个也落到最小的
正单精度浮点数之下，因此原始单精度乘积会看到
十个零，根本无法给它们分类。在双精度下，全部
分子中有 44% 落到最小正规 float64 之下，尽管其中几乎全部
属于落败类别。最大分子对一万张图像中除三张以外的全部都保持可表示，因此原始 float64 乘积与
对数空间准确率相符到一万张中一张以内。尽管如此，双
精度撑过 784 个像素只有不大的余量：典型获胜得分在 $10^{-81}$，
一个长度四倍的输入也会让 float64
下溢。在对数空间中工作，使每个得分都舒适地落在普通
浮点范围内。

## 评估分类器（Evaluating the Classifier）

71% 的头条准确率立刻引出三个问题。这一估计有多精确？
剩下的 29% 由哪些混淆造成？我们能否
信任分类器报告的概率？

### 误差条（Error Bars）

我们的测试准确率是对 10,000 张随机测试图像的平均，因此
另一份测试样本会产生略有不同的数。每张测试
图像给出一次伯努利结果，对或错。这就是打开本章的
同一枚硬币，每张测试图像抛一次，因此
观测准确率 $\hat p$ 是 $n$ 次抛掷的样本均值，标准误为
$\sqrt{\hat p(1-\hat p)/n}$（:numref:`sec_mdl-statistics`）。对
$\hat p=0.706$ 与 $n=10{,}000$，

$$\sqrt{\frac{0.706\cdot0.294}{10^4}}\approx0.0046,\qquad 1.96\times0.0046\approx0.009,$$

给出一个 95% 置信区间（confidence interval），向两个方向各延伸大约 $0.9$ 个
百分点。自助法（:numref:`sec_mdl-statistics`）提供
第二次、不依赖公式的检查：我们有放回地重抽测试图像，
在每次重抽上重新计算准确率，并取所得分布的中间 95%。

```{.python .input #mdl-naive-bayes-calibration-1}
rng = np.random.default_rng()
correct = pred == Y_test                           # per-image 0/1 outcomes
n, p = len(correct), correct.mean()
boot = correct[rng.integers(0, n, (1000, n))].mean(axis=1)  # 1,000 resamples
print(f'accuracy {p:.4f}, bootstrap 95% interval '
      f'({np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f})')
print(f'binomial half-width 1.96 se = {1.96 * np.sqrt(p * (1 - p) / n):.4f}')
```

自助法区间大约从 0.70 到 0.715，与二项（binomial）
半宽 $0.009$ 相符。因此我们应把准确率报告为
$71\%\pm0.9$ 个百分点；"70.59%" 里小数点后的数字是
抽样噪声。注意，当在完全相同的
测试集上比较两个分类器时，它们的错误是相关的，因此对逐图像
差异做配对分析，比比较两个分开的置信区间
尖锐得多
（练习 :exref:`ex_mdl-naive-bayes-paired-comparison`）。

### 混淆与权重（Confusions and Weights）

总体准确率告诉我们分类器多久错一次；:numref:`sec_classification` 的混淆矩阵（confusion
matrix）告诉我们它*如何*出错。沿用
:numref:`sec_softmax_scratch` 的约定，行对应预测
类别，列对应真实类别，因此每一列追踪某一服装的 1,000
张测试图像最终落到哪里。

```{.python .input #mdl-naive-bayes-calibration-2}
conf = np.zeros((10, 10), dtype=int)
np.add.at(conf, (pred, Y_test), 1)       # N[i, j]: class j predicted as i
print(conf)
```

一张 $10\times10$ 的计数表，在我们抽出它
最大的错误时更容易读。下面我们打印六个最大的非对角条目，
格式为真实类别到预测类别，以及每个类别各自的
准确率（其对角条目除以列和）。

```{.python .input #mdl-naive-bayes-confusions-and-weights-1}
names = data.text_labels(range(10))
off = conf - np.diag(np.diag(conf))      # errors only
order = np.argsort(off, axis=None, kind='stable')[::-1][:6]  # largest first
pairs = [f'{names[t]}->{names[q]} {off[q, t]}'  # true -> predicted
         for q, t in zip(*np.unravel_index(order, off.shape))]
print(', '.join(pairs[:3]))
print(', '.join(pairs[3:]))
print('per-class accuracy:', np.round(np.diag(conf) / conf.sum(axis=0), 2))
```

错误高度集中。外套被错分成套衫
372 次，套衫被错分成外套 242 次；衬衫被错认成
套衫、外套和 T 恤各超过 200 次；凉鞋被
错认成运动鞋 232 次。裤子（91%）与运动鞋（89%）
容易，而外套（48%）与衬衫（17%）难得多。这些正是
softmax 回归在
:numref:`sec_softmax_scratch` 中挣扎过的同两组混淆——四件上身服装与三种
鞋类——但计数模型在上身
组上差得多：softmax 回归认出衬衫的比例在 40% 到 60%，而
朴素贝叶斯只做到大约六分之一。

71% 是否只是二值像素上线性分类器的天花板？softmax
回归定义完全相同形式的超平面，但通过最小化 $p(y\mid\mathbf x)$ 的交叉熵（cross-entropy）来选择
权重。让我们在这些相同的二值像素上，用小批量随机
梯度下降（minibatch stochastic gradient descent）训练
softmax 回归，使只有拟合过程不同。更新使用
:numref:`sec_softmax` 的结果：交叉熵关于 logit 的梯度（gradient）就是预测概率向量减去
独热（one-hot）标签。

```{.python .input #mdl-naive-bayes-confusions-and-weights-2}
rng = np.random.default_rng()
W_sr, b_sr = np.zeros((10, 784)), np.zeros(10)
for epoch in range(20):                  # minibatches of 256 images
    for idx in np.array_split(rng.permutation(len(X)), len(X) // 256):
        O = X[idx] @ W_sr.T + b_sr                   # logits
        E = np.exp(O - O.max(axis=1, keepdims=True))
        G = E / E.sum(axis=1, keepdims=True) - np.eye(10)[Y[idx]]
        W_sr -= 0.05 * G.T @ X[idx] / len(idx)       # mean-loss gradient
        b_sr -= 0.05 * G.mean(axis=0)
pred_sr = (X_test @ W_sr.T + b_sr).argmax(axis=1)
conf_sr = np.zeros((10, 10), dtype=int)
np.add.at(conf_sr, (pred_sr, Y_test), 1)
print(f'accuracy: softmax regression {(pred_sr == Y_test).mean():.3f}, '
      f'naive Bayes {(pred == Y_test).mean():.3f}')
print('pullover<->coat errors: softmax regression',
      conf_sr[2, 4] + conf_sr[4, 2], 'naive Bayes', conf[2, 4] + conf[4, 2])
```

softmax 回归达到大约 83% 的准确率，领先朴素贝叶斯十二个
百分点，并把套衫与
外套之间的错误大约减半。因此线性模型族本身并不是瓶颈；
缺口完全来自计数如何设定权重。接下来检查校准时，我们将指出
计数为何扭曲这些权重。

首先，直接看朴素贝叶斯权重，可以看出分类器
依靠哪些特征来分开两个类别。套衫与外套之间的得分差
是一个仿射函数，权重向量为
$\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$：每当像素 $i$
着墨而不是空白，它就把得分向套衫移动该向量的第 $i$
个分量。让我们把这个差向量画成一张 $28\times28$ 图像，
红色偏向套衫、蓝色偏向外套，并打印它最大的
分量以及底下的计数。

```{.python .input #mdl-naive-bayes-confusions-and-weights-3}
w = (W[2] - W[4]).reshape(28, 28)        # pullover minus coat, in nats
m = np.abs(w).max()
d2l.plt.imshow(w, cmap='RdBu_r', vmin=-m, vmax=m)
d2l.plt.colorbar()
k = np.abs(w).argmax()
print(f'largest |weight| {m:.1f} nats at row {k // 28}, column {k % 28}: '
      f'inked in {n_x[2, k]:.0f} pullovers and {n_x[4, k]:.0f} coats')
```

红色像素沿着图像两侧并穿过顶部几行，那里
套衫比外套更常着墨。蓝色像素填满躯干，
权重接近 $-1$，但若把这些蓝色像素读成
着墨时支持外套的强证据，那就错了。记住每个权重度量的是
一个着墨像素*相对于*空白像素的得分。一个躯干像素
大约在 99% 的套衫和超过 99.5% 的外套中着墨，因此看到它
着墨几乎推不动这个数——大约 $-0.01$ 奈特（nat）。权重 $-1$
实际上是模型在躯干像素难得
留白时，加给套衫的量。实践中，决策发生在
两侧。与此同时，单个最大的权重，大约 3 奈特，坐在一个
大约二十件套衫着墨、外套则一件也未着墨的角落，意味着它的
大小主要由拉普拉斯伪计数（pseudo-count）控制，而不是由
充裕的数据控制。

在我们进一步批评生成式拟合之前，注意它相对判别式模型所持有的一项真正优势。若测试时某些像素缺失，比方说藏在遮挡（occlusion）后面，朴素贝叶斯只需从乘积中丢掉它们的因子。在生成式模型下这在数学上是精确的，
因为把未观测的 $x_i$ 的两个取值上的 $p(x_i\mid y)$ 边缘化（marginalizing）
加起来等于 $1$。softmax 回归没有对应的边缘化规则，
必须为缺失像素填补（impute）取值
（练习 :exref:`ex_mdl-naive-bayes-missing-pixels`）。

### 校准（Calibration）

类别得分所做的不只是给十个类别排序。对它们取指数
恢复贝叶斯分子，再归一化恢复我们先前丢掉的分母
$p(\mathbf x)$，因此模型的后验概率
不过是其得分的 softmax：

$$p(y\mid\mathbf x)=\frac{\exp s_y(\mathbf x)}{\sum_{y'}\exp s_{y'}(\mathbf x)}.$$

因此每个预测都带着一个声称的置信度（confidence），即这些后验概率中最大的那个。如 :numref:`sec_classification` 所述，
当分类器声称的置信度与经验
频率相符时，它是*已校准*（calibrated）的：在所有以置信度 $c$ 作出的预测中，应有比例 $c$
实际正确。为检验校准，我们把测试图像
分进置信度分箱（bin），并比较每个分箱中平均声称置信度与
实际准确率。

*期望校准误差*（expected calibration error, ECE）把这张表压缩成一个
数：各分箱中声称置信度与
达到的准确率之间差距的加权平均，权重为每个分箱中测试图像的比例。下面我们用数值稳定的形式计算 softmax，先
减去最大得分（:numref:`subsec_mdl-stable-softmax`），
并打印最高与次高
类别得分之间差距的中位数。

```{.python .input #mdl-naive-bayes-calibration-3}
post = np.exp(s - s.max(axis=1, keepdims=True))      # softmax, stably
post /= post.sum(axis=1, keepdims=True)
c = post.max(axis=1)                                 # claimed confidence
print(f'mean confidence {c.mean():.3f}, accuracy {correct.mean():.3f}')
edges, ece = [0, 0.9, 0.99, 0.999, 1], 0
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (c > lo) & (c <= hi)
    ece += m.mean() * abs(c[m].mean() - correct[m].mean())
    print(f'({lo}, {hi}]: {m.sum():5d} images, claimed {c[m].mean():.3f}, '
          f'achieved {correct[m].mean():.3f}')
top2 = np.sort(s, axis=1)[:, -2:]
print(f'ECE {ece:.2f}, median top-two score gap '
      f'{np.median(top2[:, 1] - top2[:, 0]):.0f} nats')
```

结果令人震惊：平均而言，模型声称 99% 的置信度，却只把
71% 的预测做对。大约 92% 的全部测试图像
落在最高分箱，模型在那里把确定性声称到三位小数，
却只在大约 73% 的时候是对的。在三个较低分箱中，它
声称 73% 到 99.6% 的置信度，却只达到 35% 到 42%
的准确率。因为每个分箱都过度自信（overconfident），期望校准误差
等于平均置信度与准确率之间的差距，大约 0.29——相比之下，
:numref:`sec_classification` 中 softmax 回归低于 0.03。置信度的
排序仍携带有用信号，因为准确率从分箱到分箱上升，但声称的概率不能按面值接受。

罪魁是我们在套衫下摆看到的同一现象：相关
像素被当成独立的证据片段来计数。这一失败最简单的版本
是单个特征被复制若干次，而
算术只需三行。考虑两个类别，先验为 $\pi_0$ 与
$\pi_1$，以及一个特征 $x$，似然比为
$r(x)=p(x\mid y=1)/p(x\mid y=0)$。设我们的数据集含有 $k$ 份完全相同的
$x$ 副本。因为全部 $k$ 份副本总是一致，它们携带的
信息不超过一份副本，因此真实的对数后验几率是
$\log(\pi_1/\pi_0)+\log r(x)$。然而朴素贝叶斯把副本当作
条件独立，把 $k$ 个相同的因子 $p(x\mid y)$ 相乘，
并报告

$$\log\frac{\pi_1}{\pi_0}+k\log r(x).$$

重复的证据把对数几率乘以 $k$。当先验
相等时，把对数几率乘以一个正常数从不翻转它的符号，
因此朴素贝叶斯对每个 $k$ 都预测完全相同的类别，却声称
后验几率为 $\bar r^k$，其中 $\bar r$ 是对的，且
$\bar r=\max(r,1/r)$。这是本节第二条值得
记住的结果：排序幸存，置信度崩塌。

一个具体数字让这种膨胀变得鲜明。取一条 80%
时候正确的线索，满足 $p(x=1\mid y=1)=0.8$ 与 $p(x=1\mid y=0)=0.2$，从而
线索激活时 $r=4$。一份副本给出正确的置信度
$0.80$。存两份、三份、四份和五份副本，把朴素贝叶斯
声称的置信度推到 $0.94$、$0.985$、$0.996$ 与 $0.999$，尽管它的
预测仍然只有 80% 的时候正确。在我们的两词垃圾邮件过滤器里复制词
"free" 做的是同一件事：第一封
信的几率从 $9$ 跳到 $\frac23\cdot4.5^2\cdot3=40.5$，把它
声称的垃圾邮件概率抬到 $0.976$。

小心不要夸大排序有多安全：上面的论证
依赖相等先验，而这一保留很要紧。若先验几率
$\pi_1/\pi_0=1/5$ 且 $r=4$，一份副本给出后验几率 $4/5$，并
正确预测类别 $0$；两份副本给出 $16/5$，并把预测翻到
类别 $1$。重复的证据可以压过一份
观测本不应推翻的先验。排序只在
证据已经与先验一致，或一份副本单独就压过它时，才保持完整。

在 Fashion-MNIST 上，784 个像素并不是彼此的字面副本，但
它们的大块区域紧密相关。我们的两个下摆像素表现得
几乎像被计数两次的一个特征，而几十个这样的相关区域
堆起来，在最高与
次高类别得分之间造成大约 60 奈特的中位差距。由于 $e^{-60}\approx10^{-26}$，softmax
把 60 奈特的差距变成报告的置信度 $1.000$。朴素贝叶斯
尽管极端过度自信，仍能有用地给类别排序，这是该模型的一个经典
性质 :cite:`Domingos.Pazzani.1997`。即便如此，排序也
并非毫发无损：相关斑块大小不一，因此一大片
冗余像素很容易压过携带
独立信息的较小区域。这种不平衡是对丢掉给 softmax 回归的
十二个百分点的一种合理解释：softmax 回归可以下调
那些只是在回声邻居的像素，尽管我们的实验单独
并不能分离出这一机制。

过度自信有一个异常简单的事后修正，我们这里只点名。温度缩放（temperature scaling）（:numref:`sec_classification`）把每个类别
得分除以一个在留出验证数据上拟合的标量 $T$，使
类别排序完全不变；对 $k$ 份相同副本与相等
先验，令 $T=k$ 恢复精确后验。练习
:exref:`ex_mdl-naive-bayes-temperature-scaling` 为我们的计数
模型拟合 $T$。过度自信也并非朴素贝叶斯独有：深度神经网络可以
遭受同样的偏差，尽管通常程度较轻，并取决于
它们的架构（architecture）与训练配方
:cite:`Guo.Pleiss.Sun.Weinberger.2017`，因此对任何其概率将驱动决策的分类器，可靠性检查都是
良好实践。

还剩一个自然问题未决。每个类别 6,000 张图像时，
判别式拟合轻松获胜。然而训练样本很少时，
排序常常反转：:citet:`Ng.Jordan.2002` 证明朴素贝叶斯
参数在样本数对维数
$d$ 呈对数之后收敛，而逻辑回归可能需要样本数对 $d$ 呈线性。
练习 :exref:`ex_mdl-naive-bayes-generative-vs-discriminative` 在套衫与外套上
探索这一交叉。

## 小结

贝叶斯法则把每个类别如何产生其输入的生成式模型
变成一个分类器，但在
$10^{236}$ 张二值图像上估计一张不受限制的
$p(\mathbf x\mid y)$ 表是不可能的。假设
给定类别时特征之间条件独立，把模型减到
每个类别、每个特征一个频率，再由一个拉普拉斯
伪计数平滑，因此训练化为计数。因为朴素
贝叶斯分子的对数对二值特征是仿射的，伯努利朴素贝叶斯是
与 softmax 回归完全同一模型族中的
线性分类器。

在 Fashion-MNIST 上，这个计数分类器达到大约 $71\%\pm0.9$
个百分点，比直接在相同二值像素上拟合的 softmax 回归低十二个点。它报告平均置信度 99%，因为
相关像素被当作独立证据，而重复
证据把对数几率相乘。这种极端过度自信说明，每当分类器的概率被用于
实践时，都应当检查校准。

## 练习

1. **异或（XOR）与朴素假设。** 四个点 $(0,0)$、$(0,1)$、
   $(1,0)$ 与 $(1,1)$ 带有标签 $y=x_1\oplus x_2$，即 $0$、$1$、
   $1$ 与 $0$。每个点在训练集中出现一次。
    1. 计算 $p(y)$ 与
       $\theta_{iy}=p(x_i=1\mid y)$ 的最大似然估计，以及全部四个
       点的类别得分。朴素贝叶斯规则
       :eqref:`eq_mdl-naive_bayes` 作出哪些预测？
    1. 用得分的仿射形式
       :eqref:`eq_mdl-naive_bayes_affine`，证明没有任何伯努利朴素贝叶斯参数的选择能把全部
       四个点分对。为什么退化参数
       $\theta_{iy}\in\{0,1\}$ 帮不上忙？（每个类别必须给它自己的两个点正
       概率。）
    1. 把两个因子 $p(x_1\mid y)\,p(x_2\mid y)$ 换成一张联合表
       $p(x_1,x_2\mid y)$。用贝叶斯网络（Bayesian network）的语言
       :cite:`Koller.Friedman.2009`，这加上了 :numref:`fig_mdl-naive-independence`
       右图所示的 $x_1$ 与
       $x_2$ 之间的边。从四个点估计这一模型，并证明它
       把它们分对。为什么它的类别得分不再对
       $\mathbf x$ 仿射？
    1. 在一个类别内，令 $x_1$ 与 $x_2$ 为独立的公平比特，并令
       $x_3=x_1\oplus x_2$。证明三个特征中的每一对都
       独立。把八种图案中每一种的概率
       与三个边缘概率的乘积相比较。为什么检查一个类别内全部
       成对相关，不能确认假设
       :eqref:`eq_mdl-naive_assumption`？
   :exlabel:`ex_mdl-naive-bayes-xor`

1. **作为逻辑回归的朴素贝叶斯。** 考虑两个类别
   $y\in\{0,1\}$，先验 $\pi_1=p(y=1)$，以及伯努利参数
   $\theta_{iy}=p(x_i=1\mid y)$。
    1. 证明朴素贝叶斯后验是
       $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$，
       其中 $\operatorname{sigmoid}(z)=1/(1+e^{-z})$，且
       $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$。
       用 $\theta_{iy}$ 与 $\pi_1$ 表示 $b$。对一个在类别 $1$ 中比在类别
       $0$ 中更常着墨的像素，$w_i$ 取什么符号？
    1. 证明反过来，每一对 $(\mathbf w,b)$ 都来自某种
       $\theta_{iy}\in(0,1)$ 与 $\pi_1\in(0,1)$ 的选择。因此朴素贝叶斯与
       逻辑回归定义同一组后验，
       只在如何拟合它上不同。
    1. 设训练集的两个类别线性可分（linearly separable）。
       当一个分离的 $(\mathbf w,b)$ 被乘以因子 $t\to\infty$ 时，逻辑回归的条件似然（conditional likelihood）如何变化？
       这对
       $(\mathbf w,b)$ 的最大似然估计意味着什么？带拉普拉斯
       平滑的朴素贝叶斯在同一数据上返回哪一个 $(\mathbf w,b)$？
   :exlabel:`ex_mdl-naive-bayes-discussion-after-eqref-eq`

1. **高斯类条件。** 单个特征满足
   $x\mid y=0\sim\mathcal N(0,1)$ 与 $x\mid y=1\sim\mathcal N(0,4)$，并且两个
   类别的先验都是 $1/2$。
    1. 求出贝叶斯分类器指派给类别 $1$ 的 $x$ 的集合。
       为什么任何关于 $x$ 的阈值都不能产生这一集合？哪一个变换后的
       特征把边界变成一个阈值？
    1. 在 $d$ 维中，带类别特定方差的高斯朴素贝叶斯
       具有类别得分
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       证明两个类别之间的边界是一张没有交叉项 $x_ix_j$ 的二次曲面。
    1. 二维中的两个类别具有相等先验，以及
       类条件 $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ 与
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$，其中
       $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$
       对某个 $0<\rho<1$。证明两个类别得分之差
       是 $2\rho x_1x_2/(1-\rho^2)$，从而贝叶斯分类器恰好在 $x_1x_2>0$ 时指派
       类别 $+$，并且每个单独的得分也
       依赖于 $x_1^2+x_2^2$。两个类别有相同的边缘分布，因此
       即使数据无限，高斯朴素贝叶斯也处于随机水平。在
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ 下，
       $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$（Sheppard 公式）。求
       作为 $\rho$ 的函数的贝叶斯误差（Bayes error），并对
       $\rho=0.1$ 与 $\rho=0.9$ 求值。
   :exlabel:`ex_mdl-naive-bayes-gaussian-boundaries`

1. **文本的两种事件模型。** 词表（vocabulary） $V$ 有四个词
   *goal*、*match*、*vote* 与 *poll*。训练集含有三份
   体育文档，"goal goal match"、"goal match match" 与 "match vote"，
   以及三份政治文档，"vote poll poll"、"vote vote match" 与
   "poll vote"。多项（multinomial）模型把一份文档当作从类别特定的 $V$ 上分布中独立抽取的词序列。
   伯努利模型对 $V$ 中每个词只记录它是否出现在
   文档中。
    1. 用拉普拉斯平滑估计两个模型。对多项
       模型，把一个类别的每个词计数加 $1$，并把 $|V|$ 加到该类别的
       总计数上。对伯努利模型，用 $(n_{iy}+1)/(n_y+2)$ 估计一个
       词出现的概率，其中 $n_{iy}$ 计数
       含有词 $i$ 的类别 $y$ 文档。
    1. 用两个模型给文档 "goal match poll poll" 分类。哪些
       词驱动每一次决策？
    1. 把一份文档与自身连接 $k$ 次。两个模型的对数后验
       几率如何变化？在真实文本中，一个在文档中出现过
       一次的词倾向于再次出现 :cite:`Church.Gale.1995`，这一
       发现由 :numref:`sec_mdl-distributions` 的练习 :exref:`ex_mdl-distributions-word-burstiness`
       再现。这违反了多项模型的哪一条假设？
   :exlabel:`ex_mdl-naive-bayes-two-event-models`

1. [code] **配对比较。** 正文用准确率比较了朴素贝叶斯与 softmax
   回归，`pred` 对 `pred_sr`。
    1. 对逐图像的正确性差做自助法，两个模型使用相同的
       重抽下标，并报告准确率之差的 95% 区间。
    1. 把这一区间的宽度与两个单独
       区间的宽度，以及未配对标准误
       $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$ 相比较。计算两个
       正确性向量的相关系数（correlation），并用它解释配对为何有帮助。
    1. 计数两个模型都做错的测试图像、只有朴素
       贝叶斯做对的，以及只有 softmax 回归做对的。这些计数中哪些
       决定准确率之差？对一个只通过
       纠正朴素贝叶斯的某些错误而与之不同的模型，这张表会是什么样子？
   :exlabel:`ex_mdl-naive-bayes-paired-comparison`

1. **重复与相关的证据。** 两个类别具有相等先验，
   一个二值特征满足 $p(x=1\mid y=1)=0.8$ 与 $p(x=1\mid y=0)=0.2$。
    1. 一条流水线把该特征存储 $k$ 次。求最小的 $k$，
       使朴素贝叶斯对 80% 时候正确的预测声称至少 99.9% 的置信度。
    1. 现在存储两份只部分一致的副本：给定 $y$，第二份
       副本以概率 $q$ 等于第一份，否则是从同一类条件分布中的一次新
       抽取。证明两份
       副本与 $x$ 有相同的边缘分布，因此当两份副本都是 $1$ 时，朴素贝叶斯仍声称
       $16/17\approx0.94$。证明正确
       后验是 $r/(1+r)$，其中 $r=4(0.8+0.2q)/(0.2+0.8q)$，并对
       $q\in\{1,0.75,0.5,0.25,0\}$ 求值。过度计数如何依赖于
       副本的相关？
    1. 证明在 softmax 之前把每个类别得分除以 $T=k$，
       恢复 (a) 中的正确后验。为什么这需要相等先验？
       （先验项也被除以 $k$。）
   :exlabel:`ex_mdl-naive-bayes-duplicated-features`

1. [code] **标签偏移。** 在标签偏移（label shift）
   （:numref:`sec_environment-and-distribution-shift`）下，目标先验
   $p_T(y)$ 与源先验 $p_S(y)$ 不同，而
   $p(\mathbf x\mid y)$ 保持不变。
    1. 证明目标先验下的后验是
       $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$。为什么
       朴素贝叶斯无需重新训练就能使用它？
    1. 构建一个测试集，其中套衫占图像的 90%：全部
       1,000 张测试套衫，以及从其他
       类别中随机抽取的 111 张图像。比较 `pred` 在其上的准确率与 (a) 的
       修正规则的准确率，其中 $p_T(\text{pullover})=0.9$，并且
       对其他每个类别 $p_T(y)=1/90$。
    1. 该修正给套衫得分加上 $\log 9\approx2.2$ 奈特，并从其他类别
       减去 $2.2$。把它与
       `#mdl-naive-bayes-calibration-3` 单元的得分差距相比较，并解释你在 (b) 中测到的
       变化有多大。
   :exlabel:`ex_mdl-naive-bayes-label-shift`

1. [code] **温度缩放。** ● 练习
   :exref:`ex_mdl-naive-bayes-duplicated-features` 表明，把
   类别得分除以 $T=k$，可以撤销特征的 $k$ 重复制。对
   Fashion-MNIST，有效复制未知，而温度
   缩放 :cite:`Guo.Pleiss.Sun.Weinberger.2017` 改为在留出数据上拟合 $T$：后验变成 $s_y(\mathbf x)/T$ 的 softmax。
    1. 在前 $50{,}000$ 张训练图像上重新拟合模型，并通过最小化
       后验在其余 $10{,}000$ 张上的平均负对数似然（negative log-likelihood）来选择
       $T$。为什么 $T$ 不改变
       测试准确率？
    1. 把拟合的 $T$ 应用到同一 $50{,}000$ 图像模型在测试集上的得分，
       并用分箱边缘 $0$、$0.5$、
       $0.7$、$0.9$、$0.99$ 与 $1$，重复
       `#mdl-naive-bayes-calibration-3` 单元的可靠性表。比较平均声称置信度与
       准确率。
    1. 在练习
       :exref:`ex_mdl-naive-bayes-duplicated-features` 的设定中，证明真实数据上得分差距的
       标准差（standard deviation）是模型所预测标准差的 $\sqrt k$ 倍。对套衫/外套、T 恤/衬衫与
       套衫/衬衫这几对，计算这一比值的平方，并与拟合的 $T$ 相比较。
    1. 把练习
       :exref:`ex_mdl-naive-bayes-label-shift` 的先验修正应用到温度缩放后的
       后验，用那里构建的测试集。为什么修正后的先验
       在温度缩放之后改变多得多的预测？
   :exlabel:`ex_mdl-naive-bayes-temperature-scaling`

1. [code] **缺失像素。** 用形状与 `X_test` 相同、对
   可见像素为 `True` 的布尔掩码（mask） `M`，隐藏每张测试
   图像随机一半的像素。
    1. 证明在该模型下，把一个隐藏像素从
       $p(\mathbf x\mid y)$ 中边缘化出去会去掉它的因子，从而
       可见像素的得分是 $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$。
       用两次矩阵乘积实现它，
       `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T`
       加上对数先验，并把准确率与完整
       图像的 71% 相比较。
    1. 改为用 $0$、$1$ 或训练图像的均值填充隐藏像素，
       并用仿射形式打分。从 :eqref:`eq_mdl-naive_bayes_affine` 解释每一个
       准确率；用 $0$ 填充给每个类别的得分加上了什么？
    1. 在隐藏
       像素被设为 $0$ 的图像上，给正文中的 softmax 回归打分。判别式模型缺少生成式模型在 (a) 中所用的哪一种运算？
   :exlabel:`ex_mdl-naive-bayes-missing-pixels`

1. [extended] **生成式与判别式学习。** ●●
   :citet:`Ng.Jordan.2002` 把朴素贝叶斯与逻辑回归相比较，
   后者由练习 :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`
   通过最大化条件
   似然来拟合同一族后验。他们证明朴素贝叶斯参数在样本数对 $d$ 呈对数之后接近其
   总体值。对
   逻辑回归，接近其
   渐近误差（asymptotic error）所需的样本数至多对 $d$ 呈线性，并且在最坏情形下
   也至少对 $d$ 呈线性。在他们的 $15$ 个数据集中的许多个上，朴素贝叶斯
   在小训练集上测试误差更低，逻辑回归
   在大训练集上更低。
    1. 设每个类别至少有 $m$ 个训练样本。用 Hoeffding
       不等式（:numref:`sec_mdl-concentration-generalization`）与联合界（union bound）证明，一个两类模型的
       全部 $2d$ 个未平滑估计 $\hat\theta_{iy}$
       以至少 $1-\delta$ 的概率落在其总体值的 $\varepsilon$ 之内，当
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       对 $d=784$、$\varepsilon=0.05$ 与 $\delta=0.05$ 求该界的值。
    1. 对 $|\hat\theta_{iy}-\theta_{iy}|$ 的一致界本身并不能
       界定类别得分的变化。为什么不能，对那些
       $\theta_{iy}$ 接近 $0$ 或 $1$ 的像素，例如正文中携带最大套衫–外套权重的那个角落像素？要使得分以
       参数的速率收敛，必须对 $\theta_{iy}$
       假设什么？
    1. 把数据限制到套衫与外套。对总训练集体量
       $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ 以及对全部
       $12{,}000$ 张图像，抽取同时含有两个
       类别的随机训练子集，$n=200$ 及以下每个体量抽 $20$ 份，更大的每个
       体量抽 $5$ 份。拟合带拉普拉斯平滑的朴素贝叶斯，以及
       不带权重衰减（weight decay）的逻辑回归。对小的 $n$，训练数据线性
       可分，并且由练习
       :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`c，逻辑
       损失没有极小化点，因此从零初始化运行固定次数的全批量梯度
       步。用 `d2l.plot` 在对数轴上把两个
       分类器的平均测试误差对 $n$ 作图。在
       $n$ 的哪个范围（若有）朴素贝叶斯误差更低？
    1. 用朴素假设成立的合成数据重复 (c)：
       抽取均衡标签，并从
       $\mathrm{Bernoulli}(\theta_{iy})$ 独立采样每个像素，其中 $\theta_{iy}$ 从两个类别的全部训练图像估计。两条学习曲线（learning curve）及其渐近误差如何变化？
    1. :citet:`Ng.Jordan.2002` 的定理 4 用总体模型的得分差距
       落在零附近的概率，界定朴素
       贝叶斯的超额误差（excess error）。对真实像素与 (d) 的
       合成数据比较这一概率，并解释这一比较连同
       (c) 与 (d) 的渐近误差，如何说明两对
       学习曲线。
   :exlabel:`ex_mdl-naive-bayes-generative-vs-discriminative`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/418)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1100)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1101)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1101)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.11]{.kicker}

朴素贝叶斯与生成式对判别式分类器（Naive Bayes and Generative vs. Discriminative Classifiers）<br>**生成式对判别式 · 条件独立 · 拉普拉斯平滑 · 对数几率线性 · 校准与过度自信**
:::
:::

::: {.slide title="10^236 张二值图像，只有 60,000 个训练样本（10^236 Binary Images, Only 60,000 Training Examples）"}
[动机与组合爆炸]{.kicker}

在前面各章中，我们通过对条件标签概率 $p(y \mid \mathbf{x})$ 直接运行梯度下降，在 Fashion-MNIST 上训练了 softmax 回归（$7{,}850$ 个参数，$\approx 83\%$ 准确率）。若我们改为对每个服装类别如何生成其图像 $p(\mathbf{x} \mid y)$ 建模，并经由贝叶斯法则把它反演，会怎样？

- **组合之墙：** 即便把 $d = 28 \times 28 = 784$ 个像素各自简化成一位二值比特 $x_i \in \{0, 1\}$（着墨或空白），也有 $2^{784} \approx 10^{236}$ 张不同的二值图像。
- **不受限制的查找表不可能：** 指定一个任意分布 $p(\mathbf{x} \mid y)$ 每个类别需要 $2^{784} - 1$ 个自由概率，而我们的整个训练集只有 $60{,}000$ 张图像（每个类别 $6{,}000$ 张）。
- **朴素贝叶斯捷径：** 假设一旦类别 $y$ 已知，$d$ 个特征就条件独立——把训练化为计数单像素频率，把预测化为相加对数几率。
:::

::: {.slide title="贝叶斯法则：生成式对判别式路径（Bayes' Rule: Generative vs. Discriminative Routes）"}
[两族分类器]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{y} = \mathop{\mathrm{argmax}}_{y \in \{1,\dots,K\}} p(y \mid \mathbf{x}) = \mathop{\mathrm{argmax}}_{y} p(\mathbf{x} \mid y)\,p(y)$$

- **生成式路径（朴素贝叶斯）：** 对每个类别分别拟合 $p(\mathbf{x} \mid y)$ 与 $p(y)$，再经由贝叶斯分子 $p(y)\prod_i p(x_i \mid y)$ 反演。
- **判别式路径（softmax 回归）：** 跳过对 $p(\mathbf{x} \mid y)$ 建模，通过条件负对数似然直接优化决策边界 $p(y \mid \mathbf{x})$。
:::

::: {.col .fig}
@fig:ch36-prob-gen-vs-disc-route
:::
:::
:::

::: {.slide title="朴素条件独立假设（The Naive Conditional Independence Assumption）"}
[因子化类条件密度]{.kicker}

::: {.cols .vc}
::: {.col}
- **忘掉特征历史：** 朴素贝叶斯假设给定类别 $y$ 时，知道一个特征 $x_i$ 并不能再告诉我们关于任何其他特征 $x_j$ 的更多信息：
  $$p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$$
- **参数的指数级缩减：** 对 $d = 784$ 个二值特征与 $K = 10$ 个类别，每个类别 $2^{784} - 1$ 个参数坍缩成 $784$ 个伯努利频率 $\theta_{iy} = p(x_i = 1 \mid y)$（每个估计到标准误 $\le \frac{0.5}{\sqrt{6000}} \approx 0.0065$）。
- **联合对成对独立：** 成对不相关的特征并不蕴涵联合条件独立（例如，若 $x_1, x_2$ 是公平比特且 $x_3 = x_1 \oplus x_2$，每一对都独立，然而 $p(1,1,1) = 0 \neq \frac{1}{8}$）。
:::

::: {.col .fig}
@fig:mdl-prob-naive-independence
:::
:::
:::

::: {.slide title="算例：手算一个两词垃圾邮件过滤器（Worked Example: A Two-Word Spam Filter by Hand）"}
[相乘的似然比]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{p(\text{spam} \mid \mathbf{x})}{p(\text{ordinary} \mid \mathbf{x})} = \frac{0.4}{0.6} \times \frac{3/4}{1/6} \times \frac{1}{2/6} = \frac{2}{3} \times 4.5 \times 3 = 9$$

- **把证据相乘：** 先验几率（$2/3$）、出现 `"free"`（$\times 4.5$）以及未出现 `"meeting"`（$\times 3.0$）相乘，得到后验几率 $9:1$（$P = 0.90$）。
- **相加的对数几率：** 在对数空间中，把似然比相乘变成把对数几率相加（$-0.41 + 1.50 + 1.10 = +2.20$ 奈特）。
:::

::: {.col .fig}
@fig:ch36-prob-spam-odds
:::
:::
:::

::: {.slide title="最大似然计数与零计数否决（Maximum Likelihood Counting and Zero-Count Vetoes）"}
[拉普拉斯加一平滑]{.kicker}

在条件独立下，训练集对数似然解耦成每个类别 $y$ 与特征 $i$ 各自独立的抛硬币对数似然（其中 $n_y$ 是类别计数，$n_{iy}$ 是类别 $y$ 中该特征激活的计数）：

$$\log P(\mathcal{D} \mid \boldsymbol{\theta}) = \sum_{y=1}^K n_y \log p(y) + \sum_{y=1}^K \sum_{i=1}^d \Bigl[n_{iy}\log\theta_{iy} + (n_y - n_{iy})\log(1 - \theta_{iy})\Bigr]$$

- **原始最大似然估计的零计数病理（$\hat{\theta}_{iy} = n_{iy}/n_y$）：** 每当 $n_{iy} = 0$（例如我们 $4$ 封训练垃圾邮件中的 `"meeting"`），$\hat{\theta}_{iy} = 0$，任何未来带有 $x_i = 1$ 的测试样本对类别 $y$ 都会得到贝叶斯分子 $0$，因此一个特征否决整个类别。
- **拉普拉斯平滑（Beta 后验均值）：** 追加一个假想正例与一个假想负例，得到均匀 $\mathrm{Beta}(1,1)$ 先验下的后验均值：
  $$\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2} \in (0, 1)$$
  有了平滑，一封同时含有 `"free"` 与 `"meeting"` 的邮件得到垃圾邮件概率 $0.32$ 而不是 $0$。
:::

::: {.slide title="在对数空间中防止浮点下溢（Preventing Floating-Point Underflow in Log Space）"}
[相加的类别得分]{.kicker}

在浮点算术中直接把 $d = 784$ 个像素概率 $\prod_{i=1}^{784} p(x_i \mid y)$ 相乘会灾难性地失败：若每个因子是 $1/2$，它们的乘积是 $2^{-784} \approx 10^{-236}$，远低于 `float32` 最小正次正规（subnormal）数（$1.4 \times 10^{-45}$）。取对数把乘积转换成相加的**类别得分**：

$$s_y(\mathbf{x}) = \log p(y) + \sum_{i=1}^d \log p(x_i \mid y), \qquad \hat{y} = \mathop{\mathrm{argmax}}_{y} s_y(\mathbf{x})$$

检查 $10{,}000$ 张 Fashion-MNIST 测试图像上的十进制指数 $\log_{10} = s_y(\mathbf{x}) / \log 10$，确认为何对数空间是必须的：

@!mdl-naive-bayes-test-accuracy-1
:::

::: {.slide title="定理：伯努利朴素贝叶斯是线性分类器（Theorem: Bernoulli Naive Bayes Is a Linear Classifier）"}
[对数几率权重矩阵与偏置]{.kicker}

对二值特征 $x_i \in \{0, 1\}$，我们可以写 $\log p(x_i \mid y) = x_i \log\theta_{iy} + (1 - x_i)\log(1 - \theta_{iy})$。把乘以 $x_i$ 的项与不依赖于 $x_i$ 的项收集起来，揭示每个类别得分都是 **$\mathbf{x}$ 的仿射函数**：

$$s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y, \qquad w_{iy} = \log\frac{\theta_{iy}}{1 - \theta_{iy}}, \qquad b_y = \log p(y) + \sum_{i=1}^d \log(1 - \theta_{iy})$$

- **与 softmax 回归相同的架构：** 伯努利朴素贝叶斯存储一个 $10 \times 784$ 权重矩阵 $\mathbf{W}$（其中 $w_{iy}$ 是像素 $i$ 在类别 $y$ 中着墨的对数几率）以及一个 $10$ 元偏置向量 $\mathbf{b}$（其中 $b_y$ 是一张全空白图像的对数得分）。
- **与逻辑回归的二类等价：** 对 $K = 2$ 个类别，$p(y = 1 \mid \mathbf{x}) = \operatorname{sigmoid}\bigl((\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + b_1 - b_0\bigr)$。
- **高斯朴素贝叶斯边界：** 对连续的 $x_i \mid y \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$，共享方差（$\sigma_{iy}^2 = \sigma_i^2$）消去二次 $x_i^2$ 项，产生一条**线性**边界，而类别特定方差产生一张没有交叉项 $x_i x_j$ 的**对角二次**边界。
:::

::: {.slide title="生成式对判别式超平面的几何（Geometry of Generative vs. Discriminative Hyperplanes）"}
[相关特征为何倾斜边界]{.kicker}

::: {.cols .vc}
::: {.col}
- **同一线性假设类（hypothesis class），不同拟合：** 为什么完全同一模型族中的两个线性分类器会达到不同的错误率？
- **朴素生成式拟合（左，$19\%$ 误差）：** 当特征 $x_1, x_2$ 在每个类别内相关时，真实点云沿对角线倾斜。高斯朴素贝叶斯拟合轴对齐椭圆（$\operatorname{Cov} = \operatorname{diag}$），再经由贝叶斯法则反演这些误设的椭圆，把超平面放在错误的角度上。
- **直接判别式拟合（右，$7\%$ 误差）：** 直接拟合 $p(y \mid \mathbf{x})$ 使超平面与相关倾斜对齐，达到贝叶斯最优错误率。
:::

::: {.col .fig}
@fig:mdl-prob-naive-genvdisc
:::
:::
:::

::: {.slide title="用四行代码在 Fashion-MNIST 上训练朴素贝叶斯（Training Naive Bayes on Fashion-MNIST in Four Lines）"}
[代码中的单遍计数]{.kicker}

把 Fashion-MNIST 二值化之后（灰度强度 $> 0$ 处 $x_i = 1$，总体着墨比例为 $0.50$），拟合全部 $7{,}850$ 个参数只需一遍计数，零次梯度步：

@naive-bayes-train

- **为何拉普拉斯平滑不可商量：** 运动鞋在训练期间从未把画面顶部附近的 $57$ 个像素着墨，并且 $5$ 张测试图像把一个其真实类别在 $6{,}000$ 个训练样本中从未着墨的像素着了墨——若没有 $+1 / +2$ 伪计数，这 $5$ 张全部会对其真实类别得到得分 $-\infty$。
:::

::: {.slide title="学到的类别模板对生成的像素样本（Learned Class Templates vs. Generated Pixel Samples）"}
[生成式模型记住与忘掉什么]{.kicker}

::: {.cols}
::: {.col}
**逐像素类别模板（$\hat{\theta}_{iy}$）**
@!naive-bayes-templates
:::

::: {.col}
**独立像素硬币样本**
@!mdl-naive-bayes-templates-and-samples-1
:::
:::

- **模板反映数据边缘分布：** 左边每个模板恰好是 $6{,}000$ 张训练图像的逐像素平均；任何匹配数据边缘分布的模型都有完全相同的模板。
- **样本暴露独立性谬误：** 以概率 $\hat{\theta}_{iy}$ 抛 $784$ 枚独立硬币（右）产生带斑点、参差的边缘，因为相邻边界像素并不协调。
:::

::: {.slide title="在真实服装上量化独立性失败（Quantifying the Independence Failure on Real Garments）"}
[行切换与成对下摆相关]{.kicker}

我们可以既在全局上（沿每条水平扫描线计数着墨到背景的切换），也在局部上（套衫底部下摆第 $26$ 行、第 $14$ 与 $15$ 列两个相邻像素）度量条件独立的失败：

@!mdl-naive-bayes-templates-and-samples-2

@!mdl-naive-bayes-checking-the-assumption

- **几乎是被记录两次的一个特征：** 每个下摆像素在 $55\%$ 的套衫中着墨。独立性预测两者在 $0.55^2 = 30\%$ 的套衫中一起着墨，而在真实数据中两者在 **$54\%$** 的套衫中一起着墨。
:::

::: {.slide title="向量化推理与自助法误差条（Vectorized Inference and Bootstrap Error Bars）"}
[70.6% +/- 0.9% 测试准确率]{.kicker}

使用仿射形式 $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$，一次矩阵乘法 `X_test @ W.T + b` 给全部 $10{,}000$ 张测试图像分类，而 $1{,}000$ 次自助法重抽验证二项标准误：

@!naive-bayes-predict

@!mdl-naive-bayes-calibration-1

- **高偏差、近零过拟合缺口：** 训练准确率（$71.7\%$）只比测试准确率（$70.6\% \pm 0.9\%$）高大约 $1$ 个百分点。再收集更多训练数据修不好剩下的 $29\%$ 误差——瓶颈是独立性假设的**偏差**。
:::

::: {.slide title="正面交锋：朴素贝叶斯对 softmax 回归（Head-to-Head: Naive Bayes vs. Softmax Regression）"}
[同一线性族，不同目标]{.kicker}

$71\%$ 是否是任何线性超平面分类器在二值化 $28 \times 28$ 像素上能做到的最好？在完全相同的二值向量 $\mathbf{X}$ 上，通过最小化交叉熵 $-\sum_i \log p(y_i \mid \mathbf{x}_i)$ 训练 softmax 回归，就能判定这个问题：

@!mdl-naive-bayes-confusions-and-weights-2

- **同一模型族内 $12$ 个百分点的跃升：** softmax 回归达到 **大约 $83\%$** 的准确率，并把套衫$\leftrightarrow$外套混淆大约减半（大约 $300$ 对 $614$），因为判别式梯度下降联合调整权重，以避免对相关像素斑块重复计数。
:::

::: {.slide title="跨服装组分析混淆矩阵（Analyzing the Confusion Matrix across Garment Groups）"}
[计数最吃力的地方]{.kicker}

抽出 $10 \times 10$ 混淆矩阵 $N_{ij}$（其中列 $j$ 是真实类别，行 $i$ 是预测类别）的六个最大非对角条目，指出朴素贝叶斯在何处丢掉那 $12$ 个点：

@!mdl-naive-bayes-confusions-and-weights-1

- **两大混淆簇：** 四件长袖/上身服装（外套、套衫、衬衫、T 恤）与三个鞋类（凉鞋、运动鞋、短靴）占了绝大多数错误，衬衫只在 **$17\%$** 的时候被认出。
- **独特轮廓仍然容易：** 具有独特空间足迹的类别，例如裤子（$91\%$）与运动鞋（$89\%$），即便靠独立像素计数也能干净分开。
:::

::: {.slide title="可视化对数几率判别权重（Visualizing the Log-Odds Discriminant Weights）"}
[解读 w_pullover - w_coat]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性对数几率差（$\mathbf{w}_{\text{pullover}} - \mathbf{w}_{\text{coat}}$）：** 当像素 $i$ 着墨（$x_i = 1$）而不是空白（$x_i = 0$）时，它把套衫与外套之间的对数几率移动 $w_{i,\text{pullover}} - w_{i,\text{coat}}$ 奈特。
- **为何蓝色躯干（$-1$ 奈特）在着墨时并不投外套：** 躯干像素在 $\approx 99.0\%$ 的套衫与 $\approx 99.6\%$ 的外套中着墨，因此看到一个着墨的躯干像素把对数比移动 $\log\frac{0.990}{0.996} \approx -0.006$ 奈特。$-1$ 奈特的权重来自 $-\log\frac{1-0.990}{1-0.996}$：它是躯干像素被留作*空白*时的惩罚。
- **决策发生在红色两侧：** 外侧袖子与肩部像素驱动着墨服装上的实际分离。
:::

::: {.col .fig}
@!mdl-naive-bayes-confusions-and-weights-3
:::
:::
:::

::: {.slide title="校准审核：99.2% 置信度对 70.6% 准确率（Calibration Audit: 99.2% Confidence vs. 70.6% Accuracy）"}
[期望校准误差（ECE）]{.kicker}

对类别得分取指数并归一化，恢复模型的后验概率 $p(y \mid \mathbf{x}) = \frac{\exp s_y(\mathbf{x})}{\sum_{y'} \exp s_{y'}(\mathbf{x})}$。把 $10{,}000$ 个测试预测分进置信度分箱，暴露出严重的**过度自信**：

@!mdl-naive-bayes-calibration-3

::: {.d2l-note .warn}
**92% 的测试图像声称 $\ge 99.9\%$ 置信度（`1.000`）：** 在整个测试集上，最高两个类别得分之间的中位差距是 **$60$ 奈特**（$e^{-60} \approx 10^{-26}$），产生期望校准误差 $\mathrm{ECE} = 0.29$（相比之下 softmax 回归 $< 0.03$）。
:::
:::

::: {.slide title="相关特征为何造成极端过度自信（Why Correlated Features Cause Extreme Overconfidence）"}
[重复证据定理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log\frac{p_{\mathrm{NB}}(y=1 \mid \mathbf{x})}{p_{\mathrm{NB}}(y=0 \mid \mathbf{x})} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$$

- **复制把对数几率乘以 $k$：** 当一条似然比 $r = 4$（真实准确率 $80\%$）的线索被复制 $k = 5$ 次时，朴素贝叶斯报告几率 $4^5 = 1024$（$99.9\%$ 置信度）。
- **修正：** 在相等先验下，用 $T = k$ 做温度缩放 $s_y(\mathbf{x})/T$，恢复已校准的对数几率，而不改变类别排序。
:::

::: {.col .fig}
@fig:ch36-prob-dup-evidence
:::
:::
:::

::: {.slide title="事后修正：温度缩放与标签偏移（Post-Hoc Repair: Temperature Scaling and Label Shift）"}
[不重新训练就修好概率]{.kicker}

两项操作调整在测试时修好朴素贝叶斯概率，而不触碰 $7{,}840$ 个学到的像素频率 $\hat{\theta}_{iy}$：

- **1. 温度缩放（$p_T(y \mid \mathbf{x}) = \operatorname{softmax}\bigl(s_y(\mathbf{x})/T\bigr)$）：** 把每个类别得分除以单个标量温度 $T > 1$（通过最小化留出验证划分上的负对数似然来拟合），把 $60$ 奈特的得分差距缩回已校准的对数几率，而不改变 $\operatorname{argmax}_y s_y(\mathbf{x})$。对相等先验下的 $k$ 个重复特征，令 $T = k$ 恢复精确后验。
- **2. 零重新训练的标签偏移适应：** 若部署类别先验 $p_T(y)$ 与训练先验 $p_S(y)$ 不同，而 $p(\mathbf{x} \mid y)$ 保持固定（*标签偏移*），生成式分类器一行就能更新它的偏置：
  $$s_y^{\mathrm{target}}(\mathbf{x}) = s_y^{\mathrm{source}}(\mathbf{x}) + \log\frac{p_T(y)}{p_S(y)}$$
  （注意温度缩放必须在加上先验偏移*之前*应用，以免 $60$ 奈特的特征之和淹没 $2.2$ 奈特的先验偏移。）
:::

::: {.slide title="生成式分类器何时获胜：缺失特征（Where Generative Classifiers Win: Missing Features）"}
[精确的解析边缘化]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(\mathbf{x}_{\mathcal{V}} \mid y) = \Biggl[\prod_{i \in \mathcal{V}} p(x_i \mid y)\Biggr] \prod_{j \in \mathcal{U}} \underbrace{\sum_{x_j \in \{0,1\}} p(x_j \mid y)}_{=\,1} = \prod_{i \in \mathcal{V}} p(x_i \mid y)$$

- **精确边缘化：** 把被遮挡像素 $j \in \mathcal{U}$ 求和出去，不过是从得分 $s_y(\mathbf{x}_{\mathcal{V}}) = \log p(y) + \sum_{i \in \mathcal{V}} \log p(x_i \mid y)$ 中丢掉它们的因子。
- **零填补陷阱：** 在 $\mathbf{w}_y^\top\mathbf{x} + b_y$ 中令 $x_j = 0$，会经由 $b_y = \log p(y) + \sum_j \log(1-\theta_{jy})$ 把被遮挡像素当作观测到的空白背景。
:::

::: {.col .fig}
@fig:ch36-prob-missing-pixels
:::
:::
:::

::: {.slide title="Ng 与 Jordan（2002）的样本复杂度交叉（The Ng & Jordan (2002) Sample-Complexity Crossover）"}
[O(log d) 对 O(d) 学习曲线]{.kicker}

::: {.cols .vc}
::: {.col}
- **小 $n$（朴素贝叶斯可以赢）：** 因为 $1\text{D}$ 像素频率解耦，对 $2d$ 个参数的联合界只需 $n = O(\log d)$ 个样本就能到达其渐近地板（低方差、较高偏差）。
- **大 $n$（判别式赢）：** 逻辑/softmax 回归拟合 $d$ 个耦合权重，可能需要 $n = O(d)$ 个样本，但到达更低的渐近误差。在完整 Fashion-MNIST 训练集上：大约 $83\%$ 对 $71\%$ 准确率。
- **这些曲线是该定理的示意图。** 它们是否以及在何处于 Fashion-MNIST 上交叉，留作练习。
:::

::: {.col .fig .big}
@fig:ch36-prob-ng-jordan-crossover
:::
:::
:::

::: {.slide title="生成式对判别式分类器比较（Generative vs. Discriminative Classifiers Compared）"}
[正面交锋综合]{.kicker}

| 维度 | 伯努利朴素贝叶斯（生成式） | 逻辑 / softmax 回归（判别式） |
| :--- | :--- | :--- |
| **概率目标** | 联合似然 $\prod_i p(\mathbf{x}_i \mid y_i)\,p(y_i)$ | 条件似然 $\prod_i p(y_i \mid \mathbf{x}_i)$ |
| **决策得分 $s_y(\mathbf{x})$** | 仿射 $\mathbf{w}_y^\top \mathbf{x} + b_y$（$w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$） | 仿射 $\mathbf{w}_y^\top \mathbf{x} + b_y$（由随机梯度下降（SGD）直接拟合） |
| **训练算法** | 单遍闭式（closed form）计数（$O(nd)$） | 跨轮的迭代梯度优化 |
| **样本复杂度** | 到达渐近地板需 **$O(\log d)$** 个样本 | 到达渐近地板需 **$O(d)$** 个样本 |
| **渐近准确率（$n \gg d$）** | 较低（Fashion-MNIST 上 $70.6\%$；高偏差） | 较高（Fashion-MNIST 上 $\approx 83\%$；低偏差） |
| **概率校准** | 严重过度自信（$\mathrm{ECE} = 0.29$；重复计数） | 校准良好（$\mathrm{ECE} < 0.03$） |
| **测试时缺失特征** | 精确闭式边缘化（丢掉因子） | 没有边缘化规则；需要填补 |
:::

::: {.slide title="概念检查：朴素贝叶斯与校准（Concept Check: Naive Bayes and Calibration）"}
[检验你的理解]{.kicker}

1. **伯努利朴素贝叶斯能学会异或吗？** 设在四个二值点 $(0,0), (0,1), (1,0), (1,1)$ 上 $y = x_1 \oplus x_2$。为什么没有任何伯努利朴素贝叶斯参数 $\theta_{iy} \in (0, 1)$ 的选择能把全部四个点分对？
2. **对着强先验的重复线索：** 两个类别的先验几率为 $\frac{\pi_1}{\pi_0} = \frac{1}{5}$。一个二值特征 $x=1$ 的似然比为 $r = \frac{p(x=1\mid y=1)}{p(x=1\mid y=0)} = 4$，流水线把 $x$ 复制三次（$k = 3$）。真实后验预测哪个类别，朴素贝叶斯预测哪个类别？
3. **为何零填充不是边缘化：** 在仿射得分 $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$ 中，为什么把被遮挡像素设为 $x_i = 0$，并不能把 $x_i$ 从 $p(\mathbf{x} \mid y)$ 中边缘化出去？
:::

::: {.slide title="概念检查：朴素贝叶斯与校准（续）（Concept Check: Naive Bayes and Calibration (cont.)）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 伯努利朴素贝叶斯产生仿射对数几率得分 $(\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + (b_1 - b_0)$，其决策边界是一张单独的直超平面，而异或不是线性可分的（事实上每个边缘频率 $\hat{\theta}_{iy} = 1/2$，使每个权重 $w_{iy} = \log 1 = 0$）。
2. 真实后验几率是 $\frac{1}{5} \times 4 = \frac{4}{5} < 1$，预测**类别 $0$**（$p(y=1\mid x=1) = 4/9 \approx 44\%$）。朴素贝叶斯计算几率 $\frac{1}{5} \times 4^3 = \frac{64}{5} = 12.8 > 1$，把预测翻到**类别 $1$**，并声称 $92.8\%$ 的置信度。
3. 因为 $b_y = \log p(y) + \sum_{j=1}^d \log(1 - \theta_{jy})$ 已经对每个像素包含 $\log(1 - \theta_{iy})$，令 $x_i = 0$ 是把像素 $i$ 当作**观测到的空白背景**来打分（$p(x_i=0\mid y) = 1-\theta_{iy}$），而不是丢掉像素 $i$ 的因子（$1$）。
:::
:::

::: {.slide title="小结：朴素贝叶斯与生成式分类（Summary: Naive Bayes and Generative Classification）"}
[要点]{.kicker}

| 概念 | 数学形式 | 统计学与深度学习中的角色 |
| :--- | :--- | :--- |
| **生成式贝叶斯法则** | $\hat{y} = \operatorname{argmax}_y p(\mathbf{x} \mid y)\,p(y)$ | 把类条件数据模型反演成分类器 |
| **朴素因子化** | $p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$ | 把每个类别 $2^d - 1$ 个表项坍缩成 $d$ 个独立边缘分布 |
| **拉普拉斯平滑** | $\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2}$（$\mathrm{Beta}(1,1)$ 均值） | 防止未见过的特征–类别组合（$n_{iy} = 0$）否决类别 $y$ |
| **对数几率仿射得分** | $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$，$w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$ | 证明伯努利朴素贝叶斯是 softmax 族中的线性分类器 |
| **重复证据偏差** | $\log\text{odds}_{\mathrm{NB}} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$ | 相关特征把对数几率相乘，膨胀置信度（$\mathrm{ECE} = 0.29$） |
| **Ng–Jordan 权衡** | 朴素贝叶斯：$O(\log d)$ 个样本；逻辑回归：$O(d)$ | 生成式计数在小 $n$ 时收敛更快；判别式 SGD 在大 $n$ 时获胜 |
:::
