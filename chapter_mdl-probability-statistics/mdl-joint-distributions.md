# 联合分布与变换（Joint Distributions and Transformations）
:label:`sec_mdl-joint-distributions`

在 :numref:`sec_mdl-random_variables` 里，我们把半径为 $1$ 的板上的飞镖，收成单独一个数：它到中心的距离 $R$，其密度（density）为 $2r$。然而飞镖实际落在一个点上，既有水平坐标 $X$，也有竖直坐标 $Y$。我们在机器学习（machine learning）里建模的大多数量，都像这样成组出现。一张图像由成千上万个像素（pixel）组成，它们的取值彼此依赖；每一个监督学习（supervised learning）问题，都把一个输入与一个目标配成一对。只知道每个变量各自的密度并不够，因为分开的密度对变量如何一起变动什么也没说。

两个问题引导本节。第一个是：一个变量能告诉我们另一个变量的什么。若飞镖落在板的靠近顶部处，即 $Y=0.9$，则 $X$ 必须落在中心线的 $0.44$ 以内，因此观测到 $Y$ 确实告诉我们一些关于 $X$ 的事。然而出人意料的是，我们会发现，无论 $Y$ 是什么，我们对 $X$ 最好的单一猜测仍然是 $0$，并且两个坐标之间的协方差（covariance）为零。相依（dependence）、可预测性（predictability）与相关系数（correlation）是三个不同的想法，我们需要这一对变量的联合密度（joint density），才能把它们分开。第二个问题是：当我们变换一个随机变量（random variable）时，密度会发生什么，例如神经网络（neural network）的一层作用在它的输入上，或一个采样器（sampler）重塑均匀（uniform）噪声。我们已经看到，飞镖的距离可以从均匀变量 $U$ 抽成 $R=\sqrt U$，而取平方根把平坦的密度变成线性密度 $2r$。显然，变换对密度所做的，远不止给它的轴重新贴标签。

本节的三个结果，将在本书后文承担绝大部分工作：全方差定律（law of total variance） :eqref:`eq_mdl-tower`，作为最优平方误差预测器的条件均值（conditional mean） :eqref:`eq_mdl-best_predictor`，以及换元（change of variables）公式 :eqref:`eq_mdl-cov_density`。协方差矩阵（covariance matrix），以及“相关系数是一个余弦”这一几何注记，初读时尽可略过。


```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-joint-distributions-joint-distributions-and-transformations-2}
rng = np.random.default_rng()
```

## 联合密度与条件密度（Joint and Conditional Densities）

关于一对连续随机变量，我们可能想问的一切，都由一个二元函数捕获。让我们定义这个函数，再看如何从它抽出三个本质的量：一个坐标单独的分布，观测到另一个坐标之后这一个坐标的分布，以及给定另一个时这一个的平均，也就是回归模型（regression model）所估计的那个量。

### 联合密度与边缘密度（Joint and Marginal Densities）

正如一维密度度量短区间上单位长度的概率（probability），它的二维对应物度量小正方形上单位面积的概率。一对 $(X,Y)$ 的*联合密度*（joint density） $p_{X,Y}$，把落在 $(x,y)$ 处边长为 $\epsilon$ 的小正方形里的概率，近似地给成面积乘以密度，

$$
P\bigl(X\in[x,x+\epsilon],\ Y\in[y,y+\epsilon]\bigr)\approx\epsilon^2\,p_{X,Y}(x,y).
$$

与一维一样，用这样的正方形铺满平面上的区域 $\mathcal D$，就得到我们取作正式定义的性质：$p_{X,Y}\ge0$，并且 $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$，因此联合密度在整个平面下方的总体积等于 $1$。对 $n$ 个变量，同一定义用 $n$ 维盒子与 $n$ 重积分成立。

对我们的飞镖，单位圆盘的每一部分同样可能，板的面积为 $\pi$，因此联合密度在圆盘内是 $p_{X,Y}(x,y)=1/\pi$，在圆盘外是 $0$。注意，即便这份密度在圆盘上是平坦的，它也不能写成一个 $x$ 的函数乘以一个 $y$ 的函数：板的圆形边缘把两个坐标绑在一起。

我们常常知道一份联合密度，却只关心一个坐标单独的分布，称为它的*边缘分布*（marginal distribution）。一条薄的竖直条带 $X\in[x,x+\epsilon]$ 的概率大约是 $\epsilon\,p_X(x)$。把那条条带沿 $y$ 切成小正方形，并把它们的概率加起来，得到

$$
\epsilon\,p_X(x) \approx \sum_i P\bigl(X\in[x,x{+}\epsilon],\ Y\in[\epsilon i,\epsilon(i{+}1)]\bigr)
                 \approx \sum_i \epsilon^{2}\,p_{X,Y}(x,\epsilon i).
$$

约去一个因子 $\epsilon$，并把剩下的和认作关于 $y$ 的黎曼和（Riemann sum），我们得到

$$
p_X(x) = \int_{-\infty}^\infty p_{X, Y}(x, y)\,dy.
$$
:eqlabel:`eq_mdl-marginal`

用文字说，$x$ 处的边缘密度（marginal density）是联合密度沿 $x$ 处那条竖直条带积上去，如 :numref:`fig_mdl-prob-marginal` 所示：我们只是把不需要的变量*积掉*（integrate out）。对飞镖，$x$ 处的竖直条带从 $-\sqrt{1-x^2}$ 横穿到 $\sqrt{1-x^2}$，给出

$$
p_X(x)=\int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}}\frac1\pi\,dy=\frac2\pi\sqrt{1-x^2},
\qquad -1\le x\le 1,
$$

它描出一条半圆。作为快速检查，$\int_{-1}^1\sqrt{1-x^2}\,dx$ 是单位圆盘一半的面积 $\pi/2$，因此 $p_X$ 确实积分为 $1$。即便联合密度是平坦的，边缘密度却是弯曲的：穿过板中央的竖直条带，比靠近边缘的那条更长。

![一份连续联合密度 $p_{X,Y}(x,y)$，由其等高线表示，并突出 $x$ 处的一条竖直条带。把联合密度沿那条条带对所有 $y$ 积上去，给出下方沿 $\mathit{x}$ 轴画出的边缘密度 $p_X(x)$ 的高度。把条带扫过 $x$，就描出整条边缘密度。](../img/mdl-prob-marginal.svg)
:label:`fig_mdl-prob-marginal`

### 条件密度与独立性（Conditional Densities and Independence）

一旦我们观测到 $Y=y$，对 $X$ 的密度应当如何改变？对离散变量，答案就是 $P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$。然而对连续密度，那个公式是用零去除零，因为 $P(Y=y)=0$。出路与当初定义密度时所用的极限论证相同：我们以一条薄的水平条带 $Y\in[y,y+\epsilon]$ 为条件，它具有正的概率，再让条带收缩。把正方形近似用到分子，并把单变量法则用到分母，得到

$$
P\bigl(X\in[x,x+\epsilon]\bigm| Y\in[y,y+\epsilon]\bigr)
\approx\frac{\epsilon^2\,p_{X,Y}(x,y)}{\epsilon\,p_Y(y)}
=\epsilon\,\frac{p_{X,Y}(x,y)}{p_Y(y)}.
$$

在条带内部，一个短的 $x$ 区间的概率，是它的长度 $\epsilon$ 乘以 $p_{X,Y}(x,y)/p_Y(y)$。那个比值是给定 $Y=y$ 时 $X$ 的单位长度概率，因此我们把*条件密度*（conditional density）定义为

$$
p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}, \qquad p_Y(y) > 0.
$$
:eqlabel:`eq_mdl-cond_density`

对每一个满足 $p_Y(y)>0$ 的固定 $y$，这是关于 $x$ 的一份合法密度：它非负，并且由边缘法则 :eqref:`eq_mdl-marginal`，它积分为 $p_Y(y)/p_Y(y)=1$。几何上，我们沿水平线 $Y=y$ 切开联合密度，并把那个截面重新缩放到单位面积。对飞镖，水平线 $Y=y$ 沿弦 $[-\sqrt{1-y^2},\sqrt{1-y^2}]$ 切开板，因此

$$
p_{X\mid Y}(x\mid y)=\frac{1/\pi}{(2/\pi)\sqrt{1-y^2}}=\frac{1}{2\sqrt{1-y^2}}
\qquad\textrm{for } |x|\le\sqrt{1-y^2}.
$$

给定 $Y=y$，水平位置 $X$ 沿高度 $y$ 处的弦均匀分布。因为那条弦随 $|y|$ 增大而缩短，观测到 $Y$ 会改变 $X$ 的分布。

重排 :eqref:`eq_mdl-cond_density` 给出*链式法则*（chain rule） $p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$。把联合密度按两种方式写出，$p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$，再对 $p_{X\mid Y}$ 求解，就得到*密度的贝叶斯法则*（Bayes' rule for densities），

$$
p_{X\mid Y}(x\mid y) = \frac{p_{Y\mid X}(y\mid x)\,p_X(x)}{p_Y(y)}.
$$
:eqlabel:`eq_mdl-bayes_density`

正如贝叶斯定理（Bayes' theorem）在 :numref:`sec_prob` 里对离散变量所做的那样，这条恒等式把“$Y$ 如何由 $X$ 生成”的模型，变成看见 $Y$ 之后关于 $X$ 的分布。

在观测到 $Y$ 并不告诉我们关于 $X$ 的任何新信息这一特殊情形，即每当 $p_Y(y)>0$ 就有 $p_{X\mid Y}(x\mid y)=p_X(x)$ 时，我们称这两个变量*独立*（independent），并写作 $X\perp Y$。由链式法则，独立性（independence）等价于说联合密度分解，$p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$（相差一个概率为零的集合）：乘以 $p_Y(y)$ 走一个方向，除以它走另一个方向。

直观上，独立性意味着 $X$ 的条件密度在每一个高度 $y$ 处都是同一个关于 $x$ 的函数，具有相同的位置与相同的形状。考虑单位正方形 $[0,1]^2$ 上的联合密度 $p_{X,Y}(x,y)=4xy$。它的边缘密度是 $p_Y(y)=\int_0^1 4xy\,dx=2y$，从而给出 $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$，与 $y$ 无关，因此 $X\perp Y$。飞镖是相反的情形：它的条件密度在每一个 $y$ 处都是均匀的，却生活在一条长度依赖于 $y$ 的弦上。

如 :numref:`fig_mdl-prob-conditional-slice` 所示，具有相同形状并不足以保证独立。对一对相关的变量，三个高度处的条件密度共享同一形状，但中心发生了平移，因此这一对是相依的；只有当联合密度分解时，三条切片才重合。

![条件化（conditioning）即切片。左：一份联合密度，以及 $y_0=-1,0,1$ 处的三条水平切片。右：每一条切片重新归一化到单位面积，就是条件密度 $p(x\mid y_0)$。上：一对相关的变量；三条条件密度形状相同但中心平移，因此条件密度依赖于 $y_0$，这一对是相依的。下：一对联合密度可分解的变量；三条条件密度重合，这就是独立性。](../img/mdl-prob-conditional-slice.svg)
:label:`fig_mdl-prob-conditional-slice`

独立性也给出和的密度的一条干净公式。当 $X\perp Y$ 时，一对 $(X,X+Y)$ 在 $(x,s)$ 处的联合密度是 $p_X(x)\,p_Y(s-x)$，再经由 :eqref:`eq_mdl-marginal` 把 $x$ 积掉，就留下*卷积*（convolution） $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$。

### 条件期望（Conditional Expectation）
:label:`subsec_mdl-conditional-expectation`

回归模型从输入预测目标。为了与上一小节保持一致，我们仍把 $X$ 当作目标、把 $Y$ 当作观测到的输入（而正文把这一对按相反次序写出）。用平方损失（squared loss）训练，是在寻找一个函数 $h$，使 $\mathbb{E}[(X-h(Y))^2]$ 尽可能小。哪个函数最好？在任何薄条带 $Y\approx y$ 内部，模型必须对一整片可能的目标预测单独一个数。对任何随机变量 $X$，在均方距离下离它最近的常数 $c$ 是它的均值（mean） $\mu_X$，因为把平方在 $\mu_X$ 附近展开给出 $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$。这提示我们预测每一条条带内部 $X$ 的平均。相应地，给定 $Y=y$ 时 $X$ 的*条件期望*（conditional expectation）是条件密度的均值，

$$
\mathbb{E}[X\mid Y{=}y] = \int x\,p_{X\mid Y}(x\mid y)\,dx.
$$
:eqlabel:`eq_mdl-cond_exp`

它就是所有满足 $Y=y$ 的结果当中 $X$ 的平均。随着 $y$ 变化，$\mathbb{E}[X\mid Y{=}y]$ 描出 $y$ 的一个函数；在随机变量 $Y$ 处求值，它变成一个只依赖于 $Y$ 的随机变量 $\mathbb{E}[X\mid Y]$。同一条条带平均对任何函数 $g$ 定义 $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$。因为因子 $h(Y)$ 在每一条条带内部是常数，它直接从条件期望里提出来：

$$
\mathbb{E}[h(Y)\,g(X,Y)\mid Y]=h(Y)\,\mathbb{E}[g(X,Y)\mid Y].
$$

类似地，$X$ 在一条条带内部的散布是*条件方差*（conditional variance） $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$，它就是把 :numref:`sec_mdl-random_variables` 的计算方差恒等式用到每一条条带内部。

直观上，把条带平均再平均，应当恢复总体平均，而总体方差（variance）应当拆成条带内部的散布加上条带之间的散布。两句话都成立，而第二句原来特别有用。

**命题（全期望定律与全方差定律）。** *设 $X,Y$ 具有联合密度，并设 $X$ 具有有限方差（对离散对，同样的恒等式在把积分换成求和后成立）。则*

$$
\begin{aligned}
\mathbb{E}[X] &= \mathbb{E}\bigl[\mathbb{E}[X\mid Y]\bigr], \\
\textrm{Var}(X) &= \mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr] + \textrm{Var}\bigl(\mathbb{E}[X\mid Y]\bigr).
\end{aligned}
$$
:eqlabel:`eq_mdl-tower`

**证明。** 对第一条恒等式，即全期望定律（law of total expectation），亦即所谓的*塔性质*（tower property），写出内层期望（expectation），并应用链式法则 $p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$，把条带重新拼成联合密度：

$$
\mathbb{E}\bigl[\mathbb{E}[X\mid Y]\bigr]
 = \int\!\Bigl(\int x\,p_{X\mid Y}(x\mid y)\,dx\Bigr)p_Y(y)\,dy
 = \iint x\,p_{X,Y}(x,y)\,dx\,dy
 = \mathbb{E}[X].
$$

满足 $p_Y(y)=0$、从而条件密度没有定义的那些 $y$ 值，对两边都没有贡献，因为 $Y$ 落在那里的概率为零。把 $x$ 换成 $g(x,y)$ 的同一计算给出 $\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$。对第二条恒等式，把右端两项都展开。把塔性质用到 $X^2$ 上给出

$$
\begin{aligned}
\mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr]
&=\mathbb{E}\bigl[\mathbb{E}[X^2\mid Y]\bigr]-\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr] \\
&=\mathbb{E}[X^2]-\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr].
\end{aligned}
$$

把 $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$（:numref:`sec_mdl-random_variables`）用到随机变量 $\mathbb{E}[X\mid Y]$ 上，由塔性质它的均值是 $\mathbb{E}[X]$，给出

$$
\textrm{Var}\bigl(\mathbb{E}[X\mid Y]\bigr)
=\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr]-\mathbb{E}[X]^2 .
$$

把两行相加，中间项 $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ 消去，留下 $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$。
$\blacksquare$

第二条恒等式常称为 *Eve 定律*（Eve's law），得名于其右端的模式 E、V、V、E。它把 $X$ 的总方差拆成两块：每一条条带内部的平均方差，知道 $Y$ 永远无法去掉它；以及条带平均本身的方差，这是 $Y$ 所解释的那一部分。统计学家用这一分解，把数据中的变异归因于各组，名之为方差分析（analysis of variance）。正如我们现在所表明的，同一分解也解决了我们的回归问题。

**命题（条件均值是最优的平方误差预测器）。** *设 $X$ 具有有限方差，并设 $h$ 是任何满足 $\mathbb{E}[h(Y)^2]<\infty$ 的函数。则*

$$
\mathbb{E}\bigl[(X-h(Y))^2\bigr]
=\mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr]
+\mathbb{E}\bigl[(\mathbb{E}[X\mid Y]-h(Y))^2\bigr].
$$
:eqlabel:`eq_mdl-best_predictor`

**证明。** 记 $m(Y)=\mathbb{E}[X\mid Y]$，并把预测误差拆成两部分，$X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$。平方产生两个平方项与一个交叉项，只有交叉项需要小心。第一个平方的期望由塔性质是 $\mathbb{E}[\textrm{Var}(X\mid Y)]$。交叉项 $2(X-m(Y))(m(Y)-h(Y))$ 的条件均值为零：因子 $m(Y)-h(Y)$ 只依赖于 $Y$，并从条带平均里提出来，留下 $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$。由塔性质，它的总体均值也是零。$\blacksquare$

看右端的两项。第一项完全不依赖于 $h$，而第二项非负，并在 $h(Y)=\mathbb{E}[X\mid Y]$ 时消失。因此条件均值是平方误差下的最优预测器，并且没有任何预测器能达到比条带内平均方差更低的期望平方误差。因此，用平方损失训练的网络是在估计 $\mathbb{E}[\textrm{target}\mid\textrm{input}]$，这也是 :numref:`sec_linear_regression` 解释其模型的方式（那里写作 $\mathbb{E}[y\mid\mathbf x]$）。

两个例子使这一分解变得具体。首先，回到飞镖，试着从 $Y$ 预测 $X$。给定 $Y=y$，水平坐标 $X$ 在一条关于 $0$ 对称的弦上均匀分布，因此 $\mathbb{E}[X\mid Y=y]=0$。在半宽为 $w$ 的区间上均匀的变量，方差为 $w^2/3$，从而给出 $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$。由对称性 $\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$，因此 Eve 定律给出

$$
\textrm{Var}(X)=\mathbb{E}\Bigl[\frac{1-Y^2}{3}\Bigr]+\textrm{Var}(0)
=\frac{1-1/4}{3}+0=\frac14 .
$$

全部方差都留在未被解释的那一项里。知道 $Y$ 会收窄 $X$ 的范围，却从不移动它的中心，因此从 $Y$ 预测 $X$ 的最优平方误差预测器是常数 $0$，即便 $X$ 与 $Y$ 是相依的。

作为第二个例子，抽取一个二元标签（label） $Z$，它以概率 $0.2$ 等于 $1$，以概率 $0.8$ 等于 $0$。给定 $Z=1$，从均值 $3$、方差 $1$ 的正态分布（normal distribution） $\mathcal N(3,1)$ 抽取 $X$；给定 $Z=0$，从 $\mathcal N(-1,1)$ 抽取 $X$。这一混合（mixture）产生 :numref:`fig_mdl-prob-pdf-area` 的双峰密度。它的总体均值是 $0.2\cdot3+0.8\cdot(-1)=-0.2$。在每一个分量内部方差都是 $1$，因此 $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$。在分量之间，$\mathbb{E}[X\mid Z]$ 取值 $3$ 与 $-1$，它们的方差是 $0.2\cdot0.8\cdot(3-(-1))^2=2.56$。因此总方差是 $3.56$，而标签 $Z$ 解释了其中的 $2.56/3.56=72\%$。在一百万次抽取的样本里，经验的分量内项与分量间项会落在 $1$ 与 $2.56$ 附近。在运行代码之前，问自己：它们的和只会大致等于样本方差（sample variance），还是恰好相等？

```{.python .input #mdl-random-variables-conditional-expectation}
n = 10**6
z = rng.uniform(size=n) < 0.2                          # component label Z
x = np.where(z, rng.normal(3, 1, n), rng.normal(-1, 1, n))
w = np.array([np.mean(~z), np.mean(z)])                # P(Z=0), P(Z=1)
cond_mean = np.array([x[~z].mean(), x[z].mean()])      # E[X | Z]
within = w @ np.array([x[~z].var(), x[z].var()])       # E[Var(X | Z)]
between = w @ (cond_mean - x.mean())**2                # Var(E[X | Z])
print(f'Var(X) {x.var():.3f} = within {within:.3f} + between {between:.3f}')
```

恰好相等。每一块都落在其理论值（$1$ 与 $2.56$）附近，抽样噪声出现在第三位小数，然而它们的和在每一次运行里都等于样本方差，直到印出的最后一位的舍入。Eve 定律对样本本身是一条精确恒等式，其中经验的组比例与组方差扮演概率与条件方差的角色。

## 协方差与相关系数（Covariance and Correlation）

条件均值描述 $X$ 的平均如何随 $Y$ 移动，因此它是一整个函数。我们常常更喜欢单独一个汇总数字：$X$ 与 $Y$ 是否倾向于一起变大，还是一个变大时另一个倾向于变小？协方差就是那个数字。它有两个局限，本节其余部分要么处理、要么揭示：它带着两个变量的单位，相关系数把单位去掉；并且它只检测直线趋势，任何重新缩放都修不好这一点。

### 协方差（Covariance）
:label:`subsec_mdl-covariance`

:numref:`sec_prob` 把*协方差*定义为两个变量偏离各自均值的乘积的期望。对以概率 $p_{ij}$ 取值 $(x_i,y_j)$ 的离散 $X,Y$，它是

$$\sigma_{XY} = \textrm{Cov}(X, Y) = \sum_{i, j} (x_i - \mu_X)(y_j-\mu_Y)\,p_{ij} = \mathbb{E}[XY] - \mathbb{E}[X]\,\mathbb{E}[Y],$$
:eqlabel:`eq_mdl-cov_def`

其中第二种形式由展开乘积得到，正如方差的计算形式。特别地，$\textrm{Cov}(X,X)=\textrm{Var}(X)$。本节始终假设两个方差都有限；由于 $|xy|\le(x^2+y^2)/2$，$XY$ 的期望于是保证存在。

作为一个具体例子，令 $X\in\{1,3\}$ 与 $Y\in\{-1,3\}$，联合概率为

$$
\begin{aligned}
P(X{=}1, Y{=}{-}1) &= \tfrac{\theta}{2}, &\quad P(X{=}1, Y{=}3) &= \tfrac{1-\theta}{2}, \\
P(X{=}3, Y{=}{-}1) &= \tfrac{1-\theta}{2}, &\quad P(X{=}3, Y{=}3) &= \tfrac{\theta}{2},
\end{aligned}
$$

其中参数 $\theta\in[0,1]$。我们将把这称为*四格例子*（four-cell example）。每个变量以概率 $\tfrac12$ 取它的两个值，因此 $\mu_X=2$ 且 $\mu_Y=1$。乘积的期望是

$$
\mathbb{E}[XY]=\tfrac12\bigl(-\theta+3(1-\theta)-3(1-\theta)+9\theta\bigr)=4\theta,
$$

从而给出 $\textrm{Cov}(X,Y)=4\theta-2$：在 $\theta=1$ 时为 $+2$，在 $\theta=0$ 时为 $-2$，在 $\theta=\tfrac12$ 时为 $0$。

对具有联合密度的连续变量，求和变成二重积分（double integral），

$$
\sigma_{XY} = \iint (x-\mu_X)(y-\mu_Y)\,p_{X,Y}(x, y)\,dx\,dy ,
$$
:eqlabel:`eq_mdl-cov_cont`

即对联合密度平均偏差的乘积。对我们的飞镖，两个坐标的均值都是 $0$，并且 $\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$，因为被积函数关于 $x$ 是奇的，而圆盘是对称的。然而 $X$ 与 $Y$ 是相依的，正如不断缩短的弦所表明的。协方差只寻找线性趋势，而飞镖的圆形相依没有线性趋势，因此零协方差并不蕴含独立（:numref:`sec_prob` 给出一个离散例子，$Y=X^2$）。:numref:`fig_mdl-prob-dart-three-questions` 在圆盘上同时展示这两件事。

![飞镖的坐标是相依的，却在均值上不可预测，并且不相关。（a）高度 $Y=0.9$ 处的弦把 $X$ 限制在 $|X|\le0.44$，而靠近中央的弦要长得多，因此 $X$ 依赖于 $Y$。每一条弦都以 $x=0$ 为中心（绿点），因此 $\mathbb{E}[X\mid Y]=0$。（b）乘积 $xy$ 在两个象限为正、在另外两个象限为负，四块面积相等，因此 $\mathrm{Cov}(X,Y)=0$。](../img/mdl-prob-dart-three-questions.svg)
:label:`fig_mdl-prob-dart-three-questions`

协方差还带着两个变量的单位。在 :numref:`fig_mdl-prob-covariance` 里，底行画出与顶行完全相同的抽取，只是把 $Y$ 从美元改写成美分。每一个样本协方差都跳了一个因子 $100$，尽管没有一团点云改变形状。去掉单位之后，只有协方差的符号有意义；下面的相关系数把单位整个去掉。

![顶行：$(X,Y)$ 对的散点云，协方差分别调成负、零与正（从左到右），$Y$ 以美元计：负协方差使点云向右下倾斜，零协方差使它保持圆形，正协方差使它向右上倾斜。底行：完全相同的抽取，只是把 $Y$ 改写成美分。每一个样本协方差都乘以 $100$，而每一格的相关系数 $\rho$（在其顶角）不变：协方差的大小带着单位，只有它的符号与尺度无关。](../img/mdl-prob-covariance.svg)
:label:`fig_mdl-prob-covariance`

协方差对每一个自变量都是线性的。加上一个常数，把变量及其均值移动同样的量，因此平移从偏差里消失，而乘性因子直接提出来：$\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$。同样，和的偏差是偏差之和，因此由期望的线性性，$\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$，并且同样的法则在第二个位置也成立。此外，独立变量总是具有零协方差：每当联合密度分解时，$\mathbb{E}[XY]$ 的二重积分就拆成 $\mathbb{E}[X]\,\mathbb{E}[Y]$。

协方差也补全了和的方差法则。记 $\tilde X=X-\mu_X$ 与 $\tilde Y=Y-\mu_Y$。由线性性，$X+Y$ 的均值是 $\mu_X+\mu_Y$，因此偏差是 $\tilde X+\tilde Y$。展开 $\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$ 得到

$$
\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y).
$$
:eqlabel:`eq_mdl-var_sum`

当 $X$ 与 $Y$ 独立时，协方差消失，方差直接相加。

这条法则最重要的后果，是我们对许多次抽取取平均时会发生什么。用同样的方式展开 $n$ 个偏差之和的平方，给出 $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$。假设 $X_1,\ldots,X_n$ 独立且具有共同方差 $\sigma^2$。每一个交叉项都消失，因此和的方差是 $n\sigma^2$，再按 $c=1/n$ 缩放，就把那份方差除以 $n^2$。因此平均 $\bar X_n=\frac1n\sum_{i=1}^n X_i$ 的方差是

$$
\textrm{Var}(\bar X_n)=\frac{1}{n^2}\cdot n\sigma^2=\frac{\sigma^2}{n}.
$$
:eqlabel:`eq_mdl-var_mean`

对 $n$ 次独立抽取取平均，把方差除以 $n$，并把标准差（standard deviation）除以 $\sqrt n$：要把典型误差减半，你需要四倍那么多次抽取。这一 $\sigma/\sqrt n$ 缩放支撑每一个*蒙特卡洛*（Monte Carlo）估计，其中模拟样本的平均代替期望（:numref:`subsec_mdl-monte-carlo`）。对我们的飞镖，$n$ 次独立投掷的平均距离具有方差 $1/(18n)$，因此 $556$ 支飞镖就足以把它的标准差降到 $0.01$。注意，$\sigma/\sqrt n$ 速率需要有限方差。*大数定律*（law of large numbers）本身只要求有限均值，它陈述 $\bar X_n$ 收敛到均值（:numref:`sec_mdl-statistics`）。柯西分布（Cauchy distribution）两者都没有，无论 $n$ 变得多大，对其抽取取平均也永远安定不下来。

### 相关系数（Correlation）

我们四格例子里的协方差 $4\theta-2$ 算不算大，取决于 $X$ 与 $Y$ 的单位。要剥去单位，我们除以两个标准差，它们带着完全相同的单位。*相关系数*（correlation coefficient）是

$$\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_{X}\sigma_{Y}}.$$
:eqlabel:`eq_mdl-cor_def`

:numref:`sec_prob` 陈述过 $\rho$ 始终落在 $-1$ 与 $1$ 之间。让我们证明那个界，并看清等号恰好何时成立。

**命题（相关系数的界）。** *对任何具有有限且非零方差的 $X,Y$，有 $-1\le\rho(X,Y)\le 1$。等号成立当且仅当以概率一有 $Y=cX+d$，其中常数 $c\ne0$ 与 $d$，并且当 $c>0$ 时 $\rho=1$，当 $c<0$ 时 $\rho=-1$。*

**证明。** 方差从不取负，因此对每一个实数 $t$ 有 $\textrm{Var}(tX+Y)\ge 0$。应用和的方差法则与仿射缩放（affine scaling）法则，把它变成关于 $t$ 的二次式，

$$
\textrm{Var}(tX+Y) = \textrm{Var}(X)\,t^2 + 2\,\textrm{Cov}(X,Y)\,t + \textrm{Var}(Y) \;\ge\; 0
\quad\textrm{for every } t.
$$

首项系数为正、并且从不落到零以下的二次式，至多有一个实根，因此它的判别式（discriminant）必须非正：

$$
\bigl(2\,\textrm{Cov}(X,Y)\bigr)^2 - 4\,\textrm{Var}(X)\,\textrm{Var}(Y)\le 0,
\qquad\textrm{that is}\qquad
\textrm{Cov}(X,Y)^2 \le \textrm{Var}(X)\,\textrm{Var}(Y).
$$

两边同除以 $\sigma_X^2\sigma_Y^2$ 给出 $\rho^2\le 1$。若 $\rho^2=1$，判别式消失，二次式有一个二重根 $t^\star$，满足 $\textrm{Var}(t^\star X+Y)=0$。方差为零的随机变量以概率一为常数，因此以概率一有 $Y=-t^\star X+d$，并且因为 $\textrm{Var}(Y)>0$ 有 $t^\star\ne0$。反过来，若 $Y=cX+d$ 且 $c\ne0$，则 $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ 且 $\sigma_Y=|c|\sigma_X$，给出 $\rho=c/|c|=\pm1$。$\blacksquare$

相关系数度量 $X$ 与 $Y$ 贴着一条直线有多紧，连同那条直线斜率的符号，但它忽略斜率的大小：$Y=0.5X$ 与 $Y=2X$ 都有 $\rho=1$。在四格例子里，$\sigma_X=1$ 且 $\sigma_Y=2$，因此 $\rho=(4\theta-2)/2=2\theta-1$，当 $\theta$ 从 $0$ 走到 $1$ 时从 $-1$ 扫到 $1$。:numref:`fig_mdl-prob-correlation` 突出 $\rho$ 的两个盲点：两团相关系数相同但斜率不同的点云，以及一团落在抛物线上、相关系数为零的点云。

![相关系数度量线性关系的紧密程度与符号，而不是它的斜率：（a）与（b）在斜率 $0.5$ 与 $2$ 处有相同的 $\rho\approx0.9$。它也漏掉非线性关系：在（c）里 $Y$ 是 $X$ 的函数，而 $\rho\approx0$。](../img/mdl-prob-correlation.svg)
:label:`fig_mdl-prob-correlation`

注意，上面的证明就是 Cauchy–Schwarz 不等式 $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$ 的经典证明，这并非巧合：相关系数字面上就是一个余弦。在具有有限方差的零均值随机变量空间上，期望乘积充当一个内积（inner product）（当两个变量以概率一一致时，把它们当作相同）。对中心化变量 $\tilde X$ 与 $\tilde Y$，这个内积是 $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$，诱导出的长度是标准差 $\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$，而相关系数是余弦 $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$。几何上，不相关的变量是正交（orthogonal）的，而 $\rho=\pm1$ 意味着它们平行。

### 协方差矩阵（The Covariance Matrix）

当我们同时跟踪 $n$ 个变量时，每一对都有一个协方差，组织它们的自然方式是放进一个矩阵。对均值为 $\boldsymbol\mu$ 的随机向量（random vector） $\mathbf X=(X_1,\ldots,X_n)^\top$，*协方差矩阵*是偏差与自身的外积（outer product）的期望，

$$
\boldsymbol\Sigma=\mathbb{E}\bigl[(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^\top\bigr],
\qquad \Sigma_{ij}=\textrm{Cov}(X_i,X_j).
$$
:eqlabel:`eq_mdl-cov_matrix`

它的对角线装着各个方差，而非对角元装着成对协方差。因为 $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$，矩阵是对称的。它也是半正定（positive semidefinite）的：对任何固定向量 $\mathbf a$，标量投影 $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ 的偏差是 $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$，因此

$$
\textrm{Var}(\mathbf a^\top\mathbf X)
 = \mathbb{E}\bigl[\mathbf a^\top(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^\top\mathbf a\bigr]
 = \mathbf a^\top \boldsymbol\Sigma\,\mathbf a \;\ge\; 0 .
$$

用文字说，二次型（quadratic form） $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ 就是数据投影到方向 $\mathbf a$ 上的方差，而方差永远不能为负。对飞镖，$\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$：它的坐标不相关，并且散布相同。在本书后文，$\boldsymbol\Sigma$ 的特征向量（eigenvector）作为主成分分析（principal component analysis, PCA）的方向出现（:numref:`sec_mdl-svd-low-rank`），并作为多元高斯（multivariate Gaussian）椭圆等高线的轴出现（:numref:`sec_mdl-distributions`）。

## 随机变量的变换（Transformations of Random Variables）

机器学习不断变换随机变量：激活函数（activation function）作用在预激活（pre-activation）上，采样器重塑均匀噪声，归一化流（normalizing flow）把一个简单的高斯（Gaussian）扭曲成复杂的数据分布。若 $X$ 具有已知密度，并且我们令 $Y=g(X)$，$Y$ 的密度是什么？

### 一维法则（The One-Dimensional Rule）
:label:`subsec_mdl-change-of-variables`

你可能首先尝试的猜测 $p_Y(y)=p_X(g^{-1}(y))$ 是错的，我们的飞镖已经说明为什么。它的距离可以生成为 $R=\sqrt U$，其中 $U$ 在 $[0,1]$ 上均匀，然而这个映射把 $U$ 的平坦密度变成倾斜密度 $2r$。原因是：在变换下守恒的是概率质量（probability mass），而不是密度高度。围绕 $x$、宽度为 $\Delta x$ 的窄区间携带大约 $p_X(x)\,\Delta x$ 的概率，而 $g$ 把它送到围绕 $y=g(x)$、宽度大约为 $\Delta y=|g'(x)|\,\Delta x$ 的区间，后者必须携带同样的概率：

$$
p_Y(y)\,|g'(x)|\,\Delta x\approx p_X(x)\,\Delta x .
$$

凡是 $g$ 拉伸直线的地方，同一份概率铺到更宽的区间上，因此密度必须按拉伸因子 $|g'(x)|$ 变薄；凡是 $g$ 压缩直线的地方，密度必须升高。:numref:`fig_mdl-prob-change-of-variables` 对 $Y=e^X$ 说明这两条等面积条带。

![换元。$p_X$ 下方宽度为 $\Delta x$ 的区间（底）被 $g$ 映到 $p_Y$ 下方宽度为 $\Delta y=g'(x)\,\Delta x$ 的区间（左）。两块阴影面积是同一份概率，因此在 $g$ 拉伸的地方（$\Delta y>\Delta x$），密度 $p_Y$ 必须按因子 $|g'(x)|$ 更低。这里 $X\sim\mathcal N(0,1)$ 且 $Y=e^X$。](../img/mdl-prob-change-of-variables.svg)
:label:`fig_mdl-prob-change-of-variables`

**命题（一维换元）。** *设 $X$ 具有密度 $p_X$，它在开区间 $I$ 上连续，且 $P(X\in I)=1$，并设 $g:I\to\mathbb{R}$ 连续可微（continuously differentiable），且在 $I$ 上 $g'\ne0$，因此 $g$ 严格单调（strictly monotone）且一一对应（one-to-one）。则 $Y=g(X)$ 在区间 $g(I)$ 上具有密度*

$$
p_Y(y) = p_X\!\big(g^{-1}(y)\big)\,\left|\frac{d g^{-1}}{dy}(y)\right|
$$
:eqlabel:`eq_mdl-cov_density_1d`

*而在其外为 $0$。*

**证明。** 先假设 $g$ 递增。则 $g(X)\le y$ 恰好在 $X\le g^{-1}(y)$ 时成立，因此对 $y\in g(I)$，累积分布函数（cumulative distribution function, c.d.f.）满足 $F_Y(y)=F_X(g^{-1}(y))$。经由链式法则与 $F_X' = p_X$（:numref:`sec_mdl-random_variables`）求导，给出 $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$。若 $g$ 改为递减，则 $g(X)\le y$ 在 $X\ge g^{-1}(y)$ 时成立，因此 $F_Y(y)=1-F_X(g^{-1}(y))$。它的导数引入一个负号，恰好抵消 $dg^{-1}/dy$ 的负号；取绝对值一次覆盖两种情形。无论哪种情形，$F_Y$ 在携带全部概率的 $g(I)$ 上连续可微，因此由微积分基本定理（fundamental theorem of calculus），它的导数是 $Y$ 的一份密度。$\blacksquare$

用文字读，$y$ 处的新密度是旧密度在映到 $y$ 的那一点处求值，再乘以逆映射的局部压缩因子。由于在 $x=g^{-1}(y)$ 处 $dg^{-1}/dy=1/g'(x)$，这正是我们从拉伸论证得到的同一个 $1/|g'(x)|$ 因子。

逆变换采样（inverse-transform sampling）是一次换元，这条法则立刻从飞镖的采样器恢复它的距离密度。取 $X=U$ 在 $I=(0,1)$ 上均匀，并取 $g(u)=\sqrt u$，于是 $g^{-1}(r)=r^2$ 且 $|dg^{-1}/dr|=2r$。方程 :eqref:`eq_mdl-cov_density_1d` 给出 $p_R(r)=1\cdot 2r$，即飞镖距离的密度。

当 $g$ 不是一一对应时，若干输入点可以映到同一个输出 $y$，它们的概率贡献直接相加：

$$
p_Y(y)=\sum_{x:\,g(x)=y}\frac{p_X(x)}{|g'(x)|},
$$

对具有有限多个原像（preimage）、并且每一个都满足 $g'(x)\ne0$ 的那些 $y$ 值。对 $Y=X^2$ 与 $y>0$，两个原像 $\pm\sqrt y$ 都有 $|g'|=2\sqrt y$，因此 $p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$。假设 $g'\ne0$ 确实要紧。修正线性单元（rectified linear unit, ReLU）激活在整条负半直线 $(-\infty,0)$ 上有 $g'=0$，把那全部质量坍缩到单独一点 $0$，并产生一个点原子（atom），而不是一份纯粹的密度（练习 :exref:`ex_mdl-random-variables-rectified-gaussian`）。

作为一个算例，令 $X\sim\mathcal N(0,1)$ 具有标准正态（standard normal）密度 $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$，并令 $Y=e^X$。这里对 $y>0$ 有 $g^{-1}(y)=\log y$ 且 $|dg^{-1}/dy|=1/y$，因此换元法则产生*对数正态*（log-normal）密度

$$
p_Y(y) = \frac{1}{y\sqrt{2\pi}}\,\exp\!\Big(-\tfrac12(\log y)^2\Big), \qquad y>0.
$$

领头因子 $1/y$ 是换元校正。令 $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ 的导数为零，给出 $\log y=-1$，因此真密度在 $y=e^{-1}\approx0.368$ 处达到峰值。相比之下，朴素猜测 $p_X(\log y)$ 在 $y=1$ 处达到峰值，并且它甚至不是一份合法密度：代入 $y=e^x$，它的总面积是 $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$（配方（completing the square）给出 $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$）。

同一计算给出全部矩（moment） $\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$，每一个都有限。即便如此，上尾 $P(Y>t)=P(X>\log t)$ 的衰减比 $t$ 的任何指数都慢。因此对数正态分布是重尾（heavy-tailed）的，然而与柯西分布不同，它仍然具有每一阶的有限矩。

让我们把 $10^5$ 个 $e^X$ 样本的直方图（histogram）与两条候选曲线并排画出。我们已经知道朴素曲线多围了 $0.65$ 的面积；在看图之前，试着猜那份多余坐落在哪里。

```{.python .input #random-variables-change-of-variables}
y = np.exp(rng.standard_normal(10**5))                 # Y = e^X
edges = np.linspace(0, 5, 101)
mids = (edges[:-1] + edges[1:]) / 2
hist = np.histogram(y, edges)[0] / (len(y) * (edges[1] - edges[0]))
p_X = lambda x: np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
d2l.plot(mids, [hist, p_X(np.log(mids)) / mids, p_X(np.log(mids))],
         'y', 'p(y)', figsize=(5, 3),
         legend=['histogram of exp(X)', 'log-normal', 'naive p_X(log y)'])
```

直方图在抽样噪声之内紧贴对数正态密度，其峰值明显在 $y=1$ 左侧，靠近 $e^{-1}$。朴素曲线把峰值放错了地方：因为它等于真密度乘以 $y$，它在 $y<1$ 时落到数据下方，在 $y>1$ 时升到数据上方，并且这个因子一直向尾部增长。

### 多元法则（The Multivariate Rule）

在若干维里，变换拉伸的是面积与体积而不是长度，因此拉伸因子变成一个行列式（determinant）。从最简单的情形开始，线性映射 $\mathbf Y=\mathbf A\mathbf X$，其中 $\mathbf A=\operatorname{diag}(2,3)$。这个映射把单位正方形变成面积为 $6=\det\mathbf A$ 的 $2\times3$ 矩形。因为矩形必须携带与原来正方形相同的概率，$\mathbf Y$ 的密度必须是对应点处 $\mathbf X$ 密度的六分之一：$p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$。

对非线性映射，局部拉伸逐点变化，多重积分的换元定理把它算进去（:numref:`sec_mdl-integral_calculus`）。设 $g$ 是 $\mathbb{R}^n$ 的两个区域之间的连续可微双射（bijection），并具有连续可微的逆，并记 $J_{g^{-1}}$ 为逆映射偏导数的雅可比矩阵（Jacobian）。局部地，$g^{-1}$ 按 $|\det J_{g^{-1}}|$ 缩放体积，因此在区域 $\mathcal D$ 的原像上的积分里代入 $\mathbf x=g^{-1}(\mathbf y)$ 给出

$$
\int_{g^{-1}(\mathcal D)} f(\mathbf x)\,d\mathbf x=\int_{\mathcal D} f\bigl(g^{-1}(\mathbf y)\bigr)\,\bigl|\det J_{g^{-1}}(\mathbf y)\bigr|\,d\mathbf y .
$$

现在令 $\mathbf Y=g(\mathbf X)$。事件 $\mathbf Y\in\mathcal D$ 与事件 $\mathbf X\in g^{-1}(\mathcal D)$ 相同，因此把定理用到 $f=p_{\mathbf X}$ 得到

$$
P(\mathbf Y\in \mathcal D)=\int_{g^{-1}(\mathcal D)}p_{\mathbf X}(\mathbf x)\,d\mathbf x
=\int_{\mathcal D} p_{\mathbf X}\bigl(g^{-1}(\mathbf y)\bigr)\,\bigl|\det J_{g^{-1}}(\mathbf y)\bigr|\,d\mathbf y .
$$

因此右端的被积函数就是 $\mathbf Y$ 的密度：

$$
\begin{aligned}
p_{\mathbf Y}(\mathbf y) &= p_{\mathbf X}\!\big(g^{-1}(\mathbf y)\big)\,\big|\det J_{g^{-1}}(\mathbf y)\big|, \\
\log p_{\mathbf Y}(\mathbf y) &= \log p_{\mathbf X}(\mathbf x) - \log\big|\det J_{g}(\mathbf x)\big| \\
&\quad\textrm{(equivalently, at }\mathbf x = g^{-1}(\mathbf y)\textrm{)}.
\end{aligned}
$$
:eqlabel:`eq_mdl-cov_density`

第二行用了 $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$。把一个样本穿过 $g$，只是从它的对数密度（log-density）里减去局部体积拉伸的对数。因为 $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$，映射的复合（composition）减去它们对数行列式之和。这正是*归一化流*计算精确似然（likelihood）的机制：它们堆叠对数行列式便宜可求的可逆层 :cite:`rezende2015variational`，而 :numref:`sec_mdl-continuous-normalizing-flows` 建造一个其层是微分方程（differential equation）各步的流。练习 :exref:`ex_mdl-random-variables-affine-coupling` 从零实现一个耦合层（coupling layer）。

我们的飞镖提供最后一个说明。用极坐标（polar coordinates）描述它的位置，即距离 $R$ 与角度 $\Theta$，经由 $(x,y)=(r\cos\theta,r\sin\theta)$。这个从 $(r,\theta)$ 到 $(x,y)$ 的映射的雅可比行列式是 $\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$，因此多元法则给出

$$
p_{R,\Theta}(r,\theta)=\frac1\pi\cdot r=2r\cdot\frac{1}{2\pi},
\qquad 0\le r\le1,\ 0\le\theta<2\pi .
$$

联合密度干净地分解。角度 $\Theta$ 在 $[0,2\pi)$ 上均匀，距离 $R$ 再次恢复密度 $2r$（现在直接来自一个雅可比矩阵），并且两个变量独立。在直角坐标（Cartesian coordinates）里，飞镖的 $X$ 与 $Y$ 是相依的；在正确的坐标系里，完全相同的飞镖由两个独立变量描述。

本节留下一个关于平均的中心问题尚未回答。我们现在知道，$n$ 次独立抽取的平均具有方差 $\sigma^2/n$ :eqref:`eq_mdl-var_mean`，但我们还不知道它的分布。切比雪夫不等式（Chebyshev's inequality）（:numref:`sec_mdl-random_variables`）把那份方差变成平均误差达到 $\epsilon$ 或更大的概率的一个界 $\sigma^2/(n\epsilon^2)$，然而对有界或高斯抽取，这个界过于悲观：真正的误差概率随 $n$ 指数地快下降。我们将在 :numref:`subsec_mdl-gaussian-clt` 确定平均趋近哪一个分布，并在 :numref:`sec_mdl-concentration-generalization` 建立指数衰减速率。然而在着手其中任何一件之前，我们需要一份比飞镖单独所能提供的更丰富的分布目录。

## 小结

边缘密度来自把不需要的变量积掉，条件密度来自沿一条薄条带切开联合密度并重新归一化。条件均值是最优的平方误差预测器，全方差定律把一个变量的方差拆成条件变量所能解释的部分与它所不能解释的部分。协方差与相关系数度量线性关联，而不是一般的相依，并且对 $n$ 次具有有限方差的独立抽取取平均，把方差降到 $\sigma^2/n$。在光滑可逆映射下，密度被局部体积拉伸去除，该拉伸由雅可比行列式的绝对值给出。我们的飞镖把所有这些想法带到一起：它的直角坐标相依却不相关，而在极坐标里它们变成两个独立变量。

## 练习

1. **不相关但相依。** 白化（whitening），例如用 :numref:`sec_mdl-svd-low-rank` 的主成分，使坐标不相关。下面这一对具有高斯坐标与零协方差。令 $X \sim \mathcal{N}(0, 1)$，令 $S$ 是与 $X$ 独立的随机符号，满足 $P(S = 1) = P(S = -1) = \tfrac12$，并令 $Y = SX$。
    1. 通过计算它的 c.d.f. 证明 $Y \sim \mathcal{N}(0, 1)$，并证明 $\textrm{Cov}(X, Y) = 0$。
    1. 比较 $P(|X| \le 1, |Y| \le 1)$ 与 $P(|X| \le 1)\,P(|Y| \le 1)$。$X$ 与 $Y$ 独立吗？
    1. 证明 $X + Y$ 在 $0$ 处有一个原子，因此 $X + Y$ 不是高斯的。以概率一，点 $(X, Y)$ 落在两条直线 $y = \pm x$ 之一上，而沿一条直线的二重积分为零，因为直线没有面积。由此得出：一对 $(X, Y)$ 没有联合密度，尽管每一个坐标都有。
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

1. **对相关估计取平均。** 正文对独立抽取导出了 $\textrm{Var}(\bar X_n) = \sigma^2/n$。对相依估计取平均，行为则不同。
    1. 令 $Y_1, \ldots, Y_n$ 各自具有方差 $\sigma^2$，并且每一对之间的相关系数为 $\rho$，正如在同一数据上训练的 $n$ 个集成（ensemble）成员的预测可能如此。证明

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       当 $n \to \infty$ 时，取平均达到了什么？
    1. 对 $Y_1, \ldots, Y_n$ 的协方差矩阵 $\boldsymbol\Sigma$ 使用 $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$，证明 $\rho \ge -1/(n-1)$。给出达到这个界的变量。
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

1. [code] **高斯的 sigmoid。** 令 $X \sim \mathcal{N}(0, s^2)$ 是一个 sigmoid 单元的预激活，并令 $Y = \operatorname{sigmoid}(X)$，其逆是 $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$。
    1. 用 :eqref:`eq_mdl-cov_density_1d` 求出 $(0, 1)$ 上的密度 $p_Y$。
    1. 对哪些 $s$，$y = \tfrac12$ 是 $p_Y$ 的局部极小值？把 $\log p_Y$ 写成 $z = \operatorname{logit}(y)$ 的函数，可以简化计算。
    1. 修改 `#random-variables-change-of-variables` 单元，对 $s \in \{1, \sqrt{2}, 3\}$ 把 $Y$ 的直方图与 $p_Y$ 相比较。$s = 3$ 处的直方图，对导数 $\operatorname{sigmoid}'(X) = Y(1 - Y)$ 意味着什么？反向传播（backpropagation）正是经由这个导数传递这些单元的梯度。
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

1. **可解释方差（explained variance）。** ● 回归模型 $h$ 从输入 $Y$ 预测目标 $X$。它所解释的方差比例是 $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$。
    1. 用 :eqref:`eq_mdl-best_predictor` 与全方差定律 :eqref:`eq_mdl-tower` 证明，每一个预测器都有 $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$。对正文的两分量混合，从标签 $Z$ 预测 $X$，以及对飞镖，从 $Y$ 预测 $X$，分别求出这个上限。
    1. 给定输入，目标以各 $\tfrac12$ 的概率取 $-1$ 或 $+1$。哪个预测使期望平方误差最小，目标取那个值的频率如何？哪些预测使期望绝对误差 $\mathbb{E}\bigl[|X - h(Y)|\bigr]$ 最小？
   :exlabel:`ex_mdl-random-variables-best-predictor`

1. [code] **仿射耦合层与 Box–Muller。** ● 归一化流堆叠可逆映射，其在 :eqref:`eq_mdl-cov_density` 里的对数行列式便宜可求。RealNVP :cite:`dinh2017density` 的仿射耦合层把 $\mathbf{x} \in \mathbb{R}^2$ 映到

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   其中 $s$ 与 $t$ 是任意函数，例如小型神经网络。
    1. 写出逆映射与雅可比矩阵 $J_g(\mathbf{x})$。证明无论 $s$ 与 $t$ 多么复杂，都有 $\log|\det J_g(\mathbf{x})| = s(x_1)$。
    1. 令 $X_1$ 与 $X_2$ 是独立的标准正态变量，并取 $s(x_1) = \tanh(x_1)$ 与 $t(x_1) = x_1^2/2$。用 :eqref:`eq_mdl-cov_density` 以闭式（closed form）写出 $\log p_{\mathbf{Y}}(\mathbf{y})$。用 NumPy 在 $[-6, 6] \times [-12, 24]$ 上、间距 $0.02$ 的网格上求值 $p_{\mathbf{Y}}$，并检查它的黎曼和接近 $1$。在几个随机点上，把对数行列式与有限差分（finite difference）雅可比矩阵的行列式相比较。
    1. 第一个坐标原样穿过该层。无论 $s$ 与 $t$ 是什么，$Y_1$ 的分布是什么？第二个耦合层必须如何安排，才能使复合改变两个边缘分布，并且复合的对数行列式是什么？
    1. 流也可以从均匀噪声跑到高斯。令 $U_1, U_2$ 独立且在 $(0, 1)$ 上均匀，并令 $R = \sqrt{-2\log U_1}$、$\Theta = 2\pi U_2$，以及 $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$。用一维法则求出 $R$ 的密度，再求出 $(R, \Theta)$ 的联合密度，并用正文的极坐标雅可比矩阵改到直角坐标，证明 $Z_1$ 与 $Z_2$ 是独立的标准正态变量。这就是 Box–Muller 方法。用 $10^5$ 个样本检查 $(Z_1, Z_2)$ 的样本协方差矩阵接近单位矩阵（identity）。
   :exlabel:`ex_mdl-random-variables-affine-coupling`

[讨论](https://d2l.discourse.group/t/36880)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.2]{.kicker}

联合分布与变换：条件化、协方差与雅可比矩阵（Joint Distributions and Transformations: Conditioning, Covariance, and Jacobians）<br>**联合密度与边缘密度 · 条件切片 · Eve 定律 · 最优均方误差预测器 · 协方差与相关系数 · 雅可比换元**
:::
:::

::: {.slide title="相依、可预测性与相关并不相同（Dependence, Predictability, and Correlation Differ）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **相依（$p_{X,Y} \ne p_X p_Y$）：** 在单位圆盘上，观测到 $Y = 0.9$ 限制 $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$。
- **均值上不可预测（$\mathbb{E}[X \mid Y = y] = 0$）：** 每一条水平弦都关于 $0$ 对称，因此知道 $Y$ 会收窄 $X$ 的范围，却不移动它的中心。
- **不相关（$\mathrm{Cov}(X, Y) = 0$）：** 独立蕴含 $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$，后者又蕴含 $\mathrm{Cov}(X, Y) = 0$，然而**两条箭头都不能反过来**。
:::

::: {.col .fig .big}
@fig:ch36-prob-dart-three-questions
:::
:::
:::

::: {.slide title="联合密度：单位面积上的概率（Joint Densities: Probability per Unit Area）"}
[多元密度]{.kicker}

::: {.cols .vc}
::: {.col}
$$P\bigl((X, Y) \in \mathcal{D}\bigr) = \iint_{\mathcal{D}} p_{X,Y}(x, y)\,dx\,dy$$

- **飞镖的联合密度：** 在单位圆盘 $x^2 + y^2 \le 1$（面积 $\pi$）内为常数 $p_{X,Y}(x, y) = 1/\pi$，在圆盘外为 $0$。
- **为什么平坦 $\ne$ 可分解：** 即便 $1/\pi$ 在圆盘内是常数，圆形支撑的指示变量（indicator） $\mathbf{1}_{x^2 + y^2 \le 1}$ 也不能分解成 $a(x)\,b(y)$。
:::

::: {.col .fig}
@fig:ch36-prob-joint-disk
:::
:::
:::

::: {.slide title="边缘密度：把变量积掉（Marginal Densities: Integrating Out Variables）"}
[连续密度的求和法则]{.kicker}

::: {.cols .vc}
::: {.col}
- 要恢复单独 $X$ 的密度，沿 $x$ 处的竖直条带把小正方形的概率 $\epsilon^2 p_{X,Y}(x, \epsilon i)$ 加起来，并约去 $\epsilon$：
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$
- **飞镖的边缘密度是一条半圆：** 在水平位置 $x \in [-1, 1]$，竖直条带从 $y = -\sqrt{1-x^2}$ 横穿圆盘到 $+\sqrt{1-x^2}$：
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$
- 平坦的联合密度产生弯曲的边缘密度，因为穿过中心的弦比靠近边缘的弦更长。
:::

::: {.col .fig}
@fig:mdl-prob-marginal
:::
:::
:::

::: {.slide title="条件密度：切片并重新归一化（Conditional Densities: Slicing and Renormalizing）"}
[对零概率事件条件化]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为 $P(Y = y) = 0$，离散公式 $P(X, Y)/P(Y)$ 是用零去除零。以薄条带 $Y \in [y, y+\epsilon]$ 为条件并令 $\epsilon \downarrow 0$，得到**条件密度**：
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$
- **几何图像：** 沿水平线 $Y = y$ 切开联合曲面 $p_{X,Y}$，并除以切片面积 $p_Y(y)$，使剖面积分为 $1$。
- **飞镖的条件密度：** 给定 $Y = y$，$X$ 沿弦 $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ 均匀分布，密度为 $\frac{1}{2\sqrt{1-y^2}}$。
:::

::: {.col .fig}
@fig:mdl-prob-conditional-slice
:::
:::
:::

::: {.slide title="链式法则、贝叶斯法则与独立性（Chain Rule, Bayes' Rule, and Independence）"}
[分解与独立变量之和]{.kicker}

::: {.cols .vc}
::: {.col}
$$p_{X \mid Y}(x \mid y) = \frac{p_{Y \mid X}(y \mid x)\,p_X(x)}{\int p_{Y \mid X}(y \mid x')\,p_X(x')\,dx'}$$

- **独立性（$X \perp Y$）：** 成立当且仅当 $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$（例如 $[0, 1]^2$ 上的 $4xy = (2x)(2y)$，不同于圆盘上的 $1/\pi$）。
- **和的卷积：** 当 $X \perp Y$ 时，对 $(X, X+Y)$ 做边缘化得到 $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$。
:::

::: {.col .fig}
@fig:ch36-prob-bayes-convolution
:::
:::
:::

::: {.slide title="条件期望与塔性质（Conditional Expectation and the Tower Property）"}
[条带内取平均]{.kicker}

**条件期望** $\mathbb{E}[X \mid Y = y]$ 是切片 $Y = y$ 上条件密度的质心：

$$\mathbb{E}[X \mid Y = y] = \int_{-\infty}^{\infty} x\,p_{X \mid Y}(x \mid y)\,dx, \qquad \mathrm{Var}(X \mid Y) = \mathbb{E}[X^2 \mid Y] - \bigl(\mathbb{E}[X \mid Y]\bigr)^2$$

- **提出已知因子：** 在条带 $Y = y$ 内部，任何函数 $h(Y)$ 都表现为常数：
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$
- **全期望定律（塔性质）：** 把条带平均再平均，恢复总体均值：
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$
:::

::: {.slide title="全方差定律（Eve 定律）（The Law of Total Variance (Eve's Law)）"}
[把方差拆成条带内与条带间两部分]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{Var}(X) = \mathbb{E}\bigl[\mathrm{Var}(X \mid Y)\bigr] + \mathrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)$$

- **未被解释（条带内）：** $\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$ 度量每一条切片 $Y = y$ 内部剩下的平均散布。
- **已被解释（条带间）：** $\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$ 度量切片中心随 $Y$ 移动了多少。
:::

::: {.col .fig}
@fig:ch36-prob-eves-law
:::
:::
:::

::: {.slide title="条件均值优化平方误差（The Conditional Mean Optimizes Squared Error）"}
[回归的理论基础]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\bigl[(X - h(Y))^2\bigr] = \mathbb{E}\bigl[\mathrm{Var}(X \mid Y)\bigr] + \mathbb{E}\bigl[(\mathbb{E}[X \mid Y] - h(Y))^2\bigr]$$

- **正交分解：** 写成 $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$，其中 $m(Y) = \mathbb{E}[X \mid Y]$，交叉项在每一条条带 $Y = y$ 里都消失。
- **唯一的均方误差（mean squared error, MSE）极小化点与 $R^2$ 上限：** 令 $h(Y) = \mathbb{E}[X \mid Y]$ 消去第二项，至多解释 $\mathrm{Var}(X)$ 的比例 $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$。
:::

::: {.col .fig}
@fig:ch36-prob-optimal-mse
:::
:::
:::

::: {.slide title="Eve 定律的实例：飞镖与高斯混合（Eve's Law in Action: Dart vs. Gaussian Mixture）"}
[解析与经验的方差分解]{.kicker}

::: {.cols .vc}
::: {.col}
- **圆盘上的飞镖（解释 $0\%$）：** 高度 $y$ 处的每一条弦都对称（$\mathbb{E}[X \mid Y=y] = 0$），均匀方差为 $(1 - y^2)/3$。由于 $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$：
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$
- **两分量混合（解释 $72\%$）：** 标签 $Z \sim \mathrm{Bernoulli}(0.2)$ 在 $\mathcal{N}(3, 1)$ 与 $\mathcal{N}(-1, 1)$ 之间选择。组内方差为 $1$；组间方差为 $0.2(0.8)(3 - (-1))^2 = 2.56$（总计 $3.56$）。
:::

::: {.col}
模拟 $10^6$ 次混合抽取，确认 Eve 定律对经验样本本身*精确*成立：

@mdl-random-variables-conditional-expectation
:::
:::
:::

::: {.slide title="协方差：度量线性协同变动（Covariance: Measuring Linear Co-Movement）"}
[二元二阶矩]{.kicker}

::: {.cols .vc}
::: {.col}
- **协方差**对两个均值的偏差乘积取平均：
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$
- **双线性（bilinearity）与平移不变：**
  - $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  - $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  - $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$
- **尺度敏感：** 把 $Y$ 从美元换成美分，把 $\mathrm{Cov}(X, Y)$ 乘以 $100$，而不改变点云的形状。
:::

::: {.col .fig}
@fig:mdl-prob-covariance
:::
:::
:::

::: {.slide title="和的方差与 1/√n 蒙特卡洛速率（Variance of a Sum and the 1/√n Monte Carlo Rate）"}
[为什么取平均能降低噪声]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{Var}\!\left(\sum_{i=1}^n X_i\right) = \sum_{i=1}^n \mathrm{Var}(X_i) + \sum_{i \ne j} \mathrm{Cov}(X_i, X_j)$$

- **独立抽取（$\mathrm{Cov} = 0$）：** $\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$（误差减半需要 $4\times$ 样本）。
- **相关集成（$\mathrm{Corr} = \rho$）：** $\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$，留下一个无法再降的相关下限。
:::

::: {.col .fig}
@fig:ch36-prob-sum-var-mc
:::
:::
:::

::: {.slide title="相关系数与余弦几何（Correlation Coefficient and Cosine Geometry）"}
[无量纲的线性关联]{.kicker}

::: {.cols .vc}
::: {.col}
- 除以两个标准差，剥去物理单位，定义**相关系数**：
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$
- **$|\rho| \le 1$ 的证明（Cauchy–Schwarz）：** 对每一个 $t \in \mathbb{R}$，
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  非负二次式的判别式 $\Delta \le 0$，给出 $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$，并且 $\rho = \pm 1 \iff Y = cX + d$。
- **Hilbert 空间观点：** 在内积 $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$ 下，相关系数字面上就是 $\cos\angle(\tilde{X}, \tilde{Y})$。
:::

::: {.col .fig}
@fig:mdl-prob-correlation
:::
:::
:::

::: {.slide title="陷阱：不相关并不意味着独立（Pitfall: Uncorrelated Does Not Mean Independent）"}
[三个经典反例]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 $\mathrm{Cov}(X, Y) = 0$ 比 $X \perp Y$ 更弱：** 零协方差只排除*线性*斜率；对称的非线性耦合仍使 $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$ 成立。
- **三个反例：** 圆形圆盘（$x^2+y^2 \le 1$）、抛物线（$Y = X^2$），以及随机符号高斯（$Y = SX$，且 $|Y| = |X|$）。
- **表征学习（representation learning）的要点：** 线性 PCA 白化（$\boldsymbol{\Sigma} = \mathbf{I}$）去掉线性相关，但除非特征是*联合*高斯的，否则并不使特征独立。
:::

::: {.col .fig .big}
@fig:ch36-prob-uncorr-dep
:::
:::
:::

::: {.slide title="协方差矩阵与方向方差（The Covariance Matrix and Directional Variance）"}
[随机向量的二阶矩]{.kicker}

对均值向量为 $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$ 的随机向量 $\mathbf{X} = (X_1, \dots, X_n)^\top$，$n \times n$ **协方差矩阵**把全部方差收集在对角线上，把成对协方差收集在非对角线上：

$$\boldsymbol{\Sigma} = \mathbb{E}\bigl[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top\bigr], \qquad \Sigma_{ij} = \mathrm{Cov}(X_i, X_j)$$

- **对称性：** $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$，因为 $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$。
- **半正定（$\boldsymbol{\Sigma} \succeq \mathbf{0}$）：** 把 $\mathbf{X}$ 投影到任何固定方向向量 $\mathbf{a} \in \mathbb{R}^n$ 上，产生一个标量随机变量 $\mathbf{a}^\top \mathbf{X}$，其方差就是二次型：
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$
- **谱解释：** $\boldsymbol{\Sigma}$ 的特征向量指向方差的主轴（PCA），而对我们单位圆盘上对称的飞镖，$\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$。
:::

::: {.slide title="一维换元：概率守恒（1D Change of Variables: Conservation of Probability）"}
[变换如何重塑密度]{.kicker}

::: {.cols .vc}
::: {.col}
- 若 $X$ 具有密度 $p_X$，并且对光滑、严格单调的映射 $g$ 有 $Y = g(X)$，为什么 $p_Y(y) \ne p_X(g^{-1}(y))$？
- **守恒的是概率质量，而不是密度高度：** 宽度为 $\Delta x$ 的区间携带概率 $p_X(x)\Delta x$，并拉伸到宽度 $\Delta y \approx |g'(x)|\Delta x$：
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$
- **正式的一维法则：** 在像区间 $g(I)$ 上，
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$
:::

::: {.col .fig}
@fig:mdl-prob-change-of-variables
:::
:::
:::

::: {.slide title="算例：对数正态与朴素插入（Worked Example: Log-Normal vs. Naive Plug-In）"}
[为什么雅可比因子 1/y 会移动峰值]{.kicker}

::: {.cols .vc}
::: {.col}
- 令 $X \sim \mathcal{N}(0, 1)$ 且 $Y = e^X > 0$。这里 $g^{-1}(y) = \log y$ 且 $\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$，得到**对数正态**密度：
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$
- **峰值移动：** 对 $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ 求导，给出众数（mode） **$y = e^{-1} \approx 0.368$**。
- **朴素 $p_X(\log y)$ 的失败：** 省略 $1/y$ 把峰值放在 $y = 1$，并围出总面积 $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$。
:::

::: {.col .fig}
@!random-variables-change-of-variables
:::
:::
:::

::: {.slide title="多元换元与归一化流（Multivariate Change of Variables and Normalizing Flows）"}
[深度生成模型中的雅可比行列式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\bigl|\det J_g(\mathbf{x})\bigr|$$

- **局部体积拉伸：** 可逆映射 $\mathbf{y} = g(\mathbf{x})$ 按 $|\det J_g(\mathbf{x})|$ 扩张体积，因此堆叠 $L$ 层流减去 $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$。
- **三角仿射耦合（RealNVP）：** 令 $y_1 = x_1$ 且 $y_2 = x_2 e^{s(x_1)} + t(x_1)$，使 $J_g$ 成为下三角，对数行列式为 $O(1)$ 的 $s(x_1)$。
:::

::: {.col .fig}
@fig:ch36-prob-flow-coupling
:::
:::
:::

::: {.slide title="坐标选择：极坐标下的飞镖（Coordinate Choice: The Dart in Polar Coordinates）"}
[用雅可比矩阵解开相依]{.kicker}

经由 $(x, y) = (r\cos\theta, r\sin\theta)$，把飞镖的直角位置 $(x, y)$ 表成极坐标 $(r, \theta)$：

$$J_g(r, \theta) = \begin{pmatrix} \frac{\partial x}{\partial r} & \frac{\partial x}{\partial \theta} \\ \frac{\partial y}{\partial r} & \frac{\partial y}{\partial \theta} \end{pmatrix} = \begin{pmatrix} \cos\theta & -r\sin\theta \\ \sin\theta & r\cos\theta \end{pmatrix} \implies \det J_g(r, \theta) = r(\cos^2\theta + \sin^2\theta) = r$$

- **应用多元换元法则**，从 $(x, y)$（那里 $p_{X,Y} = 1/\pi$）到 $(r, \theta) \in [0, 1] \times [0, 2\pi)$：
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$
- **分解成独立坐标：** 在直角坐标里，$X$ 与 $Y$ 被圆形边缘耦合；在极坐标里，联合密度干净地分解成 $R \perp \Theta$，其中 $p_R(r) = 2r$ 且 $\Theta \sim \mathrm{Unif}[0, 2\pi)$。
:::

::: {.slide title="概念检查：条件化、方差与雅可比矩阵（Concept Check: Conditioning, Variance & Jacobians）"}
[检查理解]{.kicker}

用三个问题检验你对联合分布与密度变换的掌握：

1. **可解释方差（$R^2$）上限：** 用 Eve 定律与最优预测器分解，任何模型 $h(Y)$ 在从 $Y$ 预测飞镖的 $X$ 时，所能达到的最大 $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ 是多少？
2. **$n$ 个可交换（exchangeable）变量的最小相关系数：** 若 $Y_1, \dots, Y_n$ 各自具有方差 $\sigma^2$，并且成对相关系数为 $\rho$，用 $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ 求出可能的最小负相关系数 $\rho$。
3. **无界的变换后密度：** 若 $U \sim \mathrm{Unif}(0, 1)$，$(0, 1)$ 上 $Y = U^2$ 的密度 $p_Y(y)$ 是什么？为什么它在 $y = 0$ 附近冲向无穷，却仍然积分为 $1$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$。对飞镖，$\mathbb{E}[X \mid Y] = 0$ 是常数，因此 $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$，并且对*每一个*预测器 $h(Y)$，上限都是 **$R^2 = 0$**。
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$（当 $\sum_{i=1}^n Y_i = 0$ 时达到，例如 $Y_2 = -Y_1$ 对 $n=2$ 给出 $\rho = -1$）。
3. $g^{-1}(y) = \sqrt{y}$ 的导数是 $\frac{1}{2\sqrt{y}}$，因此在 $(0, 1)$ 上 **$p_Y(y) = \frac{1}{2\sqrt{y}}$**。平方强烈压缩 $0$ 附近的区间，把概率密度堆到 $y \downarrow 0$ 时的 $\infty$，然而 $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$。
:::
:::

::: {.slide title="小结：联合分布与变换（Summary: Joint Distributions and Transformations）"}
[要点]{.kicker}

| 运算 / 定理 | 数学公式 | 飞镖 / 算例基准 | 深度学习中的角色 |
| :--- | :--- | :--- | :--- |
| **边缘化（marginalization）** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | 平坦圆盘 $1/\pi \to$ 半圆 $\frac{2}{\pi}\sqrt{1-x^2}$ | 把潜变量（latent variable）积掉 |
| **条件化与独立性** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$; $X \perp Y \iff p_{X,Y} = p_X p_Y$ | 弦 $\|x\| \le \sqrt{1-y^2}$ 上均匀（相依） | 判别式（discriminative）模型与自回归（autoregressive）模型 |
| **最优均方误差预测器** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | 最优预测器 $h^\star(Y) = \mathbb{E}[X \mid Y]$ | 用 $L_2$ 损失训练的神经网络 |
:::

::: {.slide title="小结：联合分布与变换（续）（Summary: Joint Distributions and Transformations (cont.)）"}
[要点]{.kicker}

| 运算 / 定理 | 数学公式 | 飞镖 / 算例基准 | 深度学习中的角色 |
| :--- | :--- | :--- | :--- |
| **全方差定律** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | 混合：$1.00\text{ (within)} + 2.56\text{ (between)} = 3.56$ | 方差分析、$R^2$ 上限与噪声分解 |
| **协方差与和的方差** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$; $\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | 圆盘上尽管相依仍有 $\mathrm{Cov}(X,Y)=0$ | 蒙特卡洛 $\sigma/\sqrt{n}$ 与集成多样性 |
| **协方差矩阵 $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$; $\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | 圆盘 $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | PCA、特征白化与 Mahalanobis 度量 |
| **雅可比密度法则** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | 对数正态峰值 $e^{-1}$；极坐标 $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | 归一化流与重参数化（reparameterization）密度 |
:::
