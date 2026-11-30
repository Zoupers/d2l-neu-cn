```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 多层感知机（Multilayer Perceptrons）
:label:`sec_mlp`

在 :numref:`chap_classification` 中，softmax 回归（softmax regression）为每个服装类别（class）打分，做法是对输入像素取仿射（affine）加权和，$o_j = \sum_{i=1}^d x_i w_{ij} + b_j$。这种线性形式固化了两个严厉的限制：

1. **单调性（monotonicity）：**增大特征（feature）$x_i$，总会把 $o_j$ 推向同一个方向（$w_{ij} > 0$ 时向上，$w_{ij} < 0$ 时向下）。然而许多真实关系并不单调：体温只要偏离 $37^\circ\textrm{C}$，无论偏向*哪一侧*，人的健康风险都会上升。
2. **没有特征交互（feature interaction）：**把 $x_i$ 增加一个单位，$o_j$ 的改变就是 $w_{ij}$，与其余每一个坐标的取值无关。然而在图像里，$(13, 17)$ 处的一个亮像素意味着什么，完全取决于相邻像素构成的是领口、袖子，还是手提包的肩带。

:numref:`fig_mdl-mlp-temperature-risk` 画出了体温这个例子。最好的线性得分（score）在整个范围内都随温度上升，因此它会把体温过低的病人评为最安全的一个。

![健康风险随体温的变化。风险在 $37^\circ\textrm{C}$ 附近最低，并向两侧上升，而线性得分只能上升或下降。虚线是所绘范围内的最小二乘（least squares）线性拟合。](../img/mdl-mlp-temperature-risk.svg)
:label:`fig_mdl-mlp-temperature-risk`

*多层感知机*（multilayer perceptron, MLP）通过插入一个或多个*隐藏层*（hidden layer）来克服这两个限制：隐藏层把原始输入变换成学到的中间表示（representation），先做一次仿射映射，再施加非线性的*激活函数*（activation function），然后由线性的输出层（output layer）作出最终预测。本节证明，没有任何线性模型（linear model）能解四点异或（XOR）问题；用两个采用修正线性单元（rectified linear unit, ReLU）的隐藏单元（hidden unit）把异或显式解出；考察浅层网络与深层网络能够表示哪些函数；并比较现代深度学习（deep learning）中使用的各种激活函数。

```{.python .input #mlp-multilayer-perceptrons}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mlp-multilayer-perceptrons}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mlp-multilayer-perceptrons}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mlp-multilayer-perceptrons}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## 线性模型的极限：异或问题（Limits of Linear Models: The XOR Problem）

特征交互最鲜明的演示只用四个数据点：单位正方形 $\{0, 1\}^2$ 的四个角，用它们的异或来标注，其中当且仅当*恰好有一个*坐标等于 $1$ 时 $y = 1$：

| $x_1$ | $x_2$ | $y$ |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

注意这一交互：把 $x_1$ 从 $0$ 翻到 $1$，当 $x_2 = 0$ 时 $y$ 增大，当 $x_2 = 1$ 时 $y$ 却减小。

**命题。** 对所有 $w_1, w_2, b \in \mathbb{R}$，线性决策规则（decision rule）「若 $w_1 x_1 + w_2 x_2 + b > 0$ 则预测类别 1」至少会分错四个异或点中的一个。

**证明。** 反设存在 $w_1, w_2, b$ 能把四个角全部分对。两个类别 1 的点 $(0, 1)$ 与 $(1, 0)$ 分别要求 $w_2 + b > 0$ 与 $w_1 + b > 0$，相加得到 $w_1 + w_2 + 2b > 0$。与此同时，两个类别 0 的点 $(0, 0)$ 与 $(1, 1)$ 分别要求 $b \leq 0$ 与 $w_1 + w_2 + b \leq 0$，相加得到 $w_1 + w_2 + 2b \leq 0$，立即矛盾。$\blacksquare$

从几何上看，单位正方形的两条对角线共用中点 $(1/2, 1/2)$（:numref:`fig_mdl-mlp-xor-diagonals`）。任何仿射函数在该点的取值，都等于它在任一条对角线两端点处取值的平均，因此没有直线能把两条对角线分开。

![四个异或点，按类别标注。每条对角线连接同一类别的两个点，两条对角线交于 $(1/2, 1/2)$，因此没有直线能把这两个类别分开。](../img/mdl-mlp-xor-diagonals.svg)
:label:`fig_mdl-mlp-xor-diagonals`

## 隐藏层（Hidden Layers）

### 模型（The Model）

为了摆脱线性，MLP 在输入特征与输出层之间插入一个或多个隐藏层（:numref:`fig_mlp`）。对小批量（minibatch）设计矩阵（design matrix）$\mathbf{X} \in \mathbb{R}^{n \times d}$（$n$ 个样例（example），$d$ 个输入特征）而言，宽度为 $h$ 的单个隐藏层存放权重（weight）$\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ 与偏置（bias）$\mathbf{b}^{(1)} \in \mathbb{R}^h$，输出层则存放权重 $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 与偏置 $\mathbf{b}^{(2)} \in \mathbb{R}^q$。两层（即一个隐藏层）的 MLP 计算

$$
\begin{aligned}
\mathbf{H} &= \phi\left(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}\right),\\
\mathbf{O} &= \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)},
\end{aligned}
$$
:eqlabel:`eq_mlp`

其中偏置沿行广播（broadcast），非线性激活函数 $\phi$ 逐元（elementwise）作用在预激活（pre-activation）$\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ 上，得到隐藏激活 $\mathbf{H} \in \mathbb{R}^{n \times h}$。注意参数（parameter）个数：$(d + 1)h + (h + 1)q$。在 Fashion-MNIST 上（$d = 784, q = 10$），$h = 256$ 个单元的隐藏层有 $785 \times 256 + 257 \times 10 = 203{,}530$ 个参数，是 softmax 回归 $7{,}850$ 个参数的 26 倍。

![一个 MLP，有 4 个输入、1 个含 5 个隐藏单元的隐藏层，以及 3 个输出。两个带参数的层都是全连接（fully connected）的。](../img/mlp.svg)
:label:`fig_mlp`

### 非线性的作用（The Role of the Nonlinearity）

为什么非线性激活 $\phi$ 必不可少？假若省去 $\phi$（令 $\phi(z) = z$），则 $\mathbf{H} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$。把 $\mathbf{H}$ 代入输出方程，两层就塌缩回单个仿射变换：

$$\mathbf{O} = \left(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}\right)\mathbf{W}^{(2)} + \mathbf{b}^{(2)} = \mathbf{X}\underbrace{\mathbf{W}^{(1)}\mathbf{W}^{(2)}}_{\mathbf{W}} + \underbrace{\mathbf{b}^{(1)}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}}_{\mathbf{b}}.$$

没有非线性时，无论堆叠多少个全连接层，函数族都不会超出单个线性层；而且如果某个隐藏层比 $\min(d, q)$ 更窄，它实际上把 $\mathbf{W}$ 限制为低秩（low rank）（见练习 :exref:`ex_mlp-linear-networks`）。插入 ReLU 这样的逐元非线性，

$$\mathrm{ReLU}(z) = \max(z, 0),$$

就能阻止这种代数塌缩。

### 用两个 ReLU 单元求解异或（Solving XOR with Two ReLU Units）

有了 ReLU 激活，隐藏层只用 $h = 2$ 个单元就能干净地解出异或 :cite:`Goodfellow.Bengio.Courville.2016`。取

$$\mathbf{W}^{(1)} = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \quad \mathbf{b}^{(1)} = (0, -1), \quad \mathbf{w}^{(2)} = (1, -2), \quad b^{(2)} = 0.$$

两个隐藏单元都依赖于坐标和 $s = x_1 + x_2$：单元 1 计算 $h_1 = \mathrm{ReLU}(s) = s$，单元 2 计算 $h_2 = \mathrm{ReLU}(s - 1)$，*仅当* $s = 2$（即在 $(1, 1)$）时才打开，于是 $o = h_1 - 2h_2$ 减去 $2$，把输出折回 $0$：

```{.python .input #mlp-xor}
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1, b1 = np.array([[1, 1], [1, 1]]), np.array([0, -1])
w2, b2 = np.array([1, -2]), 0
H = np.maximum(X @ W1 + b1, 0)  # hidden layer with ReLU
o = H @ w2 + b2  # output layer
for x, h, out in zip(X, H, o):
    print(f'x = {x}, h = {h}, o = {out}')
```

看 :numref:`fig_mdl-mlp-xor` 中的几何：隐藏层把类别 1 的*两个*角 $(0, 1)$ 与 $(1, 0)$ 都映到完全相同的隐藏点 $(1, 0)$，因此右图里隐藏空间（hidden space）中的直线 $h_1 - 2h_2 = 1/2$，能在左图的输入空间（input space）中切出并非半空间（halfspace）的对角带 $1/2 < x_1 + x_2 < 3/2$。

![用两个 ReLU 隐藏单元求解异或。左：在输入空间 $(x_1, x_2)$ 中，网络在对角带 $1/2 < x_1 + x_2 < 3/2$ 内预测类别 1。右：在隐藏空间 $(h_1, h_2)$ 中，两个类别 1 的点塌到 $(1, 0)$，单独一条直线 $h_1 - 2h_2 = 1/2$ 就把两个类别分开。](../img/mdl-mlp-xor.svg)
:label:`fig_mdl-mlp-xor`

### 更深的网络（Deeper Networks）

更一般地，$K$ 层 MLP 在 $\mathbf{H}^{(0)} = \mathbf{X}$ 之上堆叠 $K - 1$ 个隐藏层，

$$
\begin{aligned}
\mathbf{H}^{(k)} &= \phi\left(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}\right) \quad (k = 1, \ldots, K-1), \\
\mathbf{O} &= \mathbf{H}^{(K-1)}\mathbf{W}^{(K)} + \mathbf{b}^{(K)},
\end{aligned}
$$

从原始输入一直到类别 logit，建立起表示的复合层次（compositional hierarchy）。

## 表达能力（Expressive Power）

### 万能逼近（Universal Approximation）

单个隐藏层（$K = 2$）所能计算的函数类有多丰富？在实直线上（$d = 1$），每个 ReLU 隐藏单元 $a_j\,\mathrm{ReLU}(x - t_j)$ 贡献一个*铰链*（hinge）：在结点（knot）$t_j$ 的左侧是平的，到了右侧斜率改变 $a_j$（:numref:`fig_mdl-mlp-uat-hinges`）。把 $h$ 个铰链加上一个常数，就得到任意一条有 $h$ 个内部结点的连续分段线性（piecewise-linear）折线；由于闭有界区间 $[a, b]$ 上的任何连续函数，都可以被足够细的折线一致逼近到任意 $\epsilon > 0$ 之内，单个足够宽的 ReLU 隐藏层就能以任意精度逼近任何连续的一维函数。

![在一个区间上，用 ReLU 铰链之和 $a_j\,\mathrm{ReLU}(x - t_j)$ 逼近一条光滑曲线，每一次斜率变化对应一个隐藏单元。](../img/mdl-mlp-uat-hinges.svg)
:label:`fig_mdl-mlp-uat-hinges`

*万能逼近定理*（universal approximation theorem）把这一事实推广到任意输入维数 $d$：单个隐藏层的 MLP 可以使用*任意*连续的非多项式（non-polynomial）激活函数 $\phi$，在 $\mathbb{R}^d$ 的任意紧子集（compact set）上，以任意的一致（uniform）精度逼近*任意*连续函数 :cite:`Cybenko.1989,Leshno.Lin.Pinkus.ea.1993`（经由岭函数（ridge function）与斯通–魏尔斯特拉斯定理（Stone–Weierstrass theorem）的二维证明，见练习 :exref:`ex_mlp-one-hidden-layer`）。

### 深度与空间折叠（Depth and Space Folding）

既然一个隐藏层已经能逼近任何函数，为什么还要构建*深*的网络？因为万能逼近对单个层*需要多少单元*只字未提（单元数可以随 $d$ 指数增长），也没有说梯度下降（gradient descent）能否从有限数据中学出来，或者能否泛化（generalization）。

深度通过*复合*空间折叠（space-folding）映射，获得指数级的参数效率 :cite:`Telgarsky.2016`。考虑由两个 ReLU 单元在 $[0, 1]$ 上计算的一维帐篷函数（tent function）：

$$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2),$$

它在 $[0, 1/2]$ 上从 $0$ 升到 $1$，又在 $[1/2, 1]$ 上落回 $0$（:numref:`fig_mdl-mlp-depth-folding`）。把 $g$ 与自身复合，每一层都把 $[0, 1]$ 对折一次：$g \circ g$ 有 $4$ 段线性片段，$g \circ g \circ g$ 有 $8$ 段，而 $m$ 重复合 $g^{\circ m}$ 由 $m$ 个隐藏层、每层 $2$ 个 ReLU 单元算出（一共 $2m$ 个单元），产生有 $2^m$ 段线性片段的锯齿波（sawtooth wave）。用*单个*隐藏层表示同一条 $2^m$ 段锯齿，至少需要 $2^m - 1$ 个隐藏单元（一层里要 $1{,}023$ 个单元，而 $10$ 层一共只要 $20$ 个，此时 $m = 10$）。

![把两个 ReLU 的帐篷函数 $g$ 与自身复合 $m$ 次，每一层都使线性段的数目加倍，只用 $2m$ 个隐藏单元就产生 $2^m$ 段。](../img/mdl-mlp-depth-folding.svg)
:label:`fig_mdl-mlp-depth-folding`

## 激活函数（Activation Functions）
:label:`subsec_activation-functions`

虽然几乎任何非多项式的 $\phi$ 都足以实现万能逼近，经由梯度下降所作的优化（optimization）却关键地依赖于导数（derivative）$\phi'(z)$。对预激活为 $z_j = \sum_i x_i w^{(1)}_{ij} + b^{(1)}_j$、激活为 $h_j = \phi(z_j)$ 的隐藏单元 $j$，链式法则（chain rule）把每一个流入的权重梯度（gradient）都乘上局部斜率 $\phi'(z_j)$：

$$\frac{\partial l}{\partial w^{(1)}_{ij}} = \frac{\partial l}{\partial h_j}\,\phi'(z_j)\,x_i.$$

凡是 $\phi'(z_j) \approx 0$ 的地方，梯度流（gradient flow）就会停滞。:numref:`fig_mdl-mlp-activations` 比较了四种主要的激活及其导数。

![四种激活函数 $\phi(z)$（左）及其导数 $\phi'(z)$（右）：上方是 ReLU 与 GELU，下方是 sigmoid 与 $\tanh$。](../img/mdl-mlp-activations.svg)
:label:`fig_mdl-mlp-activations`

- **ReLU 与泄漏 ReLU（leaky ReLU）：** $\mathrm{ReLU}(z) = \max(z, 0)$ 在 $z > 0$ 时导数为 $1$，在 $z < 0$ 时导数为 $0$（按惯例在 $z = 0$ 处取 $0$）。因为它的斜率在整个正半轴上恒为 $1$，活跃的 ReLU 单元不会随着 $z$ 增大而衰减梯度 :cite:`Nair.Hinton.2010,Glorot.Bordes.Bengio.2011`。然而，如果某个单元的权重被推到在每一个训练（training）输入上都有 $z < 0$，它的梯度就会永久消失（*死亡 ReLU*（dead ReLU））；*泄漏 ReLU* $\max(z, \alpha z)$ 取 $\alpha \approx 0.01$，在 $z < 0$ 时保留一个小的正斜率，死亡的单元仍能恢复。
- **GELU 与 SiLU（Swish）：** *高斯误差线性单元*（Gaussian error linear unit, GELU）$\mathrm{GELU}(z) = z\,\Phi(z)$（其中 $\Phi$ 是标准正态累积分布函数（cumulative distribution function, CDF））及其近亲 $\mathrm{SiLU}(z) = z\,\sigma(z)$ 抹平了 ReLU 在原点的折点（以斜率 $1/2$ 穿过 $z = 0$，并在 $z \approx -0.75$ 附近有一个平缓的负向凹陷），并用作现代 Transformer 的默认激活 :cite:`Hendrycks.Gimpel.2016`。
- **Sigmoid 与 tanh：** 逻辑 sigmoid $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ 的导数为 $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \leq 1/4$，而零中心的 tanh $\tanh(z) = (1 - e^{-2z})/(1 + e^{-2z}) = 2\sigma(2z) - 1 \in (-1, 1)$（练习 :exref:`ex_mlp-sigmoid-tanh`）的导数为 $1 - \tanh^2(z) \leq 1$。当 $|z|$ 增长到 $\sim 3$ 以外时，两者都饱和成平坦的水平渐近线（$\phi'(z) \to 0$）；把 $\sigma'(z) \leq 1/4$ 连乘过 $K$ 层，梯度至少会变成原来的 $4^{-K}$（*梯度消失*（vanishing gradient），分析见 :numref:`sec_numerical_stability`）。如今，sigmoid 与 $\tanh$ 主要用作循环（recurrent）架构（:numref:`chap_modern_rnn`）里有界的*门*（gate）和状态挤压（squashing）函数。

## 小结

线性模型在每一个坐标上都是单调的，并且无法捕捉异或这样的特征交互。多层感知机在线性输出层之前插入隐藏层 $\mathbf{H}^{(k)} = \phi(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)})$，从而同时克服这两点；若没有非线性激活 $\phi$，堆叠起来的仿射变换会塌缩成单个线性映射。单个足够宽的隐藏层，配上任意连续的非多项式激活，都能在紧集上逼近任何连续函数；而把 $m$ 个隐藏层复合起来，会反复折叠空间，用 $O(m)$ 个单元造出 $2^m$ 个线性区域。在激活函数中，ReLU（$\max(z, 0)$）与 GELU（$z\Phi(z)$）这类整流器（rectifier）在正输入上保持单位或接近单位的斜率，从而避开深层 sigmoid 或 $\tanh$ 堆叠里由尾部饱和造成的梯度衰减。

## 练习

1. **线性网络。** 没有激活函数时，把层叠起来就是把仿射映射复合成另一个仿射映射。考虑这样一个网络：输入维数为 $d$，输出维数为 $q$，隐藏宽度为 $h_1, \ldots, h_{K-1}$。证明它所表示的恰好是权重矩阵 $\mathbf{W}$ 的秩至多为 $\min(h_1, \ldots, h_{K-1})$ 的那些仿射映射 $\mathbf{X}\mathbf{W} + \mathbf{b}$。利用这一结果举一个例子，说明给线性模型增加一个隐藏层会严格缩小它的函数类。
   :exlabel:`ex_mlp-linear-networks`
1. **手算异或。** :numref:`fig_mdl-mlp-xor` 给出一个两单元的 ReLU 网络，它把类别 1 的两个输入映到同一个隐藏点，从而算出异或。
    1. 为另一个两单元 ReLU 网络找到权重：它同样算出异或，但把类别 1 的两个输入映到*不同*的隐藏点，并在四个输入上验证。
    1. 证明：任何只有单个 ReLU 隐藏单元、输出为线性的网络，无论对输出施加什么阈值（threshold），都不能正确分类异或。
1. **Sigmoid 与 tanh。** 这两种挤压函数密切相关。
    1. 证明 $\tanh(z) = 2\sigma(2z) - 1$。
    1. 证明：对每一个以 tanh 为隐藏激活的 MLP，都存在一个架构相同、以 sigmoid 为隐藏激活的 MLP 计算同一个函数，反之亦然。说明权重和偏置如何改变。
   :exlabel:`ex_mlp-sigmoid-tanh`

1. **深度与线性片段。** ● 实直线上，一个有 $h$ 个隐藏单元的单隐藏层 ReLU 网络至多有 $h + 1$ 段线性片段，而每一次与 :numref:`fig_mdl-mlp-depth-folding` 的两单元帐篷复合，都会使片段数加倍。本题针对每层三个单元的网络，把深度带来的收益说精确。
    1. 取三个隐藏单元 $\mathrm{ReLU}(w_j x + b_j)$，输入权重为 $w_1 = w_2 = 1$ 与 $w_3 = -1$，结点 $-b_j/w_j$ 位于 $1/6$、$2/6$ 与 $4/6$。选择输出权重和输出偏置，使网络的输出 $f$ 在 $x = 0, 1/6, 2/6, 4/6, 1$ 处取值 $0, 1, 0, 1, 0$。
    1. 数一数 $f \circ f$ 在 $[0, 1]$ 上有多少段线性片段，以及 $m$ 重复合 $f \circ \cdots \circ f$ 有多少段。从“与 $f$ 复合如何折叠图形”的角度解释，为什么每一次复合是把段数相乘，而不是相加。
    1. $m$ 重复合由一个网络算出，它有 $m$ 个隐藏层，每层三个单元。若用只有单个隐藏层的网络表示同一个函数，需要多少个隐藏单元？比较两个网络的参数个数。

    *改编自 Simon Prince，
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/)，
    习题 4.8。*
1. **一个隐藏层就够了。** ● 在实直线上，单个隐藏层用折线逼近连续函数，每个结点一根铰链。平面上没有结点可放，证明需要另一个想法：只沿一个方向变化的函数。
    1. 设 $\psi$ 在 $\mathbb{R}$ 上连续，且 $\mathbf{w} \in \mathbb{R}^2$。证明单个隐藏层在平面的任意紧子集上一致逼近*岭函数* $\psi(\mathbf{w}^\top \mathbf{x})$，该函数沿每一条与 $\mathbf{w}$ 正交的直线都是常数。
    1. 斯通–魏尔斯特拉斯定理陈述如下。设紧集上一组连续函数对和、积与数乘封闭，包含常数，并且对任意两个不同的点，都包含一个在这两点取值不同的函数。那么该紧集上的每一个连续函数都是这组函数的一致极限。证明 $\cos(\boldsymbol{\omega}^\top \mathbf{x})$ 与 $\sin(\boldsymbol{\omega}^\top \mathbf{x})$ 的有限线性组合（其中 $\boldsymbol{\omega} \in \mathbb{R}^2$）构成这样一组函数。
    1. 由此得出：单个隐藏层能逼近平面的紧子集上的任何连续函数。
   :exlabel:`ex_mlp-one-hidden-layer`

    *改编自 Michael Nielsen，
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap4.html)，
    第 4 章。*

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/90)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/91)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/226)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17984)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.1]{.kicker}

多层感知机：隐藏层与非线性<br>**异或与特征交互 · 隐藏表示 · 万能逼近 · 深度折叠 · 激活函数的导数**
:::
:::

::: {.slide title="线性模型的两个结构性限制"}
[线性为何失败]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个坐标上都单调：**增大特征 $x_i$，总会把 $o_j = \sum_i x_i w_{ij} + b_j$ 推向同一个方向；可是健康风险对体温这样的真实量，在 $37^\circ\textrm{C}$ 的*两侧*都会上升。
- **特征交互为零：**把 $x_i$ 增加 $1$，$o_j$ 就移动 $w_{ij}$，与其他每一个特征的取值无关；而一个亮像素的含义，取决于它的邻居构成的是领口还是袖子。
- **学到的中间特征：**靠手工枚举 $d = 784$ 个像素之间的多像素交互并不可行——隐藏层直接从数据里把它们学出来。
:::

::: {.col .fig .big}
@fig:ch04-mlp-monotonicity-limits
:::
:::
:::

::: {.slide title="异或问题：四个点，没有直线能分开"}
[特征交互]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $\{0, 1\}^2$ 上方向逆转：**把 $x_1$ 从 $0$ 翻到 $1$，当 $x_2 = 0$ 时 $y = x_1 \oplus x_2$ *增大*，当 $x_2 = 1$ 时 $y$ *减小*。
- **不可能性的代数证明：**类别 $1$ 在 $(0, 1), (1, 0)$ 处要求 $w_1 + w_2 + 2b > 0$，而类别 $0$ 在 $(0, 0), (1, 1)$ 处要求 $w_1 + w_2 + 2b \le 0$——矛盾。$\blacksquare$
- **共用的对角线中点：**两条对角线交于 $(1/2, 1/2)$，因此每一个线性分类器（linear classifier）至少分错一个角。
:::

::: {.col .fig .big}
@fig:ch04-mlp-xor-impossibility
:::
:::
:::

::: {.slide title="隐藏层：仿射映射之后接上非线性"}
[MLP 的架构]{.kicker}

MLP 插入一个或多个隐藏层，把小批量 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 变成学到的表示 $\mathbf{H} \in \mathbb{R}^{n \times h}$，再交给输出层，从而克服线性：

::: {.cols .vc}
::: {.col}
$$\mathbf{H} = \phi\left(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}\right)$$
$$\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$$

- **第一层的参数：**$\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ 与按行广播的偏置 $\mathbf{b}^{(1)} \in \mathbb{R}^h$ 算出预激活 $\mathbf{Z} \in \mathbb{R}^{n \times h}$。
- **逐元激活 $\phi$：**逐个元素施加一个标量非线性（例如 $\mathrm{ReLU}(z) = \max(z, 0)$）。
- **输出层：**$\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ 与 $\mathbf{b}^{(2)} \in \mathbb{R}^q$ 把隐藏特征 $\mathbf{H}$ 映到类别 logit $\mathbf{O} \in \mathbb{R}^{n \times q}$。
:::

::: {.col .fig}
![](../img/mlp.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为何不带 φ 地堆叠线性层会塌缩"}
[非线性的作用]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{O} = \mathbf{X}\underbrace{\mathbf{W}^{(1)}\mathbf{W}^{(2)}}_{\mathbf{W}} + \underbrace{\mathbf{b}^{(1)}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}}_{\mathbf{b}}$$

- **表达能力毫无增益：**没有 $\phi$，任何一叠线性层都乘开成单个 $d \times q$ 的仿射映射，照样解不了异或。
- **低秩瓶颈（low-rank bottleneck）：**若 $h_k < \min(d, q)$，则 $\mathrm{rank}(\mathbf{W}) \le h_k$，线性模型类被严格*缩小*。
- **非线性打断结合律（associativity）：**逐元的 $\mathrm{ReLU}(z) = \max(z, 0)$ 使得 $\mathrm{ReLU}(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}$ 不能分解成 $\mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)})$。
:::

::: {.col .fig}
@fig:ch04-mlp-linear-collapse
:::
:::
:::

::: {.slide title="用两个 ReLU 隐藏单元显式求解异或"}
[构造性的例子]{.kicker}

取 $h = 2$ 个 ReLU 隐藏单元，让两个单元都读取坐标和 $s = x_1 + x_2$，阈值放在 $0$ 与 $1$，就能以闭式（closed form）解出异或：

@mlp-xor

- **单元 1（$h_1 = \mathrm{ReLU}(x_1 + x_2)$）：**在全部四个角上跟踪和 $s \in \{0, 1, 2\}$。
- **单元 2（$h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$）：**在 $(0, 0), (0, 1), (1, 0)$ 上保持为 $0$，*仅*在 $(1, 1)$ 打开（$h_2 = 1$），于是 $o = h_1 - 2h_2$ 减去 $2$，把 $(1, 1)$ 折回 $0$。
:::

::: {.slide title="另一组异或权重，以及单单元的极限"}
[构造性的例子 · 是否唯一]{.kicker}

::: {.cols .vc}
::: {.col}
- **不同的隐藏点：**令 $h_1 = \mathrm{ReLU}(x_1 - x_2)$、$h_2 = \mathrm{ReLU}(x_2 - x_1)$，则 $(1, 0) \mapsto (1, 0)$、$(0, 1) \mapsto (0, 1)$，同时类别 0 的两个角 $(0, 0)$ 与 $(1, 1)$ 都塌到 $(0, 0)$，于是 $o = h_1 + h_2$ 干净地解出异或。
- **为什么 1 个 ReLU 隐藏单元解不了异或：**单个单元 $h_1 = \mathrm{ReLU}(w_1 x_1 + w_2 x_2 + b)$ 沿 $(w_1, w_2)$ 单调，只能切出一个半空间，因此 $h \ge 2$ 已是最少。
:::

::: {.col .fig .big}
@fig:ch04-mlp-xor-two-solutions
:::
:::
:::

::: {.slide title="异或的几何：把空间折叠到线性可分"}
[表示学习（representation learning）]{.kicker}

把输入空间 $(x_1, x_2)$ 与学到的隐藏空间 $(h_1, h_2)$ 并排画出来，就能看出隐藏层如何给线性不可分的集合分类：

::: {.cols .vc}
::: {.col}
- **输入空间（左）：**网络用两个半空间的交，切出对角带 $1/2 < x_1 + x_2 < 3/2$。
- **隐藏空间（右）：**映射 $(x_1, x_2) \mapsto (h_1, h_2)$ 沿 $x_1 + x_2 = 1$ 把单位正方形折起，使类别 1 的*两个*角 $(0, 1)$ 与 $(1, 0)$ 都落到同一个隐藏点 $(1, 0)$。
- **线性读出（linear readout）：**在隐藏空间里，单独一条直线 $h_1 - 2h_2 = 1/2$ 把类别 $1$ 与类别 $0$ 干净地分开。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-xor.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数规模与深层的复合层次"}
[从 2 层到 K 层]{.kicker}

::: {.cols .vc}
::: {.col}
- **一般的单隐藏层参数个数：**$(d + 1)h + (h + 1)q = dh + h + hq + q$ 个参数，每个样例有 $dh + hq$ 次乘加（multiply-add）。
- **Fashion-MNIST 上第一层占主导（$d = 784, h = 256, q = 10$）：**$\mathbf{W}^{(1)}, \mathbf{b}^{(1)}$ 占 $203{,}530$ 个参数中的 $785 \times 256 = 200{,}960$ 个，将近整个模型的 $99\%$。
- **再加第二个隐藏层（$256 \to 256$）：**增加 $257 \times 256 = 65{,}792$ 个参数（合计 $269{,}322$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-param-scaling
:::
:::
:::

::: {.slide title="一维万能逼近：ReLU 铰链之和"}
[表达能力 · 宽度]{.kicker}

单个隐藏层（$K = 2$）能表示哪些函数？在实直线上（$d = 1$），每个 ReLU 单元 $a_j\,\mathrm{ReLU}(x - t_j)$ 都是结点 $t_j$ 处的一根*铰链*：

::: {.cols .vc}
::: {.col}
- **分段线性折线：**单元 $j$ 在 $x \le t_j$ 时为 $0$，在 $x > t_j$ 时把总斜率改变 $a_j$。把 $h$ 个铰链加上一个输出偏置，就能构造*任何*有 $h$ 个内部结点的连续折线（$h + 1$ 段线性段）。
- **在 $[a, b]$ 上的一致逼近：**闭有界区间上的任何连续函数，都可以用足够细的折线逼近到任意 $\epsilon > 0$ 以内，因此足够宽的单个 ReLU 层能逼近任何连续的一维函数。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-uat-hinges.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="万能逼近定理及其限度"}
[表达能力 · 保证对照现实]{.kicker}

::: {.cols .vc}
::: {.col}
- **万能逼近（Cybenko，1989；Leshno 等人，1993）：**对任意连续的非多项式 $\phi$ 以及紧集 $K \subset \mathbb{R}^d$ 上的连续 $f$，单隐藏层 MLP $g(\mathbf{x}) = \sum_{j=1}^h v_j\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ 满足 $\sup_{\mathbf{x} \in K}|f(\mathbf{x}) - g(\mathbf{x})| < \epsilon$。
- **指数宽度诅咒（exponential width curse）：**用单个隐藏层去匹配 $\mathbb{R}^d$ 中振荡的函数，可能需要 $h = \Omega(\epsilon^{-d})$ 个单元。
- **并不保证学得到：**它证明好的权重*存在*，并没有证明随机梯度下降（stochastic gradient descent, SGD）找得到它们，也没有证明能从有限样本中泛化。
:::

::: {.col .fig .big}
@fig:ch04-mlp-uat-curse
:::
:::
:::

::: {.slide title="深度为何重要：复合折叠使片段数相乘"}
[表达能力 · 深度的效率]{.kicker}

往*单个*隐藏层里加单元，是一根一根地加铰链（$h + 1$ 段线性片段）；把层叠起来，则是*复合*空间折叠映射，从而使线性片段的数目**相乘**（Telgarsky，2016）：

::: {.cols .vc}
::: {.col}
- **两个 ReLU 的帐篷映射：**在 $[0, 1]$ 上，两个 ReLU 单元算出对称的帐篷函数：
  $$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2)$$
- **沿深度的指数折叠：**每一次与 $g$ 复合都把 $[0, 1]$ 对折，线性段随之加倍：$g^{\circ m}$ 有 $2^m$ 段线性片段，只用 $m$ 个隐藏层、每层 $2$ 个单元（一共 $2m$ 个单元）。
- **10 层对 1 层：**当 $m = 10$ 时，$20$ 个 ReLU 单元的深层网络产生 $2^{10} = 1{,}024$ 段；要用一个隐藏层配齐，则需要 $2^{10} - 1 = 1{,}023$ 个单元。
:::

::: {.col .fig}
![](../img/mdl-mlp-depth-folding.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="激活函数与梯度流"}
[激活函数 · 概览]{.kicker}

虽然任何非多项式的 $\phi$ 都足以实现万能逼近，用梯度下降来训练却取决于导数 $\phi'(z)$；按链式法则，它给每一个流入的权重梯度加了一道门：

::: {.cols .vc}
::: {.col}
$$\frac{\partial l}{\partial w^{(1)}_{ij}} = \frac{\partial l}{\partial h_j}\,\phi'(z_j)\,x_i$$

- **整流型激活（上）：**ReLU 在正的预激活上保持斜率 $1$，GELU 在 $z \gtrsim 1$ 之后斜率接近 $1$，梯度可以不衰减地穿过很深的堆叠。
- **挤压型激活（下）：**sigmoid 与 $\tanh$ 把 $\mathbb{R}$ 压进有界区间，因此在两侧尾部（$|z| \gtrsim 3$）导数趋于 $\phi'(z) \to 0$，出现饱和。
:::

::: {.col .fig}
![](../img/mdl-mlp-activations.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="整流型激活：ReLU、泄漏 ReLU 与 GELU"}
[激活函数 · 非饱和（non-saturating）]{.kicker}

现代深层网络在隐藏层上默认使用整流型非线性，因为它们在正输入上从不饱和：

- **ReLU（$\mathrm{ReLU}(z) = \max(z, 0)$）：**$z > 0$ 时导数为 $1$，$z < 0$ 时为 $0$（按惯例在 $z = 0$ 处取 $0$）。一次比较就能求值，并在活跃单元上不衰减地传递梯度。
- **死亡 ReLU 的陷阱与泄漏 ReLU：**若一次大的梯度步把某个单元的权重推到在*每一个*训练样例上都有 $z_j < 0$，则 $\phi'(z_j) = 0$ 会把它的权重梯度永久清零。*泄漏 ReLU* $\max(z, \alpha z)$ 取 $\alpha \approx 0.01$，在负半轴保留一个小斜率，不活跃的单元仍能恢复。
- **GELU（$z\,\Phi(z)$）与 SiLU（$z\,\sigma(z)$）：**用标准正态累积分布函数 $\Phi(z)$（或逻辑 sigmoid $\sigma(z)$）给 $z$ 加权，从而抹平 ReLU 在 $z = 0$ 处的折点（那里 $\mathrm{GELU}'(0) = 1/2$），并在 $z \approx -0.75$ 附近有一个轻微的负向凹陷。这是现代 Transformer 的标准做法。
:::

::: {.slide title="挤压型激活：sigmoid、tanh 与饱和"}
[激活函数 · 有界的门]{.kicker}

经典神经网络用光滑的 S 形曲线把 $\mathbb{R}$ 挤进 $(0, 1)$ 或 $(-1, 1)$，但梯度会随深度严重衰减：

- **逻辑 sigmoid：**$\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ 的导数为 $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$（在 $z = 0$ 达到峰值）。即便靠近 $z = 0$，叠上 $K = 10$ 层 sigmoid 也会把梯度至少乘上 $4^{-10} \approx 10^{-6}$。
- **tanh：**$\tanh(z) = \frac{1 - e^{-2z}}{1 + e^{-2z}} = 2\sigma(2z) - 1 \in (-1, 1)$ 是零中心的，在 $z = 0$ 处导数 $1 - \tanh^2(z) \le 1$，从而避开原点附近 $1/4$ 的惩罚。
- **$|z| = 4$ 处的尾部饱和：**在 $z = \pm 4$，$\sigma'(\pm 4) \approx 0.018$，且 $\tanh'(\pm 4) \approx 0.0013$——两者都把梯度压缩掉 $>98\%$。如今，$\sigma$ 与 $\tanh$ 用作概率输出，或在长短期记忆（long short-term memory, LSTM）与门控循环单元（gated recurrent unit, GRU）里做乘法门，而不是深层的隐藏激活。
:::

::: {.slide title="激活函数导数的定量比较"}
[激活函数 · 对照]{.kicker}

::: {.cols .vc}
::: {.col}
- **正尾部（$z = +4$）：**ReLU、泄漏 ReLU 与 GELU 都保持单位斜率（$\phi'(+4) = 1.000$），而 sigmoid（$0.018$）与 $\tanh$（$0.0013$）把梯度衰减掉 $>98\%$。
- **原点（$z = 0$）：**sigmoid 在 $\sigma'(0) = 0.25$ 达到峰值（即便没有饱和，每一层也有 $4\times$ 的收缩）；$\tanh'(0) = 1.00$，且 $\mathrm{GELU}'(0) = 0.50$。
- **负尾部（$z = -4$）：**ReLU 为 $0$（若在全部输入上都有 $z < 0$，单元就死了）；泄漏 ReLU 保留斜率 $0.01$ 以便恢复。
:::

::: {.col .fig .big}
@fig:ch04-mlp-rectifier-vs-squashing
:::
:::
:::

::: {.slide title="概念检查：参数、片段与梯度存活"}
[检查]{.kicker}

用三道速算检验你对 MLP 机制的掌握：

1. **两隐藏层的参数个数：**在 Fashion-MNIST 上（$d = 784, q = 10$），两个隐藏层宽度均为 $256$ 的 MLP（$784 \to 256 \to 256 \to 10$，含偏置）一共有多少参数？若把所有 $\phi$ 都去掉呢？
2. **深度与宽度的片段数：**输入与输出都是一维时，$12$ 个 ReLU 单元放在 $1$ 个宽度为 $12$ 的隐藏层里，对比放进 $6$ 个宽度为 $2$ 的隐藏层，各能造出多少段线性片段？
3. **5 层的斜率乘积：**一串 $5$ 个隐藏单元，权重均为单位权重（$w = 1$）。若每个单元在 sigmoid 下位于 $z = 0$，对比在 ReLU 下位于 $z = 4$，上游梯度能存活下来的比例各是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **参数：**$785 \times 256 + 257 \times 256 + 257 \times 10 = 200{,}960 + 65{,}792 + 2{,}570 = 269{,}322$。没有 $\phi$ 时，整个网络塌缩成单个 $784 \times 10$ 的仿射映射（有效参数 $7{,}850$ 个）。
2. **片段：**一层 $12$ 个单元至多产生 $12 + 1 = 13$ 段；$6$ 层、每层 $2$ 个单元（$g^{\circ 6}$）产生 $2^6 = 64$ 段。
3. **梯度存活：**sigmoid 在 $z = 0$ 保留 $(1/4)^5 = 1/1024 \approx 0.1\%$；ReLU 在 $z = 4$ 保留 $1^5 = 100\%$。
:::
:::

::: {.slide title="小结：多层感知机与激活函数"}
[要点]{.kicker}

| 概念 / 运算 | 数学形式 | 关键性质 / 复杂度 | 在深度学习中的作用 |
|:--|:--|:--|:--|
| **单隐藏层 MLP** | $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ | $(d + 1)h + (h + 1)q$ 个参数 | 学习非线性的特征交互（例如异或、图像的局部） |
| **线性塌缩（$\phi = \mathrm{id}$）** | $\mathbf{O} = \mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)}) + \mathbf{b}$ | 秩 $\le \min(d, h, q)$ | 证明每一个隐藏层都必须有非线性 $\phi$ |
| **万能逼近** | $\sum_{j=1}^h v_j\,\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ | 在紧集 $K \subset \mathbb{R}^d$ 上逼近任何连续的 $f$ | 保证 $K = 2$ 时存在这样的网络，但宽度 $h$ 可以按 $\Omega(\epsilon^{-d})$ 增长 |
| **深度的空间折叠** | 带两个 ReLU 帐篷 $g$ 的 $g^{\circ m}(z)$ | 用 $2m$ 个单元得到 $2^m$ 段（$O(m)$ 相对 $O(2^m)$） | 解释深层复合为何能获得指数级的参数效率 |
| **ReLU / GELU** | $\max(z, 0)$ / $z\,\Phi(z)$ | $z \gg 0$ 时 $\phi'(z) = 1$；$z \ll 0$ 时 $\phi'(z) = 0$ | 隐藏层的默认激活；避免尾部的梯度饱和 |
| **Sigmoid / tanh** | $\frac{1}{1+e^{-z}}$ / $2\sigma(2z) - 1$ | $\sigma'(0) = 1/4$，$\tanh'(0) = 1$；$\phi'(\pm 4) < 0.02$ | 有界的门、二元概率，以及循环状态的挤压函数 |
:::
