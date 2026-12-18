# 实践中的谱（Spectra in Practice）
:label:`sec_mdl-spectra-in-practice`

在 :numref:`sec_mdl-eigendecompositions` 中，我们的矩阵（matrix）小到可以手工分解，而它们的特征值（eigenvalue）兑现了每一项承诺：冲浪者的误差在每一次点击时都缩小到 $1/4$，正如第二个特征值所预言的。一离开教科书里的例子，这两份安慰都消失了。万维网的链接矩阵有数十亿行，因此没有人写下它的特征多项式（characteristic polynomial），也没有人计算一次完整的特征分解（eigendecomposition）。即使特征值已知，它们承诺的也比看上去少。一个若当块（Jordan block）的两个特征值都是 $0.99$，它的范数（norm）仍然先增长到 37 才衰减（:numref:`subsec_mdl-jordan`），而穿过一个循环网络（recurrent network）的反向传播（backpropagation）把一个梯度（gradient）乘上五十个*不同*的矩阵，而不是把一个矩阵作用五十次。

本节依次处理这两个问题。第一，对一个大到根本无法分解的矩阵，关于它的特征值我们能知道什么？多得令人惊讶：单凭分量就把全部特征值限制在复平面（complex plane）的少数几个圆盘里，而反复的矩阵–向量乘法，也就是在大规模下仍然便宜的那一种运算，找出最大的特征值和它的特征向量（eigenvector）。PageRank 最初就是这样算出来的。第二，关于有限步数，或者关于一串不断变化的矩阵的乘积，特征值留下了什么没说？这里的答案是发人深省的。特征值掌管单独一个矩阵的幂的长期行为；对其他一切，我们需要矩阵范数，最终还需要 :numref:`sec_mdl-svd-low-rank` 的奇异值（singular value）。

下面并非每一个话题在深度学习中都有同样的分量，知道该把注意力放在哪里是有帮助的。三个想法在全书中反复出现。幂迭代（power iteration）（:numref:`subsec_mdl-power-iteration`）估计一个层（layer）的最大拉伸，它是谱归一化（spectral normalization）（:numref:`subsec_mdl-spectrum-control`）背后的主力。暂态增长（transient growth）与雅可比矩阵（Jacobian）的乘积（:numref:`subsec_mdl-transient-growth`、:numref:`subsec_mdl-jacobian-products`）提供 :numref:`sec_bptt` 中梯度爆炸与梯度消失背后的数学。而 :numref:`subsec_mdl-random-matrices` 的随机矩阵（random matrix）为 :numref:`sec_numerical_stability` 在初始化时的权重矩阵建立模型。Gershgorin 定理和 PageRank 是经典的亮点，在深度学习中出现得较少，因此赶时间的读者可以把两者都略读；伪谱（pseudospectrum）（:numref:`subsec_mdl-pseudospectra`）是一种专门的诊断，同样可以在第一遍阅读时跳过。下面所有的数值例子都使用 NumPy。
```{.python .input #mdl-spectra-in-practice-imports}
#@tab mxnet
import numpy as np
```

```{.python .input #mdl-spectra-in-practice-imports}
#@tab pytorch
import numpy as np
```

```{.python .input #mdl-spectra-in-practice-imports}
#@tab tensorflow
import numpy as np
```

```{.python .input #mdl-spectra-in-practice-imports}
#@tab jax
import numpy as np
```
## 定位并计算特征值（Locating and Computing Eigenvalues）

### Gershgorin 圆盘（Gershgorin Discs）
:label:`subsec_mdl-gershgorin`

我们能否大致说出一个矩阵的特征值落在哪里，而完全不去计算它们？对一个对角矩阵，特征值就是对角元。直觉提示，如果非对角分量很小，特征值就应当留在那些对角元附近。下面这条定理把这个直觉变得精确，而它的证明只有三行。

**定理（Gershgorin** :cite:`Gershgorin.1931`**）。** 设 $\mathbf{A}=(a_{ij})$ 是任何一个 $n\times n$ 矩阵，并对每一行 $i$ 设 $r_i=\sum_{j\neq i}|a_{ij}|$ 为它的非对角分量的绝对值之和。设 $\mathcal{D}_i$ 是复平面上以 $a_{ii}$ 为圆心、以 $r_i$ 为半径的闭圆盘（Gershgorin disc）。那么 $\mathbf{A}$ 的每一个特征值都落在并集 $\bigcup_i\mathcal{D}_i$ 中。

**证明。** 设 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 且 $\mathbf{v}\neq\mathbf 0$，并选取一个指标 $i$，使 $\mathbf{v}$ 在那里的分量幅度最大，从而对所有 $j$ 有 $|v_i|\ge|v_j|$，且 $v_i\neq0$。读出 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 的第 $i$ 行，得到

$$
\sum_j a_{ij}v_j = \lambda v_i
\quad\Longrightarrow\quad
(\lambda - a_{ii})\,v_i = \sum_{j\neq i} a_{ij} v_j .
$$

两边除以 $v_i$ 并取绝对值，我们用到对每一个 $j$ 有 $|v_j/v_i|\le 1$ 这一事实：

$$
|\lambda - a_{ii}|
  = \Bigl|\sum_{j\neq i} a_{ij}\,\tfrac{v_j}{v_i}\Bigr|
  \le \sum_{j\neq i} |a_{ij}| = r_i ,
$$

这就是说 $\lambda\in\mathcal{D}_i$。$\blacksquare$

注意这个证明实际上告诉了我们什么：每一个特征值落入它的特征向量最大的那一行的圆盘。因为我们事先不知道是哪一行，这条定理只保证每一个特征值落在全部 $n$ 个圆盘的并集里的某处。为了看见它如何起作用，考虑这个非对称矩阵

$$
\mathbf A=\begin{pmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{pmatrix}.
$$
:eqlabel:`eq_mdl-gershgorin-example`

它的三个圆盘圆心是 $4$、$4$ 和 $1$，半径是 $1$、$1.5$ 和 $0.5$。圆心在 $4$ 的两个圆盘重叠（事实上，一个坐在另一个里面），而圆心在 $1$ 的圆盘与它们完全分开，因为 $|4-1|=3>1.5+0.5$。实际的特征值是 $3.99\pm0.96i$ 和 $1.03$：复共轭（conjugate）对坐在圆心为 $4$ 的两个圆盘里，而实特征值坐在圆心为 $1$ 的孤立圆盘里。:numref:`fig_mdl-la-gershgorin` 把这些圆盘和特征值一起画出来。

![正文中那个 $3\times3$ 矩阵的 Gershgorin 圆盘（圆心在对角元，半径由每一行非对角分量的绝对值之和给出）以及它的特征值（叉号）。圆心在 4 的两个重叠圆盘一起容纳两个特征值，即那一对复数；圆心在 1 的不相交圆盘容纳第三个。](../img/mdl-la-gershgorin.svg)
:label:`fig_mdl-la-gershgorin`

这种拆分，两个特征值在重叠的那一对里、一个在孤立的圆盘里，并不是偶然。*如果 $m$ 个圆盘的一个并集是连通的，并且与其余所有圆盘都不相交，它就恰好含有 $m$ 个特征值*，按重数（multiplicity）计算。理由是连续性：当我们把非对角分量从零缩放到它们的实际值时，特征值从对角元出发并连续地移动，因此它们永远不能跳过被分开的圆盘组之间的那道空的间隙 :cite:`Horn.Johnson.2012`。让我们在数值上验证圆心、半径和特征值。
```{.python .input #eigendecomposition-gershgorin-circle-theorem}
A = np.array([[4.0, 1.0, 0.0],
              [-1.0, 4.0, 0.5],
              [0.5, 0.0, 1.0]])
centres = np.diag(A)
radii = np.abs(A).sum(axis=1) - np.abs(centres)
print('centres:', centres, '  radii:', radii)
for z in np.linalg.eigvals(A):
    print(f'eigenvalue {z:.3f}   distances to the centres: '
          f'{np.abs(z - centres).round(2)}')
```
这里这对复数离 $4$ 的距离是 $0.96$，正好靠近半径为 $1$ 的内圆盘的边缘，说明 Gershgorin 的界可以几乎是紧的。

一个直接的推论完全不需要计算。如果 $\mathbf{A}$ 是*严格对角占优*（strictly diagonally dominant）的，并且对角元为正，意思是对每一个 $i$ 有 $a_{ii}>r_i$，那么每一个圆盘都严格落在开的右半平面里。零不可能是特征值，因此 $\mathbf{A}$ 自动是可逆（invertible）的。如果 $\mathbf{A}$ 还是对称（symmetric）的，它的特征值是实的并且严格为正，这使它成为正定（positive definite）的。

### 幂迭代（Power Iteration）
:label:`subsec_mdl-power-iteration`

Gershgorin 圆盘对特征值的定位只是粗略的。如果我们想要一个有十亿行的矩阵的准确特征值呢？分解这样一个矩阵是不可能的，然而如果它是稀疏（sparse）的，我们仍然可以便宜地把它乘到一个向量上。如果我们从一个向量 $\mathbf{v}_0$ 出发，只是一遍又一遍地乘上 $\mathbf{A}$，会发生什么？

:numref:`subsec_mdl-diagonalization` 的幂展开 $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ 给出答案。假设 $\mathbf{A}$ 可对角化（diagonalizable），特征向量为 $\mathbf{v}_i$，按其特征值的幅度排序，并假设最大的特征值是*严格占优*（strictly dominant）的，意思是 $|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$。（当 $\mathbf{A}$ 是实的时，严格占优也迫使 $\lambda_1$ 是实的，因为一个复特征值会与它的复共轭共享模。）把 $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ 展开并提出 $\lambda_1^k$，得到

$$
\mathbf{A}^k\mathbf{v}_0
  = \sum_{i=1}^{n} c_i\lambda_i^k\mathbf{v}_i
  = \lambda_1^k\Bigl(c_1\mathbf{v}_1
       + \sum_{i\ge2} c_i\Bigl(\tfrac{\lambda_i}{\lambda_1}\Bigr)^{k}\mathbf{v}_i\Bigr).
$$
:eqlabel:`eq_mdl-power-iter`

每一个比值 $|\lambda_i/\lambda_1|$（$i\ge 2$）都严格小于 $1$，因此随着 $k$ 增长，每一个尾项都消失。只要 $c_1\neq 0$，括号就收敛到 $c_1\mathbf{v}_1$。因此 $\mathbf{A}^k\mathbf{v}_0$ 的方向趋近占优特征向量 $\mathbf{v}_1$，误差像 $|\lambda_2/\lambda_1|^k$ 那样衰减，而它的长度在每一步按一个趋近 $|\lambda_1|$ 的因子缩放。为了不让分量上溢（overflow）或下溢（underflow），我们在每一次乘法之后把向量归一化回单位长度；这个简单的循环就是*幂迭代* :cite:`Golub.Van-Loan.1996`。当 $\mathbf{A}$ 对称时，对特征值本身我们还能做得更好：当前迭代的 Rayleigh 商（Rayleigh quotient）以平方速率 $|\lambda_2/\lambda_1|^{2k}$ 收敛到 $\lambda_1$。因为一个对称矩阵的特征向量是正交（orthogonal）的，大小为 $\delta$ 的方向偏差只把 Rayleigh 商移动 $O(\delta^2)$（练习 :exref:`ex_mdl-eigendecomposition-power-iteration-rates`）。

我们可以在一个具体的 $2\times 2$ 例子里看见这两种速率。在 :numref:`sec_linear-algebra` 中，我们从 $\mathbf{e}_1$ 出发计算了 $\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 的迭代：$(2,1)$、$(5,4)$、$(14,13)$，以及一般的 $\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$。用单位特征向量 $\mathbf{v}_1=(1,1)/\sqrt2$ 与 $\mathbf{v}_2=(1,-1)/\sqrt2$ 来写，我们有 $\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$，因此

$$
\mathbf S^k\mathbf e_1=\frac{3^k\mathbf v_1+\mathbf v_2}{\sqrt2},
\qquad
\tan\angle(\mathbf S^k\mathbf e_1,\mathbf v_1)=3^{-k},
\qquad
3-R(\mathbf S^k\mathbf e_1)=\frac{2}{9^k+1}.
$$

由于 $|\lambda_2/\lambda_1|=1/3$，方向误差在每一步下降到 $1/3$：与 $\mathbf{v}_1$ 的夹角的正弦在 $k=1,2,3$ 时是 $0.316$、$0.110$ 和 $0.037$。与此同时，Rayleigh 商的误差每一步下降到 $1/9$：$0.2$、$0.024$ 和 $0.0027$。:numref:`fig_mdl-la-power-iter` 在对数尺度上画出这两条曲线。

![从 $\mathbf e_1$ 出发、在 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 上的幂迭代。方向误差每一步下降到 $1/3$，而特征值估计每一步改进到 $1/9$，这个平方速率来自正交的特征向量。虚线给出 $3^{-k}$ 与 $2\cdot9^{-k}$。](../img/mdl-la-power-iter.svg)
:label:`fig_mdl-la-power-iter`

幂迭代何时会失败？:eqref:`eq_mdl-power-iter` 里的两个假设要紧。第一，起始向量沿 $\mathbf{v}_1$ 需要一个非零分量（$c_1\neq 0$）；随机选取 $\mathbf{v}_0$ 以概率一保证这一点。第二，最大的特征值必须是严格占优的。如果最大的模由一对复共轭共享，迭代的占优分量就会无限期地旋转，而不是安定到单独一条直线上。相继范数的比值于是永远振荡，正如 :numref:`subsec_mdl-complex-rotation` 的贯穿矩阵那样。然而即使在那种情形，几何平均 $\|\mathbf A^k\mathbf v_0\|^{1/k}$ 仍然收敛到最大的模。

分量严格为正的矩阵完全避开这个麻烦：正如我们将在 :numref:`subsec_mdl-pagerank` 中看到的，Perron–Frobenius 定理（Perron–Frobenius theorem）保证一个实的、单重（simple）的、严格占优的特征值。让我们检验这一点：在一个分量从 $[0,1]$ 上均匀抽取的随机 $5\times 5$ 矩阵上跑 200 步幂迭代，从一个随机向量出发，并把最终的范数比值与真正的最大特征值的模比较。
```{.python .input #eigendecomposition-power-iteration}
A = np.random.rand(5, 5)                 # positive entries
v = np.random.randn(5)
for _ in range(200):
    Av = A @ v
    ratio = np.linalg.norm(Av) / np.linalg.norm(v)
    v = Av / np.linalg.norm(Av)
mods = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
print(f'norm ratio after 200 steps = {ratio:.10f}')
print(f'largest |eigenvalue|       = {mods[0]:.10f}')
print(f'|lambda_2| / |lambda_1|    = {mods[1] / mods[0]:.3f}')
```
在每一次抽取上，范数比值都与最大特征值的模相符到所有印出的数字。为了看看这种快速收敛有多典型，让我们在 $10{,}000$ 个这样的正矩阵上计算间隙比 $|\lambda_2/\lambda_1|$。作为比较，我们也抽取 $10{,}000$ 个带有标准高斯（Gaussian）分量的矩阵，它们没有正性的保证，并度量它们的占优特征值构成复共轭对的频率。
```{.python .input #mdl-spectra-in-practice-power-iteration-1}
mods = np.sort(np.abs(np.linalg.eigvals(np.random.rand(10000, 5, 5))), axis=1)
print('uniform entries, gap ratio |lambda_2| / |lambda_1|, 5% and 95% quantiles:',
      np.quantile(mods[:, -2] / mods[:, -1], [0.05, 0.95]).round(2))
lam = np.linalg.eigvals(np.random.randn(10000, 5, 5))
top = lam[np.arange(10000), np.abs(lam).argmax(axis=1)]   # a dominant eigenvalue
print('Gaussian entries, fraction with a complex dominant pair:',
      np.mean(top.imag != 0).round(2))
```
对均匀的正分量，间隙比在十次抽取里有九次落在大约 $0.14$ 与 $0.37$ 之间，因此 200 次迭代把方向误差远远压到浮点（floating-point）精度之下。对照之下，对高斯分量，大约十次抽取里有四次有一对复的占优特征值，而在那些矩阵上范数比值永远不安定下来。

### PageRank
:label:`subsec_mdl-pagerank`

对分量非负的矩阵，占优特征向量往往正是我们关心的对象，而幂迭代就是我们计算它的方式。为了说明这个特征向量何时唯一并且表现良好，把一个非负矩阵称为*不可约*（irreducible）的，如果在那个有向图（directed graph）里——只要 $a_{ij}>0$ 就放一条边 $j\to i$——每一个节点都能到达每一个其他节点。*Perron–Frobenius 定理* :cite:`Horn.Johnson.2012` 保证，任何一个不可约的非负矩阵都有一个实的、正的特征值，等于它的全部特征值中最大的模，这个特征值是单重的，并且它的特征向量可以选成分量严格为正。如果这个矩阵的每一个分量都严格为正，这个特征值还是严格占优的，意思是每一个其他特征值的模都严格更小。

Google 最初的 PageRank 算法 :cite:`Brin.Page.1998` 把网页排序变成恰好这样一个特征向量问题。考虑一个三页的微型万维网，链接为 $1\to2$、$2\to1$ 和 $2\to3$。一个随机冲浪者均匀随机地跟随一条出链。页面 $3$ 没有出链，因此我们修补这个死胡同，让冲浪者以相等的概率从页面 $3$ 跳到任何一个页面。修补后的转移矩阵 $\mathbf{P}$ 是列随机（column-stochastic）的，第 $j$ 列存放从页面 $j$ 出发的点击概率：

$$
\mathbf P=\begin{pmatrix}0&\tfrac12&\tfrac13\\1&0&\tfrac13\\0&\tfrac12&\tfrac13\end{pmatrix}.
$$

从长远看，冲浪者在每一个页面上花费的时间比例是满足 $\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$ 的平稳分布（stationary distribution） $\boldsymbol{\pi}$。我们可以手工求解：第 $1$ 行和第 $3$ 行都给出 $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$，把 $\pi_1=\pi_3$ 代回第 $1$ 行，得到 $\pi_2=\tfrac43\pi_3$。把分量归一化到和为 $1$，得到 $\boldsymbol{\pi}=(0.3,0.4,0.3)$。页面 $2$ 排在第一，因为页面 $1$ 把全部点击都送给它，而页面 $2$ 把自己的点击分给页面 $1$ 和 $3$。$\mathbf{P}$ 的特征值是 $1$、$-\tfrac23$ 和 $0$，因此从任何一个初始分布出发的幂迭代以每步 $2/3$ 的速率收敛。

事实上，*每一个*列随机矩阵都有 $1$ 作为模最大的特征值。第一，因为每一列加起来是 $1$，我们有 $\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$，这意味着 $1$ 是 $\mathbf{P}^\top$ 的一个特征值，因此也是 $\mathbf{P}$ 的（一个矩阵和它的转置（transpose）共享同一个特征多项式，因为 $\det\mathbf{X}^\top=\det\mathbf{X}$）。第二，把 Gershgorin 定理用到 $\mathbf{P}^\top$ 上，它的行就是 $\mathbf{P}$ 的列，把每一个特征值放进一个圆心为 $p_{ii}\ge 0$、半径为 $1-p_{ii}$ 的圆盘里；每一个这样的圆盘都坐在单位圆盘内部。

然而真正的万维网比我们的三页例子更乱：它含有链接环，以及冲浪者无法逃出的孤立页面口袋。修补后的矩阵 $\mathbf{P}$ 于是可能不是不可约的，或者可以有几个模为 $1$ 的特征值。例如，一个四页的简单环的特征值是 $\pm 1$ 和 $\pm i$，因此在它上面不加阻尼的幂迭代永远不安定（练习 :exref:`ex_mdl-eigendecomposition-pagerank-damping`）。PageRank 一次解决这两个问题，办法是迭代这个*阻尼*（damped）矩阵

$$
\mathbf G=\alpha\mathbf P+(1-\alpha)\tfrac1n\mathbf 1\mathbf 1^\top,
\qquad \alpha=0.85,
$$

它描述一个冲浪者，以概率 $0.85$ 跟随一条随机链接，以概率 $0.15$ 传送到一个均匀随机的页面。因为 $\mathbf{G}$ 的每一个分量都严格为正，Perron–Frobenius 定理按构造适用。更好的是，:citet:`Haveliwala.Kamvar.2003` 证明 $|\lambda_2(\mathbf{G})|\le\alpha$，因此无论链接图多么缠结，幂迭代的误差在每一步至少缩小到 $0.85$。单独这一条界就使万维网规模的 PageRank 变得可行：五十次扫过把误差削减超过 $3000$ 倍（$0.85^{50}\approx 3\times 10^{-4}$），无论图里有多少十亿个页面。

在万维网规模上，$\mathbf{P}$ 被稀疏地存储，每条链接一个分量，而稠密（dense）矩阵 $\mathbf{G}$ 从不显式构造。对任何一个概率向量 $\mathbf{p}$（其中 $\mathbf{1}^\top\mathbf{p}=1$），我们可以用仅仅一次稀疏的矩阵–向量乘积加上一次常数平移来计算 $\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$。对没有出链的页面，死胡同修补是一个秩一（rank-one）项，用同样的方式处理。

## 迭代与稳定性（Iteration and Stability）

### 谱半径（The Spectral Radius）
:label:`subsec_mdl-spectral-radius`

幂迭代挑出了一个数：最大特征值的模。这个数称为*谱半径*（spectral radius） $\rho(\mathbf{A})=\max_i|\lambda_i|$，它掌管单独一个固定矩阵的幂的长期增长率。Gelfand 公式（Gelfand's formula）把这一点变得精确：对每一个方阵 $\mathbf{A}$ 和每一种矩阵范数（matrix norm），

$$
\lim_{k\to\infty}\|\mathbf A^k\|^{1/k}=\rho(\mathbf A).
$$

这个陈述较容易的一半，$\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$ 对每一个 $k\ge 1$ 成立，是练习 :exref:`ex_mdl-eigendecomposition-spectral-radius-norms`。

Gelfand 公式*没有*告诉我们的，是在任何一个固定的、有限的步 $k$ 发生什么，而我们已经遇见两个这个间隙要紧的矩阵。剪切（shear） $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 有 $\rho(\mathbf{T})=1$，然而它的幂 $\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 无界地增长，因此 $\rho\le 1$ 甚至不能让迭代保持有界。若当块 $\mathbf{J}_2(0.99)$ 有 $\rho<1$，最终必须衰减到零，然而它的幂在转而下降之前先爬到范数 $37$，因此 $\rho<1$ 并不排除大的暂态增长。那么，特征值何时控制*每一步*，而不仅仅是遥远的极限？

### 正规矩阵（Normal Matrices）
:label:`subsec_mdl-normal-matrices`

我们的两个反例，剪切和若当块，都是亏损（defective）的：它们缺少足够的特征向量来构成一组基（basis）。让我们直接走到相反的极端，考虑那些允许一组特征向量的*标准正交*（orthonormal）基的矩阵。这样一个矩阵沿着互相垂直的方向独立地作用，因此它的特征值应当在每一步都讲出全部故事。

一个实矩阵称为*正规矩阵*（normal matrix），如果它与自己的转置交换（commute），$\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$（对一个复矩阵，我们把转置换成共轭转置（conjugate transpose） $\mathbf{A}^*$，要求 $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$）。对称矩阵、正交矩阵，以及 :numref:`subsec_mdl-complex-rotation` 的旋转–缩放块 $r\mathbf{R}_\theta$，都是正规的。对照之下，我们的贯穿例子 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 不是正规的：$\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$，而 $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$。不能交换，就是它的迭代沿着椭圆而不是圆盘旋的原因。

*复谱定理*（complex spectral theorem） :cite:`Horn.Johnson.2012` 把这一类完全刻画出来：一个矩阵是正规的，当且仅当它在 $\mathbb{C}$ 上有一组标准正交的特征基，意思是 $\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$，其中 $\mathbf{U}$ 是酉（unitary）的（$\mathbf{U}^*\mathbf{U}=\mathbf{I}$）。证明遵循 :numref:`subsec_mdl-spectral-theorem` 中实谱定理的同一个归纳论证。

为了度量单步中最坏情形的放大，写 $\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ 为 $\mathbf{X}$ 的*谱范数*（spectral norm），也就是 $\mathbf{X}$ 能够把一个向量拉伸的最大因子。因为一次酉的换基保持欧氏（Euclidean）长度，一个正规矩阵的每一次幂都满足

$$
\|\mathbf A^k\|_2
=\|\mathbf U\boldsymbol\Lambda^k\mathbf U^*\|_2
=\max_i|\lambda_i|^k
=\rho(\mathbf A)^k .
$$
:eqlabel:`eq_mdl-normal-power-norm`

对一个正规矩阵，特征值控制每单独一步 $k$ 的最坏情形放大，而不只是渐近地。

当 $\mathbf{A}$ 可对角化，$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$，但不是正规的，会发生什么？现在特征向量矩阵 $\mathbf{V}$ 不再是正交的，而谱范数的次可乘性（submultiplicativity）只给出上界

$$
\|\mathbf A^k\|_2
\le \underbrace{\|\mathbf V\|_2\|\mathbf V^{-1}\|_2}_{\kappa_2(\mathbf V)}
   \rho(\mathbf A)^k .
$$
:eqlabel:`eq_mdl-nonnormal-power-bound`

前面的因子 $\kappa_2(\mathbf{V})$ 是特征向量矩阵的条件数（condition number）（:numref:`subsec_mdl-condition-number`）。当特征向量正交时它等于 $1$，当两个特征向量几乎指向同一个方向时它可以任意地大。它允许的暂态增长有一个干净的几何原因：相消。当特征向量几乎平行时，一个普通的单位向量只能表达成巨大的特征分量的组合，这些分量几乎互相抵消。当我们反复施加 $\mathbf{A}$ 时，那些分量以不同的速率衰减，精致的相消被拆开，迭代的长度先膨胀，然后共同的指数衰减才终于接管。

### 暂态增长（Transient Growth）
:label:`subsec_mdl-transient-growth`

展示这种暂态增长的最简单矩阵，是上三角（upper triangular）的 $2\times 2$ 矩阵

$$
\mathbf M=\begin{pmatrix}0.9&4\\0&0.8\end{pmatrix}.
$$
:eqlabel:`eq_mdl-nonnormal-example`

它的特征值是它的对角元 $0.9$ 和 $0.8$。二者都安全地落在单位圆内部，并且因为它们不同，$\mathbf{M}$ 是可对角化的。让我们手工计算它的特征向量，并把单位向量 $\mathbf{e}_2=(0,1)$ 在它们上展开。对 $\lambda=0.9$，$\mathbf{M}-0.9\mathbf{I}$ 的第二行读成 $-0.1v_2=0$，给出 $\mathbf{v}_1=(1,0)$。对 $\lambda=0.8$，$\mathbf{M}-0.8\mathbf{I}$ 的第一行读成 $0.1v_1+4v_2=0$，给出 $\mathbf{v}_2=(-40,1)$。注意这两个方向有多近：它们之间的角度只有 $\arctan(1/40)\approx 1.4^\circ$。把 $\mathbf{e}_2$ 在这组几乎平行的基上展开，得到 $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$，而应用特征向量的幂展开（:numref:`subsec_mdl-diagonalization`）得到

$$
\mathbf M^k\mathbf e_2=40\cdot0.9^k\,\mathbf v_1+0.8^k\,\mathbf v_2
=\begin{pmatrix}40\,(0.9^k-0.8^k)\\0.8^k\end{pmatrix}.
$$
:eqlabel:`eq_mdl-transient-closed-form`

在 $k=0$ 时，一个长度为 $1$ 的向量被做成两个长度大约为 $40$ 的特征分量之差。两个分量在每一步都衰减，然而因为 $0.8^k$ 比 $0.9^k$ 掉得更快，它们的相消被拆开，而这个和起初增长。第一个坐标 $40(0.9^k-0.8^k)$ 在它对 $k$ 的导数为零的地方达到峰值，也就是 $(9/8)^k=\ln 0.8/\ln 0.9$ 的地方，这发生在 $k\approx 6.4$，高度大约是 $10.8$。:numref:`fig_mdl-la-transient-cancel` 说明 $k=0$ 与 $k=6$ 时的两个分量。作为比较，带有单位特征向量的一般界 :eqref:`eq_mdl-nonnormal-power-bound` 有 $\kappa_2(\mathbf{V})=80$，并预言 $\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$。这个界成立，尽管与真正的峰值 $10.8$ 相比，它保守了四倍。

![$\mathbf M^k\mathbf e_2$ 在衰减之前的增长。左：在 $k=0$，单位向量 $\mathbf e_2$ 是两个长度大约为 40、几乎相消的特征分量之差。右：六步之后，两个分量分别衰减了 $0.9^6$ 与 $0.8^6$，拆开了相消，产生一个长出十倍以上的向量。纵轴被拉长了大约 30 倍；按比例绘制，$\mathbf v_1$ 与 $\mathbf v_2$ 只相隔 $1.4^\circ$。](../img/mdl-la-transient-cancel.svg)
:label:`fig_mdl-la-transient-cancel`

让我们在数值上检验这个计算，并把 $\mathbf{M}$ 与对角矩阵 $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$ 比较，后者有完全相同的特征值，但是正规的。
```{.python .input #mdl-eigendecomposition-nonnormal-transient}
M = np.array([[0.9, 4.0], [0.0, 0.8]])
Lam = np.diag([0.9, 0.8])                   # same eigenvalues, normal
lam, V = np.linalg.eig(M)                   # unit eigenvectors as columns
print('eigenvalues:', lam)
print('coefficients of e_2 on the unit eigenvectors:',
      np.linalg.solve(V, [0., 1.]))
ks = np.arange(61)
norm_M = [np.linalg.norm(np.linalg.matrix_power(M, k), 2) for k in ks]
norm_L = [np.linalg.norm(np.linalg.matrix_power(Lam, k), 2) for k in ks]
k_peak = int(np.argmax(norm_M))
print(f'max ||M^k|| = {norm_M[k_peak]:.3f} at k = {k_peak};  '
      f'max ||Lambda^k|| = {max(norm_L):.3f}')
print(f'kappa_2(V) = {np.linalg.cond(V):.1f}')
```
用单位特征向量来表达，$\mathbf{e}_2$ 带着两个幅度大约为 $40$ 的系数，与 $40\mathbf{v}_1$ 和 $\mathbf{v}_2$ 的长度相符。谱范数 $\|\mathbf{M}^k\|_2$ 在 $k=6$ 时爬到 $10.8$，而 $\|\boldsymbol{\Lambda}^k\|_2$ 从不超出它的起始值 $1$。尽管两个矩阵共享同样的特征值，正规矩阵从第一步起就收缩，而非正规矩阵在衰减之前先增长十倍以上。:numref:`fig_mdl-la-transient-growth` 的左幅在对数尺度上画出两条轨迹；过了峰值之后，两条曲线最终都以同一个斜率 $\log 0.9$ 下降，正如 Gelfand 公式所保证的。

![左：同样特征值 0.9 与 0.8 的 $\|\mathbf M^k\|_2$ 与 $\|\boldsymbol\Lambda^k\|_2$；$\mathbf M$ 在 $k=6$ 时爬到 10.8，然后两条曲线都以斜率 $\log 0.9$ 衰减。右：$\varepsilon=0.05,0.1,0.2,0.4$ 的 $\varepsilon$-伪谱；在正规矩阵 $\boldsymbol\Lambda$ 周围它们只是半径为 $\varepsilon$ 的圆盘，而在 $\mathbf M$ 周围它们远远鼓出单位圆。](../img/mdl-la-transient-growth.svg)
:label:`fig_mdl-la-transient-growth`

### 伪谱（Pseudospectra）
:label:`subsec_mdl-pseudospectra`

本小节为非正规性加上一种诊断，而不是一个新现象，第一遍可以跳过。除了暂态增长，非正规性的第二个症状是特征值对小扰动（perturbation）极端敏感。为了让这种敏感性可见，*$\varepsilon$-伪谱*收集每一个复数，它在某个谱范数至多为 $\varepsilon$ 的扰动 $\mathbf{E}$ 下成为 $\mathbf{A}+\mathbf{E}$ 的特征值。方便的是，同一个集合可以直接从*预解式*（resolvent） $(z\mathbf{I}-\mathbf{A})^{-1}$ 算出来：

$$
\begin{aligned}
\Lambda_\varepsilon(\mathbf A)
&=\{z\in\mathbb C:z\text{ is an eigenvalue of }\mathbf A+\mathbf E
       \text{ for some }\|\mathbf E\|_2\le\varepsilon\} \\
&=\{z\in\mathbb C:\|(z\mathbf I-\mathbf A)^{-1}\|_2\ge1/\varepsilon\},
\end{aligned}
$$
:eqlabel:`eq_mdl-pseudospectrum`

其中预解式的范数在 $\mathbf{A}$ 本身的特征值处取为无穷。证明这两种描述的等价性是练习 :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`。对一个正规矩阵，$z$ 处的预解式范数就是 $z$ 到最近特征值的距离的倒数，因此 $\Lambda_\varepsilon(\mathbf{A})$ 不过是特征值周围半径为 $\varepsilon$ 的圆盘的并。对一个像 $\mathbf{M}$ 这样的非正规矩阵，预解式范数可以大得多，我们可以在单位圆上的 $z=1$ 处检验。
```{.python .input #mdl-eigendecomposition-pseudospectra}
I = np.eye(2)
print(f'||(I - M)^-1||      = {np.linalg.norm(np.linalg.inv(I - M), 2):.1f}')
print(f'||(I - Lambda)^-1|| = {np.linalg.norm(np.linalg.inv(I - Lam), 2):.1f}')
```
对 $\boldsymbol{\Lambda}$，预解式范数是 $10$，即从 $1$ 到特征值 $0.9$ 的距离 $0.1$ 的倒数。对 $\mathbf{M}$，它跳到 $200.3$：一个大小为 $1/200.3\approx 0.005$ 的微小扰动已经把 $\mathbf{M}$ 的一个特征值推到单位圆上，而 $\boldsymbol{\Lambda}$ 需要一个大二十倍的扰动，大小为 $0.1$（:numref:`fig_mdl-la-transient-growth` 的右幅）。因为浮点舍入（rounding）的作用就像对矩阵分量的一次小扰动，一个强烈非正规的矩阵在数值上算出的特征值可以出人意料地不准确。:numref:`sec_mdl-linear-algebra-further-reading` 用 Kreiss 矩阵定理（Kreiss matrix theorem）把这条线索继续往下追。

### 雅可比矩阵的乘积（Products of Jacobians）
:label:`subsec_mdl-jacobian-products`

到目前为止，我们把一个向量反复乘上*同一个*矩阵。循环神经网络（:numref:`sec_bptt`）连这个假设也打破了。一个循环层把它的隐状态（hidden state）更新为 $\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$，每一步使用同一个权重矩阵 $\mathbf{W}$，然而沿时间的反向传播把梯度乘上逐步雅可比矩阵的序列 $\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$：

$$
\nabla_{\mathbf{h}_0}\mathcal{L}
   = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top
   \,\nabla_{\mathbf{h}_T}\mathcal{L}.
$$

因为非线性（nonlinearity） $\phi$ 在每一个时间步都在一个不同的隐状态上求值，雅可比矩阵 $\mathbf{D}_1,\ldots,\mathbf{D}_T$ 是不同的矩阵，而单独一个矩阵的幂的理论不再适用。

事实上，各个因子的谱半径对它们的乘积什么也没说。考虑这两个 $2\times 2$ 矩阵

$$
\mathbf D_1=\begin{pmatrix}0&2\\0&0\end{pmatrix},
\qquad
\mathbf D_2=\begin{pmatrix}0&0\\2&0\end{pmatrix},
\qquad
\mathbf D_2\mathbf D_1=\begin{pmatrix}0&0\\0&4\end{pmatrix}.
$$

$\mathbf{D}_1$ 与 $\mathbf{D}_2$ 都是幂零（nilpotent）的，且 $\rho=0$，因此任何一个矩阵的每一次幂都在第二步消失。然而它们的乘积有 $\rho=4$：$\mathbf{D}_1$ 把第二个坐标复制到第一个并加倍，而 $\mathbf{D}_2$ 把它原样复制回去并再加倍一次。

因此在研究被迭代的线性映射时，把三个不同的量分清楚是有帮助的。*谱半径*给出一个固定矩阵的幂的渐近增长率。*谱范数*给变化着的矩阵的任何一个有限乘积定界，因为次可乘性给出 $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$（在我们的例子里，$4\le 2\cdot 2$）。最后，*最大 Lyapunov 指数*（top Lyapunov exponent）

$$
\mu=\lim_{T\to\infty}\frac1T\log\|\mathbf D_T\cdots\mathbf D_1\mathbf x_0\|
$$

度量沿着一长串变化着的矩阵的乘积、每一步的平均对数增长率。当这些因子是独立同分布（independent and identically distributed）的随机矩阵时，在温和的条件下这个极限以概率一存在 :cite:`Furstenberg.Kesten.1960`。

当一个梯度向后穿过一串 $\mu>0$ 的雅可比矩阵时，它指数地增长并爆炸；当 $\mu<0$ 时，它指数地收缩并消失 :cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`。注意，深度学习中的标准补救针对的是范数和雅可比矩阵，而不是特征值。正交初始化 :cite:`Saxe.McClelland.Ganguli.2014` 选取一个正交的权重矩阵，使一次线性递推在每一步保持每一个向量的欧氏长度，这比 $\rho=1$ 强得多的保证。梯度裁剪（gradient clipping）在反向传播之后直接给梯度的范数封顶。LSTM 和 GRU 这样的门控（gated）架构改变雅可比矩阵本身，造出一些通路，选定的方向以接近 $1$ 的因子穿过（:numref:`subsec_bptt-gradient-pathologies`）。

### 初始化时的随机矩阵（Random Matrices at Initialization）
:label:`subsec_mdl-random-matrices`

一个刚刚初始化的神经网络的随机权重矩阵，谱半径和谱范数有多大？考虑一个 $n\times n$ 矩阵 $\mathbf{A}$，分量是独立的标准高斯，称为实 *Ginibre 系综*（Ginibre ensemble） :cite:`Ginibre.1965`。当 $n\to\infty$ 时，按 $1/\sqrt{n}$ 重新缩放的特征值均匀地铺在复平面的单位圆盘上。这就是*圆律*（circular law），:citet:`Tao.Vu.2010` 对均值为 $0$、方差为 $1$ 的独立同分布分量一般地证明了它。圆律告诉我们几乎所有特征值住在哪里，尽管它本身并不排除少数离群（outlier）的点。另一条定理确立没有任何离群点逃出单位圆，因此 $\rho(\mathbf{A})/\sqrt{n}\to 1$ 以概率一成立 :cite:`Geman.1986`。

谱范数的行为很不一样：$\|\mathbf{A}\|_2/\sqrt{n}\to 2$ :cite:`Yin.Bai.Krishnaiah.1988`。这是纵横比（aspect ratio） $c=1$ 时 Marchenko–Pastur 定律（Marchenko–Pastur law）（:numref:`subsec_mdl-sample-covariance-mp`）的一个特例：$\tfrac1n\mathbf{A}^\top\mathbf{A}$ 的最大特征值收敛到上边缘 $(1+\sqrt{c})^2=4$，而 $\|\mathbf{A}\|_2^2$ 不过是那个特征值的 $n$ 倍。即使在 $n=1000$ 时，单独一次随机抽取也紧挨着这两个渐近极限。
```{.python .input #mdl-eigendecomposition-random-matrices-at-initialization}
n = 1000
A = np.random.randn(n, n)
print(f'rho(A) / sqrt(n)       = {np.abs(np.linalg.eigvals(A)).max() / n ** 0.5:.3f}')
print(f'sigma_max(A) / sqrt(n) = {np.linalg.norm(A, 2) / n ** 0.5:.3f}')
```
在大的 $n$ 处，谱半径落在 $\sqrt{n}$ 的几个百分点之内，而最大的拉伸紧挨着 $2\sqrt{n}$：一个随机高斯矩阵把某些向量拉伸的距离，是它的特征值会让你预期的两倍。标准的初始化方案把随机权重除以 $\sqrt{\textrm{fan-in}}$，理由完全是另一回事。当分量的方差为 $1/n$ 时，对每一个固定的向量 $\mathbf{x}$ 我们有 $\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$，因此平方长度在平均意义下被保持。谱半径接近 $1$ 只是一个副作用，而且正如 :numref:`subsec_mdl-jacobian-products` 所表明的，它并不控制一串不同矩阵的乘积。出人意料的是，一长串按这个确切缩放的独立矩阵的乘积会把一个典型向量*缩小*，给出 $\mu<0$，尽管每一个单独的因子在平均意义下都保持平方长度。理由是对数的凹性（concavity）：对一个单位向量 $\mathbf{x}$，$\log\|\mathbf{A}\mathbf{x}\|^2$ 的期望严格低于 $\|\mathbf{A}\mathbf{x}\|^2$ 的期望的对数（后者是 $\log 1 = 0$），而沿着一个深层乘积加起来的是这些对数（练习 :exref:`ex_mdl-eigendecomposition-lyapunov-random-products`）。

非正规矩阵 $\mathbf{M}$ 和随机高斯矩阵都指向同一个结论：关于一个矩阵在有限步数里把向量拉伸多少，特征值告诉我们的很少，而对长方矩阵，特征值甚至不存在。为了直接度量拉伸，对任何形状的任何一个矩阵，我们接下来转向 :numref:`sec_mdl-svd-low-rank` 的奇异值。

## 小结

即使不分解一个矩阵，Gershgorin 圆盘也直接从它的分量定位它的特征值，而幂迭代以几何速率 $|\lambda_2/\lambda_1|$ 提取占优特征对，这是 PageRank 背后的机制。谱半径 $\rho(\mathbf{A})$ 掌管单独一个固定矩阵的幂的长期速率，除此之外什么也不掌管：一个非正规矩阵可以在衰减之前戏剧性地增长，而各个因子的特征值对一串变化着的矩阵的乘积什么也揭示不了。对变化着的映射的乘积，谱范数给有限步定界，最大 Lyapunov 指数给出平均的长期速率。初始化时的一个随机 $n\times n$ 高斯矩阵把特征值与拉伸之间的间隙变得具体：它的谱半径接近 $\sqrt{n}$，而它的谱范数接近 $2\sqrt{n}$。

## 练习

1. **谱半径与范数。** 谱半径从下方给一个矩阵的每一次幂定界，而对正规矩阵它也从上方给它们定界。
    1. 证明对每一个方阵 $\mathbf{A}$ 和每一个 $k\ge1$ 有 $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$。
    1. 链条 :eqref:`eq_mdl-normal-power-norm` 不加证明地用了两个事实。证明对每一个酉矩阵 $\mathbf{U}$ 和每一个方阵 $\mathbf{X}$ 有 $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$，并且一个对角矩阵的谱范数是它的对角元的最大模。
    1. 证明 :eqref:`eq_mdl-normal-power-norm` 的逆不成立：找出一个 $3\times3$ 矩阵，它不是正规的，但对每一个 $k\ge1$ 满足 $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$。
    1. 对给定的 $t>0$，构造一个可对角化的 $2\times2$ 矩阵，谱半径为 $1/2$，且 $\|\mathbf{A}\|_2>t$。
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

1. [code] **幂迭代的速率。** 设 $\mathbf{S}$ 是 :numref:`fig_mdl-la-power-iter` 的矩阵。
    1. 由 :eqref:`eq_mdl-power-iter`，迭代与 $\mathbf{v}_1$ 之间的偏差以速率 $|\lambda_2/\lambda_1|=1/3$ 衰减。多少次迭代把它缩小到 $1/100$？
    1. 设 $\mathbf{A}$ 对称，单位特征向量 $\mathbf{v}_1$ 对应 $\lambda_1$，并设 $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$，其中 $\mathbf{u}$ 是与 $\mathbf{v}_1$ 正交的单位向量。证明 :numref:`subsec_mdl-rayleigh` 的 Rayleigh 商满足 $R(\mathbf{x})-\lambda_1=O(\delta^2)$，没有 $\delta$ 的线性项。因此幂迭代的 Rayleigh 商以什么速率趋近 $\lambda_1$？这个论证在哪里用到 $\mathbf A$ 是对称的？
    1. 对 $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$ 重复 :numref:`fig_mdl-la-power-iter` 的实验，它与 $\mathbf S$ 有相同的特征向量，特征值是 1.1 和 0.9，从一个随机起点出发。在对数尺度上画出 30 步里与 $\mathbf v_1$ 的夹角的正弦，以及 Rayleigh 商的误差。预言两条斜率，以及每一种误差缩小到 $1/100$ 所需的步数，并解释为什么这个矩阵比 $\mathbf S$ 收敛得慢得多。
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

1. [code] **伪谱与暂态增长。** ● 设 $\mathbf{M}$ 是非正规矩阵 :eqref:`eq_mdl-nonnormal-example`，$\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ 是具有相同特征值的正规矩阵，如 :numref:`subsec_mdl-transient-growth`。
    1. 证明 :eqref:`eq_mdl-pseudospectrum` 中两个集合相等。首先证明 $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$，其中 $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$。对一个包含关系，取单位向量 $\mathbf u$、$\mathbf v$，使 $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$，$\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$，并证明 $z$ 是 $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$ 的一个特征值。对另一个，把 $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ 用到 $\mathbf A+\mathbf E$ 的一个特征向量 $\mathbf x$ 上。利用 :numref:`subsec_mdl-pseudospectra` 中印出的预解式范数，多大的扰动使 $z=1$ 成为扰动后的 $\mathbf{M}$ 的一个特征值，对 $\boldsymbol\Lambda$ 又要多大？
    1. 假设对所有 $k\ge0$ 有 $\|\mathbf{A}^k\|_2\le K_0$。证明对 $|z|>1$，级数 $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ 收敛到 $(z\mathbf{I}-\mathbf{A})^{-1}$，并推出

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       量 $K(\mathbf{A})$ 称为 Kreiss 常数（Kreiss constant）。用伪谱把这个界重述一遍：如果 $\Lambda_\varepsilon(\mathbf{A})$ 含有单位圆外距离为 $\delta$ 的一个点，$\mathbf{A}$ 的某次幂必须有多大？
    1. 在 $|z|>1$ 的点 $z$ 的一个网格上数值地计算 $K(\mathbf{M})$，并与 :numref:`subsec_mdl-transient-growth` 中印出的最大 $\|\mathbf{M}^k\|_2$ 比较。手工找出 $K(\boldsymbol\Lambda)$。
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

1. [code] **PageRank 中的阻尼。** ● 设 $\mathbf{P}$ 是一个列随机的 $n\times n$ 矩阵，$\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$，$0<\alpha<1$，即 :numref:`subsec_mdl-pagerank` 的阻尼矩阵。
    1. 设 $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$。证明只要 $\lambda\neq1$ 就有 $\mathbf{1}^\top\mathbf{x}=0$，并且只要 $\mathbf{1}^\top\mathbf{x}=0$ 就有 $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$。
    1. $\mathbf{P}$ 的特征值 $1$ 可以重复，当链接分成互不连通的口袋时就是这样。你可以使用：每一个列随机的 $\mathbf P$ 对特征值 1 都有一个非负特征向量（一个平稳分布）。证明这个特征空间中满足 $\mathbf{1}^\top\mathbf{x}=0$ 的向量 $\mathbf{x}$ 构成一个维数比该特征空间少一的子空间。推出，对可对角化的 $\mathbf{P}$，$\mathbf{G}$ 的特征值是 $1$ 以及 $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$，这给出 :citet:`Haveliwala.Kamvar.2003` 的界 $|\lambda_2(\mathbf{G})|\le\alpha$。
    1. 四个页面连成一个环，$1\to2\to3\to4\to1$。找出它们的链接矩阵 $\mathbf{P}$ 的特征值。为什么从页面 $1$ 出发的不加阻尼的幂迭代从不收敛？
    1. 取 $\alpha=0.85$ 和 (c) 的环，从页面 $1$ 出发在 $\mathbf{G}$ 上跑幂迭代，并数一数直到到平稳分布的 $\ell_1$ 距离落到 $10^{-8}$ 以下需要多少次迭代。与 (b) 的预言 $0.85^k\le10^{-8}$ 比较。
    1. 在 :numref:`subsec_mdl-pagerank` 的三页例子上数值地检验：$\mathbf G$ 的特征值是 $\mathbf P$ 的特征值的 $\alpha$ 倍，除了特征值 1，并且平稳分布从 $(0.3,0.4,0.3)$ 移到大约 $(0.303,0.394,0.303)$。为什么阻尼把它移向均匀？
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

1. [code] **随机乘积的 Lyapunov 指数。** ●● 设 $\mathbf{D}_1,\mathbf{D}_2,\ldots$ 是独立的 $n\times n$ 矩阵，分量独立且为 $\mathcal{N}(0,1/n)$，这是一个深层网络在扇入（fan-in）初始化下的雅可比矩阵的线性模型，并设 $\mathbf{x}_0$ 是一个单位向量。由 :numref:`subsec_mdl-random-matrices`，对大的 $n$，每一个因子的谱半径都接近 $1$。:numref:`subsec_mdl-jacobian-products` 用它的最大 Lyapunov 指数来概括这个乘积的增长

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   由 Furstenberg 与 Kesten 的定理，它以概率一存在。
    1. 证明对每一个固定的 $\mathbf{x}$ 有 $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$，因此这个缩放在平均意义下保持平方范数。
    1. 设 $\mathbf{u}_0=\mathbf{x}_0$，并对迭代 $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$ 设 $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$。给定 $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$，$n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$ 的分布是什么？用这个答案把 $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ 写成独立项的和。利用 $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$，其中 $\psi$ 是双伽马函数（digamma function），导出 :citet:`Cohen.Newman.1984` 的闭式

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. 证明对每一个 $n$ 都有 $\mu<0$，尽管 (a) 成立。对 $n=1$ 用闭式计算 $\mu$，利用 $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$，其中欧拉常数（Euler's constant） $\gamma_{\textrm{E}}\approx0.5772$。利用 $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$，证明对大的 $n$ 有 $\mu\approx-1/(2n)$。
    1. 对 $n\in\{1,2,5,50\}$ 用重新归一化模拟 $T=10^4$ 步，并把测得的指数与 (b)、以及与单个因子的谱半径和最大奇异值的对数比较。在这个初始化下，一个典型输入在宽度为 $50$、深度为 $100$ 的线性网络里缩小到原来的多少分之一？这个比较对 :numref:`subsec_mdl-jacobian-products` 的三个量说了什么？
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

[讨论](https://d2l.discourse.group/t/36876)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.4]{.kicker}

实践中的谱（Spectra in Practice）<br>**Gershgorin 圆盘 · 幂迭代与 PageRank · 非正规的暂态增长 · 雅可比乘积 · 随机矩阵**
:::
:::

::: {.slide title="十亿行的矩阵与会误导的特征值（Billion-Row Matrices and Misleading Eigenvalues）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **规模禁止 $O(n^3)$ 的分解：** 在万维网或大语言模型的规模上，只有矩阵–向量乘积 $\mathbf{A}\mathbf{v}$ 负担得起。
- **有限步的暂态增长：** 即使所有 $|\lambda_i| < 1$，非正规的幂 $\|\mathbf{M}^k\|_2$ 也可以在衰减之前膨胀十倍。
- **变化着的 BPTT 雅可比矩阵：** 循环网络的反向传播乘上 $T$ 个不同的矩阵 $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$，单个特征值什么也不承诺。
:::

::: {.col .fig .big}
@fig:ch33-la-three-challenges
:::
:::
:::

::: {.slide title="Gershgorin 圆盘从分量给出特征值的界（Gershgorin Discs Bound Eigenvalues From Entries）"}
[定位特征值]{.kicker}

::: {.cols .vc}
::: {.col}
- **行和圆盘：** 对 $\mathbf{A}$ 的每一行 $i$，定义圆盘 $\mathcal{D}_i$，圆心 $a_{ii}$，半径 $r_i = \sum_{j \neq i} |a_{ij}|$。
- **三行的证明：** 若 $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ 且 $|v_i| = \max_j |v_j| > 0$，第 $i$ 行给出 $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$，因此：
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$
- **连通分支与对角占优：** $m$ 个圆盘的一个不相交并困住 $m$ 个特征值；若对所有 $i$ 有 $a_{ii} > r_i$，则 $0 \notin \bigcup_i \mathcal{D}_i$，因此 $\mathbf{A}$ 可逆（若对称则为 PD）。
:::

::: {.col .fig}
![](../img/mdl-la-gershgorin.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在一个 3×3 矩阵上验证 Gershgorin 圆盘（Verifying Gershgorin Discs on a 3×3 Matrix）"}
[定位特征值]{.kicker}

对 $\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$，围绕 $4$ 的两个重叠圆盘困住复共轭对 $3.99 \pm 0.96i$，而围绕 $1$ 的孤立圆盘困住 $1.03$：

@eigendecomposition-gershgorin-circle-theorem

::: {.d2l-note}
**几乎紧：** 复特征值离圆心 $4$ 的距离是 $0.96$，几乎碰到第一个圆盘半径为 $1$ 的边界。
:::
:::

::: {.slide title="幂迭代提取占优特征对（Power Iteration Extracts the Dominant Eigenpair）"}
[大规模地计算特征值]{.kicker}

::: {.cols .vc}
::: {.col}
- **反复乘法与归一化：** 当 $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ 且 $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ 有 $c_1 \neq 0$ 时，提出 $\lambda_1^k$ 得到：
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$
- **线性的方向速率（$|\lambda_2/\lambda_1|^k$）：** 归一化 $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ 以几何速率 $|\lambda_2/\lambda_1|$ 把 $\mathbf{v}_k$ 对齐到 $\mathbf{v}_1$（在 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 上每步 $1/3$）。
- **平方的 Rayleigh 速率（$|\lambda_2/\lambda_1|^{2k}$）：** 对对称的 $\mathbf{A}$，正交的特征向量使角度误差 $\delta$ 只把 $R(\mathbf{v}_k)$ 移动 $O(\delta^2)$（在 $\mathbf{S}$ 上每步 $1/9$）。
:::

::: {.col .fig}
![](../img/mdl-la-power-iter.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="代码中的幂迭代，以及它何时失败（Power Iteration in Code and When It Fails）"}
[幂迭代]{.kicker}

在一个正的 $5 \times 5$ 矩阵上，200 步幂迭代把 $|\lambda_1|$ 恢复到十位小数，而带有复共轭占优对的矩阵在方向上永远不安定：

@eigendecomposition-power-iteration

::: {.d2l-note .warn}
**正矩阵与高斯矩阵：** 在 $10{,}000$ 次随机的 $5 \times 5$ 抽取中，均匀正矩阵有 $100\%$ 的时候具有一个实的严格占优特征值（间隙比 $0.14$–$0.37$），而标准高斯矩阵大约有 $40\%$ 的时候具有一对复的占优特征值，使范数比值永远振荡。
:::
:::

::: {.slide title="PageRank 与 Perron–Frobenius 定理（PageRank and the Perron–Frobenius Theorem）"}
[万维网规模的特征向量]{.kicker}

::: {.cols .vc}
::: {.col}
- **Perron–Frobenius：** 任何一个严格为正的矩阵都有唯一一个实的、严格占优的特征值 $\lambda_1 = \rho(\mathbf{A})$，并带有一个正的特征向量。
- **阻尼的 Google 矩阵（$\alpha = 0.85$）：** 把列随机的 $\mathbf{P}$ 与均匀传送混合，$\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$，打破死胡同和环，并把 $|\lambda_2(\mathbf{G})| \le 0.85$ 定界。
- **稀疏扫过：** 以 $O(\text{edges})$ 计算 $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$。
:::

::: {.col .fig .big}
@fig:ch33-la-pagerank-damping
:::
:::
:::

::: {.slide title="谱半径只掌管遥远的极限（The Spectral Radius Governs Only the Distant Limit）"}
[迭代与稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
- **Gelfand 公式：** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ 只设定渐近的 $k \to \infty$ 速率。
- **为什么 $\rho \le 1$ 在有限的 $k$ 失败：** 剪切 $\mathbf{T}$ 有 $\rho = 1$，然而 $\|\mathbf{T}^k\|_2 \sim k \to \infty$，而 $\mathbf{J}_2(0.99)$ 有 $\rho = 0.99 < 1$，却在 $k = 100$ 时爬到 $37$。
:::

::: {.col .fig .big}
@fig:ch33-la-gelfand-vs-finite
:::
:::
:::

::: {.slide title="正规矩阵与非正规的放大（Normal Matrices vs. Non-Normal Amplification）"}
[正规与非正规的映射]{.kicker}

::: {.cols .vc}
::: {.col}
- **正规（$\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$）：** 酉特征基 $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ 保证在每一步 $k$ 有 $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$。
- **非正规的界：** 当特征向量不正交时，$\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$。
- **拆开的相消：** 几乎平行的特征向量（$\kappa_2(\mathbf{V}) \gg 1$）使 $k = 0$ 时巨大的相消分量在有限的 $k$ 处脱开。
:::

::: {.col .fig .big}
@fig:ch33-la-normal-vs-nonnormal
:::
:::
:::

::: {.slide title="来自几乎平行的特征向量的暂态增长（Transient Growth From Nearly Parallel Eigenvectors）"}
[非正规动力学]{.kicker}

::: {.cols .vc}
::: {.col}
- **单位圆盘内部的不同特征值：** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ 有 $\lambda_1 = 0.9$ 与 $\lambda_2 = 0.8$，特征向量 $\mathbf{v}_1 = (1, 0)$ 与 $\mathbf{v}_2 = (-40, 1)$ 只相隔 $1.4^\circ$。
- **拆开的相消：** 写下 $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$，得到：
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$
- **在 $k = 6$ 的十倍峰值：** 因为 $0.8^k$ 比 $0.9^k$ 衰减得快，这个差在 $\|\mathbf{M}^6\|_2 \approx 10.8$ 处达到峰值，然后衰减。
:::

::: {.col .fig}
![](../img/mdl-la-transient-cancel.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="在代码中把非正规的 M 与正规的 Λ 比较（Comparing Non-Normal M Against Normal Λ in Code）"}
[非正规动力学]{.kicker}

尽管 $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ 与 $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ 共享完全相同的特征值，$\boldsymbol{\Lambda}^k$ 从第 1 步起单调收缩，而 $\mathbf{M}^k$ 放大十倍：

@mdl-eigendecomposition-nonnormal-transient
:::

::: {.slide title="伪谱与特征值的敏感性（Pseudospectra and Eigenvalue Sensitivity）"}
[非正规诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\varepsilon$-伪谱 $\Lambda_\varepsilon(\mathbf{A})$：** 所有 $z \in \mathbb{C}$ 的集合，它们对某个扰动 $\|\mathbf{E}\|_2 \le \varepsilon$ 是 $\mathbf{A} + \mathbf{E}$ 的特征值，等价地，预解式范数满足：
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$
- **正规的圆盘与非正规的鼓出：** 在 $z = 1$ 处，$\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$，而 $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$：一个大小约为 $\varepsilon \approx 0.005$ 的微小扰动把 $\mathbf{M}$ 的一个特征值推到单位圆上。
:::

::: {.col .fig}
![](../img/mdl-la-transient-growth.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="循环网络中变化着的雅可比矩阵的乘积（Products of Changing Jacobians in Recurrent Networks）"}
[沿时间的反向传播]{.kicker}

::: {.cols .vc}
::: {.col}
- **BPTT 中变化着的雅可比矩阵：** 反向传播乘上 $T$ 个不同的逐步矩阵 $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$。
- **谱半径为零仍然可以爆炸：** 幂零的 $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ 与 $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ 都有 $\rho = 0$，然而 $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ 有 $\rho = 4$，并按 $4^{T/2}$ 爆炸。
:::

::: {.col .fig .big}
@fig:ch33-la-bptt-nilpotent
:::
:::
:::

::: {.slide title="被迭代的线性映射的三个量（Three Quantities for Iterated Linear Maps）"}
[稳定性的层次]{.kicker}

::: {.cols .vc}
::: {.col}
- **谱半径 $\rho(\mathbf{A})$：** *一个固定*矩阵的幂的渐近 $k \to \infty$ 增长率。
- **谱范数 $\|\mathbf{A}\|_2 = \sigma_1$：** 最坏情形的一步拉伸；给有限乘积定界 $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$。
- **最大 Lyapunov 指数 $\mu$：** 变化着的矩阵的长期指数速率 $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$。
:::

::: {.col .fig .big}
@fig:ch33-la-stability-hierarchy
:::
:::
:::

::: {.slide title="初始化时的随机权重矩阵（Random Weight Matrices at Initialization）"}
[随机矩阵理论]{.kicker}

::: {.cols .vc}
::: {.col}
- **圆律与 $2\times$ 的拉伸：** 一个 $n \times n$ 的高斯矩阵有 $\rho(\mathbf{A}) \approx \sqrt{n}$，但最大拉伸 $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$。
- **深层乘积的悖论（$\mu < 0$）：** 扇入缩放 $\mathcal{N}(0, 1/n)$ 保持 $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$，然而 $\log$ 的凹性使深层乘积以速率 $\mu \approx -1/(2n)$ 缩小。

@mdl-eigendecomposition-random-matrices-at-initialization
:::

::: {.col .fig}
@fig:ch33-la-random-matrix-gap
:::
:::
:::

::: {.slide title="为什么深度学习接下来需要奇异值（Why Deep Learning Needs Singular Values Next）"}
[通向 SVD 的桥]{.kicker}

::: {.cols .vc}
::: {.col}
- **特征值填不上的四个间隙：** 长方形的层（$m \neq n$）、亏损的剪切、非正规的暂态增长，以及随机高斯权重中 $2\times$ 的拉伸间隙。
- **SVD 的补救（§{sec_mdl-svd-low-rank}）：** 分开的标准正交输入基（$\mathbf{V}$）与输出基（$\mathbf{U}$）把*每一个*矩阵分解成非负的拉伸 $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$。
:::

::: {.col .fig .big}
@fig:ch33-la-eigen-to-svd-bridge
:::
:::
:::

::: {.slide title="概念检查：圆盘、幂迭代与稳定性（Concept Check: Discs, Power Iteration & Stability）"}
[概念检查]{.kicker}

1. **Gershgorin 可逆性：** 用 Gershgorin 圆盘一眼解释，为什么 $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ 保证可逆，而不必计算它的行列式。
2. **幂迭代的速率：** 对特征值为 $\lambda_1 = 3$ 与 $\lambda_2 = 1$ 的对称矩阵 $\mathbf{S}$，Rayleigh 商的误差 $3 - R(\mathbf{v}_k)$ 在每一步幂迭代中缩小到多少分之一？
3. **谱半径与范数：** $\rho(\mathbf{A}) \le 1$ 是否保证 $\|\mathbf{A}^k\|_2$ 对所有 $k \ge 1$ 保持有界？给出一个 $2 \times 2$ 的反例。

::: {.d2l-note .fragment .fade-up}
**答案：**
**1.** 三个行圆盘的圆心是 $5, 6, 4$，半径是 $2, 3, 1$；因为每一行都有 $a_{ii} > r_i$，所有圆盘都严格落在 $\operatorname{Re}(z) \ge 3 > 0$ 里，因此 $0$ 不可能是特征值，而 $\mathbf{A}$ 可逆。
**2.** 方向误差每步缩小到 $|\lambda_2/\lambda_1| = 1/3$，而 Rayleigh 商的误差以平方速率 $(1/3)^2 = 1/9$ 每步缩小。
**3.** 否：亏损的剪切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 有 $\rho(\mathbf{T}) = 1$，然而 $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 有 $\|\mathbf{T}^k\|_2 \sim k \to \infty$。
:::
:::

::: {.slide title="小结：实践中的谱（Summary: Spectra in Practice）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **定位并提取特征值：** Gershgorin 圆盘以 $O(n^2)$ 给谱定界，幂迭代以 $|\lambda_2/\lambda_1|^k$ 收敛，而 PageRank 的阻尼把 $|\lambda_2(\mathbf{G})| \le 0.85$ 封顶。
- **特征值之外的稳定性：** 非正规矩阵最多增长到 $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$，变化着的 BPTT 雅可比矩阵需要谱范数和门，而高斯矩阵拉伸 $2\sqrt{n}$ 倍。
:::

::: {.col .fig .big}
@fig:ch33-la-spectra-summary
:::
:::
:::
