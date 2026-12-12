# 似然、加权与设计空间（Likelihood, Weighting and the Design Space）
:label:`sec_diffusion-design-space`

在前面几节里，我们用噪声或速度目标上的未加权平方误差训练扩散模型和流匹配模型，并用它们的样本来评估。与 :numref:`chap_gans` 的对抗模型不同，扩散模型还给数据点赋予概率密度：:citet:`sohl2015deep` 与 :citet:`ho2020denoising` 表明，逆向马尔可夫链定义了一个潜变量模型（latent-variable model），它的证据下界（evidence lower bound, ELBO）分解为跨噪声水平的噪声预测回归的加权和，而概率流常微分方程则通过瞬时变量替换公式给出精确的对数似然 :cite:`song2021score`。

此外，:citet:`Kingma.Salimans.Poole.ea.2021` 与 :citet:`Kingma.Gao.2023` 表明，若用对数信噪比（log signal-to-noise ratio, log-SNR）$\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 来写，每一个标准的扩散与流匹配目标都化成同一个积分：噪声预测误差乘上一个函数 $w(\lambda)$。与这份损失加权并立，:citet:`Karras.Aittala.Aila.ea.2022`（EDM）把输入/输出预条件（preconditioning）和训练噪声水平的分布识别为彼此独立的设计轴。本节我们推导离散与连续的 ELBO，在三模式混合上比较精确的流似然与界，用它们所隐含的对数信噪比加权 $w(\lambda)$ 把已发表的目标统一起来，并在 Fashion-MNIST 上做一次受控的单因素消融（ablation）。

```{.python .input #design-space-likelihood-weighting-and-the-design-space}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #design-space-likelihood-weighting-and-the-design-space}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #design-space-likelihood-weighting-and-the-design-space-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 似然界（The Likelihood Bound）

让我们先把 :numref:`sec_diffusion-gaussian-paths` 的链写成一个生成模型，并给它的似然（likelihood）加界；噪声回归随后会自己出现。

### 作为潜变量模型的链（The Chain as a Latent-Variable Model）

前向链的第 $k$ 步把当前点缩小并加上噪声，$\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$，而这些步合起来是一次高斯抽取，$\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$，其中 $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$、$\sigma_k^2 = 1 - \alpha_k^2$：这就是时刻 $t_k = k/T$ 上的 VP 路径。我们用 $q$ 表示这条前向链的分布。生成模型通过学到的高斯步把它反过来跑，

$$
\begin{aligned}
p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) &= p(\mathbf{x}_T) \prod_{k=1}^{T} p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k), \\
p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k) &= \mathcal{N}\big(\boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k),\, \nu_k \mathbf{I}\big),
\end{aligned}
$$
:eqlabel:`eq_diffusion-reverse-chain`

其中 $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$，均值 $\boldsymbol\mu_{\boldsymbol\theta}$ 由一个网络计算，方差 $\nu_k$ 是固定的（$\sigma_k$ 仍是路径的噪声尺度）。

$\mathbf{x}_0$ 的密度是这个联合分布对潜变量 $\mathbf{x}_{1:T}$ 积分的结果，那是对数据空间的 $T$ 份拷贝的积分，我们算不出来。潜变量上的任意分布 $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ 把它变成一个期望，$p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$，而因为对数是凹的，平均的对数至少是对数的平均（Jensen 不等式）。对负对数似然，这就给出一个上界，

$$
\begin{aligned}
-\log p_{\boldsymbol\theta}(\mathbf{x}_0)
&= -\log \mathbb{E}_{q}\!\left[\frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] \\
&\le \mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\!\left[-\log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] =: L(\mathbf{x}_0).
\end{aligned}
$$
:eqlabel:`eq_diffusion-elbo`

这是变分推断（variational inference）的*证据下界*（ELBO）（:numref:`sec_mdl-latent-em-elbo`），只是符号反过来。在大多数潜变量模型里，$q$ 必须被学出来，才能接近真实后验；这里前向链把它提供出来，其中没有任何东西是学来的。不等式里的间隙是 $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$，因此当学到的逆向链在给定 $\mathbf{x}_0$ 时重走前向链，界就是紧的。对数据取平均，这个界至少是交叉熵（cross-entropy）$\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$，因此一个丢掉某个模式的模型，在该模式的每一个点上都要付出代价。

为了比较两条链，我们代入它们的分解，上面那个乘积给 $p_{\boldsymbol\theta}$，而 $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$，这就把界拆成每步一项：

$$
L(\mathbf{x}_0) = \mathbb{E}_q\Big[-\log p(\mathbf{x}_T) - \sum_{k=1}^{T} \log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k)}{q(\mathbf{x}_k \mid \mathbf{x}_{k-1})}\Big].
$$
:eqlabel:`eq_diffusion-elbo-steps`

第 $k$ 项还不能读成一个散度，因为学到的步从 $\mathbf{x}_k$ 走到 $\mathbf{x}_{k-1}$，而前向步走另一个方向。Bayes 法则把前向步掉过头来。由马尔可夫性质，当我们再条件于 $\mathbf{x}_0$ 时它不变，于是

$$
\begin{aligned}
q(\mathbf{x}_k \mid \mathbf{x}_{k-1}) &= q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0) \\
&= \frac{q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0)\, q(\mathbf{x}_k \mid \mathbf{x}_0)}{q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)}.
\end{aligned}
$$

对 $k \ge 2$ 代入之后，边缘之比套叠起来，$\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$，而分子抵消掉 $k = 1$ 处剩下的前向步。剩下的每一个对数，在期望下都是一个散度：

$$
\begin{aligned}
L(\mathbf{x}_0)
&= \underbrace{D_{\textrm{KL}}\big(q(\mathbf{x}_T \mid \mathbf{x}_0) \,\|\, p(\mathbf{x}_T)\big)}_{L_T} \\
&\quad + \sum_{k=2}^{T} \underbrace{\mathbb{E}_q\, D_{\textrm{KL}}\big(q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{k-1} \mid \mathbf{x}_k)\big)}_{L_{k-1}} \\
&\quad + \underbrace{\mathbb{E}_q\big[-\log p_{\boldsymbol\theta}(\mathbf{x}_0 \mid \mathbf{x}_1)\big]}_{L_0}.
\end{aligned}
$$
:eqlabel:`eq_diffusion-elbo-terms`

*先验项*（prior term）$L_T$ 检查链是否停在采样器出发的那个高斯上，*去噪项*（denoising term）$L_{k-1}$ 把每一步学到的步与*前向后验*（forward posterior）比较，后者是已知干净点时第 $k$ 步的逆，而*重构项*（reconstruction term）$L_0$ 给最后一步打分。条件于 $\mathbf{x}_0$ 使前向后验可以计算：作为 $\mathbf{x}_{k-1}$ 上两个高斯的乘积，即前向步与 $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$，它是高斯的（练习 :exref:`ex_design-space-forward-posterior` 完成配方），

$$
\begin{aligned}
q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) &= \mathcal{N}\big(\tilde{\boldsymbol\mu}_k, \tilde\beta_k \mathbf{I}\big), \qquad
\tilde\beta_k = \frac{\beta_k\, \sigma_{k-1}^2}{\sigma_k^2}, \\
\tilde{\boldsymbol\mu}_k &= \frac{\alpha_{k-1}\beta_k}{\sigma_k^2}\, \mathbf{x}_0 + \frac{\sqrt{1 - \beta_k}\, \sigma_{k-1}^2}{\sigma_k^2}\, \mathbf{x}_k.
\end{aligned}
$$
:eqlabel:`eq_diffusion-posterior`

这个均值是干净点和带噪点把 $\mathbf{x}_{k-1}$ 放在何处的加权平均，而方差低于前向步的 $\beta_k$：知道两端就把中间钉住了。

先验项和去噪项比较的是高斯，因此一个公式就能算出它们。对 $d$ 维的各向同性高斯，

$$
\begin{aligned}
&D_{\textrm{KL}}\big(\mathcal{N}(\mathbf{m}_1, v_1 \mathbf{I}) \,\|\, \mathcal{N}(\mathbf{m}_2, v_2 \mathbf{I})\big) \\
&\qquad = \frac{d}{2}\Big(\frac{v_1}{v_2} - 1 - \log\frac{v_1}{v_2}\Big) + \frac{\|\mathbf{m}_1 - \mathbf{m}_2\|^2}{2 v_2},
\end{aligned}
$$
:eqlabel:`eq_diffusion-gauss-kl`

这是 :numref:`subsec_gan_fit` 那个公式的特例。第一部分惩罚错误的方差，第二部分惩罚错误的均值，以第二个方差为单位来量。

每一项有多大？最小的情形可以手算。取一个坐标，数据抽自 $\mathcal{N}(0, 1)$，链有 $T = 2$ 步，且 $\beta_1 = \beta_2 = \tfrac12$，因此 $\alpha_1^2 = \tfrac12$、$\alpha_2^2 = \tfrac14$，并取最好的可学习均值。先验项比较链的终点 $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ 与 $\mathcal{N}(0, 1)$，等于 $x_0^2/8 + 0.019$，平均为 $0.144$：两大步把 $x_0$ 的很大一部分留了下来。第二步的前向后验均值为 $\tfrac{\sqrt 2}{3}(x_0 + x_2)$、方差为 $\tilde\beta_2 = \tfrac13$，而最好的可学习步把该均值里的 $x_0$ 替换成来自 $x_2$ 的最好猜测，这份猜测仍有方差 $\tfrac34$ 的不确定性。取 $\nu_k = \beta_k$，即前向步自己的方差，期望的界是

$$
\mathbb{E}\, L = \underbrace{0.144}_{L_2} + \underbrace{0.203}_{L_1} + \underbrace{1.072}_{L_0} = 1.419 = \tfrac12 \log(2\pi e),
$$

这正是 $\mathcal{N}(0, 1)$ 的真实负对数似然：对高斯数据和这些方差，两步已经使界精确。重构项最容易核对。给定 $x_1$，干净点的不确定性仍有方差 $\tfrac12$，恰好是 $\nu_1$，因此 $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$。若改取 $\nu_2 = \tilde\beta_2$，则 $L_1$ 增到 $0.25$，界增到 $1.466$。这个理由值得记住。前向后验知道 $x_0$，所以它的方差小；从 $x_2$ 出发的可学习步并不知道，它的方差还必须包含那份不确定性。在 $T = 1000$ 时先验项几乎为零，每一步都小，训练信号由去噪项承担。

### 从界到加权回归（From the Bound to Weighted Regression）

每一个去噪项比较两个方差不依赖于网络的高斯，因此由 :eqref:`eq_diffusion-gauss-kl`，只有均值之间的距离涉及 $\boldsymbol\theta$：

$$
L_{k-1} = \mathbb{E}_q\Big[\frac{1}{2\nu_k} \big\|\tilde{\boldsymbol\mu}_k(\mathbf{x}_k, \mathbf{x}_0) - \boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k)\big\|^2\Big] + \textrm{const},
$$
:eqlabel:`eq_diffusion-mean-matching`

其中当 $\nu_k = \tilde\beta_k$ 时常数消失：每一步都要求网络给出前向后验的均值。

网络不必直接输出那个均值。把 $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ 代入 :eqref:`eq_diffusion-posterior`，并用 $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$，$\mathbf{x}_k$ 的系数合成 $1/\sqrt{1 - \beta_k}$，均值变成

$$
\tilde{\boldsymbol\mu}_k = \frac{1}{\sqrt{1 - \beta_k}}\Big(\mathbf{x}_k - \frac{\beta_k}{\sigma_k}\, \boldsymbol\epsilon\Big).
$$
:eqlabel:`eq_diffusion-posterior-mean-eps`

这里除了 $\boldsymbol\epsilon$ 之外，接收 $\mathbf{x}_k$ 和 $k$ 的网络全都知道，因此我们让它预测噪声，并以同样的方式形成它的均值，

$$
\boldsymbol\mu_{\boldsymbol\theta}(\mathbf{x}_k, k) = \frac{1}{\sqrt{1 - \beta_k}}\Big(\mathbf{x}_k - \frac{\beta_k}{\sigma_k}\, \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_k, k)\Big),
$$
:eqlabel:`eq_diffusion-mu-theta`

而两个均值之差是噪声误差的一个倍数：

$$
\begin{aligned}
L_{k-1} &= \mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}\Big[\frac{\beta_k^2}{2\nu_k (1 - \beta_k)\sigma_k^2}\, \big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon, k)\big\|^2\Big] \\
&\quad + \textrm{const}.
\end{aligned}
$$
:eqlabel:`eq_diffusion-lt-eps`

界的每一项都是 :numref:`sec_diffusion-gaussian-paths` 在一个水平上的噪声回归，带一个权重，当 $\nu_k = \tilde\beta_k$ 时等于 $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$。经过第 $k$ 步，信噪比 $\alpha_k^2/\sigma_k^2$ 下降一个因子 $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$，因此令 $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$，权重是

$$
\frac{\beta_k}{2(1 - \beta_k)\sigma_{k-1}^2} = \tfrac12\big(e^{\lambda_{k-1} - \lambda_k} - 1\big) \approx \tfrac12(\lambda_{k-1} - \lambda_k).
$$

界按每一步把对数信噪比降低多少来收费。这一格沿我们的 VP 链（$T = 1000$）打印两种权重，旁边是对数信噪比步的一半。

```{.python .input #design-space-from-the-bound-to-weighted-regression}
%%tab pytorch, jax
vp = d2l.GaussianPath.vp()
a, s = vp.grid(1000)
a, s = [float(v) for v in a[::-1]], [float(v) for v in s[::-1]]  # k = 0..T
for k in (2, 10, 100, 500, 1000):
    beta = 1 - (a[k] / a[k - 1]) ** 2
    beta_tilde = beta * s[k - 1] ** 2 / s[k] ** 2
    weight = lambda nu: beta ** 2 / (2 * nu * (1 - beta) * s[k] ** 2)
    dlam = math.log((a[k - 1] * s[k]) ** 2 / (a[k] * s[k - 1]) ** 2)
    print(f'k = {k:4d}: weight {weight(beta):.4f} (nu = beta), '
          f'{weight(beta_tilde):.4f} (nu = beta_tilde), '
          f'half log-SNR step {dlam / 2:.4f}')
```

在步很小的地方，$\nu_k = \tilde\beta_k$ 的权重等于对数信噪比步的一半，而 $\nu_k = \beta_k$ 的权重只在开头与它不同。两者都在最初几步最大，那里对数信噪比掉得最快：把打印出来的半步乘二，得到 $0.78$（在 $k = 2$）和 $0.157$（在 $k = 10$）。没有任何等时间步的网格能躲开这一点。即使常数 $\beta$ 也至少把对数信噪比降低 $\log(k/(k-1))$（第 $k$ 步），即 $\log 2 \approx 0.69$（$k = 2$）和 $\log(10/9) \approx 0.105$（$k = 10$）；我们的 $\beta$ 沿链增长，最初几步掉得更多。最初几十步之后，两种权重都停在 $0.01$ 附近或以下。:numref:`sec_diffusion-gaussian-paths` 的简单损失（simple loss），

$$
L_{\textrm{simple}}(\boldsymbol\theta) = \mathbb{E}_{k,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon, k)\big\|^2,
$$

其中 $k$ 在 $\{1, \ldots, T\}$ 上均匀，把每个权重都设成一，因此相对于界，它忽视了噪声最少的那些步。:citet:`ho2020denoising` 发现它仍然给出更好的样本。那些步保存着图像最细的细节（:numref:`subsec_diffusion-design-space-scales`），似然把它们全额计入，而观看者几乎注意不到。

随着步缩小，加权和变成对数信噪比上的一个积分，

$$
L(\mathbf{x}_0) \to \frac12 \int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}_{\boldsymbol\epsilon}\big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda)\big\|^2\, d\lambda + L_T + L_0,
$$
:eqlabel:`eq_diffusion-elbo-continuous`

其中 $\mathbf{x}_\lambda$ 是路径上对数信噪比为 $\lambda$ 的那个点 :cite:`Kingma.Salimans.Poole.ea.2021`，从最小噪声水平处的 $\lambda_{\max}$ 到路径终点的 $\lambda_{\min}$。用话说，界就是权重为一的、在对数信噪比上积分的噪声误差，再加上两个端项。这个极限需要在 $\lambda$ 上步很小，而链的网格在数据端做不到：从第一步到第二步，对数信噪比下降超过 $\log 2$，不论 $T$ 是多少。那里链的界是松的（练习 :exref:`ex_design-space-weights-of-the-bound`）。

### 混合的一个数（A Number for the Mixture）

两个数度量一个训练好的网络的似然。界 :eqref:`eq_diffusion-elbo-continuous` 属于随机的逆向过程。:numref:`sec_diffusion-integration` 的概率流常微分方程是从噪声到数据的确定性映射，它的密度由变量替换得出。对精确的场，两者一致；对训练好的网络，不必一致。我们在 VP 路径上用 :numref:`sec_diffusion-gaussian-paths` 的混合配方训练一个噪声预测器，共 $20{,}000$ 步。

```{.python .input #design-space-a-number-for-the-mixture}
%%tab pytorch
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)

torch.manual_seed(0)
_, ema, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(vp, 'eps'),
    lambda: mix.sample(512), 20_000, cosine=True, ema_half_life=700)
```

```{.python .input #design-space-a-number-for-the-mixture}
%%tab jax
mix = d2l.GaussianMixture.three_modes()

_, ema, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(0)), d2l.regression_loss(vp, 'eps'),
    lambda key: mix.sample(key, 512), 20_000, jax.random.key(0),
    cosine=True, ema_half_life=700)
```

沿 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 的一条轨迹，对数密度以速率 $-\nabla \cdot \mathbf{u}_t$ 变化：流把点摊开的地方，密度变稀。这就是 :numref:`sec_mdl-continuous-normalizing-flows` 的瞬时变量替换。从一个小时刻 $t_{\min}$ 处的数据点积分到 $t = 1$，那里密度是标准高斯，得到

$$
\log p(\mathbf{x}_{t_{\min}}) = \log \mathcal{N}(\mathbf{x}_1; \mathbf{0}, \mathbf{I}) + \int_{t_{\min}}^{1} \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\, dt.
$$

`pf_nll` 把这个点和它累积的散度一起积分，用 100 步、向数据端挤密，那里场变得最快。它使用经典的四阶 Runge--Kutta 法（:numref:`sec_mdl-euler-runge-kutta`），是 :numref:`sec_diffusion-samplers` 的 Heun 法的亲戚，每步把场求值四次。速度由噪声预测经 :numref:`sec_diffusion-gaussian-paths` 的转换得到。散度是 $2 \times 2$ Jacobian 的迹，每个坐标一次前向模式导数；在 $d$ 维里那就是每次求值 $d$ 次导数，这就是一幅图像需要更便宜的估计的原因（练习 :exref:`ex_design-space-hutchinson`）。我们从 $t_{\min} = 0.001$ 出发，那里噪声大约是信号的 $1\%$，并把混合的精确噪声预测当作参照。

```{.python .input #design-space-a-number-for-the-mixture-1}
%%tab pytorch
def eps_exact(x, t):
    """E[eps | x_t] of the mixture, from its posterior mean."""
    x0 = mix.posterior_mean(x, vp.alpha(t), vp.sigma(t))
    return vp.x0_eps('x0', x0, x, t)[1]

def pf_nll(eps_fn, path, x, t_min=1e-3, steps=100):
    """-log p(x) under the probability-flow ODE, RK4 from t_min to 1."""
    def f(x, t):                              # velocity and its divergence
        t = torch.full((len(x),), t, device=x.device)
        def u(x):                             # the velocity, by x0_eps, target
            x0, eps = path.x0_eps('eps', eps_fn(x, t), x, t)
            return path.target('velocity', x0, eps, t)
        e = torch.eye(x.shape[1], device=x.device)
        jvps = [torch.func.jvp(u, (x,), (e_i.expand_as(x),)) for e_i in e]
        return jvps[0][0], sum(j[1][:, i] for i, j in enumerate(jvps))
    ts = (t_min + (1 - t_min) * torch.linspace(0, 1, steps + 1) ** 2).tolist()
    div = torch.zeros(len(x), device=x.device)
    for ta, tb in zip(ts[:-1], ts[1:]):       # from the data to the noise
        h = tb - ta
        k1, d1 = f(x, ta)
        k2, d2 = f(x + h / 2 * k1, ta + h / 2)
        k3, d3 = f(x + h / 2 * k2, ta + h / 2)
        k4, d4 = f(x + h * k3, tb)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        div = div + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    return (x ** 2).sum(1) / 2 + x.shape[1] / 2 * math.log(2 * math.pi) - div
```

```{.python .input #design-space-a-number-for-the-mixture-1}
%%tab jax
def eps_exact(x, t):
    """E[eps | x_t] of the mixture, from its posterior mean."""
    x0 = mix.posterior_mean(x, vp.alpha(t), vp.sigma(t))
    return vp.x0_eps('x0', x0, x, t)[1]

def pf_nll(eps_fn, path, x, t_min=1e-3, steps=100):
    """-log p(x) under the probability-flow ODE, RK4 from t_min to 1."""
    def f(x, t):                              # velocity and its divergence
        t = jnp.full((len(x),), t)
        def u(x):                             # the velocity, by x0_eps, target
            x0, eps = path.x0_eps('eps', eps_fn(x, t), x, t)
            return path.target('velocity', x0, eps, t)
        e = jnp.eye(x.shape[1])
        jvps = [jax.jvp(u, (x,), (jnp.broadcast_to(e_i, x.shape),))
                for e_i in e]
        return jvps[0][0], sum(j[1][:, i] for i, j in enumerate(jvps))
    ts = t_min + (1 - t_min) * jnp.linspace(0, 1, steps + 1) ** 2
    def step(i, carry):                       # from the data to the noise
        x, div = carry
        ta, tb = ts[i], ts[i + 1]
        h = tb - ta
        k1, d1 = f(x, ta)
        k2, d2 = f(x + h / 2 * k1, ta + h / 2)
        k3, d3 = f(x + h / 2 * k2, ta + h / 2)
        k4, d4 = f(x + h * k3, tb)
        return (x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4),
                div + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4))
    x, div = jax.lax.fori_loop(0, steps, step, (x, jnp.zeros(len(x))))
    return (x ** 2).sum(1) / 2 + x.shape[1] / 2 * math.log(2 * math.pi) - div
```

现在我们从 `mix` 抽取 20,000 个测试点，并对前 4,000 个运行 `pf_nll`，同时用精确噪声预测器 `eps_exact` 和训练好的网络 `ema`，把它们的概率流负对数似然与真实的 `-mix.log_prob(test)` 比较：

```{.python .input #design-space-a-number-for-the-mixture-2}
%%tab pytorch
torch.manual_seed(1)
test = mix.sample(20_000)
nll = -mix.log_prob(test)
mean_se = lambda v: f'{v.mean():.4f} +- {v.std() / math.sqrt(len(v)):.4f}'
with torch.no_grad():
    pf_exact, pf_net = (pf_nll(f, vp, test[:4000]) for f in (eps_exact, ema))
print(f'true NLL {mean_se(nll[:4000])} nats')
print(f'flow, exact field - true: {mean_se(pf_exact - nll[:4000])}')
print(f'flow, network - exact field: {mean_se(pf_net - pf_exact)}')
```

```{.python .input #design-space-a-number-for-the-mixture-2}
%%tab jax
k_test, k_bound = jax.random.split(jax.random.key(1))
test = mix.sample(k_test, 20_000)
nll = -mix.log_prob(test)
mean_se = lambda v: f'{v.mean():.4f} +- {v.std() / math.sqrt(len(v)):.4f}'
pf_exact, pf_net = (pf_nll(f, vp, test[:4000]) for f in (eps_exact, ema))
print(f'true NLL {mean_se(nll[:4000])} nats')
print(f'flow, exact field - true: {mean_se(pf_exact - nll[:4000])}')
print(f'flow, network - exact field: {mean_se(pf_net - pf_exact)}')
```

精确场的流把真实的每点 2.5 奈特（nat）再现到大约四位小数，这检验了积分器。训练好的网络的负对数似然与它相差不到千分之几奈特，配对差的标准误差（standard error）大约是千分之一。网络学到了密度，而不只是如何从中采样。

界需要它的两个端项。先验项大约是 $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ 奈特。最后一步在 $\hat{\mathbf{x}}_0$ 周围输出一个高斯，方差是最小噪声水平的 $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$，而因为 $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$，

$$
L_0 = \frac{d}{2} \log\big(2\pi e^{-\lambda_{\max}}\big) + \frac12\, \mathbb{E}\big\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_{t_{\min}}, t_{\min})\big\|^2 .
$$

我们可以在这一格打印之前预言这个拆分。在二维、噪声水平为 $0.01$ 时，第一部分大约是 $-7.3$ 奈特，一个非常窄的高斯的对数归一化常数。第二部分大约是 $1$，一个分不清这么小的噪声与数据自身变化的网络，其期望平方误差的一半，因此 $L_0 \approx -6.3$。若整个界接近 2.5 奈特，单是积分就必须大约是 $2.5 + 6.3 \approx 8.8$ 奈特。两部分都不是似然；只有和才给一个似然加界。

`bound` 用 Monte Carlo 估计这个积分，$\lambda$ 均匀并分层。把界钉到 $0.01$ 奈特需要几百万次网络求值。两个预测器之间的差，当两者看到相同的点、水平和噪声时，需要的次数少得多，因为大部分 Monte Carlo 噪声那时是两者共有的，会抵消（:numref:`subsec_mdl-paired-comparisons`）；因此 `bound` 在共享的抽取上对一列预测器求值。

```{.python .input #design-space-a-number-for-the-mixture-3}
%%tab pytorch
@torch.no_grad()
def bound(eps_fns, path, x0, draws, t_min=1e-3):
    """Per-point bound on -log p(x0) for each eps(x, t), on shared draws,
    and its integral over the log-SNR alone."""
    n, d = x0.shape
    a1, s1 = (f(torch.tensor(1.0)).item() for f in (path.alpha, path.sigma))
    lam_max = path.log_snr(torch.tensor(t_min)).item()
    lam_min = 2 * math.log(a1 / s1)               # the end of the path
    scale = (lam_max - lam_min) / (2 * draws)
    prior = (((a1 * x0) ** 2).sum(1) / 2         # KL to N(0, I)
             + d / 2 * (s1 ** 2 - 1 - 2 * math.log(s1)))
    t = torch.full((n,), t_min, device=x0.device)
    eps = torch.randn_like(x0)
    x = path.sample(x0, t, eps)               # the reconstruction term
    ends = [prior + d / 2 * math.log(2 * math.pi / math.exp(lam_max))
            + ((f(x, t) - eps) ** 2).sum(1) / 2 for f in eps_fns]
    integrals = [torch.zeros(n, device=x0.device) for _ in eps_fns]
    for _ in range(draws):                    # log-SNR uniform, stratified
        u = (torch.randperm(n, device=x0.device)
             + torch.rand(n, device=x0.device)) / n
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = torch.randn_like(x0)
        x = path.sample(x0, t, eps)
        for i, f in enumerate(eps_fns):
            integrals[i] += scale * ((f(x, t) - eps) ** 2).sum(1)
    return [e + i for e, i in zip(ends, integrals)], integrals

(b_exact, b_net), (integral, _) = bound([eps_exact, ema], vp, test, 64)
print(f'exact field: integral {integral.mean():.2f} nats, '
      f'prior and reconstruction {(b_exact - integral).mean():.2f} nats')
print(f'bound, exact field - true: {mean_se(b_exact - nll)}')
print(f'bound, network - exact field: {mean_se(b_net - b_exact)}')
```

```{.python .input #design-space-a-number-for-the-mixture-3}
%%tab jax
def bound(eps_fns, path, x0, draws, key, t_min=1e-3):
    """Per-point bound on -log p(x0) for each eps(x, t), on shared draws,
    and its integral over the log-SNR alone."""
    n, d = x0.shape
    a1, s1 = (float(f(jnp.array(1.0))) for f in (path.alpha, path.sigma))
    lam_max = float(path.log_snr(jnp.array(t_min)))
    lam_min = 2 * math.log(a1 / s1)               # the end of the path
    scale = (lam_max - lam_min) / (2 * draws)
    prior = (((a1 * x0) ** 2).sum(1) / 2         # KL to N(0, I)
             + d / 2 * (s1 ** 2 - 1 - 2 * math.log(s1)))
    key, k_eps = jax.random.split(key)
    t, eps = jnp.full((n,), t_min), jax.random.normal(k_eps, x0.shape)
    x = path.sample(x0, t, eps)               # the reconstruction term
    ends = [prior + d / 2 * math.log(2 * math.pi / math.exp(lam_max))
            + ((f(x, t) - eps) ** 2).sum(1) / 2 for f in eps_fns]
    integrals = [jnp.zeros(n) for _ in eps_fns]
    for k in jax.random.split(key, draws):    # log-SNR uniform, stratified
        k_perm, k_u, k_eps = jax.random.split(k, 3)
        u = (jax.random.permutation(k_perm, n)
             + jax.random.uniform(k_u, (n,))) / n
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = jax.random.normal(k_eps, x0.shape)
        x = path.sample(x0, t, eps)
        integrals = [o + scale * ((f(x, t) - eps) ** 2).sum(1)
                     for o, f in zip(integrals, eps_fns)]
    return [e + i for e, i in zip(ends, integrals)], integrals

(b_exact, b_net), (integral, _) = bound([eps_exact, ema], vp, test, 64,
                                        k_bound)
print(f'exact field: integral {integral.mean():.2f} nats, '
      f'prior and reconstruction {(b_exact - integral).mean():.2f} nats')
print(f'bound, exact field - true: {mean_se(b_exact - nll)}')
print(f'bound, network - exact field: {mean_se(b_net - b_exact)}')
```

这一格证实了预言：积分大约 8.75 奈特，端项大约 $-6.3$。对精确的场，界减去真实负对数似然，在全部 20,000 个测试点上逐点配对，在其标准误差 $0.015$ 以内为零，因此用最好的可能预测器，连续界在那个精度上没有间隙。网络的界大约比精确场的高出半个百分之一奈特，配对差分辨到半个千分之一。两种度量一致：在这个混合上，这个网络离最大似然不到半个百分之一奈特。

### 简单损失对照界（The Simple Loss against the Bound）

这个结果还没有回答开头的问题。在容量有余时，每一种覆盖全部水平的加权都有同一个最小化者，即精确的噪声预测，因此其中任何一种都会落得这么近。加权只有在网络太小、不能处处精确时才要紧；那时它决定误差去向哪里。因此我们用两种加权训练噪声预测器，简单损失和界自己的（$\lambda$ 均匀，`bound_loss` 通过 `time_at` 来抽取），在全宽度和 32 个隐藏单元上，各从两个种子出发。八个模型各得 10,000 步，是上面那个模型预算的一半，以使实验负担得起。在读结果之前我们可以猜。在全宽度上两种加权应当几乎一致。在 32 个单元上，按界加权的模型应当有更低的界，因为那就是它被训练的东西。简单损失把它的抽取远远更少地花在几乎干净的点上，更多地花在噪声水平上，而每一个样本和每一条流轨迹都经过那里，因此它可能在那里做得更好。

```{.python .input #design-space-a-number-for-the-mixture-4}
%%tab pytorch
def bound_loss(path, t_min=1e-3):
    """The noise regression with the log-SNR uniform: the bound's weighting."""
    lam_max, lam_min = (path.log_snr(torch.tensor(t)).item()
                        for t in (t_min, 1.0))
    def loss_fn(net, x0):
        u = torch.rand(len(x0), device=x0.device)
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = torch.randn_like(x0)
        return ((net(path.sample(x0, t, eps), t) - eps) ** 2).sum(1).mean()
    return loss_fn

losses = {'simple': d2l.regression_loss(vp, 'eps'), 'bound': bound_loss(vp)}
nets = {}
for width in (256, 32):
    for name, loss_fn in losses.items():
        for seed in (0, 1):
            torch.manual_seed(seed)
            nets[width, name, seed] = d2l.train_regression(
                d2l.TimeMLP(width, 3).to(device), loss_fn,
                lambda: mix.sample(512), 10_000, cosine=True,
                ema_half_life=700)[1]
```

```{.python .input #design-space-a-number-for-the-mixture-4}
%%tab jax
def bound_loss(path, t_min=1e-3):
    """The noise regression with the log-SNR uniform: the bound's weighting."""
    lam_max, lam_min = (float(path.log_snr(jnp.array(t)))
                        for t in (t_min, 1.0))
    def loss_fn(net, x0, key):
        k_u, k_eps = jax.random.split(key)
        u = jax.random.uniform(k_u, (len(x0),))
        t = path.time_at(lam_max - u * (lam_max - lam_min))
        eps = jax.random.normal(k_eps, x0.shape)
        return ((net(path.sample(x0, t, eps), t) - eps) ** 2).sum(1).mean()
    return loss_fn

losses = {'simple': d2l.regression_loss(vp, 'eps'), 'bound': bound_loss(vp)}
nets = {}
for width in (256, 32):
    for name, loss_fn in losses.items():
        for seed in (0, 1):
            nets[width, name, seed] = d2l.train_regression(
                d2l.TimeMLP(width, 3, rngs=nnx.Rngs(seed)), loss_fn,
                lambda key: mix.sample(key, 512), 10_000,
                jax.random.key(seed), cosine=True, ema_half_life=700)[1]
```

每个模型用三种方式打分：用界，以及用流似然，各自作为测试点上相对精确场的配对差，还有用它的样本，从共享噪声用祖先链抽取，并在真实密度下打分。对样本，我们报告它们在真实密度下的平均负对数似然，以及游离点（stray）的比例，即离每一个模式都超过三个标准差的点；数据本身大约得分 2.47 奈特和 1%。

```{.python .input #design-space-a-number-for-the-mixture-5}
%%tab pytorch
b_all, _ = bound([eps_exact, *nets.values()], vp, test, 64)
torch.manual_seed(2)
z = torch.randn(20_000, 2, device=device)        # shared by every model
rows = {}
for (width, name, _), net, b_net in zip(nets, nets.values(), b_all[1:]):
    with torch.no_grad():
        flow = pf_nll(net, vp, test[:4000])
        torch.manual_seed(3)  # the same injected noise for every model
        x = d2l.ancestral_sample(d2l.make_pred(net, vp, 'eps'), z, vp, 1000)
    rows.setdefault((width, name), []).append(
        ((b_net - b_all[0]).mean(), (flow - pf_exact).mean(), mix.nll(x),
         mix.summary(x)['stray']))
print('width loss    bound - exact  flow - exact  samples: NLL  strays'
      '   (seeds 0, 1)')
for (width, name), (r0, r1) in rows.items():
    print(f'{width:5} {name:7}' + ''.join(
        f'{v0:7.4f}{v1:7.4f}' if i < 2 else f'{v0:7.3f}{v1:7.3f}'
        for i, (v0, v1) in enumerate(zip(r0, r1))))
print(f'data {"":36}{mix.nll(test):7.3f}{mix.summary(test)["stray"]:14.3f}')
```

```{.python .input #design-space-a-number-for-the-mixture-5}
%%tab jax
b_all, _ = bound([eps_exact, *nets.values()], vp, test, 64, k_bound)
z = jax.random.normal(jax.random.key(2), (20_000, 2))  # shared by every model
rows = {}
for (width, name, _), net, b_net in zip(nets, nets.values(), b_all[1:]):
    flow = pf_nll(net, vp, test[:4000])
    x = d2l.ancestral_sample(d2l.make_pred(net, vp, 'eps'), z, vp, 1000,
                             jax.random.key(3))
    rows.setdefault((width, name), []).append(
        ((b_net - b_all[0]).mean(), (flow - pf_exact).mean(), mix.nll(x),
         mix.summary(x)['stray']))
print('width loss    bound - exact  flow - exact  samples: NLL  strays'
      '   (seeds 0, 1)')
for (width, name), (r0, r1) in rows.items():
    print(f'{width:5} {name:7}' + ''.join(
        f'{v0:7.4f}{v1:7.4f}' if i < 2 else f'{v0:7.3f}{v1:7.3f}'
        for i, (v0, v1) in enumerate(zip(r0, r1))))
print(f'data {"":36}{mix.nll(test):7.3f}{mix.summary(test)["stray"]:14.3f}')
```

在全宽度上加权关系不大。四个模型在两种度量上都落在精确场的百分之二奈特以内，它们的样本无法区分，游离比例接近数据的。不过每一种加权已经在它自己的度量上领先，界上领先千分之一到千分之五奈特，流上领先半个百分之一到一个百分之一。在 32 个单元上分裂变大，并到达样本。按界加权的模型有更低的界，低一个到两个百分之一奈特。简单损失并不是似然的界，却给出更好的流似然，其负对数似然低一个到两个百分之一，以及更好的样本：样本负对数似然低两个到六个百分之一，游离点更少，大约 1.5% 到 1.8%，对照 2.0% 到 2.3%。在这个混合上，在界上训练并没有给小网络它最好的似然。很可能的原因就是我们猜的那个，即抽取去向哪里：均匀的 $\lambda$，范围是 $[-10.05, 9.12]$，把界的抽取中大约 $7/19$、超过三分之一放在 $\lambda = 2$ 以上，那里点几乎是干净的，而我们 VP 路径上均匀的 $t$ 只把大约十分之一放在那里。

因此对开头那个问题的回答是否定的，带一个限定。简单损失不是似然界，而是另一种权重下界的被积函数。在容量有余时，权重使任一似然最多移动大约一个百分之一奈特；在容量很少时，它在一边更好的界、另一边更好的流似然和更好的样本之间做决定。

## 作为加权的目标（Objectives as Weightings）

界对对数信噪比的每一单位同等加权，简单损失对链的每一步同等加权，而流匹配在另一条路径上回归一个速度。在一个共同的变量里，这些是带三种加权的同一个目标。

### 对数信噪比形式（The Log-SNR Form）

我们的每一种损失都抽取一个时刻 $t$，形成 $\mathbf{x}_t$，并取一个目标的平方误差。在固定的 $\mathbf{x}_t$ 上，每一个目标都是噪声预测的仿射函数，斜率是只依赖于 $t$ 的标量，因此每一个平方误差都是 $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$，因子 $c(t)$ 由目标和路径决定。把变量从 $t$ 换成 $\lambda$，就得到 :citet:`Kingma.Gao.2023` 的形式，

$$
\begin{aligned}
\mathcal{L}_w &= \frac12 \int_{\lambda_{\min}}^{\lambda_{\max}} w(\lambda)\, \mathbb{E}\big\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\big\|^2\, d\lambda, \\
w(\lambda) &= 2\, c(t)\, p(t) \left|\frac{dt}{d\lambda}\right|,
\end{aligned}
$$
:eqlabel:`eq_diffusion-weighted-loss`

其中 $p(t)$ 是训练时刻的密度。因此一种损失被一个函数完全描述：它在每个对数信噪比上对噪声误差有多在意。界 :eqref:`eq_diffusion-elbo-continuous` 就是加权 $w \equiv 1$。

积分里面的期望不依赖于路径：在同一个 $\lambda$ 上，两条路径所持的带噪点直到尺度都相同（:numref:`sec_diffusion-gaussian-paths`），因此网络面对同一个预测问题。于是调度进入 $\mathcal{L}_w$ 只通过加权和端点 $\lambda_{\min}$ 与 $\lambda_{\max}$；对界而言，端点相同的调度给出相同的损失 :cite:`Kingma.Salimans.Poole.ea.2021`。

作为最小的可算情形，取线性路径上 $t$ 均匀的噪声损失，$c = p = 1$。那里 $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$，因此 $t = 1/(1 + e^{\lambda/2})$，且 $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$。加权 $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ 是一个以 $\lambda = 0$ 为中心的峰，那里信号与噪声同样强，两侧像 $e^{-|\lambda|/2}$ 那样衰减。

### 已发表目标的加权（Weightings of Published Objectives）

其他目标需要两次转换。在 VP 路径上，:citet:`Salimans.Ho.2022` 的 $\mathbf{v}$ 目标满足 $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$，因此 $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$。线性路径上的速度满足同一个关系，而那里 $1/\alpha_t = 1 + e^{-\lambda/2}$。在 $t$ 均匀时，这给出下面的加权，每一个都直到一个常数因子（练习 :exref:`ex_design-space-implied-weighting` 推导它们）。EDM 那一行抽取它自己的水平，使用数据的尺度 $\sigma_{\mathrm{data}}$，其定义见下面的 EDM。

| 目标 | 路径与噪声水平 | $w(\lambda)$ |
|---|---|---|
| 界（ELBO） | 任意路径 | $1$ |
| 噪声，DDPM | VP，线性 $\beta$，$t$ 均匀 | $\lvert dt/d\lambda\rvert$ |
| 噪声 | 线性，$t$ 均匀 | $\operatorname{sech}^2(\lambda/4)$，在 $\lambda = 0$ 处的一个峰 |
| 噪声 | 余弦，$t$ 均匀 | $\operatorname{sech}(\lambda/2)$ |
| $\mathbf{v}$ | 余弦，$t$ 均匀 | $e^{-\lambda/2}$ |
| 速度（流匹配） | 线性，$t$ 均匀 | $e^{-\lambda/2}$ |
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

这类代数很容易错一个因子，因此让计算机核对两行，以及 DDPM 加权的峰。`weighting` 计算 $w(\lambda)$，针对均匀的 $t$，不做任何代数：因子 $c(t)$ 是目标在预测噪声里的斜率的平方，`x0_eps` 和 `target` 在固定的 $\mathbf{x}_t$ 上给出它，而 $d\lambda/dt$ 由前向模式微分得到，如同 `rates`。

```{.python .input #design-space-weightings-of-published-objectives}
%%tab pytorch
def weighting(path, kind, lam):
    """w(lambda) = 2 c(t) |dt / dlambda| for t uniform, where c is the squared
    slope of the target in the predicted noise at a fixed x_t."""
    t = path.time_at(lam)
    x, zero, one = (torch.full((len(t), 1), v) for v in (0.0, 0.0, 1.0))
    def target(eps_hat):                       # the target that eps_hat implies
        return path.target(kind, *path.x0_eps('eps', eps_hat, x, t), t)
    c = ((target(one) - target(zero)) ** 2)[:, 0]
    dlam_dt = torch.func.jvp(path.log_snr, (t,), (torch.ones_like(t),))[1]
    return 2 * c / dlam_dt.abs()

lam = torch.linspace(-8, 8, 9)
w_u = weighting(d2l.GaussianPath.linear(), 'velocity', lam)
w_v = weighting(d2l.GaussianPath.cosine(), 'v', lam)
row = lambda name, w: print(f'{name:26}' + ''.join(f'{v:8.3f}' for v in w))
print(f'{"lambda":26}' + ''.join(f'{v:8.0f}' for v in lam.tolist()))
row('velocity, linear path', w_u.tolist())
row('  times e^(lambda / 2)', (w_u * (lam / 2).exp()).tolist())
row('v, cosine path', w_v.tolist())
row('  divided by the row above', (w_v / w_u).tolist())
fine = torch.linspace(-9, 9, 1801)
peak = fine[weighting(vp, 'eps', fine).argmax()]
print(f'noise, VP path: largest weight at lambda = {peak:.1f}')
```

```{.python .input #design-space-weightings-of-published-objectives}
%%tab jax
def weighting(path, kind, lam):
    """w(lambda) = 2 c(t) |dt / dlambda| for t uniform, where c is the squared
    slope of the target in the predicted noise at a fixed x_t."""
    t = path.time_at(lam)
    x, zero, one = (jnp.full((len(t), 1), v) for v in (0.0, 0.0, 1.0))
    def target(eps_hat):                       # the target that eps_hat implies
        return path.target(kind, *path.x0_eps('eps', eps_hat, x, t), t)
    c = ((target(one) - target(zero)) ** 2)[:, 0]
    dlam_dt = jax.jvp(path.log_snr, (t,), (jnp.ones_like(t),))[1]
    return 2 * c / jnp.abs(dlam_dt)

lam = jnp.linspace(-8, 8, 9)
w_u = weighting(d2l.GaussianPath.linear(), 'velocity', lam)
w_v = weighting(d2l.GaussianPath.cosine(), 'v', lam)
row = lambda name, w: print(f'{name:26}' + ''.join(f'{v:8.3f}' for v in w))
print(f'{"lambda":26}' + ''.join(f'{v:8.0f}' for v in lam.tolist()))
row('velocity, linear path', w_u.tolist())
row('  times e^(lambda / 2)', (w_u * jnp.exp(lam / 2)).tolist())
row('v, cosine path', w_v.tolist())
row('  divided by the row above', (w_v / w_u).tolist())
fine = jnp.linspace(-9, 9, 1801)
peak = fine[weighting(vp, 'eps', fine).argmax()]
print(f'noise, VP path: largest weight at lambda = {peak:.1f}')
```

速度加权在每一个打印出来的数位上都是 $e^{-\lambda/2}$，而 $\mathbf{v}$ 加权是同一条曲线乘上 $0.64$，从 $\lambda = -8$ 到 $4$。那个常数，在噪声端是 $0.642$，等于 $2 \cdot 1.008/\pi$。我们的余弦路径是 :citet:`Nichol.Dhariwal.2021` 的那条，$\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$，带一个 $0.008$ 的小偏移，并重缩放到从一开始，因此它的角度比 $\cos\frac{\pi t}{2}$ 的前进得略慢。偏移只在点几乎干净的地方要紧，而那里比值下降，降到 $0.62$（在 $\lambda = 6$）和 $0.53$（在 $\lambda = 8$）。因此直到一个常数和那个干净端，余弦路径上的 $\mathbf{v}$ 预测与线性路径上的流匹配是同一个目标 :cite:`Gao.Hoogeboom.Heek.ea.2024`。VP 路径上的噪声损失在 $\lambda = -0.9$ 达到峰，略偏于信号与噪声相等的那一点的噪声一侧。:numref:`sec_diffusion-gaussian-paths` 的速度模型与噪声模型差别在加权，不在它们学什么（:numref:`fig_diffusion-weightings`）。

![扩散目标作为噪声误差在对数信噪比 $\lambda$ 上的加权。(a) 对数尺度上的 $w(\lambda)$：界是平的，线性 $\beta$ 的 VP 路径上的噪声损失在 $\lambda \approx -1$ 附近达到峰，$\mathbf{v}$ 预测与流匹配共享曲线 $e^{-\lambda/2}$，而 EDM 的加权（用论文的 $\sigma_{\mathrm{data}} = 0.5$）是一个峰。(b) 三条路径上 $\lambda$ 的密度，在均匀 $t$ 之下，以及线性路径上 :citet:`Esser.Kulal.Blattmann.ea.2024` 的 logit 正态（logit-normal）时刻之下的密度。](../img/mdl-diffusion-weightings.svg)
:label:`fig_diffusion-weightings`

这些加权里哪些是似然界？令人惊讶的是，不止一个。在某个水平 $\mu$ 以下为一、以上为零的加权，就是被加噪到对数信噪比 $\mu$ 的数据的界 :eqref:`eq_diffusion-elbo-continuous`：这样的数据在 $\mu$ 处开始路径，因此它们的界里只剩下 $\mu$ 以下的水平。在 $\lambda$ 上单调下降的加权是这样一些台阶的正混合。这样的 $\mathcal{L}_w$ 因此是用随机水平的高斯噪声增广后的数据的界 :cite:`Kingma.Gao.2023`。对 $w = e^{-\lambda/2}$，混合密度 $-w'(\mu) = \tfrac12 e^{-\mu/2}$ 向低对数信噪比增长，因此 $\mathbf{v}$ 预测和流匹配是对加噪到随机水平、大多是很重的水平的数据做似然训练。它们训练在重噪声下仍存活的粗结构，而给最细的细节很少的权重，那些细节支配着一个似然。DDPM 的噪声损失和 EDM 的加权都有峰，它们根本不是这类界。

### 作为重要性采样的时间分布（The Time Distribution as Importance Sampling）

训练时刻进入 :eqref:`eq_diffusion-weighted-loss` 只通过乘积 $w(\lambda) = 2c\, p\, |dt/d\lambda|$。原则上，训练时刻的密度和加权是分开的选择：对抽取的 $\lambda$，其密度 $p(\lambda)$ 任意、只要覆盖该范围，

$$
\mathcal{L}_w = \mathbb{E}_{\lambda \sim p}\Big[\frac{w(\lambda)}{2\, p(\lambda)}\, \mathbb{E}\big\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\big\|^2\Big],
$$

这是 :numref:`sec_mdl-bayes-importance` 的重要性采样（importance sampling）恒等式，因此 $p(\lambda)$ 只改变估计的方差。这个选择仍然要紧。均匀的 $t$，在线性 $\beta$ 的 VP 路径上，把几乎一半的抽取花在 $\lambda = -3$ 以下（:numref:`fig_diffusion-weightings` 的 (b) 图），那里界的被积函数很小：那里的 $\mathbf{x}_t$ 几乎就是噪声本身，从它预测噪声很容易。:citet:`Nichol.Dhariwal.2021` 为此改用余弦路径。为了估计界本身，他们也用重要性来抽取它的步（练习 :exref:`ex_design-space-weights-of-the-bound`）。

实践中没有人除以 $p(\lambda)$，因此一个时间分布是伪装的加权。常见的一种是 :citet:`Esser.Kulal.Blattmann.ea.2024` 的 *logit 正态*，$t = 1/(1 + e^{-(m + s n)})$，其中 $n \sim \mathcal{N}(0, 1)$：中心 $m$ 沿路径移动时刻，散布 $s$ 设定它们聚得多紧，而 $m = 0$ 把它们集中在 $t = \tfrac12$ 附近。在 $m = 0$ 处不除就使用时，它把损失的加权乘上路径中部周围的一个峰。

## 设计空间（The Design Space）

一篇扩散论文固定一条路径、一个目标、一种加权、训练水平、一个网络和一个采样器。:citet:`Karras.Aittala.Aila.ea.2022` 把这些选择分开，并表明其中大多数可以独立地做，这才让我们能一次比较一个。

这些选择之一，目标，在上一部分里似乎消失了，那里每一个目标都变成同一个噪声误差的一种加权。加权的观点说出一个损失被哪个函数最小化。它不说那个函数对一个有限的网络有多难输出，也不说把一个输出转换成另一个时误差增长多少。因此两种加权相同的损失仍可能训练出不同的网络（练习 :exref:`ex_design-space-implied-weighting` 的最后一部分寻找这个差别），而网络被要求输出什么仍然要紧。

### EDM 的表（EDM's Table）

在 Karras 等人的各列里，他们把自己的方法称为 EDM，:numref:`tab_diffusion_models` 的三个模型和 EDM 本身读起来如下：

| 方法 | 训练：路径、水平、加权 | 网络输出 | 采样器 |
|---|---|---|---|
| DDPM | VP，线性 $\beta$，$t$ 均匀，简单损失 | 噪声 | 祖先链，1,000 步 |
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$，$\sigma$ 的几何阶梯，权重 $\sigma^2$ | 得分 | 退火 Langevin 动力学 |
| 流匹配 | 线性，$t$ 均匀 | 速度 | Euler 或自适应常微分方程求解器 |
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$，权重 $1/c_{\mathrm{out}}^2$ | 预条件后的干净图像 | $\rho = 7$ 网格上的 Heun |

NCSN :cite:`song2019generative`（:numref:`sec_mdl-score-based-generative-modeling`）从不缩放数据（$\alpha = 1$），这是*方差爆炸*（variance-exploding, VE）的观点。EDM 在每一条路径上都在这些坐标里工作，$\bar{\mathbf{x}} = \mathbf{x}/\alpha$，噪声水平 $\bar\sigma = \sigma/\alpha$，如同 `ode_sample` 所做的。

EDM 的新列就是这个参数化：网络输出什么，以及它的输入和输出如何缩放。两个考虑决定它。第一个是尺度。网络 $F$ 在各噪声水平之间共享权重，因此它在每一个水平上都应当看到单位方差的输入、产生单位方差的输出。对均值为零、标准差为 $\sigma_{\mathrm{data}}$ 的数据，去噪器是

$$
\begin{aligned}
D(\bar{\mathbf{x}}; \bar\sigma) &= c_{\mathrm{skip}}\, \bar{\mathbf{x}} + c_{\mathrm{out}}\, F(c_{\mathrm{in}}\, \bar{\mathbf{x}};\, \bar\sigma), \\
c_{\mathrm{in}} &= \frac{1}{\sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}}, \quad
c_{\mathrm{skip}} = \frac{\sigma_{\mathrm{data}}^2}{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}, \\
c_{\mathrm{out}} &= \frac{\bar\sigma\, \sigma_{\mathrm{data}}}{\sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}},
\end{aligned}
$$
:eqlabel:`eq_diffusion-edm-precond`

并在 $\|D - \mathbf{x}_0\|^2$ 上训练它，权重为 $1/c_{\mathrm{out}}^2$，这使 $F$ 也有一个单位方差的目标（练习 :exref:`ex_design-space-edm-preconditioning` 推导这些系数）。在低噪声时去噪器把输入传过去（$c_{\mathrm{skip}} \to 1$，$c_{\mathrm{out}} \to 0$），$F$ 只做修正；在高噪声时输出是把 $F$ 的猜测缩放到数据（$c_{\mathrm{skip}} \to 0$，$c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$）。对不居中的数据，推导用均方根（root mean square）代替 $\sigma_{\mathrm{data}}$ 仍然成立，因为其中每一个方差那时都是关于零的二阶矩。Karras 等人对他们的自然图像使用 $\sigma_{\mathrm{data}} = 0.5$；我们在下面测量自己数据上的值。

尺度的论证也表明一个赤裸的噪声预测器会出什么错。它把输出变成干净图像的办法是除以信号系数，$\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$，而在 VP 路径上 $\alpha_1 \approx 0.007$，因此在纯噪声附近这个除法把噪声误差放大大约 150 倍。噪声损失在那里靠复制输入就几乎被满足，没有理由把误差压到除法所需要的 150 分之一以下。EDM 从不除以一个小数。

第二个考虑是一个有限的网络能表示什么。一幅图像靠近一个维数远低于其像素数的集合，而噪声填满每一个维度。在高噪声处，网络必须从很少的信号产生整幅图像，干净图像是更容易的输出，而那里 $c_{\mathrm{skip}} \to 0$，$F$ 预测一幅缩放后的干净图像；在低噪声处 $F$ 预测噪声的一个倍数，对其输入的一个小修正。:citet:`Li.He.2026` 把这个论证推到极限：大像素块上的 transformer 在预测噪声或速度时失败，而在预测干净图像时工作。

`EDM` 把网络 $F(\mathbf{x}, t)$ 包进一条路径的坐标里的这个预条件（$c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$，其中 $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$，即使在 $\alpha = 0$ 处也有限），并预测干净图像；`edm_loss` 抽取对数正态水平并施加权重。Karras 等人还把噪声水平作为 $\tfrac14 \log \bar\sigma$ 喂给网络。我们的 `EDM` 传入路径的时刻 $t$，和本章的每一个其他模型一样，以使下面的比较只改变输出。

```{.python .input #design-space-edm-s-table}
%%tab pytorch
class EDM(nn.Module):
    """Karras et al.'s preconditioned denoiser on a path; returns x0-hat."""
    def __init__(self, net, path, sigma_data=0.5):
        super().__init__()
        self.net, self.path, self.sigma_data = net, path, sigma_data

    def forward(self, x, t):
        a = self.path.alpha(t).reshape(-1, 1, 1, 1)
        s = self.path.sigma(t).reshape(-1, 1, 1, 1)
        sd = self.sigma_data
        n = torch.sqrt(s ** 2 + (a * sd) ** 2)
        return a * sd ** 2 / n ** 2 * x + s * sd / n * self.net(x / n, t)

def edm_loss(edm, x0):
    """Log-normal noise levels sigma_bar, loss weight 1 / c_out^2."""
    sigma_bar = torch.exp(-1.2 + 1.2 * torch.randn(len(x0), device=x0.device))
    t = edm.path.time_at(-2 * torch.log(sigma_bar))
    x = edm.path.sample(x0, t, torch.randn_like(x0))
    sd = edm.sigma_data
    weight = (sigma_bar ** 2 + sd ** 2) / (sigma_bar * sd) ** 2
    return (weight.reshape(-1, 1, 1, 1) * (edm(x, t) - x0) ** 2).mean()
```

```{.python .input #design-space-edm-s-table}
%%tab jax
class EDM(nnx.Module):
    """Karras et al.'s preconditioned denoiser on a path; returns x0-hat."""
    def __init__(self, net, path, sigma_data=0.5):
        self.net, self.path, self.sigma_data = net, path, sigma_data

    def __call__(self, x, t):
        a = self.path.alpha(t).reshape(-1, 1, 1, 1)
        s = self.path.sigma(t).reshape(-1, 1, 1, 1)
        sd = self.sigma_data
        n = jnp.sqrt(s ** 2 + (a * sd) ** 2)
        return a * sd ** 2 / n ** 2 * x + s * sd / n * self.net(x / n, t)

def edm_loss(edm, x0, key):
    """Log-normal noise levels sigma_bar, loss weight 1 / c_out^2."""
    k_sigma, k_eps = jax.random.split(key)
    sigma_bar = jnp.exp(-1.2 + 1.2 * jax.random.normal(k_sigma, (len(x0),)))
    t = edm.path.time_at(-2 * jnp.log(sigma_bar))
    x = edm.path.sample(x0, t, jax.random.normal(k_eps, x0.shape))
    sd = edm.sigma_data
    weight = (sigma_bar ** 2 + sd ** 2) / (sigma_bar * sd) ** 2
    return (weight.reshape(-1, 1, 1, 1) * (edm(x, t) - x0) ** 2).mean()
```

### 噪声水平与图像尺度（Noise Levels and Image Scales）
:label:`subsec_diffusion-design-space-scales`

一个噪声水平从一幅图像里去掉什么？在一个正交归一的二维 Fourier 变换下，标准差为 $\sigma$ 的白噪声在每一个频率上都有功率 $\sigma^2$，而图像把功率集中在低频；一旦噪声功率超过图像的，一个频率就被藏起来。这一格把测试图像的功率，对半径为 $r$ 周/图像的环取平均，对着三个噪声水平画出来。

```{.python .input #design-space-noise-levels-are-scales}
%%tab pytorch
X, y, X_test, _ = d2l.load_fashion_mnist_pm1()
spec = torch.fft.fft2(X_test[:, 0], norm='ortho')  # noise: power sigma^2
k = torch.fft.fftfreq(28, 1 / 28, device=X.device)
ring = torch.sqrt(k[:, None] ** 2 + k ** 2).round().long().flatten()
power = (torch.bincount(ring, (spec.abs() ** 2).mean(0).flatten())
         / torch.bincount(ring))                  # the mean over each ring
r, power = torch.arange(1, 15), power[1:15].cpu()
d2l.plot(r, [power] + [torch.full((14,), s ** 2) for s in (0.1, 0.3, 1.0)],
         'cycles per image', 'power', xscale='log', yscale='log',
         legend=['images', 'noise, sigma = 0.1', 'sigma = 0.3', 'sigma = 1'])
for s in (0.1, 0.3, 0.5, 1.0, 2.0):
    hidden = (power < s ** 2).nonzero()
    print(f'sigma = {s}: noise dominates from', f'{r[hidden[0]].item()} cycles'
          if len(hidden) else 'no ring below 15')
```

```{.python .input #design-space-noise-levels-are-scales}
%%tab jax
X, y, X_test, _ = d2l.load_fashion_mnist_pm1()
spec = jnp.fft.fft2(X_test[..., 0], norm='ortho')  # noise: power sigma^2
k = jnp.fft.fftfreq(28, 1 / 28)
ring = jnp.round(jnp.sqrt(k[:, None] ** 2 + k ** 2)).astype(int).flatten()
power = (jnp.bincount(ring, (jnp.abs(spec) ** 2).mean(0).flatten())
         / jnp.bincount(ring))                    # the mean over each ring
r, power = jnp.arange(1, 15), power[1:15]
d2l.plot(r, [power] + [jnp.full((14,), s ** 2) for s in (0.1, 0.3, 1.0)],
         'cycles per image', 'power', xscale='log', yscale='log',
         legend=['images', 'noise, sigma = 0.1', 'sigma = 0.3', 'sigma = 1'])
for s in (0.1, 0.3, 0.5, 1.0, 2.0):
    hidden = jnp.nonzero(power < s ** 2)[0]
    print(f'sigma = {s}: noise dominates from', f'{int(r[hidden[0]])} cycles'
          if len(hidden) else 'no ring below 15')
```

图像功率从每图像一周到十四周下降三个数量级。$\sigma = 0.1$ 的噪声处处都在它下面，$\sigma = 0.3$ 从大约每图像 9 周向外把环藏起来，$\sigma = 1$ 则从大约 4 周起。因此加噪声是一个低通滤波器，其截止随 $\sigma$ 增大而下降，而采样从粗到细地跑：高噪声的步决定一件服装的轮廓，最后几步决定它的纹理 :cite:`Dieleman.2024`。

同一个观点解释为什么调度依赖于分辨率。在 $56 \times 56$、每像素噪声相同时，把每个 $2 \times 2$ 块取平均就恢复 $28 \times 28$ 的图像，而四个噪声值平均到方差 $\sigma^2/4$：对粗结构，信噪比增长了四倍，而在一个分辨率上调好的调度在更高的分辨率上太容易。:citet:`Hoogeboom.Heek.Salimans.2023` 把 $\lambda_t$ 向下移动像素数之比的对数（练习 :exref:`ex_design-space-resolution-schedule`，:numref:`fig_diffusion-schedules`）。

![对数信噪比时钟上的噪声调度：$\lambda_t$ 对 $t$，线性 $\beta$ 的 VP、余弦与线性路径，以及为四倍边长而移动的余弦路径（$\lambda_t - \log 16$）。VP 路径停在 $\lambda \approx -10$，其余停在 $-\infty$。色带标出噪声在 Fashion-MNIST 上藏起每图像 6 周以上的图像时的对数信噪比。](../img/mdl-diffusion-schedules.svg)
:label:`fig_diffusion-schedules`

分块平均还放大调度终点留下的任何信号。我们的 VP 路径停在 $\lambda \approx -10$，那里全部 784 个像素的均值的信噪比至多是 $784\, e^{-10} \approx 0.04$，远远小到读不出来。Stable Diffusion 的调度停在对数信噪比大约 $-5$，在每通道 $64 \times 64$ 个值的潜变量上，那里一个通道的均值达到 $4096\, e^{-5} \approx 28$。模型学会依赖存活下来的亮度，而因为它的采样器从均值为零的噪声出发，它无法生成非常亮或非常暗的图像 :cite:`Lin.Liu.Li.ea.2024`。

### 单因素比较（One-Factor Comparisons）

:numref:`sec_diffusion-images` 的配方是基线，线性路径上 $t$ 均匀的速度，而其他每一行改变一件事：

| 行 | 相对基线改变了什么 |
|---|---|
| `t logit-normal` | logit 正态时刻，$m = 0$，$s = 1$，:citet:`Esser.Kulal.Blattmann.ea.2024` 的选择 |
| `t logit-normal, m = -0.5` | 同样，中心在 $t \approx 0.38$，更靠近数据 |
| `cosine path, v` | 余弦路径上的 $\mathbf{v}$，按加权表就是基线的目标 |
| `t at EDM's levels` | EDM 的对数正态噪声水平，下一行的对照 |
| `EDM, clean image` | EDM 的预条件干净图像，连同它的水平和权重 |

每个模型都是无条件的 64 通道 `d2l.UNet`，训练 5,000 次更新，是 :numref:`sec_diffusion-images` 预算的三分之一，从两个种子出发；基线、对照和 EDM，它们的比较最难读，各得四个。全部从相同的 5,000 张噪声图像用 Heun 法采样，并用对 5,000 张测试图像的 Fréchet 距离（Fréchet distance, FD）打分。采样器提出一个公平性的问题。EDM 自己的论文在它的 $\rho = 7$ 网格上采样，但对用均匀时刻训练的模型，:numref:`sec_diffusion-samplers` 发现在这个预算上那张网格并不比线性的更好。它仍可能适合在 EDM 的水平上训练的模型，对照行让我们检查这一点。因此在一张网格上的比较可能偏袒一种配方，所以每个模型都在两张网格上采样，EDM 的网格（49 次求值）和线性网格（48 次）。这一格先测量像素，为了 EDM 的 $\sigma_{\mathrm{data}}$，以及 :numref:`subsec_diffusion-fd-reference` 的地板，即两套真实图像之间的 FD。

```{.python .input #design-space-a-recipe-ablation}
%%tab pytorch
sigma_data = X.pow(2).mean().sqrt().item()     # root mean square of a pixel
print(f'pixels: mean {X.mean():.2f}, standard deviation {X.std():.2f}, '
      f'root mean square {sigma_data:.2f}')
cnn = d2l.fashion_feature_cnn(X, y)
f_test = d2l.fd_features(cnn, X_test[:5000])
floor = d2l.fid_score(f_test, d2l.fd_features(cnn, X_test[5000:]))
print(f'FD, real against real: {floor:.2f}')
```

```{.python .input #design-space-a-recipe-ablation}
%%tab jax
sigma_data = float(jnp.sqrt((X ** 2).mean()))  # root mean square of a pixel
print(f'pixels: mean {X.mean():.2f}, standard deviation {X.std():.2f}, '
      f'root mean square {sigma_data:.2f}')
cnn = d2l.fashion_feature_cnn(X, y)
f_test = d2l.fd_features(cnn, X_test[:5000])
floor = d2l.fid_score(f_test, d2l.fd_features(cnn, X_test[5000:]))
print(f'FD, real against real: {floor:.2f}')
```

Fashion-MNIST 大多是黑色背景：像素的均值是 $-0.43$，均方根是 $0.83$，远高于论文的 $0.5$，而这一格把测得的值传给 `EDM`。两套 5,000 张真实图像互相对打略低于 $0.2$。

`logit_normal_loss` 是把均匀时刻换成 logit 正态时刻的 `regression_loss`。在线性路径上 $\bar\sigma = t/(1 - t)$，因此 $\log \bar\sigma = m + s n$：取 $m = -1.2$、$s = 1.2$，速度模型就在 EDM 的对数正态水平上训练，而那个名字的一行与 EDM 的差别只在参数化和权重。它也是一个 logit 正态，中心比 $m = -0.5$ 那一行更靠数据，在 $t \approx 0.23$。

```{.python .input #design-space-a-recipe-ablation-1}
%%tab pytorch
def logit_normal_loss(path, kind, m=0.0, s=1.0):
    """regression_loss with logit-normal times t = sigmoid(m + s N(0, 1))."""
    def loss_fn(net, x0):
        t = torch.sigmoid(m + s * torch.randn(len(x0), device=x0.device))
        eps = torch.randn_like(x0)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).flatten(1).sum(1).mean()
    return loss_fn

linear, cosine = d2l.GaussianPath.linear(), d2l.GaussianPath.cosine()
unet = lambda: d2l.UNet(ch=64)
recipes = {  # name: (path, kind of prediction, network, loss)
    'base: velocity, t uniform': (linear, 'velocity', unet,
                                  d2l.regression_loss(linear, 'velocity')),
    't logit-normal': (linear, 'velocity', unet,
                       logit_normal_loss(linear, 'velocity')),
    't logit-normal, m = -0.5': (linear, 'velocity', unet,
                                 logit_normal_loss(linear, 'velocity', -0.5)),
    'cosine path, v': (cosine, 'v', unet, d2l.regression_loss(cosine, 'v')),
    "t at EDM's levels": (linear, 'velocity', unet,  # ln sigma_bar = logit t
                          logit_normal_loss(linear, 'velocity', -1.2, 1.2)),
    'EDM, clean image': (linear, 'x0',
                         lambda: EDM(unet(), linear, sigma_data), edm_loss)}
grids = {'EDM grid': d2l.edm_grid(25),            # 49 network evaluations
         'linear grid': linear.sigma_bars(25)}    # 48 network evaluations
```

```{.python .input #design-space-a-recipe-ablation-1}
%%tab jax
def logit_normal_loss(path, kind, m=0.0, s=1.0):
    """regression_loss with logit-normal times t = sigmoid(m + s N(0, 1))."""
    def loss_fn(net, x0, key):
        k_t, k_eps = jax.random.split(key)
        t = jax.nn.sigmoid(m + s * jax.random.normal(k_t, (len(x0),)))
        eps = jax.random.normal(k_eps, x0.shape)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).reshape(len(x0), -1).sum(1).mean()
    return loss_fn

linear, cosine = d2l.GaussianPath.linear(), d2l.GaussianPath.cosine()
unet = lambda seed: d2l.UNet(ch=64, rngs=nnx.Rngs(seed))
recipes = {  # name: (path, kind of prediction, network, loss)
    'base: velocity, t uniform': (linear, 'velocity', unet,
                                  d2l.regression_loss(linear, 'velocity')),
    't logit-normal': (linear, 'velocity', unet,
                       logit_normal_loss(linear, 'velocity')),
    't logit-normal, m = -0.5': (linear, 'velocity', unet,
                                 logit_normal_loss(linear, 'velocity', -0.5)),
    'cosine path, v': (cosine, 'v', unet, d2l.regression_loss(cosine, 'v')),
    "t at EDM's levels": (linear, 'velocity', unet,  # ln sigma_bar = logit t
                          logit_normal_loss(linear, 'velocity', -1.2, 1.2)),
    'EDM, clean image': (linear, 'x0',
                         lambda seed: EDM(unet(seed), linear, sigma_data),
                         edm_loss)}
grids = {'EDM grid': d2l.edm_grid(25),            # 49 network evaluations
         'linear grid': linear.sigma_bars(25)}    # 48 network evaluations
```

循环训练每一种配方，从相同的噪声在两张网格上给每个模型采样，并对每一行和每一张网格打印种子上的平均 FD，然后在括号里打印每个种子的 FD。有一个结果我们可以在运行之前预言。余弦路径上的 $\mathbf{v}$ 损失是基线的目标换了坐标，因此它不应当更差。

```{.python .input #design-space-a-recipe-ablation-2}
%%tab pytorch
batch_fn = lambda: X[torch.randint(0, len(X), (128,), device=X.device)]
torch.manual_seed(1)
z = torch.randn(5000, 1, 28, 28, device=device)  # the same noise for every run
four_seeds = ('base: velocity, t uniform', "t at EDM's levels",
              'EDM, clean image')         # to split EDM's gain
models, samples = {}, {}
print(f'{"FD: mean (each seed)":27} {"EDM grid":28} linear grid')
for name, (path, kind, make_net, loss_fn) in recipes.items():
    fd = {g: [] for g in grids}
    for seed in range(4 if name in four_seeds else 2):
        torch.manual_seed(seed)
        _, ema_img, _ = d2l.train_regression(make_net().to(device), loss_fn,
                                             batch_fn, 5_000)
        pred = d2l.make_pred(ema_img, path, kind)
        for g, levels in grids.items():
            x = torch.cat([d2l.heun_sample(pred, z_k, levels)
                           for z_k in z.split(1000)])
            fd[g].append(d2l.fid_score(d2l.fd_features(cnn, x), f_test))
            if seed == 0 and g == 'EDM grid':
                models[name], samples[name] = ema_img, x[:10]
    edm, lin = (f'{sum(fd[g]) / len(fd[g]):.2f} ('
                + ' '.join(f'{v:.2f}' for v in fd[g]) + ')' for g in grids)
    print(f'{name:27} {edm:28} {lin}')
```

```{.python .input #design-space-a-recipe-ablation-2}
%%tab jax
batch_fn = lambda key: X[jax.random.randint(key, (128,), 0, len(X))]
z = jax.random.normal(jax.random.key(1), (5000, 28, 28, 1))  # shared noise
four_seeds = ('base: velocity, t uniform', "t at EDM's levels",
              'EDM, clean image')         # to split EDM's gain
models, samples = {}, {}
print(f'{"FD: mean (each seed)":27} {"EDM grid":28} linear grid')
for name, (path, kind, make_net, loss_fn) in recipes.items():
    fd = {g: [] for g in grids}
    for seed in range(4 if name in four_seeds else 2):
        _, ema_img, _ = d2l.train_regression(make_net(seed), loss_fn,
                                             batch_fn, 5_000,
                                             jax.random.key(seed))
        pred = d2l.make_pred(ema_img, path, kind)
        for g, levels in grids.items():
            x = jnp.concatenate([d2l.heun_sample(pred, z[i:i + 1000], levels)
                                 for i in range(0, len(z), 1000)])
            fd[g].append(d2l.fid_score(d2l.fd_features(cnn, x), f_test))
            if seed == 0 and g == 'EDM grid':
                models[name], samples[name] = ema_img, x[:10]
    edm, lin = (f'{sum(fd[g]) / len(fd[g]):.2f} ('
                + ' '.join(f'{v:.2f}' for v in fd[g]) + ')' for g in grids)
    print(f'{name:27} {edm:28} {lin}')
```

在 5,000 次更新时（我们将在 :numref:`sec_diffusion-latent` 用于潜在扩散的 20,000 步预算的四分之一），这张表在训练早期、跨多个种子、在两张采样网格上测量样本质量：

1. **采样网格的敏感性：** 在线性路径上训练的每一个速度模型（包括在 EDM 噪声水平上训练的对照）在线性网格上的 FD 比在 EDM 网格上低 $0.3$–$1.3$，而预条件后的 EDM 模型对网格的选择不敏感。在 EDM 的水平上训练，本身并不使它的网格成为更好的那张。
2. **训练噪声水平的分布：** 把 logit 正态训练时刻的中心放在 $m = 0$（$t = 0.5$），使 FD 变差 $1.1$–$1.3$（在 EDM 网格上；在线性网格上是 $0.5$–$0.75$），相对均匀的 $t$。把 logit 正态的中心移向数据（$m = -0.5$，$t \approx 0.38$），或使用 EDM 的水平（$m = -1.2$，$t \approx 0.23$），就消除这份亏损。
3. **目标与预条件：** 在线性网格上，基线的速度配方、余弦路径上的 $\mathbf{v}$ 预测，以及 EDM，跨种子的 FD 范围互相重叠。

第一个种子在 EDM 网格上的样本，按表的顺序每种配方一行，来自相同的十张噪声图像：

```{.python .input #design-space-a-recipe-ablation-3}
%%tab pytorch
d2l.show_gray(torch.cat(list(samples.values())), len(samples), 10);
```

```{.python .input #design-space-a-recipe-ablation-3}
%%tab jax
d2l.show_gray(jnp.concatenate(list(samples.values())), len(samples), 10);
```

在大多数列里，六种配方都从同一噪声画出同一件服装，差别在细节；只有少数列里一件服装改变了种类。这些配方学到的从噪声到图像的映射几乎相同，正如不同加权下的同一个后验均值所应当的。

逐水平的测试损失定位居中的 logit 正态模型的亏损。这一格在单个噪声水平上评估它和基线，用相同的 2,000 张测试图像和噪声。

```{.python .input #design-space-a-recipe-ablation-4}
%%tab pytorch
x0 = X_test[:2000]
torch.manual_seed(3)
eps = torch.randn_like(x0)
with torch.no_grad():
    for t in (0.01, 0.03, 0.1, 0.5, 0.9, 0.98):
        t = torch.full((len(x0),), t, device=device)
        x, target = linear.sample(x0, t, eps), linear.target(
            'velocity', x0, eps, t)
        loss = [((models[name](x, t) - target) ** 2).flatten(1).sum(1).mean()
                for name in ('base: velocity, t uniform', 't logit-normal')]
        print(f't = {t[0]:.2f}: loss {loss[0]:6.1f} (uniform), '
              f'{loss[1]:6.1f} (logit-normal)')
```

```{.python .input #design-space-a-recipe-ablation-4}
%%tab jax
x0 = X_test[:2000]
eps = jax.random.normal(jax.random.key(3), x0.shape)
for t in (0.01, 0.03, 0.1, 0.5, 0.9, 0.98):
    t = jnp.full((len(x0),), t)
    x, target = linear.sample(x0, t, eps), linear.target(
        'velocity', x0, eps, t)
    loss = [((models[name](x, t) - target) ** 2).reshape(len(x0), -1)
             .sum(1).mean()
             for name in ('base: velocity, t uniform', 't logit-normal')]
    print(f't = {t[0]:.2f}: loss {loss[0]:6.1f} (uniform), '
          f'{loss[1]:6.1f} (logit-normal)')
```

在 $t = \tfrac12$，它的大部分训练时刻落在那里，logit 正态模型略好于基线（损失 127 对 131）；在 $t = 0.01$ 它差得多（大约 670 到 700，对 420 到 440）。它在 $t = 0.03$ 以下抽取的训练时刻不到三千分之一，而均匀时刻在那里抽百分之三，每一个采样器的最后几步都用这些水平来修正细部。Esser 等人为更大图像的潜变量选择了这个中心；按上面的尺度论证，一幅 $28 \times 28$ 的图像在更少的噪声处决定它的结构，而移动后的那一行把训练水平移到那里。

### 选择一个配方（Choosing a Recipe）

对新模型，我们的分析得出三条设计规则：

1. **在一条到达纯噪声（$\alpha_1 = 0$）的路径上选择一个条件良好的目标：** 线性路径上的速度预测、余弦路径上的 $\mathbf{v}$ 预测，以及 EDM 预条件，在 $[0, 1]$ 的两端都保持良好的尺度，而赤裸的噪声预测在高噪声处要除以 $\alpha_t \to 0$ 才能重构 $\hat{\mathbf{x}}_0$。
2. **把训练水平放在空间结构形成的地方：** 对 $28 \times 28$ 的图像，均匀的 $t$ 或向低噪声移动的 logit 正态（$m < 0$）优于以 $t = 0.5$ 为中心的 logit 正态；当图像分辨率增大一个因子 $r$ 时，把对数信噪比向下移动 $\log r^2$（:numref:`subsec_diffusion-design-space-scales`）。
3. **为样本而不是为界选择损失加权：** 加权 $w(\lambda) \equiv 1$ 训练似然界，并把很多力气花在低噪声的细部上。对高对数信噪比打折的加权，例如 $w(\lambda) = e^{-\lambda/2}$（流匹配与 $\mathbf{v}$ 预测），才是实践中给出好的图像样本的那些 :cite:`Kingma.Gao.2023`。在我们的混合上，界的加权甚至没有给小网络它最好的流似然。

本章的默认，线性路径上均匀 $t$ 的速度回归、在线性网格上积分，满足这些准则，而不需要额外的超参数。在 :numref:`sec_diffusion-latent` 里我们考察如何把扩散移进一个学到的潜在空间，以避免把网络求值花在高频像素细节上。

## 小结

把前向加噪链反过来，定义一个潜变量模型，它的负对数似然被 ELBO 所界，那是噪声预测误差的和，权重是每步对数信噪比下降的一半 $\tfrac12(\lambda_{k-1} - \lambda_k)$，连续时间极限是 $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$。更一般地，每一个标准的扩散与流匹配目标都可以在对数信噪比坐标里写成 $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$，其中单调下降的加权 $w(\lambda)$ 对应噪声增广数据上的似然界；特别地，线性路径上的流匹配与余弦路径上的 $\mathbf{v}$ 预测共享 $w(\lambda) \propto e^{-\lambda/2}$。在三模式混合上，一个训练好的网络在连续 ELBO 和概率流常微分方程的变量替换公式下，都在 $0.005$ 奈特以内对齐精确神谕（oracle）的负对数似然，而在容量受限时 $w(\lambda) \equiv 1$ 给出更紧的 ELBO，未加权的噪声回归则给出更好的流似然和更少的游离样本。最后，EDM 预条件把网络输入、跳跃连接和目标在各噪声水平上缩放到单位方差，而因为白噪声对自然图像起着低通滤波器的作用，把图像分辨率增大一个因子 $r$ 就要求把对数信噪比调度向下移动 $2 \log r$。

## 练习

1. [code] **界的权重。** ● 令 $\omega_k$ 为 :eqref:`eq_diffusion-lt-eps` 里的权重。
    1. 计算 $\omega_k$，对 $\nu_k = \beta_k$ 和对 $\nu_k = \tilde\beta_k$，在 VP 链的每一步 $k = 2, \ldots, 1000$，并把两者画在对数轴上。对每种选择，$\sum_k \omega_k$ 中有多大比例落在 $k \le 20$ 的步上？简单损失把多大比例放在那里？
    1. 用精确噪声预测器、$\nu_k = \tilde\beta_k$，以及正文在第 1 步噪声水平上的重构项，在混合上计算链的界 :eqref:`eq_diffusion-elbo-terms`。把它与真实负对数似然、以及正文的连续界比较。按正文的两步例子，你预期哪些步贡献大部分超出，为什么？
    1. 链的界的小批量估计均匀地抽取 $k$。:citet:`Nichol.Dhariwal.2021` 改为抽取 $k$，概率为 $p_k$，正比于 $L_{k-1}$ 的逐样本值的均方根，并把抽到的项除以 $p_k$。为什么这降低估计的方差？这样的采样器在混合上会最常抽取哪些步？
   :exlabel:`ex_design-space-weights-of-the-bound`
1. **隐含的加权。** 使用 :eqref:`eq_diffusion-weighted-loss`。
    1. 证明线性路径上 $t$ 均匀的速度损失有 $w(\lambda) \propto e^{-\lambda/2}$，并且 $\mathbf{v}$ 损失在余弦路径 $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上有同样的加权。
    1. 证明余弦路径上 $t$ 均匀的噪声损失有 $w(\lambda) \propto \operatorname{sech}(\lambda/2)$，并计算 $w$，对噪声损失和 $\mathbf{v}$ 损失，在线性 $\beta$ 的 VP 路径 `vp` 上。
    1. 这些加权里哪些在 $\lambda$ 上单调？VP 路径上的噪声损失相对同一路径上的 $\mathbf{v}$ 损失，下调哪些噪声水平，在它的最后一步相差什么因子？
    1. （代码。）由第一部分，余弦路径上的 $\mathbf{v}$ 损失和线性路径上的速度损失是同一个目标，然而正文的比较用它们训练两个不同的网络。像比较的最后一格那样，在单个噪声水平上评估比较中两个第一种子的模型，用 `make_pred` 把两个输出都转换成同一个 $\lambda$ 上的噪声预测之后。它们在哪些水平上不同？两条路径以不同的尺度把同一个点喂给网络：每条路径的输入在 $t = 1/2$ 有哪个尺度，这个差别如何解释你看到的东西？
   :exlabel:`ex_design-space-implied-weighting`
1. [code] **多维中的似然。** ● 在 $d$ 维里，`pf_nll` 中的精确散度每次求值要做 $d$ 次前向模式导数。把它换成 :numref:`sec_mdl-neural-odes-cnf` 的 Hutchinson 迹估计 $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$，每步一个 Rademacher 向量 $\mathbf{r}$，这只做一次导数 :cite:`Grathwohl.Chen.Bettencourt.ea.2018`。
    1. 证明由此得到的 $\log p$ 的估计是无偏的。一次探测的方差在练习 :exref:`ex_mdl-odes-solvers-hutchinson-variance`（:numref:`sec_mdl-neural-odes-cnf`）的第一部分里导出；在混合上测量估计的逐点标准差，并把它与训练好的网络和精确场之间千分之几奈特的间隙比较。分辨那个间隙，每步需要多少次探测，或需要多少个点？
    1. 把这个估计用到比较的基线模型（线性路径上的速度）的 100 张测试图像上，先给每个像素加上一个灰度级宽度的均匀噪声，$2/255$。以每维比特（bits per dimension）报告结果，$\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$，它计数 8 比特图像的每像素比特。在 256 个灰度级上均匀的密度恰好得分 8 比特；一个能用的模型得分少得多，几比特或更少，而接近或超过 8 的值通常意味着漏了 $\log 127.5$ 或符号错误。15,000 次更新会改变什么？
   :exlabel:`ex_design-space-hutchinson`
1. **分辨率与调度。** 对每像素单位方差的数据，写下 $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$。
    1. 证明把数据乘上常数 $\kappa$，把 $\mathbf{x}_t$ 里信号方差对噪声方差的比乘上 $\kappa^2$，在每一个 $t$。
    1. 把每幅图像上采样到 $28 r \times 28 r$ 像素，办法是在一个 $r \times r$ 块里重复每一个像素，并用同一调度给大图像加噪。证明把带噪图像在块上取平均，给出原图像在比值 $r^2\, \mathrm{SNR}_t$ 处的结果。
    1. 对 $r = 32$，一幅 $896 \times 896$ 的图像，计算 `vp` 的 $r^2\, \mathrm{SNR}_1$，并找出具有同一比值的 $28 \times 28$ 路径的时刻。这个结果对一个用此调度训练、采样器从纯噪声出发的 $896 \times 896$ 模型意味着什么？
    1. $\lambda_t$ 的哪一次移动，让平均后的大图像经过与 $28 \times 28$ 模型相同的比值？把它与 :citet:`Hoogeboom.Heek.Salimans.2023` 的移动比较。
    1. （代码。）用重复像素把 Fashion-MNIST 上采样到 $56 \times 56$，并在其上把比较的基线配方训练两次，一次在线性路径上，一次把 $\lambda_t$ 移动 $-\log 4$，各从两个种子。这次移动是否以超过种子散布的幅度有帮助，正如第四部分让你预期的？
   :exlabel:`ex_design-space-resolution-schedule`
1. **前向后验。** 推导 :eqref:`eq_diffusion-posterior`。
    1. 写下

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       作为 $\mathbf{x}_{k-1}$ 上两个高斯的乘积，把它们的精度相加，并按精度的比例合并它们的均值。
    1. 证明 $\tilde\beta_k \le \beta_k$，仅当 $\sigma_{k-1}^2 = 1$ 时相等。链的哪里 $\tilde\beta_k$ 比 $\beta_k$ 小得多？
    1. 在正文的两步例子里，令数据为 $\mathcal{N}(0, a^2)$。证明使界最小的方差 $\nu_2$ 是 $\mathrm{Var}(x_1 \mid x_2)$，并且它等于 $\tilde\beta_2$（当 $a \to 0$），等于 $\beta_2$（在 $a = 1$），即 :citet:`ho2020denoising` 的两种选择。
   :exlabel:`ex_design-space-forward-posterior`
1. **EDM 的预条件。** ● 令 $\mathbf{x}_0$ 均值为零、每坐标方差为 $\sigma_{\mathrm{data}}^2$，与噪声独立。
    1. 选取 $c_{\mathrm{in}}$，使输入 $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ 具有单位方差，这是 $F$ 的输入。把 $F$ 的训练目标写成 $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$，选取 $c_{\mathrm{skip}}$ 以最小化它的方差，再选取 $c_{\mathrm{out}}$ 使该方差为一。对照 :eqref:`eq_diffusion-edm-precond` 核对结果。对均值不为零的数据，用二阶矩代替方差重复，并证明 $\sigma_{\mathrm{data}}$ 变成均方根。
    1. 证明损失 $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ 就是 $\|F - \textrm{target}\|^2$，并且写成噪声损失时，它是噪声误差乘上 $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$。
    1. 在 $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$ 下，证明 EDM 的加权是 $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$。它的峰在哪里？:citet:`Kingma.Gao.2023` 把它在峰以下的所有 $\lambda$ 上都保持在峰值，从而使之单调。按正文的定理，这个改变把 EDM 的目标变成什么？
   :exlabel:`ex_design-space-edm-preconditioning`

[讨论](https://d2l.discourse.group/t/36891)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.6]{.kicker}

似然、加权与扩散的设计空间<br>**变分界（ELBO） · 对数信噪比加权 w(λ) · 概率流常微分方程似然 · EDM 预条件 · 分辨率缩放**
:::
:::

::: {.slide title="噪声回归与最大似然有什么关系？（How Does Noise Regression Relate to Maximum Likelihood?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 变分界（ELBO）：** Sohl-Dickstein 等人（2015）与 Ho 等人（2020）表明，逆向链是一个潜变量模型，它的负对数似然被加权的噪声预测误差所界。
- **2. 概率流常微分方程似然：** Song 等人（2021）沿确定性常微分方程轨迹积分 $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$，得到精确对数密度 $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$。
- **3. 对数信噪比加权 $w(\lambda)$：** Kingma 与 Gao（2023）证明每一个扩散与流目标都化成 $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$。
:::

::: {.col .fig .big}
@fig:ch17-diff-three-likelihood-views
:::
:::
:::

::: {.slide title="作为潜变量模型的逆向链（ELBO）（The Reverse Chain as a Latent-Variable Model (ELBO)）"}
[负对数似然的变分上界]{.kicker}

::: {.cols .vc}
::: {.col}
$$-\log p_{\boldsymbol\theta}(\mathbf{x}_0) \le \mathbb{E}_{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\!\left[-\log \frac{p_{\boldsymbol\theta}(\mathbf{x}_{0:T})}{q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)}\right] =: L(\mathbf{x}_0)$$

- **精确的 Jensen 间隙：** 界的间隙是 $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$，当逆向链匹配真实的时间反演后验时消失。
- **丢掉模式的惩罚：** 对 $p(\mathbf{x}_0)$ 取平均，$\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$，对任何被丢掉的模式收取重罚。
:::

::: {.col .fig}
@fig:ch17-diff-elbo-jensen
:::
:::
:::

::: {.slide title="把 ELBO 套叠成逐步的 KL 散度（Telescoping the ELBO into Per-Step KL Divergences）"}
[先验项、去噪项与重构项]{.kicker}

::: {.cols .vc}
::: {.col}
$$L(\mathbf{x}_0) = \underbrace{D_{\textrm{KL}}(q_T \| p_T)}_{L_T \text{ (prior)}} + \sum_{k=2}^T \underbrace{\mathbb{E}_q\big[D_{\textrm{KL}}(q_{k-1|k,0} \| p_{\boldsymbol\theta})\big]}_{L_{k-1} \text{ (denoising)}} + \underbrace{\mathbb{E}_q[-\log p_{\boldsymbol\theta}(\mathbf{x}_0|\mathbf{x}_1)]}_{L_0 \text{ (recon)}}$$

- **Bayes 套叠：** 用 Bayes 法则改写 $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$，在 $k = 2, \ldots, T$ 上抵消中间的边缘。
- **可计算的高斯后验：** 条件于两端 $(\mathbf{x}_0, \mathbf{x}_k)$，使 $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ 成为精确的高斯，且 $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$。
:::

::: {.col .fig}
@fig:ch17-diff-elbo-telescoping
:::
:::
:::

::: {.slide title="算例：N(0, 1) 数据上精确的两步 ELBO（Worked Example: Exact Two-Step ELBO on N(0, 1) Data）"}
[逐项手算核对]{.kicker}

考虑 $1\text{D}$ 的标准正态数据 $x_0 \sim \mathcal{N}(0, 1)$，$T = 2$ 的链，且 $\beta_1 = \beta_2 = \frac{1}{2}$（$\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$），最优的后验均值预测器，以及逆向方差 $\nu_k = \beta_k$：

$$\mathbb{E}_{x_0}[L(x_0)] = \underbrace{0.144}_{L_2 \text{ (prior)}} + \underbrace{0.203}_{L_1 \text{ (denoising)}} + \underbrace{1.072}_{L_0 \text{ (reconstruction)}} = \mathbf{1.419\text{ nats}} = \frac{1}{2}\log(2\pi e)$$

- **两步内的精确性：** 即使步很大，$\beta_k = 0.5$，这个和也等于精确微分熵 $\frac{1}{2}\log(2\pi e) \approx 1.419$，即 $\mathcal{N}(0, 1)$ 的。
- **为什么这里 $\nu_2 = \beta_2 = \frac{1}{2}$ 胜过 $\nu_2 = \tilde\beta_2 = \frac{1}{3}$：** 前向后验 $q(x_1 \mid x_2, x_0)$ 知道 $x_0$（因此它的条件方差是 $\tilde\beta_2 = \frac{1}{3}$），而逆向步 $p_{\boldsymbol\theta}(x_1 \mid x_2)$ *不*知道 $x_0$，把 $\nu_2 = \tilde\beta_2$ 会低估真实的逆向方差，并把界抬到 $1.466$ 奈特。
:::

::: {.slide title="从高斯 KL 到对数信噪比加权回归（From Gaussian KL to Log-SNR Weighted Regression）"}
[推导连续时间的 ELBO 积分]{.kicker}

::: {.cols .vc}
::: {.col}
$$L(\mathbf{x}_0) \xrightarrow{T \to \infty} \frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}_{\boldsymbol\epsilon}\big[\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda)\|^2\big]\,d\lambda + L_T + L_0$$

- **ELBO 的权重是对数信噪比下降的一半：** 对 $\nu_k = \tilde\beta_k$，每一步的高斯 KL 权重化成 $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$。
- **连续时间极限（$T \to \infty$，Kingma 等人，2021）：** 对 $\Delta\lambda_k$ 的 Riemann 和收敛到一个与调度无关的积分，加权为平坦的 $w(\lambda) \equiv 1$。
:::

::: {.col .fig}
@fig:ch17-diff-elbo-logsnr-integral
:::
:::
:::

::: {.slide title="查看 VP 链上的离散 ELBO 权重（Inspecting the Discrete ELBO Weights Along the VP Chain）"}
[为什么 DDPM 丢掉了变分权重]{.kicker}

计算离散 ELBO 权重 $\omega_k$，对 $\nu_k = \beta_k$ 与 $\nu_k = \tilde\beta_k$，并与 $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ 并列，在我们的 $T = 1{,}000$ 的 VP 链上，揭示出朝 $k \to 0$ 的极端偏斜：

@!design-space-from-the-bound-to-weighted-regression

- **靠近干净数据的巨大权重尖峰（$k \le 10$）：** 因为 $\sigma_k^2$ 从接近零开始，对数信噪比下降 $\approx 0.78$（$k = 2$），下降 $\approx 0.16$（$k = 10$），而大约是 $0.01$–$0.02$（$k \ge 100$）。
- **为什么 $L_{\textrm{simple}}$ 把所有权重设为 $1$：** 真实的 ELBO 把大约五分之一的权重放在 1,000 步中的前 20 步（$k \le 20$），大约是均匀加权分给它们的份额的十倍，而这些步是察觉不到的低噪声像素扰动；均匀的步加权把容量集中在全局图像结构形成的中间噪声水平上。
:::

::: {.slide title="精确的流似然对照连续 ELBO（Exact Flow Likelihood vs. Continuous ELBO）"}
[对照 2.47 奈特的真值测量学到的密度]{.kicker}

沿概率流常微分方程 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 的任意轨迹，对数密度按瞬时变量替换公式 $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ 演化：

$$\log p_{\boldsymbol\theta}(\mathbf{x}_{t_{\min}}) = \log \mathcal{N}(\mathbf{x}_1; \mathbf{0}, \mathbf{I}) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$$

@!design-space-a-number-for-the-mixture-2

@!design-space-a-number-for-the-mixture-3

::: {.d2l-note}
**离最大似然不到 $0.005$ 奈特：** 用 100 步 RK4 积分 `pf_nll`，并估计分层的连续 ELBO `bound`，证实我们训练的 MLP 在 **$0.002$–$0.005$ 奈特**以内对齐精确的解析混合场。
:::
:::

::: {.slide title="容量瓶颈：ELBO 加权对照简单损失（Capacity Bottleneck: ELBO Weighting vs. Simple Loss）"}
[损失加权何时要紧？]{.kicker}

在容量充裕时（`width = 256`），任何正的加权都到达精确神谕。当容量受限时（`width = 32`），加权决定近似误差去向哪里：

@!design-space-a-number-for-the-mixture-5

- **在 `width = 32` 时，每种加权在自己的目标上获胜：** 均匀的 $\lambda$（`bound`）把 ELBO 降低 $0.01$–$0.02$ 奈特，因为它把超过 $>35\%$ 的训练抽取放在 $\lambda > 2$（几乎干净的数据）。
- **简单损失在流似然和样本上获胜：** 均匀的 $t$（`simple`）把 $90\%$ 的抽取放在噪声输运区间（$\lambda < 2$），给出更好的精确常微分方程似然（`flow - exact`）和更少的游离样本（$1.6\%$ 对 $2.2\%$）。
:::

::: {.slide title="用对数信噪比加权 w(λ) 统一全部目标（Unifying All Objectives via Log-SNR Weighting w(λ)）"}
[典范积分形式（Kingma 与 Gao，2023）]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_w(\boldsymbol\theta) = \frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} w(\lambda)\,\mathbb{E}\big[\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta}(\mathbf{x}_\lambda, \lambda) - \boldsymbol\epsilon\|^2\big]\,d\lambda, \quad w(\lambda) = 2\,c(t)\,p(t)\,\left|\frac{dt}{d\lambda}\right|$$

- **连续 ELBO（$w(\lambda) = 1$）：** 在所有尺度上平坦；在干净数据上训练似然界。
- **流匹配与余弦 $\mathbf{v}$ 预测（$w(\lambda) = e^{-\lambda/2}$）：** 单调下降；等于噪声增广数据上的一个 ELBO。
- **DDPM 简单损失、线性噪声与 EDM：** 钟形的峰，集中在感知上的中等信噪比结构（不是似然界）。
:::

::: {.col .fig}
@fig:ch17-diff-canonical-w-lambda
:::
:::
:::

::: {.slide title="核对流匹配与 v 预测的恒等式（Verifying the Flow-Matching and v-Prediction Identity）"}
[w(λ) 的自动微分检验]{.kicker}

用前向模式自动微分数值计算 $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$，证实线性路径的速度回归与余弦路径的 $\mathbf{v}$ 预测共享完全相同的 $e^{-\lambda/2}$ 加权：

@!design-space-weightings-of-published-objectives

![](../img/mdl-diffusion-weightings.svg){.nostretch width=60%}
:::

::: {.slide title="为什么单调加权是似然界（Why Monotone Weightings Are Likelihood Bounds）"}
[噪声增广数据的解释与时间采样]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶跃函数基：** 阶跃加权 $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ 是被预先腐蚀到对数信噪比水平 $\mu$ 的数据的精确连续 ELBO。
- **单调下降的 $w(\lambda)$ = 界的混合（Kingma 与 Gao，2023）：** 任何 $w'(\lambda) \le 0$ 都分解为 $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$，即噪声增广数据上的 ELBO 的平均。
- **时间采样 $p(t)$ 作为一个乘数：** 抽取 $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ 把 $w(\lambda)$ 乘上 $\lambda$ 中一条钟形曲线，中心在 $\lambda = -2m$（在线性路径上 $\lambda = -2\operatorname{logit} t$）。
:::

::: {.col .fig .big}
@fig:ch17-diff-monotone-bounds
:::
:::
:::

::: {.slide title="EDM 设计空间与网络预条件（The EDM Design Space and Network Preconditioning）"}
[单位方差的输入、跳跃连接与目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\boldsymbol\theta}(\bar{\mathbf{x}}; \bar\sigma) = c_{\mathrm{skip}}(\bar\sigma)\,\bar{\mathbf{x}} + c_{\mathrm{out}}(\bar\sigma)\,F_{\boldsymbol\theta}\big(c_{\mathrm{in}}(\bar\sigma)\,\bar{\mathbf{x}};\; \bar\sigma\big)$$

- **精确的单位方差归一化（Karras 等人，2022）：** 令 $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$，取 $c_{\mathrm{in}} = 1/n$、$c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$、$c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$，就把网络输入和训练目标在 $\bar\sigma \in [0.002, 80]$ 上归一化到单位方差。
- **自适应的目标插值：** 平滑地把 $F_{\boldsymbol\theta}$ 从高噪声处预测干净数据 $\mathbf{x}_0/\sigma_{\mathrm{data}}$ 移到低噪声处预测 $-\boldsymbol\epsilon$。
:::

::: {.col .fig}
@fig:ch17-diff-edm-precond
:::
:::
:::

::: {.slide title="实现 EDM 预条件与对数正态损失（Implementing EDM Preconditioning and Log-Normal Loss）"}
[把任意路径包进单位方差坐标]{.kicker}

在路径坐标 $\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 中，归一化分母 $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$ 即使在 $\alpha_1 = 0$ 时也严格为正：

@-design-space-edm-s-table[1-12]
:::

::: {.slide title="实现 EDM 预条件与对数正态损失（续）（Implementing EDM Preconditioning and Log-Normal Loss (cont.)）"}
[把任意路径包进单位方差坐标]{.kicker}

`edm_loss` 抽取对数正态噪声水平 $\bar\sigma$，并把每个平方误差乘以权重 $1/c_{\mathrm{out}}^2$：

@design-space-edm-s-table[13-]
:::

::: {.slide title="为什么白噪声起着空间低通滤波器的作用（Why White Noise Acts as a Spatial Low-Pass Filter）" layout="tight"}
[自然图像的 Fourier 功率谱]{.kicker}

在正交归一的二维 Fourier 变换（`fft2`）下，各向同性高斯噪声 $\sigma\boldsymbol\epsilon$ 在所有空间频率上具有平坦的期望功率 $\sigma^2$（记为 $k$），而自然图像和服装图像遵循陡峭的幂律衰减：

::: {.cols .vc}
::: {.col}
- **三个数量级的谱衰减：** 在 Fashion-MNIST 上从 $k = 1$ 到 $14$ 周/图像，信号功率下降 $1{,}000\times$。
- **依赖于频率的信噪比截止：**
  - 在 $\sigma = 1.0$ 时，噪声埋掉所有 $k \ge 4$ 周/图像的频率（只留下粗略的全局轮廓）。
  - 在 $\sigma = 0.3$ 时，$k \ge 9$ 周/图像的频率被藏起。
  - 在 $\sigma = 0.1$ 时，信号在全部 $14$ 个频率环上占主导。
:::

::: {.col}
@!design-space-noise-levels-are-scales
:::
:::
:::

::: {.slide title="分辨率缩放与调度终点的泄漏（Resolution Scaling and Schedule Endpoint Leakage）"}
[在更高分辨率上把对数信噪比移动 2 log r]{.kicker}

因为相邻像素强烈相关，把图像分辨率从 $H \times W$ 增到 $(rH) \times (rW)$ 从根本上改变粗空间结构的有效信噪比：

::: {.cols .vc}
::: {.col}
- **分块平均的信噪比提升（$r^2\times$）：** 把一个 $r \times r$ 像素块取平均，保留粗信号，同时把独立的每像素噪声方差除以 $r^2$，把粗的对数信噪比向上移动 $+2\log r$。
- **分辨率调度移动（Hoogeboom 等人，2023）：** 为了让粗结构在同一个时刻 $t$ 形成，把调度向下移动 $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$（例如 $-\log 16 \approx -2.77$，即 $4\times$ 边长）。
- **终点亮度泄漏（Lin 等人，2024）：** 把调度停在 $\lambda_1 = -5$，网格为 $64 \times 64$，留下通道均值 $\mathrm{SNR} = 4096\,e^{-5} \approx 28$，使均值为零的噪声起点无法生成非常暗或非常亮的图像。
:::

::: {.col .fig}
![](../img/mdl-diffusion-schedules.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Fashion-MNIST 上受控的单因素消融（Controlled One-Factor Ablation on Fashion-MNIST）"}
[检验时间分布、目标与网格]{.kicker}

从我们的基线配方出发（线性路径速度，$t \sim U(0, 1)$，64 通道 U-Net，$5{,}000$ 次更新），我们按行每次变动一根设计轴，跨 2–4 个训练种子，并在 EDM（$\rho = 7$）与线性网格上评估 5,000 样本的 Heun FD：

@!design-space-a-recipe-ablation-2
:::

::: {.slide title="诊断 logit 正态的低噪声饥饿（Diagnosing the Logit-Normal Low-Noise Starvation）"}
[为什么居中的 logit 正态时刻伤害 28×28 的服装]{.kicker}

为什么把 logit 正态训练时刻的中心放在 $m = 0$（$t = 0.5$）使 FD 变差 $+0.5$ 到 $+1.3$，而把中心移到 $m = -0.5$（$t \approx 0.38$）或 EDM 的 $m = -1.2$（$t \approx 0.23$）就恢复了最好的质量？

::: {.cols .vc}
::: {.col}
@!design-space-a-recipe-ablation-4

- **饿着细部区间（$t \le 0.03$）：** 标准的 logit 正态（$m = 0, s = 1$）把它的训练抽取中不到 $< 1/3000$ 放在 $t = 0.03$ 以下（$3\%$，均匀的 $t$），把 $t = 0.01$ 处的测试速度损失从 **$430$ 抬到 $690$**。
- **对分辨率的依赖：** 大的 $512^2$ 潜变量模型需要 $m = 0$，因为高分辨率提升粗的信噪比；小的 $28 \times 28$ 图像在更低的噪声处形成结构（$m < 0$）。
:::

::: {.col .fig}
@!design-space-a-recipe-ablation-3
:::
:::
:::

::: {.slide title="选择一个扩散配方：三条设计规则（Choosing a Diffusion Recipe: Three Design Rules）"}
[综合我们的经验与理论发现]{.kicker}

在新的领域或分辨率上配置扩散或流匹配配方时，三条规则支配设计空间：

1. **在一条到达纯噪声（$\alpha_1 = 0$）的路径上选择一个条件良好的目标：** 线性路径上的速度预测、余弦路径上的 $\mathbf{v}$ 预测，以及 EDM 预条件，在端点 $[0, 1]$ 两端都保持良好的尺度，既避免 $\alpha_1 \to 0$ 的除法爆炸，也避免亮度泄漏（$\lambda_1 > -\infty$）。
2. **把训练噪声水平放在空间结构形成的地方：** 小的 $28 \times 28$ 图像需要均匀的 $t$，或向低噪声移动的 logit 正态（$m < 0$）；当边分辨率按 $r$ 缩放时，把对数信噪比调度向下移动 $2\log r$。
3. **为样本而不是为界选择损失加权 $w(\lambda)$：** 平坦的 $w(\lambda) \equiv 1$（`bound`）训练似然界；对高对数信噪比打折的加权，例如 $w(\lambda) = e^{-\lambda/2}$（流匹配或 $\mathbf{v}$ 预测），才是实践中给出好样本的那些（Kingma 与 Gao，2023）。在混合上，界的加权甚至没有给小网络它最好的流似然。
:::

::: {.slide title="概念检查：ELBO 的拆分、加权与分辨率（Concept Check: ELBO Splits, Weightings & Resolution）"}
[检查你的理解]{.kicker}

检验你对扩散似然界和设计空间的掌握：

1. **为什么 $L_0$ 在连续空间里可以为负：** 对二维数据（$d = 2$），在最小噪声比 $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$ 处，不可约的噪声误差是 $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$，重构项 $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$ 是什么？
2. **识别有效的似然界：** 在线性路径上、$t \sim U(0, 1)$ 时，噪声损失有 $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$，而速度损失有 $w(\lambda) \propto e^{-\lambda/2}$。哪一个是噪声增广数据上有效的似然界，为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$（一个微分对数密度项）。加上测得的对数信噪比积分（$\approx +8.75$ 奈特；在这一格实际的 $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$ 处，端项是 $\approx -6.3$ 奈特），总的界是 $\approx \mathbf{+2.47\text{ nats}}$。
2. **速度损失（$w(\lambda) \propto e^{-\lambda/2}$）：** 因为 $e^{-\lambda/2}$ 在 $\lambda$ 上**单调下降**，它是噪声增广数据上阶跃函数 ELBO 的正混合；$\operatorname{sech}^2(\lambda/4)$ 在 $\lambda = 0$ 达到峰。
:::
:::

::: {.slide title="概念检查：ELBO 的拆分、加权与分辨率（续）（Concept Check: ELBO Splits, Weightings & Resolution (cont.)）"}
[检查你的理解]{.kicker}

3. **跨分辨率移动调度：** 若对数信噪比调度 $\lambda_t$ 是为 $28 \times 28$ 图像调的，$\lambda_t$ 对 $56 \times 56$ 图像和 $112 \times 112$ 图像必须移动多少个对数信噪比单位？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 向下移动 $\log(r^2) = 2\log r$：对 $56 \times 56$（$r = 2$），移动 **$-\log 4 \approx -1.39$**；对 $112 \times 112$（$r = 4$），移动 **$-\log 16 \approx -2.77$**。
:::
:::

::: {.slide title="小结：似然、加权与设计空间（Summary: Likelihood, Weighting, and Design Space）"}
[要点]{.kicker}

| 设计轴 | 数学表述 | 关键的理论 / 经验结果 | 实用设计规则 |
| :--- | :--- | :--- | :--- |
| **离散与连续 ELBO** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | 每步权重是 $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$；$w(\lambda) \equiv 1$ | 在二维混合上，离精确负对数似然 $0.005$ 奈特以内为紧 |
| **概率流常微分方程负对数似然** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | 经由 Jacobian 迹的精确对数密度（$\text{RK4}$） | 使用 Hutchinson 迹估计 $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$（在高 $d$ 中） |
| **典范的 $w(\lambda)$ 加权** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | 流匹配与余弦 $\mathbf{v}$ 共享 $w(\lambda) \propto e^{-\lambda/2}$ | 单调下降的 $w(\lambda)$ 有利于感知上的样本 FD |
| **EDM 预条件** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | 把输入和目标方差归一化到 $1$（在 $\bar\sigma$ 上） | 测量数据集均方根 $\sigma_{\mathrm{data}}$（Fashion-MNIST 上为 $0.83$） |
| **分辨率调度移动** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | $r \times r$ 池化把粗信噪比提升 $r^2$ | 分辨率增大时把训练噪声水平移高 |
:::
