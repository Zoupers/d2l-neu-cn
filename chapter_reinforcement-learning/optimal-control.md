# 最优控制、LQR 与模型预测控制（Optimal Control, LQR, and Model Predictive Control）
:label:`sec_optimal_control`

动态规划（dynamic programming）（:numref:`sec_valueiter`）解开湿滑的湖，靠的是扫过一张十六个状态价值的表，直到 Bellman 最优性方程在每一格都成立；此后从 Q 学习（Q-learning）到行为克隆（behavior cloning）的每一种方法，都为每个状态保留表中的一行。当状态（state）是位置、角度与速度组成的连续向量 $\mathbf{x}_t \in \mathbb{R}^d$，如 :numref:`sec_mdp` 中的那辆车，而动作（action）是经由已知动力学（dynamics） $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 起作用的连续控制 $\mathbf{u}_t \in \mathbb{R}^m$ 时，会发生什么？网格无法扩展：把 $d$ 个坐标各自划分成 $100$ 个箱，就产生 $100^d$ 个格子，这就是 Bellman 的*维数灾难*（curse of dimensionality） :cite:`BellmanDPBook`。

控制论（control theory）在深度强化学习（deep reinforcement learning）之前很久，就在连续的状态与动作空间里解决了这个问题，起点是 :citet:`Kalman.1960` 的一条代数观察。当转移（transition）动力学对状态与控制都是线性的，而一步代价（cost）对二者都是二次（quadratic）的时候，Bellman 的反向动态规划在每一步都保持价值函数（value function）的二次形式。精确的价值函数 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ 不再是一张 $100^d$ 个条目的表，而是由对称（symmetric）的 $d \times d$ 矩阵 $\mathbf{P}_t$ 参数化，独立的数只有 $d(d+1)/2$ 个。Bellman 备份（Bellman backup）归结为 *Riccati 递推*（Riccati recursion），最优策略（policy）则是线性的状态反馈（state feedback）律 $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$：*线性二次调节器*（Linear-Quadratic Regulator, LQR） :cite:`Kalman.1960,Anderson.Moore.2007`。

大多数物理系统是非线性的，执行器（actuator）也会饱和（saturation）。两个想法把 LQR 推广到非线性连续控制，并构成现代轨迹优化（trajectory optimization）与机器人学（robotics）的骨干 :cite:`Tedrake.2023,Bertsekas.2025`。第一，*迭代 LQR*（iLQR） :cite:`Li.Todorov.2004` 反复线性化（linearize）非线性动力学，并在一条候选轨迹（trajectory）附近把代价二次化，在反向传递（backward pass）中解一个时变的 LQR 问题，再在前向传递（forward pass）中改进这条轨迹。第二，*模型预测控制*（MPC） :cite:`Rawlings.Mayne.Diehl.2017` 把有限视界（horizon）的轨迹优化变成一条闭环（closed-loop）策略：在每一步 $t$，它从当前测得的状态 $\mathbf{x}_t$ 出发，在一段滚动的前瞻视界（receding lookahead horizon）上重新求解控制问题，只施加第一个控制 $\mathbf{u}_{t|t}^*$，并在第 $t+1$ 步重新规划。本节展开 LQR、iLQR 与滚动视界的模型预测控制，说明局部线性反馈在何处已经够用，何处需要非线性的能量泵送（energy pumping），以及模型预测控制如何为 :numref:`sec_model_based` 中用学到的神经动力学所做的规划（planning）做好准备。

```{.python .input #optimal-control-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #optimal-control-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 线性二次调节（Linear-Quadratic Regulation）

### 状态空间动力学与二次代价（State-Space Dynamics and Quadratic Costs）

在控制的记号里，连续状态写成 $\mathbf{x}_t \in \mathbb{R}^d$，动作（或控制输入（control input））写成 $\mathbf{u}_t \in \mathbb{R}^m$。强化学习最大化奖励（reward） $r(\mathbf{x}_t, \mathbf{u}_t)$，最优控制则最小化阶段代价（stage cost） $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$。离散时间的线性系统按如下方式演化

$$\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t,$$
:eqlabel:`eq_lqr_dynamics`

其中 $\mathbf{A} \in \mathbb{R}^{d \times d}$ 是状态转移矩阵，$\mathbf{B} \in \mathbb{R}^{d \times m}$ 是控制输入矩阵（:numref:`sec_mdl-odes-solvers` 中线性常微分方程的离散时间对应物）。目标状态是原点 $\mathbf{x} = \mathbf{0}$。在 $H$ 步的有限视界上，我们最小化总的二次代价

$$J(\mathbf{x}_0, \mathbf{u}_{0:H-1}) = \sum_{t=0}^{H-1} \big(\mathbf{x}_t^\top \mathbf{Q}\mathbf{x}_t + \mathbf{u}_t^\top \mathbf{R}\mathbf{u}_t\big) + \mathbf{x}_H^\top \mathbf{Q}_H \mathbf{x}_H,$$
:eqlabel:`eq_lqr_cost`

其中 $\mathbf{Q} \succeq \mathbf{0}$ 与 $\mathbf{Q}_H \succeq \mathbf{0}$ 是对称半正定（positive semidefinite）的 $d \times d$ 状态代价矩阵，$\mathbf{R} \succ \mathbf{0}$ 是对称正定（positive definite）的 $m \times m$ 控制代价矩阵。要求 $\mathbf{R} \succ \mathbf{0}$，是为了让大的控制作用（control effort）总带有正的惩罚，从而使对 $\mathbf{u}_t$ 的一步最小化有唯一的有限解。

### 精确的连续动态规划与 Riccati 递推（Exact Continuous Dynamic Programming and the Riccati Recursion）

令 $V_t(\mathbf{x})$ 为第 $t \in \{0, \ldots, H\}$ 步、从状态 $\mathbf{x}$ 出发的最优待走代价（cost-to-go）。在终端步 $t = H$，不再有控制，$V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$，其中 $\mathbf{P}_H = \mathbf{Q}_H$。从 $t+1$ 反向走到 $t$，Bellman 最优性方程的有限视界形式（:numref:`sec_valueiter`）写成

$$V_t(\mathbf{x}) = \min_{\mathbf{u} \in \mathbb{R}^m} \Big\{ \mathbf{x}^\top \mathbf{Q}\mathbf{x} + \mathbf{u}^\top \mathbf{R}\mathbf{u} + V_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}) \Big\}.$$
:eqlabel:`eq_lqr_bellman`

用反向归纳（backward induction）假设 $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$，其中 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 是对称半正定矩阵。代入 $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$，括号中的动作价值（action-value）函数 $Q_t(\mathbf{x}, \mathbf{u})$ 就展开成 $\mathbf{u}$ 的严格凸（convex）二次函数：

$$
\begin{aligned}
Q_t(\mathbf{x}, \mathbf{u}) &= \mathbf{x}^\top(\mathbf{Q} + \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{A})\mathbf{x} + 2\mathbf{u}^\top \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}\mathbf{x} \\
&\quad + \mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})\mathbf{u}.
\end{aligned}
$$

把关于 $\mathbf{u}$ 的梯度设为零，

$$\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0},$$

就得到唯一最优控制的闭式（closed form）：

$$\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t, \qquad \mathbf{K}_t = (\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})^{-1} \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}.$$
:eqlabel:`eq_lqr_gain`

把 $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ 代回 $Q_t(\mathbf{x}, \mathbf{u})$，可以确认 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ 仍然纯粹是二次的，其中 $\mathbf{P}_t$ 服从反向的*离散时间 Riccati 递推*：

$$
\begin{aligned}
\mathbf{P}_t &= \mathbf{Q} + \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{A} \\
&\quad - \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{B}(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})^{-1}\mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}.
\end{aligned}
$$
:eqlabel:`eq_riccati_recursion`

这条递推从 $\mathbf{P}_H = \mathbf{Q}_H$ 起反向跑一遍，这样做并不需要状态。运行这个系统于是很便宜：每一步控制器（controller）测量 $\mathbf{x}_t$，再乘上一个存好的增益（gain），如 :numref:`fig_rl_lqr_loop` 所示。

![闭环中的 LQR。控制器把测得的状态 $\mathbf{x}_t$ 乘以增益 $-\mathbf{K}_t$，系统（控制术语里的*被控对象*（plant））以下一状态作出响应，该状态随即被测量。全部增益都在回路开始之前，由反向 Riccati 递推算好。](../img/mdl-rl-lqr-loop.svg)
:label:`fig_rl_lqr_loop`

:eqref:`eq_lqr_gain` 与 :eqref:`eq_riccati_recursion` 有三条性质值得强调：

1. **没有维数灾难：** 每一次 Bellman 备份，都把在无限动作空间 $\mathbb{R}^m$ 与全部状态 $\mathbb{R}^d$ 上的最小化，换成对 $\mathbf{P}_{t+1}$ 的 $O(d^3 + m^3)$ 次矩阵运算。
2. **线性反馈增益：** 最优策略 $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ 对状态是线性的，增益矩阵 $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ 只依赖于 $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$，而不依赖于初始状态 $\mathbf{x}_0$。
3. **确定性等价（certainty equivalence）：** 即便给转移加上零均值（zero-mean）、协方差（covariance）为 $\boldsymbol{\Sigma}$ 的独立噪声 $\mathbf{w}_t$（$\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$），交叉项 $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ 也会消失，只给价值函数加上常数 $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$，最优反馈矩阵 $\mathbf{K}_t$ 保持不变（练习 :exref:`ex_optimal-control-certainty-equivalence`）。

当视界 $H \to \infty$（在标准的能控性（controllability）与能观性（observability）条件下），$\mathbf{P}_t$ 收敛到*离散代数 Riccati 方程*（Discrete Algebraic Riccati Equation, DARE）的一个定常解 $\mathbf{P}_\infty$，时不变（time-invariant）控制器 $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ 镇定闭环动力学 $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$，使得 $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 的每一个特征值（eigenvalue）都严格落在单位圆内部，$\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$。

### 双积分器（The Double Integrator）

我们在 :numref:`sec_mdp` 状态增广例子里的那辆车上测试 `riccati_lqr`：一个单位质量沿直线移动，状态 $\mathbf{x}_t = (p_t, v_t)^\top$（位置与速度），控制 $u_t$（加速度），时间步 $\Delta t = 0.1$。由牛顿定律，$p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$，且 $v_{t+1} = v_t + u_t \Delta t$。我们用 $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ 惩罚位置与速度的偏差，并在 $\mathbf{R} = [r_u]$ 中扫描控制代价权重 $r_u \in \{0.01, 0.10, 1.00\}$：

```{.python .input #optimal-control-riccati-lqr}
%%tab pytorch, jax
def riccati_lqr(A, B, Q, R, H=100):
    """Backward Riccati recursion for horizon H; returns (Ps, Ks) from t=0..H."""
    P = Q.copy()
    Ps, Ks = [P], []
    for _ in range(H):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P = Q + A.T @ P @ (A - B @ K)
        Ks.append(K)
        Ps.append(P)
    return Ps[::-1], Ks[::-1]

dt = 0.1
A_di = np.array([[1.0, dt], [0.0, 1.0]])
B_di = np.array([[0.5 * dt**2], [dt]])
Q_di = np.diag([1.0, 0.1])

for ru in (0.01, 0.10, 1.00):
    Ps, Ks = riccati_lqr(A_di, B_di, Q_di, np.array([[ru]]), H=100)
    K_inf, P_inf = Ks[0][0], Ps[0]
    rho = np.abs(np.linalg.eigvals(A_di - B_di @ Ks[0])).max()
    print(f'R={ru:4.2f}  K_inf=[{K_inf[0]:5.3f}, {K_inf[1]:5.3f}]  '
          f'P_00={P_inf[0, 0]:5.2f}  rho(A - B K)={rho:.3f}')
```

我们也可以画出从 $\mathbf{x}_0 = (1, 0)^\top$ 出发、在三种控制代价惩罚下的闭环位置轨迹 $p_t$：

```{.python .input #optimal-control-riccati-plot}
%%tab pytorch, jax
trajs, steps_di = [], np.arange(51) * dt
for ru in (0.01, 0.10, 1.00):
    _, Ks = riccati_lqr(A_di, B_di, Q_di, np.array([[ru]]), H=100)
    x, xs_di = np.array([1.0, 0.0]), [1.0]
    for _ in range(50):
        x = (A_di - B_di @ Ks[0]) @ x
        xs_di.append(x[0])
    trajs.append(xs_di)
d2l.plot(steps_di, trajs, 'time (s)', 'position $p_t$',
         legend=['R = 0.01', 'R = 0.10', 'R = 1.00'], figsize=(5, 3))
```

看平稳反馈律 $u_t^* = -k_p p_t - k_v v_t$ 的两个分量：动态规划自动导出了一个*比例–微分*（proportional-derivative, PD）控制器，用增益 $k_p$ 推回位置误差 $p_t$，并用增益 $k_v$ 阻尼速度 $v_t$。当控制代价便宜（$R = 0.01$）时，LQR 选择激进的增益 $\mathbf{K}_\infty = [7.613, 4.585]$，以每步 $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ 的速率收缩状态范数（norm）；当控制代价昂贵（$R = 1.00$）时，它使用温和的加速度 $\mathbf{K}_\infty = [0.930, 1.395]$，收缩率为 $\rho = 0.930$，累计代价 $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ 更高（$P_{00} = 15.00$，对比 $6.02$）。

## 在平衡点附近线性化一个非线性系统（Linearizing a Nonlinear System Around an Equilibrium）

### `Pendulum-v1` 的解析线性化（Analytical Linearization of `Pendulum-v1`）

现在考虑一个将伴随我们走完本章其余部分以及 :numref:`chap_deep_rl` 的物理基准（benchmark）：倒立摆（inverted pendulum）（`Pendulum-v1`）。一根质量 $m = 1$、长度 $l = 1$ 的刚性杆，在重力 $g = 10$ 下以一端为枢轴，并由有界的电机力矩（torque） $u_t \in [-2, 2]$ 驱动。它的连续状态是 $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$，其中 $\vartheta_t$ 是从竖直向上的铅垂方向量起的角度（$\vartheta = 0$ 为倒立，$\vartheta = \pi$ 为竖直下垂），$\dot\vartheta_t \in [-8, 8]$ 是角速度（angular velocity）。因为在水平位置（$\vartheta = \pi/2$）重力力矩的峰值是 $mgl/2 = 5 > 2$，电机是*欠驱动*（underactuated）的：它不能一次推动就把杆从底部直接举到顶部。在仿真器（simulator）的一步 $\Delta t = 0.05\text{ s}$ 上，半隐式 Euler（semi-implicit Euler）转移 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ 为

$$
\begin{aligned}
\dot\vartheta_{t+1} &= \dot\vartheta_t + \Big(\frac{3g}{2l}\sin\vartheta_t + \frac{3}{ml^2}u_t\Big)\Delta t, \\
\vartheta_{t+1} &= \vartheta_t + \dot\vartheta_{t+1}\Delta t,
\end{aligned}
$$
:eqlabel:`eq_pendulum_discrete`

角速度被截断到 $[-8, 8]$。每一步承担二次阶段代价 $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$（$\vartheta_t$ 卷绕（wrap）到 $[-\pi, \pi]$，对应于 $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ 与 $\mathbf{R} = [[0.001]]$），或者等价地给出奖励 $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$。标准基准回合（episode）跑 $200$ 步（$10\text{ s}$）：不加控制的摆得分大约在 $-1{,}200$ 到 $-1{,}500$，而把杆摆起（swing-up）并平衡在倒立位置的控制器，在基准的随机初始状态上平均大约 $-200$ 或更好。这里我们直接用已知的运动方程 :eqref:`eq_pendulum_discrete` 来规划；:numref:`sec_deeprl`、:numref:`sec_sac` 与 :numref:`sec_model_based` 会回到这同一个摆的基准，那时智能体（agent）必须在不知道物理的情况下行动，或学习一个动力学模型。

零力矩 $u^* = 0$ 的倒立姿态 $\mathbf{x}^* = (0, 0)^\top$ 是一个不动点（fixed point），$f(\mathbf{x}^*, u^*) = \mathbf{x}^*$。在任一参考对 $(\bar{\mathbf{x}}, \bar{u})$ 附近，一阶泰勒展开（Taylor expansion）用偏差 $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ 与 $\delta u_t = u_t - \bar{u}$ 上的局部线性模型，来近似这个非线性转移：

$$
\begin{aligned}
f(\mathbf{x}_t, u_t) - f(\bar{\mathbf{x}}, \bar{u}) &\approx \mathbf{A}(\bar{\mathbf{x}}, \bar{u})\,\delta\mathbf{x}_t + \mathbf{B}(\bar{\mathbf{x}}, \bar{u})\,\delta u_t, \\
\mathbf{A} &= \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}, \bar{u}), \qquad \mathbf{B} = \frac{\partial f}{\partial u}(\bar{\mathbf{x}}, \bar{u}).
\end{aligned}
$$
:eqlabel:`eq_local_linearization`

对 $(\vartheta_t, \dot\vartheta_t)$ 与 $u_t$ 求导 :eqref:`eq_pendulum_discrete`，得到 $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ 与 $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$：

```{.python .input #optimal-control-upright-lqr}
%%tab pytorch, jax
def pendulum_jacobians(th, dt=0.05, g=10.0):
    """Exact Jacobians (A, B) of Pendulum-v1 at angle th."""
    dthdot_dth = 1.5 * g * np.cos(th) * dt
    dthdot_du = 3.0 * dt
    A = np.array([[1.0 + dthdot_dth * dt, dt], [dthdot_dth, 1.0]])
    B = np.array([[dthdot_du * dt], [dthdot_du]])
    return A, B

A_p, B_p = pendulum_jacobians(0.0)
Q_p, R_p = np.diag([1.0, 0.1]), np.array([[0.001]])
Ps_p, Ks_p = riccati_lqr(A_p, B_p, Q_p, R_p, H=200)
K_lqr = Ks_p[0][0]
eigs_open = np.linalg.eigvals(A_p).real
eigs_closed = np.linalg.eigvals(A_p - B_p @ Ks_p[0]).real
print(f'A at upright:\n{A_p}')
print(f'open-loop eigenvalues:   {eigs_open[0]:.4f}, {eigs_open[1]:.4f}')
print(f'LQR gain K_inf:          [{K_lqr[0]:.3f}, {K_lqr[1]:.3f}]')
print(f'closed-loop eigenvalues: {eigs_closed[0]:.4f}, {eigs_closed[1]:.4f}')
```

在倒立不动点，开环（open-loop）雅可比矩阵（Jacobian） $\mathbf{A}$ 有一个不稳定特征值 $\lambda_1 = 1.2133 > 1$：任何小的倾斜都以每步超过 $21\%$ 的速度按指数增长，如 :numref:`sec_mdl-odes-solvers` 的相图（phase portrait）所示。用 `Pendulum-v1` 的代价矩阵 $\mathbf{Q} = \textrm{diag}(1, 0.1)$ 与 $\mathbf{R} = [[0.001]]$ 求解 Riccati 递推，得到反馈增益 $\mathbf{K}_\infty = [19.693, 5.263]$，它把两个闭环特征值都拉进单位圆（$\lambda_1 = 0.8537, \lambda_2 = 0.2467$）。

### 力矩饱和与吸引域（Torque Saturation and the Basin of Attraction）

这台线性控制器在电机力矩被截断到 $[-2, 2]$ 时，能在离顶部多远处接住这只摆？把摆往下拉的重力力矩是 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$，而电机至多提供 $|u| = 2$。一旦 $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$（$23.6^\circ$），重力就超过电机的峰值保持力矩。我们在完整的非线性摆上，从静止的五个初始角 $\vartheta_0$ 测试经截断的 LQR 策略 $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$：

```{.python .input #optimal-control-lqr-basin}
%%tab pytorch, jax
def wrap(th):
    return ((th + np.pi) % (2 * np.pi)) - np.pi

def pendulum_step(x, u, dt=0.05, g=10.0):
    """One step of nonlinear Pendulum-v1 dynamics in (theta, thetadot)."""
    th, thdot = x
    u_c = float(np.clip(u, -2.0, 2.0))
    newthdot = float(np.clip(thdot + (1.5 * g * np.sin(th) + 3.0 * u_c) * dt,
                             -8.0, 8.0))
    newth = th + newthdot * dt
    cost = wrap(th)**2 + 0.1 * thdot**2 + 0.001 * u_c**2
    return np.array([newth, newthdot]), cost

for th0 in (0.20, 0.40, 0.50, 0.60, np.pi):
    x, total_cost = np.array([th0, 0.0]), 0.0
    for _ in range(200):
        u = -(K_lqr[0] * wrap(x[0]) + K_lqr[1] * x[1])
        x, c = pendulum_step(x, u)
        total_cost += c
    print(f'th0={th0:4.2f} rad: 200-step return={-total_cost:8.2f}, '
          f'final theta={wrap(x[0]):+6.3f} rad')
```

在静态保持阈值之内（$\vartheta_0 = 0.20$ 与 $0.40\text{ rad}$），线性 LQR 把摆直接驱动到倒立位置（$\vartheta_{200} = 0.000$），代价接近于零（回报（return） $-0.32$ 与 $-2.97$）。刚过这个阈值（$\vartheta_0 = 0.50\text{ rad}$），满幅的负力矩 $u = -2$ 也不能止住下落，200 步之后杆仍在穿过底部摆动（回报 $-770.94$）。过了阈值，结果不再对 $\vartheta_0$ 单调。从 $0.60\text{ rad}$ 出发，杆同样会落下，但再多摆几次之后，它碰巧上升得足够慢，经截断的控制器能够接住它（回报 $-546.37$）。这是运气，不是控制。从底部（$\vartheta_0 = \pi$）出发，线性控制器得到 $-1471.86$，并且永远到不了顶部。因为电机是欠驱动的（$u_{\max} = 2 < 5$），从 $\vartheta_0 = \pi$ 摆起需要*能量泵送*：朝一个方向推，当摆穿过底部荡回来时反转力矩，以积累动能与势能，并且只有当杆爬进顶部的捕获盆地（catch basin）之后，才切换到倒立镇定。

## 经由迭代 LQR 的非线性轨迹优化（Nonlinear Trajectory Optimization via Iterative LQR）

### 沿一条轨迹线性化（Linearizing Along a Trajectory）

在 $(\mathbf{0}, 0)$ 处的一次线性化，对从 $\vartheta_0 = \pi$ 摆动时 sin$(\vartheta)$ 的非线性曲率一无所知。*迭代线性二次调节*（Iterative Linear-Quadratic Regulation, iLQR） :cite:`Li.Todorov.2004` 是微分动态规划（Differential Dynamic Programming） :cite:`Mayne.1966` 的一个 Gauss–Newton 变体，它改为在整条标称轨迹（nominal trajectory）附近线性化。

为了光滑地强制力矩界 $u_t \in [-2, 2]$，而不留下硬截断的折点，我们经由无约束的控制变量 $v_t \in \mathbb{R}$ 把控制参数化为 $u_t = 2\tanh(v_t)$。给定任意标称控制序列 $\bar{v}_{0:H-1}$，以及它在真实非线性动力学 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ 下的前向展开（rollout） $\bar{\mathbf{x}}_{0:H}$（不含速度截断，下面的摆起也到不了那里），iLQR 的每一次迭代做两遍：

1. **沿 $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$ 的反向 Riccati 传递：** 在每一步 $t = H-1, \ldots, 0$，计算局部雅可比矩阵 $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ 与 $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$，并由阶段代价的梯度 $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$、海森矩阵（Hessian） $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$，以及下一步的价值梯度 $\mathbf{v}_{\mathbf{x},t+1}$ 与海森矩阵 $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$，构造动作价值扰动 $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ 的二阶泰勒近似：

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   其中 $\mu > 0$ 是 Levenberg–Marquardt 阻尼项。对 $\delta v_t$ 最小化，得到一个开环前馈（feedforward）步 $k_t = -q_{v,t}/q_{vv,t}$，以及一个局部线性反馈增益 $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$。
2. **带回溯线搜索（backtracking line search）的前向展开：** 因为线性模型只在 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 附近准确，我们用步长（step size） $\alpha \in \{1, 1/2, 1/4, \ldots\}$ 展开*真实的非线性动力学*，

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   并接受第一个降低真实非线性轨迹代价的 $\alpha$。

轨迹代价的一处设计值得说明。要从 $\vartheta_0 = \pi$ 泵送能量，摆必须先摆到另一侧的 $\vartheta > \pi$，再甩回 $\vartheta = 0$。如果在每一个较早的步 $t$ 上都放上很重的二次惩罚 $\vartheta_t^2$，局部梯度法会拒绝离开 $0$ 向外摆，因为回摆期间 $\vartheta_t^2$ 在增大。在摆动阶段把状态代价加权得很轻（$t < H - 20$ 时 $q_{\textrm{run}} = 0.02$），在最后的捕获窗口加重（$t \geq H - 20$ 时 $q_T = 100$），iLQR 就能用前面的步泵送能量，用最后的步把杆锁定在 $(\vartheta, \dot\vartheta) = (0, 0)$：

```{.python .input #optimal-control-ilqr-swingup}
%%tab pytorch, jax
def step_tanh(x, v, dt=0.05, g=10.0):
    """Nonlinear step and analytical Jacobians (A_t, B_t) for u = 2 tanh(v)."""
    th, thdot = x[0], x[1]
    th_v = np.tanh(v)
    u = 2.0 * th_v
    du_dv = 2.0 * (1.0 - th_v**2)
    newthdot = thdot + (1.5 * g * np.sin(th) + 3.0 * u) * dt
    newth = th + newthdot * dt
    dthdot_dth = 1.5 * g * np.cos(th) * dt
    dthdot_dv = 3.0 * dt * du_dv
    A = np.array([[1.0 + dthdot_dth * dt, dt], [dthdot_dth, 1.0]])
    B = np.array([[dthdot_dv * dt], [dthdot_dv]])
    return np.array([newth, newthdot]), A, B, u

def ilqr_swingup(x0, H=80, iters=35, q_run=0.02, r_v=0.02, q_T=100.0,
                 vs_init=None):
    """iLQR trajectory optimization from x0 over horizon H."""
    vs = (np.array(vs_init, dtype=float) if vs_init is not None
          else np.array([0.2 if t < 15 else 0.0 for t in range(H)]))
    Q_base = np.diag([1.0, 0.1])
    for _ in range(iters):
        xs, As, Bs, us, cost = [np.array(x0, dtype=float)], [], [], [], 0.0
        for t in range(H):
            x_next, A, B, u = step_tanh(xs[-1], vs[t])
            As.append(A); Bs.append(B); us.append(u)
            w = q_T if t >= H - 20 else q_run
            cost += w * (xs[-1] @ Q_base @ xs[-1]) + r_v * vs[t]**2
            xs.append(x_next)
        cost += q_T * (xs[-1] @ Q_base @ xs[-1])

        Vx = 2.0 * q_T * (Q_base @ xs[-1])
        Vxx = 2.0 * q_T * Q_base
        ks, Ks = np.zeros(H), np.zeros((H, 2))
        for t in range(H - 1, -1, -1):
            w = q_T if t >= H - 20 else q_run
            A, B = As[t], Bs[t]
            Qx = 2.0 * w * (Q_base @ xs[t]) + A.T @ Vx
            Qv = 2.0 * r_v * vs[t] + (B.T @ Vx).item()
            Qxx = 2.0 * w * Q_base + A.T @ Vxx @ A
            Qvv = 2.0 * r_v + 1e-2 + (B.T @ Vxx @ B).item()
            Qvx = (B.T @ Vxx @ A).ravel()
            ks[t], Ks[t] = -Qv / Qvv, -Qvx / Qvv
            Vx = Qx + Qvx * ks[t]
            Vxx = Qxx + np.outer(Qvx, Ks[t])

        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            x_new, vs_new, c_new = np.array(x0, dtype=float), np.zeros(H), 0.0
            for t in range(H):
                v_t = vs[t] + alpha * ks[t] + Ks[t] @ (x_new - xs[t])
                vs_new[t] = v_t
                w = q_T if t >= H - 20 else q_run
                c_new += w * (x_new @ Q_base @ x_new) + r_v * v_t**2
                x_new, _, _, _ = step_tanh(x_new, v_t)
            c_new += q_T * (x_new @ Q_base @ x_new)
            if c_new < cost:
                vs = vs_new
                break
    return np.array(xs), np.array(us), vs, Ks, cost

xs_nom, us_nom, vs_nom, Ks_nom, _ = ilqr_swingup([np.pi, 0.0], H=80, iters=35)
for t in range(0, 81, 10):
    u_t = us_nom[t] if t < 80 else 0.0
    print(f't={t:2d}  theta={xs_nom[t, 0]:7.4f}  '
          f'thetadot={xs_nom[t, 1]:7.4f}  u={u_t:+6.3f}')
d2l.plot(np.arange(80) * 0.05, [xs_nom[:-1, 0], xs_nom[:-1, 1], us_nom],
         'time (s)', 'angle / velocity / torque',
         legend=[r'angle $\vartheta_t$', r'velocity $\dot{\vartheta}_t$',
                 r'torque $u_t$'], figsize=(5.5, 3.2))
```

看 iLQR 从底部 $(\pi, 0)$ 出发、在 35 次迭代中发现的轨迹：

- **第 0 到 10 步（最初的回摆）：** 它向左推（$u_0 = -1.782$），到达 $\vartheta_{10} = 2.652\text{ rad}$。
- **第 10 到 30 步（能量泵送）：** 它反转力矩（$u_{10} = +0.965 \to u_{20} = +1.681$），把摆穿过底部驱到另一侧的 $\vartheta_{30} = 4.038\text{ rad}$，以储存重力势能。
- **第 30 到 60 步（甩起并接住）：** 它再次反转力矩（$u_{30} = -1.807 \to u_{40} = -1.832$），以高达 $5.7\text{ rad/s}$ 穿过底部，在爬过水平位置（$\vartheta_{40} = 1.567\text{ rad}$）时仍以 $\dot\vartheta_{40} = -4.440\text{ rad/s}$ 运动，进入倒立捕获盆地（$\vartheta_{50} = 0.375\text{ rad}$），并平滑地制动，停在顶部（$\vartheta_{60} = 0.0009\text{ rad}$，$\vartheta_{80} = 0.0001\text{ rad}$，$u_{80} = 0.000$）。

这个计划是一个局部最优（local optimum），我们不应把它误认为最好的摆起。每一次 iLQR 迭代改进的是它被给予的那条轨迹，因此结果依赖于初始控制序列。`ilqr_swingup` 从前 15 步的一次小推动（$\bar{v}_t = 0.2$）出发，其后为零，并且阻尼 $\mu$ 固定。这次推动是要紧的：从 $\bar{v} = 0$ 出发，同样的 35 次迭代并不能把杆带到顶部静止。对初始猜测的依赖会在下面再次出现，它决定控制器能否从一次冲击（knock）中恢复。

## 滚动视界模型预测控制（Receding-Horizon Model Predictive Control）

### 开环计划、局部反馈管与在线重规划（Open-Loop Plans, Local Feedback Tubes, and Online Re-Planning）

一条最优轨迹 $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ 还不是一个鲁棒（robust）控制器。我们可以用三种方式执行这个计划：

1. **开环执行：** 施加预先算好的序列 $\bar{u}_t$，无视实际状态 $\mathbf{x}_t$。因为倒立姿态是一个不稳定鞍点（saddle），即便很小的扰动（disturbance）或数值漂移也会把轨迹推离预定路线。
2. **时变 LQR（time-varying LQR, TV-LQR）跟踪：** 使用 iLQR 最后一次反向传递中算得的局部反馈矩阵 $\mathbf{K}_t$，施加 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$。这以零在线规划代价，用一条局部线性反馈管（feedback tube）包住标称轨迹，但如果一次强冲击把 $\mathbf{x}_t$ 推出管子、进入需要一次新的摆起泵送的区域，它就会失败。
3. **滚动视界模型预测控制（MPC）：** 在每一个时刻 $t$，观测真实状态 $\mathbf{x}_t$，从 $\mathbf{x}_t$ 出发在一个前瞻窗口上重新求解有限视界控制问题（把上一步的计划前移一步来热启动（warm start）），*只施加第一个控制* $u_{t|t}^*$，并在 $t+1$ 重复 :cite:`Rawlings.Mayne.Diehl.2017`。

我们的 `mpc_action` 定下第三种方案的两个细节。第一是窗口的长度。前移后的计划比它之前的计划短一步，因此窗口从标称计划的 80 步开始，并随之缩短。一旦剩下 `H_min` $= 25$ 步，计划就用零填充，窗口以这个长度滚动。第二个细节是热启动失败时怎么办。因为 iLQR 是局部方法，热启动的计划会留在旧轨迹附近，即便那条轨迹已经不再通向顶部。如果重新优化后的计划终点离倒立位置超过 $0.2\text{ rad}$，`mpc_action` 就丢弃它，并在 `H_mpc` $= 60$ 步（$3\text{ s}$）上、从 `ilqr_swingup` 默认使用的那次初始推动出发，规划一次全新的摆起。

当外部角速度冲量（impulse） $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ 在第 $t = 45$ 步击中摆、正当它越过水平位置朝倒立捕获盆地爬升时，我们从 $\mathbf{x}_0 = (\pi, 0)$ 出发，在 $T = 120$ 步上比较这三种控制器：

```{.python .input #optimal-control-mpc-comparison}
%%tab pytorch, jax
T = 120
xs_pad = np.vstack([xs_nom, np.zeros((T - 80, 2))])
vs_pad = np.concatenate([vs_nom, np.zeros(T - 80)])
us_pad = np.concatenate([us_nom, np.zeros(T - 80)])
Ks_pad = np.vstack([Ks_nom, np.tile(Ks_nom[-1], (T - 80, 1))])

def mpc_action(x, vs_warm, H_mpc=60, H_min=25):
    """One MPC step: re-optimize the shifted plan (at least H_min steps) from x;
    if it no longer ends at the top, plan afresh over H_mpc steps."""
    H = max(H_min, len(vs_warm))
    warm = np.concatenate([vs_warm, np.zeros(H)])[:H]
    xs_w, us_w, vs_w, _, _ = ilqr_swingup(x, H=H, iters=18, vs_init=warm)
    if abs(xs_w[-1, 0]) > 0.2:   # warm plan missed the top: re-seed
        _, us_s, vs_s, _, _ = ilqr_swingup(x, H=H_mpc, iters=25)
        return us_s[0], vs_s[0], vs_s[1:]
    return us_w[0], vs_w[0], vs_w[1:]

for impulse in (0.0, 0.5, 2.2):
    x_ol, x_tv, x_mpc = [np.array([np.pi, 0.0]) for _ in range(3)]
    ret_ol = ret_tv = ret_mpc = 0.0
    th_ol, th_tv, th_mpc = [], [], []
    vs_warm = vs_nom.copy()
    for t in range(T):
        if t == 45:
            for x in (x_ol, x_tv, x_mpc):
                x[1] += impulse
        th_ol.append(wrap(x_ol[0]))
        th_tv.append(wrap(x_tv[0]))
        th_mpc.append(wrap(x_mpc[0]))
        # 1. Open-loop
        ret_ol -= wrap(x_ol[0])**2 + 0.1 * x_ol[1]**2 + 0.001 * us_pad[t]**2
        x_ol, _, _, _ = step_tanh(x_ol, vs_pad[t])
        # 2. Time-varying LQR tracking
        v_tv = vs_pad[t] + Ks_pad[t] @ (x_tv - xs_pad[t])
        u_tv = 2.0 * np.tanh(v_tv)
        ret_tv -= wrap(x_tv[0])**2 + 0.1 * x_tv[1]**2 + 0.001 * u_tv**2
        x_tv, _, _, _ = step_tanh(x_tv, v_tv)
        # 3. Receding-horizon MPC
        u_m, v_m, vs_warm = mpc_action(x_mpc, vs_warm)
        ret_mpc -= wrap(x_mpc[0])**2 + 0.1 * x_mpc[1]**2 + 0.001 * u_m**2
        x_mpc, _, _, _ = step_tanh(x_mpc, v_m)
    print(f'impulse={impulse:+.1f} rad/s at t=45:')
    print(f'  Open-loop:  final theta={wrap(x_ol[0]):+6.3f}, return={ret_ol:6.1f}')
    print(f'  TV-LQR:     final theta={wrap(x_tv[0]):+6.3f}, return={ret_tv:6.1f}')
    print(f'  MPC (iLQR): final theta={wrap(x_mpc[0]):+6.3f}, return={ret_mpc:6.1f}')
d2l.plot(np.arange(T) * 0.05, [th_ol, th_tv, th_mpc],
         'time (s)', r'wrapped angle $\vartheta_t$ (rad)',
         legend=['Open-loop', 'TV-LQR', 'MPC (iLQR)'], figsize=(5.5, 3.2))
```

:numref:`fig_rl_optimal_control` 把本节的三个阶段并排放在一起：倒立平衡附近的局部 LQR 价值等高线与力矩饱和边界，$(\vartheta, \dot\vartheta)$ 相平面（phase plane）上 iLQR 的能量泵送轨迹，以及 $t = 45$ 时强冲量 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 下的扰动抑制轨迹。

![从局部 LQR 到滚动视界模型预测控制的最优控制。(a) 倒立 LQR 的待走代价等高线 $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$，以及静态保持边界 $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$（点线）：从 $\vartheta_0 = 0.40\text{ rad}$ 出发收敛到原点（蓝色），而 $\vartheta_0 = 0.50\text{ rad}$ 使电机力矩饱和 $|u| \leq 2$ 并坠落离开（橙色虚线）。(b) $(\vartheta, \dot\vartheta)$ 相平面上 80 步的 iLQR 摆起轨迹，从 $(\pi, 0)$ 泵送到 $\vartheta_{30} = 4.04\text{ rad}$，再穿过底部甩到倒立平衡 $(0, 0)$。(c) 冲量 $\Delta\dot\vartheta = +2.2\text{ rad/s}$ 在 $t = 45$（$2.25\text{ s}$，竖直点线）击中时的卷绕角 $\vartheta_t$：开环与时变 LQR 失败，而滚动视界模型预测控制规划一次新的摆起并回到 $\vartheta = 0$。](../img/mdl-rl-optimal-control.svg)
:label:`fig_rl_optimal_control`

我们这个摆基准上的三档扰动，把三种控制器干净地分开：

- **无扰动（$\Delta\dot\vartheta = 0.0$）：** 三者都把摆摆起来，在 120 步上得到介于 $-332$ 与 $-334$ 之间的回报。它们低于基准所报的 $-200$，原因有二。我们从底部出发，那是最差的状态，而基准是在随机初始状态上取平均。而且 iLQR 最小化的是它自己的轨迹代价，摆动期间状态权重很轻，并不是给回报打分的那个摆的奖励。在 $t=80$ 之后的最后 40 步，开环开始在不稳定鞍点漂移到 $\vartheta_{120} = +0.075\text{ rad}$，而时变 LQR 与模型预测控制保持 $\vartheta_{120} = 0.000\text{ rad}$。
- **中等扰动（$\Delta\dot\vartheta = +0.5\text{ rad/s}$）：** 开环执行被撞离预先算好的时间表，落回下方，结束于 $\vartheta_{120} = -2.939\text{ rad}$（回报 $-502.3$）。时变 LQR（$\vartheta_{120} = -0.001\text{ rad}$，回报 $-333.9$）与模型预测控制（$\vartheta_{120} = +0.000\text{ rad}$，回报 $-331.7$）都吸收了这次推动，并把杆锁定在倒立位置。
- **强扰动（$\Delta\dot\vartheta = +2.2\text{ rad/s}$）：** 这一击止住了向上的攀升，并把摆送回底部。时变 LQR 围绕旧标称轨迹的线性反馈使其力矩饱和并失败（$\vartheta_{120} = +1.959\text{ rad}$，回报 $-797.9$），因为恢复需要一次新的摆起泵送，而它并不存在于旧轨迹的线性邻域里。模型预测控制把摆恢复到倒立平衡（$\vartheta_{120} = 0.000\text{ rad}$，回报 $-558.2$），这要归功于重新初始化（re-seed）规则。在受击的那一步，热启动的计划没有到达顶部，于是 `mpc_action` 从扰动之后的状态规划一次全新的摆起，并从此跟着它走。只从热启动重新规划并不能恢复，因为热启动的计划留在旧轨迹附近。

### 从经典控制到强化学习（From Classical Control to Reinforcement Learning）

:numref:`tab_control_vs_rl` 概括经典最优控制与强化学习之间的这张对照，并说明本章接下来的各节与 :numref:`chap_deep_rl` 如何放宽 LQR 与 iLQR 的每一条假设：

:经典最优控制与强化学习之间的桥梁。
:label:`tab_control_vs_rl`

| 概念 | 经典最优控制 | 强化学习 |
|:--|:---|:---|
| 变量 | 状态 $\mathbf{x}_t \in \mathbb{R}^d$，控制 $\mathbf{u}_t \in \mathbb{R}^m$ | 状态 $s_t \in \mathcal{S}$，动作 $a_t \in \mathcal{A}$ |
| 目标 | 最小化累计代价 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | 最大化期望折扣（discounted）回报 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |
| 价值函数 | 待走代价 $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$（LQR） | 状态价值 $V^\pi(s)$ 或动作价值 $Q^\pi(s, a)$ |
| Bellman 备份 | Riccati 递推 :eqref:`eq_riccati_recursion` | Bellman 期望算子 / 最优性算子（operator）（:numref:`sec_valueiter`） |
| 已知非线性物理 $f$ | 基于梯度的轨迹优化（iLQR / 微分动态规划（DDP））+ 模型预测控制 | 树搜索（tree search）或基于采样的（sampling-based）模型预测控制（:numref:`sec_model_based`） |
| 未知动力学，学到的 $\hat{f}_\phi$ | 系统辨识（system identification）+ 确定性等价的模型预测控制 | 带随机打靶（random shooting）/ 交叉熵方法（CEM）的基于模型的（model-based）强化学习（:numref:`sec_model_based`） |
| 未知动力学，无模型 | 无模型（model-free）自适应控制（adaptive control） | 策略梯度（policy gradient）（:numref:`sec_policygradient`，:numref:`sec_deeprl`），近端策略优化（PPO）（:numref:`sec_ppo`），深度 Q 网络（DQN）（:numref:`sec_dqn`），软演员–评论家（SAC）（:numref:`sec_sac`） |

当动力学 $f$ 未知，并且必须在不拟合转移模型的情况下对它采取行动时，我们无法计算反向 Riccati 传递所需要的雅可比矩阵 $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ 与 $\mathbf{B}_t = \partial f/\partial \mathbf{u}$。:numref:`sec_policygradient` 说明，随机策略（stochastic policy） $\pi_\theta(a \mid s)$ 如何改为对自己所采样动作的对数概率求导，从而绕过这些未知导数。

## 小结

对于线性动力学 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ 与二次代价 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$，Bellman 的反向动态规划在连续空间里有精确的闭式解：待走代价是二次的，$V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$，其中 $\mathbf{P}_t$ 服从反向 Riccati 递推，最优策略是线性反馈控制器 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$（LQR）。经由解析雅可比矩阵，在一个不稳定不动点附近线性化非线性系统，能镇定执行器所限的捕获盆地之内的状态，但在其外、当需要欠驱动的摆起泵送时就会失败。迭代 LQR（iLQR）反复在一条标称轨迹附近线性化动力学并把代价二次化，经由反向 Riccati 传递与前向非线性展开，发现多阶段的能量泵送轨迹。执行开环计划在扰动下会失败，围绕一条固定轨迹的时变 LQR 反馈只能处理小扰动；滚动视界模型预测控制（MPC）在每一步从当前状态重新求解有限视界问题，即便大扰动迫使一条全新的轨迹，也能恢复。

## 练习

1. **Riccati 备份中的配平方。** 记 $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$，$\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$。
    1. 展开乘积来证明，对每一个 $\mathbf{x} \in \mathbb{R}^d$ 与 $\mathbf{u} \in \mathbb{R}^m$，

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       其中 $\mathbf{P}_t$ 由 :eqref:`eq_riccati_recursion` 给出。
    1. 用 $\mathbf{R} \succ \mathbf{0}$ 与 $\mathbf{P}_{t+1} \succeq \mathbf{0}$ 得出 $\mathbf{S}_{t+1} \succ \mathbf{0}$，$\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ 是 $Q_t(\mathbf{x}, \mathbf{u})$ 的唯一全局极小值（global minimizer），并且 $\mathbf{P}_t \succeq \mathbf{0}$。
    1. 验证 Joseph 稳定化形式

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       并说明为什么右端的每一项都明显地半正定，即便把 $\mathbf{K}_t$ 换成任意的反馈矩阵 $\mathbf{K}$ 也是如此。

1. **加性高斯噪声（Gaussian noise）下的确定性等价。** 设线性动力学 :eqref:`eq_lqr_dynamics` 被相互独立的零均值噪声向量 $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ 扰动，协方差 $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$，于是 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$。
    1. 用反向归纳证明，最优待走代价是 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$，其中 $\mathbf{P}_t$ 服从完全相同的确定性 Riccati 递推 :eqref:`eq_riccati_recursion`，且 $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$。
    1. 得出最优反馈策略 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ 并不依赖于噪声协方差 $\boldsymbol{\Sigma}$。如果噪声是乘性的（multiplicative），$\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$，这条确定性等价性质在何处失效？
   :exlabel:`ex_optimal-control-certainty-equivalence`

1. [code] **能控性与无限视界极限。** 一个有 $d$ 个状态的线性系统 $(\mathbf{A}, \mathbf{B})$，若能控性矩阵 $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ 具有行满秩（full row rank） $d$，则它是*能控的*。
    1. 证明从 $\mathbf{x}_0 = \mathbf{0}$ 出发，$d$ 步之后到达的状态等于 $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$，因此 $\mathcal{C}$ 行满秩是在 $d$ 步内到达 $\mathbb{R}^d$ 中每一个目标状态的充分必要条件。
    1. 对双积分器 $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ 与线性化的倒立摆 $(\mathbf{A}_p, \mathbf{B}_p)$，计算 $\textrm{rank}(\mathcal{C})$ 与 $\det(\mathcal{C})$。
    1. 在解耦（decoupled）的不稳定系统 $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$ 的第一个坐标上令 $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$，并对 $H \in \{10, 50, 100\}$ 运行 `riccati_lqr`。当 $H \to \infty$ 时，$\mathbf{P}_0$ 的哪一个条目发散，为什么？

1. [code] **能量整形（energy shaping）与轨迹优化。** 经典非线性控制常常通过控制摆的总机械能 $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$ 来把摆摆起。在倒立静止平衡 $(\vartheta=0, \dot\vartheta=0)$ 处它等于 $E^* = \frac{1}{2}mgl = 5$，在底部 $(\vartheta=\pi, \dot\vartheta=0)$ 处等于 $-5$ :cite:`Tedrake.2023`。
    1. 证明沿连续时间无摩擦轨迹（$\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$），能量的时间变化率是 $\dot E = u\dot\vartheta$，因此施加力矩 $u = -k_E (E - E^*)\dot\vartheta$（$k_E > 0$）会在 $\dot\vartheta \neq 0$ 时把 $(E - E^*)^2$ 单调地往下驱动。
    1. 在 `pendulum_step` 上实现一个混合控制器：当 $|\textrm{wrap}(\vartheta)| > 0.35$ 时施加经截断的能量泵送 $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$（带一个微小的初始一踢 $u_0 = 2$），一旦 $|\textrm{wrap}(\vartheta)| \leq 0.35$ 就切换到倒立 LQR 控制器 $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$。把它从 $(\pi, 0)$ 出发的 200 步回报与 iLQR 的回报比较。

1. [code] **模型预测控制中的视界长度与终端代价（terminal cost）。** `mpc_action` 在至少 `H_min` $= 25$ 步上重新优化前移后的计划；当该计划没有到达顶部时，在 `H_mpc` $= 60$ 步（$3\text{ s}$）上规划一次全新的摆起。
    1. 用 `H_mpc` $\in \{15, 25, 40, 60\}$ 重复本节的 $\Delta\dot\vartheta = +2.2$ 实验。哪些视界能让模型预测控制把摆带回顶部？把它们与标称摆起到达顶部所需的步数比较，并说明为什么短视界会把规划器困在底部附近。
    1. 把 `ilqr_swingup` 中的终端代价矩阵 $q_T \mathbf{Q}_{\textrm{base}}$ 换成 `riccati_lqr` 在倒立平衡处算得的无限视界 DARE 矩阵 $\mathbf{P}_\infty$。证明：对于已经处在倒立吸引域内的初始状态（$|\vartheta_0| \leq 0.35$），终端代价为 $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ 的滚动视界 LQR 控制器给出*精确*的无限视界最优控制 $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$，即便前瞻只有一步，$H = 1$。

1. **Pontryagin 协态与价值梯度。** 设 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ 是一个光滑的确定性系统，$J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$。为约束 $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$ 引入 Lagrange 乘子（称为*协态*（costate）或*伴随*（adjoint））$\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$。
    1. 把 Lagrange 函数 $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ 对 $\mathbf{x}_t$ 与 $\mathbf{u}_t$ 求导，导出反向伴随方程

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       以及梯度 $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`。
    1. 把反向伴随递推与 `ilqr_swingup` 反向传递中的一阶向量 $\mathbf{v}_{\mathbf{x},t}$ 和 $q_{v,t}$ 比较（并与 :numref:`sec_bptt` 中沿时间的反向传播（backpropagation through time）比较）。iLQR 的二阶海森递推 $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ 在一阶的沿时间反向传播之外，多给出了什么？

[讨论](https://d2l.discourse.group/t/36887)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §14.6]{.kicker}

最优控制、LQR 与模型预测控制（Optimal Control, LQR, and Model Predictive Control）<br>**线性二次调节 · 反向 Riccati 递推 · 局部线性化 · 迭代 LQR · 滚动视界模型预测控制**
:::
:::

::: {.slide title="连续状态空间与 Bellman 的维数灾难（Continuous State Spaces and Bellman's Curse）"}
[动机与心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **维数灾难：** 把 $d$ 个状态坐标各自离散成 $100$ 个箱，需要 $100^d$ 个网格格子（七关节机械臂在 $d = 14$ 时为 $10^{28}$）。
- **Kalman 的代数洞察（1960）：** 线性动力学与二次阶段代价保持一个精确的二次价值函数 $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$，其中只有 $d(d+1)/2$ 个互不相同的矩阵条目。
:::

::: {.col .fig .big}
@fig:ch14-rl-grid-vs-quadratic
:::
:::
:::

::: {.slide title="线性二次调节器（LQR）问题（The Linear-Quadratic Regulator (LQR) Problem）"}
[线性动力学与二次代价]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$$
$$J = \sum_{t=0}^{H-1}\big(\mathbf{x}_t^\top\mathbf{Q}\mathbf{x}_t + \mathbf{u}_t^\top\mathbf{R}\mathbf{u}_t\big) + \mathbf{x}_H^\top\mathbf{Q}_H\mathbf{x}_H$$

- **动力学与惩罚：** $\mathbf{A}, \mathbf{B}$ 支配状态的演化；$\mathbf{Q} \succeq \mathbf{0}$ 惩罚状态误差，$\mathbf{R} \succ \mathbf{0}$ 严格惩罚控制代价。
:::

::: {.col .fig}
@fig:ch14-rl-lqr-loop
:::
:::
:::

::: {.slide title="精确的连续动态规划（Exact Continuous Dynamic Programming）"}
[展开 Bellman 备份]{.kicker}

假定从 $t = H$（$\mathbf{P}_H = \mathbf{Q}_H$）做反向归纳，第 $t+1$ 步的待走代价是二次的，$V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$，则 Bellman 最优性方程变为：

$$V_t(\mathbf{x}) = \min_{\mathbf{u} \in \mathbb{R}^m} \Big\{\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u} + (\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u})\Big\}$$

- **对 $\mathbf{u}$ 严格凸的二次函数：** 展开动作价值括号 $Q_t(\mathbf{x}, \mathbf{u})$，归成 $\mathbf{x}$ 的二次项、交叉项 $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$，以及二次控制项 $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$。
- **一阶最优性：** 令 $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$，就以闭式解析地解出这次备份。
:::

::: {.slide title="反向 Riccati 递推与增益矩阵（The Backward Riccati Recursion and Gain Matrix）"}
[闭式线性状态反馈]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{K}_t = (\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$$
$$\mathbf{P}_t = \mathbf{Q} + \mathbf{A}^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t)$$

- **三条结构性质：** （1）每步 $O(d^3 + m^3)$；（2）$\mathbf{K}_t$ 与起始状态 $\mathbf{x}_0$ 无关；（3）加性高斯噪声 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 不改变 $\mathbf{K}_t$（*确定性等价*）。
:::

::: {.col .fig}
@fig:ch14-rl-riccati-backward
:::
:::
:::

::: {.slide title="双积分器：LQR 导出一个比例–微分控制器（The Double Integrator: LQR Derives a PD Controller）" layout="tight"}
[无限视界的定常反馈]{.kicker}

@-optimal-control-riccati-lqr

:::

::: {.slide title="双积分器：LQR 导出一个比例–微分控制器（续）（The Double Integrator: LQR Derives a PD Controller (cont.)）" layout="tight"}
[无限视界的定常反馈]{.kicker}

把 `riccati_lqr` 用到由加速度 $u_t$ 驱动的一维车 $\mathbf{x}_t = (p_t, v_t)^\top$ 上，会自动导出比例–微分（PD）控制器 $u_t^* = -k_p p_t - k_v v_t$：

@!optimal-control-riccati-lqr

- **渐近稳定性（asymptotic stability）：** 当 $H \to \infty$，$\mathbf{P}_t \to \mathbf{P}_\infty$（DARE），把 $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ 的全部特征值严格放进单位圆（$\rho < 1$）。

:::

::: {.slide title="控制代价惩罚与阻尼速度（Control Effort Penalty vs. Damping Speed）"}
[双积分器的闭环轨迹]{.kicker}

从初始位置 $\mathbf{x}_0 = (1, 0)^\top$ 扫描控制惩罚 $R \in \{0.01, 0.10, 1.00\}$，可以看出 $\mathbf{R}$ 如何在执行器作用与收敛速度之间取舍：

::: {.cols .vc}
::: {.col}
- **便宜的控制（$R = 0.01$）：** 高增益 $\mathbf{K}_\infty = [7.613, 4.585]$ 快速收缩状态误差（$\rho = 0.761$，价值 $P_{00} = 6.02$）。
- **昂贵的控制（$R = 1.00$）：** 温和的增益 $\mathbf{K}_\infty = [0.930, 1.395]$ 缓慢制动（$\rho = 0.930$，价值 $P_{00} = 15.00$）。
:::

::: {.col .fig}
@!optimal-control-riccati-plot
:::
:::
:::

::: {.slide title="Pendulum-v1 连续控制基准（The Pendulum-v1 Continuous-Control Benchmark）"}
[非线性控制基准]{.kicker}

::: {.cols .vc}
::: {.col}
$$\dot{\vartheta}_{t+1} = \textrm{clip}\!\left(\dot{\vartheta}_t + \Big(\frac{3g}{2l}\sin\vartheta_t + \frac{3}{ml^2}u_t\Big)\Delta t,\; -8,\; 8\right)$$

- **严重欠驱动：** 电机力矩被截断到 $u_t \in [-2, 2]$，而水平位置（$\vartheta = \pi/2$）的峰值重力是 $\frac{1}{2}mgl = 5 > 2$。
- **阶段代价与平衡成绩线：** $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$；随机摆弄的得分 $\approx -1{,}200$，而摆起并平衡在随机初始状态上平均**大约 $-200$ 或更好**。
:::

::: {.col .fig}
@fig:ch14-rl-pendulum-physics
:::
:::
:::

::: {.slide title="在平衡点线性化非线性物理（Linearizing Nonlinear Physics at an Equilibrium）"}
[一阶泰勒近似]{.kicker}

对于不动点 $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$ 附近的光滑非线性系统 $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$，一阶泰勒展开给出 $(\delta\mathbf{x}_t, \delta u_t)$ 上的局部线性模型：

$$\delta\mathbf{x}_{t+1} \approx \mathbf{A}\,\delta\mathbf{x}_t + \mathbf{B}\,\delta u_t, \qquad \mathbf{A} = \frac{\partial f}{\partial \mathbf{x}}(\mathbf{x}^*, u^*), \quad \mathbf{B} = \frac{\partial f}{\partial u}(\mathbf{x}^*, u^*)$$

- **`Pendulum-v1` 的倒立平衡：** 在 $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$、$u^* = 0$ 处，$\sin\vartheta_t \approx \vartheta_t$ 给出不稳定顶部鞍点附近的精确局部线性模型 $(\mathbf{A}_p, \mathbf{B}_p)$。
:::

::: {.slide title="用局部 LQR 稳定倒立摆（Stabilizing Upright Pendulum via Local LQR）"}
[把不稳定特征值移进单位圆]{.kicker}

计算 `Pendulum-v1` 在倒立平衡 $\vartheta = 0$ 处的精确雅可比矩阵 $(\mathbf{A}_p, \mathbf{B}_p)$ 并运行 Riccati 递推，就镇定这个鞍点：

@!optimal-control-upright-lqr

- **开环不稳定与闭环稳定：** 开环雅可比矩阵有不稳定特征值 $\lambda_1 = 1.2133 > 1$（倾斜每步增长 $21\%$）；LQR 增益 $\mathbf{K}_\infty = [19.693, 5.263]$ 把两个特征值都拉进单位圆（$0.8537$ 与 $0.2467$）。
:::

::: {.slide title="局部 LQR 在何处失效：力矩饱和（Where Local LQR Fails: Torque Saturation）"}
[欠驱动与捕获盆地]{.kicker}

重力以力矩 $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ 把摆往下拉，而电机被截断到 $|u_t| \leq 2$，于是静态保持边界在 $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$（$23.6^\circ$）：

@!optimal-control-lqr-basin

- **尖锐的盆地阈值：** 从 $\vartheta_0 = 0.20$ 或 $0.40\text{ rad}$ 出发，经截断的线性 LQR 接住杆并把它平衡在 $\vartheta_{200} = 0.000\text{ rad}$。
- **盆地之外的失败：** 在 $\vartheta_0 = 0.50\text{ rad}$（$5\sin 0.50 = 2.40 > 2$）或从底部（$\vartheta_0 = \pi$）出发，满力矩 $u = -2$ 止不住重力；摆起需要多次摆动的**能量泵送**。从 $0.60\text{ rad}$ 出发杆也会落下，只有在摆了几次之后靠运气才被接住。
:::

::: {.slide title="迭代 LQR（iLQR）：轨迹线性化（Iterative LQR (iLQR): Trajectory Linearization）"}
[Gauss–Newton 轨迹优化]{.kicker}

::: {.cols .vc}
::: {.col}
$$v_t^{\textrm{new}} = \bar{v}_t + \alpha\,k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t)$$

- **光滑的力矩压缩（squashing）：** $u_t = 2\tanh(v_t)$ 以可微的方式强制 $u_t \in (-2, 2)$。
- **反向 Riccati 加前向线搜索：** 计算时变雅可比矩阵 $(\mathbf{A}_t, \mathbf{B}_t)$，反向解出 $(k_t, \mathbf{K}_t)$，并用回溯的 $\alpha$ 展开真实的非线性物理。
:::

::: {.col .fig}
@fig:ch14-rl-ilqr-cycle
:::
:::
:::

::: {.slide title="iLQR 发现多阶段能量泵送（iLQR Discovers Multi-Phase Energy Pumping）" layout="tight"}
[从底部出发的非线性摆起]{.kicker}

::: {.cols .vc}
::: {.col}
从下垂平衡 $(\pi, 0)$ 出发，在 35 次迭代中，iLQR 于 $H = 80$ 步（$4.0\text{ s}$）上发现一条三阶段的摆起并接住的轨迹：

- **第 0–10 步（回摆）：** 向左推（$u_0 = -1.78$），到达 $\vartheta_{10} = 2.65\text{ rad}$。
- **第 10–30 步（能量泵送）：** 反转力矩（$u_{20} = +1.68$），穿过底部摆到 $\vartheta_{30} = 4.04\text{ rad}$。
- **第 30–80 步（甩起并接住）：** 再次反转（$u_{40} = -1.83$），向上时仍以 $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$ 运动，并制动到在 $\vartheta_{80} = 0.0001\text{ rad}$ 处静止。
:::

::: {.col}
@!optimal-control-ilqr-swingup[out=2]
:::
:::
:::

::: {.slide title="iLQR 发现多阶段能量泵送（续）（iLQR Discovers Multi-Phase Energy Pumping (cont.)）"}
[从底部出发的非线性摆起]{.kicker}

摆起轨迹每 10 步一处，从下垂的起点到被接住的倒立状态：

@!optimal-control-ilqr-swingup[out=1]
:::

::: {.slide title="开环、时变 LQR 与滚动视界模型预测控制（Open-Loop vs. TV-LQR vs. Receding-Horizon MPC）"}
[从轨迹计划到闭环控制]{.kicker}

::: {.cols .vc}
::: {.col}
1. **开环（$u_t = \bar{u}_t$）：** 施加预先算好的力矩，无视状态 $\mathbf{x}_t$；任何一击都会让不稳定的顶部鞍点落下。
2. **时变 LQR（$v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$）：** 以零在线代价用局部反馈管包住路径，但被推出管子就会失败。
3. **滚动视界模型预测控制：** 每一步从测得的 $\mathbf{x}_t$ 重新求解 iLQR，用前移的计划热启动，施加 $u_{t|t}^*$，并在 $t+1$ 重新规划。若热启动的计划没有到达顶部，就规划一次全新的 60 步摆起。
:::

::: {.col .fig .big}
@fig:ch14-rl-control-hierarchy
:::
:::
:::

::: {.slide title="t = 45 处冲量下的扰动抑制（Disturbance Rejection Under an Impulse at t = 45）" layout="tight"}
[检验开环、时变 LQR 与模型预测控制]{.kicker}

::: {.cols .vc}
::: {.col .narrow}
在第 $t = 45$ 步（正当摆朝捕获盆地爬升）施加外部角速度冲击 $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$，就把三种控制器分开：
:::

::: {.col}
@!optimal-control-mpc-comparison[out=2]
:::
:::
:::

::: {.slide title="t = 45 处冲量下的扰动抑制（续）（Disturbance Rejection Under an Impulse at t = 45 (cont.)）" layout="tall-output"}
[检验开环、时变 LQR 与模型预测控制]{.kicker}

每种冲击下，各控制器的最终角度与回报：

@!optimal-control-mpc-comparison[out=1]
:::

::: {.slide title="相图，以及从强冲击中恢复（Phase Portraits and Recovery from Strong Knocks）"}
[为什么在线重规划必不可少]{.kicker}

比较下面的三幅图，可以看出局部 LQR、轨迹优化与滚动视界重规划如何拼在一起：

![](../img/mdl-rl-optimal-control.svg){.nostretch width=58%}

- **中等冲击（$\Delta\dot{\vartheta} = +0.5$）：** 开环落下（$\vartheta_{120} = -2.94$），而时变 LQR 与模型预测控制都在线性管子内吸收了扰动（$\vartheta_{120} = 0.000$）。
- **强冲击（$\Delta\dot{\vartheta} = +2.2$）：** 止住向上的攀升；时变 LQR 围绕旧计划的线性反馈饱和并失败（$\vartheta_{120} = +1.96$），而**模型预测控制看到热启动的计划没有到达顶部，重新初始化一次全新的摆起，并恢复 $\vartheta_{120} = 0.000$**。
:::

::: {.slide title="经典最优控制与强化学习（Classical Optimal Control vs. Reinforcement Learning）"}
[打通两个领域的对照]{.kicker}

::: {.cols .vc}
::: {.col}
- **变量与目标：** 最优控制在 $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$ 上最小化阶段代价 $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$；强化学习最大化折扣回报 $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$。
- **备份：** $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ 上的 Riccati 递推，对应 $V(s), Q(s, a)$ 上的 Bellman 算子 $\mathcal{T}$。
- **未知物理：** 系统辨识加模型预测控制，直接通向基于模型的强化学习（§{sec_model_based}）与无模型的策略梯度（§{sec_policygradient}）。
:::

::: {.col .fig .big}
@fig:ch14-rl-control-vs-rl
:::
:::
:::

::: {.slide title="概念检查：LQR、iLQR 与模型预测控制（Concept Check: LQR, iLQR, and MPC）"}
[检验你的理解]{.kicker}

就 Riccati 备份、力矩饱和与滚动视界控制，检验你的直觉：

1. **Riccati 的维数：** 对一个状态维数 $d = 36$ 的人形机器人，粗的每轴 $10$ 箱网格需要多少条目，对称的 Riccati 矩阵 $\mathbf{P}_t$ 又需要多少？
2. **确定性等价：** 若零均值高斯阵风 $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ 扰动线性双积分器 $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$，最优反馈增益 $\mathbf{K}_t$ 如何改变？
3. **时变 LQR 与模型预测控制：** 为什么时变 LQR 能从 $t = 45$ 的 $+0.5\text{ rad/s}$ 冲量中恢复，却在 $+2.2\text{ rad/s}$ 冲量下完全失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 每轴 10 箱的网格需要 $10^{36}$ 个格子，而 $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ 只有 $d(d+1)/2 = 36 \times 37 / 2 = 666$ 个互不相同的数。
2. $\mathbf{K}_t$ 完全不改变。在 $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$ 中，$\mathbf{w}$ 的线性交叉项消失，而 $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ 只加上一个与 $\mathbf{u}$ 无关的常数。
3. $+0.5\text{ rad/s}$ 的推动把杆留在标称轨迹周围的局部线性管子里，而 $+2.2\text{ rad/s}$ 把它打回下方，那里力矩饱和，并且需要一次全新的、多次摆动的能量泵送（由模型预测控制重新规划）。
:::
:::

::: {.slide title="小结：经典最优控制方法（Summary: Classical Optimal Control Methods）"}
[要点]{.kicker}

| 方法 | 动力学与代价模型 | 策略形式与能力 |
|:--|:--|:--|
| **有限/无限视界 LQR** | 线性 $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$，二次 $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | 经由反向 Riccati 递推的精确线性反馈 $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ |
| **局部平衡 LQR** | 在不动点 $(\mathbf{x}^*, u^*)$ 处的雅可比线性化 $(\mathbf{A}, \mathbf{B})$ | 在执行器饱和极限之内，局部镇定不稳定平衡 |
| **迭代 LQR（iLQR）** | 沿标称展开的时变雅可比矩阵 $(\mathbf{A}_t, \mathbf{B}_t)$ | 经由反向 Riccati 加线搜索，发现非线性的多次摆动轨迹 |
| **时变 LQR 跟踪** | 标称 $(\bar{\mathbf{x}}_t, \bar{v}_t)$ 周围的线性扰动管 | 对小扰动的闭环反馈 $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ |
| **滚动视界模型预测控制** | 在线从 $\mathbf{x}_t$ 重新求解有限视界优化 | 全局闭环恢复；大冲击之后规划全新的摆起 |
:::

