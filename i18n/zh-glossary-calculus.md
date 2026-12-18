# 中文版术语（微积分章增补）

本文件只收 `i18n/zh-glossary.md` 里还没有的条目。格式与主表相同：左栏英文，右栏「中文（English）」。主表已有的不要在这里重写，包括：导数 / 偏导数、梯度、链式法则、自动微分、反向传播、计算图（computational graph）、期望 / 方差、学习率、条件数、海森矩阵（不要写成「黑塞」）、鞍点、激活检查点、暂退法、基线、检查点、前向传播 / 反向传播、直通估计、得分（score，指注意力里的 compatibility score）。

概率里的 score function 与注意力里的 score 不是同一个词。重参数化（把样本写成噪声的可微函数）与结构重参数化也不是同一个词。特征向量在主表里指 feature vector；本表的 eigenvector 是线性代数里的特征向量，按上下文区分。

## 微积分（第 34 章）

| 英文 | 中文 |
|---|---|
| directional derivative | 方向导数（directional derivative） |
| Jacobian | 雅可比矩阵（Jacobian） |
| Jacobian–vector product, JVP | 雅可比–向量积（Jacobian–vector product, JVP） |
| vector–Jacobian product, VJP | 向量–雅可比积（vector–Jacobian product, VJP） |
| Hessian-vector product, HVP | 海森–向量积（Hessian-vector product, HVP） |
| Taylor polynomial | 泰勒多项式（Taylor polynomial） |
| Taylor series | 泰勒级数（Taylor series） |
| Taylor mode | 泰勒模式（Taylor mode） |
| remainder | 余项（remainder） |
| Lagrange remainder | 拉格朗日余项（Lagrange remainder） |
| mean value theorem | 中值定理（mean value theorem） |
| mean value inequality | 中值不等式（mean value inequality） |
| descent lemma | 下降引理（descent lemma） |
| forward mode | 前向模式（forward mode） |
| reverse mode | 反向模式（reverse mode） |
| forward-over-reverse | 前向套反向（forward-over-reverse） |
| computation graph | 计算图（computation graph）；与 computational graph 同译 |
| dual number | 对偶数（dual number） |
| Wengert tape | Wengert 带（Wengert tape） |
| Wengert list | Wengert 表（Wengert list） |
| implicit differentiation | 隐式微分（implicit differentiation） |
| integral | 积分（integral） |
| definite integral | 定积分（definite integral） |
| improper integral | 反常积分（improper integral） |
| antiderivative | 原函数（antiderivative） |
| fundamental theorem of calculus | 微积分基本定理（fundamental theorem of calculus） |
| Riemann sum | 黎曼和（Riemann sum） |
| Riemann integrable | 黎曼可积（Riemann integrable） |
| left-endpoint rule | 左端点法则（left-endpoint rule） |
| signed area | 有符号面积（signed area） |
| integration by parts | 分部积分（integration by parts） |
| change of variables | 换元（change of variables） |
| double integral | 二重积分（double integral） |
| Fubini's theorem | Fubini 定理（Fubini 不译） |
| absolutely integrable | 绝对可积（absolutely integrable） |
| Gaussian integral | 高斯积分（Gaussian integral） |
| error function | 误差函数（error function） |
| Leibniz rule | 莱布尼茨法则（Leibniz rule） |
| differentiation under the integral sign | 在积分号下求导（differentiation under the integral sign） |
| Lebesgue integral | 勒贝格积分（Lebesgue integral） |
| measure theory | 测度论（measure theory） |
| quasi-Monte Carlo | 拟蒙特卡洛（quasi-Monte Carlo） |
| Monte Carlo | 蒙特卡洛（Monte Carlo） |
| low-discrepancy | 低偏差（low-discrepancy） |
| score function | 得分函数（score function）；概率里的对数密度梯度，不是注意力的 score |
| score-function estimator | 得分函数估计（score-function estimator） |
| log-derivative identity | 对数导数恒等式（log-derivative identity） |
| pathwise estimator | 路径式估计（pathwise） |
| reparameterization | 重参数化（reparameterization）；不是结构重参数化 |
| REINFORCE | REINFORCE（不译） |
| control variate | 控制变量（control variate） |
| measure-valued derivative | 测度值导数（measure-valued derivative） |
| importance sampling | 重要性采样（importance sampling） |
| level set | 水平集（level set） |
| L-smooth | L-光滑（L-smooth） |
| curvature | 曲率（curvature） |
| slope | 斜率（slope） |
| kink | 折点（kink） |
| softplus | 软加函数（softplus） |
| subgradient | 次梯度（subgradient） |
| subdifferential | 次微分（subdifferential） |
| supporting line | 支撑线（supporting line） |
| stationary point | 驻点（stationary point） |
| critical point | 临界点（critical point） |
| conservative field | 保守场（conservative field） |
| eigenvalue | 特征值（eigenvalue） |
| eigenvector | 特征向量（eigenvector）；线性代数意义，与 feature vector 同形 |
| positive definite | 正定（positive definite） |
| positive semidefinite | 半正定（positive semidefinite） |
| norm | 范数（norm） |
| inner product | 内积（inner product） |
| orthogonal | 正交（orthogonal） |
| transpose | 转置（transpose） |
| trace | 迹（trace） |
| determinant | 行列式（determinant） |
| singular value | 奇异值（singular value） |
| outer product | 外积（outer product） |
| Kronecker product | 克罗内克积（Kronecker product） |
| divergence | 散度（divergence） |
| Laplacian | 拉普拉斯算子（Laplacian） |
| tangent | 切量（tangent） |
| adjoint | 伴随（adjoint） |
| edge derivative | 边导数（edge derivative） |
| total derivative | 全导数（total derivative） |
| steepest descent | 最速下降（steepest descent） |
| tangent plane | 切平面（tangent plane） |
| Lagrange multiplier | 拉格朗日乘子（Lagrange multiplier） |
| linear approximation | 线性近似（linear approximation） |
| quadratic approximation | 二次近似（quadratic approximation） |
| step size | 步长（step size） |
| central difference | 中心差分（central difference） |
| truncation error | 截断误差（truncation error） |
| discretization error | 离散化误差（discretization error） |
| gradient checkpointing | 梯度检查点（gradient checkpointing） |
| recursive checkpointing | 递归检查点（recursive checkpointing） |
| eager tape | 即时带（eager tape） |
| tracer | 追踪器（tracer） |
| phantom gradient | 幻影梯度（phantom gradient） |
| forward gradient | 前向梯度（forward gradient） |
| density | 密度（density） |
| heavy-tailed | 重尾（heavy-tailed） |
| normalizing flow | 归一化流（normalizing flow） |
| score matching | 得分匹配（score matching） |
| log-integral-exp | 对数-积分-指数（log-integral-exp） |
| tilted density | 倾斜密度（tilted density） |
| Fisher information | 费舍尔信息（Fisher information） |
| closed form | 闭式（closed form） |
| diffeomorphism | 微分同胚（diffeomorphism） |
| dominated convergence | 控制收敛（dominated convergence） |
| move rule | 搬移法则（move rule） |
| Rayleigh quotient | 瑞利商（Rayleigh quotient） |
| least squares | 最小二乘（least squares） |
| hyperplane | 超平面（hyperplane） |
| neighborhood | 邻域（neighborhood） |
| pre-activation | 预激活（pre-activation） |
| product rule | 乘积法则（product rule） |
| power rule | 幂法则（power rule） |
| quotient rule | 商法则（quotient rule） |
| difference quotient | 差商（difference quotient） |
| secant | 割线（secant） |
| inverse function | 反函数（inverse function） |
| monkey saddle | 猴鞍（monkey saddle） |
| extreme value theorem | 极值定理（extreme value theorem） |
| quadratic convergence | 二次收敛（quadratic convergence） |
| Gamma function | 伽马函数（Gamma function） |
| Pareto density | 帕累托密度（Pareto density） |
| Cauchy density | 柯西密度（Cauchy density） |
