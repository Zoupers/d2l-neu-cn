# 从全连接层到卷积（From Fully Connected Layers to Convolutions）
:label:`sec_why-conv`

:numref:`chap_perceptrons` 里的多层感知机（multilayer perceptron）把每张图像展平（flatten）成一串无序的数字向量（vector）：表格数据（tabular data）这样处理是合适的，用在图像上却是浪费，因为展平丢掉了哪些像素彼此相邻。在一张百万像素（megapixel）的灰度（grayscale）照片（$1000 \times 1000$）上，哪怕一个只有 1,000 个单元的隐藏层（hidden layer），也要 $10^6 \times 10^3 = 10^9$ 个权重（weight），按 fp32（32 位浮点）计为 4 GB；一张全分辨率（resolution）的 $1000 \times 1000$ 隐藏图（hidden map）则要 $10^{12}$ 个权重。然而自然图像一点也不像任意的百万维向量：相邻像素强相关，这就是*局部性*（locality）；胡须这样的视觉特征（feature），无论出现在画面的何处，含义都相同，这就是*平移等变性*（translation equivariance）。

若把这两条几何原则直接加到一个稠密层（dense layer）上——它把二维像素网格映到二维隐藏网格——会怎样？只施加平移等变性，就把 $10^{12}$ 个权重削到大约 $4 \times 10^6$；再把每个隐藏单元（hidden unit）限制在一小块局部邻域（neighborhood）里，还会进一步削到几百个。两条约束都满足之后，留下来的就是*卷积层*（convolutional layer）。

## 等变性与不变性（Equivariance and Invariance）

儿童游戏「沃尔多在哪里」（Where's Waldo）（:numref:`img_waldo`）正好抓住视觉感知的困难。每一幅拥挤的画面都布满干扰，沃尔多藏在某个意想不到的地方，然而*沃尔多长什么样*并不取决于*他站在哪里*。因此可以用同一个沃尔多检测器扫过整张图像，在每个位置用完全相同的规则，按图像块（patch）与沃尔多的匹配程度给出得分（score）。现代的目标检测（object detection）:cite:`Girshick.Donahue.Darrell.ea.2014` 与语义分割（semantic segmentation）:cite:`Long.Shelhamer.Darrell.2015` 流水线（pipeline）直接建立在这个想法上。

![你能找到沃尔多吗（图像由 William Murphy (Infomatique) 提供）？](../img/waldo-football.jpg)
:width:`400px`
:label:`img_waldo`

这个直觉指出视觉网络（vision network）前几层的两条指导原则：

1. 同一块局部图像块，无论出现在哪里，响应都应当相同，因此平移输入，输出也平移同样的量。
1. 它们只应关心小的局部邻域，不必顾及图像中相距很远的部分——这就是*局部性*原则。

后面的层再把这些局部响应复合成越来越大、越来越抽象的模式，直到给出整张图像的预测。

要把第一条原则写准确，令 $T_v$ 表示平移算子（shift operator），它把图像平移一个偏移（offset）$v = (v_1, v_2)$，把像素 $(i, j)$ 移到 $(i + v_1, j + v_2)$，因此 $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$。图像到图像的映射 $f$，若平移输入就把输出平移完全相同的向量，则是*平移等变*的；图像到标签（label）的映射，若平移输入而输出完全不变，则是*平移不变*（translation invariant）的：

$$
\begin{aligned} f(T_v \mathbf{X}) &= T_v f(\mathbf{X}) && \textrm{(equivariance)},\\ f(T_v \mathbf{X}) &= f(\mathbf{X}) && \textrm{(invariance)}.\end{aligned}
$$
:eqlabel:`eq_equivariance_invariance`

:numref:`fig_why_conv_equivariance` 把平移等变性画成一张交换图（commuting diagram）。这里 $f$ 用一个小模板（template）去比对图像的每一个窗口，这正是我们即将推导的运算。先平移再比对，与先比对再平移，得到同一张图。

![平移等变性。输入中有一块全为 1 的 $2\times 2$ 图像块，$f$ 把每个 $2\times 2$ 窗口与这块图像块比较，因此窗口完全盖住它时响应为 4。先把输入平移 $v = (3, 2)$ 再施加 $f$（底行），与先施加 $f$ 再平移响应（右列），得到同一张图。](../img/why-conv-equivariance.svg)
:label:`fig_why_conv_equivariance`

注意这里的分工很干净：*等变性*保留模式出现在*哪里*，*不变性*则丢掉位置。沃尔多检测器应当等变，这样它的得分图才会跟着沃尔多在画面里移动；回答「这张图里有没有沃尔多？」这个是或否的问题则应当不变，做法是最后把等变图在空间上聚合（aggregate）起来（例如取它的最大值）。


## 对全连接层的约束（Constraints on the Fully Connected Layer）

两条约束在一维里一目了然，因为整张权重矩阵（matrix）都可以画出来。考虑一个八点的信号（signal）$x_0, \ldots, x_7$，由一个全连接层（fully connected layer）映到八个隐藏单元，
$h_i = u_i + \sum_k W_{i,k} x_k$。它的 $8 \times 8$ 权重矩阵有 64 个独立元，如 :numref:`fig_why_conv_weight_sharing` 的 (a) 所示。

![把 8 个样本（sample）的一维信号（列）映到 8 个隐藏单元（行）的线性层（linear layer）的权重。相同颜色表示相同权重，白色为零。(a) 全连接：每个权重都自由。(b) 平移等变：权重只依赖于输入与输出之间的偏移，因此矩阵沿每条对角线为常数。(c) 等变且局部：只有偏移 $-1$、$0$ 和 $1$ 的权重非零。](../img/why-conv-weight-sharing.svg)
:label:`fig_why_conv_weight_sharing`

平移等变性对 $\mathbf{W}$ 要求什么？先把偏置（bias）放在一边（下面的证明会说明所有偏置必须相等），送入一个单位冲激（unit impulse），只在样本 $k$ 处为 1：这一层输出的就是 $\mathbf{W}$ 的第 $k$ 列。把这个冲激移到 $k + 1$，输出的就是第 $k + 1$ 列。等变性要求第 $k + 1$ 列等于第 $k$ 列下移一行，即 $W_{i+1, k+1} = W_{i, k}$。因此 $\mathbf{W}$ 必须沿每条对角线为常数，亦即 *Toeplitz* 矩阵（Toeplitz matrix），如 (b) 所示。每条对角线对应一个相对偏移 $a = k - i$，64 个自由权重于是收成 15 个（偏移从 $-7$ 到 $7$）。

局部性把这剩下的 15 个权重几乎全部剪掉。每个隐藏单元若只看距离 1 以内的邻居，$\{-1, 0, 1\}$ 以外的偏移就全部为零，(c) 里只留下 3 个在每一行重复的共享权重。这一层现在用一个只有 3 个权重的小模板扫过整段信号。整段推导的缩影就是这样；转到二维图像，不过是再加一个空间下标。

对图像而言，输入 $\mathbf{X}$ 和隐藏表示（representation）$\mathbf{H}$ 都是二维网格，输入像素 $[\mathbf{X}]_{k,l}$ 在 $(k, l)$，隐藏单元 $[\mathbf{H}]_{i,j}$ 在 $(i, j)$。每个隐藏单元都连到每个像素，权重就成为一个四阶张量（tensor）$\mathsf{W}$，另有偏置矩阵 $\mathbf{U}$：

$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_k \sum_l [\mathsf{W}]_{i, j, k, l}  [\mathbf{X}]_{k, l}.$$

两条约束都只取决于像素相对于隐藏单元 $(i, j)$ *处在什么位置*，因此按偏移 $a = k - i$ 与 $b = l - j$ 重新索引，定义
$[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$：

$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_a \sum_b [\mathsf{V}]_{i, j, a, b}  [\mathbf{X}]_{i+a, j+b}.$$
:eqlabel:`eq_mlp_fourth_order`

这里 $a$ 与 $b$ 正负偏移都取。这次重新索引只是换一种写法：我们顺着 $\mathsf{W}$ 的对角线去读它，参数（parameter）个数还没有减少。把一张 $1000 \times 1000$ 的图像映到 $1000 \times 1000$ 的隐藏网格，这一层仍然要 $10^6 \times 10^6 = 10^{12}$ 个权重。

### 平移等变性（Translation Equivariance）

和一维时一样，形如 :eqref:`eq_mlp_fourth_order` 的层是平移等变的，当且仅当它的权重和偏置都不依赖于位置 $(i, j)$。共享权重能给出等变性，验证只需一行；反过来的方向才使卷积（convolution）不可避免，因为等变性不给线性层留下任何别的选择。

为了把边界处理干净（平移会把像素推出有限画面的边缘），我们把图像嵌到一张无穷网格上，在其支撑（support）之外用零填充（padding），这样信息永远不会离开网格。在有限图像上，等变性只在离开边界之后严格成立，这个细节留到 :numref:`sec_padding`。

**命题。** 设输入（只有有限多个非零像素）和隐藏表示都位于无穷网格上。层 :eqref:`eq_mlp_fourth_order` 对每一个平移 $v$ 都平移等变，当且仅当存在标量（scalar）$u$ 和矩阵 $\mathbf{K}$，使得对所有 $i, j, a, b$ 都有 $[\mathbf{U}]_{i,j} = u$ 且 $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$。

**证明。** 若权重和偏置都不依赖于 $(i, j)$，则把输入平移 $v$ 就会把输出直接平移 $v$：

$$
\begin{aligned}
[f(T_v \mathbf{X})]_{i,j} &= u + \sum_a \sum_b [\mathbf{K}]_{a,b} [\mathbf{X}]_{i - v_1 + a, j - v_2 + b} \\
&= [f(\mathbf{X})]_{i - v_1, j - v_2} = [T_v f(\mathbf{X})]_{i,j}.
\end{aligned}
$$

反过来，设该层等变。全零图像在每一次平移下都不变，并被映到 $\mathbf{U}$，因此对所有 $v$ 都有 $\mathbf{U} = T_v \mathbf{U}$，偏置必须是常数 $u$。两边减去 $u$，说明线性部分单独也是等变的。送入一张只在 $(k, l)$ 处为 1、其余为零的图像：它在 $(i, j)$ 处的响应是 $[\mathsf{W}]_{i,j,k,l}$。把这个冲激平移 $v$，它就移到 $(k + v_1, l + v_2)$，等变性要求
$[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$。
取 $(k, l) = (a, b)$ 且 $v = (i, j)$，得到
$[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$，
与 $(i, j)$ 无关。$\blacksquare$

简言之，用一个亮像素去探这一层，就迫使每个位置共享完全相同的权重，层于是塌缩成

$$[\mathbf{H}]_{i, j} = u + \sum_a\sum_b [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b}.$$

每个隐藏单元现在都在自己的坐标上施加同一个模式 $\mathbf{K}$。在一张 $1000 \times 1000$、外面补了零的图像上，只有偏移 $a, b \in [-999, 999]$ 会碰到非零像素，$10^{12}$ 个权重于是被削到 $1999^2 \approx 4 \times 10^6$。

### 局部性（Locality）

一个滤波器（filter）仍有四百万个权重，还是太多，而且其中大部分把隐藏单元连到图像另一头的像素。再强制*局部性*（要求 $[\mathbf{H}]_{i,j}$ 只依赖于沿每个轴距离不超过 $\Delta$ 的像素），则只要 $|a| > \Delta$ 或 $|b| > \Delta$，就令 $[\mathbf{K}]_{a, b} = 0$，得到

$$[\mathbf{H}]_{i, j} = u + \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b}.$$
:eqlabel:`eq_conv-layer`

每个隐藏单元现在只对以 $(i, j)$ 为中心的 $(2\Delta+1) \times (2\Delta+1)$ 局部窗口做加权和，用的是 $(2\Delta+1)^2$ 个共享权重和一个偏置：$\Delta = 1$ 时是 9 个权重（$3 \times 3$ 窗口），$\Delta = 5$ 时是 121 个。$\Delta$ 通常远小于 10，因此几十或几百个权重就取代了 $4 \times 10^6$，隐藏图的全部空间分辨率仍被保留。

式 :eqref:`eq_conv-layer` 定义了*卷积层*，也就是*卷积神经网络*（convolutional neural network, CNN）的基本构件。共享矩阵 $\mathbf{K}$ 称为*卷积核*（kernel），或称*滤波器*。空间上与时间上的权重共享（weight sharing），早期的先行者包括用于语音识别（speech recognition）的时延神经网络（time-delay neural network）:cite:`Waibel.Hanazawa.Hinton.ea.1989`，以及 :citet:`Zhang.ea.1988` 的平移不变网络（shift-invariant network）。

关键在于，参数个数从 $10^{12}$ 降到 $(2\Delta + 1)^2$，是因为假设类（hypothesis class）被限制为局部的、平移等变的映射。这种内建的*归纳偏置*（inductive bias）（:numref:`sec_generalization_deep`），在特征局部且与位置无关时，例如边缘（edge）和纹理（texture），会大幅提高样本效率（sample efficiency）；不过单层无法只凭绝对位置区分相同的图像块（例如护照照片上方的一只眼睛，与更下方的一个鼻孔）。把多个层与非线性（nonlinearity）堆在一起，更深层的单元就能在逐渐变宽的区域上整合上下文（context）。

## 卷积与互相关（Convolution and Cross-Correlation）

严格说来，深度学习（deep learning）里「卷积」这个名字稍有不当。数学上，两个一维函数的离散（discrete）卷积是
$(f * g)(i) = \sum_a f(a) g(i-a)$（在 $\mathbb{R}^d$ 上则写成积分），
度量的是 $f$ 与 $g$ 的一份*翻转*（flip）后再平移的副本之间的重叠。二维时，

$$(f * g)(i, j) = \sum_a\sum_b f(a, b) g(i-a, j-b).$$
:eqlabel:`eq_2d-conv-discrete`

拿它和 :eqref:`eq_conv-layer` 比较：后者在 $(i + a, j + b)$ 而不是 $(i - a, j - b)$ 处读取 $\mathbf{X}$。把 $a$ 换成 $-a$、$b$ 换成 $-b$ 就能看出，:eqref:`eq_conv-layer` 是 $\mathbf{X}$ 与翻转后的卷积核
$[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ 的数学卷积：

$$\sum_{a}\sum_{b} [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b} = \sum_{a}\sum_{b} [\mathbf{K}']_{a, b}  [\mathbf{X}]_{i-a, j-b} = (\mathbf{K}' * \mathbf{X})(i, j).$$

翻转把卷积核沿两个轴反过来，于是左上角的权重变成右下角的权重（:numref:`fig_conv_flipped_kernel`）。

![一个 $3 \times 3$ 的卷积核 $\mathbf{K}$ 及其翻转副本 $\mathbf{K}'$，行与列按偏移 $a$ 和 $b$ 索引。翻转把两个轴都反过来：两个带阴影的权重从偏移 $(-1, -1)$ 和 $(-1, 0)$ 移到 $(1, 1)$ 和 $(1, 0)$。与 $\mathbf{K}$ 的互相关（cross-correlation）就是与 $\mathbf{K}'$ 的卷积。](../img/conv-flipped-kernel.svg)
:label:`fig_conv_flipped_kernel`

不翻转的运算，正式名称是*互相关*。CNN 的卷积核是从数据中学出来的，因此这一差别不影响表达能力（expressive power）：与 $\mathbf{K}$ 做互相关的层，和与 $\mathbf{K}'$ 做卷积的层，学到的函数族完全相同。深度学习框架（framework）计算的是互相关，却称之为卷积；本书通篇遵循这一通行约定。


## 通道（Channels）
:label:`subsec_why-conv-channels`

到目前为止，输入和隐藏图都被当成单张灰度网格。真实的彩色照片每个像素有三个强度值（红、绿、蓝，即 RGB），因此图像是形状为
$3 \times \textrm{height} \times \textrm{width}$ 的三阶张量 $\mathsf{X}$，元素为
$[\mathsf{X}]_{c,i,j}$。最前面的*通道*（channel）轴给每个空间像素附上一根特征向量，卷积核则同时对局部空间窗口和全部输入通道求和。

同样重要的是，单个卷积核只产生一张响应图（如 :numref:`fig_waldo_mask` 里的沃尔多得分图），只捕获一种视觉模式。丰富的视觉表示需要并行地检测许多模式，例如有朝向（orientation）的边缘、角点（corner）、颜色对比和纹理，因此隐藏表示 $\mathsf{H}$ 也成为沿一条*输出通道*轴堆叠起来的三阶张量。每个输出通道 $o$ 有自己学到的卷积核切片（slice）和偏置 $u_o$，于是 $\mathsf{K}$ 成为四阶张量：

$$[\mathsf{H}]_{o,i,j} = u_o + \sum_c \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathsf{K}]_{o, c, a, b} [\mathsf{X}]_{c, i+a, j+b}.$$
:eqlabel:`eq_conv-layer-channels`

这里 $c$ 索引输入通道，$o$ 索引输出通道；本章通篇保持输出通道在前、输入通道在后。因为每个输出通道标出某个学到的特征出现在网格的哪些位置，隐藏通道也称为*特征图*（feature map），整叠特征图再送入下一层。有 $c_\textrm{i}$ 个输入通道和 $c_\textrm{o}$ 个输出通道时，这一层需要 $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ 个权重和 $c_\textrm{o}$ 个偏置。因此，把 RGB 图像映到 64 张特征图的 $3 \times 3$ 层只有 $9 \cdot 3 \cdot 64 + 64 = 1{,}792$ 个参数，与图像的分辨率完全无关。

![沃尔多检测器：与沃尔多匹配的卷积核，其响应在他的位置上达到峰值（图像由 William Murphy (Infomatique) 提供）。](../img/waldo-mask.jpg)
:width:`400px`
:label:`fig_waldo_mask`

这套推导并不绑在二维上：同一逻辑给出沿音频（audio）样本或文本词元（token）滑动的一维卷积，以及沿视频帧或体积医学扫描（volumetric medical scan）滑动的三维卷积。

式 :eqref:`eq_conv-layer-channels` 是本章其余部分的基础。因为我们在一张理想化的无穷网格上导出了它，还剩下三个实际问题：怎样处理有限图像的边界，怎样扩大更深的单元能看到的图像范围，以及怎样把空间上的特征图收成一个图像级的判定（例如沃尔多是否出现在画面的*任何地方*）。不过在那之前，先用代码把 :eqref:`eq_conv-layer` 实现出来。

## 小结

把图像展平成无结构的向量，会让稠密层大到无法处理（把一张百万像素的图像映到同样大小的隐藏网格要 $10^{12}$ 个权重）。关于图像的两个自然假设把这个数目收到几百：*平移等变性*迫使每个空间位置共享一个卷积核（已在无穷网格上证明），*局部性*则把这个卷积核限制在一个小窗口里。得到的层计算的是互相关（在深度学习里普遍称为卷积），而把多个输入通道和输出通道叠在一起，使单层能同时检测许多视觉模式，并使参数个数与图像大小无关。这些收益直接来自归纳偏置：卷积层放弃任意的、随位置而变的映射，换来在具有空间结构的数据上更强的泛化（generalization）。

## 练习

1. **环上的权重共享。** 对周期（periodic）网格上的四点信号，重做 :numref:`fig_why_conv_weight_sharing` 的论证：最后一个样本之后又回到第一个，因此平移不会丢掉任何东西。
    1. 依次在每个样本处送入一个 1，写下平移等变层的 $4 \times 4$ 权重矩阵。它有多少个自由权重？与四周补零的四个样本的 $2 \cdot 4 - 1 = 7$ 个偏移作比较。
    1. 施加局部性，偏移取 $-1$、$0$ 和 $1$。矩阵的哪些元非零？其中哪些在图的 (c) 里没有对应项？
1. **卷积的交换性。**
    1. 证明 :eqref:`eq_2d-conv-discrete` 的卷积是交换的（commutative），即 $f * g = g * f$。
    1. 定义互相关
       $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\, g(a, b)$，
       即 :eqref:`eq_conv-layer` 中输入为 $f$、卷积核为 $g$ 的运算。用 $f \star g$ 的取值表示 $(g \star f)(i, j)$，并据此判断互相关是否交换。
1. **用于音频的卷积。** 音频数据通常表示成一维的样本序列。
    1. 推导 :eqref:`eq_conv-layer` 的一维形式。
    1. 举一个音频任务，使得在时间上局部且平移等变的层是合适的；再举一个不合适的。分别说明理由。
    1. 频谱图（spectrogram）把一段录音表示成二维数组，两轴是时间和频率，频率以赫兹（hertz）作线性刻度。对每个轴，说明把平移等变性当作假设是否合理，并根据沿该轴平移对声音做了什么来论证。再对取对数刻度的频率轴回答同一个问题。
1. **等变性与不变性。** 一个卷积分类器（classifier）用堆叠的 :eqref:`eq_conv-layer-channels` 层，层间夹着非线性，算出特征图 $h(\mathsf{X})$，再用一个预测头（head）$g$ 给出预测 $g(h(\mathsf{X}))$。
    1. 设网格是周期的，首尾相接，因此最后一列的下一列又是第一列；在它上面，由本节命题的论证，$h$ 是平移等变的。设 $g$ 把 $h(\mathsf{X})$ 的每个通道在所有位置上取平均。利用 :eqref:`eq_equivariance_invariance`，证明该预测是平移不变的。
    1. 一张图像在 $3 \times 3$ 网格的九个格子之一里放着单独一个数字，任务是说出在哪一格。解释为什么第一部分的分类器解不了这个任务。描述一个预测头 $g$，它能从同一组特征图 $h(\mathsf{X})$ 解出该任务。
1. **旋转等变性（rotation equivariance）。** ● 本节的命题从对平移的等变性推出权重共享。对旋转提出同样的问题。在命题所用的无穷网格上，令 $R$ 把图像绕原点旋转 $90^\circ$，
   $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$。
    1. 证明卷积层 :eqref:`eq_conv-layer` 对每一张图像 $\mathbf{X}$ 都满足 $f(R\mathbf{X}) = R f(\mathbf{X})$，当且仅当对所有偏移 $(a, b)$ 有 $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$。
    1. 对 $\Delta = 1$，这样的卷积核有多少个自由权重？证明：图像绕正在求值的像素旋转 $90^\circ$ 时，它的响应不变，因此它分不清竖直边缘和水平边缘。
    1. 不要去约束单个卷积核，而是用四个输出通道，它们的卷积核是同一个不受约束的卷积核 $\mathbf{K}$ 的副本，分别旋转 $0^\circ$、$90^\circ$、$180^\circ$ 和 $270^\circ$。证明：旋转输入会旋转每一张输出图，并把四个通道循环置换（permutation）。这一层保住了什么，是第一部分那个受约束的卷积核所失去的？

[讨论](https://d2l.discourse.group/t/64)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.1]{.kicker}

从全连接层到卷积<br>**平移等变性 · 局部性 · 权重共享 · 互相关 · 通道**
:::
:::

::: {.slide title="高分辨率图像上稠密层为何失败（Why Dense Layers Fail on High-Resolution Images）"}
[规模瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **全对全的二次爆炸：** 把一张 $1000 \times 1000$ 的图像映到同样大小的隐藏网格，需要 $10^{12}$ 个权重（灰度 **4 TB**，RGB **36 TB**）。
- **窄投影也会失败：** 把一帧 1MP（百万像素）的 RGB 图像投影（projection）到仅仅 300 个隐藏单元，就要 $9 \times 10^8$ 个权重（**3.6 GB**）。
- **根因：** 稠密层给每一对输入–输出坐标单独分配权重，并且无视二维空间上的邻近。
:::

::: {.col .fig .big}
@fig:ch06-cnn-dense-param-explosion
:::
:::
:::

::: {.slide title="视觉感知依赖两种空间对称性（Visual Perception Relies on Two Spatial Symmetries）"}
[「沃尔多在哪里」的直觉]{.kicker}

在杂乱的视觉场景里寻找一个目标模式，正好说明支配早期视觉层的两条几何原则：

::: {.cols .vc}
::: {.col}
- **与位置无关的外观：** 沃尔多长什么样并不取决于他站在哪里，因此单个局部模板可以扫过场景的每一块图像块。
- **平移等变性：** 平移输入图像，检测器的响应图就平移完全相同的偏移。
- **局部性：** 早期的特征检测器只需查看每个像素周围的一小块邻域，把全局上下文留给更深的层去汇总。
:::

::: {.col .fig}
![](../img/waldo-football.jpg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="平移等变性与平移不变性（Translation Equivariance vs. Translation Invariance）"}
[把空间对称性写清楚]{.kicker}

::: {.cols .vc}
::: {.col}
- **平移算子 $T_v$：** 把图像平移 $v = (v_1, v_2)$，使得 $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$。
- **等变性（$f(T_v \mathbf{X}) = T_v f(\mathbf{X})$）：** 特征图随输入平移，从而为定位（localization）保留模式出现在*哪里*。
- **不变性（$f(T_v \mathbf{X}) = f(\mathbf{X})$）：** 整图分类器在空间上池化（pooling）等变图，使最终标签与平移无关。
:::

::: {.col .fig .big}
@fig:ch06-cnn-equivariance-vs-invariance
:::
:::
:::

::: {.slide title="等变性是一张交换图（Equivariance as a Commuting Diagram）"}
[先平移再滤波，等于先滤波再平移]{.kicker}

当 $f$ 用一块全为 1 的 $2 \times 2$ 图像块给每个 $2 \times 2$ 窗口打分时，绕图的两条路径给出完全相同的输出网格：

::: {.cols .vc}
::: {.col .fig}
![](../img/why-conv-equivariance.svg){.nostretch width=100%}
:::

::: {.col}
::: {.d2l-note .rule}
**可交换：** 先把输入平移 $v = (3, 2)$ 再施加滤波器 $f$（下方路径），与先施加 $f$ 再把输出平移 $v$（右方路径），得到完全相同的响应图。
:::
:::
:::
:::

::: {.slide title="一维直觉：从 64 个权重到 15 个，再到 3 个（1D Intuition: From 64 Weights to 15, Then to 3）"}
[一维中的 Toeplitz 结构与局部性]{.kicker}

在映到 8 个隐藏单元的 8 点一维信号上（$h_i = u_i + \sum_k W_{i,k} x_k$），每条几何约束都在削减 $8 \times 8$ 的权重矩阵 $\mathbf{W}$：

![](../img/why-conv-weight-sharing.svg){.nostretch width=46% fig-align="center"}

- **(a) 全连接（64 个权重）：** 每个元素 $W_{i,k}$ 都相互独立。
- **(b) 等变 / Toeplitz（15 个权重）：** 把位于 $k$ 的单位冲激移到 $k+1$，输出就下移一行（$W_{i+1,k+1} = W_{i,k}$），于是 $\mathbf{W}$ 沿每条对角线 $a = k - i \in \{-7,\dots,7\}$ 为常数。
- **(c) 等变 + 局部（3 个权重）：** 把每个单元限制为距离 $\Delta = 1$ 以内的邻居，就把所有 $|a| > 1$ 的对角线置零，留下一个沿每一行扫过的 3 抽头（tap）卷积核。
:::

::: {.slide title="按相对偏移重新索引二维稠密层（Re-Indexing a 2D Dense Layer by Relative Offsets）"}
[从四阶权重张量到空间偏移]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_a \sum_b [\mathsf{V}]_{i, j, a, b} [\mathbf{X}]_{i+a, j+b}$$

- **换元：** 代入相对偏移 $(a, b) = (k - i, l - j)$，并定义 $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$。
- **尚未减少：** 重新索引只是沿着空间对角线读取 $\mathsf{W}$（在丢掉对 $(i,j)$ 的依赖之前，仍有 $10^{12}$ 个自由权重）。
:::

::: {.col .fig}
@fig:ch06-cnn-offset-reindexing
:::
:::
:::

::: {.slide title="命题：共享权重给出等变性（Proposition: Shared Weights Yield Equivariance）"}
[无穷网格上的充分性证明]{.kicker}

::: {.cols .vc}
::: {.col}
$$[f(T_v \mathbf{X})]_{i,j} = u + \sum_{a,b} [\mathbf{K}]_{a,b} [\mathbf{X}]_{i - v_1 + a, j - v_2 + b} = [T_v f(\mathbf{X})]_{i,j}$$

- **无穷的零填充网格：** 保证平移永远不会在有限边界处裁掉非零像素。
- **充分性（sufficiency）：** 令 $[\mathbf{U}]_{i,j} = u$ 且 $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$，就使 $f$ 与每一个平移 $T_v$ 交换。
:::

::: {.col .fig}
@fig:ch06-cnn-infinite-grid-shift
:::
:::
:::

::: {.slide title="反过来的证明：等变性迫使权重共享（Converse Proof: Equivariance Forces Weight Sharing）"}
[靠单位冲激证明逆方向]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 常数偏置：** $T_v \mathbf{0} = \mathbf{0} \implies \mathbf{U} = T_v \mathbf{U}$，因此 $[\mathbf{U}]_{i,j} = u$。
- **2. 冲激探查：** 在 $(k,l)$ 处送入单个 $1$，再平移 $v = (i,j)$，迫使 $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{0,0,a,b} \equiv [\mathbf{K}]_{a,b}$。
- **等变性定理，即必要性（necessity）：** 线性层与平移可交换 $\iff$ 它共享一个卷积核 $\mathbf{K}$ 和标量偏置 $u$（$10^{12} \to 4 \times 10^6$ 个权重）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-impulse-probing
:::
:::
:::

::: {.slide title="施加局部性就得到卷积层（Enforcing Locality Yields the Convolutional Layer）"}
[把远处的偏移剪到 $(2\Delta+1) \times (2\Delta+1)$ 的窗口]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{H}]_{i, j} = u + \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathbf{K}]_{a, b} [\mathbf{X}]_{i+a, j+b}$$

- **局部窗口 $|a|, |b| \le \Delta$：** 把远处的偏移置零，使每个单元只查看 $(2\Delta+1) \times (2\Delta+1)$ 的邻域。
- **十一个数量级的塌缩：** 对 $\Delta = 1$（$3 \times 3$ 卷积核），$10^{12}$ 个权重（**4 TB**）缩成仅仅 **9 个共享权重**（**36 B**）。
:::

::: {.col .fig}
@fig:ch06-cnn-locality-window
:::
:::
:::

::: {.slide title="归纳偏置：样本效率与表达能力（Inductive Bias: Sample Efficiency vs. Expressivity）"}
[得到了什么，又换掉了什么]{.kicker}

::: {.cols .vc}
::: {.col}
- **样本效率：** 在全部 $H \times W$ 个位置上汇集证据，使模型不在局部的、平移等变的视觉结构上过拟合（overfitting）。
- **单层盲点：** 绑在一起的权重无法凭绝对位置区分相同的局部图像块（例如眼睛与鼻孔）。
- **靠深度补回：** 带非线性的层叠起来之后，感受野（receptive field）扩大，从而抓住整个物体的布局。
:::

::: {.col .fig .big}
@fig:ch06-cnn-inductive-bias
:::
:::
:::

::: {.slide title="数学卷积与互相关（Mathematical Convolution vs. Cross-Correlation）"}
[深度学习库为何省去卷积核的翻转]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sum_{a,b} [\mathbf{K}]_{a, b} [\mathbf{X}]_{i+a, j+b} = (\mathbf{K}' * \mathbf{X})(i, j)$$

- **符号约定：** 数学卷积用 $(i-a, j-b)$；互相关用 $(i+a, j+b)$。
- **相同的假设类：** 因为 $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ 是学到的权重的 180° 翻转，框架实现的是互相关，并称之为卷积层。
:::

::: {.col .fig}
@fig:ch06-cnn-conv-vs-xcorr
:::
:::
:::

::: {.slide title="从灰度网格到三维通道张量（From Grayscale Grids to 3D Channel Tensors）"}
[多通道输入与特征图]{.kicker}

真实图像的每个像素带有多个值（例如红、绿、蓝），隐藏层还必须并行检测几十种不同的视觉模式：

::: {.cols .vc}
::: {.col}
- **输入张量 $\mathsf{X} \in \mathbb{R}^{c_\textrm{i} \times H \times W}$：** 给每个空间像素 $(i, j)$ 附上一根 $c_\textrm{i}$ 维向量（RGB 时 $c_\textrm{i} = 3$）。
- **单通道的局限：** 一个卷积核只产生一张得分图，就像右侧那张单独的沃尔多激活（activation）图。
- **输出张量 $\mathsf{H} \in \mathbb{R}^{c_\textrm{o} \times H \times W}$：** 堆叠 $c_\textrm{o}$ 张并行的**特征图**，每张检测一种不同的学到的模式（有朝向的边缘、颜色对比、纹理）。
:::

::: {.col .fig}
![](../img/waldo-mask.jpg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="四维卷积核与参数个数（The 4D Convolutional Kernel and Parameter Count）"}
[通道上全连接，空间上权重共享]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathsf{H}]_{o, i, j} = u_o + \sum_{c=1}^{c_\textrm{i}} \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathsf{K}]_{o, c, a, b} [\mathsf{X}]_{c, i+a, j+b}$$

- **四维卷积核 $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$：** 参数总数 $= c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$。
- **与分辨率无关：** 一个 $3 \times 3$、从 RGB 到 64 通道的层，在 $28 \times 28$ 和 $4000 \times 4000$ 的图像上都用 $1{,}792$ 个参数。
:::

::: {.col .fig}
@fig:ch06-cnn-4d-kernel-tensor
:::
:::
:::

::: {.slide title="二维图像之外的卷积：一维、二维与三维（Convolutions Beyond 2D Images: 1D, 2D, and 3D）"}
[同一条对称性原则，不限于图像]{.kicker}

::: {.cols .vc}
::: {.col}
- **一维、二维与三维网格：** 等变性加上局部性，给出三种模态（modality）上的卷积：时间上的一维卷积 $(c_\textrm{i}, T)$、图像上的二维卷积 $(c_\textrm{i}, H, W)$，以及视频或体积上的三维卷积 $(c_\textrm{i}, D, H, W)$。
- **等变性何时失效：** 在以线性赫兹为轴的频谱图上，平移频率会改变谐波（harmonic）之间的比例，因此要先换成对数频率（mel）轴，再做二维卷积。
:::

::: {.col .fig .big}
@fig:ch06-cnn-1d-2d-3d-modalities
:::
:::
:::

::: {.slide title="概念检查：推导并计数卷积（Concept Check: Deriving and Counting Convolutions）"}
[概念检查]{.kicker}

从第一性原理（first principles）解答下面三问：

1. **28×28 的权重塌缩：** 把单通道的 $28 \times 28$ 图像映到 $28 \times 28$ 的网格，稠密层有多少个权重？平移等变性（画面之外零填充）之后还剩多少？再加上 $5 \times 5$ 的局部窗口（$\Delta = 2$）还剩多少？
2. **分辨率与参数：** 一个 $3 \times 3$ 层把 $c_\textrm{i}=3$ 映到 $c_\textrm{o}=64$ 个通道。它在 $224 \times 224$ 的图像上有多少个参数，在 $1024 \times 1024$ 上呢？与我们那个 Fashion-MNIST 多层感知机第一层的 $200{,}704$ 个权重（$784 \to 256$）比较。
3. **周期边界上的环：** 在 4 个样本的一维周期环上（下标 4 绕回 0），施加局部性之前，等变的 $4 \times 4$ 矩阵有多少个自由权重？

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 稠密：$784^2 = 614{,}656$；等变（偏移 $-27 \dots 27$）：$55^2 = 3{,}025$；局部 $5 \times 5$：$25$ 个权重（另加 $+1$ 个偏置）。
(2) 两种分辨率都是 $64 \times 3 \times 9 + 64 = 1{,}792$ 个参数（不到多层感知机第一层的 $< 0.9\%$）。
(3) 恰好 $4$ 个自由权重，即循环矩阵（circulant matrix）：每一行循环移位 1；零填充的直线上则是 $2(4)-1 = 7$。
:::
:::

::: {.slide title="小结与要点（Summary & Key Takeaways）"}
[本节综合]{.kicker}

| 原则 / 机制 | 数学形式 | 参数个数（$c_\textrm{i} \to c_\textrm{o}$，网格 $H \times W$） | 在深度学习中的角色 |
|---|---|---|---|
| **二维网格上的稠密层** | $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ | $c_\textrm{o} c_\textrm{i} H^2 W^2 + c_\textrm{o} HW$ | 任意的空间连接；分辨率一高就无法处理 |
| **平移等变性** | $f(T_v \mathbf{X}) = T_v f(\mathbf{X}) \iff [\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ | $c_\textrm{o} c_\textrm{i} (2H-1)(2W-1) + c_\textrm{o}$ | 把权重在空间上绑在一起，使特征图随输入移动 |
| **局部性（$\|a\|, \|b\| \le \Delta$）** | $[\mathbf{K}]_{a,b} = 0$，只要落在 $(2\Delta+1) \times (2\Delta+1)$ 之外 | $c_\textrm{o} c_\textrm{i} (2\Delta+1)^2 + c_\textrm{o}$ | 把每个单元限制在局部邻域；与 $H, W$ 无关 |
| **互相关与卷积** | $(\mathbf{X} \star \mathbf{K})_{i,j} = (\mathbf{K}' * \mathbf{X})_{i,j}$ | 相同 | 不翻转的索引 $(i+a, j+b)$，所有框架都这样实现 |

::: {.d2l-note}
**下一节（§{sec_conv_layer}）：** 我们用代码实现二维互相关，手工设计并用梯度下降（gradient descent）*学出*一个边缘检测（edge detection）卷积核，把卷积改写成矩阵乘法（*im2col*，图像到列），并分析多层的感受野。
:::
:::
