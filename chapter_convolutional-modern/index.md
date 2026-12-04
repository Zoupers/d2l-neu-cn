# 现代卷积神经网络（Modern Convolutional Neural Networks）
:label:`chap_modern_cnn`

掌握了卷积层（convolutional layer）与 LeNet 的机制之后（:numref:`chap_cnn`），我们现在追溯十年的卷积架构（architecture）设计：从 AlexNet 在 2012 年 ImageNet 上的突破，到 2020 年代初卷积神经网络与视觉 Transformer（Vision Transformer）之间的对话。我们并不把每一个里程碑模型当作孤立的作品，而是追问是什么瓶颈（bottleneck）推动了每一步设计，并把一套不断累积的工具箱贯穿全章。

开篇各节从手工接线（hand-wired）的层过渡到模块化构建块（building block）。AlexNet（:numref:`sec_alexnet`）表明，一旦大规模带标签（label）的数据集（dataset）与图形处理器（GPU）汇合，端到端（end-to-end）的特征学习（feature learning）便超越了手工设计的视觉流水线（vision pipeline）。它引入了修正线性单元（rectified linear unit, ReLU）激活（activation）、暂退法（dropout）、数据增广（data augmentation），以及一套贯穿全章、反复使用的学习率调度（learning-rate schedule）——先预热（warmup），再接余弦调度（cosine schedule）——同时也暴露出卷积（convolution）计算量（compute）与稠密（dense）头（head）的参数（parameter）量之间的鲜明失衡。VGG、Network in Network（NiN）与 GoogLeNet（:numref:`sec_blocks`）针对这一失衡，把网络组织成可重复的 $3 \times 3$ 块，用 $1 \times 1$ 卷积逐像素混合通道（channel），用全局平均池化（global average pooling）替换庞大的稠密头，并在茎（stem）--主体（body）--头的布局里组合并行的多尺度（multi-scale）分支（branch）。

中间各节扩展深度，并提高硬件效率。归一化（normalization）层（:numref:`sec_batch_norm`）对中间激活做标准化（standardize），统计既可以跨小批量（minibatch），也可以在单个样本内部计算，从而使隐藏层（hidden layer）对权重（weight）的尺度（scale）不再敏感，并把可用的学习率（learning rate）拓宽几个数量级（order of magnitude）。残差网络（residual network）（:numref:`sec_resnet`）用加法捷径（shortcut）$\mathbf{x} + g(\mathbf{x})$ 解决深层普通网络（plain network）堆叠的优化（optimization）退化（degradation），在 $g = 0$ 处保留恒等映射（identity mapping），再用分组卷积（grouped convolution）（ResNeXt）与特征拼接（feature concatenation）（DenseNet）扩展这一残差块（residual block）。高效卷积网络（efficient convnet）（:numref:`sec_efficient_cnns`）借助深度可分离卷积（depthwise-separable convolution）分解、倒置瓶颈（inverted bottleneck）、复合缩放（compound scaling）、挤压–激励（squeeze-and-excitation）门控（gate）与结构重参数化（structural re-parameterization），把延迟（latency）、内存（memory）和能耗（energy）放到与准确率（accuracy）并列的位置，并说明运算次数（operation count）为何常常偏离 GPU 的墙钟时间（wall-clock time）。

收尾各节把训练方法（training methodology）与架构拆开。现代训练配方（training recipe）（:numref:`sec_training_recipes`）表明，当代的优化与正则化（regularization）——AdamW、余弦预热、标签平滑（label smoothing）、Mixup、CutMix、随机深度（stochastic depth）和权重平均（weight averaging）——在未经改动的 ResNet 上，贡献了 ImageNet 准确率的若干个百分点。把这样一套配方固定之后，ConvNeXt（:numref:`sec_convnext`）逐步改造 ResNet，使它在不使用注意力（attention）的情况下比肩层次化（hierarchical）的视觉 Transformer；卷积设计空间（design space）（:numref:`sec_cnn-design`）则比较抽样总体（sampled population）的经验误差分布（empirical error distribution），从中提炼出 RegNet 家族的简单结构规则。

```toc
:maxdepth: 2

alexnet
blocks
batch-norm
resnet
efficient-convnets
training-recipes
convnext
cnn-design
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7]{.kicker}

现代卷积神经网络（Modern Convolutional Neural Networks）<br>**AlexNet · 块 · 归一化 · 残差捷径 · 高效卷积网络 · 训练配方 · ConvNeXt · RegNet**
:::
:::

::: {.slide title="为何在实践中堆叠更多 LeNet 层会失败（Why Stacking More LeNet Layers Fails in Practice）"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **信号与退化的漂移：** sigmoid 把梯度（gradient）缩小到 $\le 1/4^L$ 倍；即便加上 ReLU 与批量归一化（batch normalization, BatchNorm），56 层普通网络仍然比 20 层训练得更差，损失（loss）为 $\approx 0.28$ 对 $0.20$。
- **92% 的稠密头臃肿，以及浮点运算次数（FLOPs）对延迟：** AlexNet/VGG 把 $>92\%$ 的权重放在头里；逐通道卷积（depthwise convolution）把乘加运算（multiply–accumulate, MAC）削减 $8\times$，却撞上 GPU 的显存带宽（memory bandwidth）上限。
- **混杂（confounding）的配方：** 仅一套现代配方——LAMB、二元交叉熵（binary cross-entropy, BCE）损失、RandAugment/Mixup/CutMix、600 轮（epoch）——就给未经改动的 ResNet-50 增加 $4.3$ 个百分点（$76.1\% \to 80.4\%$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-four-scaling-barriers
:::
:::
:::

::: {.slide title="贯穿本章的架构工具箱（Architectural Toolkit Across the Chapter）"}
[本章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **§§{sec_alexnet}–§{num:sec_blocks}（AlexNet、VGG、NiN、GoogLeNet）：** 在茎–主体–头模板中使用 ReLU、暂退法、$3 \times 3$ 块、$1 \times 1$ 瓶颈与全局平均池化。
- **§§{sec_batch_norm}–§{num:sec_resnet}（归一化与残差）：** 批量归一化、层归一化（layer normalization, LayerNorm）、组归一化（group normalization, GroupNorm）、加法捷径 $\mathbf{x} + g(\mathbf{x})$、分组的 ResNeXt 块，以及 DenseNet 的拼接。
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design}（效率、配方、ConvNeXt、RegNet）：** 深度可分离分解、RepVGG 融合（fusion）、AdamW/Mixup/指数移动平均（exponential moving average, EMA）、$7 \times 7$ 的 ConvNeXt 块，以及总体误差的累积分布函数（cumulative distribution function, CDF）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-decade-evolution-arc
:::
:::
:::

::: {.slide title="三条统一的设计不变量（Three Unifying Design Invariants）"}
[核心心智模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 单位浮点运算（FLOP）的感受野（receptive field）与全局平均池化：** 堆叠的 $3 \times 3$ 卷积覆盖 $5 \times 5$（$18c^2$ 对 $25c^2$）或 $7 \times 7$（$27c^2$ 对 $49c^2$），非线性（nonlinearity）也更多；全局平均池化去掉含 43M 个参数的头。
- **2. 尺度不变性（scale invariance）与嵌套类（nested class）：** $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$，并且 $\mathbf{x} + g(\mathbf{x})$ 在 $g=0$ 时保持恒等映射（$\mathcal{F} \subseteq \mathcal{F}'$）。
- **3. 分解与算术强度（arithmetic intensity）：** 深度可分离卷积把乘加运算降到 $1/c_\textrm{o} + 1/k^2 \approx 1/9$，但每次内存读取对应的乘加次数是 $9$ 对 $9c_\textrm{o}$。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-three-unifying-invariants
:::
:::
:::

::: {.slide title="贯穿全章的受控 Fashion-MNIST 基准（Controlled Fashion-MNIST Running Benchmark）"}
[经验比较]{.kicker}

::: {.cols .vc}
::: {.col}
- **AlexNet $\to$ Quarter-VGG / ResNet-18：** 准确率从 $91\%$ 升到 $93\text{--}94\%$，同时参数从 $46.8\textrm{M}$ 降到 $11.2\textrm{M}$（用全局平均池化时为 $0.6\textrm{M}$）。
- **BNLeNet 与 ResNet-56：** 批量归一化把可用的学习率区间拓宽 $300\times$（$\eta_0 \in [0.03, 10]$）；残差跳跃连接（skip connection）逆转了 56 层的退化。
- **ConvNeXt 与 RegNetX32：** 以 $3.38\textrm{M}$ 与 $0.52\textrm{M}$ 个参数打平 ResNet-18（$\approx 94\%$），小 $21\times$。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-pareto-scoreboard
:::
:::
:::
