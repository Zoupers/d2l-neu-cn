# 卷积神经网络（Convolutional Neural Networks）
:label:`chap_cnn`

到目前为止，我们构建的每一个图像分类器（image classifier）都忽略了图像的空间几何（spatial geometry），把二维像素网格展平（flatten）成一维向量（vector）。:numref:`chap_perceptrons` 中的多层感知机（multilayer perceptron, MLP）把一张 $28 \times 28$ 的 Fashion-MNIST 照片当作 784 个数的无序列表：若对每一张图像的像素施加同一个固定的随机置换（permutation），再重新训练（training），多层感知机仍会达到完全相同的准确率（accuracy）——尽管打乱后的图像在人眼看来只是一片纯粹的雪花噪点。人靠轮廓和纹理认出一只运动鞋，而这两者都是由*相邻*像素形成的模式；一条轮廓无论出现在画面的哪个位置，含义都相同。

神经科学（neuroscience）早就提供了一条线索。在对猫和猴子的经典实验中，Hubel 与 Wiesel 发现，早期视觉皮层（early visual cortex）的神经元（neuron）会对视野（visual field）局部区域内、特定朝向（orientation）的边缘（edge）和条形作出响应——亦即每个神经元的*感受野*（receptive field） :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`。后来，:citet:`Field.1987` 用一小套在图像每个位置上扫过的局部滤波器（filter），在自然图像上为这些响应建立了模型（model）（:numref:`field_visual`）。

![六个感受野滤波器及其对一幅自然图像的响应，改编自 :citet:`Field.1987`。左图是滤波器，中图是输入图像，右图是滤波响应，采样间隔与每个滤波器的尺寸成比例。不同的滤波器响应不同的局部边缘模式。](../img/field-visual.png)
:label:`field_visual`

受这些发现启发，Fukushima 的神经认知机（Neocognitron） :cite:`Fukushima.1980` 把局部检测器组织成在空间上重复的层次化（hierarchical）层（layer）；LeCun 及其合作者则说明了如何经由反向传播（backpropagation）端到端（end-to-end）地训练这类架构（architecture），以识别手写邮政编码（ZIP code） :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`。训练得到的视觉网络，其更深的层甚至与灵长类视觉通路（visual pathway）的更高阶段在表征（representation）上彼此平行 :cite:`Kuzovkin.Vicente.Petton.ea.2018`；不过生物学提供的是架构上的灵感，而不是硅基计算的蓝图。

这些架构的核心是*卷积层*（convolutional layer）：它把由权重（weight）组成的一小块共享卷积核（kernel）滑过图像的每一个邻域（neighborhood）。每个输出单元（output unit）只依赖于附近的像素；输入一旦平移，输出就跟着平移。局部性（locality）与平移等变性（translation equivariance）因此直接建进网络，参数（parameter）量则削减几个数量级（order of magnitude）。这些*卷积神经网络*（convolutional neural network, CNN）推动了 ImageNet 上的分水岭式突破 :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012`，并与视觉 Transformer（vision transformer）一道，仍然是计算机视觉（computer vision）的基石（:numref:`chap_transformers`）。

本章从第一性原理（first principles）出发，分三步推导并构建卷积神经网络。我们首先说明：在全连接层（fully connected layer）上强制局部性与平移等变性之后，卷积（convolution）是唯一剩下的线性选择（:numref:`sec_why-conv`）；随后实现二维互相关（cross-correlation），用梯度下降（gradient descent）学出一个做边缘检测（edge detection）的卷积核，把卷积改写为矩阵乘法（matrix multiplication），即 *im2col*，并追踪堆叠的层如何扩大感受野（:numref:`sec_conv_layer`）。接下来，我们通过填充（padding）、步幅（stride）与空洞（dilation）（:numref:`sec_padding`），多个通道（channel）上的滤波器组（filter bank）与 $1 \times 1$ 瓶颈（bottleneck）（:numref:`sec_channels`），以及池化（pooling），即局部池化与全局池化（global pooling）（:numref:`sec_pooling`），来控制空间分辨率（spatial resolution）、视场（field of view）与特征容量（feature capacity）。最后，我们把这些部件组装成 LeNet（:numref:`sec_lenet`），在 Fashion-MNIST 上把它与多层感知机比较，检视它学到的第一层滤波器，并在像素打乱的图像上重新训练 LeNet；按对称性（symmetry），这种打乱不改变多层感知机的准确率，从而把空间归纳偏置（spatial inductive bias）的贡献分离出来。现代的深度卷积架构见 :numref:`chap_modern_cnn`。

```toc
:maxdepth: 2

why-conv
conv-layer
padding-and-strides
channels
pooling
lenet
```

## 资源与进一步阅读（Resources and Further Reading） {.unnumbered}

下面的资源配合本章各节；每一条都标明它对应的节。除另行注明外，都可以在网上免费获得。

**书籍**

- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/)：免费 HTML；第 9 章详细展开稀疏交互（sparse interaction）、参数共享（parameter sharing）与等变性（:numref:`sec_why-conv`、:numref:`sec_pooling`）。
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/)：免费 PDF；第 10 章用清晰的几何图讲解卷积、步幅、空洞与感受野（:numref:`sec_conv_layer`、:numref:`sec_padding`）。
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html)：可在线免费阅读；第 6 章从第一性原理介绍卷积层、共享权重与池化（:numref:`sec_conv_layer`、:numref:`sec_pooling`）。

**课程与视频讲座**

- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/)：免费笔记；其中的“卷积神经网络”模块（层的算术、参数计数、层的常见模式）是本章广为使用的在线配套（:numref:`sec_padding`、:numref:`sec_channels`）。
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/)：免费讲座视频，以本章的节奏推演卷积与池化的算术（:numref:`sec_conv_layer`、:numref:`sec_pooling`）。

**教程、笔记与交互材料**

- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285)：免费，并附有配套[动画](https://github.com/vdumoulin/conv_arithmetic)；填充、步幅、空洞与转置卷积（transposed convolution）的视觉参考（:numref:`sec_padding`）。
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/)：可在浏览器中交互查看的卷积神经网络，用于检视激活（activation）、卷积核与感受野（:numref:`sec_channels`、:numref:`sec_lenet`）。
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/)：推导 :numref:`sec_conv_layer` 引入的感受野闭式（closed form）算术，包括带步幅的情形与多路径（multi-path）的情形。
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/)：一篇经典短文，把卷积理解为结构化的权重共享（weight sharing），借此建立直觉（:numref:`sec_why-conv`）。
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/)：把手工设计的卷积核在图像上滑动的交互工具，作为 :numref:`sec_conv_layer` 的补充。
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/)：可视化地探索卷积神经网络中的单元对什么作出响应，配合 :numref:`sec_lenet`。

**奠基论文**

- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf)：免费 PDF；:numref:`sec_lenet` 背后的 LeNet-5 论文。
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541)：第一篇用反向传播端到端训练的卷积神经网络（有付费墙）（:numref:`sec_lenet`）。
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251)：反向传播出现之前、卷积阶段与池化阶段交替排列的前身（有付费墙）（:numref:`sec_pooling`）。
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/)：免费（PMC）；局部感受野与层次化特征检测（feature detection）的生物学根源（:numref:`sec_why-conv`）。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6]{.kicker}

卷积神经网络：几何感知的视觉层（Convolutional Neural Networks: Geometry-Aware Vision Layers）<br>**局部性 · 平移等变性 · 互相关 · 填充 · 通道 · 池化 · LeNet**
:::
:::

::: {.slide title="把图像展平会破坏空间几何（Flattening Images Destroys Spatial Geometry）"}
[动机与归纳偏置]{.kicker}

::: {.cols .vc}
::: {.col}
- **置换盲（permutation blindness）：** 用同一个固定置换打乱 Fashion-MNIST 的全部 784 个像素，多层感知机的准确率保持不变（$\approx 87\%$）。
- **规模上的参数爆炸：** 一个百万像素的红绿蓝（RGB）全连接层需要 $(3 \times 10^6)^2 = 9 \times 10^{12}$ 个权重（`float32` 下为 **36 TB**）。
- **几何先验（geometric prior）：** 强制**局部性**与**平移等变性**，把数万亿个权重压缩成一个只有几百个参数的共享卷积核。
:::

::: {.col .fig .big}
@fig:ch06-cnn-flatten-vs-grid
:::
:::
:::

::: {.slide title="生物视觉与硅基视觉中的感受野（Receptive Fields in Biological and Silicon Vision）"}
[从视觉皮层到卷积神经网络]{.kicker}

Hubel 与 Wiesel 发现，早期视觉皮层的神经元会对局部*感受野*内有朝向的边缘作出响应，由此启发了在空间上扫过的层次化滤波器组：

::: {.cols .vc}
::: {.col .fig}
![](../img/field-visual.png){.nostretch width=100%}
:::

::: {.col}
- **局部滤波器组（自左 $\to$ 右）：** 六个有朝向的边缘滤波器与一幅自然图像做卷积，产生稀疏的激活图（activation map），在不同朝向与尺度（scale）上突出局部轮廓。
- **端到端学习：** 卷积神经网络并不手工设计滤波器组，而是经由反向传播同时学习所有层的卷积核权重。
:::
:::
:::

::: {.slide title="第 §{num:chap_cnn} 章的数学与架构路线图（Mathematical and Architectural Roadmap of Chapter §{num:chap_cnn}）"}
[本章架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **§§{sec_why-conv}–§{num:sec_conv_layer}（对称性与卷积层）：** 平移等变性与局部性给出二维互相关 $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$，并经由 `im2col` 化为通用矩阵乘法（general matrix multiplication, GEMM）来执行。
- **§§{sec_padding}–§{num:sec_channels}（几何与通道）：** 填充 $p$、步幅 $s$、空洞 $d$，四维滤波器组 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$，以及 $1 \times 1$ 瓶颈。
- **§§{sec_pooling}–§{num:sec_lenet}（池化与 LeNet）：** 无参数的池化，以及 LeNet 与我们的多层感知机之间的端到端对照验证。
:::

::: {.col .fig .big}
@fig:ch06-cnn-roadmap-pipeline
:::
:::
:::

::: {.slide title="贯穿第 §{num:chap_cnn} 章的具体基准（Concrete Benchmarks Across Chapter §{num:chap_cnn}）"}
[定量锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **与分辨率无关的权重：** 一个 $3 \times 3$、从红绿蓝到 64 通道的茎（stem），在任何图像分辨率下都是 $1{,}792$ 个参数；$1 \times 1$ 瓶颈把深层 $3 \times 3$ 的代价削减 $8.5\times$。
- **几何覆盖与平移容差（shift tolerance）：** 步幅 $(2,2,1)$ 或空洞 $(1,2,4)$ 把三层覆盖范围从 $r=7$ 加倍到 $r=15$；$2 \times 2$ 池化吸收 1 像素平移的 $50\%$。
- **LeNet 的资源划分：** 卷积只占权重的 $4.2\%$，却完成 $85.9\%$ 的乘加运算（multiply–accumulate, MAC）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-benchmarks-overview
:::
:::
:::

::: {.slide title="概念检查与本章学习策略（Concept Check & Chapter Study Strategy）"}
[检查与综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 分辨率缩放（$224^2 \to 448^2$）：** 高与宽加倍时，参数量、乘加运算和激活内存如何缩放？
- **2. 归纳偏置检验：** 为什么卷积神经网络在自然图像上胜过多层感知机，却在一个固定的随机像素置换下失去这一优势？
- **答案：** 参数保持 **$1\times$**（由 $c_\textrm{o}, c_\textrm{i}, k$ 固定），乘加运算与激活则随面积 $H \times W$ 缩放为 **$4\times$**。打乱会破坏二维局部性。
:::

::: {.col .fig .big}
@fig:ch06-cnn-resolution-scaling
:::
:::
:::
