# 中文版术语（中英双语）

译文给会读论文的读者。每个源文件里，一个技术术语**第一次**出现写成「中文（English）」；同一文件后文只用中文。缩写保留英文，首次给出中文全称。不要把每一次出现都写成双语，也不要只写中文、把英文省掉。

代码围栏和正文是一起读的。翻译或改稿时，先读该文件里的代码（变量名、函数名、张量形状、调用和数值），再写周围的句子，使讲解和代码一致。围栏本身——包括注释、`#@save`、`#@tab`、输出和空行——与英文源逐字节相同，不要翻译，也不要改格式。HTML 注释也不译，包括维护者说明、作者简报、图位和 `*-lib.md` 里的构建说明，一律保留英文原文。

标题用「中文（English 短语）」，例如 `# 查询、键和值（Queries, Keys, and Values）`。页面上的标题保留这层英文；书籍侧栏和页内目录在打开时去掉末尾的英文括注。

## 注意力（第 10 章）

| 英文 | 中文 |
|---|---|
| attention | 注意力（attention） |
| attention mechanism | 注意力机制（attention mechanism） |
| attention pooling | 注意力池化（attention pooling） |
| attention weight | 注意力权重（attention weight） |
| query | 查询（query） |
| key | 键（key） |
| value | 值（value） |
| key–value pair | 键值对（key–value pair） |
| head / attention head | 注意力头（attention head） |
| multi-head attention | 多头注意力（multi-head attention） |
| self-attention | 自注意力（self-attention） |
| cross-attention | 交叉注意力（cross-attention） |
| scaled dot-product attention | 缩放点积注意力（scaled dot-product attention） |
| dot-product | 点积（dot-product） |
| score / compatibility score | 得分（score） |
| softmax | softmax（不另译） |
| logit | logit（softmax 之前的未归一化得分，不译成「对数几率」） |
| mask / masking | 掩码（mask） |
| causal mask | 因果掩码（causal mask） |
| positional encoding | 位置编码（positional encoding） |
| positional embedding | 位置嵌入（positional embedding） |
| absolute position embedding | 绝对位置嵌入（absolute position embedding） |
| sinusoidal encoding | 正弦位置编码（sinusoidal encoding） |
| rotary position embedding, RoPE | 旋转位置编码（rotary position embedding, RoPE） |
| relative position | 相对位置（relative position） |
| Attention with Linear Biases, ALiBi | 线性偏置注意力（Attention with Linear Biases, ALiBi） |
| permutation equivariance | 置换等变性（permutation equivariance） |
| order blindness | 顺序盲（order blindness） |
| Nadaraya–Watson kernel regression | Nadaraya–Watson 核回归（Nadaraya–Watson kernel regression） |
| kernel（相似度核） | 核（kernel） |
| kernel（GPU / fused kernel） | 计算核（kernel） |
| bandwidth（核的 σ） | 带宽（bandwidth） |
| FlashAttention | FlashAttention（不译） |
| online softmax | 在线 softmax（online softmax） |
| sliding-window attention | 滑动窗口注意力（sliding-window attention） |
| linear attention | 线性注意力（linear attention） |
| grouped-query attention, GQA | 分组查询注意力（grouped-query attention, GQA） |
| multi-query attention, MQA | 多查询注意力（multi-query attention, MQA） |
| residual stream | 残差流（residual stream） |
| induction head | 归纳头（induction head） |
| QK circuit / OV circuit | QK 回路（QK circuit）/ OV 回路（OV circuit） |
| in-context learning | 上下文学习（in-context learning） |
| attention sink | 注意力汇聚（attention sink） |
| sink logit | 汇聚 logit（sink logit） |
| receptive field | 感受野（receptive field） |

## Transformer（第 11 章）

| 英文 | 中文 |
|---|---|
| Transformer | Transformer（不译成「变换器」） |
| transformer block | Transformer 块（Transformer block） |
| feed-forward network, FFN | 前馈网络（feed-forward network, FFN） |
| residual connection | 残差连接（residual connection） |
| pre-norm / post-norm | 前置归一化（pre-norm）/ 后置归一化（post-norm） |
| normalization | 归一化（normalization） |
| RMSNorm | 均方根归一化（root mean square normalization, RMSNorm） |
| layer normalization, LayerNorm | 层归一化（layer normalization, LayerNorm） |
| QK-Norm | 查询–键归一化（query–key normalization, QK-Norm） |
| SwiGLU, GELU | 保留英文 |
| token | 词元（token） |
| embedding | 嵌入（embedding） |
| language model | 语言模型（language model） |
| perplexity | 困惑度（perplexity） |
| weight tying | 权重绑定（weight tying） |
| KV cache | 键值缓存（key–value cache, KV cache） |
| uptraining | 继续训练（uptraining） |
| prefill / decode | 预填充（prefill）/ 解码（decode） |
| roofline | 屋顶线（roofline） |
| encoder / decoder | 编码器（encoder）/ 解码器（decoder） |
| encoder–decoder | 编码器–解码器（encoder–decoder） |
| masked language modeling, MLM | 掩码语言建模（masked language modeling, MLM） |
| Vision Transformer, ViT | 视觉 Transformer（Vision Transformer, ViT） |
| patch | 图像块（patch） |
| scaling law | 缩放定律（scaling law） |
| compute-optimal | 计算最优（compute-optimal） |
| mixture of experts, MoE | 混合专家（mixture of experts, MoE） |
| expert / router | 专家（expert）/ 路由器（router） |
| load balancing | 负载均衡（load balancing） |
| auxiliary loss | 辅助损失（auxiliary loss） |
| dense / sparse | 稠密（dense）/ 稀疏（sparse） |
| active parameters | 激活参数（active parameters） |
| speculative decoding | 推测解码（speculative decoding） |

## 全书共用

| 英文 | 中文 |
|---|---|
| recurrent neural network, RNN | 循环神经网络（recurrent neural network, RNN） |
| hidden state | 隐藏状态（hidden state） |
| convolutional neural network | 卷积神经网络（convolutional neural network） |
| multilayer perceptron | 多层感知机（multilayer perceptron） |
| layer | 层（layer） |
| parameter / weight / bias | 参数（parameter）/ 权重（weight）/ 偏置（bias） |
| gradient | 梯度（gradient） |
| backpropagation | 反向传播（backpropagation） |
| loss / loss function | 损失（loss）/ 损失函数（loss function） |
| learning rate | 学习率（learning rate） |
| epoch | 轮（epoch） |
| batch / minibatch | 批量（batch）/ 小批量（minibatch） |
| training / inference | 训练（training）/ 推理（inference） |
| pretraining / fine-tuning | 预训练（pretraining）/ 微调（fine-tuning） |
| overfitting / underfitting | 过拟合（overfitting）/ 欠拟合（underfitting） |
| generalization | 泛化（generalization） |
| accuracy | 准确率（accuracy） |
| dataset | 数据集（dataset） |
| label | 标签（label） |
| feature | 特征（feature） |
| dropout | 暂退法（dropout） |
| data augmentation | 数据增广（data augmentation） |
| activation function | 激活函数（activation function） |
| fully connected layer | 全连接层（fully connected layer） |
| pooling | 池化（pooling） |
| stride / padding | 步幅（stride）/ 填充（padding） |
| channel | 通道（channel） |
| softmax regression | softmax 回归（softmax regression） |
| cross-entropy | 交叉熵（cross-entropy） |
| mean squared error | 均方误差（mean squared error） |
| gradient descent | 梯度下降（gradient descent） |
| stochastic gradient descent, SGD | 随机梯度下降（stochastic gradient descent, SGD） |
| optimizer | 优化器（optimizer） |
| checkpoint | 检查点（checkpoint） |
| context / sequence | 上下文（context）/ 序列（sequence） |
| vocabulary | 词表（vocabulary） |
| end-to-end | 端到端（end-to-end） |
| FLOP / FLOPs | 浮点运算（FLOP）/ 浮点运算次数（FLOPs） |
| high-bandwidth memory, HBM | 高带宽显存（high-bandwidth memory, HBM） |
| memory traffic | 访存量（memory traffic） |
| ablation | 消融（ablation） |
| baseline | 基线（baseline） |
| convex combination | 凸组合（convex combination） |

模型与数据集名不译：GPT-2、BERT、ResNet、Chinchilla、WikiText-103、Fashion-MNIST、Switch、FlexAttention、Adam。代码里的类名与函数名用反引号保留英文。

## 书首与预备知识

| 英文 | 中文 |
|---|---|
| Preface | 前言（Preface） |
| Installation | 安装（Installation） |
| Notation | 符号（Notation） |
| Introduction | 引言（Introduction） |
| Basics | 基础（Basics） |
| Advanced | 进阶（Advanced） |
| Preliminaries | 预备知识（Preliminaries） |
| Data Manipulation / ndarray | 数据操作（data manipulation） |
| Data Preprocessing | 数据预处理（data preprocessing） |
| linear algebra | 线性代数（linear algebra） |
| calculus | 微积分（calculus） |
| automatic differentiation | 自动微分（automatic differentiation） |
| probability | 概率（probability） |
| statistics | 统计学（statistics） |
| tensor | 张量（tensor） |
| scalar / vector / matrix | 标量（scalar）/ 向量（vector）/ 矩阵（matrix） |
| derivative / partial derivative | 导数（derivative）/ 偏导数（partial derivative） |
| chain rule | 链式法则（chain rule） |
| probability distribution | 概率分布（probability distribution） |
| expectation / variance | 期望（expectation）/ 方差（variance） |
| random variable | 随机变量（random variable） |
| independent and identically distributed, i.i.d. | 独立同分布（independent and identically distributed, i.i.d.） |
| maximum likelihood | 最大似然（maximum likelihood） |
| machine learning | 机器学习（machine learning） |
| deep learning | 深度学习（deep learning） |
| training set / test set | 训练集（training set）/ 测试集（test set） |
| validation set | 验证集（validation set） |
| hyperparameter | 超参数（hyperparameter） |
| model | 模型（model） |
| notebook | 笔记本（notebook） |
| framework | 框架（framework） |

## 线性分类

| 英文 | 中文 |
|---|---|
| linear classification | 线性分类（linear classification） |
| classification | 分类（classification） |
| classifier | 分类器（classifier） |
| class | 类别（class） |
| one-hot | 独热（one-hot） |
| decision region / decision boundary | 决策区域（decision region）/ 决策边界（decision boundary） |
| cross-entropy loss | 交叉熵损失（cross-entropy loss） |
| error rate | 错误率（error rate） |
| confusion matrix | 混淆矩阵（confusion matrix） |
| class imbalance | 类别不平衡（class imbalance） |
| precision / recall | 精确率（precision）/ 召回率（recall） |
| calibration | 校准（calibration） |
| reliability diagram | 可靠性图（reliability diagram） |
| temperature scaling | 温度缩放（temperature scaling） |
| confidence | 置信度（confidence） |
| confidence interval | 置信区间（confidence interval） |
| distribution shift | 分布偏移（distribution shift） |
| covariate shift | 协变量偏移（covariate shift） |
| label shift | 标签偏移（label shift） |
| concept shift | 概念偏移（concept shift） |
| importance weight | 重要性权重（importance weight） |
| domain | 域（domain） |
| uniform convergence | 一致收敛（uniform convergence） |
| VC dimension | VC 维（VC dimension） |
| Hoeffding's inequality | Hoeffding 不等式（Hoeffding's inequality） |
| automatic differentiation / autograd | 自动微分（automatic differentiation）；引擎名写「自动微分（autograd）」，不要写成「自动求导」 |

## 多层感知机

| 英文 | 中文 |
|---|---|
| hidden layer | 隐藏层（hidden layer） |
| hidden unit | 隐藏单元（hidden unit） |
| rectified linear unit, ReLU | 修正线性单元（rectified linear unit, ReLU）；后文写 ReLU |
| sigmoid / tanh | sigmoid / tanh（不译） |
| XOR | 异或（XOR） |
| universal approximation | 万能逼近（universal approximation） |
| computational graph | 计算图（computational graph） |
| forward pass / backward pass | 前向传播（forward pass）/ 反向传播（backward pass） |
| vanishing gradient / exploding gradient | 梯度消失（vanishing gradient）/ 梯度爆炸（exploding gradient） |
| numerical stability | 数值稳定性（numerical stability） |
| Xavier initialization | Xavier 初始化（Xavier initialization） |
| He initialization | He 初始化（He initialization） |
| symmetry | 对称性（symmetry） |
| inverted dropout | 倒置暂退（inverted dropout） |
| double descent | 双下降（double descent） |
| interpolation threshold | 插值阈值（interpolation threshold） |
| implicit bias | 隐式偏置（implicit bias） |
| early stopping | 早停（early stopping） |
| inductive bias | 归纳偏置（inductive bias） |
| data leakage | 数据泄漏（data leakage） |
| log-RMSE | 对数均方根误差（log-RMSE） |

## 计算

| 英文 | 中文 |
|---|---|
| module | 模块（module） |
| state | 状态（state） |
| buffer | 缓冲区（buffer） |
| initialization | 初始化（initialization） |
| lazy initialization | 延迟初始化（lazy initialization） |
| checkpoint | 检查点（checkpoint） |
| activation checkpointing | 激活检查点（activation checkpointing） |
| mixed precision | 混合精度（mixed precision） |
| master weight | 主权重（master weight） |
| loss scaling | 损失缩放（loss scaling） |
| dtype | 数据类型（dtype） |
| device | 设备（device） |
| hook | 钩子（hook） |
| seed | 随机种子（seed） |
| straight-through estimator | 直通估计器（straight-through estimator） |
| safetensors / pickle | 不译 |

## 卷积神经网络

| 英文 | 中文 |
|---|---|
| convolutional neural network, CNN | 卷积神经网络（convolutional neural network, CNN） |
| convolution | 卷积（convolution） |
| convolutional layer | 卷积层（convolutional layer） |
| cross-correlation | 互相关（cross-correlation） |
| kernel（卷积的权重窗） | 卷积核（kernel） |
| filter | 滤波器（filter） |
| feature map | 特征图（feature map） |
| receptive field | 感受野（receptive field） |
| translation equivariance | 平移等变性（translation equivariance） |
| translation invariance | 平移不变性（translation invariance） |
| locality | 局部性（locality） |
| weight sharing | 权重共享（weight sharing） |
| padding / zero padding | 填充（padding）/ 零填充（zero padding） |
| stride | 步幅（stride） |
| dilation / dilated convolution | 空洞（dilation）/ 空洞卷积（dilated convolution） |
| pooling | 池化（pooling）；不要写成「汇聚」 |
| maximum / average / global pooling | 最大池化 / 平均池化 / 全局池化 |
| channel | 通道（channel） |
| downsampling | 下采样（downsampling） |
| edge detection | 边缘检测（edge detection） |
| 1×1 convolution | 一乘一卷积（1×1 convolution） |
| grouped convolution | 分组卷积（grouped convolution） |
| depthwise convolution | 逐通道卷积（depthwise convolution） |
| stem（网络前几层） | 茎（stem）；不要写成「词干」 |
| im2col | 图像展开成矩阵（im2col） |
| LeNet | 不译 |

## 现代卷积神经网络

| 英文 | 中文 |
|---|---|
| batch normalization, BatchNorm | 批量归一化（batch normalization, BatchNorm） |
| layer normalization, LayerNorm | 层归一化（layer normalization, LayerNorm） |
| group normalization, GroupNorm | 组归一化（group normalization, GroupNorm） |
| instance normalization | 实例归一化（instance normalization） |
| residual network, ResNet | 残差网络（residual network, ResNet）；模型名 ResNet 不译 |
| residual block | 残差块（residual block） |
| shortcut | 捷径（shortcut） |
| identity mapping | 恒等映射（identity mapping） |
| bottleneck / inverted bottleneck | 瓶颈（bottleneck）/ 倒置瓶颈（inverted bottleneck） |
| global average pooling | 全局平均池化（global average pooling） |
| depthwise-separable convolution | 深度可分离卷积（depthwise-separable convolution） |
| depthwise / pointwise convolution | 逐通道卷积（depthwise convolution）/ 逐点卷积（pointwise convolution） |
| stem / body / head | 茎（stem）/ 主体（body）/ 头（head）；stem 不要写成「词干」 |
| stage | 阶段（stage） |
| learning-rate schedule | 学习率调度（learning-rate schedule） |
| warmup / cosine schedule | 预热（warmup）/ 余弦调度（cosine schedule） |
| label smoothing | 标签平滑（label smoothing） |
| stochastic depth | 随机深度（stochastic depth） |
| weight averaging | 权重平均（weight averaging） |
| squeeze-and-excitation | 挤压–激励（squeeze-and-excitation） |
| structural re-parameterization | 结构重参数化（structural re-parameterization） |
| compound scaling | 复合缩放（compound scaling） |
| design space | 设计空间（design space） |
| wall-clock time | 墙钟时间（wall-clock time） |
| AlexNet, VGG, NiN, GoogLeNet, Inception, ResNeXt, DenseNet, MobileNet, ConvNeXt, RegNet, RepVGG, Mixup, CutMix, ImageNet | 不译 |

## 序列模型

| 英文 | 中文 |
|---|---|
| sequence model | 序列模型（sequence model） |
| language model | 语言模型（language model） |
| n-gram | n 元语法（n-gram） |
| Markov model | 马尔可夫模型（Markov model） |
| perplexity | 困惑度（perplexity） |
| bits per byte | 每字节比特（bits per byte） |
| Laplace smoothing | 拉普拉斯平滑（Laplace smoothing） |
| Kneser–Ney | 不译；称作 Kneser–Ney 平滑 |
| autoregressive | 自回归（autoregressive） |
| teacher forcing | 教师强制（teacher forcing） |
| gradient clipping | 梯度裁剪（gradient clipping） |
| backpropagation through time, BPTT | 通过时间的反向传播（backpropagation through time, BPTT） |
| truncated BPTT | 截断的通过时间的反向传播（truncated backpropagation through time） |
| vanishing / exploding gradient | 梯度消失（vanishing gradient）/ 梯度爆炸（exploding gradient） |
| decoding / greedy decoding | 解码（decoding）/ 贪心解码（greedy decoding） |
| beam search | 束搜索（beam search） |
| byte pair encoding, BPE | 字节对编码（byte pair encoding, BPE） |
| tokenizer / tokenization | 分词器（tokenizer）/ 分词（tokenization）；不要写成「词元分析器」或「词元化器」 |
| subword | 子词（subword） |
| special token | 特殊词元（special token） |
| The Time Machine | 《时间机器》（*The Time Machine*） |

## 优化算法

| 英文 | 中文 |
|---|---|
| momentum | 动量（momentum） |
| Nesterov momentum | Nesterov 动量（Nesterov momentum）；人名不译成「涅斯捷罗夫」 |
| Adam, AdamW, AdaGrad, RMSProp, Muon, Shampoo | 不译；Adam 首次可注自适应矩估计 |
| weight decay | 权重衰减（weight decay） |
| decoupled weight decay | 解耦权重衰减（decoupled weight decay） |
| preconditioning / preconditioner | 预条件（preconditioning）/ 预条件子（preconditioner） |
| condition number | 条件数（condition number） |
| Hessian | 海森矩阵（Hessian）；不要写成「黑塞」 |
| saddle point | 鞍点（saddle point） |
| Newton's method | 牛顿法（Newton's method） |
| edge of stability | 稳定性边界（edge of stability）；不要写成「稳定性边缘」 |
| warmup–stable–decay, WSD | 预热–平稳–衰减（warmup–stable–decay, WSD）；不要写成「预热–稳定–衰减」 |
| maximal update parametrization, μP | 极大更新参数化（maximal update parametrization, μP）；不要写成「最大更新参数化」 |
| gradient-noise scale | 梯度噪声尺度（gradient-noise scale） |
| critical batch size | 临界批量大小（critical batch size） |
| exponential moving average, EMA | 指数移动平均（exponential moving average, EMA） |
| nat | 奈特（nat）；不要写成「纳特」 |
| TinyLM, FashionCNN | 不译 |

## 状态空间模型

| 英文 | 中文 |
|---|---|
| state space model, SSM | 状态空间模型（state space model, SSM） |
| gated recurrent network | 门控循环网络（gated recurrent network） |
| forget / input / output / update / reset gate | 遗忘门 / 输入门 / 输出门 / 更新门 / 重置门 |
| memory cell | 记忆元（memory cell）；不要写成「细胞」或「记忆单元」 |
| long short-term memory, LSTM | 长短期记忆（long short-term memory, LSTM） |
| gated recurrent unit, GRU | 门控循环单元（gated recurrent unit, GRU） |
| minimal GRU, minGRU | 最小 GRU（minimal GRU, minGRU）；后文写 minGRU |
| linear recurrence | 线性循环（linear recurrence） |
| sequence-to-sequence | 序列到序列（sequence-to-sequence） |
| scan / parallel scan / associative scan | 扫描（scan）/ 并行扫描（parallel scan）/ 结合扫描（associative scan） |
| selective state space model | 选择性状态空间模型（selective state space model） |
| selective copying | 选择性复制（selective copying） |
| discretization | 离散化（discretization） |
| associative memory | 联想记忆（associative memory） |
| gated linear attention, GLA | 门控线性注意力（gated linear attention, GLA） |
| delta rule | delta 规则（delta rule） |
| chunked computation | 分块计算（chunked computation） |
| hybrid architecture | 混合架构（hybrid architecture） |
| delayed recall | 延迟回忆（delayed recall） |
| associative recall | 联想回忆（associative recall） |
| rebinding | 重新绑定（rebinding） |
| state tracking | 状态跟踪（state tracking） |
| short convolution | 短卷积（short convolution） |
| chrF / BLEU | 不译 |
| S4, S4D, HiPPO, Mamba, DeltaNet, GatedDeltaNet | 不译；Gated DeltaNet 首次可写门控 DeltaNet |
| half-life | 半衰期（half-life） |
| spectral radius | 谱半径（spectral radius） |
| dual form | 对偶形式（dual form） |
| additive write | 加法写入（additive write）；LSTM 记忆元上的逐元素加法仍写「加法」 |
| arm（实验里的一支配置） | 实验臂（arm）；专门用来对照的一支写对照臂 |
| cross-talk | 串扰（cross-talk）；与键之间的干扰（interference）分开 |
| dyadic | 二进（dyadic） |
| fast weight / slow weight | 快速权重（fast weight）/ 慢速权重（slow weight） |
| shim（仅构建的垫片文件） | 垫片（shim） |

## 计算性能（第 13 章）

| 英文 | 中文 |
|---|---|
| roofline | 屋顶线（roofline） |
| ridge point | 脊点（ridge point） |
| arithmetic intensity | 算术强度（arithmetic intensity） |
| memory traffic | 访存量（memory traffic） |
| memory-bound / bandwidth-bound / compute-bound / overhead-bound | 内存受限 / 带宽受限 / 计算受限 / 开销受限 |
| eager execution | 即时执行（eager execution） |
| kernel | 计算核（kernel） |
| kernel fusion | 计算核融合（kernel fusion） |
| operation fusion | 运算融合（operation fusion） |
| graph break | 图中断（graph break） |
| mixed precision | 混合精度（mixed precision） |
| significand / mantissa | 尾数（significand / mantissa）；不要写成「有效数」 |
| activation checkpointing | 激活检查点（activation checkpointing） |
| data parallelism | 数据并行（data parallelism） |
| allreduce | 全归约（allreduce） |
| reduce-scatter / all-gather | 归约散射（reduce-scatter）/ 全收集（all-gather） |
| sharding | 分片（sharding） |
| model FLOPs utilization, MFU | 模型浮点运算利用率（model FLOPs utilization, MFU） |
| hardware FLOPs utilization, HFU | 硬件浮点运算利用率（hardware FLOPs utilization, HFU） |

## 强化学习（第 14 章）

| 英文 | 中文 |
|---|---|
| Markov decision process, MDP | 马尔可夫决策过程（Markov decision process, MDP） |
| policy | 策略（policy） |
| value function | 价值函数（value function） |
| return | 回报（return） |
| reward-to-go | 待走回报（reward-to-go）；不要写成「剩余回报」 |
| cost-to-go | 待走代价（cost-to-go） |
| Bellman backup | 备份（backup）；线搜索里的 backtracking 仍写回溯 |
| Q-learning | Q 学习（Q-learning） |
| temporal difference | 时序差分（temporal difference） |
| exploration and exploitation | 探索与利用（exploration and exploitation） |
| imitation learning | 模仿学习（imitation learning） |
| hedge | 骑墙（hedge）；不要写成「兜底」或「对冲」 |
| reward hacking | 奖励黑客（reward hacking） |

## 深度强化学习（第 15 章）

| 英文 | 中文 |
|---|---|
| deep Q-network, DQN | 深度 Q 网络（deep Q-network, DQN） |
| experience replay | 经验回放（experience replay） |
| target network | 目标网络（target network） |
| deadly triad | 致命三元组（deadly triad） |
| actor-critic | 演员–评论家（actor-critic） |
| generalized advantage estimation, GAE | 广义优势估计（generalized advantage estimation, GAE） |
| proximal policy optimization, PPO | 近端策略优化（proximal policy optimization, PPO） |
| soft actor-critic, SAC | 软演员–评论家（soft actor-critic, SAC） |
| squashed Gaussian | 压缩高斯（squashed Gaussian）；不要写成「挤压」 |
| offline reinforcement learning | 离线强化学习（offline reinforcement learning） |
| model-based reinforcement learning | 基于模型的强化学习（model-based reinforcement learning） |
| random shooting | 随机打靶（random shooting）；不要写成「随机射击」 |
| group relative policy optimization, GRPO | 组相对策略优化（group relative policy optimization, GRPO） |
| twin delayed DDPG, TD3 | 双延迟深度确定性策略梯度（twin delayed DDPG, TD3） |

## 生成对抗网络（第 16 章）

| 英文 | 中文 |
|---|---|
| generator | 生成器（generator） |
| critic | 评论家（critic）；不要写成「评判器」 |
| discriminator | 判别器（discriminator）；仅当英文写的是 discriminator |
| mode collapse / mode dropping | 模式坍塌（mode collapse）/ 模式丢弃（mode dropping） |
| gradient penalty | 梯度惩罚（gradient penalty） |
| weight clipping | 权重裁剪（weight clipping）；不要写成「权重截断」 |
| shift invariance（评论家分数的常数移位） | 移位不变性（shift invariance）；与卷积的平移不变性分开 |
| image tokenizer | 图像分词器（image tokenizer）；不要写成「词元器」 |
| stem（卷积网络） | 茎（stem）；不要写成「茎干」 |

## 扩散模型（第 17 章）

| 英文 | 中文 |
|---|---|
| diffusion | 扩散（diffusion） |
| score | 得分（score） |
| flow matching | 流匹配（flow matching） |
| rectified flow | 整流流（rectified flow）；不要写成「矫正流」 |
| velocity field | 速度场（velocity field） |
| probability path | 概率路径（probability path） |
| probability-flow ODE | 概率流常微分方程（probability-flow ODE） |
| classifier-free guidance | 无分类器引导（classifier-free guidance） |
| null label | 空标签（null label） |
| ancestral sampling | 祖先采样（ancestral sampling）；链写作祖先链 |
| latent diffusion | 潜在扩散（latent diffusion） |
| inpainting | 图像补全（inpainting） |
| consistency distillation | 一致性蒸馏（consistency distillation） |

## 自然语言处理：应用（情感分析）

| 英文 | 中文 |
|---|---|
| natural language processing, NLP | 自然语言处理（natural language processing, NLP） |
| downstream | 下游（downstream） |
| representation | 表征（representation）；预训练章里词和文本的表示写「表示」，与「用……表示」放在一起。同一文件里不要混用 |
| representation learning | 表征学习（representation learning） |
| architecture | 架构（architecture） |
| machine translation | 机器翻译（machine translation） |
| sentiment analysis | 情感分析（sentiment analysis） |
| natural language inference, NLI | 自然语言推断（natural language inference, NLI）；不要写成「自然语言推理」 |
| single text | 单条文本（single text） |
| text pair | 文本对（text pair）；sentence pair 仍是「句对」 |
| text classification | 文本分类（text classification） |
| single text classification | 单文本分类（single text classification） |
| text pair classification | 文本对分类（text pair classification） |
| sequence level | 序列级（sequence level） |
| token level | 词元级（token level） |
| text tagging | 文本标注（text tagging） |
| question answering | 问答（question answering） |
| opinionated data | 带观点的数据（opinionated data） |
| polarity | 极性（polarity） |
| sentiment polarity | 情感极性（sentiment polarity） |
| scale（情感的等级） | 等级（scale） |
| positive / negative（情感标签） | 正面（positive）/ 负面（negative） |
| data iterator | 数据迭代器（data iterator） |
| data loader | 数据加载器（data loader） |
| truncation | 截断（truncation） |
| frequency cutoff | 词频下限（frequency cutoff） |
| bag-of-words | 词袋（bag-of-words） |
| linear classifier | 线性分类器（linear classifier） |
| relative word frequency | 相对词频（relative word frequency） |
| binary classification | 二分类（binary classification） |
| binary classifier | 二分类器（binary classifier） |
| word similarity | 词相似度（word similarity） |
| word vector | 词向量（word vector） |
| word embedding | 词嵌入（word embedding） |
| analogy | 类比（analogy） |
| global vectors for word representation, GloVe | 全局向量（global vectors for word representation, GloVe）；后文写 GloVe |
| bidirectional | 双向（bidirectional） |
| bidirectional long short-term memory, BiLSTM | 双向长短期记忆（bidirectional long short-term memory, BiLSTM）；后文写 BiLSTM |
| time step | 时间步（time step） |
| concatenation | 拼接（concatenation） |
| zero vector | 零向量（zero vector） |
| frozen | 冻结（frozen） |
| phrase token | 短语词元（phrase token） |
| linear head | 线性头（linear head） |
| sequence-to-label | 序列到标签（sequence-to-label） |
| computer vision | 计算机视觉（computer vision） |
| one-dimensional convolution | 一维卷积（one-dimensional convolution） |
| two-dimensional convolution | 二维卷积（two-dimensional convolution） |
| convolution window | 卷积窗口（convolution window） |
| subtensor | 子张量（subtensor） |
| elementwise | 逐元素（elementwise） |
| multi-input-channel | 多输入通道（multi-input-channel） |
| single-input-channel | 单输入通道（single-input-channel） |
| max-over-time pooling | 时序最大池化（max-over-time pooling） |
| textCNN | textCNN（不译） |
| kernel width | 卷积核宽度（kernel width） |
| multiply-accumulate | 乘加运算（multiply-accumulate） |
| multi-scale | 多尺度（multi-scale） |
| semantic anchor | 语义锚点（semantic anchor） |
| sentiment phrase | 情感短语（sentiment phrase） |
| recurrence | 循环（recurrence） |

## 自然语言处理：应用（自然语言推断）

| 英文 | 中文 |
|---|---|
| premise | 前提（premise） |
| hypothesis | 假设（hypothesis） |
| entailment | 蕴涵（entailment） |
| contradiction | 矛盾（contradiction） |
| neutral | 中性（neutral） |
| recognizing textual entailment | 识别文本蕴涵（recognizing textual entailment） |
| Stanford Natural Language Inference, SNLI | 斯坦福自然语言推断（Stanford Natural Language Inference, SNLI）；后文写 SNLI |
| sentence pair | 句对（sentence pair） |
| natural language processing | 自然语言处理（natural language processing） |
| information retrieval | 信息检索（information retrieval） |
| open-domain question answering | 开放域问答（open-domain question answering） |
| decomposable attention model | 可分解注意力模型（decomposable attention model） |
| attending / comparing / aggregating | 注意（attending）/ 比较（comparing）/ 聚合（aggregating）；聚合不要写成「汇聚」 |
| soft alignment / hard alignment | 软对齐（soft alignment）/ 硬对齐（hard alignment） |
| decomposition | 分解（decomposition） |
| comparison vector | 比较向量（comparison vector） |
| weighted average | 加权平均（weighted average） |
| linear complexity / quadratic complexity | 线性复杂度（linear complexity）/ 二次复杂度（quadratic complexity） |
| masked softmax | 掩码 softmax（masked softmax） |
| permutation | 置换（permutation） |
| semantic similarity | 语义相似度（semantic similarity） |
| sequence-level / token-level | 序列级（sequence-level）/ 词元级（token-level） |
| text pair classification / text pair regression | 文本对分类（text pair classification）/ 文本对回归（text pair regression） |
| semantic textual similarity | 语义文本相似度（semantic textual similarity） |
| Semantic Textual Similarity Benchmark | 语义文本相似度基准（Semantic Textual Similarity Benchmark） |
| ordinal scale | 有序量表（ordinal scale） |
| regression | 回归（regression） |
| mean squared loss | 均方损失（mean squared loss） |
| state of the art | 当时的最优结果（state of the art） |
| supervised learning | 监督学习（supervised learning） |
| linguistic acceptability | 语言可接受性（linguistic acceptability） |
| Corpus of Linguistic Acceptability, CoLA | 语言可接受性语料库（Corpus of Linguistic Acceptability, CoLA）；后文写 CoLA |
| part-of-speech tagging | 词性标注（part-of-speech tagging） |
| part-of-speech tag | 词性标记（part-of-speech tag） |
| determiner | 限定词（determiner） |
| reading comprehension | 阅读理解（reading comprehension） |
| Stanford Question Answering Dataset, SQuAD | 斯坦福问答数据集（Stanford Question Answering Dataset, SQuAD）；后文写 SQuAD |
| text span | 文本片段（text span） |
| log-likelihood | 对数似然（log-likelihood） |
| ground truth | 真实（ground-truth）；标准译文写 ground-truth translation |
| hidden size | 隐藏大小（hidden size） |
| segment embedding | 片段嵌入（segment embedding） |
| segment ID | 片段编号（segment ID） |
| next sentence prediction, NSP | 下一句预测（next sentence prediction, NSP） |
| stale gradient | 过期梯度（stale gradient） |
| negative sampling | 负采样（negative sampling） |
| benchmark | 基准（benchmark） |
| data loader / data iterator | 数据加载器（data loader）/ 数据迭代器（data iterator） |
| batch size | 批量大小（batch size） |
| gold label | 金标准标签（gold label） |
| majority label | 多数标签（majority label） |
| crowdworker | 众包标注员（crowdworker） |
| annotator | 标注员（annotator） |
| uniform guessing | 均匀猜测（uniform guessing） |
| skewed | 偏斜（skewed） |
| fine-tuning probe | 微调探针（fine-tuning probe） |
| paraphrase | 释义（paraphrase） |
| backbone | 骨干（backbone） |
| task head | 任务头（task head） |
| consensus | 共识（consensus） |

## 自然语言处理：预训练（GloVe、子词与 BERT）

| 英文 | 中文 |
|---|---|
| skip-gram | 跳元模型（skip-gram）；不要写成「跳字模型」 |
| continuous bag of words, CBOW | 连续词袋（continuous bag of words, CBOW） |
| center word | 中心词（center word） |
| context word | 上下文词（context word） |
| context window | 上下文窗口（context window） |
| co-occurrence | 共现（co-occurrence） |
| multiset | 多重集（multiset） |
| multiplicity | 重数（multiplicity） |
| squared loss | 平方损失（squared loss） |
| pointwise mutual information, PMI | 点互信息（pointwise mutual information, PMI） |
| noise word | 噪声词（noise word） |
| asymmetric / symmetric | 非对称（asymmetric）/ 对称（symmetric） |
| subword embedding | 子词嵌入（subword embedding） |
| fastText | fastText（不译） |
| WordPiece | WordPiece（不译） |
| character $n$-gram | 字符 $n$ 元语法（character $n$-gram） |
| inflected form | 屈折形式（inflected form） |
| morphology | 形态学（morphology） |
| case（语言学的格） | 格（case）；字母大小写仍写「大小写（case）」 |
| out of vocabulary, OOV | 词表外（out of vocabulary, OOV） |
| end-of-word symbol | 词尾符号（end-of-word symbol） |
| morpheme | 语素（morpheme） |
| in-vocabulary | 词表内（in-vocabulary） |
| SentencePiece | SentencePiece（不译） |
| cosine similarity | 余弦相似度（cosine similarity） |
| $k$-nearest neighbors | $k$ 近邻（$k$-nearest neighbors） |
| distributional similarity | 分布相似度（distributional similarity） |
| polysemous / polysemy | 多义词（polysemous word）/ 一词多义（polysemy） |
| sense | 义项（sense） |
| social stereotype | 社会刻板印象（social stereotype） |
| static embedding | 静态嵌入（static embedding） |
| contextual embedding | 上下文嵌入（contextual embedding） |
| vector arithmetic | 向量算术（vector arithmetic） |
| named entity | 命名实体（named entity） |
| context-independent | 与上下文无关（context-independent） |
| context-sensitive | 对上下文敏感（context-sensitive） |
| task-specific | 针对任务（task-specific） |
| task-agnostic | 与任务无关（task-agnostic） |
| BERT input sequence | BERT 输入序列（BERT input sequence） |
| token embedding | 词元嵌入（token embedding） |
| semantic role labeling | 语义角色标注（semantic role labeling） |
| coreference resolution | 共指消解（coreference resolution） |
| named entity recognition | 命名实体识别（named entity recognition） |
| self-attention head | 自注意力头（self-attention head） |
| dynamic masking | 动态掩码（dynamic masking）；不要写成「动态掩盖」 |
| replaced-token detection | 被替换词元检测（replaced-token detection） |
| disentangled attention | 解耦注意力（disentangled attention） |
| smoke test | 冒烟测试（smoke test） |
| underrepresented | 代表性不足（underrepresented） |
| post-LN | 后置层归一化（post-LN） |
| primitive | 原语（primitive） |
| histogram | 直方图（histogram） |
| signature | 函数签名（signature） |
| name collision | 同名冲突（name collision） |
| release（发布版图书） | 发布版（release） |

## 自然语言处理：预训练（word2vec）

| 英文 | 中文 |
|---|---|
| self-supervised learning | 自监督学习（self-supervised learning） |
| labeling | 标注（labeling） |
| upstream | 上游（upstream） |
| dictionary | 词表（dictionary）；与 vocabulary 同一译法，不要写成「词典」。稀疏自编码器或词典学习里的 dictionary 除外，那里写作词典（dictionary） |
| feature vector | 特征向量（feature vector） |
| conditional probability | 条件概率（conditional probability） |
| conditional independence | 条件独立（conditional independence） |
| likelihood function | 似然函数（likelihood function） |
| approximate training | 近似训练（approximate training） |
| objective function | 目标函数（objective function） |
| positive example | 正例（positive example） |
| negative example | 负例（negative example） |
| joint probability | 联合概率（joint probability） |
| hierarchical softmax | 层序 softmax（hierarchical softmax）；softmax 不另译 |
| binary tree | 二叉树（binary tree） |
| leaf node | 叶节点（leaf node） |
| non-leaf node | 非叶节点（non-leaf node） |
| root node | 根节点（root node） |
| left child | 左子节点（left child） |
| pointwise mutual information | 点互信息（pointwise mutual information） |
| co-occur | 共现（co-occur） |
| subsampling | 下采样（subsampling）；指丢掉高频词。卷积的 downsampling 也译「下采样」 |
| unnormalized | 未归一化（unnormalized） |
| content word | 实义词（content word） |
| data pipeline | 数据流水线（data pipeline） |
| embedding layer | 嵌入层（embedding layer） |
| batch matrix multiplication | 批量矩阵乘法（batch matrix multiplication） |
| forward propagation | 前向传播；与 forward pass 同一译法 |
| binary cross-entropy | 二元交叉熵（binary cross-entropy） |
| binary entropy | 二元熵（binary entropy） |
| embarrassingly parallel | 极易并行（embarrassingly parallel） |

## 计算机视觉

图像模型部分与计算机视觉一章。已有条目不重复。backbone 在已译章节和这里都写「骨干网络」，上面的短条目是「骨干」。

| 英文 | 中文 |
|---|---|
| image classification | 图像分类（image classification） |
| object detection | 目标检测（object detection） |
| object recognition | 目标识别（object recognition） |
| image augmentation | 图像增广（image augmentation） |
| color jitter | 颜色抖动（color jitter） |
| test-time augmentation | 测试时增广（test-time augmentation） |
| transfer learning | 迁移学习（transfer learning） |
| bounding box | 边界框（bounding box） |
| ground-truth bounding box | 真实边界框（ground-truth bounding box） |
| predicted bounding box | 预测边界框（predicted bounding box） |
| anchor box | 锚框（anchor box） |
| offset（框的） | 偏移量（offset） |
| non-maximum suppression, NMS | 非极大值抑制（non-maximum suppression, NMS） |
| intersection over union, IoU | 交并比（intersection over union, IoU） |
| Jaccard index | Jaccard 指数（Jaccard index） |
| anchor-free | 无锚框（anchor-free） |
| single shot multibox detection, SSD | 单发多框检测（single shot multibox detection, SSD） |
| base network | 基础网络（base network） |
| feature pyramid network, FPN | 特征金字塔网络（feature pyramid network, FPN） |
| focal loss | 焦点损失（focal loss） |
| mean absolute error | 平均绝对误差（mean absolute error） |
| region-based CNN, R-CNN | 区域卷积神经网络（region-based CNN, R-CNN） |
| fast R-CNN | 快速 R-CNN（fast R-CNN） |
| faster R-CNN | 更快的 R-CNN（faster R-CNN） |
| mask R-CNN | 掩码 R-CNN（mask R-CNN） |
| region proposal | 候选区域（region proposal） |
| region proposal network | 候选区域网络（region proposal network） |
| selective search | 选择性搜索（selective search） |
| region of interest, RoI | 感兴趣区域（region of interest, RoI） |
| region of interest pooling, RoI pooling | 感兴趣区域池化（region of interest pooling, RoI pooling） |
| region of interest alignment, RoI alignment | 感兴趣区域对齐（region of interest alignment, RoI alignment） |
| support vector machine | 支持向量机（support vector machine） |
| aspect ratio | 宽高比（aspect ratio） |
| image segmentation | 图像分割（image segmentation） |
| instance segmentation | 实例分割（instance segmentation） |
| semantic segmentation | 语义分割（semantic segmentation） |
| transposed convolution | 转置卷积（transposed convolution） |
| fractionally-strided convolution | 分数步幅卷积（fractionally-strided convolution） |
| upsampling | 上采样（upsampling） |
| bilinear interpolation | 双线性插值（bilinear interpolation） |
| fully convolutional network, FCN | 全卷积网络（fully convolutional network, FCN） |
| skip connection | 跳跃连接（skip connection） |
| neural style transfer | 神经风格迁移（neural style transfer） |
| style transfer | 风格迁移（style transfer） |
| content image | 内容图像（content image） |
| style image | 风格图像（style image） |
| synthesized image | 合成图像（synthesized image） |
| content loss | 内容损失（content loss） |
| style loss | 风格损失（style loss） |
| total variation loss | 全变分损失（total variation loss） |
| total variation denoising | 全变分去噪（total variation denoising） |
| Gram matrix | 格拉姆矩阵（Gram matrix） |
| standardization | 标准化（standardization） |
| linear regression | 线性回归（linear regression） |
| shape | 形状（shape） |
| hybrid programming | 混合式编程（hybrid programming） |

## 线性代数（第 33 章）

条件数、对称、海森矩阵、点积已在上面，这里不重复。海森矩阵不要写成「黑塞」。特征向量（eigenvector）与特征向量（feature vector）同形，靠括注区分。

## 谱与奇异值

| 英文 | 中文 |
|---|---|
| eigenvalue | 特征值（eigenvalue） |
| eigenvector | 特征向量（eigenvector） |
| eigenspace | 特征空间（eigenspace） |
| eigendecomposition | 特征分解（eigendecomposition） |
| spectral decomposition | 谱分解（spectral decomposition） |
| spectral theorem | 谱定理（spectral theorem） |
| singular value | 奇异值（singular value） |
| singular vector | 奇异向量（singular vector） |
| right singular vector | 右奇异向量（right singular vector） |
| left singular vector | 左奇异向量（left singular vector） |
| singular value decomposition, SVD | 奇异值分解（singular value decomposition, SVD） |
| compact SVD | 紧 SVD（compact SVD） |
| thin SVD | 薄 SVD（thin SVD） |
| truncated SVD | 截断 SVD（truncated SVD） |
| dyad | 并矢（dyad） |
| Moore–Penrose pseudoinverse | Moore–Penrose 伪逆（Moore–Penrose pseudoinverse） |
| Jacobian | 雅可比矩阵（Jacobian） |

## 空间、秩与矩阵类型

| 英文 | 中文 |
|---|---|
| orthogonal | 正交（orthogonal） |
| orthonormal | 标准正交（orthonormal） |
| projection | 投影（projection） |
| orthogonal projection | 正交投影（orthogonal projection） |
| subspace | 子空间（subspace） |
| span | 张成（span） |
| basis | 基（basis） |
| linearly independent | 线性无关（linearly independent） |
| null space | 零空间（null space） |
| kernel (of a linear map) | 核（kernel）；不要写成计算核 |
| column space | 列空间（column space） |
| row space | 行空间（row space） |
| rank | 秩（rank） |
| rank–nullity | 秩–零化度（rank–nullity） |
| stable rank | 稳定秩（stable rank） |
| determinant | 行列式（determinant） |
| trace | 迹（trace） |
| positive definite | 正定（positive definite） |
| positive semidefinite | 半正定（positive semidefinite） |
| normal matrix | 正规矩阵（normal matrix） |
| defective | 亏损（defective） |
| Jordan form | 若当形（Jordan form） |
| invertible | 可逆（invertible） |
| singular matrix | 奇异矩阵（singular matrix）；保留英文，以免与奇异值混淆 |
| identity matrix | 单位矩阵（identity） |
| diagonalizable | 可对角化（diagonalizable） |
| similar | 相似（similar） |
| transpose | 转置（transpose） |
| inverse | 逆（inverse） |
| low-rank | 低秩（low-rank） |
| low-rank adapter | 低秩适配器（low-rank adapter） |
| shear | 剪切（shear） |
| hyperplane | 超平面（hyperplane） |

## 内积、范数与分解

| 英文 | 中文 |
|---|---|
| inner product | 内积（inner product） |
| norm | 范数（norm） |
| Frobenius norm | Frobenius 范数 |
| spectral norm | 谱范数（spectral norm） |
| least squares | 最小二乘（least squares） |
| normal equation | 正规方程（normal equation） |
| QR decomposition | QR 分解（QR decomposition） |
| Gram–Schmidt | Gram–Schmidt 正交化 |
| Gram matrix | 格拉姆矩阵（Gram matrix）；与风格迁移一章同一译名 |
| power iteration | 幂迭代（power iteration） |
| Rayleigh quotient | Rayleigh 商（Rayleigh quotient） |
| Gershgorin disc | Gershgorin 圆盘（Gershgorin disc） |
| pseudospectrum | 伪谱（pseudospectrum） |
| ridge regression | 岭回归（ridge regression） |
| polar factor | 极因子（polar factor） |
| polar decomposition | 极分解（polar decomposition） |
| nuclear norm | 核范数（nuclear norm） |
| leverage score | 杠杆得分（leverage score） |
| sketching | 草图（sketching） |
| range finder | 值域寻找器（range finder） |
| conjugate gradient | 共轭梯度（conjugate gradient） |
| Hessenberg form | Hessenberg 形（Hessenberg form） |
| dynamical isometry | 动力等距（dynamical isometry） |
| spectral gap | 谱隙（spectral gap） |
| matrix completion | 矩阵补全（matrix completion） |
| tensor train | 张量列（tensor train） |
| principal component analysis, PCA | 主成分分析（principal component analysis, PCA） |

## 微积分（第 34 章）

导数、偏导数、梯度、链式法则、自动微分、反向传播、期望、方差、学习率、条件数、海森矩阵、鞍点已在上面。海森矩阵不要写成「黑塞」。概率里的 score function 是得分函数，不是注意力的得分。这里的重参数化不是结构重参数化。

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
| Rayleigh quotient | Rayleigh 商（Rayleigh quotient）；与线性代数章同一译名，不写成「瑞利商」 |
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

## 优化（第 35 章）

动量、海森矩阵、鞍点、牛顿法、条件数、稳定性边界、驻点、下降引理、L-光滑已在上面。海森矩阵不要写成「黑塞」。稳定性边界不要写成「稳定性边缘」。

| 英文 | 中文 |
|---|---|
| convexity / convex set / convex function | 凸性（convexity）/ 凸集（convex set）/ 凸函数（convex function） |
| strongly convex | 强凸（strongly convex） |
| iterate | 迭代点（iterate） |
| minimizer | 极小化点（minimizer） |
| noise floor / noise ball | 噪声底（noise floor）/ 噪声球（noise ball） |
| heavy-ball momentum | 重球动量（heavy-ball momentum） |
| quasi-Newton | 拟牛顿法（quasi-Newton） |
| trust region | 信赖域（trust region） |
| line search / backtracking | 线搜索（line search）/ 回溯（backtracking） |
| Armijo condition | Armijo 条件（Armijo condition） |
| sharpness | 锐度（sharpness） |
| mode (eigenmode) | 模态（mode） |
| contraction factor | 收缩因子（contraction factor） |
| duality / dual function | 对偶（duality）/ 对偶函数（dual function） |
| strong / weak duality | 强对偶（strong duality）/ 弱对偶（weak duality） |
| duality gap | 对偶间隙（duality gap） |
| Lagrangian | 拉格朗日函数（Lagrangian） |
| KKT conditions | KKT 条件（KKT conditions） |
| complementary slackness | 互补松弛（complementary slackness） |
| constraint qualification | 约束规范（constraint qualification） |
| Slater's condition | Slater 条件（Slater's condition） |
| projected gradient descent, PGD | 投影梯度下降（projected gradient descent, PGD） |
| proximal operator | 近端算子（proximal operator） |
| soft-thresholding | 软阈值（soft-thresholding） |
| probability simplex | 概率单纯形（probability simplex） |
| convex conjugate | 凸共轭（convex conjugate） |
| Fenchel duality | Fenchel 对偶（Fenchel duality） |
| water-filling | 注水（water-filling） |
| epigraph / sublevel set | 上图（epigraph）/ 下水平集（sublevel set） |
| Jensen's inequality | Jensen 不等式（Jensen's inequality） |
| Polyak–Łojasiewicz condition | Polyak–Łojasiewicz 条件（Polyak–Łojasiewicz condition） |
| conditioning | 条件性（conditioning） |
| machine epsilon / unit roundoff | 机器精度（machine epsilon）/ 单位舍入（unit roundoff） |
| catastrophic cancellation | 灾难性相消（catastrophic cancellation） |
| Hilbert matrix | 希尔伯特矩阵（Hilbert matrix） |
| interior-point method | 内点法（interior-point method） |
| ADMM | 交替方向乘子法（alternating direction method of multipliers, ADMM） |
| mirror descent | 镜像下降（mirror descent） |
| Bregman divergence | Bregman 散度（Bregman divergence） |
| Gauss–Newton matrix | 高斯–牛顿矩阵（Gauss–Newton matrix） |
| interpolation (optimization regime) | 插值（interpolation） |
| Chebyshev polynomial | 切比雪夫多项式（Chebyshev polynomial） |
| ISTA | ISTA（迭代收缩阈值算法，iterative shrinkage-thresholding algorithm） |
| lasso / sparsemax | 不译 |
| bias correction | 偏差校正（bias correction） |
| feasible set | 可行集（feasible set） |
| active constraint | 起作用约束（active constraint） |
| normal cone | 法锥（normal cone） |

## 概率与统计学习（第 36 章）

概率、随机变量、期望、方差、最大似然、独立同分布、密度、蒙特卡洛、重要性采样、估计量、先验、后验、似然已在上面。估计量的 bias 译作偏差；神经网络的 bias 仍用偏置。潜变量（latent variable）是本章的主译名。

| 英文 | 中文 |
|---|---|
| statistical learning | 统计学习（statistical learning） |
| probability mass function, pmf | 概率质量函数（probability mass function, pmf） |
| cumulative distribution function, CDF | 累积分布函数（cumulative distribution function, CDF） |
| quantile | 分位数（quantile） |
| inverse-transform sampling | 逆变换采样（inverse-transform sampling） |
| atom / point mass | 原子（atom）/ 点质量（point mass） |
| Markov's inequality | 马尔可夫不等式（Markov's inequality） |
| Chebyshev's inequality | 切比雪夫不等式（Chebyshev's inequality） |
| law of total expectation | 全期望定律（law of total expectation） |
| covariance / covariance matrix | 协方差（covariance）/ 协方差矩阵（covariance matrix） |
| Bernoulli / binomial / Poisson | 伯努利（Bernoulli）/ 二项（binomial）/ 泊松（Poisson） |
| categorical / multinomial | 类别分布（categorical）/ 多项分布（multinomial） |
| exponential family | 指数族（exponential family） |
| natural parameter | 自然参数（natural parameter） |
| sufficient statistic | 充分统计量（sufficient statistic） |
| log-partition function | 对数配分函数（log-partition function） |
| conjugate prior | 共轭先验（conjugate prior） |
| central limit theorem, CLT | 中心极限定理（central limit theorem, CLT） |
| bias–variance decomposition | 偏差–方差分解（bias–variance decomposition） |
| hypothesis test / p-value | 假设检验（hypothesis test）/ p 值（p-value） |
| confidence interval | 置信区间（confidence interval） |
| bootstrap | 自助法（bootstrap） |
| Fisher information | 费舍尔信息（Fisher information） |
| Cramér–Rao bound | Cramér–Rao 界（Cramér–Rao bound） |
| MAP estimation | 最大后验估计（MAP estimation） |
| latent variable | 潜变量（latent variable） |
| Gaussian mixture model, GMM | 高斯混合模型（Gaussian mixture model, GMM） |
| evidence lower bound, ELBO | 证据下界（evidence lower bound, ELBO） |
| responsibility | 责任（responsibility） |
| rejection sampling | 拒绝采样（rejection sampling） |
| Markov chain Monte Carlo, MCMC | 马尔可夫链蒙特卡洛（Markov chain Monte Carlo, MCMC） |
| variational inference, VI | 变分推断（variational inference, VI） |
| concentration inequality | 集中不等式（concentration inequality） |
| uniform convergence | 一致收敛（uniform convergence） |
| Rademacher complexity | Rademacher 复杂度（Rademacher complexity） |
| VC dimension | VC 维（VC dimension） |
| naive Bayes | 朴素贝叶斯（naive Bayes） |
| Laplace smoothing | 拉普拉斯平滑（Laplace smoothing） |

## 信息论（第 37 章）

交叉熵、困惑度、奈特已在上面。奈特不要写成「纳特」。信息论里的散度与向量微积分里的散度同形，首次仍给出英文。得分函数沿用微积分章：对数密度对数据点的梯度。

| 英文 | 中文 |
|---|---|
| entropy | 熵（entropy） |
| surprisal | 惊异度（surprisal） |
| KL divergence | KL 散度（KL divergence） |
| mutual information | 互信息（mutual information） |
| lossless compression | 无损压缩（lossless compression） |
| codeword | 码字（codeword） |
| Kraft's inequality | Kraft 不等式（Kraft's inequality） |
| arithmetic coding | 算术编码（arithmetic coding） |
| f-divergence | f-散度（f-divergence） |
| total variation | 全变差（total variation） |
| integral probability metric, IPM | 积分概率度量（integral probability metric, IPM） |
| maximum mean discrepancy, MMD | 最大均值差异（maximum mean discrepancy, MMD） |
| optimal transport | 最优传输（optimal transport） |
| Wasserstein distance | Wasserstein 距离（Wasserstein distance） |
| Sinkhorn | Sinkhorn（不译） |
| Fisher divergence | 费舍尔散度（Fisher divergence） |
| kernel Stein discrepancy, KSD | 核 Stein 差异（kernel Stein discrepancy, KSD） |
| partition function | 配分函数（partition function） |
| energy-based model | 基于能量的模型（energy-based model） |
| data processing inequality | 数据处理不等式（data processing inequality） |
| Fano's inequality | Fano 不等式（Fano's inequality） |
| information bottleneck | 信息瓶颈（information bottleneck） |
| InfoNCE | InfoNCE（不译） |

## 动力学（第 26 章）

得分、流匹配、整流流沿用扩散模型章。Fokker–Planck 里把密度抹平写成输运；最优传输仍写作传输。

| 英文 | 中文 |
|---|---|
| Fokker–Planck equation | Fokker–Planck 方程（Fokker–Planck equation） |
| probability flow | 概率流（probability flow） |
| drift | 漂移（drift） |
| transport（Fokker–Planck 的密度输运） | 输运（transport） |
| optimal transport | 最优传输（optimal transport） |
| score matching | 得分匹配（score matching） |
| denoising score matching | 去噪得分匹配（denoising score matching） |
| conditional flow matching | 条件流匹配（conditional flow matching） |
| marginal velocity | 边缘速度（marginal velocity） |
| stochastic interpolant | 随机插值（stochastic interpolant） |
| neural ODE | 神经常微分方程（neural ODE） |

## 工具、阁楼与附录专题

| 英文 | 中文 |
|---|---|
| serving | 对外服务（serving） |
| Gaussian process | 高斯过程（Gaussian process） |
| hyperparameter optimization | 超参数优化（hyperparameter optimization） |
| random search | 随机搜索（random search） |
| successive halving | 逐次减半（successive halving） |
| recommender system | 推荐系统（recommender system） |
| matrix factorization | 矩阵分解（matrix factorization） |
| implicit feedback | 隐式反馈（implicit feedback） |
| factorization machine | 因子分解机（factorization machine） |

## 语言模型部分

评测里的 score 写作分数（score），不要和注意力或扩散里的得分混用。oracle 在数据、检索与预训练章写作神谕（oracle）；并行章的数值对照写作预言机（oracle）。all-to-all 写作全到全（all-to-all）。

| 英文 | 中文 |
|---|---|
| retrieval-augmented generation, RAG | 检索增强生成（retrieval-augmented generation, RAG） |
| retriever / reranker | 检索器（retriever）/ 重排序器（reranker） |
| evaluation harness | 评测框架（evaluation harness） |
| judge | 评判者（judge） |
| contamination | 污染（contamination） |
| mechanistic interpretability | 机制可解释性（mechanistic interpretability） |
| logit lens | logit 透镜（logit lens） |
| dictionary（稀疏自编码器） | 词典（dictionary） |
| sparse autoencoder, SAE | 稀疏自编码器（sparse autoencoder, SAE） |
| continued pretraining | 继续预训练（continued pretraining） |
| long-context training | 长上下文训练（long-context training） |
| training budget | 训练预算（training budget） |
| collective communication | 集合通信（collective communication） |
| all-reduce / all-to-all | 全归约（all-reduce）/ 全到全（all-to-all） |
| scale-up / scale-out | 纵向扩展（scale-up）/ 横向扩展（scale-out） |
| drafter | 草稿模型（drafter） |
| speculative decoding | 推测解码（speculative decoding） |
| continuous batching | 连续批处理（continuous batching） |
| paged KV | 分页键值（paged KV） |
| prefix caching | 前缀缓存（prefix caching） |
| tensor / pipeline / expert parallelism | 张量并行 / 流水线并行 / 专家并行 |
| multi-head latent attention, MLA | 多头潜在注意力（multi-head latent attention, MLA） |
| learned sparse attention | 学到的稀疏注意力（learned sparse attention） |
