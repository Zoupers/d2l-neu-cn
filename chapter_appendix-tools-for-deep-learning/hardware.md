# 硬件（Hardware）
:label:`sec_hardware_buyers`

大多数读者在手边任何一块图形处理器（graphics processing unit, GPU）上运行本书的笔记本（notebook）：一台
笔记本电脑、一份托管笔记本、一块租来的卡。迟早他们会问是否
该买一台机器，以及买哪一台。假定你想在自己的文档上微调（fine-tuning）一个
80 亿参数（parameter）的语言模型（language model）。规格表列出
几十个数字，看起来最快的卡并不总是一块
根本跑得动你的模型的卡。

三个量几乎决定每一次这样的选择：内存容量、内存
带宽（memory bandwidth），以及计算吞吐（compute throughput）。:numref:`sec_hardware` 解释了它们如何
塑造一台机器的行为；本节问该买什么。方法
是找出限制你的工作负载的那个量，并多买一些它。下面的
机器和价格是截至 2026 年 11 月的快照，将会
变化；方法不会。

**容量决定什么能跑起来。** 训练（training）把权重（weight）、它们的
梯度（gradient）和优化器（optimizer）状态（state）留在内存里，是模型大小的好几倍——要么在分布式数据并行（Distributed Data Parallel, DDP）下跨 GPU 复制，要么在完全分片的数据并行（Fully Sharded Data Parallel, FSDP）和零
冗余优化器（Zero Redundancy Optimizer, ZeRO）下跨 GPU 分片（sharding），我们将在 :numref:`sec_training_systems` 里看到。
放不下的模型跑不起来，无论卡有多快。**带宽
决定模型生成文本有多快。** 每一个新词元（token）都需要读出
该词元用到的每一个权重，加上键值缓存（key–value cache, KV cache），也就是注意力（attention）为所有更早词元保留的键（key）和
值（value）（:numref:`sec_kv-cache`，以及
在对外服务（serving）规模上的 :numref:`sec_model_serving`）。因此

$$
\textrm{decode tokens/s} \lesssim
\frac{\textrm{memory bandwidth}}{\textrm{bytes of active weights and KV cache}}.
$$
:eqlabel:`eq_hardware-buyers-decode`

一旦 8B 模型完成微调、权重被量化（quantization）到 4 位，
它在短上下文（context）下每个词元大约读 4.5 GB，因此一块以
900 GB/s 流式读取的卡，每秒最多生成大约 200 个词元。处理
提示（*预填充*，prefill）和训练一次处理许多词元，并复用它们读出的每一个
权重，因此限制它们的是计算。机器在每一条轴上相差一个数量级，常常方向
相反，因此最好的机器取决于工作负载。

## 工作负载要求（Workload Requirements）

一次购买从工作负载出发，而不是从卡出发。对训练，
问题是峰值内存（:numref:`fig_tools_memory_fit`）放不放得下：

![峰值训练内存，对一个用 Adam 以 BF16 训练的 7B 模型大致按比例：梯度、优化器状态和激活（activation）叠在参数之上，总和必须放进加速器（accelerator）内存，并留出余量。](../img/tools-memory-fit.svg)
:label:`fig_tools_memory_fit`

```{.python .input #hardware-memory-estimate}
def training_memory_gib(parameters_billion, weight_bytes=2,
                        gradient_bytes=2, optimizer_bytes=8,
                        activation_gib=6, workspace_gib=2):
    parameters = parameters_billion * 1e9
    state = parameters * (weight_bytes + gradient_bytes + optimizer_bytes)
    return state / 2**30 + activation_gib + workspace_gib

for b in [0.1, 1, 7]:
    print(f"{b:>4}B params: {training_memory_gib(b):6.1f} GiB")
```

对一个 7B 模型做完整微调大约需要 86 GiB，超过任何消费级
卡所能容纳的。QLoRA :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` 冻结
权重，以 4 位存放它们，并在旁边训练小的适配器（adapter）矩阵。
它把同一份作业的训练状态从 78 GiB 降到大约
4 GiB，因此一些 7B 适配器微调放得进一块 16 GB 卡。对推理（inference），我们
把解码（decode）界限用到本节的每一台机器上：

```{.python .input #hardware-decode-bound}
bandwidth_gbs = {"RTX 5070 Ti": 896, "RTX 3090 (used)": 936,
                 "RTX 5090": 1792, "RTX PRO 6000": 1792,
                 "DGX Spark": 273, "Strix Halo": 256,
                 "M5 Max": 614, "M5 Ultra": 1200, "H100 SXM": 3350}
active_gb = 4.5   # 8B model at 4-bit, including cache traffic
for device, bw in sorted(bandwidth_gbs.items(), key=lambda kv: -kv[1]):
    print(f"{device:>16s}: <= {bw / active_gb:5.0f} tok/s")
```

实际速度取决于计算核（kernel），但该界限常常预言
排序。DGX Spark 和一台 Strix Halo 盒子带宽几乎相同，
解码速率也相近（:numref:`subsec_hardware-buyers-unified`），
尽管 Spark 大约贵一倍，计算也多得多。

![独立 GPU 把不多的容量与很高的带宽配在一起；统一内存机器把这一取舍反过来。租来的数据中心 GPU（H100）位于带宽轴的顶端；菜单上没有任何东西到达右上角，那里容量和带宽都高。](../img/tools-hardware-menu.svg)
:label:`fig_tools_hardware_menu`

:numref:`fig_tools_hardware_menu` 把有代表性的机器放在这两条
轴上。它们形成两族：独立 GPU，快但小；以及
统一内存系统，大但慢。工作站级的 RTX PRO 6000
以高价把二者桥接起来。

## 用于训练的独立 GPU（Discrete GPUs for Training）
:label:`subsec_hardware-buyers-training`

对许多训练和微调工作负载，一块独立的 NVIDIA GPU 提供
高内存带宽和广泛的软件支持，包括本书里的框架（framework）、FlashAttention、量化计算核，以及租来的机器上常见的 CUDA 栈。

### RTX 5070 Ti 与二手 RTX 3090（The RTX 5070 Ti and the Used RTX 3090）

对第一台训练机器，内存容量设定地板。RTX 5070 Ti
（16 GB GDDR7，896 GB/s，300 W）发布时标价 \$749，截至 2026 年 11 月售价
大约 \$1,100–1,300。十六吉字节能跑本书每一个
单 GPU 笔记本，其中最大的峰值接近 13 GiB，并
容纳 7–8B 模型的 QLoRA 微调；一块 12 GB 卡会排除更多
配置。内存价格塑造桌面的其余部分：64 GB DDR5
大约 \$1,000–1,200，差不多和卡一样贵。二手 RTX 3090
（24 GB，936 GB/s，大约 \$1,250–1,450）内存更多、带宽相近，
但它功耗 350 W，没有 FP8 和 FP4 张量核心（tensor core），没有
保修，并且它的二手价格在 2026 年一路上涨。

### RTX 5090 工作站（The RTX 5090 Workstation）

当 16 或 24 GB 太少时，桌面上的下一步是 32 GB。
RTX 5090（32 GB GDDR7，1.79 TB/s，575 W）标价 \$1,999，但截至 2026 年 11 月供应紧张时，新卡售价
大约 \$6,000–8,000。它是最快的消费级卡：大约是 H100 带宽的一半，有 FP8 和 FP4
张量核心，内存足以对最多大约 20 亿
参数做完整微调，以及对最多大约 300 亿参数做 QLoRA 微调。NVIDIA 为它指定 1000 W 的
系统功率，机箱必须带走 575 W 的热量，电路
必须承载整套系统。一套均衡的组装（:numref:`fig_tools_workstation`）
加上一颗 16 核 CPU、64–128 GB 内存和快速 NVMe 存储，总共大约
\$8,500–12,500。

![一套均衡的工作站喂饱 GPU，存放数据和检查点（checkpoint），并在负载下维持供电和散热。](../img/tools-workstation.svg)
:label:`fig_tools_workstation`

多 GPU 消费级系统，常常用两到四块二手 3090 组装，把
内存容量加起来。数据并行（data parallelism）可以在 PCIe 上工作，但消费级主板只提供
一条全带宽插槽，因此组装者使用 Threadripper 或 EPYC 平台以获得
它们的 PCIe 通道，双电源也很常见。自
3090 以来没有消费级卡带 NVLink，因此通信密集的张量并行（tensor parallelism）缩放很差。
短租一台多 GPU 节点（:numref:`sec_cloud_instances`）可以在你购买之前显示
互连带宽是否限制工作负载。

## 用于推理的统一内存机器（Unified-Memory Machines for Inference）
:label:`subsec_hardware-buyers-unified`

![独立 GPU 在系统内存与显存之间复制；统一内存系统共享一个地址空间，但容量和带宽仍是彼此分开的约束。](../img/tools-memory-path.svg)
:label:`fig_tools_memory_path`

第二族机器回答一个不同的问题：不是你能训练多快，而是你能在家里*运行*多大的模型。这些系统让
GPU 直接访问一大池 LPDDR5X，也就是笔记本电脑和
手机的内存，它以 GDDR7 或高带宽显存（high-bandwidth memory, HBM）带宽的一小部分提供容量
（:numref:`fig_tools_memory_path`）。解码界限预言这一取舍：
大模型放得下，但解码很慢。混合专家（mixture of experts, MoE）模型对每个词元
只运行它的少数专家（expert）网络，因此它只读它的
激活参数（active parameters），解码比总大小相近的稠密（dense）模型更快。

:用于本地推理的统一内存机器（截至 2026 年 11 月）
:label:`tab_unified_memory`

| 机器 | 内存 | 带宽 | ≈ 价格 | 备注 |
|---|---|---|---|---|
| AMD Strix Halo 迷你主机（Ryzen AI Max+ 395） | 128 GB | 256 GB/s | \$3,400–4,400 | Framework、GMKtec、Minisforum、Beelink 等；Linux 上的 ROCm 或 Vulkan |
| NVIDIA DGX Spark（GB10） | 64 或 128 GB | 273 GB/s | \$5,000（64 GB，来自 OEM 伙伴），\$6,950（128 GB） | CUDA 原生的 Blackwell；预填充强；最多四台经 ConnectX-7 组成集群 |
| Mac Studio M5 Max | 最多 128 GB | 614 GB/s | 从 \$2,500 起 | MLX 生态；基础型号 36 GB，460 GB/s |
| Mac Studio M5 Ultra | 96–512 GB | 1.2 TB/s | 从 \$5,500 起 | 这一档里内存和带宽最多 |
| MacBook Pro M5 Max | 最多 128 GB | 614 GB/s | 从 \$3,600 起 | 笔记本电脑里的 M5 Max；基础型号 36 GB，460 GB/s |

社区测量大致跟随带宽排序。MoE 模型
gpt-oss-120b 有 1170 亿参数，但每个词元大约只用其中 50 亿。在 llama.cpp
基准测试里，它在 DGX Spark 上大约每秒生成 60 个词元，在
Strix Halo 上大约 50 个，M5 Ultra 的评测者报告用 Ollama
和 MLX 大约 115–120。一个 4 位的稠密
70B 模型每个词元大约读 40 GB，因此仅界限就把它
压在 Spark 和 Strix Halo 上低于每秒 7 个词元，在 M5 Ultra 上低于 30。
机器在预填充上差别更大：在同样的 llama.cpp 基准测试里，
Spark 的张量核心处理一个 2,048 词元的提示，大约比 Strix Halo 快两倍半。软件栈也要紧（Spark 上的 CUDA，
Strix Halo 上的 ROCm 或 Vulkan，Apple 机器上的 MLX），因此去测量
你关心的模型。

## 工作站 GPU（Workstation GPUs）
:label:`subsec_hardware-buyers-top-end`

需要容量和带宽二者的买家，例如要在家里微调一个 70B
模型，会走到工作站级。RTX PRO 6000 Blackwell
装下 96 GB GDDR7，带宽与 5090 的 1.79 TB/s 相同。它于 2025 年以
\$8,565 发布，NVIDIA 商店截至 2026 年 11 月标价 \$16,000。一块
带同样内存的 300 W Max-Q 变体，让四块卡共享一个机箱。
两块卡容纳 192 GB，足以做未量化的 70B 推理和 70B 的 LoRA
微调；四块容纳 384 GB，足以在 4 位下运行数千亿
参数的 MoE 模型。工作站卡在 Ampere
世代之后失去了 NVLink，因此卡之间的流量经 PCIe 5.0 以每个方向大约 64 GB/s
传送，几乎比每块卡自己的内存慢三十倍。
数据并行和流水线并行（pipeline parallelism）的工作负载能容忍这一点；张量
并行会变慢。

面对这样的预算，给替代方案定价。四块卡的 \$64,000
按交易市场价格每小时 \$2，大约能租 32,000 个 H100 小时
（:numref:`tab_cloud_prices`）。一次购买在那些生产小时的租赁
会等于购买价格之后回本：

```{.python .input #hardware-break-even}
purchase = 10500.0                  # an RTX 5090 workstation, Nov. 2026
rental_per_productive_hour = 2.00   # H100 marketplace rate
print(f"{purchase / rental_per_productive_hour:.0f} "
      "productive hours to break even")
```

按每天八个生产小时，5,250 小时大约要 1.8 年，
而家里的机器闲置的时间比主人预期的更多。电费、转售
价值，以及机器之间的速度差别会改变这个计数
（:exref:`ex_hardware-break-even`）。另一边是隐私、没有排队，
以及你可以拆开的硬件的价值。

## 当前数字的来源（Sources for Current Numbers）
:label:`subsec_hardware-buyers-current`

上面的价格会变，更新的测量仍需要
交叉核对。关于组装建议和街头价格，见
[r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)（硬件长帖）
和 [Level1Techs 论坛](https://forum.level1techs.com/)（多 GPU 组装
日志、Strix Halo 笔记）；关于 Strix Halo 盒子、DGX Spark 和
二手服务器的评测，见 [ServeTheHome](https://www.servethehome.com/)；关于可比较的
数字，见
[llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions) 里的基准测试帖，
它们在许多机器上对同一模型文件运行 `llama-bench`。Tim
Dettmers 的[指南](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)，
最后更新于 2023 年，提供的是基于工作负载的方法，而不是
当前零件推荐。许多 GPU 问题的搜索结果是
机器生成的页面，引用估计的或编造的基准测试。信任
数据表、有名有姓的评测者，以及能通过解码界限检查的数字。

## 小结

硬件选择从起约束作用的物理限制出发：内存容量决定什么能跑起来，内存带宽设定自回归（autoregressive）解码速度（把词元生成预言到两倍以内），计算吞吐设定训练和提示预填充的速度。截至 2026 年 11 月，一块 16 GB 的 RTX 5070 Ti（大约 \$1,100–1,300）充当入门独立训练卡，一块 32 GB 的 RTX 5090（大约 \$6,000–8,000）锚定一台对供电和散热要求很高的高端桌面，二手 RTX 3090 用保修和更新的张量格式换来 24 GB 容量。统一内存系统（Strix Halo、DGX Spark 和 Apple 芯片）把这一取舍反过来，以较低带宽提供大容量，使稀疏的混合专家模型尤其有吸引力，而提示预填充把带宽相近的机器区分开。96 GB 的 RTX PRO 6000 这一级工作站卡以五位数价格桥接两族，始终应当对照同等的租用云小时来权衡。给你所依赖的每一个价格标上日期，并对照数据表和一手社区基准测试交叉核对经验数字，而不是合成的搜索页。

## 练习

1. [code] **训练内存。** `training_memory_gib` 对每一个
   参数收取 2 字节权重、2 字节梯度和 8 字节
   优化器状态，并为激活和工作区加上固定量。
    1. 带 Adam 的混合精度（mixed precision）训练，按
       :citet:`Rajbhandari.Rasley.Ruwase.ea.2020` 的计数，每个参数保留 16 字节。`training_memory_gib`
       的默认值漏掉了哪一个张量（tensor），加上它如何改变 7B
       模型的估计？在两种计数下，求出完整
       微调能放进 16、24、32 和 96 GB 卡的最大模型，把
       卡的 GB 当作 GiB。
    1. LoRA :cite:`Hu.Shen.Wallis.ea.2021` 冻结预训练（pretraining）权重
       并在旁边训练小的适配器矩阵。QLoRA
       :cite:`Dettmers.Pagnoni.Holtzman.ea.2023` 还把冻结
       权重以 4 位存放，外加每个参数 0.127 位的量化
       常数。给 `training_memory_gib` 加上一个表示可训练
       参数比例的参数：冻结参数只花费它
       存放的字节，可训练参数仍像以前一样花费权重、梯度和
       优化器状态。对一个 8B 模型、1% 可训练参数以及默认的激活和
       工作区项求值，一次是冻结 bf16 权重的 LoRA，一次是
       QLoRA。两种微调里哪一种放得进一块 16 GB 卡？放得进的那一种里，哪一项
       最大？
    1. 激活项不是常数：它随每步词元数增长。在按块的激活
       检查点（:numref:`subsec_mp-checkpointing`）下，模型只保留
       每个块的输入，每个词元 $d$ 个 bf16 值，加上该块
       重算期间一个
       块的激活，本小题忽略后者。给
       第二小题的 QLoRA 微调赋予 Llama 3.1
       8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 的形状（shape）：32 个宽度
       $d = 4096$ 的块，以及 128,256 个词元的词表（vocabulary）。16 GB 卡留给激活的内存里，每步能放下多少词元？
    1. 输出层还为损失（loss）保留每个词表条目、每个词元一个 bf16 logit。一旦把 logit
       也算进去，每步能放下多少词元？把每个词元的 logit 字节与每个词元的
       块输入字节比较。
   :exlabel:`ex_hardware-training-memory`

1. **上下文长度与解码。** 每一步解码都读取所有更早词元的键值缓存以及权重，这就是定义 `bandwidth_gbs` 的代码对一个 4 位 8B 模型收取
   `active_gb = 4.5` GB 每词元的原因。一个有 $L$ 层、
   $H_\textrm{kv}$ 个维度为 $d_h$ 的键值头（head）的模型，每个上下文词元存放
   $2 L H_\textrm{kv} d_h$ 个值，每个头、每一层一个键和一个
   值（:numref:`sec_kv-cache`）。Llama 3.1 8B
   :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 有 32 层和 8
   个维度为 128 的键值头，并以 bf16 保存它的缓存。
    1. 计算每个词元的缓存字节。`active_gb` 里 0.5 GB 的缓存流量对应怎样的上下文长度？
    1. 在 RTX 5070 Ti 和 M5 Ultra 上，对
       4K、32K 和 128K 词元的上下文给出解码速率的界限，并给出
       每个词元所读字节里缓存所占的份额。在这些上下文里的哪一个，
       权重和缓存仍放得进 16 GB 卡？
    1. 把权重从 bf16 量化到 4 位，把它们的字节
       除以 4。它在 4K 词元时把解码界限抬高多少倍，在 128K 词元时抬高多少倍？这对工作负载使用长上下文的买家意味着什么？
   :exlabel:`ex_hardware-context-decode`

1. **混合专家解码。** 混合专家（MoE）模型存放
   许多专家网络，但对每个词元只运行其中少数，因此一步
   解码只读*激活*参数。取一个 30B-A3B 模型，
   300 亿参数中每个词元激活 30 亿，以及
   一个稠密 30B 模型，二者都是 4 位权重。忽略键值缓存。
    1. 用 :eqref:`eq_hardware-buyers-decode` 对 :numref:`tab_unified_memory` 里的每一台机器，给出两个模型解码速率的界限。哪些
       机器把每个模型解码得快过每秒 20 个词元，这是交互使用的常见
       阈值？
    1. 一个 4 位的稠密 3B 模型每个词元读的字节与
       MoE 一样多。MoE 给买家带来稠密 3B 模型所没有的什么代价？`bandwidth_gbs` 里哪些卡能运行该 MoE？
    1. gpt-oss-120b :cite:`OpenAI.2025` 的模型卡在它的 36 个 MoE 层的专家里计 1147.1 亿
       参数、9.6 亿注意力
       参数，以及 11.6 亿未绑定的嵌入（embedding）和输出
       矩阵参数，二者大小相等。每一层有 128 个专家，其中一个
       词元使用 4 个。专家以 MXFP4、每个参数 4.25 位存放，其余权重以 bf16 存放。给定嵌入查找只读一行，计算一步
       解码所读的字节。对 DGX Spark 和 Strix Halo 给出解码速率的界限，并
       把界限与
       :numref:`subsec_hardware-buyers-unified` 报告的 llama.cpp 速率比较。
    1. DGX Spark 上测得的速率超过你的界限。它背后的 llama.cpp
       模型文件对 1168.3 亿参数占用 59.02 GiB。它的大小对
       专家之外的权重格式意味着什么？重新计算每步解码的字节，以及测得速率达到每一条界限的比例。DGX Spark 与 Strix Halo 之间的比较，对把带宽当作
       解码速度的预言器说明了什么？
   :exlabel:`ex_hardware-moe-decode`

1. [code] **计入运行成本的盈亏平衡。** 计算
   盈亏平衡的代码把 `purchase` 除以
   `rental_per_productive_hour`，也就是自有机器在一个生产小时里所做工作的租赁价格。
    1. 自有机器在每一个生产小时也消耗电力，
       并且事后可以转售。写出购买价格 $C$、转售价值 $R$、负载下的墙功率 $p$、每千瓦时电价 $e$，以及每个
       生产小时租赁价格 $r$ 的盈亏平衡条件，并对生产小时数
       $H$ 求解。
    1. 对
       :numref:`subsec_hardware-buyers-training` 的 RTX 5070 Ti 桌面，按 \$3,000、三年后转售
       价值 \$800、墙上 450 W，对照
       :numref:`tab_cloud_prices` 里每小时 \$0.35 的交易市场 RTX 4090，电价每千瓦时 \$0.20，求 $H$。假定 5070 Ti
       每小时完成一块 4090 工作量的 70%。$H$ 相当于每天八个生产小时的多少年？
    1. 代码把一台 5090 盒子与 H100 级租赁价格比较，这把任一机器上的一小时算作同样多的工作。用
       :numref:`tab_gpu_specs` 估计 H100 在计算受限的训练和带宽受限的解码里每小时多做多少工作。
       对两种工作负载，用
       :numref:`subsec_hardware-buyers-training` 的 5090 组装、取其价格区间中点、不计转售、墙上 900 W，重新计算 $H$。
   :exlabel:`ex_hardware-break-even`

1. **预填充对解码。** ● 一次请求先处理它的提示
   （预填充），然后一个词元一个词元地生成它的回答（解码）。
   :numref:`subsec_hardware-buyers-unified` 报告 gpt-oss-120b
   在 DGX Spark 上大约每秒解码 60 个词元，在 Strix Halo 上大约每秒 50 个。假定预填充在
   DGX Spark 上以每秒 2,400 个提示词元运行，在 Strix Halo 上以每秒 1,000 个提示词元运行，并且每一个
   回答有 500 个词元。
    1. 在两台机器上，计算一次带 500 词元提示的聊天
       请求，以及一次带
       30,000 词元提示的编码代理请求的首词元时间和总时间。对每一种请求，DGX
       Spark 快多少倍？128 GB 的 Spark 大约是一台 Strix Halo 盒子价格的两倍（:numref:`tab_unified_memory`）。对哪一种
       工作负载，更高的价格更容易辩护？
    1. 对 gpt-oss-120b :cite:`OpenAI.2025` 的 51.3 亿激活
       参数，按每个激活参数、每个词元 2 次浮点运算（FLOP）计数，并忽略
       注意力得分（score）的浮点运算。把两个预填充速率都换算成
       持续的 FLOP/s。
    1. 一次以 512 个词元为块处理提示的预填充，对块里某个词元用到的每一个权重，每个块读一次。
       假定每个词元从 128 个专家里均匀随机地挑选一层的 4 个专家，
       并与其他词元独立。一个块平均读取一层的多少个
       不同专家？用问题 :exref:`ex_hardware-moe-decode`c 的核算计算
       一个块所读的字节，并用每台机器的带宽给出预填充速率的界限。哪一台机器能以 512 个词元的块达到它所假定的
       预填充速率？这对 DGX Spark 测量的块大小意味着什么？
    1. 以 2,048 个词元为块时，DGX Spark 预填充的带宽界限如何变化？为什么 MoE 模型在预填充变成计算受限之前，需要比具有相同激活参数的稠密模型更长的块？

1. [extended] **校准解码界限。** ●● 小结声称
   :eqref:`eq_hardware-buyers-decode` 把生成速度预言到
   两倍以内。在你能接触到的硬件上检验这一说法，并用一个校准过的模型替换该界限。笔记本电脑 CPU 就够，因为
   llama.cpp 能在 CPU 上运行。
    1. 测量你的机器在一次大型
       流式复制上维持的带宽，并与它数据表上的带宽比较。
    1. 用 llama.cpp 的 `llama-bench` 测量至少六种跨越模型大小和权重格式的配置的解码速率，
       例如 1B、3B 和 8B 参数、4 位和
       8 位的稠密模型，以及一个 MoE 模型。从每种
       配置的参数计数和格式计算它每个词元所读的字节，并把测得的速率对界限作图。
    1. 拟合模型
       $1/\textrm{rate} = t_0 + \textrm{bytes}/(\eta \beta)$，其中 $\beta$
       是第一小题的带宽，以估计解码达到的带宽比例
       $\eta$ 以及每个词元的固定时间
       $t_0$。哪些配置偏离拟合最多，
       为什么？
    1. 预言一种拟合没有用过的配置的解码速率，以及一种在 16K 词元上下文下的配置，加上
       问题 :exref:`ex_hardware-context-decode` 的缓存字节。测量二者，并
       把你的预言误差与小结里的两倍，以及与
       :numref:`subsec_hardware-buyers-current` 的来源里针对你的硬件公布的数字比较。

[讨论](https://d2l.discourse.group/t/36844)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.4]{.kicker}

硬件：内存容量、带宽界限、统一内存与总拥有成本（Hardware: Memory Capacity, Bandwidth Bounds, Unified Memory, and TCO）<br>**训练内存预算 · 解码带宽界限 · 独立 GDDR7 GPU · 统一 LPDDR5X · MoE 算术 · 租对买的盈亏平衡**
:::
:::

::: {.slide title="三个量决定每一次硬件购买（Three Quantities Decide Every Hardware Purchase）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 内存容量（GB / GiB）：** 决定**什么能跑起来**——如果 $16N$ 的训练状态或推理权重加键值缓存超过内存/显存，FLOP/s 就无关紧要。
- **2. 内存带宽（GB/s 或 TB/s）：** 决定**模型生成词元有多快**（$\text{tok/s} \lesssim \beta / B_{\text{active}}$）。
- **3. 计算吞吐（TFLOP/s）：** 决定**训练和提示预填充的速度**，那里权重在数百个词元上被复用。
:::

::: {.col .fig .big}
@fig:ch39-tools-three-hw-axes
:::
:::
:::

::: {.slide title="训练中的内存容量约束（The Memory Capacity Constraint in Training）"}
[容量预算]{.kicker}

为什么训练或完整微调需要比加载同一模型做推理多 $4\times\text{--}8\times$ 的内存？

::: {.cols .vc}
::: {.col}
- **混合精度 Adam 状态（$16\text{ B/param}$）：**
  - BF16 参数（$2\text{ B}$）+ BF16 梯度（$2\text{ B}$）。
  - FP32 主权重（master weight）（$4\text{ B}$）+ Adam 的两个 FP32 矩 $m, v$（$8\text{ B}$）。
  - 没有单独的主副本时（$12\text{ B/param}$），仅状态就已经是 BF16 模型大小的 $6\times$。
- **激活与工作区：** 为反向传播（backpropagation）保存的前向激活（随批量 $\times$ 序列长度缩放），加上 cuBLAS/cuDNN 临时工作区，再叠上若干 GiB。
:::

::: {.col .fig}
![](../img/tools-memory-fit.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="按模型规模估计峰值训练内存（Estimating Peak Training Memory by Model Scale）"}
[完整微调对 QLoRA]{.kicker}

我们的定容函数把参数状态（没有主权重时 $12\text{ B/param}$，有主权重时 $16\text{ B/param}$）加上激活和工作区开销：

::: {.cols .vc}
::: {.col}
- **完整的 7B 微调（$\approx 86\text{--}112\text{ GiB}$）：** 超过每一块消费级桌面 GPU（$16\text{--}32\text{ GB}$）。
- **QLoRA 如何把 7B–8B 放进一块 16 GB 卡：**
  - 以 4 位 NormalFloat 冻结基础权重（$\sim 0.52\text{ B/param} \approx 4\text{ GiB}$，对 8B）。
  - 在约 $1\%$ 的参数上训练低秩适配器（low-rank adapter）（$\approx 0.08\text{B} \times 12\text{ B} \approx 1\text{ GiB}$），给激活和 logit 留下约 $11\text{ GiB}$。
:::

::: {.col .fig}
@hardware-memory-estimate
:::
:::
:::

::: {.slide title="自回归解码的带宽界限（The Autoregressive Decode Bandwidth Bound）"}
[推理屋顶线]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{decode tokens/s} \lesssim \frac{\beta}{B_w + B_{\text{kv}}(n)}$$

- **算例（4 位的 8B 稠密模型）：** 流过 $B_w = 4.0\text{ GB}$ 的权重，加上 $B_{\text{kv}} \approx 0.5\text{ GB}$ 的 4K BF16 键值缓存（合计 $4.5\text{ GB/token}$）。
- **计算为何闲着：** 在 $4.5\text{ GB}$ 上执行 $16\text{ GFLOPs}$ 得到 $I \approx 3.5\text{ FLOP/B}$——比 GPU 脊点（ridge point）低 $40\times\text{--}85\times$。
:::

::: {.col .fig}
@fig:ch39-tools-decode-intensity
:::
:::
:::

::: {.slide title="按解码带宽界限给硬件排序（Ranking Hardware by the Decode Bandwidth Bound）"}
[带宽排序]{.kicker}

把 $\beta / (4.5\text{ GB})$ 用到消费级独立卡、统一内存盒子和一块数据中心 H100 上，把生成速度预言到两倍以内：

@-hardware-decode-bound

::: {.cols .vc}
::: {.col}
- **带宽设定上限：**
  - 一块 H100 SXM（$3{,}350\text{ GB/s}$）把解码限制在 $\le 744\text{ tok/s}$。
  - 一块 RTX 5090 或 PRO 6000（$1{,}792\text{ GB/s}$）达到 $\le 398\text{ tok/s}$。
  - 一台 DGX Spark（$273\text{ GB/s}$）和一台 Strix Halo（$256\text{ GB/s}$）都封顶在大约 $\le 57\text{--}61\text{ tok/s}$，尽管 Spark 贵一倍，计算也多得多。
:::

::: {.col .narrow}
@!hardware-decode-bound
:::
:::
:::

::: {.slide title="长上下文如何把瓶颈移到键值缓存（How Long Contexts Shift the Bottleneck to KV Cache）"}
[长上下文算术]{.kicker}

::: {.cols .vc}
::: {.col}
$$B_{\text{kv}}(n) = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot 2\text{ B} \cdot n$$

- **Llama 3.1 8B（$128\text{ KiB/token}$）：** 键值缓存从 $4\text{K}$ 时的 $0.5\text{ GB}$（流量的 $11\%$）长到 $32\text{K}$ 时的 $4.0\text{ GB}$（$50\%$），再到 **$128\text{K}$ 时的 $16.0\text{ GB}$**（流量的 $80\%$，溢出一块 16 GB 卡）。
- **只量化权重的收益递减：** 4 位权重在 $4\text{K}$ 上下文把解码加快 $3.6\times$，但在 $128\text{K}$ 只加快 $1.6\times$，除非键值缓存也被量化。
:::

::: {.col .fig}
@fig:ch39-tools-kv-context-growth
:::
:::
:::

::: {.slide title="本地硬件的两族（Two Families of Local Hardware）"}
[硬件格局]{.kicker}

把机器画在**内存容量**（横轴）对**内存带宽**（纵轴）上，会显出一道鲜明的架构分裂：

::: {.cols .vc}
::: {.col}
- **独立消费级 GPU（左上）：** 把极快的 GDDR6X/GDDR7（$896\text{--}1792\text{ GB/s}$）与不多的容量（$16\text{--}32\text{ GB}$）配在一起。对训练和小/中模型很快。
- **统一内存系统（右下）：** 把巨大的 LPDDR5X 容量（$64\text{--}512\text{ GB}$）与较低带宽（$256\text{--}1200\text{ GB/s}$）配在一起。以较低词元速率在本地运行巨大模型。
- **工作站与数据中心卡（带宽轴顶端）：** RTX PRO 6000（$96\text{ GB}$，$1.79\text{ TB/s}$）和租来的 H100（$80\text{ GB}$，$3.35\text{ TB/s}$）在中等容量下最快，价格是五位数；没有任何东西到达右上角。
:::

::: {.col .fig}
![](../img/tools-hardware-menu.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="入门独立训练 GPU：5070 Ti 对二手 3090（Entry Discrete Training GPUs: 5070 Ti vs. Used 3090）"}
[16 GB 到 24 GB 桌面卡]{.kicker}

::: {.cols .vc}
::: {.col}
- **新的 RTX 5070 Ti（16 GB GDDR7，$896\text{ GB/s}$）：** 能跑每一个单 GPU 的 D2L 笔记本（$< 13\text{ GiB}$）、7B–8B 的 QLoRA，以及原生 Blackwell **FP8/FP4** 张量核心，功耗 $300\text{ W}$，带零售保修。
- **二手 RTX 3090（24 GB GDDR6X，$936\text{ GB/s}$）：** 用更新的 FP8/FP4 支持和保修，换来相近街头价格下 **$+8\text{ GB}$ 额外显存**（约 $\sim\$1{,}250\text{--}1{,}450$）。
:::

::: {.col .fig .big}
@fig:ch39-tools-5070ti-vs-3090
:::
:::
:::

::: {.slide title="高端桌面训练：RTX 5090 工作站（High-End Desktop Training: The RTX 5090 Workstation）"}
[均衡的系统设计]{.kicker}

升到 **32 GB GDDR7、$1.79\text{ TB/s}$**（RTX 5090，2026 年 11 月街头价格 $\approx \$6{,}000\text{--}8{,}000$）支持最多约 $2\text{B}$ 参数的完整微调，以及最多约 $30\text{B}$ 的 QLoRA：

::: {.cols .vc}
::: {.col}
- **热与电的包络：** GPU 单独就要耗散 **$575\text{ W}$**；NVIDIA 指定 **$1000\text{ W}$** 电源、高风量机箱，以及专用的墙上电路容量。
- **喂饱 GPU（整套组装约 $\approx \$8{,}500\text{--}12{,}500$）：** 配一颗 16 核 CPU、$64\text{--}128\text{ GB}$ DDR5 内存，以及快速的 PCIe Gen4/5 NVMe SSD，使数据加载和检查点从不拖住计算。
- **消费级多 GPU 的限度：** 自 3090 以来没有消费级卡带 NVLink，桌面主板也很少在没有 Threadripper/EPYC 平台的情况下提供多条完整的 x16 PCIe 通道。
:::

::: {.col .fig}
![](../img/tools-workstation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="统一内存架构：容量压过带宽（Unified-Memory Architecture: Capacity Over Bandwidth）"}
[本地大模型推理]{.kicker}

一台迷你主机或 Mac Studio 如何运行一个放不进 RTX 5090 的 70B 或 120B 语言模型？

::: {.cols .vc}
::: {.col}
- **去掉 PCIe 复制瓶颈：** 独立 GPU 经 PCIe 在主机 DDR5 与一小池焊接的 GDDR7 显存之间复制张量。
- **共享的 LPDDR5X 内存池：** 统一内存系统把 CPU 和 GPU 核心都直接接到一大池宽总线 LPDDR5X（$64\text{--}512\text{ GB}$）。
- **物理取舍：** 你得到比桌面 GPU 多 $4\times\text{--}16\times$ 的内存容量，带宽则是 RTX 5090 内存带宽的 $15\%\text{--}65\%$。
:::

::: {.col .fig}
![](../img/tools-memory-path.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="比较统一内存系统（2026 年 11 月）（Comparing Unified-Memory Systems (Nov 2026)）"}
[统一内存菜单]{.kicker}

::: {.cols .vc}
::: {.col}
- **$256\text{--}273\text{ GB/s}$ 档（128 GB）：** AMD Strix Halo（约 $\sim\$3.4\text{K--}4.4\text{K}$）提供成本最低的 128 GB 盒子，而 NVIDIA DGX Spark（$\$5\text{K--}7\text{K}$）加上原生 CUDA 和快 $2.4\times$ 的提示预填充。
- **$614\text{--}1{,}200\text{ GB/s}$ 档（Apple 芯片）：** Mac Studio / MacBook Pro M5 Max（$128\text{ GB}$，$614\text{ GB/s}$）和 M5 Ultra（最多 $512\text{ GB}$，$1.2\text{ TB/s}$）把统一内存解码带宽翻倍或翻两番。
:::

::: {.col .fig .big}
@fig:ch39-tools-unified-memory-tiers
:::
:::
:::

::: {.slide title="混合专家（MoE）为何在统一内存上出色（Why Mixture-of-Experts (MoE) Shines on Unified Memory）"}
[稠密对稀疏解码]{.kicker}

::: {.cols .vc}
::: {.col}
- **稠密 70B（4 位，每个词元约读 $\sim 40\text{ GB}$）：** 放得进 128 GB 统一内存，但每个词元读 $40\text{ GB}$，在 Strix Halo / Spark（$256\text{--}273\text{ GB/s}$）上爬到 $< 7\text{ tok/s}$。
- **MoE `gpt-oss-120b`（总计 117B，每个词元激活 5.1B）：** 需要约 $\sim 59\text{ GiB}$ 容量放下全部专家，但每个词元只读 **$\sim 3\text{--}3.5\text{ GB}$**——在 Strix/Spark 上以 **$50\text{--}60\text{ tok/s}$** 解码，在 M5 Ultra 上以 **$115\text{--}120\text{ tok/s}$** 解码。
:::

::: {.col .fig .big}
@fig:ch39-tools-dense-vs-moe-decode
:::
:::
:::

::: {.slide title="预填充计算区分带宽相等的机器（Prefill Compute Separates Equal-Bandwidth Machines）"}
[提示处理对解码]{.kicker}

::: {.cols .vc}
::: {.col}
- **短聊天（500 词元提示 + 500 词元回答）：** 解码带宽占主导，因此 DGX Spark（$273\text{ GB/s}$）和 Strix Halo（$256\text{ GB/s}$）在相近时间里完成（$8.5\text{ s}$ 对 $10.5\text{ s}$）。
- **30,000 词元的编码代理提示：** 预填充是计算受限的；Spark 的 Blackwell 张量核心以 $2{,}400\text{ tok/s}$ 预填充，对 $1{,}000\text{ tok/s}$，把首词元时间从 **$30.0\text{ s} \to 12.5\text{ s}$** 降下来（快 $2.4\times$）。
:::

::: {.col .fig .big}
@fig:ch39-tools-spark-vs-strix-prefill
:::
:::
:::

::: {.slide title="工作站 GPU 与租对买的盈亏平衡（Workstation GPUs and the Rent-vs.-Buy Break-Even）"}
[总拥有成本]{.kicker}

**RTX PRO 6000 Blackwell** 装下 **96 GB GDDR7、$1.79\text{ TB/s}$**（\$16{,}000，2026 年 11 月）；四块 300 W Max-Q 卡在一个机箱里放下 $384\text{ GB}$，花费 \$64{,}000，由 $64\text{ GB/s}$ 的 PCIe 5.0 相连。购买何时胜过租赁？

::: {.cols .vc}
::: {.col}
- **简单盈亏平衡：** 把一台 \$10{,}500 的 RTX 5090 工作站除以每小时 \$2.00 的交易市场 H100 费率，得到 **$5{,}250$ 个生产小时**（每天 $8\text{ 小时}$、天天如此时约 $\approx 1.8\text{ 年}$）。
- **计入电力、转售和相对速度 $s$ 的完整总拥有成本盈亏平衡：**
  $$H = \frac{C_{\text{buy}} - R_{\text{resale}}}{s \cdot r_{\text{cloud}} - p_{\text{kW}} \cdot e_{\text{kWh}}}$$
  计入 H100 每小时大约做 $1.9\times$（带宽受限解码）到 $4.7\times$（计算受限训练）的工作，以及 $0.9\text{ kW} \times \$0.20/\text{kWh}$ 的电费，把盈亏平衡推到每天 $8\text{ 小时}$ 时**大约 4 年**（解码）或**大约 15 年**（训练）。为隐私、即时访问和折腾硬件而买；为突发规模而租。
:::

::: {.col .fig}
@hardware-break-even
:::
:::
:::

::: {.slide title="核验基准测试并滤掉合成噪声（Verifying Benchmarks and Filtering Out Synthetic Noise）"}
[证据纪律]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{\text{rate}} = t_0 + \frac{\text{bytes read}}{\eta \cdot \beta}$$

- **物理健全性检查：** 任何声称一块 $900\text{ GB/s}$ 的卡以 $45\text{ tok/s}$ 解码一个稠密 $35\text{ GB}$ 模型的博客（$1{,}575\text{ GB/s} > 900\text{ GB/s}$）都违反带宽界限。
- **校准过的仿射模型与一手来源：** 从标准化的 `llama-bench` 讨论、ServeTheHome/Level1Techs 评测和 `r/LocalLLaMA` 日志，拟合每词元开销 $t_0$ 和总线效率 $\eta \in [0.6, 0.85]$。
:::

::: {.col .fig}
@fig:ch39-tools-calibrated-decode-fit
:::
:::
:::

::: {.slide title="概念检查：硬件定容与屋顶线界限（Concept Check: Hardware Sizing and Roofline Bounds）"}
[检查你的理解]{.kicker}

算出这三道硬件定容题：

1. 你想在一块 **16 GB RTX 5070 Ti** 上用 LoRA（$1\%$ 可训练参数、$6\text{ GiB}$ 激活、$2\text{ GiB}$ 工作区）微调 Llama 3.1 8B。标准 LoRA（冻结的 BF16 基础权重）放得下，还是你需要 QLoRA（冻结的 4 位基础权重）？
2. 比较一个稠密 30B 模型和一个 **30B-A3B MoE** 模型（总计 $30\text{B}$ 参数，每个词元激活 $3\text{B}$），二者都量化到 4 位（$0.5\text{ B/param}$）。忽略键值缓存，在 Mac Studio M5 Max（$614\text{ GB/s}$）上解码带宽界限是多少？
3. 为什么 30B-A3B MoE 模型即使每个词元只读 $1.5\text{ GB}$ 权重，也跑不进一块 16 GB RTX 5070 Ti？
:::

::: {.slide title="概念检查：硬件定容与屋顶线界限（续）（Concept Check: Hardware Sizing and Roofline Bounds (cont.)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **标准 BF16 LoRA 放不下：** 仅冻结的 BF16 权重就要 $8\text{B} \times 2\text{ B} \approx 14.9\text{ GiB}$，加上 $1\text{ GiB}$ 适配器状态 $+ 8\text{ GiB}$ 激活/工作区 $\approx 23.9\text{ GiB} > 16\text{ GB}$。**QLoRA 轻松放下：** 4 位基础权重要 $\approx 3.9\text{ GiB} + 0.9\text{ GiB}$ 适配器 $+ 8\text{ GiB} \approx 12.8\text{ GiB} < 16\text{ GB}$。
2. **稠密 30B** 每个词元读 $15\text{ GB}$ $\implies$ $614 / 15 \approx \mathbf{41\text{ tok/s}}$。**30B-A3B MoE** 每个词元读 $1.5\text{ GB}$ $\implies$ $614 / 1.5 \approx \mathbf{409\text{ tok/s}}$（快 $10\times$）。
3. **容量对带宽：** 全部 $30\text{B}$ 参数（$\approx 15\text{ GB}$ 加上键值缓存和运行时缓冲区 $> 16\text{ GB}$）必须留在内存里，因为下一个词元可能路由到任何一个专家。
:::
:::

::: {.slide title="小结：由工作负载驱动的硬件选择（Summary: Workload-Driven Hardware Selection）"}
[要点]{.kicker}

| 工作负载画像 | 起约束作用的物理限制 | 推荐硬件类别（2026 年 11 月） |
| :--- | :--- | :--- |
| **D2L 笔记本与 7B–8B QLoRA** | $\ge 16\text{ GB}$ 显存 + CUDA 软件栈 | **RTX 5070 Ti（16 GB）** 或 **二手 RTX 3090（24 GB）** |
| **桌面训练与 30B QLoRA** | $32\text{ GB}$ 显存 + 高 GDDR7 带宽（$1.79\text{ TB/s}$） | **RTX 5090 工作站**（$1000\text{ W}$ 电源，64–128 GB 内存） |
| **本地 70B–120B MoE 推理（聊天）** | 低购买价格下的 $64\text{--}128\text{ GB}$ 容量 | **AMD Strix Halo（128 GB）** 或 **Mac Studio M5 Max** |
| **本地 70B–120B MoE + 长提示代理** | $128\text{ GB+}$ 容量 + 快预填充 / 更高带宽 | **NVIDIA DGX Spark（128 GB）** 或 **Mac Studio M5 Ultra（最多 512 GB）** |
| **本地 70B LoRA / 未量化 70B** | 完整 $1.79\text{ TB/s}$ 带宽下的 $96\text{--}384\text{ GB}$ | **1–4$\times$ RTX PRO 6000（96 GB）**（先对照租用的 H100 小时定价） |
| **多 GPU 张量并行训练** | 高速 GPU 到 GPU 互连（$450+\text{ GB/s}$） | **租用 NVLink 云节点**（消费级/工作站卡使用 $64\text{ GB/s}$ PCIe） |
:::
