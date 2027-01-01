# 云计算（Cloud Computing）
:label:`sec_cloud_instances`

大多数读者在笔记本电脑、桌面图形处理器（graphics processing unit, GPU），或
Colab 这类托管服务（:numref:`sec_hosted_notebooks`）上运行本书的笔记本（notebook）。迟早
一个项目会超出这三者：预处理跑得比一次托管会话更久，模型（model）
需要 80 GB 加速器（accelerator）内存，或一次实验同时需要几块 GPU。通常的答案是按小时租一台机器，这提出两个
问题。我们该租哪一台机器，一份完成的结果要花多少钱？
以及我们如何在一台随时可能消失的机器上工作？

价格每月都变，因此下面的数字是带日期的例子，不是
目录。有两个想法比它们活得更久。选择机器看的是每一份
完成结果的代价，而不是它的小时价格；租来的实例被当作可丢弃的，在实例被删除之前，把要紧的一切复制到持久
存储。本书自己的笔记本只需要不多的
硬件（hardware）：它们在 24 GB 的 RTX 4090 卡上执行，大多数用不到
8 GB，因此租一块 24 GB 的卡就能跑每一个单 GPU 笔记本。只有
:numref:`chap_performance` 的多 GPU 各节需要不止一块卡。

## 租赁市场（The Rental Market）

### 三类提供方（Three Tiers of Provider）

GPU 租赁由三类公司出售，它们的差别与其说在
硬件，不如说在围绕硬件的东西以及由谁运营
（:numref:`fig_tools_cloud_spectrum`）。

![云选项用托管集成与治理，换取价格分散和运维责任。](../img/tools-cloud-spectrum.svg)
:label:`fig_tools_cloud_spectrum`

* **超大规模云厂商**（hyperscaler），例如 AWS、Google Cloud 和 Microsoft Azure，在完整的云里出售 GPU：身份管理、虚拟网络、托管
  存储，以及每一种相邻服务。它们的按需 GPU 价格
  最高，最大的实例常常需要配额申请或联系销售。它们适合数据已经住在那朵云里的工作、处于
  合规要求之下的工作，以及作为更大托管
  系统一部分的训练（training）。Google 也出租 TPU，它们运行本书的 JAX 代码；一颗 v5e
  芯片截至 2026 年 11 月每小时 \$1.20。
* **GPU 专业厂商**，例如 Lambda、Nebius、Voltage Park 和 CoreWeave，出租
  带快速互连和机器学习（machine learning）镜像的加速器，此外几乎没有别的。截至 2026 年 11 月，这一档里一块 H100 大约每 GPU 小时 \$2–6，
  Lambda、Nebius 和 Voltage Park 让新账户不必联系销售就能启动一块。这一档适合不需要超大规模云厂商其他服务的实质性训练运行。
* **交易市场**，例如 Vast.ai 和 RunPod，汇集许多
  独立运营者的机器，包括大型云不提供的消费级 GPU。它们列出最低的小时价格：截至 2026 年 11 月，一块 RTX 4090
  每小时 \$0.30–0.50，一块 H100 从大约 \$1.80 起。质量随
  挂牌而变。主机可靠性、磁盘速度和网络质量因
  主机而异，代码跑在陌生人的机器上。这对
  课程作业和公开数据没有问题，对任何敏感的东西都不合适，除非
  作业跑在经过审查的数据中心档上，例如 RunPod 的 Secure Cloud。

### 一份带日期的价格快照（A Dated Price Snapshot）

价格随地区、可用性、承诺和主机而变。
:numref:`tab_cloud_prices` 说明各档之间的价差；购买前核对
当前报价。

:GPU 租赁快照，按需，每块 GPU（2026 年 11 月）
:label:`tab_cloud_prices`

| 提供方（档） | 便宜的 GPU 选项 | ≈ \$/小时 | 1× H100 80 GB ≈ \$/小时 |
|---|---|---|---|
| Vast.ai（交易市场） | RTX 4090 24 GB | 0.30–0.50 | 1.80–2.40 |
| RunPod（交易市场） | RTX 4090 24 GB | 0.34–0.89 | 1.99–3.99 |
| Lambda（专业厂商） | A100 40 GB | 1.99 | 3.29–4.29 |
| Nebius（专业厂商） | RTX PRO 6000 96 GB | 1.80 | 4.50 |
| Voltage Park（专业厂商） | H100 80 GB（唯一列出的价格） | 1.99 | 1.99 |
| AWS（超大规模云厂商） | L4 24 GB（g6.xlarge） | 0.80 | 6.88（p5） |
| Azure（超大规模云厂商） | T4 16 GB（NC4as T4 v3） | 0.53 | 6.98（NC40ads H100 v5，94 GB） |
| Google Cloud（超大规模云厂商） | L4 24 GB（g2-standard-4） | 0.71 | ≈ 11（8-GPU A3） |

RunPod 的区间从社区主机到它的数据中心档。Azure 的
单 GPU H100 实例带的是 94 GB 的 H100 NVL。Google Cloud 按需出售
H100 时只作为 8-GPU 机器，按每块 GPU 报价。

有两点限定很重要。第一，多 GPU 节点大致按每块 GPU
线性定价，但互连不是：一台带 NVLink 的 8×H100 机器，与
八块 PCIe 卡是不同的工具，通信密集的训练
（:numref:`sec_training_systems`）会显出差别。第二，更新的并不
总是按单位工作更便宜。B200 实例截至 2026 年 11 月大约每
GPU 小时 \$7–14，只有当作业用上它们更大的内存和 FP8/FP4 吞吐时才划算。

### 每一份完成结果的代价（Cost per Completed Result）

小时价格是一笔更大总和里最显眼的一项，这笔总和还包括
准备时间、你调试时的空闲时间、运行之后仍在计费的存储、数据出站流量，以及工程时间。一块更快、更贵的 GPU
因此可以降低一次*完成的*实验的代价。下面的模型问：当作业在最慢的一块上要八小时时，三块交易市场 GPU 里哪一块最便宜地完成它。用你自己的假设计算一遍：

```{.python .input #cloud-instances-cost-model}
import numpy as np

gpu = ["RTX 4090", "A100 80GB", "H100"]
gpu_per_hour = np.array([0.40, 1.20, 2.50])   # marketplace, November 2026
relative_speed = np.array([1.0, 1.6, 3.0])    # measure for your workload!
setup_hours = np.array([0.5, 0.5, 0.5])
storage_and_egress = np.array([2.0, 2.0, 2.0])
engineer_per_hour = 60.0

wall_hours = 8.0 / relative_speed
invoice = (wall_hours + setup_hours) * gpu_per_hour + storage_and_egress
complete = invoice + setup_hours * engineer_per_hour
for row in zip(gpu, np.round(wall_hours, 1), np.round(invoice, 2),
               np.round(complete, 2)):
    print(row)
```

账单分别是 \$5.40、\$8.60 和 \$9.92，因此账单偏向
便宜的卡。工程师半小时的时间把总额带到
\$35.40、\$38.60 和 \$39.92，接近得多，但顺序相同。如果
慢卡比快卡多需要一轮半小时的调试，它的
总额会升到 \$65 以上，顺序就会反转，因此调试轮数
和小时价格一样属于成本模型。工作负载的大小
更要紧：对一个 7B 模型做 LoRA 微调（fine-tuning）可能在一块
消费级 GPU 上花几个小时，而预训练（pretraining）一个小语言模型（language model）可能要几千
GPU 小时。在比较小时价格的微小差别之前，先估计工作负载。

有两项代价容易被忽略：

* **竞价与可中断容量**（spot and interruptible capacity）常常打对折或更多，
  适合能干净地做检查点（checkpoint）并恢复的作业
  （:numref:`sec_training_systems`），不适合交互会话或
  未做检查点的运行。AWS 提前两分钟警告，Google Cloud
  默认允许最多 30 秒的关机时段，而 Vast.ai
  的可中断实例一旦被出价超过就会停止，杀掉它的进程。在长时间运行之前测试恢复，而不是在运行期间。
* **出站流量费。** 截至 2026 年 11 月，AWS 和 Azure 对每月前 100 GB 之外发往互联网的数据，大约每
  GB 收 \$0.09。
  一个月里每天从云端下载一份 140 GB 的检查点大约花费 \$370，超过
  全天候运行一块交易市场 RTX 4090（720 小时按 \$0.44，
  大约 \$320）。把数据和计算放在同一地区，并且当
  工作流搬动大型产物时，优先选择不收取出站流量费的
  提供方，RunPod 是其中之一。

## 在租来的机器上工作（Working on a Rented Machine）

### 实例准备与检查（Instance Setup and Checks）

一台新实例是一台未知的机器，在它上面的最初几分钟决定
一次长时间运行能否被信任。从提供方当前的
深度学习（deep learning）镜像开始，驱动、CUDA 和容器运行时
已预装；裸操作系统镜像需要准备，而且这些准备以后还必须能复现。用 :numref:`sec_interactive_development` 的 SSH 隧道连接，
它在每一家提供方上都同样工作，或用 VS Code Remote SSH。把
长时间作业放在 `tmux` 下运行，使 SSH 断开不会杀掉训练，并
先检查机器：

```bash
nvidia-smi                 # driver ok? expected GPU? memory free?
df -h                      # scratch disk has room for data + checkpoints?
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

一次短的冒烟测试（smoke test）——一个批量（batch）穿过模型，以及一份检查点写出
并读回——能发现提供方健康指示器漏掉的问题：
损坏的驱动、满的磁盘、只读挂载，以及流得太慢、喂不饱 GPU 的数据集（dataset）。

### 可丢弃的实例，持久的结果（Disposable Instances, Durable Results）

租来的实例可能被抢占、崩溃，或被误删，而
上面的工作必须在这三种情况下都存活。

![配置算力、安全连接、把检查点写到持久存储，并删除虚拟机；在替换机器上从该存储恢复。](../img/tools-cloud-lifecycle.svg)
:label:`fig_tools_cloud_lifecycle`

:numref:`fig_tools_cloud_lifecycle` 里的工作流把机器的寿命
与工作的寿命分开。代码存在 Git 里，并
克隆到实例上。数据和检查点按作业控制的日程复制到持久对象
存储（S3、GCS，或提供方的卷产品）。丢掉实例
于是最多损失自上一次
检查点以来的工作，替换机器从存储恢复。

实验结束时，删除一切仍在计费的东西：实例、它的
磁盘和快照、保留的 IP 地址，以及过期的桶。第一天就设好计费
告警。空闲的 GPU 与忙碌的 GPU 按同样费率计费。
告警落后于用量，因此账户的 GPU 配额才是限制
凭证泄漏所造成损失的东西。

我们现在可以按一份完成结果的代价选择租来的机器，并
在机器失败时保住工作。一年里大多数日子都忙碌的 GPU，最终租用会比购买更贵，而
:numref:`sec_hardware_buyers` 问该买什么硬件。

## 小结

本书大多数笔记本需要不到 8 GB 的 GPU 内存，每一个单 GPU 笔记本都放得进一块 24 GB 卡，因此实质性的租赁账单主要出现在语言模型规模。云 GPU 市场横跨超大规模云厂商、GPU 专业厂商和交易市场，对同样的硅片给出数倍的价差，同时在托管集成、可靠性和运维信任上差别很大。始终按每一份完成结果的总成本比较机器，而不是只看小时标价，并计入准备、调试轮次、持久存储、数据出站流量和工程时间。竞价容量为做过检查点、可重启的作业削减计算账单，同时仍不适合交互或未做检查点的工作；跨云出站流量费很快就会惩罚反复传输大型检查点。把每一台租来的实例当作可丢弃的：从预构建镜像启动，在 `tmux` 下经 SSH 隧道连接，把检查点流到持久存储，并在运行一结束就删除每一项计费资源。

## 练习

1. [code] **峰值内存与批量大小。** 本书大多数笔记本停留在
   8 GB GPU 内存以下，因此 :numref:`tab_cloud_prices` 里一块 24 GB 卡
   为更大的批量留出空间。在 GPU 上运行
   [:numref:`sec_natural-language-inference-bert`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_bert`]{.content-visible when-profile="staging"} 的编码器（encoder）微调，例如在一份托管
   笔记本里（:numref:`sec_hosted_notebooks`），一次用它的批量大小，
   一次用它的一半。对两次运行，记录
   :numref:`fig_bg_allocator` 里 GPU 内存三种视图各自的峰值。
    1. 三种视图里哪一种决定一次运行能否放进一块卡，
       为什么？
    1. 把该视图的峰值拟合成批量大小的线性函数，并
       预言能放进一块 24 GB 卡和一块 80 GB
       卡的最大批量。截距代表内存的哪一部分？
    1. 用介于你两次运行之间的批量大小，或如果有这样一块卡就用 24 GB 的预言，运行一次，并把测得的峰值与
       线性预言比较。
   :exlabel:`ex_cloud-instances-peak-memory`

1. **信任边界。** 一份微调作业用存放在实例上的访问密钥，从
   对象存储读取它的训练数据，并把
   检查点写到实例的本地磁盘。
    1. 数据是公开数据集，作业跑在交易市场主机上。
       除数据集之外，主机运营者在作业运行期间能读或改什么？其中哪一项即使数据是
       公开的也要紧？为什么加密实例的磁盘并不能保护它们不受
       主机运营者影响？
    1. 数据是一家医院的病历，作业搬到一家
       超大规模云厂商。作业运行期间，哪些方仍能读取数据和
       检查点？除技术控制之外，在病历可以上传之前还必须具备什么？

1. [code] **成本模型里的工程时间。** 在
   `#cloud-instances-cost-model` 里，列 `complete` 把
   `setup_hours * engineer_per_hour` 加到账单上。
    1. 解释为什么只要三块 GPU 的 `setup_hours` 相同，无论
       `engineer_per_hour` 取什么值，这一项都不能改变哪一块 GPU 最便宜。
    1. 等待结果或查看运行的工程师，把 `wall_hours` 的一部分 $f$ 花在上面。把这段时间按
       `engineer_per_hour` 加到 `complete`，并求出 H100 与 RTX 4090 代价相同的 $f$。这个值对应 RTX 4090 上 8 小时运行期间多少分钟的
       关注？
    1. 去掉两项工程项。H100 需要怎样的 `relative_speed`，才能只在账单上与 RTX 4090 持平？
    1. 从 :numref:`tab_cloud_prices` 的一家
       交易市场取得这三块 GPU 今天的按需价格，记下日期，并再次计算
       盈亏平衡分数 $f$。它是否移动超过两倍？
   :exlabel:`ex_cloud-instances-engineering-time`

1. [code] **冒烟测试脚本。** 写一个租来的机器在长时间运行之前必须
   通过的脚本。它在
   `d2l.FashionMNIST` 上训练你选择的一个小模型，并在第一项失败的
   检查处以清楚的消息退出。
    1. 实现四项检查：命令行上点名的加速器
       可见；检查点目录有给定数量的空闲字节；
       一步训练在加速器上运行；以及用 `d2l.save_checkpoint` 写出、用 `d2l.load_checkpoint`
       读回的检查点，精确复现每一个参数和优化器（optimizer）张量（tensor）。
    1. 加上第五项检查，比较数据
       迭代器（data iterator）每秒交出的批量，与模型在已经位于设备（device）上的批量上维持的每秒训练步。为什么这两个
       速率必须分开测量？
    1. 在你自己的机器上诱发每一种失败。请求比
       磁盘所有更多的空闲空间，把检查点目录设为只读，并用每个批量一次 `time.sleep` 拖慢
       迭代器。以非 root 用户运行只读测试，因为 root 忽略目录权限。没有
       这个脚本时，在一次每小时写一次检查点的 8 小时运行里，每一种失败会在何时浮现？其中哪些永远不会
       停掉这次运行？
   :exlabel:`ex_cloud-instances-smoke-test`

1. **NVLink 还是 PCIe。** ● 两家提供方以相同的每 GPU 小时价格提供八块 H100。一个节点用 NVLink 连接 GPU，另一个只经
   PCIe 5.0。一份数据并行（data parallelism）作业训练一个有 $N$ 个参数（parameter）、
   BF16 梯度（gradient）的 Transformer，因此 $S = 2N$ 字节进入通信时间
   （:numref:`sec_multi_gpu`）。每块 GPU 每步处理 $b$ 个词元（token），
   花费 $6Nb$ 次浮点运算（FLOP）（:numref:`sec_scaling-laws`）。把总线带宽
   $1/\beta_\textrm{link}$ 取作名义的单向速率，NVLink 为 450 GB/s，
   PCIe 为 64 GB/s，并让两个节点都维持 H100 稠密 BF16 计算 989 TFLOPS 的 40%。假定通信
   不与计算重叠。
    1. 对 $N = 1.3 \times 10^9$，在
       $b = 16{,}384$ 和 $b = 4{,}096$ 时计算每个节点上的步时间。PCIe
       价格必须下降多大比例，才能在每词元代价上与 NVLink 节点持平？
    1. 通信时间与计算时间之比不依赖于
       $N$，因为二者都与它成比例地增长（:numref:`sec_hardware`）。在每个节点上，求出每块
       GPU、每步的词元数，使通信与计算一样长。
    1. 梯度累积（gradient accumulation）（:numref:`subsec_mp-accumulation`）每
       $N_{\textrm{accumulation}}$ 个微批量（microbatch）通信一次。它如何
       改变你找到的阈值，又改变了训练的什么？

1. **在竞价容量上重启。** ● 一份作业需要 $T$ 小时计算。在
   竞价容量上，中断作为平均间隔
   $M$ 的泊松过程（Poisson process）到来。每一次中断之后，替换实例需要
   $R$ 小时启动，作业从头开始。竞价容量
   花费按需价格的一部分 $q$，重启时间也
   计费。替换实例启动期间不会发生中断，
   完成所需的墙钟时间（wall-clock time）期望是

   $$\mathbb{E}[T_{\textrm{wall}}] = \left(e^{T/M} - 1\right)(M + R).$$

   :numref:`sec_hosted_notebooks` 的问题 :exref:`ex_hosted-notebooks-checkpoint-interval`b
   推导了中断也可以在恢复期间发生时的对应公式。那里因子 $M + R$
   变成 $M e^{R/M}$。
    1. 对 $T = 8$ h、$R = 0.25$ h 和 $q = 0.5$，计算 $M = 24$、$8$ 和 $4$ h 时，竞价成本期望作为按需成本的一部分。
    1. 令 $R \ll M$ 且 $q = 0.5$。证明竞价容量在
       期望上更便宜，恰好当 $T$ 低于 $M$ 的一个固定倍数，并
       计算这个倍数。
    1. 现在让作业在每 $\tau = \sqrt{2 \delta
       M}$ 小时计算之后写一次检查点，也就是问题 :exref:`ex_hosted-notebooks-checkpoint-interval`a 里 :citet:`Young.1974` 的间隔，其中每次
       写入花费 $\delta$ 小时。一次中断只丢失自上一次检查点以来的工作。把
       $\mathbb{E}[T_{\textrm{wall}}]$ 的公式应用到长度为
       $\tau + \delta$ 的一段，并求出对 $\delta = 2$ min、
       $R = 0.25$ h 以及 $M = 24$、$8$、$4$、$2$ 和 $1$ h，竞价容量在期望上更便宜的最大 $q$。
   :exlabel:`ex_cloud-instances-spot-restart`

[讨论](https://d2l.discourse.group/t/36843)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.3]{.kicker}

云计算：GPU 租赁档位、每一份完成结果的代价，以及竞价韧性（Cloud Computing: GPU Rental Tiers, Cost per Completed Result, and Spot Resilience）<br>**超大规模云厂商对专业厂商对交易市场 · 每份结果的代价 · NVLink 对 PCIe · 竞价重启 · 出站流量费 · 可丢弃虚拟机**
:::
:::

::: {.slide title="项目何时超出本地与托管运行时（When a Project Outgrows Local and Hosted Runtimes）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **迫使租用云的三堵墙：** (1) 训练超过 12 小时的托管会话/配额；(2) 完整微调或长上下文（context）需要 $80\text{--}96\text{ GB}$ 高带宽显存（high-bandwidth memory, HBM）；(3) 多 GPU 缩放需要 $450\text{--}900\text{ GB/s}$ 的 NVLink。
- **两条持久的云规则：** 按**每一份完成结果的总成本**选择实例（从不只看小时标价），并把每一台租来的虚拟机当作**可丢弃的**。
:::

::: {.col .fig .big}
@fig:ch39-tools-three-cloud-walls
:::
:::
:::

::: {.slide title="云加速器提供方的三类（Three Tiers of Cloud Accelerator Providers）"}
[租赁市场]{.kicker}

GPU 租赁提供方的差别，与其说在硅片本身，不如说在周围的托管服务、价格分散和运维信任边界：

::: {.cols .vc}
::: {.col}
- **超大规模云厂商（AWS、GCP、Azure）：** 完整的企业云（IAM、VPC、合规、托管存储，GCP TPU 上 v5e 约 $\sim\$1.20/\text{hr}$）；最高的按需 GPU 价格和配额审批。
- **GPU 专业厂商（Lambda、Nebius、Voltage Park、CoreWeave）：** 快速的多 GPU 互连和预构建的机器学习镜像，可自助启动（每块 H100 约 $\sim\$2\text{--}6/\text{hr}$）。
- **交易市场（Vast.ai、RunPod）：** 汇集数据中心和社区主机，包括消费级 RTX 4090（约 $\sim\$0.30\text{--}0.89/\text{hr}$）以及从约 $\sim\$1.80/\text{hr}$ 起的 H100。
:::

::: {.col .fig}
![](../img/tools-cloud-spectrum.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="信任边界、合规与主机隔离（Trust Boundaries, Compliance, and Host Isolation）"}
[安全架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **社区交易市场主机：** 第三方运营者拥有物理和虚拟机监控器的 root 访问；磁盘加密藏不住执行期间必须放在明文内存/显存里的密钥或权重（weight）。
- **经过审查的数据中心与超大规模云厂商：** 对专有权重使用经过审查的档位和短寿命、限定范围的令牌，并在上传受监管数据（HIPAA）之前要求签署法律上的 **BAA**（加上 VPC/KMS 控制）。
:::

::: {.col .fig .big}
@fig:ch39-tools-trust-boundaries
:::
:::
:::

::: {.slide title="带日期的按需 GPU 价格快照（2026 年 11 月）（Dated On-Demand GPU Price Snapshot (Nov 2026)）"}
[市场价差]{.kicker}

::: {.cols .vc}
::: {.col}
- **同样硅片有 $3\times\text{--}5\times$ 的价格分散：** 一块 80 GB H100 在交易市场上租 \$1.80\text{--}3.99/\text{hr}，在 GPU 专业厂商上 \$1.99\text{--}4.50/\text{hr}，在超大规模云厂商上 \$6.88\text{--}11.00/\text{hr}。
- **入门 24 GB 档：** 交易市场 RTX 4090（\$0.30\text{--}0.89/\text{hr}）和超大规模云厂商 L4（\$0.71\text{--}0.80/\text{hr}）以最低账单覆盖单 GPU 微调和评估。
:::

::: {.col .fig .big}
@fig:ch39-tools-price-spread
:::
:::
:::

::: {.slide title="多 GPU 互连为何不是线性定价（Why Multi-GPU Interconnects Are Not Priced Linearly）"}
[互连算术]{.kicker}

::: {.cols .vc}
::: {.col}
$$b_{\text{balance}} = \frac{2(W-1)}{W} \cdot \frac{F \cdot \beta_{\text{link}}}{3} \quad (N\text{ cancels})$$

- **$8\times\text{H100}$ 上的 NVLink（$450\text{ GB/s}$）对 PCIe 5.0（$64\text{ GB/s}$）：** 在持续 $395.6\text{ TFLOP/s}$ 时，NVLink 上通信等于计算发生在 $b_{\text{balance}} \approx 513$ 词元/GPU，PCIe 上则是 $3{,}606$ 词元/GPU（$W = 8$）。
- **在 $b = 4{,}096$ 词元/GPU 时的影响：** NVLink 只增加约 $\sim 13\%$ 开销，而 PCIe 增加 **$88\%$ 开销**，除非被梯度累积摊销。
:::

::: {.col .fig}
@fig:ch39-tools-nvlink-vs-pcie-cloud
:::
:::
:::

::: {.slide title="每一份完成结果的总成本对小时价格（Total Cost per Completed Result vs. Hourly Price）"}
[实验经济学]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Cost} = (T_{\text{wall}} + T_{\text{setup}})p_{\text{gpu}} + C_{\text{store}} + C_{\text{egress}} + (T_{\text{setup}} + f T_{\text{wall}})p_{\text{eng}}$$

- **直接的云账单：** 包括执行墙钟时间 $T_{\text{wall}}$、准备小时 $T_{\text{setup}}$、持久存储 $C_{\text{store}}$（即使停止也计费），以及出站流量 $C_{\text{egress}}$。
- **工程师时间（$p_{\text{eng}}$）：** 准备/调试轮次加上按比例的等待关注 $f \cdot T_{\text{wall}}$，常常超过原始 GPU 账单。
:::

::: {.col .fig}
@fig:ch39-tools-completed-result-cost
:::
:::
:::

::: {.slide title="跨 GPU 档位建模实验成本（Modeling Experiment Cost Across GPU Tiers）" layout="tight"}
[可执行的成本模型]{.kicker}

比较交易市场上的 RTX 4090（\$0.40/\text{hr}）、A100 80 GB（\$1.20/\text{hr}）和 H100（\$2.50/\text{hr}），作业在 4090 上要 8 小时：

::: {.cols .vc}
::: {.col}
- **只看账单：** 4090 胜出（\$5.40 对 \$8.60 和 \$9.92），因为它 $6.25\times$ 更低的小时价格胜过 H100 的 $3\times$ 加速。
- **加上按 \$60/\text{hr} 计的 0.5 小时准备：** 总成本收敛到 **\$35.40 对 \$38.60 对 \$39.92**——固定的准备成本同等地移动三者，差距仍不到 \$5。
:::

::: {.col .fig}
@!cloud-instances-cost-model
:::
:::
:::

::: {.slide title="跨 GPU 档位建模实验成本（代码）（Modeling Experiment Cost Across GPU Tiers (Code)）" layout="tight"}
[可执行的成本模型]{.kicker}

@-cloud-instances-cost-model

:::

::: {.slide title="更贵的 GPU 何时总体上更便宜（When a Pricier GPU Is Cheaper Overall）"}
[盈亏平衡分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 多一轮 30 分钟调试（\$30+）：** 把一次 8 小时的 RTX 4090 运行从 \$35.40 推到 \$65 以上，使 2.67 小时的 H100（\$39.92）便宜得多。
- **2. 7 分钟关注阈值（$f \approx 1.4\%$）：** 因为 H100 节省 $5.33\text{ 小时}$墙钟时间，账单只多 \$4.52，如果等待 8 小时运行哪怕消耗按 \$60/\text{hr} 计的 **$6.8\text{ 分钟}$**工程师关注，H100 就胜出。
:::

::: {.col .fig .big}
@fig:ch39-tools-breakeven-attention
:::
:::
:::

::: {.slide title="竞价与可中断容量的经济学（Spot and Interruptible Capacity Economics）"}
[可抢占算力]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[T_{\text{wall}}] = \left(e^{T/M} - 1\right)(M + R)$$

- **没有检查点时的指数膨胀：** 如果一次 $8\text{ h}$ 运行在泊松中断之后从头重启（$M = 4\text{ h}$，$R = 0.25\text{ h}$），墙钟时间期望达到 $27.2\text{ h}$——即使有 $50\%$ 竞价折扣，也比按需**贵 $1.70\times$**。
- **永远不要在竞价虚拟机上跑未做检查点的作业或现场交互会话。**
:::

::: {.col .fig}
@fig:ch39-tools-spot-blowup
:::
:::
:::

::: {.slide title="检查点如何使竞价容量有利可图（How Checkpointing Makes Spot Capacity Profitable）"}
[有韧性的竞价运行]{.kicker}

当训练脚本每隔 $\tau^* = \sqrt{2\delta M}$ 小时保存一份持续 $\delta$ 的持久检查点时，每一次中断最多丢失 $\tau^*$ 的进度，而不是整次运行：

::: {.cols}
::: {.col}
- **一段的墙钟时间期望：** 长度为 $\tau^* + \delta$ 的每一段，在期望墙钟时间里完成：
  $$\mathbb{E}[T_{\text{seg}}] = \left(e^{(\tau^* + \delta)/M} - 1\right)(M + R)$$
- 因为 $(\tau^* + \delta) / M \ll 1$，指数膨胀消失（$e^x - 1 \approx x + x^2/2$）。
:::

::: {.col}
- **具体影响（$T = 8\text{ h}$，$\delta = 2\text{ min}$，$R = 15\text{ min}$）：**
  - 即使中断平均每 $M = 4\text{ 小时}$到来一次，每隔 $\tau^* \approx 31\text{ 分钟}$做检查点，仍把总开销压得足够小，使竞价实例对任何价格比 $q \lesssim 0.80$ 都比按需更便宜。
:::
:::
:::

::: {.slide title="隐藏的账单：数据出站流量与空闲存储（The Hidden Bill: Data Egress and Idle Storage）"}
[存储与网络成本]{.kicker}

::: {.cols .vc}
::: {.col}
- **出站流量费冲击（$\sim\$0.09/\text{GB}$）：** 30 天里每天从云端下载一次 $140\text{ GB}$ 检查点（$4.2\text{ TB}$）花费 **$\approx\$370$ 出站流量费**——超过整月全天候租用一块交易市场 RTX 4090。
- **三条防御规则：** 把计算和对象存储放在同一云地区，跨云工作流使用零出站流量存储（例如 R2 / RunPod），并立刻删除未挂载的 NVMe 卷。
:::

::: {.col .fig .big}
@fig:ch39-tools-egress-shock
:::
:::
:::

::: {.slide title="第一分钟核验与冒烟测试（First-Minute Verification and Smoke Testing）"}
[实例上手]{.kicker}

::: {.cols .vc}
::: {.col}
- **启动与 shell 检查：** 在 `tmux new -s train` 里开始，运行 `nvidia-smi` 和 `df -h`，并在开始长时间作业之前核验框架的 CUDA 可见性。
- **60 秒自动冒烟测试：** 核验 (1) 空闲 GPU 显存，(2) 可写的检查点挂载（在第 1 小时之前抓住只读磁盘），(3) 一次前向/反向步加上逐位的检查点往返，以及 (4) 数据加载器（data loader）批量/秒 $>$ GPU 步/秒。
:::

::: {.col .fig .big}
@fig:ch39-tools-smoke-test-gates
:::
:::
:::

::: {.slide title="可丢弃的算力，持久的产物（Disposable Compute, Durable Artifacts）"}
[运维生命周期]{.kicker}

把你的研究寿命与任何一台虚拟机的寿命分开：

::: {.cols .vc}
::: {.col}
- **配置并克隆：** 从标准深度学习镜像启动，经 SSH 隧道连接，并 `git clone` 你的仓库。
- **开箱即同步检查点：** 定期把检查点和日志推到持久对象存储（S3、GCS、R2），使丢掉虚拟机最多损失一个检查点间隔。
- **拆除与护栏：** 完成后立刻删除虚拟机、临时磁盘、快照和保留 IP。第一天就设**计费告警**，并把**账户 GPU 配额**收紧，使泄漏的 API 密钥不能在一夜之间拉起 100 块 GPU。
:::

::: {.col .fig}
![](../img/tools-cloud-lifecycle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：云经济学与可靠性（Concept Check: Cloud Economics and Reliability）"}
[检查你的理解]{.kicker}

用这三道题检验你的云系统推理：

1. 在跨批量大小对 BERT 微调做内存剖析时，峰值活跃内存遵循 $M(B) = 1.8\text{ GiB} + 0.15\text{ GiB} \cdot B$，而缓存分配器（caching allocator）的保留池高 $10\%$。$1.8\text{ GiB}$ 截距代表什么，哪一项内存指标决定一次运行是否在 24 GB 卡上内存不足（OOM）？
2. 没有运行前的冒烟测试时，只读的检查点目录（`/mnt/ckpt`）会在一次每小时保存的 8 小时训练运行中何时浮现？把 2 个批量/秒喂给一块能做 10 步/秒的 GPU 的慢网络磁盘呢？
3. 不计工程师时间，H100（\$2.50/\text{hr}）在 `#cloud-instances-cost-model` 里需要怎样的 `relative_speed`，才能只在云账单上与 RTX 4090（\$0.40/\text{hr}）持平？
:::

::: {.slide title="概念检查：云经济学与可靠性（续）（Concept Check: Cloud Economics and Reliability (cont.)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **$1.8\text{ GiB}$ 截距**是与批量无关的内存（参数、梯度、优化器状态和 CUDA 上下文）。**分配器保留/峰值已分配内存对照物理显存**决定内存不足。
2. 只读目录在**运行 1 小时后**第一次保存时崩溃（浪费一小时计算）。慢数据加载器**从不抛出错误**——它以 $20\%$ 利用率无声地饿着 GPU，代价是 $5\times$。
3. 要与 4090 的 \$5.40 账单持平（\$2.00 存储/出站之后 \$3.40 的 GPU 计算），需要 $(8.0 / s + 0.5) \times 2.50 = 3.40$ $\implies$ $8.0 / s = 0.86$ $\implies$ **`relative_speed` $\approx 9.3\times$**。
:::
:::

::: {.slide title="小结：云加速器工程（Summary: Cloud Accelerator Engineering）"}
[要点]{.kicker}

| 决策领域 | 朴素做法 | 系统级做法 |
| :--- | :--- | :--- |
| **提供方档位选择** | 总是选最低的 \$/\text{hr} 挂牌 | 按信任边界匹配档位：公开数据用交易市场，私有/受监管数据用专业厂商/超大规模云厂商 |
| **多 GPU 节点选择** | 以与 NVLink 相同的价格租 PCIe 上的 $8\times\text{H100}$ | 对照每步词元批量 $b$ 核验互连带宽（$450\text{ GB/s}$ NVLink 对 $64\text{ GB/s}$ PCIe） |
| **成本比较** | 比较小时 GPU 租赁价格 $p_{\text{gpu}}$ | 比较**每一份完成结果的代价**，包括墙钟时间、准备/调试轮次、存储、出站流量和工程师时间 |
| **竞价/可中断虚拟机** | 不做检查点就跑长时间作业或交互会话 | 只在有自动检查点（$\tau^* = \sqrt{2\delta M}$）和经过测试的恢复脚本时使用竞价 |
| **数据与检查点传输** | 反复跨云从云端下载 100+ GB 检查点 | 把计算和存储放在同一地区，或使用零出站流量提供方 |
| **实例生命周期** | 只把代码和检查点存在虚拟机本地磁盘上 | 把虚拟机当作可丢弃的：代码用 Git，启动时 `tmux` + 冒烟测试，同步到对象存储，删除全部资源 |
:::
