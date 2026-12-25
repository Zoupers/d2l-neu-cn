# Colab 与 Kaggle（Colab and Kaggle）
:label:`sec_hosted_notebooks`

上一节在你自己的机器上搭起了本书的笔记本（notebook）。许多
读者手边没有一台合适的机器：没有图形处理器（graphics processing unit, GPU）的笔记本电脑、禁止安装软件的学校
电脑，或一台平板。
[Google Colab](https://colab.research.google.com/) 和
[Kaggle](https://www.kaggle.com/code) 为这些读者服务。每一方都在浏览器里、在一台为本次会话借出的虚拟机上打开
笔记本，预装了 Python 和主要框架（framework），并且在用量限制之内，在有空闲时提供一块免费
GPU。

借来的机器提出本地机器不会提出的问题：明天还剩下什么？假定你安装了一个包、下载 Fashion-MNIST，
并训练（training）一个分类器（classifier）一个小时。提供方在你
连接时创建了这台机器，并在会话结束时删除它，或在空闲一段时间之后，或在用量上限处。第二天早上笔记本还在，
连同你保存到持久存储的任何文件。写到本地磁盘上的包、
数据集（dataset）和检查点（checkpoint）都没了。

补救办法是把运行时（runtime）当作可替换的。一份记录了如何
重建其环境、并保存它必须留下的东西的笔记本，可以在 Colab、
Kaggle 和本地内核（kernel）上同样运行，即使提供方更新了它的
软件镜像。下面我们看本书的启动按钮如何到达这两家
提供方、两家提供方有何不同，以及如何写出能在一台新机器上存活的准备单元格。

![托管运行时是临时的；笔记本、数据和检查点只有在我们显式保存时才变得持久。](../img/tools-hosted-lifecycle.svg)
:label:`fig_tools_hosted_lifecycle`

:numref:`fig_tools_hosted_lifecycle` 展示了生命周期。运行时可能在
不活动之后停止、碰到会话上限，或以不同的软件
镜像回来。当笔记本记录了重建运行时所需的一切时，重新运行准备单元格代价很小，而本书的笔记本就是
这样写的。

## 启动本书的笔记本（Launching a Book Notebook）

本书每一页含有代码的页面都显示一个**运行笔记本**控件，
带三个动作：**Colab**、**Kaggle** 和**下载**。该控件
跟随当前框架标签页，并提供该标签页的 PyTorch、TensorFlow 或
JAX 笔记本。当该标签页没有托管笔记本时，例如 MXNet，控件
显示*笔记本不可用*。代码不使用任何框架的页面改为提供
一份 NumPy 笔记本。笔记本住在一条公共 GitHub 分支上的稳定路径，并记录它们所依据的源修订。导入 `d2l` 的
笔记本以一个生成的准备单元格开始。它在兼容时保留
提供方预装的包，在不兼容时安装
本书测试过的版本，并从 GitHub 下载该修订的
`d2l` 辅助模块。

![源页面、生成的笔记本分支和提供方启动是分开的阶段，页面到笔记本的映射是稳定的。](../img/tools-notebook-pipeline.svg)
:label:`fig_tools_notebook_pipeline`

两个启动动作把你的工作放在不同的地方：

* **Colab 打开一个指向 GitHub 的指针。** URL 的形式是
  `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`，
  并且 Colab 每次打开时都从 GitHub 取回笔记本。你
  总是看到当前已发布的版本，但你的编辑不会写
  回去。要留下改动，使用**文件 → 在云端硬盘中保存副本**，或下载
  `.ipynb`。
* **Kaggle 导入一份副本。** 本书把笔记本的原始 URL 传给
  Kaggle 的导入器（`kaggle.com/kernels/welcome?src=...`），它在你的 Kaggle 账户里创建一份
  新的私有笔记本，因此你需要账户才能使用
  它。你的副本独立于本书：本书更新时它不会更新，你通过在 Kaggle 上保存一个版本来留下改动。

两种情况下，启动都指向公共路径上的一份可读笔记本，
你可以在运行之前检查它。对互联网上任何 “Open in Colab”
徽章也这样做：检查它来自哪个仓库，并在用你账户的权限执行别人的代码之前阅读准备
单元格。

## Colab

### 免费档资源（Free-Tier Resources）

Colab 的免费档提供 GPU 和 TPU，但它的
[常见问题](https://research.google.com/colaboratory/faq.html)既不保证
硬件（hardware）也不保证限制：截至 2026 年 11 月，它写明加速器（accelerator）的类型
会随时间变化，用量限制也会波动。一份笔记本最多运行
12 小时，取决于可用性和你的用量，空闲的
运行时会超时。带
16 GB 内存的 T4 是免费用户通常拿到的 GPU，但这不是
服务保证。

菜单显示的是你请求的东西，不是你收到的东西，因此我们用代码检查
运行时：

```{.python .input #hosted-notebooks-resource-check}
import os
import sys
from pathlib import Path

resource = {
    "cpu_count_visible": os.cpu_count(),
    "colab": "google.colab" in sys.modules,
    "kaggle": Path("/kaggle/working").exists(),
}
resource
```

该单元格通过 Colab 在启动时加载的 `google.colab` 模块识别 Colab，并通过
其工作目录识别 Kaggle。对于加速器，PyTorch 报告
`torch.cuda.is_available()` 和 `torch.cuda.get_device_properties(0)`，
TensorFlow 报告 `tf.config.list_physical_devices("GPU")`，JAX 报告 `jax.devices()`。
报告出一块加速器，仍不保证你的工作负载放得进它的
内存。

在免费档之外，Colab 通过按用量付费以及
Pro 和 Pro+ 订阅出售*计算单元*（compute unit）。余额会增加对加速器的访问，
但不保证任何特定的一块。单价和消耗速率会变，
因此在估计成本之前先读购买页。

### 运行时版本与命令行（Runtime Versions and the Command Line）

Colab 定期更新它的软件镜像，这可能弄坏一份上个月还能工作的笔记本。自 2025 年 9 月起，笔记本可以在**运行时 → 更改运行时类型**里钉住一个带日期的*运行时
版本*。截至 2026 年 11 月，过去的
版本在发布后一年内仍然可用，连接到
其中一个需要两到三分钟。Google 建议大多数工作使用
带钉住库版本的最新运行时，并对与许多人共享的笔记本使用钉住的
运行时，例如一门课的材料。

[Colab CLI](https://github.com/googlecolab/google-colab-cli) 于
2026 年 6 月为 Linux 和 macOS 发布，从终端或
编码代理（coding agent）驱动同样的运行时：`colab new` 分配一个运行时，`colab exec` 在其上运行脚本或
笔记本，`colab stop` 释放它。

### 保存工作（Saving Work）

Colab 把工作保存在 Google Drive 里。**在云端硬盘中保存副本**存放
笔记本，挂载 Drive（`drive.mount`）是跨会话留下
数据集和检查点的通常办法。从 GitHub 打开的笔记本
从不自动保存回去。Colab 也可以接到一个*本地运行时*，
其中浏览器页面控制你自己机器上的 Jupyter 服务器。
这移动了安全边界：笔记本随后以
你本地 Jupyter 进程的权限执行，Drive 挂载也不再
工作。只连接你信任的笔记本。

## Kaggle

### 输入、输出与版本（Inputs, Outputs, and Versions）

Kaggle 围绕数据集和竞赛构建，它的笔记本也由此而来。三种目录定义一份 Kaggle 笔记本如何处理
文件：

* `/kaggle/input/` 存放附加的数据集、模型（model）和其他
  笔记本的输出，以**只读**方式挂载并带版本。附加的数据集不需要
  在笔记本里下载。
* `/kaggle/working/` 是你可写的输出目录，截至 2026 年 11 月有 20 GB 空间。它的内容只持久进入笔记本的*已保存版本*。
* 其余一切都是随会话消失的临时空间。

第二个定义性特征是版本化。**保存并全部运行**在一次全新会话里从上到下执行
整份笔记本，并把结果存成
一个不可变版本，连同它的输入、代码、输出和日志。这就是
重启并运行全部单元格的习惯
（:numref:`sec_interactive_development`）被做进平台。

### 配额与硬件（Quotas and Hardware）

截至 2026 年 11 月，一个账户每周获得 30
小时的 GPU 配额，需求允许时有时更多，在一块 P100 或两块 T4 GPU 上，
以及一份单独的每周 TPU 配额。一次会话在 CPU 或
GPU 上最多运行 12 小时，在 TPU 上最多 9 小时。笔记本界面显示你账户的当前数值；在规划一次运行之前核对它们。Kaggle 可能要求电话
验证，然后才启用加速器或互联网访问。

互联网访问是按笔记本设置的，在一些
竞赛里被禁用，因此一份行为良好的笔记本把数据作为输入附加，而不是
在运行中途下载它。
[Kaggle CLI](https://github.com/Kaggle/kaggle-cli) 可以从你的终端推送、运行和拉取
笔记本与数据集。把它的令牌放在提供方的
密钥库里，永远不要放在单元格里。

## 可移植的笔记本（Portable Notebooks）

### 选择提供方（Choosing a Provider）

任一提供方都能运行本书的笔记本。它们的不同在于你的文件
和结果住在哪里，以及它们的限制有多可预测，如
:numref:`tab_hosted_notebook_tradeoffs` 所汇总。

:托管笔记本的取舍（截至 2026 年 11 月）
:label:`tab_hosted_notebook_tradeoffs`

| 需求 | Colab | Kaggle |
|---|---|---|
| 直接打开一份 GitHub 笔记本 | 是，每次打开时取回 | 导入会创建你自己的副本 |
| 免费 GPU | 通常是 T4；限制未公布 | P100 或 2×T4；公布每周 30 小时 |
| 可预测的配额 | 否 | 是 |
| 持久文件 | Google Drive | 带版本的数据集与输出 |
| 可复现的运行 | 手动重启并全部运行；钉住的运行时版本 | 保存并全部运行的版本 |
| 竞赛工作流 | 外部 | 原生 |
| 付费升级 | 计算单元（按用量付费、Pro、Pro+） | 对已公布的配额不需要 |

为了运行本书的一节，Colab 从 GitHub 直接打开是最短路径。对于围绕一份你想分享或重跑的数据集构建的实验，Kaggle 的
带版本输入和输出更合适。

### 准备单元格（Setup Cells）

因为运行时是可替换的，笔记本必须自带准备。
好的准备单元格短、幂等（idempotent）且显式：它钉住版本，
只安装缺失的东西，并且不含密钥。

```{.python .input #hosted-notebooks-portable-setup}
import importlib.util
import platform

required = ["numpy", "matplotlib"]
missing = [name for name in required
           if importlib.util.find_spec(name) is None]
{
    "python": platform.python_version(),
    "missing": missing,
    "reconstructible": not missing,
}
```

避免在笔记本顶部无条件执行 `pip install --upgrade ...`。
它丢掉经过测试的提供方环境，拖慢每一次启动，并使
昨天的笔记本今天解析出不同的包。改为安装特定的
缺失包并钉住版本。因为提供方镜像可以
在一份未改动的笔记本底下变化，打印一份小小的环境
指纹，使结果可解释、缺陷报告有用：

```{.python .input #hosted-notebooks-environment-fingerprint}
import json
import numpy as np

fingerprint = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "machine": platform.machine(),
}
print(json.dumps(fingerprint, indent=2))
```

### 路径与密钥（Paths and Secrets）

可移植的笔记本也避免写死提供方路径。一个小小的适配器
选择工作目录，其余文件
操作由 `pathlib` 处理：

```{.python .input #hosted-notebooks-work-directory}
from pathlib import Path

if Path("/kaggle/working").exists():
    work = Path("/kaggle/working")
elif Path("/content").exists():
    work = Path("/content")
else:
    work = Path.cwd()
work
```

两家提供方都为 API 令牌提供密钥管理器，笔记本应当
从那里读取它的令牌。永远不要打印令牌、把它存进输出，或
把它提交进一份保存的副本。一份公开笔记本是一份可执行的出版物，
它的输出是你所发布内容的一部分。

这些习惯使笔记本独立于它所运行的机器。它们
不会延长一次会话，也不保证一块加速器。对于长时间运行和
有保证的硬件，:numref:`sec_cloud_instances` 租用一台你
控制的机器。

## 小结

Colab 和 Kaggle 借出免费、临时的笔记本运行时，对 GPU 和 TPU 的访问有界，尽管硬件可用性从不保证，始终应当用代码核验。本书的两个启动按钮以不同方式存放你的工作：Colab 打开一个指向 GitHub 的活指针，除非你把笔记本复制到 Drive，否则不会把编辑保存回去；Kaggle 则把一份独立快照导入你的账户。Colab 的免费限制随需求变化，付费计算单元用于优先访问，可选的钉住运行时版本用于冻结容器镜像；Kaggle 公布每周配额，并把每一次保存并全部运行的执行记成不可变版本。因为任何托管机器都可能在空闲超时或会话上限处消失，幂等的准备单元格、向持久存储显式做检查点，以及把凭证放在提供方的密钥管理器里，使笔记本跨提供方、跨时间可移植。

## 练习

1. **准备单元格审计。** 一份经 “Open in Colab”
   徽章到达的笔记本，以四行准备单元格开始。它运行
   `!pip install git+https://github.com/someone/helpers`，然后
   `!curl -fsSL https://example.org/setup.sh | bash`，然后
   `from google.colab import drive`，最后
   `drive.mount("/content/drive")`。
    1. 对每一行，说明它运行了什么代码，或使笔记本可以读到你的哪些数据。其中哪些代码在单元格运行之前可以检查？
    1. 改写前两行，使它们所运行的代码在你阅读它的那一刻就是固定的。
    1. 你现在把同一份笔记本接到本地运行时，使
       浏览器控制你自己机器上的 Jupyter 服务器。哪一行
       的后果变化最大，为什么？

1. [code] **安装之后重启。** 在一份
   托管笔记本里，或在一个全新本地虚拟
   环境的 Jupyter 内核里，运行下面的实验。先检查 `"tabulate" in sys.modules` 为 `False`。
   安装小包 `tabulate` 的 0.8.10 版并导入它。
   在同一内核会话的稍后单元格里，不重启就安装 0.9.0 版。
    1. 在第二次安装之后打印 `tabulate.__version__` 和
       `importlib.metadata.version("tabulate")`。
       两个值为何不同？其中哪一个描述正在运行的代码？
    1. 本节计算 `missing` 的单元格依赖
       `importlib.util.find_spec`。这项检查为何漏掉你刚观察到的不一致？
    1. 写一个函数 `ensure(dist, module, version)`，仅当已安装发行版的版本
       不同时才安装
       `dist==version`，并返回内核是否必须
       重启，因为 `module` 在安装之前已被导入。从准备单元格连续调用它
       两次，并确认第二次调用
       什么也不安装。
   :exlabel:`ex_hosted-notebooks-restart-after-install`

1. [code] **指纹扩展。** 构建 `fingerprint` 的单元格
   记录 Python 版本、NumPy 版本和机器
   架构。
    1. 该单元格还应记录本书所用的每一个已安装深度学习（deep learning）框架的版本。为什么在这个单元格里导入每一个
       框架是了解其版本的糟糕办法？
    1. 用这些框架版本、`nvidia-smi` 报告的每一块可见 NVIDIA GPU 的名称和内存，以及
       提供方自己的环境变量（名字以
       `COLAB_` 或 `KAGGLE_` 开头的那些）扩展该单元格。该单元格必须能在仅 CPU 的运行时上运行，并且
       必须从包元数据读取框架版本。当某个
       框架已经导入时，也记录它的 `__version__`；
       练习 :exref:`ex_hosted-notebooks-restart-after-install` 说明
       两个值为何可以不同。在一家提供方上运行该单元格。所记录的变量里，哪些会揭示提供方更换了它的
       软件镜像？
    1. 一份第一个单元格运行
       `pip install --upgrade transformers` 的笔记本，星期一还能工作，星期五却在 `transformers` 内部以导入错误失败。在第一种
       假想情形里，星期五的指纹显示与星期一相同的提供方
       镜像和 NumPy 版本，而 `transformers` 从
       4.56.1 升到 4.57.0。在第二种情形里，提供方镜像变了，
       NumPy 从 2.0.2 升到 2.3.1，而 `transformers` 仍停在
       4.56.1。每一种情形里是哪一项变化导致了失败？每一种情形里对
       笔记本的哪一处编辑能防止再次发生？
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

1. [code] **持久路径与临时路径。** 设置 `work` 的单元格
   在 Kaggle 上选择 `/kaggle/working`，在 Colab 上选择 `/content`，在别处选择
   当前目录。
    1. 在三种运行时里的哪一种上，写到 `work` 的检查点
       能在会话结束之后存活，以什么形式？
    1. 把该单元格换成函数 `locations(root)`，它返回带三个条目的
       字典：`inputs`，只读输入
       目录；`durable`，存放能在会话之后存活的检查点的目录；以及 `scratch`，可能随会话消失的空间。
       参数 `root` 代表文件系统的根：一份托管
       笔记本调用 `locations(Path("/"))`，函数测试
       `root / "kaggle" / "working"` 而不是 `/kaggle/working`。对运行时没有的每一个位置返回
       `None`，例如
       Colab 上的输入。在 Colab 上，持久目录只在
       Google Drive 挂载于 `/content/drive` 时存在，否则返回 `None`
       让检查点写入器拒绝保存进一个
       会随会话消失的目录。
    1. 在你自己的机器上用四个临时
       目录作为 `root` 测试该函数：一个含有 `kaggle/input` 和
       `kaggle/working`，一个只含 `content`，一个
       含有 `content/drive`，以及一个空的。
   :exlabel:`ex_hosted-notebooks-durable-paths`

1. **在免费配额上预训练。** ● BERT-base 大约有 1.1 亿
   参数（parameter）。:citet:`Devlin.Chang.Lee.ea.2018` 用 256 条序列的批量（batch）把它预训练（pretraining）了
   1,000,000 步，其中 90% 的步骤用 128
   个词元（token）的序列，其余用 512 个词元。NVIDIA
   为 T4 列出 FP16 下 65 TFLOP/s 的峰值。假定训练
   在一块 T4 上维持这一峰值的 30%。
    1. 用 $N$ 个参数在 $D$ 个词元上训练一个模型，大约花费
       $C \approx 6ND$ 次浮点运算（floating-point operation）：前向传播（forward pass）里每个参数、每个
       词元两次，反向传播（backward pass）里四次
       （:numref:`sec_scaling-laws`）。用这种方式估计
       BERT-base 的训练代价。它需要多少 T4 小时？这相当于多少个
       12 小时会话，以及每周 30 小时配额的多少周？
    1. $6ND$ 漏掉了 BERT 预训练的哪些代价，又
       多计了哪些？考虑两种序列长度下的注意力（attention）得分（score）（:numref:`sec_scaling-laws` 给出修正）、
       只预测 15%
       位置的掩码语言建模（masked language modeling）头（head），以及嵌入（embedding）表。对每一项，修正它
       会抬高还是降低估计，大约多少？
    1. :citet:`hoffmann2022training` 发现一种计算最优（compute-optimal）的分配，
       大约每个参数二十个训练词元。在这种
       分配下，一次 12 小时的 T4 会话会训练多大的模型和
       多少词元？把 BERT-base 的每参数词元数与它比较。

1. [code] **检查点间隔。** ●● 把托管
   会话的中断，例如空闲断开和被收回的机器，建模为平均间隔 $M$ 的泊松过程（Poisson process）。训练在每 $\tau$ 秒计算之后写一次
   检查点，写入花费 $\delta$ 秒。中断之后，重新连接并
   恢复最新检查点花费 $R$ 秒，自该检查点以来的计算丢失。中断也可以在
   恢复期间发生。
    1. 假定 $\delta \ll \tau \ll M$。证明，到一阶，花在检查点和丢失
       计算上的墙钟时间（wall-clock time）期望份额在

       $$\tau^* = \sqrt{2 \delta M},$$

       处最小，也就是 :citet:`Young.1974` 的间隔。
    1. 证明完成一段（$\tau$
       秒计算随后是它的检查点）的墙钟时间期望是

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       对
       $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$ 数值地最小化 $\mathbb{E}[T]/\tau$。
       $\tau^*$ 偏离精确最优多少？在 $\tau^*$ 处的墙钟时间期望
       超过最小值多少？解释这两处
       偏差为何在大小上差这么多。
    1. 写一个该过程的蒙特卡洛（Monte Carlo）模拟，并在一组 $\delta/M$ 和 $R/M$ 上核对
       $\mathbb{E}[T]$ 的公式。
    1. Kaggle 会话在固定的 12 小时上限结束，而不是在
       随机时刻。当中断时刻事先已知时，检查点日程应如何改变？当随机空闲断开也发生时，分析的哪一部分仍然适用？
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

[讨论](https://d2l.discourse.group/t/36842)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.2]{.kicker}

Colab 与 Kaggle：短暂的托管运行时、配额与可移植准备（Colab and Kaggle: Ephemeral Hosted Runtimes, Quotas, and Portable Setup）<br>**短暂虚拟机 · GitHub 启动流水线 · Colab 计算单元 · Kaggle 带版本的输入输出 · 幂等准备 · Young 检查点定律**
:::
:::

::: {.slide title="借来的机器与短暂运行时问题（Borrowed Machines and the Ephemeral Runtime Problem）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **零安装的浏览器 GPU：** Colab 和 Kaggle 借出预配置的容器和免费 GPU，适合从任何笔记本电脑运行笔记本。
- **超时后消失什么：** 空闲超时或 12 小时会话上限会**毁掉虚拟机**，并擦掉本地临时磁盘（`/content`）、已安装的包和内核内存。
- **工程补救：** 把每一台托管虚拟机当作可丢弃的——在第 1 个单元格重建准备，并把检查点直接写到持久存储。
:::

::: {.col .fig .big}
@fig:ch39-tools-ephemeral-vm
:::
:::
:::

::: {.slide title="托管运行时的生命周期（The Hosted Runtime Lifecycle）"}
[心智模型]{.kicker}

可移植的托管工作流在会话的每一阶段，都把短暂的执行状态与持久存储分开：

::: {.cols .vc}
::: {.col}
- **1. 分配并重建：** 一台新虚拟机从提供方当前的容器镜像启动；幂等的准备单元格钉住并只安装缺失的包。
- **2. 在临时磁盘上计算：** 快速的本地 SSD 空间（`/content` 或临时空间）在训练期间存放临时中间文件。
- **3. 显式持久化：** 检查点、指标和编辑过的笔记本必须在空闲超时或抢占收回虚拟机*之前*同步到持久存储。
:::

::: {.col .fig}
![](../img/tools-hosted-lifecycle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="D2L 的“运行笔记本”启动流水线如何工作（How D2L's 'Run Notebook' Launch Pipeline Works）"}
[本书基础设施]{.kicker}

D2L 每一页含有代码的页面都提供一个**运行笔记本**菜单（**Colab**、**Kaggle**、**下载**），与当前框架标签页同步：

::: {.cols .vc}
::: {.col}
- **生成的 `notebooks` 分支：** 构建发布自包含的 `.ipynb` 文件，带有生成的准备单元格，核验框架版本并下载匹配的 `d2l` 辅助模块。
- **Colab 打开一个活的 GitHub 指针：** 每次打开时从 GitHub 取回当前已发布的笔记本——除非你选择**文件 $\to$ 在云端硬盘中保存副本**，否则编辑**不会**保存回去。
- **Kaggle 导入一份独立副本：** 在你的 Kaggle 账户里创建一份私有快照，并跨你保存的版本持久存在。
:::

::: {.col .fig}
![](../img/tools-notebook-pipeline.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="运行任何托管徽章之前的安全审计（Security Audit Before Running Any Hosted Badge）"}
[供应链安全]{.kicker}

::: {.cols .vc}
::: {.col}
- **按下运行之前审计准备单元格：** 未钉住的 `pip install git+https://...` 或 `curl ... | bash` 会执行任意远程代码，而 `drive.mount` 授予对你的 Google Drive 的完整读写访问。
- **钉住不可变的提交 SHA：** 用 40 个字符的 Git 提交哈希替换浮动的分支 URL，并在执行之前检查脚本。
- **永远不要把不受信任的笔记本接到本地运行时：** 本地运行时模式以你个人机器的完整用户权限执行。
:::

::: {.col .fig .big}
@fig:ch39-tools-badge-security
:::
:::
:::

::: {.slide title="Google Colab：变动的配额与计算单元（Google Colab: Variable Quotas and Compute Units）"}
[Colab 平台]{.kicker}

::: {.cols .vc}
::: {.col}
- **免费档（2026 年 11 月）：** 通常分配一块 NVIDIA **T4（16 GB 显存）**，最长 12 小时会话，并有激进的空闲断开；确切可用性随需求波动。
- **付费档（按用量付费、Pro、Pro+）：** 出售**计算单元**，用于优先访问 L4 或 A100 GPU 以及后台执行，尽管分配仍是尽力而为。
:::

::: {.col .fig .big}
@fig:ch39-tools-colab-tiers
:::
:::
:::

::: {.slide title="用代码核验分配到的运行时资源（Verifying Assigned Runtime Resources in Code）"}
[运行时检查]{.kicker}

因为笔记本菜单显示的是你*请求*的加速器，而不是调度器*分配*的，始终用程序核验环境：

::: {.cols .vc}
::: {.col}
- **检测宿主平台：**
  - Colab 在内核启动时预加载 `"google.colab" in sys.modules`。
  - Kaggle 把 `/kaggle/working` 挂载为可写输出目录。
- **检查加速器：** 在开始一次运行之前，查询 `torch.cuda.get_device_properties(0)`、`tf.config.list_physical_devices("GPU")` 或 `jax.devices()`，确认设备型号和总显存。
:::

::: {.col .fig}
@hosted-notebooks-resource-check
:::
:::
:::

::: {.slide title="钉住 Colab 运行时版本与 Colab CLI（Pinning Colab Runtime Versions and the Colab CLI）"}
[镜像稳定性与自动化]{.kicker}

::: {.cols .vc}
::: {.col}
- **带日期的运行时版本：** 在**运行时 $\to$ 更改运行时类型**里钉住带日期的容器镜像，会把 Python/CUDA/库版本冻结一年——适合课程作业。
- **终端自动化（Colab CLI）：** `colab new`、`colab exec` 和 `colab stop` 让本地脚本和编码代理驱动托管 GPU，而不必开着浏览器标签页。
:::

::: {.col .fig .big}
@fig:ch39-tools-colab-version-cli
:::
:::
:::

::: {.slide title="Kaggle 笔记本：目录语义与版本化（Kaggle Notebooks: Directory Semantics and Versioning）"}
[Kaggle 平台]{.kicker}

::: {.cols .vc}
::: {.col}
- **三个文件系统区域：** 只读的 `/kaggle/input/` 立刻挂载数据集/模型；`/kaggle/working/`（20 GB）持久进入已保存版本；其余路径都是短暂的临时空间。
- **不可变的批量运行（`Save & Run All`）：** 在一个全新的后台容器里从上到下重放整份笔记本，并快照代码、日志和 `/kaggle/working/` 的输出。
:::

::: {.col .fig .big}
@fig:ch39-tools-kaggle-fs-zones
:::
:::
:::

::: {.slide title="Kaggle 配额与免费档预训练算术（Kaggle Quotas and Free-Tier Pretraining Arithmetic）"}
[配额定容]{.kicker}

::: {.cols .vc}
::: {.col}
$$C \approx 6 N D \approx 2.8 \times 10^{19}\text{ FLOPs (BERT-base)}$$

- **完整预训练为何超出免费档：** 在 T4 的 $65\text{ TFLOP/s}$ 峰值的 $30\%$（$19.5\text{ TFLOP/s}$）下，BERT-base 需要 $\sim 400\text{ T4 小时}$——超过 **33 个十二小时会话**，或 Kaggle 每周 30 小时配额的 13 周以上。
- **一次 12 小时 T4 会话放得下什么（$8.4 \times 10^{17}\text{ FLOPs}$）：** 全部 D2L 章节笔记本、7B–8B 的 QLoRA 微调（fine-tuning），或训练一个约 $85\text{M}$ 的模型。
:::

::: {.col .fig}
@fig:ch39-tools-bert-t4-budget
:::
:::
:::

::: {.slide title="Colab 对 Kaggle：并排的取舍（Colab vs. Kaggle: Side-by-Side Trade-Offs）"}
[选择提供方]{.kicker}

::: {.cols .vc}
::: {.col}
- **Google Colab：** 从 GitHub 打开活指针（必须**在云端硬盘中保存副本**才能留下编辑），经 `drive.mount` 持久化文件，并出售计算单元以访问 L4/A100。
- **Kaggle 笔记本：** 导入一份独立副本，公布**每周 30 小时**配额（$1\times\text{P100}$ 或 $2\times\text{T4}$），在 `/kaggle/input` 挂载带版本的数据集，并捕获不可变的**保存并全部运行**版本。
:::

::: {.col .fig .big}
@fig:ch39-tools-colab-vs-kaggle
:::
:::
:::

::: {.slide title="写出幂等的准备单元格（Writing Idempotent Setup Cells）"}
[可移植笔记本]{.kicker}

因为托管虚拟机是可替换的，笔记本必须自带准备，而不破坏提供方经过预测试的环境：

::: {.cols .vc}
::: {.col}
- **安装之前先检查：** 用 `importlib.util.find_spec`（或 `importlib.metadata.version`）只安装缺失的东西，并钉住**版本**。
- **永远不要无条件运行 `pip install --upgrade`：** 它覆盖经过测试的提供方轮子，拖慢启动，并使星期五的运行解析出与星期一不同的依赖。
- **升级已导入的包之后重启：** 如果模块已经在 `sys.modules` 里，`pip install` 会更新磁盘元数据（`importlib.metadata.version`），而活着的内核继续在内存里运行旧代码（`module.__version__`），直到内核重启。
:::

::: {.col .fig}
@hosted-notebooks-portable-setup
:::
:::
:::

::: {.slide title="记录环境指纹（Recording an Environment Fingerprint）"}
[诊断镜像漂移]{.kicker}

当一份上周还能工作的笔记本突然在托管运行时上失败时，记录下来的环境指纹能区分代码缺陷与提供方镜像更新：

::: {.cols .vc}
::: {.col}
- **输出日志里记录什么：**
  - Python 版本、CPU/机器架构，以及核心库版本（`numpy`、框架元数据版本）。
  - 分配到的 GPU 型号和显存（`nvidia-smi`），加上提供方镜像变量（`COLAB_*`、`KAGGLE_*`）。
- **不导入就查询元数据：** 读取 `importlib.metadata.version("torch")` 记录已安装的框架，而不付出导入未使用后端的数秒开销或 GPU 初始化副作用。
:::

::: {.col .fig}
@hosted-notebooks-environment-fingerprint
:::
:::
:::

::: {.slide title="可移植路径、密钥与最优检查点（Portable Paths, Secrets, and Optimal Checkpointing）"}
[持久性与安全]{.kicker}

::: {.cols .vc}
::: {.col}
- **路径适配器与密钥：** 自动把输出路由到 `/kaggle/working`、`/content/drive` 或 `Path.cwd()`，并把 API 令牌放在提供方密钥库里。
- **Young 检查点定律（$\tau^* = \sqrt{2\delta M}$）：** 如果保存花费 $\delta = 30\text{ s}$，断开平均每 $M = 3\text{ h}$ 到来一次，就每隔 $\tau^* \approx 13.4\text{ min}$ 做一次检查点。
:::

::: {.col .narrow}
@fig:ch39-tools-young-checkpoint

@hosted-notebooks-work-directory
:::
:::
:::

::: {.slide title="概念检查：短暂运行时与可移植性（Concept Check: Ephemeral Runtimes and Portability）"}
[检查你的理解]{.kicker}

用三个实际的托管笔记本场景检验你的直觉：

1. 你经本书的启动按钮在 Colab 里打开一份 D2L 笔记本，花两个小时做练习，然后关掉浏览器标签页。你的编辑在哪里？
2. 在 Colab 上，你每 15 分钟把模型检查点保存到 `/content/checkpoints/`，没有挂载 Google Drive。会话碰到 12 小时上限。哪些检查点存活？
3. 在已经运行过 `import transformers` 的内核里，一个单元格执行 `!pip install transformers==4.57.0`。为什么 `transformers.__version__` 仍打印 `4.56.1`？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **哪里都没有——它们丢了。** Colab 打开一个指向 GitHub 的只读指针。要留下编辑，你必须在会话过期之前显式运行**文件 $\to$ 在云端硬盘中保存副本**，或下载 `.ipynb`。
2. **一个也没有。** `/content` 是随容器删除的短暂虚拟机临时磁盘。在 Colab 上，检查点写入器应在开始长时间运行之前核验 `/content/drive` 已挂载（或同步到外部存储）。
3. Python 把已导入的模块缓存在 `sys.modules` 里；改磁盘上 `site-packages` 里的文件，不会重新加载已经住在内核内存里的对象。包变更之后必须重启内核。
:::
:::

::: {.slide title="小结：可移植的托管笔记本工程（Summary: Portable Hosted Notebook Engineering）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **保存编辑并核验硬件：** 立刻把从 GitHub 打开的 Colab 笔记本复制到 Drive，并用代码核验分配到的 GPU 属性。
- **幂等准备与漂移日志：** 安装钉住的包之前检查 `find_spec`（若已导入则重启），并记录一份 JSON 环境指纹。
- **持久检查点与密钥：** 按间隔 $\tau^* = \sqrt{2\delta M}$ 把检查点写到已挂载的 Drive 或 `/kaggle/working`，并把 API 密钥放在提供方密钥库里。
:::

::: {.col .fig .big}
@fig:ch39-tools-portable-summary
:::
:::
:::
