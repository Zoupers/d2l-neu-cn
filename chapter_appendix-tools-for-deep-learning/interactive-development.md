# 笔记本（Notebooks）
:label:`sec_interactive_development`

到目前为止你读过的每一节，都把代码放在它的说明旁边，每个代码单元格的输出印在它下面。阅读时，你也许想改其中一个单元格：试一个更小的学习率（learning rate）、一层更宽的层（layer），或一半的训练（training）数据，看看会发生什么。本书就是为此而写的。每一节都是一个 Jupyter 笔记本（notebook）：一份同时容纳说明、数学、代码和结果的文档，你可以编辑它，并一次运行一个单元格。

一次运行一个单元格，会提出脚本从来不会提出的问题：屏幕上的结果是哪一段代码产生的？笔记本记住你运行过的一切，按你运行的顺序，而这个顺序不必与页面一致。因此笔记本可以显示出一个结果，重启之后没有人——包括它的作者——能够复现。补救办法是：在信任或分享一个结果之前，重启笔记本并从顶部运行。

下面我们说明笔记本把状态（state）存在哪里、如何检查它，在你自己的机器上搭起本书的笔记本，并从编辑器里、以及在远程图形处理器（graphics processing unit, GPU）上使用它们。如果你宁可什么都不装，:numref:`sec_hosted_notebooks` 会在 Colab 或 Kaggle 上免费运行同样的笔记本。如果你需要的硬件（hardware）超过笔记本电脑所能提供的，见 :numref:`sec_cloud_instances`。

## 笔记本执行模型（The Notebook Execution Model）

普通的 Python 脚本每次都从顶部重新运行，因此一个慢步骤，例如加载并预处理数据集（dataset），会在每一次实验里重复。笔记本在两次执行之间保留一个活着的 Python 进程（*内核*，kernel）：数据加载一次，然后你可以随心所欲地迭代模型（model），而数据一直留在内存里。内联图和穿插的说明，使这种执行模型对教学和研究都有用。

同一份内存也会比填满它的代码活得更久：你编辑或删除给某个变量赋值的单元格之后，那个变量仍保持它的值。因此我们需要知道这份*状态*住在哪里，以及它持续多久。

### 文档与内核（The Document and the Kernel）

笔记本有两部分。*文档*存放单元格和已保存的输出：它是你阅读、分享和提交的东西。*内核*持有活着的状态：已导入的模块、变量、随机数生成器、打开的文件、编译过的程序，以及加速器（accelerator）内存。文档把单元格从上到下排列；内核只知道你*执行*它们的顺序。把这两种顺序混在一起，会造成许多笔记本缺陷。

![文档把单元格从上到下排列；内核按执行顺序累积状态。重启并全部运行会按文档顺序重放（读者唯一能复现的顺序），并暴露二者的不一致。](../img/tools-kernel-state.svg)
:label:`fig_tools_kernel_state`

:numref:`fig_tools_kernel_state` 展示了经典的失败。在一次编辑会话里，你先执行了加载数据的单元格，然后在它*上方*写了一个定义模型的单元格，一切都正常，因为内核里已经有 `data`。文档现在讲述了一个从未发生过的故事。按所示顺序运行单元格的读者，或明天重启之后的你，会撞上 `NameError`。

执行计数器（`In [3]`、`In [1]`、……）给内核启动以来的单元格执行编号；它们是历史线索，不是依赖图。下面这一对单元格演示无害的、按文档顺序的状态：第二个单元格之所以能工作，只是因为第一个已经运行过。

```{.python .input #interactive-development-hidden-state-a}
import numpy as np

rng = np.random.default_rng(7)
samples = rng.normal(size=5)
```

```{.python .input #interactive-development-hidden-state-b}
float(samples.mean())
```

这种依赖没有问题，因为它顺着阅读顺序。一个单元格若依赖于它*下面*的赋值，或依赖于你后来删掉的单元格，就不是这样。让单元格保持短小，把函数定义与实验分开，并显式传递数据，而不是跨许多单元格去改全局变量。

### 重启并全部运行（Restart and Run All）

**重启内核并运行全部单元格**会丢掉内核累积的状态，并从一张白纸按阅读顺序重放文档。它在笔记本被分享之前抓住隐藏的内核状态和顺序依赖。在保存、分享或提交笔记本之前运行它。本书的构建施加同样的检验：它在一个全新的内核里从上到下执行每一个笔记本，网站上的输出来自那些运行。

## 在本地运行本书（Running the Book Locally）

### 准备（Setting Up）

数值结果甚至 API 都会随包版本变化，因此本书钉住它的环境。每一种框架（framework）的笔记本归档，见 :numref:`chap_installation`，包含笔记本、`d2l` 包，以及 CPU 和 GPU 环境的 `uv` 锁定文件。从解压后的目录出发，创建一次环境，并在其中启动 JupyterLab：

```bash
uv venv --python 3.12
uv pip sync pylock.cpu.toml
uv run --no-sync jupyter lab
```

在带 NVIDIA GPU 的 Linux 上，改为同步 `pylock.gpu.toml`。`--no-sync` 选项阻止 uv 改动锁定文件所选中的环境。[GitHub 仓库](https://github.com/smolix/d2l-neu)的一份克隆改用 `make` 构建它的环境（我们将在 :numref:`sec_developers_guide` 里这样准备）。

笔记本里选中的*内核*必须属于安装了那些包的环境。一个 Jupyter 服务器可以看见许多内核；它自己的 Python 进程并不决定哪一个执行你的笔记本。

### 一次快速健全性检查（A Quick Sanity Check）

在改代码之前，记录一次紧凑的身份检查：

```{.python .input #interactive-development-identity}
import os
import platform
import sys

{
    "python": sys.executable.replace(os.path.expanduser("~"), "~"),
    "version": platform.python_version(),
    "working_directory": os.path.basename(os.getcwd()),
}
```

这一个单元格抓住两种常见的准备错误：来自错误环境的内核（`sys.executable` 指向意外的地方），以及从相对数据路径已经解析不到的目录打开的笔记本。该单元格把主目录缩写成 `~`，并且只打印工作目录的最后一段，因此它保存的输出不会泄露个人路径。

## 在编辑器里工作（Working in an Editor）

### JupyterLab

[JupyterLab](https://jupyterlab.readthedocs.io/) 把文件浏览器、笔记本编辑器、终端、文本编辑器、调试器支持，以及正在运行的内核视图合在一起。即使界面在演进，要点仍然稳定：

* 用 `Shift+Enter` 运行一个单元格；用终端标签页处理 `uv`、Git 和查看文件。
* 按环境名选择内核，然后核对 `sys.executable`。
* 重启之前先中断长时间的计算。重启会释放 Python 状态，并且通常也会释放该进程拥有的加速器内存。
* 在把结果保存给别人之前，使用**重启内核并运行全部单元格**。
* 查看**正在运行**面板，并停掉你不再使用的内核：关掉浏览器标签页并不会停掉它的内核，一个被遗弃的内核可以占住数吉字节的 GPU 内存。

### VS Code

[Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)
编辑并运行 `.ipynb` 文件，带有内核选择、变量检查器、单元格级调试，以及感知笔记本的差异比较。把解压后的目录作为文件夹打开，选择上面所创建环境的解释器，并把该解释器选为笔记本内核。

当笔记本长成一个项目时，VS Code 可以跳转到定义、运行测试、格式化代码，并审阅 Git 差异。把可测试的逻辑放在 `.py` 模块里，把笔记本用于说明和实验记录。本仓库还包含一个用于本书撰写工作流的 VS Code 扩展（切换框架视图、预览幻灯片，以及把编辑同步回源文件），见 :numref:`sec_developers_guide`。

### 调试与计时（Debugging and Timing）

异常会结束单元格，但不会结束内核，内核会连同每一个变量一起保留回溯。因此在下一个单元格里运行 `%debug`，会在抛出异常的那一帧打开调试器。当内核支持时使用笔记本调试器，或者把一个很小的失败调用挪进模块，在终端里调试。抵制打印 “failed” 的宽泛 `try/except` 块：它们丢掉诊断所需的异常类型和位置。对于快速测量，IPython 的魔法命令是内置的：

```{.python .input #interactive-development-timing}
values = np.arange(100_000, dtype=np.float64)
%timeit values @ values
```

给加速器计时时有一条告诫：GPU 运算是异步的，因此主机（host）一侧的计时器可能只测到工作的派发，而不是它的完成。显式同步（或使用框架的基准测试工具），先预热已编译的计算核（kernel），并把形状（shape）、精度（precision）、设备（device）和库版本与那个数字一起记下。

## 远程机器（Remote Machines）

你的编辑器、笔记本服务器、内核和加速器不必在同一台机器上。一种常见安排是 JupyterLab 跑在 GPU 旁边，而你从笔记本电脑上编辑。

![本地编辑器经 SSH 隧道到达远程 Jupyter 服务器和内核；加速器仍附着在远程内核上。](../img/tools-remote-layers.svg)
:label:`fig_tools_remote_layers`

把远程服务器绑到回环地址，并经 SSH 转发：

```bash
# Remote machine
uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888
```

```bash
# Local machine
ssh -N -L 8888:127.0.0.1:8888 myserver
```

然后在本地打开带令牌的 `http://127.0.0.1:8888/...` URL。永远不要把未经认证的 Jupyter 服务器绑到所有网络接口：任何能碰到该端口的人都可以以你的身份执行代码。SSH 隧道提供加密和访问控制；Jupyter 的令牌仍是一道有用的第二边界。

VS Code 的 Remote SSH 会安装一个很小的服务器端组件，使编辑器界面在本地运行，而终端、扩展、文件和内核都住在远程机器上。在选择 Python 环境之前，确认状态栏显示 **SSH**，因为本地内核用不到远程 GPU。无论哪一种安排，都把远程算力当作可丢弃的：在它被重启、被抢占或被删除之前，提交代码并把检查点（checkpoint）复制到持久存储（:numref:`sec_cloud_instances`）。

在分享或提交笔记本之前，做最后一次可复现性（reproducibility）与隐私检查：
重启并全部运行；检查准备过程不依赖个人路径或未记录的下载；从输出里去掉密钥和私人数据；保留那些讲授或核验了某件事的输出，删掉嘈杂的进度日志；并记下解释任何测量所需的环境和硬件。

## 小结

笔记本把说明、代码和结果穿插在一起，同时在实验之间把昂贵的状态留在内存里，因此它们奖励主动编辑，而不是被动阅读。因为保存的文档和活着的内核按不同顺序记录状态，重启内核并从顶部运行全部单元格，是确认二者一致的必要检查。为了让本地运行可复现，在从本书 `uv` 锁定文件同步出来的环境里启动 JupyterLab，并经由 `sys.executable` 核对当前内核。JupyterLab 把笔记本、终端和内核管理放进同一个浏览器工作区，而 VS Code 在项目长大时加上模块导航、测试、差异比较和远程开发。在远程加速器上工作时，经 SSH 隧道或 VS Code Remote SSH 连接，而不要把未经认证的笔记本服务器暴露到网络上。

## 练习

1. [code] **乱序执行。** 在一个新笔记本里复现
   :numref:`fig_tools_kernel_state` 的失败：运行一个定义 `data` 的单元格，在它上方插入一个使用 `data` 的单元格，并运行这个新单元格。随后重启并全部运行会停在 `NameError`。
    1. 构造一对单元格，使乱序执行改变一个值而不是抛出错误，例如一个学习率，被更下面的单元格在你重新运行训练单元格之前又设了一次。重启并全部运行对这份笔记本报告什么？两种失败里哪一种更危险，为什么？
    1. 一份保存的笔记本在它的
       $n$ 个代码单元格上按文档顺序显示执行计数器 $1, 2, \ldots, n$。这对它的输出是怎样产生的保证了什么？:citet:`Pimentel.Murta.Braganholo.ea.2019`
       区分三种隐藏状态：被重新执行的单元格、运行之后被编辑的单元格，以及被删除的单元格。这样一份笔记本仍可能含有其中哪些？内核重启会把计数器重置为 $1$；把重启考虑进去。
    1. 另一份笔记本在它的三个代码
       单元格上显示计数器 $3, 8, 9$。这些空隙告诉你文档不再显示的那些执行的什么？它们是否证明输出依赖于隐藏
       状态？
   :exlabel:`ex_interactive-development-out-of-order`

1. **一次干净运行的限度。** 重启并全部运行会在一个全新的内核里重放
   文档，但仍在同一台机器上。考虑五份
   在作者机器上通过这项检验的笔记本：
   (i) 一个单元格在 `features.npy` 存在时加载它，否则
   计算它，计算分支含有缺陷，而 `features.npy`
   不在仓库里；
   (ii) 一个包是从后来被删除的单元格安装的；
   (iii) 一个单元格读取 `/home/alice/data/train.csv`；
   (iv) 一个单元格读取在启动 JupyterLab 的 shell 里设置的环境变量；
   (v) 一段文字引用一个单元格用未设随机种子（seed）的
   随机生成器算出的准确率（accuracy）。
    1. 对每一份笔记本，描述下载它的读者
       会经历什么。
    1. 假定笔记本改为在一台全新
       机器上、在从锁定文件构建的新环境里、从仓库的一份全新
       克隆出发，从上到下执行。这抓住五种失败里的哪些？对仍然留下的失败，指出一种能抓住它们的检查。

1. [code] **先用后定义检测器。** ● 重启并全部运行只靠执行笔记本，才能发现
   乱序依赖。静态检查
   在不运行文档的情况下读取它。
    1. 写一个函数，读取 `.ipynb` 文件，并报告每一个被某个代码单元格读取、
       却没有被更早的单元格或内建绑定、
       而被更晚的单元格绑定的名字。在用 `ast` 解析单元格之前，用 `IPython.core.inputtransformer2.TransformerManager`
       把 `%timeit` 这类魔法命令转换成
       Python。在练习 :exref:`ex_interactive-development-out-of-order` 的笔记本上测试该函数。
    1. 函数体在函数被调用时运行，而不是在它
       被定义时。构造一份笔记本，使你的检测器因此发出
       误报，再构造一份使它漏掉一次真正的
       失败。修好误报。
    1. 加上两条警告：一个名字在更早的
       单元格读取它之后又被某个单元格再次绑定，以及一个单元格读取并重新绑定同一个名字
       （例如 `pixels = pixels / 255`）。每一条警告针对练习
       :exref:`ex_interactive-development-out-of-order`a 以及反复
       就地执行单元格的哪一种失败？
       任一条警告能否区分无害情形与有害情形？
   :exlabel:`ex_interactive-development-use-before-define`

1. [code] **工作进程。** ● Python 的 `multiprocessing` 用三种方法之一启动工作进程（worker）：`fork` 复制父进程，`spawn` 在一个全新的解释器里启动
   每一个工作进程，`forkserver` 从一个本身也是全新启动的服务器进程里分叉出每一个工作进程。在每一种方法下，
   进程池都用 `pickle` 把每一项任务，包括要调用的函数，发给它的工作进程。带工作进程的数据加载器（data loader）依赖同一
   机制。
    1. 在一个笔记本单元格里定义返回 `i * i` 的 `square(i)`。在另一个
       单元格里，对你的系统提供的每一种方法，在
       `with multiprocessing.get_context(method).Pool(2) as p:` 里运行 `p.map(square, range(4))`。如果某个单元格不返回，就中断
       内核。每一种方法发生了什么，错误
       消息出现在哪里？
    1. 从 `pickle` 为一个函数存储了什么，以及从笔记本在哪个模块里定义它的函数，解释这种行为。
    1. 本书环境所用的 Python 3.12，在 Linux 上用
       `fork` 启动工作进程，在 macOS 和 Windows 上用 `spawn`。Python 3.14
       把 Linux 上的默认改成了 `forkserver`。重组笔记本，
       使进程池在每一种启动方法下都能工作。

1. [code] **异步加速器计时。** ● 考虑在 GPU 上以 16 位格式做两个
   $8192 \times 8192$ 矩阵的乘积：GPU 支持时用 bf16，在免费 Colab 和 Kaggle
   档位的 T4 和 P100 上用 fp16（我们将在 :numref:`sec_hosted_notebooks` 里这样准备），它们没有
   bf16 单元。如果你的机器没有 GPU，就用这些免费 GPU 之一。
    1. 按你的
       GPU 数据表为这种格式列出的稠密吞吐，或对 RTX 4090 按
       :numref:`tab_gpu_specs` 里它的条目，计算该乘积所需的时间。
    1. 用 `time.perf_counter()` 给一次调用计时，一次在计时器停止之前做设备同步，一次不做。两次
       测量都在计时器开始之前同步，并排除
       第一次调用。哪一次测量与 (a) 一致？另一次会暗示怎样的吞吐？
    1. 单独给第一次调用计时，并解释它为什么与后来的
       调用不同。
    1. 用 `%timeit` 给未同步的乘积计时，它会连续运行许多
       次。结果落在 (b) 的两次
       测量的什么位置，为什么？

1. **一台共享的 GPU 服务器。** ● 一台远程服务器的若干用户各自
   用
   `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` 启动 JupyterLab，并用 `ssh -N -L 8888:127.0.0.1:8888 myserver`
   从他们的笔记本电脑连接。
    1. 谁能连接到一台在那台
       机器的 `127.0.0.1` 上监听的服务器？什么保护你的内核不受他们影响？找出你
       正在运行的服务器把令牌记在磁盘上的何处，以及哪些用户能读
       那个文件。
    1. 当第二位用户运行同一条
       命令时，你的服务器占着端口 8888。Jupyter 随后默认会尝试附近最多 50 个其他端口。第二位用户的隧道通向哪里，那位
       用户在浏览器里看到什么？第二位用户如何找到自己的服务器所监听的端口？
    1. 在你的笔记本电脑上，你已经在用的本地 JupyterLab 在你打开隧道时已经在
       端口 8888 上监听。默认情况下，`ssh` 在
       无法绑定本地端口时只发出警告，并继续运行。`http://127.0.0.1:8888` 上的
       浏览器到达哪里？单元格
       `#interactive-development-identity` 在笔记本电脑和服务器上都为主目录打印 `~`。哪一项检查能把两台
       机器区分开？
    1. 写一套连接手续，把 (b) 和 (c) 的每一次冲突
       变成你能注意到的错误。

[讨论](https://d2l.discourse.group/t/36841)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.1]{.kicker}

笔记本：本地交互开发、内核状态与远程 GPU（Notebooks: Local Interactive Development, Kernel State, and Remote GPUs）<br>**文档对内核 · 乱序状态 · 重启并全部运行 · uv 锁定文件 · 调试与计时 · SSH 隧道**
:::
:::

::: {.slide title="交互式笔记本为何造成一种新的失败模式（Why Interactive Notebooks Create a New Failure Mode）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **交互状态为何有力：** 在内存或显存里留住一份数吉字节的数据集，同时按单元格迭代模型的层和图。
- **持久状态为何危险：** 变量绑定比创建它们的单元格活得更久——编辑或删除一个单元格，并不会从内存里擦掉它的副作用。
- **核心纪律：** 按单元格交互地探索，但始终通过从全新内核按阅读顺序重放整份文档来核验。
:::

::: {.col .fig .big}
@fig:ch39-tools-script-vs-notebook
:::
:::
:::

::: {.slide title="文档对内核：两种不同的顺序（The Document vs. the Kernel: Two Different Orders）"}
[执行模型]{.kicker}

笔记本由两个不同的组件构成，它们的状态可以在一次编辑会话里分叉：

::: {.cols .vc}
::: {.col}
- **文档（`.ipynb` / `.md`）：** 存放说明、代码单元格和已保存的输出，按**从上到下**排列——这是你阅读、分享并提交到 Git 的东西。
- **内核（活着的进程）：** 持有已导入的模块、张量（tensor）、伪随机数生成器（PRNG）状态、打开的文件和 GPU 分配，按**执行历史**排列（`In [1]`、`In [2]`、$\dots$）。
- **经典的乱序缺陷：** 先运行数据加载器、后来在它*上方*插入模型单元格，在活着的内核里会成功（那里已经有 `data`），但在一次全新的从上到下运行里会以 `NameError` 失败。
:::

::: {.col .fig}
![](../img/tools-kernel-state.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="按文档顺序的状态与执行计数器（Document-Ordered State and Execution Counters）"}
[状态依赖]{.kicker}

跨单元格的状态，在依赖严格沿阅读顺序向下流动时是无害的：

::: {.cols}
::: {.col}
- **向下的数据流：** 第一个单元格给 NumPy 生成器设种子并绑定 `samples`；第二个单元格计算 `float(samples.mean())`。
- **执行计数器（`In [k]`）：** 记录内核启动以来的序号——它们是历史面包屑，不是依赖图。
- **防御性的单元格结构：** 让单元格聚焦，把纯函数定义与带状态的实验调用分开，并显式传递张量，而不是跨单元格改全局变量。
:::

::: {.col}
@interactive-development-hidden-state-a

@interactive-development-hidden-state-b
:::
:::
:::

::: {.slide title="隐藏内核状态的三类（Three Categories of Hidden Kernel State）"}
[可复现性隐患]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 乱序 / 重新执行的单元格：** 运行更下面的单元格（`lr = 1e-4`）再重新运行上面的训练单元格，会在一次全新的从上到下重放里造成无声的数值漂移（`lr = 1e-2`）。
- **2. 就地自我改写：** 把 `pixels = pixels / 255` 运行两次，交互时把数据缩放 $1/255^2$，干净运行时则是 $1/255$。
- **3. 被删除或运行后被编辑的单元格：** 在内存里留下过期变量（重放时 `NameError`），或显示出与已保存输出不再相符的代码。
:::

::: {.col .fig .big}
@fig:ch39-tools-hidden-state-types
:::
:::
:::

::: {.slide title="黄金规则：重启内核并运行全部单元格（The Golden Rule: Restart Kernel and Run All Cells）"}
[核验]{.kicker}

::: {.cols .vc}
::: {.col}
- **重启并全部运行抓住什么：** 终止 Python 进程，释放全部内存/显存，并抓住先用后定义的 `NameError`、两次就地改写，以及尚未执行的过期编辑。
- **一次本地干净运行仍会漏掉什么：** 未提交的本地缓存文件（`features.npy`）、写死的个人路径（`/home/alice/...`），以及未设种子的随机生成器。
:::

::: {.col .fig .big}
@fig:ch39-tools-restart-run-all
:::
:::
:::

::: {.slide title="用 uv 锁定文件得到确定性的本地环境（Deterministic Local Environments with uv Lock Files）"}
[本地准备]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确的锁定同步（`uv pip sync pylock.*.toml`）：** 安装钉住的依赖，并去掉可能遮蔽导入的多余包。
- **锁定启动（`uv run --no-sync jupyter lab`）：** 启动 JupyterLab，而不重新解析或改动已锁定的 `.venv`。
- **服务器对内核：** 始终核验笔记本所选的内核确实指向 `.venv/bin/python`。
:::

::: {.col .fig .big}
@fig:ch39-tools-uv-lock-flow
:::
:::
:::

::: {.slide title="内核身份与工作目录健全性检查（Kernel Identity and Working Directory Sanity Check）"}
[环境审计]{.kicker}

在运行实验或调试导入错误之前，在笔记本顶部执行一次紧凑的身份检查：

::: {.cols .vc}
::: {.col}
- **核验 `sys.executable`：** 确认当前笔记本内核确实指向锁定虚拟环境里的 Python 解释器，而不是全局的系统 Python。
- **核验 `os.getcwd()`：** 确认工作目录，使相对数据集路径（`../data`）能正确解析。
- **隐私安全的输出：** 把主目录路径换成 `~` 并打印 `os.path.basename`，避免把个人用户名泄漏进已提交的笔记本输出。
:::

::: {.col .fig}
@interactive-development-identity
:::
:::
:::

::: {.slide title="在 JupyterLab 里有效工作（Working Effectively in JupyterLab）"}
[编辑器工作流]{.kicker}

::: {.cols .vc}
::: {.col}
- **中断（`I, I`）对重启（`0, 0`）：** 中断会停掉卡住的循环，同时保留栈回溯以便检查；重启会抹掉 Python 状态并释放 GPU 显存。
- **当心被遗弃的 GPU 内核：** 关掉浏览器标签页**并不会杀掉它的内核进程**——一个被遗忘的笔记本标签页可以无限期占住 10–20 GB 显存。
- **正在运行面板审计：** 在**正在运行的终端和内核**侧栏里显式关掉空闲内核。
:::

::: {.col .fig .big}
@fig:ch39-tools-orphaned-kernels
:::
:::
:::

::: {.slide title="在 VS Code 里从笔记本扩展到模块（Scaling from Notebooks to Modules in VS Code）"}
[项目架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **把可复用逻辑与叙述分开：** 把经过测试的数据加载器、模型类和损失（loss）挪进 `.py` 模块，笔记本留给叙述、图和消融（ablation）。
- **`.py` 模块为何修好 `DataLoader(num_workers > 0)`：** 在 `spawn`（macOS/Windows）和 `forkserver`（Python 3.14+ Linux）下，工作进程按模块路径导入函数，并在笔记本 `__main__` 定义上失败。
:::

::: {.col .fig .big}
@fig:ch39-tools-notebook-to-module
:::
:::
:::

::: {.slide title="用 %debug 做事后调试（Post-Mortem Debugging with %debug）" only="pytorch"}
[诊断失败]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时的事后检查：** 当某个单元格抛出异常时，在下一个单元格里运行 `%debug`，会在失败的栈帧里打开 `ipdb`，所有局部张量仍在内存里。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元格里设置行断点，逐步查看张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 抓住并打印 `"failed"` 会毁掉 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@pytorch
:::
:::
:::

::: {.slide title="用 %debug 做事后调试（Post-Mortem Debugging with %debug）" only="jax"}
[诊断失败]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时的事后检查：** 当某个单元格抛出异常时，在下一个单元格里运行 `%debug`，会在失败的栈帧里打开 `ipdb`，所有局部张量仍在内存里。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元格里设置行断点，逐步查看张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 抓住并打印 `"failed"` 会毁掉 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@jax
:::
:::
:::

::: {.slide title="用 %debug 做事后调试（Post-Mortem Debugging with %debug）" only="tensorflow"}
[诊断失败]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时的事后检查：** 当某个单元格抛出异常时，在下一个单元格里运行 `%debug`，会在失败的栈帧里打开 `ipdb`，所有局部张量仍在内存里。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元格里设置行断点，逐步查看张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 抓住并打印 `"failed"` 会毁掉 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@tensorflow
:::
:::
:::

::: {.slide title="用 %debug 做事后调试（Post-Mortem Debugging with %debug）" only="mxnet"}
[诊断失败]{.kicker}

::: {.cols .vc}
::: {.col}
- **即时的事后检查：** 当某个单元格抛出异常时，在下一个单元格里运行 `%debug`，会在失败的栈帧里打开 `ipdb`，所有局部张量仍在内存里。
- **可视化断点：** 直接在 JupyterLab 或 VS Code 单元格里设置行断点，逐步查看张量形状和 `NaN`。
- **避免宽泛的 `try / except`：** 抓住并打印 `"failed"` 会毁掉 `%debug` 所需的栈帧。
:::

::: {.col .fig .big}
@fig:ch39-tools-postmortem-debug@mxnet
:::
:::
:::

::: {.slide title="用 %timeit 做微基准测试与异步 GPU 陷阱（Microbenchmarking with %timeit and Async GPU Traps）"}
[性能测量]{.kicker}

IPython 的 `%timeit` 魔法命令会自动做预热和多次循环，以便可靠地测量快速的主机运算：

::: {.cols .vc}
::: {.col}
- **主机对加速器计时：** 在 CPU 数组上（`values @ values`），`%timeit` 测量实际的算术完成时间。
- **异步 GPU 派发陷阱：** CUDA 和 XLA 计算核启动在把工作排进设备流之后，会*立刻*把控制权交回 Python。
- **GPU 计时的三条规则：**
  1. 先预热，以排除即时编译（just-in-time compilation, JIT）/CUDA 编译。
  2. 在停止计时器之前显式同步（`torch.cuda.synchronize()` 或 `.block_until_ready()`）。
  3. 每一次基准测试都记下张量形状、数据类型（dtype）、设备名和库版本。
:::

::: {.col .fig}
@interactive-development-timing
:::
:::
:::

::: {.slide title="跨进程层的远程 GPU 开发（Remote GPU Development Across Process Layers）"}
[远程架构]{.kicker}

你的浏览器或编辑器界面、Jupyter 服务器、Python 内核和 GPU 不必住在同一台物理机器上：

::: {.cols .vc}
::: {.col}
- **解耦的架构：** 一台轻量笔记本电脑运行浏览器界面或 VS Code 客户端，而笔记本服务器和内核直接在附着 GPU 的远程工作站或云虚拟机上执行。
- **代码实际在哪里运行：** 张量和 GPU 内存属于**远程内核进程**。在 VS Code Remote SSH 里，选择 Python 解释器之前始终核验状态栏显示 **SSH**——笔记本电脑上的本地内核看不见远程 GPU。
:::

::: {.col .fig}
![](../img/tools-remote-layers.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经 SSH 端口转发的安全远程访问（Secure Remote Access via SSH Port Forwarding）"}
[网络与多用户安全]{.kicker}

::: {.cols .vc}
::: {.col}
- **永远不要绑定 `--ip 0.0.0.0`：** 任何碰到暴露的 Jupyter 端口的人都可以以你的身份运行任意 shell 命令；始终绑定 `--ip 127.0.0.1` 并经 SSH 建隧道（`ssh -N -L`）。
- **远程与本地端口冲突：** 在共享服务器上，端口 `8888` 可能已经属于同事（令牌不匹配）或你自己笔记本电脑上的本地服务器；使用一个不同的端口和 `-o ExitOnForwardFailure=yes`。
:::

::: {.col .fig .big}
@fig:ch39-tools-ssh-port-collisions
:::
:::
:::

::: {.slide title="概念检查：内核状态与远程计时（Concept Check: Kernel State and Remote Timing）"}
[检查你的理解]{.kicker}

做完这三道诊断题：

1. 一份保存的 3 单元格笔记本显示执行计数器 `In [3]`、`In [8]`、`In [9]`。这是否证明输出不可复现？计数器 `In [1]`、`In [2]`、`In [3]` 是否保证可复现？
2. 你在 RTX 4090 上用 `time.perf_counter()`、不做设备同步，给一次 $8192 \times 8192$ 的 BF16 矩阵乘计时，观察到 $25\,\mu\text{s}$。为什么这在物理上不可能？
3. 在把一份完成的笔记本提交到 Git 之前，你的分享前清单上应有哪五项检查？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 空隙（`3, 8, 9`）表明单元格被重新运行或删除，这*警告*可能存在隐藏状态，但并不证明输出是错的；反过来，`1, 2, 3` **仍然不保证可复现**，如果某个单元格在运行*之后*被编辑过。只有一次全新的**重启并全部运行**才能核验二者一致。
2. 一次 $8192^3$ 的矩阵乘需要 $2 \times 8192^3 \approx 1.1 \times 10^{12}\text{ FLOPs}$。在 $25\,\mu\text{s}$ 里，那会暗示 $44{,}000\text{ TFLOP/s}$（约为 4090 的 bf16 峰值 $165\text{ TFLOP/s}$ 的 $\sim 270\times$）——你测到的是**主机一侧的 CUDA 计算核启动开销**，不是 GPU 执行。
3. (i) 重启并全部运行；(ii) 没有个人路径/未记录的下载；(iii) 从输出里擦掉密钥/令牌；(iv) 修剪嘈杂的进度日志；(v) 记录环境和硬件规格。
:::
:::

::: {.slide title="小结：可复现的交互开发（Summary: Reproducible Interactive Development）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **可复现性与环境：** 始终运行**重启内核并运行全部单元格**，用 `uv pip sync` 锁定依赖，并在第 1 个单元格里核验 `sys.executable`。
- **资源与计时纪律：** 在 JupyterLab 的**正在运行**面板里关掉被遗弃的 GPU 内核，并在停止基准测试计时器之前同步 GPU 流。
- **远程安全：** 把 Jupyter 绑到 `127.0.0.1`，并用带 `ExitOnForwardFailure=yes` 的 SSH 或 VS Code Remote SSH 建隧道。
:::

::: {.col .fig .big}
@fig:ch39-tools-notebook-checklist
:::
:::
:::
