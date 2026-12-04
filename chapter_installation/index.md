# 安装（Installation）
:label:`chap_installation`

要想从本书获得最大收获，你应当亲手运行代码、修改它并做实验。每一章都有可执行的 Jupyter 笔记本（notebook）。为了让本地配置尽可能顺畅，我们为每一种受支持的框架（framework）分发一个自包含的 `.zip` 压缩包（可从页面顶部的**笔记本**菜单获得）。每个压缩包都包含这些笔记本，其中已经填入保存的输出与图，因此你可以立即浏览；同时还附带配套的 `d2l` 库源代码，以及为中央处理器（CPU）环境和图形处理器（GPU）环境分别准备的、版本已固定的 [uv](https://docs.astral.sh/uv/) 锁文件（lock file）。

即使不安装任何深度学习（deep learning）库，你也可以阅读笔记本里预先计算好的输出；但要执行并修改代码，就需要 Python、JupyterLab，以及你所选择的框架。随附的 `uv` 锁文件只需几条命令，就能装好一套完整且经过测试的环境。

## 选择框架（Choosing a Framework）

如果你还没有明确的偏好，我们建议从 **PyTorch** 开始：它是唯一覆盖本书每一章的框架。基础（Basics）（:numref:`chap_preliminaries` 至 :numref:`chap_rnn`）、图像模型（Image Models）（:numref:`chap_cv`）、深度学习数学（Mathematics for Deep Learning）（:numref:`chap_mdl-linear-algebra` 至 :numref:`chap_mdl-dynamics`）以及深度学习工具（Tools for Deep Learning）（:numref:`chap_appendix_tools`）这几个部分，在全部四个框架（PyTorch、JAX、TensorFlow 与 MXNet）中都有实现。进阶（Advanced）部分（:numref:`chap_optimization` 至 :numref:`chap_diffusion`）在 PyTorch 与 JAX 中实现[，语言模型（language model）部分（自 :numref:`chap_lm_pretrained` 起）则在 PyTorch 中实现]{.content-visible when-profile="staging"}。

起步并不需要专用硬件：前几章在任何现代笔记本电脑的 CPU 上都能顺畅运行。等到后面训练（training）更大的卷积神经网络（convolutional neural network）、Transformer 和生成模型（generative model）时，GPU 才会变得重要。

可下载的笔记本压缩包与本网站所发布的版本一致。如果你想探索最前沿的源文件、构建脚本或开发环境，也可以直接从 [GitHub](https://github.com/smolix/d2l-neu) 克隆这个仓库：

```bash
git clone https://github.com/smolix/d2l-neu.git
cd d2l-neu
```

不过，若只是阅读和运行笔记本，针对特定框架的 `.zip` 压缩包要小得多，所需的构建依赖也少得多。

## 安装 `uv`（Installing `uv`）

我们用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 同时管理 Python 解释器和笔记本的包依赖，因此不需要 Conda，也不需要事先装好 Python。在 macOS 或 Linux 上，用它的独立安装程序（或系统的包管理器）安装 `uv`：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

在 Windows PowerShell 中运行：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

如果安装程序更新了你的 `PATH`，请打开一个新的终端窗口，并确认 `uv` 可用：

```bash
uv --version
```

我们的笔记本环境以 Python 3.12 为目标；如果机器上还没有 Python 3.12，`uv` 会自动下载并管理一个隔离的解释器。

## 下载并解压笔记本（Downloading and Unpacking the Notebooks）

从页面顶部的**笔记本**菜单下载你所选框架的压缩包并解压。例如，要在 macOS 或 Linux 上解压 PyTorch 压缩包，请在下载目录中运行下列命令：

```bash
unzip d2l-pytorch.zip
cd d2l-pytorch
```

在 Windows 上，可以用文件资源管理器（File Explorer）或 PowerShell 解压 `.zip` 压缩包。此后的命令都在解压得到的文件夹里运行；这个文件夹包含 `pyproject.toml`、`d2l/` 包的源代码，以及 `uv` 锁文件。

## 搭建 CPU 环境（Setting Up a CPU Environment）

我们建议先从 CPU 环境开始，以便快速验证安装是否成功。在解压后的笔记本目录里，创建一个隔离的 Python 3.12 虚拟环境（virtual environment），并让它与版本已固定的 CPU 锁文件同步：

```bash
uv venv --python 3.12
uv pip sync pylock.cpu.toml
```

如果要在苹果芯片（Apple Silicon）的 Mac 上运行 MXNet，请改为与它专用的 macOS 锁文件同步：

```bash
uv pip sync pylock.cpu-macos.toml
```

对于 Linux 上的 MXNet，`pylock.cpu.toml` 使用的是我们[所维护的 MXNet 2.0 发行版](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1)里提供的 Linux `x86-64` wheel。请注意，MXNet 的构建只提供 Linux（`x86-64`）和 macOS（苹果芯片）；在 Windows 上，请改用 PyTorch、JAX 或 TensorFlow，或者在托管的云环境里运行这些笔记本。对于 PyTorch、JAX 和 TensorFlow，`pylock.cpu.toml` 会按你的操作系统与架构（architecture）自动选择合适的包。

环境同步完成后，启动 JupyterLab：

```bash
uv run --no-sync jupyter lab
```

JupyterLab 通常会在默认的网页浏览器里自动打开一个标签页；如果没有，请把终端里打印出来的本地 `http://localhost:...` 网址复制到浏览器中打开。传入 `--no-sync` 会让 `uv` 直接在你刚刚用 `uv pip sync` 同步好的那个 CPU 或 GPU 环境里运行。

::: {.content-visible when-profile="staging"}
对于语言模型部分（:numref:`chap_lm_pretrained` 及之后），PyTorch 压缩包（`d2l-pytorch.zip`）还包含 `pylock.lm-cpu.toml` 和 `pylock.lm-gpu.toml`。它们在 PyTorch 之上加入 Hugging Face 的 `transformers`、`accelerate`、OpenAI 客户端，以及用于检索和数据策管（data curation）的库。请把这些额外依赖放在单独的 `.venv-lm` 虚拟环境里，这样主 `.venv` 可以保持轻量：

```bash
uv venv --python 3.12 .venv-lm
VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-cpu.toml
VIRTUAL_ENV=.venv-lm uv run --no-sync jupyter lab
```
:::

## 搭建 GPU 环境（Setting Up a GPU Environment）

随附的 GPU 锁文件复现了运行本书时所用的硬件加速（hardware acceleration）环境。它们面向装有 NVIDIA GPU 的 Linux（`x86-64`）机器。安装 GPU 环境之前，请确认 NVIDIA 驱动已经启用，并且能够被检测到：

```bash
nvidia-smi
```

在解压后的笔记本目录里创建虚拟环境（如果还没有），并让它与 GPU 锁文件同步：

```bash
uv venv --python 3.12
uv pip sync pylock.gpu.toml
uv run --no-sync jupyter lab
```

从 CPU 换到 GPU 不必另建虚拟环境：在已有环境中运行 `uv pip sync pylock.gpu.toml`，会把 CPU 包干净地替换成对应的 GPU 包（与此类似，`VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` 会升级 PyTorch 压缩包里的语言模型环境）。GPU 锁文件把下列加速器软件栈（accelerator stack）固定下来：

* **PyTorch：** CUDA 12.8 的 wheel。
* **JAX：** CUDA 12 的 pip 发行版。
* **TensorFlow：** 自带 CUDA 库的 `and-cuda` 发行版。
* **MXNet：** 来自 `smolix/mxnet` 的、受维护的 CUDA 13.3 构建。

因为 GPU 软件栈依赖于操作系统、内核驱动（kernel driver）和 GPU 架构，固定下来的锁文件偶尔会与某一台具体机器的需要不一致。如果 `pylock.gpu.toml` 与你的硬件或操作系统不符，请查阅 [PyTorch](https://pytorch.org/get-started/locally/)、[JAX](https://docs.jax.dev/en/latest/installation.html) 或 [TensorFlow](https://www.tensorflow.org/install/pip) 的官方安装指南。前面几章你始终可以用 CPU 锁文件；等读到本书后部计算量更大的章节时，再换到托管笔记本（:numref:`sec_hosted_notebooks`）或云 GPU 实例（:numref:`sec_cloud_instances`）。

## 验证安装（Verifying the Installation）

你可以用一行命令验证框架是否安装正确，并检查它是否检测到 GPU 加速器：

:begin_tab:`pytorch`

```bash
uv run --no-sync python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

若安装的是仅有 CPU 的环境，第二行打印 `False`；当 NVIDIA GPU 可用时，则打印 `True`。
:end_tab:

:begin_tab:`jax`

```bash
uv run --no-sync python -c "import jax; print(jax.__version__); print(jax.devices())"
```

若安装的是仅有 CPU 的环境，`jax.devices()` 列出单独一个 CPU 设备；当 NVIDIA GPU 可用时，则改为列出你的 GPU 设备。
:end_tab:

:begin_tab:`tensorflow`

```bash
uv run --no-sync python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

若安装的是仅有 CPU 的环境，`list_physical_devices('GPU')` 返回空列表 `[]`；当 NVIDIA GPU 可用时，则列出你的 GPU 设备。
:end_tab:

:begin_tab:`mxnet`

```bash
uv run --no-sync python -c "import mxnet as mx; print(mx.__version__); print(mx.context.num_gpus())"
```

若安装的是仅有 CPU 的环境，`num_gpus()` 打印 `0`；当 NVIDIA GPU 可用时，则打印检测到的 GPU 个数。
:end_tab:

## 标准导入（The Standard Imports）
:label:`sec_preamble`

本书的每一个笔记本都以一个标准的导言单元格（cell）开头：它导入 Python 内置的 `math` 模块，用来提供标量（scalar）函数和常数；以标准别名 `np` 导入 NumPy，用来提供 CPU 上的数组；再导入深度学习框架本身，并把配套库中与之匹配的后端（backend）导入为 `d2l`：

:begin_tab:`pytorch`

```py
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

这里的 `torch` 是 PyTorch 的核心包。它的 `nn` 模块以有状态的类提供神经网络（neural network）的层（layer）和损失函数（loss function），而 `F`（`torch.nn.functional`）则把对应运算暴露为无状态函数，例如 `F.relu` 和 `F.cross_entropy`。
:end_tab:

:begin_tab:`jax`

```py
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

这里的 `jax` 提供函数变换（function transformation）（例如 `jax.grad` 和 `jax.jit`），以及显式的伪随机数生成器（pseudorandom number generator, PRNG）键管理，而 `jnp` 暴露的是由加速器支持、并与 NumPy 兼容的数组接口。我们用 Flax 的 `nnx` 模块搭建神经网络的层和模型（model），并用 `optax` 中的优化器（optimizer）与调度（schedule）来训练它们。
:end_tab:

:begin_tab:`tensorflow`

```py
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

这里 TensorFlow 以惯用的别名 `tf` 导入，其高层的神经网络层和模型抽象放在 `tf.keras` 里。
:end_tab:

:begin_tab:`mxnet`

```py
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

由于 MXNet 的数组模块仿照 NumPy 的 API，我们把它导入为 `mnp`，于是 `np` 就明确地只指标准 NumPy。`npx` 模块补上深度学习所需的扩展；`autograd` 记录计算图（computation graph），供自动微分（automatic differentiation）使用；`gluon` 和 `nn` 提供神经网络层；`init` 提供参数（parameter）初始化器。调用 `npx.set_np()` 会启用 MXNet 那套与 NumPy 兼容的数组语义。
:end_tab:

最后一条导入把本书配套包里对应的后端绑定到统一的名字 `d2l`。每当某一节定义并讲清一个标有 `#@save` 的、可复用的辅助函数或类，它就会被导出到 `d2l`，后面的章节便能直接调用，不必把定义再写一遍。

为了不让全书显得杂乱，这个标准导入单元格我们只在这里打印一次。可下载的笔记本和托管的 Jupyter 笔记本在每个文件开头都放有它，因此每个笔记本都能单独运行；网页版和 PDF 版则让每一节直接从该主题自己的代码开始。如果某个笔记本还需要别的库（例如强化学习（reinforcement learning）各章里的 Gymnasium），或者要在初始化框架之前设置编译器标志（compiler flag），我们会把这段额外的准备单元格明确写出来。绘图不必另写样板代码（boilerplate）：Jupyter 默认就以内联（inline）方式把图渲染出来。

## 数据、模型与磁盘空间（Data, Models, and Disk Space）

笔记本的 `.zip` 压缩包虽然收进了全部笔记本、预先算好的单元格输出和图，但没有把大型训练数据集（dataset）或预训练（pretraining）得到的模型权重（weight）一并打包。这些材料由笔记本在第一次用到时自动下载，并放进本地的缓存目录。因此，你可以完全离线地阅读笔记本、查看已经保存的输出；可一旦要运行依赖数据的笔记本，就需要可用的互联网连接，以及额外的磁盘空间。

最后要记住，本书后部有些进阶章节所要的内存或算力（compute），会超过一台普通笔记本电脑所能提供的。基础章节先用 CPU 环境；等工作负载（workload）确实需要时，再改到本地 GPU 或一台云端机器。如果你打算为深度学习购买专用硬件，:numref:`sec_hardware_buyers` 给出了选购时该看哪些方面的实用建议。
