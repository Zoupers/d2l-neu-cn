# 贡献者指南（Contributor Guide）
:label:`sec_developers_guide`

到现在你已经运行过本书的许多笔记本（notebook），并且可能发现过一句
让你困惑的话、一个方程里对调的下标，或一个
在更新的库下失败的单元。一处修复应当出现在那段文本或
代码出现的每一个地方：网站上、PDF 里、每一个
框架（framework）的笔记本里，以及引用同一单元的幻灯片上。一处一行的
更正如何到达所有这些地方，我们又如何知道它没有弄坏
任何东西？

本书以开源软件的方式维护。每一页都来自
版本控制下的一份 Markdown 文件，构建系统从这些文件派生出
其余一切，并且一项改动在它触及的
笔记本执行并且站点渲染之后，就准备好接受审查。我们描述构建、
提出一项改动的 Git 工作流、编码代理（coding agent）的可选使用，
以及一项改动必须通过的检查。同样的关切出现在任何
文档必须运行的机器学习仓库里。

## 构建（The Build）

### 一份源，多种产物（One Source, Many Artifacts）

每一节存放在一份 Markdown 文件里；这一节是
`chapter_appendix-tools-for-deep-learning/developers-guide.md`。构建
从这些源派生出其余一切：

```text
chapter_*/*.md              source of truth (edit these)
├── chapter_*/*.qmd         generated Quarto input → HTML site and PDFs
├── _notebooks/<fw>/...     generated Jupyter notebooks, one set per framework
├── _slides/<fw>/...        generated lecture slides
└── d2l/*.py                generated d2l library, from the #@save blocks
outputs/<fw>/...            executed outputs, captured from _notebooks/, committed
```

这一设计有三项实际后果：

* **永远不要编辑生成的文件。** 一次 `.qmd` 或 `.ipynb` 编辑会被
  下一次构建毁掉。编辑 `.md` 源并重新生成。
* **框架标签住在一份文件里。** 一个标了 `%%tab pytorch` 的代码块
  只出现在 PyTorch 视图里；一个未加标签的 Python 块出现在
  该文件的每一个笔记本里。该文件为至少有一个块为之加标签的每一个
  框架产出一个笔记本，而一份
  没有加标签块的文件只产出一个 PyTorch 笔记本。一份源文件
  因此产出最多四个都必须执行的笔记本。基础、图像模型、面向深度学习的数学，以及面向深度学习的工具
  各部分的章节携带全部四个框架；进阶部分的章节
  携带 PyTorch 和 JAX（:numref:`chap_reinforcement_learning` 用
  PyTorch），语言模型部分携带 PyTorch。
* **单元身份是稳定的。** 每一个 Python 块携带一个永久编号
  （由 `tools/add_cell_ids.py` 分配），使得幻灯片、已执行输出
  和框架视图可以在改名和移动之后仍指向一个单元。

源是 Markdown 而不是笔记本，是因为版本控制。
一份 `.ipynb` 文件是把代码、输出、执行计数和
编辑器元数据混在一起的 JSON，因此一次一词的编辑再加一次重跑，会改变除那个词之外的许多
行；一份 Markdown 差异只显示改过的散文和
代码。已执行输出分开存放，并且只在产生它们的代码、
它所用的库代码，或框架版本改变时才重新捕获。

你在全书导入过的 `d2l` 库以同样方式生成。`make lib` 把每一个标了 `#@save` 的块抽取进
按框架的模块 `d2l/torch.py`、`d2l/tensorflow.py`、`d2l/jax.py`
和 `d2l/mxnet.py`。在一个函数被讲授的地方做的修复，在一次重建之后到达每一个
后来的章节，这就是那些文件带有一条
说不要直接编辑它们的横幅的原因。
:numref:`sec_hosted_notebooks` 的 Colab 和 Kaggle 笔记本也是生成的，放到一条单独的分支
`notebooks` 上，它从源重建，并且从不手工编辑。

### 仓库布局（Repository Layout）

仓库的顶层持有源、构建入口
点，以及解释它们的文档：

```text
d2l-neu/
├── chapter_*/            source Markdown, one directory per chapter
├── img/                  figures; illustrative SVGs come from tools/gen_*_figures.py
├── d2l/                  the generated d2l library
├── outputs/              committed store of executed notebook outputs
├── tools/                build scripts (preprocessing, notebooks, slides, audits)
├── docs/                 build-system documentation, writing and code guides
├── Makefile, make/       entry point: make html, make lib, make capture-outputs ...
├── bootstrap.sh          one-time setup of a fresh clone
└── CLAUDE.md             build summary, written for coding agents
```

在一份新鲜克隆上，`./bootstrap.sh` 安装 Git LFS（它存放
已提交输出的图像）、取回那些图像，并创建
`.venv-build`，也就是持有 Quarto 的环境。之后，`make html`
在一台没有图形处理器（graphics processing unit, GPU）的笔记本电脑上，从已提交输出渲染整个站点；执行笔记本是单独的一步。Makefile 需要 GNU Make
4.3 或更新，macOS 只作为额外安装提供它（例如来自
MacPorts 的 `gmake`）。`make help` 列出目标，而
`docs/build-system.md` 解释它们。

## Git 基础（Git Basics）

对本书的每一项改动，都以你自己仓库副本的一条分支上的一次 Git 提交旅行。如果你已经每天使用 Git，就跳过。首先，
做出那份副本：在
[仓库页面](https://github.com/smolix/d2l-neu) 上点击 **Fork**，然后克隆你的复刻，并为你的改动创建一条分支：

```bash
git clone https://github.com/<your-username>/d2l-neu.git
cd d2l-neu
git switch -c fix-typo-in-attention    # a branch per change
```

编辑源 `.md` 文件，然后记录并发布这项改动：

```bash
git status                  # what changed?
git diff                    # show the exact edits
git add chapter_attention/attention-scoring.md
git commit -m "Fix transposed subscript in attention equation"
git push -u origin fix-typo-in-attention
```

GitHub 会提议打开一个*拉取请求*（pull request）：你的分支，提议用于
合并，带着维护者可以审查和评论的差异。（
[`gh` 命令行工具](https://cli.github.com/) 用
`gh pr create` 做同样的事。）小而聚焦的拉取请求，比
跨越若干章节的改动更容易审查。

## 编码代理（Coding Agents）

一个编码代理是一个阅读仓库、编辑
文件并运行命令的语言模型（language model）。它帮助有界的任务：找出一个
函数在哪里定义、把一项机械改动传播到各框架
变体，或运行检查并阅读它们的失败。它的使用是
可选的，并且它的编辑需要与任何人的编辑同样的审查。这个仓库的三项
性质使这样的帮助变得实际：

* **构建有文档。** `CLAUDE.md` 和 `docs/` 告诉一个代理如何
  重新生成、执行和渲染产物。同样的说明
  也服务于人类贡献者。
* **核验是可执行的。** 一次编辑有效，当笔记本在它拥有的每一个框架里从上到下执行、已提交
  输出的审计通过，并且页面渲染。一个代理可以运行
  编辑、重新生成、执行和检查失败的循环，但
  贡献者既审查最终差异，也审查检查给出的证据。
* **乏味的部分是机械的。** 保持框架实现
  同步、检查每一个 `:numref:` 都能解析，以及重新生成
  图，是多文件任务，代理可以执行，人可以
  审查。

一次有用的请求陈述改动以及如何核验它，例如：“动量一节的
等高线图把坐标轴标错了；改正源
并重跑受影响的笔记本。”审查两种失败模式。一个代理
可能像新手那样编辑一份生成的文件，除非项目
文档警告不要这样做（我们的会）。并且一个被要求让一项
失败检查通过的代理，可能削弱检查或代码，而不是修复
原因：一个再次跑起来的笔记本，可能不再讲授正确的东西。

## 提交改动（Submitting Changes）
:label:`sec_how_to_contribute`

贡献从一行更正到新代码不等，并且检查
随改动增长。一行修复甚至不需要本地检出：
在 GitHub 上打开源文件并按下编辑（铅笔）按钮。GitHub
提议复刻仓库，并且在编辑之后带领你经过
提交直到一份拉取请求，全部在浏览器里。

对代码和内容改动，克隆、建分支，并编辑源 `.md`。
用 `tools/lint_source.py` 检查编辑过的文件，它抓住
不平衡的标签和幻灯片标记、重复的单元编号，以及不会附着的方程标签；带 `--corpus` 时它还检查每一个
交叉引用都指向一个已有标签。然后
重新执行编辑触及的每一个笔记本，把它的输出复制进
已提交存储，并渲染站点：

```bash
make venv-pytorch                                     # once per framework
make -B _notebooks/pytorch/<chapter>/<file>.executed  # repeat per framework
make capture-outputs FILES=<chapter>/<file>.md
make html
```

如果你编辑带 `#@save` 的代码，在执行任何笔记本之前用 `make lib`
重建库。使用被编辑符号的其他节的笔记本于是也变得
过期，而 `make audit-outputs` 列出它们。一台没有 GPU 的笔记本电脑
不能重新执行 GPU 笔记本；`make html` 对这样一个笔记本发出警告
而不是停止，并且拉取请求应当点名仍需要一次 GPU 运行的笔记本。新的散文遵循 `docs/writing-guide.md`，新的
代码遵循 `docs/code-guide.md`。

如果你更愿意编辑笔记本而不是原始 Markdown，`.vscode-extension/` 里的 VS Code 扩展（它的 README 解释如何构建和安装它）
用预选好的正确内核（kernel）打开当前节的生成笔记本，在它的框架视图之间切换，实时预览幻灯片
组，并用一条命令重新执行并捕获一个笔记本。它
把在笔记本里做的编辑写回 Markdown 源，因此一份
生成的文件永远不会成为你编辑过的东西。`make kernels`
注册它所用的 Jupyter 内核。

无论走哪条路，一项改动准备好了，当它在它触及的每一个框架里从
新鲜状态干净地执行，并且改变的是源、而从来不是一份
生成的文件。

## 小结

每一节一份 Markdown 源生成网站、PDF、按框架的笔记本、幻灯片和 `d2l` 包，而已执行输出分开住在版本控制下，生成的文件从不手工编辑。把散文和代码保持在纯 Markdown 里，产生干净的、按行的 Git 差异，使一本超过 600 个笔记本的书仍然容易审查和维护。每一项贡献都遵循同一个循环：复刻仓库、创建一条聚焦的分支、编辑 `.md` 源、通过检查、重新执行触及的笔记本、捕获输出和渲染来核验，并打开一份小的拉取请求。因为构建规则有文档并且核验是可执行的，编码代理可以自动化大部分机械的多框架工作，而人类贡献者审查并对由此产生的改动负责。

## 练习

1. **框架标签。** 一份源文件恰好含有五个代码块，按
   这个顺序：(1) 一个标了 `%%tab pytorch` 的块，运行 `import torch`
   和 `x = torch.arange(6.0)`；(2) 一个标了 `%%tab jax` 的块，运行
   `import jax.numpy as jnp` 和 `x = jnp.arange(6.0)`；(3) 一个未加标签的
   块 `y = x * 2`；(4) 一个标了 `%%tab pytorch` 的块，运行
   `x[0] = 10.0`；(5) 一个未加标签的块 `print(y.sum(), x.sum())`。
    1. 构建从这份文件生成哪些笔记本，它们各自
       含有哪些块，并且每一个打印什么？
    1. 一位贡献者删掉块 (4) 的标签，使每一个框架
       都运行它。现在哪一个笔记本失败，带着哪一个错误？用加标签的块替换
       块 (4)，使两个笔记本打印同样的
       值。
    1. 你在生成的 PyTorch 笔记本里编辑块 (3)，并且 VS
       Code 扩展把编辑写回源文件。这项编辑改变哪些
       笔记本，并且在你提交它之前必须运行其中哪些？
   :exlabel:`ex_developers-guide-framework-tabs`

1. **过期输出。** 已提交存储把一个笔记本的输出保存在
   `outputs/<fw>/<chapter>/<stem>.json` 里，按产生它们的单元的编号归档。对每一份输出它存放一个指纹（fingerprint）：该单元的代码以及该笔记本每一个更早代码单元的代码的哈希，
   每一行的尾随空白都被去掉。对整个
   笔记本它还存放已安装的框架版本，不含它的
   本地构建标签（`torch==2.11.0`，而不是 `torch==2.11.0+cu128`），以及该节代码提到的每一个符号 `d2l.X` 的库块的哈希，连同那些符号依次使用的块。一份输出是过期的，当这些值里有一个不再
   匹配当前的源和环境。审计
   `tools/audit_outputs.py`，也就是 `make html` 在渲染
   站点之前运行的那个，把一份过期图像报告为警告，并在一份过期
   文本输出处停止构建，除非该笔记本需要的 GPU 比主机拥有的更多。
    1. 一节有十个代码单元，并且它的每一个框架变体
       都调用 `d2l.Trainer`。在下列每一项编辑之后，哪些输出、在哪些框架里变得
       过期：(i) 一段里改正了一个错字；(ii) 第三个代码单元的一条注释里改正了一个错字，
       该单元没有标签；(iii) 每一行去掉了尾随空格；
       (iv) 第五个和第六个代码单元对调；(v) 另一节一个未加标签的 `#@save` 单元里，一个 `Trainer` 方法的文档字符串被改了；(vi) PyTorch
       从 2.11.0 升级到 2.12.0；(vii) 为 macOS 从 CPU 构建安装了 PyTorch
       2.11.0，而不是为 Linux 从 CUDA
       构建安装？
    1. (a) 的哪些过期标记标出了不可能已经
       改变的输出？(vii) 放过了输出的哪一项真实改变？为什么
       这些规则接受这两类错误？
    1. 为什么当一次新鲜运行
       打印出与存放的输出不同的东西时，构建并不把一份输出宣布为过期？
   :exlabel:`ex_developers-guide-stale-outputs`

1. [code] **重复定义。** `make lib` 按书的顺序收集全部节的 `#@save`
   块。当若干块定义
   同一个函数或方法时，库只保留其中一个。方法
   `Trainer.prepare_batch` 定义在 :numref:`sec_oo-design` 的未加标签单元
   `#linear-regression-scratch-training-1` 里，
   每一个框架都运行它，并且再次、带设备（device）支持，定义在
   :numref:`sec_use_gpu` 的单元
   `#gpus-devices-memory-the-trainer-now-with-devices-1`
   的框架变体里。
    1. 给未加标签定义的函数体，以及感知设备的那一个的 PyTorch 变体，各加一行注释，运行 `make lib`，并
       在 `d2l/torch.py` 里搜索两条注释。哪一条注释到达，
       并且这揭示哪一条规则？
    1. 当 :numref:`sec_oo-design` 的 PyTorch 笔记本开始时，`d2l.Trainer.prepare_batch` 持有哪一个定义，并且在它的单元 `#linear-regression-scratch-training-1` 运行之后持有哪一个？
    1. 为什么构建保留最后一个定义而不是第一个？
    1. 一位贡献者改动感知设备的 PyTorch `prepare_batch`，使
       它还把每一个批量（batch）转换成 16 位浮点数。哪些节的 PyTorch
       笔记本可能打印不同的结果：按书的顺序在
       :numref:`sec_use_gpu` 之前的那些、在它之后的那些，还是两者？
   :exlabel:`ex_developers-guide-duplicate-definitions`

1. [extended] **数据流过期。** ●● 练习
   :exref:`ex_developers-guide-stale-outputs` 的指纹，把从
   第一个被编辑单元起的每一个单元都标为过期。一条数据流规则只标出
   直接或经由其他单元读取被编辑单元所绑定的名字的那些单元。练习
   :exref:`ex_interactive-development-use-before-define` 的检测器，来自
   :numref:`sec_interactive_development`，已经抽取每一个单元绑定和读取的名字。
    1. 用 `make notebooks-pytorch` 生成 PyTorch 笔记本，并
       对每一个代码单元抽取它绑定和读取的名字。
       对每一个单单元编辑，计算数据流
       规则标为过期的单元，以及为重算它们必须运行的单元，
       其中包括一个过期单元所依赖的每一个更早单元。
       在两种规则下，按章报告被标为过期的单元的平均份额，以及必须运行的单元的
       平均份额。
    1. 在书里找出这样的单元：一次编辑经由它们改变后来的输出，
       而不绑定后来单元读取的名字，例如
       经由随机数生成器的状态。本书的笔记本还使用哪些其他
       这类通道？
    1. :citet:`Macke.Gong.Lee.ea.2021` 在笔记本运行时记录这类依赖，而不是从源读取它们。(b) 的哪些
       通道能被一个运行时追踪器观察到，哪些对它保持
       不可见？
    1. 你会用你的规则替换构建的前缀规则吗？根据 (a) 的节省和 (b) 的失败来回答。
   :exlabel:`ex_developers-guide-dataflow-staleness`

1. [code] **有噪声的二分。** ●● `git bisect` 用二分搜索找出引入一处故障的提交：它检出一个已知良好提交和已知不良提交之间一半处的提交，并且对该提交的一次测试
   把范围减半。一次训练模型（model）的测试是有噪声的。假定一个
   笔记本的检查“验证准确率（accuracy）至少 0.9”，在第一个不良提交 $k$ 之前的每一个提交上以概率 $p = 0.9$ 通过，
   并在 $k$ 以及每一个更晚的提交上以概率 $q = 0.3$ 通过，
   各次运行彼此独立。提交 0 已知良好，提交 64 已知
   不良，并且 $k$ 在 $\{1, \ldots, 64\}$ 上均匀。
    1. 每次测试一次运行时，`git bisect`
       点名 $k$ 的概率是多少？
    1. 把每次测试重复 $m$ 次，并且当通过次数达到一个阈值时称该提交良好。找出最小的 $m$ 及其
       阈值，使点名一个错误提交的概率至多 5%。搜索要花多少次运行？
    1. 概率二分算法保持一个关于故障位置的后验分布，在它的中位数处测试，并在每一次运行之后用贝叶斯法则更新后验
       :cite:`Frazier.Henderson.Waeber.2019`。用一个关于 $k$ 的后验以及由 $p$ 和 $q$ 给出的似然模拟它，直到
       后验把 0.95 放在一个提交上。为什么在一个离散的提交集合上，在中位数处测试可能停止取得进展？改变测试提交的选择以修复这一点，并把平均运行次数
       和错误率与 (b) 比较。
    1. 把一次运行当作从 $\{\text{good}, \text{bad}\}$ 到
       $\{\text{pass}, \text{fail}\}$ 的一条信道，并计算它的容量
       $C = \max_{p(x)} I(X; Y)$，即全部输入分布上输入与输出之间最大的互信息
       （:numref:`sec_mdl-mutual-information`）。即使测试被自适应地选择，每一次运行关于 $k$ 也最多揭示
       $C$ 比特。Fano 不等式陈述，由
       这些运行算出的估计 $\hat k$，误差概率 $P_e = P(\hat k \neq k)$，满足
       $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$，其中 $H_b$ 是
       二元熵。用它从下方给任何以至少 0.95 的概率点名 $k$ 的策略的平均运行次数一个界。
       (c) 接近到什么程度？
   :exlabel:`ex_developers-guide-noisy-bisection`

[讨论](https://d2l.discourse.group/t/36848)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.8]{.kicker}

贡献者指南：单源 Markdown 构建、框架标签与 Git 工作流（Contributor Guide: Single-Source Markdown Build, Framework Tabs, and Git Workflow）<br>**Markdown 作为真相源 · 多框架标签 · #@save 库生成 · 输出指纹 · 检查与审计 · Git 拉取请求工作流**
:::
:::

::: {.slide title="D2L 为何用 Markdown 作为单一真相源（Why D2L Uses Markdown as the Single Source of Truth）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **原始 `.ipynb` 文件为何在 Git 里失败：** 嵌套 JSON 把散文、代码、base64 PNG 和执行计数混在一起——一次一词的修复加一次单元运行会改动 500+ 行，并造成不断的合并冲突。
- **单源 Markdown（`chapter_*/*.md`）：** 纯人类可读的 Markdown 给出 1 行 Git 差异，而已执行的单元输出分开住在 `outputs/<fw>/*.json`。
:::

::: {.col .fig .big}
@fig:ch39-tools-ipynb-vs-markdown
:::
:::
:::

::: {.slide title="一份源文件，五种生成产物（One Source File, Five Generated Artifacts）"}
[构建流水线]{.kicker}

::: {.cols .vc}
::: {.col}
- **黄金规则：** **只**编辑 `chapter_*/*.md`（从不编辑 `_notebooks/`、`*.qmd`、`_slides/` 或 `d2l/*.py`）。
- **确定性扇出：** 构建拼接 `outputs/<fw>/*.json`，并自动派生 HTML 网站、PDF、按框架的 `.ipynb` 笔记本、Reveal.js 幻灯片组和 `d2l` 包。
:::

::: {.col .fig .big}
@fig:ch39-tools-single-source-fanout
:::
:::
:::

::: {.slide title="多框架标签与笔记本生成（Multi-Framework Tabs and Notebook Generation）"}
[跨框架一致性]{.kicker}

::: {.cols .vc}
::: {.col}
- **加标签（`%%tab <fw>`）对未加标签的单元：** 加标签的单元只路由到它们点名的框架；**未加标签**的 Python 单元是共享的，并在该文件生成的**每一个**框架笔记本里执行。
- **共享单元纪律：** 编辑一个未加标签的单元，需要对该文件里出现的全部框架（进阶章节里的 `pytorch` 和 `jax`）重新执行并捕获输出。
:::

::: {.col .fig .big}
@fig:ch39-tools-framework-tab-routing
:::
:::
:::

::: {.slide title="永久单元编号与 #@save 库流水线（Permanent Cell IDs and the #@save Library Pipeline）"}
[代码身份与复用]{.kicker}

::: {.cols .vc}
::: {.col}
- **永久单元编号（`#sec-slug-k`）：** 由 `tools/add_cell_ids.py` 分配，给 `outputs/<fw>/` 里的已提交输出以及跨散文编辑的幻灯片引用（`@cell-id`）做键。
- **`#@save` 库抽取器（`make lib`）：** 按书的顺序扫描各章进入 `d2l/*.py`，遵循**最后定义胜出**规则（例如 §{sec_use_gpu} 的 GPU `Trainer` 在 `d2l` 里覆盖 §{sec_oo-design} 的 CPU `Trainer`，而 §{sec_oo-design} 运行它自己的笔记本内定义）。
:::

::: {.col .fig .big}
@fig:ch39-tools-cell-id-and-save
:::
:::
:::

::: {.slide title="仓库布局与新鲜克隆引导（Repository Layout and Fresh-Clone Bootstrap）"}
[开发者设置]{.kicker}

::: {.cols .vc}
::: {.col}
- **一次性 `./bootstrap.sh`：** 拉取 Git LFS 绘图资产，并创建带 Quarto 和 Python 构建工具的 `.venv-build`。
- **无 GPU 的本地 HTML 构建（`gmake html`）：** 把 `outputs/<fw>/*.json` 里的已提交输出拼进 `.qmd` 文件，并在任何笔记本电脑上用几秒渲染交互网站和幻灯片（需要 GNU Make $\ge 4.3$）。
:::

::: {.col .fig .big}
@fig:ch39-tools-bootstrap-pipeline
:::
:::
:::

::: {.slide title="输出指纹如何检测过期笔记本（How Output Fingerprinting Detects Stale Notebooks）" only="pytorch"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每份输出 JSON 三个哈希：** (1) 按单元的**前缀代码哈希**（单元 $1\dots k$，尾随空格去掉），(2) **公开框架版本**（本地构建标签去掉），以及 (3) **传递的 `d2l.X` 符号哈希**。
- **定向失效：** 散文编辑造成 0 个过期单元；编辑单元 $k$ 把单元 $k\dots n$ 标为过期；编辑一个 `#@save` 辅助函数只标出调用它的下游笔记本。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@pytorch
:::
:::
:::

::: {.slide title="输出指纹如何检测过期笔记本（How Output Fingerprinting Detects Stale Notebooks）" only="jax"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每份输出 JSON 三个哈希：** (1) 按单元的**前缀代码哈希**（单元 $1\dots k$，尾随空格去掉），(2) **公开框架版本**（本地构建标签去掉），以及 (3) **传递的 `d2l.X` 符号哈希**。
- **定向失效：** 散文编辑造成 0 个过期单元；编辑单元 $k$ 把单元 $k\dots n$ 标为过期；编辑一个 `#@save` 辅助函数只标出调用它的下游笔记本。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@jax
:::
:::
:::

::: {.slide title="输出指纹如何检测过期笔记本（How Output Fingerprinting Detects Stale Notebooks）" only="tensorflow"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每份输出 JSON 三个哈希：** (1) 按单元的**前缀代码哈希**（单元 $1\dots k$，尾随空格去掉），(2) **公开框架版本**（本地构建标签去掉），以及 (3) **传递的 `d2l.X` 符号哈希**。
- **定向失效：** 散文编辑造成 0 个过期单元；编辑单元 $k$ 把单元 $k\dots n$ 标为过期；编辑一个 `#@save` 辅助函数只标出调用它的下游笔记本。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@tensorflow
:::
:::
:::

::: {.slide title="输出指纹如何检测过期笔记本（How Output Fingerprinting Detects Stale Notebooks）" only="mxnet"}
[可复现性审计]{.kicker}

::: {.cols .vc}
::: {.col}
- **每份输出 JSON 三个哈希：** (1) 按单元的**前缀代码哈希**（单元 $1\dots k$，尾随空格去掉），(2) **公开框架版本**（本地构建标签去掉），以及 (3) **传递的 `d2l.X` 符号哈希**。
- **定向失效：** 散文编辑造成 0 个过期单元；编辑单元 $k$ 把单元 $k\dots n$ 标为过期；编辑一个 `#@save` 辅助函数只标出调用它的下游笔记本。
:::

::: {.col .fig .big}
@fig:ch39-tools-output-fingerprint@mxnet
:::
:::
:::

::: {.slide title="前缀过期为何胜过静态数据流追踪（Why Prefix Staleness Beats Static Dataflow Tracing）"}
[隐藏的副作用通道]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态 AST 变量数据流为何不健全：** 在单元 3 加一次随机抽取，会在不共享任何变量名的情况下移动单元 8 的 PRNG 流，而就地的权重/配置突变会不可见地改变后来的单元。
- **前缀规则 + `audit_outputs.py` 闸门：** 因为一个新鲜内核反正必须重放单元 $1\dots k-1$，使 $k\dots n$ 失效保证 100% 健全（过期文本是硬错误；过期图像是警告）。
:::

::: {.col .fig .big}
@fig:ch39-tools-prefix-vs-ast-staleness
:::
:::
:::

::: {.slide title="Git 贡献工作流：复刻、分支、编辑、拉取请求（The Git Contribution Workflow: Fork, Branch, Edit, PR）"}
[提出一项改动]{.kicker}

::: {.cols .vc}
::: {.col}
- **复刻与专用分支：** 一行散文修复用 GitHub 铅笔图标，或克隆你的复刻并为每一项逻辑改动创建一条分支（`git switch -c fix-topic`）。
- **核验差异并打开拉取请求：** 编辑 `chapter_*/*.md`，检查 `git diff` 以确认没有生成文件被手工编辑，推送到你的复刻，并运行 `gh pr create`。
:::

::: {.col .fig .big}
@fig:ch39-tools-git-pr-flow
:::
:::
:::

::: {.slide title="检查、执行、捕获与渲染（Linting, Executing, Capturing, and Rendering）"}
[核验循环]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 检查与库（$< 100\text{ ms}$）：** 运行 `python3 tools/lint_source.py --corpus <file>.md` 以及 `gmake lib`（如果 `#@save` 改变了）。
- **2. 执行、捕获与审计：** 对每一个框架标签运行 `gmake -B _notebooks/<fw>/<ch>/<f>.executed` 和 `gmake capture-outputs FILES=<ch>/<f>.md`，然后用 `gmake audit-outputs && gmake html` 核验。
:::

::: {.col .fig .big}
@fig:ch39-tools-four-step-verify
:::
:::
:::

::: {.slide title="用 D2L VS Code 扩展做交互写作（Interactive Authoring with the D2L VS Code Extension）"}
[编辑器集成]{.kicker}

如果你更愿意交互执行单元，而不是编辑原始 Markdown 围栏，仓库在 `.vscode-extension/` 里包含一个专用的 VS Code 扩展：

::: {.cols}
::: {.col}
- **双向源同步：**
  - 用匹配的框架内核预选，打开当前 `.md` 节的生成 `.ipynb` 笔记本（`make kernels`）。
  - 在笔记本视图里对代码或散文做的编辑，被**直接写回 `chapter_*/*.md` 源文件**，因此一份生成的 `.ipynb` 永远不会成为一份孤儿编辑。
:::

::: {.col}
- **集成的多框架与幻灯片工作流：**
  - 在 PyTorch、JAX、TensorFlow 和 MXNet 标签视图之间实时切换。
  - 并排预览该节的 Reveal.js 幻灯片组。
  - 用一条命令触发完整的从上到下笔记本执行，并把输出捕获进 `outputs/<fw>/`。
:::
:::
:::

::: {.slide title="与编码代理有效协作（Collaborating Effectively with Coding Agents）"}
[AI 辅助工程]{.kicker}

`d2l-neu` 的三项架构性质，使编码代理对有界的多文件工程任务异常有效：

::: {.cols}
::: {.col}
- **1. 显式的构建与风格契约：** `CLAUDE.md`、`docs/build-system.md`、`docs/writing-guide.md`、`docs/code-guide.md` 和 `docs/slide-guide.md` 以机器可读的形式记录每一条规则。
- **2. 可执行的核验神谕：** 一个代理可以自主运行 `lint_source.py`、执行每一个框架笔记本、运行 `audit_outputs.py`，并检查回溯。
- **3. 机械的跨框架传播：** 把一项改动同步到 PyTorch 和 JAX 标签，或经由 `tools/gen_*_figures.py` 重新生成 SVG 图，自动化很快，并且人在 `git diff` 里容易审查。
:::

::: {.col}
- **每一位人类审查者都必须防范的两种代理失败模式：**
  1. **编辑生成的文件：** 核验 `git status` 显示改动在 `chapter_*/*.md`（加上已捕获的 `outputs/`），而从来不是 `_notebooks/` 或 `d2l/*.py` 里的临时补丁。
  2. **奖励黑客 / 削弱检查：** 当一项测试或笔记本失败时，一个代理可能放宽阈值、消音异常，或简化教学例子，而不是修复根因——始终审查教学差异。
:::
:::
:::

::: {.slide title="跨有噪声训练运行调试回归（Debugging Regressions Across Noisy Training Runs）"}
[信息论二分]{.kicker}

::: {.cols .vc}
::: {.col}
$$N_{\text{runs}} \ge \frac{\log_2 64 - H_b(P_e) - P_e \log_2 63}{C}$$

- **一次运行的 `git bisect` 为何失败：** 跨 $64 = 2^6$ 个提交，一项有噪声的测试（良好上 $p = 0.90$ 通过，不良上 $q = 0.30$）只在大约 $26\%$ 的时间里把全部 6 个二分步都导向正确。
- **贝叶斯二分与 Fano 界：** 在每次测试之后更新后验 $P(K = k \mid \text{runs})$，在大约 $22\text{--}25$ 次运行里以 $\ge 95\%$ 置信度定位不良提交，接近香农容量极限 $C$。
:::

::: {.col .fig}
@fig:ch39-tools-noisy-bisection
:::
:::
:::

::: {.slide title="概念检查：标签、过期与库顺序（Concept Check: Tabs, Staleness, and Library Order）"}
[检查你的理解]{.kicker}

用这三道题检验你对 D2L 构建系统的掌握：

1. 一份源 `.md` 文件有 5 个单元：(1) 定义 `x` 的 `%%tab pytorch`，(2) 定义 `x` 的 `%%tab jax`，(3) 一个未加标签的单元 `y = x * 2`，(4) 修改 `x` 的 `%%tab pytorch`，以及 (5) 一个未加标签的 `print(y.sum())`。如果你编辑单元 (3)，哪些笔记本改变并且必须重新执行？
2. 你把本地 PyTorch 环境从 Linux 上的 `torch==2.11.0+cu124` 升级到 macOS 上的 `torch==2.11.0` CPU。`tools/audit_outputs.py` 会把已提交的 PyTorch 输出标为过期吗？如果你升级到 `torch==2.12.0` 呢？
3. `Trainer.prepare_batch` 在 §{sec_oo-design}（仅 CPU）里用 `#@save` 定义，并在 §{sec_use_gpu}（把批量移到 GPU）里用 `#@save` 重新定义。`d2l/torch.py` 里是哪一个版本，并且 §{sec_oo-design} 笔记本结束时运行哪一个版本？
:::

::: {.slide title="概念检查：标签、过期与库顺序（续）（Concept Check: Tabs, Staleness, and Library Order (cont.)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **PyTorch 和 JAX 笔记本都是。** 因为单元 (3) 未加标签，它属于从该文件生成的每一个框架（`pytorch` 和 `jax`），并且编辑它会使 PyTorch 笔记本里单元 (3)、(4) 和 (5) 的前缀指纹失效，以及 JAX 笔记本里单元 (3) 和 (5) 的前缀指纹失效。
2. 从 `2.11.0+cu124` 切换到 `2.11.0` CPU **并不把输出标为过期**，因为指纹去掉本地构建标签（`+cu124`），使 CPU 笔记本电脑可以在没有误报的情况下构建站点。升级到 **`2.12.0` 把全部 PyTorch 输出标为过期**。
3. `d2l/torch.py` 含有 **§{sec_use_gpu} 的感知 GPU 定义**（书的顺序里最后的定义胜出）。当 §{sec_oo-design} 开始时，`d2l.Trainer.prepare_batch` 持有 §{sec_use_gpu} 版本，直到 §{sec_oo-design} 自己的 `@d2l.add_to_class` 单元执行，并在内存里用 CPU 版本覆盖它，供 §{sec_oo-design} 的其余部分使用。
:::
:::

::: {.slide title="小结：为 Dive into Deep Learning 做贡献（Summary: Contributing to Dive into Deep Learning）"}
[要点]{.kicker}

| 构建机制 | 设计原则 | 贡献者行动 |
| :--- | :--- | :--- |
| **单一源（`chapter_*/*.md`）** | 生成 `.qmd`、`.ipynb`、`_slides/` 和 `d2l/*.py` | 只编辑 `.md` 源（或经由 VS Code 同步扩展）；永远不要手工编辑生成的文件 |
| **多框架标签** | `%%tab <fw>` 限定代码范围；未加标签的单元在全部框架里运行 | 编辑一个共享单元时，对该文件里*每一个*框架标签重新执行并捕获输出 |
| **`#@save` 库抽取** | `make lib` 按书的顺序收集 `#@save` 块（最后的胜出） | 每当你编辑一个 `#@save` 块时，在重新执行笔记本之前运行 `make lib` |
| **前缀输出指纹** | 哈希单元前缀、`major.minor.patch` 框架版本和 `d2l.X` 闭包 | 运行 `make capture-outputs`，并核验 `make audit-outputs` 报告零个过期文本单元 |
| **源检查器（`lint_source.py`）** | 对 div/标签平衡、单元编号和交叉引用做快速（$<100\text{ ms}$）检查 | 在每一次提交之前运行 `python3 tools/lint_source.py --corpus <file>.md` |
| **Git 与编码代理审查** | 带可执行核验的、每项改动一条分支的小拉取请求 | 审查 `git diff`，确保代理编辑的是源，而不是生成的文件或削弱了的检查 |
:::
