# 生态（Ecosystem）
:label:`sec_software_ecosystem`

本书里的大多数模型（model）都是从头训练（training）的，在 Fashion-MNIST 上或在
《时间机器》（*The Time Machine*）上，好让每一步都看得见。真实项目很少
这样开始。它从别人的工作开始：一份预训练（pretraining）检查点（checkpoint）、
一份公开数据集（dataset）、随论文发布的代码。假定你想要一个模型
来给一家小公司的支持工单分类。在 Hugging
Face Hub 上搜索文本分类器（classifier），会返回十几万个
候选，每一个都有下载次数，许多还有模型卡和
基准（benchmark）分数。你该先试哪一个？它报告的分数
会在你的工单上成立吗？明年你加载的模型，还会是你
今天评估过的那一个吗？

这些是关于证据和身份的问题，而不是关于训练。
回答它们，意味着像软件工程师对待依赖那样对待外部产物：在社区存放它们的地方找到它们，用你自己任务上的
测量来判断它们，而不是只看排名，并记录你用了哪一个
版本、在哪一种许可证之下。没有这份记录，结果
就无法复现。一份善意下载的检查点，除非先检查它的文件格式，也可能在你的机器上运行
代码。本节
跟在硬件各节之后，因为选择模型和选择
机器互相约束。我们先看模型和数据集
以及论文在哪里找到，然后看如何阅读基准和排行榜，再看
少数几个让实践者保持知情的来源，最后看如何钉住、检查并许可我们下载的东西。

## 模型、数据与论文的来源（Sources of Models, Data, and Papers）

### 模型（Models）

[Hugging Face Hub](https://huggingface.co/models) 截至 2026 年 11 月列出超过三百万个公开模型。每个模型住在一个 Git
仓库里，带有模型卡，以及与本书所用库的集成。流行并不确立适用性，因此按任务搜索，
检查新近程度和下载次数，并阅读模型卡。另外几个来源补充 Hub：

* [ModelScope](https://modelscope.cn/)，阿里巴巴的中心，托管中文开源模型生态的很大一部分，截至
  2026 年 11 月超过 28 万个模型。
* [Kaggle Models](https://www.kaggle.com/models) 托管经过整理的权重（weight），接入
  Kaggle 的竞赛和笔记本（notebook）基础设施
  （:numref:`sec_hosted_notebooks`）。
* [Ollama library](https://ollama.com/library) 是一份短的、经过整理的
  为本地运行时打包的模型列表（:numref:`sec_model_serving`）。
* [`timm`](https://huggingface.co/timm) 提供广泛的
  视觉骨干网络（backbone）集合，[Civitai](https://civitai.com/) 托管社区的
  图像生成检查点和 LoRA 适配器（adapter）。

### 数据集（Datasets）

[Hugging Face Datasets](https://huggingface.co/datasets)（截至 2026 年 11 月超过一百万个公开数据集）和
[Kaggle](https://www.kaggle.com/datasets) 覆盖大多数监督需求。对
预训练规模的文本，谱系从原始的
[Common Crawl](https://commoncrawl.org/) 经过滤的衍生集。
[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) 在 2024 年发布时持有 15
万亿词元（token），后来的版本加入更新的爬取之后超过 18.5 万亿，多语言的 FineWeb2 把
同一条流水线用到 1,000 多种语言。FineWeb 现在是预训练的常见开放
基线（baseline），也就是 C4 在 2019 年随 T5 发布之后扮演的角色。对图像–文本对，
[DataComp](https://www.datacomp.ai/) 提供 LAION 的替代，
强调受控的数据集构建与评估。更老、
非常大的语料有时只能通过
[Academic Torrents](https://academictorrents.com/) 获得。无论来源如何，
数据集都有版本、许可证和有文档的失败模式，正如
模型一样。采用之前先读数据集的文档。

### 论文与代码（Papers and Code）

新工作最先出现在 [arXiv](https://arxiv.org/list/cs.LG/recent)。
[Hugging Face Papers](https://huggingface.co/papers) 整理每日首页，并把论文链接到它们的代码。当 Papers with
Code——多年来从论文到代码和基准的索引——于 2025 年 7 月关闭时，它接过了这一角色；它的地址现在重定向到那里，它的历史数据作为一份冻结的[归档](https://github.com/paperswithcode/paperswithcode-data)存活下来。
这件事是不要让项目依赖某一个外部索引的理由。
[Semantic Scholar](https://www.semanticscholar.org/) 和
[alphaXiv](https://www.alphaxiv.org/) 帮助搜索和讨论。
发布的代码通常住在 GitHub 上，那里的议题历史、最近提交
和报告的复现，是论文本身之外的证据。

## 基准与排行榜（Benchmarks and Leaderboards）

排行榜按一项测量给模型排名，而项目需要一个在另一项、也就是它自己的任务上表现好的模型。静态基准也会老化：
模型把它刷满，或它的题目泄漏进训练数据。两次
退役同时展示了这两点。Open LLM Leaderboard 曾在一万多个开源模型上运行固定基准，
在模型把它们刷满之后于 2024 年更换了基准，并于 2025 年退役。
2026 年 2 月，OpenAI 停止报告 SWE-bench Verified——一组给编码代理的真实
GitHub 议题——理由是污染，以及拒绝
正确修复的测试，并推荐更难的
[SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro)。因此模型
选择结合几种证据：

* [Arena](https://arena.ai/)，从前的 LMArena 和 Chatbot Arena，按盲测的成对人类偏好给
  模型排名。它测量该站点用户
  平均偏好什么，这可能与目标任务所需的不同。
* [LiveBench](https://livebench.ai/) 通过定期发布新
  题目并扣留最新题目来限制污染。
* 能力基准，例如给编码代理的 [SWE-bench](https://www.swebench.com/)，
  遵循一种能力一份基准的模式；数学、长
  上下文（context）和安全各有自己的。
* [Artificial Analysis](https://artificialanalysis.ai/) 跨模型和提供方测量质量、
  价格和延迟（latency）。
* [OpenRouter rankings](https://openrouter.ai/rankings) 按客户发给它们的词元数给模型排序，这是一种显示出来的偏好，在它与质量排行榜不一致时最有教益。

形成一份短名单之后，从目标任务构建一个小的评估集，
并在上面运行每一个候选。在目标任务上，排行榜上彼此相邻的模型，差别常常远大于它们的排行榜
分数，而且并不总是同一顺序。贯穿本书的评估纪律
（留出数据、有意义的基线、误差分析）对*选择*
模型同样适用，正如它对训练它们一样。

## 信息来源（Information Sources）

新模型、论文和工具每天出现，没有人能读完每一则
公告。一小套有意挑选的来源，比一条连续的信息流更容易判断。一套可行的组合，截至 2026 年 11 月：

* [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)，一个报告开放权重发布、量化（quantization）、硬件（hardware）测量和
  复现尝试的社区。
* Hugging Face Papers 的每日精选，而不是 arXiv 每天收到的数百篇
  论文。
* 一份通讯，例如 Andrew Ng 的
  [*The Batch*](https://www.deeplearning.ai/the-batch/)、Jack Clark 的
  [*Import AI*](https://importai.substack.com/)，或 Sebastian Raschka 的
  [*Ahead of AI*](https://magazine.sebastianraschka.com/)。
* 面向系统的 [GPU MODE](https://github.com/gpu-mode/lectures) 讲座和
  社区，以及面向开放研究的
  [EleutherAI community](https://www.eleuther.ai/community)。

社交媒体是实验室宣布结果的地方。用它来发现它们，并
改为引用论文或模型卡。本章引言（:numref:`chap_appendix_tools`）
列出长篇参考。

## 管理外部产物（Managing External Artifacts）

### 钉住的修订（Pinned Revisions）

一个模型不只是它的权重。分词器（tokenizer）、预处理、
配置、许可证和修订，都决定一个结果能否被
复现（:numref:`fig_tools_model_artifact`）。

![一份可复用的模型产物结合配置、权重、预处理、文档，以及一个不可变的修订。](../img/tools-ecosystem-artifact.svg)
:label:`fig_tools_model_artifact`

Hub 仓库是 Git 仓库，当所有者推送一次提交时，分支 `main` 会移动。要在明天加载同样的文件，下载一个特定的
提交：

```text
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="organization/model-name",
    revision="0123456789abcdef",          # an immutable commit, not main
    allow_patterns=["*.json", "*.safetensors"],
)
```

一份小小的清单显式记录模型身份。在生产中，加上
文件哈希、库版本和一份评估记录：

```{.python .input #software-ecosystem-manifest}
from dataclasses import asdict, dataclass
import json

@dataclass(frozen=True)
class Artifact:
    repository: str
    revision: str
    task: str
    license: str
    parent: str | None = None

artifact = Artifact(repository="organization/model-name",
                    revision="0123456789abcdef",
                    task="text-generation", license="apache-2.0")
print(json.dumps(asdict(artifact), indent=2))
```

同样的钉住适用于*衍生*产物。一份没有其基础模型修订的 LoRA 适配器是不完整的，一次量化转换（GGUF
或 AWQ，见 :numref:`sec_model_serving`）是一份新产物，必须检查它对来源的数值
保真度。`Artifact` 的字段 `parent`
记录衍生产物所依据的那份产物。

### 安全与许可证（Security and Licenses）

下载的模型是你软件供应链的一项输入，带着与任何第三方库相同的
安全和许可问题：

* 优先使用 **safetensors**，一种只存放张量（tensor）的容器。旧的
  基于 pickle 的检查点在加载时可以执行任意代码。Hub
  扫描这类文件中已知的恶意模式，这降低风险但
  并不消除它。
* `trust_remote_code=True` 在你的机器上运行来自仓库的 Python。
  阅读并钉住那段代码，并且只在架构
  需要时使用该标志。
* “开放”跨越很宽的许可证范围：宽松的 Apache 或 MIT 权重、
  带商业门槛的可接受使用许可证、仅研究发布，
  以及按账户接受条款的受限模型。记录钉住修订的许可证，因为仓库可以在修订之间更改许可证。
* Hub 客户端缓存它们下载的每一个文件，`~/.cache/huggingface` 里几十到几百
  吉字节很常见。`hf cache ls` 列出
  缓存，`hf cache rm` 删除一个仓库或修订，`hf cache prune`
  去掉不再有任何分支或标签指向的修订，连同
  未完成的下载。

有了这些习惯，在中心上找到的模型就成为你可以
辩护、复现和审计的依赖。它们并不解决的，是模型
对你的任务是否足够好；只有在你自己数据上的评估才能回答
这一点，下面的练习展示这样一次评估必须有多大，才能
把两个模型分开。

## 小结

预训练模型、数据集和论文大多在 Hugging Face
Hub 及其补充来源上，以及在 arXiv 上找到。偏好排名、
抗污染基准、能力基准以及
价格与延迟数据，各自测量不同的东西，并且基准会在模型把它们刷满或记住它们时退役，因此没有单一排行榜
能敲定一次选择。模型的
选择建立在从你自己任务构建的一次小评估上，并带有误差条。
每一份外部产物都是供应链依赖：钉住它的修订，
优先使用 safetensors，审查远程代码，并记录它的许可证和父产物。

## 练习

1. **Arena 上的评分差距。** Arena（从前的 LMArena）把 :numref:`sec_regularized` 的 Bradley–Terry 模型
   拟合到成对投票
   :cite:`Chiang.Zheng.Sheng.ea.2024`，并在 Elo
   尺度上报告分数。忽略平局时，模型 A 以概率
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   击败模型 B，其中 $R_A$ 和 $R_B$ 是报告的分数。
    1. 对分数差 $R_A - R_B$ 为 10、20、50
       和 100 分，计算这一概率。
    1. 在 $R_A = R_B$ 附近线性化 $P(A \succ B)$，并证明从两个实力相近的模型之间 $v$ 次独立投票估计出的差距
       $R_A - R_B$，标准误大约是 $347/\sqrt{v}$
       分。在 20 分的差距落到距零两个
       标准误之前，需要多少次投票？
    1. 模型 A 在全部投票上领先模型 B 20 分。在投给与你的任务相似的提示的 10%
       投票上，B 赢 60%。A 在其余投票上的胜率是多少？这一结果对
       在 A 和 B 之间做选择意味着什么？
   :exlabel:`ex_software-ecosystem-rating-gaps`

1. **一次修订钉住什么。** 一个 Hugging Face 仓库可以用
   分支 `main`、标签如 `v1.0`、拉取请求（pull request）引用
   如 `refs/pr/3`，或 40 个字符的提交哈希来寻址。
    1. 这些标识符里哪些总是指向同样的文件，
       哪些明天可能指向不同的文件？谁能移动它们中的每一个？数据集仓库以同样方式寻址，
       `HuggingFaceFW/fineweb` 把每一个更早版本保存在以它命名的分支里，例如 `v1.3.0`。一份训练清单应当记录该数据集的哪一个标识符？
    1. 一个仓库的钉住提交含有一份 `config.json`，其
       `auto_map` 条目写着
       `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`。
       在 `trust_remote_code=True` 下，`transformers` 随后从仓库 `other-org/shared-code` 导入
       `modeling.py`。阅读
       `transformers/dynamic_module_utils.py` 里的
       `get_class_from_dynamic_module`。当你只传入带你的提交的 `revision` 时，运行的是
       `modeling.py` 的哪一个修订，清单因此必须记录什么？
    1. 指出三项输入，它们位于所涉及的全部仓库之外，
       并且在每一个仓库都钉到一次提交时，仍会改变已加载模型的输出。

1. [code] **加载时的代码。** Python 的 `pickle` 通过
   调用对象的 `__reduce__` 方法返回的任何可调用对象，并带上它返回的参数，来重建对象。
    1. 写一个类，其 `__reduce__` 返回
       `(print, ("code ran during load",))`。把一个实例用
       `torch.save` 存进一个还持有张量的字典，并用 `torch.load` 加载
       该文件两次：一次用默认参数，一次
       用 `weights_only=False`。每一种情形发生了什么？仓库 `openai-community/gpt2` 里哪一个文件——它还持有
       `model.safetensors`、`tf_model.h5` 和 `flax_model.msgpack`——被同一套反 pickle 机制读取？
    1. 在 `weights_only=True` 下，`torch.load` 仍解释 pickle
       操作码流，但只接纳一份类和
       函数的允许列表。在 PyTorch 2.5.1 及更早版本里，这一限制可以被
       绕过，使得加载一份特制文件会运行任意代码
       （CVE-2025-32434）。为什么 safetensors 加载器不需要这样一份
       允许列表？当你从一个你不信任的仓库加载 safetensors 模型时，还剩下哪些风险？

1. [extended] **针对任务的模型选择。** ● 选择一项你熟悉的任务，例如回答你领域里的支持问题，或从你处理的文档里抽取字段。
    1. 用 Arena 或 LiveBench、一项针对你的任务所需能力的基准，以及 Artificial Analysis，列出三个模型。排名在哪里
       不一致？用意见不一致的排行榜各自测量什么，解释每一处不一致。
    1. 从你的任务构建一个评估集。用
       :numref:`subsec_mdl-paired-comparisons` 的成对比较标准误分析，为会改变你的选择的最小准确率（accuracy）差别选择它的大小。
       加上一个随机基线和一个简单的启发式基线，例如
       最常见的回答或关键词匹配。
    1. 在该集合上运行短名单和基线。报告每一个分数
       及其标准误，以及两个模型之间每一个差别
       及其成对标准误。哪些差别被分辨出来，你的排名是否与排行榜一致？

    *改编自 Chip Huyen 的
    [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html)，
    “Model selection”。*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

1. [code] **从零实现一个张量容器。** ● 一份 safetensors 文件
   由一个 8 字节无符号小端整数 $N$、一个 $N$ 字节的
   UTF-8 JSON 头，以及一个字节缓冲区构成。头把每个张量
   名字映射到它的 `dtype`（例如 `"F32"` 或 `"I64"`）、它的 `shape`，以及它的
   `data_offsets`，一对相对于
   缓冲区起点的字节位置 `[begin, end)`。可选键 `__metadata__` 把字符串
   映射到字符串。张量以小端字节序和
   行主序布局存放。
    1. 只用
       `json`、`struct` 和 `numpy`，为 NumPy 数组的字典写出 `save_tensors(path, tensors, metadata)` 和
       `load_tensors(path)`。检查一次往返能复现
       这些数组。如果安装了 `safetensors` 包，也检查
       `safetensors.numpy.load_file` 能读取你的文件。
    1. 给 `load_tensors` 加上一个参数，通过 `np.memmap` 加载一个点名的张量，
       而不读取缓冲区的其余部分。
    1. 只用两次 HTTP 范围请求，读取 `openai-community/gpt2` 修订
       `607a30d783dfa663caf39e06633721c8d4cfcd7e` 的 `model.safetensors` 的头，
       并从形状（shape）计数存放的值。
       为什么这个计数超过 GPT-2
       small 的 1.24 亿参数（parameter）？
    1. 列出加载器在信任来自未知来源的头之前必须执行的检查。为每一项检查构造一份违反它的畸形文件，并确认你的加载器拒绝全部这些文件。

[讨论](https://d2l.discourse.group/t/36845)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.5]{.kicker}

生态：预训练模型、数据集、排行榜与供应链安全（Ecosystem: Pretrained Models, Datasets, Leaderboards, and Supply-Chain Safety）<br>**模型中心 · FineWeb 与 DataComp · 基准污染 · Arena Elo · 提交钉住 · safetensors 对 pickle · 许可**
:::
:::

::: {.slide title="外部产物是供应链依赖（External Artifacts Are Supply-Chain Dependencies）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 发现与领域选择：** 从 300 万+ 公开检查点里列出候选，并核验排行榜分数是否在你的领域数据上成立。
- **2. 逐位身份与可复现性（reproducibility）：** 锁定权重、配置和分词器的精确 40 字符 Git 提交 SHA，使六个月后的运行仍然相同。
- **3. 安全与法律合规：** 用 `safetensors` 防止 pickle 远程代码执行利用，并在部署之前核验该提交的许可证条款。
:::

::: {.col .fig .big}
@fig:ch39-tools-artifact-supply-chain
:::
:::
:::

::: {.slide title="社区在哪里托管模型与权重（Where the Community Hosts Models and Weights）"}
[模型仓库]{.kicker}

::: {.cols .vc}
::: {.col}
- **基础与全球中心：** Hugging Face Hub（300 万+ 以 Git 为后端、带 `safetensors` 和模型卡的仓库）以及 ModelScope（28 万+ 模型）。
- **托管与本地推理（inference）目录：** Kaggle Models 直接挂载在 `/kaggle/input`，无需下载；Ollama 打包量化的 GGUF 权重加聊天模板。
- **领域集合：** `timm` 标准化 PyTorch 视觉骨干网络，Civitai 托管扩散（diffusion）适配器。
:::

::: {.col .fig .big}
@fig:ch39-tools-model-hubs-map
:::
:::
:::

::: {.slide title="开放数据集与网络规模预训练谱系（Open Datasets and Web-Scale Pretraining Lineage）"}
[数据仓库]{.kicker}

::: {.cols .vc}
::: {.col}
- **网络规模文本预训练谱系：** 原始 Common Crawl WARC 归档 $\to$ 过滤后的 **C4**（T5，2019）$\to$ **FineWeb**（$15\text{T}\to 18.5\text{T+}$ 去重词元）以及 **FineWeb2**（$1{,}000+$ 种语言）。
- **监督与多模态语料：** HF/Kaggle Datasets 提供 Arrow 流式读取，**DataComp** 整理可审计的图像–文本对，Academic Torrents 分发数 TB 的归档。
:::

::: {.col .fig .big}
@fig:ch39-tools-pretraining-lineage
:::
:::
:::

::: {.slide title="跟踪论文、代码与复现（Tracking Papers, Code, and Replications）"}
[研究发现]{.kicker}

::: {.cols .vc}
::: {.col}
- **主要发现渠道：** **arXiv**（`cs.LG`、`cs.CL`、`cs.CV`）、**Hugging Face Papers**（把预印本直接链接到权重、数据集和 GitHub 代码），以及 **Semantic Scholar / alphaXiv**。
- **Papers with Code 的教训（2025 年 7 月关闭）：** 中心化的基准索引可以关停——永远不要让你的构建或评估流水线依赖某一个外部站点保持在线。
:::

::: {.col .fig .big}
@fig:ch39-tools-papers-to-code
:::
:::
:::

::: {.slide title="静态排行榜为何老化并饱和（Why Static Leaderboards Age and Saturate）"}
[基准衰减]{.kicker}

::: {.cols .vc}
::: {.col}
- **三种衰减机制（古德哈特定律，Goodhart's Law）：** 网络爬取中的测试集污染、跨数千次检查点合并的选择过拟合（overfitting），以及在有缺陷的单元测试上的天花板饱和。
- **标志性退役：** 静态的 **Open LLM Leaderboard** 在任务饱和之后于 2025 年退役，**SWE-bench Verified** 被抗污染的 **SWE-bench Pro** 取代（2026 年 2 月）。
:::

::: {.col .fig .big}
@fig:ch39-tools-benchmark-decay
:::
:::
:::

::: {.slide title="五种互补的模型证据（Five Complementary Types of Model Evidence）"}
[评估候选]{.kicker}

::: {.cols .vc}
::: {.col}
- **人类偏好与动态测试：** **Arena**（`arena.ai`）测量盲测成对人类偏好（Elo），而 **LiveBench** 轮换扣留的客观题目以挫败污染。
- **能力、经济学与用量：** 结合领域能力套件（SWE-bench Pro）、**Artificial Analysis**（质量对 tok/s 和 $\$/\text{M}$ 词元），以及 **OpenRouter** 生产词元用量。
:::

::: {.col .fig .big}
@fig:ch39-tools-five-evidence-types
:::
:::
:::

::: {.slide title="成对 Arena 评分的统计分辨力（Statistical Resolution of Pairwise Arena Ratings）"}
[Bradley–Terry Elo 数学]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(A \succ B) = \frac{1}{1 + 10^{-\Delta R/400}}, \qquad \text{SE} \approx \frac{347}{\sqrt{v}}$$

- **样本量要求：** $+20$ Elo 的差距（$52.9\%$ 胜率）需要 **$v \ge (347/10)^2 \approx 1{,}204$ 次对决投票**，才刚达到 $2\,\text{SE}$。
- **领域混合反转：** 全球领先 $+20$ Elo 的模型，仍可能在与你的领域任务匹配的 $10\%$ 提示上输掉 **$40\%\text{--}60\%$**。
:::

::: {.col .fig}
@fig:ch39-tools-arena-elo-resolution
:::
:::
:::

::: {.slide title="针对任务的评估纪律（Task-Specific Evaluation Discipline）"}
[为你的领域做选择]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 列出 3–4 个候选：** 按许可证、参数量和显存/延迟上限过滤公开排行榜。
- **2. 定出成对领域评估集的大小：** 抽取真实工作流输入，经由成对标准误 $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$ 定出 $n$，并包含平凡基线和快速启发式基线。
- **3. 检查不一致的对：** 在上线之前审计模型 A $\neq$ 模型 B 的例子。
:::

::: {.col .fig .big}
@fig:ch39-tools-domain-eval-pipeline
:::
:::
:::

::: {.slide title="一份可复现模型产物的解剖（Anatomy of a Reproducible Model Artifact）"}
[产物身份]{.kicker}

一个“模型”从来不只是一个权重张量文件——复现它的预测，需要在一个不可变修订上锁定五个耦合的组件：

::: {.cols .vc}
::: {.col}
- **1. 配置（`config.json`、`generation_config.json`）：** 架构超参数（hyperparameter）、RoPE 缩放，以及默认采样/停止词元。
- **2. 权重（`*.safetensors`）：** 以精确数值数据类型（dtype）或量化格式存放的张量参数。
- **3. 预处理与分词器（`tokenizer.json`、聊天模板）：** 词表（vocabulary）合并、特殊词元（special token）编号，以及系统/用户角色格式。
- **4. 文档与许可证（`README.md`、`LICENSE`）：** 该修订上的预期用途、评估结果和法律条款。
- **5. 不可变修订（40 字符 Git SHA）：** 把全部四个组件锁定在一个时间点。
:::

::: {.col .narrow}
![](../img/tools-ecosystem-artifact.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="钉住不可变修订并记录清单（Pinning Immutable Revisions and Recording a Manifest）" layout="tight"}
[依赖锁定]{.kicker}

Hub 仓库是 Git 仓库：分支 `main`、版本标签（`v1.0`）或拉取请求引用（`refs/pr/3`），明天都可能被仓库所有者移动或强制推送。

::: {.cols .vc}
::: {.col}
- **钉住 40 字符的提交 SHA：**
  ```python
  path = snapshot_download(
      repo_id="organization/model-name",
      revision="0123456789abcdef...", # 40-char SHA
      allow_patterns=["*.json", "*.safetensors"],
  )
  ```
- **用 `parent` 跟踪谱系：** 一份 LoRA 适配器或一次量化的 GGUF/AWQ 导出，若不记录它所依据的基础模型的精确 `parent` 提交 SHA，就是不完整的。
:::

::: {.col .fig}
@!software-ecosystem-manifest
:::
:::
:::

::: {.slide title="钉住不可变修订并记录清单（代码）（Pinning Immutable Revisions and Recording a Manifest (Code)）" layout="tight"}
[依赖锁定]{.kicker}

@-software-ecosystem-manifest

:::

::: {.slide title="检查点安全：Pickle 利用对 Safetensors（Checkpoint Security: Pickle Exploits vs. Safetensors）"}
[安全反序列化]{.kicker}

::: {.cols .vc}
::: {.col}
- **旧的 `pickle` 检查点（`.bin` / `.pt`）为何危险：** `pickle` 是一台栈虚拟机，其 `__reduce__` 操作码在加载时调用任意 Python 可调用对象，因此加载一份（例如 `torch.load(..., weights_only=False)`）会运行任意代码；即使 `weights_only=True` 的允许列表也曾被绕过（**CVE-2025-32434**）。
- **`safetensors` 为何在构造上安全：** 存放一个 8 字节头大小、一份纯 UTF-8 JSON 头（`dtype`、`shape`、`[begin, end)` 偏移）以及平坦的张量字节——零可执行操作码，以及即时的零拷贝（zero-copy）`mmap`。
:::

::: {.col .fig .big}
@fig:ch39-tools-pickle-vs-safetensors
:::
:::
:::

::: {.slide title="审计远程代码、许可证与本地缓存膨胀（Auditing Remote Code, Licenses, and Local Cache Bloat）"}
[供应链运维]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. `trust_remote_code=True` 与 `auto_map`：** 执行仓库里的 `.py` 文件；如果 `config.json` 引用外部代码仓库，就钉住**两个**提交 SHA。
- **2. 钉住 SHA 上的许可证：** 区分 Apache-2.0/MIT 与自定义的可接受使用上限（MAU 限制）或非商业 CC-BY-NC 权重。
- **3. 缓存磁盘卫生：** 用 `hf cache ls`、`hf cache rm` 和 `hf cache prune` 检查并清除 `~/.cache/huggingface` 里过期的对象。
:::

::: {.col .fig .big}
@fig:ch39-tools-remote-code-audit
:::
:::
:::

::: {.slide title="整理一份高信号的信息饮食（Curating a High-Signal Information Diet）"}
[跟上进展]{.kicker}

每天有数百篇预印本和模型上传，用一小套可核验的一手来源，替换连续刷社交媒体：

::: {.cols}
::: {.col}
- **每日与每周的研究整理：**
  - **Hugging Face Papers：** 每日由社区整理、直接链接到代码和权重的预印本。
  - **一份技术通讯：** 例如 Sebastian Raschka 的 *Ahead of AI*、Jack Clark 的 *Import AI*，或 Andrew Ng 的 *The Batch*。
:::

::: {.col}
- **系统、计算核（kernel）与经验核验：**
  - **`r/LocalLLaMA` 与 `llama.cpp` 讨论：** 真实世界的量化测试、吞吐数字和复现报告。
  - **GPU MODE 与 EleutherAI：** 深入的计算核讲座、分布式训练事后分析，以及开放预训练研究。
- **引用规则：** 用公告来发现，但始终核验并引用一手论文、数据表或模型卡。
:::
:::
:::

::: {.slide title="概念检查：排行榜、钉住与安全（Concept Check: Leaderboards, Pinning, and Safety）"}
[检查你的理解]{.kicker}

用这三道题检验你的供应链与评估判断：

1. 两个模型在 Arena 排行榜上经过 $v = 400$ 次对决投票后相差 $15$ Elo 分。这一差别在统计上显著吗？
2. 你流水线里的每一个仓库都钉到一个 40 字符的提交 SHA，并加载 `model.safetensors`。指出三项*位于* Hub 仓库*之外*、仍可能跨机器改变模型输出的因素。
3. 你检查 `openai-community/gpt2`（GPT-2 small，$124\text{M}$ 参数）的 `safetensors` 头，并把文件里的张量形状加总，得到 $\sim 137\text{M}$ 个值。为什么文件头的加总超过 $124\text{M}$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **否。** 在 $v = 400$ 次投票下，标准误是 $\text{SE} \approx 347 / \sqrt{400} = 17.35$ Elo 分。$15$ 分的差距距零不到 $1\,\text{SE}$（完全落在抽样噪声之内）。
2. (i) **推理引擎 / 计算核版本与硬件浮点结合律**（CUDA/cuBLAS/vLLM 版本、GPU 架构、改变归约顺序的批量大小）；（ii）**系统提示 / 聊天模板包装，或运行时时钟/工具输出**；（iii）**未设种子或依赖硬件的伪随机数生成器采样**（`temperature > 0`）。
3. 文件还存放非参数缓冲区：12 层中每一层形状为 $1 \times 1 \times 1024 \times 1024$ 的因果注意力（causal attention）掩码（mask）`attn.bias`（$12 \times 1024^2 \approx 12.6\text{M}$ 个值）。把它们加到 1.244 亿参数上，恰好得到头里的加总。
:::
:::

::: {.slide title="小结：在开源生态中导航（Summary: Navigating the Open-Source Ecosystem）"}
[要点]{.kicker}

| 生态层 | 常见失败模式 | 工程最佳实践 |
| :--- | :--- | :--- |
| **模型与数据集发现** | 按总下载次数或社交媒体热度挑选 | 按任务、许可证、新近程度和架构契合过滤；阅读模型和数据集卡片 |
| **排行榜解读** | 把单一静态排行榜当作真实 | 交叉 Arena、LiveBench、能力套件、Artificial Analysis 和 OpenRouter 用量 |
| **模型选择** | 不经领域测试就部署排行榜冠军 | 构建经由成对标准误定大小的针对任务评估集，并与简单基线比较 |
| **版本可复现性** | 加载 `revision="main"` 或浮动版本标签 | 钉住不可变的 40 字符 Git 提交 SHA，并在冻结清单里记录 `parent` 谱系 |
| **检查点安全** | 加载不受信任的 pickle `.bin` / `.pt` 文件或未经检查的远程代码 | 要求 `safetensors`，并在所有被引用的仓库上审计并钉住任何 `trust_remote_code=True` 模块 |
| **许可与磁盘卫生** | 假定“开放权重”意味着 Apache-2.0；用缓存对象填满磁盘 | 记录精确钉住提交的许可证，并用 `hf cache prune` 清理 `~/.cache/huggingface` |
:::
