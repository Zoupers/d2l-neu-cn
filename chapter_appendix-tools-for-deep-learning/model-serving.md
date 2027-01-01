# 模型服务（Model Serving）
:label:`sec_model_serving`

本书里的语言模型（language model）在笔记本（notebook）里生成文本，一次一个
提示（prompt），给运行该单元的人。假定换成一百位
同事随时向同一个语言模型发送请求。如果
图形处理器（graphics processing unit, GPU）以每次两秒的速度一个接一个地回答它们，最后一位
同事要等三分钟以上。在调用
一个模型（model）与对外服务它之间，必须改变什么？

对外服务（serving）让一块加速器（accelerator）同时处理许多请求。生成一个
词元（token）要从内存读出权重（weight）和键值缓存（key–value cache, KV cache）
（:numref:`sec_hardware_buyers`）。全部请求共享权重，因此一个
在同一步里推进许多请求的引擎，为它们全部只读一次
权重，只要内存容纳每一个活跃请求的缓存。我们
从用户会注意到的延迟（latency）数字开始，调查截至 2026 年 11 月的本地和服务器
引擎，并解释使这些
引擎变快的技术。

## 工作负载与延迟指标（Workloads and Latency Metrics）

聊天助手的用户会注意到两种延迟：第一个
词出现之前的等待，以及随后那些词的节奏。第一种是
**首词元时间**（time to first token, TTFT），从请求到达起计数。在
空闲服务器上，它由*预填充*（prefill）主导，预填充并行处理全部提示
词元，并且受计算限制。第二种是**每输出词元时间**（time per
output token, TPOT），由*解码*（decode）主导，解码每个
序列每步产生一个词元，并且受内存带宽（memory bandwidth）限制。吞吐（throughput），即对全部用户求和的每秒
词元数，与两者都做交换。

![提示预填充是并行的，并且常常计算密集；自回归（autoregressive）解码每个序列推进一个词元，并给内存搬运加压。](../img/tools-prefill-decode.svg)
:label:`fig_tools_prefill_decode`

哪些数字要紧取决于工作负载，而工作负载挑选
工具：

:对外服务工作负载与示例起点（截至 2026 年 11 月）
:label:`tab_serving_workloads`

| 工作负载 | 优化目标 | 从这里开始 |
|---|---|---|
| 你机器上的个人助手 | 简单、隐私 | Ollama / LM Studio（llama.cpp），Mac 上的 MLX |
| 离线批量打分 | 每美元吞吐 | vLLM 离线模式 |
| 一个应用的 API | 可运维性 | 一个小型已认证代理后面的 vLLM |
| 多用户 / 代理式服务 | 服务等级目标下的有效吞吐 | vLLM 或 SGLang，规模化时再用 NVIDIA Dynamo |
| 固定 NVIDIA 机群上的最大吞吐 | 每块 GPU 的吞吐 | TensorRT-LLM |

一项服务等级目标（service level objective, SLO）设定延迟目标，例如 TTFT 低于
1 s。*有效吞吐*（goodput），即同时达到其目标的已完成请求的速率，
是生产指标。过载可以抬高原始吞吐，同时有效吞吐
崩溃，因为请求排队直到它们错过目标。

## 本地服务（Local Serving）
:label:`subsec_model-serving-local`

在一台笔记本电脑或一台只有一位用户的工作站上，问题是一个
模型放不放得下，以及它回答有多快。许多本地推理（inference）工具使用
**llama.cpp** 及其 **GGUF** 文件格式，社区仓库
通常发布开放权重模型的 GGUF 转换。用户常常通过
一个包装器到达 llama.cpp：

* **Ollama** 建立在 llama.cpp 之上，并且在 Apple silicon 上还建立在 MLX 之上。
  `ollama run qwen3:8b` 下载、缓存并对外服务一个模型，并在
  `http://localhost:11434/v1` 提供与 OpenAI 兼容的 API。
* **LM Studio** 在图形界面后面提供同样的引擎，并
  控制模型有多少被卸载到 GPU。
* **MLX** 是 Apple 的数组框架（framework）。它的包 `mlx-lm` 在 Apple silicon 上运行并
  微调（fine-tuning）模型，而 Hugging Face 上的 `mlx-community` 组织
  发布数千个转换后的模型。

常见的 GGUF 量化（quantization）包括 `Q4_K_M`（每个权重大约 4.9 位）、
`Q5_K_M`（大约 5.7）和 `Q8_0`（大约 8.5）。对 Qwen3-8B 的 82
亿参数（parameter），`Q4_K_M` 给出 $8.2 \times 10^9 \times 4.9 / 8
\approx 5.0$ GB，接近 Ollama 的 `qwen3:8b` 下载的 5.2 GB。这
4.9 位是在 Llama 3.1 8B 上测得的，而 `Q4_K_M` 把一份
依赖模型的张量（tensor）份额保持在更高精度。一份完整的
32,768 词元上下文（context）的 bf16 缓存，几乎再加同样多。更高位的格式
通常更好地保持质量；在你自己的任务上测量效果。解码
速度最多是内存带宽除以每个词元读出的字节，
因此每一个额外的位既花费速度也花费内存。一条常见规则是挑选
量化权重放得进内存、并且给缓存留出空间的最大模型，然后挑选仍放得下的最高位格式。

## 服务器引擎（Server Engines）

### 开源与 NVIDIA 引擎（Open-Source and NVIDIA Engines）

一台共享服务器需要一个把请求一起调度的引擎。对一台
开源 GPU 服务器，**vLLM** 在一条命令里提供连续批处理（continuous batching）、分页
键值缓存管理、前缀缓存（prefix caching）、张量并行（tensor parallelism）、量化模型
支持，以及一台与 OpenAI 兼容的服务器：

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 32768
```

**SGLang** 是它最接近的同伴。它的 *RadixAttention*
:cite:`Zheng.Yin.Xie.ea.2024` 把缓存的键（key）和值（value）保存在一棵跨请求共享的基数树里，这在许多请求共享长前缀时有帮助：
带系统提示的聊天、对同一批文档的检索，或代理
调用的树。两个项目都演进很快，并支持若干加速器
后端；在选定其中一个之前，在你的提示长度和
并发分布上对两者做基准（benchmark）。

NVIDIA 的工具用可移植性换取针对硬件（hardware）的优化。
**TensorRT-LLM** 在 PyTorch 上用 NVIDIA 调过的计算核（kernel）运行模型，这可以
以更多设置为代价改善稳态吞吐。**Dynamo**
协调许多 GPU 和节点，并以 vLLM、SGLang 或 TensorRT-LLM 作为
后端。它在分开的 GPU 池上运行预填充和解码，并按工作者负载以及一位工作者已经
缓存了该请求前缀的多少，来路由每一个请求。这些工具在数据中心规模上要紧；在少数 GPU 上，单独的 vLLM 或
SGLang 更简单。

### 一套公共客户端 API（A Common Client API）
:label:`subsec_model-serving-contract`

一个应用在从笔记本电脑移到
服务器时，不应当需要重写。这些工具里有许多实现 OpenAI 聊天补全 API，因此
同一份客户端代码，在改一下基址 URL 和模型名之后，就可以瞄准本地 Ollama、你的 vLLM 服务器，或一家
商业提供方：

```text
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Explain KV caching briefly."}],
    temperature=0,
)
print(response.choices[0].message.content)
```

接受同样请求的服务器仍可能以不同方式回答它们：
分词（tokenization）、采样默认值、结构化输出支持、流式
行为，以及词元核算都各不相同。保留一份小的符合性测试，并在更换引擎之前重新运行它。

## 引擎技术（Engine Techniques）

四种可组合的技术，解释了这些引擎速度的很大一部分。

**连续批处理。** 一个静态批量（batch）等待它最慢的成员。
连续批处理在解码步之间接纳新请求并退役已完成的请求，使批量几乎保持满：

![两个批量槽位服务输出词元数为 5、2、7 和 3 的请求，如下面的玩具调度器。静态批处理把每个批量填充到它最长的成员；连续批处理在下一步补上一个已完成的槽位，并在 9 步而不是 12 步里结束。](../img/tools-continuous-batching.svg)
:label:`fig_tools_continuous_batching`

下面的玩具调度器用几行代码抓住这一想法。
练习 :exref:`ex_model-serving-arrivals` 用到达时间和
一份内存预算扩展它：

```{.python .input #model-serving-scheduler}
from collections import deque

requests = deque([5, 2, 7, 3])  # output tokens requested
capacity = 2
active, timeline = [], []
while requests or active:
    while requests and len(active) < capacity:
        active.append(requests.popleft())
    timeline.append(tuple(active))
    active = [remaining - 1 for remaining in active if remaining > 1]

timeline
```

**分页键值缓存。** 每一个活跃序列的键值缓存随它的
长度增长。vLLM 的 PagedAttention :cite:`Kwon.Li.Zhuang.ea.2023` 像虚拟内存一样以
固定大小的块分配它，从而几乎消除
曾经给批量大小（batch size）设上限的碎片。容量规划随之而来：GPU
内存必须容纳权重*加上*每一个并发序列的缓存。
一个对一次请求放得下的模型，因此可能在高
并发下超出内存。

**前缀缓存。** 当两个请求共享一个已分词的前缀（同一个
系统提示、同一份文档）时，它缓存的键和值可以
计算一次并复用：

![一份前缀缓存只在已分词前缀匹配时复用键值状态，然后计算每个请求独有的后缀。](../img/tools-prefix-cache.svg)
:label:`fig_tools_prefix_cache`

一些商业 API 对缓存的输入词元收费更少，规则因
提供方而异。于是把共享、稳定的内容放在提示的可变部分之前，既节省预填充时间也节省金钱。

**投机解码与量化。** 一个小的草稿模型提出
若干词元，目标模型在一次并行传递里核验它们。
当大多数提议被接受时，这加快解码，并保持
目标分布。量化减少解码期间读出的字节：
每个权重更少的字节给出每秒更多词元，直到质量在
最低位宽下降级。较新的 NVIDIA 张量核心（tensor core）支持 FP8（从
Hopper 和 Ada 世代起）和 NVFP4（从 Blackwell 起），而 vLLM 和
SGLang 也加载 4 位 AWQ 权重。GGUF 格式在本地扮演同样的角色。

## 运维（Operations）

一台在端口上监听的引擎，仍缺少一项共享
服务所需的控制。把认证、TLS 和速率限制放在引擎前面的代理里，并且不要暴露引擎自己的端口。准入控制应当在内存耗尽*之前*拒绝或排队
请求，而不是在一次内存不足错误之后。
传播客户端取消，使被放弃的生成停止消耗
计算。在现实的到达模式下，以 p50 和 p95 测量 TTFT、TPOT 和端到端延迟，而不是在客户端的闭环下取平均。
默认避免记录原始提示。把模型、分词器（tokenizer）、
量化和引擎版本一起钉住：一台回答不同的更快服务器是一个不同的系统，因此上线闸门既看任务质量也
看延迟。

你现在可以估计一个模型及其用户的缓存是否放得进一块
卡，以及先试哪一个引擎。一台服务器在负载下应当如何接纳和排序
请求，仍然开放；练习里的模拟器探索
它。

## 小结

对外服务延迟分成受计算限制的预填充（它设定首词元时间 TTFT）和受带宽限制的解码（它设定每输出词元时间 TPOT）；选择引擎以匹配工作负载，从本地的 Ollama、LM Studio 或 MLX，到共享服务的 vLLM 或 SGLang，再到大型 NVIDIA 机群上带 Dynamo 的 TensorRT-LLM。本地 GGUF 格式以及服务器上的 AWQ、FP8 或 NVFP4 量化，把节省下来的权重字节直接变成更快的词元生成，直到质量在最低位宽下降级。现代引擎组合连续批处理、分页键值缓存、前缀缓存和投机解码，而客户端提示排序决定有多少前缀状态可以复用。尽管与 OpenAI 兼容的聊天补全 API 使客户端代码在本地和云服务器之间保持可移植，细微的行为差别仍值得在更换引擎之前做一份小的符合性测试。最后，内存容量必须在模型权重旁边容纳每一位并发用户的键值缓存，而生产部署需要准入控制、客户端取消传播、尾延迟监视，以及一起钉住的模型和引擎版本。

## 练习

1. **批量大小限制。** 命令 `vllm serve Qwen/Qwen3-8B` 对外服务一个
   有 $L = 36$ 层、$H_\textrm{kv} = 8$ 个维数为 $d_h = 128$ 的键值头的
   模型，其 bf16 权重占 $B_w = 16.4$ GB。它的
   缓存也以 bf16 存放。在一块 H100 SXM 上对外服务它，其内存带宽是 $\beta = 3.35$ TB/s，稠密
   bf16 速率是 989 TFLOP/s（:numref:`tab_gpu_specs`）。
   一个解码步为整个批量读一次权重，并为每一个活跃序列读一次缓存。对 $b$ 条各自持有 $n$ 个缓存
   词元的序列，这一步，因而每一条
   序列的每输出词元时间，大约花费

   $$t(b) = \frac{B_w + b\, n\, B_\textrm{kv}}{\beta},$$

   其中 $B_\textrm{kv}$ 是每个词元的缓存大小。
    1. 每一层为每个键值头和每个词元存放一个键向量和一个值向量，因此 $B_\textrm{kv} = 2 \cdot L \cdot H_\textrm{kv} \cdot
       d_h \cdot (\textrm{bytes per element})$（:numref:`sec_kv-cache`）。
       计算 $B_\textrm{kv}$。在 $n = 2048$ 时，对
       $b \in \{1, 8, 64, 256\}$ 评估 TPOT 和吞吐
       $b / t(b)$。随着 $b$ 增长，吞吐接近哪一个值，$t(b)$ 的哪一项设定它？对 82 亿参数按每个参数每个词元计 2 次浮点运算，并用
       bf16 速率检查 $b = 256$ 时这一步仍受访存量（memory traffic）限制。
    1. 一项交互服务承诺 TPOT 最多 20 ms。它能运行的
       最大批量是多少？:numref:`tab_serving_workloads` 的一份离线打分
       作业会改为选择哪一个批量，为什么？
    1. 设引擎把卡的 72 GB 用于权重和缓存，并且
       序列平均持有 2,048 个词元。在分页缓存之前，
       服务器为每一次请求按其最大
       长度预留一块连续区域。当每一条都预留
       `--max-model-len` 的 32,768 个词元时，能放下多少条序列？那时预留缓存的多大份额
       持有词元状态？:citet:`Kwon.Li.Zhuang.ea.2023`
       在这类系统里测得 20.4% 到 38.2%。为什么你的份额更低？
       当缓存以 16 个词元的块分配时，能放下多少条序列？给部分填满的块浪费的内存一个上界。
    1. 在两种分配方案各自之下，哪一项限制设定交互服务的批量：内存还是 TPOT 目标？
   :exlabel:`ex_model-serving-batch-limits`

1. [code] **符合性测试。** :numref:`subsec_model-serving-contract`
   建议在更换引擎之前做一份小的符合性测试。
    1. 用
       :numref:`subsec_model-serving-contract` 的 `openai`
       客户端写一个函数 `conformance(base_url, model)`，它运行四项
       检查并报告其中哪些通过。每一项检查还要求
       非空的 `content`。第一，两次相同的
       温度 0 请求返回同样的文本。第二，一次带
       `max_tokens=8` 的请求以等于 `"length"` 的 `finish_reason` 结束，并且
       在 `usage` 里报告最多 8 个补全词元。第三，一次
       要求模型从 1 数到 20 并带 `stop=["7"]` 的请求，返回不含数字 7 的文本。第四，一次温度 0、带
       `stream_options={"include_usage": True}` 的流式请求，产生的块其
       拼接内容和最终 `usage` 等于同一
       请求在不流式时的那些。对带一个小
       模型如 `qwen3:0.6b`（它在 CPU 上运行）的 Ollama，以及对你选择的第二台
       与 OpenAI 兼容的服务器，运行该测试。哪些检查失败，为什么？
    1. 在一台 vLLM 服务器上，第一项检查在服务器空闲时通过，
       并在其他客户端向它发送请求时偶尔失败。温度 0 时
       并不发生采样。解释这一失败。
    1. 两台服务器用同样的分词器加载同一个模型，并
       收到同样的消息，但它们报告的
       `usage.prompt_tokens` 值相差几个词元。指出两个可能的
       原因。为什么这样一种差别对客户端在计费之外也要紧？

1. [code] **给代理用的前缀缓存。** 一个编码代理（coding agent）调用一个模型 30
   次。第一个提示持有一份系统提示和 20,000 个词元的仓库上下文。每一个后来的提示重复前一个提示并
   追加 1,000 个词元：模型先前的回答和一次工具结果。
    1. 在没有前缀缓存时，引擎必须在这 30 次调用上预填充多少提示词元，而在一份保留每一个
       更早提示的缓存下又是多少？一家提供方对
       缓存词元收取其输入价格的十分之一。未缓存输入账单还剩下多大份额？
    1. vLLM 只缓存完整的块，并且它用前一块的键和该块自己的词元编号的哈希，给每一块做键。
       以块大小 16 个词元实现这一方案，写成函数
       `prefill_tokens(cache, tokens)`，它返回要
       计算的词元数，并把新的完整块加到集合 `cache`。用随机词元编号模拟该
       代理，并把结果与你从第一小题得到的计数比较。为什么一块的键包含
       前一块的键？
    1. 代理框架把当前时间写到秒，放进
       系统提示的第一行。重新运行模拟。时间戳应当改放到哪里？
    1. 一个检索应用在一份共享
       系统提示之后，按相关度顺序放置 50 份文档中的三份。两次请求以不同顺序检索到同样的
       三份文档。第二次
       请求复用哪些块？提出一种提高复用的排序，并说明
       它放弃了什么。

1. [code] **到达与一份内存预算。** ● 把构建
   `timeline` 的单元扩展成一个模拟器，其中时间以解码步推进。
   请求 $i$ 在步 $a_i$ 到达，有一份 $P_i$ 个词元的提示，并
   生成 $T_i$ 个词元，从它被接纳的那一步起每步一个。
   服务器最多运行 64 条序列，并最多持有 32,768 个词元的
   缓存，一条序列持有它的提示加上到目前为止生成的词元。
   从每步 $\lambda$ 个请求的泊松过程抽取到达，从 100 到 1,000 均匀抽取 $P_i$，并让 $T_i$ 等于 1 加上
   一个均值为 200 的指数变量，向下取整并上限为
   `max_tokens = 1024`。以步测量首词元时间，从
   到达到第一个生成的词元。
    1. 当缓存能容纳
       提示加上 `max_tokens`（一次请求可能需要的最多）时，按先来先服务接纳请求。
       当已经有 50 个请求在等待时，拒绝一个到达的请求。对
       $\lambda \in \{0.05, 0.1, 0.15, 0.2\}$，报告每步生成的
       词元、p50 和 p95 TTFT，以及被拒绝的份额。
    1. 改为每当缓存能容纳它的提示加上
       一个词元时就接纳一个请求。当活跃序列超出缓存时，抢占
       最近被接纳的那一条，释放它的缓存，并把它放回
       队列头部，使它在重新被接纳时重算它的缓存。
       重复这些测量。模拟器不为预填充计时间。
       在一台真实服务器上，重算花费哪一种资源，而把缓存换到 CPU 内存会改为花费哪一种？给预填充计时会如何改变你与第一
       小题的比较？
    1. 按剩余词元数给队列排序，最短的在先，
       并在 $\lambda = 0.2$ 时运行两种接纳规则。在全部请求的 p95 TTFT 上，以及在
       输出最长的 5% 请求的 p95 TTFT 上，把这一顺序
       与先来先服务比较。
    1. 一台服务器知道 `max_tokens` 但不知道 $T_i$。它可以改为按什么给
       队列排序，并且你会预期它保留第三小题增益的多少？
   :exlabel:`ex_model-serving-arrivals`

1. **投机采样。** ● 在
   :citet:`Leviathan.Kalman.Matias.2023` 的投机解码里，一个下一词元
   分布为 $q$ 的草稿模型提出一个词元 $x \sim q$，而下一词元
   分布为 $p$ 的目标模型以概率
   $\min(1, p(x) / q(x))$ 接受它。在一次拒绝之后，该词元改为从残差分布抽出

   $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}.$$

    1. 证明发出的词元按 $p$ 分布，并且
       接受概率是
       $\beta = \sum_x \min(p(x), q(x))$。
    1. 在每一轮里，草稿一个接一个地提出 $\gamma$ 个
       词元，目标的一次传递给它们全部打分。目标
       发出直到第一次拒绝为止被接受的词元，然后发出它自己的一个
       词元，在一次拒绝之后从 $p'$ 抽出，或在
       全部 $\gamma$ 个词元都被接受时从 $p$ 抽出。设 $\alpha$ 是第一小题的
       接受概率 $\beta$ 在一条序列各
       位置上的均值，并假定每一个草稿词元以概率 $\alpha$ 独立被
       接受。证明一轮
       期望发出 $(1 - \alpha^{\gamma + 1}) / (1 - \alpha)$ 个词元。一步草稿花费目标一步时间的份额 $c$，而
       打分传递花费一步目标。推导相对普通解码的
       期望加速，并找出
       $c = 0.05$ 且 $\alpha \in \{0.6, 0.8, 0.9\}$ 时最好的 $\gamma$。
    1. 打分传递只在它受
       访存量限制时才花费一步目标。一台服务器一起解码 $b$ 条序列，并且每条
       序列每轮给 $\gamma + 1$ 个位置打分。忽略缓存，
       以 bf16 存放权重，并按每个参数每个词元计 2 次浮点运算。
       对 $\gamma = 4$，在练习
       :exref:`ex_model-serving-batch-limits` 的 H100 上，这一传递在哪一个 $b$ 以上变成计算受限？这对
       繁忙服务器上的
       投机解码相对单一用户意味着什么？

1. [extended] **负载下的有效吞吐。** ●● 把练习
   :exref:`ex_model-serving-arrivals` 的模拟器变成一个时钟以秒而不是解码步运行的模拟器，针对
   练习 :exref:`ex_model-serving-batch-limits` 的 H100 上的
   Qwen3-8B，权重和分页缓存共 72 GB。一步处理 $p$ 个提示
   词元，以及 $b$ 条解码序列各自的一个词元，它们一起
   持有 $K$ 个缓存词元。用 $N$ 个参数、稠密 bf16 速率 $F$，
   以及练习 :exref:`ex_model-serving-batch-limits` 的记号，
   这一步花费

   $$t_\textrm{step} = \max\left(\frac{2N(p + b)}{F}, \frac{B_w + K B_\textrm{kv}}{\beta}\right),$$

   它忽略注意力（attention）得分（score）的浮点运算。请求以每秒 $\lambda$ 个请求的
   泊松过程到达，提示在 500 到 4,000 个词元之间均匀，输出长度等于 1 加上
   一个均值为 250 的指数变量，向下取整并上限为 2,048。一次
   请求计入有效吞吐，当它的 TTFT 最多 1 s，并且它的
   TPOT，即它的输出词元之间的平均时间，最多 50 ms。
    1. 在一步之内完整预填充每一个被接纳的提示。在模拟之前，从 $t_\textrm{step}$ 估计
       饱和速率。然后
       把 $\lambda$ 从轻负载扫到远超饱和，并画出
       以每秒请求计的吞吐和有效吞吐。有效吞吐在哪一个速率
       达到峰值，它与你的估计如何比较？
    1. 一次长提示的完整预填充，推迟每一条
       解码序列的下一个词元。实现分块预填充
       :cite:`Agrawal.Kedia.Panwar.ea.2024`，它把一步的词元，包括解码词元，上限设为一份预算，并把一份提示铺到
       若干步上。对 512、2,048 和 8,192
       词元的预算重复扫描。哪一份预算使有效吞吐最大？答案如何依赖于
       两项 SLO？
    1. 加上准入控制，一旦它的 TTFT
       目标不再能被满足，就拒绝一个请求。它如何改变饱和之外的有效吞吐？解释为什么没有它时有效吞吐崩溃，而
       吞吐保持很高。
    1. 让每一位客户端在 10 s 之后放弃它的请求，并再发送一次。比较当服务器继续生成被放弃的
       请求，以及当它取消它们时的有效吞吐。
    1. 陈述至少 90% 的全部
       到达请求同时满足两项 SLO 的最大请求速率，把被拒绝的请求计为
       未命中，以及达到它的配置。

[讨论](https://d2l.discourse.group/t/36847)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §39.7]{.kicker}

模型服务：预填充对解码、连续批处理、PagedAttention 与 SLO（Model Serving: Prefill vs. Decode, Continuous Batching, PagedAttention, and SLOs）<br>**TTFT 与 TPOT · 有效吞吐 · GGUF 与 AWQ/FP8 · vLLM 与 SGLang · 连续批处理 · PagedAttention · 前缀缓存 · 投机解码**
:::
:::

::: {.slide title="从单用户笔记本到多用户对外服务（From Single-User Notebooks to Multi-User Serving）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **串行对外服务为何崩溃：** 把 100 个两秒请求一个接一个地运行，使第 100 位用户等待 **超过 3 分钟**，同时把权重流式读取 100 次（$98\%$ ALU 空闲）。
- **动态批处理为何改变解码：** 一起推进 $b$ 位并发用户，为全部 $b$ 位用户 **每步只读一次** $16.4\text{ GB}$ 模型权重，把吞吐乘以 $30\text{--}50\times$。
:::

::: {.col .fig .big}
@fig:ch39-tools-serial-vs-batched-serving
:::
:::
:::

::: {.slide title="生成的两个阶段：预填充对解码（Two Phases of Generation: Prefill vs. Decode）"}
[工作负载解剖]{.kicker}

每一次生成请求都执行两种物理上不同的计算体制，它们直接对应到用户感受到的两项延迟指标：

::: {.cols .vc}
::: {.col}
- **1. 提示预填充 $\to$ 首词元时间（TTFT）：**
  - 并行处理全部 $p$ 个提示词元，以填充初始键值缓存。
  - 高算术强度（arithmetic intensity）（**计算受限**）；设定第一个词出现之前的等待。
- **2. 自回归解码 $\to$ 每输出词元时间（TPOT）：**
  - 每步为每一条活跃序列生成一个新词元。
  - 低算术强度（**内存带宽受限**）；设定流式阅读节奏（$\text{tok/s} = 1/\text{TPOT}$）。
:::

::: {.col .fig}
![](../img/tools-prefill-decode.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="延迟 SLO、原始吞吐与有效吞吐（Latency SLOs, Raw Throughput, and Goodput）"}
[生产指标]{.kicker}

::: {.cols .vc}
::: {.col}
- **服务等级目标（SLO）：** 同时约束首词元时间（例如 $\text{TTFT} \le 1.0\text{ s}$）和每输出词元时间（$\text{TPOT} \le 50\text{ ms}$，或每位用户 $\ge 20\text{ tok/s}$）。
- **有效吞吐对原始吞吐：** 在过载下，队列深度爆炸，因此 **有效吞吐（符合 SLO 的 req/s）向零崩溃**，即使原始 tok/s 仍钉在接近 $100\%$ 峰值。
:::

::: {.col .fig .big}
@fig:ch39-tools-throughput-vs-goodput
:::
:::
:::

::: {.slide title="把对外服务栈匹配到工作负载（2026 年 11 月）（Matching the Serving Stack to the Workload (Nov 2026)）"}
[引擎版图]{.kicker}

::: {.cols .vc}
::: {.col}
- **本地与离线批量：** 本地单用户隐私用 **Ollama / LM Studio**（`llama.cpp` GGUF）或 **MLX**，数据集打分上最大化每美元词元用 **vLLM 离线模式**。
- **在线 API 与数据中心机群：** 低延迟多用户服务用 **vLLM** 或 **SGLang**（RadixAttention 前缀树），解耦的多节点机群用 **NVIDIA Dynamo + TensorRT-LLM**。
:::

::: {.col .fig .big}
@fig:ch39-tools-serving-stack-selector
:::
:::
:::

::: {.slide title="本地服务引擎与 GGUF 量化（Local Serving Engines and GGUF Quantization）"}
[单用户推理]{.kicker}

::: {.cols .vc}
::: {.col}
- **Qwen3-8B（$8.2\text{B}$）GGUF 占用：** `Q4_K_M`（$\sim 4.9\text{ bits/w}$）占 $\sim 5.2\text{ GB}$，`Q5_K_M` 占 $\sim 5.8\text{ GB}$，`Q8_0` 占 $\sim 8.7\text{ GB}$。
- **容量 + 速度 + 键值缓存：** 4 位权重相对 8 位几乎把批量-1 解码速度加倍，并在一块 16 GB 卡上给 32K BF16 键值缓存（$\sim 4.8\text{ GB}$）留出空间。
:::

::: {.col .fig .big}
@fig:ch39-tools-gguf-memory-budget
:::
:::
:::

::: {.slide title="批处理解码算术与 TPOT 上限（Batched Decode Arithmetic and the TPOT Ceiling）"}
[多用户屋顶线]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{TPOT}(b) \approx \frac{B_w + b \, n \, B_{\text{kv}}}{\beta}, \qquad \text{Throughput}(b) = \frac{b}{\text{TPOT}(b)}$$

- **H100 上的 Qwen3-8B（BF16）（$\beta = 3.35\text{ TB/s}$，$n = 2{,}048$）：** 把 $b$ 从 $1 \to 64$ 缩放，只把 TPOT 抬高 $2.1\times$（$5.0 \to 10.7\text{ ms}$），同时把吞吐乘以 **$30\times$**（$201 \to 6{,}000\text{ tok/s}$）。
- **SLO 与键值上限：** 一项 $20\text{ ms}$ TPOT SLO 把批量大小上限设在 $b_{\max} = 167$（$8{,}350\text{ tok/s}$），接近键值缓存上限 $\beta/(n B_{\text{kv}}) \approx 11{,}090\text{ tok/s}$。
:::

::: {.col .fig}
@fig:ch39-tools-batched-tpot-scaling
:::
:::
:::

::: {.slide title="服务器引擎：vLLM、SGLang、TensorRT-LLM、Dynamo（Server Engines: vLLM, SGLang, TensorRT-LLM, Dynamo）"}
[多用户架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **vLLM 与 SGLang：** vLLM 标准化 PagedAttention、连续批处理，以及与 OpenAI 兼容的对外服务（`vllm serve`）；SGLang 的 **RadixAttention** 把键值缓存存放在一棵基数树里，供多轮代理使用。
- **TensorRT-LLM 与 NVIDIA Dynamo：** TensorRT-LLM 编译针对硬件调过的 FP8/NVFP4 计算核，而 Dynamo 把 **预填充和解码解耦到分开的 GPU 池**，并带前缀感知路由。
:::

::: {.col .fig .big}
@fig:ch39-tools-server-engine-arch
:::
:::
:::

::: {.slide title="OpenAI API 契约与符合性测试（The OpenAI API Contract and Conformance Testing）"}
[可移植的客户端代码]{.kicker}

因为本地和服务器引擎都实现 OpenAI Chat Completions 模式，客户端应用只需改 `base_url` 和 `model`，就能从一台笔记本电脑上的 Ollama 切换到一个云端 vLLM 集群：

::: {.cols}
::: {.col}
```{.python #model-serving-exercises}
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local",
)
resp = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Hi"}],
    temperature=0,
)
```
:::

::: {.col}
- **相同的 API 模式为何仍在行为上分叉：**
  - 不同的聊天模板 Jinja 空白/BOS 词元，会移动 `usage.prompt_tokens`，并以不同方式消耗上下文预算。
  - 流式用量块（`stream_options`）、`stop` 字符串截断，以及结构化输出语法引擎，因服务器而异。
  - **批量大小非确定性：** 即使在 `temperature=0` 时，一台繁忙的 vLLM 服务器也会把请求组成变化的批量形状，改变浮点归约顺序，足以翻转接近的 argmax 平局。
:::
:::
:::

::: {.slide title="连续批处理：消除静态填充浪费（Continuous Batching: Eliminating Static Padding Waste）"}
[引擎技术 1]{.kicker}

静态批处理把 $b$ 个请求锁在一起，直到最长的生成结束，每当较短的回答提前结束时就浪费 GPU 槽位：

::: {.cols .vc}
::: {.col}
- **迭代级调度（连续批处理）：**
  - 在*每一个解码步*结束时，引擎检查发出 `<eos>` 或达到 `max_tokens` 的序列。
  - 已完成的序列立即退出，释放它们的键值缓存块，队列里等待的请求在紧接着的下一步进入批量。
- **在 2 个槽位上、输出词元为 `[5, 2, 7, 3]` 的请求上的结果：** 连续批处理在 **9 个解码步而不是 12 步**里完成全部四个请求（少 $25\%$ 的步；槽位利用率从 $71\%$ 升到 $94\%$）。
:::

::: {.col .fig}
![](../img/tools-continuous-batching.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用代码模拟一个连续批处理调度器（Simulating a Continuous Batching Scheduler in Code）"}
[可执行调度器]{.kicker}

十行 Python 抓住一个迭代级连续批处理循环的核心状态机：

::: {.cols .vc}
::: {.col}
- **逐步补槽：**
  - 第 1 步开始 `(5, 2)`。2 步之后，2 词元请求结束（剩下 `(3,)`），7 词元请求立即占用槽位 2（`(3, 7)`）。
  - 当第一个请求在第 5 步结束时，最后那个 3 词元请求加入 7 词元的那个，后者还剩 4 个词元（`(4, 3)`），只在最末留下 1 个单占用的尾步。
:::

::: {.col .fig}
@model-serving-scheduler
:::
:::
:::

::: {.slide title="PagedAttention 与键值缓存容量规划（PagedAttention and KV Cache Capacity Planning）"}
[引擎技术 2]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续预留浪费（`max_len=32,768`）：** 从 $55.6\text{ GB}$ 空闲 H100 显存里预留 $4.83\text{ GB/seq}$，只放下 **$b = 11$ 条序列**，同时在 $n = 2{,}048$ 时让预留键值内存的 $93.7\%$ 空着。
- **PagedAttention（16 词元虚拟块）：** 按需分配 $2.36\text{ MB}$ 块（内部浪费 $< 0.7\%$），把并发容量扩大 **$16.7\times$ 到 $b = 184$ 条序列**，使 $20\text{ ms}$ TPOT SLO（$b = 167$）先起约束。
:::

::: {.col .fig .big}
@fig:ch39-tools-paged-attention-blocks
:::
:::
:::

::: {.slide title="前缀缓存与为缓存命中做的提示工程（Prefix Caching and Prompt Engineering for Cache Hits）"}
[引擎技术 3]{.kicker}

当请求共享一段相同的开头词元序列（系统指令、少样本例子，或仓库上下文）时，**前缀缓存**复用预先算好的键值块，而不重新运行预填充：

::: {.cols .vc}
::: {.col}
- **链式块哈希：** 每一个 16 词元块以 $\text{hash}(\text{parent\_block\_key}, \text{token\_ids})$ 为键，因为因果自注意力（causal self-attention）使词元表示依赖于每一个先前词元。
- **30 轮编码代理（$20\text{K}$ 基础上下文 + 每轮追加 $1\text{K}$）：**
  - 未缓存预填充计算 $\sum_{k=0}^{29} (20 + k)\text{K} = \mathbf{1{,}035{,}000\text{ tokens}}$。
  - 前缀缓存只计算 $20\text{K} + 29 \times 1\text{K} = \mathbf{49{,}000\text{ tokens}}$（**少 $21\times$ 的预填充工作**）。
- **提示设计规则：** 永远不要把按秒的时间戳放在系统提示的第 1 行——这样做会从块 0 起使哈希链失效。把易变的元数据放在提示的*末尾*。
:::

::: {.col .narrow}
![](../img/tools-prefix-cache.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="投机解码与服务器量化（Speculative Decoding and Server Quantization）"}
[引擎技术 4]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\text{tokens/round}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$

- **草稿与并行核验：** 一个小的草稿模型 $q$（代价 $c \ll 1$）提出 $\gamma$ 个词元；目标的一次传递 $p$ 并行核验全部 $\gamma+1$ 个词元，并保持精确的目标分布（在 $\alpha=0.8, \gamma=4, c=0.05$ 时 **$2.80\times$ 加速**）。
- **繁忙服务器的告诫：** 并行核验只在受内存限制时才免费；在 H100 上（$I^* \approx 295$），任何批量 $b > 295/(\gamma+1) = 59$ 都变成计算受限。
:::

::: {.col .fig}
@fig:ch39-tools-speculative-decoding
:::
:::
:::

::: {.slide title="分块预填充、准入控制与运维（Chunked Prefill, Admission Control, and Operations）"}
[生产可靠性]{.kicker}

::: {.cols .vc}
::: {.col}
- **分块预填充：** 把 16K 的长提示拆成固定的步预算（例如 $2{,}048$ 词元/步），并捎带活跃的解码词元，使预填充突发从不把 TPOT 顶高。
- **准入、取消与一起钉住：** 当队列深度超过 TTFT SLO 时尽早拒绝到达，中止已断开的 HTTP 流，在前面放一台 TLS/认证/速率限制代理，并一起钉住 `(model_sha, tokenizer, quant, engine)`。
:::

::: {.col .fig .big}
@fig:ch39-tools-chunked-prefill-ops
:::
:::
:::

::: {.slide title="概念检查：键值缓存、批处理与前缀复用（Concept Check: KV Cache, Batching, and Prefix Reuse）"}
[检查你的理解]{.kicker}

用这三种情景检验你的对外服务系统算术：

1. 在一项检索增强生成（retrieval-augmented generation, RAG）服务里，一份共享的 2,000 词元系统提示之后，跟着从一个 50 份文档语料里检索出的 3 份文档。请求 1 检索 `[Doc A, Doc B, Doc C]`，请求 2 检索 `[Doc B, Doc A, Doc C]`。在按块哈希的前缀缓存下，请求 2 复用哪些键值块，你如何提高缓存命中？
2. 在我们对外服务 Qwen3-8B 的 H100 上（$n = 2{,}048$ 平均上下文，$72\text{ GB}$ 内存预算），服务强制一项 $\text{TPOT} \le 20\text{ ms}$ SLO（$b_{\max,\text{SLO}} = 167$）。在连续的 `max_model_len=32768` 分配（$b_{\max,\text{mem}} = 11$）对 PagedAttention（$b_{\max,\text{mem}} = 184$）下，每一种情形里哪一项约束限制批量大小？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 请求 2 **只复用那份 2,000 词元的系统提示**。因为 `Doc B` 坐在位置 2001 而不是 `Doc A`，从词元 2001 起的每一个块哈希都改变。把检索到的文档按 **规范编号顺序**（`[Doc A, Doc B, Doc C]`）排列，使得每当子集共享开头文档时都能完整复用前缀，代价是放弃相关度顺序的位置偏置。
2. 在 **连续预留** 下，**内存容量先起约束**（$11 \ll 167$，使 GPU 挨饿）。在 **PagedAttention** 下，内存容纳 $184$ 条序列，因此 **$20\text{ ms}$ TPOT 延迟 SLO 先起约束**，在 $b = 167$。
:::
:::

::: {.slide title="概念检查：键值缓存、批处理与前缀复用（续）（Concept Check: KV Cache, Batching, and Prefix Reuse (cont.)）"}
[检查你的理解]{.kicker}

3. 对草稿代价 $c = 0.05$、接受率 $\alpha = 0.8$、以及 $\gamma = 4$ 个草稿词元的投机解码，相对标准批量-1 解码的期望加速是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 每轮期望词元 $= (1 - 0.8^5) / (1 - 0.8)$ $= 0.67232 / 0.2 = \mathbf{3.362\text{ tokens}}$，花费时间 $1 + 4(0.05) = \mathbf{1.20\text{ target steps}}$，给出 **$\mathbf{2.80\times}$ 加速**。
:::
:::

::: {.slide title="小结：模型服务系统（Summary: Model Serving Systems）"}
[要点]{.kicker}

| 对外服务组件 | 物理 / 算法原理 | 生产工程规则 |
| :--- | :--- | :--- |
| **预填充对解码** | 预填充是并行且计算受限的（设定 TTFT）；解码是串行且带宽受限的（设定 TPOT） | 用张量核心和前缀缓存优化预填充；用批处理和量化优化解码 |
| **批处理解码缩放** | $t(b) = (B_w + b \, n \, B_{\text{kv}}) / \beta$ | 批处理摊销权重读取 $B_w$，直到键值缓存带宽 $b \, n \, B_{\text{kv}}$ 或 TPOT SLO 给 $b$ 设上限 |
| **连续批处理** | 在每一个解码步退役已完成序列并补上槽位 | 消除静态填充气泡，并提高 GPU 槽位占用 |
| **PagedAttention** | 以按需的 16 词元虚拟块分配键值缓存 | 消除 $\sim 90\%+$ 的连续预留浪费，把并发批量容量扩大 $> 10\times$ |
| **前缀缓存** | 跨匹配的链式块哈希复用键值块 | 把静态系统提示和规范上下文放在动态时间戳或用户查询*之前* |
| **有效吞吐与准入** | 过载使队列膨胀，有效吞吐崩溃而原始吞吐保持很高 | 使用分块预填充、基于 TTFT 的早期准入控制，以及客户端取消传播 |
:::
