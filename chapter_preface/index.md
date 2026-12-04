# 前言

## 第二版前言（Preface to the Second Edition）

回望过去，第一版仿佛是在另一个世界里写成的。文本、图像和代码都由手工完成，文体规范由合著者严格执行，而新增一个框架（framework）则需要专家亲手来做，这里是 Anirudh Dagar（PyTorch 和 JAX）与 Yuan Tang（TensorFlow）。随着这本书增长到超过 1,000 页，并引来数百个 GitHub 议题（issue）、拉取请求（pull request, PR）和 Discourse 评论，让这一切保持最新就成了一份全职工作。因此，当所有作者都去了各自不同的地方之后，这本书在那里搁置了五年。它的许多前提，例如代码易于获得、以示例来教学，以及基于笔记本（notebook）的形式，都经受住了时间的考验。它们现在仍然和 2020 年时一样清新。它的内容大约有一半历久弥新，而其他部分此后则被远为激动人心的问题、技术与应用所取代。除了 D2L 库的形式之外，代码中很少有留存得特别好的，因为我们看到硬件以及与之配套的软件工具取得了巨大的进步。

2026 年发生了两件事，促使我重新拾起这个项目，看看 D2L 能否被“翻新”。第一，我收到一家希腊出版社的请求，询问我是否同意把这本书翻译并印刷成希腊语。这让我知道，即便在我们上一次改进它的五年之后，这本书仍然有价值，以至于有人想要印出一本真正全新的书。第二，正如我们大家都从智能体人工智能（agentic AI）的迅速进展中看到的那样，来自 Anthropic、OpenAI 和 Google 的工具，已经使那些以往负担不起的大范围更新和修复变得容易得多。它们让我得以相对现代框架把代码更新到位，纳入那些尚未处理的 GitHub 议题和拉取请求，审阅 Discourse 讨论串中的错误报告和评论，并检查、修正代码、语言、实验和数学的一致性。出版技术栈也一同现代化了：这本书现在使用 [Quarto](https://quarto.org) 和 [uv](https://docs.astral.sh/uv/)，讨论论坛则托管在 [Discourse](https://d2l.discourse.group) 自己的服务器上。有了智能体（agent），我也能够确保所有框架在相同的问题上表现相近，也就是说，不再因为即时编译（just-in-time compilation, JIT）使用不当、初始化（initialization）上的差异、优化（optimization）调度，或是使用“魔法”随机种子，而出现性能回退。这是我们以往负担不起的一种奢侈，但我相信它显著提高了教学质量，因为它在全书中展示了每个框架的最佳实践。

在这些基础设施更新之外，内容本身也有了实质性的演进。作为 PDF 已经超过 3,000 页，这本书已经超出了单卷的篇幅，现在被组织成若干模块化的部分。[基础（Basics）](../chapter_basics/index.qmd) 展开深度学习（deep learning）的核心基础，并被设计为一门入门课程的自足配套读本。[进阶（Advanced）](../chapter_advanced/index.qmd) 带你接近许多领域当前的前沿，包括[优化](../chapter_optimization/index.qmd)、[状态空间模型（state space model）](../chapter_recurrent-modern/index.qmd)、[Transformer](../chapter_transformers/index.qmd)、[强化学习（reinforcement learning）](../chapter_reinforcement-learning/index.qmd)、[生成对抗网络（generative adversarial network, GAN）](../chapter_generative-adversarial-networks/index.qmd)和[扩散模型（diffusion model）](../chapter_diffusion-models/index.qmd)，而又不在其中任何一个上深入过多。鉴于这些领域各自都发生了信息爆炸，要做到深入是不可能的。[深度学习数学（Mathematics for Deep Learning）](../chapter_mathematics-for-deep-learning/index.qmd) 有了显著的扩展，以便更多地涵盖[扩散与流](../chapter_mdl-dynamics/index.qmd)、[信息论（information theory）](../chapter_mdl-information-theory/index.qmd)和[优化](../chapter_mdl-optimization/index.qmd)。它可以很好地充当该领域一门入门数学课程的教材，并有助于补上阅读论文（或本书的某些章节）时常常被当作已经具备的必要背景。我感谢 Rasool Fakoor 贡献了强化学习与扩散模型的各章。

还有许多工作尚待完成。[语言模型（Language Models）](../chapter_language-models/index.qmd) 部分仍然没有写出来，而且这本书尚未涵盖现代计算机视觉（computer vision）（图像模型（Image Models）部分是从第一版沿用下来的）、图形学、音频、语音或半监督学习（semi-supervised learning），也没有对智能体给出详细的论述。只要有一点时间、充足的 token 用量，以及大量的甄选，后者（智能体）就会帮助我完成前者（这本书）。每当出现新的科学发现、发明出新的技术，这也应当有助于让这本书保持最新。

*Alex Smola，2026 年 11 月*

## 第一版前言（Preface to the First Edition）

就在几年前，还没有大群深度学习的科学家在大公司和初创企业里开发智能产品与服务。当我们进入这个领域时，机器学习（machine learning）还占据不了日报的头条。我们的父母根本不知道机器学习是什么，更不必说我们为什么可能宁愿选择它，而不是从事医学或法律方面的职业。机器学习当时是一门“蓝天”学术学科（blue-skies academic discipline），其产业上的重要性仅限于狭窄的一组真实世界中的应用，包括语音识别（speech recognition）和计算机视觉。此外，这些应用当中有许多需要如此之多的领域知识，以至于它们常常被视为完全独立的领域，而机器学习只是其中一个很小的组成部分。在那个时候，神经网络（neural network）——也就是本书所聚焦的那些深度学习方法的前身——通常被视为已经过时。

然而仅仅几年之内，深度学习就出人意料地席卷了世界，推动了计算机视觉、自然语言处理（natural language processing）、自动语音识别（automatic speech recognition）、强化学习以及生物医学信息学（biomedical informatics）这样一些迥然不同的领域的迅速进展。此外，深度学习在如此之多具有实际意义的任务上取得的成功，甚至催化了理论机器学习和统计学（statistics）的发展。凭借这些进展，我们现在能够造出自主程度超过以往任何时候的自动驾驶汽车（尽管其自主程度并没有某些公司可能想让你相信的那么高），能够通过提出澄清性问题来调试代码的对话系统（dialogue system），以及在围棋这类棋类游戏中击败世界上最强人类棋手的软件智能体——这项成就曾经被认为还要几十年才能实现。如今，这些工具已经对产业和社会施加着越来越广泛的影响，改变着电影的制作方式和疾病的诊断方式，并在基础科学中扮演着越来越大的角色——从天体物理学，到气候建模，到天气预报，再到生物医学。

*Aston Zhang、Zach Lipton、Mu Li 与 Alex Smola，2021*

## 关于本书（About This Book）

本书是我们的一次尝试：在同一个地方讲授*概念*、*背景*和*代码*，从而让深度学习变得易于接近。

### 融合代码、数学与 HTML 的一种媒介（One Medium Combining Code, Math, and HTML）

任何一项计算技术要充分发挥其影响，都必须被充分理解、拥有良好的文档，并得到成熟且维护良好的工具支持。关键思想应当被清楚地提炼出来，从而把新的实践者赶上最新进展所需的时间减到最少。成熟的库应当把常见任务自动化，示例代码应当让实践者易于修改、应用并扩展标准的模型，以适应他们自己的需要。

动态的 Web 应用提供了一个清晰的对照。尽管 Amazon 这样的公司在 20 世纪 90 年代就开发出了成功的、由数据库驱动的 Web 应用，这项技术帮助有创造力的创业者的更广阔潜力，直到随后的十年里出现了强大且文档完善的 Web 框架之后，才被释放出来。

要让深度学习发挥出它的潜力，会遇到独特的挑战，因为任何一个应用都把若干学科汇集到一起。应用深度学习，需要同时理解：（i）以某种特定方式来表述一个问题的动机；（ii）给定模型的数学形式；（iii）把模型拟合到数据上的优化算法；（iv）那些告诉我们应当在何时期望我们的模型泛化（generalization）到未见过的数据上的统计学原理，以及用来确证它们事实上已经泛化的实用方法；（v）为了高效地训练（training）模型所需要的工程技术，要在数值计算的陷阱之中穿行，并充分发挥可用硬件的能力。把表述问题所需要的批判性思维、求解这些问题的数学，以及实现这些解答的软件工具，全部在同一个地方教出来，是一项艰巨的挑战。我们在本书中的目标，是提供一份统一的资源，让有志于此的实践者迅速赶上进度。

当我们开始这个写书项目时，没有哪一份资源能够同时：（i）保持最新；（ii）以足够的技术深度覆盖现代机器学习的广度；（iii）把教科书所期望的严谨阐述，与动手教程所期望的干净、可运行的代码交织在一起。我们找到了大量代码示例，说明如何使用某一个特定的深度学习框架（例如 TensorFlow 中基本的矩阵（matrix）运算），或者如何实现特定的架构（architecture）（例如 LeNet、AlexNet 或 ResNet），它们散落在各处的博客文章和 GitHub 仓库之中。然而，这些示例通常展示的是*如何*实现一个方法，却把*为什么*要作出某些算法设计上的选择略去了。交互式的文章，例如发表在 [Distill](http://distill.pub) 上或个人博客上的那些，以可视化的方式探讨了选定的主题，但只覆盖了这个领域里一些孤立的角落，而且常常缺少配套的代码。与此同时，已经出现的那些深度学习教科书——例如 :citet:`Goodfellow.Bengio.Courville.2016`，它对深度学习的基础给出了一份全面的综述——并没有把它们的数学描述与能够运行的实现连接起来，常常让读者不确定该如何弥合从理论到代码的差距。此外，太多的学习资源仍然锁在商业课程提供商的付费墙后面。

我们着手创建一份将能做到以下几点的资源：（i）免费向每一个人提供；（ii）提供足够的技术深度，可以作为走向应用机器学习科学家的一块跳板；（iii）包含可运行的代码，向读者展示在实践中*如何*解决问题；（iv）允许我们自己以及更广大的社区进行快速的更新；（v）再辅以一个[讨论论坛](https://d2l.discourse.group/c/5)，以便就技术细节和尚未解决的问题进行交互式的交流。

这些目标常常彼此冲突。方程、定理和文献引用，最好用 LaTeX 来撰写和排版。代码用 Python 来表达最为自然。而网页则以 HTML 和 JavaScript 为原生形式。此外，我们希望这些内容作为可执行的笔记本、一本印刷出来的书、一份可下载的 PDF，以及一个交互式的网站，都同样易于获取。因为没有任何现有的出版工作流能够满足所有这些要求，我们自己组装了一套（:numref:`sec_how_to_contribute`）。我们最终选定用 GitHub 来托管源代码并协调社区的贡献；用 Markdown 作为把散文、方程和代码混合在一起的单一源格式，并由此自动生成 Jupyter 笔记本；用 Quarto 作为我们的渲染引擎；用 Discourse 作为我们的讨论平台。虽然没有任何系统是完美的，这些选择在相互竞争的各项要求之间取得了有效的平衡。我们相信，《动手学深度学习》（*Dive into Deep Learning*）是第一本使用这样一种集成工作流出版的书。

### 在做中学（Learning by Doing）

许多教科书严格按照先后顺序来呈现概念，在转入下一个主题之前，把每一个主题都详尽地讲完。例如，:citet:`Bishop.2006` 的经典教科书对每个主题的处理都如此透彻，以至于仅仅要读到线性回归（linear regression）那一章，就需要投入并不算小的精力。专家们恰恰因为这种透彻而珍视那本书，但这种结构限制了它作为面向初学者的入门教材的可及性。

在本书中，我们*恰逢其时*地讲授大多数概念。换句话说，你是在恰好需要这些新想法去完成一个具体而实际的目标的那一刻，才遇到它们的。虽然我们用简短的开篇一章来讲线性代数（linear algebra）和概率（probability）这类必要的预备知识（Preliminaries）——并为更深入的学习提供一份全面的数学附录——我们希望你在为更抽象的理论操心之前，先体验到把自己的第一个能够工作的模型训练出来的那种满足。

除了少数几本对基础数学背景作速成讲解的预备笔记本之外，随后的每一章都引入一组分量适中的新概念，并配上在真实数据集（dataset）上自足、可运行的示例。这种做法带来了一个组织上的难题：有些模型在逻辑上也许可以归进同一个笔记本，而另一些想法则最好通过接连运行若干个模型来讲授。即便如此，坚持*一个可运行的示例、一个笔记本*这一做法，有一项重大的实际好处：它让你尽可能容易地直接在我们的代码之上，开展自己的研究或工程项目。只需复制一个笔记本，然后开始修改它。

在全书之中，我们按需要把可运行的代码与理论背景交织在一起。作为一条原则，我们宁可先把一个工具交到你的手里，再去解释它如何工作的每一个细节，等你看见它实际运转之后，再把更深入的背景补上。例如，我们用*随机梯度下降*（stochastic gradient descent, SGD）来训练早期的模型，而这远在我们分析它为什么如此有效之前。这种做法把实践者迅速解决问题所需要的工具交给他们，代价并不大，只是要请你在这个过程中信任我们的若干教学选择。

我们也从零开始讲授深度学习的核心概念。我们常常揭开模型的内部，去看现代深度学习框架通常对用户隐藏起来的那些精细细节。这一点在基础性的各章里尤其突出，在那里我们希望你理解一个层（layer）、一个损失函数（loss function）或一个优化器（optimizer）内部所发生的一切。在这些情况下，我们经常并排给出两种实现：一种从零搭建，只依赖基本的张量（tensor）运算和自动微分（automatic differentiation）；另一种则是用深度学习框架的高层 API 写成的简洁版本。一旦我们自下而上地解释清楚一个组件如何工作，在随后的各章里我们就依靠它的高层框架实现。

### 内容与结构（Content and Structure）

本书以三章简短的导论开篇：:numref:`chap_installation` 逐步讲解如何搭建一个用来运行代码的环境，:numref:`chap_notation` 总结我们的数学约定，:numref:`chap_introduction` 纵览深度学习的整体面貌。本书的其余部分组织成七个部分，其中两个核心部分——基础与进阶——的布局见 :numref:`fig_book_org`。

::: {.content-hidden when-profile="staging"}
![本书的结构。从一章指向另一章的箭头表示后者建立在前者之上；从基础指向进阶部分的箭头表示，进阶部分的每一章都建立在基础之上。语言模型、图像模型和阁楼（Attic）这几个部分没有画出。](../img/front-book-org.svg)
:label:`fig_book_org`
:::

::: {.content-visible when-profile="staging"}
![本书的结构。从一章指向另一章的箭头表示后者建立在前者之上；从基础指向进阶部分的箭头表示，进阶部分的每一章都建立在基础之上。语言模型、图像模型和阁楼（Attic）这几个部分没有画出。](../img/front-book-org-staging.svg)
:label:`fig_book_org`
:::

* **基础**。在 :numref:`chap_preliminaries` 中，我们让你迅速掌握动手做深度学习所需的实用前提：把数据作为张量来存储和操作，自动地计算导数（derivative），以及对概率和不确定性进行推理。接下来，:numref:`chap_regression` 和 :numref:`chap_classification` 把线性模型拟合到数据上，并引入本书几乎每一种方法的三种基本成分：一个带参数（parameter）的模型、一个度量其误差的损失函数，以及一个降低该损失的优化算法。:numref:`chap_perceptrons` 加入隐藏层（hidden layer）来构建深度网络，并追问为什么参数如此之多的模型仍然能够泛化到新的数据上。:numref:`chap_computation` 随后转向深度学习软件的机制：模型如何由可复用的模块组装起来、如何初始化、如何保存，以及如何在 GPU 上加速。这一部分的最后三章把领域本身的结构直接建进架构之中：:numref:`chap_cnn` 和 :numref:`chap_modern_cnn` 的卷积神经网络（convolutional neural network, CNN）利用图像的空间对称性，而 :numref:`chap_rnn` 的循环序列模型（recurrent sequence model）捕捉文本与时间序列的先后顺序。前五章最好按顺序阅读；在那之后，关于图像和序列的各章可以彼此独立地阅读。

* **进阶**。这些章建立在基础部分的根基之上，发展当今前沿所使用的架构与训练方法。它们可以按若干种顺序来阅读，:numref:`fig_book_org` 中的箭头标明各章之间的依赖关系。基础部分在很大程度上把优化器、学习率（learning rate）调度和批量（batch）大小当作现成可用的配方，而 :numref:`chap_optimization` 则考察它们为什么有效，以及当模型扩大规模时它们必须如何适应。:numref:`chap_attention` 引入*注意力*机制（attention mechanism），使序列中的每一个位置都能直接从任何其他位置检索信息，而 :numref:`chap_transformers` 把这些层堆叠成支撑现代大语言模型的 Transformer 架构。:numref:`chap_modern_rnn` 经由状态空间模型重新审视循环：状态空间模型维持一个固定大小的状态，同时仍然对一个序列的所有位置并行地进行训练。:numref:`chap_performance` 以一个 Transformer 作为贯穿始终的例子，研究是什么在限制单个 GPU 上以及跨多个 GPU 时一个训练步的速度。:numref:`chap_reinforcement_learning` 和 :numref:`chap_deep_rl` 从监督学习（supervised learning）转向那些通过与环境交互、从奖励中学习的智能体，先从那些小到可以精确求解的表格式问题入手，再用神经网络扩大规模。最后，:numref:`chap_gans` 和 :numref:`chap_diffusion` 处理生成式建模（generative modeling）：要么通过生成器（generator）与判别器（discriminator）之间的一场极小极大博弈来合成新的数据，要么通过学习去迭代地逆转一个腐化过程（corruption process）。

* **语言模型与图像模型**。
[语言模型部分目前仍在筹备之中，它将把进阶部分的方法延伸到现代的大语言模型。在这些章节写好之前，这一部分收录第一版的两章自然语言处理（natural language processing）：词嵌入（word embedding）与 BERT 的预训练（pretraining）（:numref:`chap_nlp_pretrain`），以及把它们用于情感分析（sentiment analysis）与自然语言推断（natural language inference）（:numref:`chap_nlp_app`）。]{.content-hidden when-profile="staging"}[语言模型部分目前仍在筹备之中，它把进阶部分的方法延伸到现代的大语言模型：编码器（encoder）、嵌入（embedding）与检索（:numref:`chap_lm_encoders`），预训练（pretraining）（:numref:`chap_lm_pretraining`），微调（fine-tuning）（:numref:`chap_lm_finetuning`），经由偏好与可验证奖励的对齐（alignment）（:numref:`chap_lm_rl`），智能体（:numref:`chap_lm_agents`），以及高效服务（serving）（:numref:`chap_lm_serving`）。]{.content-visible when-profile="staging"}图像模型部分（:numref:`chap_cv`）涵盖目标检测（object detection）、语义分割（semantic segmentation）和神经风格迁移（neural style transfer）；它从第一版沿用而来，并已列入即将进行的改写计划。

* **深度学习数学**。这篇附录展开正文背后的数学基础。正文各章在陈述每一个数学结果的同时给出它的直觉，而把完整的证明、推导和更深入的背景指向这里。:numref:`chap_mdl-linear-algebra` 涵盖几何投影、特征分解（eigendecomposition）和奇异值分解（singular value decomposition）；:numref:`chap_mdl-calculus` 展开多元导数、梯度（gradient），以及自动微分的机制。:numref:`chap_mdl-optimization` 为 :numref:`chap_optimization` 中所观察到的那些经验行为提供理论保证，例如曲率为什么会给学习率设置一个上界。:numref:`chap_mdl-probability-statistics` 涵盖统计估计、贝叶斯推断（Bayesian inference）和泛化界；:numref:`chap_mdl-information-theory` 解释交叉熵（cross-entropy）所度量的是什么，以及概率分布（probability distribution）如何可以经由散度（divergence）和最优传输（optimal transport）来加以比较；:numref:`chap_mdl-dynamics` 则展开扩散以及基于流（flow）的生成模型背后的微分方程（differential equation）和随机过程（stochastic process）。对某个主题已经熟悉的读者可以跳过相应的那一章，或把它当作参考；对于其他所有人，这篇附录旨在充当一本自足的入门教科书。

* **深度学习工具（Tools for Deep Learning）**。:numref:`chap_appendix_tools` 涵盖实践中的工程工作流：在本地或在托管的云环境中运行本书的笔记本，选择并置备 GPU 硬件，扩展分布式训练，在生产环境中提供模型服务，以及为本书作出贡献。它也提供 `d2l` 库的 API 参考（:numref:`sec_d2l`）。

* **阁楼**。最后这一部分保存第一版中那些在这一版里不再被积极扩展的章节，涵盖高斯过程（Gaussian process）、超参数（hyperparameter）优化和推荐系统（recommender system）（:numref:`chap_gp` 至 :numref:`chap_recsys`）。

### 代码（Code）
:label:`sec_code`

本书的大多数节都配有可执行的代码。我们相信，深度学习中的许多关键直觉最好通过动手实验来形成：对代码作一些细小的改动，并观察结果如何变化。理想情况下，一套总括性的数学理论会预先告诉我们，每一次架构上或超参数上的调整会有怎样的表现。然而在实践中，深度学习的实践者常常必须走在形式理论的前面。尽管进展迅速，对于许多技术为何有效，完整的理论解释仍然难以获得：刻画高度非线性的网络所需要的数学颇具挑战，泛化往往取决于真实世界数据中那些难以简单形式化的结构性质，而对现代架构的系统理论研究仍在追赶经验上的发现。随着深度学习的理论日趋成熟，我们期待在本书未来的版本中纳入更深入的形式化洞见。

我们的代码最多以四种深度学习框架来提供，每一种都呈现在它自己的交互式标签页中。基础部分和深度学习数学附录在 PyTorch、JAX、TensorFlow 和 MXNet 中实现，而进阶部分在 PyTorch 和 JAX 中实现。:numref:`chap_installation` 帮助你选择一个框架，并搭建一个可用的环境。每一个笔记本都以一个共享导入的标准单元格开始，说明见 :numref:`sec_preamble`。为了让正文保持集中，我们只在那里展示一次这个导言单元格，这样后面的各节就可以直接进入与当前主题相关的代码。

为了避免在各章之间重复样板代码，我们把可复用的函数和类收集进轻量的 `d2l` 库。在全书中，标有 `#@save` 的代码块（例如辅助函数、基类或标准导入）在正文里定义并解释一次，同时被保存进 `d2l` 包，以便后面的章能够经由 `d2l` 直接调用它们。这些函数和类的完整列表见 :numref:`sec_d2l`。`d2l` 库里与框架无关的核心，只需要下面这些标准的 Python 导入：

```{.python .input #preface-code-1}
#@save
import inspect
import collections
from collections import defaultdict
from dataclasses import asdict
from IPython import display
import json
import math
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib_inline import backend_inline
import os
import pandas as pd
import random
import re
import shutil
import sys
import tarfile
import time
import requests
import zipfile
import gzip
import hashlib
d2l = sys.modules[__name__]
```

:begin_tab:`mxnet`
你正在阅读本书的 MXNet 版。MXNet 的实现可用于基础部分和深度学习数学附录。从 :numref:`chap_optimization` 开始的进阶部分用 PyTorch 和 JAX 实现，因此在阅读进阶各章时，你可以切换到这两个标签页中的任意一个。我们使用 :numref:`chap_installation` 的环境配置中所固定的 MXNet 2.0 构建来执行 MXNet 代码；如果你遇到版本不兼容，请使用那个固定的环境。`d2l` 库的 MXNet 后端增加了下列导入：
:end_tab:

:begin_tab:`pytorch`
你正在阅读本书的 PyTorch 版，它在每一章都提供了实现。我们使用 :numref:`chap_installation` 的环境配置中所固定的 PyTorch 版本来执行代码。因为深度学习框架演进迅速，如果你遇到与较新发行版的任何不兼容，我们建议使用那个固定的环境。`d2l` 库的 PyTorch 后端增加了下列导入：
:end_tab:

:begin_tab:`tensorflow`
你正在阅读本书的 TensorFlow 版。TensorFlow 的实现可用于基础部分和深度学习数学附录。从 :numref:`chap_optimization` 开始的进阶部分用 PyTorch 和 JAX 实现，因此在阅读进阶各章时，你可以切换到这两个标签页中的任意一个。我们使用 :numref:`chap_installation` 的环境配置中所固定的 TensorFlow 版本来执行代码；因为深度学习框架演进迅速，如果你遇到与较新发行版的任何不兼容，我们建议使用那个固定的环境。`d2l` 库的 TensorFlow 后端增加了下列导入：
:end_tab:

:begin_tab:`jax`
你正在阅读本书的 JAX 版，它为基础部分、进阶部分和深度学习数学附录提供了实现。JAX 通过对纯数值的 Python 函数进行变换来工作——对它们作自动微分、编译，并加以向量化（vectorizing）。在全书中，我们使用 Flax 的 `nnx` 模块来定义神经网络模型，并用来自 Optax 的优化器训练它们。我们使用 :numref:`chap_installation` 的环境配置中所固定的 JAX 生态系统版本来执行代码；因为这些库演进迅速，如果你遇到与较新发行版的任何不兼容，我们建议使用那个固定的环境。`d2l` 库的 JAX 后端增加了下列导入：
:end_tab:

```{.python .input #preface-code-2}
#@tab mxnet
#@save
from mxnet import autograd, context, gluon, image, init, np, npx
from mxnet.gluon import nn, rnn
```

```{.python .input #preface-code-2}
#@tab pytorch
#@save
import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from PIL import Image
from scipy.spatial import distance_matrix
```

```{.python .input #preface-code-2}
#@tab tensorflow
#@save
import numpy as np
import tensorflow as tf
```

```{.python .input #preface-code-2}
#@tab jax
#@save
from functools import partial
from flax import nnx
import jax
from jax import numpy as jnp
from jax import grad, vmap
import numpy as np
import optax
import tensorflow as tf
from typing import Any, Callable
```

### 目标读者（Target Audience）

本书是为那些希望扎实地、通过动手来掌握现代深度学习的本科生与研究生、软件工程师和研究人员而写的。因为我们把每一个概念都从根本处展开，所以并不需要深度学习或机器学习方面的先修背景。要把深度学习的方法透彻地讲解清楚，既需要数学也需要编程，不过我们只假定读者在线性代数、微积分（calculus）、概率和 Python 方面具备适度的基础。如果你需要重温任何一项数学上的前提——或者想把理论探索得更深——[深度学习数学](../chapter_mathematics-for-deep-learning/index.qmd)附录覆盖了本书所使用的几乎全部数学。在正文各章中，我们一贯把清晰的直觉和核心思想放在形式化的数学普遍性之前。

如果你希望在数学基础方面走得更远，我们热忱推荐几部经典著作：:citet:`Bollobas.1999` 的 *Linear Analysis* 深入涵盖线性代数与泛函分析（functional analysis）；*All of Statistics* :cite:`Wasserman.2013` 对统计推断（statistical inference）给出一份简洁而清晰的导论；Joe Blitzstein 关于概率的[教材](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918)和[课程](https://projects.iq.harvard.edu/stat110/home)是教学上的瑰宝。最后，如果你刚开始接触 Python，我们建议在深入代码之前，先学完一份交互式的 [Python 教程](http://learnpython.org/)。

### 笔记本、网站、GitHub 与论坛（Notebooks, Website, GitHub, and Forum）

本书全部可执行的笔记本都可以从 [D2L.ai 网站](https://d2l.ai)以及我们的 [GitHub 仓库](https://github.com/smolix/d2l-neu)下载。我们也在 [d2l.discourse.group](https://d2l.discourse.group/c/5) 主持着一个活跃的社区讨论论坛；每当你对书中的任何一节有疑问，都会在该笔记本的底部找到指向相应讨论串的直接链接。

## 致谢（Acknowledgments）

我们感激英文版和中文版的数百位贡献者。他们帮助改进了内容，并提供了宝贵的反馈。本书最初以 MXNet 作为主要框架来实现。我们感谢 Anirudh Dagar 和 Yuan Tang，他们分别把较早的 MXNet 代码中的大部分改编为 PyTorch 和 TensorFlow 的实现。自 2021 年 7 月起，我们用 PyTorch、MXNet 和 TensorFlow 重新设计并重新实现了本书，并选择 PyTorch 作为主要框架。我们感谢 Anirudh Dagar 把较新的 PyTorch 代码中的大部分改编为 JAX 的实现。我们感谢来自 Baidu 的 Gaosheng Wu、Liujun Hu、Ge Zhang 和 Jiehang Xie，他们把较新的 PyTorch 代码中的大部分改编为中文版中的 PaddlePaddle 实现。我们感谢 Shuai Zhang 把出版社的 LaTeX 样式集成进 PDF 的构建之中。

在 GitHub 上，我们感谢第一版的每一位贡献者，是他们让这本书对所有人都变得更好。他们的 GitHub ID 或姓名如下（排名不分先后）：alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat, cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu, Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller, NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki, topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen, Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens, Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta, uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee, mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya, Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy, lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner, Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong, Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas, ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09, Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil, Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp, Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto, Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham, sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums, Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic, the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom, abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang, StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU, Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder, mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD, TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal, steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates, Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde, jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo, yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo, Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor, Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao, Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov, Francesco "Fuma" Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan, Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao, Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen, Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan, atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore, Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem, Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh, pggPL, RohanKarthikeyan, Ryan Choi, and Likun Lei。

我们感谢 Amazon Web Services，尤其是 Wen-Ming Ye、George Karypis、Swami Sivasubramanian、Peter DeSantis、Adam Selipsky 和 Andrew Jassy，感谢他们在撰写本书的过程中所给予的慷慨支持。如果没有当时可用的时间、资源、与同事的讨论以及持续不断的鼓励，这本书就不会问世。在为出版而准备这本书的期间，Cambridge University Press 提供了出色的支持。我们感谢我们的组稿编辑 David Tranah 所给予的帮助与专业精神。

### 第二版贡献者（Second Edition Contributors）

我们也感谢许多社区成员。在过去的四年里，他们在 GitHub 和讨论论坛上报告勘误、提出数学方面和教学方面的澄清建议、修复失效的链接和代码中的错误，或者贡献了拉取请求，其中包括 Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev), and Yibo (\@yibotongxue)。

我们也感谢以下读者在论坛和仓库上的积极参与、反馈和技术讨论：

Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling), and Sansui (\@Sansui).

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/18)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/20)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/186)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17963)
:end_tab:

<!-- slides -->

::: {.slide title="D2L 的代码基础（The D2L Code Foundation）"}
D2L 的笔记本使用来自 `d2l` 包的共享导入和辅助函数。标有 `#@save` 的代码块会被导出到那里，这样后面的笔记本就可以专注于模型，而不必重复搭建用的代码。这个库的开头不过是一些导入，模块被绑定到名称 `d2l` 上：

~~~python
#@save
import math
import sys
from matplotlib import pyplot as plt
...
d2l = sys.modules[__name__]
~~~
:::

::: {.slide title="各框架专有的导入（Framework-Specific Imports）"}
每个后端标签页导入全书所用的张量库、神经网络的层、数据变换和工具函数。公开的 `d2l` 命名空间保持一致，而实现则随标签页切换。

@preface-code-2

:::

::: {.slide title="如何阅读后面的笔记本（How to Read Later Notebooks）"}
- `#@save` 表示这段代码成为可复用的 `d2l` 库的一部分。
- `#@tab` 标记供 MXNet、PyTorch、TensorFlow 或 JAX 使用的后端专用代码。
- 大多数章讲授算法；这篇前言说明那些共享的名称和导入从何而来。
:::
