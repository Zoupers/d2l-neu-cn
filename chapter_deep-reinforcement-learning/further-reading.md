# 延伸阅读（Further Reading）
:label:`sec_deep_rl-further-reading`

本章每一节教一种方法，并在一个小任务上测量它。打开一篇近期论文的读者会遇到这些方法的变体，其中大多数只改一件事：更新的一处细节、更新可以用的数据，或者它约束什么。这一页按本章的顺序，点出读者最可能遇到的变体，说明每一个针对的问题以及它改了什么，最后给出参考资料，以及一个把 :numref:`sec_rl_sequences` 的后训练（post-training）循环完整搭起来的项目。

## 实践中的策略优化（Policy Optimization in Practice）

:numref:`sec_ppo` 的近端策略优化（proximal policy optimization, PPO）能达到 CartPole 的上限，可是一个能在更难的任务上复现已发表结果的实现，与它有许多论文很少写明的小选择。:citet:`Huang.Dossa.Raffin.ea.2022` 把其中 37 项追溯到参考代码的各行。对更新改变最大的是这些：

| 细节 | 它改变什么 |
|:--|:--|
| 观测与奖励（reward）归一化（normalization） | 运行中的统计量把网络的输入和评论家（critic）的目标（target）保持在单位尺度附近 |
| 按小批量做的优势（advantage）归一化 | :numref:`sec_baselines` 的按批量（batch）标准化，用到每一个小批量（minibatch）上 |
| 退火到零的学习率（learning rate） | 训练（training）结束时步子更小 |
| 正交初始化（orthogonal initialization），小的策略头 | 最初的策略（policy）近乎均匀，于是最初的比率停在 1 附近 |
| 对全局梯度（gradient）范数的裁剪（clipping） | 对参数（parameter）空间里的每一步也加上一个界 |
| 演员（actor）与评论家共用一份损失（loss） | 策略、价值（value）与熵（entropy）项共用每一次小批量前向，而 :numref:`sec_ppo` 先拟合评论家 |
| 价值损失的裁剪 | 评论家改变量上的一条裁剪带，有的实现带上，有的不带 |
| 在近似 KL 上早停（early stopping） | 一个批量的各轮（epoch）一旦测得的 KL 超过阈值就结束 |

两项研究测量了其中哪些要紧。:citet:`Engstrom.Ilyas.Santurkar.ea.2020` 发现，没有这些细节时，PPO 的比率会自由地离开裁剪带，而给了同样细节的 TRPO 表现得和 PPO 差不多，因此 PPO 高出的那一截有很大一部分来自其目标周围的代码。:citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021` 在这样的选择网格上训练了几十万个智能体（agent），并把结果变成建议：归一化观测在大多数任务上有帮助，两项研究都没有发现价值损失裁剪有帮助。把一份维护中的单文件实现放在 :numref:`sec_ppo` 旁边读，这张表就变成了代码。

PPO 论文给出第二种限制这一步的办法 :cite:`Schulman.Wolski.Dhariwal.ea.2017`：对相对旧策略的变化加一项 KL 惩罚（penalty），其权重在一个批量超过目标 KL 之后加倍，在一个批量达不到之后减半。在他们的实验里它比裁剪更差，但它和 :numref:`sec_regularized` 里对固定参考分布的惩罚是近亲。

在分布式训练（distributed training）中，许多演员用落后于学习器若干次更新的策略副本收集数据。IMPALA 的 V-trace 目标 :cite:`Espeholt.Soyer.Munos.ea.2018` 用截断在 1 的重要性比率（importance ratio），修正 :numref:`sec_actorcritic` 的 $n$ 步目标。截断（truncation）使方差（variance）有界，作为交换，这些目标估计的是介于演员策略与学习器策略之间的那个策略的价值。

当仿真器本身在 GPU 上跑时，成千上万个环境并行地走步，代价是墙钟时间（wall-clock time）而不是样本个数 :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`。于是极大批量、加上域随机化（domain randomization）的 PPO，成为足式与灵巧机器人的标准配方 :cite:`Rudin.Hoeller.Reist.ea.2022`，而下面的异策略（off-policy）与基于模型的（model-based）方法，则在步子发生在真实硬件上时更受青睐。

## DQN 之后的价值学习（Value Learning after DQN）

:numref:`sec_dqn` 的深度 Q 网络（Deep Q-Network, DQN）需要几万步 CartPole，而它对带噪声估计取的最大值会过高估计（overestimation）。它的后继者各自改一部分。多步目标把 :numref:`sec_actorcritic` 的 $n$ 步回报（$n$-step return）放进 Q 学习（Q-learning）的目标里，于是一份奖励用更少的更新就能到达更早的状态（state）。优先回放（prioritized replay） :cite:`Schaul.Quan.Antonoglou.ea.2016` 按转移（transition）的时序差分（temporal difference）误差成比例地抽样，并重新加权以抵消由此引入的偏差（bias）。对决网络（dueling network） :cite:`Wang.Schaul.Hessel.ea.2016` 把输出拆成一个状态价值和各动作（action）的优势，于是共享的价值从每一个动作的转移中学习。

分布方法（distributional method）学习的是回报（return）的整个分布，而不是它的均值，并带有一条针对分布的 Bellman 方程 :cite:`Bellemare.Dabney.Munos.2017`。:citet:`Lyle.Castro.Bellemare.2019` 表明，在表格（tabular）与线性设定下，它们学到的期望价值就是普通更新的那些，因此它们的收益来自更丰富的目标如何训练一个深度网络。Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018` 把其中六项改动合在一起，包括 :numref:`sec_dqn` 的双估计器（double estimator）。它在 Atari 上的消融（ablation）把优先回放和多步目标列为最重要的部分，把双估计器和对决头列为最不重要的。后来的一项发现与 Lyle 等人指向同一边：用交叉熵损失（cross-entropy loss）训练的评论家，把标量目标摊到离散化回报的相邻箱上，能够扩展到平方损失做不到的大网络 :cite:`Farebrother.Orbay.Vuong.ea.2024`。下面会出现的 Dreamer 与 TD-MPC2，就用这样的损失训练它们的价值函数（value function）。

:citet:`vanHasselt.Doron.Strub.ea.2018` 测量了 :numref:`sec_dqn` 的致命三元组（deadly triad）在许多设定下训练的深度 Q 网络里造成麻烦的频率。无界的发散很少见，但估计在一段时间里升到任何可达到的回报之上却很常见；多步目标和目标网络（target network）让这样的情形更少。两种近期的设计干脆丢掉 :numref:`sec_dqn` 的修补。PQN :cite:`Gallici.Fellows.Ellis.ea.2025` 在来自许多并行环境的批量上训练，网络里用层归一化（layer normalization），既不用回放缓冲区（replay buffer），也不用目标网络。流式方法（streaming method） :cite:`Elsayed.Vasan.Mahmood.2024` 在归一化观测与奖励、并限制每次更新的大小之后，对每个转移在它到来时只学习一次。因此回放和一份冻结副本是对相关数据与移动目标的一种修补，不是唯一的一种。

## 2018 年以来的连续控制（Continuous Control since 2018）

TD3 :cite:`Fujimoto.vanHoof.Meger.2018` 对 DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` 做了三处改动，而 DDPG 的确定性（deterministic）演员会爬上评论家的误差：:numref:`sec_sac` 采用的双评论家、比评论家更少更新的演员，以及目标动作上的噪声，使演员不能利用评论家的一个窄峰。

此后的大部分进展来自每个环境步做更多的梯度步，也就是 :numref:`sec_sac` 的更新比（update ratio），同时不让评论家的估计跑飞。REDQ :cite:`Chen.Wang.Zhou.ea.2021` 保留一大组评论家的集成（ensemble），并对随机的一对取最小值，从而能在每步维持许多次更新。DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` 用两个评论家里的暂退法（dropout）和层归一化替换这个集成。CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` 是例外：它在每步一次更新时比得上 REDQ，并且没有目标网络；它的评论家使用批量归一化（batch normalization），并把当前的与下一步的状态–动作对在一个批量里送过网络，使两者看到相同的统计量。BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` 把评论家放大到带层归一化的宽残差网络（residual network），并加上乐观探索（exploration）。与 PQN 的共同线索是评论家内部的归一化。

过高估计不是更新比的唯一限制。:citet:`Nikishin.Schwarzer.DOro.ea.2022` 发现，以高更新比训练的智能体会过拟合（overfitting）它们最早的数据，然后从随后的数据中学得很差，这是一种首因偏差（primacy bias）；周期性地重置网络、同时保留回放缓冲区，能恢复学习的能力。有了这样的重置，更新比可以提得高得多，回报才会停止改善 :cite:`DOro.Schwarzer.Nikishin.ea.2023`。

## 模型、想象与搜索（Models, Imagination and Search）

:numref:`sec_model_based` 的规划器每个真实步要做几千次模型评估，并且只在数据附近信任它的模型；下面的方法以不同的方式使用学到的模型。Dyna :cite:`Sutton.1990` 用它为一个无模型（model-free）的学习器想象额外的转移，:numref:`sec_qlearning` 的计数模型在真实步之间驱动 Q 学习的更新。MBPO :cite:`Janner.Fu.Zhang.ea.2019` 把想象的推演（rollout）保持得很短，从回放缓冲区里的状态分支出几步，并混进软演员–评论家（soft actor-critic）的批量，于是模型的复合误差保持很小。上一话题里的 REDQ 在没有模型时比得上 MBPO 的样本效率（sample efficiency），这暗示 MBPO 的收益有很大一部分来自每个真实步更多的更新。

PETS :cite:`Chua.Calandra.McAllister.ea.2018` 拟合一组概率网络的集成，并用交叉熵方法（cross-entropy method）通过从中抽取的样本来规划（planning）。成员在数据稠密处一致，在别处不一致，因此它们的分歧标出一份计划不该被信任的地方。Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` 从图像中、在学到的潜在空间（latent space）里学习动力学的循环模型，并完全在想象的潜在轨迹（trajectory）上训练它的演员和评论家，一套超参数（hyperparameter）用在许多域（domain）上。

用学到的价值做搜索，闭合了 :numref:`sec_model_based` 的环。AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` 以游戏规则为模型、在叶节点放一个价值网络来搜索，并把搜索的选择蒸馏（distillation）进策略。MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` 学习一个只预测奖励、价值和策略、不预测观测的模型，并在其中搜索。TD-MPC2 :cite:`Hansen.Su.Wang.2024` 在一个潜在模型里做短视界（horizon）的规划，并用一个学到的价值闭合每一份计划。

学到的模型在不能再收集新数据时也有帮助，前提是离线（offline）学习器在数据稀薄处不信任它。MOPO :cite:`Yu.Thomas.Yu.ea.2020` 与 MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020` 在一组模型不一致的地方惩罚想象的奖励：这是 :numref:`sec_offline` 的悲观性（pessimism），用到模型上。

## 大规模的离线方法（Offline Methods at Scale）

:numref:`sec_offline` 的惩罚随日志里一个状态–动作对的计数的平方根缩小。连续动作下，学到的策略提出的几乎每一个动作计数都是零，因此深度离线方法用网络能够估计的某种东西替换计数。它们的差别在于约束什么：

| 方法 | 它约束什么 | 怎样约束 |
|:--|:--|:--|
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | 策略可以采取的动作 | 已记录动作的一个生成模型（generative model）提出候选，策略从中挑选 |
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | 价值 | 一项损失压低策略动作上的 $Q$，并抬高已记录动作上的 $Q$ |
| IQL :cite:`Kostrikov.Nair.Levine.2022` | 备份（backup）查询哪些动作 | $V$ 只在已记录动作上拟合到 $Q$ 的一个上期望分位数（expectile），策略则由优势加权回归（advantage-weighted regression）抽出 |
| TD3+BC :cite:`Fujimoto.Gu.2021` | 策略与数据的距离 | 在 TD3 的演员损失上加上一项克隆项 |

另一族，以回报为条件的序列模型（sequence model），连同它们的限度，在 :numref:`sec_offline` 里一起讨论。

这些方法大多拟合一个高斯或确定性策略，而演示（demonstration）常常不是那个形状：人类操作员用好几种方式解决同一个任务，拟合到两种方式上的一个高斯会把它们平均成谁都没采取过的动作。扩散（diffusion）策略 :cite:`Chi.Feng.Du.ea.2023` 用 :numref:`chap_diffusion` 的生成模型克隆这些演示，它们同时表示若干个模式（mode），并已成为机器人学中行为克隆（behavior cloning）的常用形式。离线方法随后把这样的模型当作策略，并像上面那样把它约束向日志 :cite:`Wang.Hunt.Zhou.2023`，后面常常接着接下来描述的在线微调（fine-tuning）。

许多应用既有一份日志，也能再收集少量新数据。Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` 校准（calibration）悲观的价值，使它们从不低于一个参考策略（例如记录策略（logging policy））的价值，从而去掉过低的价值在在线微调开始时原本会造成的回报下跌。RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` 跳过离线训练，从一开始就在线运行一个异策略学习器，每个批量的一半抽自日志，并使用前面话题里那些归一化的评论家。

## 后训练的变体（Post-Training Variants）

:numref:`sec_rl_sequences` 用 :numref:`sec_baselines` 的组权重、PPO 的裁剪比率和 :numref:`sec_regularized` 的 KL 惩罚装配后训练更新，并点出 DAPO、Dr. GRPO 与 GSPO。在推理模型的规模上训练时 :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025`，这次更新遇到单词元任务显示不了的问题，而这些变体回答它们。DAPO :cite:`Yu.Zhang.Zhu.ea.2025` 还把损失对一个批量的全部词元（token）取平均，而不是先在每条回答内部平均，于是一条长回答按其长度成比例地计入，并且它塑造在长度限制处被截断的回答的奖励。Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` 把两种偏差追溯到它去掉的那些除法：除以回答长度会缩小长的错误答案的逐词元惩罚，于是训练把它们变长；除以组的标准差则把最大的权重给那些组内几乎全对或全错的提示（prompt）。GSPO :cite:`Zheng.Liu.Li.ea.2025` 是为了大型混合专家（mixture of experts）模型的稳定性而提出的，这些模型的逐词元比率噪声特别大。

过程奖励（process reward）改变奖励从哪里来。:citet:`Lightman.Kosaraju.Burda.ea.2024` 在对单个推理步骤的人类标签（label）上训练一个奖励模型（reward model），它判断解答好于只在最终答案上训练的模型。学到的过程奖励给每一步自己的信用（credit），正如 :numref:`sec_rl_sequences` 的前缀价值所做的，并带来 :numref:`sec_regularized` 测量过的、学到的奖励那种可被利用的误差。

## 本章之外（Beyond the Chapter）

这两章的四个假设都可能失败。当若干智能体同时学习时，每一个的环境里都含有其他智能体，没有什么是平稳（stationary）的；自我对弈（self-play）结合搜索，在单挑无限注扑克（heads-up no-limit poker）中达到了超人的水平 :cite:`Brown.Sandholm.2017`。当智能体看到的是观测而不是状态时，:numref:`sec_mdp` 的马尔可夫性质（Markov property）失败，策略需要记忆，一个循环网络（recurrent network）或状态上的一个信念（belief） :cite:`Kaelbling.Littman.Cassandra.1998`。当任务改变时，智能体可以学会从少数回合（episode）适应一个新任务（元学习（meta-learning）），或者学一些跨许多步行动的子策略，再加上一个在它们之间做选择的策略（分层学习（hierarchical learning））。当奖励稀疏到随机动作几乎从不到达一份奖励时，$\epsilon$-贪心（$\epsilon$-greedy）和熵奖励（entropy bonus）探索得太慢，智能体必须去找它还没见过的东西。网络并不保存可以变成 :numref:`sec_exploration` 那份额外奖励的访问计数，因此深度方法换成网络能够提供的一个量：密度模型的伪计数（pseudo-count） :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`，或者一个预测下一状态的网络的误差 :cite:`Pathak.Agrawal.Efros.ea.2017`，或者一个固定随机网络的输出的误差 :cite:`Burda.Edwards.Storkey.ea.2019`，各自加到智能体经验稀薄处的奖励上。另一种做法是，智能体在整个回合里跟随价值函数集成中随机抽出的一个成员，而这些成员在数据稀薄处意见不一 :cite:`Osband.Blundell.Pritzel.ea.2016`。Murphy 的综述 :cite:`Murphy.2025` 考察全部四种。

## 参考教材、基准与代码库（Reference Texts, Benchmarks and Codebases）

在 :numref:`chap_reinforcement_learning` 的基础资料之外（包括 CleanRL 的单文件实现 :cite:`Huang.Dossa.Ye.ea.2022`，以及 PPO 实现细节的目录 :cite:`Huang.Dossa.Raffin.ea.2022`），下面这些配合本章的具体各节：

- Sutton 与 Barto 的第 11 至 13 章 :cite:`Sutton.Barto.2018` 讨论 :numref:`sec_actorcritic` 的 $\lambda$-回报（$\lambda$-return）与资格迹（eligibility trace）、建立在它们之上的演员–评论家（actor-critic）方法，以及 :numref:`sec_dqn` 的致命三元组，连同丢掉三种成分之一之后能证明什么；第 8 章展开 Dyna 和用学到的模型做的规划（:numref:`sec_model_based`）。
- :citet:`Engstrom.Ilyas.Santurkar.ea.2020` 的对照研究配合 :numref:`sec_ppo`：在对齐的代码级选择下，PPO 与 TRPO 的表现几乎一样，因此 PPO 的实践长处有很大一部分来自其目标没有提到的细节。
- [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021` 为 PPO（:numref:`sec_ppo`）、DQN（:numref:`sec_dqn`）和软演员–评论家（SAC，:numref:`sec_sac`）按环境提供调好的超参数。
- [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021` 为在少量随机种子（seed）上比较深度强化学习（reinforcement learning）运行，提供分层自助法（bootstrap）置信区间（confidence interval）和性能剖面（performance profile）。
- :citet:`Levine.Kumar.Tucker.ea.2020` 的综述把 :numref:`sec_offline` 从表格诊断延续到深度离线方法。
- [《RLHF 手册》](https://rlhfbook.com/) :cite:`Lambert.2026` 在完整语言模型的规模上，展开 :numref:`sec_regularized` 与 :numref:`sec_rl_sequences` 所装配的那种更新的后训练方法。

## 一个项目（A Project）

:numref:`sec_rl_sequences` 装配后训练更新，并把它用到单个组上。这个项目在它周围搭起训练循环，并对照本章能够精确算出的东西来核对。

1. **任务。** 使用验证器（verifier）任务的四个提示，像 :numref:`sec_rl_sequences` 那样用两个数字词元作答，于是 `04`、`12`、`64` 和 `81` 是正确回答。策略是一张偏好（preference）表，按提示给出十位数字的偏好，并按提示和十位数字给出个位数字的偏好；参考是均匀的。
2. **更新。** 把 `grpo_step` 扩展到两词元的回答。对每个提示，采样一个 16 条回答的组，存下它们的词元对数概率，并在组内标准化奖励。然后以步长 1 对裁剪后的逐词元代理目标（surrogate）做 $E$ 轮梯度上升，$\epsilon_{\textrm{clip}} = 0.2$，在组的词元上取平均，再减去 $\beta$ 乘 :numref:`sec_rl_sequences` 的 $k_3$ 项；记录每一轮的裁剪比例。
3. **核对。** 第一轮里每个比率都等于 1，裁剪比例为零，因此 $E = 1$ 时，这次更新就是带组内标准化权重的 REINFORCE 步。
4. **复用的标准。** 取 $\beta = 0$ 和同样的步长，每个组四轮应当以大约一半于一轮所需的采样回答数，在你试的每一个随机种子上达到 0.9 的成功率，同时裁剪比例从第一轮升到第四轮。
5. **惩罚的标准。** 在 :numref:`sec_rl_sequences` 的宽松检查器下的单词元验证器任务上，使用 :numref:`sec_baselines` 的留一（leave-one-out）权重和 $\beta = 1/2$，训练到策略安定下来。在 $k_3$ 损失下，骑墙（hedge）应当把大约一半的概率留在 `8*8` 上，也就是目标在 KL 取另一个方向时的最大化者（练习 :exref:`ex_rl-sequences-kl-loss`）；把惩罚折进奖励时，它应当停在百分之二以下，也就是倾斜最优（tilted optimum）。解释为什么这两个数需要留一权重，以及组内标准化会改变什么。

[讨论](https://d2l.discourse.group/t/36873)
