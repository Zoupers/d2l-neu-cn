# 深度学习工具（Tools for Deep Learning）

在笔记本电脑上能跑的笔记本（notebook），一旦模型（model）、批量（batch）或上下文（context）变大，就可能失败。下一步并不是自动去买标称吞吐最高的加速器（accelerator）。先判断工作负载是否放得进内存，是计算还是数据搬移送住了它，以及一次完成的实验要花多少钱。训练（training）与对外服务（serving）随后施加不同的约束：分布式训练要付出加速器之间的通信代价，而对外服务还必须在存放持久的模型与缓存（cache）状态的同时，满足延迟（latency）与吞吐（throughput）目标。

本部分从单个笔记本走到已部署的系统，展开这些决策。用下表找到与你的问题相关的节。

| 任务 | 节 | 主要问题 |
| :-- | :-- | :-- |
| 在本地运行并检查本书 | :numref:`sec_interactive_development` | 代码、状态与输出应怎样组织，才能可复现地迭代？ |
| 不在本地安装即可开始 | :numref:`sec_hosted_notebooks` | 哪一种托管环境提供所需的框架（framework）与加速器？ |
| 租用算力 | :numref:`sec_cloud_instances` | 一次完成的运行的总成本是多少，包括准备与数据传输？ |
| 选择硬件（hardware） | :numref:`sec_hardware_buyers` | 工作负载放得下吗？计算、内存带宽（memory bandwidth）还是互连会限制它？ |
| 查找模型、数据集（dataset）与证据 | :numref:`sec_software_ecosystem` | 哪一份产物、实现或基准（benchmark）可以复现并信任？ |
| 扩展训练 | :numref:`sec_training_systems` | 参数（parameter）、激活（activation）、数据与通信应怎样划分？ |
| 对外服务一个模型 | :numref:`sec_model_serving` | 批处理、延迟、吞吐与缓存内存如何相互作用？ |
| 为本书做贡献 | :numref:`sec_developers_guide` | 改动如何测试，并在四种框架之间保持一致？ |
| 查阅本书的工具函数 | :numref:`sec_utils` 与 :numref:`sec_d2l` | 某个类或函数在哪里定义并说明？ |

正在搭建系统的读者可以按表从上往下读。带着具体运维问题的读者可以直接查阅对应的节。硬件名称、价格、云接口和库版本变化很快，因此所链接的各节会给这类事实标上日期，并强调在产品更换之后仍然有用的测量。工具函数与 `d2l` API 页面是可搜索的参考，不属于教学顺序。
