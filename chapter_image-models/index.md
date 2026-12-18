# 图像模型（Image Models）

这一部分讨论的是看见：把基于卷积（convolution）和注意力（attention）的架构（architecture）应用到真实的计算机视觉（computer vision）问题上。它从使图像模型在实践中能够训练并泛化（generalization）的技术讲起，也就是数据增广（data augmentation），以及从预训练（pretraining）的骨干网络（backbone）做微调（fine-tuning），然后依次处理分类（classification）之外的各项主要视觉任务：目标检测（object detection）与边界框（bounding box）回归（regression）、锚框（anchor box）与多尺度（multiscale）检测器、语义分割（semantic segmentation），以及神经风格迁移（neural style transfer）。

贯穿始终的重点是实际的流水线（pipeline）：准备图像数据集（dataset），迁移已经学到的特征（feature），并为每个任务组装它所需要的专门的头（head），用到的是本书前面介绍过的 CIFAR-10 与 ImageNet 式工作流程。

目前，这一部分收录的是本书第一版的计算机视觉一章 :numref:`chap_cv`；关于现代图像模型的新章节正在撰写之中。
