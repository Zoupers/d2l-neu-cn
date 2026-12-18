# 计算机视觉（Computer Vision）
:label:`chap_cv`

无论是医学诊断、自动驾驶车辆、摄像头监控，还是智能滤镜，计算机视觉（computer vision）领域的许多应用都与我们当下和未来的生活密切相关。近年来，深度学习（deep learning）一直是推动计算机视觉系统性能提升的变革性力量。可以说，最先进的计算机视觉应用几乎都离不开深度学习。有鉴于此，本章将聚焦计算机视觉这一领域，考察近年来在学术界和工业界都有影响力的方法与应用。

在 :numref:`chap_cnn` 和 :numref:`chap_modern_cnn` 中，我们学习了计算机视觉里常用的各种卷积神经网络（convolutional neural network, CNN），并把它们应用到简单的图像分类（image classification）任务上。在本章开头，我们将介绍两种可能改善模型（model）泛化（generalization）的方法，即*图像增广*（image augmentation）和*微调*（fine-tuning），并把它们应用到图像分类上。由于深度神经网络（deep neural network）能够在多个层次上有效地表示图像，这种逐层表征（layerwise representation）已经成功地用于多种计算机视觉任务，例如*目标检测*（object detection）、*语义分割*（semantic segmentation）和*风格迁移*（style transfer）。顺着在计算机视觉中利用逐层表征这一核心想法，我们将从目标检测的主要组件（component）和技术讲起。接下来，我们将说明如何使用*全卷积网络*（fully convolutional network, FCN）对图像做语义分割。然后，我们将解释如何使用风格迁移技术，生成像本书封面那样的图像。最后，我们把本章以及前面若干章的内容应用到两个流行的计算机视觉基准（benchmark）数据集（dataset）上，以此结束本章。

```toc
:maxdepth: 2

image-augmentation
fine-tuning
bounding-box
anchor
multiscale-object-detection
object-detection-dataset
ssd
rcnn
semantic-segmentation-and-dataset
transposed-conv
fcn
neural-style
kaggle-cifar10
kaggle-dog
```

