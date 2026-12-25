# 高斯过程（Gaussian Processes）
:label:`chap_gp`

**Andrew Gordon Wilson**（*纽约大学与 Amazon*）


高斯过程（Gaussian process, GP）无处不在。你其实已经遇到过许多高斯过程的例子，只是当时并未意识到。任何在参数上线性、并且参数服从高斯分布（Gaussian distribution）的模型，都是一个高斯过程。这一类既包括离散模型，例如随机游走（random walk）与自回归过程（autoregressive process），也包括连续模型，例如贝叶斯线性回归（Bayesian linear regression）模型、多项式、傅里叶级数、径向基函数，乃至具有无穷多个隐藏单元（hidden unit）的神经网络（neural network）。有一个流传已久的玩笑：“一切都是高斯过程的特例”。

学习高斯过程之所以重要，有三个原因：（1）它们提供了一种*函数空间*（function space）的建模视角，使理解包括深度神经网络（deep neural network）在内的多种模型类别变得容易得多；（2）它们在主动学习（active learning）、超参数学习（hyperparameter learning）、自动机器学习（auto-ML）与时空回归等应用中处于当时的最优结果（state of the art）；（3）过去几年里，算法进展使高斯过程日益可扩展、也日益相关，并通过 [GPyTorch](https://gpytorch.ai) :cite:`Gardner.Pleiss.Weinberger.Bindel.Wilson.2018` 等框架（framework）与深度学习（deep learning）相协调。事实上，高斯过程与深度神经网络并不是互相竞争的路线，而是高度互补，并且可以结合起来发挥很大效力。这些算法进展不仅与高斯过程相关，还为深度学习中广泛有用的数值方法打下基础。

在本章中，我们介绍高斯过程。在入门笔记本（notebook）里，我们先凭直觉推理高斯过程是什么，以及它们如何直接对函数建模。在先验笔记本里，我们聚焦如何指定高斯过程先验（prior）。我们把传统的权重空间（weight space）建模方法直接接到函数空间，这将帮助我们推理如何构造与理解机器学习（machine learning）模型，包括深度神经网络。随后我们介绍流行的协方差函数（covariance function），也称*核*（kernel），它们控制高斯过程的泛化（generalization）性质。带有给定核的高斯过程定义了一个函数上的先验。在推断笔记本里，我们将说明如何用数据推断*后验*（posterior），以便作出预测。该笔记本包含从头实现的高斯过程预测代码，以及对 GPyTorch 的介绍。在后续笔记本中，我们将介绍高斯过程背后的数值计算，这对扩展高斯过程有用，也是深度学习强有力的一般基础；还将介绍深度学习中的超参数调优等高级用例。我们的例子将使用 GPyTorch，它使高斯过程得以扩展，并与深度学习功能及 PyTorch 紧密集成。

```toc
:maxdepth: 2

gp-intro
gp-priors
gp-inference
```
