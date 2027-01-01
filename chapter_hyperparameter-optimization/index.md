# 超参数优化（Hyperparameter Optimization）
:label:`chap_hyperopt`

**Aaron Klein**（*Amazon*），**Matthias Seeger**（*Amazon*），以及 **Cedric Archambeau**（*Amazon*）

每一个机器学习（machine learning）模型（model）的性能都依赖于它的超参数（hyperparameter）。
它们控制学习算法，或底层统计模型的结构。然而，实践中并没有一种通用办法来选择超参数。
相反，超参数常常以试错方式设定，
有时则被实践者留在默认值上，从而导致次优的泛化（generalization）。

超参数优化（hyperparameter optimization）为这一问题提供了系统的处理，
把它表述为一个优化问题：一组好的超参数应当（至少）最小化验证误差（validation error）。
与机器学习中出现的大多数其他优化问题相比，超参数优化是一个嵌套问题，
其中每一次迭代都需要训练并验证一个机器学习模型。

在本章中，我们先介绍超参数优化的基础。我们还将介绍一些近期进展，
它们通过利用原目标函数（objective function）的廉价可评估代理，提高超参数优化的整体效率。
学完本章后，你应当能够把当时最优的超参数优化技术，
应用到你自己的机器学习算法的超参数上。

```toc
:maxdepth: 2

hyperopt-intro
hyperopt-api
rs-async
sh-intro
sh-async
```
