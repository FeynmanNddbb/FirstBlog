---
title: AI Infra 学习笔记第一期（Pytorch）
date: 2026-12-02 18:01:28
permalink: 2026/12/02/pytorch-learning-notes-first/
tags:
  - AI
categories:
  - AI Infra
description: 从张量创建到自动求导，串起PyTorch入门训练流程。
cover: /img/pytorch-learning-notes-first-cover.png
---

第一次学PyTorch，容易把张量、GPU和自动求导看成几块互不相干的知识。其实它们可以连成一条很实用的路线：先把数据放进张量，再确定形状、精度和运行设备，最后让自动求导计算梯度并更新参数。

这篇笔记把六个小脚本串起来，重点不是记住每个API，而是理解它们在训练流程中的位置。

![PyTorch张量、计算图与GPU](/img/pytorch-learning-notes-first-cover.png)

## 张量是PyTorch处理数据的基本单位

PyTorch里的`Tensor`可以看作带有形状、数据类型和设备信息的多维数组。最直接的创建方式是从Python列表转换，也可以用工厂函数按需创建随机数、全零或全一张量。

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0])
zeros = torch.zeros(3, 4)
ones = torch.ones(2, 3, 4)
random_data = torch.randn(3, 4)
zeros_like_x = torch.zeros_like(x)
```

`zeros_like`会沿用输入张量的形状、设备和数据类型等属性，适合创建与现有数据对齐的初始值。若要从NumPy数组转换，可以使用`torch.from_numpy`；它通常与原数组共享内存，修改其中一方可能会影响另一方。

> 看一个张量时，除了数值本身，也要留意它的形状、dtype和device。这三项会影响后续运算能否执行以及执行成本。

## 形状描述结构，dtype影响精度和占用

`torch.arange(12)`会生成包含12个元素的一维张量。使用`view`或`reshape`可以调整维度，但元素总数必须保持一致：12个元素可以排成`3×4`，不能排成`5×3`。

```python
x = torch.arange(12)
a = x.view(3, 4)
b = x.reshape(3, 4)
c = x.view(-1, 4)  # -1表示由PyTorch推断这一维
```

`view`要求张量的内存布局满足视图转换条件；`reshape`在条件允许时返回视图，否则可能复制数据。因此，代码只要求调整形状时通常用`reshape`更省心；如果依赖共享底层存储，则要确认`view`的布局要求和数据行为。

数据类型则决定每个元素如何存储和参与运算。`float32`每个元素占4字节，`float16`和`bfloat16`通常各占2字节。低精度可以减少显存占用和数据传输量，但精度和数值范围也会变化：`float16`的可表示范围较窄，`bfloat16`范围更接近`float32`，但有效精度更低。选择哪种类型要结合硬件、算子支持和任务稳定性，不能只看占用大小。

## 设备迁移要放在数据流里考虑

训练可以在CPU或GPU上运行。先检查CUDA是否可用，再统一选择设备，比在程序里散落固定的`'cuda'`更容易适配不同机器。

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(3, 4, device=device)
```

已有张量可通过`x.to(device)`迁移，也可以使用`.cuda()`或`.cpu()`。实际训练中，模型参数和输入数据需要位于兼容的设备上；遇到设备不一致的错误时，通常先检查两者的`device`。

CPU与GPU之间搬运数据会经过主机和显卡之间的连接。**频繁地把张量从GPU取回CPU、再送回GPU，会增加等待和传输开销。**通常让数据和模型尽量留在目标设备上，只在读取结果或展示时再转回CPU。

## 自动求导把计算过程变成梯度

创建张量时设置`requires_grad=True`，PyTorch就会记录相关运算。对结果调用`backward()`后，梯度会写入需要求导的叶子张量的`.grad`属性。

```python
x = torch.tensor([2.0, 3.0], requires_grad=True)
y = x * 3
z = y.sum()
z.backward()

print(x.grad)  # tensor([3., 3.])
```

这里`z = 3x₁ + 3x₂`，所以每个输入位置的导数都是3。常见情况下，反向传播从标量损失开始；如果对非标量输出调用`backward()`，需要明确提供梯度。非叶子张量默认不保留`.grad`，若确实要读取，可调用`retain_grad()`。

还有一个容易踩到的细节：**`backward()`会累加梯度，不会替你清零。**这既支持梯度累积，也意味着普通训练循环要在每轮反向传播前清空旧梯度。

```python
w = torch.tensor([0.0], requires_grad=True)
b = torch.tensor([0.0], requires_grad=True)
x_train = torch.tensor([1.0, 2.0, 3.0, 4.0])
y_train = torch.tensor([3.0, 5.0, 7.0, 9.0])
optimizer = torch.optim.SGD([w, b], lr=0.05)

for epoch in range(100):
    optimizer.zero_grad()
    loss = ((w * x_train + b - y_train) ** 2).mean()
    loss.backward()
    optimizer.step()

print(w.item(), b.item())  # 结果接近2和1
```

这段代码用直线`y = wx + b`拟合样本。`loss.backward()`计算参数梯度，`optimizer.step()`按梯度和学习率更新参数；`optimizer.zero_grad()`则避免上一轮梯度混进本轮。PyTorch默认会在反向传播后释放这次计算图，需要重复使用时才考虑保留计算图。

---

## 把六个脚本连成一条学习路线

这六个例子对应的是一段从数据到训练的过程：张量创建提供数据载体，形状和dtype说明数据如何组织与计算，设备决定计算发生在哪里，自动求导负责计算梯度，优化器再用梯度更新参数。

> 入门时可以先追踪一个小问题：数据当前是什么形状、精度和设备？损失是怎样从数据算出来的？梯度最终更新了哪些参数？

把这条链路跑通之后，再学习批处理、模型层、数据加载和GPU性能优化，会更容易看清每个工具解决的是什么问题。
