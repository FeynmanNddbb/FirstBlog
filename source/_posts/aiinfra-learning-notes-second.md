---
title: AI Infra 学习笔记第二期（Pytorch）
date: 2026-12-03 14:24:19
permalink: 2026/12/03/pytorch-learning-notes-second/
tags:
  - AI
categories:
  - AI Infra
description: 从模型定义到MNIST训练，梳理PyTorch基础流程。
cover: /img/pytorch-learning-notes-second-cover.png
---

第一期整理了张量、设备和自动求导。这一期继续往前走，把几个基础脚本串成一条线：用`nn.Module`搭建网络，认识常用层和模型参数，再用MNIST跑通训练与验证。

![由像素输入到神经网络输出的示意图](/img/pytorch-learning-notes-second-cover.png)

## 用nn.Module定义可以复用的网络

在PyTorch里，自定义模型通常继承`nn.Module`。在`__init__`中创建层，在`forward`中描述数据怎么经过这些层。调用`model(x)`时，PyTorch会执行模型的`forward`，所以日常使用不需要直接调用`model.forward(x)`。

```python
import torch
import torch.nn as nn

class TwoLayerMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)

model = TwoLayerMLP(784, 256, 10)
output = model(torch.randn(64, 784))
print(output.shape)  # torch.Size([64, 10])
```

这里的`784`对应一张28×28灰度图片展开后的长度，`256`是隐藏层宽度，`10`代表十个数字类别。输入带有批次维度`[64, 784]`，输出就是每张图片对应的十个类别分数`[64, 10]`。

把层保存为`self.fc1`、`self.fc2`这样的成员，PyTorch就能追踪其中的参数，也能递归地把它们移动到GPU、切换训练状态并纳入优化器。`super().__init__()`负责初始化`nn.Module`内部的注册机制，是自定义模型的固定步骤。

## 常用层和参数管理各有分工

`nn.Linear`执行线性变换，在普通MLP和Transformer的Q、K、V投影、前馈网络中都会出现。`nn.Embedding`则把离散的整数ID查表映射成稠密向量，例如`nn.Embedding(50000, 768)`接收两个token ID，会产生形状为`[2, 768]`的向量。

`nn.LayerNorm(768)`会沿输入的最后一个维度做归一化，常见于Transformer结构。`nn.Dropout(0.1)`在训练时随机将部分激活置零；调用`model.eval()`后会自动关闭Dropout，因此训练和验证阶段要切换到对应模式。

模型的参数可以通过`named_parameters()`查看名称和形状，通过`numel()`统计总量：

```python
for name, parameter in model.named_parameters():
    print(name, parameter.shape)

total_params = sum(parameter.numel() for parameter in model.parameters())
print(f"参数量: {total_params:,}")
```

两层网络的参数量可以手算核对。第一层有`784×256`个权重和256个偏置，第二层有`256×10`个权重和10个偏置，总计203,530个参数。这个估算能帮助判断模型规模，也方便排查参数是否意外重复或遗漏。

`model.state_dict()`保存模型参数及缓冲区，适合写入检查点并在之后恢复。它只保存张量状态，模型结构仍需由代码定义。完整训练检查点通常还会保存优化器状态和当前轮数；若要连续恢复学习率计划，也应保存调度器状态。

## MNIST训练把数据、模型和优化器接起来

训练脚本先用`transforms.ToTensor()`把图片转换为张量，再用MNIST常用的均值`0.1307`和标准差`0.3081`进行归一化。模型开头的`nn.Flatten()`将`[批次, 1, 28, 28]`转换成`[批次, 784]`，后面的全连接层才能接收。

每个训练批次的核心步骤可以概括为：前向计算得到分数，计算损失，反向传播求梯度，再让优化器更新参数。`CrossEntropyLoss`直接接收未经过Softmax的类别分数和整数标签。

```python
model.train()
for images, labels in train_loader:
    images = images.to(device)
    labels = labels.to(device)

    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

scheduler.step()
```

`optimizer.zero_grad()`清除上一批次留下的梯度，避免梯度意外累积。上面的代码在参数更新后清零，第一次训练时梯度本来就是空的，因此能正常工作；更常见的写法是在本批次反向传播前清零。余弦退火调度器按轮更新学习率，所以`CosineAnnealingLR`的`step()`放在每轮训练结束处。

验证时要调用`model.eval()`，并把前向计算放进`torch.no_grad()`。前者让Dropout等层切换行为，后者停止构建梯度图，减少验证时的内存开销。预测类别可以用`argmax(1)`取得，再与标签比较统计准确率。

原始`minist-train.py`中的验证代码位于`for epoch`循环之外，因此只会在五轮训练全部结束后验证一次，日志里的轮数也只会显示最后一轮。如果希望每轮都观察验证集表现，需要把验证部分缩进到训练轮循环内部。脚本还设置了测试集`download=False`，在测试数据尚未下载的环境里会报错，可以改为`download=True`，或先准备好本地数据。

在Windows上使用`DataLoader(num_workers>0)`时，训练入口放在`if __name__ == '__main__':`下面可以避免子进程重新执行顶层训练代码。`pin_memory=True`主要用于配合CUDA加快主机到显卡的数据传输，可根据设备和实际效果调整。

## 把训练结果保存成可恢复的检查点

只保存`model.state_dict()`适合推理或单纯加载权重。若后续还要从中断处继续训练，检查点还应包含优化器状态和轮数，学习率调度器也最好一并保存：

```python
torch.save({
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict(),
}, "checkpoint.pt")
```

保存和加载模型时，结构定义、参数状态与训练状态是三件相关但不同的事。把它们分清楚，之后更换网络、评估模型或恢复训练都会容易很多。

从`nn.Module`开始，常用层负责具体运算，参数管理帮助我们检查和保存状态，训练循环再把数据、损失与优化器连接起来。理解这条链路后，MNIST只是一个小练习，同样的组织方式也能扩展到更大的模型和数据集。
