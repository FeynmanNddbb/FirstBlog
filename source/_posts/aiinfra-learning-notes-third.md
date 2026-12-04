---
title: AI Infra 学习笔记第三期（GPU）
date: 2026-12-04 15:20:35
permalink: 2026/12/04/gpu-learning-notes-first/
tags:
  - CUDA
categories:
  - AI Infra
description: 从并行计算、显存带宽和CUDA线程模型理解GPU。
cover: /img/gpu-learning-notes-first-cover.png
---

假设要批改一万份选择题。你可以请几位经验丰富的老师，每位老师都能处理复杂题型和临时改动的规则。也可以把标准答案发给许多阅卷员，让他们同时核对不同试卷。单份试卷耗时多久，和一秒能改完多少份，是两项不同的指标。前者是**延迟**，后者是**吞吐量**。

深度学习恰好有大量能同时完成的计算。它们能快到什么程度，要看GPU如何安排线程、数据能否及时送到计算单元，以及算子能否用上Tensor Core。

![GPU芯片与周围的HBM堆栈示意图](/img/gpu-learning-notes-first-cover.png)

## CPU和GPU各自擅长什么

| 对比维度 | CPU | GPU |
| --- | --- | --- |
| 设计侧重 | 降低单个任务的响应延迟 | 提高大批任务的处理吞吐量 |
| 硬件取舍 | 为每个核心配备较强的控制逻辑和缓存，常用分支预测与乱序执行 | 集成大量并行执行单元，让许多线程共享指令调度资源 |
| 典型工作 | 操作系统、请求处理、分支较多的逻辑 | 矩阵运算、批量数据处理、图形渲染 |

CPU也能多核并行和执行向量指令。GPU的优势在任务规模足够大时更明显。像逐元素加法，海量线程可以同时处理不同位置。像矩阵乘法，每个输出元素对应一次点积，不同输出可以并行计算，分块后还可以反复使用同一批输入数据。

线性层和Transformer里的Attention正好提供了这些计算形态。

| 计算 | 公式 | 主要工作 |
| --- | --- | --- |
| 线性层前向 | `Y = XW + b` | 矩阵乘法，加上广播后的偏置 |
| 线性层权重梯度 | `∂L/∂W = Xᵀ(∂L/∂Y)` | 输入转置与上游梯度相乘 |
| 缩放点积Attention | `softmax(QKᵀ / √dₖ) V` | 用两次矩阵乘法计算分数和加权结果，Softmax沿键的位置归一化 |

这里的`dₖ`是每个查询和键的向量维度。训练同时包含大批矩阵运算，GPU往往有足够多的工作来填满计算资源。很小的算子则可能先受到Kernel启动开销或CPU与GPU之间的数据传输影响。

## 从CUDA线程看到GPU硬件

### 一个Block在哪里执行

NVIDIA GPU的计算资源按GPC（Graphics Processing Cluster）、TPC（Texture Processing Cluster）、SM（Streaming Multiprocessor）组织。GPC和TPC是芯片中的硬件分组。CUDA程序员最常打交道的是SM，因为**每个Thread Block在一个SM上执行**。显卡上的多个SM可以并行执行不同的Block，每个SM也可以在资源允许时同时驻留多个Block。下面的树把计算资源和全卡存储放在一起。

```text
GPU
├── GPC
│   └── TPC
│       └── SM
│           ├── Warp调度器、CUDA Core、Tensor Core
│           └── 寄存器、Shared Memory、L1缓存
├── 共享L2缓存
└── 显存控制器 → 显存
```

| CUDA概念 | 含义 | 硬件如何执行 |
| --- | --- | --- |
| Grid | 一次Kernel启动的所有Block | 各Block分配到可用的SM |
| Block | 一组能协作的线程，H100上最多1024个 | 同一Block内的线程可用共享内存交换数据，并用`__syncthreads()`同步整个Block |
| Thread | 程序编写的单个逻辑线程 | 有自己的线程索引、寄存器等状态 |
| Warp | 硬件在Block内按线性线程编号划出的32线程组 | SM的Warp调度器向就绪Warp发射指令 |

以一维向量加法为例，主机端可以按每个Block 256个线程启动Kernel。一个Block会被划成8个Warp，每个线程用Block编号和块内编号算出自己的数组下标。

```cpp
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// 主机端入口，a、b、c指向设备内存。
void launch_add(const float* a, const float* b, float* c, int n) {
    constexpr int threads_per_block = 256;
    if (n > 0) {
        int blocks = (n - 1) / threads_per_block + 1;
        add<<<blocks, threads_per_block>>>(a, b, c, n);
    }
}
```

SM内有执行普通算术的CUDA Core、做矩阵乘累加的Tensor Core、执行内存指令的Load/Store单元，以及计算某些特殊数学函数的SFU。每个Block所需的寄存器和共享内存也由所在SM提供。单个Block用得越多，能同时驻留的Block可能就越少，可切换的就绪Warp也可能随之减少。

### 一个Warp如何处理分支

NVIDIA将这种执行模型称为**SIMT（Single Instruction, Multiple Threads）**。SIMT和CPU的SIMD都能对多份数据执行相同的操作，CUDA还为每个逻辑线程保留独立的寄存器状态和控制流。发射一条Warp指令时，参与执行的线程做相同的操作，各自处理自己的数据。向量加法里，相邻线程分别读取相邻元素。若数组长度刚好落在一个Warp中间，边界检查会让末尾Warp只有一部分线程执行加法。

当同一个Warp的线程走上不同的控制流路径，硬件可以逐条路径执行，每次只激活走该路径的线程。这就是**Warp分歧（Warp Divergence）**。像上面的尾部检查，通常只影响边界上的一个Warp。若数据相关的分支出现在热循环里，很多Warp都可能持续降低执行单元的利用率。

## 显存带宽如何限制算子速度

### 数据从HBM走到寄存器

GPU会在更靠近计算单元的位置保留容量较小的存储，以便重复使用数据。以H100 SXM为例，从寄存器到HBM依次可以看到这几层。

| 层级 | 作用域与用途 | H100示例 |
| --- | --- | --- |
| 寄存器 | 逻辑上由各线程私有，用于操作数和中间结果 | 每个SM有64K个32位寄存器 |
| Shared Memory | 通常由一个Block的线程显式读写，适合复用数据和交换中间结果 | 每个SM最多配置228 KB |
| L1缓存 | SM本地，由硬件管理 | 与Shared Memory合用每SM 256 KB的片上空间 |
| L2缓存 | 全GPU的SM共享，由硬件管理 | 50 MB |
| HBM显存 | 保存模型权重、激活、KV Cache等数据 | 80 GB HBM3，3.35 TB/s |

HBM把多层DRAM堆叠起来，在封装内通过很宽的接口与GPU交换数据。对比几代产品的标称规格，就能看到带宽的变化。

| GPU | 显存类型 | 容量 | 峰值带宽 |
| --- | --- | --- | --- |
| RTX 4090 | GDDR6X | 24 GB | 约1.01 TB/s |
| A100 80 GB SXM | HBM2e | 80 GB | 2.039 TB/s |
| H100 SXM | HBM3 | 80 GB | 3.35 TB/s |
| DGX B200中的单颗B200 | HBM3e | 180 GB | 8 TB/s |

低批量的LLM逐Token解码常要为每一步读大量模型权重，长上下文还需要访问更多KV Cache。若显存访问占据主要耗时，提高带宽就能缩短这部分时间。实际吞吐量还取决于批大小、上下文长度和算子的实现。

### 用Roofline区分带宽瓶颈和算力瓶颈

算术强度是**每搬运1 Byte数据所做的浮点运算量**。分析HBM瓶颈时，分母要算实际经过HBM的读写量。Roofline给出的性能上限可以写成 `min(峰值算力, 算术强度 × 峰值带宽)`。两条上限的交点等于峰值算力除以峰值带宽。

H100 SXM的稠密FP16 Tensor Core峰值约为989 TFLOPS。按3.35 TB/s的HBM带宽计算，交点约为`989 ÷ 3.35 ≈ 295 FLOPs/Byte`。这个交点对应的是FP16 Tensor Core这条计算路径。

> 对前面的FP32向量加法，如果两个输入各从HBM读一次、输出写回一次，每个结果只做1次加法，却要搬12 Byte，算术强度约为0.083 FLOPs/Byte。用FP32 CUDA Core的峰值67 TFLOPS计算，交点约为20 FLOPs/Byte。在这个大数组模型里，带宽先达到上限。

大型矩阵乘法能通过分块反复使用输入，算术强度通常更高。Kernel Fusion可以把几个相邻步骤合到一个Kernel中，省去中间结果写回全局内存再读出的往返。FlashAttention也利用分块，在片上处理Attention的中间结果，减少对HBM的读写。

## Tensor Core如何加速矩阵乘法

### 一条MMA指令做什么

Tensor Core专门执行**矩阵乘累加（MMA）**，形式是`D = A × B + C`。以PTX中的`mma.sync.aligned.m16n8k16`为例，一个Warp协作处理一个矩阵块。`A`是16 × 16，`B`是16 × 8，`C`和`D`都是16 × 8。指令可以读取FP16的`A`和`B`，以FP32累加。`m16n8k16`描述的是指令处理的矩阵形状，执行耗时由指令实现和硬件吞吐量决定。

| 精度 | 常见用途 | 最早支持该格式的NVIDIA Tensor Core架构 |
| --- | --- | --- |
| FP16 | 混合精度训练和推理，训练中常配合损失缩放 | Volta |
| BF16 | 混合精度训练，指数范围与FP32接近 | Ampere |
| TF32 | 加速部分FP32矩阵运算，输入保留FP32的指数范围并降低尾数精度 | Ampere |
| INT8 | 量化推理 | Turing |
| FP8 | 用于训练和推理，E4M3与E5M2分别侧重精度和范围 | Hopper |
| FP4 | 低比特量化推理 | Blackwell |

BF16和FP16都占16位。BF16保留了和FP32相同的8位指数位，能覆盖更大的数值范围，代价是尾数精度低于FP16。这也是大模型混合精度训练常选BF16的原因。

### 峰值算力取决于格式和计算路径

H100 SXM的FP32 CUDA Core峰值约为67 TFLOPS。Tensor Core在稠密计算下，TF32约为495 TFLOPS，FP16和BF16约为989 TFLOPS，FP8约为1,979 TFLOPS。NVIDIA规格页中带星号的Tensor Core峰值启用了结构化稀疏，和稠密算力是不同口径。

在PyTorch里，矩阵乘法是否充分发挥Tensor Core的性能，与算子使用的精度、矩阵形状、布局以及底层库选中的Kernel有关。合理对齐矩阵维度通常更有利于高效分块和访存。cuBLAS也能为部分未对齐尺寸使用Tensor Core，具体效率仍取决于形状和实现。

---

再看一次向量加法和矩阵乘法。它们都能让大量线程并行工作，但向量加法的每个结果只用到两个输入值，主要开销可能是把数据搬进搬出。大型矩阵乘法能分块复用输入，并把矩阵乘累加交给Tensor Core，更容易受算力限制。分析GPU性能时，可以先问每搬一字节做了多少运算，再看这个算子实际走的是哪条计算路径。

### 参考资料

- 素材来自《AI Infra 全栈工程宝典》GPU章节，第258–264页。
- 产品标称规格与显存配置。[NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) · [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) · [NVIDIA DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) · [GeForce RTX 4090](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)
- 并行执行、矩阵指令与矩阵库行为。[CUDA编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) · [Hopper调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) · [PTX矩阵乘累加指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) · [cuBLAS Tensor Core使用说明](https://docs.nvidia.com/cuda/cublas/index.html#tensor-core-usage)
- 算术强度与Attention的访存优化。[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts) · [FlashAttention论文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html)
