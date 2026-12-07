---
title: AI Infra 学习笔记第四期（GPU）
date: 2026-12-07 17:03:50
tags:
  - CUDA
categories:
  - AI Infra
description: 从CUDA实战到GPU选型、训练显存与多卡互联。
cover: /img/aiinfra-learning-notes-fourth-cover.png
---

上一篇用向量加法和矩阵乘法对比了GPU上的两种开销。实际做训练时，还得估算模型能不能装进显存，以及加卡以后能不能更快。这一期先把向量加法跑通，再用几个算例把单卡性能、显存和多卡通信串起来。

![服务器中的多张GPU加速模块与HBM示意图](/img/aiinfra-learning-notes-fourth-cover.png)

## 从向量加法看CUDA怎么执行

### 每个线程负责一个元素

下面的Kernel计算`C[i] = A[i] + B[i]`。`blockIdx.x`是Block在Grid里的编号，`threadIdx.x`是线程在Block里的编号。两者通过`blockDim.x`换算成数组的全局下标。

```cpp
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void vecAdd(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

int main() {
    constexpr int n = 1'000'000;
    constexpr int threads = 256;
    constexpr int blocks = (n + threads - 1) / threads;
    constexpr std::size_t bytes = n * sizeof(float);
    std::vector<float> a(n, 1.0f), b(n, 2.0f), c(n);

    float *d_a, *d_b, *d_c;
    check(cudaMalloc(&d_a, bytes));
    check(cudaMalloc(&d_b, bytes));
    check(cudaMalloc(&d_c, bytes));
    check(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);
    check(cudaGetLastError());
    check(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    check(cudaFree(d_a));
    check(cudaFree(d_b));
    check(cudaFree(d_c));

    bool ok = std::all_of(c.begin(), c.end(), [](float x) { return x == 3.0f; });
    std::puts(ok ? "OK" : "Unexpected result");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

把代码存为`vec_add.cu`，在已安装CUDA Toolkit的环境中用`nvcc -std=c++14 vec_add.cu -o vec_add`编译，再运行生成的可执行文件。这里向上取整启动了3,907个Block，共1,000,192个线程。最后一个Block多出的192个线程由`idx < n`挡住。

主机先分配显存并把输入拷到设备。启动后，每个Block在一个SM上执行，SM的Warp Scheduler按32线程一组的Warp发射指令。Kernel对主机异步启动，代码中默认流里的阻塞式设备到主机拷贝会等前面的Kernel完成，再把结果交给主机验证。

### 变量写在哪里，访问就可能走不同路径

| CUDA存储 | 常见来源 | 硬件位置 | 可见范围与生命周期 |
| --- | --- | --- | --- |
| Register | 编译器分配给标量局部变量 | SM寄存器堆 | 单线程，随线程执行 |
| Local Memory | 寄存器溢出、某些局部数组 | 设备显存，可经过缓存 | 单线程，随线程执行 |
| Shared Memory | `__shared__` | SM片上存储 | 同一Block，随Block执行 |
| Global Memory | `cudaMalloc`、`__device__`全局变量 | 设备显存，可经过缓存 | 设备线程可访问，直到释放或上下文结束 |
| Constant Memory | `__constant__` | 设备显存，有专用常量缓存 | 设备线程只读，随上下文存在 |

Local Memory的“Local”描述的是线程私有的地址空间。编译器在寄存器不足时可能把一部分值溢出到Local Memory，也就是**Register Spilling**。它的实际访问成本取决于缓存命中和访存模式。怀疑发生溢出时，可以先用`nvcc -Xptxas=-v`查看编译器报告的spill load和spill store。

## 用PyTorch计时，再看显卡规格

### 比较CPU与GPU上的矩阵乘法

CUDA算子通常异步提交。用墙钟给`torch.mm`计时，需要等GPU执行完再读结束时间。这个示例分别预热CPU和GPU，预分配输出，并取多次测量的中位数。输入提前搬到GPU，因此这里测的是矩阵已就位时一次乘法的耗时。

```python
from statistics import median
from time import perf_counter

import torch


def median_ms(a, b, out, repeats=10):
    for _ in range(3):
        torch.mm(a, b, out=out)
    if a.is_cuda:
        torch.cuda.synchronize(a.device)

    timings = []
    for _ in range(repeats):
        start = perf_counter()
        torch.mm(a, b, out=out)
        if a.is_cuda:
            torch.cuda.synchronize(a.device)
        timings.append((perf_counter() - start) * 1_000)
    return median(timings)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("需要可用的CUDA GPU和支持CUDA的PyTorch。")

    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name} | SM: {gpu.multi_processor_count} | "
          f"显存: {gpu.total_memory / 1024**3:.1f} GiB")
    torch.set_float32_matmul_precision("highest")

    n = 4096
    a_cpu = torch.randn(n, n, dtype=torch.float32)
    b_cpu = torch.randn_like(a_cpu)
    a_gpu, b_gpu = a_cpu.to("cuda:0"), b_cpu.to("cuda:0")

    cpu_ms = median_ms(a_cpu, b_cpu, torch.empty_like(a_cpu))
    gpu_ms = median_ms(a_gpu, b_gpu, torch.empty_like(a_gpu))
    print(f"CPU: {cpu_ms:.2f} ms | GPU: {gpu_ms:.2f} ms | "
          f"加速比: {cpu_ms / gpu_ms:.1f}x")
```

加速比会随矩阵尺寸、CPU线程数和计算精度变化。如果实际服务每次都要传输输入和输出，还要把拷贝计入端到端耗时。

### 四项规格分别回答什么

| 指标 | 对应的问题 |
| --- | --- |
| 算力（TFLOPS） | 矩阵规模和数据复用足够时，计算能跑多快？ |
| 显存带宽（GB/s） | 大数组的读写或逐Token解码能搬多快？ |
| 显存容量（GB） | 模型权重、训练状态或KV Cache能装多少？ |
| 互联带宽（GB/s） | 多卡同步梯度和交换激活要花多久？ |

对普通浮点执行单元，若每条通道每周期能执行一次FMA，理论峰值就是`SM数 × 每SM的执行通道数 × 时钟频率 × 2`。FMA包含一次乘法和一次加法。Tensor Core要按每周期能完成的矩阵乘累加（MMA）规模计算，还要区分精度和结构化稀疏口径。实际吞吐量受矩阵形状、算子实现和访存影响，想知道某个任务能跑多快，需要在目标工作负载上实测。

下表选用截至2025年的几款代表性型号。FP16和FP8都按**稠密Tensor Core峰值**列出，单位为TFLOPS。

| 型号（架构） | 显存 | 显存带宽 | FP16 / FP8 | 典型场景 |
| --- | --- | --- | --- | --- |
| V100 SXM2（Volta） | 32 GB HBM2 | 900 GB/s | 125 / — | 经典训练环境 |
| A100 SXM（Ampere） | 80 GB HBM2e | 2,039 GB/s | 312 / — | 训练、推理 |
| H100 SXM（Hopper） | 80 GB HBM3 | 3,350 GB/s | 989 / 1,979 | 大规模训练 |
| H200 SXM（Hopper） | 141 GB HBM3e | 4,800 GB/s | 989 / 1,979 | 长上下文、高并发推理 |
| B200（Blackwell，DGX配置） | 180 GB HBM3e | 8,000 GB/s | 2,250 / 4,500 | 大规模训练、推理 |
| L40S（Ada） | 48 GB GDDR6 | 864 GB/s | 362.05 / 733 | 推理、图形渲染 |

DGX B200的显存和带宽按官方整机规格折算到单卡，稠密算力按8卡系统的稀疏峰值除以16折算。选型时要看具体版本。例如H100 SXM的显存、功耗和互联规格与PCIe版不同，而A100 80 GB PCIe也能通过NVLink桥连接两张卡。

## 7B模型为什么可能要126 GB显存

70亿个参数按FP16存放约占14 GB。以一种混合精度Adam实现为例，假设同时保留FP16计算参数、FP32主权重、FP32梯度和两个FP32动量，参数相关的显存就会变成下面这样。

| 组成 | 每参数字节 | 用途 |
| --- | --- | --- |
| FP16计算参数 | 2 B | 前向和反向计算 |
| FP32主权重 | 4 B | 执行参数更新 |
| FP32梯度 | 4 B | 保存反向传播的梯度 |
| Adam一阶动量 | 4 B | 记录梯度的指数移动平均 |
| Adam二阶动量 | 4 B | 记录梯度平方的指数移动平均 |
| **合计** | **18 B** | **约126 GB（117.3 GiB）** |

这个估算按`7 × 10⁹ × 18 B`计算。训练峰值还要加上激活、算子临时缓冲区等开销。梯度若用16位保存，相同假设下每参数降为16 B，约112 GB。框架是否维持独立低精度副本、状态是否分片，也会改变账单。

| 方法 | 主要省在哪里 | 代价或约束 |
| --- | --- | --- |
| 混合精度 | 较低精度的计算张量和部分激活 | FP16常配合损失缩放，主权重和优化器状态通常仍用FP32 |
| 梯度累积 | 缩小每个micro-batch的激活峰值 | 每次参数更新要执行多次前向和反向 |
| 激活检查点 | 只保留部分中间激活 | 反向时重算，具体成本取决于检查点位置 |
| ZeRO | Stage 1分片优化器状态，Stage 2再分片梯度，Stage 3再分片参数 | 不同阶段在通信及临时显存上的开销不同 |
| Offloading | 将一部分训练状态放到CPU内存或NVMe | 吞吐受主机内存、PCIe或存储带宽影响 |

如果峰值主要跟着序列长度或micro-batch上涨，可以从激活检查点和梯度累积入手。如果模型刚初始化就接近显存上限，分片参数或优化器状态更直接。两类瓶颈同时存在时，可以组合使用。

## 多卡训练要先看拓扑

| 互联 | 常见带宽口径 | 连接范围 |
| --- | --- | --- |
| PCIe 5.0 ×16 | 约128 GB/s，双向合计 | 主机与设备，部分拓扑也支持GPU间P2P |
| NVLink 4（Hopper） | H100 SXM每GPU最高900 GB/s，双向合计 | 机内GPU |
| NVLink 5（Blackwell） | B200每GPU最高1,800 GB/s，双向合计 | 机内GPU |
| NVSwitch | 实际吞吐取决于链路、交换结构和通信模式 | 交换多张GPU的NVLink流量 |
| InfiniBand NDR | 单端口单方向400 Gb/s，约50 GB/s | 跨节点 |

DGX H100的8张卡通过NVSwitch连接，整机还提供8个用于集群互联的400 Gb/s ConnectX-7接口。**900 GB/s是单张H100的NVLink双向总带宽**。多个通信对共享端口时，实际带宽还取决于流量分布。集群侧的400 Gb/s则是单端口速率，比较前要先对齐端口数和方向。

张量并行往往在每层都要交换部分计算结果，常优先放到同一个NVSwitch域里。数据并行可以跨节点同步梯度，流水线并行也可以用跨节点链路传送相邻阶段的激活，具体还要看消息大小、频率和通信能否与计算重叠。拿到机器后，可以用下面两条命令先确认机内连接。

```bash
nvidia-smi topo -m
nvidia-smi nvlink -s
```

`topo -m`输出里的`NV#`表示路径经过若干条绑定的NVLink，`SYS`表示路径还跨过CPU插槽间的互联。跨节点带宽则要根据网卡、交换机和实际通信模式另行测量。

---

回到训练现场，能装下模型只是容量过关。决定一步要跑多久的是计算、显存读写和跨卡同步各自花了多少时间。把这几项拆开测，才能判断下一步该调算子、改显存策略，还是调整并行组的位置。

### 参考资料

- 原始笔记整理自《AI Infra 全栈工程宝典》GPU章节，第265–269页，并衔接第三期的架构和算术强度笔记。[第三期](/2026/12/04/gpu-learning-notes-first/)
- CUDA线程、内存地址空间与编译参数。[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) · [NVCC文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
- GPU规格与系统配置。[V100规格表](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) · [A100](https://www.nvidia.com/en-us/data-center/a100/) · [H100](https://www.nvidia.com/en-us/data-center/h100/) · [H200](https://www.nvidia.com/en-us/data-center/h200/) · [HGX](https://www.nvidia.com/en-us/data-center/hgx/) · [DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) · [L40S](https://www.nvidia.com/en-us/data-center/l40s/)
- GPU计时、分片和互联。[PyTorch CUDA语义](https://docs.pytorch.org/docs/stable/notes/cuda.html) · [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html) · [DGX H100系统文档](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) · [NVIDIA Quantum-2](https://www.nvidia.com/en-us/networking/quantum2/) · [NVIDIA SMI文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
