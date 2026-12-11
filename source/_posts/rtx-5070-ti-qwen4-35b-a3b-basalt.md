---
title: RTX 5070 Ti 16GB 部署 Qwen4-35B-A3B 实战报告：基于 Basalt 推理引擎
date: 2026-12-11 20:54:55
tags:
  - 模型部署
categories:
  - 项目
description: 梳理STQ量化模型在RTX 5070 Ti上的Basalt部署方式、资源开销与测试边界。
cover: /img/qwen4-35b-a3b-rtx-5070-ti-basalt-cover.png
---

35B参数的模型能不能放进16GB显存？对Qwen4-35B-A3B这类MoE模型来说，答案取决于权重格式、专家驻留策略和运行时开销。激活参数约3B只代表每个Token参与计算的参数规模，并不意味着模型只需要按3B模型准备存储空间。

本文按实际部署配置整理Basalt运行Qwen4-35B-A3B的过程，并保留本次实测性能数据。由于模型包和引擎版本会影响结果，文中也会注明不同记录对应的配置，避免把不同测试混为一组。

![RTX 5070 Ti与MoE模型的本地推理示意图](/img/qwen4-35b-a3b-rtx-5070-ti-basalt-cover.png)

## 35B MoE能在16GB显存里运行的原因

Qwen4-35B-A3B总参数约35B，每次推理激活约3B参数。MoE减少了单个Token需要计算的专家数量，但推理引擎仍要管理完整模型的权重。要在16GB显卡上运行，关键是把量化、专家缓存和主机内存协同起来。

当前模型仓库提供STQ-Trellis量化的`.basalt`文件。16GB档为`Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt`，模型卡列出的文件大小约26.56GiB，专家权重约11.39GiB。文件体积大于显存并不代表这些数据会同时以完整精度驻留显存，Basalt会在显存、主机内存和存储之间安排权重。

**STQ-Trellis和NVFP4是两种不同的权重量化方案。**本文采用的模型文件是STQ-Trellis格式；命令中的`--kv nvfp4`只指定KV Cache格式，不会把STQ权重变成NVFP4。下载模型时要看清文件名和模型卡，不能把不同格式的参数混用。

## 下载匹配的模型包并准备Basalt

先检查显卡驱动和可用显存：

```bash
nvidia-smi
```

模型仓库包含多个量化档位，建议只下载目标文件，避免把整个仓库中的大文件全部拉取下来：

```bash
pip install -U huggingface_hub

hf download \
  florian862-art/Qwen4-35B-A3B-STQ-Basalt \
  Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt \
  --local-dir ./models
```

模型卡说明，原生`qwen4exp`和STQ-Trellis支持已合入Basalt主线，但当时尚未有包含该改动的正式发行版。因此应按模型卡要求使用包含相关支持的Basalt版本，并在实际启动前确认所用版本和模型包匹配。

## 启动服务并控制内存占用

以下命令对应16GB档模型和256K上下文，是配置示例。Basalt版本更新后，参数支持情况可能变化，运行前应以模型包说明和当前引擎帮助信息为准。

```bash
basalt serve ./models/Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt \
  --gpu 0 \
  --kv nvfp4 \
  --max-context 262144 \
  --ple-io direct \
  --vision dynamic
```

`--max-context 262144`设置上下文上限，不代表所有请求都会实际使用完整长度。上下文越长，KV Cache占用越高；出现显存不足时，可以先降低上下文上限，再评估是否切换到更低BPW的模型档位。

`--ple-io direct`让PLE表从存储设备直接读取，适合希望控制主机内存占用的配置。模型卡估算这种模式下32GB系统内存可用；将PLE表锁定在内存的`--ple-io ram`会额外占用约10.73GiB，建议为操作系统和其他程序留出余量，通常需要48GB至64GB系统内存。模型文件放在SSD上也更合适。

`--vision dynamic`用于按需处理视觉模块。`--kv nvfp4`与权重采用何种量化格式是两项独立设置，长上下文下可以根据显存余量和生成质量选择KV Cache精度。

## 本次实测配置与结果

这组结果来自RTX 5070 Ti 16GB上的Basalt v0.7.1部署，使用NVFP4权重、Q4_0 KV Cache和DFlash 2投机解码，`spec=8`。测试时系统内存为32GB DDR4，上下文配置为256K。

| 项目 | 实测配置或结果 |
| --- | --- |
| GPU | RTX 5070 Ti 16GB |
| Basalt | v0.7.1 |
| 系统内存 | 32GB DDR4 |
| 权重量化 | NVFP4 |
| KV Cache | Q4_0 |
| 投机解码 | DFlash 2，`spec=8` |
| 上下文配置 | 256K |
| GPU显存占用 | 约14.3GiB |
| GPU功耗 | 约186W |

不同任务下的Decode速度如下：

| 测试负载 | Decode速度 |
| --- | ---: |
| RUST_1K | 253.9Token/s |
| CODE_EDIT_1K | 348.2Token/s |
| Sustained 2K | 358.0Token/s |

另一组测试记录约为9,000Token/s Prefill、217Token/s Decode。它与上面的测试配置和负载不同，因此单独列出，不与主测试数据做平均或排名。

模型仓库后续还列出了Basalt v0.7.2、3.000bpw STQ-Trellis模型在RTX 5070 Ti上的测试参考：16K Prefill约10,656Token/s；DFlash 2下，`conv`、`struct`、`prose`三类Decode分别约333.8、740.6和262.8Token/s。该组数据使用不同版本和权重量化格式，只用于对照后续模型包的测试情况，不替代本次NVFP4实测结果。任务类型对Decode影响很大，结构化生成速度不能直接代表普通对话速度。

投机解码也会改变结果。DFlash 2先生成候选Token，再由目标模型验证，能减少目标模型逐Token解码的开销；实际收益取决于草稿接受率、任务类型和配置。比较速度时，应同时记录Basalt版本、模型文件、KV格式、上下文长度、测试提示词、输出长度和是否启用投机解码。

## 遇到问题时先检查资源瓶颈

如果启动时报CUDA Out of Memory，可以按这个顺序排查：

- 关闭占用显存的其他程序，并确认桌面环境没有显著压缩可用显存。
- 下调`--max-context`，观察KV Cache占用变化。
- 选择更低BPW的模型包，并根据模型卡确认质量与显存余量。
- 检查KV Cache格式、专家驻留情况和Basalt运行日志。

如果系统内存或推理速度不稳定，还应检查磁盘读取、CPU内存带宽、PCIe传输、GPU功耗和温度，以及专家缓存命中情况。Windows的WDDM和后台程序会占用一部分显存，因此同一块16GB显卡在Linux与Windows上的可用空间可能不同。

这类部署能否跑稳，不由“35B”或“3B激活参数”单独决定。**真正起作用的是量化模型包、Basalt支持、KV Cache、专家驻留和主机资源共同形成的配置。**在复现性能数字时，把版本和测试条件一起记录下来，才知道速度差异来自哪里。

资料来源：[Basalt推理引擎](https://github.com/jesdga95/basalt)；[Qwen4-35B-A3B STQ-Basalt模型仓库及测试说明](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt)。
