[English](README.md) | **简体中文**

# NInfer + KVMem

这个派生仓库将 KVMem 接入 NInfer，用于长上下文推理。GPU 保留有界的
KV 工作窗口，需要时从主机内存或磁盘召回历史。仓库还维护 Prefill 与 Decode
混合计算，并分别验证新模型和硬件适配。

## 选择运行包

| 发布 | 内容 |
| --- | --- |
| [NInfer 日用构筑](https://github.com/qzshch/ninfer-kvmem/releases/tag/ninfer-daily-20261201) | Linux x86-64 / WSL2 构筑，面向 NVIDIA Blackwell SM 120a。Qwen 27B NVFP4 配方使用三路各 256K、INT8 KV、自适应 MTP4、GPU Vision 和 KVMem 磁盘冷缓存。[启动配方与源码版本](docs/ninfer-daily.md) |
| [Inkling 2 Mini 第一阶段](https://github.com/qzshch/ninfer-kvmem/releases/tag/inkling2-kvmem-phase1) | 面向 Blackwell 的 Linux 预发布。覆盖三路各 512K、MXFP8 KV、磁盘召回和 dSpark K7。[合成测试与质量限制](https://github.com/qzshch/ninfer-kvmem/blob/inkling2-kvmem-phase1/docs/inkling2-kvmem-phase1.md) |
| [KVMem 官方发布](https://github.com/kvmem/kvmem/releases) | 上游的 Windows 包及其他官方下载。各包的硬件支持和安装方式见对应发布说明。 |

本仓库的 Release 提供服务端可执行文件。模型和运行依赖按各自的发布说明准备。

## 选择分支

| 分支 | 用途 |
| --- | --- |
| [`main`](https://github.com/qzshch/ninfer-kvmem/tree/main) | 默认开发分支，以 P+D 混合计算为基线。日用二进制的源码以 Release 标签为准。 |
| [`upstream`](https://github.com/qzshch/ninfer-kvmem/tree/upstream) | 官方 KVMem 快照，用于同步和对照。最新上游源码见 [kvmem/kvmem](https://github.com/kvmem/kvmem)。 |
| [`experiment/pd-mixed`](https://github.com/qzshch/ninfer-kvmem/tree/experiment/pd-mixed) | P+D 混合计算的集成分支。 |
| [`experiment/pd-mixed-tested-20261021`](https://github.com/qzshch/ninfer-kvmem/tree/experiment/pd-mixed-tested-20261021) | 已记录的[混合计算 A/B](docs/experiments/pd-mixed.md)对应的历史源码。 |
| [`release/inkling2-phase1`](https://github.com/qzshch/ninfer-kvmem/tree/release/inkling2-phase1) | Inkling 2 Mini 第一阶段实现及合成重放脚本。 |
| [`feat/gaudi2`](https://github.com/qzshch/ninfer-kvmem/tree/feat/gaudi2)、[`feat/hygon-k100`](https://github.com/qzshch/ninfer-kvmem/tree/feat/hygon-k100) | 硬件适配，验收范围以各分支为准。 |
| [`fix/ninfer-ram-host-preparation`](https://github.com/qzshch/ninfer-kvmem/tree/fix/ninfer-ram-host-preparation)、[`fix/kvmem-resume-wider-prefill`](https://github.com/qzshch/ninfer-kvmem/tree/fix/kvmem-resume-wider-prefill)、[`pr/attach-dflash2`](https://github.com/qzshch/ninfer-kvmem/tree/pr/attach-dflash2) | 面向单项改动的分支。 |
| [`test`](https://github.com/qzshch/ninfer-kvmem/tree/test)、[`master`](https://github.com/qzshch/ninfer-kvmem/tree/master)、[`HiCache`](https://github.com/qzshch/ninfer-kvmem/tree/HiCache)、[`Modular-Integration`](https://github.com/qzshch/ninfer-kvmem/tree/Modular-Integration)、[`Native-KVMem-Baseline`](https://github.com/qzshch/ninfer-kvmem/tree/Native-KVMem-Baseline)、[`feature/kvmem`](https://github.com/qzshch/ninfer-kvmem/tree/feature/kvmem) | 早期测试、基线及集成分支。 |

## 文档

- [上游构建与部署指南](https://github.com/kvmem/kvmem#source)及[早期运行包与性能记录](https://github.com/qzshch/ninfer-kvmem/blob/cc1375ffd2ff19c6e2d52cf17dd74dbe78454618/README.zh-CN.md)
- [后端版本及补丁清单](backends/versions.json)
- [KVMem 架构](docs/architecture.md)和[后端能力](docs/multi-backend.md)
- [P+D 混合计算](docs/experiments/pd-mixed.md)与 [Checkpoint 驻留](docs/experiments/checkpoint-resident.md)
