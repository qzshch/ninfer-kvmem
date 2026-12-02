[简体中文](README.zh-CN.md) | **English**

# NInfer + KVMem

This fork integrates KVMem with NInfer for long-context inference. KVMem keeps a
bounded GPU KV working set and recalls selected history from host RAM or disk.
The fork develops shared Prefill and Decode execution and qualifies new model
and hardware paths separately.

## Choose a release

| Release | What it contains |
| --- | --- |
| [Daily NInfer build](https://github.com/qzshch/ninfer-kvmem/releases/tag/ninfer-daily-20261201) | Linux x86-64 / WSL2 on NVIDIA Blackwell SM 120a. The Qwen 27B NVFP4 recipe uses three 256K lanes, INT8 KV, adaptive MTP4, GPU Vision and KVMem disk spill. See the [recipe and source pin](docs/ninfer-daily.md). |
| [Inkling 2 Mini phase 1](https://github.com/qzshch/ninfer-kvmem/releases/tag/inkling2-kvmem-phase1) | Linux Blackwell preview for three 512K lanes, MXFP8 KV, disk recall and dSpark K7. See the [synthetic tests and quality limits](https://github.com/qzshch/ninfer-kvmem/blob/inkling2-kvmem-phase1/docs/inkling2-kvmem-phase1.md). |
| [Official KVMem releases](https://github.com/kvmem/kvmem/releases) | Upstream Windows packages and other official downloads. Use the package notes for hardware support and setup. |

The fork's downloads contain the server executable. Supply a compatible model
and install the dependencies listed in the release guide.

## Choose a branch

| Branch | Purpose |
| --- | --- |
| [`main`](https://github.com/qzshch/ninfer-kvmem/tree/main) | Default development baseline for P+D mixed execution. The daily binary is pinned by its release tag. |
| [`upstream`](https://github.com/qzshch/ninfer-kvmem/tree/upstream) | Official KVMem snapshot for synchronization and comparisons. The latest upstream source is in [kvmem/kvmem](https://github.com/kvmem/kvmem). |
| [`experiment/pd-mixed`](https://github.com/qzshch/ninfer-kvmem/tree/experiment/pd-mixed) | P+D integration branch. |
| [`experiment/pd-mixed-tested-20261021`](https://github.com/qzshch/ninfer-kvmem/tree/experiment/pd-mixed-tested-20261021) | Historical source for the [recorded mixed-execution A/B](docs/experiments/pd-mixed.md). |
| [`release/inkling2-phase1`](https://github.com/qzshch/ninfer-kvmem/tree/release/inkling2-phase1) | Published Inkling 2 Mini phase 1 integration and synthetic replay. |
| [`feat/gaudi2`](https://github.com/qzshch/ninfer-kvmem/tree/feat/gaudi2), [`feat/hygon-k100`](https://github.com/qzshch/ninfer-kvmem/tree/feat/hygon-k100) | Hardware ports with their own qualification scope. |
| [`fix/ninfer-ram-host-preparation`](https://github.com/qzshch/ninfer-kvmem/tree/fix/ninfer-ram-host-preparation), [`fix/kvmem-resume-wider-prefill`](https://github.com/qzshch/ninfer-kvmem/tree/fix/kvmem-resume-wider-prefill), [`pr/attach-dflash2`](https://github.com/qzshch/ninfer-kvmem/tree/pr/attach-dflash2) | Focused change branches. |
| [`test`](https://github.com/qzshch/ninfer-kvmem/tree/test), [`master`](https://github.com/qzshch/ninfer-kvmem/tree/master), [`HiCache`](https://github.com/qzshch/ninfer-kvmem/tree/HiCache), [`Modular-Integration`](https://github.com/qzshch/ninfer-kvmem/tree/Modular-Integration), [`Native-KVMem-Baseline`](https://github.com/qzshch/ninfer-kvmem/tree/Native-KVMem-Baseline), [`feature/kvmem`](https://github.com/qzshch/ninfer-kvmem/tree/feature/kvmem) | Earlier test, baseline and integration branches. |

## Documentation

- [Upstream build and setup guide](https://github.com/kvmem/kvmem#source) and [earlier package and benchmark notes](https://github.com/qzshch/ninfer-kvmem/blob/cc1375ffd2ff19c6e2d52cf17dd74dbe78454618/README.md)
- [Backend versions and patches](backends/versions.json)
- [KVMem architecture](docs/architecture.md) and [backend capabilities](docs/multi-backend.md)
- [P+D mixed execution](docs/experiments/pd-mixed.md) and [checkpoint residency](docs/experiments/checkpoint-resident.md)
