# NInfer-KVMem

> 基于上游 [Neroued/ninfer](https://github.com/Neroued/ninfer)（`8c115d9`）的 **三层无损 QSA 动态 KVMem + NVMe L3 扩展分支**，面向单卡 RTX 5090 / 5090 D（32 GiB VRAM）高并发长上下文多会话生产推理。
>
> 历史基线主分支已完整备份至 `archive/main-20261202`，当前 `main` 分支即生产验证版本。

---

## 核心改动概览

本仓库在保持上游计算算子与数值精度 **100% 无损一致**（Bit-Exact）的前提下，针对 **Qwen4-35B-A3B（NVFP4 + FP8 + DFlash2 + Host PLE + Vision）** 的多路 512K 超长上下文场景，完成了以下 8 大模块改造：

### 1. M0 / M1：QSA Indexer 与逐层 KV 解耦 + Pageable Host Context
- **QSA 池拆分（M0）**：将 Qwen4 QSA 层的压缩 Indexer Key（小体积、全上下文常驻显存）与 10 层主 KV（大体积、按层可独立换页）解耦为独立池，支持单层粒度索引与驻留管理。
- **Pageable Host Context（M1，`NINFER_HOST_CONTEXT_PAGEABLE=1`）**：以普通可分页主机内存 + `2 × 16 MiB` 固定内存（Pinned）双缓冲环替代巨量 `cudaHostAlloc` 锁页内存，消除 WSL2 / Linux 宿主锁页上限与 OOM 风险；支持 `NINFER_HOST_RESERVE_GIB` 可配置系统预留余量。

### 2. M2 / M2.1 / M2.2 + 方案 B 防颠簸 + MFlashKV 细粒度分页：三层无损动态 QSA KVMem
- **L1 统一热点显存池（M2，`NINFER_QSA_KVMEM=1`）**：5.25 GiB（可配 `NINFER_QSA_KVMEM_HOT_MIB=5376`）统一单层热槽，配合 GPU 侧 Miss Collector 按 TopK 稀疏块按需换入，不丢弃、不降精任何 KV 页。
- **零同步快路径与 11 段 CUDA Graph（M2.1）**：热命中路径跳过主机同步（`zero_sync` fastpath）；将 40 层前向按 10 个 QSA 层拆分为 **11 段 CUDA Graph** 捕获与回放，兼顾图加速与动态逐层换页；引入异步 D2H/H2D 写回环。
- **零拷贝映射散射 H2D 与局部性优先 Prefill（M2.2）**：通过零拷贝映射标志位（`mapped_spin`）与 GPU Scatter H2D 显著降低提交开销（单步提交延迟降低 `~170×`，L2→L1 H2D 带宽达 **`7.06 GB/s`**）；`prefill_continuation()` 采用局部性优先策略，3 路并发超长上下文 Prefill 加速 **`8.6×`**（3 × 455K = `1.336M` tokens `62.2s` 完成，0 暂停 / 0 重算）。
- **方案 B 防颠簸完整版（抗 4/5-Lane 换页抖动）**：
  - **Prefill 冷淘汰旁路环（`NINFER_QSA_KVMEM_PREFILL_BYPASS=1`）**：Prefill 内部完成页异步 D2H 后进入 ABA 安全的 `cold_free_queue_`（带 `slot_gen` 校验），新槽位优先从冷环回收，不再冲刷 Decode 热页。
  - **2Q 准入（`NINFER_QSA_KVMEM_2Q=1`）**：新换入页先入 Probation（`ref_bit=false`），二次命中才晋升 Protected，抑制一次性扫描污染。
  - **扁平查找表 + 多线程并行 Staging（`NINFER_QSA_KVMEM_COPY_THREADS=4`）**：`page_to_slot_` 扁平数组 O(1) 查找替代哈希表；批量搬运超过 64 页自动启用 4 线程并行 `memcpy`。
  - **异步 `ContextMigration` 后台工作线程**（`NINFER_CONTEXT_ASYNC_WORKER=1`）与 **双流 Patch 环隔离修复**：为后台迁移流独立分配 `xfer_patch_host_` / `xfer_patch_dev_` 与 `xfer_done_` 事件，根治计算流与迁移流并发写入引发的 `misaligned address` 竞态。
- **MFlashKV 启发的 3 项细粒度分页与缓存保护优化**：
  1. **16-token 细粒度 KV 分页（`NINFER_QSA_KVMEM_PAGE_TOKENS=16|64`，默认 `16`）**：`k8v4` 单层页从 `52,224 B` 细化至 **`13,056 B`（12.75 KiB，4 平面全 256B 对齐，0B 填充）**；`PageDirectory` / `PrefixStore` / NVMe L3 / Indexer 全保持 64-tok 规范记录（零侵入），`QsaKvMem` 内部透明展开为 4 个 16-tok 子页；`prepare` / `sparse_gqa` / `kvmem_ops` 全部改为零除法位运算寻址。256K 上下文 Top-512 稀疏读取工作集与 H2D 搬运量实测缩小 **2.99×（-66.6%）**，等效将 5.25 GiB L1 稀疏容量放大至 ~15.7 GiB。
  2. **Prefill 末块热点预热（`NINFER_QSA_KVMEM_PREFILL_WARMUP=1`）**：精准识别 Prefill 最后一个采样块（`kind == Prefill && sample != None`），强制回收 `used_bitmap`，即使 `miss_count == 0` 也提前将 Indexer 选中的 `prefill_cold` 页晋升为热页，消除首步 Decode 冷缺失尖峰。
  3. **最近局部窗口软保护（`NINFER_QSA_KVMEM_RECENT_TOKENS=512`）**：按每条活跃 lane 的 `row_frontier_page_` 保护尾部 512 tokens（32×16-tok 页），在冷环回收与 CLOCK 第 1 轮中跳过淘汰（极端满载第 2 轮安全兜底，无死锁风险）。

### 3. M3：64–128 GiB `O_DIRECT` NVMe L3 冷上下文缓存层
- **无主机内存占用的 NVMe 冷层（`NINFER_NVME_COLD_PATH` / `NINFER_NVME_COLD_THREADS`）**：基于 4 线程 `O_DIRECT` 异步块池，将冷会话的 GDN State + Main KV + Indexer 整包下沉至 NVMe（64–128 GiB 冷缓存消耗 **0 B Host RAM**），单机实测 `O_DIRECT` 写 `777 MB/s`、读 `2,358 MB/s`，端到端真实多会话负载平均换页速率 **`1.50 – 1.98 GB/s`**，State / MainKV / Indexer 换入换出逐字节精确一致。

### 4. 投机解码增强与 QSA Indexer 压缩
- **CPU 上下文后缀匹配混合投机（`NINFER_SUFFIX_MATCH=1`, `NINFER_SUFFIX_MAX_PROBES=32`）**：在 DFlash2 之前进行零 GPU 开销的上下文后缀 N-gram 精确匹配，全批命中时直接跳过 DFlash2 前向，部分命中时与 DFlash2 混合验证。
- **FP8 QSA Indexer Key（`NINFER_QSA_INDEXER_FP8=1`）**：将 10 层 QSA Indexer Key 从 BF16（`40 KiB/页`）压缩为 FP8 E4M3FN（`20 KiB/页`，显存减半），释放的显存直接回补至 L1 热槽（`4.5 → 5.25 GiB`）。
- **DFlash2 `K=5`（`width=6`）中间图档位**：补齐 DFlash2 捕获档位，降低多并发小草稿长度下的验证冗余。

### 5. 运行时调度与回收（`reclaim` / `engine_boundary`）深度优化
- **消除 `try_proactive_demote()` 空转**：为后台主动降级增加 `(checkpoint_catalog_revision, request_epoch)` 失败记忆门控 + `250ms` 冷却下限 + O(1) `checkpoint_has_device_data()` 过滤。
- **终结 Tier-2 Reused 场景下的逐页（40 KiB）抖动**：在 `demotion_for_group()` 中为同池 KV 换出增加批量下限（至多 `256` 页 / `32 MiB`，且遵守 Host 空闲预算不诱发多余淘汰），一次 `~4ms` 换出即可换来 `16,384` tokens 连续解码缓冲；同时修复 `watermark_demand` 对纯 NVMe 冷 checkpoint 的误判，避免 `pass 0 → pass 1` 双重 `plan_reclaim`。
- **`PhysicalReclaim` 与 `released_pages` 线性加速**：`HistoryDirectory` 新增 chunk 级顺序拷贝 `copy_logical_pages()`；`released_pages()` 从 `O(N log N)` 排序改为 **`O(N)` 计数数组**；`PhysicalReclaim` 采用稀疏 `touched` 遍历并预分配缓冲区。

### 6. Vision 多图上下文预算可配置化
- 新增 `vision.max_prompt_tokens` / `--vision-max-prompt-tokens` 启动参数（替换原硬编码 `32,768`），默认提升至 **`65,536` vision tokens**（`= 262,144` raw patches，临时 media buffer `~805 MiB < 2 GiB` 默认上限，**0 额外显存**），解决高分辨率多图 Agent 会话触发 `media_budget_exceeded` 报错的问题。

### 7. 全链路只读可观测性与因果归因遥测
- **Prometheus `/metrics` 扩展**：新增无锁原子 **L1 KVMem 热点池与 MFlashKV 指标**（`ninfer_kvmem_l1_*`，含 `page_tokens`、`prefill_bypass_reclaims_total`、`twoq_promotions_total`、`prefill_warmup_promotions_total`、`recent_window_skips_total`）、**因果归因指标**（`ninfer_opt_suffix_*`、`ninfer_opt_indexer_fp8_*`、`ninfer_opt_context_async_*`）、**非重叠淘汰与淘汰后重算 Token 计数**（`ninfer_context_evicted{,_recomputed}_tokens_total`）以及 **逐 Lane 状态与 P/D 吞吐计数**（`ninfer_lane_*`）。
- **新增 `GET /v1/kvmem/telemetry`**：以轻量 JSON 返回 L1 热点池、淘汰重算、逐 Lane 实时状态与 Top-16 会话的缓存驻留层级（`L1+L2` / `L2` / `L3`）及 10 分钟换出频次（`500ms` 节流快照，零解码路径负担）。

### 8. 上游正确性与稳定性同步（`2026-12-14` Cherry-pick）
- 已 cherry-pick 上游 `Neroued/ninfer` 4 项修复：pending checkpoint 后的 PLE 预取窗口修正、JSON 输出语法空白长度有界化、tool 参数成员顺序保留与合成默认值移除、可空 string 参数的裸 `null` 解析修复。

---

## 生产配置配方（脱敏）

完整示例配置见 [examples/configs/rtx5090d-qwen4-35b-a3b-kvmem-nvme.toml](examples/configs/rtx5090d-qwen4-35b-a3b-kvmem-nvme.toml)。

### 硬件与环境基线
- **GPU**：单卡 NVIDIA GeForce RTX 5090 D（32 GiB GDDR7，SM 12.0，CUDA 13.1/13.4）
- **CPU / 内存 / 存储**：Linux / WSL2（`53 GiB` 可用内存，保留 `3 GiB` 系统余量）+ NVMe SSD（`128 GiB` `O_DIRECT` 冷缓存文件）
- **模型**：Qwen4-35B-A3B（NVFP4 Routed MoE + FP8 Dense/QSA/GDN/Head + FP8 Indexer Key + Host RAM NF4 PLE `10.7 GiB` + DFlash2 `K=7` + CPU Suffix Hybrid + 27L Vision）
- **实测显存与内存占用**：VRAM **`~29.6 GiB / 31.8 GiB`**（含 `5.25 GiB` L1 热槽），Host RAM **`~41 GiB / 53 GiB`**（`24 GiB` L2 KV + `10.7 GiB` PLE + 运行时；`128 GiB` NVMe L3 占用 **0 B RAM**）

### 启动命令
```bash
export NINFER_VRAM_BUDGET_MIB=30515
export NINFER_HOST_CONTEXT_PAGEABLE=1
export NINFER_HOST_RESERVE_GIB=3
export NINFER_QSA_INDEXER_FP8=1
export NINFER_QSA_KVMEM=1
export NINFER_QSA_KVMEM_HOT_MIB=5376
export NINFER_QSA_KVMEM_CAPACITY_GIB=24
export NINFER_QSA_KVMEM_PAGE_TOKENS=16        # MFlashKV #1: 16-tok 细粒度分页（64 可一键回退）
export NINFER_QSA_KVMEM_PREFILL_BYPASS=1      # 方案 B: Prefill 冷淘汰旁路环
export NINFER_QSA_KVMEM_2Q=1                  # 方案 B: 2Q Probation->Protected 准入
export NINFER_QSA_KVMEM_PREFILL_WARMUP=1      # MFlashKV #2: Prefill 末块热点预热
export NINFER_QSA_KVMEM_RECENT_TOKENS=512     # MFlashKV #3: 最近 512-tok 窗口软保护
export NINFER_QSA_KVMEM_COPY_THREADS=4
export NINFER_QSA_DIAG=0                      # 生产务必关闭，避免逐层 cudaStreamQuery 开销
export NINFER_CONTEXT_ASYNC_WORKER=1
export NINFER_SUFFIX_MATCH=1
export NINFER_SUFFIX_MAX_PROBES=32
export NINFER_NVME_COLD_PATH=/var/lib/ninfer-kv-cache/cold_context.bin
export NINFER_NVME_COLD_THREADS=4

./build/rtx5090-release/apps/ninfer-serve \
  --config examples/configs/rtx5090d-qwen4-35b-a3b-kvmem-nvme.toml
```

---

## 生产压测与实测数据（脱敏）

### 1. 离线合成极限测试（3×455K 超长上下文 & NVMe 带宽）
| 测试项 | 指标 / 结果 |
|---|---|
| 3 路并发超长上下文 Prefill（`3 × 455K = 1.336M tokens`） | **`62.2s` 全部通过**（局部性优先策略带来 **`8.6×`** 加速，0 暂停 / 0 重算） |
| L2 → L1 零拷贝 Mapped Scatter H2D | 实测带宽 **`7.06 GB/s`**，提交延迟降低 **`170×`** |
| NVMe L3 `O_DIRECT` 独立带宽与精确性校验 | 顺序写 **`776.9 MB/s`**、读 **`2,358.0 MB/s`**，State+MainKV+Indexer 逐字节 bit-exact |

### 2. 真实高强度多会话 Agent 生产流量对比（200K–400K 上下文，3-Lane 并发，DFlash2 K=7，`thinking=xhigh`，Tools + Vision）

| 观测指标 | 优化前（仅 M2.2+M3，存在 `reclaim` 逐页抖动） | 优化后（完整生产版本，L3 顶满 `63.8 / 64 GiB` 持续淘汰稳态） | 提升 / 结论 |
|---|---:|---:|---|
| 连续观测时长 & 完成请求 | ~180 分钟 / 736 req | **33.7 分钟 / 315 req**（`0 failed / 0 paused / 0 replayed`） | 零报错零中断 |
| `host_work[engine_boundary]` 占总宿主机耗时 | **61.4%**（单次最长卡死 `2.98s`） | **7.9%**（L3 未满）→ **19.1%**（L3 满载持续淘汰） | **下降 3.2× – 7.8×** |
| GPU 有效执行时间占比（`result_stream`） | ~32% | **81.9%**（前 12m）/ **68.6%**（L3 满载 34m） | 算力利用率翻 **2.2× – 2.5×** |
| **3-Lane 稳态墙钟 Decode 吞吐（30s 窗口）** | **90 – 130 tok/s** | **`350 – 537.2 tok/s`**（34m 含冷启动全均 **`301.5 tok/s`**） | **墙钟 Decode 翻 3× – 4×** |
| 活跃 GPU Decode 均速 / 单步耗时 | ~550 tok/s / `15.0–18.2 ms` | **`575.5 tok/s`** / **`11.79 ms`**（`batch=2.88`） | 稳定逼近 5090D 带宽上限 |
| 活跃 Prefill 均速 / 逻辑输入速率 | ~22k tok/s | **`22,364 tok/s` 实算** / **`25,286 tok/s` 逻辑输入** | 3-Lane 并发满速 |
| 多会话前缀缓存命中率 | 85% – 99% | **83.7%**（`42.74M / 51.06M` tokens，稳态单会话 `97% – 100%`） | 高复用 |
| 64 GiB NVMe L3 淘汰与淘汰后重算 | — | 淘汰 `152` ckpt（`19.71M` tok），**淘汰后重算仅 `1,782` tok（`0.009%`）** | 64 GiB L3 基本完全覆盖活跃工作集 |
| 真实业务 NVMe L3 换页总吞吐 | `1,385 MB/s` | 34m 搬运 **`379.6 GB`**（H2D `246.4` + D2H `133.2`），均速 **`1,497.5 MB/s`** | 高速稳定 |
| DFlash2 接受率（`200K–400K` + `thinking xhigh`） | ~45% | **`45.0% – 55.7%`**（`pos0=65.4% / pos1=43.4% / pos2=27.6%`） | 高于官方 260K 基准（`40.5%`） |

### 3. 五日连续生产日志审计（571 MB JSONL）与 MFlashKV 离线仿真验证

| 验证项 | 实测 / 仿真结果 | 结论 |
|---|---|---|
| **方案 B（Prefill 旁路 + 2Q + 扁平表 + 4T 拷贝）** | 5-Lane 满批 Decode 吞吐 **`254.3 → 334.3 tok/s`（`+31.5%`）**，`dec_host` `26.55 → 22.12 ms` | 根治 5-Lane 换页颠簸 |
| **L2 扩容 `16 → 24 GiB`** | L3→L2 `KV0 H2D` 搬运量下降 **`-65% ~ -82%`** | 显著缓解跨层换页 |
| **`checkpoint_interval = 131072`** | GDN State D2H 写入量下降 **`-12% ~ -53%`** | 降低长上下文写放大 |
| **关闭 `NINFER_QSA_DIAG=0`** | 消除每步 `+2.8 ms`（`+10.2%`）的逐层 `cudaStreamQuery` 诊断开销 | 生产默认关闭 |
| **MFlashKV #1（16-tok 细粒度分页）离线原子仿真** | 256K 上下文 Top-512 稀疏读取单层工作集：`193.5 页 (9.64 MiB)` → **`258.8 页 (3.22 MiB)`** | 工作集与 H2D 字节缩小 **`2.99×`（`-66.6%`）** |

### 4. 核心生产结论与调优边界
1. **多会话 512K 并发的核心瓶颈不在显存算力，而在换页粒度与缓存控制面**：单卡 32 GiB 通过 `4.5 GiB L1 + 16 GiB L2 + 64 GiB NVMe L3` 成功实现 **3 × 512K 无损并发（逻辑上下文池 `~1.57M` tokens，历史保留 `~8M+` tokens）**；彻底消除逐页（40 KiB）回收抖动后，墙钟 Decode 吞吐直接提升 **3×–4×**。
2. **Roofline 硬件分析（Qwen4-35B-A3B @ RTX 5090 D）**：
   - **Prefill（`25.6k tok/s`, `S=150K`）**：每 token 总算量 `6.08 GFLOPs`（FP8 `52.2%` / NVFP4 `33.1%` / BF16+FP32 `14.7%`），实测等效 **`155.6 TFLOPS`**；增大 `prefill_chunk`（`2048 → 4096`）可进一步提升 MoE 专家批尺寸。
   - **Decode（`batch=2.88`, `575.5 tok/s`）**：每验证 token `7.35 GFLOPs`（等效仅 `6.6 TFLOPS`，算术强度 `~6.8 FLOPs/Byte`），属于典型的 **GDDR7 显存带宽受限型**。算子微调收益极低，**提高并发 Lane 数（如 `3 → 5`）、扩大 L1/L2 容量以压低 L1 miss 与 L2↔L3 换页、在单次 `reclaim()` 内复用 `PhysicalReclaim`** 是最有效的下一阶段加速方向。

---

## 上游文档与构建说明

以下保留上游 [Neroued/ninfer](https://github.com/Neroued/ninfer) 原始构建与使用文档：

---
# NInfer

> Native C++/CUDA inference for selected models on RTX 5090 and DGX Spark.

NInfer runs text and image/video generation through a local CLI or OpenAI- and
Anthropic-compatible HTTP APIs. It supports single-device execution and model-parallel execution
across two DGX Sparks, with CUDA Graph decode, speculative decoding, and shared-prefix caching.
One Engine serves one model with a configurable resident-request capacity. Startup checks the
resources required by that capacity; decode batches use the requests currently ready to run.

## Supported models and deployments

| Model | Architecture | Deployment | Speculative backends |
|---|---|---|---|
| Qwen3.6-27B / Qwen3.8-27B | Qwen3.5 Dense | RTX 5090 | MTP; DFlash2 for Qwen3.8-27B with companion weights |
| Qwen3.6-35B-A3B | Qwen3.5 MoE | RTX 5090, resident or CPU expert offload | MTP or DFlash with companion weights |
| Qwen4-35B-A3B | Qwen4 MoE | RTX 5090 (resident experts, Host RAM PLE) | MTP or DFlash2 |
| Qwen3.8-Flash-Next | Qwen4 (legacy Qwen4Exp) | RTX 5090 with CPU expert offload; one or two Sparks | MTP |
| GLM-5.3-Flash | GLM5Next | Two Sparks | MTP or DFlash2 with companion weights |
| Inkling-2-Mini | Inkling2 | RTX 5090 | DSpark |

All rows support text, Vision (image-only on Inkling-2-Mini), tools, constrained output, and offline perplexity scoring.
Vision and speculative decoding require the corresponding components in the artifact and must be
enabled at startup. Scoring loads Text only. CPU expert offload applies to the RTX 5090 target;
Spark execution keeps selected weights on the GPU. Flash Next offload also needs substantial system
RAM for expert weights; see the [CLI guide](docs/cli.md#cpu-expert-offload).

Dual-Spark Flash Next uses TP2, optionally with EP2. GLM uses TP2 plus attention DP2, optionally
with EP2. The [deployment guide](docs/startup-configuration.md#distributed-deployment) explains
these settings and worker startup. [Example configurations](examples/configs/) cover the common
deployments, including Vision, FP8 KV, speculative decoding, and the optimized draft head.

## Build

Build natively on Linux: x86-64 / `sm_120a` for RTX 5090, AArch64 / `sm_121a` for DGX Spark.
Dependencies are a CUDA toolkit supporting the target, CMake 3.28+, a C++20 host compiler,
Ninja, `pkg-config`, libjpeg development headers, FFmpeg development libraries
(`libavformat`, `libavcodec`, `libavutil`, `libswscale`), `hwloc >= 2.5`, `liburing >= 2.5`,
and `libcurl >= 7.85`. CUDA 13.4 is the development toolkit; CMake checks the requested architecture.

```bash
git clone https://github.com/Neroued/ninfer.git
cd ninfer
cmake --preset rtx5090-release
cmake --build build/rtx5090-release -j
```

For a single Spark, use `dgx-spark-release` and `build/dgx-spark-release`.
For two Sparks, install NCCL and libibverbs development headers and libraries
(`libibverbs-dev` on Debian/Ubuntu), then build on **both nodes**:

```bash
cmake --preset dgx-spark-release -DNINFER_ENABLE_DISTRIBUTED=ON
cmake --build build/dgx-spark-release -j
```

Communication is selected during preparation. Two-rank Spark groups prefer the Native RDMA
backend; NCCL remains available for other supported routes. See the
[deployment guide](docs/startup-configuration.md#distributed-deployment) for network selection.

Product binaries are `apps/ninfer`, `apps/ninfer-serve`, `apps/ninfer-perplexity`, and, with
distributed execution enabled, `apps/ninfer-worker`. Run them from the build tree; keep its `lib/`
directory alongside `apps/` when moving outputs. There is no installed C++ SDK.

Product presets omit tests and benchmarks. The `rtx5090-dev` / `dgx-spark-dev` presets enable
both; the corresponding `-ops` presets build only the lower-level libraries and their checks.
See [build organization](docs/maintainer/build-system.md) for development options.

## Get weights

The Engine reads v3 `.ninfer` artifacts containing weights, configuration, tokenizer, chat template,
and component resources. These official downloads are available:

| Model | Weights | Artifact | Download and model card |
|---|---|---|---|
| Qwen3.6-27B | `groupwise-int` | `qwen3_6_27b.ninfer` | [Qwen3.6-27B](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) |
| Qwen3.6-27B | `nvfp4` | `qwen3_6_27b_nvfp4.ninfer` | [Qwen3.6-27B NVFP4](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) |
| Qwen3.8-27B | `groupwise-int` | `qwen3_8_27b.ninfer` | [Qwen3.8-27B](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) |
| Qwen3.8-27B | `nvfp4` | `qwen3_8_27b_nvfp4.ninfer` | [Qwen3.8-27B NVFP4](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) |
| Qwen3.6-35B-A3B | `groupwise-int` | `qwen3_6_35b_a3b.ninfer` | [Qwen3.6-35B-A3B](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) |
| Qwen3.8-Flash-Next | Mixed NVFP4/Q8/NF4 | `qwen3_8_flash_next.ninfer` + 3 parts | [Qwen3.8-Flash-Next](https://huggingface.co/neroued/Qwen3.8-Flash-Next-NInfer) |
| GLM-5.3-Flash | Mixed NVFP4/Q8 | `glm5_3_flash.ninfer` + 5 parts | [GLM-5.3-Flash](https://huggingface.co/neroued/GLM-5.3-Flash-NInfer) |
| Inkling-2-Mini | Native NVFP4_MUL/MXFP8 | `inkling2_mini.ninfer` | [Inkling-2-Mini](https://huggingface.co/neroued/Inkling-2-Mini-NInfer) |
| Qwen4-35B-A3B | Calibrated NVFP4/FP8/NF4 PLE | `qwen4_35b_a3b.ninfer` | [Qwen4-35B-A3B](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer) |

```bash
hf download neroued/Qwen4-35B-A3B-NInfer \
  qwen4_35b_a3b.ninfer --local-dir models

hf download neroued/Qwen3.8-27B-nvfp4-NInfer \
  qwen3_8_27b_nvfp4.ninfer --local-dir models

hf download neroued/Inkling-2-Mini-NInfer \
  inkling2_mini.ninfer --local-dir models
```

Download Flash Next or GLM with all their storage parts:

```bash
hf download neroued/Qwen3.8-Flash-Next-NInfer \
  --include 'qwen3_8_flash_next.ninfer*' \
  --local-dir models/Qwen3.8-Flash-Next-NInfer

hf download neroued/GLM-5.3-Flash-NInfer \
  --include 'glm5_3_flash.ninfer*' \
  --local-dir models/GLM-5.3-Flash-NInfer
```

Flash Next uses 101.00 GiB across four files; GLM uses 178.33 GiB across six. Keep every part beside
the entry file and pass only the entry path to NInfer. For two Sparks, place the complete set on each
node; rank-specific slicing happens during loading. The model cards describe their mixed precision,
components and deployment options.

For custom weights, including GLM FP4 Local and additional companion components, follow
[weight conversion](docs/weight-conversion.md). The download table describes the
published artifacts recorded by their model cards. Older v2 files can be
[upgraded locally](docs/weight-conversion.md#upgrade-an-existing-v2-artifact).

## Run

Run one request on RTX 5090:

```bash
./build/rtx5090-release/apps/ninfer models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Explain prefill and decode briefly." \
  --max-context 8192 --max-tokens 1024 --kv-dtype fp8
```

Answer content goes to stdout; reasoning, startup information and the result report go to stderr.
Use `--messages FILE` and `--vision` for image/video input. See the [CLI guide](docs/cli.md).

For a persistent service, edit a deployment example and launch it:

```bash
cp examples/configs/rtx5090-qwen3_8-27b-nvfp4.toml ninfer.local.toml
# Edit model.path for your artifact.
./build/rtx5090-release/apps/ninfer-serve --config ninfer.local.toml
```

The example enables Vision, FP8 KV, MTP3 and the optimized draft head. It sets a per-request
context limit of 240,000 tokens; the actual shared KV/State capacity depends on available memory.
The startup log reports the Context pool size and an estimated token capacity.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":1024}'
```

The server defaults to loopback. For LAN access, set `server.host = "0.0.0.0"` and configure
`server.api_key` as needed. The [Serve guide](docs/serving.md) covers endpoints, tools,
structured output, streaming, metrics, and request logs.

Both programs accept `--config FILE`; explicit command-line values override it. The root
[ninfer.example.toml](ninfer.example.toml) lists every field, while
[deployment examples](examples/configs/) provide focused starting points.
[Startup configuration](docs/startup-configuration.md) explains defaults, resource controls,
and distributed launch. Personal TOML files are ignored by Git.

## Context and prefix reuse

`max_context` limits a request's input plus generated tokens. `context_capacity` controls a separate,
startup-sized byte pool on each rank, shared by growing KV histories and continuation state.
With `auto`, the pool uses the available budget after weights and execution resources are planned.
It is not multiplied by concurrency, and a logical context limit does not guarantee that every
active request can simultaneously reach that length.

Serve retains exact text and multimodal prefixes, including the state needed to continue them.
Memory pressure can reclaim cached prefixes or pause active requests for later restoration/replay.
RTX 5090 can also retain context in pinned Host memory; Spark uses Device context storage.
See [resource controls](docs/startup-configuration.md#context-and-memory) for tuning.

## Performance

The [performance index](docs/performance.md) links to recorded RTX 5090 and DGX Spark measurements,
their configurations, and [measurement rules](docs/performance/methodology.md). The tables below
are excerpts from the model result pages.

### DGX Spark: Qwen3.8-Flash-Next

[Measured November 15–16, 2026](docs/performance/qwen3.8-flash-next.md): NVFP4 experts, FP8 KV,
MTP3 with optimized head, CUDA Graphs, and a 4,096-token prefill chunk. Dual Spark uses TP2,
including expert TP, and Native communication. Saturation uses the JSONL fixture with an
8,192-token output budget; cells show steady decode tok/s and draft-token acceptance.

| Deployment | C=1 tok/s / accept | C=2 tok/s / accept | C=4 tok/s / accept | C=8 tok/s / accept | C=16 tok/s / accept | C=32 tok/s / accept |
|---|---:|---:|---:|---:|---:|---:|
| Single Spark | 70.0 / 99.5% | 107.9 / 99.5% | 160.1 / 99.3% | 226.4 / 99.3% | 328.5 / 99.1% | — |
| Dual Spark, TP2 | 109.5 / 99.6% | 177.1 / 99.3% | 281.0 / 99.6% | 399.6 / 99.4% | 581.6 / 99.5% | 811.9 / 99.1% |

MTP3 single-request phase means, in tok/s:

| Deployment | 7,680-token prefill | 260,096-token prefill | Structured decode |
|---|---:|---:|---:|
| Single Spark | 3,219.2 | 2,975.0 | 66.8 |
| Dual Spark, TP2 | 4,783.1 | 4,303.8 | 107.2 |

The [full report](docs/performance/qwen3.8-flash-next.md) includes decode step latency, MTP0/MTP3
context profiles, scenario statistics, and the 75-request corpus at C=1/2/4/8.

### RTX 5090

These campaigns used FP8 E4M3 row-256 KV for Qwen3.8 and INT8 group-64 KV for Qwen3.6.
Their model pages retain the measured engine versions, cache formats, and resource settings.

#### Concurrent MTP3 decode

Saturated decode used CUDA Graphs, MTP3, and one 8,192-token generation per active
request. Throughput uses aggregate committed decode tokens from complete intervals whose actual
decode batch equaled the configured concurrency. Acceptance covers the complete request wave;
these rates are steady decode (tok/s).

| Model profile | C=1 tok/s / accept | C=2 tok/s / accept | C=4 tok/s / accept | C=8 tok/s / accept |
|---|---:|---:|---:|---:|
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#decode-saturation) `groupwise-int` | 185.8 / 68.2% | 247.0 / 69.0% | 309.5 / 68.4% | 535.0 / 68.3% |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#decode-saturation) `nvfp4` | 202.4 / 69.3% | 399.7 / 71.4% | 699.7 / 69.3% | 1,146.9 / 68.6% |
| [Qwen3.6-35B-A3B](docs/performance/qwen3.6-35b-a3b.md#decode-saturation) `groupwise-int` | 642.5 / 68.6% | 907.2 / 66.3% | 1,213.5 / 69.6% | 1,380.7 / 68.0% |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#decode-saturation) `groupwise-int` | 136.5 / 44.4% | 253.3 / 45.2% | 398.1 / 46.1% | 582.4 / 46.4% |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#decode-saturation) `nvfp4` | 147.7 / 46.2% | 291.0 / 48.7% | 522.2 / 45.8% | 922.4 / 46.1% |

#### Single-request serving

The serial serving corpus used CUDA Graphs, a 1,024-token prefill chunk, and five
fixed seeds after warm-up. The table keeps one short-prefill, one extreme-prefill, and one
structured-output MTP3 point for each published profile; the full context and scenario matrices are
linked from each model below.

| Model profile | 7,680-token prefill | 260,096-token prefill | Structured MTP3 decode |
|---|---:|---:|---:|
| [Qwen3.6-35B-A3B](docs/performance/qwen3.6-35b-a3b.md#single-request-speculative-decode) `groupwise-int` | 17,705.4 tok/s | 5,247.0 tok/s | 779.6 tok/s |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#single-request-speculative-decode) `groupwise-int` | 3,218.1 tok/s | 1,614.8 tok/s | 193.0 tok/s |
| [Qwen3.6-27B](docs/performance/qwen3.6-27b.md#single-request-speculative-decode) `nvfp4` | 11,191.5 tok/s | 2,510.6 tok/s | 252.2 tok/s |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#single-request-speculative-decode) `groupwise-int` | 3,331.9 tok/s | 2,139.4 tok/s | 214.7 tok/s |
| [Qwen3.8-27B](docs/performance/qwen3.8-27b.md#single-request-speculative-decode) `nvfp4` | 12,819.1 tok/s | 4,016.4 tok/s | 231.7 tok/s |

#### Qwen4-35B-A3B (DFlash2 K=7)

[Measured December 5, 2026](docs/performance/qwen4-35b-a3b.md): calibrated W4A4 NVFP4 routed MoE
experts, row-scaled FP8 projections/head, Host RAM NF4 PLE (zero MoE offload), FP8 KV, adaptive
DFlash2 `K=7` (full FP8 head), CUDA Graphs, and a 4,096-token prefill chunk. Structured JSONL decode
saturation (`8,192`-token budget) scales from **1,288.6 tok/s at C=1** to **9,197.5 tok/s at C=32**
(79.3%–92.1% acceptance, 7.14× scaling, `24.54 ms/step` at C=32), while C++ copy-edit saturation
scales from **860.3 tok/s at C=1** to **6,210.5 tok/s at C=32** (7.22× scaling). Single-request Long
NIAH prefill reaches **45,728.4 tok/s** at 7,691 tokens and **34,914.5 tok/s** at 260,107 tokens
(**7.48 s** TTFT), with DFlash2 decode reaching **518.1–1,210.1 tok/s** (1.62×–3.66× over MTP0). On
the 75-request fixed corpus, serving throughput scales from **661.5 tok/s at C=1** (859.0 tok/s
Code, 993.7 tok/s Structured) to **1,993.6 tok/s at C=8** (2.97× makespan speedup).

#### Inkling-2-Mini (DSpark K=7)

[Measured November 27, 2026](docs/performance/inkling2-mini.md): calibrated native NVFP4_MUL /
MXFP8 experts, FP8 full-attention KV, BF16 SWA KV, DSpark `K=7` (adaptive, full head), CUDA
Graphs, and a 4,096-token prefill chunk. Copy-edit decode saturation (`8,192`-token budget) scales
from **568.8 tok/s at C=1** to **4,360.8 tok/s at C=16** (94.1%–94.6% acceptance, 7.67× scaling),
with a supplementary `--swa-kv-dtype fp8` C=32 wave sustaining **6,439.6 tok/s** across 28 active
streams (peak 1s **6,804.0 tok/s**). Single-request Long NIAH prefill reaches **27,526.6 tok/s**
at 8,142 tokens and **10,945.2 tok/s** at 275,395 tokens, while DSpark `K=7` decode reaches
**388.5–286.4 tok/s** (2.00×–2.36× over MTP0). On the 75-request fixed corpus, serving throughput
scales from **352.0 tok/s at C=1** to **1,224.5 tok/s at C=8** (3.16× makespan speedup).

## Evaluation

The 27B/35B capability scores below were measured through NInfer's OpenAI-compatible serving route with thinking
enabled, MTP3, and EvalScope 1.9.0 (0-shot, rule scoring, one sample per problem):

| Model profile | AIME 2025 | AIME 2026 | GPQA-Diamond | ERQA | RealWorldQA |
|---|---:|---:|---:|---:|---:|
| [Qwen3.6-27B groupwise-int](model-cards/Qwen3.6-27B-NInfer/README.md) | 86.67% | 93.33% | 86.87% | — | — |
| [Qwen3.6-27B NVFP4](model-cards/Qwen3.6-27B-nvfp4-NInfer/README.md) | 93.33% | 93.33% | 84.34% | — | — |
| [Qwen3.6-35B-A3B groupwise-int](model-cards/Qwen3.6-35B-A3B-NInfer/README.md) | 90.00% | 90.00% | 85.35% | — | — |
| [Qwen3.8-27B groupwise-int](model-cards/Qwen3.8-27B-NInfer/README.md) | 96.67% | 96.67% | 87.37% | 66.25% | 82.22% |
| [Qwen3.8-27B NVFP4](model-cards/Qwen3.8-27B-nvfp4-NInfer/README.md) | 96.67% | 96.67% | 90.40% | 66.25% | 83.53% |

The Qwen3.6 rows used temperature 0.6 and presence penalty 1.0; the Qwen3.8 rows used temperature
1.0 and presence penalty 0.0. Multimodal evaluation used `--vision` and an 81,920-token context
limit. Text evaluation used 262,144 tokens except Qwen3.8-27B NVFP4, which used 252,928 tokens to
fit the RTX 5090 after weights. Each score is one sample per problem; model cards contain the
correct/total counts and evaluation notes.

[Flash Next](model-cards/Qwen3.8-Flash-Next-NInfer/README.md#evaluation) was evaluated separately on
two Sparks with TP2/EP2, BF16 KV, Vision, MTP3, optimized draft head and EvalScope 1.10.0:

| Benchmark | Accuracy | Correct / scored samples | Repeats per question |
|---|---:|---:|---:|
| GPQA-Diamond | 91.79% | 727 / 792 | 4 |
| AIME 2026 | 97.78% | 88 / 90 | 3 |
| ERQA | 68.00% | 272 / 400 | 1 |
| RealWorldQA | 85.75% | 656 / 765 | 1 |
| MMMU-Pro, standard 10 options | 80.81% | 1,398 / 1,730 | 1 |

These are mean sample accuracies, not pass@k. The card records the generation settings and includes
the truncated/unparsed samples in the totals. Vision scores retain the original campaign's decoder
and scoring behavior.

[Inkling-2-Mini](model-cards/Inkling-2-Mini-NInfer/README.md#evaluation) was evaluated on one RTX
5090 with FP8 full-attention KV, BF16 SWA KV, CUDA Graphs and EvalScope 1.10.0 (0-shot, rule
scoring, one sample per question):

| Benchmark | Metric | Score | Scored / slice | Configuration |
|---|---|---:|---:|---|
| IFBench | Prompt-level strict (loose) | 71.33% (76.00%) | 300 / 300 | DSpark K=7, C=8, 131K ctx, `xhigh` |
| GPQA-Diamond | Accuracy | 87.88% | 174 / 198 | DSpark K=7, C=8, 196K ctx, `high` |
| MMMU-Pro, standard 10 options | Accuracy | 75.66% | 1,309 / 1,730 | Vision + DSpark K=7, C=8, 163K ctx, `high` |
| OpenAI MRCR, 8-needle 262K–524K | Overall MRCR score | 51.52% | 99 / 99 | MTP0, C=1, 589K ctx, `high` |

The [Inkling-2-Mini model card](model-cards/Inkling-2-Mini-NInfer/README.md#evaluation) records
all generation parameters, budgets, and retained context-truncated or unparsed samples.

[Qwen4-35B-A3B](model-cards/Qwen4-35B-A3B-NInfer/README.md#evaluation) was evaluated on one RTX 5090
with FP8 KV, FP32 linear state, Host RAM NF4 PLE, adaptive DFlash2 `K=7` (`--proposal-head full`),
CUDA Graphs, official Qwen4 Thinking sampling (`T=1.0`, `top_p=0.95`, `top_k=20`, default
`reasoning_effort="high"`), and EvalScope 1.10.0 (0-shot, rule scoring):

| Benchmark | Metric | Score | Correct / scored | Repeats | Configuration |
|---|---|---:|---:|---:|---|
| GPQA-Diamond | Mean sample accuracy | 87.12% | 690 / 792 | 4 | DFlash2 K=7, C=16, 262K ctx, 131K budget |
| AIME 2026 | Mean sample accuracy | 94.44% | 85 / 90 | 3 | DFlash2 K=7, C=16, 262K ctx, 131K budget |
| AIME 2025 | Mean sample accuracy | 96.67% | 87 / 90 | 3 | DFlash2 K=7, C=16, 262K ctx, 131K budget |
| MMMU-Pro, standard 10 options | Accuracy | 76.30% | 1,320 / 1,730 | 1 | Vision + DFlash2 K=7, C=24, 163K ctx, 98K budget |
| IFBench | Prompt-level strict (loose) | 45.67% (54.33%) | 137 / 300 | 1 | DFlash2 K=7, C=16, 262K ctx, 131K budget |

All 3,002 scored samples completed with zero failures and zero truncations (1 MMMU-Pro sample was
unparsed and remains in the reported total). See the
[Qwen4-35B-A3B model card](model-cards/Qwen4-35B-A3B-NInfer/README.md#evaluation) for full
provenance and diagnostics.

## Docker

The included Dockerfile builds the RTX 5090 CLI and server. It requires the NVIDIA Container Toolkit
on the host:

```bash
docker build --tag ninfer:local .
docker run --rm --gpus '"device=0"' --publish 8080:8080 \
  --volume "$PWD/models:/models:ro" ninfer:local \
  ninfer-serve /models/qwen3_8_27b_nvfp4.ninfer \
  --host 0.0.0.0 --max-context 8192 --kv-dtype fp8
```

## Documentation

- [Deployment configurations](examples/configs/) and [startup parameters](docs/startup-configuration.md)
- [CLI](docs/cli.md), [HTTP serving](docs/serving.md), and [perplexity](docs/perplexity.md)
- [Monitoring API](docs/serving.md#monitoring-api) and [Dashboard](dashboard/README.md)
- [Weight conversion](docs/weight-conversion.md)
- [Recorded performance](docs/performance.md), [benchmarks](bench/README.md), and [evaluation](eval/README.md)
- [Documentation index](docs/README.md) and [contributing](CONTRIBUTING.md)

## License

NInfer is licensed under the [Apache License 2.0](LICENSE).

The 27B, 35B-A3B, Qwen4-35B-A3B and Inkling-2-Mini artifact sources use Apache-2.0, as recorded in their model cards.
Flash Next combines the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)
source with [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
weights. GLM's source weights use [MIT](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/LICENSE).
Model licenses are separate from NInfer's software license. Vendored dependencies retain their own
license files under `third_party/`.
