# Daily NInfer build

[The Linux x86-64 release binary](https://github.com/qzshch/ninfer-kvmem/releases/tag/ninfer-daily-20261201)
uses source commit
[`59e55290`](https://github.com/qzshch/ninfer-kvmem/tree/59e55290184290686e9b33d8e8e6528e0bd65bf2).
The [backend manifest](https://github.com/qzshch/ninfer-kvmem/blob/59e55290184290686e9b33d8e8e6528e0bd65bf2/backends/versions.json)
pins NInfer and the KVMem integration patch. The release executable was rebuilt from that
source with public build paths. The version string includes
`dirty` because the build applies this patch over the pinned NInfer checkout.

## Requirements

- Linux x86-64 or WSL2 with an NVIDIA driver and CUDA 13 runtime and cuBLAS.
  This build targets NVIDIA Blackwell SM 120a and uses CUDA 13.2.86.
- System libcurl and FFmpeg libraries with SONAMEs
  `libavformat.so.60`, `libavcodec.so.60`, `libavutil.so.58` and `libswscale.so.7`.
  These are available on Ubuntu 24.04. System and CUDA libraries are installed separately.
- A compatible NInfer v3 Qwen 27B NVFP4 model artifact containing MTP and Vision components.
- RAM for the model loader and a 28 GiB KVMem host quota. Use a writable spill directory
  on a filesystem with room for a 128 GiB cache quota.

Verify and extract the archive with `sha256sum -c SHA256SUMS` and
`tar --zstd -xf ninfer-serve-daily-20261201-linux-x86_64.tar.zst`.

## Launch

Set `NINFER_MODEL` to the model artifact and `KVMEM_SPILL_DIR` to a cache directory
on the target volume. This standalone example binds to localhost.

```bash
mkdir -p "$KVMEM_SPILL_DIR"
env CUDA_MODULE_LOADING=LAZY NINFER_WEIGHT_READ_THREADS=2 \
  NINFER_EXPERIMENT_VLLM_PD=1 NINFER_EXPERIMENT_JOINT_GRAPH=1 \
  NINFER_EXPERIMENT_JOINT_GRAPH_CHECK=0 NINFER_EXPERIMENT_JOINT_MLP=1 \
  NINFER_EXPERIMENT_JOINT_ATTN_INPUT=1 NINFER_EXPERIMENT_DECODE_QUANTA=auto \
  NINFER_EXPERIMENT_TOKEN_BUDGET=256 NINFER_EXPERIMENT_TIGHT_RESERVATION=1 \
  NINFER_EXPERIMENT_VERIFY_REWRITE_RESTORE=0 NINFER_EXPERIMENT_REWRITE_SCRATCH_REUSE=2 \
  NINFER_EXPERIMENT_CHECKPOINT_POOL=2 NINFER_EXPERIMENT_MTP_JOINT_COST_FILTER=0 \
  NINFER_EXPERIMENT_MTP_COST_TRACE=0 NINFER_EXPERIMENT_JOINT_NATIVE_PRECISION=0 \
  NINFER_GDN_TWO_STAGE=0 \
  ./ninfer-serve "$NINFER_MODEL" --host 127.0.0.1 --port 18080 --model-id qwen-27b \
  --max-context 262144 --max-concurrency 3 --kv-dtype int8 --prefill-chunk 256 \
  --default-max-tokens 16384 --default-thinking-budget 8192 \
  --kvmem --kvmem-budget 32768 --kvmem-gen-reserve 16384 \
  --kvmem-host-mib 28672 --kvmem-sink-tokens 12288 --kvmem-recent-tokens 1024 \
  --kvmem-sessions 12 --kvmem-lrfu --kvmem-lrfu-lambda 0.5 \
  --kvmem-lrfu-top-frac 0.9 --kvmem-score-agg max \
  --kvmem-disk-mib 131072 --kvmem-disk-path "$KVMEM_SPILL_DIR" \
  --spec mtp --draft-tokens 4 --adaptive-mtp \
  --ngram-draft-tokens 15 --ngram-min-match 12 \
  --vision --vision-residency resident --vision-max-merged 1024 \
  --device-profile off --device 0 --pending-timeout-ms 1800000
```

The OpenAI-compatible API is available at `http://127.0.0.1:18080/v1`.
The three lanes each admit up to 262,144 logical tokens within the model limit.
The KVMem session setting allows the server to retain up to twelve session
histories subject to the configured cache quotas. The GPU working window
uses a 32K retrieval budget and a 16K generation reserve.

## Validation scope

A bounded synthetic activation smoke on the original daily build passed a tool schema check
and observed actual native P+D execution with joint CUDA Graph captures under
the three-lane configuration. That check covers the serving path. It leaves
Vision quality and broad numerical and throughput qualification open.

The rebuilt release executable passed a synthetic GPU smoke check on RTX 5090 D
under WSL2. The server returned the expected text, emitted one strict-schema
tool call with an integer argument, and correctly identified the color of a
generated test image with resident GPU Vision enabled. Three simultaneous
submissions of 9,634 to 10,918 input tokens returned their expected answers.
The engine queued the requests on one execution lane. A repeated request
returned the expected answer and reported 9 cached tokens. Nsight Systems
2026.5.1 captured CUDA kernels and copies. This run covers basic serving
behavior. Multi-lane execution, near-256K quality and disk-tier performance
require separate qualification.

## Known limitation

This source snapshot can exit during concurrent serving if a resumed KVMem
window no longer matches its request boundary. The
[window-resume fix branch](https://github.com/qzshch/ninfer-kvmem/tree/fix/kvmem-resume-wider-prefill)
tracks a separate change.
