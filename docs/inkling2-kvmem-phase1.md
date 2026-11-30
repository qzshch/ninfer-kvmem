# Inkling 2 Mini + KVMem, phase 1

This preview adds Inkling 2 Mini to the NInfer backend with bounded GPU KV, Legacy
KVMem recall, host KV storage, disk spill, and dSpark K7. The implementation is
pinned and hash-checked in [backends/versions.json](../backends/versions.json).

- The Inkling2Core integration maps logical positions to physical KV pages, keeps
  generated history, and restores selected pages from host or disk.
- The native v3 artifact loader binds supported NVFP4 and MXFP8 model tensors.
  MXFP8 attention KV and the native BF16 dSpark projections are enabled for Inkling 2.
- Long requests are scheduled by time since their last Prefill step so concurrent
  lanes can all make progress. The existing stalled-request watchdog stays active.
  Request timings expose the number of prompt tokens actually computed.
- The stack includes the prerequisite fix that restores KVMem's working window
  before checking append capacity.

## Linux x86-64 recipe

The prebuilt server targets Blackwell SM 120a and links dynamically against the
CUDA 13 runtime and cuBLAS, plus libcurl and zlib. Install a compatible NVIDIA
driver and make the required libraries visible to the dynamic linker. Set
`INKLING_MODEL` to an Inkling 2 Mini native v3 artifact with dSpark tensors and
`KVMEM_SPILL_DIR` to a writable directory on a volume with at least 32 GiB
available for spill. Model weights are distributed separately.

```bash
mkdir -p "$KVMEM_SPILL_DIR"
./ninfer-serve "$INKLING_MODEL" \
  --model-id inkling-2-mini --host 127.0.0.1 --port 8080 \
  --max-context 524288 --max-concurrency 3 --prefill-chunk 1024 \
  --kv-dtype mxfp8 --kvmem --kvmem-recall-strategy legacy \
  --kvmem-budget 4096 --kvmem-gen-reserve 2048 \
  --kvmem-sink-tokens 64 --kvmem-recent-tokens 128 \
  --kvmem-host-mib 28672 --kvmem-disk-mib 32768 \
  --kvmem-disk-path "$KVMEM_SPILL_DIR" \
  --spec dspark --draft-tokens 7 --device-profile off --device 0 \
  --default-max-tokens 16384 --default-thinking-budget 2048
```

The run below set `--kvmem-host-mib 32` to force spill. The 28 GiB recipe
above therefore has no throughput claim from that run. The configured
Prefill chunk was 1,024 tokens and the executor used 2,048-token chunks
in the recorded run. For the single-lane controls, use
`--max-concurrency 1 --spec none` and omit `--draft-tokens`.

## Validation

Tests used synthetic prompts on an RTX 5090 D, Ubuntu 24.04 under WSL2 and
CUDA 13.2. The model used a native v3 NVFP4/MXFP8 artifact and MXFP8 KV. Each
512 Ki-token lane was fed 524,032 tokens, leaving room for generation. These
are engineering observations from one test configuration.

| Check | Result |
| --- | --- |
| CPU regression tests | `ninfer_inkling2_kvmem_history_test` and `ninfer_inkling2_native_artifact_test` passed on the final source build |
| Single-lane baseline, 524,032 input tokens | Prefill and Decode completed, with 437.14 s Prefill (~1,199 tokens/s). The expected phrase appeared in reasoning. The final response body was empty. |
| Forced disk spill, 14,336 input tokens | 51 disk hits, 55,148,544 bytes read, 201,129,984 bytes written, zero disk errors. The expected key appeared in reasoning in both the long request and short control. |
| Three concurrent lanes, dSpark K7 | All lanes completed Prefill and Decode (~1,410 aggregate Prefill tokens/s by engine timing). Prefill took 1,108.7–1,114.6 s per lane. dSpark accepted 381 of 1,331 proposals (28.6%). |
| Three-lane disk spill | 28,590 disk hits, 30,915,624,960 bytes read and 26,503,741,440 bytes written, with zero disk errors. Sampled total GPU memory peaked at 25,141 MiB. |
| Short greedy Decode, dSpark off and K7 | Generated token IDs matched exactly for the test prompt. |
| Long-answer quality | All three concurrent requests reached the test's 192-token generation cap with empty final response bodies. Two included the expected identifier in reasoning. |

The single-lane and cold-spill numbers came from an earlier phase 1 build.
The three-lane numbers came from the final source build after the scheduling
fix. The prior three-lane run timed out on two lanes after 120 seconds without
progress. Nsight Systems sampled CUDA kernels and memory copies during
Prefill and the transition to Decode. Spill counters are measured at the
KVMem file layer and can include OS page-cache reads. Interactive tool calling
and long-answer quality are open validation items.

## Reproduce the synthetic requests

The [test driver](../tests/inkling2_phase1_replay.py) uses only the Python
standard library and the local server. Restart the test server with a fresh
spill directory between independent runs where cold results matter. Use an
isolated test instance and expect the three-lane run to take several minutes.

```bash
python3 tests/inkling2_phase1_replay.py smoke smoke.json
python3 tests/inkling2_phase1_replay.py cold cold.json
python3 tests/inkling2_phase1_replay.py single single.json
python3 tests/inkling2_phase1_replay.py draft draft-short.json --length 1024
python3 tests/inkling2_phase1_replay.py triple triple.json
```

Use the single-lane configuration for `cold` and `single`. Compare the
`smoke` raw token IDs against `draft` on the three-lane K7 configuration.
The driver records request timings, slot activity and disk counters. The
reported results use the engine's Prefill duration. Under concurrency,
individual Decode timings include work overlapping other lanes.

To prepare the pinned source, run `python3 scripts/prepare-backends.py --backend ninfer`.
For build options see [NInfer's source documentation](../backends/ninfer/README.md).
