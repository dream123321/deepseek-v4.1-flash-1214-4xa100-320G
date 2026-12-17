<div align="center">

# DeepSeek-V4.1-Flash-1214 on 4×A100-80GB (320 GB VRAM)

### High Cache · High Prefill · High Decode Full-Precision Production Solution

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![GPUs](https://img.shields.io/badge/GPU-4%C3%97A100--80GB_(320GB)-76B900.svg)](#5-hardware-requirements--quickstart)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-orange.svg)](#3-real-world-production-benchmarks-215b-tokensday)
[![LMCache](https://img.shields.io/badge/L2_Cache-256_GiB_(0_VRAM)-purple.svg)](#1-three-core-pillars-high-cache--high-prefill--high-decode)

[**简体中文**](README.md) &nbsp;|&nbsp; **English**

</div>

---

Serve **100% unmodified official full-precision `DeepSeek-V4.1-Flash-1214` weights (`510.3 GB`, 40 layers, zero secondary quantization or pruning)** on **just 4 × NVIDIA A100-SXM4-80GB GPUs (`320 GB` total VRAM, NVSwitch `NV12`)** with **1M single-request context, 64-way concurrency, multimodal vision, `/v1/responses` strict JSON Schema structured outputs, and DSpark-5 speculative decoding**.

---

## 1. Three Core Pillars (High Cache · High Prefill · High Decode)

| Pillar | Architecture & Key Mechanisms | Measured Production & Stress-Test Metrics |
|---|---|---|
| **1. High Cache (3-Tier KV Hierarchy)** | **L1 GPU HBM** (`1.10 GB` holding only `176 B/tok` Indexer K + SWA-128) + **L1.5 SharedHostKVPool** (`/dev/shm` holding 4 source layers `[2,8,14,20]` of `80.9%` compressed NVFP4 KV via lock-free UVA direct reads) + **L2 LMCache `256 GiB`** (CPU-only `/dev/shm` 0-VRAM sidecar in `engine_driven` mode, surviving vLLM hot restarts without losing cache) | **`92.2% – 95.2%`** overall prefix cache hit rate under **`2.146 Billion` tokens/day** live production traffic (**`26.8%`** external L2 hit rate on LMCache 256G); **`210,000+ tok/s`** warm prefix throughput; **`2.40 s`** median TTFT even on **`512K–1M`** (avg `646K`) ultra-long sessions |
| **2. High Prefill (Zero-Stall Fast Reading)** | **NVSwitch NV12 lossless BF16 AllGather** (PCIe DMA ring disabled) + **4-GPU Sparse Indexer row sharding** (zero-VRAM `ProcessGroupNCCL` fallback with PyNCCL disabled) + **`interval=8` balanced cadence** (`76.5%` cold-prefill compute budget) + **SRPT/SJF Shortest-Remaining-Prefill-First scheduling** + **`2.85×` sequential weight pre-read** | **`10,694 tok/s`** concurrent pure-cold prefill throughput; under 4 × 211K pure-cold collisions, 4K short-request TTFT drops from **`112.0 s` to `3.32 s`** (52K cold: `101.7 s → 21.4 s`, 105K warm: **`1.42 s`**); `510.3 GB` weight loading cut from **`24m43s` to `6m11s`** |
| **3. High Decode (100% Uniform CUDA Graphs)** | **DSpark-5 speculative decoding** + **strict cohort-uniform FULL CUDA Graphs** (`COHORT_UNIFORM_K=1`, `BATCH_CAP` mixed-step fallback disabled, `/v1/responses` structured-output `k` alignment) + **graph-aware dynamic draft-step cap** (eliminating discarded high-concurrency serial draft steps) + **28-thread NUMA-interleaved Engram CPU offload** | **`470 – 515.8 tok/s`** single-stream peak, **`115 – 212 tok/s`** production median; under **14-way / 24-way × 175.6K context (`4.21M` in-flight tokens, 50% strict `json_schema`)**, aggregate generation jumps from `87 tok/s` to **`600.0 / 820.0 tok/s` (`6.6× – 9.4×` speedup)** |

---

## 2. Credits & Upstream Open-Source Attribution

This repository provides a **4×A100-80GB production patchset and orchestration layer** built directly upon the following open-source projects under the **Apache-2.0 License**:

| Upstream Project | Repository | Base Version / Commit | License | Upstream Core Contributions |
|---|---|---|---|---|
| **canoziia/vllm-sm80** | `https://github.com/canoziia/vllm-sm80` | Engine `e9a12a2` / Patches `b323be8` | Apache-2.0 | **Core SM80 Ampere inference foundation**: A100 specialized MXFP4/NVFP4 decode kernels, 4-source-layer sparse Host-RAM KV offload (`host_kv_offload.py`), Engram CPU offload, DSpark-5 adaptive speculative verification policy, and LMCache `0001..0014` patch series |
| **vLLM** | `https://github.com/vllm-project/vllm` | `v0.34.1` (V1 Engine) | Apache-2.0 | V1 scheduling engine, chunked prefill, automatic prefix caching, OpenAI Chat Completions & Responses API server |
| **LMCache** | `https://github.com/LMCache/LMCache` | `v0.5.5` (`05a013b2`) | Apache-2.0 | Cross-request L2 CPU / `/dev/shm` external KV cache server (running in 0-VRAM `engine_driven` mode with `canoziia/vllm-sm80` patches `0001..0014`) |
| **DeepSeek-V4.1-Flash** | Official DeepSeek-AI Release | `DeepSeek-V4.1-Flash-1214` | DeepSeek Model License | Official unmodified full-precision model weights (40 layers, 1M context, `510.3 GB`; no model weights are distributed in this repository) |

---

## 3. Real-World Production Benchmarks (`2.15B` Tokens/Day)

All measurements below were recorded on a single **4×A100-SXM4-80GB (`NV12`, 32 CPU cores, `1 TiB` System RAM)** node serving live multi-tenant production traffic (**`11,590` completed requests totaling `2.146 Billion` tokens in 24 hours**):

### 3.1 Six Anonymized Production Workload Scenarios

| Production Workload Scenario (Anonymized) | Input Context (Mean / Peak) | Prefix Cache Hit Rate | GPU TTFT (P50 / Mean) | Per-Stream Decode Speed (P10 → P50 → Mean → Peak) | Real-World Experience |
|---|---:|---:|---|---|---|
| **1. Ultra-Long Repo Coding Agents** (`2,359` reqs / `714M` tok/day) | `422K` / `784K` | **98.1%** | **`2.01 s`** / **`2.21 s`** | `87.6` → **`209.9`** → **`212.3`** → `500.0 tok/s` | `400K–780K` codebase sessions respond in ~2 s and stream at `210+ tok/s` |
| **2. Multimodal + `/v1/responses` Tool-Use Agents** (`503` reqs / `251M` tok/hr) | `499K` / `622K` | **97.8%** | **`2.69 s`** / **`3.50 s`** | `57.9` → **`120.7`** → **`150.0`** → `475.8 tok/s` | `500K` vision + high-frequency tool calls with 2–3 s TTFT and `150 tok/s` mean decode |
| **3. Multi-Turn Medium/Long Coding & Reasoning** (`100K–350K` sessions) | `100K–330K` / `580K` | **96.1% – 98.7%** | **`0.87 – 2.16 s`** / `1.9 – 4.2 s` | `56.6` → **`161 – 295`** → **`172 – 344`** → `509.4 tok/s` | 1–2 s first token, `200–350 tok/s` interactive streaming |
| **4. High-Concurrency Mixed API Burst** (**`1,076` reqs/hr** peak) | `72K–173K` / **`899K`** | **72.4% – 83.1%** | **`1.20 – 1.64 s`** / `6.3 – 9.5 s` | `59.3` → **`115 – 151`** → **`152 – 183`** → `441+ tok/s` | Sustains >1,000 reqs/hr bursts with `1.2 s` median TTFT and `150+ tok/s` |
| **5. Zero-Cache Pure-Cold Giant Document Batches** | `72K–104K` / `745K` | **50.1%** | `28.2 – 69.0 s` (pure cold) | `46.1` → **`78.1 – 92.6`** → **`89 – 101`** → `456.8 tok/s` | Heavy cold prefill never starves concurrent decodes; streams at `90+ tok/s` right after |
| **6. Short-Context High-Frequency Q&A** | `< 3.3K` / `7.9K` | — | **`0.18 – 0.30 s`** | `163.5` → **`242.7`** → **`251 – 452 tok/s`** | Sub-300 ms instant response |

### 3.2 Performance by Context-Length Bucket (`4,924` Consecutive Production Requests)

| Input Context Bucket | Requests | Mean Input Length | GPU TTFT (P50 / Mean) | Per-Stream Decode Speed (P10 → P50 → Mean → P90) |
|---|---:|---:|---|---|
| `< 32K` | 855 | `7.1K` | **`1.27 s`** / `3.51 s` | `57.2` → `128.9` → `159.1` → `318.1 tok/s` |
| `32K – 128K` | 2,667 | `79.0K` | **`1.43 s`** / `8.20 s` | `61.5` → `121.8` → `153.6` → `285.0 tok/s` |
| `128K – 256K` | 585 | `181.7K` | **`1.43 s`** / `18.19 s` | `56.5` → `142.9` → `180.5` → `348.0 tok/s` |
| `256K – 512K` | 464 | `405.6K` | **`1.89 s`** / `6.99 s` | `67.6` → `172.5` → `180.4` → `310.7 tok/s` |
| **`512K – 1M`** | **353** | **`646.3K`** | **`2.40 s`** / **`5.27 s`** | **`86.4` → `212.0` → `207.6` → `316.7 tok/s`** |

### 3.3 High-Concurrency Mixed Structured-Output Stress Tests

Measured via `benchmarks/bench_high_prefill_and_decode.py` (`175.6K` tokens per request, 50% `/v1/responses` strict `json_schema` + 50% `/v1/chat/completions`):

| Benchmark Tier | Active In-Flight KV | Success | Aggregate Generation Throughput | Median TTFT | Standard Chat Per-Stream Speed | Strict JSON Schema Per-Stream Speed | Draft Acceptance Rate |
|---|---|---|---|---:|---|---|---:|
| Baseline before uniform-graph patch (12–14 way) | `~2.20M` | 100% | `87.0 – 92.0 tok/s` | `3.1 – 6.5 s` | `9.1 – 16.1 tok/s` | `9.1 – 11.1 tok/s` | `18.5%` (draft 5, verify 2) |
| **Ours: 14-way × 175.6K mixed** | **`2.46M`** | **14 / 14** | **`600.0 tok/s`** | **`2.44 s`** | **`69.4` → P50 `83.6` → `95.8 tok/s`** | **`32.3` → P50 `35.4` → `39.8 tok/s`** | **`59.4%`** (zero wasted drafts) |
| **Ours: 24-way × 175.6K mixed** | **`4.21M`** | **24 / 24** | **`820.0 tok/s`** | **`3.42 s`** | **`47.1` → P50 `57.7` → `64.3 tok/s`** | **`23.8` → P50 `30.8` → `37.3 tok/s`** | **`67.6%`** (zero wasted drafts) |

---

## 4. Architecture & 9-File Patchset Breakdown

```mermaid
flowchart TB
    Req["64 Concurrent Streams (1M Context / Multimodal / Responses JSON Schema)"] --> Sched["vLLM V1 Scheduler (interval=8 + SJF Prefill + Cohort Uniform K + Graph-Aware Draft Cap)"]
    Sched --> GPU["4×A100-SXM4-80GB Pure TP4 (NVSwitch NV12, 80,443 MiB Used / ~594 MiB True ECC Headroom)"]

    subgraph Three_Tier_Memory ["3-Tier KV & Weight Offload Hierarchy (1 TiB Host RAM)"]
        L1["L1 GPU HBM (1.10 GB): Indexer K (176 B/tok) + SWA-128 + 29 Compact FULL CUDA Graphs"]
        L15["L1.5 SharedHostKVPool (/dev/shm): 4 Source Layers [2,8,14,20] 80.9% Compressed KV (288 B NVFP4, 16B UVA Reads)"]
        L2["L2 LMCache v0.5.5 Sidecar (256 GiB /dev/shm): 0 MiB GPU VRAM, engine_driven Cross-Session Reuse"]
        Eng["Engram CPU Offload: ~230 GB Embedding Table in Host RAM (28 Threads + MPOL_INTERLEAVE NUMA)"]
    end

    GPU <--> L1
    GPU <--> L15
    GPU <--> L2
    GPU <--> Eng
```

Our `patches/` directory modifies **only 9 files (`+283 / -32` lines)** on top of `canoziia/vllm-sm80@e9a12a2`, organized into four focused patches:

### Patch `0001`: Zero-VRAM PyNCCL Fallback (`~970 MiB/GPU` Saved) & NV12 Topology Restoration
- **`cuda_communicator.py` (`+80` lines)**: Fitting full-precision `510.3 GB` weights (with Engram offloaded), the multimodal vision tower, and 29 CUDA Graphs onto `4×A100-80GB` leaves razor-thin HBM margins. Setting `VLLM_DISABLE_PYNCCL=1` reclaims **`~970 MiB/GPU`** by skipping a second standalone PyNCCL communicator; this patch implements zero-extra-VRAM `torch.distributed` (`ProcessGroupNCCL`) fallback paths for `all_gatherv` and `reduce_scatterv` (including unequal-split tensor padding/unpadding).
- **`pynccl_wrapper.py` (`+9/-3` lines)**: Treats `ncclCommSuspend` / `ncclCommResume` as optional symbols for CUDA 12.9 + NCCL 2.29.3 compatibility.
- **`all_reduce.py` (`+5` lines) & `row_shard.py` (`-1` line)**: Adds `VLLM_DSV41_AMPERE_PEER_TOPOLOGY=nvlink` override and unlocks 4-GPU Sparse Indexer prefill row sharding when `VLLM_DISABLE_PYNCCL=1`.

### Patch `0002`: Lock-Free UVA Direct Gather (Eliminating Cross-Rank NCCL Deadlocks) & `.cpu()` Hoist
- **`host_kv_offload.py` (`+18` lines)**:
  1. **Eliminates `_ALLGATHER_BASE` NCCL Deadlock**: In `resolve_and_fetch_prefill`, non-row-shard prefill previously called `dist.all_gather_into_tensor` without synchronizing each TP rank's deduplicated Top-512 `unique_rows` count. Whenever 1-ULP BF16 differences caused ranks `0..3` to select slightly different unique row counts (e.g., `399 / 403 / 403 / 408` rows), `ProcessGroupNCCL` deadlocked permanently. We gate that unsynchronized path off by default (`VLLM_DSV41_HOST_KV_PREFILL_ALLGATHER=0`), using lock-free per-rank UVA `hisparse_gather_compact` (~20 μs).
  2. **Batched `.cpu()` Hoist**: Moves `src_bt[num_decodes:r_end].cpu()` outside the multi-prefill loop, eliminating per-request `.item()` GPU→CPU stream synchronizations.

### Patch `0003`: High Prefill (`SJF + interval=8`) & High Decode (Uniform CUDA Graphs + Dynamic Draft Cap)
- **`scheduler.py` (`+141/-18` lines) & `dsv41_fixed_policy.py` (`+16` lines)**:
  1. **Balanced Cold-Read & Decode Protection (`--prefill-schedule-interval 8` + `VLLM_DSV41_PROTECT_DECODE_ALWAYS=1`)**: Prevents uncached 500K prefills from crushing concurrent decode streams down to `8 tok/s`, preserving `76.5%` peak cold-prefill speed while keeping colliding decodes at `68–90+ tok/s`.
  2. **SRPT / SJF Shortest-Remaining-Prefill-First (`VLLM_DSV41_SJF_PREFILL=1` + `WAITING_RESERVE_TOKENS=512`)**: Keeps active decode streams pinned at the head of `self.running` (zero tail preemption) while ordering cold prefills by ascending remaining uncomputed tokens so four 200K+ cold giants never block a 4K–50K request for 100+ seconds.
  3. **100% Cohort-Uniform Compact CUDA Graphs (`VLLM_DSV41_COHORT_UNIFORM_K=1`)**: Prevents `BATCH_CAP` from falling back to mixed `mix_pos` shapes in `dsv41_fixed_policy.py` and aligns `use_structured_output` (`/v1/responses` JSON Schema) requests to the batch's uniform `cohort_k` in `scheduler.py`, curing the 12–16 concurrency cliff where uneven draft lengths dropped batches out of compact CUDA Graphs down to `~10 tok/s`.
  4. **Graph-Aware Dynamic DSpark Draft Cap**: Clamps `num_spec_tokens_to_schedule` via `CapturedGraphIndex.max_k_in_graph(next_conc)` (`1–10` reqs: `k<=5`; `11–16` reqs: `k<=2`; `17–32` reqs: `k<=1`; `33–64` reqs: `k=0`), eliminating 60%–100% wasted serial draft forwards that the target model would never verify.
  5. **LMCache Async KV-Transfer Race Hardening & `recompute` Fallback**: Replaces bare `assert req_id in self.requests` checks in `_update_from_kv_xfer_finished` (`finished_recving` / `finished_sending`) with safe already-freed guards and enables `"kv_load_failure_policy": "recompute"`, eliminating `EngineCore` crashes when an L2 LMCache partial LRU eviction triggers late/duplicate transfer callbacks.

### Patch `0004`: Sequential Safetensors + 4-Rank Cooperative `/dev/shm` Sliding-Window Prefetcher
- **`weight_utils.py` (`+248` lines) & `engram.py` (`+15` lines)**:
  1. Sorts tensors within each Safetensors shard by physical byte offset (`data_offsets[0]`), advises `POSIX_FADV_SEQUENTIAL`, and parallelizes `_stream_copy_engram` across 6 worker threads;
  2. **4-Rank Lock-Free Cooperative `/dev/shm` Sliding-Window Prefetch (`VLLM_DSV41_SHM_SHARD_STAGE=1`)**: Each TP rank streams `1/4` of the checkpoint shards in parallel `16 MiB` sequential chunks from network storage (GPFS/NFS) into `/dev/shm` RAM (cutting network storage traffic by `75%`, capping transient `/dev/shm` use at `~55 GiB`, and unlinking each shard immediately after all 4 ranks finish reading it with zero residual footprint), cutting in-job hot-restart time down to `~4.5–5.5 minutes`.

---

## 5. Hardware Requirements & Quickstart

### 5.1 Recommended Hardware
- **GPUs**: 4 × NVIDIA A100-SXM4-80GB (`320 GB` total HBM; NVSwitch `NV12` full-mesh recommended; leaves `~420–594 MiB` true ECC free HBM out of `81,037 MiB` usable per GPU).
- **System RAM**: **`>= 768 GiB` (`1 TiB` recommended)** with **`/dev/shm >= 400 GiB` (`500 GiB` recommended)**:
  - Engram CPU Offload uses `~230 GiB` System RAM (**important**: do **NOT** set `"use_thp": true` in `--engram-config`, as it breaks the `264 B` `PACKED_HOST` layout and bypasses `MPOL_INTERLEAVE` dual-socket NUMA interleaving);
  - LMCache L2 `/dev/shm` pool uses `256 GiB` (on `512 GiB` RAM servers, lower `LMC_SIZE_GB` to `96` or `128`);
  - `SharedHostKVPool` 4-layer compressed KV uses `~24–48 GiB` `/dev/shm`.
- **CPU**: 32–64 physical cores (`serve_4xa100_l2_256g.sh` auto-tunes `ENGRAM_THREADS=7` or `14`, i.e., 28 or 56 total threads across 4 TP ranks).

### 5.2 Build & Apply Patches

```bash
# 0. Clone this repository
git clone https://github.com/dream123321/deepseek-v4.1-flash-1214-4xa100-320G.git
cd deepseek-v4.1-flash-1214-4xa100-320G

# 1. Clone upstream canoziia/vllm-sm80 & LMCache v0.5.5 and apply our 4xA100 patchset
bash scripts/build_with_patches.sh

# 2. Install in a CUDA 12.9 + Python 3.12 + PyTorch environment
pip install --no-build-isolation -e ./build_workspace/vllm-src

# (After applying canoziia/vllm-sm80's patches/lmcache/0001..0014 to build_workspace/lmcache-src)
pip install --no-build-isolation -e ./build_workspace/lmcache-src
```

### 5.3 Launch Production Server (`256 GiB` 0-VRAM LMCache + Cache-Preserving Self-Healing)

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214 \
GPUS=0,1,2,3 \
PORT=8000 \
LMC_SIZE_GB=256 \
bash scripts/serve_4xa100_l2_256g.sh
```

### 5.4 Run High-Concurrency Mixed Benchmark

```bash
python3 benchmarks/bench_high_prefill_and_decode.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model deepseek-v4.1-flash-1214
```

---

## 6. Repository Layout

```text
deepseek-v4.1-flash-1214-4xa100-320G/
├── README.md                                                          # Chinese documentation (default landing page)
├── README_EN.md                                                       # English documentation (1-click switchable)
├── LICENSE                                                            # Apache-2.0 License
├── NOTICE                                                             # Upstream open-source credits & attribution
├── patches/
│   ├── vllm-sm80-all-in-one.patch                                     # Complete 9-file patch against canoziia/vllm-sm80@e9a12a2
│   ├── 0001-sm80-zero-vram-pynccl-fallback-and-nvlink-topo.patch      # ~970 MiB/GPU zero-VRAM comm fallback + NV12 topology
│   ├── 0002-host-kv-offload-uva-deadlock-fix-and-cpu-hoist.patch      # Lock-free UVA gather (NCCL deadlock fix) + .cpu() hoist
│   ├── 0003-high-prefill-sjf-and-high-decode-uniform-cudagraph.patch  # SJF prefill + uniform CUDA Graphs & dynamic draft cap
│   └── 0004-fast-sequential-safetensors-and-parallel-engram-load.patch# 2.85x sequential Safetensors & parallel Engram loader
├── scripts/
│   ├── build_with_patches.sh                                          # Upstream checkout & patch application script
│   └── serve_4xa100_l2_256g.sh                                        # 4×A100 + 256G LMCache + cache-preserving self-healing launcher
└── benchmarks/
    └── bench_high_prefill_and_decode.py                               # 14/24-way long-context + strict JSON Schema stress test
```
