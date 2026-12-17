<div align="center">

# DeepSeek-V4.1-Flash-1214 on 4×A100-80GB (320 GB VRAM)

### 高缓存 · 高 Prefill · 高 Decode 全精度生产部署方案

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![GPUs](https://img.shields.io/badge/GPU-4%C3%97A100--80GB_(320GB)-76B900.svg)](#五硬件要求与快速部署指南)
[![Context](https://img.shields.io/badge/Context-1M_Tokens-orange.svg)](#三真实生产典型场景实测速度单日-2146-亿-token-匿名实录)
[![LMCache](https://img.shields.io/badge/L2_Cache-256_GiB_(0_VRAM)-purple.svg)](#一三大核心能力总览高缓存--高-prefill--高-decode)

**简体中文** &nbsp;|&nbsp; [**English**](README_EN.md)

</div>

---

在 **仅 4 张 NVIDIA A100-SXM4-80GB（合计 320 GB 显存，NVSwitch NV12）** 上，以 **100% 官方原版全精度权重（`DeepSeek-V4.1-Flash-1214`，510.3 GB，无任何二次量化或裁剪）** 稳定运行 **单路 1M 上下文、64 路并发、多模态视觉 + `/v1/responses` 结构化输出 + DSpark-5 投机解码** 的高吞吐推理方案。

---

## 一、三大核心能力总览（高缓存 · 高 Prefill · 高 Decode）

| 维度 | 核心架构与关键技术 | 实测生产与压测指标 |
|---|---|---|
| **1. 高缓存（3-Tier KV 存储）** | **L1 GPU HBM**（1.10 GB 仅驻留 176 B/tok Indexer K + SWA-128）+ **L1.5 SharedHostKVPool**（`/dev/shm` 驻留 4 源层 80.9% NVFP4 压缩 KV，UVA 无锁直读）+ **L2 LMCache 256 GiB**（纯 CPU `/dev/shm` 0-VRAM Sidecar，`engine_driven` 跨会话共享，进程热重启缓存不丢） | 真实生产单日 **21.46 亿 token** 流量下总前缀命中率 **`92.2% ~ 95.2%`**（其中 LMCache 256G 外部命中率达 **`26.8%`**）；热前缀吞吐 **`210,000+ tok/s`**；`512K–1M`（均长 64.6 万）超长会话首字中位数仅 **`2.40 秒`** |
| **2. 高 Prefill（防堵车高速阅读）** | **NVSwitch NV12 无损 BF16 AllGather**（关闭 PCIe DMA 环）+ **Sparse Indexer 4 卡行切分**（关闭 PyNCCL 后走零显存 `ProcessGroupNCCL` 回退）+ **`interval=8` 黄金配比**（76.5% 冷读算力）+ **SRPT/SJF 短剩优先冷阅读调度** + **顺序预读 `2.85×` 极速权重加载** | 并发纯冷 Prefill 吞吐突破 **`10,694 tok/s`**；4 路 × 21.1 万纯冷巨文撞车时，4K 短请求首字从 **`112.0s` 降至 `3.32s`**（52K 冷文 `101.7s → 21.4s`，105K 热文 **`1.42s`**）；510 GB 权重加载从 **`24m43s` 缩至 `6m11s`** |
| **3. 高 Decode（全图化零浪费吐字）** | **DSpark-5 投机解码** + **严格同批次均匀步长 FULL CUDA Graph**（`COHORT_UNIFORM_K=1` + 屏蔽 `BATCH_CAP` 混合回退 + `/v1/responses` 结构化输出步长对齐）+ **图感知动态草稿步数硬封顶**（彻底消灭高并发作废串行草稿步）+ **28 核 NUMA 交错 Engram CPU Offload** | 单路峰值 **`470 ~ 515.8 tok/s`**，日常生产中位数 **`115 ~ 212 tok/s`**；**14 路 / 24 路 × 17.6 万上下文（总在途 421 万，50% 严格 `json_schema`）** 混合压测总吐字从优化前 `87 tok/s` 暴涨至 **`600.0 / 820.0 tok/s`（提速 `6.6× ~ 9.4×`）** |

---

## 二、上游开源项目致谢与版权声明（Credits & Attribution）

本仓库为构建在上述优秀开源项目之上的 **4×A100-80GB 深度调优补丁集与生产编排方案**，严格遵循 **Apache-2.0 License** 并向以下上游项目致谢：

| 上游项目 | 仓库地址 | 基准版本 / 提交 | 协议 | 上游核心贡献 |
|---|---|---|---|---|
| **canoziia/vllm-sm80** | `https://github.com/canoziia/vllm-sm80` | 引擎 `e9a12a2` / 补丁集 `b323be8` | Apache-2.0 | **核心 SM80 Ampere 推理底座**：实现 A100 专用 MXFP4/NVFP4 Decode 算子、4 源层稀疏 Host-RAM KV 卸载（`host_kv_offload.py`）、Engram CPU Offload、DSpark-5 历史自适应策略及 LMCache `0001..0014` 补丁集 |
| **vLLM** | `https://github.com/vllm-project/vllm` | `v0.34.1` (V1 Engine) | Apache-2.0 | 核心 V1 调度引擎、分块预填充、前缀缓存、OpenAI Chat & Responses API 服务框架 |
| **LMCache** | `https://github.com/LMCache/LMCache` | `v0.5.5` (`05a013b2`) | Apache-2.0 | 跨请求 L2 CPU/共享内存外部 KV 缓存服务（配合 `canoziia/vllm-sm80` `0001..0014` 补丁运行 `engine_driven` 0-VRAM 模式） |
| **DeepSeek-V4.1-Flash** | DeepSeek-AI 官方发布 | `DeepSeek-V4.1-Flash-1214` | DeepSeek Model License | 官方原始全精度模型权重（40 层，1M 上下文，510.3 GB；本仓库不包含任何权重文件） |

---

## 三、真实生产典型场景实测速度（单日 21.46 亿 Token 匿名实录）

以下数据来自单台 **4×A100-SXM4-80GB (NV12, 32 CPU 核, 1 TiB RAM)** 节点在真实多用户生产负载（单日完成 **`11,590` 次请求、累计 `21.46 亿` token**）下的实测统计：

### 1. 六大真实业务场景表现

| 真实业务场景（匿名画像） | 典型输入规模 (均值 / 峰值) | 前缀缓存命中率 | GPU 首字延迟 TTFT (P50 / 均值) | 单路吐字速度 (P10 → P50 → 均值 → 峰值) | 场景体感总结 |
|---|---:|---:|---|---|---|
| **1. 超长代码库 Agent 持续迭代**（单日 2,359 单 / 7.14 亿 token） | 42.2 万 / 78.4 万 | **98.1%** | **`2.01 s`** / **`2.21 s`** | 87.6 → **`209.9`** → **`212.3`** → `500.0 tok/s` | 40万~78万巨型代码仓库 2 秒出首字、210+ tok/s 高速刷屏 |
| **2. 多模态 + `/v1/responses` 工具调用 Agent**（单小时 503 单 / 2.51 亿 token） | 49.9 万 / 62.2 万 | **97.8%** | **`2.69 s`** / **`3.50 s`** | 57.9 → **`120.7`** → **`150.0`** → `475.8 tok/s` | 50 万图文混合 + 高频函数调用，2~3 秒出字、百五十字/秒 |
| **3. 日常中长上下文编程与推理**（10万~35万多轮对话） | 10 万 ~ 33 万 / 58.0 万 | **96.1% ~ 98.7%** | **`0.87 ~ 2.16 s`** / `1.9 ~ 4.2 s` | 56.6 → **`161 ~ 295`** → **`172 ~ 344`** → `509.4 tok/s` | 1~2 秒出字，200~350 tok/s 丝滑交互 |
| **4. 高并发混合聚合流量**（单小时峰值 **1,076 单**） | 7.2 万 ~ 17.3 万 / **89.9 万** | **72.4% ~ 83.1%** | **`1.20 ~ 1.64 s`** / `6.3 ~ 9.5 s` | 59.3 → **`115 ~ 151`** → **`152 ~ 183`** → `441+ tok/s` | 千单/小时洪峰下依然 1.2s 中位首字、150+ tok/s |
| **5. 全新零缓存纯冷巨文批量冲击** | 7.2 万 ~ 10.4 万 / 74.5 万 | **50.1%** | `28.2 ~ 69.0 s`（纯冷计算） | 46.1 → **`78.1 ~ 92.6`** → **`89 ~ 101`** → `456.8 tok/s` | 冷读期不拖垮同机其他解码流，读完后即刻 90+ tok/s 输出 |
| **6. 短文本高频问答** | `< 3.3K` / `7.9K` | — | **`0.18 ~ 0.30 s`** | 163.5 → **`242.7`** → **`251 ~ 452 tok/s`** | 0.2 秒瞬回 |

### 2. 按上下文长度分档实测（连续 4,924 条生产请求）

| 输入上下文区间 | 请求数 | 区间均长 | GPU 首字 TTFT (P50 / 均值) | 单路吐字速度 (P10 → P50 → 算术均值 → P90) |
|---|---:|---:|---|---|
| `< 32K` | 855 | 7.1K | **`1.27 s`** / `3.51 s` | 57.2 → `128.9` → `159.1` → `318.1 tok/s` |
| `32K – 128K` | 2,667 | 79.0K | **`1.43 s`** / `8.20 s` | 61.5 → `121.8` → `153.6` → `285.0 tok/s` |
| `128K – 256K` | 585 | 181.7K | **`1.43 s`** / `18.19 s` | 56.5 → `142.9` → `180.5` → `348.0 tok/s` |
| `256K – 512K` | 464 | 405.6K | **`1.89 s`** / `6.99 s` | 67.6 → `172.5` → `180.4` → `310.7 tok/s` |
| **`512K – 1M`** | **353** | **646.3K** | **`2.40 s`** / **`5.27 s`** | **86.4 → `212.0` → `207.6` → `316.7 tok/s`** |

### 3. 极限混合并发压测（复刻结构化输出 + 长上下文并发撞车）

使用 `benchmarks/bench_high_prefill_and_decode.py`（每路 `17.56 万` token，50% `/v1/responses` 严格 `json_schema` + 50% `/v1/chat/completions`）：

| 压测档位 | 活跃总上下文 | 成功率 | 集群总吐字吞吐 | 首字 TTFT 中位数 | 普通 Chat 单路速度 | 严格 JSON Schema 单路速度 | 草稿有效接受率 |
|---|---|---|---|---:|---|---|---:|
| 优化前基线（12–14 路混合） | ~220 万 | 100% | `87.0 ~ 92.0 tok/s` | `3.1 ~ 6.5 s` | `9.1 ~ 16.1 tok/s` | `9.1 ~ 11.1 tok/s` | `18.5%` (草拟 5 验 2) |
| **本方案：14 路 × 17.6 万混合** | **246 万** | **14 / 14** | **`600.0 tok/s`** | **`2.44 s`** | **69.4 → 中位 `83.6` → `95.8 tok/s`** | **32.3 → 中位 `35.4` → `39.8 tok/s`** | **`59.4%`** (零废步) |
| **本方案：24 路 × 17.6 万混合** | **421 万** | **24 / 24** | **`820.0 tok/s`** | **`3.42 s`** | **47.1 → 中位 `57.7` → `64.3 tok/s`** | **23.8 → 中位 `30.8` → `37.3 tok/s`** | **`67.6%`** (零废步) |

---

## 四、技术架构与 9 项核心源码补丁详解

```mermaid
flowchart TB
    Req["64 路并发请求 (1M Context / Multimodal / Responses JSON Schema)"] --> Sched["vLLM V1 调度器 (interval=8 + SJF 短剩优先 + 同批均匀 K + 动态草稿硬封顶)"]
    Sched --> GPU["4×A100-SXM4-80GB Pure TP4 (NVSwitch NV12, 80,443 MiB 占用 / ~594 MiB ECC 安全垫)"]

    subgraph Three_Tier_Memory ["三级 KV 与权重卸载体系 (利用 1 TiB 主机内存)"]
        L1["L1 GPU HBM (1.10 GB): Indexer K (176 B/tok) + SWA-128 + 29 张紧凑 FULL CUDA Graph"]
        L15["L1.5 SharedHostKVPool (/dev/shm): 4 源层 [2,8,14,20] 80.9% 压缩 KV (288 B NVFP4, UVA 16B 直读)"]
        L2["L2 LMCache v0.5.5 Sidecar (256 GiB /dev/shm): 0 MiB 显存占用, engine_driven 跨请求高速复用"]
        Eng["Engram CPU Offload: ~230 GB 词元表常驻主机内存 (28 线程并行 + MPOL_INTERLEAVE NUMA 交错)"]
    end

    GPU <--> L1
    GPU <--> L15
    GPU <--> L2
    GPU <--> Eng
```

本仓库 `patches/` 目录基于 `canoziia/vllm-sm80@e9a12a2` 仅修改 **9 个文件（`+283 / -32` 行）**，分为四大补丁模块：

### 补丁 `0001`：4×A100 零显存冗余通信回退与 NV12 拓扑恢复
- **`cuda_communicator.py` (`+80` 行)**：在 `4×A100-80GB` 上装下全精度权重 + 多模态编码器 + CUDA Graph，显存极其寸土寸金。开启 `VLLM_DISABLE_PYNCCL=1` 可直接省回 **~970 MiB/GPU** 独立 PyNCCL 通信器显存；本补丁为 `all_gatherv` 与 `reduce_scatterv` 补齐了复用 PyTorch 原生 `ProcessGroupNCCL` 的零额外显存回退路径（支持不等长张量自动 padding 拆装）。
- **`pynccl_wrapper.py` (`+9/-3` 行)**：将 `ncclCommSuspend` / `ncclCommResume` 设为可选符号，兼容 CUDA 12.9 + NCCL 2.29.3。
- **`all_reduce.py` (`+5` 行) & `row_shard.py` (`-1` 行)**：新增 `VLLM_DSV41_AMPERE_PEER_TOPOLOGY=nvlink` 拓扑显式声明，并在关闭 PyNCCL 时解禁 Sparse Indexer 4 卡 Prefill 行切分。

### 补丁 `0002`：Host KV 卸载无锁 UVA 直读（根治跨卡 NCCL 死锁）与流同步消除
- **`host_kv_offload.py` (`+18` 行)**：
  1. **根治生产级 `_ALLGATHER_BASE` 死锁**：原 `resolve_and_fetch_prefill` 在非行切分 Prefill 时未跨卡同步各卡稀疏 Top-512 去重后的 `unique_rows` 长度就调用 `dist.all_gather_into_tensor`；当 1-ULP BF16 舍入差异使 4 卡 `unique_rows` 相差几行时，直接导致 NCCL 永久死锁（甚至长度碰巧相同时引发静默 KV 行错位）。补丁默认关闭该无同步 `all_gather`（`VLLM_DSV41_HOST_KV_PREFILL_ALLGATHER=0`），改走各卡精确无锁的 UVA `hisparse_gather_compact`（单次 ~20 μs）。
  2. **批量 `.cpu()` 提升**：把多 Prefill 循环内的 `src_bt[r, last_page].item()` 改为循环外一次性 `src_bt[num_decodes:r_end].cpu()`，消除 GPU→CPU 逐请求流同步卡顿。

### 补丁 `0003`：高 Prefill（SJF + `interval=8`）与高 Decode（均匀 CUDA Graph + 动态草稿截断）
- **`scheduler.py` (`+141/-18` 行) & `dsv41_fixed_policy.py` (`+16` 行)**：
  1. **冷读与吐字兼顾（`--prefill-schedule-interval 8` + `VLLM_DSV41_PROTECT_DECODE_ALWAYS=1`）**：克服默认 `interval=1` 下 50 万冷文把在线吐字卡成 `8 tok/s` 的问题，在保留 76.5% 峰值冷读算力的同时让撞车期吐字稳在 `68~90+ tok/s`。
  2. **SRPT / SJF 短剩优先冷阅读（`VLLM_DSV41_SJF_PREFILL=1` + `WAITING_RESERVE_TOKENS=512`）**：优先保证活跃解码流在队列头部（绝不触发尾部抢占），再将冷 Prefill 按“剩余未算 token 数”升序排列，彻底解决 4 条 200K+ 冷巨文把后续 4K~50K 请求堵死 100 秒的问题。
  3. **100% 均匀步长紧凑 CUDA Graph（`VLLM_DSV41_COHORT_UNIFORM_K=1`）**：在 `dsv41_fixed_policy.py` 中禁止 `BATCH_CAP` 回退到混合步长 `mix_pos`，并在 `scheduler.py` 中把 `/v1/responses` 结构化输出请求（`use_structured_output`）同步对齐到同批次统一 `cohort_k`，杜绝 12–16 路并发掉入 48/64 槽位混合图或 Python Eager 导致吐字跌回 `~10 tok/s`。
  4. **图感知动态草稿步数硬封顶**：按 `CapturedGraphIndex.max_k_in_graph(next_conc)` 动态封顶 DSpark 草稿步数（`1–10` 路 `k<=5`；`11–16` 路 `k<=2`；`17–32` 路 `k<=1`；`33–64` 路 `k=0`），砍掉高并发下 60%–100% 根本不会被主模型验证的 60 万上下文串行草稿前向。
  5. **LMCache 异步回调防崩溃 + 驱逐自动重算（`"kv_load_failure_policy": "recompute"`）**：在 `_update_from_kv_xfer_finished` 中将 `finished_recving` / `finished_sending` 的裸 `assert req_id in self.requests` 改为安全跳过已释放请求，并开启 `recompute` 策略，彻底根治 L2 缓存高负载局部 LRU 驱逐时迟到异步回调触发 `AssertionError` 导致 `EngineCore` 退出的上游竞态 Bug。

### 补丁 `0004`：极速顺序权重加载 + 4 卡协同 `/dev/shm` 滑动窗口预取
- **`weight_utils.py` (`+248` 行) & `engram.py` (`+15` 行)**：
  1. 按 Safetensors Header 中 `data_offsets[0]` 物理文件偏移升序读取并标记 `POSIX_FADV_SEQUENTIAL` 顺序预读，同时开启 6 线程并行 `_stream_copy_engram`；
  2. **4 卡无锁协同 `/dev/shm` 滑动窗口预取（`VLLM_DSV41_SHM_SHARD_STAGE=1`）**：4 个 TP 进程分工并行以 `16 MiB` 连续块将共享网络盘（GPFS/NFS）上的权重分片预读进 `/dev/shm` 内存池（GPFS 网络读取量直接砍掉 75%，峰值仅暂借 `~55 GiB` `/dev/shm` 且每读完一个分片立即自动释放、加载结束零残留），配合节点本地 SSD Python 环境镜像，将保缓存原地热重启总耗时从 `~14m50s` 进一步压缩至 `~4.5–5.5 分钟`。

---

## 五、硬件要求与快速部署指南

### 1. 推荐硬件配置
- **GPU**：4 × NVIDIA A100-SXM4-80GB（推荐 NVSwitch `NV12` 全互联；开启 ECC 后实际可用显存 `81,037 MiB`，本方案满载预留 `~420–594 MiB` 安全余量）
- **主机内存（System RAM）**：建议 **`>= 768 GiB`（推荐 `1 TiB`）**，其中 `/dev/shm` 挂载空间 **`>= 400 GiB`（推荐 `500 GiB`）**：
  - Engram CPU Offload 约占 `~230 GiB` RAM（注意：**切勿**在 `--engram-config` 中开启 `"use_thp": true`，否则会破坏 `264 B` `PACKED_HOST` 紧凑布局并绕过 `MPOL_INTERLEAVE` 双路 NUMA 内存交错）；
  - LMCache L2 共享内存池占 `256 GiB` `/dev/shm`（若机器内存为 `512 GiB`，可将 `LMC_SIZE_GB` 调为 `96` 或 `128`）；
  - `SharedHostKVPool` 4 源层压缩 KV 占约 `24 ~ 48 GiB` `/dev/shm`。
- **CPU**：32 ~ 64 物理核（脚本自动按核数分配 `ENGRAM_THREADS=7` 或 `14`，即 4 进程合占 28 或 56 线程）。

### 2. 编译安装（应用补丁）

```bash
# 0. 克隆本仓库
git clone https://github.com/dream123321/deepseek-v4.1-flash-1214-4xa100-320G.git
cd deepseek-v4.1-flash-1214-4xa100-320G

# 1. 克隆上游 canoziia/vllm-sm80 与 LMCache v0.5.5 并打上本仓库补丁
bash scripts/build_with_patches.sh

# 2. 在 CUDA 12.9 + Python 3.12 + PyTorch 环境中安装
pip install --no-build-isolation -e ./build_workspace/vllm-src

# (对 build_workspace/lmcache-src 应用 canoziia/vllm-sm80 的 patches/lmcache/0001..0014 后编译安装)
pip install --no-build-isolation -e ./build_workspace/lmcache-src
```

### 3. 一键启动服务（含 256 GiB 0-VRAM LMCache + 保缓存原地热自愈）

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214 \
GPUS=0,1,2,3 \
PORT=8000 \
LMC_SIZE_GB=256 \
bash scripts/serve_4xa100_l2_256g.sh
```

### 4. 运行高并发混合压测验证

```bash
python3 benchmarks/bench_high_prefill_and_decode.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model deepseek-v4.1-flash-1214
```

---

## 六、仓库目录结构

```text
deepseek-v4.1-flash-1214-4xa100-320G/
├── README.md                                                          # 中文版完整架构、实测基准与部署指南
├── README_EN.md                                                       # 英文版完整文档（顶部一键切换）
├── LICENSE                                                            # Apache-2.0 开源协议
├── NOTICE                                                             # 上游开源项目版权与致谢声明
├── patches/
│   ├── vllm-sm80-all-in-one.patch                                     # 基于 canoziia/vllm-sm80@e9a12a2 的完整补丁 (9 文件)
│   ├── 0001-sm80-zero-vram-pynccl-fallback-and-nvlink-topo.patch      # 省 970 MiB 显存通信回退 + NV12 拓扑
│   ├── 0002-host-kv-offload-uva-deadlock-fix-and-cpu-hoist.patch      # Host KV 无锁 UVA 防死锁 + 循环优化
│   ├── 0003-high-prefill-sjf-and-high-decode-uniform-cudagraph.patch  # 高 Prefill SJF + 高 Decode 均匀图与动态草稿封顶
│   └── 0004-fast-sequential-safetensors-and-parallel-engram-load.patch# 2.85x 顺序预读极速权重加载
├── scripts/
│   ├── build_with_patches.sh                                          # 自动拉取上游并打补丁脚本
│   └── serve_4xa100_l2_256g.sh                                        # 4×A100 + 256G LMCache + 原地保缓存自愈启动器
└── benchmarks/
    └── bench_high_prefill_and_decode.py                               # 14/24 路长上下文结构化输出混合并发压测
```
