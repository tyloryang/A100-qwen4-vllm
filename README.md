# 双卡 A100-40GB 部署官方 vLLM 运行 Qwen4-35B-A3B-AWQ-4bit

> 在 **`2× NVIDIA A100-SXM4-40GB`（无 NVLink / `PHB`、`31 GiB` RAM、`CentOS 7` 内核 `3.10`、驱动 `550.78`）** 上，**不改动宿主机驱动**、**不放宽 Docker seccomp**，基于官方镜像 **`vllm/vllm-openai:qwen4`** 与 ModelScope **`xbl916/Qwen4-35B-A3B-AWQ-4bit`**（`1207` 新版 MTP）稳定跑通 **`W4A16 Marlin` + `disk_offload` PLE 表 + `256K` 上下文 + 原生多模态 + 工具/推理调用**。
>
> **核心实测结论**：
> - **`TP=2`（`32K` / `256K`，单容器最稳）**：单路极速 **`288.6 tok/s`**（`R1 MTP=3`，TTFT `60 ms`）；`128` 并发吞吐 **`3,505.1 tok/s`**（`R2 MTP=1`，TTFT p95 `1,047 ms`）；`256K` 模式 KV Cache 达 **`1,446,872 tokens`**（`5.52×` 满长并发），`239,263` tokens 未命中缓存 Prefill **`12,927–13,525 tok/s`**，单人 `≥60 tok/s` 守门并发上限为 **`c ≈ 32–35`**（`c=32` 实测 `65.3–68.6 tok/s`）。
> - **`DP=2`（`TP=1 × 2` 错峰双容器，免去无 NVLink PCIe AllReduce）**：实测（`R7` `256K` 双卡并发）每卡 KV Cache **`452,147 tokens`**（双卡合计 **`904,294 tokens`**，`3.44×` 满 `256K`）；**`c=64` 实测单人 `67.3 tok/s`、总吞吐 `3,956.4 tok/s`（`TTFT p95 408 ms`）**，**`c=80` 冲顶 `4,377.8 tok/s`（单人 `59.1 tok/s`）**，单卡 `128K` Prefill 仍达 **`12,011 tok/s`**（宿主机内存仅占 `9.9G / 31G`）；**必须两容器错峰先后启动**，单容器原生 `--dp 2` 会触发驱动内存 Panic。

## 目录结构

```text
E:\project\A100-qwen4-vllm\
├── README.md                              # 总览、TP=2 vs DP=2 选型、启动命令
├── 1-部署过程与踩坑排查手册.md            # 部署全流程与 6 个真实故障根因修复
├── 2-调优压测总结报告.md                  # R0–R7 全部实测矩阵、256K 压测、TP=2 vs DP=2
├── scripts\
│   ├── dl_xbl916_mp.py                    # 4 进程×12 线程断点续传 + SHA-256 校验下载器
│   ├── vllm_launch_opt.sh                 # TP=2 主部署启动脚本（支持 32K/256K、MTP 调参）
│   ├── vllm_launch_dp_seq.sh              # DP=2 双容器错峰启动脚本（:8001 + :8002，256K）
│   ├── bench_vllm_opt.py                  # 32K 并发/Prefill/8 图识图/MTP 压测脚本
│   ├── bench_256k.py                      # 256K 防缓存口令召回 + 高并发压测脚本
│   └── bench_dp2.py                       # 双端口 DP=2（:8001 + :8002）并发压测脚本
├── patches\
│   └── ngram_embedding_pread.py           # 仅 2 行修改：os.preadv -> os.pread（适配 Docker 20.10 seccomp）
└── results\
    ├── bench_disk_mtp3.log                # R0 冷态 256-tok 首轮基线
    ├── bench_disk_mtp3_warm512.log        # R0 热态 512-tok 基线
    ├── R1_mtp3_b4096_aa1_u95.{json,log}   # R1 32K 低并发王者（MTP=3 + ATOMIC_ADD=1 + b4096）
    ├── R2_mtp1_b4096_aa1_u95.{json,log}   # R2 32K 高并发王者（MTP=1 + ATOMIC_ADD=1 + b4096）
    ├── R3_mtp4_b4096_aa1_u95.{json,log}   # R3 32K 对照（MTP=4，淘汰）
    ├── R4_256k_mtp1_b8192_aa1_u95.{json,log} # R4 256K + MTP=1 全项压测（推荐 TP=2 256K）
    ├── R4_60tps_probe.{json,log}          # R4 c=32/40/48 单路 60 tok/s 阈值探针
    ├── R5_256k_mtp0_b8192_aa1_u95.{json,log} # R5 256K + MTP=0 对照（全面慢于 MTP=1）
    ├── R6_tp1_mtp1_128k.{json,log}        # R6 单卡 TP=1 基准压测
    └── R7_dp2_256k_dual.{json,log}        # R7 双卡错峰 DP=2 256K 实测（c=64 守住 67.3 tok/s，c=80 达 4,377.8 tok/s）
```

## 实测硬件与软件基线

| 项目 | 实测规格 | 关键限制 |
|---|---|---|
| GPU | `2× NVIDIA A100-SXM4-40GB`（`40,960 MiB/卡`，`400 W TDP`，`sm_80`） | **拓扑为 `PHB`，无 NVLink**，TP=2 AllReduce 走 PCIe Gen4 主机桥 |
| CPU / 内存 | `Intel Xeon Platinum 8575C`（8C/16T），**`31 GiB` RAM** + `7.7 GiB` Swap | **低于 `40.96 GB` BF16 N-gram 表体积**，必须用 `disk_offload: true` |
| 磁盘 | `/dev/vda3` `192G`（顺序写 `159 MB/s` / 读 `352 MB/s`） | 模型 `63.93 GB` + 镜像 `24.8 GB`，落盘后余 `89G` |
| OS / 驱动 | `CentOS Linux 7`，内核 `3.10.0-1160.118.1.el7.x86_64`，**驱动 `550.78`** | 原生仅支持 CUDA `12.4`，且 `550.78` 不在 CUDA 13.2 兼容列表 |
| Docker | `Docker 20.10.17` + `nvidia-container-toolkit 1.10.0` | 默认 seccomp 拦截 `preadv`，需只读挂载 `os.pread` 补丁 |
| 推理镜像 | `vllm/vllm-openai:qwen4`（`vllm 0.1.dev26393+gf247de72b`、`torch 2.14.0+cu132`） | 通过渡渡鸟镜像拉取；挂载 `cuda-compat-13-0`（`580.65.06`）解决 803 |
| 模型权重 | ModelScope `xbl916/Qwen4-35B-A3B-AWQ-4bit`（`revision=1207`，`63.93 GB`） | AWQ INT4（`group_size=128`）主干 + `40.96 GB` BF16 PLE + 新版 MTP |

## `TP=2` vs `DP=2` 怎么选？

- **高并发且死守单人 `≥60 tok/s`（`256K` 同样适用）** → 选 **`DP=2` 错峰双容器（[vllm_launch_dp_seq.sh](scripts/vllm_launch_dp_seq.sh)）**：绕开无 NVLink PCIe 通信墙，**`c=64` 实测单人 `67.3 tok/s`、`3,956.4 tok/s`**，`c=80` 吞吐飙至 **`4,377.8 tok/s`**，单卡 `128K` Prefill 仍达 **`12,011 tok/s`**（代价是前端需接负载均衡且两卡 Prefix Cache 不互通）。
- **单容器省心运维 / 单路 `256K` 最高并发（`5.52×`） / 共享 Prefix Cache** → 选 **`TP=2`（`R4` / `R1`）**：单池 KV **`1,446,872 tokens`**，单人 `≥60 tok/s` 支持到 `c ≈ 32–35`，`c=1` (`MTP=3`) 最高 **`288.6 tok/s`**。详见 [2-调优压测总结报告.md](2-调优压测总结报告.md) 第四节。

## 三档推荐启动命令（`TP=2`）

### A. `256K` 全能高并发（`R4`：`c=32` `62.6 tok/s`，`c=128` `3,234.6 tok/s`，`256K` `5.52×`）

```bash
MAX_LEN=262144 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=8192 MTP=1 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

### B. `32K` 高并发吞吐极限（`R2`：`c=128` **`3,505.1 tok/s`**，`TTFT p95` `1,047 ms`）

```bash
MAX_LEN=32768 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=4096 MTP=1 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

### C. 低并发单路极致速度（`R1`：`c=1` **`288.6 tok/s`**，`c=32` **`68.6 tok/s`**）

```bash
MAX_LEN=32768 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=4096 MTP=3 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

## 安全与稳定警告

- **严禁**在当前 `CentOS 7 kernel 3.10 + nvidia 550.78`（`31 GiB` RAM）环境中使用 `--ulimit memlock=-1:-1`、`--engram-config '{"cpu_offload":false}'` 或单容器原生 `--data-parallel-size 2`，已两度实测触发驱动 `nv_alloc_system_pages -> __free_pages(NULL)` 内核 Panic（详见 [1-部署过程与踩坑排查手册.md](1-部署过程与踩坑排查手册.md)）。
- 本文档与目录内所有脚本均不包含任何 SSH 密码或 API Key。
