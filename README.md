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
├── 3-完整在线与纯离线部署手册.md          # Docker 镜像拉取、模型下载直链、全套纯离线打包部署指南
├── 4-DP2统一入口代理与模型选型评估.md     # DP=2 :8000 统一代理、cu129 核查、Qwen3.8 对比、打包耗时表
├── scripts\
│   ├── setup_env.sh                       # 一键初始化：拉渡渡鸟镜像 + 提取 cuda-compat-13-0 + 生成 pread 补丁 + 验卡
│   ├── dl_xbl916_mp.py                    # 4 进程×12 线程断点续传 + SHA-256 校验下载器
│   ├── vllm_launch_opt.sh                 # TP=2 主部署启动脚本（支持 32K/256K、MTP 调参）
│   ├── vllm_launch_dp_seq.sh              # DP=2 双容器错峰启动脚本（:8001 + :8002，256K）
│   ├── dp2_proxy.py                       # 零依赖 Python :8000 反向代理（least-inflight + SSE + 粘性 + 鉴权）
│   ├── nginx_dp2.conf                     # 宿主机 Nginx :8000 负载均衡与 SSE 模板
│   ├── bench_vllm_opt.py                  # 32K 并发/Prefill/8 图识图/MTP 压测脚本
│   ├── bench_256k.py                      # 256K 防缓存口令召回 + 高并发压测脚本
│   └── bench_dp2.py                       # 双端口 DP=2（:8001 + :8002）并发压测脚本
├── patches\
│   ├── ngram_embedding_pread.patch        # 统一 diff 补丁（3 行改 os.preadv -> os.pread）
│   └── ngram_embedding_pread.py           # 对应完整替换文件（Docker 运行时只读挂载）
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

## `TP=2` 和 `DP=2` 哪个好？（最终拍板）

> **结论**：在这台 **无 NVLink（`PHB`）的双卡 A100-40GB** 上，**绝大多数高并发场景选错峰 `DP=2`（`R7`）明显更好**；仅在重度多路 `256K` 长文、跨请求强共享前缀缓存或单路极限 `MTP=3` 场景选 `TP=2`。

| 指标 | **`DP=2` 错峰双容器（`R7`, `256K`）** | **`TP=2` 单容器（`R4` `256K` / `R1` `32K`）** | 胜出 |
|---|---|---|---|
| **单人 `≥60 tok/s` 并发上限** | **`c ≈ 72–76` 并发**（`c=64` 实测 **`67.3 tok/s`**） | `c ≈ 32–35` 并发（`c=32` 为 `65.3`，`c=40` 跌到 `52.9`） | **`DP=2`（翻倍）** |
| **峰值总吞吐** | `c=80` 实测 **`4,377.8 tok/s`**（`TTFT p95 432 ms`） | `c=128` 实测 `3,234.6`（`256K`）/ `3,505.1`（`32K`） | **`DP=2`（`+25%`～`+35%`）** |
| **`128K` 未命中 Prefill** | 单卡 **`12,011 tok/s`**（解码 `137.8`） | 双卡 `13,384 tok/s`（解码 `151.9`） | 基本打平 |
| **`256K` 满长并发容积** | 每卡 `452K` tokens，全机同时最多 **`2` 路**满 `256K` | 单池 **`1,447K` tokens**，全机同时最多 **`5.5` 路**满 `256K` | **`TP=2`（多 `2.7×`）** |
| **单路极限（`c=1`）** | `MTP=1` **`179–202 tok/s`** | `MTP=3`（`R1`）最高 **`288.6 tok/s`** | **`TP=2`（`MTP=3`）** |
| **Prefix Cache 复用** | 两卡独立不互通（需网关按会话路由） | **单池全共享**，多轮 Agent 命中率更高 | **`TP=2`** |
| **运维复杂度** | 需先后错峰起两容器（`:8001`/`:8002`）+ 反向代理 | **单容器一条命令**直出 `:8000` | **`TP=2`** |

- **选 `DP=2`**：要求 `48–75` 高并发下每人仍保持 **`≥60 tok/s`** 且兼顾 `256K`（详见 [vllm_launch_dp_seq.sh](scripts/vllm_launch_dp_seq.sh)）。
- **选 `TP=2`**：需要同时跑 **3 路以上 `200K–256K`** 长文、大量共享几十 K 系统提示词的多轮 Agent，或单容器省心运维 / 低并发 **`288.6 tok/s`** 秒回。

详见完整数据：[2-调优压测总结报告.md](2-调优压测总结报告.md)。

## 从 GitHub 零基础一键复现步骤

> 说明：官方 `vllm/vllm-openai:qwen4` 镜像已预编译 `sm_80`（A100）及 Marlin 内核，**本次没有任何 C++/CUDA 源码编译**；对镜像的全部调整均为**只读外挂**（`cuda-compat-13-0` + `patches/ngram_embedding_pread.py`），已全部脚本化进仓库。
>
> - **vLLM 官方镜像**：`vllm/vllm-openai:qwen4`（国内加速渡渡鸟镜像：`swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4`，约 `24.8 GB`）
> - **大模型权重地址**：ModelScope [`xbl916/Qwen4-35B-A3B-AWQ-4bit`](https://www.modelscope.cn/models/xbl916/Qwen4-35B-A3B-AWQ-4bit)（`revision=1207`，`86` 文件，共 `63.93 GB`）
> - **CUDA 前向兼容包**：[`cuda-compat-13-0_580.65.06-0ubuntu1_amd64.deb`](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-compat-13-0_580.65.06-0ubuntu1_amd64.deb)（SHA-256 `1580848c4e09b91fb635b350791a39861c64526522c4607145c72f757dbb2368`）
> - **完整打包与无外网纯离线部署指南**：见 [3-完整在线与纯离线部署手册.md](3-完整在线与纯离线部署手册.md)

```bash
# 1. 拉取部署仓库并赋权
git clone https://github.com/tyloryang/A100-qwen4-vllm.git
cd A100-qwen4-vllm
chmod +x scripts/*.sh scripts/*.py

# 2. 拉取 Docker 镜像（国内推荐渡渡鸟镜像；setup_env.sh 内部也会自动执行这一步）
docker pull swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4
docker tag swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4 vllm/vllm-openai:qwen4
docker rmi swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4

# 3. 提取 cuda-compat-13-0、生成 os.pread 补丁并验卡
./scripts/setup_env.sh

# 4. 多进程断点续传下载并全量 SHA-256 校验 Qwen4-35B-A3B-AWQ-4bit (63.93 GB)
PROCS=4 THREADS=12 OUT_DIR=/root/models/Qwen4-35B-A3B-AWQ-4bit python3 -u scripts/dl_xbl916_mp.py

# 5. 启动服务（按需任选下面四档之一；若宿主机驱动 >= 570 可加 SKIP_COMPAT=1；模型路径可传 MODEL_DIR=...）
```

## 四档推荐启动命令

### A. `DP=2` 高并发保 `≥60 tok/s` + `256K` 综合首选（`R7`：`c=64` `67.3 tok/s`，`c=80` `4,377.8 tok/s`）

```bash
# 先起卡 0 (:8001)，就绪后再自动起卡 1 (:8002)，避开同时加载撞 31G RAM Panic
MAX_LEN=262144 MAX_SEQS=48 GPU_UTIL=0.95 BATCHED=4096 MTP=1 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_dp_seq.sh

# （可选）挂零依赖 :8000 统一入口代理（对外同 TP=2 一样只暴露 :8000；详见 4-DP2统一入口代理与模型选型评估.md）
LISTEN_PORT=8000 BACKENDS=127.0.0.1:8001,127.0.0.1:8002 \
  nohup python3 -u scripts/dp2_proxy.py > /root/dp2_proxy.log 2>&1 &
```

### B. `TP=2` `256K` 多路长文 / 单容器全能（`R4`：`5.52×` 满 `256K`，`c=32` `62.6 tok/s`，`c=128` `3,234.6 tok/s`）

```bash
MAX_LEN=262144 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=8192 MTP=1 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

### C. `TP=2` `32K` 高并发吞吐（`R2`：`c=128` **`3,505.1 tok/s`**，`TTFT p95` `1,047 ms`）

```bash
MAX_LEN=32768 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=4096 MTP=1 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

### D. `TP=2` 低并发单路极致速度（`R1`：`c=1` **`288.6 tok/s`**，`c=32` **`68.6 tok/s`**）

```bash
MAX_LEN=32768 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=4096 MTP=3 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

## 安全与稳定警告

- **严禁**在当前 `CentOS 7 kernel 3.10 + nvidia 550.78`（`31 GiB` RAM）环境中使用 `--ulimit memlock=-1:-1`、`--engram-config '{"cpu_offload":false}'` 或单容器原生 `--data-parallel-size 2`，已两度实测触发驱动 `nv_alloc_system_pages -> __free_pages(NULL)` 内核 Panic（详见 [1-部署过程与踩坑排查手册.md](1-部署过程与踩坑排查手册.md)）。
- 本文档与目录内所有脚本均不包含任何 SSH 密码或 API Key。
