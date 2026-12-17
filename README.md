# 双卡 A100-40GB 部署官方 vLLM 运行 Qwen4-35B-A3B-AWQ-4bit

> 在 **`2× NVIDIA A100-SXM4-40GB`（无 NVLink / `PHB`、`31 GiB` RAM、`CentOS 7` 内核 `3.10`、驱动 `550.78`）** 上，**不改动宿主机驱动**、**不放宽 Docker seccomp**，基于官方镜像 **`vllm/vllm-openai:qwen4`** 与 ModelScope **`xbl916/Qwen4-35B-A3B-AWQ-4bit`**（`1207` 新版 MTP）稳定跑通 **`TP=2` + `W4A16 Marlin` + `disk_offload` PLE 表 + 原生多模态 + 工具/推理调用**。当前 `32K` 实测最优：**单路 `288.6 tok/s`（`MTP=3`，TTFT `60 ms`）**、**128 并发 `3,505.1 tok/s`（`MTP=1`，TTFT p95 `1,047 ms`）**、**8 张 `1280×720` PNG 识图 `1.47 s`（8/8 精准）**。

## 目录结构

```text
E:\project\A100-qwen4-vllm\
├── README.md                              # 总览、结论速查、一键启动命令
├── 1-部署过程与踩坑排查手册.md            # 从零部署全流程与 5 个关键报错根因修复
├── 2-调优压测总结报告.md                  # R0–R3 实测数据对比、MTP 权衡与 256K 回填位
├── scripts\
│   ├── dl_xbl916_mp.py                    # 4 进程×12 线程断点续传 + SHA-256 校验下载器
│   ├── vllm_launch_opt.sh                 # 环境变量参数化 vLLM Docker 启动脚本
│   ├── bench_vllm_opt.py                  # 流式 SSE 并发/Prefill/8 图识图/MTP 压测脚本
│   └── bench_256k.py                      # 256K 防缓存口令召回 + 高并发压测脚本
├── patches\
│   └── ngram_embedding_pread.py           # 仅 2 行修改：os.preadv -> os.pread（适配 Docker 20.10 seccomp）
└── results\
    ├── bench_disk_mtp3.log                # R0 冷态 256-tok 首轮压测日志
    ├── bench_disk_mtp3_warm512.log        # R0 热态 512-tok 基线日志
    ├── R1_mtp3_b4096_aa1_u95.{json,log}   # R1 低并发最优（MTP=3 + ATOMIC_ADD=1 + b4096）
    ├── R2_mtp1_b4096_aa1_u95.{json,log}   # R2 高并发最优（MTP=1 + ATOMIC_ADD=1 + b4096）
    └── R3_mtp4_b4096_aa1_u95.{json,log}   # R3 对照（MTP=4，淘汰）
```

## 实测硬件与软件基线

| 项目 | 实测规格 | 关键限制 |
|---|---|---|
| GPU | `2× NVIDIA A100-SXM4-40GB`（`40,960 MiB/卡`，`400 W TDP`，`sm_80`） | **拓扑为 `PHB`，无 NVLink**，TP=2 AllReduce 走 PCIe Gen4 主机桥 |
| CPU / 内存 | `Intel Xeon Platinum 8575C`（8C/16T），**`31 GiB` RAM** + `7.7 GiB` Swap | **低于 `40.96 GB` BF16 N-gram 表体积**，必须用 `disk_offload: true` |
| 磁盘 | `/dev/vda3` `192G`（虚拟盘，实测顺序写 `159 MB/s` / 读 `352 MB/s`） | 模型 `63.93 GB` + 镜像 `24.8 GB`，落盘后余 `89G` |
| OS / 驱动 | `CentOS Linux 7`，内核 `3.10.0-1160.118.1.el7.x86_64`，**驱动 `550.78`** | 原生仅支持 CUDA `12.4`，且 `550.78` 不在 CUDA 13.2 兼容列表 |
| Docker | `Docker 20.10.17` + `nvidia-container-toolkit 1.10.0` | 默认 seccomp 拦截 `preadv`，需只读挂载 `os.pread` 补丁 |
| 推理镜像 | `vllm/vllm-openai:qwen4`（`vllm 0.1.dev26393+gf247de72b`、`torch 2.14.0+cu132`） | 通过渡渡鸟镜像拉取；挂载 `cuda-compat-13-0`（`580.65.06`）解决 803 |
| 模型权重 | ModelScope `xbl916/Qwen4-35B-A3B-AWQ-4bit`（`revision=1207`，`63.93 GB`） | AWQ INT4（`group_size=128`）主干 + `40.96 GB` BF16 PLE + 新版 MTP |

## 两档推荐启动命令

### A. 高并发吞吐优先（实测 `c=128` **`3,505.1 tok/s`**，`TTFT p95` `1,047 ms`）

```bash
MAX_LEN=32768 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=4096 MTP=1 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

### B. 低并发单路极致速度（实测 `c=1` **`288.6 tok/s`**，`TTFT` `60 ms`）

```bash
MAX_LEN=32768 MAX_SEQS=128 GPU_UTIL=0.95 BATCHED=4096 MTP=3 ATOMIC_ADD=1 \
  ./scripts/vllm_launch_opt.sh disk
```

> 如需 `256K` 长上下文，将 `MAX_LEN=262144`（建议配合 `BATCHED=8192`）；`256K` 实测数据正在压测中，完成后回填至 [2-调优压测总结报告.md](2-调优压测总结报告.md)。

## 快速健康检查

```bash
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-awq","messages":[{"role":"user","content":"只回答数字：17 乘以 19 是多少？"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 安全与稳定警告

- **严禁**在当前 `CentOS 7 kernel 3.10 + nvidia 550.78` 环境中使用 `--ulimit memlock=-1:-1` 或 `--engram-config '{"cpu_offload":false}'`，已实测触发驱动 `nv_alloc_system_pages -> __free_pages(NULL)` 内核 Panic（详见 [1-部署过程与踩坑排查手册.md](1-部署过程与踩坑排查手册.md)）。
- 本文档与目录内所有脚本均不包含任何 SSH 密码或 API Key。
