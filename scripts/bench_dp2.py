#!/usr/bin/env python3
"""Dual-endpoint DP=2 streaming SSE benchmark (8001 + 8002)."""
import concurrent.futures as cf
import json
import os
import statistics
import subprocess
import time
import urllib.request

URLS = os.environ.get("VLLM_URLS", "http://127.0.0.1:8001,http://127.0.0.1:8002").split(",")
MODEL = os.environ.get("VLLM_MODEL", "qwen4-35b-a3b-awq")
LABEL = os.environ.get("BENCH_LABEL", "R7_dp2_256k_dual")
OUT_JSON = os.environ.get("OUT_JSON", "")


def stream_chat(base_url, messages, max_tokens=512, temperature=0.0):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    out_text = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.perf_counter() - t0
                if delta.get("content"):
                    out_text.append(delta["content"])
    t_end = time.perf_counter()
    total_s = t_end - t0
    if ttft is None:
        ttft = total_s
    comp_tok = (usage or {}).get("completion_tokens", 0)
    prompt_tok = (usage or {}).get("prompt_tokens", 0)
    dec_s = max(t_end - (t0 + ttft), 1e-4)
    return {
        "ok": True,
        "url": base_url,
        "prompt_tok": prompt_tok,
        "comp_tok": comp_tok,
        "ttft_s": ttft,
        "total_s": total_s,
        "decode_tps": (comp_tok - 1) / dec_s if comp_tok > 1 else comp_tok / total_s,
        "text": "".join(out_text),
    }


def gpu_mem():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,power.draw,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return ""


def main():
    concs = [int(x) for x in os.environ.get("CONCS", "2,32,48,64,80").split(",") if x.strip()]
    max_tok = int(os.environ.get("MAX_TOK", "512"))
    summary = {"label": LABEL, "urls": URLS, "max_tok": max_tok, "concurrency": []}

    print(f"================ DUAL DP=2 BENCH: {LABEL} ({URLS}) ================")
    for idx, u in enumerate(URLS):
        s = stream_chat(u, [{"role": "user", "content": "只回答数字：17 乘以 19 是多少？"}], max_tokens=32)
        print(f"Smoke[{idx}] ({u}): answer={s['text'].strip()!r} ttft={s['ttft_s']*1000:.0f}ms")
        _ = stream_chat(u, [{"role": "user", "content": f"warm-{LABEL}-{idx}: 简述分布式共识算法。"}], max_tokens=128)

    topics = [
        "Python asyncio 事件循环与多线程工程实践",
        "PostgreSQL MVCC 原理、膨胀与 VACUUM 调优",
        "Linux epoll ET 与 LT 模式的边界陷阱",
        "Redis 集群槽位迁移与客户端重定向细节",
        "Kubernetes Pod 驱逐、QoS 等级与 OOM 分数",
        "TCP BBR 拥塞控制状态机与带宽探测",
        "LSM-Tree 与 B+Tree 读写放大及 Compaction 对比",
        "HTTP/3 QUIC 如何解决队头阻塞与连接迁移",
    ]

    print(f"\n{'conc':>4} | {'ok':>7} | {'agg_tps':>9} | {'req_med':>8} | {'ttft_p50':>8} | {'ttft_p95':>8} | {'wall_s':>6}")
    for c in concs:
        jobs = [
            (URLS[i % len(URLS)], [{"role": "user", "content": f"[{LABEL}-c{c}-r{i}] 请详细讲解 {topics[i % len(topics)]}，分点列出原理、瓶颈与调优要点。"}])
            for i in range(c)
        ]
        t0 = time.perf_counter()
        results = []
        with cf.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [ex.submit(stream_chat, u, m, max_tok) for u, m in jobs]
            for fut in cf.as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception as e:
                    results.append({"ok": False, "err": str(e)})
        wall = time.perf_counter() - t0
        oks = [r for r in results if r.get("ok")]
        total_comp = sum(r["comp_tok"] for r in oks)
        agg_tps = total_comp / wall if wall > 0 else 0.0
        req_tps = statistics.median([r["decode_tps"] for r in oks]) if oks else 0.0
        ttfts = sorted(r["ttft_s"] * 1000 for r in oks)
        p50 = ttfts[len(ttfts) // 2] if ttfts else 0.0
        p95 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else 0.0
        print(f"{c:>4} | {len(oks):>3}/{c:<3} | {agg_tps:>9.1f} | {req_tps:>8.1f} | {p50:>6.0f}ms | {p95:>6.0f}ms | {wall:>6.2f}", flush=True)
        summary["concurrency"].append({
            "conc": c, "ok": len(oks), "total": c, "agg_tps": round(agg_tps, 1),
            "req_tps_med": round(req_tps, 1), "ttft_p50_ms": round(p50, 0),
            "ttft_p95_ms": round(p95, 0), "wall_s": round(wall, 2),
        })
        if len(oks) < c:
            print("  err sample:", [r.get("err") for r in results if not r.get("ok")][:2], flush=True)

    # Also test 128K uncached prefill on card0 (single-card DP prefill speed check)
    print("\n=== Single-card DP 128K prefill check on card0 ===")
    body = f"[UNIQUE-{LABEL}-128k-{time.time_ns()}] " + " ".join(
        f"[段{i}] 推理引擎压测记录：关注显存带宽、稀疏注意力索引、PCIe 通信与调度延迟。" for i in range(4160)
    )
    r128 = stream_chat(URLS[0], [{"role": "user", "content": body + "\n\n请只回复：已收到。"}], max_tokens=64)
    pf128 = r128["prompt_tok"] / max(r128["ttft_s"], 1e-4)
    print(f"card0 128K prompt={r128['prompt_tok']} ttft={r128['ttft_s']:.2f}s prefill={pf128:.0f} tok/s dec={r128['decode_tps']:.1f} tok/s")
    summary["card0_128k"] = {"prompt_tok": r128["prompt_tok"], "ttft_s": round(r128["ttft_s"], 2), "prefill_tps": round(pf128, 0), "decode_tps": round(r128["decode_tps"], 1)}

    summary["gpu_post"] = gpu_mem()
    print("GPU post-run:", summary["gpu_post"].replace("\n", " | "))
    if OUT_JSON:
        with open(OUT_JSON, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
