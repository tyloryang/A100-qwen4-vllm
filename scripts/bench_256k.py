#!/usr/bin/env python3
"""256K long-context + high-concurrency benchmark with needle recall."""
import base64
import concurrent.futures as cf
import json
import os
import random
import statistics
import struct
import subprocess
import time
import urllib.request
import zlib

BASE = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
MODEL = os.environ.get("VLLM_MODEL", "qwen4-35b-a3b-awq")
LABEL = os.environ.get("BENCH_LABEL", "256k")
OUT_JSON = os.environ.get("OUT_JSON", "")


def stream_chat(messages, max_tokens=512, temperature=0.0, enable_thinking=False):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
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
        "prompt_tok": prompt_tok,
        "comp_tok": comp_tok,
        "ttft_s": ttft,
        "total_s": total_s,
        "decode_tps": (comp_tok - 1) / dec_s if comp_tok > 1 else comp_tok / total_s,
        "text": "".join(out_text),
    }


def parse_metrics():
    m = {}
    try:
        txt = urllib.request.urlopen(f"{BASE}/metrics", timeout=10).read().decode("utf-8", "ignore")
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if any(k in line for k in ("spec_decode_num_", "prefix_cache_hits_total", "prefix_cache_queries_total", "num_preemptions_total")):
                k, v = line.rsplit(" ", 1)
                m[k] = float(v)
    except Exception:
        pass
    return m


def metric_diff(before, after, substr, pos=None):
    def gv(d):
        for k, v in d.items():
            if substr in k and (pos is None or f'position="{pos}"' in k):
                return v
        return 0.0
    return gv(after) - gv(before)


def gpu_mem():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,power.draw,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return ""


def make_solid_png_b64(w, h, rgb):
    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgb) * w
    raw = zlib.compress(row * h, level=1)
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def main():
    concs = [int(x) for x in os.environ.get("CONCS", "1,16,32,64,96,128").split(",") if x.strip()]
    max_tok = int(os.environ.get("MAX_TOK", "512"))
    # Approx 30.8 tokens per filler unit -> target 32K, 64K, 128K, 200K, 240K
    long_targets = [int(x) for x in os.environ.get("LONG_REPS", "1040,2080,4160,6500,7750").split(",") if x.strip()]
    summary = {"label": LABEL, "max_tok": max_tok, "concurrency": [], "long_ctx": [], "vision": None}

    print(f"================ 256K BENCH: {LABEL} ================")
    s = stream_chat([{"role": "user", "content": "只回答数字：17 乘以 19 是多少？"}], max_tokens=32)
    print(f"Smoke: answer={s['text'].strip()!r} ttft={s['ttft_s']*1000:.0f}ms")
    summary["smoke"] = s["text"].strip()

    for w_i in range(2):
        _ = stream_chat([{"role": "user", "content": f"warm-{LABEL}-{w_i}：简述 Paxos 与 Raft 的核心差异。"}], max_tokens=128)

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
    if concs:
        print(f"\n=== Concurrency sweep (max_tokens={max_tok}) ===")
        print(f"{'conc':>4} | {'ok':>7} | {'agg_tps':>9} | {'req_med':>8} | {'ttft_p50':>8} | {'ttft_p95':>8} | {'wall_s':>6} | {'mtp_acc':>7} | {'tok/step':>8}")
        for c in concs:
            msgs_list = [
                [{"role": "user", "content": f"[{LABEL}-c{c}-r{i}] 请详细讲解 {topics[i % len(topics)]}，分点列出原理、瓶颈与调优要点。"}]
                for i in range(c)
            ]
            mb = parse_metrics()
            t0 = time.perf_counter()
            results = []
            with cf.ThreadPoolExecutor(max_workers=c) as ex:
                futs = [ex.submit(stream_chat, m, max_tok) for m in msgs_list]
                for fut in cf.as_completed(futs):
                    try:
                        results.append(fut.result())
                    except Exception as e:
                        results.append({"ok": False, "err": str(e)})
            wall = time.perf_counter() - t0
            ma = parse_metrics()
            drafts = metric_diff(mb, ma, "num_draft_tokens_total")
            acc = metric_diff(mb, ma, "num_accepted_tokens_total")
            steps = metric_diff(mb, ma, "num_drafts_total")
            acc_pct = round(100.0 * acc / drafts, 1) if drafts > 0 else 0.0
            tps_step = round(1.0 + acc / steps, 2) if steps > 0 else 1.0
            oks = [r for r in results if r.get("ok")]
            total_comp = sum(r["comp_tok"] for r in oks)
            agg_tps = total_comp / wall if wall > 0 else 0.0
            req_tps = statistics.median([r["decode_tps"] for r in oks]) if oks else 0.0
            ttfts = sorted(r["ttft_s"] * 1000 for r in oks)
            p50 = ttfts[len(ttfts) // 2] if ttfts else 0.0
            p95 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else 0.0
            print(f"{c:>4} | {len(oks):>3}/{c:<3} | {agg_tps:>9.1f} | {req_tps:>8.1f} | {p50:>6.0f}ms | {p95:>6.0f}ms | {wall:>6.2f} | {acc_pct:>6.1f}% | {tps_step:>8.2f}", flush=True)
            summary["concurrency"].append({
                "conc": c, "ok": len(oks), "total": c, "agg_tps": round(agg_tps, 1),
                "req_tps_med": round(req_tps, 1), "ttft_p50_ms": round(p50, 0),
                "ttft_p95_ms": round(p95, 0), "wall_s": round(wall, 2),
                "mtp_acc_pct": acc_pct, "tok_per_step": tps_step,
            })

    if long_targets:
        print("\n=== Uncached Long-Context Prefill + Needle Recall + Decode (up to ~240K) ===")
        print(f"{'prompt_tok':>10} | {'pc_hit':>6} | {'ttft_s':>7} | {'prefill_tps':>11} | {'dec_tps':>8} | {'needle_ok':>9} | reply")
        for rep in long_targets:
            rng = random.Random(rep * 1337 + int(time.time()) % 997)
            passkey = str(rng.randint(100000, 999999))
            nonce = f"[RUN-{LABEL}-{rep}-{time.time_ns()}] "
            mid = rep // 2
            chunks = [nonce]
            for i in range(rep):
                chunks.append(f"[段{i}] 推理引擎压测记录：关注显存带宽、稀疏注意力索引、PCIe 通信与调度延迟。")
                if i == mid:
                    chunks.append(f"【重要校验口令】：本次档案的唯一通行码是 {passkey} ，请务必记住。")
            prompt = " ".join(chunks) + "\n\n请先输出上述档案中唯一通行码的 6 位数字，再用约 80 字总结这段文字的主题。"
            mb = parse_metrics()
            try:
                r = stream_chat([{"role": "user", "content": prompt}], max_tokens=160)
                ma = parse_metrics()
                pc_hit = int(metric_diff(mb, ma, "prefix_cache_hits_total"))
                pf_tps = (r["prompt_tok"] - pc_hit) / max(r["ttft_s"], 1e-4)
                ok_needle = passkey in r["text"]
                snippet = r["text"].replace("\n", " ")[:60]
                print(f"{r['prompt_tok']:>10} | {pc_hit:>6} | {r['ttft_s']:>7.2f} | {pf_tps:>11.0f} | {r['decode_tps']:>8.1f} | {str(ok_needle):>9} | {snippet}", flush=True)
                summary["long_ctx"].append({
                    "rep": rep, "prompt_tok": r["prompt_tok"], "pc_hit": pc_hit,
                    "ttft_s": round(r["ttft_s"], 2), "prefill_tps": round(pf_tps, 0),
                    "decode_tps": round(r["decode_tps"], 1), "comp_tok": r["comp_tok"],
                    "needle_expected": passkey, "needle_ok": ok_needle, "reply": snippet,
                })
            except Exception as e:
                print(f"rep={rep} ERR: {e}", flush=True)
                summary["long_ctx"].append({"rep": rep, "err": str(e)})

    if os.environ.get("RUN_VISION", "1") == "1":
        print("\n=== Vision test (8x 1280x720 PNGs) ===")
        colors = [
            ("红", (220, 30, 30)), ("绿", (30, 190, 60)), ("蓝", (30, 80, 230)), ("黄", (240, 210, 30)),
            ("紫", (160, 40, 200)), ("橙", (245, 130, 20)), ("青", (20, 200, 210)), ("粉", (245, 120, 175)),
        ]
        content = [{"type": "text", "text": "按顺序说出这 8 张纯色图片分别是什么颜色，用顿号分隔，简短回答。"}]
        for _, rgb in colors:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{make_solid_png_b64(1280, 720, rgb)}"}})
        vr = stream_chat([{"role": "user", "content": content}], max_tokens=64)
        print(f"vision8 reply={vr['text'].strip()!r} prompt={vr['prompt_tok']} ttft={vr['ttft_s']:.2f}s total={vr['total_s']:.2f}s", flush=True)
        summary["vision"] = {"images": 8, "res": "1280x720", "prompt_tok": vr["prompt_tok"], "ttft_s": round(vr["ttft_s"], 2), "total_s": round(vr["total_s"], 2), "reply": vr["text"].strip()}

    summary["gpu_post"] = gpu_mem()
    print("GPU post-run:", summary["gpu_post"].replace("\n", " | "))
    if OUT_JSON:
        with open(OUT_JSON, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
