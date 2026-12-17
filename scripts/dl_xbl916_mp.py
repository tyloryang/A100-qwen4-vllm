#!/usr/bin/env python3
"""Multi-process resumable ModelScope downloader (bypasses Python GIL)."""
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
import urllib.request

REPO = os.environ.get("MS_REPO", "xbl916/Qwen4-35B-A3B-AWQ-4bit")
REV = os.environ.get("MS_REV", "1207")
OUT_DIR = os.environ.get("OUT_DIR", "/root/models/Qwen4-35B-A3B-AWQ-4bit")
PROCS = int(os.environ.get("PROCS", "4"))
THREADS_PER_PROC = int(os.environ.get("THREADS", "12"))
CHUNK_SIZE = 256 * 1024 * 1024


def fetch_manifest():
    url = f"https://www.modelscope.cn/api/v1/models/{REPO}/repo/files?Recursive=True&Revision={REV}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode())
    return [f for f in data["Data"]["Files"] if f.get("Type") == "blob"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for blk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def run_task(task):
    kind = task[0]
    url = task[1]
    if kind == "range":
        _, _, part_path, start, end = task
        expected = end - start + 1
        for attempt in range(1, 10):
            have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            if have > expected:
                os.remove(part_path)
                have = 0
            if have == expected:
                return expected
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start + have}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status}")
                    mode = "ab" if (have > 0 and r.status == 206) else "wb"
                    with open(part_path, mode) as fp:
                        while True:
                            buf = r.read(1024 * 1024)
                            if not buf:
                                break
                            fp.write(buf)
                if os.path.getsize(part_path) == expected:
                    return expected
                raise RuntimeError(f"short {os.path.getsize(part_path)}/{expected}")
            except Exception as e:
                if attempt == 9:
                    raise RuntimeError(f"Failed {part_path}: {e}") from e
                time.sleep(min(2 * attempt, 10))
    else:
        _, _, dst, expected = task
        if expected == 0:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").close()
            return 0
        tmp = dst + ".part"
        for attempt in range(1, 10):
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if have > expected:
                os.remove(tmp)
                have = 0
            if have == expected:
                os.replace(tmp, dst)
                return expected
            try:
                headers = {"User-Agent": "Mozilla/5.0"}
                if have > 0:
                    headers["Range"] = f"bytes={have}-"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as r:
                    mode = "ab" if (have > 0 and r.status == 206) else "wb"
                    with open(tmp, mode) as fp:
                        while True:
                            buf = r.read(512 * 1024)
                            if not buf:
                                break
                            fp.write(buf)
                if os.path.getsize(tmp) == expected:
                    os.replace(tmp, dst)
                    return expected
                raise RuntimeError(f"short {os.path.getsize(tmp)}/{expected}")
            except Exception as e:
                if attempt == 9:
                    raise RuntimeError(f"Failed {dst}: {e}") from e
                time.sleep(min(2 * attempt, 10))


def proc_worker(subtasks):
    done = 0
    with cf.ThreadPoolExecutor(max_workers=THREADS_PER_PROC) as ex:
        futs = [ex.submit(run_task, t) for t in subtasks]
        for fut in cf.as_completed(futs):
            done += fut.result()
    return done


def dir_size_bytes(root):
    tot = 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            try:
                tot += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return tot


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = fetch_manifest()
    bytes_total = sum(f["Size"] for f in files)
    tasks = []
    merge_jobs = []
    for f in sorted(files, key=lambda x: x["Size"], reverse=True):
        name = f["Path"] if "Path" in f else f["Name"]
        size = f["Size"]
        sha = (f.get("Sha256") or "").lower()
        dst = os.path.join(OUT_DIR, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            continue
        url = f"https://www.modelscope.cn/models/{REPO}/resolve/{REV}/{name}"
        if size > 512 * 1024 * 1024:
            parts = []
            idx = 0
            pos = 0
            while pos < size:
                end = min(pos + CHUNK_SIZE - 1, size - 1)
                pp = f"{dst}.part{idx:03d}"
                parts.append((pp, pos, end))
                if not (os.path.exists(pp) and os.path.getsize(pp) == end - pos + 1):
                    tasks.append(("range", url, pp, pos, end))
                pos = end + 1
                idx += 1
            merge_jobs.append((dst, size, sha, parts))
        else:
            tasks.append(("small", url, dst, size))

    buckets = [tasks[i::PROCS] for i in range(PROCS)]
    init_b = dir_size_bytes(OUT_DIR)
    t0 = time.time()
    print(f"[MP] files={len(files)} total={bytes_total/1e9:.2f}GB have={init_b/1e9:.2f}GB tasks={len(tasks)} procs={PROCS} threads={THREADS_PER_PROC}", flush=True)

    with cf.ProcessPoolExecutor(max_workers=PROCS) as pex:
        futs = [pex.submit(proc_worker, b) for b in buckets if b]
        prev_b, prev_t = init_b, t0
        while not all(fut.done() for fut in futs):
            time.sleep(15)
            cur_b = dir_size_bytes(OUT_DIR)
            now = time.time()
            inst = (cur_b - prev_b) / max(now - prev_t, 0.1) / 1048576.0
            avg = (cur_b - init_b) / max(now - t0, 0.1) / 1048576.0
            rem = max(bytes_total - cur_b, 0)
            eta = rem / (avg * 1048576.0) if avg > 0.1 else 0
            print(f"[DL] {cur_b/1e9:5.2f}/{bytes_total/1e9:.2f} GB ({100*cur_b/bytes_total:5.1f}%) | inst={inst:5.2f} MB/s avg={avg:5.2f} MB/s | ETA={eta/60:5.1f}m", flush=True)
            prev_b, prev_t = cur_b, now
        for fut in futs:
            fut.result()

    print("[MP] Merging chunked files...", flush=True)
    for dst, size, sha, parts in merge_jobs:
        tmp = dst + ".merging"
        with open(tmp, "wb") as out:
            for pp, _, _ in parts:
                with open(pp, "rb") as inp:
                    for blk in iter(lambda: inp.read(8 * 1024 * 1024), b""):
                        out.write(blk)
        if os.path.getsize(tmp) != size:
            raise RuntimeError(f"Size mismatch {dst}: {os.path.getsize(tmp)} != {size}")
        os.replace(tmp, dst)
        for pp, _, _ in parts:
            os.remove(pp)
        print(f"[MP] Merged {os.path.basename(dst)} ({size/1e9:.2f} GB)", flush=True)

    print("[MP] Verifying sizes & SHA-256...", flush=True)
    bad = 0
    for f in files:
        name = f["Path"] if "Path" in f else f["Name"]
        dst = os.path.join(OUT_DIR, name)
        if not os.path.exists(dst) or os.path.getsize(dst) != f["Size"]:
            print(f"BAD SIZE: {name}", flush=True)
            bad += 1
            continue
        exp_sha = (f.get("Sha256") or "").lower()
        if exp_sha:
            got = sha256_file(dst)
            if got != exp_sha:
                print(f"BAD SHA256: {name} got={got[:12]} exp={exp_sha[:12]}", flush=True)
                bad += 1
    if bad:
        sys.exit(1)
    print(f"[MP] ALL {len(files)} FILES VERIFIED OK in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
