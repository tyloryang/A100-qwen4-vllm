#!/usr/bin/env python3
"""Zero-dependency asyncio HTTP/SSE reverse proxy for DP=2 vLLM instances.

Balances incoming OpenAI-compatible traffic on :8000 across :8001 and :8002
with least-inflight scheduling, zero-buffering streaming passthrough, optional
X-Session-Id sticky routing (for Prefix Cache reuse), and optional Bearer auth.
Works completely offline with Python >= 3.8 standard library.
"""
import asyncio
import hashlib
import os
import sys
from urllib.parse import urlsplit


def parse_backends(raw: str) -> list[tuple[str, int]]:
    backends = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "://" not in item:
            item = "http://" + item
        u = urlsplit(item)
        backends.append((u.hostname or "127.0.0.1", u.port or 80))
    if not backends:
        raise ValueError("BACKENDS must contain at least one host:port")
    return backends


class BackendPool:
    """Tracks per-backend inflight counts and routes requests."""

    def __init__(self, backends: list[tuple[str, int]], sticky_header: str) -> None:
        self.backends = backends
        self.inflight = [0] * len(backends)
        self.sticky_header = sticky_header.lower()
        self._rr = 0

    def pick_order(self, headers: dict[str, str]) -> list[int]:
        """Return candidate backend indices in priority order."""
        sess = headers.get(self.sticky_header, "") if self.sticky_header else ""
        if sess:
            h = int.from_bytes(hashlib.blake2b(sess.encode("utf-8"), digest_size=4).digest(), "big")
            primary = h % len(self.backends)
            others = sorted([i for i in range(len(self.backends)) if i != primary], key=lambda i: self.inflight[i])
            return [primary] + others

        start = self._rr % len(self.backends)
        self._rr += 1
        rotated = [(start + k) % len(self.backends) for k in range(len(self.backends))]
        return sorted(rotated, key=lambda i: self.inflight[i])


async def read_http_head(reader: asyncio.StreamReader) -> tuple[bytes, str, dict[str, str], int, bool]:
    """Read request line + headers; return raw head, target, lower headers, content-length, chunked."""
    raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=30.0)
    lines = raw[:-4].split(b"\r\n")
    req_line = lines[0].decode("latin1")
    target = req_line.split(" ", 2)[1] if " " in req_line else "/"
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if b":" in line:
            k, v = line.split(b":", 1)
            headers[k.decode("latin1").strip().lower()] = v.decode("latin1").strip()
    clen = int(headers.get("content-length", "0") or "0")
    is_chunked = "chunked" in headers.get("transfer-encoding", "").lower()
    return raw, target, headers, clen, is_chunked


async def relay_body(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    clen: int,
    is_chunked: bool,
) -> None:
    """Stream exact request body bytes to backend without loading full body into RAM."""
    if is_chunked:
        while True:
            size_line = await reader.readuntil(b"\r\n")
            writer.write(size_line)
            size = int(size_line.strip().split(b";", 1)[0], 16)
            if size == 0:
                while True:
                    trailer = await reader.readuntil(b"\r\n")
                    writer.write(trailer)
                    if trailer == b"\r\n":
                        break
                await writer.drain()
                return
            remaining = size + 2
            while remaining > 0:
                chunk = await reader.readexactly(min(65536, remaining))
                writer.write(chunk)
                remaining -= len(chunk)
            await writer.drain()
    else:
        remaining = clen
        while remaining > 0:
            chunk = await reader.read(min(65536, remaining))
            if not chunk:
                raise EOFError("Client closed before finishing request body")
            writer.write(chunk)
            remaining -= len(chunk)
        await writer.drain()


async def forward_stream(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
    """Forward response chunks immediately for zero-latency SSE streaming."""
    while True:
        data = await src.read(16384)
        if not data:
            break
        dst.write(data)
        await dst.drain()


async def send_simple(writer: asyncio.StreamWriter, status: str, body: str) -> None:
    payload = body.encode("utf-8")
    head = (
        f"HTTP/1.1 {status}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("latin1")
    writer.write(head + payload)
    await writer.drain()


async def handle_client(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    pool: BackendPool,
    api_key: str,
) -> None:
    chosen = None
    up_writer = None
    try:
        raw_head, target, headers, clen, is_chunked = await read_http_head(client_reader)

        if target == "/proxy/health":
            await send_simple(
                client_writer,
                "200 OK",
                f'{{"status":"ok","backends":{len(pool.backends)},"inflight":{pool.inflight}}}',
            )
            return

        if api_key:
            auth = headers.get("authorization", "")
            if auth != f"Bearer {api_key}":
                await send_simple(client_writer, "401 Unauthorized", '{"error":"unauthorized"}')
                return

        # Rewrite Connection: close on upstream leg so EOF signals clean response end for both SSE & JSON.
        head_lines = raw_head[:-4].split(b"\r\n")
        rewritten = [head_lines[0]]
        for ln in head_lines[1:]:
            k = ln.split(b":", 1)[0].strip().lower()
            if k not in (b"connection", b"proxy-connection"):
                rewritten.append(ln)
        rewritten.append(b"Connection: close")
        out_head = b"\r\n".join(rewritten) + b"\r\n\r\n"

        up_reader = None
        last_err = None
        for idx in pool.pick_order(headers):
            host, port = pool.backends[idx]
            try:
                up_reader, up_writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=5.0)
                chosen = idx
                pool.inflight[idx] += 1
                break
            except Exception as e:
                last_err = e

        if chosen is None or up_reader is None or up_writer is None:
            await send_simple(client_writer, "502 Bad Gateway", f'{{"error":"no healthy backend: {last_err}"}}')
            return

        up_writer.write(out_head)
        await up_writer.drain()

        body_task = asyncio.create_task(relay_body(client_reader, up_writer, clen, is_chunked))
        resp_task = asyncio.create_task(forward_stream(up_reader, client_writer))
        await asyncio.gather(body_task, resp_task)
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError, TimeoutError):
        pass
    except Exception as e:
        try:
            await send_simple(client_writer, "500 Internal Server Error", f'{{"error":"{type(e).__name__}: {e}"}}')
        except Exception:
            pass
    finally:
        if chosen is not None:
            pool.inflight[chosen] = max(0, pool.inflight[chosen] - 1)
        for w in (up_writer, client_writer):
            if w is not None:
                try:
                    w.close()
                    await w.wait_closed()
                except Exception:
                    pass


async def main() -> None:
    listen_host = os.environ.get("LISTEN_HOST", "0.0.0.0")
    listen_port = int(os.environ.get("LISTEN_PORT", "8000"))
    backends = parse_backends(os.environ.get("BACKENDS", "127.0.0.1:8001,127.0.0.1:8002"))
    sticky_header = os.environ.get("STICKY_HEADER", "X-Session-Id")
    api_key = os.environ.get("API_KEY", "")

    pool = BackendPool(backends, sticky_header)
    server = await asyncio.start_server(
        lambda r, w: handle_client(r, w, pool, api_key),
        host=listen_host,
        port=listen_port,
        backlog=512,
    )
    print(
        f"dp2_proxy listening on {listen_host}:{listen_port} -> {backends} "
        f"(sticky={sticky_header or 'disabled'}, auth={'on' if api_key else 'off'})",
        flush=True,
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
