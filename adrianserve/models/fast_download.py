"""High-throughput HTTP Range segmented parallel downloader with pause/resume support."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import aiohttp

_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.IGNORECASE)


@dataclass(slots=True)
class DownloadProgress:
    """Snapshot reported during an active file transfer."""

    downloaded_bytes: int
    total_bytes: int
    speed_bps: float
    eta_seconds: float | None
    active_connections: int


@dataclass(slots=True)
class DownloadResult:
    """Outcome of a single file download operation."""

    status: Literal["completed", "paused", "cancelled"]
    downloaded_bytes: int
    total_bytes: int
    active_connections: int


ProgressHook = Callable[[DownloadProgress], Awaitable[None] | None]
StopChecker = Callable[[], Literal["pause", "cancel"] | None]


class _SlidingSpeedMeter:
    """Monotonic sliding-window bandwidth estimator over the last ``window_seconds``."""

    def __init__(self, window_seconds: float = 3.0) -> None:
        self.window = max(0.5, window_seconds)
        self._samples: deque[tuple[float, int]] = deque()
        self._started = time.monotonic()

    def add(self, nbytes: int, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        if nbytes > 0:
            self._samples.append((ts, nbytes))
        cutoff = ts - self.window
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        return self.speed(ts)

    def speed(self, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        if not self._samples:
            return 0.0
        total = sum(b for _, b in self._samples)
        span = max(0.15, ts - max(self._started, self._samples[0][0]))
        return total / span


def create_fast_session(
    *,
    connections: int = 6,
    total_timeout: float = 3600.0,
) -> aiohttp.ClientSession:
    """Create a tuned ``aiohttp.ClientSession`` for multi-connection downloads."""
    conns = max(1, min(16, int(connections)))
    connector = aiohttp.TCPConnector(
        limit=max(16, conns * 2),
        limit_per_host=max(12, conns * 2),
        ttl_dns_cache=300,
    )
    timeout = aiohttp.ClientTimeout(
        total=total_timeout,
        connect=20.0,
        sock_read=45.0,
    )
    return aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
        read_bufsize=1024 * 1024,
        trust_env=True,
    )


async def _emit_progress(hook: ProgressHook | None, snap: DownloadProgress) -> None:
    if hook is None:
        return
    res = hook(snap)
    if res is not None:
        await res


def _build_chunks(total_bytes: int, connections: int, chunk_size: int) -> list[tuple[int, int, int]]:
    """Split ``total_bytes`` into balanced byte-range chunks for work-stealing workers."""
    desired_chunks = max(connections * 3, min(128, math.ceil(total_bytes / (8 * 1024 * 1024))))
    min_span = max(32 * 1024, min(chunk_size, total_bytes // max(1, connections)))
    span = max(min_span, min(16 * 1024 * 1024, math.ceil(total_bytes / max(1, desired_chunks))))
    chunks: list[tuple[int, int, int]] = []
    pos = 0
    idx = 0
    while pos < total_bytes:
        end = min(total_bytes - 1, pos + span - 1)
        chunks.append((idx, pos, end))
        pos = end + 1
        idx += 1
    return chunks


def _ranges_sidecar(part_path: Path) -> Path:
    return part_path.with_name(f"{part_path.name}.ranges.json")


def _load_ranges_state(ranges_path: Path, part_path: Path, total_bytes: int, chunk_count: int) -> set[int]:
    if not (ranges_path.is_file() and part_path.is_file()):
        return set()
    try:
        if part_path.stat().st_size != total_bytes:
            return set()
        data = json.loads(ranges_path.read_text(encoding="utf-8"))
        if int(data.get("total_bytes", -1)) != total_bytes:
            return set()
        if int(data.get("chunk_count", -1)) != chunk_count:
            return set()
        return {int(x) for x in data.get("completed", [])}
    except (OSError, ValueError, TypeError):
        return set()


def _save_ranges_state(ranges_path: Path, total_bytes: int, chunk_count: int, completed: set[int]) -> None:
    payload = {
        "total_bytes": total_bytes,
        "chunk_count": chunk_count,
        "completed": sorted(completed),
    }
    ranges_path.write_text(json.dumps(payload), encoding="utf-8")


async def _stream_single_response(
    resp: aiohttp.ClientResponse,
    part_path: Path,
    *,
    start_offset: int,
    append: bool,
    known_total: int,
    chunk_size: int,
    speed_meter: _SlidingSpeedMeter,
    should_stop: StopChecker | None,
    on_progress: ProgressHook | None,
) -> DownloadResult:
    """Stream an already-open ``ClientResponse`` to ``part_path``."""
    total = known_total
    if total <= 0:
        content_len = int(resp.headers.get("Content-Length", "0") or 0)
        if content_len > 0:
            total = start_offset + content_len if append else content_len

    downloaded = start_offset if append else 0
    last_emit = 0.0
    mode = "ab" if append else "wb"
    fh = part_path.open(mode)
    try:
        async for chunk in resp.content.iter_chunked(chunk_size):
            if should_stop is not None:
                sig = should_stop()
                if sig == "cancel":
                    return DownloadResult(
                        status="cancelled",
                        downloaded_bytes=downloaded,
                        total_bytes=total,
                        active_connections=1,
                    )
                if sig == "pause":
                    return DownloadResult(
                        status="paused",
                        downloaded_bytes=downloaded,
                        total_bytes=total,
                        active_connections=1,
                    )
            if not chunk:
                continue
            fh.write(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            speed = speed_meter.add(len(chunk), now)
            if last_emit == 0.0 or now - last_emit >= 0.2 or (total > 0 and downloaded >= total):
                last_emit = now
                eta = (max(0, total - downloaded) / speed) if (total > 0 and speed > 1.0) else None
                await _emit_progress(
                    on_progress,
                    DownloadProgress(
                        downloaded_bytes=downloaded,
                        total_bytes=total,
                        speed_bps=round(speed, 1),
                        eta_seconds=round(eta, 1) if eta is not None else None,
                        active_connections=1,
                    ),
                )
        fh.flush()
    finally:
        fh.close()

    return DownloadResult(
        status="completed",
        downloaded_bytes=downloaded,
        total_bytes=total or downloaded,
        active_connections=1,
    )


async def _download_parallel_ranges(
    client: aiohttp.ClientSession,
    *,
    original_url: str,
    resolved_url: str,
    part_path: Path,
    ranges_path: Path,
    total_bytes: int,
    headers: dict[str, str],
    proxy: str | None,
    connections: int,
    chunk_size: int,
    max_segment_retries: int,
    should_stop: StopChecker | None,
    on_progress: ProgressHook | None,
) -> DownloadResult:
    """Download ``total_bytes`` into ``part_path`` across concurrent HTTP Range streams."""
    chunks = _build_chunks(total_bytes, connections, chunk_size)
    completed = _load_ranges_state(ranges_path, part_path, total_bytes, len(chunks))

    if not completed:
        with part_path.open("wb") as pre:
            if total_bytes > 0:
                pre.seek(total_bytes - 1)
                pre.write(b"\x00")
        _save_ranges_state(ranges_path, total_bytes, len(chunks), completed)

    pending: asyncio.Queue[tuple[int, int, int]] = asyncio.Queue()
    downloaded = 0
    for idx, start, end in chunks:
        if idx in completed:
            downloaded += end - start + 1
        else:
            pending.put_nowait((idx, start, end))

    if pending.empty():
        ranges_path.unlink(missing_ok=True)
        return DownloadResult(
            status="completed",
            downloaded_bytes=total_bytes,
            total_bytes=total_bytes,
            active_connections=1,
        )

    num_workers = max(1, min(connections, pending.qsize()))
    speed_meter = _SlidingSpeedMeter()
    stop_reason: Literal["pause", "cancel"] | None = None
    last_emit = 0.0
    chunks_since_save = 0

    await _emit_progress(
        on_progress,
        DownloadProgress(
            downloaded_bytes=downloaded,
            total_bytes=total_bytes,
            speed_bps=0.0,
            eta_seconds=None,
            active_connections=num_workers,
        ),
    )

    fh = part_path.open("r+b")
    try:

        async def _worker() -> None:
            nonlocal downloaded, stop_reason, last_emit, chunks_since_save
            active_url = resolved_url
            while stop_reason is None:
                if should_stop is not None:
                    sig = should_stop()
                    if sig is not None:
                        stop_reason = sig
                        return
                try:
                    c_idx, c_start, c_end = pending.get_nowait()
                except asyncio.QueueEmpty:
                    return

                cur = c_start
                last_exc: Exception | None = None
                for attempt in range(max_segment_retries + 1):
                    if stop_reason is not None:
                        return
                    if should_stop is not None:
                        sig = should_stop()
                        if sig is not None:
                            stop_reason = sig
                            return

                    req_url = original_url if attempt >= 2 else active_url
                    seg_headers = {**headers, "Range": f"bytes={cur}-{c_end}"}
                    try:
                        async with client.get(req_url, headers=seg_headers, proxy=proxy) as resp:
                            if resp.status in (401, 403, 410) and active_url != original_url:
                                active_url = original_url
                                raise aiohttp.ClientResponseError(
                                    resp.request_info,
                                    resp.history,
                                    status=resp.status,
                                    message="CDN URL expired; refreshing upstream redirect",
                                )
                            if resp.status != 206:
                                resp.raise_for_status()
                                raise aiohttp.ClientError(
                                    f"Expected HTTP 206 Partial Content for range {cur}-{c_end}, got {resp.status}"
                                )

                            read_step = min(chunk_size, 512 * 1024)
                            async for data in resp.content.iter_chunked(read_step):
                                if should_stop is not None:
                                    sig = should_stop()
                                    if sig is not None:
                                        stop_reason = sig
                                        return
                                if not data:
                                    continue
                                max_allowed = (c_end - cur) + 1
                                if max_allowed <= 0:
                                    break
                                if len(data) > max_allowed:
                                    data = data[:max_allowed]

                                fh.seek(cur)
                                fh.write(data)
                                n = len(data)
                                cur += n
                                downloaded += n

                                now = time.monotonic()
                                speed = speed_meter.add(n, now)
                                if (
                                    last_emit == 0.0
                                    or now - last_emit >= 0.2
                                    or downloaded >= total_bytes
                                ):
                                    last_emit = now
                                    eta = (
                                        max(0, total_bytes - downloaded) / speed
                                        if speed > 1.0 and downloaded < total_bytes
                                        else None
                                    )
                                    await _emit_progress(
                                        on_progress,
                                        DownloadProgress(
                                            downloaded_bytes=min(total_bytes, downloaded),
                                            total_bytes=total_bytes,
                                            speed_bps=round(speed, 1),
                                            eta_seconds=round(eta, 1) if eta is not None else None,
                                            active_connections=num_workers,
                                        ),
                                    )
                        if cur > c_end:
                            completed.add(c_idx)
                            chunks_since_save += 1
                            if chunks_since_save >= 4:
                                chunks_since_save = 0
                                _save_ranges_state(ranges_path, total_bytes, len(chunks), completed)
                            last_exc = None
                            break
                        last_exc = aiohttp.ClientError(
                            f"Truncated range segment {c_idx}: stopped at {cur}/{c_end}"
                        )
                    except (aiohttp.ClientError, TimeoutError, OSError) as exc:
                        last_exc = exc
                        if attempt < max_segment_retries and stop_reason is None:
                            await asyncio.sleep(0.4 * (attempt + 1))

                if last_exc is not None:
                    raise last_exc

        workers = [asyncio.create_task(_worker()) for _ in range(num_workers)]
        try:
            await asyncio.gather(*workers)
        except Exception:
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            with contextlib.suppress(OSError):
                _save_ranges_state(ranges_path, total_bytes, len(chunks), completed)
            raise
        finally:
            with contextlib.suppress(OSError):
                fh.flush()
    finally:
        fh.close()

    if stop_reason == "cancel":
        ranges_path.unlink(missing_ok=True)
        return DownloadResult(
            status="cancelled",
            downloaded_bytes=downloaded,
            total_bytes=total_bytes,
            active_connections=num_workers,
        )
    if stop_reason == "pause":
        _save_ranges_state(ranges_path, total_bytes, len(chunks), completed)
        return DownloadResult(
            status="paused",
            downloaded_bytes=downloaded,
            total_bytes=total_bytes,
            active_connections=num_workers,
        )

    ranges_path.unlink(missing_ok=True)
    return DownloadResult(
        status="completed",
        downloaded_bytes=total_bytes,
        total_bytes=total_bytes,
        active_connections=num_workers,
    )


async def fast_download_file(
    client: aiohttp.ClientSession,
    url: str,
    part_path: Path,
    *,
    headers: dict[str, str] | None = None,
    proxy: str | None = None,
    connections: int = 6,
    min_parallel_bytes: int = 4 * 1024 * 1024,
    chunk_size: int = 1024 * 1024,
    max_segment_retries: int = 4,
    expected_size: int = 0,
    should_stop: StopChecker | None = None,
    on_progress: ProgressHook | None = None,
) -> DownloadResult:
    """Download ``url`` into ``part_path`` using parallel HTTP Ranges when supported."""
    part_path.parent.mkdir(parents=True, exist_ok=True)
    ranges_path = _ranges_sidecar(part_path)
    base_headers = dict(headers or {})
    speed_meter = _SlidingSpeedMeter()

    if should_stop is not None:
        sig = should_stop()
        if sig == "cancel":
            return DownloadResult(
                status="cancelled", downloaded_bytes=0, total_bytes=expected_size, active_connections=1
            )
        if sig == "pause":
            return DownloadResult(
                status="paused", downloaded_bytes=0, total_bytes=expected_size, active_connections=1
            )

    # Legacy single-stream resume if a plain .part file exists without .ranges.json
    if part_path.exists() and not ranges_path.exists():
        existing_bytes = part_path.stat().st_size
        if existing_bytes > 0:
            req_headers = {**base_headers, "Range": f"bytes={existing_bytes}-"}
            async with client.get(url, headers=req_headers, proxy=proxy) as resp:
                if resp.status == 416:
                    if expected_size > 0 and existing_bytes == expected_size:
                        return DownloadResult(
                            status="completed",
                            downloaded_bytes=existing_bytes,
                            total_bytes=expected_size,
                            active_connections=1,
                        )
                    part_path.unlink(missing_ok=True)
                else:
                    resp.raise_for_status()
                    is_partial = resp.status == 206
                    return await _stream_single_response(
                        resp,
                        part_path,
                        start_offset=existing_bytes if is_partial else 0,
                        append=is_partial,
                        known_total=expected_size,
                        chunk_size=chunk_size,
                        speed_meter=speed_meter,
                        should_stop=should_stop,
                        on_progress=on_progress,
                    )

    # Probe with Range: bytes=0-0 (avoids extra round-trip when server returns 200 or full 206)
    probe_headers = {**base_headers, "Range": "bytes=0-0"} if connections > 1 else dict(base_headers)
    async with client.get(url, headers=probe_headers, proxy=proxy) as probe_resp:
        if probe_resp.status == 200:
            return await _stream_single_response(
                probe_resp,
                part_path,
                start_offset=0,
                append=False,
                known_total=expected_size,
                chunk_size=chunk_size,
                speed_meter=speed_meter,
                should_stop=should_stop,
                on_progress=on_progress,
            )

        if probe_resp.status == 206:
            cr = str(probe_resp.headers.get("Content-Range", ""))
            match = _CONTENT_RANGE_RE.search(cr)
            if match:
                r_start = int(match.group(1))
                r_end = int(match.group(2))
                r_total = int(match.group(3)) if match.group(3) != "*" else expected_size

                # Naive test servers ignore '-0' and send bytes 0-(total-1)/total
                if r_start == 0 and r_end > 0 and (r_total == 0 or r_end + 1 >= r_total):
                    return await _stream_single_response(
                        probe_resp,
                        part_path,
                        start_offset=0,
                        append=False,
                        known_total=r_total or expected_size,
                        chunk_size=chunk_size,
                        speed_meter=speed_meter,
                        should_stop=should_stop,
                        on_progress=on_progress,
                    )

                if r_start == 0 and r_end == 0 and r_total >= min_parallel_bytes and connections > 1:
                    resolved_url = str(probe_resp.url)
                    # Close probe response before opening parallel Range connections
                    await probe_resp.release()
                    return await _download_parallel_ranges(
                        client,
                        original_url=url,
                        resolved_url=resolved_url,
                        part_path=part_path,
                        ranges_path=ranges_path,
                        total_bytes=r_total,
                        headers=base_headers,
                        proxy=proxy,
                        connections=connections,
                        chunk_size=chunk_size,
                        max_segment_retries=max_segment_retries,
                        should_stop=should_stop,
                        on_progress=on_progress,
                    )

        elif probe_resp.status != 416:
            probe_resp.raise_for_status()

    # Fallback plain single-stream GET (e.g. Range rejected 416 or file < min_parallel_bytes)
    async with client.get(url, headers=base_headers, proxy=proxy) as fallback_resp:
        fallback_resp.raise_for_status()
        return await _stream_single_response(
            fallback_resp,
            part_path,
            start_offset=0,
            append=False,
            known_total=expected_size,
            chunk_size=chunk_size,
            speed_meter=speed_meter,
            should_stop=should_stop,
            on_progress=on_progress,
        )
