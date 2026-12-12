"""Background telemetry sampler keeping a 60-sample GPU/RAM/CPU ring buffer."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from datetime import UTC, datetime

import psutil
from pydantic import BaseModel

from adrianserve.hardware.prober import CommandRunner, default_command_runner

logger = logging.getLogger(__name__)


class TelemetrySample(BaseModel):
    """Single point-in-time GPU, RAM, and CPU telemetry reading."""

    timestamp: str
    gpu_used_mib: int = 0
    gpu_free_mib: int = 0
    gpu_total_mib: int = 0
    gpu_util_pct: float = 0.0
    gpu_temp_c: float | None = None
    ram_used_mib: int = 0
    ram_total_mib: int = 0
    cpu_pct: float = 0.0


def parse_nvidia_telemetry(stdout: str) -> tuple[int, int, int, float, float | None]:
    """Parse ``nvidia-smi --query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu``."""
    used_sum = 0
    free_sum = 0
    total_sum = 0
    util_vals: list[float] = []
    temps: list[float] = []

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            used_sum += int(float(parts[0]))
            free_sum += int(float(parts[1]))
            total_sum += int(float(parts[2]))
            util_vals.append(float(parts[3]))
            if len(parts) >= 5 and parts[4] not in {"", "N/A", "[N/A]"}:
                temps.append(float(parts[4]))
        except ValueError:
            continue

    avg_util = sum(util_vals) / len(util_vals) if util_vals else 0.0
    max_temp = max(temps) if temps else None
    return used_sum, free_sum, total_sum, round(avg_util, 1), max_temp


class TelemetrySampler:
    """Asyncio background sampler maintaining a 60-sample ring buffer."""

    def __init__(
        self,
        *,
        interval_seconds: float = 2.0,
        maxlen: int = 60,
        runner: CommandRunner | None = None,
    ) -> None:
        self._interval = max(0.2, interval_seconds)
        self._buffer: deque[TelemetrySample] = deque(maxlen=maxlen)
        self._runner = runner or default_command_runner
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def sample_once_sync(self) -> TelemetrySample:
        """Collect one telemetry sample synchronously and push into the ring buffer."""
        gpu_used = 0
        gpu_free = 0
        gpu_total = 0
        gpu_util = 0.0
        gpu_temp: float | None = None

        rc, out, _ = self._runner(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ]
        )
        if rc == 0 and out.strip():
            gpu_used, gpu_free, gpu_total, gpu_util, gpu_temp = parse_nvidia_telemetry(out)

        vm = psutil.virtual_memory()
        ram_used_mib = int(vm.used // (1024 * 1024))
        ram_total_mib = int(vm.total // (1024 * 1024))
        cpu_pct = float(psutil.cpu_percent(interval=None))

        sample = TelemetrySample(
            timestamp=datetime.now(UTC).isoformat(),
            gpu_used_mib=gpu_used,
            gpu_free_mib=gpu_free,
            gpu_total_mib=gpu_total,
            gpu_util_pct=gpu_util,
            gpu_temp_c=gpu_temp,
            ram_used_mib=ram_used_mib,
            ram_total_mib=ram_total_mib,
            cpu_pct=round(cpu_pct, 1),
        )
        self._buffer.append(sample)
        return sample

    async def sample_once(self) -> TelemetrySample:
        """Collect one sample asynchronously."""
        return await asyncio.to_thread(self.sample_once_sync)

    async def start(self) -> None:
        """Start background sampling loop (idempotent)."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="adrianserve-telemetry")

    async def stop(self) -> None:
        """Stop background sampling loop gracefully."""
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.sample_once()
            except (OSError, RuntimeError, ValueError) as exc:
                logger.debug("Telemetry sample failed: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval)
            except TimeoutError:
                continue

    def latest(self) -> TelemetrySample | None:
        """Return the most recent sample, or None if not yet sampled."""
        return self._buffer[-1] if self._buffer else None

    def history(self) -> list[TelemetrySample]:
        """Return all buffered samples oldest-first."""
        return list(self._buffer)
