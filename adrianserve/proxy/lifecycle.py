"""Engine subprocess lifecycle manager with writer-priority RW-lock, idle auto-unload, and Game Mode Lock."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import subprocess
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

import aiohttp

from adrianserve.config.manager import ConfigManager
from adrianserve.config.models import ModelRecord, TuningParams
from adrianserve.engines.custom import CustomEngineAdapter
from adrianserve.engines.registry import EngineRegistry
from adrianserve.proxy.store import StateStore

logger = logging.getLogger(__name__)


class GameModeLockedError(RuntimeError):
    """Raised when inference is blocked because Game Mode Lock is enabled."""


class EngineNotConfiguredError(RuntimeError):
    """Raised when no active engine/model is configured for auto-wake."""


class EngineStartError(RuntimeError):
    """Raised when an engine child process fails to launch or pass health checks."""


class ManagedProcess(Protocol):
    """Minimal async subprocess interface (real or mocked in tests)."""

    @property
    def pid(self) -> int: ...

    @property
    def returncode(self) -> int | None: ...

    async def terminate_gracefully(self, timeout: float = 8.0) -> None: ...


class AsyncSubprocessWrapper:
    """Wraps ``asyncio.subprocess.Process`` with pipe draining and graceful shutdown."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self._proc = proc
        self._log_lines: deque[str] = deque(maxlen=200)
        self._drain_tasks: list[asyncio.Task[None]] = []
        try:
            asyncio.get_running_loop()
            if proc.stdout is not None:
                self._drain_tasks.append(
                    asyncio.create_task(self._drain_stream(proc.stdout, "stdout"))
                )
            if proc.stderr is not None:
                self._drain_tasks.append(
                    asyncio.create_task(self._drain_stream(proc.stderr, "stderr"))
                )
        except RuntimeError:
            pass

    async def _drain_stream(self, stream: asyncio.StreamReader, label: str) -> None:
        try:
            while True:
                raw = await stream.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._log_lines.append(f"[{label}] {line}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("Subprocess %s drain ended: %s", label, exc)

    def recent_logs(self, limit: int = 30) -> list[str]:
        """Return up to ``limit`` most recent stdout/stderr lines from the subprocess."""
        if limit <= 0:
            return []
        return list(self._log_lines)[-limit:]

    @property
    def pid(self) -> int:
        return int(self._proc.pid)

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode

    async def terminate_gracefully(self, timeout: float = 8.0) -> None:
        if self._proc.returncode is None:
            try:
                self._proc.terminate()
            except ProcessLookupError:
                pass
            else:
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=timeout)
                except TimeoutError:
                    try:
                        self._proc.kill()
                        await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                    except (ProcessLookupError, TimeoutError):
                        pass

        for task in self._drain_tasks:
            if not task.done():
                task.cancel()
        if self._drain_tasks:
            await asyncio.gather(*self._drain_tasks, return_exceptions=True)
            self._drain_tasks.clear()


ProcessStarter = Callable[[list[str], str, int], Awaitable[ManagedProcess]]
HealthChecker = Callable[[str], Awaitable[bool]]
ModelResolver = Callable[[str], ModelRecord | None]
EventEmitter = Callable[[dict[str, Any]], Awaitable[None] | None]


async def default_process_starter(cmd: list[str], host: str, port: int) -> ManagedProcess:
    """Spawn an engine child process with CREATE_NO_WINDOW on Windows."""
    kwargs: dict[str, Any] = {
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    if cmd and Path(cmd[0]).stem.lower() == "ollama":
        kwargs["env"] = {**os.environ, "OLLAMA_HOST": f"{host}:{port}"}
    proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)
    return AsyncSubprocessWrapper(proc)


async def default_health_checker(base_url: str) -> bool:
    """Probe ``/health`` or ``/v1/models`` on the engine HTTP endpoint."""
    timeout = aiohttp.ClientTimeout(total=2.5)
    base = base_url.rstrip("/")
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                async with session.get(f"{base}/health") as resp:
                    if resp.status == 503:
                        return False
                    if 200 <= resp.status < 400:
                        return True
            except aiohttp.ClientError:
                pass
            try:
                async with session.get(f"{base}/v1/models") as resp:
                    if resp.status < 500:
                        return True
            except aiohttp.ClientError:
                pass
    except (aiohttp.ClientError, TimeoutError, OSError):
        return False
    return False


class WriterPriorityRWLock:
    """Asyncio RW-lock prioritizing writers (hot-swaps) over newly arriving readers."""

    def __init__(self) -> None:
        self._cond = asyncio.Condition()
        self._active_readers = 0
        self._writers_waiting = 0
        self._writer_active = False

    @property
    def active_readers(self) -> int:
        return self._active_readers

    @property
    def writer_active(self) -> bool:
        return self._writer_active

    @contextlib.asynccontextmanager
    async def read_guard(self) -> AsyncIterator[None]:
        async with self._cond:
            while self._writer_active or self._writers_waiting > 0:
                await self._cond.wait()
            self._active_readers += 1
        try:
            yield
        finally:
            async with self._cond:
                self._active_readers = max(0, self._active_readers - 1)
                if self._active_readers == 0:
                    self._cond.notify_all()

    @contextlib.asynccontextmanager
    async def write_guard(self) -> AsyncIterator[None]:
        async with self._cond:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._active_readers > 0:
                    await self._cond.wait()
                self._writer_active = True
            finally:
                self._writers_waiting = max(0, self._writers_waiting - 1)
        try:
            yield
        finally:
            async with self._cond:
                self._writer_active = False
                self._cond.notify_all()


class EngineLifecycleManager:
    """Manages active inference engine child process, RW-lock, idle auto-unload, and Game Mode Lock."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        registry: EngineRegistry,
        store: StateStore | None = None,
        model_resolver: ModelResolver | None = None,
        process_starter: ProcessStarter | None = None,
        health_checker: HealthChecker | None = None,
        on_event: EventEmitter | None = None,
        health_timeout_seconds: float = 90.0,
        health_poll_interval: float = 0.25,
        watchdog_poll_seconds: float = 10.0,
    ) -> None:
        self.config_manager = config_manager
        self.registry = registry
        self.store = store
        self._model_resolver = model_resolver
        self._process_starter = process_starter or default_process_starter
        self._health_checker = health_checker or default_health_checker
        self._on_event = on_event
        self._health_timeout = max(0.2, health_timeout_seconds)
        self._health_poll = max(0.02, health_poll_interval)
        self._watchdog_poll = max(0.05, watchdog_poll_seconds)

        self.rw_lock = WriterPriorityRWLock()
        self._process: ManagedProcess | None = None
        self._state: str = (
            "game_locked" if config_manager.config.lifecycle.game_mode_locked else "stopped"
        )
        self._last_error: str | None = None
        self._last_activity_mono: float = time.monotonic()
        self._started_at_mono: float | None = None
        self._byo_base_url: str | None = None
        self._byo_api_key: str | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._stop_watchdog_event = asyncio.Event()

    def set_model_resolver(self, resolver: ModelResolver) -> None:
        self._model_resolver = resolver

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        res = self._on_event(payload)
        if res is not None:
            await res

    def _audit(self, event: str, action: str, *, actor: str = "system", outcome: str = "ok", detail: str = "") -> None:
        if self.store is not None:
            self.store.record_audit(
                event=event, action=action, actor=actor, source="lifecycle", outcome=outcome, detail=detail
            )

    @property
    def state(self) -> str:
        if self.config_manager.config.lifecycle.game_mode_locked:
            return "game_locked"
        if self._process is not None and self._process.returncode is not None and self._state == "running":
            self._state = "error"
        return self._state

    @property
    def is_running(self) -> bool:
        if self.config_manager.config.lifecycle.game_mode_locked:
            return False
        if self._state == "running" and self._byo_base_url:
            return True
        if self.config_manager.config.active_engine == "byo" and self._state == "running":
            return True
        return self._state == "running" and self._process is not None and self._process.returncode is None

    @property
    def byo_api_key(self) -> str | None:
        return self._byo_api_key

    @property
    def engine_base_url(self) -> str:
        if self._byo_base_url:
            return self._byo_base_url.rstrip("/")
        port = self.config_manager.config.server.engine_port
        return f"http://127.0.0.1:{port}"

    def touch_activity(self) -> None:
        self._last_activity_mono = time.monotonic()

    def idle_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._last_activity_mono)

    def status_snapshot(self) -> dict[str, Any]:
        cfg = self.config_manager.config
        return {
            "idle_unload_minutes": cfg.lifecycle.idle_unload_minutes,
            "game_mode_locked": cfg.lifecycle.game_mode_locked,
            "engine_state": self.state,
            "idle_seconds": round(self.idle_seconds(), 1),
            "pid": self._process.pid if self._process and self._process.returncode is None else None,
            "last_error": self._last_error,
        }

    # --- Watchdog ---

    async def start_watchdog(self) -> None:
        if self._watchdog_task is not None and not self._watchdog_task.done():
            return
        self._stop_watchdog_event.clear()
        self._watchdog_task = asyncio.create_task(
            self._watchdog_loop(), name="adrianserve-idle-watchdog"
        )

    async def stop_watchdog(self) -> None:
        self._stop_watchdog_event.set()
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

    async def check_idle_once(self) -> bool:
        """Evaluate idle auto-unload once; returns True if an unload occurred."""
        cfg = self.config_manager.config
        limit_mins = cfg.lifecycle.idle_unload_minutes
        if limit_mins <= 0 or cfg.lifecycle.game_mode_locked:
            return False
        if not self.is_running:
            return False
        if self.idle_seconds() < limit_mins * 60.0:
            return False
        async with self.rw_lock.write_guard():
            # Re-check under write lock
            if not self.is_running or self.idle_seconds() < limit_mins * 60.0:
                return False
            await self._stop_unlocked(reason="idle_unload")
            self._audit(
                "lifecycle.idle_unload",
                "unload",
                detail=f"Auto-unloaded engine after {limit_mins} min idle.",
            )
            await self._emit({"type": "lifecycle", "state": "stopped", "reason": "idle_unload"})
            return True

    async def _watchdog_loop(self) -> None:
        while not self._stop_watchdog_event.is_set():
            try:
                await self.check_idle_once()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Idle watchdog error: %s", exc)
            try:
                await asyncio.wait_for(
                    self._stop_watchdog_event.wait(), timeout=self._watchdog_poll
                )
            except TimeoutError:
                continue

    # --- Lifecycle transitions ---

    async def _stop_unlocked(self, *, reason: str = "stop") -> None:
        self._state = "unloading"
        proc = self._process
        self._process = None
        if proc is not None:
            await proc.terminate_gracefully()
        self._byo_base_url = None
        self._byo_api_key = None
        self._started_at_mono = None
        self._state = "game_locked" if self.config_manager.config.lifecycle.game_mode_locked else "stopped"
        logger.info("Engine stopped (%s)", reason)

    async def _start_unlocked(
        self,
        *,
        engine_id: str,
        model: ModelRecord,
        tuning: TuningParams,
    ) -> None:
        cfg = self.config_manager.config
        if cfg.lifecycle.game_mode_locked:
            raise GameModeLockedError("Game Mode Lock is enabled; unlock before starting an engine.")

        await self._stop_unlocked(reason="restart_before_start")
        self._state = "starting"
        self._last_error = None

        adapter = self.registry.get(engine_id) if engine_id != "byo" else None
        is_custom_openai = (
            isinstance(adapter, CustomEngineAdapter) and adapter.config.kind == "openai_endpoint"
        )
        if engine_id == "byo" or is_custom_openai:
            raw_url = str(
                model.metadata.get("base_url")
                or (adapter.config.base_url if is_custom_openai and isinstance(adapter, CustomEngineAdapter) else "")
                or model.local_path
                or ""
            ).strip()
            if not raw_url:
                raise EngineStartError("External OpenAI endpoint requires a base_url.")
            norm_url = raw_url.rstrip("/")
            if norm_url.endswith("/v1"):
                norm_url = norm_url[:-3].rstrip("/")
            self._byo_base_url = norm_url
            self._byo_api_key = (
                self.config_manager.get_secret(f"custom_engine_key:{engine_id}")
                if is_custom_openai
                else None
            )
            ok = await self._health_checker(self._byo_base_url)
            if not ok:
                self._byo_base_url = None
                self._byo_api_key = None
                self._state = "error"
                self._last_error = f"Endpoint {norm_url} failed health check."
                raise EngineStartError(self._last_error)
            self._state = "running"
            self._started_at_mono = time.monotonic()
            self.touch_activity()
            return

        if adapter is None:
            adapter = self.registry.get(engine_id)
        if engine_id == "ollama" and self._process_starter is default_process_starter:
            raw_ollama = (os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
            existing_url = (
                raw_ollama
                if raw_ollama.startswith(("http://", "https://"))
                else f"http://{raw_ollama}"
            ).rstrip("/")
            if await self._health_checker(existing_url):
                self._byo_base_url = existing_url
                self._state = "running"
                self._started_at_mono = time.monotonic()
                self.touch_activity()
                return
        engines_dir = Path(cfg.storage.engines_dir or (self.config_manager.data_dir / "engines"))
        host = "127.0.0.1"
        port = cfg.server.engine_port

        cmd = adapter.build_launch_command(model, tuning, host, port, engines_dir)
        try:
            proc = await self._process_starter(cmd, host, port)
        except Exception as exc:
            self._state = "error"
            self._last_error = f"Failed to spawn {engine_id}: {exc}"
            raise EngineStartError(self._last_error) from exc

        self._process = proc
        base_url = f"http://{host}:{port}"
        deadline = time.monotonic() + self._health_timeout
        healthy = False
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                self._state = "error"
                tail = ""
                if hasattr(proc, "recent_logs"):
                    logs = proc.recent_logs(3)  # type: ignore[attr-defined]
                    if logs:
                        tail = " | " + " ; ".join(logs)
                self._last_error = (
                    f"Engine {engine_id} exited prematurely with code {proc.returncode}.{tail}"
                )
                self._process = None
                raise EngineStartError(self._last_error)
            if await self._health_checker(base_url):
                healthy = True
                break
            await asyncio.sleep(self._health_poll)

        if not healthy:
            await self._stop_unlocked(reason="health_timeout")
            self._state = "error"
            self._last_error = f"Engine {engine_id} did not pass health check within {self._health_timeout}s."
            raise EngineStartError(self._last_error)

        self._state = "running"
        self._started_at_mono = time.monotonic()
        self.touch_activity()

    async def activate(
        self,
        *,
        engine_id: str,
        model: ModelRecord,
        tuning: TuningParams | None = None,
        actor: str = "user",
    ) -> dict[str, Any]:
        """Persist active engine/model and start (or hot-swap) the engine under write lock."""
        async with self.rw_lock.write_guard():
            cfg = self.config_manager.config.model_copy(deep=True)
            if cfg.lifecycle.game_mode_locked:
                raise GameModeLockedError("Cannot activate engine while Game Mode Lock is active.")
            cfg.active_engine = engine_id
            cfg.active_model_id = model.id
            if tuning is not None:
                cfg.tuning = tuning
            self.config_manager.save(cfg)
            await self._start_unlocked(engine_id=engine_id, model=model, tuning=cfg.tuning)
            self._audit(
                "engine.activate",
                "activate",
                actor=actor,
                detail=f"{engine_id} -> {model.id}",
            )
            await self._emit(
                {
                    "type": "lifecycle",
                    "state": "running",
                    "active_engine": engine_id,
                    "active_model": model.id,
                }
            )
            return self.status_snapshot()

    async def restart_with_config(self, *, actor: str = "system") -> dict[str, Any]:
        """Hot-restart the currently configured engine/model under writer-priority lock."""
        async with self.rw_lock.write_guard():
            cfg = self.config_manager.config
            if not cfg.active_engine or not cfg.active_model_id:
                return self.status_snapshot()
            if cfg.lifecycle.game_mode_locked:
                raise GameModeLockedError("Game Mode Lock is active.")
            model = self._model_resolver(cfg.active_model_id) if self._model_resolver else None
            if model is None:
                raise EngineNotConfiguredError(
                    f"Active model {cfg.active_model_id!r} could not be resolved locally."
                )
            await self._start_unlocked(
                engine_id=cfg.active_engine, model=model, tuning=cfg.tuning
            )
            self._audit(
                "engine.restart",
                "hot_swap",
                actor=actor,
                detail=f"Restarted {cfg.active_engine} ({model.id})",
            )
            return self.status_snapshot()

    async def stop(self, *, actor: str = "user", reason: str = "manual_stop") -> dict[str, Any]:
        """Stop any running engine subprocess under write lock."""
        async with self.rw_lock.write_guard():
            await self._stop_unlocked(reason=reason)
            self._audit("engine.stop", reason, actor=actor)
            await self._emit({"type": "lifecycle", "state": self.state, "reason": reason})
            return self.status_snapshot()

    async def set_game_mode(self, locked: bool, *, actor: str = "user") -> dict[str, Any]:
        """Enable or disable Game Mode Lock (immediately stops engine when locking)."""
        async with self.rw_lock.write_guard():
            cfg = self.config_manager.config.model_copy(deep=True)
            cfg.lifecycle.game_mode_locked = bool(locked)
            self.config_manager.save(cfg)
            if locked:
                await self._stop_unlocked(reason="game_mode_lock")
                self._state = "game_locked"
            else:
                self._state = "stopped"
            self._audit(
                "lifecycle.game_mode",
                "lock" if locked else "unlock",
                actor=actor,
                detail=f"game_mode_locked={locked}",
            )
            await self._emit(
                {"type": "lifecycle", "state": self.state, "game_mode_locked": bool(locked)}
            )
            return self.status_snapshot()

    async def set_idle_unload(self, minutes: int, *, actor: str = "user") -> dict[str, Any]:
        """Update idle auto-unload timeout in minutes (0 disables)."""
        async with self.rw_lock.write_guard():
            safe_mins = max(0, min(1440, int(minutes)))
            cfg = self.config_manager.config.model_copy(deep=True)
            cfg.lifecycle.idle_unload_minutes = safe_mins
            self.config_manager.save(cfg)
            self._audit(
                "lifecycle.idle_unload_config",
                "update",
                actor=actor,
                detail=f"idle_unload_minutes={safe_mins}",
            )
            return self.status_snapshot()

    async def ensure_ready_for_inference(self) -> str:
        """Ensure engine is running (auto-waking from idle unload) and return base URL."""
        cfg = self.config_manager.config
        if cfg.lifecycle.game_mode_locked:
            raise GameModeLockedError("Game Mode Lock is active; inference requests return 503.")
        self.touch_activity()
        if self.is_running:
            return self.engine_base_url

        async with self.rw_lock.write_guard():
            cfg = self.config_manager.config
            if cfg.lifecycle.game_mode_locked:
                raise GameModeLockedError("Game Mode Lock is active.")
            if self.is_running:
                self.touch_activity()
                return self.engine_base_url
            if not cfg.active_engine or not cfg.active_model_id:
                raise EngineNotConfiguredError("No active engine or model configured.")
            model = self._model_resolver(cfg.active_model_id) if self._model_resolver else None
            if model is None:
                raise EngineNotConfiguredError(
                    f"Active model {cfg.active_model_id!r} is not installed locally."
                )
            await self._start_unlocked(
                engine_id=cfg.active_engine, model=model, tuning=cfg.tuning
            )
            self._audit(
                "lifecycle.auto_wake",
                "wake",
                detail=f"Woke {cfg.active_engine} ({model.id}) on incoming inference request.",
            )
            await self._emit(
                {
                    "type": "lifecycle",
                    "state": "running",
                    "reason": "auto_wake",
                    "active_engine": cfg.active_engine,
                    "active_model": model.id,
                }
            )
            return self.engine_base_url
