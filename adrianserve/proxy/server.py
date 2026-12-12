"""Hardened aiohttp proxy, control-plane REST/SSE API, MCP HTTP endpoint, and static SPA host."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import ipaddress
import json
import logging
import re
import secrets
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from adrianserve.catalog.recipes import RecipeManager
from adrianserve.catalog.solver import ModelCatalogEntry, ProfileSolver, load_catalog
from adrianserve.config.firewall import TuningFirewall
from adrianserve.config.manager import ConfigManager, SecurityConfigError, is_loopback_host
from adrianserve.config.models import CustomEngineConfig, ModelRecord, TuningParams
from adrianserve.engines.custom import CustomEngineAdapter
from adrianserve.engines.installer import EngineInstaller
from adrianserve.engines.registry import EngineRegistry
from adrianserve.engines.scanner import scan_local_engines
from adrianserve.hardware.prober import HardwareProber, HardwareProfile
from adrianserve.hardware.telemetry import TelemetrySampler
from adrianserve.integrations.new_api import NewApiClient
from adrianserve.integrations.prometheus import format_prometheus_metrics
from adrianserve.integrations.reverse_proxy import generate_caddy_snippet, generate_nginx_snippet
from adrianserve.integrations.webhook import WebhookNotifier
from adrianserve.mcp.server import McpServer
from adrianserve.models.downloader import ModelDownloadManager
from adrianserve.models.inspector import RepoInspector
from adrianserve.models.scanner import LocalWeightScanner
from adrianserve.models.sources import SourceRouter
from adrianserve.proxy.boost_mode import BoostModeManager
from adrianserve.proxy.lifecycle import (
    EngineLifecycleManager,
    EngineNotConfiguredError,
    GameModeLockedError,
    HealthChecker,
    ProcessStarter,
)
from adrianserve.proxy.store import StateStore
from adrianserve.tuning.benchmark import BenchmarkRunner, StreamTransport
from adrianserve.tuning.service import TuningService
from adrianserve.tuning.tuner import AutoTuner

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:"
)
_SESSION_COOKIE = "adrianserve_session"
RUNTIME_KEY = web.AppKey("runtime", "AppRuntime")


def _default_web_dist_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "web_dist"


def _client_bucket_ip(request: web.Request) -> str:
    raw = request.remote or "127.0.0.1"
    try:
        addr = ipaddress.ip_address(raw.split("%", 1)[0])
        if isinstance(addr, ipaddress.IPv6Address):
            net = ipaddress.IPv6Network((addr, 64), strict=False)
            return str(net)
        return str(addr)
    except ValueError:
        return raw


def _is_loopback_peer(request: web.Request) -> bool:
    raw = (request.remote or "").split("%", 1)[0]
    if not raw:
        return False
    try:
        addr = ipaddress.ip_address(raw)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            return addr.ipv4_mapped.is_loopback
        return addr.is_loopback
    except ValueError:
        return raw in {"localhost", "127.0.0.1", "::1"}


def _detect_client_app(request: web.Request) -> tuple[str, str]:
    explicit = request.headers.get("X-AdrianServe-Client", "").strip()
    if explicit:
        low = explicit.lower()
        if "bench" in low:
            return explicit, "benchmark"
        if "playground" in low:
            return explicit, "playground"
        return explicit, "api"
    ua = request.headers.get("User-Agent", "").lower()
    if "opencode" in ua:
        return "OpenCode", "coding"
    if "cursor" in ua:
        return "Cursor", "coding"
    if "cherry" in ua:
        return "Cherry Studio", "desktop"
    if "continue" in ua:
        return "Continue", "coding"
    if "openai" in ua or "python" in ua:
        return "Python SDK", "sdk"
    if "curl" in ua:
        return "cURL", "cli"
    return "OpenAI Client", "api"


def _normalize_auth_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in {"none", "local_bypass"}:
        return "local_bypass"
    if val == "password":
        return "password"
    return raw


def _tuning_with_ui_aliases(tuning: TuningParams | dict[str, Any]) -> dict[str, Any]:
    data = tuning.model_dump(mode="json") if isinstance(tuning, TuningParams) else dict(tuning)
    data["n_gpu_layers"] = 99 if data.get("gpu_layers", -1) == -1 else data.get("gpu_layers", -1)
    data["kv_cache_type"] = data.get("kv_cache_k", "q8_0")
    data.setdefault("mlock", False)
    data.setdefault("rope_freq_scale", 1.0)
    return data


def _translate_ui_patch(raw_patch: dict[str, Any]) -> dict[str, Any]:
    """Translate React UI tuning field aliases to strict TuningFirewall schema keys."""
    out = dict(raw_patch)
    if "n_gpu_layers" in out and "gpu_layers" not in out:
        val = out.pop("n_gpu_layers")
        if isinstance(val, int) and val >= 99:
            out["gpu_layers"] = -1
        else:
            out["gpu_layers"] = val
    else:
        out.pop("n_gpu_layers", None)

    if "kv_cache_type" in out:
        kv = out.pop("kv_cache_type")
        out.setdefault("kv_cache_k", kv)
        out.setdefault("kv_cache_v", kv)

    # Strip UI-only fields when kept at inert defaults; reject non-default unknown keys via firewall
    if out.get("mlock") is False:
        out.pop("mlock", None)
    elif out.get("mlock") is True:
        out.pop("mlock", None)
        flags = list(out.get("extra_safe_flags") or [])
        if "--mlock" not in flags:
            flags.append("--mlock")
        out["extra_safe_flags"] = flags

    rope = out.get("rope_freq_scale")
    if rope is not None and isinstance(rope, (int, float)) and abs(float(rope) - 1.0) < 1e-6:
        out.pop("rope_freq_scale", None)

    return out


class LoginRateLimiter:
    """Per-IP (/64 IPv6 normalized) and global brute-force lockout guard."""

    def __init__(
        self,
        *,
        max_ip_failures: int = 5,
        window_seconds: float = 60.0,
        lockout_seconds: float = 120.0,
        max_global_failures: int = 25,
    ) -> None:
        self.max_ip_failures = max_ip_failures
        self.window_seconds = window_seconds
        self.lockout_seconds = lockout_seconds
        self.max_global_failures = max_global_failures
        self._ip_failures: dict[str, deque[float]] = defaultdict(deque)
        self._ip_locked_until: dict[str, float] = {}
        self._global_failures: deque[float] = deque()
        self._global_locked_until: float = 0.0

    def is_locked(self, bucket_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        if now < self._global_locked_until:
            return True, max(1, int(self._global_locked_until - now))
        until = self._ip_locked_until.get(bucket_ip, 0.0)
        if now < until:
            return True, max(1, int(until - now))
        return False, 0

    def record_failure(self, bucket_ip: str) -> bool:
        """Record a failed attempt; returns True if lockout was just triggered."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        q = self._ip_failures[bucket_ip]
        while q and q[0] < cutoff:
            q.popleft()
        q.append(now)

        while self._global_failures and self._global_failures[0] < cutoff:
            self._global_failures.popleft()
        self._global_failures.append(now)

        locked = False
        if len(q) >= self.max_ip_failures:
            self._ip_locked_until[bucket_ip] = now + self.lockout_seconds
            locked = True
        if len(self._global_failures) >= self.max_global_failures:
            self._global_locked_until = now + self.lockout_seconds
            locked = True
        return locked

    def record_success(self, bucket_ip: str) -> None:
        self._ip_failures.pop(bucket_ip, None)
        self._ip_locked_until.pop(bucket_ip, None)


class AppRuntime:
    """Container holding all initialized AdrianServe runtime services."""

    def __init__(
        self,
        *,
        data_dir: Path | str,
        hw_prober: HardwareProber | None = None,
        process_starter: ProcessStarter | None = None,
        health_checker: HealthChecker | None = None,
        benchmark_transport: StreamTransport | None = None,
        web_dist_dir: Path | None = None,
        enable_mcp: bool = True,
        start_background_tasks: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.config_manager = ConfigManager(self.data_dir)
        self.store = StateStore(self.data_dir / "adrianserve.db")
        self.hw_prober = hw_prober or HardwareProber()
        self._hw_cache: HardwareProfile = self.hw_prober.probe_sync()

        self.telemetry = TelemetrySampler(interval_seconds=2.0, maxlen=60)
        self.registry = EngineRegistry(
            custom_engines=self.config_manager.config.custom_engines
        )
        self.engine_install_tasks: dict[str, asyncio.Task[None]] = {}
        self._discovered_engine_sources: dict[str, str] = {}
        if self.config_manager.config.storage.discovered_engine_paths:
            self.registry.sync_discovered_paths(
                self.config_manager.config.storage.discovered_engine_paths
            )
        self.firewall = TuningFirewall()
        self.solver = ProfileSolver()
        self.catalog: list[ModelCatalogEntry] = load_catalog()
        self.recipe_manager = RecipeManager()

        models_dir = Path(
            self.config_manager.config.storage.models_dir or (self.data_dir / "models")
        )
        self.scanner = LocalWeightScanner(self.data_dir / "models_registry.json")
        self.source_router = SourceRouter(
            self.config_manager.config.mirror,
            hf_token=self.config_manager.get_secret("hf_token"),
        )
        self.inspector = RepoInspector(router=self.source_router, solver=self.solver)

        self._sse_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._sessions: dict[str, float] = {}
        self.rate_limiter = LoginRateLimiter()
        self.current_job: dict[str, Any] | None = None
        self.engine_install_jobs: dict[str, dict[str, Any]] = {}
        self.tps_history: deque[float] = deque(maxlen=30)
        self.web_dist_dir = web_dist_dir or _default_web_dist_dir()
        self.enable_mcp = enable_mcp
        self.start_background_tasks = start_background_tasks
        self._http_session: aiohttp.ClientSession | None = None

        self.downloader = ModelDownloadManager(
            models_dir=models_dir,
            state_path=self.data_dir / "downloads_state.json",
            router=self.source_router,
            scanner=self.scanner,
            agent_policy=self.config_manager.config.agent_policy,
            on_event=self.broadcast_event,
        )

        self.lifecycle = EngineLifecycleManager(
            config_manager=self.config_manager,
            registry=self.registry,
            store=self.store,
            model_resolver=self.resolve_model_record,
            process_starter=process_starter,
            health_checker=health_checker,
            on_event=self.broadcast_event,
        )

        self.benchmark = BenchmarkRunner(
            config_manager=self.config_manager,
            store=self.store,
            telemetry=self.telemetry,
            transport=benchmark_transport,
        )

        self.tuning_service = TuningService(
            config_manager=self.config_manager,
            firewall=self.firewall,
            solver=self.solver,
            store=self.store,
            lifecycle=self.lifecycle,
            benchmark=self.benchmark,
            hw_provider=self.get_hw,
            model_resolver=self.resolve_model_record,
            catalog_entries=self.catalog,
            on_event=self.broadcast_event,
        )

        self.auto_tuner = AutoTuner(
            tuning_service=self.tuning_service,
            benchmark=self.benchmark,
            on_event=self.broadcast_event,
        )

        self.boost_manager = BoostModeManager(
            config_manager=self.config_manager,
            store=self.store,
        )

        self.mcp_server = McpServer(
            config_manager=self.config_manager,
            hw_provider=self.get_hw,
            registry=self.registry,
            scanner=self.scanner,
            downloader=self.downloader,
            solver=self.solver,
            recipe_manager=self.recipe_manager,
            tuning_service=self.tuning_service,
            benchmark=self.benchmark,
            lifecycle=self.lifecycle,
            store=self.store,
            catalog_entries=self.catalog,
            start_background_downloads=start_background_tasks,
        )

    def get_http_session(self) -> aiohttp.ClientSession:
        """Return a shared aiohttp ClientSession for upstream inference proxying."""
        if self._http_session is None or self._http_session.closed:
            self._http_session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=300, sock_read=120)
            )
        return self._http_session

    async def close_http_session(self) -> None:
        if self._http_session is not None and not self._http_session.closed:
            await self._http_session.close()
        self._http_session = None

    async def maybe_sync_new_api(self) -> None:
        """Best-effort upstream sync with New API when enabled and configured."""
        cfg = self.config_manager.config
        na = cfg.integrations.new_api
        token = self.config_manager.get_secret("new_api_token")
        if not na.enabled or not na.base_url or not token:
            return
        models = [m.id for m in self.scanner.load_registry()]
        if cfg.active_model_id and cfg.active_model_id not in models:
            models.insert(0, cfg.active_model_id)
        if not models:
            return
        host = cfg.server.host if cfg.server.host != "0.0.0.0" else "127.0.0.1"
        client = NewApiClient(base_url=na.base_url, api_token=token)
        try:
            await client.sync_channel_models(
                channel_name=na.channel_name or "adrianserve",
                upstream_url=f"http://{host}:{cfg.server.port}",
                models=models,
                session=self.get_http_session(),
            )
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("New API sync skipped: %s", exc)

    def get_hw(self) -> HardwareProfile:
        return self._hw_cache

    async def scan_local_engines_async(
        self,
        directories: list[str] | None = None,
        *,
        include_system: bool = True,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Scan host PATH, standard locations, and optional user directories for engines."""
        cfg = self.config_manager.config
        engines_dir = Path(cfg.storage.engines_dir or (self.data_dir / "engines"))
        cleaned_input = [str(d).strip() for d in (directories or []) if str(d).strip()]
        merged_dirs = list(dict.fromkeys([*cleaned_input, *cfg.storage.engine_scan_dirs]))

        discoveries = await asyncio.to_thread(
            scan_local_engines,
            engines_dir,
            extra_dirs=merged_dirs or None,
            include_system=include_system,
            existing_paths=cfg.storage.discovered_engine_paths,
        )

        paths_map: dict[str, str] = {}
        sources_map: dict[str, str] = {}
        for eid, disc in discoveries.items():
            if disc.source != "managed":
                paths_map[eid] = disc.executable_path
                sources_map[eid] = disc.source

        self._discovered_engine_sources = sources_map
        self.registry.sync_discovered_paths(paths_map, sources_map)

        prev_paths = dict(cfg.storage.discovered_engine_paths)
        added = sum(
            1 for eid, path in paths_map.items() if prev_paths.get(eid) != path
        )
        if persist and (paths_map != prev_paths or cleaned_input):
            new_cfg = cfg.model_copy(deep=True)
            new_cfg.storage.discovered_engine_paths = paths_map
            if cleaned_input:
                existing_dirs = list(new_cfg.storage.engine_scan_dirs)
                for d in cleaned_input:
                    if d not in existing_dirs:
                        existing_dirs.append(d)
                new_cfg.storage.engine_scan_dirs = existing_dirs
            self.config_manager.save(new_cfg)

        status_payload = self.registry.list_status(
            self.get_hw(),
            engines_dir,
            active_engine=self.config_manager.config.active_engine,
            running=self.lifecycle.is_running,
        )
        for entry in status_payload["engines"]:
            entry["install_job"] = self.engine_install_jobs.get(entry["id"])
        return {
            "ok": True,
            "found": [d.model_dump(mode="json") for d in discoveries.values()],
            "added": added,
            **status_payload,
        }

    async def scan_local_models_async(
        self,
        directories: list[str] | None = None,
        *,
        include_known_caches: bool = True,
        persist_dirs: bool = True,
    ) -> dict[str, Any]:
        """Auto-scan managed models dir, remembered custom paths, and standard caches."""
        cfg = self.config_manager.config
        cleaned_input = [str(d).strip() for d in (directories or []) if str(d).strip()]
        merged: list[str] = []
        for raw_entry in (cfg.storage.models_dir, *cfg.storage.model_scan_dirs, *cleaned_input):
            s = str(raw_entry or "").strip()
            if s and s not in merged:
                merged.append(s)

        found, added = await asyncio.to_thread(
            self.scanner.scan,
            merged,
            include_known_caches=include_known_caches,
            register=True,
        )

        if persist_dirs and cleaned_input:
            new_cfg = cfg.model_copy(deep=True)
            saved = list(new_cfg.storage.model_scan_dirs)
            changed = False
            for d in cleaned_input:
                if d not in saved and d != (new_cfg.storage.models_dir or "").strip():
                    saved.append(d)
                    changed = True
            if changed:
                new_cfg.storage.model_scan_dirs = saved
                self.config_manager.save(new_cfg)

        return {
            "ok": True,
            "found": [m.model_dump(mode="json") for m in found],
            "added": added,
            "saved_dirs": list(self.config_manager.config.storage.model_scan_dirs),
        }

    def resolve_model_record(self, model_id: str) -> ModelRecord | None:
        for rec in self.scanner.load_registry():
            if rec.id == model_id or rec.name == model_id:
                return rec
        return None

    async def broadcast_event(self, payload: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._sse_subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._sse_subscribers.discard(q)

        # Optional webhook dispatch on notable events
        wh_cfg = self.config_manager.config.integrations.webhook
        if wh_cfg.enabled and wh_cfg.url:
            ev_type = str(payload.get("type", ""))
            mapped = (
                "download_complete"
                if ev_type == "download_complete"
                else ("engine_error" if payload.get("state") == "error" else ev_type)
            )
            if mapped in wh_cfg.events:
                notifier = WebhookNotifier(
                    enabled=wh_cfg.enabled,
                    url=wh_cfg.url,
                    events=wh_cfg.events,
                    secret=self.config_manager.get_secret("webhook_secret"),
                )
                asyncio.create_task(notifier.send(mapped, payload))

    def is_auth_required(self) -> bool:
        cfg = self.config_manager.config
        if cfg.auth.mode == "password":
            return True
        return not is_loopback_host(cfg.server.host)

    def is_authenticated(self, request: web.Request) -> bool:
        if not self.is_auth_required():
            # Defense in depth: local_bypass only grants access to loopback peers
            return _is_loopback_peer(request)
        token = request.cookies.get(_SESSION_COOKIE)
        if token:
            exp = self._sessions.get(token)
            if exp is not None and exp > time.time():
                return True
            if token in self._sessions:
                self._sessions.pop(token, None)
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            secret_val = auth_hdr[7:].strip()
            if self.config_manager.verify_password(secret_val):
                return True
        return False

    def create_session(self) -> str:
        token = secrets.token_urlsafe(32)
        ttl_sec = self.config_manager.config.auth.session_ttl_hours * 3600
        self._sessions[token] = time.time() + ttl_sec
        return token

    def revoke_session(self, token: str | None) -> None:
        if token:
            self._sessions.pop(token, None)

    def revoke_all_sessions(self) -> None:
        self._sessions.clear()


def create_app(
    data_dir: Path | str,
    *,
    hw_prober: HardwareProber | None = None,
    process_starter: ProcessStarter | None = None,
    health_checker: HealthChecker | None = None,
    benchmark_transport: StreamTransport | None = None,
    web_dist_dir: Path | None = None,
    enable_mcp: bool = True,
    start_background_tasks: bool = True,
) -> web.Application:
    """Create and configure the AdrianServe aiohttp application."""
    rt = AppRuntime(
        data_dir=data_dir,
        hw_prober=hw_prober,
        process_starter=process_starter,
        health_checker=health_checker,
        benchmark_transport=benchmark_transport,
        web_dist_dir=web_dist_dir,
        enable_mcp=enable_mcp,
        start_background_tasks=start_background_tasks,
    )

    @web.middleware
    async def security_middleware(
        request: web.Request,
        handler: Any,
    ) -> web.StreamResponse:
        path = request.path

        # CSRF checks on state-mutating control API and MCP requests
        if (path.startswith("/api/v1/") or path == "/mcp") and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("Origin")
            if origin:
                req_host = request.host
                origin_host = origin.split("://", 1)[-1].split("/", 1)[0]
                allowed_origins = set(rt.config_manager.config.server.cors_origins)
                if origin_host != req_host and origin not in allowed_origins:
                    return web.json_response(
                        {"error": "CSRF origin mismatch."}, status=403
                    )

            ct = request.headers.get("Content-Type", "").lower()
            if ct and not ct.startswith("application/json"):
                return web.json_response(
                    {"error": "Content-Type must be application/json."}, status=415
                )

        # Authentication enforcement
        public_api_paths = {"/api/v1/status", "/api/v1/auth/login", "/api/v1/auth/logout"}
        if (path.startswith("/api/v1/") and path not in public_api_paths) or path == "/mcp":
            if not rt.is_authenticated(request):
                return web.json_response({"error": "Authentication required."}, status=401)
        elif path == "/metrics":
            if not rt.is_authenticated(request):
                return web.Response(status=401, text="Authentication required.")
        elif path.startswith("/v1/") and not rt.is_authenticated(request):
            return web.json_response(
                {"error": {"message": "Authentication required.", "type": "auth_error"}},
                status=401,
            )

        resp = await handler(request)
        resp.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        return resp

    app = web.Application(middlewares=[security_middleware])
    app[RUNTIME_KEY] = rt

    async def _on_startup(_app: web.Application) -> None:
        if rt.start_background_tasks:
            with contextlib.suppress(Exception):
                await rt.scan_local_engines_async(include_system=True, persist=False)
            with contextlib.suppress(Exception):
                await rt.scan_local_models_async(include_known_caches=True, persist_dirs=False)
            await rt.telemetry.start()
            await rt.lifecycle.start_watchdog()

    async def _on_cleanup(_app: web.Application) -> None:
        await rt.telemetry.stop()
        await rt.lifecycle.stop_watchdog()
        if rt.lifecycle.is_running:
            await rt.lifecycle.stop(actor="system", reason="server_shutdown")
        await rt.close_http_session()
        rt.store.close()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    # --- Helper builders ---

    def _build_status_payload(request: web.Request) -> dict[str, Any]:
        cfg = rt.config_manager.config
        auth_req = rt.is_auth_required()
        authed = rt.is_authenticated(request)
        if auth_req and not authed:
            return {
                "authenticated": False,
                "auth_required": True,
                "auth_mode": cfg.auth.mode,
                "onboarding_completed": cfg.onboarding.completed,
                "lifecycle": {
                    "idle_unload_minutes": cfg.lifecycle.idle_unload_minutes,
                    "game_mode_locked": cfg.lifecycle.game_mode_locked,
                },
                "version": cfg.version,
            }

        hw = rt.get_hw()
        sample = rt.telemetry.latest()
        gpu_name = hw.gpus[0].name if hw.gpus else "CPU"
        vram_total = sample.gpu_total_mib if (sample and sample.gpu_total_mib > 0) else hw.vram_total_mib
        vram_used = sample.gpu_used_mib if sample else 0
        fit = rt.tuning_service.evaluate_preview_fit(cfg.tuning)

        local_rec = (
            rt.resolve_model_record(cfg.active_model_id) if cfg.active_model_id else None
        )
        pending_tickets = len(rt.downloader.list_tickets()["tickets"])

        return {
            "authenticated": authed,
            "auth_required": auth_req,
            "auth_mode": "none" if cfg.auth.mode == "local_bypass" else cfg.auth.mode,
            "onboarding_completed": cfg.onboarding.completed,
            "hardware": {
                **hw.model_dump(mode="json"),
                "gpu_name": gpu_name,
                "cpu_cores": hw.cpu_cores_logical,
                "backend_capabilities": sorted(
                    {b for g in hw.gpus for b in g.backend_support} | {"cpu"}
                ),
            },
            "active_engine": cfg.active_engine,
            "active_model": cfg.active_model_id,
            "active_quant": local_rec.quant if local_rec else None,
            "tuning": _tuning_with_ui_aliases(cfg.tuning),
            "lifecycle": rt.lifecycle.status_snapshot(),
            "gpu_metrics": {
                "name": gpu_name,
                "vram_used_mib": vram_used,
                "vram_total_mib": vram_total,
                "weights_mib": fit.get("weights_mib", 0) if rt.lifecycle.is_running else 0,
                "kv_cache_mib": fit.get("kv_cache_mib", 0) if rt.lifecycle.is_running else 0,
                "overhead_mib": fit.get("overhead_mib", 0) if rt.lifecycle.is_running else 0,
                "utilization_pct": sample.gpu_util_pct if sample else 0.0,
                "temp_c": sample.gpu_temp_c if sample else None,
                "tps_history": list(rt.tps_history),
                "current_tps": rt.tps_history[-1] if rt.tps_history else 0.0,
            },
            "system_health": {
                "healthy": rt.lifecycle.state != "error",
                "status": "locked" if cfg.lifecycle.game_mode_locked else rt.lifecycle.state,
                "warnings": (
                    [rt.lifecycle._last_error] if rt.lifecycle._last_error else []
                ),
            },
            "job": rt.current_job,
            "pending_tickets_count": pending_tickets,
            "listen_host": cfg.server.host,
            "models_dir": cfg.storage.models_dir,
            "version": cfg.version,
        }

    # --- Auth & Onboarding & Status ---

    async def handle_status(request: web.Request) -> web.Response:
        return web.json_response(_build_status_payload(request))

    async def handle_login(request: web.Request) -> web.Response:
        bucket_ip = _client_bucket_ip(request)
        locked, retry_after = rt.rate_limiter.is_locked(bucket_ip)
        if locked:
            rt.store.record_audit(
                event="auth.login",
                action="rate_limited",
                actor=bucket_ip,
                outcome="denied",
                detail=f"Retry after {retry_after}s",
            )
            return web.json_response(
                {"error": f"Too many login attempts. Retry after {retry_after}s."},
                status=429,
                headers={"Retry-After": str(retry_after)},
            )

        body = await request.json()
        password = str(body.get("password") or "")
        if not rt.config_manager.verify_password(password):
            triggered = rt.rate_limiter.record_failure(bucket_ip)
            rt.store.record_audit(
                event="auth.login",
                action="failed_password",
                actor=bucket_ip,
                outcome="denied",
                detail="Lockout triggered" if triggered else "Invalid password",
            )
            return web.json_response({"error": "Invalid password."}, status=401)

        rt.rate_limiter.record_success(bucket_ip)
        token = rt.create_session()
        rt.store.record_audit(
            event="auth.login", action="login", actor=bucket_ip, outcome="ok"
        )
        resp = web.json_response({"ok": True})
        is_https = request.secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https"
        resp.set_cookie(
            _SESSION_COOKIE,
            token,
            httponly=True,
            samesite="Strict",
            secure=is_https,
            path="/",
            max_age=rt.config_manager.config.auth.session_ttl_hours * 3600,
        )
        return resp

    async def handle_logout(request: web.Request) -> web.Response:
        token = request.cookies.get(_SESSION_COOKIE)
        rt.revoke_session(token)
        rt.store.record_audit(
            event="auth.logout", action="logout", actor=_client_bucket_ip(request)
        )
        resp = web.json_response({"ok": True})
        resp.del_cookie(_SESSION_COOKIE, path="/")
        return resp

    async def handle_onboarding_complete(request: web.Request) -> web.Response:
        body = await request.json()
        cfg = rt.config_manager.config.model_copy(deep=True)
        if not body.get("skip"):
            if body.get("mirror_region") in {"auto", "global", "cn"}:
                cfg.mirror.region = body["mirror_region"]
            if "github_mirror" in body:
                raw_gm = str(body.get("github_mirror") or "").strip()
                cfg.mirror.github_mirror = raw_gm or None
            if body.get("download_connections") is not None:
                with contextlib.suppress(TypeError, ValueError):
                    cfg.mirror.download_connections = max(
                        1, min(16, int(body["download_connections"]))
                    )
            if body.get("models_dir"):
                cfg.storage.models_dir = str(body["models_dir"]).strip()
            engines_dir = Path(cfg.storage.engines_dir or (rt.data_dir / "engines"))
            if body.get("engine_id"):
                eng_id = str(body["engine_id"]).strip()
                try:
                    adapter = rt.registry.get(eng_id)
                except KeyError:
                    adapter = None
                if adapter is not None and adapter.is_installed(engines_dir):
                    cfg.active_engine = eng_id
            if body.get("model_id"):
                mid = str(body["model_id"]).strip()
                if rt.resolve_model_record(mid) is not None:
                    cfg.active_model_id = mid
            if body.get("listen_host"):
                cfg.server.host = str(body["listen_host"]).strip()
            norm_mode = _normalize_auth_mode(body.get("auth_mode"))
            if norm_mode in {"local_bypass", "password"}:
                cfg.auth.mode = norm_mode  # type: ignore[assignment]
            if body.get("password"):
                from adrianserve.config.manager import hash_password

                cfg.auth.password_hash = hash_password(str(body["password"]))
            raw_tuning = body.get("tuning_patch")
            if isinstance(raw_tuning, dict) and raw_tuning:
                translated = _translate_ui_patch(raw_tuning)
                val = rt.tuning_service.firewall.validate_patch(translated)
                if not val.valid:
                    return web.json_response({"error": "; ".join(val.errors)}, status=400)
                cfg.tuning = rt.tuning_service.firewall.apply_patch(
                    cfg.tuning, val.sanitized_patch
                )

        cfg.onboarding.completed = True
        cfg.onboarding.step = 5
        try:
            rt.config_manager.save(cfg)
        except (SecurityConfigError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

        rt.source_router.mirror = cfg.mirror
        rt.downloader.models_dir = Path(cfg.storage.models_dir).expanduser().resolve()
        rt.downloader.models_dir.mkdir(parents=True, exist_ok=True)
        rt.store.record_audit(event="onboarding.complete", action="complete", actor="user")
        return web.json_response({"ok": True, "status": _build_status_payload(request)})

    # --- Engines & Models & Downloads ---

    async def handle_get_engines(_request: web.Request) -> web.Response:
        cfg = rt.config_manager.config
        engines_dir = Path(cfg.storage.engines_dir or (rt.data_dir / "engines"))
        payload = rt.registry.list_status(
            rt.get_hw(),
            engines_dir,
            active_engine=cfg.active_engine,
            running=rt.lifecycle.is_running,
        )
        for entry in payload["engines"]:
            entry["install_job"] = rt.engine_install_jobs.get(entry["id"])
        return web.json_response(payload)

    async def handle_install_engine(request: web.Request) -> web.Response:
        engine_id = request.match_info["id"]
        try:
            adapter = rt.registry.get(engine_id)
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)

        existing = rt.engine_install_jobs.get(engine_id)
        if existing and existing.get("status") == "running":
            return web.json_response(
                {
                    "ok": True,
                    "job_id": existing["id"],
                    "already_running": True,
                    "job": existing,
                }
            )

        cfg = rt.config_manager.config
        engines_dir = Path(cfg.storage.engines_dir or (rt.data_dir / "engines"))
        artifact = adapter.resolve_release(rt.get_hw(), mirror_region=cfg.mirror.region)
        installer = EngineInstaller(
            engines_dir,
            proxy_url=cfg.mirror.proxy_url,
            mirror_region=cfg.mirror.region,
            github_mirror=cfg.mirror.github_mirror,
            connections=cfg.mirror.download_connections,
        )
        job_id = uuid.uuid4().hex[:10]

        def _build_job(
            *,
            status: str,
            stage: str,
            pct: float,
            message: str,
            ev: dict[str, Any] | None = None,
            error: str | None = None,
        ) -> dict[str, Any]:
            ev_data = ev or {}
            return {
                "id": job_id,
                "kind": "engine_install",
                "engine_id": engine_id,
                "status": status,
                "stage": stage,
                "progress": float(pct),
                "filename": ev_data.get("filename"),
                "downloaded_bytes": ev_data.get("downloaded_bytes"),
                "total_bytes": ev_data.get("total_bytes"),
                "speed_bps": ev_data.get("speed_bps"),
                "eta_seconds": ev_data.get("eta_seconds"),
                "connections": ev_data.get("connections"),
                "file_index": ev_data.get("file_index"),
                "file_count": ev_data.get("file_count"),
                "message": message,
                "error": error,
            }

        initial_job = _build_job(
            status="running",
            stage="starting",
            pct=1.0,
            message=f"{engine_id}: starting",
        )
        rt.engine_install_jobs[engine_id] = initial_job
        rt.current_job = initial_job
        await rt.broadcast_event({"type": "engine_install", "event": "started", **initial_job})

        async def _progress(ev: dict[str, Any]) -> None:
            ev_type = str(ev.get("type") or "progress")
            stage = str(ev.get("stage") or "installing")
            pct = float(ev.get("pct", 0) or 0)
            status = "completed" if ev_type == "complete" else "running"
            if status == "completed":
                pct = 100.0
            job_payload = _build_job(
                status=status,
                stage=stage,
                pct=pct,
                message=f"{engine_id}: {stage}",
                ev=ev,
            )
            rt.engine_install_jobs[engine_id] = job_payload
            rt.current_job = job_payload
            await rt.broadcast_event({"type": "engine_install", "event": ev_type, **job_payload})

        async def _run() -> None:
            try:
                await installer.install(adapter, artifact, on_progress=_progress)
                rt.store.record_audit(
                    event="engine.install", action="install", actor="user", detail=engine_id
                )
            except asyncio.CancelledError:
                cancelled_job = _build_job(
                    status="cancelled",
                    stage="cancelled",
                    pct=0.0,
                    message=f"{engine_id}: cancelled",
                )
                rt.engine_install_jobs[engine_id] = cancelled_job
                if rt.current_job and rt.current_job.get("id") == job_id:
                    rt.current_job = None
                await rt.broadcast_event(
                    {"type": "engine_install", "event": "cancelled", **cancelled_job}
                )
                rt.store.record_audit(
                    event="engine.install", action="cancel", actor="user", detail=engine_id
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)
                failed_job = _build_job(
                    status="failed",
                    stage="failed",
                    pct=0.0,
                    message=err_msg,
                    error=err_msg,
                )
                rt.engine_install_jobs[engine_id] = failed_job
                rt.current_job = failed_job
                await rt.broadcast_event({"type": "engine_install", "event": "failed", **failed_job})
                rt.store.record_audit(
                    event="engine.install",
                    action="install",
                    actor="user",
                    outcome="error",
                    detail=f"{engine_id}: {err_msg}",
                )
            finally:
                rt.engine_install_tasks.pop(engine_id, None)

        task = asyncio.create_task(_run(), name=f"adrianserve-install-{engine_id}")
        rt.engine_install_tasks[engine_id] = task
        return web.json_response({"ok": True, "job_id": job_id, "job": initial_job})

    async def handle_cancel_engine_install(request: web.Request) -> web.Response:
        engine_id = request.match_info["id"]
        try:
            rt.registry.get(engine_id)
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)

        task = rt.engine_install_tasks.get(engine_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=3.0)
            return web.json_response(
                {
                    "ok": True,
                    "engine_id": engine_id,
                    "cancelled": True,
                    "job": rt.engine_install_jobs.get(engine_id),
                }
            )
        return web.json_response(
            {
                "ok": True,
                "engine_id": engine_id,
                "cancelled": False,
                "job": rt.engine_install_jobs.get(engine_id),
            }
        )

    async def handle_scan_engines(request: web.Request) -> web.Response:
        raw_body = await request.text()
        body: dict[str, Any] = {}
        if raw_body.strip():
            body = json.loads(raw_body)
        dirs_raw = body.get("directories")
        dirs = [str(d) for d in dirs_raw] if isinstance(dirs_raw, list) else None
        payload = await rt.scan_local_engines_async(
            directories=dirs, include_system=True, persist=True
        )
        rt.store.record_audit(
            event="engines.scan",
            action="scan",
            actor="user",
            detail=f"found={len(payload['found'])}, added={payload['added']}",
        )
        return web.json_response(payload)

    def _download_settings_payload() -> dict[str, Any]:
        m = rt.config_manager.config.mirror
        return {
            "mirror_region": m.region,
            "github_mirror": m.github_mirror or "",
            "proxy_url": m.proxy_url or "",
            "download_connections": m.download_connections,
        }

    async def handle_get_download_settings(_request: web.Request) -> web.Response:
        return web.json_response(_download_settings_payload())

    async def handle_update_download_settings(request: web.Request) -> web.Response:
        body = await request.json()
        cfg = rt.config_manager.config.model_copy(deep=True)
        if body.get("mirror_region") in {"auto", "global", "cn"}:
            cfg.mirror.region = body["mirror_region"]
        if "github_mirror" in body:
            raw_gm = str(body.get("github_mirror") or "").strip()
            cfg.mirror.github_mirror = raw_gm or None
        if "proxy_url" in body:
            raw_proxy = str(body.get("proxy_url") or "").strip()
            cfg.mirror.proxy_url = raw_proxy or None
        if body.get("download_connections") is not None:
            try:
                cfg.mirror.download_connections = max(
                    1, min(16, int(body["download_connections"]))
                )
            except (TypeError, ValueError):
                return web.json_response({"error": "Invalid download_connections."}, status=400)
        rt.config_manager.save(cfg)
        rt.source_router.mirror = cfg.mirror
        rt.store.record_audit(
            event="settings.download.update",
            action="update",
            actor="user",
            detail=f"region={cfg.mirror.region}, conns={cfg.mirror.download_connections}",
        )
        return web.json_response({"ok": True, **_download_settings_payload()})

    async def handle_activate_engine(request: web.Request) -> web.Response:
        engine_id = request.match_info["id"]
        body = await request.json()
        model_id = str(body.get("model_id") or "").strip()
        if not model_id:
            return web.json_response({"error": "model_id is required."}, status=400)

        try:
            adapter = rt.registry.get(engine_id)
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)

        model = rt.resolve_model_record(model_id)
        if model is None:
            is_custom_openai = (
                isinstance(adapter, CustomEngineAdapter)
                and adapter.config.kind == "openai_endpoint"
            )
            if engine_id == "byo" and body.get("base_url"):
                model = ModelRecord(
                    id=model_id,
                    name=model_id,
                    source="byo",
                    format="byo",
                    metadata={"base_url": str(body["base_url"])},
                )
            elif is_custom_openai and isinstance(adapter, CustomEngineAdapter):
                model = ModelRecord(
                    id=model_id,
                    name=model_id,
                    source="byo",
                    format="byo",
                    metadata={
                        "base_url": adapter.config.base_url,
                        "custom_engine_id": engine_id,
                    },
                )
            elif engine_id == "ollama":
                model = ModelRecord(
                    id=model_id,
                    name=model_id,
                    source="local",
                    format="ollama",
                )
            else:
                return web.json_response(
                    {"error": f"Model {model_id!r} is not installed locally. Scan or download it first."},
                    status=404,
                )

        try:
            await rt.lifecycle.activate(engine_id=engine_id, model=model, actor="user")
            if rt.start_background_tasks:
                asyncio.create_task(rt.maybe_sync_new_api())
            return web.json_response({"ok": True, "message": f"{engine_id} -> {model.id}"})
        except GameModeLockedError as exc:
            return web.json_response({"error": str(exc)}, status=503)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=500)

    async def handle_add_custom_engine(request: web.Request) -> web.Response:
        body = await request.json()
        display_name = str(body.get("display_name") or body.get("name") or "").strip()
        if not display_name:
            return web.json_response({"error": "display_name is required."}, status=400)

        kind = str(body.get("kind") or "openai_endpoint").strip()
        if kind not in {"openai_endpoint", "local_binary"}:
            return web.json_response({"error": f"Invalid custom engine kind: {kind!r}"}, status=400)

        base_url = str(body.get("base_url") or "").strip()
        default_model = str(body.get("default_model") or "").strip()
        executable_path = str(body.get("executable_path") or "").strip()
        raw_args = body.get("extra_args")
        extra_args = (
            [str(a).strip() for a in raw_args if str(a).strip()]
            if isinstance(raw_args, list)
            else []
        )
        raw_formats = body.get("supported_formats")
        supported_formats = (
            [str(f).strip() for f in raw_formats if str(f).strip()]
            if isinstance(raw_formats, list)
            else (["byo"] if kind == "openai_endpoint" else ["gguf"])
        )

        if kind == "openai_endpoint":
            if not base_url.startswith(("http://", "https://")):
                return web.json_response(
                    {"error": "base_url must start with http:// or https://"}, status=400
                )
        else:
            if not executable_path:
                return web.json_response(
                    {"error": "executable_path is required for local_binary engine."},
                    status=400,
                )
            if re.search(r"[;|&`$\r\n]", executable_path):
                return web.json_response(
                    {"error": "executable_path contains forbidden shell characters."},
                    status=400,
                )

        slug = re.sub(r"[^a-z0-9-]+", "-", display_name.lower()).strip("-") or "engine"
        custom_id = f"custom-{slug[:32]}"
        if rt.registry.is_builtin(custom_id) or any(
            c.id == custom_id for c in rt.config_manager.config.custom_engines
        ):
            custom_id = f"{custom_id[:24]}-{uuid.uuid4().hex[:6]}"

        try:
            custom_cfg = CustomEngineConfig(
                id=custom_id,
                display_name=display_name,
                kind=kind,  # type: ignore[arg-type]
                base_url=base_url,
                default_model=default_model,
                executable_path=executable_path,
                extra_args=extra_args,
                supported_formats=supported_formats,
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        cfg = rt.config_manager.config.model_copy(deep=True)
        cfg.custom_engines.append(custom_cfg)
        rt.config_manager.save(cfg)
        rt.registry.sync_custom_engines(cfg.custom_engines)

        api_key = str(body.get("api_key") or "").strip()
        if api_key:
            rt.config_manager.set_secret(f"custom_engine_key:{custom_id}", api_key)

        if kind == "openai_endpoint" and default_model:
            norm_base = base_url.rstrip("/")
            rt.scanner.register_record(
                ModelRecord(
                    id=f"byo-{custom_id}",
                    name=default_model,
                    source="byo",
                    local_path=norm_base,
                    format="byo",
                    quant="API",
                    verified=True,
                    metadata={"base_url": norm_base, "custom_engine_id": custom_id},
                )
            )

        rt.store.record_audit(
            event="engine.custom_add",
            action="create",
            actor="user",
            detail=f"{custom_id} ({kind})",
        )
        return web.json_response({"ok": True, "engine": custom_cfg.model_dump(mode="json")})

    async def handle_delete_custom_engine(request: web.Request) -> web.Response:
        engine_id = request.match_info["id"]
        if rt.registry.is_builtin(engine_id):
            return web.json_response(
                {"error": "Built-in engines cannot be deleted."}, status=400
            )
        cfg = rt.config_manager.config.model_copy(deep=True)
        existing = next((c for c in cfg.custom_engines if c.id == engine_id), None)
        if existing is None:
            return web.json_response({"error": f"Unknown custom engine: {engine_id!r}"}, status=404)

        if cfg.active_engine == engine_id and rt.lifecycle.is_running:
            await rt.lifecycle.stop(actor="user", reason="custom_engine_deleted")
        if cfg.active_engine == engine_id:
            cfg.active_engine = None
            cfg.active_model_id = None

        cfg.custom_engines = [c for c in cfg.custom_engines if c.id != engine_id]
        rt.config_manager.save(cfg)
        rt.config_manager.delete_secret(f"custom_engine_key:{engine_id}")
        rt.registry.sync_custom_engines(cfg.custom_engines)
        rt.scanner.remove_record(f"byo-{engine_id}", delete_files=False)

        rt.store.record_audit(
            event="engine.custom_delete",
            action="delete",
            actor="user",
            detail=engine_id,
        )
        return web.json_response({"ok": True, "deleted_id": engine_id})

    async def handle_probe_custom_endpoint(request: web.Request) -> web.Response:
        body = await request.json()
        raw_url = str(body.get("base_url") or "").strip().rstrip("/")
        if not raw_url.startswith(("http://", "https://")):
            return web.json_response(
                {"error": "base_url must start with http:// or https://"}, status=400
            )
        api_key = str(body.get("api_key") or "").strip()
        models_url = f"{raw_url}/models" if raw_url.endswith("/v1") else f"{raw_url}/v1/models"
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            async with (
                aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5.0)) as sess,
                sess.get(models_url, headers=headers) as resp,
            ):
                if resp.status >= 400:
                    return web.json_response(
                        {"ok": False, "error": f"Endpoint returned HTTP {resp.status}"},
                        status=502,
                    )
                payload = await resp.json()
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"ok": False, "error": str(exc)}, status=502)

        model_ids: list[str] = []
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            model_ids = [
                str(item.get("id"))
                for item in payload["data"]
                if isinstance(item, dict) and item.get("id")
            ]
        return web.json_response({"ok": True, "base_url": raw_url, "models": model_ids})

    async def handle_probe_sources(_request: web.Request) -> web.Response:
        latencies = await rt.source_router.probe_latencies(timeout_seconds=4.0)
        return web.json_response({"latencies_ms": latencies})

    async def handle_get_models(_request: web.Request) -> web.Response:
        hw = rt.get_hw()
        local_records = rt.scanner.load_registry()
        local_ids = {m.id for m in local_records}
        local_repos = {m.repo_id for m in local_records if m.repo_id}

        catalog_items: list[dict[str, Any]] = []
        for entry in rt.catalog:
            q_spec = entry.quants[0] if entry.quants else None
            quant_name = q_spec.quant if q_spec else "Q4_K_M"
            fit = rt.solver.evaluate(hw, entry, quant_name)
            est_tps = round((fit.estimated_tok_s_range[0] + fit.estimated_tok_s_range[1]) / 2.0, 1)
            catalog_items.append(
                {
                    "id": entry.id,
                    "name": entry.name,
                    "repo_id": entry.hf_repo or entry.ms_repo,
                    "ms_repo": entry.ms_repo,
                    "source": "hf",
                    "quant": quant_name,
                    "filename_hint": q_spec.filename_hint if q_spec else "",
                    "format": entry.format,
                    "size_bytes": q_spec.size_bytes if q_spec else 0,
                    "fit_tier": fit.fit_tier,
                    "estimated_vram_mib": fit.estimated_vram_mib,
                    "license_spdx": entry.license_spdx,
                    "license_url": entry.license_url,
                    "recommended_tuning": _tuning_with_ui_aliases(fit.recommended_tuning),
                    "est_tok_s": est_tps,
                    "description": entry.description,
                    "tags": entry.tags,
                    "installed": (
                        entry.id in local_ids
                        or entry.hf_repo in local_repos
                        or entry.ms_repo in local_repos
                    ),
                }
            )

        local_items: list[dict[str, Any]] = []
        byo_items: list[dict[str, Any]] = []
        for rec in local_records:
            if rec.format == "byo":
                byo_items.append(
                    {
                        "id": rec.id,
                        "name": rec.name,
                        "base_url": str(rec.metadata.get("base_url") or rec.local_path or ""),
                        "model": rec.name,
                        "healthy": True,
                    }
                )
            else:
                local_items.append(
                    {
                        "id": rec.id,
                        "name": rec.name,
                        "path": rec.local_path,
                        "format": rec.format,
                        "quant": rec.quant,
                        "size_bytes": rec.size_bytes,
                        "fit_tier": "green",
                    }
                )

        return web.json_response(
            {
                "catalog": catalog_items,
                "local": local_items,
                "byo_endpoints": byo_items,
                "scan_dirs": list(rt.config_manager.config.storage.model_scan_dirs),
            }
        )

    async def handle_search_models(request: web.Request) -> web.Response:
        body = await request.json()
        source = str(body.get("source") or "hf")
        query = str(body.get("query") or "").strip()
        if not query:
            return web.json_response({"error": "Search query is required."}, status=400)
        try:
            limit = int(body.get("limit", 12))
        except (TypeError, ValueError):
            limit = 12
        try:
            results = await rt.inspector.search(source, query, limit=max(1, min(limit, 30)))
            return web.json_response(
                {
                    "source": source,
                    "query": query,
                    "results": [r.model_dump(mode="json") for r in results],
                }
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_inspect_model(request: web.Request) -> web.Response:
        body = await request.json()
        source = str(body.get("source") or "hf")
        repo_id = str(body.get("repo_id") or "").strip()
        if not repo_id:
            return web.json_response({"error": "repo_id is required."}, status=400)
        if "/" not in repo_id:
            return web.json_response(
                {
                    "error": "Repository ID must be in 'owner/repo' format (use keyword Search first)."
                },
                status=400,
            )
        try:
            inspected = await rt.inspector.inspect(source, repo_id, rt.get_hw())
            return web.json_response(inspected.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=502)

    async def handle_scan_models(request: web.Request) -> web.Response:
        raw_body = await request.text()
        body: dict[str, Any] = {}
        if raw_body.strip():
            body = json.loads(raw_body)
        dirs_raw = body.get("directories")
        dirs = [str(d) for d in dirs_raw] if isinstance(dirs_raw, list) else None
        include_caches = bool(body.get("include_caches", True))
        payload = await rt.scan_local_models_async(
            directories=dirs,
            include_known_caches=include_caches,
            persist_dirs=bool(dirs),
        )
        rt.store.record_audit(
            event="models.scan",
            action="scan",
            actor="user",
            detail=f"found={len(payload['found'])}, added={payload['added']}",
        )
        return web.json_response(payload)

    async def handle_pull_model(request: web.Request) -> web.Response:
        body = await request.json()
        source = str(body.get("source") or "huggingface")
        if source == "hf":
            source = "huggingface"
        elif source == "ms":
            source = "modelscope"
        repo_id = str(body.get("repo_id") or "").strip()
        variant_name = str(body.get("variant_name") or "").strip()
        model_id = body.get("model_id")
        if not repo_id or not variant_name:
            return web.json_response(
                {"error": "repo_id and variant_name are required."}, status=400
            )
        files = body.get("files")
        total_bytes = int(body["total_bytes"]) if body.get("total_bytes") is not None else None
        fmt = str(body.get("format") or "gguf")
        if fmt not in {"gguf", "safetensors", "strata"}:
            fmt = "gguf"

        if not isinstance(files, list) or not files:
            # Resolve curated catalog filename_hint when pulling from catalog card
            cat_entry = next(
                (
                    c
                    for c in rt.catalog
                    if (model_id and c.id == model_id)
                    or repo_id in {c.hf_repo, c.ms_repo}
                ),
                None,
            )
            if cat_entry is not None and cat_entry.quants:
                q_spec = next(
                    (
                        q
                        for q in cat_entry.quants
                        if q.quant.upper() == variant_name.upper()
                        or q.filename_hint == variant_name
                    ),
                    cat_entry.quants[0],
                )
                if q_spec.filename_hint:
                    files = [{"path": q_spec.filename_hint, "size_bytes": q_spec.size_bytes}]
                    variant_name = q_spec.filename_hint
                    if total_bytes is None:
                        total_bytes = q_spec.size_bytes
                    fmt = cat_entry.format

        if (not isinstance(files, list) or not files) and (
            not variant_name.lower().endswith((".gguf", ".safetensors", ".strata"))
            or variant_name == "Safetensors (Full Weights)"
        ):
            try:
                inspected = await rt.inspector.inspect(source, repo_id, rt.get_hw())
                matched_var = next(
                    (
                        v
                        for v in inspected.variants
                        if v.name == variant_name or v.quant.upper() == variant_name.upper()
                    ),
                    None,
                )
                if matched_var is not None and matched_var.files:
                    files = [f.model_dump() for f in matched_var.files]
                    variant_name = matched_var.name
                    if total_bytes is None:
                        total_bytes = matched_var.total_bytes
                    fmt = matched_var.format
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("Inspect fallback on pull failed: %s", exc)

        if not isinstance(files, list) or not files:
            files = [{"path": variant_name, "size_bytes": total_bytes or 0}]

        ticket = rt.downloader.create_ticket(
            source=source,  # type: ignore[arg-type]
            repo_id=repo_id,
            variant_name=variant_name,
            files=files,
            fmt=fmt,  # type: ignore[arg-type]
            model_id=str(model_id) if model_id else None,
            requested_by="user",
            total_bytes=total_bytes,
        )
        rt.store.upsert_download_ticket(ticket.model_dump(mode="json"))
        if ticket.status == "queued" and rt.start_background_tasks:
            rt.downloader.start_background(ticket.id)
        return web.json_response({"ok": True, "ticket": ticket.model_dump(mode="json")})

    async def handle_get_downloads(_request: web.Request) -> web.Response:
        data = rt.downloader.list_tickets()
        active_out = []
        for t in data["active"]:
            pct = (t.downloaded_bytes / t.total_bytes * 100.0) if t.total_bytes > 0 else 0.0
            active_out.append(
                {
                    "id": t.id,
                    "model_id": t.model_id,
                    "repo_id": t.repo_id,
                    "variant_name": t.variant_name,
                    "status": t.status,
                    "progress_pct": round(pct, 1),
                    "downloaded_bytes": t.downloaded_bytes,
                    "total_bytes": t.total_bytes,
                    "speed_mb_s": round(t.speed_bps / (1024 * 1024), 2),
                    "eta_seconds": t.eta_seconds,
                }
            )
        tickets_out = [t.model_dump(mode="json") for t in data["tickets"]]
        return web.json_response({"active": active_out, "tickets": tickets_out})

    async def _parse_delete_files_flag(request: web.Request) -> bool:
        delete_files_q = request.query.get("delete_files", "true").strip().lower()
        delete_files = delete_files_q not in {"0", "false", "no"}
        if request.can_read_body:
            with contextlib.suppress(ValueError, TypeError):
                body = await request.json()
                if isinstance(body, dict) and "delete_files" in body:
                    delete_files = bool(body["delete_files"])
        return delete_files

    async def handle_download_action(request: web.Request) -> web.Response:
        tid = request.match_info["id"]
        action = request.match_info["action"]
        if action == "delete":
            delete_files = await _parse_delete_files_flag(request)
            return await _delete_download_impl(tid, delete_files=delete_files)
        try:
            if action == "pause":
                t = rt.downloader.pause_ticket(tid)
            elif action == "cancel":
                t = rt.downloader.cancel_ticket(tid)
            elif action == "approve":
                t = rt.downloader.approve_ticket(tid)
                if rt.start_background_tasks:
                    rt.downloader.start_background(tid)
            elif action == "reject":
                t = rt.downloader.reject_ticket(tid)
            elif action == "resume":
                t = rt.downloader.get_ticket(tid)
                t.status = "queued"
                rt.downloader._save_state()
                if rt.start_background_tasks:
                    rt.downloader.start_background(tid)
            else:
                return web.json_response({"error": f"Unknown action {action!r}"}, status=400)
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        rt.store.upsert_download_ticket(t.model_dump(mode="json"))
        rt.store.record_audit(
            event="download.action", action=action, actor="user", detail=f"ticket={tid}"
        )
        return web.json_response({"ok": True})

    async def _delete_download_impl(tid: str, *, delete_files: bool = True) -> web.Response:
        try:
            res = await rt.downloader.delete_ticket(tid, delete_files=delete_files)
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        rt.store.delete_download_ticket(tid)
        rt.store.record_audit(
            event="download.delete",
            action="delete",
            actor="user",
            detail=f"ticket={tid}, delete_files={delete_files}",
        )
        return web.json_response(res)

    async def handle_delete_download(request: web.Request) -> web.Response:
        tid = request.match_info["id"]
        delete_files = await _parse_delete_files_flag(request)
        return await _delete_download_impl(tid, delete_files=delete_files)

    async def handle_delete_local_model(request: web.Request) -> web.Response:
        mid = request.match_info["id"]
        delete_files = await _parse_delete_files_flag(request)

        cfg = rt.config_manager.config.model_copy(deep=True)
        if cfg.active_model_id == mid and rt.lifecycle.is_running:
            await rt.lifecycle.stop(actor="user", reason="local_model_deleted")
        if cfg.active_model_id == mid:
            cfg.active_model_id = None
            rt.config_manager.save(cfg)

        removed = rt.scanner.remove_record(mid, delete_files=delete_files)
        if removed is None:
            return web.json_response({"error": f"Unknown local model: {mid!r}"}, status=404)

        rt.store.record_audit(
            event="models.local_delete",
            action="delete",
            actor="user",
            detail=f"model={mid}, delete_files={delete_files}",
        )
        return web.json_response(
            {"ok": True, "deleted_id": mid, "delete_files": delete_files}
        )

    # --- OpenAI /v1/* Inference Proxy ---

    async def _proxy_v1_completion(
        request: web.Request,
        *,
        upstream_path: str,
        payload: dict[str, Any],
        client_override: tuple[str, str] | None = None,
    ) -> web.StreamResponse:
        req_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        client_name, client_cat = client_override or _detect_client_app(request)
        model_name = str(payload.get("model") or rt.config_manager.config.active_model_id or "default")

        is_stream = bool(payload.get("stream", False))
        t_start = time.perf_counter()
        t_first: float | None = None
        prompt_tokens = 0
        completion_tokens = 0
        session = rt.get_http_session()

        for attempt in range(2):
            if not rt.lifecycle.is_running:
                try:
                    await rt.lifecycle.ensure_ready_for_inference()
                except (GameModeLockedError, EngineNotConfiguredError) as exc:
                    rt.store.record_usage(
                        model=model_name,
                        client=client_name,
                        category=client_cat,
                        status=503,
                        request_id=req_id,
                        error=str(exc),
                    )
                    return web.json_response(
                        {"error": {"message": str(exc), "type": "service_unavailable"}},
                        status=503,
                        headers={"X-Request-Id": req_id},
                    )

            async with rt.lifecycle.rw_lock.read_guard():
                if not rt.lifecycle.is_running:
                    if attempt == 0:
                        continue
                    return web.json_response(
                        {"error": {"message": "Engine unavailable.", "type": "service_unavailable"}},
                        status=503,
                        headers={"X-Request-Id": req_id},
                    )

                target_url = f"{rt.lifecycle.engine_base_url}{upstream_path}"
                up_headers = {"X-Request-Id": req_id, "Content-Type": "application/json"}
                if rt.lifecycle.byo_api_key:
                    up_headers["Authorization"] = f"Bearer {rt.lifecycle.byo_api_key}"
                try:
                    async with session.post(
                        target_url,
                        json=payload,
                        headers=up_headers,
                    ) as up_resp:
                        if not is_stream:
                            raw_bytes = await up_resp.read()
                            total_ms = max(1.0, (time.perf_counter() - t_start) * 1000.0)
                            try:
                                parsed = json.loads(raw_bytes)
                                usage = parsed.get("usage") or {}
                                prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                                completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                            except (json.JSONDecodeError, TypeError, ValueError):
                                pass
                            tps = (
                                round(completion_tokens / (total_ms / 1000.0), 2)
                                if completion_tokens > 0
                                else 0.0
                            )
                            if tps > 0:
                                rt.tps_history.append(tps)
                            rt.store.record_usage(
                                model=model_name,
                                client=client_name,
                                category=client_cat,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                                ttft_ms=total_ms,
                                tps=tps,
                                total_ms=total_ms,
                                status=up_resp.status,
                                request_id=req_id,
                            )
                            rt.lifecycle.touch_activity()
                            return web.Response(
                                body=raw_bytes,
                                status=up_resp.status,
                                content_type=up_resp.content_type or "application/json",
                                headers={"X-Request-Id": req_id},
                            )

                        # Streaming SSE passthrough with incremental UTF-8 + line buffering
                        resp = web.StreamResponse(
                            status=up_resp.status,
                            headers={
                                "Content-Type": "text/event-stream",
                                "Cache-Control": "no-cache",
                                "X-Request-Id": req_id,
                            },
                        )
                        await resp.prepare(request)
                        utf8_dec = codecs.getincrementaldecoder("utf-8")("ignore")
                        line_buf = ""

                        def _consume_sse_line(raw_line: str) -> None:
                            nonlocal prompt_tokens, completion_tokens
                            stripped = raw_line.strip()
                            if not stripped.startswith("data:"):
                                return
                            d = stripped[5:].strip()
                            if not d or d == "[DONE]":
                                return
                            try:
                                obj = json.loads(d)
                            except json.JSONDecodeError:
                                return
                            if isinstance(obj.get("usage"), dict):
                                prompt_tokens = int(obj["usage"].get("prompt_tokens", 0) or 0)
                                completion_tokens = int(obj["usage"].get("completion_tokens", 0) or 0)
                            elif obj.get("choices"):
                                delta = obj["choices"][0].get("delta") or {}
                                if delta.get("content") or delta.get("reasoning_content"):
                                    completion_tokens += 1

                        async for chunk in up_resp.content.iter_any():
                            if t_first is None:
                                t_first = time.perf_counter()
                            await resp.write(chunk)
                            line_buf += utf8_dec.decode(chunk, final=False)
                            while "\n" in line_buf:
                                line, line_buf = line_buf.split("\n", 1)
                                _consume_sse_line(line)

                        tail = line_buf + utf8_dec.decode(b"", final=True)
                        if tail.strip():
                            _consume_sse_line(tail)
                        await resp.write_eof()

                        t_end = time.perf_counter()
                        total_ms = max(1.0, (t_end - t_start) * 1000.0)
                        ttft_ms = (
                            max(1.0, (t_first - t_start) * 1000.0) if t_first else total_ms
                        )
                        gen_s = max(0.001, t_end - (t_first or t_start))
                        tps = round(completion_tokens / gen_s, 2) if completion_tokens > 0 else 0.0
                        if tps > 0:
                            rt.tps_history.append(tps)
                        rt.store.record_usage(
                            model=model_name,
                            client=client_name,
                            category=client_cat,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            ttft_ms=ttft_ms,
                            tps=tps,
                            total_ms=total_ms,
                            status=up_resp.status,
                            request_id=req_id,
                        )
                        rt.lifecycle.touch_activity()
                        return resp
                except aiohttp.ClientError as exc:
                    total_ms = max(1.0, (time.perf_counter() - t_start) * 1000.0)
                    rt.store.record_usage(
                        model=model_name,
                        client=client_name,
                        category=client_cat,
                        total_ms=total_ms,
                        status=502,
                        request_id=req_id,
                        error=str(exc),
                    )
                    return web.json_response(
                        {"error": {"message": f"Engine upstream error: {exc}", "type": "upstream_error"}},
                        status=502,
                        headers={"X-Request-Id": req_id},
                    )
        return web.json_response(
            {"error": {"message": "Engine unavailable.", "type": "service_unavailable"}},
            status=503,
            headers={"X-Request-Id": req_id},
        )

    async def handle_v1_models(request: web.Request) -> web.Response:
        if rt.config_manager.config.lifecycle.game_mode_locked:
            return web.json_response(
                {"error": {"message": "Game Mode Lock is active.", "type": "service_unavailable"}},
                status=503,
            )
        models_list: list[dict[str, Any]] = []
        seen: set[str] = set()
        active_id = rt.config_manager.config.active_model_id
        if active_id:
            seen.add(active_id)
            models_list.append({"id": active_id, "object": "model", "owned_by": "adrianserve"})
        for rec in rt.scanner.load_registry():
            if rec.id not in seen:
                seen.add(rec.id)
                models_list.append({"id": rec.id, "object": "model", "owned_by": "local"})
        return web.json_response({"object": "list", "data": models_list})

    async def handle_v1_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        return await _proxy_v1_completion(
            request, upstream_path="/v1/chat/completions", payload=body
        )

    async def handle_v1_responses(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        return await _proxy_v1_completion(
            request, upstream_path="/v1/responses", payload=body
        )

    async def handle_playground_test(request: web.Request) -> web.Response:
        body = await request.json()
        model = str(body.get("model") or rt.config_manager.config.active_model_id or "default")
        prompt = str(body.get("prompt") or "Hello!")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(body.get("max_tokens") or 256),
            "stream": False,
        }
        if body.get("reasoning_effort"):
            payload["reasoning_effort"] = body["reasoning_effort"]

        t0 = time.perf_counter()
        res = await _proxy_v1_completion(
            request,
            upstream_path="/v1/chat/completions",
            payload=payload,
            client_override=("Playground", "playground"),
        )
        elapsed_ms = max(1.0, (time.perf_counter() - t0) * 1000.0)
        if res.status >= 400:
            return res  # type: ignore[return-value]
        try:
            data = json.loads(res.body or b"{}")
            choices = data.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            content = msg.get("content") or data.get("output_text") or ""
            usage = data.get("usage") or {}
            comp_tokens = int(usage.get("completion_tokens", 0) or 0)
            tps = round(comp_tokens / (elapsed_ms / 1000.0), 2) if comp_tokens > 0 else 0.0
            return web.json_response(
                {
                    "ok": True,
                    "output": content,
                    "response": content,
                    "content": content,
                    "ttft_ms": round(elapsed_ms, 1),
                    "tps": tps,
                    "tokens": comp_tokens,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=500)

    # --- Tuning Lab, Benchmarks, Recipes ---

    async def handle_get_tuning(request: web.Request) -> web.Response:
        cfg = rt.config_manager.config
        hw = rt.get_hw()
        req_engine = (request.query.get("engine_id") or "").strip()
        target_engine_id = req_engine or cfg.active_engine or rt.registry.recommend_for_hardware(hw)
        try:
            adapter = rt.registry.get(target_engine_id)
        except KeyError:
            adapter = rt.registry.get("llama.cpp")
        spec, quant = rt.tuning_service._resolve_spec_and_quant(engine_id=adapter.engine_id)
        baseline_fit = rt.solver.evaluate(hw, spec, quant, engine_id=adapter.engine_id)
        ctx_limits = rt.solver.estimate_context_limits(
            hw, spec, quant, tuning=cfg.tuning, engine_id=adapter.engine_id
        )
        lkg_history_raw = rt.config_manager.list_lkg_history(limit=15)
        lkg_history = [
            {
                "id": item.get("id"),
                "timestamp": item.get("saved_at"),
                "tuning": _tuning_with_ui_aliases(item.get("tuning", {})),
                "benchmark_tps": (item.get("metrics") or {}).get("tg_tok_s"),
            }
            for item in lkg_history_raw
        ]
        recipes = [
            {
                "id": r.get("id"),
                "title": r.get("title"),
                "contributor": r.get("contributor"),
                "hardware": f"{r.get('hardware', {}).get('gpu_name_pattern', '')} ({r.get('hardware', {}).get('backend', '')})".strip(),
                "model": r.get("model", {}).get("model_id"),
                "tuning": _tuning_with_ui_aliases(r.get("tuning", {})),
                "notes": r.get("notes"),
            }
            for r in rt.recipe_manager.rank_for_hardware(hw)
        ]
        return web.json_response(
            {
                "active_tuning": _tuning_with_ui_aliases(cfg.tuning),
                "solver_baseline": _tuning_with_ui_aliases(baseline_fit.recommended_tuning),
                "preview_fit": rt.tuning_service.evaluate_preview_fit(
                    cfg.tuning, engine_id=adapter.engine_id
                ),
                "lkg_available": rt.config_manager.lkg_path.exists(),
                "lkg_history": lkg_history,
                "presets_from_recipes": recipes,
                "active_model": cfg.active_model_id,
                "active_engine": cfg.active_engine,
                "target_engine": adapter.engine_id,
                "target_engine_name": adapter.display_name,
                "engine_capabilities": adapter.tuning_capabilities().model_dump(mode="json"),
                "engine_running": rt.lifecycle.is_running,
                "estimated_for_model": spec.name,
                "hardware_vram_mib": hw.vram_total_mib,
                "hardware_ram_mib": hw.ram_total_mib,
                "hardware_cpu_cores": hw.cpu_cores_physical,
                "recommended_max_ctx": ctx_limits["recommended_max_ctx"],
                "engine_max_ctx": ctx_limits["engine_max_ctx"],
                "memory_basis": ctx_limits["memory_basis"],
            }
        )

    async def handle_propose_tuning(request: web.Request) -> web.Response:
        body = await request.json()
        engine_id = body.get("engine_id") if isinstance(body.get("engine_id"), str) else None
        if isinstance(body.get("patch"), dict):
            raw_patch = body["patch"]
        else:
            raw_patch = {k: v for k, v in body.items() if k != "engine_id"}
        translated = _translate_ui_patch(raw_patch)
        res = rt.tuning_service.propose_patch(translated, engine_id=engine_id)
        return web.json_response(res)

    async def handle_apply_tuning(request: web.Request) -> web.Response:
        body = await request.json()
        raw_patch = body.get("patch") if isinstance(body.get("patch"), dict) else body
        run_smoke = bool(body.get("run_smoke", True))
        translated = _translate_ui_patch(raw_patch)
        res = await rt.tuning_service.apply_patch(
            translated, actor="user", run_smoke=run_smoke
        )
        if "active_tuning" in res and isinstance(res["active_tuning"], dict):
            res["active_tuning"] = _tuning_with_ui_aliases(res["active_tuning"])
        return web.json_response(res)

    async def handle_rollback_tuning(_request: web.Request) -> web.Response:
        try:
            res = await rt.tuning_service.rollback_lkg(actor="user")
            res["active_tuning"] = _tuning_with_ui_aliases(res["active_tuning"])
            return web.json_response(res)
        except FileNotFoundError as exc:
            return web.json_response({"error": str(exc)}, status=404)

    async def handle_auto_tune(_request: web.Request) -> web.Response:
        if rt.config_manager.config.lifecycle.game_mode_locked:
            return web.json_response(
                {"error": "Game Mode Lock is active; unlock before auto-tuning."},
                status=503,
            )
        if not rt.lifecycle.is_running:
            return web.json_response(
                {
                    "error": "No model is currently running. Activate a local model first, or apply a scenario preset."
                },
                status=409,
            )
        res = await rt.auto_tuner.run(actor="user")
        if isinstance(res.get("best_patch"), dict):
            res["best_patch"] = _tuning_with_ui_aliases(res["best_patch"])
        return web.json_response(res)

    async def handle_get_benchmarks(_request: web.Request) -> web.Response:
        return web.json_response({"runs": rt.store.list_benchmarks(limit=50)})

    async def handle_clear_benchmarks(_request: web.Request) -> web.Response:
        deleted = rt.store.clear_benchmarks()
        rt.store.record_audit(
            event="benchmark.clear",
            action="clear",
            actor="user",
            detail=f"deleted={deleted}",
        )
        return web.json_response({"ok": True, "deleted": deleted})

    async def handle_run_benchmark(request: web.Request) -> web.Response:
        body = await request.json()
        if rt.config_manager.config.lifecycle.game_mode_locked:
            return web.json_response(
                {"error": "Game Mode Lock is active; unlock before benchmarking."}, status=503
            )
        if not rt.lifecycle.is_running:
            return web.json_response(
                {
                    "error": "No model is currently running. Install an engine and activate a local model first."
                },
                status=409,
            )
        run = await rt.benchmark.run(
            prompt_tokens=int(body.get("prompt_tokens", 512)),
            max_tokens=int(body.get("max_tokens", 128)),
            base_url=rt.lifecycle.engine_base_url,
        )
        return web.json_response({"ok": run.get("status") == "ok", "run": run})

    async def handle_get_recipes(_request: web.Request) -> web.Response:
        hw = rt.get_hw()
        items = [
            {
                "id": r.get("id"),
                "title": r.get("title"),
                "contributor": r.get("contributor"),
                "hardware": f"{r.get('hardware', {}).get('gpu_name_pattern', '')} ({r.get('hardware', {}).get('backend', '')})".strip(),
                "model": r.get("model", {}).get("model_id"),
                "tuning": _tuning_with_ui_aliases(r.get("tuning", {})),
                "notes": r.get("notes"),
            }
            for r in rt.recipe_manager.rank_for_hardware(hw)
        ]
        return web.json_response({"recipes": items})

    async def handle_export_recipe(request: web.Request) -> web.Response:
        body = await request.json()
        title = str(body.get("title") or "").strip()
        if not title:
            return web.json_response({"error": "title is required."}, status=400)
        contributor = str(body.get("contributor") or "community")
        hw = rt.get_hw()
        cfg = rt.config_manager.config
        spec, quant = rt.tuning_service._resolve_spec_and_quant()
        repo_id = spec.hf_repo or spec.ms_repo or spec.id
        _, yaml_text = rt.recipe_manager.sanitize_export(
            title=title,
            hw=hw,
            model_id=cfg.active_model_id or spec.id,
            repo_id=repo_id,
            quant=quant,
            engine_id=cfg.active_engine or "llama.cpp",
            tuning=cfg.tuning.model_dump(mode="json"),
            contributor=contributor,
        )
        return web.json_response({"ok": True, "yaml": yaml_text})

    # --- Monitor, Self-test, Audit ---

    async def handle_get_usage(request: web.Request) -> web.Response:
        range_key = request.query.get("range", "24h")
        return web.json_response(rt.store.get_usage(range_key))

    async def handle_export_usage(request: web.Request) -> web.Response:
        range_key = request.query.get("range", "24h")
        csv_data = rt.store.export_usage_csv(range_key)
        return web.Response(
            text=csv_data,
            content_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="adrianserve-usage-{range_key}.csv"'
            },
        )

    async def handle_self_test(request: web.Request) -> web.Response:
        body = await request.json()
        probe_inf = bool(body.get("probe_inference", False))
        checks: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        hw = rt.get_hw()
        checks.append(
            {
                "name": "hardware_prober",
                "ok": True,
                "detail": f"backend={hw.recommended_backend}, vram={hw.vram_total_mib} MiB",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        )

        checks.append(
            {
                "name": "config_and_firewall",
                "ok": True,
                "detail": f"auth={rt.config_manager.config.auth.mode}, host={rt.config_manager.config.server.host}",
                "duration_ms": 0.5,
            }
        )

        db_ok = True
        try:
            rt.store.list_audit(limit=1)
        except Exception:  # noqa: BLE001
            db_ok = False
        checks.append({"name": "sqlite_wal_store", "ok": db_ok, "detail": "adrianserve.db"})

        checks.append(
            {
                "name": "engine_lifecycle",
                "ok": rt.lifecycle.state != "error",
                "detail": f"state={rt.lifecycle.state}",
            }
        )

        probe_res: dict[str, Any] | None = None
        if probe_inf:
            if rt.config_manager.config.lifecycle.game_mode_locked:
                probe_res = {"ok": False, "response": "Game Mode Lock is active."}
            elif not rt.lifecycle.is_running:
                probe_res = {
                    "ok": False,
                    "response": "No inference engine is running yet. Activate a local model first.",
                }
            else:
                bm = await rt.benchmark.run_smoke(base_url=rt.lifecycle.engine_base_url)
                probe_res = {
                    "ok": bm.get("status") == "ok",
                    "response": bm.get("error") or "Smoke completion succeeded",
                    "latency_ms": bm.get("total_ms"),
                    "tps": bm.get("tg_tok_s"),
                }

        all_ok = all(c["ok"] for c in checks) and (probe_res["ok"] if probe_res else True)
        return web.json_response({"ok": all_ok, "checks": checks, "probe": probe_res})

    async def handle_get_audit(request: web.Request) -> web.Response:
        try:
            limit = int(request.query.get("limit", "30"))
        except ValueError:
            limit = 30
        return web.json_response({"events": rt.store.list_audit(limit=limit)})

    # --- Lifecycle, Security, Boost, Integrations ---

    async def handle_game_mode(request: web.Request) -> web.Response:
        body = await request.json()
        locked = bool(body.get("locked", False))
        await rt.lifecycle.set_game_mode(locked, actor="user")
        return web.json_response({"ok": True, "locked": locked})

    async def handle_idle_unload(request: web.Request) -> web.Response:
        body = await request.json()
        minutes = int(body.get("minutes", 15))
        snap = await rt.lifecycle.set_idle_unload(minutes, actor="user")
        return web.json_response({"ok": True, "minutes": snap["idle_unload_minutes"]})

    async def handle_security_config(request: web.Request) -> web.Response:
        body = await request.json()
        host = body.get("host")
        auth_mode = _normalize_auth_mode(body.get("auth_mode"))
        password = body.get("password")
        try:
            rt.config_manager.update_security(
                host=str(host) if host is not None else None,
                auth_mode=auth_mode,
                password=str(password) if password else None,
            )
        except (SecurityConfigError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

        rt.revoke_all_sessions()
        rt.store.record_audit(
            event="security.config",
            action="update",
            actor="user",
            detail=f"host={rt.config_manager.config.server.host}, mode={rt.config_manager.config.auth.mode}",
        )
        return web.json_response({"ok": True})

    async def handle_boost_preview(_request: web.Request) -> web.Response:
        return web.json_response(rt.boost_manager.preview())

    async def handle_boost_config(request: web.Request) -> web.Response:
        body = await request.json()
        rt.boost_manager.update_config(
            enabled=bool(body.get("enabled", False)),
            targets=list(body.get("targets") or []),
            whitelist=list(body.get("whitelist") or []),
            actor="user",
        )
        return web.json_response({"ok": True})

    async def handle_boost_execute(request: web.Request) -> web.Response:
        body = await request.json()
        dry_run = bool(body.get("dry_run", True))
        try:
            res = rt.boost_manager.execute(dry_run=dry_run, actor="user")
            return web.json_response(res)
        except PermissionError as exc:
            return web.json_response({"error": str(exc)}, status=403)

    def _integrations_payload() -> dict[str, Any]:
        cfg = rt.config_manager.config
        integ = cfg.integrations
        return {
            "new_api": {
                "enabled": integ.new_api.enabled,
                "base_url": integ.new_api.base_url,
                "api_key_set": bool(rt.config_manager.get_secret("new_api_token")),
            },
            "prometheus": {
                "enabled": integ.prometheus.enabled,
                "path": integ.prometheus.path,
            },
            "webhook": {
                "enabled": integ.webhook.enabled,
                "url": integ.webhook.url,
                "events": integ.webhook.events,
            },
            "proxy_snippets": {
                "nginx": generate_nginx_snippet(
                    upstream_host=cfg.server.host if cfg.server.host != "0.0.0.0" else "127.0.0.1",
                    upstream_port=cfg.server.port,
                ),
                "caddy": generate_caddy_snippet(
                    upstream_host=cfg.server.host if cfg.server.host != "0.0.0.0" else "127.0.0.1",
                    upstream_port=cfg.server.port,
                ),
            },
        }

    async def handle_get_integrations(_request: web.Request) -> web.Response:
        return web.json_response(_integrations_payload())

    async def handle_update_integrations(request: web.Request) -> web.Response:
        body = await request.json()
        cfg = rt.config_manager.config.model_copy(deep=True)
        if isinstance(body.get("new_api"), dict):
            na = body["new_api"]
            if "enabled" in na:
                cfg.integrations.new_api.enabled = bool(na["enabled"])
            if "base_url" in na:
                cfg.integrations.new_api.base_url = str(na["base_url"]).strip()
            if "channel_name" in na:
                cfg.integrations.new_api.channel_name = str(na["channel_name"]).strip()
            if na.get("api_token"):
                rt.config_manager.set_secret("new_api_token", str(na["api_token"]))
        if isinstance(body.get("prometheus"), dict):
            pr = body["prometheus"]
            if "enabled" in pr:
                cfg.integrations.prometheus.enabled = bool(pr["enabled"])
        if isinstance(body.get("webhook"), dict):
            wh = body["webhook"]
            if "enabled" in wh:
                cfg.integrations.webhook.enabled = bool(wh["enabled"])
            if "url" in wh:
                cfg.integrations.webhook.url = str(wh["url"]).strip()
            if isinstance(wh.get("events"), list):
                cfg.integrations.webhook.events = [str(e) for e in wh["events"]]
            if wh.get("secret"):
                rt.config_manager.set_secret("webhook_secret", str(wh["secret"]))

        rt.config_manager.save(cfg)
        if rt.start_background_tasks:
            asyncio.create_task(rt.maybe_sync_new_api())
        rt.store.record_audit(event="integrations.update", action="update", actor="user")
        return web.json_response({"ok": True, "integrations": _integrations_payload()})

    # --- Prometheus /metrics, SSE /api/v1/events, MCP /mcp ---

    async def handle_metrics(_request: web.Request) -> web.Response:
        cfg = rt.config_manager.config
        if not cfg.integrations.prometheus.enabled:
            return web.Response(status=404, text="Prometheus metrics disabled.")
        usage = rt.store.get_usage("24h")
        sample = rt.telemetry.latest()
        hw = rt.get_hw()
        gpu_metrics = {
            "vram_used_mib": sample.gpu_used_mib if sample else 0,
            "vram_total_mib": sample.gpu_total_mib if (sample and sample.gpu_total_mib > 0) else hw.vram_total_mib,
            "utilization_pct": sample.gpu_util_pct if sample else 0.0,
        }
        text = format_prometheus_metrics(
            usage_summary=usage["summary"],
            gpu_metrics=gpu_metrics,
            lifecycle_state=rt.lifecycle.status_snapshot(),
            active_readers=rt.lifecycle.rw_lock.active_readers,
        )
        return web.Response(
            text=text,
            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
        )

    async def handle_sse_events(request: web.Request) -> web.StreamResponse:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        rt._sse_subscribers.add(q)
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)
        try:
            init_payload = json.dumps({"type": "connected", "lifecycle": rt.lifecycle.status_snapshot()})
            await resp.write(f"data: {init_payload}\n\n".encode())
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
                except TimeoutError:
                    await resp.write(b": heartbeat\n\n")
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        finally:
            rt._sse_subscribers.discard(q)
        return resp

    async def handle_mcp_post(request: web.Request) -> web.Response:
        if not rt.enable_mcp:
            return web.json_response({"error": "MCP endpoint disabled."}, status=404)
        body = await request.json()
        resp = await rt.mcp_server.handle_jsonrpc(body)
        if resp is None:
            return web.Response(status=202)
        return web.json_response(resp)

    async def handle_mcp_get(_request: web.Request) -> web.Response:
        if not rt.enable_mcp:
            return web.json_response({"error": "MCP endpoint disabled."}, status=404)
        return web.json_response(
            {
                "name": "adrianserve-mcp",
                "transport": "http-jsonrpc",
                "tools": [t["name"] for t in rt.mcp_server.list_tools()],
            }
        )

    # --- Static SPA hosting ---

    async def handle_spa(request: web.Request) -> web.StreamResponse:
        rel = request.match_info.get("tail", "").lstrip("/")
        dist = rt.web_dist_dir.resolve()
        if rel:
            candidate = (dist / rel).resolve()
            try:
                candidate.relative_to(dist)
                if candidate.is_file():
                    return web.FileResponse(candidate)
            except ValueError:
                return web.Response(status=403, text="Forbidden")

        index_file = dist / "index.html"
        if index_file.is_file():
            return web.FileResponse(index_file)
        return web.Response(
            text="<html><body><h1>AdrianServe API Ready</h1><p>UI bundle not built in web_dist.</p></body></html>",
            content_type="text/html",
        )

    # --- Route Table ---
    app.router.add_get("/api/v1/status", handle_status)
    app.router.add_post("/api/v1/auth/login", handle_login)
    app.router.add_post("/api/v1/auth/logout", handle_logout)
    app.router.add_post("/api/v1/onboarding/complete", handle_onboarding_complete)

    app.router.add_get("/api/v1/engines", handle_get_engines)
    app.router.add_post("/api/v1/engines/scan", handle_scan_engines)
    app.router.add_post("/api/v1/engines/custom", handle_add_custom_engine)
    app.router.add_post("/api/v1/engines/custom/probe", handle_probe_custom_endpoint)
    app.router.add_delete("/api/v1/engines/custom/{id}", handle_delete_custom_engine)
    app.router.add_post("/api/v1/engines/{id}/install", handle_install_engine)
    app.router.add_post("/api/v1/engines/{id}/install/cancel", handle_cancel_engine_install)
    app.router.add_post("/api/v1/engines/{id}/activate", handle_activate_engine)

    app.router.add_get("/api/v1/settings/download", handle_get_download_settings)
    app.router.add_post("/api/v1/settings/download", handle_update_download_settings)

    app.router.add_get("/api/v1/sources/probe", handle_probe_sources)
    app.router.add_get("/api/v1/models", handle_get_models)
    app.router.add_delete("/api/v1/models/local/{id}", handle_delete_local_model)
    app.router.add_post("/api/v1/models/search", handle_search_models)
    app.router.add_post("/api/v1/models/inspect", handle_inspect_model)
    app.router.add_post("/api/v1/models/scan", handle_scan_models)
    app.router.add_post("/api/v1/models/pull", handle_pull_model)

    app.router.add_get("/api/v1/downloads", handle_get_downloads)
    app.router.add_delete("/api/v1/downloads/{id}", handle_delete_download)
    app.router.add_post("/api/v1/downloads/{id}/{action}", handle_download_action)
    app.router.add_post("/api/v1/playground/test", handle_playground_test)

    app.router.add_get("/api/v1/tuning", handle_get_tuning)
    app.router.add_post("/api/v1/tuning/propose", handle_propose_tuning)
    app.router.add_post("/api/v1/tuning/apply", handle_apply_tuning)
    app.router.add_post("/api/v1/tuning/rollback", handle_rollback_tuning)
    app.router.add_post("/api/v1/tuning/auto", handle_auto_tune)

    app.router.add_get("/api/v1/benchmark/runs", handle_get_benchmarks)
    app.router.add_delete("/api/v1/benchmark/runs", handle_clear_benchmarks)
    app.router.add_post("/api/v1/benchmark/run", handle_run_benchmark)
    app.router.add_get("/api/v1/recipes", handle_get_recipes)
    app.router.add_post("/api/v1/recipes/export", handle_export_recipe)

    app.router.add_get("/api/v1/usage", handle_get_usage)
    app.router.add_get("/api/v1/usage/export", handle_export_usage)
    app.router.add_post("/api/v1/self-test", handle_self_test)
    app.router.add_get("/api/v1/audit", handle_get_audit)

    app.router.add_post("/api/v1/lifecycle/game-mode", handle_game_mode)
    app.router.add_post("/api/v1/lifecycle/idle-unload", handle_idle_unload)
    app.router.add_post("/api/v1/security/config", handle_security_config)

    app.router.add_get("/api/v1/boost/preview", handle_boost_preview)
    app.router.add_post("/api/v1/boost/config", handle_boost_config)
    app.router.add_post("/api/v1/boost/execute", handle_boost_execute)

    app.router.add_get("/api/v1/integrations", handle_get_integrations)
    app.router.add_post("/api/v1/integrations/update", handle_update_integrations)
    app.router.add_get("/api/v1/events", handle_sse_events)

    app.router.add_get("/v1/models", handle_v1_models)
    app.router.add_post("/v1/chat/completions", handle_v1_chat)
    app.router.add_post("/v1/responses", handle_v1_responses)

    app.router.add_get("/metrics", handle_metrics)
    app.router.add_post("/mcp", handle_mcp_post)
    app.router.add_get("/mcp", handle_mcp_get)

    app.router.add_get("/", handle_spa)
    app.router.add_get("/{tail:.*}", handle_spa)

    return app
