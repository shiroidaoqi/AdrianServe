"""Tests for BenchmarkRunner, TuningService transactional LKG rollback, and AutoTuner."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from adrianserve.catalog.solver import ProfileSolver
from adrianserve.config.firewall import TuningFirewall
from adrianserve.config.manager import ConfigManager
from adrianserve.config.models import ModelRecord
from adrianserve.hardware.prober import GpuDevice, HardwareProfile
from adrianserve.proxy.lifecycle import EngineLifecycleManager, ManagedProcess
from adrianserve.proxy.store import StateStore
from adrianserve.tuning.benchmark import BenchmarkRunner
from adrianserve.tuning.service import TuningService
from adrianserve.tuning.tuner import AutoTuner


class _FakeProcess:
    def __init__(self, pid: int = 1234, exit_code: int | None = None) -> None:
        self._pid = pid
        self._rc = exit_code

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def returncode(self) -> int | None:
        return self._rc

    async def terminate_gracefully(self, timeout: float = 8.0) -> None:
        if self._rc is None:
            self._rc = 0


def _sample_hw() -> HardwareProfile:
    return HardwareProfile(
        os="windows",
        arch="AMD64",
        cpu_name="TestCPU",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        simd_flags=["avx2"],
        ram_total_mib=32768,
        ram_available_mib=24000,
        gpus=[
            GpuDevice(
                index=0,
                vendor="nvidia",
                name="NVIDIA RTX 4090",
                vram_total_mib=24576,
                vram_free_mib=23000,
                backend_support=["cuda", "vulkan"],
            )
        ],
        is_desktop_session=True,
        recommended_backend="cuda",
        vram_total_mib=24576,
        vram_free_mib=23000,
    )


def _setup_tuning_stack(
    tmp_path: Path,
    *,
    process_starter: Any = None,
    health_checker: Any = None,
    smoke_probe: Any = None,
    transport: Any = None,
) -> tuple[ConfigManager, StateStore, EngineLifecycleManager, BenchmarkRunner, TuningService]:
    cm = ConfigManager(tmp_path)
    model_file = tmp_path / "models" / "qwen3-8b.gguf"
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_bytes(b"GGUF" + b"\x00" * 64)

    rec = ModelRecord(
        id="qwen3-8b",
        name="Qwen3-8B",
        local_path=str(model_file),
        format="gguf",
        quant="Q4_K_M",
        size_bytes=5_030_000_000,
        verified=True,
    )
    cfg = cm.config.model_copy(deep=True)
    cfg.active_engine = "llama.cpp"
    cfg.active_model_id = rec.id
    cm.save(cfg)

    store = StateStore(tmp_path / "adrianserve.db")
    from adrianserve.engines.registry import EngineRegistry

    async def _default_starter(cmd: list[str], host: str, port: int) -> ManagedProcess:
        return _FakeProcess()

    async def _default_health(url: str) -> bool:
        return True

    lifecycle = EngineLifecycleManager(
        config_manager=cm,
        registry=EngineRegistry(),
        store=store,
        model_resolver=lambda mid: rec if mid == rec.id else None,
        process_starter=process_starter or _default_starter,
        health_checker=health_checker or _default_health,
        health_timeout_seconds=1.0,
        health_poll_interval=0.02,
    )

    async def _default_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> AsyncIterator[bytes]:
        yield b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        yield b'data: {"choices":[{"delta":{"content":" world"}}],"usage":{"prompt_tokens":32,"completion_tokens":16},"timings":{"prompt_per_second":640.0,"predicted_per_second":85.5}}\n\n'
        yield b"data: [DONE]\n\n"

    bench = BenchmarkRunner(
        config_manager=cm,
        store=store,
        transport=transport or _default_transport,
    )
    events: list[dict[str, Any]] = []

    async def _on_event(ev: dict[str, Any]) -> None:
        events.append(ev)

    svc = TuningService(
        config_manager=cm,
        firewall=TuningFirewall(),
        solver=ProfileSolver(),
        store=store,
        lifecycle=lifecycle,
        benchmark=bench,
        hw_provider=_sample_hw,
        model_resolver=lambda mid: rec if mid == rec.id else None,
        smoke_probe=smoke_probe,
        on_event=_on_event,
    )
    return cm, store, lifecycle, bench, svc


async def test_benchmark_runner_records_metrics(tmp_path: Path) -> None:
    _cm, store, _lc, bench, _svc = _setup_tuning_stack(tmp_path)
    try:
        res = await bench.run(prompt_tokens=64, max_tokens=16)
        assert res["status"] == "ok"
        assert res["pp_tok_s"] == 640.0
        assert res["tg_tok_s"] == 85.5
        assert res["ttft_ms"] > 0

        rows = store.list_benchmarks()
        assert len(rows) == 1
        assert rows[0]["id"] == res["id"]
    finally:
        store.close()


async def test_propose_patch_rejects_forbidden_keys_and_previews_fit(tmp_path: Path) -> None:
    _cm, store, _lc, _bench, svc = _setup_tuning_stack(tmp_path)
    try:
        bad = svc.propose_patch({"host": "0.0.0.0", "ctx_size": 4096})
        assert bad["valid"] is False
        assert bad["errors"]

        good = svc.propose_patch({"ctx_size": 16384, "kv_cache_k": "q8_0"})
        assert good["valid"] is True
        assert "ctx_size" in good["diff"]
        assert good["preview_fit"]["fit_tier"] in {"green", "yellow", "red"}
    finally:
        store.close()


async def test_apply_patch_auto_rollback_on_subprocess_crash(tmp_path: Path) -> None:
    starts = 0

    async def _flaky_starter(cmd: list[str], host: str, port: int) -> ManagedProcess:
        nonlocal starts
        starts += 1
        # 1st restart (the bad patch) crashes with OOM exit code 137; rollback restart succeeds
        if "--ctx-size" in cmd and cmd[cmd.index("--ctx-size") + 1] == "131072":
            return _FakeProcess(pid=2001, exit_code=137)
        return _FakeProcess(pid=2002, exit_code=None)

    cm, store, _lc, _bench, svc = _setup_tuning_stack(tmp_path, process_starter=_flaky_starter)
    try:
        original_ctx = cm.config.tuning.ctx_size
        res = await svc.apply_patch({"ctx_size": 131072}, actor="test", run_smoke=True)
        assert res["ok"] is False
        assert res["rolled_back"] is True
        assert cm.config.tuning.ctx_size == original_ctx
        assert starts >= 2

        audits = store.list_audit()
        assert any(a["action"] == "auto_rollback" for a in audits)
        hist = store.list_tuning_history()
        assert any(h["status"] == "rolled_back" for h in hist)
    finally:
        store.close()


async def test_apply_patch_auto_rollback_on_smoke_failure(tmp_path: Path) -> None:
    async def _failing_smoke() -> dict[str, Any]:
        return {"status": "error", "error": "Simulated smoke failure"}

    cm, store, _lc, _bench, svc = _setup_tuning_stack(tmp_path, smoke_probe=_failing_smoke)
    try:
        before_batch = cm.config.tuning.batch_size
        res = await svc.apply_patch({"batch_size": 4096}, actor="test", run_smoke=True)
        assert res["ok"] is False
        assert res["rolled_back"] is True
        assert cm.config.tuning.batch_size == before_batch
    finally:
        store.close()


async def test_apply_patch_and_manual_rollback(tmp_path: Path) -> None:
    cm, store, _lc, _bench, svc = _setup_tuning_stack(tmp_path)
    try:
        res = await svc.apply_patch({"batch_size": 2048}, actor="user", run_smoke=True)
        assert res["ok"] is True
        assert res["rolled_back"] is False
        assert cm.config.tuning.batch_size == 2048

        rb = await svc.rollback_lkg(actor="user")
        assert rb["ok"] is True
        assert cm.config.tuning.batch_size == 1024
    finally:
        store.close()


async def test_auto_tuner_selects_fastest_candidate(tmp_path: Path) -> None:
    cm, store, _lc, _bench, _svc = _setup_tuning_stack(tmp_path)

    async def _variable_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> AsyncIterator[bytes]:
        # Higher batch_size yields faster predicted_per_second in this simulated engine
        batch = cm.config.tuning.batch_size
        tps = 120.0 if batch >= 2048 else 75.0
        chunk = {
            "choices": [{"delta": {"content": "ok"}}],
            "usage": {"prompt_tokens": 32, "completion_tokens": 16},
            "timings": {"prompt_per_second": 500.0, "predicted_per_second": tps},
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    # Rebuild stack with variable transport linked to cm
    store.close()
    cm, store, _lifecycle, bench, svc = _setup_tuning_stack(tmp_path, transport=_variable_transport)
    events: list[dict[str, Any]] = []

    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    tuner = AutoTuner(tuning_service=svc, benchmark=bench, on_event=_emit)
    try:
        res = await tuner.run(prompt_tokens=32, max_tokens=16)
        assert res["ok"] is True
        assert res["committed"] is True
        assert 3 <= res["trials"] <= 5
        assert res["best_benchmark"]["tg_tok_s"] == 120.0
        assert cm.config.tuning.batch_size >= 2048
        assert any(e.get("type") == "auto_tune_progress" for e in events)
        assert any(e.get("type") == "auto_tune_complete" for e in events)
    finally:
        store.close()
