"""Tests for StateStore, WriterPriorityRWLock, Lifecycle, BoostMode, and hardened aiohttp server."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from adrianserve.config.manager import ConfigManager
from adrianserve.config.models import ModelRecord
from adrianserve.engines.registry import EngineRegistry
from adrianserve.hardware.prober import GpuDevice, HardwareProber, HardwareProfile
from adrianserve.proxy.boost_mode import BoostModeManager, ProcessSnapshot
from adrianserve.proxy.lifecycle import (
    EngineLifecycleManager,
    GameModeLockedError,
    WriterPriorityRWLock,
    default_process_starter,
)
from adrianserve.proxy.server import RUNTIME_KEY, create_app
from adrianserve.proxy.store import StateStore


class _DummyProc:
    def __init__(self, pid: int = 4444) -> None:
        self._pid = pid
        self._rc: int | None = None

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def returncode(self) -> int | None:
        return self._rc

    async def terminate_gracefully(self, timeout: float = 8.0) -> None:
        self._rc = 0


class _StaticProber(HardwareProber):
    def probe_sync(self) -> HardwareProfile:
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


def test_state_store_usage_csv_and_prune(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "adrianserve.db")
    try:
        # Insert an expired record (>90 days ago) and a fresh record
        old_ts = time.time() - (95 * 86400)
        store.record_usage(
            model="old-model", prompt_tokens=10, completion_tokens=5, ts_epoch=old_ts
        )
        assert store.prune_old(days=90) >= 1

        store.record_usage(
            model="qwen3-8b",
            client="Cursor",
            category="coding",
            prompt_tokens=120,
            completion_tokens=60,
            ttft_ms=42.5,
            tps=95.0,
            total_ms=670.0,
            status=200,
        )
        usage = store.get_usage("24h")
        assert usage["summary"]["total_requests"] == 1
        assert usage["summary"]["total_tokens"] == 180
        assert usage["by_model"][0]["model"] == "qwen3-8b"
        assert usage["by_client"][0]["client"] == "Cursor"
        assert len(usage["timeseries"]) >= 2

        csv_text = store.export_usage_csv("24h")
        assert "qwen3-8b" in csv_text
        assert "Cursor" in csv_text
    finally:
        store.close()


async def test_writer_priority_rw_lock() -> None:
    lock = WriterPriorityRWLock()
    events: list[str] = []

    async def reader_one() -> None:
        async with lock.read_guard():
            events.append("r1_enter")
            await asyncio.sleep(0.05)
            events.append("r1_exit")

    async def writer() -> None:
        await asyncio.sleep(0.01)
        async with lock.write_guard():
            events.append("w_enter")
            await asyncio.sleep(0.02)
            events.append("w_exit")

    async def reader_two() -> None:
        await asyncio.sleep(0.02)
        async with lock.read_guard():
            events.append("r2_enter")

    await asyncio.gather(reader_one(), writer(), reader_two())
    assert events.index("r1_exit") < events.index("w_enter")
    assert events.index("w_exit") < events.index("r2_enter")


async def test_lifecycle_idle_unload_auto_wake_and_game_mode(tmp_path: Path) -> None:
    cm = ConfigManager(tmp_path)
    rec = ModelRecord(id="qwen3-8b", name="Qwen3-8B", local_path=str(tmp_path / "m.gguf"))
    lc = EngineLifecycleManager(
        config_manager=cm,
        registry=EngineRegistry(),
        model_resolver=lambda mid: rec if mid == rec.id else None,
        process_starter=lambda cmd, h, p: asyncio.sleep(0, result=_DummyProc()),
        health_checker=lambda url: asyncio.sleep(0, result=True),
        health_poll_interval=0.01,
    )
    await lc.activate(engine_id="llama.cpp", model=rec)
    assert lc.is_running is True

    # Simulate idle time exceeding idle_unload_minutes
    await lc.set_idle_unload(1)
    lc._last_activity_mono = time.monotonic() - 120.0
    unloaded = await lc.check_idle_once()
    assert unloaded is True
    assert lc.is_running is False

    # Auto-wake on next inference request
    url = await lc.ensure_ready_for_inference()
    assert url.startswith("http://127.0.0.1:")
    assert lc.is_running is True

    # Game Mode Lock stops engine and blocks /v1/*
    await lc.set_game_mode(True)
    assert lc.is_running is False
    try:
        await lc.ensure_ready_for_inference()
        raise AssertionError("Expected GameModeLockedError")
    except GameModeLockedError:
        pass


def test_boost_mode_defaults_and_safelist(tmp_path: Path) -> None:
    cm = ConfigManager(tmp_path)
    snaps = [
        ProcessSnapshot(pid=100, name="sshd", rss_mib=25.0),
        ProcessSnapshot(pid=101, name="dwm.exe", rss_mib=150.0),
        ProcessSnapshot(pid=102, name="adrianserve.exe", rss_mib=80.0),
        ProcessSnapshot(pid=5000, name="helper-app.exe", rss_mib=320.0),
    ]
    bm = BoostModeManager(config_manager=cm, process_lister=lambda: snaps)

    # Disabled & empty targets by default
    prev = bm.preview()
    assert prev["enabled"] is False
    assert prev["candidates"] == []

    # Even if user adds protected OS processes to targets, safelist prevents matching
    bm.update_config(enabled=False, targets=["sshd", "dwm", "adrianserve", "helper-app"], whitelist=[])
    prev2 = bm.preview()
    assert [c["name"] for c in prev2["candidates"]] == ["helper-app.exe"]

    # Executing with dry_run=False fails while enabled=False
    try:
        bm.execute(dry_run=False)
        raise AssertionError("Expected PermissionError")
    except PermissionError:
        pass

    # Enabling allows dry-run and real execute (mocked without proc_obj terminates cleanly)
    bm.update_config(enabled=True, targets=["helper-app"], whitelist=[])
    exec_res = bm.execute(dry_run=False)
    assert exec_res["affected"] == 1
    assert exec_res["reclaimed_mib"] == 320.0


async def test_proxy_server_security_openai_and_api_contract(tmp_path: Path) -> None:
    # Spin up a tiny mock upstream engine server
    async def mock_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        if body.get("stream"):
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n')
            await resp.write(
                b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4}}\n\n'
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        return web.json_response(
            {
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "Pong"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            }
        )

    async def mock_health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    upstream_app = web.Application()
    upstream_app.router.add_get("/health", mock_health)
    upstream_app.router.add_post("/v1/chat/completions", mock_chat)
    upstream_app.router.add_post("/v1/responses", mock_chat)
    async with TestServer(upstream_app) as upstream_server:
        # Prepare a minimal SPA web_dist
        dist_dir = tmp_path / "web_dist"
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "index.html").write_text("<html><body>AdrianServe UI</body></html>", encoding="utf-8")

        cm_pre = ConfigManager(tmp_path / "state")
        cfg = cm_pre.config.model_copy(deep=True)
        cfg.server.engine_port = upstream_server.port
        cm_pre.save(cfg)

        model_file = tmp_path / "state" / "models" / "qwen3-8b.gguf"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        model_file.write_bytes(b"GGUF" + b"\x00" * 64)

        app = create_app(
            tmp_path / "state",
            hw_prober=_StaticProber(),
            process_starter=lambda cmd, h, p: asyncio.sleep(0, result=_DummyProc()),
            health_checker=lambda url: asyncio.sleep(0, result=True),
            web_dist_dir=dist_dir,
            start_background_tasks=False,
        )
        rt = app[RUNTIME_KEY]
        rec = ModelRecord(
            id="qwen3-8b",
            name="Qwen3-8B",
            local_path=str(model_file),
            format="gguf",
            quant="Q4_K_M",
            size_bytes=5_030_000_000,
            verified=True,
        )
        rt.scanner.register_record(rec)

        async with TestClient(TestServer(app)) as client:
            # 1. Check CSP & SPA hosting
            root_res = await client.get("/")
            assert root_res.status == 200
            assert "default-src 'self'" in root_res.headers["Content-Security-Policy"]
            assert "AdrianServe UI" in await root_res.text()

            # 2. Check onboarding & engines & models
            st = await (await client.get("/api/v1/status")).json()
            assert st["authenticated"] is True
            assert st["auth_required"] is False

            onb = await client.post("/api/v1/onboarding/complete", json={"skip": True})
            assert onb.status == 200

            eng = await (await client.get("/api/v1/engines")).json()
            assert len(eng["engines"]) == 7

            act = await client.post(
                "/api/v1/engines/llama.cpp/activate", json={"model_id": "qwen3-8b"}
            )
            assert act.status == 200

            # 3. OpenAI /v1/models, /v1/chat/completions (stream & non-stream), /v1/responses
            m_res = await client.get("/v1/models")
            assert m_res.status == 200
            assert (await m_res.json())["data"][0]["id"] == "qwen3-8b"

            c_res = await client.post(
                "/v1/chat/completions",
                json={"model": "qwen3-8b", "messages": [{"role": "user", "content": "hi"}]},
                headers={"User-Agent": "Cursor/1.0"},
            )
            assert c_res.status == 200
            assert "X-Request-Id" in c_res.headers
            assert (await c_res.json())["choices"][0]["message"]["content"] == "Pong"

            s_res = await client.post(
                "/v1/chat/completions",
                json={"model": "qwen3-8b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert s_res.status == 200
            assert "data: [DONE]" in await s_res.text()

            # 4. Usage & CSV export & Prometheus /metrics
            u_res = await (await client.get("/api/v1/usage?range=24h")).json()
            assert u_res["summary"]["total_requests"] == 2
            csv_res = await client.get("/api/v1/usage/export?range=24h")
            assert csv_res.status == 200
            assert "Cursor" in await csv_res.text()

            met_res = await client.get("/metrics")
            assert met_res.status == 200
            assert "adrianserve_requests_total 2" in await met_res.text()

            # 5. Tuning UI aliases (n_gpu_layers, kv_cache_type) + propose + apply
            prop_res = await (
                await client.post(
                    "/api/v1/tuning/propose",
                    json={"patch": {"n_gpu_layers": 99, "kv_cache_type": "q8_0", "ctx_size": 16384}},
                )
            ).json()
            assert prop_res["valid"] is True

            # 6. Game Mode Lock blocks /v1/* with 503
            gm_res = await client.post("/api/v1/lifecycle/game-mode", json={"locked": True})
            assert gm_res.status == 200
            blocked = await client.post(
                "/v1/chat/completions",
                json={"model": "qwen3-8b", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert blocked.status == 503

            # 7. Security: reject non-loopback without password, then enable password auth + brute force 429
            bad_sec = await client.post(
                "/api/v1/security/config", json={"host": "0.0.0.0", "auth_mode": "none"}
            )
            assert bad_sec.status == 400

            good_sec = await client.post(
                "/api/v1/security/config",
                json={"host": "127.0.0.1", "auth_mode": "password", "password": "secret-pass"},
            )
            assert good_sec.status == 200

            # Unauthenticated access now returns 401
            unauth = await client.get("/api/v1/engines")
            assert unauth.status == 401

            # Brute-force wrong password triggers 429 lockout
            for _ in range(5):
                bad_login = await client.post("/api/v1/auth/login", json={"password": "wrong"})
                assert bad_login.status == 401
            locked_login = await client.post("/api/v1/auth/login", json={"password": "wrong"})
            assert locked_login.status == 429

            # Clear limiter and test valid login + HttpOnly SameSite=Strict + logout revocation
            rt.rate_limiter.record_success("127.0.0.1")
            ok_login = await client.post("/api/v1/auth/login", json={"password": "secret-pass"})
            assert ok_login.status == 200
            cookie_hdr = ok_login.headers.get("Set-Cookie", "")
            assert "HttpOnly" in cookie_hdr
            assert "SameSite=Strict" in cookie_hdr

            authed_eng = await client.get("/api/v1/engines")
            assert authed_eng.status == 200

            # CSRF cross-origin rejected
            csrf_res = await client.post(
                "/api/v1/lifecycle/game-mode",
                json={"locked": False},
                headers={"Origin": "https://evil.example"},
            )
            assert csrf_res.status == 403

            # Logout revokes session
            await client.post("/api/v1/auth/logout", json={})
            after_logout = await client.get("/api/v1/engines")
            assert after_logout.status == 401

            # /mcp and /metrics enforce authentication and CSRF when password auth is active
            assert (await client.get("/mcp")).status == 401
            assert (
                await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
            ).status == 401
            assert (await client.get("/metrics")).status == 401

            mcp_csrf = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                headers={"Origin": "https://evil.example", "Authorization": "Bearer secret-pass"},
            )
            assert mcp_csrf.status == 403

            mcp_ok = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                headers={"Authorization": "Bearer secret-pass"},
            )
            assert mcp_ok.status == 200
            assert (
                await client.get("/metrics", headers={"Authorization": "Bearer secret-pass"})
            ).status == 200


async def test_real_subprocess_pipe_drain_no_deadlock() -> None:
    script = (
        "import sys, time; "
        "chunk = 'X' * 1024 + '\\n'; "
        "[sys.stdout.write(chunk) or sys.stderr.write(chunk) for _ in range(160)]; "
        "sys.stdout.flush(); sys.stderr.flush(); "
        "time.sleep(5)"
    )
    proc = await default_process_starter([sys.executable, "-c", script], "127.0.0.1", 0)
    try:
        await asyncio.sleep(0.3)
        assert proc.returncode is None
        logs = proc.recent_logs(20)  # type: ignore[attr-defined]
        assert len(logs) > 0
    finally:
        await proc.terminate_gracefully(timeout=3.0)
        assert proc.returncode is not None


async def test_pull_resolves_catalog_filename_and_split_sse_streaming(tmp_path: Path) -> None:
    async def mock_split_chat(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        # Split a single SSE JSON line across two chunks
        await resp.write(b'data: {"choices":[{"delta":{"content":"Hel')
        await asyncio.sleep(0.01)
        await resp.write(b'lo"}}]}\n\n')
        await resp.write(b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5}}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    upstream_app = web.Application()
    upstream_app.router.add_post("/v1/chat/completions", mock_split_chat)

    async with TestServer(upstream_app) as upstream_server:
        cm_pre = ConfigManager(tmp_path / "state")
        cfg = cm_pre.config.model_copy(deep=True)
        cfg.server.engine_port = upstream_server.port
        cm_pre.save(cfg)

        model_file = tmp_path / "state" / "models" / "qwen3-8b.gguf"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        model_file.write_bytes(b"GGUF" + b"\x00" * 64)

        app = create_app(
            tmp_path / "state",
            hw_prober=_StaticProber(),
            process_starter=lambda cmd, h, p: asyncio.sleep(0, result=_DummyProc()),
            health_checker=lambda url: asyncio.sleep(0, result=True),
            start_background_tasks=False,
        )
        rt = app[RUNTIME_KEY]
        rt.scanner.register_record(
            ModelRecord(
                id="qwen3-8b",
                name="Qwen3-8B",
                local_path=str(model_file),
                format="gguf",
                quant="Q4_K_M",
                size_bytes=5_030_000_000,
                verified=True,
            )
        )

        async with TestClient(TestServer(app)) as client:
            await client.post("/api/v1/engines/llama.cpp/activate", json={"model_id": "qwen3-8b"})

            pull_res = await client.post(
                "/api/v1/models/pull",
                json={
                    "source": "hf",
                    "repo_id": "Qwen/Qwen3-8B-GGUF",
                    "variant_name": "Q4_K_M",
                    "model_id": "qwen3-8b",
                },
            )
            assert pull_res.status == 200
            pull_body = await pull_res.json()
            ticket = pull_body["ticket"]
            assert ticket["files"][0]["path"] == "Qwen3-8B-Q4_K_M.gguf"
            assert ticket["total_bytes"] > 0

            stream_res = await client.post(
                "/v1/chat/completions",
                json={"model": "qwen3-8b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert stream_res.status == 200
            assert "data: [DONE]" in await stream_res.text()
            usage = await (await client.get("/api/v1/usage?range=24h")).json()
            assert usage["summary"]["total_tokens"] == 17


async def test_honest_onboarding_search_and_idle_benchmark_guards(tmp_path: Path) -> None:
    app = create_app(
        tmp_path / "state",
        hw_prober=_StaticProber(),
        start_background_tasks=False,
    )
    rt = app[RUNTIME_KEY]

    async def mock_fetcher(url: str, _headers: dict) -> object:
        if "modelscope.cn" in url:
            return {
                "Data": {
                    "Model": {
                        "Models": [
                            {
                                "Path": "Qwen",
                                "Name": "Qwen3-8B-GGUF",
                                "ChineseName": "Qwen3-8B",
                                "Downloads": 700,
                                "Stars": 42,
                                "License": "apache-2.0",
                                "Tags": ["gguf"],
                            }
                        ]
                    }
                }
            }
        return [
            {
                "id": "Qwen/Qwen3-8B-GGUF",
                "downloads": 1000,
                "likes": 50,
                "tags": ["gguf", "license:apache-2.0"],
            }
        ]

    rt.inspector._fetcher = mock_fetcher

    async with TestClient(TestServer(app)) as client:
        # Onboarding refuses to falsely mark un-downloaded model/engine as active
        onb = await client.post(
            "/api/v1/onboarding/complete",
            json={"engine_id": "llama.cpp", "model_id": "qwen3-8b"},
        )
        assert onb.status == 200
        onb_data = await onb.json()
        assert onb_data["status"]["active_model"] is None
        assert onb_data["status"]["active_engine"] is None

        # Search works for both hf and modelscope
        s_hf = await client.post("/api/v1/models/search", json={"source": "hf", "query": "qwen"})
        assert s_hf.status == 200
        assert (await s_hf.json())["results"][0]["repo_id"] == "Qwen/Qwen3-8B-GGUF"

        s_ms = await client.post(
            "/api/v1/models/search", json={"source": "modelscope", "query": "qwen"}
        )
        assert s_ms.status == 200
        assert (await s_ms.json())["results"][0]["repo_id"] == "Qwen/Qwen3-8B-GGUF"

        # Inspecting a bare keyword without '/' returns 400
        bad_ins = await client.post(
            "/api/v1/models/inspect", json={"source": "hf", "repo_id": "qwen"}
        )
        assert bad_ins.status == 400

        # Benchmark returns 409 cleanly when no model/engine is running
        bm_idle = await client.post("/api/v1/benchmark/run", json={"prompt_tokens": 64})
        assert bm_idle.status == 409

        # Self-test probe reports idle engine cleanly
        st_res = await client.post("/api/v1/self-test", json={"probe_inference": True})
        assert st_res.status == 200
        st_body = await st_res.json()
        assert st_body["probe"]["ok"] is False
        assert "No inference engine is running" in st_body["probe"]["response"]

        # Download delete & local model delete endpoints clean state + disk files
        gguf_path = tmp_path / "state" / "models" / "org__demo" / "Demo-Q4_K_M.gguf"
        gguf_path.parent.mkdir(parents=True, exist_ok=True)
        gguf_path.write_bytes(b"GGUF" + b"\x00" * 32)
        pull_res = await client.post(
            "/api/v1/models/pull",
            json={
                "source": "hf",
                "repo_id": "org/demo",
                "variant_name": "Demo-Q4_K_M.gguf",
                "files": [{"path": "Demo-Q4_K_M.gguf", "size_bytes": 36}],
            },
        )
        assert pull_res.status == 200
        tid = (await pull_res.json())["ticket"]["id"]
        del_dl = await client.post(f"/api/v1/downloads/{tid}/delete", json={"delete_files": True})
        assert del_dl.status == 200
        assert not gguf_path.exists()
        assert (await (await client.get("/api/v1/downloads")).json())["active"] == []

        local_file = tmp_path / "state" / "models" / "LocalOne-Q4_K_M.gguf"
        local_file.write_bytes(b"GGUF" + b"\x00" * 32)
        rt.scanner.register_record(
            ModelRecord(
                id="local-one",
                name="LocalOne",
                local_path=str(local_file),
                format="gguf",
                quant="Q4_K_M",
                size_bytes=36,
                shards=[str(local_file)],
                verified=True,
            )
        )
        del_mod = await client.delete("/api/v1/models/local/local-one?delete_files=true")
        assert del_mod.status == 200
        assert not local_file.exists()

        # Custom engine add + delete
        add_eng = await client.post(
            "/api/v1/engines/custom",
            json={
                "display_name": "LM Studio",
                "kind": "openai_endpoint",
                "base_url": "http://127.0.0.1:1234/v1",
                "default_model": "qwen3-local",
            },
        )
        assert add_eng.status == 200
        custom_id = (await add_eng.json())["engine"]["id"]
        engines_list = (await (await client.get("/api/v1/engines")).json())["engines"]
        assert any(e["id"] == custom_id and e["custom"] is True for e in engines_list)

        del_eng = await client.delete(f"/api/v1/engines/custom/{custom_id}")
        assert del_eng.status == 200
        engines_after = (await (await client.get("/api/v1/engines")).json())["engines"]
        assert not any(e["id"] == custom_id for e in engines_after)

        # Sources latency probe endpoint
        probe_res = await client.get("/api/v1/sources/probe")
        assert probe_res.status == 200
        assert "latencies_ms" in (await probe_res.json())

        # Tuning Lab state & idle auto-tune guard + benchmark clear endpoint
        tuning_res = await client.get("/api/v1/tuning")
        assert tuning_res.status == 200
        tuning_body = await tuning_res.json()
        assert tuning_body["engine_running"] is False
        assert isinstance(tuning_body["estimated_for_model"], str)
        assert len(tuning_body["estimated_for_model"]) > 0

        auto_idle = await client.post("/api/v1/tuning/auto", json={})
        assert auto_idle.status == 409
        runs_after_idle = await (await client.get("/api/v1/benchmark/runs")).json()
        assert runs_after_idle["runs"] == []

        clear_res = await client.delete("/api/v1/benchmark/runs")
        assert clear_res.status == 200
        clear_body = await clear_res.json()
        assert clear_body["ok"] is True

        # Onboarding tuning_patch persistence & TuningFirewall enforcement
        onb_bad = await client.post(
            "/api/v1/onboarding/complete",
            json={"tuning_patch": {"host": "0.0.0.0"}},
        )
        assert onb_bad.status == 400

        onb_tuned = await client.post(
            "/api/v1/onboarding/complete",
            json={
                "tuning_patch": {
                    "ctx_size": 4096,
                    "n_gpu_layers": 16,
                    "kv_cache_type": "q4_0",
                }
            },
        )
        assert onb_tuned.status == 200
        tuned_body = await (await client.get("/api/v1/tuning")).json()
        assert tuned_body["active_tuning"]["ctx_size"] == 4096
        assert tuned_body["active_tuning"]["n_gpu_layers"] == 16
        assert tuned_body["active_tuning"]["kv_cache_type"] == "q4_0"


async def test_engine_aware_tuning_and_strata_moe_preview(tmp_path: Path) -> None:
    class _EightGbProber(HardwareProber):
        def probe_sync(self) -> HardwareProfile:
            return HardwareProfile(
                os="windows",
                arch="AMD64",
                cpu_name="TestCPU",
                cpu_cores_physical=8,
                cpu_cores_logical=16,
                simd_flags=["avx2"],
                ram_total_mib=65536,
                ram_available_mib=48000,
                gpus=[
                    GpuDevice(
                        index=0,
                        vendor="nvidia",
                        name="NVIDIA GeForce RTX 4060 Ti",
                        vram_total_mib=8188,
                        vram_free_mib=7400,
                        backend_support=["cuda", "vulkan"],
                    )
                ],
                is_desktop_session=True,
                recommended_backend="cuda",
                vram_total_mib=8188,
                vram_free_mib=7400,
            )

    app = create_app(
        tmp_path / "state",
        hw_prober=_EightGbProber(),
        start_background_tasks=False,
    )
    async with TestClient(TestServer(app)) as client:
        eng_body = await (await client.get("/api/v1/engines")).json()
        by_id = {e["id"]: e for e in eng_body["engines"]}
        assert by_id["strata"]["tuning_capabilities"]["profile_kind"] == "strata"
        assert "kv_cache_type" not in by_id["strata"]["tuning_capabilities"]["supported_params"]
        assert by_id["vllm"]["tuning_capabilities"]["profile_kind"] == "vllm_sglang"
        assert (
            "gpu_memory_utilization"
            in by_id["vllm"]["tuning_capabilities"]["supported_params"]
        )
        assert by_id["ollama"]["tuning_capabilities"]["profile_kind"] == "managed_daemon"
        assert by_id["ollama"]["tuning_capabilities"]["supports_live_vram_estimate"] is False

        strata_tuning = await (await client.get("/api/v1/tuning?engine_id=strata")).json()
        assert strata_tuning["target_engine"] == "strata"
        assert strata_tuning["engine_capabilities"]["profile_kind"] == "strata"
        assert strata_tuning["estimated_for_model"] == "Qwen3-30B-A3B (MoE)"

        propose_res = await client.post(
            "/api/v1/tuning/propose",
            json={
                "patch": {"ctx_size": 32768, "n_gpu_layers": 99, "threads": 8},
                "engine_id": "strata",
            },
        )
        assert propose_res.status == 200
        propose_body = await propose_res.json()
        assert propose_body["valid"] is True
        assert propose_body["preview_fit"]["weights_mib"] < 5000

        # Strata with 8GB VRAM + 64GB RAM supports CPU+GPU+RAM hybrid up to 256K without red OOM
        assert strata_tuning["hardware_ram_mib"] == 65536
        assert strata_tuning["recommended_max_ctx"] == 262144
        assert strata_tuning["memory_basis"] == "vram_ram_hybrid"
        strata_256k = await (
            await client.post(
                "/api/v1/tuning/propose",
                json={
                    "patch": {"ctx_size": 262144, "n_gpu_layers": 99, "threads": 8},
                    "engine_id": "strata",
                },
            )
        ).json()
        assert strata_256k["valid"] is True
        assert strata_256k["preview_fit"]["fit_tier"] != "red"

        # llama.cpp Full GPU on 8GB VRAM limits context strictly by VRAM (32K), while hybrid unlocks more
        llama_tuning = await (await client.get("/api/v1/tuning?engine_id=llama.cpp")).json()
        assert llama_tuning["memory_basis"] == "vram"
        assert llama_tuning["recommended_max_ctx"] == 32768
        assert llama_tuning["engine_max_ctx"] >= 65536

        llama_hybrid = await (
            await client.post(
                "/api/v1/tuning/propose",
                json={"patch": {"n_gpu_layers": 24, "kv_cache_type": "q4_0"}, "engine_id": "llama.cpp"},
            )
        ).json()
        assert llama_hybrid["preview_fit"]["memory_basis"] == "vram_ram_hybrid"
        assert llama_hybrid["preview_fit"]["recommended_max_ctx"] >= 65536


async def test_ollama_tag_activation_without_local_gguf(tmp_path: Path) -> None:
    app = create_app(
        tmp_path / "state",
        hw_prober=_StaticProber(),
        start_background_tasks=False,
    )
    rt = app[RUNTIME_KEY]
    seen_cmds: list[list[str]] = []

    async def fake_starter(cmd: list[str], _host: str, _port: int) -> _DummyProc:
        seen_cmds.append(cmd)
        return _DummyProc(pid=5678)

    async def fake_health(_url: str) -> bool:
        return True

    rt.lifecycle._process_starter = fake_starter
    rt.lifecycle._health_checker = fake_health

    async with TestClient(TestServer(app)) as client:
        res = await client.post(
            "/api/v1/engines/ollama/activate",
            json={"model_id": "qwen3:8b"},
        )
        assert res.status == 200
        body = await res.json()
        assert body["ok"] is True
        assert seen_cmds and "serve" in seen_cmds[0]

        st = await (await client.get("/api/v1/status")).json()
        assert st["active_engine"] == "ollama"
        assert st["active_model"] == "qwen3:8b"
        assert st["lifecycle"]["engine_state"] == "running"


async def test_engine_install_sse_and_duplicate_guard(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from adrianserve.engines.installer import EngineInstaller

    app = create_app(
        tmp_path / "state",
        hw_prober=_StaticProber(),
        start_background_tasks=False,
    )
    rt = app[RUNTIME_KEY]
    recorded_events: list[dict[str, Any]] = []
    orig_broadcast = rt.broadcast_event

    async def spy_broadcast(ev: dict[str, Any]) -> None:
        recorded_events.append(dict(ev))
        await orig_broadcast(ev)

    monkeypatch.setattr(rt, "broadcast_event", spy_broadcast)

    release_gate = asyncio.Event()

    async def fake_install(
        self: EngineInstaller,
        adapter: Any,
        artifact: Any,
        *,
        on_progress: Any = None,
        session: Any = None,
    ) -> Path:
        if on_progress is not None:
            await on_progress(
                {
                    "type": "progress",
                    "engine_id": adapter.engine_id,
                    "stage": "downloading",
                    "filename": "llama-test.zip",
                    "file_index": 1,
                    "file_count": 2,
                    "downloaded_bytes": 524_288,
                    "total_bytes": 1_048_576,
                    "speed_bps": 524_288.0,
                    "eta_seconds": 1.0,
                    "pct": 25.0,
                }
            )
        await release_gate.wait()
        if on_progress is not None:
            await on_progress(
                {
                    "type": "complete",
                    "engine_id": adapter.engine_id,
                    "stage": "installed",
                    "filename": "llama-test.zip",
                    "file_index": 2,
                    "file_count": 2,
                    "pct": 100.0,
                }
            )
        return tmp_path / "engines" / adapter.engine_id

    monkeypatch.setattr(EngineInstaller, "install", fake_install)

    async with TestClient(TestServer(app)) as client:
        first = await client.post("/api/v1/engines/llama.cpp/install", json={})
        assert first.status == 200
        first_body = await first.json()
        assert first_body["job"]["status"] == "running"
        assert first_body["job"]["engine_id"] == "llama.cpp"

        await asyncio.sleep(0.05)

        dup = await client.post("/api/v1/engines/llama.cpp/install", json={})
        assert dup.status == 200
        dup_body = await dup.json()
        assert dup_body["already_running"] is True
        assert dup_body["job_id"] == first_body["job_id"]

        eng_res = await (await client.get("/api/v1/engines")).json()
        llama_entry = next(e for e in eng_res["engines"] if e["id"] == "llama.cpp")
        assert llama_entry["install_job"]["status"] == "running"
        assert llama_entry["install_job"]["progress"] == 25.0
        assert llama_entry["install_job"]["filename"] == "llama-test.zip"

        release_gate.set()
        await asyncio.sleep(0.05)

        install_events = [e for e in recorded_events if e.get("type") == "engine_install"]
        assert any(e.get("event") == "started" for e in install_events)
        assert any(e.get("event") == "progress" and e.get("progress") == 25.0 for e in install_events)
        assert any(e.get("event") == "complete" and e.get("progress") == 100.0 for e in install_events)


async def test_scan_engines_download_settings_and_cancel_install_endpoints(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from adrianserve.engines.installer import EngineInstaller

    app = create_app(
        tmp_path / "data",
        hw_prober=_StaticProber(),
        start_background_tasks=False,
    )

    tools_dir = tmp_path / "tools"
    tools_dir.mkdir(parents=True)
    local_llama = tools_dir / "llama-server.exe"
    local_llama.write_bytes(b"stub")
    local_llama.chmod(0o755)

    cancelled_signal = asyncio.Event()

    async def slow_install(self, adapter, artifact, *, on_progress=None, session=None):
        if on_progress is not None:
            await on_progress(
                {
                    "type": "progress",
                    "engine_id": adapter.engine_id,
                    "stage": "downloading",
                    "filename": "slow.zip",
                    "downloaded_bytes": 1024,
                    "total_bytes": 1024 * 1024,
                    "speed_bps": 1024.0,
                    "connections": 6,
                    "pct": 12.0,
                }
            )
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            cancelled_signal.set()
            raise

    monkeypatch.setattr(EngineInstaller, "install", slow_install)

    async with TestClient(TestServer(app)) as client:
        # 1) Scan custom directory for pre-installed engine binary
        scan_res = await client.post(
            "/api/v1/engines/scan", json={"directories": [str(tools_dir)]}
        )
        assert scan_res.status == 200
        scan_body = await scan_res.json()
        assert any(d["engine_id"] == "llama.cpp" for d in scan_body["found"])
        llama_entry = next(e for e in scan_body["engines"] if e["id"] == "llama.cpp")
        assert llama_entry["installed"] is True
        assert llama_entry["install_source"] == "scanned"
        assert llama_entry["executable_path"] == str(local_llama.resolve())

        # 2) Download acceleration settings GET/POST
        dl_get = await (await client.get("/api/v1/settings/download")).json()
        assert dl_get["download_connections"] == 6

        dl_post = await client.post(
            "/api/v1/settings/download",
            json={
                "mirror_region": "cn",
                "download_connections": 8,
                "github_mirror": "https://ghfast.top",
            },
        )
        assert dl_post.status == 200
        dl_body = await dl_post.json()
        assert dl_body["mirror_region"] == "cn"
        assert dl_body["download_connections"] == 8
        assert dl_body["github_mirror"] == "https://ghfast.top"

        # 3) Engine install cancellation
        start_res = await client.post("/api/v1/engines/strata/install", json={})
        assert start_res.status == 200
        await asyncio.sleep(0.05)

        cancel_res = await client.post("/api/v1/engines/strata/install/cancel", json={})
        assert cancel_res.status == 200
        cancel_body = await cancel_res.json()
        assert cancel_body["cancelled"] is True
        assert cancelled_signal.is_set()
        assert cancel_body["job"]["status"] == "cancelled"


async def test_models_auto_scan_and_manual_dir_persistence(tmp_path: Path) -> None:
    import struct

    def _write_gguf(p: Path, name: str) -> None:
        nb = name.encode("utf-8")
        kb = b"general.name"
        buf = bytearray(b"GGUF")
        buf.extend(struct.pack("<IQQ", 3, 0, 1))
        buf.extend(struct.pack("<Q", len(kb)) + kb)
        buf.extend(struct.pack("<I", 8))
        buf.extend(struct.pack("<Q", len(nb)) + nb)
        buf.extend(b"\x00" * 64)
        p.write_bytes(bytes(buf))

    app = create_app(
        tmp_path / "data",
        hw_prober=_StaticProber(),
        start_background_tasks=False,
    )

    extra_dir = tmp_path / "d_drive_models"
    extra_dir.mkdir(parents=True)
    _write_gguf(extra_dir / "Alpha-Q4_K_M.gguf", "Alpha-Model")

    async with TestClient(TestServer(app)) as client:
        # Empty-body auto-scan works with 200
        auto_empty = await client.post(
            "/api/v1/models/scan", json={"include_caches": False}
        )
        assert auto_empty.status == 200

        # Manually add custom directory -> persisted in saved_dirs & models endpoint
        add_res = await client.post(
            "/api/v1/models/scan",
            json={"directories": [str(extra_dir)], "include_caches": False},
        )
        assert add_res.status == 200
        add_body = await add_res.json()
        assert add_body["added"] == 1
        assert str(extra_dir) in add_body["saved_dirs"]

        models_body = await (await client.get("/api/v1/models")).json()
        assert str(extra_dir) in models_body["scan_dirs"]
        assert any(m["name"] == "Alpha-Model" for m in models_body["local"])

        # Drop a second model into remembered custom dir -> empty-dir scan discovers it automatically
        _write_gguf(extra_dir / "Beta-Q8_0.gguf", "Beta-Model")
        rescan = await client.post(
            "/api/v1/models/scan", json={"include_caches": False}
        )
        assert rescan.status == 200
        rescan_body = await rescan.json()
        assert rescan_body["added"] == 1
        assert any(m["name"] == "Beta-Model" for m in rescan_body["found"])
