"""Tests for MCP Server (9 atomic tools), integrations, tray no-op, and CLI."""

from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from adrianserve.cli import _prepare_up_config, build_parser
from adrianserve.cli import main as cli_main
from adrianserve.config.manager import ConfigManager, SecurityConfigError
from adrianserve.desktop.tray import run_tray
from adrianserve.hardware.prober import GpuDevice, HardwareProber, HardwareProfile
from adrianserve.integrations.prometheus import format_prometheus_metrics
from adrianserve.integrations.reverse_proxy import generate_caddy_snippet, generate_nginx_snippet
from adrianserve.proxy.server import AppRuntime


class _FakeProber(HardwareProber):
    def probe_sync(self) -> HardwareProfile:
        return HardwareProfile(
            os="linux",
            arch="x86_64",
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
            is_desktop_session=False,
            recommended_backend="cuda",
            vram_total_mib=24576,
            vram_free_mib=23000,
        )


async def test_mcp_server_all_9_tools_and_guardrails(tmp_path: Path) -> None:
    cm = ConfigManager(tmp_path)
    cm.set_password("super-secret-password", mode="password")
    cm.set_secret("hf_token", "hf_super_secret_token")
    cm.set_secret("new_api_token", "sk-secret-newapi")

    rt = AppRuntime(
        data_dir=tmp_path,
        hw_prober=_FakeProber(),
        start_background_tasks=False,
    )
    mcp = rt.mcp_server
    try:
        init_resp = await mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_resp is not None
        assert init_resp["result"]["serverInfo"]["name"] == "adrianserve"

        list_resp = await mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        assert tool_names == [
            "get_hardware_profile",
            "list_engines_and_models",
            "get_active_config",
            "propose_tuning_patch",
            "apply_and_benchmark",
            "rollback_lkg",
            "export_community_recipe",
            "search_compatible_models",
            "request_model_download",
        ]

        # 1. get_hardware_profile
        hw_res = await mcp.call_tool("get_hardware_profile")
        assert hw_res["recommended_backend"] == "cuda"

        # 2. list_engines_and_models
        em_res = await mcp.call_tool("list_engines_and_models")
        assert len(em_res["engines"]) == 7

        # 3. get_active_config — secrets and password_hash MUST be redacted!
        cfg_res = await mcp.call_tool("get_active_config")
        dumped = json.dumps(cfg_res)
        assert "super-secret-password" not in dumped
        assert "hf_super_secret_token" not in dumped
        assert "sk-secret-newapi" not in dumped
        assert cfg_res["auth"]["password_hash"] == "***"
        assert cfg_res["secrets_status"]["hf_token"] is True

        # 4. propose_tuning_patch
        prop = await mcp.call_tool("propose_tuning_patch", {"patch": {"ctx_size": 16384}})
        assert prop["valid"] is True

        # 5. apply_and_benchmark respects agent_policy.tuning_enabled=False
        cfg_upd = rt.config_manager.config.model_copy(deep=True)
        cfg_upd.agent_policy.tuning_enabled = False
        rt.config_manager.save(cfg_upd)
        blocked_resp = await mcp.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "apply_and_benchmark", "arguments": {"patch": {"ctx_size": 4096}}},
            }
        )
        assert blocked_resp is not None
        assert blocked_resp["result"]["isError"] is True

        cfg_upd.agent_policy.tuning_enabled = True
        rt.config_manager.save(cfg_upd)
        applied = await mcp.call_tool(
            "apply_and_benchmark", {"patch": {"ctx_size": 4096}, "run_benchmark": False}
        )
        assert applied["ok"] is True

        # 6. rollback_lkg
        rb = await mcp.call_tool("rollback_lkg")
        assert rb["ok"] is True
        assert rt.config_manager.config.tuning.ctx_size == 8192

        # 7. export_community_recipe
        rec_out = await mcp.call_tool(
            "export_community_recipe", {"title": "RTX 4090 Baseline", "contributor": "tester"}
        )
        assert rec_out["ok"] is True
        assert "RTX 4090 Baseline" in rec_out["yaml"]

        # 8. search_compatible_models
        search_out = await mcp.call_tool("search_compatible_models", {"fit_tier": "green"})
        assert len(search_out["models"]) >= 1

        # 9. request_model_download: auto_download=False -> pending_approval
        dl_res = await mcp.call_tool(
            "request_model_download",
            {
                "repo_id": "Qwen/Qwen3-8B-GGUF",
                "variant_name": "Qwen3-8B-Q4_K_M.gguf",
                "total_bytes": 5_000_000_000,
            },
        )
        assert dl_res["ok"] is True
        assert dl_res["requires_approval"] is True
        assert dl_res["ticket"]["status"] == "pending_approval"

        # Exceeding download_quota_gb when auto_download=True is denied
        cfg_q = rt.config_manager.config.model_copy(deep=True)
        cfg_q.agent_policy.auto_download = True
        cfg_q.agent_policy.download_quota_gb = 1.0
        rt.config_manager.save(cfg_q)
        quota_res = await mcp.call_tool(
            "request_model_download",
            {
                "repo_id": "Qwen/Qwen3-8B-GGUF",
                "variant_name": "Qwen3-8B-Q8_0.gguf",
                "total_bytes": 8_000_000_000,
            },
        )
        assert quota_res["ok"] is False
        assert quota_res["quota_exceeded"] is True
    finally:
        rt.store.close()


def test_integrations_and_tray_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    prom = format_prometheus_metrics(
        usage_summary={"total_requests": 5, "total_tokens": 500, "avg_ttft_ms": 20.0, "avg_tps": 80.0},
        gpu_metrics={"vram_used_mib": 4000, "vram_total_mib": 24576, "utilization_pct": 55.0},
        lifecycle_state={"engine_state": "running", "game_mode_locked": False},
        active_readers=2,
    )
    assert "adrianserve_requests_total 5" in prom
    assert "adrianserve_inflight_requests 2" in prom

    nginx = generate_nginx_snippet(upstream_port=8088, server_name="llm.local")
    assert "proxy_buffering off;" in nginx
    caddy = generate_caddy_snippet(upstream_port=8088, server_name="llm.local")
    assert "flush_interval -1" in caddy

    # Headless Linux returns 0 immediately without touching display/GUI
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert run_tray("http://127.0.0.1:8088") == 0


def test_cli_probe_and_tune_propose(tmp_path: Path, capsys: Any) -> None:
    rc_probe = cli_main(["--data-dir", str(tmp_path), "probe", "--json"])
    assert rc_probe == 0
    out_probe = json.loads(capsys.readouterr().out)
    assert "recommended_backend" in out_probe

    rc_tune = cli_main(
        ["--data-dir", str(tmp_path), "tune", "propose", '{"ctx_size": 16384}']
    )
    assert rc_tune == 0
    out_tune = json.loads(capsys.readouterr().out)
    assert out_tune["valid"] is True

    rc_rec = cli_main(["--data-dir", str(tmp_path), "recipe", "list"])
    assert rc_rec == 0
    out_rec = json.loads(capsys.readouterr().out)
    assert len(out_rec) >= 1


async def test_mcp_serve_stdio_streams(tmp_path: Path) -> None:
    rt = AppRuntime(
        data_dir=tmp_path,
        hw_prober=_FakeProber(),
        start_background_tasks=False,
    )
    try:
        in_payload = (
            b'{"jsonrpc":"2.0","id":1,"method":"initialize"}\n'
            b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
            b'not-valid-json\n'
        )
        in_buf = io.BytesIO(in_payload)
        out_buf = io.StringIO()
        await rt.mcp_server.serve_stdio(input_stream=in_buf, output_stream=out_buf)
        lines = [json.loads(line) for line in out_buf.getvalue().strip().splitlines()]
        assert len(lines) == 3
        assert lines[0]["result"]["serverInfo"]["name"] == "adrianserve"
        assert len(lines[1]["result"]["tools"]) == 9
        assert lines[2]["error"]["code"] == -32700
    finally:
        rt.store.close()


def test_cli_models_scan_and_up_password_bootstrap(tmp_path: Path, capsys: Any) -> None:
    scan_dir = tmp_path / "weights"
    scan_dir.mkdir(parents=True)
    gguf = scan_dir / "Tiny-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))

    rc_scan = cli_main(["--data-dir", str(tmp_path / "state"), "models", "scan", str(scan_dir)])
    assert rc_scan == 0
    scan_out = json.loads(capsys.readouterr().out)
    assert scan_out["found"] == 1
    assert scan_out["added"] == 1

    # Non-loopback without password or auto-password fails
    with pytest.raises(SecurityConfigError):
        _prepare_up_config(tmp_path / "up1", host="0.0.0.0", env={})

    # Explicit ADRIANSERVE_PASSWORD configures password auth
    cm_exp, gen_exp = _prepare_up_config(
        tmp_path / "up2", host="0.0.0.0", env={"ADRIANSERVE_PASSWORD": "container-secret"}
    )
    assert gen_exp is None
    assert cm_exp.config.auth.mode == "password"
    assert cm_exp.verify_password("container-secret") is True

    # ADRIANSERVE_AUTO_PASSWORD generates a strong initial password on non-loopback bind
    cm_auto, gen_auto = _prepare_up_config(
        tmp_path / "up3", host="0.0.0.0", env={"ADRIANSERVE_AUTO_PASSWORD": "1"}
    )
    assert gen_auto is not None and len(gen_auto) >= 12
    assert cm_auto.config.auth.mode == "password"
    assert cm_auto.verify_password(gen_auto) is True

    # --version & up --open CLI ergonomics
    parser = build_parser()
    parsed = parser.parse_args(["up", "--open", "--port", "9090"])
    assert parsed.open is True
    assert parsed.port == 9090
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--version"])
    assert exc_info.value.code == 0
    assert "adrianserve" in capsys.readouterr().out
