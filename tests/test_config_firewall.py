"""Tests for TuningFirewall, ConfigManager, PBKDF2 auth, secret isolation, and LKG rollback."""

from __future__ import annotations

from pathlib import Path

import pytest

from adrianserve.config import (
    ConfigManager,
    SecurityConfigError,
    TuningFirewall,
    TuningParams,
    is_loopback_host,
)


def test_tuning_firewall_accepts_valid_patch() -> None:
    fw = TuningFirewall()
    res = fw.validate_patch(
        {
            "ctx_size": 16384,
            "gpu_layers": -1,
            "kv_cache_k": "q8_0",
            "kv_cache_v": "q8_0",
            "flash_attn": True,
            "vram_reserve_mib": 768,
            "moe_offload_rules": [r"blk\.[0-9]+\.ffn_.*_exps\.=CPU"],
            "extra_safe_flags": ["--mlock", "--no-mmap"],
        }
    )
    assert res.valid is True
    assert res.errors == []
    merged = fw.apply_patch(TuningParams(), res.sanitized_patch)
    assert merged.ctx_size == 16384
    assert merged.extra_safe_flags == ["--mlock", "--no-mmap"]


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"host": "0.0.0.0"},
        {"port": 9999},
        {"api_key": "secret"},
        {"model": "/etc/passwd"},
        {"unknown_key": 123},
        {"ctx_size": 100},  # below minimum 512
        {"extra_safe_flags": ["--host=0.0.0.0"]},
        {"extra_safe_flags": ["--port", "8080"]},
        {"extra_safe_flags": ["--api-key=abc"]},
        {"extra_safe_flags": ["--model=/tmp/x.gguf"]},
        {"extra_safe_flags": ["--mlock; rm -rf /"]},
        {"extra_safe_flags": ["--flag$(whoami)"]},
        {"extra_safe_flags": ["../../escape"]},
        {"moe_offload_rules": ["a=CPU|id"]},
    ],
)
def test_tuning_firewall_rejects_unsafe_patches(bad_patch: dict) -> None:
    fw = TuningFirewall()
    res = fw.validate_patch(bad_patch)
    assert res.valid is False
    assert len(res.errors) >= 1


def test_config_manager_security_secrets_and_lkg(tmp_path: Path) -> None:
    mgr = ConfigManager(tmp_path / "data")
    assert mgr.config.server.host == "127.0.0.1"
    assert mgr.config.server.port == 8088
    assert mgr.config.server.engine_port == 8080
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("0.0.0.0") is False

    # Non-loopback bind without password must fail
    with pytest.raises(SecurityConfigError):
        mgr.update_security(host="0.0.0.0", auth_mode="local_bypass")

    # Setting password allows non-loopback bind
    mgr.update_security(host="0.0.0.0", auth_mode="password", password="strong-pass-123")
    assert mgr.verify_password("strong-pass-123") is True
    assert mgr.verify_password("wrong-pass") is False

    # Secret isolation
    mgr.set_secret("hf_token", "hf_example_secret_token")
    mgr.set_secret("new_api_token", "napi_example_secret")
    assert mgr.get_secret("hf_token") == "hf_example_secret_token"

    redacted = mgr.redact_config()
    assert redacted["auth"]["password_hash"] == "***"
    assert redacted["auth"]["has_password"] is True
    assert "hf_example_secret_token" not in str(redacted)
    assert "napi_example_secret" not in str(redacted)
    assert redacted["secrets_status"]["hf_token"] is True

    config_text = mgr.config_path.read_text(encoding="utf-8")
    assert "hf_example_secret_token" not in config_text

    # LKG save & rollback
    snap = mgr.save_lkg(label="baseline", tuning=TuningParams(ctx_size=16384), engine_id="llama.cpp")
    assert snap["tuning"]["ctx_size"] == 16384

    cfg = mgr.config.model_copy(deep=True)
    cfg.tuning.ctx_size = 4096
    cfg.active_engine = "ik_llama.cpp"
    mgr.save(cfg)
    assert mgr.config.tuning.ctx_size == 4096

    restored = mgr.rollback_to_lkg()
    assert restored.tuning.ctx_size == 16384
    assert restored.active_engine == "llama.cpp"
    assert len(mgr.list_lkg_history()) >= 1
