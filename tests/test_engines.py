"""Tests for EngineRegistry, Windows vLLM guard, anti-zip-slip, and EngineInstaller."""

from __future__ import annotations

import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import pytest
from aiohttp import web

from adrianserve.engines import (
    ChecksumMismatchError,
    EngineInstaller,
    EngineRegistry,
    ReleaseArtifact,
    UnsafeArchiveError,
    safe_extract_tar,
    safe_extract_zip,
)
from adrianserve.hardware import GpuDevice, HardwareProfile


def _win_nvidia_hw() -> HardwareProfile:
    return HardwareProfile(
        os="windows",
        arch="AMD64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_mib=32768,
        ram_available_mib=24000,
        gpus=[
            GpuDevice(
                index=0,
                vendor="nvidia",
                name="NVIDIA GeForce RTX 4060",
                vram_total_mib=8192,
                vram_free_mib=7400,
                backend_support=["cuda", "vulkan"],
            )
        ],
        is_desktop_session=True,
        recommended_backend="cuda",
        vram_total_mib=8192,
        vram_free_mib=7400,
    )


def _linux_nvidia_hw() -> HardwareProfile:
    hw = _win_nvidia_hw()
    hw.os = "linux"
    hw.is_desktop_session = False
    return hw


def test_engine_registry_compatibility() -> None:
    reg = EngineRegistry()
    win_hw = _win_nvidia_hw()
    assert reg.recommend_for_hardware(win_hw) == "llama.cpp"

    vllm_win = reg.get("vllm").check_compatibility(win_hw)
    assert vllm_win.supported is False
    assert vllm_win.reason is not None and "WSL2" in vllm_win.reason

    vllm_linux = reg.get("vllm").check_compatibility(_linux_nvidia_hw())
    assert vllm_linux.supported is True

    cpu_hw = HardwareProfile(
        os="linux",
        arch="x86_64",
        ram_total_mib=32768,
        ram_available_mib=28000,
        recommended_backend="cpu",
    )
    assert reg.get("strata").check_compatibility(cpu_hw).supported is False
    assert reg.get("byo").is_installed(Path(".")) is True


def test_safe_extract_zip_rejects_zip_slip(tmp_path: Path) -> None:
    malicious_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(malicious_zip, "w") as zf:
        zf.writestr("../../outside.txt", "pwned")

    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(malicious_zip, tmp_path / "out")


async def test_engine_installer_download_verify_and_extract(tmp_path: Path, aiohttp_server) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("llama-server.exe", b"fake-binary-stub")
    payload = buf.getvalue()
    sha = hashlib.sha256(payload).hexdigest()

    async def handle_dl(_request: web.Request) -> web.Response:
        return web.Response(body=payload, headers={"Content-Length": str(len(payload))})

    app = web.Application()
    app.router.add_get("/llama.zip", handle_dl)
    server = await aiohttp_server(app)
    dl_url = str(server.make_url("/llama.zip"))

    reg = EngineRegistry()
    adapter = reg.get("llama.cpp")
    installer = EngineInstaller(tmp_path / "engines")

    events: list[dict] = []
    artifact = ReleaseArtifact(
        engine_id="llama.cpp",
        version="test",
        platform="win-x64",
        backend="cuda",
        url=dl_url,
        archive_type="zip",
        sha256=sha,
        filename="llama.zip",
    )
    installed = await installer.install(adapter, artifact, on_progress=events.append)
    assert installed.exists()
    assert adapter.is_installed(tmp_path / "engines") is True
    assert any(e["type"] == "complete" for e in events)

    # Checksum mismatch must fail
    bad_artifact = artifact.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ChecksumMismatchError):
        await installer.install(adapter, bad_artifact)


def test_safe_extract_tar_and_traversal_guard(tmp_path: Path) -> None:
    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        info = tarfile.TarInfo("bin/llama-server")
        data = b"#!/bin/sh\necho ok\n"
        info.size = len(data)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(data))

    out_dir = tmp_path / "tar_out"
    extracted = safe_extract_tar(good_tar, out_dir)
    assert (out_dir / "bin" / "llama-server").is_file()
    assert len(extracted) == 1

    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../../escape.txt")
        data = b"bad"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with pytest.raises(UnsafeArchiveError):
        safe_extract_tar(bad_tar, tmp_path / "tar_bad_out")


async def test_github_prerelease_fallback_cudart_companion_and_strata_targz(
    tmp_path: Path, aiohttp_server
) -> None:
    main_buf = io.BytesIO()
    with zipfile.ZipFile(main_buf, "w") as zf:
        zf.writestr("llama-server.exe", b"llama-bin")
    main_bytes = main_buf.getvalue()

    cudart_buf = io.BytesIO()
    with zipfile.ZipFile(cudart_buf, "w") as zf:
        zf.writestr("cudart64_12.dll", b"cuda-dll")
    cudart_bytes = cudart_buf.getvalue()

    async def handle_latest(_request: web.Request) -> web.Response:
        return web.json_response({"tag_name": "v1.1.1", "assets": []})

    async def handle_releases(_request: web.Request) -> web.Response:
        return web.json_response(
            [
                {"tag_name": "v1.1.1", "prerelease": False, "assets": []},
                {
                    "tag_name": "b9999",
                    "prerelease": True,
                    "assets": [
                        {
                            "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
                            "browser_download_url": str(server.make_url("/dl/cudart.zip")),
                            "digest": f"sha256:{hashlib.sha256(cudart_bytes).hexdigest()}",
                        },
                        {
                            "name": "llama-b9999-bin-win-cuda-12.4-x64.zip",
                            "browser_download_url": str(server.make_url("/dl/llama.zip")),
                            "digest": f"sha256:{hashlib.sha256(main_bytes).hexdigest()}",
                        },
                    ],
                },
            ]
        )

    async def handle_llama(_request: web.Request) -> web.Response:
        return web.Response(body=main_bytes)

    async def handle_cudart(_request: web.Request) -> web.Response:
        return web.Response(body=cudart_bytes)

    app = web.Application()
    app.router.add_get("/repos/ggml-org/llama.cpp/releases/latest", handle_latest)
    app.router.add_get("/repos/ggml-org/llama.cpp/releases", handle_releases)
    app.router.add_get("/dl/llama.zip", handle_llama)
    app.router.add_get("/dl/cudart.zip", handle_cudart)
    server = await aiohttp_server(app)

    reg = EngineRegistry()
    win_hw = _win_nvidia_hw()
    llama = reg.get("llama.cpp")
    art = llama.resolve_release(win_hw)
    assert art.asset_pattern is not None and art.asset_pattern.startswith("^llama-")
    local_art = art.model_copy(update={"url": str(server.make_url("/repos/ggml-org/llama.cpp/releases/latest"))})

    installer = EngineInstaller(tmp_path / "engines")
    events: list[dict] = []
    installed_exe = await installer.install(llama, local_art, on_progress=events.append)
    dest_dir = llama.engine_dir(tmp_path / "engines")
    assert installed_exe == dest_dir / "llama-server.exe"
    assert (dest_dir / "llama-server.exe").is_file()
    assert (dest_dir / "cudart64_12.dll").is_file()

    pcts = [float(e["pct"]) for e in events]
    assert pcts == sorted(pcts)
    assert events[-1]["type"] == "complete"
    assert events[-1]["pct"] == 100.0
    dl_events = [e for e in events if e.get("stage") == "downloading"]
    assert dl_events
    assert all(e.get("file_count") == 2 for e in dl_events)
    assert {e.get("file_index") for e in dl_events} == {1, 2}
    assert all(e.get("filename") for e in dl_events)
    assert any("speed_bps" in e for e in dl_events)

    # Strata Windows CUDA matches .tar.gz release assets
    strata_art = reg.get("strata").resolve_release(win_hw)
    import re

    assert strata_art.asset_pattern is not None
    assert re.search(
        strata_art.asset_pattern,
        "strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda12.tar.gz",
        re.IGNORECASE,
    )

    # Ollama & SGLang adapters compatibility and release resolution
    ollama = reg.get("ollama")
    assert ollama.check_compatibility(win_hw).supported is True
    ol_art = ollama.resolve_release(win_hw)
    assert ol_art.asset_pattern == r"^ollama-windows-amd64\.zip$"

    sglang = reg.get("sglang")
    assert sglang.check_compatibility(win_hw).supported is False
    assert sglang.check_compatibility(_linux_nvidia_hw()).supported is True
    sg_art = sglang.resolve_release(_linux_nvidia_hw())
    assert sg_art.archive_type == "uv_venv"
    assert "sglang[all]" in sg_art.pip_packages
