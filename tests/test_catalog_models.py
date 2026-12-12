"""Tests for Catalog, ProfileSolver, RecipeManager, SourceRouter, RepoInspector, Scanner, and Downloader."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
from aiohttp import web

from adrianserve.catalog import ProfileSolver, RecipeManager, load_catalog
from adrianserve.config.models import AgentPolicyConfig, MirrorConfig, TuningParams
from adrianserve.hardware import GpuDevice, HardwareProfile
from adrianserve.models import (
    InsufficientDiskSpaceError,
    LocalWeightScanner,
    ModelDownloadManager,
    QuotaExceededError,
    RepoInspector,
    SourceRouter,
    parse_gguf_header,
)


def _rtx4060_win() -> HardwareProfile:
    return HardwareProfile(
        os="windows",
        arch="AMD64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        simd_flags=["avx2"],
        ram_total_mib=32768,
        ram_available_mib=24000,
        gpus=[
            GpuDevice(
                index=0,
                vendor="nvidia",
                name="NVIDIA GeForce RTX 4060",
                vram_total_mib=8192,
                vram_free_mib=7400,
            )
        ],
        is_desktop_session=True,
        recommended_backend="cuda",
        vram_total_mib=8192,
        vram_free_mib=7400,
    )


def _rtx3090_linux() -> HardwareProfile:
    return HardwareProfile(
        os="linux",
        arch="x86_64",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        simd_flags=["avx2"],
        ram_total_mib=65536,
        ram_available_mib=56000,
        gpus=[
            GpuDevice(
                index=0,
                vendor="nvidia",
                name="NVIDIA GeForce RTX 3090",
                vram_total_mib=24576,
                vram_free_mib=24000,
            )
        ],
        is_desktop_session=False,
        recommended_backend="cuda",
        vram_total_mib=24576,
        vram_free_mib=24000,
    )


def _build_synthetic_gguf(path: Path, model_name: str = "TestModel") -> None:
    """Create a valid minimal GGUF v3 binary header for scanner/downloader tests."""
    name_bytes = model_name.encode("utf-8")
    key_bytes = b"general.name"
    data = bytearray()
    data.extend(b"GGUF")
    data.extend(struct.pack("<IQQ", 3, 0, 1))  # version=3, tensor_count=0, kv_count=1
    data.extend(struct.pack("<Q", len(key_bytes)))
    data.extend(key_bytes)
    data.extend(struct.pack("<I", 8))  # GGUF string type
    data.extend(struct.pack("<Q", len(name_bytes)))
    data.extend(name_bytes)
    data.extend(b"\x00" * 64)
    path.write_bytes(bytes(data))


def test_catalog_solver_and_recipes() -> None:
    catalog = {m.id: m for m in load_catalog()}
    assert len(catalog) >= 8

    solver = ProfileSolver()
    win8 = _rtx4060_win()
    fit_8b = solver.evaluate(win8, catalog["qwen3-8b"], "Q4_K_M")
    assert fit_8b.fit_tier == "green"
    assert fit_8b.recommended_tuning.vram_reserve_mib == 768

    fit_moe = solver.evaluate(win8, catalog["qwen3-30b-a3b"], "Q4_K_M")
    assert fit_moe.fit_tier == "yellow"
    assert len(fit_moe.recommended_tuning.moe_offload_rules) >= 1

    linux24 = _rtx3090_linux()
    fit_24_moe = solver.evaluate(linux24, catalog["qwen3-30b-a3b"], "Q4_K_M")
    assert fit_24_moe.fit_tier == "green"
    assert fit_24_moe.recommended_tuning.vram_reserve_mib == 256

    tiny_cpu = HardwareProfile(
        os="linux",
        arch="x86_64",
        ram_total_mib=8192,
        ram_available_mib=6000,
        recommended_backend="cpu",
    )
    fit_red = solver.evaluate(tiny_cpu, catalog["mistral-small-24b"], "Q5_K_M")
    assert fit_red.fit_tier == "red"

    rm = RecipeManager()
    ranked = rm.rank_for_hardware(win8)
    assert len(ranked) == 5
    assert ranked[0]["id"] == "nvidia-rtx-4060-8gb-win"

    obj, yaml_str = rm.sanitize_export(
        title=r"My C:\Users\TestUser\secret\model Tuning",
        hw=win8,
        model_id="qwen3-8b",
        repo_id="Qwen/Qwen3-8B-GGUF",
        quant="Q4_K_M",
        engine_id="llama.cpp",
        tuning={"ctx_size": 16384, "vram_reserve_mib": 768},
    )
    assert "TestUser" not in yaml_str
    assert obj["hardware"]["vram_mib"] == 8192


async def test_source_router_and_repo_inspector() -> None:
    router = SourceRouter(MirrorConfig(region="cn"), hf_token="hf_test_tok")
    assert router.resolve_source("huggingface").name == "hf-mirror"
    assert "Authorization" in router.auth_headers("huggingface")
    assert "Authorization" not in router.auth_headers("modelscope")

    async def mock_fetcher(url: str, _headers: dict) -> object:
        if "/tree/" in url:
            return [
                {"type": "file", "path": "Qwen3-8B-Q4_K_M-00001-of-00002.gguf", "size": 2_500_000_000},
                {"type": "file", "path": "Qwen3-8B-Q4_K_M-00002-of-00002.gguf", "size": 2_500_000_000},
                {"type": "file", "path": "mmproj-model-f16.gguf", "size": 400_000_000},
            ]
        return {"cardData": {"license": "apache-2.0"}, "gated": False}

    inspector = RepoInspector(router=router, fetcher=mock_fetcher)
    res = await inspector.inspect("huggingface", "Qwen/Qwen3-8B-GGUF", _rtx4060_win())
    assert res.license_spdx == "apache-2.0"
    assert len(res.variants) == 1
    assert len(res.variants[0].shards) == 2
    assert res.variants[0].has_mmproj is True
    assert res.variants[0].fit_tier == "green"


async def test_repo_inspector_search_hf_fallback_and_modelscope() -> None:
    router_auto = SourceRouter(MirrorConfig(region="auto"))
    calls: list[str] = []

    async def mock_search_fetcher(url: str, _headers: dict) -> object:
        calls.append(url)
        if url.startswith("https://huggingface.co/"):
            raise TimeoutError("simulated timeout")
        if url.startswith("https://hf-mirror.com/api/models"):
            return [
                {
                    "id": "Qwen/Qwen3-8B-GGUF",
                    "downloads": 12345,
                    "likes": 99,
                    "tags": ["gguf", "license:apache-2.0"],
                }
            ]
        if url.startswith("https://modelscope.cn/api/v1/dolphin/models"):
            return {
                "Data": {
                    "Model": {
                        "Models": [
                            {
                                "Path": "Qwen",
                                "Name": "Qwen3-8B-GGUF",
                                "ChineseName": "Qwen3-8B GGUF",
                                "Downloads": 4567,
                                "Stars": 88,
                                "License": "Apache License 2.0",
                                "Tags": ["gguf"],
                            }
                        ]
                    }
                }
            }
        raise AssertionError(f"Unexpected URL: {url}")

    inspector = RepoInspector(router=router_auto, fetcher=mock_search_fetcher)
    hf_results = await inspector.search("hf", "qwen", limit=5)
    assert len(hf_results) == 1
    assert hf_results[0].source == "hf-mirror"
    assert hf_results[0].repo_id == "Qwen/Qwen3-8B-GGUF"
    assert hf_results[0].license_spdx == "apache-2.0"
    assert any(u.startswith("https://huggingface.co/") for u in calls)
    assert any(u.startswith("https://hf-mirror.com/") for u in calls)

    ms_results = await inspector.search("modelscope", "qwen", limit=5)
    assert len(ms_results) == 1
    assert ms_results[0].source == "modelscope"
    assert ms_results[0].repo_id == "Qwen/Qwen3-8B-GGUF"
    assert ms_results[0].downloads == 4567


def test_local_weight_scanner(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    sub = models_dir / "qwen3-8b"
    sub.mkdir(parents=True)
    _build_synthetic_gguf(sub / "Qwen3-8B-Q4_K_M-00001-of-00002.gguf", "Qwen3-8B")
    _build_synthetic_gguf(sub / "Qwen3-8B-Q4_K_M-00002-of-00002.gguf", "Qwen3-8B")
    _build_synthetic_gguf(sub / "mmproj-f16.gguf", "mmproj")
    (sub / "corrupt.gguf").write_bytes(b"NOT_GGUF_HTML_ERROR")
    (sub / "incomplete.gguf.part").write_bytes(b"GGUF")

    hdr = parse_gguf_header(sub / "Qwen3-8B-Q4_K_M-00001-of-00002.gguf")
    assert hdr.valid is True
    assert hdr.metadata["general.name"] == "Qwen3-8B"

    scanner = LocalWeightScanner(tmp_path / "models_registry.json")
    found, added = scanner.scan([models_dir])
    assert added == 1
    assert len(found) == 1
    assert len(found[0].shards) == 2
    assert found[0].has_mmproj is True
    assert len(scanner.load_registry()) == 1


async def test_downloader_tickets_resume_and_gguf_verify(tmp_path: Path, aiohttp_server) -> None:
    gguf_file = tmp_path / "source.gguf"
    _build_synthetic_gguf(gguf_file, "DownloadedModel")
    payload = gguf_file.read_bytes()

    async def handle_model(request: web.Request) -> web.Response:
        range_hdr = request.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            start = int(range_hdr.split("=", 1)[1].split("-", 1)[0])
            chunk = payload[start:]
            return web.Response(
                status=206,
                body=chunk,
                headers={
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}",
                },
            )
        return web.Response(body=payload, headers={"Content-Length": str(len(payload))})

    app = web.Application()
    app.router.add_get("/model.gguf", handle_model)
    server = await aiohttp_server(app)
    url = str(server.make_url("/model.gguf"))

    scanner = LocalWeightScanner(tmp_path / "models_registry.json")
    mgr = ModelDownloadManager(
        models_dir=tmp_path / "downloads",
        state_path=tmp_path / "downloads_state.json",
        scanner=scanner,
        agent_policy=AgentPolicyConfig(auto_download=False, download_quota_gb=1.0),
    )

    # Agent request requires approval when auto_download=False
    ticket = mgr.create_ticket(
        repo_id="org/repo",
        variant_name="Test-Q4_K_M",
        files=[{"path": "test.gguf", "size_bytes": len(payload), "url": url}],
        requested_by="agent",
    )
    assert ticket.status == "pending_approval"
    with pytest.raises(PermissionError):
        await mgr.execute_download(ticket.id)

    # Approve and seed partial .part file to exercise HTTP Range resume
    mgr.approve_ticket(ticket.id)
    part_path = Path(ticket.save_dir) / "test.gguf.part"
    part_path.parent.mkdir(parents=True, exist_ok=True)
    part_path.write_bytes(payload[:20])

    done = await mgr.execute_download(ticket.id)
    assert done.status == "completed"
    assert (Path(ticket.save_dir) / "test.gguf").exists()
    assert not part_path.exists()
    assert len(scanner.load_registry()) == 1

    # Quota enforcement when auto_download=True
    mgr_auto = ModelDownloadManager(
        models_dir=tmp_path / "downloads2",
        state_path=tmp_path / "downloads_state2.json",
        agent_policy=AgentPolicyConfig(auto_download=True, download_quota_gb=0.0001),
    )
    with pytest.raises(QuotaExceededError):
        mgr_auto.create_ticket(
            repo_id="org/huge",
            variant_name="Huge-Q8_0",
            files=[{"path": "huge.gguf", "size_bytes": 5_000_000}],
            requested_by="agent",
        )

    # Disk space check failure when unrealistically large
    with pytest.raises(InsufficientDiskSpaceError):
        mgr_auto.check_disk_space(10**18)


def test_solver_respects_explicit_gpu_layers_and_cpu_override() -> None:
    catalog = {m.id: m for m in load_catalog()}
    solver = ProfileSolver()
    win8 = _rtx4060_win()

    # Explicit gpu_layers=0 forces CPU evaluation
    cpu_fit = solver.evaluate(
        win8, catalog["qwen3-8b"], "Q4_K_M", tuning_override=TuningParams(gpu_layers=0)
    )
    assert cpu_fit.recommended_tuning.gpu_layers == 0
    assert cpu_fit.estimated_vram_mib == 0

    # Explicit partial gpu_layers=16 preserves layer count rather than overriding it
    part_fit = solver.evaluate(
        win8, catalog["qwen3-8b"], "Q4_K_M", tuning_override=TuningParams(gpu_layers=16)
    )
    assert part_fit.recommended_tuning.gpu_layers == 16
    assert part_fit.fit_tier == "yellow"

    # Strata context ceiling scales with combined VRAM+RAM (capped when RAM is low)
    low_ram_win8 = win8.model_copy(update={"ram_total_mib": 16384, "ram_available_mib": 12000})
    low_ram_limits = solver.estimate_context_limits(
        low_ram_win8, catalog["qwen3-30b-a3b"], "Q4_K_M", tuning=TuningParams(), engine_id="strata"
    )
    assert low_ram_limits["recommended_max_ctx"] < 262144


async def test_downloader_416_quant_detection_and_progress_throttle(
    tmp_path: Path, aiohttp_server
) -> None:
    gguf_file = tmp_path / "source.gguf"
    _build_synthetic_gguf(gguf_file, "ThrottledModel")
    payload = gguf_file.read_bytes()

    async def handle_model(request: web.Request) -> web.Response:
        if request.headers.get("Range"):
            return web.Response(status=416, text="Range Not Satisfiable")
        return web.Response(body=payload, headers={"Content-Length": str(len(payload))})

    app = web.Application()
    app.router.add_get("/Qwen3-8B-Q4_K_M.gguf", handle_model)
    server = await aiohttp_server(app)
    url = str(server.make_url("/Qwen3-8B-Q4_K_M.gguf"))

    scanner = LocalWeightScanner(tmp_path / "models_registry.json")
    events: list[dict] = []
    mgr = ModelDownloadManager(
        models_dir=tmp_path / "downloads",
        state_path=tmp_path / "downloads_state.json",
        scanner=scanner,
        on_event=events.append,
    )
    ticket = mgr.create_ticket(
        repo_id="org/qwen",
        variant_name="Qwen3-8B-Q4_K_M.gguf",
        files=[{"path": "Qwen3-8B-Q4_K_M.gguf", "size_bytes": len(payload), "url": url}],
        requested_by="user",
    )
    # Seed exact full-size .part so upstream 416 verifies and promotes it without corrupting
    part = Path(ticket.save_dir) / "Qwen3-8B-Q4_K_M.gguf.part"
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(payload)

    done = await mgr.execute_download(ticket.id)
    assert done.status == "completed"
    recs = scanner.load_registry()
    assert len(recs) == 1
    assert recs[0].quant == "Q4_K_M"
    assert any(e.get("type") == "download_complete" for e in events)

    # Deleting ticket with delete_files=True removes files, ticket state, and registered model record
    saved_gguf = Path(ticket.save_dir) / "Qwen3-8B-Q4_K_M.gguf"
    assert saved_gguf.exists()
    del_res = await mgr.delete_ticket(ticket.id, delete_files=True)
    assert del_res["ok"] is True
    assert del_res["deleted_files"] >= 1
    assert not saved_gguf.exists()
    assert scanner.load_registry() == []
    assert mgr.list_tickets()["active"] == []


def test_local_weight_scanner_remove_record_deletes_files(tmp_path: Path) -> None:
    models_dir = tmp_path / "local_models"
    sub = models_dir / "demo"
    sub.mkdir(parents=True)
    gguf = sub / "Demo-Q4_K_M.gguf"
    _build_synthetic_gguf(gguf, "Demo")
    scanner = LocalWeightScanner(tmp_path / "reg.json")
    found, _ = scanner.scan([models_dir])
    assert len(found) == 1
    rec_id = found[0].id

    removed = scanner.remove_record(rec_id, delete_files=True)
    assert removed is not None
    assert not gguf.exists()
    assert scanner.load_registry() == []


def test_local_weight_scanner_direct_file_and_ollama_manifests(tmp_path: Path) -> None:
    import hashlib
    import json

    # Direct single GGUF file path should pick up sibling mmproj
    direct_dir = tmp_path / "custom_weights"
    direct_dir.mkdir(parents=True)
    gguf_file = direct_dir / "Qwen3-8B-Q4_K_M.gguf"
    mmproj_file = direct_dir / "mmproj-model-f16.gguf"
    _build_synthetic_gguf(gguf_file, "Qwen3-Direct")
    _build_synthetic_gguf(mmproj_file, "mmproj")

    scanner = LocalWeightScanner(tmp_path / "models_reg.json")
    found, added = scanner.scan([gguf_file], include_known_caches=False)
    assert added == 1
    assert len(found) == 1
    assert found[0].name == "Qwen3-Direct"
    assert found[0].has_mmproj is True
    assert Path(found[0].mmproj_path or "") == mmproj_file.resolve()

    # Ollama manifests + blobs GGUF discovery
    ollama_root = tmp_path / "ollama_models"
    manifest_dir = ollama_root / "manifests" / "registry.ollama.ai" / "library" / "qwen3"
    blobs_dir = ollama_root / "blobs"
    manifest_dir.mkdir(parents=True)
    blobs_dir.mkdir(parents=True)

    blob_src = tmp_path / "ollama_src.gguf"
    _build_synthetic_gguf(blob_src, "Qwen3-Ollama")
    blob_bytes = blob_src.read_bytes()
    digest = f"sha256:{hashlib.sha256(blob_bytes).hexdigest()}"
    blob_path = blobs_dir / digest.replace(":", "-")
    blob_path.write_bytes(blob_bytes)
    (manifest_dir / "8b-Q4_K_M").write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": digest,
                        "size": len(blob_bytes),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    ollama_found = scanner._scan_ollama_root(ollama_root, set())
    assert len(ollama_found) == 1
    assert ollama_found[0].name == "Ollama · qwen3:8b-Q4_K_M"
    assert ollama_found[0].quant == "Q4_K_M"
    assert Path(ollama_found[0].local_path or "") == blob_path.resolve()
