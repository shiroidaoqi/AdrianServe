"""Ollama inference engine adapter (MIT)."""

from __future__ import annotations

import shutil
from pathlib import Path

from adrianserve.config.models import ModelRecord, TuningParams
from adrianserve.engines.base import (
    EngineAdapter,
    EngineCompatibility,
    EngineTuningCapabilities,
    ReleaseArtifact,
)
from adrianserve.hardware.prober import HardwareProfile


class OllamaAdapter(EngineAdapter):
    """Adapter for ollama/ollama server binary and local daemon detection."""

    engine_id = "ollama"
    display_name = "Ollama"
    license_spdx = "MIT"
    upstream_repo = "https://github.com/ollama/ollama"
    supported_formats = ("gguf", "ollama")

    def tuning_capabilities(self) -> EngineTuningCapabilities:
        return EngineTuningCapabilities(
            profile_kind="managed_daemon",
            supported_params=["ctx_size"],
            max_ctx_size=131072,
            supports_live_vram_estimate=False,
            note_en="Ollama manages GPU layer offload, KV cache, and batching automatically inside its daemon; local AdrianServe tuning knobs do not override Ollama Modelfile settings.",
            note_zh="Ollama 守护进程会自行管理 GPU 分层卸载、KV 缓存与批处理策略；本地调优实验室的底层参数不会覆盖 Ollama 内部调度。",
        )

    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        backend = hw.recommended_backend or "cpu"
        os_low = hw.os.lower()
        note = "Auto-detects system Ollama on PATH, or installs standalone Windows/macOS zip/tgz binary."
        if os_low.startswith("linux"):
            note = "Detects system Ollama on PATH; on Linux install via https://ollama.com/install.sh if not present."
        return EngineCompatibility(
            supported=True,
            backend_variant=backend,
            warning=note,
        )

    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        compat = self.check_compatibility(hw)
        os_low = hw.os.lower()
        arch_low = hw.arch.lower()
        is_win = os_low.startswith("win")
        is_mac = os_low in {"darwin", "macos"}

        if is_win:
            plat = "win-arm64" if "arm" in arch_low or "aarch" in arch_low else "win-x64"
            archive_type = "zip"
            exe_name = "ollama.exe"
            if plat == "win-arm64":
                pattern = r"^ollama-windows-arm64\.zip$"
            elif compat.backend_variant == "rocm":
                pattern = r"^ollama-windows-amd64-rocm\.zip$"
            else:
                pattern = r"^ollama-windows-amd64\.zip$"
        elif is_mac:
            plat = "darwin"
            archive_type = "tar.gz"
            exe_name = "ollama"
            pattern = r"^ollama-darwin\.tgz$"
        else:
            plat = "linux-x64"
            archive_type = "tar.gz"
            exe_name = "ollama"
            pattern = r"^ollama-linux-amd64\.(?:tgz|tar\.gz)$"

        api_url = (
            "https://api.github.com/repos/ollama/ollama/releases/latest"
            if version == "latest"
            else f"https://api.github.com/repos/ollama/ollama/releases/tags/{version}"
        )
        return ReleaseArtifact(
            engine_id=self.engine_id,
            version=version,
            platform=plat,
            backend=compat.backend_variant,
            url=api_url,
            archive_type=archive_type,  # type: ignore[arg-type]
            filename=f"ollama-{plat}-{compat.backend_variant}.{archive_type}",
            executable_relpath=exe_name,
            asset_pattern=pattern,
        )

    def executable_path(self, engines_dir: Path) -> Path | None:
        root = self.engine_dir(engines_dir)
        if root.exists():
            for name in ("ollama.exe", "ollama"):
                direct = root / name
                if direct.is_file():
                    return direct
                for found in root.rglob(name):
                    if found.is_file():
                        return found
        discovered = self.discovered_executable()
        if discovered is not None:
            return discovered
        which = shutil.which("ollama")
        if which:
            p = Path(which)
            if p.is_file():
                return p
        return None

    def build_launch_command(
        self,
        model: ModelRecord,
        tuning: TuningParams,
        host: str,
        port: int,
        engines_dir: Path,
    ) -> list[str]:
        exe = self.executable_path(engines_dir)
        exe_str = str(exe) if exe else "ollama"
        return [exe_str, "serve"]
