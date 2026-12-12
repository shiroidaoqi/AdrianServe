"""Engine registry and hardware-aware recommendation logic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from adrianserve.config.models import CustomEngineConfig
from adrianserve.engines.base import EngineAdapter
from adrianserve.engines.byo import ByoAdapter
from adrianserve.engines.custom import CustomEngineAdapter
from adrianserve.engines.ik_llama_cpp import IkLlamaCppAdapter
from adrianserve.engines.llama_cpp import LlamaCppAdapter
from adrianserve.engines.ollama import OllamaAdapter
from adrianserve.engines.sglang import SGLangAdapter
from adrianserve.engines.strata import StrataAdapter
from adrianserve.engines.vllm import VllmAdapter
from adrianserve.hardware.prober import HardwareProfile


class EngineRegistry:
    """Central registry of supported built-in and user-configured inference engine adapters."""

    def __init__(self, custom_engines: list[CustomEngineConfig] | None = None) -> None:
        builtins: list[EngineAdapter] = [
            LlamaCppAdapter(),
            IkLlamaCppAdapter(),
            StrataAdapter(),
            OllamaAdapter(),
            VllmAdapter(),
            SGLangAdapter(),
            ByoAdapter(),
        ]
        self._builtin_ids: set[str] = {a.engine_id for a in builtins}
        self._adapters: dict[str, EngineAdapter] = {a.engine_id: a for a in builtins}
        if custom_engines:
            self.sync_custom_engines(custom_engines)

    def sync_custom_engines(self, configs: list[CustomEngineConfig]) -> None:
        """Replace custom engine entries with those in ``configs``."""
        for key in [k for k in self._adapters if k not in self._builtin_ids]:
            self._adapters.pop(key, None)
        for cfg in configs:
            if cfg.id and cfg.id not in self._builtin_ids:
                self._adapters[cfg.id] = CustomEngineAdapter(cfg)

    def sync_discovered_paths(
        self,
        paths: dict[str, str],
        sources: dict[str, str] | None = None,
    ) -> None:
        """Apply discovered external/scanned binary paths to built-in adapters."""
        src_map = sources or {}
        for eid in self._builtin_ids:
            adapter = self._adapters.get(eid)
            if adapter is None:
                continue
            raw_path = paths.get(eid)
            adapter.set_discovered_path(raw_path, src_map.get(eid, "scanned") if raw_path else None)

    def is_builtin(self, engine_id: str) -> bool:
        return engine_id in self._builtin_ids

    def get(self, engine_id: str) -> EngineAdapter:
        """Retrieve an engine adapter by ID, raising KeyError if unknown."""
        if engine_id not in self._adapters:
            raise KeyError(f"Unknown engine adapter: {engine_id!r}")
        return self._adapters[engine_id]

    def list_all(self) -> list[EngineAdapter]:
        """Return all registered engine adapters in canonical order."""
        return list(self._adapters.values())

    def recommend_for_hardware(self, hw: HardwareProfile) -> str:
        """Return the recommended engine_id for the detected hardware profile."""
        # llama.cpp is the universal, zero-friction GGUF engine across CUDA, ROCm, Vulkan, SYCL, and CPU.
        # On high-VRAM Linux CUDA rigs (>=24 GiB) vLLM/SGLang are supported, while llama.cpp remains safest OOTB.
        if hw.recommended_backend in {"cuda", "rocm", "vulkan", "sycl", "cpu"}:
            return "llama.cpp"
        return "llama.cpp"

    def list_status(
        self,
        hw: HardwareProfile,
        engines_dir: Path,
        *,
        active_engine: str | None = None,
        running: bool = False,
    ) -> dict[str, Any]:
        """Return UI/API-ready engine matrix and recommended engine."""
        entries: list[dict[str, Any]] = []
        for adapter in self._adapters.values():
            compat = adapter.check_compatibility(hw)
            installed = adapter.is_installed(engines_dir)
            is_custom = isinstance(adapter, CustomEngineAdapter)
            kind = adapter.config.kind if is_custom else "builtin"
            if is_custom:
                exe_path = adapter.config.executable_path
                inst_src = "custom" if installed else None
            elif adapter.engine_id == "byo":
                exe_path = None
                inst_src = "external"
            else:
                exe = adapter.executable_path(engines_dir)
                exe_path = str(exe) if exe else None
                inst_src = adapter.install_source(engines_dir) if installed else None
            entries.append(
                {
                    "id": adapter.engine_id,
                    "display_name": adapter.display_name,
                    "license_spdx": adapter.license_spdx,
                    "upstream_repo": adapter.upstream_repo,
                    "supported": compat.supported,
                    "backend_variant": compat.backend_variant,
                    "installed": installed,
                    "install_source": inst_src,
                    "running": bool(running and active_engine == adapter.engine_id),
                    "warning": compat.warning or adapter.optional_warning,
                    "reason": compat.reason,
                    "supported_formats": list(adapter.supported_formats),
                    "custom": is_custom,
                    "kind": kind,
                    "base_url": adapter.config.base_url if is_custom else None,
                    "default_model": adapter.config.default_model if is_custom else None,
                    "executable_path": exe_path,
                    "tuning_capabilities": adapter.tuning_capabilities().model_dump(mode="json"),
                }
            )
        return {
            "engines": entries,
            "recommended_engine": self.recommend_for_hardware(hw),
        }
