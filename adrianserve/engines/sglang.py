"""SGLang inference engine adapter (Apache-2.0, Linux isolated uv venv / container)."""

from __future__ import annotations

from pathlib import Path

from adrianserve.config.models import ModelRecord, TuningParams
from adrianserve.engines.base import (
    EngineAdapter,
    EngineCompatibility,
    EngineTuningCapabilities,
    ReleaseArtifact,
)
from adrianserve.hardware.prober import HardwareProfile


class SGLangAdapter(EngineAdapter):
    """Adapter for sgl-project/sglang in an isolated Linux uv venv."""

    engine_id = "sglang"
    display_name = "SGLang"
    license_spdx = "Apache-2.0"
    upstream_repo = "https://github.com/sgl-project/sglang"
    supported_formats = ("safetensors",)
    requires_isolation = True

    def tuning_capabilities(self) -> EngineTuningCapabilities:
        return EngineTuningCapabilities(
            profile_kind="vllm_sglang",
            supported_params=["ctx_size", "gpu_memory_utilization", "tensor_parallel_size"],
            max_ctx_size=262144,
            supports_live_vram_estimate=True,
            note_en="SGLang uses RadixAttention KV memory pooling; tune max context length, static VRAM fraction, and tensor parallelism.",
            note_zh="SGLang 采用 RadixAttention 自动共享 KV 显存池，只需调节上下文长度、静态显存占比与张量并行卡数。",
        )

    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        if hw.os.lower().startswith("win"):
            return EngineCompatibility(
                supported=False,
                backend_variant="unsupported-win32",
                reason=(
                    "SGLang is not supported natively on Windows; run inside WSL2/Linux "
                    "or connect a remote SGLang endpoint via Add Custom Engine."
                ),
            )
        if hw.recommended_backend in {"cuda", "rocm"}:
            return EngineCompatibility(
                supported=True,
                backend_variant=hw.recommended_backend,
                warning="Installs inside an isolated uv venv (~4-8 GB disk).",
            )
        return EngineCompatibility(
            supported=False,
            backend_variant=hw.recommended_backend,
            reason="SGLang requires a Linux NVIDIA CUDA or AMD ROCm GPU environment.",
        )

    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        compat = self.check_compatibility(hw)
        if not compat.supported:
            raise RuntimeError(compat.reason or "SGLang is not supported on this platform.")
        pkg = "sglang[all]" if version == "latest" else f"sglang[all]=={version}"
        return ReleaseArtifact(
            engine_id=self.engine_id,
            version=version,
            platform="linux-x64",
            backend=compat.backend_variant,
            url="pypi://sglang",
            archive_type="uv_venv",
            executable_relpath=".venv/bin/python",
            pip_packages=[pkg],
        )

    def executable_path(self, engines_dir: Path) -> Path | None:
        venv_python = self.engine_dir(engines_dir) / ".venv" / "bin" / "python"
        if venv_python.exists():
            return venv_python
        return self.discovered_executable()

    def build_launch_command(
        self,
        model: ModelRecord,
        tuning: TuningParams,
        host: str,
        port: int,
        engines_dir: Path,
    ) -> list[str]:
        exe = self.executable_path(engines_dir)
        py_bin = str(exe) if exe else "python3"
        model_ref = model.local_path or model.repo_id or model.id
        cmd: list[str] = [
            py_bin,
            "-m",
            "sglang.launch_server",
            "--host",
            host,
            "--port",
            str(port),
            "--model-path",
            model_ref,
            "--context-length",
            str(tuning.ctx_size),
            "--mem-fraction-static",
            str(tuning.gpu_memory_utilization),
            "--tp-size",
            str(tuning.tensor_parallel_size),
        ]
        if tuning.extra_safe_flags:
            cmd.extend(tuning.extra_safe_flags)
        return cmd
