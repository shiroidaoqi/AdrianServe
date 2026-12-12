"""llama.cpp inference engine adapter (MIT)."""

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


class LlamaCppAdapter(EngineAdapter):
    """Adapter for upstream ggml-org/llama.cpp server."""

    engine_id = "llama.cpp"
    display_name = "llama.cpp"
    license_spdx = "MIT"
    upstream_repo = "https://github.com/ggml-org/llama.cpp"
    supported_formats = ("gguf",)

    def tuning_capabilities(self) -> EngineTuningCapabilities:
        return EngineTuningCapabilities(
            profile_kind="llamacpp",
            supported_params=[
                "ctx_size",
                "n_gpu_layers",
                "kv_cache_type",
                "batch_size",
                "ubatch_size",
                "threads",
                "parallel",
                "flash_attn",
                "mlock",
                "rope_freq_scale",
            ],
            max_ctx_size=262144,
            supports_live_vram_estimate=True,
            note_en="llama.cpp supports full GGUF tuning (context up to 256K, layer offload, KV quantization, batching, Flash Attention).",
            note_zh="llama.cpp 支持完整 GGUF 调优参数（最高 256K 上下文、GPU 分层卸载、KV 缓存量化、批处理与 Flash Attention）。",
        )

    def check_compatibility(self, hw: HardwareProfile) -> EngineCompatibility:
        backend = hw.recommended_backend
        is_linux = not hw.os.lower().startswith("win")
        if backend == "cuda":
            warn = (
                "Upstream Ubuntu releases primarily ship CPU/Vulkan tarballs; install CUDA toolkit or use Vulkan if needed."
                if is_linux
                else None
            )
            return EngineCompatibility(supported=True, backend_variant="cuda", warning=warn)
        if backend == "rocm":
            warn = (
                "Upstream Ubuntu releases primarily ship CPU/Vulkan tarballs; build with HIP/ROCm or use Vulkan if needed."
                if is_linux
                else None
            )
            return EngineCompatibility(supported=True, backend_variant="rocm", warning=warn)
        if backend == "sycl":
            return EngineCompatibility(supported=True, backend_variant="sycl")
        if backend == "vulkan":
            return EngineCompatibility(supported=True, backend_variant="vulkan")
        return EngineCompatibility(
            supported=True,
            backend_variant="cpu",
            warning="No discrete GPU detected; running on CPU.",
        )

    def resolve_release(
        self,
        hw: HardwareProfile,
        version: str = "latest",
        mirror_region: str = "auto",
    ) -> ReleaseArtifact:
        compat = self.check_compatibility(hw)
        is_win = hw.os.lower().startswith("win")
        plat = "win-x64" if is_win else "linux-x64"
        archive_type = "zip" if is_win else "tar.gz"
        exe_name = "llama-server.exe" if is_win else "llama-server"

        if is_win:
            if compat.backend_variant == "cuda":
                pattern = r"^llama-.*-bin-win-cuda-.*-x64\.zip$"
            elif compat.backend_variant == "vulkan":
                pattern = r"^llama-.*-bin-win-vulkan-x64\.zip$"
            elif compat.backend_variant == "sycl":
                pattern = r"^llama-.*-bin-win-sycl-x64\.zip$"
            else:
                pattern = r"^llama-.*-bin-win-avx2-x64\.zip$"
        else:
            if compat.backend_variant == "vulkan":
                pattern = r"^llama-.*-bin-ubuntu-vulkan-x64\.(?:tar\.gz|zip)$"
            else:
                pattern = r"^llama-.*-bin-ubuntu-x64\.(?:tar\.gz|zip)$"

        api_url = (
            "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
            if version == "latest"
            else f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{version}"
        )
        return ReleaseArtifact(
            engine_id=self.engine_id,
            version=version,
            platform=plat,
            backend=compat.backend_variant,
            url=api_url,
            archive_type=archive_type,
            filename=f"llama.cpp-{plat}-{compat.backend_variant}.{archive_type}",
            executable_relpath=exe_name,
            asset_pattern=pattern,
        )

    def executable_path(self, engines_dir: Path) -> Path | None:
        root = self.engine_dir(engines_dir)
        if root.exists():
            for candidate_name in ("llama-server.exe", "llama-server"):
                direct = root / candidate_name
                if direct.exists():
                    return direct
                for found in root.rglob(candidate_name):
                    if found.is_file():
                        return found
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
        exe_str = str(exe) if exe else "llama-server"
        if not model.local_path:
            raise ValueError(f"Model {model.id!r} has no local_path.")

        cmd: list[str] = [
            exe_str,
            "--host",
            host,
            "--port",
            str(port),
            "--model",
            model.local_path,
            "--ctx-size",
            str(tuning.ctx_size),
            "--n-gpu-layers",
            str(tuning.gpu_layers),
            "--cache-type-k",
            tuning.kv_cache_k,
            "--cache-type-v",
            tuning.kv_cache_v,
            "--batch-size",
            str(tuning.batch_size),
            "--ubatch-size",
            str(tuning.ubatch_size),
            "--threads",
            str(tuning.threads),
            "--parallel",
            str(tuning.parallel),
            "--temp",
            str(tuning.temperature_default),
        ]
        if tuning.flash_attn:
            cmd.extend(["--flash-attn", "on"])
        for rule in tuning.moe_offload_rules:
            cmd.extend(["-ot", rule])
        if model.has_mmproj and model.mmproj_path:
            cmd.extend(["--mmproj", model.mmproj_path])
        if tuning.extra_safe_flags:
            cmd.extend(tuning.extra_safe_flags)
        return cmd
