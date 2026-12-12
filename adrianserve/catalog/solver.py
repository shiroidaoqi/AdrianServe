"""Hardware-aware VRAM/RAM/throughput ProfileSolver for AdrianServe."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from adrianserve.config.models import TuningParams
from adrianserve.hardware.prober import HardwareProfile

_KV_BYTES_PER_ELEM = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.06,
    "q5_1": 0.72,
    "q5_0": 0.68,
    "q4_1": 0.60,
    "q4_0": 0.56,
}


class QuantSpec(BaseModel):
    """Quantization variant metadata for a catalog model."""

    quant: str
    size_bytes: int
    bpw: float = 4.85
    filename_hint: str = ""


class ModelCatalogEntry(BaseModel):
    """Curated model specification loaded from ``catalog/models.yaml``."""

    id: str
    name: str
    family: str = "llama"
    description: str = ""
    license_spdx: str = "Apache-2.0"
    license_url: str = ""
    hf_repo: str = ""
    ms_repo: str = ""
    format: Literal["gguf", "safetensors", "strata"] = "gguf"
    total_params_b: float = 8.0
    active_params_b: float = 8.0
    is_moe: bool = False
    layers: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    default_ctx: int = 8192
    recommended_engines: list[str] = Field(default_factory=lambda: ["llama.cpp"])
    tags: list[str] = Field(default_factory=list)
    quants: list[QuantSpec] = Field(default_factory=list)


class FitEvaluation(BaseModel):
    """Output of ``ProfileSolver.evaluate``."""

    fit_tier: Literal["green", "yellow", "red"]
    estimated_vram_mib: int
    estimated_ram_mib: int
    recommended_tuning: TuningParams
    estimated_tok_s_range: tuple[float, float]
    warnings: list[str] = Field(default_factory=list)
    reason: str = ""


def _default_catalog_path() -> Path:
    return Path(__file__).resolve().parent / "models.yaml"


def load_catalog(path: Path | None = None) -> list[ModelCatalogEntry]:
    """Load the curated model catalog YAML into typed ``ModelCatalogEntry`` objects."""
    target = path or _default_catalog_path()
    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return [ModelCatalogEntry.model_validate(item) for item in data.get("models", [])]


def default_vram_reserve_mib(hw: HardwareProfile) -> int:
    """Compute recommended OS/compositor VRAM headroom in MiB."""
    if hw.vram_total_mib <= 0:
        return 0
    if hw.os.lower().startswith("win") and hw.is_desktop_session:
        return 768
    if hw.is_desktop_session:
        return 512
    return 256


def _raw_kv_mib_per_1k(
    model_spec: ModelCatalogEntry,
    *,
    kv_k: str,
    kv_v: str,
    parallel: int = 1,
) -> float:
    """Return unrounded KV cache footprint in MiB per 1,024 context tokens."""
    b_k = _KV_BYTES_PER_ELEM.get(kv_k, 1.06)
    b_v = _KV_BYTES_PER_ELEM.get(kv_v, 1.06)
    elems_per_token_per_layer = model_spec.kv_heads * model_spec.head_dim
    total_bytes = (
        1024
        * max(1, parallel)
        * model_spec.layers
        * elems_per_token_per_layer
        * (b_k + b_v)
    )
    return max(4.0, total_bytes / (1024 * 1024))


_CTX_TIERS = (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


def _snap_ctx_tier(raw_tokens: float, *, max_cap: int = 262144) -> int:
    """Snap a theoretical max-token budget onto standard UI context tiers."""
    if raw_tokens <= 0:
        return 4096
    upper = min(max_cap, raw_tokens * 1.12)
    best = 2048
    for tier in _CTX_TIERS:
        if tier <= upper:
            best = tier
    return max(4096, best) if raw_tokens >= 2048 else best


def estimate_kv_cache_mib(
    model_spec: ModelCatalogEntry,
    *,
    ctx_size: int,
    kv_k: str,
    kv_v: str,
    parallel: int = 1,
) -> int:
    """Estimate KV cache footprint in MiB."""
    b_k = _KV_BYTES_PER_ELEM.get(kv_k, 1.06)
    b_v = _KV_BYTES_PER_ELEM.get(kv_v, 1.06)
    elems_per_token_per_layer = model_spec.kv_heads * model_spec.head_dim
    total_bytes = (
        ctx_size
        * max(1, parallel)
        * model_spec.layers
        * elems_per_token_per_layer
        * (b_k + b_v)
    )
    return max(64, int(total_bytes / (1024 * 1024)))


class ProfileSolver:
    """Computes VRAM/RAM fit tiers, MoE hybrid offload plans, and safe tuning defaults."""

    def estimate_context_limits(
        self,
        hw: HardwareProfile,
        model_spec: ModelCatalogEntry,
        quant: str,
        *,
        tuning: TuningParams,
        engine_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute hardware- and engine-bounded safe maximum context lengths."""
        q_spec = self._find_quant(model_spec, quant)
        weight_mib = max(256, int(q_spec.size_bytes / (1024 * 1024)))
        reserve_mib = tuning.vram_reserve_mib if hw.vram_total_mib > 0 else 0
        usable_vram_mib = max(0, hw.vram_total_mib - reserve_mib)
        usable_ram_mib = max(0, int(hw.ram_total_mib * 0.80))
        overhead_mib = 384 if hw.vram_total_mib > 0 else 0
        eid = (engine_id or "").lower()

        # 1) Strata CUDA MoE / DS-Flash CPU+GPU+RAM unified hybrid memory pool
        if eid == "strata":
            kv_per_1k = max(
                14.0,
                _raw_kv_mib_per_1k(
                    model_spec, kv_k="q8_0", kv_v="q8_0", parallel=max(1, tuning.parallel)
                )
                * 0.25,
            )
            basis = "vram_ram_hybrid" if hw.vram_total_mib > 0 else "ram"
            avail_kv = max(256.0, (usable_vram_mib + usable_ram_mib) - weight_mib - 2048)
            max_ctx = _snap_ctx_tier((avail_kv / kv_per_1k) * 1024.0)
            return {
                "recommended_max_ctx": max_ctx,
                "engine_max_ctx": max_ctx,
                "memory_basis": basis,
            }

        # 2) vLLM / SGLang Paged/RadixAttention (strictly GPU VRAM bound)
        if eid in {"vllm", "sglang"}:
            kv_per_1k = _raw_kv_mib_per_1k(model_spec, kv_k="q8_0", kv_v="q8_0", parallel=1)
            pool_cur = max(
                0.0, int(hw.vram_total_mib * tuning.gpu_memory_utilization) - weight_mib - 512
            )
            pool_max = max(0.0, int(hw.vram_total_mib * 0.95) - weight_mib - 512)
            rec_max = _snap_ctx_tier((pool_cur / kv_per_1k) * 1024.0)
            eng_max = max(rec_max, _snap_ctx_tier((pool_max / kv_per_1k) * 1024.0))
            return {
                "recommended_max_ctx": rec_max,
                "engine_max_ctx": eng_max,
                "memory_basis": "vram",
            }

        # 3) Standard GGUF (llama.cpp / ik_llama.cpp)
        kv_cur = _raw_kv_mib_per_1k(
            model_spec,
            kv_k=tuning.kv_cache_k,
            kv_v=tuning.kv_cache_v,
            parallel=tuning.parallel,
        )
        kv_q4 = _raw_kv_mib_per_1k(model_spec, kv_k="q4_0", kv_v="q4_0", parallel=1)
        gpu_layers = tuning.gpu_layers

        if gpu_layers == 0 or hw.vram_total_mib <= 0:
            basis = "ram"
            kv_budget_cur = max(256.0, float(usable_ram_mib - weight_mib - 1536))
            kv_budget_max = kv_budget_cur
        elif 0 < gpu_layers < 90 and gpu_layers < model_spec.layers:
            basis = "vram_ram_hybrid"
            gpu_ratio = gpu_layers / max(1, model_spec.layers)
            gpu_weight = int(weight_mib * gpu_ratio)
            ram_spill = max(0, weight_mib - gpu_weight)
            vram_headroom = max(0.0, float(usable_vram_mib - gpu_weight - overhead_mib))
            ram_headroom = max(0.0, float(usable_ram_mib - ram_spill - 2048))
            kv_budget_cur = max(256.0, vram_headroom + min(ram_headroom * 0.35, 8192.0))
            kv_budget_max = kv_budget_cur
        else:
            if model_spec.is_moe and weight_mib > usable_vram_mib:
                basis = "vram_ram_hybrid"
                gpu_weight = max(1200, int(weight_mib * 0.22))
                ram_spill = max(0, weight_mib - gpu_weight)
                vram_headroom = max(0.0, float(usable_vram_mib - gpu_weight - overhead_mib))
                ram_headroom = max(0.0, float(usable_ram_mib - ram_spill - 2048))
                kv_budget_cur = max(256.0, vram_headroom + min(ram_headroom * 0.25, 4096.0))
                kv_budget_max = kv_budget_cur
            else:
                basis = "vram"
                kv_budget_cur = max(256.0, float(usable_vram_mib - weight_mib - overhead_mib))
                # Potential when switching to q4_0 KV or partial GPU+RAM hybrid offload
                half_gpu_weight = int(weight_mib * 0.5)
                half_vram_headroom = max(0.0, float(usable_vram_mib - half_gpu_weight - overhead_mib))
                ram_headroom = max(0.0, float(usable_ram_mib - (weight_mib - half_gpu_weight) - 2048))
                kv_budget_max = max(
                    kv_budget_cur,
                    half_vram_headroom + min(ram_headroom * 0.35, 8192.0),
                )

        rec_max = _snap_ctx_tier((kv_budget_cur / max(8.0, kv_cur)) * 1024.0)
        eng_max = max(rec_max, _snap_ctx_tier((kv_budget_max / max(8.0, kv_q4)) * 1024.0))
        return {
            "recommended_max_ctx": rec_max,
            "engine_max_ctx": eng_max,
            "memory_basis": basis,
        }

    def evaluate(
        self,
        hw: HardwareProfile,
        model_spec: ModelCatalogEntry,
        quant: str,
        tuning_override: TuningParams | dict[str, Any] | None = None,
        engine_id: str | None = None,
    ) -> FitEvaluation:
        """Evaluate fit tier, memory footprint, recommended tuning, and tok/s estimate."""
        q_spec = self._find_quant(model_spec, quant)
        weight_mib = max(256, int(q_spec.size_bytes / (1024 * 1024)))

        reserve_mib = default_vram_reserve_mib(hw)
        ctx_size = model_spec.default_ctx
        kv_k = "q8_0"
        kv_v = "q8_0"
        flash_attn = hw.vram_total_mib > 0
        parallel = 1
        threads = max(2, min(16, hw.cpu_cores_physical))
        moe_rules: list[str] = []
        gpu_layers = -1 if hw.vram_total_mib > 0 else 0

        if tuning_override is not None:
            override = (
                tuning_override
                if isinstance(tuning_override, TuningParams)
                else TuningParams.model_validate(tuning_override)
            )
            ctx_size = override.ctx_size
            kv_k = override.kv_cache_k
            kv_v = override.kv_cache_v
            flash_attn = override.flash_attn
            reserve_mib = override.vram_reserve_mib
            parallel = override.parallel
            threads = override.threads
            moe_rules = list(override.moe_offload_rules)
            gpu_layers = override.gpu_layers

        explicit_gpu_layers = tuning_override is not None and gpu_layers != -1
        force_cpu = tuning_override is not None and gpu_layers == 0

        compute_overhead_mib = 384 if hw.vram_total_mib > 0 else 0
        kv_mib = estimate_kv_cache_mib(
            model_spec,
            ctx_size=ctx_size,
            kv_k=kv_k,
            kv_v=kv_v,
            parallel=parallel,
        )
        usable_vram_mib = max(0, hw.vram_total_mib - reserve_mib)
        usable_ram_mib = max(0, int(hw.ram_total_mib * 0.85))
        warnings: list[str] = []

        # Case 0: Strata CUDA MoE + CPU/GPU/RAM DS-Flash hybrid memory pooling
        if (engine_id or "").lower() == "strata" and hw.vram_total_mib > 0 and not force_cpu:
            if explicit_gpu_layers and gpu_layers > 0:
                fit_layers = min(gpu_layers, model_spec.layers)
                gpu_resident_weight_mib = int(weight_mib * (fit_layers / max(1, model_spec.layers)))
            elif model_spec.is_moe:
                gpu_resident_weight_mib = max(1200, int(weight_mib * 0.22))
            elif weight_mib + compute_overhead_mib + 512 <= usable_vram_mib:
                gpu_resident_weight_mib = weight_mib
            else:
                gpu_resident_weight_mib = min(weight_mib, max(1200, int(usable_vram_mib * 0.55)))

            ram_weights_mib = max(0, weight_mib - gpu_resident_weight_mib)
            kv_per_1k = max(
                14.0,
                _raw_kv_mib_per_1k(
                    model_spec, kv_k="q8_0", kv_v="q8_0", parallel=max(1, parallel)
                )
                * 0.25,
            )
            strata_kv_mib = max(64, int((ctx_size / 1024.0) * kv_per_1k))
            vram_kv_budget = max(
                256, usable_vram_mib - gpu_resident_weight_mib - compute_overhead_mib
            )
            vram_kv_mib = min(strata_kv_mib, vram_kv_budget)
            ram_kv_mib = max(0, strata_kv_mib - vram_kv_mib)

            est_vram_total = (
                gpu_resident_weight_mib + vram_kv_mib + compute_overhead_mib + reserve_mib
            )
            est_ram_total = ram_weights_mib + ram_kv_mib + 1536
            if (
                gpu_resident_weight_mib + compute_overhead_mib + 256 <= usable_vram_mib
                and est_ram_total <= usable_ram_mib
            ):
                strata_tier: Literal["green", "yellow", "red"] = (
                    "green"
                    if (ram_kv_mib == 0 and est_ram_total <= int(usable_ram_mib * 0.75))
                    else "yellow"
                )
                tok_min, tok_max = self._estimate_tok_s(
                    hw,
                    model_spec.active_params_b,
                    q_spec.bpw,
                    mode="full_gpu" if ram_weights_mib == 0 else "hybrid_moe",
                )
                if ram_kv_mib > 0:
                    warnings.append(
                        f"DS-Flash hybrid KV pooling: ~{vram_kv_mib} MiB hot KV in VRAM + ~{ram_kv_mib} MiB in system RAM."
                    )
                rec = TuningParams(
                    ctx_size=ctx_size,
                    gpu_layers=gpu_layers,
                    kv_cache_k=kv_k,
                    kv_cache_v=kv_v,
                    flash_attn=True,
                    vram_reserve_mib=reserve_mib,
                    threads=threads,
                    parallel=parallel,
                )
                return FitEvaluation(
                    fit_tier=strata_tier,
                    estimated_vram_mib=est_vram_total,
                    estimated_ram_mib=est_ram_total,
                    recommended_tuning=rec,
                    estimated_tok_s_range=(tok_min, tok_max),
                    warnings=warnings,
                    reason=(
                        f"Strata CUDA MoE CPU+GPU+RAM hybrid: ~{est_vram_total} MiB VRAM + ~{est_ram_total} MiB RAM."
                    ),
                )
            warnings.append(
                f"Combined VRAM+RAM pool insufficient for {ctx_size} ctx (~{est_ram_total} MiB RAM needed)."
            )
            rec = TuningParams(
                ctx_size=min(ctx_size, 32768),
                gpu_layers=gpu_layers,
                threads=threads,
            )
            return FitEvaluation(
                fit_tier="red",
                estimated_vram_mib=est_vram_total,
                estimated_ram_mib=est_ram_total,
                recommended_tuning=rec,
                estimated_tok_s_range=(2.0, 6.0),
                warnings=warnings,
                reason="Exceeds combined Strata VRAM + system RAM budget.",
            )

        # Case 1: Full GPU acceleration fits comfortably
        full_gpu_needed_mib = weight_mib + kv_mib + compute_overhead_mib
        if (
            not force_cpu
            and hw.vram_total_mib > 0
            and full_gpu_needed_mib <= usable_vram_mib
            and gpu_layers == -1
            and not moe_rules
        ):
            tok_min, tok_max = self._estimate_tok_s(
                hw, model_spec.active_params_b, q_spec.bpw, mode="full_gpu"
            )
            rec = TuningParams(
                ctx_size=ctx_size,
                gpu_layers=-1,
                kv_cache_k=kv_k,
                kv_cache_v=kv_v,
                flash_attn=flash_attn,
                vram_reserve_mib=reserve_mib,
                threads=threads,
                parallel=parallel,
                moe_offload_rules=[],
            )
            return FitEvaluation(
                fit_tier="green",
                estimated_vram_mib=full_gpu_needed_mib + reserve_mib,
                estimated_ram_mib=1024,
                recommended_tuning=rec,
                estimated_tok_s_range=(tok_min, tok_max),
                warnings=[],
                reason=f"Fits wholly in {hw.vram_total_mib} MiB VRAM with {reserve_mib} MiB OS reserve.",
            )

        # Case 2: MoE hybrid CPU+GPU offload (attention + KV + shared layers in VRAM, routed experts in RAM)
        if not force_cpu and not explicit_gpu_layers and model_spec.is_moe and hw.vram_total_mib > 0:
            # Attention + shared weights scale roughly with active/total ratio (~18-24% of total weights)
            gpu_resident_weight_mib = max(1200, int(weight_mib * 0.22))
            offloaded_ram_mib = max(512, weight_mib - gpu_resident_weight_mib)
            vram_needed = gpu_resident_weight_mib + kv_mib + compute_overhead_mib

            # If user didn't override context and VRAM is tight (e.g., 8GB card), adapt ctx if needed
            if tuning_override is None and vram_needed > usable_vram_mib and ctx_size > 8192:
                ctx_size = 8192
                kv_mib = estimate_kv_cache_mib(
                    model_spec, ctx_size=ctx_size, kv_k=kv_k, kv_v=kv_v, parallel=parallel
                )
                vram_needed = gpu_resident_weight_mib + kv_mib + compute_overhead_mib

            if vram_needed <= usable_vram_mib and offloaded_ram_mib + 2048 <= usable_ram_mib:
                effective_rules = moe_rules or [r"blk\.[0-9]+\.ffn_.*_exps\.=CPU"]
                warnings.append(
                    "MoE routed experts offloaded to system RAM; attention & KV cache stay in VRAM."
                )
                tok_min, tok_max = self._estimate_tok_s(
                    hw, model_spec.active_params_b, q_spec.bpw, mode="hybrid_moe"
                )
                rec = TuningParams(
                    ctx_size=ctx_size,
                    gpu_layers=-1,
                    kv_cache_k=kv_k,
                    kv_cache_v=kv_v,
                    flash_attn=flash_attn,
                    vram_reserve_mib=reserve_mib,
                    threads=threads,
                    parallel=parallel,
                    moe_offload_rules=effective_rules,
                )
                return FitEvaluation(
                    fit_tier="yellow",
                    estimated_vram_mib=vram_needed + reserve_mib,
                    estimated_ram_mib=offloaded_ram_mib + 1536,
                    recommended_tuning=rec,
                    estimated_tok_s_range=(tok_min, tok_max),
                    warnings=warnings,
                    reason=(
                        f"Hybrid MoE offload: ~{vram_needed} MiB active VRAM + "
                        f"~{offloaded_ram_mib} MiB experts in RAM."
                    ),
                )

        # Case 3: Partial GPU layer offload (explicit layer count or auto-fit)
        if not force_cpu and hw.vram_total_mib > 0 and (explicit_gpu_layers or usable_vram_mib >= 2048):
            per_layer_mib = max(32.0, weight_mib / max(1, model_spec.layers))
            if explicit_gpu_layers and gpu_layers > 0:
                fit_layers = min(gpu_layers, model_spec.layers)
                used_vram = int(fit_layers * per_layer_mib) + kv_mib + compute_overhead_mib
                ram_spill = max(0, weight_mib - int(fit_layers * per_layer_mib))
                tier: Literal["green", "yellow", "red"] = (
                    "red"
                    if (used_vram > usable_vram_mib or ram_spill + 2048 > usable_ram_mib)
                    else ("green" if fit_layers >= model_spec.layers else "yellow")
                )
                tok_min, tok_max = self._estimate_tok_s(
                    hw,
                    model_spec.active_params_b,
                    q_spec.bpw,
                    mode="full_gpu" if fit_layers >= model_spec.layers else "partial_gpu",
                    gpu_ratio=fit_layers / max(1, model_spec.layers),
                )
                rec = TuningParams(
                    ctx_size=ctx_size,
                    gpu_layers=gpu_layers,
                    kv_cache_k=kv_k,
                    kv_cache_v=kv_v,
                    flash_attn=flash_attn,
                    vram_reserve_mib=reserve_mib,
                    threads=threads,
                    parallel=parallel,
                    moe_offload_rules=moe_rules,
                )
                if tier == "red":
                    warnings.append(
                        f"Requested {fit_layers}/{model_spec.layers} GPU layers (~{used_vram} MiB) exceeds usable VRAM ({usable_vram_mib} MiB) or RAM."
                    )
                elif fit_layers < model_spec.layers:
                    warnings.append(
                        f"Partial GPU offload ({fit_layers}/{model_spec.layers} layers in VRAM); "
                        "remaining layers spill to system RAM."
                    )
                return FitEvaluation(
                    fit_tier=tier,
                    estimated_vram_mib=used_vram + reserve_mib,
                    estimated_ram_mib=ram_spill + 1536,
                    recommended_tuning=rec,
                    estimated_tok_s_range=(tok_min, tok_max),
                    warnings=warnings,
                    reason=(
                        f"Explicit GPU offload ({fit_layers}/{model_spec.layers} layers): "
                        f"~{used_vram} MiB VRAM + ~{ram_spill} MiB RAM."
                    ),
                )

            # Compute how many layers can safely sit in usable VRAM
            avail_for_layers = max(0.0, usable_vram_mib - kv_mib - compute_overhead_mib)
            fit_layers = int(avail_for_layers // per_layer_mib)
            if fit_layers >= max(4, model_spec.layers // 4):
                used_vram = int(fit_layers * per_layer_mib) + kv_mib + compute_overhead_mib
                ram_spill = max(512, weight_mib - int(fit_layers * per_layer_mib))
                if ram_spill + 2048 <= usable_ram_mib:
                    warnings.append(
                        f"Partial GPU offload ({fit_layers}/{model_spec.layers} layers in VRAM); "
                        "remaining layers spill to system RAM."
                    )
                    tok_min, tok_max = self._estimate_tok_s(
                        hw,
                        model_spec.active_params_b,
                        q_spec.bpw,
                        mode="partial_gpu",
                        gpu_ratio=fit_layers / max(1, model_spec.layers),
                    )
                    rec = TuningParams(
                        ctx_size=ctx_size,
                        gpu_layers=fit_layers,
                        kv_cache_k=kv_k,
                        kv_cache_v=kv_v,
                        flash_attn=flash_attn,
                        vram_reserve_mib=reserve_mib,
                        threads=threads,
                        parallel=parallel,
                    )
                    return FitEvaluation(
                        fit_tier="yellow",
                        estimated_vram_mib=used_vram + reserve_mib,
                        estimated_ram_mib=ram_spill + 1536,
                        recommended_tuning=rec,
                        estimated_tok_s_range=(tok_min, tok_max),
                        warnings=warnings,
                        reason=f"Partial offload ({fit_layers}/{model_spec.layers} layers) fits VRAM+RAM.",
                    )

        # Case 4: CPU-only evaluation
        cpu_ram_needed = weight_mib + kv_mib + 1536
        if cpu_ram_needed <= usable_ram_mib:
            warnings.append("Running wholly on CPU RAM; expect slower generation than GPU.")
            tok_min, tok_max = self._estimate_tok_s(
                hw, model_spec.active_params_b, q_spec.bpw, mode="cpu"
            )
            rec = TuningParams(
                ctx_size=min(ctx_size, 8192) if tuning_override is None else ctx_size,
                gpu_layers=0,
                kv_cache_k=kv_k,
                kv_cache_v=kv_v,
                flash_attn=False,
                vram_reserve_mib=0,
                threads=threads,
                parallel=1,
            )
            return FitEvaluation(
                fit_tier="yellow",
                estimated_vram_mib=0,
                estimated_ram_mib=cpu_ram_needed,
                recommended_tuning=rec,
                estimated_tok_s_range=(tok_min, tok_max),
                warnings=warnings,
                reason=f"Fits in system RAM ({cpu_ram_needed} MiB <= {usable_ram_mib} MiB usable).",
            )

        # Case 5: Red — Insufficient memory (OOM risk)
        warnings.append(
            f"Insufficient memory: requires ~{cpu_ram_needed} MiB, exceeds usable RAM ({usable_ram_mib} MiB) and VRAM ({hw.vram_total_mib} MiB)."
        )
        rec = TuningParams(
            ctx_size=min(ctx_size, 4096),
            gpu_layers=0 if hw.vram_total_mib == 0 else -1,
            kv_cache_k="q4_0",
            kv_cache_v="q4_0",
            flash_attn=hw.vram_total_mib > 0,
            vram_reserve_mib=reserve_mib,
            threads=threads,
            parallel=1,
        )
        return FitEvaluation(
            fit_tier="red",
            estimated_vram_mib=full_gpu_needed_mib if hw.vram_total_mib > 0 else 0,
            estimated_ram_mib=cpu_ram_needed,
            recommended_tuning=rec,
            estimated_tok_s_range=(0.5, 2.0),
            warnings=warnings,
            reason="Exceeds available VRAM and system RAM.",
        )

    @staticmethod
    def _find_quant(model_spec: ModelCatalogEntry, quant: str) -> QuantSpec:
        q_norm = quant.strip().upper()
        for q in model_spec.quants:
            if q.quant.upper() == q_norm:
                return q
        # Synthesize fallback estimate from param count & quant name
        bpw = 4.85
        if "Q8" in q_norm or "FP8" in q_norm:
            bpw = 8.5
        elif "Q6" in q_norm:
            bpw = 6.56
        elif "Q5" in q_norm:
            bpw = 5.65
        elif "Q3" in q_norm:
            bpw = 3.5
        elif "Q2" in q_norm or "IQ2" in q_norm:
            bpw = 2.6
        elif "F16" in q_norm or "BF16" in q_norm:
            bpw = 16.0
        est_bytes = int(model_spec.total_params_b * 1e9 * (bpw / 8.0))
        return QuantSpec(quant=quant, size_bytes=est_bytes, bpw=bpw)

    @staticmethod
    def _estimate_tok_s(
        hw: HardwareProfile,
        active_params_b: float,
        bpw: float,
        *,
        mode: str,
        gpu_ratio: float = 1.0,
    ) -> tuple[float, float]:
        active_gb = max(0.8, active_params_b * (bpw / 8.0))
        if mode == "full_gpu":
            # Bandwidth heuristic by GPU tier
            bw_gbs = 280.0
            if hw.vram_total_mib >= 20000:
                bw_gbs = 900.0
            elif hw.vram_total_mib >= 12000:
                bw_gbs = 450.0
            base = bw_gbs / active_gb
            return (round(max(8.0, base * 0.72), 1), round(max(12.0, base * 1.05), 1))
        if mode == "hybrid_moe":
            # Active experts mostly CPU DDR4/DDR5 bandwidth (~55-90 GB/s)
            base = 62.0 / active_gb
            return (round(max(6.0, base * 0.75), 1), round(max(10.0, base * 1.15), 1))
        if mode == "partial_gpu":
            base = (45.0 + 180.0 * gpu_ratio) / max(2.0, active_gb)
            return (round(max(3.0, base * 0.7), 1), round(max(5.0, base * 1.05), 1))
        # CPU-only
        simd_bonus = 1.35 if "avx512" in hw.simd_flags else (1.15 if "avx2" in hw.simd_flags else 0.85)
        base = (38.0 * simd_bonus) / active_gb
        return (round(max(1.5, base * 0.7), 1), round(max(3.0, base * 1.1), 1))
