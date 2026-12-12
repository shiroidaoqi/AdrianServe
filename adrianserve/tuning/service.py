"""Transactional tuning service with ProfileSolver preview and automatic LKG rollback."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from adrianserve.catalog.solver import ModelCatalogEntry, ProfileSolver, load_catalog
from adrianserve.config.firewall import TuningFirewall
from adrianserve.config.manager import ConfigManager
from adrianserve.config.models import ModelRecord, TuningParams
from adrianserve.hardware.prober import HardwareProfile
from adrianserve.proxy.lifecycle import (
    EngineLifecycleManager,
    EngineNotConfiguredError,
    GameModeLockedError,
)
from adrianserve.proxy.store import StateStore
from adrianserve.tuning.benchmark import BenchmarkRunner

SmokeProbeFn = Callable[[], Awaitable[dict[str, Any]]]
EventEmitter = Callable[[dict[str, Any]], Awaitable[None] | None]


def _default_fallback_spec(model_id: str | None, local_model: ModelRecord | None) -> ModelCatalogEntry:
    size_bytes = local_model.size_bytes if local_model and local_model.size_bytes > 0 else 5_000_000_000
    params_b = max(1.0, round((size_bytes / 1e9) * (8.0 / 4.85), 1))
    return ModelCatalogEntry(
        id=model_id or "default",
        name=local_model.name if local_model else (model_id or "Default Model"),
        total_params_b=params_b,
        active_params_b=params_b,
        is_moe=False,
        layers=32,
        kv_heads=8,
        head_dim=128,
        default_ctx=8192,
    )


class TuningService:
    """Applies firewall-validated tuning patches transactionally with automatic LKG rollback."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        firewall: TuningFirewall,
        solver: ProfileSolver,
        store: StateStore,
        lifecycle: EngineLifecycleManager,
        benchmark: BenchmarkRunner,
        hw_provider: Callable[[], HardwareProfile],
        model_resolver: Callable[[str], ModelRecord | None] | None = None,
        catalog_entries: list[ModelCatalogEntry] | None = None,
        smoke_probe: SmokeProbeFn | None = None,
        on_event: EventEmitter | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.firewall = firewall
        self.solver = solver
        self.store = store
        self.lifecycle = lifecycle
        self.benchmark = benchmark
        self._hw_provider = hw_provider
        self._model_resolver = model_resolver
        self._catalog = catalog_entries if catalog_entries is not None else load_catalog()
        self._smoke_probe = smoke_probe
        self._on_event = on_event

    async def _emit(self, event: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        res = self._on_event(event)
        if res is not None:
            await res

    def _resolve_spec_and_quant(self, engine_id: str | None = None) -> tuple[ModelCatalogEntry, str]:
        cfg = self.config_manager.config
        model_id = cfg.active_model_id
        local_rec = self._model_resolver(model_id) if (model_id and self._model_resolver) else None

        if model_id:
            for item in self._catalog:
                if item.id == model_id or (local_rec and local_rec.repo_id and local_rec.repo_id in (item.hf_repo, item.ms_repo)):
                    quant = local_rec.quant if local_rec and local_rec.quant != "UNKNOWN" else (
                        item.quants[0].quant if item.quants else "Q4_K_M"
                    )
                    return item, quant

        if local_rec:
            return _default_fallback_spec(model_id, local_rec), (
                local_rec.quant if local_rec.quant != "UNKNOWN" else "Q4_K_M"
            )
        if engine_id and self._catalog:
            for item in self._catalog:
                if engine_id in item.recommended_engines:
                    return item, (item.quants[0].quant if item.quants else "Q4_K_M")
        if self._catalog:
            first = self._catalog[0]
            return first, (first.quants[0].quant if first.quants else "Q4_K_M")
        return _default_fallback_spec(model_id, None), "Q4_K_M"

    def evaluate_preview_fit(
        self,
        tuning: TuningParams,
        *,
        engine_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute solver memory breakdown and fit tier for ``tuning``."""
        hw = self._hw_provider()
        spec, quant = self._resolve_spec_and_quant(engine_id=engine_id)
        fit = self.solver.evaluate(
            hw, spec, quant, tuning_override=tuning, engine_id=engine_id
        )
        ctx_limits = self.solver.estimate_context_limits(
            hw, spec, quant, tuning=tuning, engine_id=engine_id
        )
        q_spec = self.solver._find_quant(spec, quant)
        total_weight_mib = max(256, int(q_spec.size_bytes / (1024 * 1024)))
        if tuning.gpu_layers == 0 or hw.vram_total_mib <= 0:
            weights_mib = 0
        elif spec.is_moe and (
            (engine_id or "").lower() == "strata"
            or (
                fit.fit_tier == "yellow"
                and (tuning.moe_offload_rules or fit.recommended_tuning.moe_offload_rules)
            )
        ):
            weights_mib = max(1200, int(total_weight_mib * 0.22))
        else:
            weights_mib = min(total_weight_mib, fit.estimated_vram_mib)

        overhead_mib = 384 if hw.vram_total_mib > 0 and tuning.gpu_layers != 0 else 0
        kv_mib = max(0, fit.estimated_vram_mib - weights_mib - overhead_mib - tuning.vram_reserve_mib)
        headroom_mib = max(0, hw.vram_total_mib - fit.estimated_vram_mib)
        return {
            "fit_tier": fit.fit_tier,
            "estimated_vram_mib": fit.estimated_vram_mib,
            "total_vram_mib": hw.vram_total_mib,
            "estimated_ram_mib": fit.estimated_ram_mib,
            "total_ram_mib": hw.ram_total_mib,
            "weights_mib": weights_mib,
            "kv_cache_mib": kv_mib,
            "overhead_mib": overhead_mib,
            "headroom_mib": headroom_mib,
            "recommended_max_ctx": ctx_limits["recommended_max_ctx"],
            "engine_max_ctx": ctx_limits["engine_max_ctx"],
            "memory_basis": ctx_limits["memory_basis"],
            "notes": [fit.reason, *fit.warnings] if fit.reason else list(fit.warnings),
        }

    def propose_patch(
        self,
        patch: dict[str, Any],
        *,
        engine_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate ``patch`` against ``TuningFirewall``, compute diff, and preview ProfileSolver fit."""
        val = self.firewall.validate_patch(patch)
        if not val.valid:
            return {
                "valid": False,
                "errors": val.errors,
                "diff": {},
                "preview_fit": self.evaluate_preview_fit(
                    self.config_manager.config.tuning, engine_id=engine_id
                ),
            }

        current = self.config_manager.config.tuning
        candidate = self.firewall.apply_patch(current, val.sanitized_patch)
        cur_dict = current.model_dump(mode="json")
        cand_dict = candidate.model_dump(mode="json")
        diff: dict[str, dict[str, Any]] = {}
        for k, new_v in cand_dict.items():
            if cur_dict.get(k) != new_v:
                diff[k] = {"from": cur_dict.get(k), "to": new_v}

        return {
            "valid": True,
            "errors": [],
            "diff": diff,
            "sanitized_patch": val.sanitized_patch,
            "preview_fit": self.evaluate_preview_fit(candidate, engine_id=engine_id),
        }

    async def _run_smoke_check(self) -> dict[str, Any]:
        if self._smoke_probe is not None:
            return await self._smoke_probe()
        return await self.benchmark.run_smoke(base_url=self.lifecycle.engine_base_url)

    async def apply_patch(
        self,
        patch: dict[str, Any],
        *,
        actor: str = "user",
        run_smoke: bool = True,
    ) -> dict[str, Any]:
        """Transactionally validate, snapshot LKG, apply, hot-restart, smoke-check, and auto-rollback on failure."""
        val = self.firewall.validate_patch(patch)
        if not val.valid:
            return {
                "ok": False,
                "rolled_back": False,
                "error": "; ".join(val.errors),
                "errors": val.errors,
                "active_tuning": self.config_manager.config.tuning.model_dump(mode="json"),
            }

        before_tuning = self.config_manager.config.tuning.model_copy(deep=True)
        before_dict = before_tuning.model_dump(mode="json")

        # Snapshot LKG prior to mutation
        lkg = self.config_manager.save_lkg(label="pre-tuning", tuning=before_tuning)

        new_tuning = self.firewall.apply_patch(before_tuning, val.sanitized_patch)
        cfg = self.config_manager.config.model_copy(deep=True)
        cfg.tuning = new_tuning
        self.config_manager.save(cfg)

        has_active_runtime = bool(cfg.active_engine and cfg.active_model_id) and not cfg.lifecycle.game_mode_locked
        smoke_result: dict[str, Any] | None = None

        try:
            if has_active_runtime:
                await self.lifecycle.restart_with_config(actor=actor)
                if run_smoke:
                    smoke_result = await self._run_smoke_check()
                    if smoke_result.get("status") != "ok":
                        raise RuntimeError(
                            smoke_result.get("error") or "Smoke completion probe failed."
                        )
        except (GameModeLockedError, EngineNotConfiguredError) as exc:
            # Config saved safely while engine is locked/unconfigured
            self.store.record_tuning_history(
                actor=actor,
                action="apply",
                status="committed",
                patch=val.sanitized_patch,
                before=before_dict,
                after=new_tuning.model_dump(mode="json"),
                lkg_id=lkg["id"],
                error=str(exc),
            )
            self.store.record_audit(
                event="tuning.apply",
                action="apply_deferred",
                actor=actor,
                detail=f"Saved tuning while engine inactive: {exc}",
            )
            return {
                "ok": True,
                "rolled_back": False,
                "active_tuning": new_tuning.model_dump(mode="json"),
                "lkg_id": lkg["id"],
                "note": str(exc),
            }
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
            # Automatic rollback to LKG
            self.config_manager.rollback_to_lkg(lkg["id"])
            if has_active_runtime:
                try:
                    await self.lifecycle.restart_with_config(actor="auto-rollback")
                except Exception as rb_exc:  # noqa: BLE001
                    logging.getLogger(__name__).warning("Auto-rollback restart failed: %s", rb_exc)

            reverted_dict = self.config_manager.config.tuning.model_dump(mode="json")
            self.store.record_tuning_history(
                actor=actor,
                action="auto_rollback",
                status="rolled_back",
                patch=val.sanitized_patch,
                before=before_dict,
                after=reverted_dict,
                lkg_id=lkg["id"],
                error=err_msg,
            )
            self.store.record_audit(
                event="tuning.rollback",
                action="auto_rollback",
                actor=actor,
                outcome="rolled_back",
                detail=f"Auto-rolled back to LKG {lkg['id']} after failure: {err_msg}",
            )
            await self._emit(
                {
                    "type": "tuning_rollback",
                    "lkg_id": lkg["id"],
                    "error": err_msg,
                }
            )
            return {
                "ok": False,
                "rolled_back": True,
                "error": err_msg,
                "active_tuning": reverted_dict,
                "lkg_id": lkg["id"],
            }

        after_dict = new_tuning.model_dump(mode="json")
        self.store.record_tuning_history(
            actor=actor,
            action="apply",
            status="committed",
            patch=val.sanitized_patch,
            before=before_dict,
            after=after_dict,
            lkg_id=lkg["id"],
        )
        self.store.record_audit(
            event="tuning.apply",
            action="apply",
            actor=actor,
            detail=f"Applied keys {sorted(val.sanitized_patch.keys())}",
        )
        await self._emit({"type": "tuning_applied", "active_tuning": after_dict})
        return {
            "ok": True,
            "rolled_back": False,
            "active_tuning": after_dict,
            "lkg_id": lkg["id"],
            "benchmark": smoke_result,
        }

    async def rollback_lkg(
        self,
        *,
        actor: str = "user",
        entry_id: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly revert configuration to the latest or specified LKG snapshot."""
        before_dict = self.config_manager.config.tuning.model_dump(mode="json")
        self.config_manager.rollback_to_lkg(entry_id=entry_id)
        cfg = self.config_manager.config
        if cfg.active_engine and cfg.active_model_id and not cfg.lifecycle.game_mode_locked:
            try:
                await self.lifecycle.restart_with_config(actor=actor)
            except EngineNotConfiguredError:
                pass

        after_dict = self.config_manager.config.tuning.model_dump(mode="json")
        self.store.record_tuning_history(
            actor=actor,
            action="rollback",
            status="committed",
            patch={},
            before=before_dict,
            after=after_dict,
            lkg_id=entry_id,
        )
        self.store.record_audit(
            event="tuning.rollback",
            action="manual_rollback",
            actor=actor,
            detail=f"Rolled back to LKG {entry_id or 'latest'}",
        )
        await self._emit({"type": "tuning_rollback", "manual": True, "active_tuning": after_dict})
        return {
            "ok": True,
            "active_tuning": after_dict,
        }
