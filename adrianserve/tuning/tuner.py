"""Deterministic bounded stepped AutoTuner with safe VRAM headroom guard."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from adrianserve.tuning.benchmark import BenchmarkRunner
from adrianserve.tuning.service import TuningService

EventEmitter = Callable[[dict[str, Any]], Awaitable[None] | None]


class AutoTuner:
    """Evaluates 3-5 safe candidate tuning patches around ProfileSolver baseline and commits the fastest stable one."""

    def __init__(
        self,
        *,
        tuning_service: TuningService,
        benchmark: BenchmarkRunner,
        on_event: EventEmitter | None = None,
    ) -> None:
        self.tuning_service = tuning_service
        self.benchmark = benchmark
        self._on_event = on_event

    async def _emit(self, payload: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        res = self._on_event(payload)
        if res is not None:
            await res

    def generate_candidates(self, *, max_trials: int = 5) -> list[dict[str, Any]]:
        """Generate 3-5 firewall-valid, VRAM-safe candidate patches around ProfileSolver baseline."""
        hw = self.tuning_service._hw_provider()
        spec, quant = self.tuning_service._resolve_spec_and_quant()
        fit = self.tuning_service.solver.evaluate(hw, spec, quant)
        base = fit.recommended_tuning
        base_dict = base.model_dump(mode="json")

        raw_candidates: list[dict[str, Any]] = [
            # 1. Solver baseline
            {
                "ctx_size": base.ctx_size,
                "gpu_layers": base.gpu_layers,
                "kv_cache_k": base.kv_cache_k,
                "kv_cache_v": base.kv_cache_v,
                "flash_attn": base.flash_attn,
                "batch_size": base.batch_size,
                "ubatch_size": base.ubatch_size,
                "threads": base.threads,
            },
            # 2. Larger batch/ubatch for prompt & decode throughput
            {
                **base_dict,
                "batch_size": min(4096, max(1024, base.batch_size * 2)),
                "ubatch_size": min(1024, max(512, base.ubatch_size)),
                "flash_attn": hw.vram_total_mib > 0,
            },
            # 3. Tighter q8_0 KV + balanced threads
            {
                **base_dict,
                "kv_cache_k": "q8_0",
                "kv_cache_v": "q8_0",
                "batch_size": 1024,
                "ubatch_size": 256,
                "threads": max(2, min(16, hw.cpu_cores_physical)),
            },
            # 4. Compact q4_0 KV for extra VRAM headroom
            {
                **base_dict,
                "kv_cache_k": "q4_0",
                "kv_cache_v": "q4_0",
                "batch_size": 1024,
                "ubatch_size": 512,
                "flash_attn": hw.vram_total_mib > 0,
            },
            # 5. Conservative context + high batch fallback
            {
                **base_dict,
                "ctx_size": min(base.ctx_size, 8192),
                "kv_cache_k": "q8_0",
                "kv_cache_v": "q8_0",
                "batch_size": 2048,
                "ubatch_size": 512,
            },
        ]

        safe_candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        limit = max(3, min(5, int(max_trials)))

        for cand in raw_candidates:
            proposal = self.tuning_service.propose_patch(cand)
            if not proposal.get("valid"):
                continue
            fit_info = proposal.get("preview_fit") or {}
            # Skip candidates that breach VRAM/RAM budget
            if fit_info.get("fit_tier") == "red":
                continue
            sanitized = proposal.get("sanitized_patch", cand)
            sig = str(sorted(sanitized.items()))
            if sig in seen:
                continue
            seen.add(sig)
            safe_candidates.append(sanitized)
            if len(safe_candidates) >= limit:
                break

        if not safe_candidates:
            safe_candidates.append(base_dict)
        return safe_candidates

    async def run(
        self,
        *,
        actor: str = "auto_tuner",
        prompt_tokens: int = 256,
        max_tokens: int = 64,
    ) -> dict[str, Any]:
        """Run bounded optimization trials and commit the highest-throughput stable configuration."""
        cfg = self.tuning_service.config_manager.config
        max_trials = min(5, max(3, cfg.agent_policy.max_auto_tune_trials))
        candidates = self.generate_candidates(max_trials=max_trials)

        # Save initial LKG anchor so any overall failure reverts cleanly
        initial_lkg = self.tuning_service.config_manager.save_lkg(
            label="pre-autotune", tuning=cfg.tuning
        )

        results: list[dict[str, Any]] = []
        best_patch: dict[str, Any] | None = None
        best_bench: dict[str, Any] | None = None

        await self._emit(
            {
                "type": "auto_tune_start",
                "total_trials": len(candidates),
                "lkg_id": initial_lkg["id"],
            }
        )

        for idx, cand in enumerate(candidates, start=1):
            apply_res = await self.tuning_service.apply_patch(
                cand, actor=actor, run_smoke=False
            )
            if not apply_res.get("ok"):
                trial_info = {
                    "trial": idx,
                    "patch": cand,
                    "ok": False,
                    "error": apply_res.get("error"),
                }
                results.append(trial_info)
                await self._emit({"type": "auto_tune_progress", "total_trials": len(candidates), **trial_info})
                continue

            bench = await self.benchmark.run(
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                base_url=self.tuning_service.lifecycle.engine_base_url,
            )
            ok = bench.get("status") == "ok"
            trial_info = {
                "trial": idx,
                "patch": cand,
                "ok": ok,
                "benchmark": bench,
            }
            results.append(trial_info)
            await self._emit({"type": "auto_tune_progress", "total_trials": len(candidates), **trial_info})

            if ok:
                if best_bench is None:
                    best_patch = cand
                    best_bench = bench
                else:
                    cur_tps = float(bench.get("tg_tok_s", 0.0))
                    best_tps = float(best_bench.get("tg_tok_s", 0.0))
                    cur_ttft = float(bench.get("ttft_ms", 1e9))
                    best_ttft = float(best_bench.get("ttft_ms", 1e9))
                    if cur_tps > best_tps or (cur_tps == best_tps and cur_ttft < best_ttft):
                        best_patch = cand
                        best_bench = bench

        if best_patch is not None and best_bench is not None:
            commit_res = await self.tuning_service.apply_patch(
                best_patch, actor=actor, run_smoke=True
            )
            if commit_res.get("ok"):
                self.tuning_service.config_manager.save_lkg(
                    label="auto-tuned",
                    tuning=self.tuning_service.config_manager.config.tuning,
                    metrics=best_bench,
                )
                self.tuning_service.store.record_audit(
                    event="tuning.auto",
                    action="commit",
                    actor=actor,
                    detail=f"Committed best of {len(candidates)} trials ({best_bench.get('tg_tok_s')} tok/s).",
                )
                await self._emit(
                    {
                        "type": "auto_tune_complete",
                        "committed": True,
                        "trials": len(candidates),
                        "best_patch": best_patch,
                        "best_benchmark": best_bench,
                    }
                )
                return {
                    "ok": True,
                    "trials": len(candidates),
                    "committed": True,
                    "best_patch": best_patch,
                    "best_benchmark": best_bench,
                    "results": results,
                }

        # Cleanly revert to initial LKG if no candidate was stable
        await self.tuning_service.rollback_lkg(actor=actor, entry_id=initial_lkg["id"])
        self.tuning_service.store.record_audit(
            event="tuning.auto",
            action="revert",
            actor=actor,
            outcome="rolled_back",
            detail="Auto-tuner found no stable improvement; reverted to pre-autotune LKG.",
        )
        await self._emit(
            {
                "type": "auto_tune_complete",
                "committed": False,
                "trials": len(candidates),
                "reverted_to": initial_lkg["id"],
            }
        )
        return {
            "ok": False,
            "trials": len(candidates),
            "committed": False,
            "best_patch": None,
            "best_benchmark": None,
            "results": results,
        }
