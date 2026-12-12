---
name: adrianserve-tuner
description: Safely diagnose, tune, benchmark, and manage local LLM inference on AdrianServe using its 9 atomic MCP tools with automatic LKG rollback and hardware-aware ProfileSolver checks.
---

# AdrianServe Tuner Skill

Use this skill when an AI agent is asked to optimize local LLM throughput, diagnose VRAM pressure or slow TTFT, select compatible models, or export a community tuning recipe on a host running AdrianServe.

## Standard Operating Procedure

1. **Inspect Hardware & Current State**
   - Call `get_hardware_profile` to check GPU vendor, total/free VRAM, system RAM, OS desktop session status, and recommended backend (`cuda`, `rocm`, `vulkan`, `sycl`, `cpu`).
   - Call `list_engines_and_models` and `get_active_config` to inspect active engine, loaded model, `agent_policy`, and current `tuning`.

2. **Model Selection & Download Requests**
   - Call `search_compatible_models` to find models with `fit_tier == "green"` (full GPU) or `"yellow"` (MoE hybrid CPU+GPU offload or partial layer offload).
   - If a model is missing locally, call `request_model_download`. Note that when `agent_policy.auto_download` is `false` (the default), the ticket enters `pending_approval` and the user must approve it in the AdrianServe console.

3. **Safe Tuning Workflow (Never Skip Dry-Run)**
   - Construct a bounded patch using only whitelisted keys (`ctx_size`, `gpu_layers`, `kv_cache_k`, `kv_cache_v`, `flash_attn`, `vram_reserve_mib`, `batch_size`, `ubatch_size`, `threads`, `parallel`, `moe_offload_rules`, `gpu_memory_utilization`, `tensor_parallel_size`, `speculative_draft_max`, `temperature_default`, `extra_safe_flags`).
   - Call `propose_tuning_patch` first. Verify `valid == true` and check `preview_fit.fit_tier` and `headroom_mib` (keep at least `512–768 MiB` VRAM reserve on desktop sessions).
   - Call `apply_and_benchmark` with `run_benchmark: true`.
   - If the engine crashes, OOMs, or fails its smoke completion probe, AdrianServe automatically rolls back to the pre-patch `LKG` snapshot. You may also call `rollback_lkg` manually if decode speed (`tg_tok_s`) regressed.

4. **Shareable Recipes**
   - Once a stable high-throughput configuration is verified, call `export_community_recipe` to produce a sanitized YAML recipe free of local file paths and credentials.
