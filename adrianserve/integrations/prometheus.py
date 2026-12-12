"""Prometheus text exposition formatter for AdrianServe /metrics."""

from __future__ import annotations

from typing import Any


def format_prometheus_metrics(
    *,
    usage_summary: dict[str, Any],
    gpu_metrics: dict[str, Any],
    lifecycle_state: dict[str, Any],
    active_readers: int = 0,
) -> str:
    """Render Prometheus text-format metrics (version 0.0.4)."""
    reqs = int(usage_summary.get("total_requests", 0) or 0)
    tokens = int(usage_summary.get("total_tokens", 0) or 0)
    prompt_tokens = int(usage_summary.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage_summary.get("completion_tokens", 0) or 0)
    avg_ttft = float(usage_summary.get("avg_ttft_ms", 0.0) or 0.0)
    avg_tps = float(usage_summary.get("avg_tps", 0.0) or 0.0)

    vram_used = int(gpu_metrics.get("vram_used_mib", 0) or 0)
    vram_total = int(gpu_metrics.get("vram_total_mib", 0) or 0)
    gpu_util = float(gpu_metrics.get("utilization_pct", 0.0) or 0.0)

    running = 1 if lifecycle_state.get("engine_state") == "running" else 0
    locked = 1 if lifecycle_state.get("game_mode_locked") else 0

    lines = [
        "# HELP adrianserve_requests_total Total inference requests recorded in the 24h window.",
        "# TYPE adrianserve_requests_total counter",
        f"adrianserve_requests_total {reqs}",
        "# HELP adrianserve_tokens_total Total tokens processed in the 24h window.",
        "# TYPE adrianserve_tokens_total counter",
        f'adrianserve_tokens_total{{kind="prompt"}} {prompt_tokens}',
        f'adrianserve_tokens_total{{kind="completion"}} {completion_tokens}',
        f'adrianserve_tokens_total{{kind="all"}} {tokens}',
        "# HELP adrianserve_ttft_ms_avg Average time-to-first-token in milliseconds.",
        "# TYPE adrianserve_ttft_ms_avg gauge",
        f"adrianserve_ttft_ms_avg {avg_ttft:.2f}",
        "# HELP adrianserve_tps_avg Average generation speed in tokens per second.",
        "# TYPE adrianserve_tps_avg gauge",
        f"adrianserve_tps_avg {avg_tps:.2f}",
        "# HELP adrianserve_vram_used_mib Current GPU VRAM used in MiB.",
        "# TYPE adrianserve_vram_used_mib gauge",
        f"adrianserve_vram_used_mib {vram_used}",
        "# HELP adrianserve_vram_total_mib Total GPU VRAM in MiB.",
        "# TYPE adrianserve_vram_total_mib gauge",
        f"adrianserve_vram_total_mib {vram_total}",
        "# HELP adrianserve_gpu_utilization_pct GPU compute utilization percentage.",
        "# TYPE adrianserve_gpu_utilization_pct gauge",
        f"adrianserve_gpu_utilization_pct {gpu_util:.1f}",
        "# HELP adrianserve_engine_running Whether the active inference engine is running (1/0).",
        "# TYPE adrianserve_engine_running gauge",
        f"adrianserve_engine_running {running}",
        "# HELP adrianserve_game_mode_locked Whether Game Mode Lock is active (1/0).",
        "# TYPE adrianserve_game_mode_locked gauge",
        f"adrianserve_game_mode_locked {locked}",
        "# HELP adrianserve_inflight_requests Active concurrent inference readers.",
        "# TYPE adrianserve_inflight_requests gauge",
        f"adrianserve_inflight_requests {int(active_readers)}",
    ]
    return "\n".join(lines) + "\n"
