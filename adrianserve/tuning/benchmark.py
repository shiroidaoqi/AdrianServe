"""Standardized OpenAI SSE streaming benchmark runner with SQLite persistence."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import aiohttp

from adrianserve.config.manager import ConfigManager
from adrianserve.hardware.telemetry import TelemetrySampler
from adrianserve.proxy.store import StateStore

StreamTransport = Callable[[str, dict[str, str], dict[str, Any]], AsyncIterator[bytes | str]]


def _build_synthetic_prompt(approx_tokens: int) -> str:
    """Construct a deterministic prompt of roughly ``approx_tokens`` tokens."""
    unit = "local inference performance benchmark token "
    repeats = max(4, approx_tokens // 6)
    return (
        "Summarize the following technical benchmark sequence concisely in bullet points:\n"
        + (unit * repeats)
    )


async def _default_http_stream_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> AsyncIterator[bytes]:
    timeout = aiohttp.ClientTimeout(total=120, sock_read=60)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.post(url, headers=headers, json=payload) as resp,
    ):
        resp.raise_for_status()
        async for raw_line in resp.content:
            yield raw_line


class BenchmarkRunner:
    """Measures TTFT, prompt processing tok/s, token generation tok/s, and peak VRAM."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        store: StateStore,
        telemetry: TelemetrySampler | None = None,
        transport: StreamTransport | None = None,
        target_base_url: str | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.store = store
        self.telemetry = telemetry
        self._transport = transport or _default_http_stream_transport
        self._target_base_url = target_base_url

    def _resolve_endpoint(self, base_url: str | None = None) -> str:
        if base_url:
            return base_url.rstrip("/")
        if self._target_base_url:
            return self._target_base_url.rstrip("/")
        cfg = self.config_manager.config
        return f"http://127.0.0.1:{cfg.server.engine_port}"

    async def run(
        self,
        *,
        model: str | None = None,
        engine: str | None = None,
        prompt_tokens: int = 512,
        max_tokens: int = 128,
        base_url: str | None = None,
        record_to_db: bool = True,
    ) -> dict[str, Any]:
        """Run an OpenAI ``/v1/chat/completions`` streaming probe and record metrics."""
        cfg = self.config_manager.config
        eff_model = model or cfg.active_model_id or "default"
        eff_engine = engine or cfg.active_engine or "llama.cpp"
        endpoint = f"{self._resolve_endpoint(base_url)}/v1/chat/completions"

        prompt_text = _build_synthetic_prompt(max(16, int(prompt_tokens)))
        payload: dict[str, Any] = {
            "model": eff_model,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": max(1, int(max_tokens)),
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "X-AdrianServe-Client": "adrianserve-benchmark",
        }

        vram_before = 0
        if self.telemetry is not None:
            latest = self.telemetry.latest()
            if latest is not None:
                vram_before = latest.gpu_used_mib

        t_start = time.perf_counter()
        t_first_token: float | None = None
        chunk_tokens = 0
        reported_prompt_tokens: int | None = None
        reported_completion_tokens: int | None = None
        engine_pp_tps: float | None = None
        engine_tg_tps: float | None = None
        peak_vram_mib = vram_before
        status = "ok"
        error_msg: str | None = None

        try:
            async for raw in self._transport(endpoint, headers, payload):
                line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                for subline in line.splitlines():
                    stripped = subline.strip()
                    if not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        text_part = delta.get("content") or delta.get("reasoning_content") or ""
                        if text_part:
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            chunk_tokens += 1

                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            reported_prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            reported_completion_tokens = int(usage["completion_tokens"])

                    timings = obj.get("timings")
                    if isinstance(timings, dict):
                        if timings.get("prompt_per_second"):
                            engine_pp_tps = float(timings["prompt_per_second"])
                        if timings.get("predicted_per_second"):
                            engine_tg_tps = float(timings["predicted_per_second"])

                if self.telemetry is not None:
                    cur = self.telemetry.latest()
                    if cur is not None and cur.gpu_used_mib > peak_vram_mib:
                        peak_vram_mib = cur.gpu_used_mib

            t_end = time.perf_counter()
            if t_first_token is None and chunk_tokens == 0 and reported_completion_tokens is None:
                status = "error"
                error_msg = "Stream ended without producing any completion tokens."
        except Exception as exc:  # noqa: BLE001
            t_end = time.perf_counter()
            status = "error"
            error_msg = str(exc)

        total_ms = max(1.0, (t_end - t_start) * 1000.0)
        ttft_ms = (
            max(0.5, (t_first_token - t_start) * 1000.0)
            if t_first_token is not None
            else total_ms
        )
        eff_prompt_tokens = reported_prompt_tokens if reported_prompt_tokens is not None else int(prompt_tokens)
        eff_comp_tokens = (
            reported_completion_tokens if reported_completion_tokens is not None else chunk_tokens
        )

        if engine_pp_tps is not None:
            pp_tok_s = engine_pp_tps
        elif status == "ok" and ttft_ms > 0:
            pp_tok_s = eff_prompt_tokens / (ttft_ms / 1000.0)
        else:
            pp_tok_s = 0.0

        gen_duration_s = max(0.001, (t_end - (t_first_token or t_start)))
        if engine_tg_tps is not None:
            tg_tok_s = engine_tg_tps
        elif status == "ok" and eff_comp_tokens > 0:
            tg_tok_s = eff_comp_tokens / gen_duration_s
        else:
            tg_tok_s = 0.0

        if peak_vram_mib == 0 and self.telemetry is not None:
            try:
                sample = await self.telemetry.sample_once()
                peak_vram_mib = sample.gpu_used_mib
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("Telemetry sample skipped: %s", exc)

        tuning_dump = cfg.tuning.model_dump(mode="json")
        if record_to_db:
            return self.store.record_benchmark(
                model=eff_model,
                engine=eff_engine,
                prompt_tokens=eff_prompt_tokens,
                max_tokens=int(max_tokens),
                ttft_ms=ttft_ms,
                pp_tok_s=pp_tok_s,
                tg_tok_s=tg_tok_s,
                total_ms=total_ms,
                peak_vram_mib=peak_vram_mib,
                status=status,
                tuning=tuning_dump,
                error=error_msg,
            )

        return {
            "model": eff_model,
            "engine": eff_engine,
            "prompt_tokens": eff_prompt_tokens,
            "max_tokens": int(max_tokens),
            "ttft_ms": round(ttft_ms, 2),
            "pp_tok_s": round(pp_tok_s, 2),
            "tg_tok_s": round(tg_tok_s, 2),
            "pp_tps": round(pp_tok_s, 2),
            "tg_tps": round(tg_tok_s, 2),
            "total_ms": round(total_ms, 2),
            "peak_vram_mib": peak_vram_mib,
            "status": status,
            "tuning": tuning_dump,
            "error": error_msg,
        }

    async def run_smoke(self, *, base_url: str | None = None) -> dict[str, Any]:
        """Run a lightweight 16-token smoke completion probe after a config change."""
        return await self.run(
            prompt_tokens=32,
            max_tokens=16,
            base_url=base_url,
            record_to_db=False,
        )
