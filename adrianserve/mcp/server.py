"""Zero-bloat JSON-RPC 2.0 MCP Server (stdio & HTTP/SSE) exposing 9 atomic AdrianServe tools."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from adrianserve.catalog.recipes import RecipeManager
from adrianserve.catalog.solver import ModelCatalogEntry, ProfileSolver, load_catalog
from adrianserve.config.manager import ConfigManager
from adrianserve.hardware.prober import HardwareProfile
from adrianserve.models.downloader import ModelDownloadManager, QuotaExceededError
from adrianserve.models.scanner import LocalWeightScanner
from adrianserve.proxy.lifecycle import EngineLifecycleManager
from adrianserve.proxy.store import StateStore
from adrianserve.tuning.benchmark import BenchmarkRunner
from adrianserve.tuning.service import TuningService

MCP_PROTOCOL_VERSION = "2024-11-05"


def _tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "name": "get_hardware_profile",
            "description": "Detect host GPUs, VRAM, system RAM, CPU SIMD flags, and recommended inference backend.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "list_engines_and_models",
            "description": "List installed/supported inference engines, locally scanned models, and catalog compatibility.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "get_active_config",
            "description": "Return the active AdrianServe configuration with all secrets and password hashes redacted.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "propose_tuning_patch",
            "description": "Dry-run validate a tuning patch against TuningFirewall and preview ProfileSolver VRAM fit.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "object",
                        "description": "Whitelisted tuning parameters (ctx_size, gpu_layers, kv_cache_k, kv_cache_v, flash_attn, batch_size, ubatch_size, threads, parallel, etc.).",
                    }
                },
                "required": ["patch"],
            },
        },
        {
            "name": "apply_and_benchmark",
            "description": "Transactionally apply a validated tuning patch with LKG snapshot, optional benchmark, and automatic LKG rollback on failure.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "patch": {"type": "object"},
                    "run_benchmark": {"type": "boolean", "default": True},
                    "prompt_tokens": {"type": "integer", "default": 256, "minimum": 16, "maximum": 8192},
                    "max_tokens": {"type": "integer", "default": 64, "minimum": 8, "maximum": 2048},
                },
                "required": ["patch"],
            },
        },
        {
            "name": "rollback_lkg",
            "description": "Revert active tuning/engine/model to the Last Known Good (LKG) snapshot.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entry_id": {"type": "string", "description": "Optional specific LKG history snapshot ID."}
                },
            },
        },
        {
            "name": "export_community_recipe",
            "description": "Export a sanitized, path-free, secret-free community YAML tuning recipe for the active setup.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "contributor": {"type": "string", "default": "community"},
                    "notes": {"type": "string", "default": ""},
                },
                "required": ["title"],
            },
        },
        {
            "name": "search_compatible_models",
            "description": "Search curated models ranked by hardware fit tier (green/yellow/red) and optional tag or query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "default": ""},
                    "tag": {"type": "string", "default": ""},
                    "fit_tier": {"type": "string", "enum": ["green", "yellow", "red"]},
                },
            },
        },
        {
            "name": "request_model_download",
            "description": "Create an agent-requested DownloadTicket. Requires explicit user approval unless agent_policy.auto_download=True and within download_quota_gb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "enum": ["huggingface", "hf-mirror", "modelscope"], "default": "huggingface"},
                    "repo_id": {"type": "string"},
                    "variant_name": {"type": "string"},
                    "model_id": {"type": "string"},
                    "files": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Optional list of {path, size_bytes, sha256} objects.",
                    },
                    "total_bytes": {"type": "integer", "minimum": 0},
                    "reason": {"type": "string"},
                },
                "required": ["repo_id", "variant_name"],
            },
        },
    ]


class McpServer:
    """Standard JSON-RPC 2.0 MCP Server exposing AdrianServe's 9 atomic control tools."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        hw_provider: Callable[[], HardwareProfile],
        registry: Any,
        scanner: LocalWeightScanner,
        downloader: ModelDownloadManager,
        solver: ProfileSolver,
        recipe_manager: RecipeManager,
        tuning_service: TuningService,
        benchmark: BenchmarkRunner,
        lifecycle: EngineLifecycleManager,
        store: StateStore,
        catalog_entries: list[ModelCatalogEntry] | None = None,
        start_background_downloads: bool = False,
    ) -> None:
        self.config_manager = config_manager
        self._hw_provider = hw_provider
        self.registry = registry
        self.scanner = scanner
        self.downloader = downloader
        self.solver = solver
        self.recipe_manager = recipe_manager
        self.tuning_service = tuning_service
        self.benchmark = benchmark
        self.lifecycle = lifecycle
        self.store = store
        self._catalog = catalog_entries if catalog_entries is not None else load_catalog()
        self._start_background_downloads = start_background_downloads

    def list_tools(self) -> list[dict[str, Any]]:
        return _tool_schemas()

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "get_hardware_profile":
            return self._hw_provider().model_dump(mode="json")

        if name == "list_engines_and_models":
            hw = self._hw_provider()
            cfg = self.config_manager.config
            engines_dir = Path(cfg.storage.engines_dir or (self.config_manager.data_dir / "engines"))
            eng_status = self.registry.list_status(
                hw,
                engines_dir,
                active_engine=cfg.active_engine,
                running=self.lifecycle.is_running,
            )
            local_models = [m.model_dump(mode="json") for m in self.scanner.load_registry()]
            return {
                "engines": eng_status["engines"],
                "recommended_engine": eng_status["recommended_engine"],
                "local_models": local_models,
                "active_engine": cfg.active_engine,
                "active_model_id": cfg.active_model_id,
            }

        if name == "get_active_config":
            return self.config_manager.redact_config()

        if name == "propose_tuning_patch":
            patch = args.get("patch")
            if not isinstance(patch, dict):
                raise ValueError("Argument 'patch' must be a JSON object.")
            return self.tuning_service.propose_patch(patch)

        if name == "apply_and_benchmark":
            if not self.config_manager.config.agent_policy.tuning_enabled:
                raise PermissionError("Agent tuning is disabled by agent_policy.tuning_enabled=False.")
            patch = args.get("patch")
            if not isinstance(patch, dict):
                raise ValueError("Argument 'patch' must be a JSON object.")
            apply_res = await self.tuning_service.apply_patch(
                patch, actor="mcp_agent", run_smoke=True
            )
            if not apply_res.get("ok"):
                return apply_res
            run_bench = bool(args.get("run_benchmark", True))
            if run_bench:
                bench = await self.benchmark.run(
                    prompt_tokens=int(args.get("prompt_tokens", 256)),
                    max_tokens=int(args.get("max_tokens", 64)),
                    base_url=self.lifecycle.engine_base_url,
                )
                apply_res["benchmark"] = bench
            return apply_res

        if name == "rollback_lkg":
            entry_id = args.get("entry_id")
            return await self.tuning_service.rollback_lkg(
                actor="mcp_agent",
                entry_id=str(entry_id) if entry_id else None,
            )

        if name == "export_community_recipe":
            title = str(args.get("title") or "").strip()
            if not title:
                raise ValueError("Argument 'title' is required.")
            contributor = str(args.get("contributor") or "community")
            notes = str(args.get("notes") or "")
            hw = self._hw_provider()
            cfg = self.config_manager.config
            spec, quant = self.tuning_service._resolve_spec_and_quant()
            repo_id = spec.hf_repo or spec.ms_repo or spec.id
            recipe_obj, yaml_text = self.recipe_manager.sanitize_export(
                title=title,
                hw=hw,
                model_id=cfg.active_model_id or spec.id,
                repo_id=repo_id,
                quant=quant,
                engine_id=cfg.active_engine or "llama.cpp",
                tuning=cfg.tuning.model_dump(mode="json"),
                contributor=contributor,
                notes=notes,
            )
            return {"ok": True, "recipe": recipe_obj, "yaml": yaml_text}

        if name == "search_compatible_models":
            hw = self._hw_provider()
            query = str(args.get("query") or "").strip().lower()
            tag = str(args.get("tag") or "").strip().lower()
            tier_filter = args.get("fit_tier")
            matches: list[dict[str, Any]] = []
            for entry in self._catalog:
                if query and query not in entry.name.lower() and query not in entry.id.lower() and query not in entry.description.lower():
                    continue
                if tag and tag not in [t.lower() for t in entry.tags]:
                    continue
                q = entry.quants[0].quant if entry.quants else "Q4_K_M"
                fit = self.solver.evaluate(hw, entry, q)
                if tier_filter and fit.fit_tier != tier_filter:
                    continue
                matches.append(
                    {
                        "id": entry.id,
                        "name": entry.name,
                        "hf_repo": entry.hf_repo,
                        "ms_repo": entry.ms_repo,
                        "quant": q,
                        "fit_tier": fit.fit_tier,
                        "estimated_vram_mib": fit.estimated_vram_mib,
                        "estimated_tok_s_range": fit.estimated_tok_s_range,
                        "license_spdx": entry.license_spdx,
                        "tags": entry.tags,
                    }
                )
            tier_rank = {"green": 0, "yellow": 1, "red": 2}
            matches.sort(key=lambda m: (tier_rank.get(m["fit_tier"], 3), m["estimated_vram_mib"]))
            return {"models": matches}

        if name == "request_model_download":
            repo_id = str(args.get("repo_id") or "").strip()
            variant_name = str(args.get("variant_name") or "").strip()
            if not repo_id or not variant_name:
                raise ValueError("Both 'repo_id' and 'variant_name' are required.")
            source = str(args.get("source") or "huggingface")
            if source == "hf":
                source = "huggingface"
            elif source == "ms":
                source = "modelscope"
            files = args.get("files")
            if not isinstance(files, list) or not files:
                files = [{"path": variant_name, "size_bytes": int(args.get("total_bytes") or 0)}]
            total_bytes = args.get("total_bytes")
            # Keep downloader policy synced with latest config
            self.downloader.agent_policy = self.config_manager.config.agent_policy
            try:
                ticket = self.downloader.create_ticket(
                    source=source,  # type: ignore[arg-type]
                    repo_id=repo_id,
                    variant_name=variant_name,
                    files=files,
                    model_id=args.get("model_id"),
                    requested_by="agent",
                    reason=args.get("reason"),
                    total_bytes=int(total_bytes) if total_bytes is not None else None,
                )
            except QuotaExceededError as exc:
                self.store.record_audit(
                    event="mcp.download_request",
                    action="quota_denied",
                    actor="mcp_agent",
                    outcome="denied",
                    detail=str(exc),
                )
                return {"ok": False, "error": str(exc), "quota_exceeded": True}

            ticket_dict = ticket.model_dump(mode="json")
            self.store.upsert_download_ticket(ticket_dict)
            if ticket.status == "queued" and self._start_background_downloads:
                self.downloader.start_background(ticket.id)
            self.store.record_audit(
                event="mcp.download_request",
                action="create_ticket",
                actor="mcp_agent",
                detail=f"{repo_id}/{variant_name} status={ticket.status}",
            )
            return {
                "ok": True,
                "ticket": ticket_dict,
                "requires_approval": ticket.status == "pending_approval",
            }

        raise KeyError(f"Unknown MCP tool: {name!r}")

    async def handle_jsonrpc(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification."""
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "adrianserve", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments")
            try:
                result = await self.call_tool(tool_name, tool_args if isinstance(tool_args, dict) else {})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                        "structuredContent": result,
                        "isError": False,
                    },
                }
            except Exception as exc:  # noqa: BLE001
                err_payload = {"ok": False, "error": str(exc)}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload)}],
                        "structuredContent": err_payload,
                        "isError": True,
                    },
                }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    async def serve_stdio(
        self,
        *,
        input_stream: Any | None = None,
        output_stream: Any | None = None,
    ) -> None:
        """Run JSON-RPC 2.0 MCP loop over stdin/stdout (cross-platform, Windows-safe)."""
        in_stream = input_stream if input_stream is not None else getattr(sys.stdin, "buffer", sys.stdin)
        out_stream = output_stream if output_stream is not None else sys.stdout

        while True:
            raw_line = await asyncio.to_thread(in_stream.readline)
            if not raw_line:
                break
            line = (
                raw_line.decode("utf-8", errors="replace")
                if isinstance(raw_line, (bytes, bytearray))
                else str(raw_line)
            ).strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(resp) + "\n")
                out_stream.flush()
                continue

            resp = await self.handle_jsonrpc(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp) + "\n")
                out_stream.flush()
