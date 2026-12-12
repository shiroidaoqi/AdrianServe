"""AdrianServe command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
import threading
import webbrowser
from collections.abc import Mapping
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web

from adrianserve import __version__
from adrianserve.catalog.recipes import RecipeManager
from adrianserve.catalog.solver import ProfileSolver, load_catalog
from adrianserve.config.manager import (
    ConfigManager,
    SecurityConfigError,
    hash_password,
    is_loopback_host,
)
from adrianserve.desktop.tray import run_tray
from adrianserve.engines.installer import EngineInstaller
from adrianserve.engines.registry import EngineRegistry
from adrianserve.hardware.prober import HardwareProber
from adrianserve.models.downloader import ModelDownloadManager
from adrianserve.models.inspector import RepoInspector
from adrianserve.models.scanner import LocalWeightScanner
from adrianserve.models.sources import SourceRouter
from adrianserve.proxy.server import AppRuntime, create_app


def default_data_dir() -> Path:
    """Return the platform-appropriate default AdrianServe state directory."""
    env_dir = os.environ.get("ADRIANSERVE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if sys.platform == "win32":
        local_app = Path.home() / "AppData" / "Local" / "AdrianServe"
        return local_app
    return Path.home() / ".local" / "share" / "adrianserve"


def _build_headless_runtime(data_dir: Path) -> AppRuntime:
    return AppRuntime(data_dir=data_dir, start_background_tasks=False)


def _prepare_up_config(
    data_dir: Path,
    *,
    host: str | None = None,
    port: int | None = None,
    password: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[ConfigManager, str | None]:
    """Load/update startup server config and bootstrap password auth when configured or needed."""
    environ = env if env is not None else os.environ
    cm = ConfigManager(data_dir)
    cfg = cm.config.model_copy(deep=True)
    if host:
        cfg.server.host = host
    if port:
        cfg.server.port = int(port)

    generated_password: str | None = None
    if not cfg.auth.password_hash:
        explicit_pw = (password or environ.get("ADRIANSERVE_PASSWORD") or "").strip()
        if explicit_pw:
            cfg.auth.mode = "password"
            cfg.auth.password_hash = hash_password(explicit_pw)
        elif not is_loopback_host(cfg.server.host) and environ.get(
            "ADRIANSERVE_AUTO_PASSWORD", ""
        ).strip().lower() in {"1", "true", "yes"}:
            generated_password = secrets.token_urlsafe(12)
            cfg.auth.mode = "password"
            cfg.auth.password_hash = hash_password(generated_password)

    cm.save(cfg)
    return cm, generated_password


def _cmd_up(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser().resolve()
    try:
        cm, generated_password = _prepare_up_config(
            data_dir,
            host=args.host,
            port=args.port,
            password=getattr(args, "password", None),
        )
    except (SecurityConfigError, ValueError) as exc:
        print(f"Security policy error: {exc}", file=sys.stderr)
        return 2

    if generated_password:
        print(
            f"[AdrianServe] Generated initial console password: {generated_password}",
            flush=True,
        )

    app = create_app(data_dir)
    host = cm.config.server.host
    port = cm.config.server.port
    display_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    console_url = f"http://{display_host}:{port}"
    print(f"AdrianServe v{__version__} listening on {console_url}")
    print(f"  Web Console: {console_url}")
    print(f"  OpenAI API:  {console_url}/v1")
    print("  MCP Server:  adrianserve mcp")
    print(f"  Data Dir:    {data_dir}", flush=True)
    if getattr(args, "open", False):
        timer = threading.Timer(1.2, lambda: webbrowser.open(console_url))
        timer.daemon = True
        timer.start()
    try:
        web.run_app(app, host=host, port=port, print=None)
    except OSError as exc:
        print(
            f"Failed to bind {host}:{port} ({exc}). Try a different port with --port {port + 1}.",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    profile = HardwareProber().probe_sync()
    if args.json:
        print(json.dumps(profile.model_dump(mode="json"), indent=2))
    else:
        print(f"OS/Arch:  {profile.os} ({profile.arch})")
        print(f"CPU:      {profile.cpu_name} ({profile.cpu_cores_physical}C/{profile.cpu_cores_logical}T)")
        print(f"SIMD:     {', '.join(profile.simd_flags) or 'none'}")
        print(f"RAM:      {profile.ram_available_mib} / {profile.ram_total_mib} MiB free")
        print(f"Backend:  {profile.recommended_backend}")
        if profile.gpus:
            for g in profile.gpus:
                print(f"GPU[{g.index}]:  {g.name} ({g.vendor}, {g.vram_free_mib}/{g.vram_total_mib} MiB)")
        else:
            print("GPU:      none detected (CPU fallback)")
    return 0


async def _cmd_engines(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser().resolve()
    cm = ConfigManager(data_dir)
    reg = EngineRegistry(custom_engines=cm.config.custom_engines)
    hw = HardwareProber().probe_sync()
    engines_dir = Path(cm.config.storage.engines_dir or (data_dir / "engines"))

    if args.action == "list":
        status = reg.list_status(hw, engines_dir, active_engine=cm.config.active_engine)
        print(json.dumps(status, indent=2))
        return 0
    if args.action == "install":
        adapter = reg.get(args.engine_id)
        artifact = adapter.resolve_release(hw, mirror_region=cm.config.mirror.region)
        installer = EngineInstaller(
            engines_dir,
            proxy_url=cm.config.mirror.proxy_url,
            mirror_region=cm.config.mirror.region,
        )
        installed_path = await installer.install(adapter, artifact)
        print(f"Installed {args.engine_id} -> {installed_path}")
        return 0
    if args.action == "activate":
        rt = _build_headless_runtime(data_dir)
        try:
            model = rt.resolve_model_record(args.model or "")
            if model is None:
                print(f"Model {args.model!r} not found in local registry.", file=sys.stderr)
                return 1
            res = await rt.lifecycle.activate(engine_id=args.engine_id, model=model)
            print(json.dumps(res, indent=2))
            return 0
        finally:
            rt.store.close()
    return 1


async def _cmd_models(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser().resolve()
    cm = ConfigManager(data_dir)
    hw = HardwareProber().probe_sync()
    scanner = LocalWeightScanner(data_dir / "models_registry.json")
    solver = ProfileSolver()

    if args.action == "list":
        catalog = load_catalog()
        local = scanner.load_registry()
        out = {
            "local": [m.model_dump(mode="json") for m in local],
            "catalog": [
                {
                    "id": e.id,
                    "name": e.name,
                    "fit_tier": solver.evaluate(
                        hw, e, e.quants[0].quant if e.quants else "Q4_K_M"
                    ).fit_tier,
                }
                for e in catalog
            ],
        }
        print(json.dumps(out, indent=2))
        return 0
    if args.action == "scan":
        dirs = args.dirs or [cm.config.storage.models_dir]
        found, added = scanner.scan(dirs, include_known_caches=bool(args.include_caches))
        print(json.dumps({"found": len(found), "added": added, "models": [m.id for m in found]}, indent=2))
        return 0
    if args.action == "inspect":
        router = SourceRouter(cm.config.mirror, hf_token=cm.get_secret("hf_token"))
        insp = RepoInspector(router=router, solver=solver)
        res = await insp.inspect(args.source, args.repo_id, hw)
        print(json.dumps(res.model_dump(mode="json"), indent=2))
        return 0
    if args.action == "pull":
        router = SourceRouter(cm.config.mirror, hf_token=cm.get_secret("hf_token"))
        insp = RepoInspector(router=router, solver=solver)
        dl = ModelDownloadManager(
            models_dir=cm.config.storage.models_dir,
            state_path=data_dir / "downloads_state.json",
            router=router,
            scanner=scanner,
            agent_policy=cm.config.agent_policy,
        )
        repo = await insp.inspect(args.source, args.repo_id, hw)
        variant = next((v for v in repo.variants if v.name == args.variant), None)
        if variant is None:
            print(f"Variant {args.variant!r} not found in {args.repo_id}.", file=sys.stderr)
            return 1
        ticket = dl.create_ticket(
            source=repo.source,  # type: ignore[arg-type]
            repo_id=repo.repo_id,
            variant_name=variant.name,
            files=[f.model_dump() for f in variant.files],
            fmt=variant.format,
            requested_by="user",
            total_bytes=variant.total_bytes,
        )
        done = await dl.execute_download(ticket.id)
        print(json.dumps(done.model_dump(mode="json"), indent=2))
        return 0
    return 1


async def _cmd_tune(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser().resolve()
    rt = _build_headless_runtime(data_dir)
    try:
        if args.action == "propose":
            patch = json.loads(args.patch)
            print(json.dumps(rt.tuning_service.propose_patch(patch), indent=2))
            return 0
        if args.action == "apply":
            patch = json.loads(args.patch)
            res = await rt.tuning_service.apply_patch(
                patch, actor="cli", run_smoke=not args.no_smoke
            )
            print(json.dumps(res, indent=2))
            return 0 if res.get("ok") else 1
        if args.action == "rollback":
            res = await rt.tuning_service.rollback_lkg(actor="cli", entry_id=args.entry_id)
            print(json.dumps(res, indent=2))
            return 0
        if args.action == "auto":
            res = await rt.auto_tuner.run(actor="cli")
            print(json.dumps(res, indent=2))
            return 0 if res.get("ok") else 1
        return 1
    finally:
        rt.store.close()


async def _cmd_bench(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser().resolve()
    rt = _build_headless_runtime(data_dir)
    try:
        res = await rt.benchmark.run(
            prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens,
            base_url=args.url,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "ok" else 1
    finally:
        rt.store.close()


async def _forward_mcp_stdio(base_url: str, token: str | None = None) -> int:
    """Forward stdio JSON-RPC lines to a running AdrianServe /mcp HTTP endpoint."""
    endpoint = f"{base_url.rstrip('/')}/mcp"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    in_stream = getattr(sys.stdin, "buffer", sys.stdin)
    async with ClientSession(timeout=ClientTimeout(total=120)) as session:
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
                sys.stdout.write(
                    json.dumps(
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                    )
                    + "\n"
                )
                sys.stdout.flush()
                continue
            async with session.post(endpoint, json=msg, headers=headers) as resp:
                if resp.status == 202:
                    continue
                body_text = await resp.text()
                if body_text.strip():
                    sys.stdout.write(body_text.strip() + "\n")
                    sys.stdout.flush()
    return 0


async def _cmd_mcp(args: argparse.Namespace) -> int:
    remote_url = os.environ.get("ADRIANSERVE_URL", "").strip()
    if remote_url:
        token = os.environ.get("ADRIANSERVE_TOKEN", "").strip() or None
        return await _forward_mcp_stdio(remote_url, token=token)
    data_dir = Path(args.data_dir).expanduser().resolve()
    rt = _build_headless_runtime(data_dir)
    try:
        await rt.mcp_server.serve_stdio()
        return 0
    finally:
        rt.store.close()


def _cmd_recipe(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser().resolve()
    cm = ConfigManager(data_dir)
    hw = HardwareProber().probe_sync()
    rm = RecipeManager()
    if args.action == "list":
        ranked = rm.rank_for_hardware(hw)
        print(json.dumps(ranked, indent=2))
        return 0
    if args.action == "export":
        cfg = cm.config
        catalog = load_catalog()
        spec = next((c for c in catalog if c.id == cfg.active_model_id), catalog[0])
        quant = spec.quants[0].quant if spec.quants else "Q4_K_M"
        _, yaml_text = rm.sanitize_export(
            title=args.title,
            hw=hw,
            model_id=cfg.active_model_id or spec.id,
            repo_id=spec.hf_repo or spec.ms_repo or spec.id,
            quant=quant,
            engine_id=cfg.active_engine or "llama.cpp",
            tuning=cfg.tuning.model_dump(mode="json"),
            contributor=args.contributor or "community",
        )
        print(yaml_text)
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adrianserve",
        description="AdrianServe local LLM inference control plane CLI",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--data-dir",
        default=str(default_data_dir()),
        help="State directory for config.json, models, engines, and adrianserve.db",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # up
    p_up = sub.add_parser("up", help="Start AdrianServe proxy and Liquid Glass web console")
    p_up.add_argument("--host", help="Bind host (e.g. 127.0.0.1 or 0.0.0.0)")
    p_up.add_argument("--port", type=int, help="Listen port (default 8088)")
    p_up.add_argument("--data-dir", default=argparse.SUPPRESS, help="State directory")
    p_up.add_argument(
        "--password",
        default=None,
        help="Initial password when enabling password auth or binding non-loopback",
    )
    p_up.add_argument(
        "--open",
        action="store_true",
        help="Open the Liquid Glass web console in your default browser",
    )

    # probe
    p_probe = sub.add_parser("probe", help="Probe host GPUs, VRAM, CPU SIMD, RAM, and backend")
    p_probe.add_argument("--json", action="store_true", help="Output JSON")

    # engines
    p_eng = sub.add_parser("engines", help="List, install, or activate inference engines")
    p_eng.add_argument("action", choices=["list", "install", "activate"])
    p_eng.add_argument("engine_id", nargs="?", default="llama.cpp")
    p_eng.add_argument("--model", help="Model ID for activate")

    # models
    p_mod = sub.add_parser("models", help="List, scan, inspect, or pull models")
    mod_sub = p_mod.add_subparsers(dest="action", required=True)
    mod_sub.add_parser("list", help="List locally registered and catalog models")

    p_mod_scan = mod_sub.add_parser("scan", help="Scan local directories for model weights")
    p_mod_scan.add_argument("dirs", nargs="*", help="Directories to scan")
    p_mod_scan.add_argument("--include-caches", action="store_true")

    p_mod_inspect = mod_sub.add_parser("inspect", help="Inspect remote Hugging Face / ModelScope repo")
    p_mod_inspect.add_argument("repo_id", help="Repository ID (e.g. Qwen/Qwen3-8B-GGUF)")
    p_mod_inspect.add_argument(
        "--source", default="hf", choices=["hf", "huggingface", "hf-mirror", "modelscope"]
    )

    p_mod_pull = mod_sub.add_parser("pull", help="Download a model variant")
    p_mod_pull.add_argument("repo_id", help="Repository ID (e.g. Qwen/Qwen3-8B-GGUF)")
    p_mod_pull.add_argument(
        "--source", default="hf", choices=["hf", "huggingface", "hf-mirror", "modelscope"]
    )
    p_mod_pull.add_argument("--variant", required=True, help="Variant filename or quant for pull")

    # tune
    p_tune = sub.add_parser("tune", help="Propose, apply, rollback, or auto-tune parameters")
    p_tune.add_argument("action", choices=["propose", "apply", "rollback", "auto"])
    p_tune.add_argument("patch", nargs="?", default="{}", help="JSON tuning patch")
    p_tune.add_argument("--no-smoke", action="store_true")
    p_tune.add_argument("--entry-id", help="Specific LKG snapshot ID for rollback")

    # bench
    p_bench = sub.add_parser("bench", help="Run standardized streaming inference benchmark")
    p_bench.add_argument("--prompt-tokens", type=int, default=512)
    p_bench.add_argument("--max-tokens", type=int, default=128)
    p_bench.add_argument("--url", help="Target OpenAI base URL")

    # mcp
    sub.add_parser("mcp", help="Run JSON-RPC 2.0 MCP server on stdin/stdout")

    # recipe
    p_rec = sub.add_parser("recipe", help="List ranked community recipes or export sanitized YAML")
    p_rec.add_argument("action", choices=["list", "export"])
    p_rec.add_argument("--title", default="Custom Recipe")
    p_rec.add_argument("--contributor", default="community")

    # tray
    p_tray = sub.add_parser("tray", help="Launch optional zero-VRAM system tray companion")
    p_tray.add_argument("--url", default="http://127.0.0.1:8088")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "up":
        return _cmd_up(args)
    if args.command == "probe":
        return _cmd_probe(args)
    if args.command == "engines":
        return asyncio.run(_cmd_engines(args))
    if args.command == "models":
        return asyncio.run(_cmd_models(args))
    if args.command == "tune":
        return asyncio.run(_cmd_tune(args))
    if args.command == "bench":
        return asyncio.run(_cmd_bench(args))
    if args.command == "mcp":
        return asyncio.run(_cmd_mcp(args))
    if args.command == "recipe":
        return _cmd_recipe(args)
    if args.command == "tray":
        return run_tray(args.url)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
