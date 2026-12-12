# AGENTS.md — AI Agent Guide for AdrianServe

AdrianServe is an open-source, cross-platform local LLM inference control plane. AI agents (Claude Code, OpenCode, Cursor, Codex, etc.) should interact with AdrianServe **strictly through its MCP Server (`adrianserve mcp` or `POST /mcp`) or documented REST endpoints**, never by editing `config.json` directly or bypassing the `TuningFirewall`.

## MCP Connection

### stdio (Recommended for local IDE / CLI agents)
```json
{
  "mcpServers": {
    "adrianserve": {
      "command": "adrianserve",
      "args": ["mcp"]
    }
  }
}
```

### HTTP JSON-RPC (When AdrianServe proxy is running)
- Endpoint: `http://127.0.0.1:8088/mcp`

## Atomic MCP Tools (9 Tools)

1. `get_hardware_profile` — Inspect GPUs, VRAM, RAM, CPU SIMD flags, and recommended backend.
2. `list_engines_and_models` — List engine compatibility/install state and local registered models.
3. `get_active_config` — Read redacted active configuration (`secrets_status` booleans only; password hashes & API tokens are never exposed).
4. `propose_tuning_patch` — Dry-run validate a tuning patch against `schema/tuning_patch.schema.json` and preview `ProfileSolver` VRAM/RAM fit.
5. `apply_and_benchmark` — Transactionally snapshot Last Known Good (`LKG`), apply validated tuning, hot-restart under writer-priority RW-lock, run smoke & streaming benchmark, and **automatically roll back to LKG** on crash/OOM/smoke failure. Requires `agent_policy.tuning_enabled=true`.
6. `rollback_lkg` — Explicitly revert to the latest (or specified `entry_id`) LKG snapshot.
7. `export_community_recipe` — Export a sanitized, path-free, secret-free YAML recipe.
8. `search_compatible_models` — Search curated models ranked by hardware fit tier (`green`, `yellow`, `red`).
9. `request_model_download` — Submit a `DownloadTicket`. Enforces `agent_policy.auto_download` (creates `pending_approval` ticket for human UI approval when `false`) and `agent_policy.download_quota_gb`.

## Safety Invariants for Agents

- **Never bypass `TuningFirewall`**: Administrative keys (`host`, `port`, `password`, `hf_token`, etc.) and shell metacharacters (`;`, `|`, `&`, `` ` ``, `$`, `..`) are rejected.
- **Always propose before applying**: Call `propose_tuning_patch` first and verify `fit_tier != "red"` before calling `apply_and_benchmark`.
- **Respect Game Mode Lock**: If inference returns `503 Service Unavailable` due to Game Mode Lock, inform the user instead of trying to force-start the engine.
- **Respect Download Governance**: Do not attempt to bypass `pending_approval` tickets or `download_quota_gb`.
