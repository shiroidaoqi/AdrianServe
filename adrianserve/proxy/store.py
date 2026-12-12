"""SQLite WAL state store for usage telemetry, audit trail, benchmarks, tuning history, and tickets."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def _range_seconds(range_key: str) -> tuple[str, int, int]:
    """Return (normalized_range, window_seconds, bucket_seconds)."""
    norm = (range_key or "24h").strip().lower()
    if norm == "7d":
        return ("7d", 7 * 86400, 86400)
    if norm == "30d":
        return ("30d", 30 * 86400, 86400)
    return ("24h", 86400, 3600)


class StateStore:
    """Thread-safe SQLite WAL store for AdrianServe runtime telemetry and audit state."""

    RETENTION_DAYS = 90

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.prune_old(days=self.RETENTION_DAYS)

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS usage_events (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    ts_epoch REAL NOT NULL,
                    model TEXT NOT NULL,
                    client TEXT NOT NULL DEFAULT 'unknown',
                    category TEXT NOT NULL DEFAULT 'api',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    ttft_ms REAL NOT NULL DEFAULT 0.0,
                    tps REAL NOT NULL DEFAULT 0.0,
                    total_ms REAL NOT NULL DEFAULT 0.0,
                    status INTEGER NOT NULL DEFAULT 200,
                    request_id TEXT,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_events(ts_epoch);

                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    ts_epoch REAL NOT NULL,
                    event TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL DEFAULT 'system',
                    source TEXT NOT NULL DEFAULT 'local',
                    outcome TEXT NOT NULL DEFAULT 'ok',
                    detail TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_events(ts_epoch);

                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    ts_epoch REAL NOT NULL,
                    model TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    max_tokens INTEGER NOT NULL,
                    ttft_ms REAL NOT NULL,
                    pp_tok_s REAL NOT NULL,
                    tg_tok_s REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    peak_vram_mib INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    tuning_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_bench_ts ON benchmark_runs(ts_epoch);

                CREATE TABLE IF NOT EXISTS tuning_history (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    ts_epoch REAL NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    patch_json TEXT NOT NULL DEFAULT '{}',
                    before_json TEXT NOT NULL DEFAULT '{}',
                    after_json TEXT NOT NULL DEFAULT '{}',
                    lkg_id TEXT,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_tuning_ts ON tuning_history(ts_epoch);

                CREATE TABLE IF NOT EXISTS download_tickets (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    repo_id TEXT NOT NULL,
                    variant_name TEXT NOT NULL,
                    model_id TEXT,
                    status TEXT NOT NULL,
                    requested_by TEXT NOT NULL,
                    total_bytes INTEGER NOT NULL DEFAULT 0,
                    downloaded_bytes INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def prune_old(self, days: int = 90) -> int:
        """Delete rows older than ``days`` from time-series tables."""
        cutoff = time.time() - max(1, days) * 86400
        deleted = 0
        with self._lock, self._conn:
            for table in ("usage_events", "audit_events", "benchmark_runs", "tuning_history"):
                cur = self._conn.execute(f"DELETE FROM {table} WHERE ts_epoch < ?", (cutoff,))
                deleted += max(0, cur.rowcount)
        return deleted

    # --- Usage telemetry ---

    def record_usage(
        self,
        *,
        model: str,
        client: str = "unknown",
        category: str = "api",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ttft_ms: float = 0.0,
        tps: float = 0.0,
        total_ms: float = 0.0,
        status: int = 200,
        request_id: str | None = None,
        error: str | None = None,
        timestamp: str | None = None,
        ts_epoch: float | None = None,
    ) -> str:
        """Persist a single inference request usage telemetry record."""
        rec_id = uuid.uuid4().hex[:12]
        now_iso = timestamp or _utcnow_iso()
        now_ep = ts_epoch if ts_epoch is not None else time.time()
        total_tokens = max(0, prompt_tokens) + max(0, completion_tokens)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO usage_events (
                    id, timestamp, ts_epoch, model, client, category,
                    prompt_tokens, completion_tokens, total_tokens,
                    ttft_ms, tps, total_ms, status, request_id, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    now_iso,
                    now_ep,
                    model,
                    client or "unknown",
                    category or "api",
                    max(0, int(prompt_tokens)),
                    max(0, int(completion_tokens)),
                    int(total_tokens),
                    round(float(ttft_ms), 2),
                    round(float(tps), 2),
                    round(float(total_ms), 2),
                    int(status),
                    request_id,
                    error,
                ),
            )
        return rec_id

    def get_usage(self, range_key: str = "24h", *, recent_limit: int = 25) -> dict[str, Any]:
        """Aggregate summary, model/client breakdowns, time-series buckets, and recent rows."""
        norm_range, window_sec, bucket_sec = _range_seconds(range_key)
        now_ep = time.time()
        cutoff = now_ep - window_sec

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, ts_epoch, model, client, category,
                       prompt_tokens, completion_tokens, total_tokens,
                       ttft_ms, tps, total_ms, status
                FROM usage_events
                WHERE ts_epoch >= ?
                ORDER BY ts_epoch DESC
                """,
                (cutoff,),
            ).fetchall()

        total_requests = len(rows)
        total_tokens = 0
        prompt_sum = 0
        completion_sum = 0
        ttft_vals: list[float] = []
        tps_vals: list[float] = []
        err_count = 0

        by_model_map: dict[str, dict[str, Any]] = {}
        by_client_map: dict[str, dict[str, Any]] = {}
        bucket_map: dict[int, dict[str, Any]] = {}

        for r in rows:
            ptok = int(r["prompt_tokens"])
            ctok = int(r["completion_tokens"])
            ttok = int(r["total_tokens"])
            ttft = float(r["ttft_ms"])
            tps = float(r["tps"])
            status = int(r["status"])
            ts_ep = float(r["ts_epoch"])
            model = str(r["model"])
            client = str(r["client"])
            category = str(r["category"])

            total_tokens += ttok
            prompt_sum += ptok
            completion_sum += ctok
            if ttft > 0:
                ttft_vals.append(ttft)
            if tps > 0:
                tps_vals.append(tps)
            if status >= 400:
                err_count += 1

            m_entry = by_model_map.setdefault(
                model,
                {"model": model, "requests": 0, "tokens": 0, "_tps": [], "_ttft": []},
            )
            m_entry["requests"] += 1
            m_entry["tokens"] += ttok
            if tps > 0:
                m_entry["_tps"].append(tps)
            if ttft > 0:
                m_entry["_ttft"].append(ttft)

            c_entry = by_client_map.setdefault(
                client,
                {"client": client, "category": category, "requests": 0, "tokens": 0},
            )
            c_entry["requests"] += 1
            c_entry["tokens"] += ttok

            b_idx = int(ts_ep // bucket_sec) * bucket_sec
            b_entry = bucket_map.setdefault(
                b_idx,
                {"requests": 0, "tokens": 0, "_tps": [], "_ttft": []},
            )
            b_entry["requests"] += 1
            b_entry["tokens"] += ttok
            if tps > 0:
                b_entry["_tps"].append(tps)
            if ttft > 0:
                b_entry["_ttft"].append(ttft)

        # Build continuous time-series buckets so SplineAreaChart always has well-ordered labels
        num_buckets = max(2, window_sec // bucket_sec)
        end_bucket = int(now_ep // bucket_sec) * bucket_sec
        start_bucket = end_bucket - (num_buckets - 1) * bucket_sec
        timeseries: list[dict[str, Any]] = []
        for b in range(start_bucket, end_bucket + 1, bucket_sec):
            dt = datetime.fromtimestamp(b, tz=UTC)
            label = dt.strftime("%H:%M") if norm_range == "24h" else dt.strftime("%m-%d")
            raw_b = bucket_map.get(b)
            if raw_b:
                avg_tps = sum(raw_b["_tps"]) / len(raw_b["_tps"]) if raw_b["_tps"] else 0.0
                avg_ttft = sum(raw_b["_ttft"]) / len(raw_b["_ttft"]) if raw_b["_ttft"] else 0.0
                timeseries.append(
                    {
                        "timestamp": dt.isoformat(),
                        "label": label,
                        "requests": raw_b["requests"],
                        "tokens": raw_b["tokens"],
                        "avg_tps": round(avg_tps, 2),
                        "avg_ttft_ms": round(avg_ttft, 2),
                    }
                )
            else:
                timeseries.append(
                    {
                        "timestamp": dt.isoformat(),
                        "label": label,
                        "requests": 0,
                        "tokens": 0,
                        "avg_tps": 0.0,
                        "avg_ttft_ms": 0.0,
                    }
                )

        by_model = []
        for entry in sorted(by_model_map.values(), key=lambda x: x["tokens"], reverse=True):
            by_model.append(
                {
                    "model": entry["model"],
                    "requests": entry["requests"],
                    "tokens": entry["tokens"],
                    "avg_tps": round(sum(entry["_tps"]) / len(entry["_tps"]), 2)
                    if entry["_tps"]
                    else 0.0,
                    "avg_ttft_ms": round(sum(entry["_ttft"]) / len(entry["_ttft"]), 2)
                    if entry["_ttft"]
                    else 0.0,
                }
            )

        by_client = sorted(
            by_client_map.values(), key=lambda x: (x["tokens"], x["requests"]), reverse=True
        )

        recent = [
            {
                "id": str(r["id"]),
                "timestamp": str(r["timestamp"]),
                "model": str(r["model"]),
                "client": str(r["client"]),
                "tokens": int(r["total_tokens"]),
                "ttft_ms": float(r["ttft_ms"]),
                "tps": float(r["tps"]),
                "status": int(r["status"]),
            }
            for r in rows[:recent_limit]
        ]

        return {
            "range": norm_range,
            "summary": {
                "total_requests": total_requests,
                "total_tokens": total_tokens,
                "prompt_tokens": prompt_sum,
                "completion_tokens": completion_sum,
                "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 2) if ttft_vals else 0.0,
                "avg_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
                "error_rate_pct": round((err_count / total_requests) * 100.0, 2)
                if total_requests > 0
                else 0.0,
            },
            "by_model": by_model,
            "by_client": by_client,
            "timeseries": timeseries,
            "recent": recent,
        }

    def export_usage_csv(self, range_key: str = "24h") -> str:
        """Export usage telemetry within ``range_key`` as RFC 4180 CSV text."""
        _, window_sec, _ = _range_seconds(range_key)
        cutoff = time.time() - window_sec
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, model, client, category,
                       prompt_tokens, completion_tokens, total_tokens,
                       ttft_ms, tps, total_ms, status, request_id, error
                FROM usage_events
                WHERE ts_epoch >= ?
                ORDER BY ts_epoch DESC
                """,
                (cutoff,),
            ).fetchall()

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "timestamp",
                "model",
                "client",
                "category",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "ttft_ms",
                "tps",
                "total_ms",
                "status",
                "request_id",
                "error",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["timestamp"],
                    r["model"],
                    r["client"],
                    r["category"],
                    r["prompt_tokens"],
                    r["completion_tokens"],
                    r["total_tokens"],
                    r["ttft_ms"],
                    r["tps"],
                    r["total_ms"],
                    r["status"],
                    r["request_id"] or "",
                    r["error"] or "",
                ]
            )
        return buf.getvalue()

    # --- Audit trail ---

    def record_audit(
        self,
        *,
        event: str,
        action: str,
        actor: str = "system",
        source: str = "local",
        outcome: str = "ok",
        detail: str = "",
    ) -> str:
        """Append an immutable security/lifecycle/tuning audit event."""
        rec_id = uuid.uuid4().hex[:12]
        now_iso = _utcnow_iso()
        now_ep = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_events (
                    id, timestamp, ts_epoch, event, action, actor, source, outcome, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rec_id, now_iso, now_ep, event, action, actor, source, outcome, detail),
            )
        return rec_id

    def list_audit(self, limit: int = 30) -> list[dict[str, Any]]:
        """List newest audit events first."""
        safe_limit = max(1, min(500, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, event, action, actor, source, outcome, detail
                FROM audit_events
                ORDER BY ts_epoch DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Benchmarks ---

    def record_benchmark(
        self,
        *,
        model: str,
        engine: str,
        prompt_tokens: int,
        max_tokens: int,
        ttft_ms: float,
        pp_tok_s: float,
        tg_tok_s: float,
        total_ms: float,
        peak_vram_mib: int = 0,
        status: str = "ok",
        tuning: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        """Persist a benchmark run and return the normalized dict."""
        rec_id = uuid.uuid4().hex[:12]
        now_iso = _utcnow_iso()
        now_ep = time.time()
        tuning_obj = tuning or {}
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO benchmark_runs (
                    id, timestamp, ts_epoch, model, engine, prompt_tokens, max_tokens,
                    ttft_ms, pp_tok_s, tg_tok_s, total_ms, peak_vram_mib,
                    status, tuning_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    now_iso,
                    now_ep,
                    model,
                    engine,
                    int(prompt_tokens),
                    int(max_tokens),
                    round(float(ttft_ms), 2),
                    round(float(pp_tok_s), 2),
                    round(float(tg_tok_s), 2),
                    round(float(total_ms), 2),
                    int(peak_vram_mib),
                    status,
                    json.dumps(tuning_obj),
                    error,
                ),
            )
        return {
            "id": rec_id,
            "timestamp": now_iso,
            "model": model,
            "engine": engine,
            "prompt_tokens": int(prompt_tokens),
            "max_tokens": int(max_tokens),
            "ttft_ms": round(float(ttft_ms), 2),
            "pp_tok_s": round(float(pp_tok_s), 2),
            "tg_tok_s": round(float(tg_tok_s), 2),
            "pp_tps": round(float(pp_tok_s), 2),
            "tg_tps": round(float(tg_tok_s), 2),
            "total_ms": round(float(total_ms), 2),
            "peak_vram_mib": int(peak_vram_mib),
            "status": status,
            "tuning": tuning_obj,
            "error": error,
        }

    def list_benchmarks(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored benchmark runs newest first."""
        safe_limit = max(1, min(200, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, model, engine, prompt_tokens, max_tokens,
                       ttft_ms, pp_tok_s, tg_tok_s, total_ms, peak_vram_mib,
                       status, tuning_json, error
                FROM benchmark_runs
                ORDER BY ts_epoch DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                tuning_obj = json.loads(r["tuning_json"] or "{}")
            except json.JSONDecodeError:
                tuning_obj = {}
            out.append(
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "model": r["model"],
                    "engine": r["engine"],
                    "prompt_tokens": r["prompt_tokens"],
                    "max_tokens": r["max_tokens"],
                    "ttft_ms": r["ttft_ms"],
                    "pp_tok_s": r["pp_tok_s"],
                    "tg_tok_s": r["tg_tok_s"],
                    "pp_tps": r["pp_tok_s"],
                    "tg_tps": r["tg_tok_s"],
                    "total_ms": r["total_ms"],
                    "peak_vram_mib": r["peak_vram_mib"],
                    "status": r["status"],
                    "tuning": tuning_obj,
                    "error": r["error"],
                }
            )
        return out

    def clear_benchmarks(self) -> int:
        """Delete all stored benchmark rows and return deleted count."""
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM benchmark_runs")
        return max(0, int(cur.rowcount or 0))

    # --- Tuning history ---

    def record_tuning_history(
        self,
        *,
        actor: str,
        action: str,
        status: str,
        patch: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        lkg_id: str | None = None,
        error: str | None = None,
    ) -> str:
        """Record a tuning mutation or rollback transaction."""
        rec_id = uuid.uuid4().hex[:12]
        now_iso = _utcnow_iso()
        now_ep = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO tuning_history (
                    id, timestamp, ts_epoch, actor, action, status,
                    patch_json, before_json, after_json, lkg_id, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    now_iso,
                    now_ep,
                    actor,
                    action,
                    status,
                    json.dumps(patch),
                    json.dumps(before),
                    json.dumps(after),
                    lkg_id,
                    error,
                ),
            )
        return rec_id

    def list_tuning_history(self, limit: int = 30) -> list[dict[str, Any]]:
        """List tuning transactions newest first."""
        safe_limit = max(1, min(200, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, timestamp, actor, action, status,
                       patch_json, before_json, after_json, lkg_id, error
                FROM tuning_history
                ORDER BY ts_epoch DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            items.append(
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "actor": r["actor"],
                    "action": r["action"],
                    "status": r["status"],
                    "patch": json.loads(r["patch_json"] or "{}"),
                    "before": json.loads(r["before_json"] or "{}"),
                    "after": json.loads(r["after_json"] or "{}"),
                    "lkg_id": r["lkg_id"],
                    "error": r["error"],
                }
            )
        return items

    # --- Download tickets mirror ---

    def upsert_download_ticket(self, ticket_dict: dict[str, Any]) -> None:
        """Upsert a DownloadTicket snapshot into SQLite for auditability."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO download_tickets (
                    id, created_at, updated_at, source, repo_id, variant_name,
                    model_id, status, requested_by, total_bytes, downloaded_bytes, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    status = excluded.status,
                    total_bytes = excluded.total_bytes,
                    downloaded_bytes = excluded.downloaded_bytes,
                    payload_json = excluded.payload_json
                """,
                (
                    str(ticket_dict.get("id", "")),
                    str(ticket_dict.get("created_at", _utcnow_iso())),
                    str(ticket_dict.get("updated_at", _utcnow_iso())),
                    str(ticket_dict.get("source", "huggingface")),
                    str(ticket_dict.get("repo_id", "")),
                    str(ticket_dict.get("variant_name", "")),
                    ticket_dict.get("model_id"),
                    str(ticket_dict.get("status", "pending_approval")),
                    str(ticket_dict.get("requested_by", "user")),
                    int(ticket_dict.get("total_bytes", 0) or 0),
                    int(ticket_dict.get("downloaded_bytes", 0) or 0),
                    json.dumps(ticket_dict),
                ),
            )

    def delete_download_ticket(self, ticket_id: str) -> bool:
        """Delete a download ticket row from SQLite."""
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM download_tickets WHERE id = ?", (ticket_id,))
        return (cur.rowcount or 0) > 0

    def list_download_tickets(self) -> list[dict[str, Any]]:
        """List persisted download tickets ordered by created_at descending."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM download_tickets ORDER BY created_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                out.append(json.loads(r["payload_json"] or "{}"))
            except json.JSONDecodeError:
                continue
        return out

    # --- Housekeeping helper ---

    def utcnow_iso(self) -> str:
        return datetime.now(UTC).isoformat()

    def cutoff_iso(self, days: int = 90) -> str:
        return (datetime.now(UTC) - timedelta(days=days)).isoformat()
