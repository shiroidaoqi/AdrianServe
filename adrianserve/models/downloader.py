"""Model download manager with disk pre-flight, Range resume, magic/hash verify, and agent ticket queue."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import aiohttp

from adrianserve.config.models import AgentPolicyConfig, DownloadTicket, ModelRecord
from adrianserve.models.scanner import _QUANT_RE, LocalWeightScanner, parse_gguf_header
from adrianserve.models.sources import SourceRouter

DownloadEventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class InsufficientDiskSpaceError(OSError):
    """Raised when free disk space is below the required 1.15x safety margin."""


class QuotaExceededError(PermissionError):
    """Raised when an agent download request exceeds ``download_quota_gb``."""


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class ModelDownloadManager:
    """Manages model weight downloads, Range resume, verification, and Agent ticket approvals."""

    DISK_SAFETY_MULTIPLIER = 1.15

    def __init__(
        self,
        *,
        models_dir: Path | str,
        state_path: Path | str,
        router: SourceRouter | None = None,
        scanner: LocalWeightScanner | None = None,
        agent_policy: AgentPolicyConfig | None = None,
        on_event: DownloadEventCallback | None = None,
    ) -> None:
        self.models_dir = Path(models_dir).expanduser().resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = Path(state_path).expanduser().resolve()
        self.router = router or SourceRouter()
        self.scanner = scanner
        self.agent_policy = agent_policy or AgentPolicyConfig()
        self._on_event = on_event
        self._tickets: dict[str, DownloadTicket] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._pause_flags: dict[str, bool] = {}
        self._cancel_flags: dict[str, bool] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        with self.state_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, list):
            for item in raw:
                t = DownloadTicket.model_validate(item)
                if t.status == "downloading":
                    t.status = "paused"
                self._tickets[t.id] = t

    def _save_state(self) -> None:
        _atomic_write_json(
            self.state_path,
            [t.model_dump(mode="json") for t in self._tickets.values()],
        )

    async def _emit(self, event: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        res = self._on_event(event)
        if res is not None:
            await res

    def check_disk_space(self, total_bytes: int, target_dir: Path | None = None) -> None:
        """Ensure at least ``1.15x`` of ``total_bytes`` is free on the target volume."""
        dest = (target_dir or self.models_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(dest).free
        required = int(total_bytes * self.DISK_SAFETY_MULTIPLIER)
        if total_bytes > 0 and free < required:
            raise InsufficientDiskSpaceError(
                f"Insufficient free disk space in {dest}: need {required} bytes (1.15x), "
                f"available {free} bytes."
            )

    def agent_quota_used_bytes(self) -> int:
        """Sum bytes downloaded or queued by agent-initiated tickets."""
        return sum(
            t.total_bytes
            for t in self._tickets.values()
            if t.requested_by == "agent"
            and t.status in {"queued", "downloading", "paused", "completed"}
        )

    def create_ticket(
        self,
        *,
        source: Literal["huggingface", "hf-mirror", "modelscope"] = "huggingface",
        repo_id: str,
        variant_name: str,
        files: list[dict[str, Any]],
        fmt: Literal["gguf", "safetensors", "strata"] = "gguf",
        model_id: str | None = None,
        requested_by: Literal["user", "agent"] = "user",
        reason: str | None = None,
        total_bytes: int | None = None,
    ) -> DownloadTicket:
        """Create a download ticket; agent requests wait in ``pending_approval`` unless auto-download & quota allow."""
        computed_total = (
            total_bytes
            if total_bytes is not None
            else sum(int(f.get("size_bytes", 0) or 0) for f in files)
        )
        safe_folder = repo_id.strip("/").replace("/", "__")
        save_dir = str(self.models_dir / safe_folder)

        status: Literal["pending_approval", "queued"] = "queued"
        effective_reason = reason

        if requested_by == "agent":
            if not self.agent_policy.auto_download:
                status = "pending_approval"
                effective_reason = reason or "Awaiting explicit user approval (auto_download=False)."
            else:
                quota_bytes = int(self.agent_policy.download_quota_gb * (1024**3))
                if self.agent_quota_used_bytes() + computed_total > quota_bytes:
                    raise QuotaExceededError(
                        f"Agent download quota exceeded ({self.agent_policy.download_quota_gb} GB limit)."
                    )

        ticket = DownloadTicket(
            id=uuid.uuid4().hex[:12],
            source=source,
            repo_id=repo_id,
            variant_name=variant_name,
            model_id=model_id,
            format=fmt,
            total_bytes=computed_total,
            downloaded_bytes=0,
            status=status,
            requested_by=requested_by,
            reason=effective_reason,
            save_dir=save_dir,
            files=files,
        )
        self._tickets[ticket.id] = ticket
        self._save_state()
        return ticket

    def get_ticket(self, ticket_id: str) -> DownloadTicket:
        """Retrieve a ticket by ID or raise KeyError."""
        if ticket_id not in self._tickets:
            raise KeyError(f"Unknown download ticket: {ticket_id!r}")
        return self._tickets[ticket_id]

    def list_tickets(self) -> dict[str, list[DownloadTicket]]:
        """Return active/completed downloads and pending approval tickets."""
        all_items = list(self._tickets.values())
        pending = [t for t in all_items if t.status == "pending_approval"]
        active = [t for t in all_items if t.status != "pending_approval"]
        return {"active": active, "tickets": pending}

    def approve_ticket(self, ticket_id: str) -> DownloadTicket:
        """Approve a ``pending_approval`` agent ticket so it can be downloaded."""
        ticket = self.get_ticket(ticket_id)
        if ticket.status != "pending_approval":
            raise ValueError(f"Ticket {ticket_id!r} is in state {ticket.status!r}, cannot approve.")
        ticket.status = "queued"
        ticket.updated_at = _utcnow_iso()
        self._save_state()
        return ticket

    def reject_ticket(self, ticket_id: str, *, reason: str | None = None) -> DownloadTicket:
        """Reject a ``pending_approval`` agent ticket."""
        ticket = self.get_ticket(ticket_id)
        if ticket.status != "pending_approval":
            raise ValueError(f"Ticket {ticket_id!r} is in state {ticket.status!r}, cannot reject.")
        ticket.status = "rejected"
        if reason:
            ticket.reason = reason
        ticket.updated_at = _utcnow_iso()
        self._save_state()
        return ticket

    def pause_ticket(self, ticket_id: str) -> DownloadTicket:
        """Signal an active download to pause cleanly (preserving .part files)."""
        ticket = self.get_ticket(ticket_id)
        self._pause_flags[ticket_id] = True
        if ticket.status in {"queued", "downloading"}:
            ticket.status = "paused"
            ticket.speed_bps = 0.0
            ticket.eta_seconds = None
            ticket.updated_at = _utcnow_iso()
            self._save_state()
        return ticket

    def cancel_ticket(self, ticket_id: str) -> DownloadTicket:
        """Cancel a download and remove incomplete ``.part`` files."""
        ticket = self.get_ticket(ticket_id)
        self._cancel_flags[ticket_id] = True
        task = self._tasks.get(ticket_id)
        if task and not task.done():
            task.cancel()
        if ticket.save_dir:
            save_path = Path(ticket.save_dir)
            if save_path.exists():
                for part_file in save_path.rglob("*.part"):
                    part_file.unlink(missing_ok=True)
        ticket.status = "cancelled"
        ticket.speed_bps = 0.0
        ticket.eta_seconds = None
        ticket.updated_at = _utcnow_iso()
        self._save_state()
        return ticket

    async def delete_ticket(self, ticket_id: str, *, delete_files: bool = True) -> dict[str, Any]:
        """Cancel any active task, remove the ticket from state, and optionally delete downloaded files."""
        ticket = self.get_ticket(ticket_id)
        self._cancel_flags[ticket_id] = True
        self._tickets.pop(ticket_id, None)
        self._save_state()

        task = self._tasks.pop(ticket_id, None)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, timeout=3.0)

        deleted_files = 0
        if delete_files and ticket.save_dir:
            save_path = Path(ticket.save_dir).resolve()
            # Strict safety guard: never delete outside managed models_dir
            save_path.relative_to(self.models_dir)
            if save_path.exists() and save_path != self.models_dir:
                for f_entry in ticket.files:
                    rel_path = str(f_entry.get("path") or "").lstrip("/")
                    if not rel_path:
                        continue
                    dest_file = (save_path / rel_path).resolve()
                    dest_file.relative_to(save_path)
                    for target in (dest_file, dest_file.with_name(f"{dest_file.name}.part")):
                        if target.exists() and target.is_file():
                            with contextlib.suppress(OSError):
                                target.unlink(missing_ok=True)
                                deleted_files += 1
                for part_file in list(save_path.rglob("*.part")):
                    with contextlib.suppress(OSError):
                        part_file.unlink(missing_ok=True)
                        deleted_files += 1
                for dirpath, _, _ in sorted(os.walk(save_path), reverse=True):
                    dp = Path(dirpath)
                    with contextlib.suppress(OSError):
                        if not any(dp.iterdir()):
                            dp.rmdir()
                if save_path.exists():
                    with contextlib.suppress(OSError):
                        if not any(save_path.iterdir()):
                            save_path.rmdir()

            if self.scanner is not None:
                for rec_id in {ticket.model_id, f"dl-{ticket.id}"}:
                    if rec_id:
                        self.scanner.remove_record(rec_id, delete_files=False)
                for rec in list(self.scanner.load_registry()):
                    if rec.local_path:
                        lp = Path(rec.local_path).resolve()
                        if lp == save_path or save_path in lp.parents:
                            self.scanner.remove_record(rec.id, delete_files=False)

        return {
            "ok": True,
            "deleted_ticket_id": ticket_id,
            "deleted_files": deleted_files,
        }

    def start_background(
        self,
        ticket_id: str,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> asyncio.Task[None]:
        """Schedule ``execute_download`` in the background and track the task."""
        task = asyncio.create_task(
            self.execute_download(ticket_id, session=session),
            name=f"adrianserve-dl-{ticket_id}",
        )
        self._tasks[ticket_id] = task
        return task

    async def execute_download(
        self,
        ticket_id: str,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> DownloadTicket:
        """Run chunked HTTP Range download with .part atomic rename and integrity checks."""
        ticket = self.get_ticket(ticket_id)
        if ticket.status == "pending_approval":
            raise PermissionError("Download ticket requires user approval before execution.")
        if ticket.status == "rejected":
            raise PermissionError("Download ticket was rejected.")

        self._pause_flags[ticket_id] = False
        self._cancel_flags[ticket_id] = False

        save_dir = Path(ticket.save_dir or (self.models_dir / ticket.id)).resolve()
        self.check_disk_space(ticket.total_bytes, save_dir)

        ticket.status = "downloading"
        ticket.error = None
        ticket.updated_at = _utcnow_iso()
        self._save_state()

        owns_session = session is None
        client = session or aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=3600),
            trust_env=True,
        )
        completed_files: list[Path] = []

        try:
            spec = self.router.resolve_source(ticket.source)
            headers_base = self.router.auth_headers(spec.name)
            cumulative_base = 0
            start_ts = time.perf_counter()

            # Pre-sum already completed files for accurate resume accounting
            for f_entry in ticket.files:
                rel_path = str(f_entry["path"]).lstrip("/")
                dest_file = (save_dir / rel_path).resolve()
                if dest_file.exists():
                    cumulative_base += dest_file.stat().st_size

            for f_entry in ticket.files:
                if self._cancel_flags.get(ticket_id):
                    ticket.status = "cancelled"
                    self._save_state()
                    return ticket
                if self._pause_flags.get(ticket_id):
                    ticket.status = "paused"
                    self._save_state()
                    return ticket

                rel_path = str(f_entry["path"]).lstrip("/")
                dest_file = (save_dir / rel_path).resolve()
                # Prevent path traversal from malicious repo filenames
                dest_file.relative_to(save_dir)
                dest_file.parent.mkdir(parents=True, exist_ok=True)

                if dest_file.exists():
                    completed_files.append(dest_file)
                    continue

                part_file = dest_file.with_name(f"{dest_file.name}.part")
                existing_bytes = part_file.stat().st_size if part_file.exists() else 0
                url = f_entry.get("url") or self.router.file_download_url(
                    spec.name, ticket.repo_id, rel_path
                )

                req_headers = dict(headers_base)
                if existing_bytes > 0:
                    req_headers["Range"] = f"bytes={existing_bytes}-"

                expected_sha = f_entry.get("sha256")
                expected_size = int(f_entry.get("size_bytes") or 0)
                hasher = hashlib.sha256()
                if existing_bytes > 0 and expected_sha:
                    with part_file.open("rb") as pf:
                        while chunk := pf.read(1024 * 1024):
                            hasher.update(chunk)

                async def _stream_response(
                    resp: aiohttp.ClientResponse,
                    target_part: Path,
                    base_bytes: int,
                    start_offset: int,
                    append: bool,
                ) -> DownloadTicket | None:
                    nonlocal hasher
                    if not append and start_offset > 0:
                        start_offset = 0
                        hasher = hashlib.sha256()
                    file_downloaded = start_offset
                    last_emit = 0.0
                    mode = "ab" if append else "wb"
                    with target_part.open(mode) as fh:
                        async for chunk in resp.content.iter_chunked(262_144):
                            if self._cancel_flags.get(ticket_id):
                                ticket.status = "cancelled"
                                self._save_state()
                                return ticket
                            if self._pause_flags.get(ticket_id):
                                ticket.status = "paused"
                                ticket.speed_bps = 0.0
                                self._save_state()
                                return ticket
                            fh.write(chunk)
                            hasher.update(chunk)
                            file_downloaded += len(chunk)

                            now_mono = time.perf_counter()
                            elapsed = max(0.05, now_mono - start_ts)
                            session_bytes = (base_bytes + file_downloaded) - start_offset
                            speed = max(0.0, session_bytes / elapsed)
                            total_done = base_bytes + file_downloaded
                            remaining = max(0, ticket.total_bytes - total_done)
                            eta = (remaining / speed) if speed > 1.0 else None

                            ticket.downloaded_bytes = total_done
                            ticket.speed_bps = round(speed, 1)
                            ticket.eta_seconds = round(eta, 1) if eta is not None else None
                            ticket.updated_at = _utcnow_iso()
                            if now_mono - last_emit >= 0.2:
                                last_emit = now_mono
                                await self._emit(
                                    {
                                        "type": "download_progress",
                                        "ticket_id": ticket.id,
                                        "downloaded_bytes": ticket.downloaded_bytes,
                                        "total_bytes": ticket.total_bytes,
                                        "speed_bps": ticket.speed_bps,
                                        "eta_seconds": ticket.eta_seconds,
                                    }
                                )
                    return None

                early_return: DownloadTicket | None = None
                async with client.get(url, headers=req_headers, proxy=spec.proxy_url) as resp:
                    if resp.status == 416 and existing_bytes > 0:
                        if expected_size > 0 and existing_bytes == expected_size:
                            # .part already holds the complete payload; proceed to verification
                            ticket.downloaded_bytes = max(
                                ticket.downloaded_bytes, cumulative_base + existing_bytes
                            )
                        else:
                            part_file.unlink(missing_ok=True)
                            existing_bytes = 0
                            hasher = hashlib.sha256()
                            async with client.get(
                                url, headers=headers_base, proxy=spec.proxy_url
                            ) as fresh_resp:
                                fresh_resp.raise_for_status()
                                early_return = await _stream_response(
                                    fresh_resp, part_file, cumulative_base, 0, append=False
                                )
                    else:
                        resp.raise_for_status()
                        is_partial = resp.status == 206
                        early_return = await _stream_response(
                            resp,
                            part_file,
                            cumulative_base,
                            existing_bytes,
                            append=(existing_bytes > 0 and is_partial),
                        )

                if early_return is not None:
                    return early_return

                # Verify SHA-256 if provided
                if expected_sha:
                    actual_sha = hasher.hexdigest().lower()
                    if actual_sha != str(expected_sha).lower():
                        part_file.unlink(missing_ok=True)
                        raise ValueError(
                            f"SHA-256 mismatch on {rel_path}: expected {expected_sha}, got {actual_sha}"
                        )

                # Verify GGUF magic header before atomic rename
                if dest_file.suffix.lower() == ".gguf":
                    hdr = parse_gguf_header(part_file)
                    if not hdr.valid:
                        part_file.unlink(missing_ok=True)
                        raise ValueError(f"Corrupt or non-GGUF payload for {rel_path}: {hdr.error}")

                os.replace(part_file, dest_file)
                completed_files.append(dest_file)
                cumulative_base += dest_file.stat().st_size

            ticket.downloaded_bytes = max(ticket.downloaded_bytes, cumulative_base)
            ticket.status = "completed"
            ticket.speed_bps = 0.0
            ticket.eta_seconds = 0.0
            ticket.updated_at = _utcnow_iso()
            if ticket_id in self._tickets:
                self._save_state()

            if self.scanner is not None and completed_files:
                primary = next(
                    (p for p in completed_files if "mmproj" not in p.name.lower()),
                    completed_files[0],
                )
                mmproj = next(
                    (p for p in completed_files if "mmproj" in p.name.lower()),
                    None,
                )
                rec_id = ticket.model_id or f"dl-{ticket.id}"
                q_match = _QUANT_RE.search(primary.name) or _QUANT_RE.search(ticket.variant_name)
                detected_quant = q_match.group(1).upper() if q_match else "UNKNOWN"
                self.scanner.register_record(
                    ModelRecord(
                        id=rec_id,
                        name=ticket.variant_name,
                        source=ticket.source,
                        repo_id=ticket.repo_id,
                        local_path=str(save_dir if ticket.format == "safetensors" else primary),
                        format=ticket.format,
                        quant=detected_quant,
                        size_bytes=ticket.downloaded_bytes,
                        shards=[str(p) for p in completed_files if "mmproj" not in p.name.lower()],
                        has_mmproj=mmproj is not None,
                        mmproj_path=str(mmproj) if mmproj else None,
                        verified=True,
                    )
                )

            await self._emit(
                {
                    "type": "download_complete",
                    "ticket_id": ticket.id,
                    "model_id": ticket.model_id,
                }
            )
            return ticket
        except asyncio.CancelledError:
            ticket.status = "cancelled"
            ticket.updated_at = _utcnow_iso()
            if ticket_id in self._tickets:
                self._save_state()
            raise
        except Exception as exc:
            ticket.status = "failed"
            ticket.error = str(exc)
            ticket.speed_bps = 0.0
            ticket.eta_seconds = None
            ticket.updated_at = _utcnow_iso()
            if ticket_id in self._tickets:
                self._save_state()
            await self._emit(
                {
                    "type": "download_failed",
                    "ticket_id": ticket.id,
                    "error": str(exc),
                }
            )
            raise
        finally:
            if owns_session:
                await client.close()
