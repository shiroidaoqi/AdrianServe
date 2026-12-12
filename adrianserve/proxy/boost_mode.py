"""Cross-platform opt-in memory reclaim BoostModeManager with strict OS safelist."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import psutil

from adrianserve.config.manager import ConfigManager
from adrianserve.proxy.store import StateStore

CRITICAL_SAFELIST: frozenset[str] = frozenset(
    {
        # Windows core / display / audio
        "system",
        "system idle process",
        "registry",
        "smss",
        "csrss",
        "wininit",
        "services",
        "lsass",
        "svchost",
        "winlogon",
        "dwm",
        "explorer",
        "taskmgr",
        "conhost",
        "fontdrvhost",
        "sihost",
        "ctfmon",
        "audiodg",
        "runtimebroker",
        "searchhost",
        "startmenuexperiencehost",
        "shellexperiencehost",
        # Linux / macOS core / SSH / display managers / audio
        "init",
        "systemd",
        "kthreadd",
        "launchd",
        "sshd",
        "login",
        "dbus-daemon",
        "xorg",
        "xwayland",
        "wayland",
        "gdm",
        "gdm3",
        "sddm",
        "lightdm",
        "gnome-shell",
        "kwin",
        "kwin_wayland",
        "kwin_x11",
        "sway",
        "hyprland",
        "pulseaudio",
        "pipewire",
        "wireplumber",
        "networkmanager",
        "dockerd",
        "containerd",
        # AdrianServe & inference engines
        "adrianserve",
        "llama-server",
        "ik-llama-server",
        "vllm",
        "python",
        "python3",
        "pythonw",
        "uvicorn",
    }
)


def _norm_proc_name(name: str) -> str:
    low = (name or "").strip().lower()
    return low.removesuffix(".exe")


@dataclass(slots=True)
class ProcessSnapshot:
    pid: int
    name: str
    rss_mib: float
    proc_obj: Any = None


ProcessLister = Callable[[], list[ProcessSnapshot]]


def default_process_lister() -> list[ProcessSnapshot]:
    items: list[ProcessSnapshot] = []
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            info = proc.info
            pid = int(info.get("pid") or 0)
            name = str(info.get("name") or "")
            mem = info.get("memory_info")
            rss_mib = round((mem.rss / (1024 * 1024)), 1) if mem else 0.0
            items.append(ProcessSnapshot(pid=pid, name=name, rss_mib=rss_mib, proc_obj=proc))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return items


class BoostModeManager:
    """Opt-in memory reclaim manager (disabled and dry-run by default; zero background targets until configured)."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        store: StateStore | None = None,
        process_lister: ProcessLister | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.store = store
        self._lister = process_lister or default_process_lister

    def _effective_whitelist(self) -> set[str]:
        user_wl = {_norm_proc_name(x) for x in self.config_manager.config.boost_mode.whitelist if x.strip()}
        return set(CRITICAL_SAFELIST) | user_wl

    def is_protected(self, pid: int, name: str) -> bool:
        """Return True if process must NEVER be terminated."""
        if pid <= 4 or pid in {os.getpid(), os.getppid()}:
            return True
        norm = _norm_proc_name(name)
        if not norm:
            return True
        return norm in self._effective_whitelist()

    def preview(self) -> dict[str, Any]:
        """Dry-run scan returning matching target processes and reclaimable RSS without terminating anything."""
        cfg = self.config_manager.config.boost_mode
        targets_norm = [_norm_proc_name(t) for t in cfg.targets if t.strip()]

        candidates: list[dict[str, Any]] = []
        if targets_norm:
            for snap in self._lister():
                if self.is_protected(snap.pid, snap.name):
                    continue
                norm = _norm_proc_name(snap.name)
                if any(norm == t or t in norm for t in targets_norm):
                    candidates.append(
                        {
                            "pid": snap.pid,
                            "name": snap.name,
                            "rss_mib": snap.rss_mib,
                            "category": "app",
                        }
                    )

        total_reclaimable = round(sum(c["rss_mib"] for c in candidates), 1)
        return {
            "enabled": cfg.enabled,
            "dry_run_default": cfg.dry_run_default,
            "targets": list(cfg.targets),
            "whitelist": list(cfg.whitelist),
            "candidates": candidates,
            "total_reclaimable_mib": total_reclaimable,
        }

    def execute(self, *, dry_run: bool = True, actor: str = "user") -> dict[str, Any]:
        """Preview or terminate configured target processes while enforcing critical safelist."""
        cfg = self.config_manager.config.boost_mode
        if not dry_run and not cfg.enabled:
            raise PermissionError(
                "Boost Mode is disabled by default; enable boost_mode.enabled before executing."
            )

        targets_norm = [_norm_proc_name(t) for t in cfg.targets if t.strip()]
        candidates_out: list[dict[str, Any]] = []
        affected = 0
        reclaimed_mib = 0.0

        if targets_norm:
            for snap in self._lister():
                if self.is_protected(snap.pid, snap.name):
                    continue
                norm = _norm_proc_name(snap.name)
                if not any(norm == t or t in norm for t in targets_norm):
                    continue
                entry = {
                    "pid": snap.pid,
                    "name": snap.name,
                    "rss_mib": snap.rss_mib,
                    "category": "app",
                }
                candidates_out.append(entry)
                if not dry_run and snap.proc_obj is not None:
                    try:
                        snap.proc_obj.terminate()
                        try:
                            snap.proc_obj.wait(timeout=2.0)
                        except psutil.TimeoutExpired:
                            snap.proc_obj.kill()
                        affected += 1
                        reclaimed_mib += snap.rss_mib
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                elif not dry_run:
                    affected += 1
                    reclaimed_mib += snap.rss_mib

        if self.store is not None:
            self.store.record_audit(
                event="boost.execute",
                action="dry_run" if dry_run else "execute",
                actor=actor,
                detail=f"candidates={len(candidates_out)}, affected={affected}, reclaimed_mib={round(reclaimed_mib, 1)}",
            )

        return {
            "ok": True,
            "dry_run": dry_run,
            "candidates": candidates_out,
            "affected": affected,
            "reclaimed_mib": round(reclaimed_mib, 1),
        }

    def update_config(
        self,
        *,
        enabled: bool,
        targets: list[str],
        whitelist: list[str],
        actor: str = "user",
    ) -> dict[str, Any]:
        """Update opt-in boost configuration safely."""
        cfg = self.config_manager.config.model_copy(deep=True)
        cfg.boost_mode.enabled = bool(enabled)
        cfg.boost_mode.targets = [t.strip() for t in targets if t.strip()]
        cfg.boost_mode.whitelist = [w.strip() for w in whitelist if w.strip()]
        self.config_manager.save(cfg)
        if self.store is not None:
            self.store.record_audit(
                event="boost.config",
                action="update",
                actor=actor,
                detail=f"enabled={cfg.boost_mode.enabled}, targets={len(cfg.boost_mode.targets)}",
            )
        return self.preview()
