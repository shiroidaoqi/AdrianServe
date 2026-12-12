"""Local inference engine binary discovery and directory scanner."""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

_UNSAFE_PATH_RE = re.compile(r"[;|&`$\r\n]")

_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "site-packages",
        "$recycle.bin",
        "system volume information",
        "windows",
        "system32",
    }
)

# Canonical filename -> engine mapping priority
_STRATA_PRIMARY = frozenset({"strata-server.exe", "strata-server"})
_STRATA_SECONDARY = frozenset({"strata.exe", "strata"})
_IK_LLAMA_NAMES = frozenset({"ik-llama-server.exe", "ik-llama-server"})
_LLAMA_NAMES = frozenset({"llama-server.exe", "llama-server"})
_OLLAMA_NAMES = frozenset({"ollama.exe", "ollama"})

_ALL_BINARY_NAMES = (
    _STRATA_PRIMARY
    | _STRATA_SECONDARY
    | _IK_LLAMA_NAMES
    | _LLAMA_NAMES
    | _OLLAMA_NAMES
)


class EngineDiscovery(BaseModel):
    """Represents a discovered local inference engine executable."""

    engine_id: str
    executable_path: str
    source: Literal["managed", "system", "scanned"]


def _is_safe_executable(path: Path) -> bool:
    """Return True if ``path`` is an existing regular file with no unsafe shell characters."""
    if _UNSAFE_PATH_RE.search(str(path)):
        return False
    try:
        if not path.is_file():
            return False
        low_parts = {part.lower() for part in path.parts}
        if "site-packages" in low_parts:
            return False
        # Allow Python/shell entrypoints only if readable & executable on POSIX
        return not (os.name != "nt" and path.suffix == "" and not os.access(path, os.X_OK))
    except OSError:
        return False


def _classify_binary(path: Path) -> tuple[str, int] | None:
    """Classify a candidate binary file into ``(engine_id, priority_rank)``."""
    name = path.name.lower()
    if name in _IK_LLAMA_NAMES:
        return ("ik_llama.cpp", 0)
    if name in _LLAMA_NAMES:
        path_low = str(path.parent).lower()
        if "ik_llama" in path_low or "ik-llama" in path_low:
            return ("ik_llama.cpp", 1)
        return ("llama.cpp", 0)
    if name in _STRATA_PRIMARY:
        return ("strata", 0)
    if name in _STRATA_SECONDARY:
        return ("strata", 1)
    if name in _OLLAMA_NAMES:
        return ("ollama", 0)
    return None


def _collect_from_dir(
    root: Path,
    *,
    max_depth: int = 4,
    candidates: dict[str, list[tuple[int, Path]]],
) -> None:
    """Walk ``root`` up to ``max_depth`` levels collecting known engine executables."""
    try:
        if not root.exists():
            return
        if root.is_file():
            if _is_safe_executable(root):
                hit = _classify_binary(root)
                if hit is not None:
                    eid, rank = hit
                    candidates.setdefault(eid, []).append((rank, root.resolve()))
            return
        if not root.is_dir():
            return
    except OSError:
        return

    stack: list[tuple[Path, int]] = [(root, 0)]
    seen_dirs: set[str] = set()

    while stack:
        current, depth = stack.pop()
        try:
            key = str(current.resolve()).lower()
        except OSError:
            key = str(current).lower()
        if key in seen_dirs:
            continue
        seen_dirs.add(key)

        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue

        for entry in entries:
            try:
                entry_path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if depth < max_depth and entry.name.lower() not in _SKIP_DIR_NAMES:
                        stack.append((entry_path, depth + 1))
                elif (
                    entry.is_file(follow_symlinks=False)
                    and entry.name.lower() in _ALL_BINARY_NAMES
                    and _is_safe_executable(entry_path)
                ):
                    hit = _classify_binary(entry_path)
                    if hit is not None:
                        eid, rank = hit
                        candidates.setdefault(eid, []).append((rank, entry_path.resolve()))
            except OSError:
                continue


def _managed_executable(engine_id: str, engines_dir: Path) -> Path | None:
    """Check whether ``engine_id`` has a managed install directly inside ``engines_dir``."""
    root = engines_dir / engine_id
    if not root.exists():
        return None
    if engine_id in {"vllm", "sglang"}:
        py = root / ".venv" / "bin" / "python"
        return py if py.is_file() else None

    names_map: dict[str, tuple[str, ...]] = {
        "llama.cpp": ("llama-server.exe", "llama-server"),
        "ik_llama.cpp": ("ik-llama-server.exe", "llama-server.exe", "ik-llama-server", "llama-server"),
        "strata": ("strata-server.exe", "strata-server", "strata.exe", "strata"),
        "ollama": ("ollama.exe", "ollama"),
    }
    names = names_map.get(engine_id, ())
    for name in names:
        direct = root / name
        if _is_safe_executable(direct):
            return direct
    for name in names:
        try:
            for found in root.rglob(name):
                if _is_safe_executable(found):
                    return found
        except OSError:
            continue
    return None


def _standard_system_dirs() -> list[Path]:
    """Build standard OS install locations where local engines are commonly placed."""
    dirs: list[Path] = []
    home = Path.home()

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        user_prof = os.environ.get("USERPROFILE") or str(home)
        prog_files = os.environ.get("ProgramFiles") or r"C:\Program Files"
        dirs.extend(
            [
                Path(local_app) / "Programs" / "Ollama",
                Path(local_app) / "AdrianServe" / "engines",
                Path(user_prof) / ".adrianserve" / "engines",
                Path(local_app) / "llama.cpp",
                Path(user_prof) / "llama.cpp",
                Path(prog_files) / "llama.cpp",
                Path(local_app) / "ik_llama.cpp",
                Path(user_prof) / "ik_llama.cpp",
                Path(local_app) / "Strata",
                Path(user_prof) / "Strata",
                Path(prog_files) / "Strata",
                Path(user_prof) / "scoop" / "shims",
                Path(user_prof) / "scoop" / "apps" / "llama.cpp" / "current",
                Path(user_prof) / "scoop" / "apps" / "ollama" / "current",
                Path(local_app) / "Microsoft" / "WinGet" / "Links",
            ]
        )
        winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            try:
                for sub in winget_pkgs.iterdir():
                    if sub.is_dir() and any(
                        kw in sub.name.lower() for kw in ("llama", "ollama", "strata", "ggml")
                    ):
                        dirs.append(sub)
            except OSError:
                pass
    elif sys.platform == "darwin":
        dirs.extend(
            [
                Path("/opt/homebrew/bin"),
                Path("/usr/local/bin"),
                home / ".local" / "bin",
                Path("/Applications/Ollama.app/Contents/Resources"),
                home / ".local" / "share" / "adrianserve" / "engines",
                home / "llama.cpp",
                home / "ik_llama.cpp",
                home / "Strata",
            ]
        )
    else:
        dirs.extend(
            [
                Path("/usr/local/bin"),
                Path("/usr/bin"),
                home / ".local" / "bin",
                home / ".local" / "share" / "adrianserve" / "engines",
                Path("/opt/llama.cpp"),
                Path("/opt/strata"),
                home / "llama.cpp",
                home / "ik_llama.cpp",
                home / "Strata",
            ]
        )

    return dirs


def _probe_path_commands() -> dict[str, Path]:
    """Probe executables available directly on ``PATH`` via ``shutil.which``."""
    found: dict[str, Path] = {}
    cmd_map: list[tuple[str, str]] = [
        ("ik-llama-server", "ik_llama.cpp"),
        ("llama-server", "llama.cpp"),
        ("strata-server", "strata"),
        ("strata", "strata"),
        ("ollama", "ollama"),
    ]
    for cmd, eid in cmd_map:
        if eid in found:
            continue
        hit = shutil.which(cmd)
        if hit:
            p = Path(hit)
            if _is_safe_executable(p):
                if eid == "llama.cpp" and (
                    "ik_llama" in str(p.parent).lower() or "ik-llama" in str(p.parent).lower()
                ):
                    found.setdefault("ik_llama.cpp", p.resolve())
                else:
                    found[eid] = p.resolve()

    if not sys.platform.startswith("win"):
        for mod_cmd in ("vllm", "sglang"):
            hit = shutil.which(mod_cmd)
            if hit:
                p = Path(hit).resolve()
                for py_name in ("python3", "python"):
                    py_sib = p.parent / py_name
                    if _is_safe_executable(py_sib):
                        found[mod_cmd] = py_sib
                        break
    return found


def scan_local_engines(
    engines_dir: Path,
    *,
    extra_dirs: list[str] | None = None,
    include_system: bool = True,
    existing_paths: dict[str, str] | None = None,
) -> dict[str, EngineDiscovery]:
    """Discover locally installed inference engine executables.

    Priority per engine:
    1. Managed installs inside ``engines_dir`` (``source="managed"``)
    2. Explicit ``extra_dirs`` scan results (``source="scanned"``)
    3. Valid persisted ``existing_paths`` (``source="scanned"``)
    4. System ``PATH`` & well-known OS install locations (``source="system"``)
    """
    discoveries: dict[str, EngineDiscovery] = {}

    builtin_ids = ("llama.cpp", "ik_llama.cpp", "strata", "ollama", "vllm", "sglang")
    for eid in builtin_ids:
        managed = _managed_executable(eid, engines_dir)
        if managed is not None:
            discoveries[eid] = EngineDiscovery(
                engine_id=eid,
                executable_path=str(managed.resolve()),
                source="managed",
            )

    if extra_dirs:
        scanned_candidates: dict[str, list[tuple[int, Path]]] = {}
        for raw_dir in extra_dirs:
            raw_s = str(raw_dir).strip()
            if not raw_s or _UNSAFE_PATH_RE.search(raw_s):
                continue
            target = Path(raw_s).expanduser()
            _collect_from_dir(target, max_depth=4, candidates=scanned_candidates)
        for eid, items in scanned_candidates.items():
            if eid in discoveries or not items:
                continue
            items.sort(key=lambda pair: (pair[0], len(str(pair[1]))))
            discoveries[eid] = EngineDiscovery(
                engine_id=eid,
                executable_path=str(items[0][1]),
                source="scanned",
            )

    if existing_paths:
        for eid, raw_exe in existing_paths.items():
            if eid in discoveries or not raw_exe:
                continue
            p = Path(str(raw_exe)).expanduser()
            if _is_safe_executable(p):
                discoveries[eid] = EngineDiscovery(
                    engine_id=eid,
                    executable_path=str(p.resolve()),
                    source="scanned",
                )

    if include_system:
        path_hits = _probe_path_commands()
        for eid, exe in path_hits.items():
            if eid not in discoveries:
                discoveries[eid] = EngineDiscovery(
                    engine_id=eid,
                    executable_path=str(exe),
                    source="system",
                )

        sys_candidates: dict[str, list[tuple[int, Path]]] = {}
        for std_dir in _standard_system_dirs():
            _collect_from_dir(std_dir, max_depth=3, candidates=sys_candidates)
        for eid, items in sys_candidates.items():
            if eid in discoveries or not items:
                continue
            items.sort(key=lambda pair: (pair[0], len(str(pair[1]))))
            discoveries[eid] = EngineDiscovery(
                engine_id=eid,
                executable_path=str(items[0][1]),
                source="system",
            )

    return discoveries
