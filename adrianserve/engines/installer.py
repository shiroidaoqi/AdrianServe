"""Async engine installer with SHA-256 verification, anti-zip-slip extraction, and uv venv isolation."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import aiohttp

from adrianserve.engines.base import EngineAdapter, ReleaseArtifact
from adrianserve.models.fast_download import (
    DownloadProgress,
    create_fast_session,
    fast_download_file,
)

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class ChecksumMismatchError(ValueError):
    """Raised when a downloaded archive fails SHA-256 verification."""


class UnsafeArchiveError(ValueError):
    """Raised when an archive contains path traversal (zip-slip) or unsafe symlinks."""


_EXECUTABLE_NAMES = frozenset({"llama-server", "ik-llama-server", "strata-server", "strata"})


def _is_within_directory(base: Path, target: Path) -> bool:
    base_resolved = base.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(base_resolved)
        return True
    except ValueError:
        return False


def _apply_extracted_permissions(dest: Path, unix_mode: int | None = None) -> None:
    """Restore readable/executable permissions on POSIX for extracted engine binaries."""
    if os.name == "nt":
        return
    mode = ((unix_mode & 0o755) | 0o600) if unix_mode else 0o644
    if dest.name in _EXECUTABLE_NAMES:
        mode |= 0o755
    try:
        os.chmod(dest, mode)
    except OSError:
        pass


def safe_extract_zip(archive_path: Path, target_dir: Path) -> list[Path]:
    """Safely extract a zip archive into ``target_dir``, rejecting zip-slip traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_name = member.filename.replace("\\", "/")
            if member_name.startswith("/") or re.match(r"^[A-Za-z]:", member_name):
                raise UnsafeArchiveError(f"Absolute path rejected in zip: {member.filename!r}")
            dest = (target_dir / member_name).resolve()
            if not _is_within_directory(target_dir, dest):
                raise UnsafeArchiveError(f"Zip-slip path traversal rejected: {member.filename!r}")
            # Reject symlinks in zip external_attr (Unix symlink mode 0o120000)
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise UnsafeArchiveError(f"Symlink entry rejected in zip: {member.filename!r}")
            if member.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            _apply_extracted_permissions(dest, (member.external_attr >> 16) & 0o777)
            extracted.append(dest)
    return extracted


def safe_extract_tar(archive_path: Path, target_dir: Path) -> list[Path]:
    """Safely extract a tar/tar.gz/tar.xz archive into ``target_dir``, rejecting traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            member_name = member.name.replace("\\", "/")
            if member_name.startswith("/") or re.match(r"^[A-Za-z]:", member_name):
                raise UnsafeArchiveError(f"Absolute path rejected in tar: {member.name!r}")
            dest = (target_dir / member_name).resolve()
            if not _is_within_directory(target_dir, dest):
                raise UnsafeArchiveError(f"Tar path traversal rejected: {member.name!r}")
            if member.issym() or member.islnk():
                raise UnsafeArchiveError(f"Symlink/hardlink rejected in tar: {member.name!r}")
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            _apply_extracted_permissions(dest, member.mode)
            extracted.append(dest)
    return extracted


def rewrite_mirror_url(
    url: str,
    *,
    mirror_region: str = "auto",
    github_mirror: str | None = None,
) -> str:
    """Optionally rewrite GitHub release URLs through a user-configured mirror."""
    if github_mirror and url.startswith("https://github.com/"):
        base = github_mirror.rstrip("/")
        return f"{base}/{url}"
    return url


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class EngineInstaller:
    """Downloads, verifies, and safely installs inference engines into ``engines_dir``."""

    def __init__(
        self,
        engines_dir: Path | str,
        *,
        proxy_url: str | None = None,
        mirror_region: str = "auto",
        github_mirror: str | None = None,
        connections: int = 6,
    ) -> None:
        self.engines_dir = Path(engines_dir).expanduser().resolve()
        self.engines_dir.mkdir(parents=True, exist_ok=True)
        self.proxy_url = proxy_url
        self.mirror_region = mirror_region
        self.github_mirror = github_mirror
        self.connections = max(1, min(16, int(connections or 6)))
        self._raw_asset_urls: dict[str, str] = {}

    async def _emit(self, cb: ProgressCallback | None, event: dict[str, Any]) -> None:
        if cb is None:
            return
        res = cb(event)
        if res is not None:
            await res

    def _asset_to_tuple(
        self, asset: dict[str, Any], default_sha: str | None = None
    ) -> tuple[str, str, str | None]:
        raw_url = str(asset["browser_download_url"])
        dl_url = rewrite_mirror_url(
            raw_url, mirror_region=self.mirror_region, github_mirror=self.github_mirror
        )
        if dl_url != raw_url:
            self._raw_asset_urls[dl_url] = raw_url
        digest: str | None = default_sha
        raw_digest = asset.get("digest")
        if isinstance(raw_digest, str) and raw_digest.startswith("sha256:"):
            digest = raw_digest.split(":", 1)[1].strip().lower()
        return dl_url, str(asset["name"]), digest

    def _find_matching_assets_in_release(
        self,
        release_data: dict[str, Any],
        artifact: ReleaseArtifact,
        pattern: re.Pattern[str],
    ) -> tuple[tuple[str, str, str | None], list[tuple[str, str, str | None]]] | None:
        assets = release_data.get("assets") or []
        chosen: dict[str, Any] | None = None
        for asset in assets:
            name = str(asset.get("name", ""))
            if pattern.search(name):
                chosen = asset
                break
        if chosen is None:
            return None

        primary = self._asset_to_tuple(chosen, default_sha=artifact.sha256)
        companions: list[tuple[str, str, str | None]] = []

        if (
            artifact.engine_id == "llama.cpp"
            and artifact.backend == "cuda"
            and artifact.platform.startswith("win")
        ):
            cuda_match = re.search(r"cuda-([0-9.]+)", str(chosen.get("name", "")), re.IGNORECASE)
            exact_cudart = (
                re.compile(
                    rf"^cudart-llama-bin-win-cuda-{re.escape(cuda_match.group(1))}-x64\.zip$",
                    re.IGNORECASE,
                )
                if cuda_match
                else None
            )
            fallback_cudart = re.compile(
                r"^cudart-llama-bin-win-cuda-.*-x64\.zip$", re.IGNORECASE
            )
            companion = None
            if exact_cudart is not None:
                companion = next(
                    (a for a in assets if exact_cudart.search(str(a.get("name", "")))),
                    None,
                )
            if companion is None:
                companion = next(
                    (a for a in assets if fallback_cudart.search(str(a.get("name", "")))),
                    None,
                )
            if companion is not None:
                companions.append(self._asset_to_tuple(companion))

        return primary, companions

    async def _resolve_github_release_assets(
        self,
        session: aiohttp.ClientSession,
        artifact: ReleaseArtifact,
    ) -> tuple[tuple[str, str, str | None], list[tuple[str, str, str | None]]]:
        """Resolve primary release asset and optional companion archives (scanning prereleases if needed)."""
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "AdrianServe/0.1"}
        gh_tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if gh_tok:
            headers["Authorization"] = f"Bearer {gh_tok}"
        pattern = re.compile(artifact.asset_pattern or ".*", re.IGNORECASE)

        async with session.get(artifact.url, headers=headers, proxy=self.proxy_url) as resp:
            if resp.status != 404:
                resp.raise_for_status()
                data = await resp.json()
                matched = self._find_matching_assets_in_release(data, artifact, pattern)
                if matched is not None:
                    return matched

        # Upstream projects such as ggml-org/llama.cpp publish binary builds as GitHub prereleases
        if artifact.url.endswith("/releases/latest"):
            list_url = f"{artifact.url.removesuffix('/latest')}?per_page=10"
            async with session.get(list_url, headers=headers, proxy=self.proxy_url) as list_resp:
                list_resp.raise_for_status()
                releases = await list_resp.json()
            if isinstance(releases, list):
                for rel in releases:
                    if not isinstance(rel, dict):
                        continue
                    matched = self._find_matching_assets_in_release(rel, artifact, pattern)
                    if matched is not None:
                        return matched

        raise FileNotFoundError(
            f"No prebuilt release binary matching {artifact.asset_pattern!r} was found on GitHub "
            f"for {artifact.engine_id}. Upstream may require building from source."
        )

    async def _resolve_github_release_asset(
        self,
        session: aiohttp.ClientSession,
        artifact: ReleaseArtifact,
    ) -> tuple[str, str, str | None]:
        """Resolve direct download URL and optional sha256 from GitHub release API."""
        primary, _companions = await self._resolve_github_release_assets(session, artifact)
        return primary

    async def _download_verify_and_extract(
        self,
        *,
        client: aiohttp.ClientSession,
        adapter: EngineAdapter,
        target_dir: Path,
        dl_url: str,
        filename: str,
        expected_sha: str | None,
        on_progress: ProgressCallback | None,
        file_index: int = 1,
        file_count: int = 1,
        pct_start: float = 0.0,
        pct_end: float = 95.0,
    ) -> str:
        archive_path = target_dir / filename
        part_path = target_dir / f"{filename}.part"
        ranges_path = target_dir / f"{filename}.part.ranges.json"
        dl_span = max(1.0, (pct_end - pct_start) - 4.0)

        await self._emit(
            on_progress,
            {
                "type": "progress",
                "engine_id": adapter.engine_id,
                "stage": "downloading",
                "filename": filename,
                "file_index": file_index,
                "file_count": file_count,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "speed_bps": 0.0,
                "eta_seconds": None,
                "connections": self.connections,
                "pct": round(pct_start, 1),
            },
        )

        async def _on_fast_progress(prog: DownloadProgress) -> None:
            total = prog.total_bytes
            downloaded = prog.downloaded_bytes
            overall_pct = (
                pct_start + (downloaded / total * dl_span)
                if total > 0
                else pct_start + dl_span * 0.5
            )
            await self._emit(
                on_progress,
                {
                    "type": "progress",
                    "engine_id": adapter.engine_id,
                    "stage": "downloading",
                    "filename": filename,
                    "file_index": file_index,
                    "file_count": file_count,
                    "downloaded_bytes": downloaded,
                    "total_bytes": total,
                    "speed_bps": round(prog.speed_bps, 1),
                    "eta_seconds": prog.eta_seconds,
                    "connections": prog.active_connections,
                    "pct": round(min(pct_end - 3.0, overall_pct), 1),
                },
            )

        fallback_url = self._raw_asset_urls.get(dl_url)
        try:
            try:
                dl_res = await fast_download_file(
                    client,
                    dl_url,
                    part_path,
                    proxy=self.proxy_url,
                    connections=self.connections,
                    on_progress=_on_fast_progress,
                )
            except (aiohttp.ClientError, TimeoutError):
                if fallback_url and fallback_url != dl_url:
                    part_path.unlink(missing_ok=True)
                    ranges_path.unlink(missing_ok=True)
                    dl_res = await fast_download_file(
                        client,
                        fallback_url,
                        part_path,
                        proxy=self.proxy_url,
                        connections=self.connections,
                        on_progress=_on_fast_progress,
                    )
                else:
                    raise
        except asyncio.CancelledError:
            part_path.unlink(missing_ok=True)
            ranges_path.unlink(missing_ok=True)
            raise

        downloaded = dl_res.downloaded_bytes
        total = dl_res.total_bytes

        await self._emit(
            on_progress,
            {
                "type": "progress",
                "engine_id": adapter.engine_id,
                "stage": "verifying",
                "filename": filename,
                "file_index": file_index,
                "file_count": file_count,
                "downloaded_bytes": downloaded,
                "total_bytes": total,
                "speed_bps": 0.0,
                "eta_seconds": 0.0,
                "pct": round(max(pct_start, pct_end - 2.0), 1),
            },
        )
        actual_sha = (await asyncio.to_thread(_sha256_file, part_path)).lower()
        if expected_sha and actual_sha != expected_sha.lower():
            part_path.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
        os.replace(part_path, archive_path)

        await self._emit(
            on_progress,
            {
                "type": "progress",
                "engine_id": adapter.engine_id,
                "stage": "extracting",
                "filename": filename,
                "file_index": file_index,
                "file_count": file_count,
                "downloaded_bytes": downloaded,
                "total_bytes": total,
                "speed_bps": 0.0,
                "eta_seconds": 0.0,
                "pct": round(max(pct_start, pct_end - 1.0), 1),
            },
        )
        if archive_path.suffix.lower() == ".zip":
            await asyncio.to_thread(safe_extract_zip, archive_path, target_dir)
        else:
            await asyncio.to_thread(safe_extract_tar, archive_path, target_dir)

        archive_path.unlink(missing_ok=True)
        return actual_sha

    async def install(
        self,
        adapter: EngineAdapter,
        artifact: ReleaseArtifact,
        *,
        on_progress: ProgressCallback | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> Path:
        """Install ``artifact`` for ``adapter`` and return the installed directory or executable."""
        target_dir = adapter.engine_dir(self.engines_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        if artifact.archive_type == "external":
            await self._emit(
                on_progress,
                {
                    "type": "complete",
                    "engine_id": adapter.engine_id,
                    "stage": "ready",
                    "pct": 100.0,
                },
            )
            return target_dir

        if artifact.archive_type == "uv_venv":
            return await self._install_uv_venv(adapter, artifact, target_dir, on_progress)

        owns_session = session is None
        client = session or create_fast_session(
            connections=self.connections,
            total_timeout=1800.0,
        )
        try:
            dl_url = artifact.url
            filename = artifact.filename or f"{adapter.engine_id}.{artifact.archive_type}"
            expected_sha = artifact.sha256
            companions: list[tuple[str, str, str | None]] = []

            if dl_url.startswith("https://api.github.com/") or artifact.asset_pattern:
                await self._emit(
                    on_progress,
                    {
                        "type": "progress",
                        "engine_id": adapter.engine_id,
                        "stage": "resolving",
                        "pct": 0.0,
                    },
                )
                primary, companions = await self._resolve_github_release_assets(
                    client, artifact
                )
                dl_url, filename, expected_sha = primary
            else:
                dl_url = rewrite_mirror_url(
                    dl_url,
                    mirror_region=self.mirror_region,
                    github_mirror=self.github_mirror,
                )

            all_archives = [(dl_url, filename, expected_sha), *companions]
            total_files = len(all_archives)
            span = 97.0 / max(1, total_files)
            actual_sha = ""
            for idx, (arch_url, arch_name, arch_sha) in enumerate(all_archives, start=1):
                pct_start = round(2.0 + (idx - 1) * span, 1)
                pct_end = round(2.0 + idx * span, 1)
                actual_sha = await self._download_verify_and_extract(
                    client=client,
                    adapter=adapter,
                    target_dir=target_dir,
                    dl_url=arch_url,
                    filename=arch_name,
                    expected_sha=arch_sha,
                    on_progress=on_progress,
                    file_index=idx,
                    file_count=total_files,
                    pct_start=pct_start,
                    pct_end=pct_end,
                )

            await self._emit(
                on_progress,
                {
                    "type": "complete",
                    "engine_id": adapter.engine_id,
                    "stage": "installed",
                    "filename": filename,
                    "file_index": total_files,
                    "file_count": total_files,
                    "pct": 100.0,
                    "sha256": actual_sha,
                },
            )
            return adapter.executable_path(self.engines_dir) or target_dir
        finally:
            if owns_session:
                await client.close()

    async def _install_uv_venv(
        self,
        adapter: EngineAdapter,
        artifact: ReleaseArtifact,
        target_dir: Path,
        on_progress: ProgressCallback | None,
    ) -> Path:
        """Install Python-based engine (such as vLLM on Linux) in an isolated uv venv."""
        if sys.platform == "win32":
            raise RuntimeError("Isolated vLLM uv venv installation is only supported on Linux.")
        uv_bin = shutil.which("uv")
        if not uv_bin:
            raise FileNotFoundError("'uv' executable is required to create an isolated engine venv.")

        venv_dir = target_dir / ".venv"
        await self._emit(
            on_progress,
            {
                "type": "progress",
                "engine_id": adapter.engine_id,
                "stage": "creating_venv",
                "pct": 15.0,
            },
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        await asyncio.to_thread(
            subprocess.run,
            [uv_bin, "venv", str(venv_dir)],
            check=True,
            capture_output=True,
            text=True,
            creationflags=creationflags,
        )
        py_bin = venv_dir / "bin" / "python"
        pkgs = artifact.pip_packages or ["vllm"]
        cmd = [uv_bin, "pip", "install", "--python", str(py_bin), *pkgs]
        if self.mirror_region == "cn":
            cmd.extend(["--index-url", "https://pypi.tuna.tsinghua.edu.cn/simple"])

        await self._emit(
            on_progress,
            {
                "type": "progress",
                "engine_id": adapter.engine_id,
                "stage": "installing_packages",
                "pct": 55.0,
            },
        )
        await asyncio.to_thread(
            subprocess.run,
            cmd,
            check=True,
            capture_output=True,
            text=True,
            creationflags=creationflags,
        )
        await self._emit(
            on_progress,
            {
                "type": "complete",
                "engine_id": adapter.engine_id,
                "stage": "installed",
                "pct": 100.0,
            },
        )
        return py_bin
