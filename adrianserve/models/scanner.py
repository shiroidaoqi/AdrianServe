"""Zero-copy local model weight scanner, GGUF header validator, and registry store."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from adrianserve.config.models import ModelRecord

_GGUF_MAGIC = b"GGUF"
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(IQ[1-4]_[A-Z0-9]+|Q[2-8]_[A-Z0-9_]+|F16|BF16|FP8|FP16)",
    re.IGNORECASE,
)
_SKIP_SCAN_DIRS = frozenset(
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

# GGUF value type tags
_GGUF_TYPE_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


class GgufHeaderInfo(BaseModel):
    """Parsed GGUF file header & preview metadata."""

    valid: bool
    version: int = 0
    tensor_count: int = 0
    kv_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def _read_gguf_str(fh: Any) -> str:
    raw_len = fh.read(8)
    if len(raw_len) < 8:
        raise EOFError("Truncated GGUF string length")
    (length,) = struct.unpack("<Q", raw_len)
    if length > 1_048_576:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = fh.read(length)
    if len(raw) < length:
        raise EOFError("Truncated GGUF string data")
    return raw.decode("utf-8", errors="replace")


def _skip_or_read_gguf_value(fh: Any, val_type: int, *, depth: int = 0) -> Any:
    if depth > 4:
        raise ValueError("Nested GGUF array depth exceeded")
    if val_type in _GGUF_TYPE_SIZES:
        size = _GGUF_TYPE_SIZES[val_type]
        raw = fh.read(size)
        if len(raw) < size:
            raise EOFError("Truncated GGUF scalar")
        if val_type == 4:
            return struct.unpack("<I", raw)[0]
        if val_type == 5:
            return struct.unpack("<i", raw)[0]
        if val_type == 7:
            return bool(raw[0])
        if val_type == 10:
            return struct.unpack("<Q", raw)[0]
        return None
    if val_type == 8:  # string
        return _read_gguf_str(fh)
    if val_type == 9:  # array
        hdr = fh.read(12)
        if len(hdr) < 12:
            raise EOFError("Truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if count > 200_000:
            raise ValueError("Array too large to parse")
        # Fast-skip fixed-size scalar arrays (such as tokenizer vocab merges)
        if elem_type in _GGUF_TYPE_SIZES and count > 32:
            fh.seek(count * _GGUF_TYPE_SIZES[elem_type], os.SEEK_CUR)
            return f"<array[{count}]>"
        if count > 64:
            for _ in range(count):
                _skip_or_read_gguf_value(fh, elem_type, depth=depth + 1)
            return f"<array[{count}]>"
        return [_skip_or_read_gguf_value(fh, elem_type, depth=depth + 1) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type: {val_type}")


def parse_gguf_header(path: Path | str, *, max_kv_preview: int = 40) -> GgufHeaderInfo:
    """Validate GGUF magic header and extract version + lightweight metadata preview."""
    file_path = Path(path)
    try:
        with file_path.open("rb") as fh:
            magic = fh.read(4)
            if magic != _GGUF_MAGIC:
                return GgufHeaderInfo(
                    valid=False,
                    error=f"Invalid GGUF magic header: {magic!r}",
                )
            hdr = fh.read(20)
            if len(hdr) < 20:
                return GgufHeaderInfo(valid=False, error="Truncated GGUF header.")
            version, tensor_count, kv_count = struct.unpack("<IQQ", hdr)
            if version not in (1, 2, 3):
                return GgufHeaderInfo(
                    valid=False,
                    version=version,
                    error=f"Unsupported GGUF version: {version}",
                )

            meta: dict[str, Any] = {}
            limit = min(kv_count, max_kv_preview)
            for _ in range(limit):
                key = _read_gguf_str(fh)
                raw_type = fh.read(4)
                if len(raw_type) < 4:
                    break
                (val_type,) = struct.unpack("<I", raw_type)
                val = _skip_or_read_gguf_value(fh, val_type)
                if (
                    val is not None
                    and not str(val).startswith("<array[")
                    and (
                        key.startswith("general.")
                        or key.endswith(
                            (
                                ".context_length",
                                ".block_count",
                                ".embedding_length",
                                ".attention.head_count_kv",
                            )
                        )
                    )
                ):
                    meta[key] = val

            return GgufHeaderInfo(
                valid=True,
                version=version,
                tensor_count=tensor_count,
                kv_count=kv_count,
                metadata=meta,
            )
    except (OSError, EOFError, ValueError, struct.error) as exc:
        return GgufHeaderInfo(valid=False, error=str(exc))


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


def default_cache_directories() -> list[Path]:
    """Return optional standard local model cache directories if they exist."""
    home = Path.home()
    candidates: list[Path] = []

    for env_key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "MODELSCOPE_CACHE", "LMSTUDIO_MODELS_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(raw).expanduser()
            candidates.append(p)
            if env_key == "HF_HOME":
                candidates.append(p / "hub")

    candidates.extend(
        [
            home / ".cache" / "huggingface" / "hub",
            home / ".cache" / "modelscope" / "hub",
            home / ".lmstudio" / "models",
            home / ".cache" / "lm-studio" / "models",
            home / ".strata" / "models",
            home / "jan" / "models",
            home / ".cache" / "llama.cpp",
            home / ".adrianserve" / "models",
            home / "models",
            home / "Models",
        ]
    )

    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        roaming_app = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
        candidates.extend(
            [
                local_app / "Strata" / "models",
                local_app / "AdrianServe" / "models",
                roaming_app / "Jan" / "data" / "models",
                local_app / "nomic.ai" / "GPT4All",
            ]
        )
    else:
        candidates.extend(
            [
                home / ".local" / "share" / "strata" / "models",
                home / ".local" / "share" / "adrianserve" / "models",
                home / ".local" / "share" / "jan" / "data" / "models",
            ]
        )

    out: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        try:
            if p.exists() and p.is_dir():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(rp)
        except OSError:
            continue
    return out


def default_ollama_models_dirs() -> list[Path]:
    """Return existing Ollama models root directories (containing manifests/ & blobs/)."""
    home = Path.home()
    candidates: list[Path] = []
    env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(home / ".ollama" / "models")
    if os.name != "nt":
        candidates.append(Path("/usr/share/ollama/.ollama/models"))

    out: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        try:
            if (p / "manifests").is_dir() and (p / "blobs").is_dir():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(rp)
        except OSError:
            continue
    return out


def _walk_bounded(root: Path, *, max_depth: int = 6) -> list[tuple[Path, list[str]]]:
    """Safely walk ``root`` up to ``max_depth`` levels without following symlink loops."""
    results: list[tuple[Path, list[str]]] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    seen_dirs: set[Path] = set()

    while stack:
        current, depth = stack.pop()
        try:
            resolved = current.resolve()
        except OSError:
            continue
        if resolved in seen_dirs:
            continue
        seen_dirs.add(resolved)

        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError:
            continue

        file_names: list[str] = []
        subdirs: list[Path] = []
        for entry in entries:
            try:
                if entry.is_file(follow_symlinks=False):
                    file_names.append(entry.name)
                elif (
                    entry.is_dir(follow_symlinks=False)
                    and depth < max_depth
                    and entry.name.lower() not in _SKIP_SCAN_DIRS
                ):
                    subdirs.append(Path(entry.path))
            except OSError:
                continue

        if file_names:
            results.append((current, sorted(file_names)))
        for sub in sorted(subdirs, reverse=True):
            stack.append((sub, depth + 1))

    return results


class LocalWeightScanner:
    """Scans local directories for GGUF/Safetensors weights without copying and registers them."""

    def __init__(self, registry_path: Path | str) -> None:
        self.registry_path = Path(registry_path).expanduser().resolve()

    def load_registry(self) -> list[ModelRecord]:
        """Load all registered local ``ModelRecord`` entries."""
        if not self.registry_path.exists():
            return []
        with self.registry_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, list):
            return []
        return [ModelRecord.model_validate(item) for item in raw]

    def save_registry(self, records: list[ModelRecord]) -> None:
        """Atomically persist the local model registry."""
        _atomic_write_json(
            self.registry_path,
            [rec.model_dump(mode="json") for rec in records],
        )

    def register_record(self, record: ModelRecord) -> tuple[list[ModelRecord], bool]:
        """Insert or update a ``ModelRecord`` in ``models_registry.json``."""
        records = self.load_registry()
        for idx, existing in enumerate(records):
            if existing.id == record.id or (
                existing.local_path
                and record.local_path
                and Path(existing.local_path).resolve() == Path(record.local_path).resolve()
            ):
                records[idx] = record
                self.save_registry(records)
                return records, False
        records.append(record)
        self.save_registry(records)
        return records, True

    def remove_record(
        self,
        model_id: str,
        *,
        delete_files: bool = False,
    ) -> ModelRecord | None:
        """Remove a registered local model record and optionally delete its weight files."""
        records = self.load_registry()
        removed: ModelRecord | None = None
        kept: list[ModelRecord] = []
        for rec in records:
            if rec.id == model_id and removed is None:
                removed = rec
            else:
                kept.append(rec)
        if removed is None:
            return None

        self.save_registry(kept)

        if delete_files and removed.format != "byo":
            home_resolved = Path.home().resolve()
            reg_root = self.registry_path.parent.resolve()
            candidate_files: set[Path] = set()
            for sp in removed.shards:
                if sp:
                    candidate_files.add(Path(sp).expanduser().resolve())
            if removed.mmproj_path:
                candidate_files.add(Path(removed.mmproj_path).expanduser().resolve())

            if removed.local_path:
                lp = Path(removed.local_path).expanduser().resolve()
                if (
                    removed.format == "safetensors"
                    and lp.is_dir()
                    and lp not in {home_resolved, reg_root, lp.anchor}
                    and (lp / "config.json").exists()
                ):
                    shutil.rmtree(lp, ignore_errors=True)
                elif lp.is_file():
                    candidate_files.add(lp)

            touched_dirs: set[Path] = set()
            for fp in candidate_files:
                if fp.exists() and fp.is_file():
                    touched_dirs.add(fp.parent)
                    with contextlib.suppress(OSError):
                        fp.unlink(missing_ok=True)
                    part_fp = fp.with_name(f"{fp.name}.part")
                    with contextlib.suppress(OSError):
                        part_fp.unlink(missing_ok=True)

            for d in touched_dirs:
                if d.exists() and d.is_dir() and d not in {home_resolved, reg_root, Path(d.anchor)}:
                    with contextlib.suppress(OSError):
                        if not any(d.iterdir()):
                            d.rmdir()

        return removed

    def scan(
        self,
        directories: list[Path | str],
        *,
        include_known_caches: bool = False,
        register: bool = True,
    ) -> tuple[list[ModelRecord], int]:
        """Scan directories or direct file paths without copying, verify GGUFs, and register."""
        roots: list[Path] = []
        seen_roots: set[Path] = set()

        def _append_root(raw: Path | str) -> None:
            raw_s = str(raw).strip()
            if not raw_s:
                return
            try:
                rp = Path(raw_s).expanduser().resolve()
            except OSError:
                return
            if rp not in seen_roots:
                seen_roots.add(rp)
                roots.append(rp)

        for d in directories:
            _append_root(d)
        if include_known_caches:
            for c in default_cache_directories():
                _append_root(c)

        found: list[ModelRecord] = []
        seen_paths: set[Path] = set()

        for root in roots:
            try:
                if not root.exists():
                    continue
            except OSError:
                continue

            # Collect GGUFs & Safetensors directories
            shard_groups: dict[Path, list[tuple[int, Path]]] = {}
            single_ggufs: list[Path] = []
            mmproj_by_dir: dict[Path, Path] = {}
            st_dirs: dict[Path, list[Path]] = {}

            if root.is_file():
                low = root.name.lower()
                dp = root.parent
                if low.endswith(".gguf") and "mmproj" not in low:
                    with contextlib.suppress(OSError):
                        for sibling in sorted(dp.iterdir()):
                            if (
                                sibling.is_file()
                                and sibling.name.lower().endswith(".gguf")
                                and "mmproj" in sibling.name.lower()
                            ):
                                mmproj_by_dir.setdefault(dp, sibling)
                                break
                    m = _SHARD_RE.match(root.name)
                    if m:
                        stem = m.group("stem")
                        with contextlib.suppress(OSError):
                            for sibling in sorted(dp.iterdir()):
                                sm = _SHARD_RE.match(sibling.name)
                                if sm and sm.group("stem").lower() == stem.lower():
                                    shard_groups.setdefault(dp / stem, []).append(
                                        (int(sm.group("idx")), sibling)
                                    )
                        if not shard_groups:
                            single_ggufs.append(root)
                    else:
                        single_ggufs.append(root)
                elif low.endswith(".safetensors") and (dp / "config.json").is_file():
                    with contextlib.suppress(OSError):
                        st_dirs[dp] = sorted(
                            p for p in dp.iterdir() if p.is_file() and p.name.lower().endswith(".safetensors")
                        )
            elif root.is_dir():
                for dp, filenames in _walk_bounded(root, max_depth=6):
                    for fname in filenames:
                        low = fname.lower()
                        if low.endswith((".part", ".tmp")):
                            continue
                        fpath = dp / fname
                        if low.endswith(".gguf"):
                            if "mmproj" in low:
                                mmproj_by_dir.setdefault(dp, fpath)
                                continue
                            m = _SHARD_RE.match(fname)
                            if m:
                                stem_key = dp / m.group("stem")
                                shard_groups.setdefault(stem_key, []).append(
                                    (int(m.group("idx")), fpath)
                                )
                            else:
                                single_ggufs.append(fpath)
                        elif low.endswith(".safetensors"):
                            st_dirs.setdefault(dp, []).append(fpath)

            # Process single GGUFs
            for gpath in single_ggufs:
                try:
                    resolved = gpath.resolve()
                except OSError:
                    continue
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                hdr = parse_gguf_header(resolved)
                if not hdr.valid:
                    continue
                mmproj = mmproj_by_dir.get(resolved.parent)
                rec = self._build_gguf_record(
                    primary_path=resolved,
                    shards=[str(resolved)],
                    total_bytes=resolved.stat().st_size + (mmproj.stat().st_size if mmproj else 0),
                    hdr=hdr,
                    mmproj=mmproj,
                )
                found.append(rec)

            # Process multi-part GGUF shards
            for stem_key, shard_items in sorted(shard_groups.items()):
                shard_items.sort(key=lambda item: item[0])
                try:
                    primary = shard_items[0][1].resolve()
                except OSError:
                    continue
                if primary in seen_paths:
                    continue
                seen_paths.add(primary)
                hdr = parse_gguf_header(primary)
                if not hdr.valid:
                    continue
                shard_paths = [p.resolve() for _, p in shard_items]
                mmproj = mmproj_by_dir.get(primary.parent)
                total_bytes = sum(p.stat().st_size for p in shard_paths) + (
                    mmproj.stat().st_size if mmproj else 0
                )
                rec = self._build_gguf_record(
                    primary_path=primary,
                    shards=[str(p) for p in shard_paths],
                    total_bytes=total_bytes,
                    hdr=hdr,
                    mmproj=mmproj,
                    display_name=stem_key.name,
                )
                found.append(rec)

            # Process Safetensors directories (only if config.json exists alongside)
            for st_dir, st_files in sorted(st_dirs.items()):
                if not (st_dir / "config.json").exists():
                    continue
                resolved_dir = st_dir.resolve()
                if resolved_dir in seen_paths:
                    continue
                seen_paths.add(resolved_dir)
                total_bytes = sum(p.stat().st_size for p in st_files)
                rec_id = f"local-st-{resolved_dir.name.lower()}"
                found.append(
                    ModelRecord(
                        id=rec_id,
                        name=resolved_dir.name,
                        source="local",
                        local_path=str(resolved_dir),
                        format="safetensors",
                        quant="BF16",
                        size_bytes=total_bytes,
                        shards=[str(p.resolve()) for p in sorted(st_files)],
                        verified=True,
                        metadata={"file_count": len(st_files)},
                    )
                )

        if include_known_caches:
            for ollama_root in default_ollama_models_dirs():
                found.extend(self._scan_ollama_root(ollama_root, seen_paths))

        added = 0
        if register and found:
            for rec in found:
                _, was_added = self.register_record(rec)
                if was_added:
                    added += 1
        return found, added

    @staticmethod
    def _resolve_ollama_blob(blobs_dir: Path, digest: str) -> Path | None:
        clean = digest.strip()
        if not clean:
            return None
        cand_names = [clean.replace(":", "-"), clean]
        for cname in cand_names:
            p = (blobs_dir / cname).resolve()
            try:
                p.relative_to(blobs_dir.resolve())
            except ValueError:
                continue
            if p.is_file():
                return p
        return None

    def _scan_ollama_root(
        self,
        ollama_root: Path,
        seen_paths: set[Path],
    ) -> list[ModelRecord]:
        """Discover locally stored Ollama GGUF blob weights via Ollama manifest JSON files."""
        manifests_dir = ollama_root / "manifests"
        blobs_dir = ollama_root / "blobs"
        if not manifests_dir.is_dir() or not blobs_dir.is_dir():
            return []

        found: list[ModelRecord] = []
        for dp, filenames in _walk_bounded(manifests_dir, max_depth=5):
            for fname in filenames:
                mpath = dp / fname
                try:
                    data = json.loads(mpath.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(data, dict):
                    continue
                layers = data.get("layers")
                if not isinstance(layers, list):
                    continue

                model_blob: Path | None = None
                mmproj_blob: Path | None = None
                for layer in layers:
                    if not isinstance(layer, dict):
                        continue
                    mtype = str(layer.get("mediaType") or "")
                    digest = str(layer.get("digest") or "")
                    if mtype == "application/vnd.ollama.image.model":
                        model_blob = self._resolve_ollama_blob(blobs_dir, digest)
                    elif mtype == "application/vnd.ollama.image.projector":
                        mmproj_blob = self._resolve_ollama_blob(blobs_dir, digest)

                if model_blob is None or model_blob in seen_paths:
                    continue
                hdr = parse_gguf_header(model_blob)
                if not hdr.valid:
                    continue
                seen_paths.add(model_blob)

                rel_parts = mpath.relative_to(manifests_dir).parts
                if len(rel_parts) >= 2:
                    tag_label = f"{rel_parts[-2]}:{rel_parts[-1]}"
                else:
                    tag_label = fname
                slug = re.sub(r"[^a-z0-9]+", "-", tag_label.lower()).strip("-") or "ollama-model"
                total_bytes = model_blob.stat().st_size + (
                    mmproj_blob.stat().st_size if mmproj_blob else 0
                )
                q_match = _QUANT_RE.search(tag_label)
                quant = q_match.group(1).upper() if q_match else "GGUF"
                found.append(
                    ModelRecord(
                        id=f"local-ollama-{slug}",
                        name=f"Ollama · {tag_label}",
                        source="local",
                        local_path=str(model_blob),
                        format="gguf",
                        quant=quant,
                        size_bytes=total_bytes,
                        shards=[str(model_blob)],
                        has_mmproj=mmproj_blob is not None,
                        mmproj_path=str(mmproj_blob) if mmproj_blob else None,
                        verified=True,
                        metadata={
                            "discovered_from": "ollama",
                            "ollama_tag": tag_label,
                            **hdr.metadata,
                        },
                    )
                )
        return found

    @staticmethod
    def _build_gguf_record(
        *,
        primary_path: Path,
        shards: list[str],
        total_bytes: int,
        hdr: GgufHeaderInfo,
        mmproj: Path | None,
        display_name: str | None = None,
    ) -> ModelRecord:
        name = display_name or primary_path.stem
        q_match = _QUANT_RE.search(primary_path.name)
        quant = q_match.group(1).upper() if q_match else "UNKNOWN"
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "local-model"
        return ModelRecord(
            id=f"local-{slug}",
            name=str(hdr.metadata.get("general.name") or name),
            source="local",
            local_path=str(primary_path),
            format="gguf",
            quant=quant,
            size_bytes=total_bytes,
            shards=shards,
            has_mmproj=mmproj is not None,
            mmproj_path=str(mmproj.resolve()) if mmproj else None,
            verified=True,
            metadata={
                "gguf_version": hdr.version,
                "tensor_count": hdr.tensor_count,
                "kv_count": hdr.kv_count,
                **hdr.metadata,
            },
        )
