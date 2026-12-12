"""Remote repository inspector grouping GGUF/Safetensors shards and annotating ProfileSolver fits."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import aiohttp
from pydantic import BaseModel, Field

from adrianserve.catalog.solver import ModelCatalogEntry, ProfileSolver
from adrianserve.hardware.prober import HardwareProfile
from adrianserve.models.sources import DEFAULT_ENDPOINTS, SourceRouter, SourceSpec

HttpJsonFetcher = Callable[[str, dict[str, str]], Awaitable[Any]]

_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})(?P<ext>\.(?:gguf|safetensors))$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(IQ[1-4]_[A-Z0-9]+|Q[2-8]_[A-Z0-9_]+|F16|BF16|FP8|FP16)",
    re.IGNORECASE,
)
_PARAMS_RE = re.compile(r"(\d+(?:\.\d+)?)B", re.IGNORECASE)


class InspectedFile(BaseModel):
    """Single remote file inside a model variant."""

    path: str
    size_bytes: int = 0
    sha256: str | None = None


class InspectedVariant(BaseModel):
    """Grouped downloadable variant (single GGUF, sharded GGUF, or Safetensors set)."""

    name: str
    quant: str
    format: Literal["gguf", "safetensors", "strata"]
    total_bytes: int
    shards: list[str] = Field(default_factory=list)
    files: list[InspectedFile] = Field(default_factory=list)
    has_mmproj: bool = False
    mmproj_file: str | None = None
    fit_tier: Literal["green", "yellow", "red"] = "yellow"
    estimated_vram_mib: int = 0
    reason: str = ""


class InspectedRepo(BaseModel):
    """Inspection summary for a Hugging Face or ModelScope repository."""

    source: str
    repo_id: str
    license_spdx: str = "UNKNOWN"
    gated: bool = False
    variants: list[InspectedVariant] = Field(default_factory=list)


class SearchedRepo(BaseModel):
    """Lightweight search result item for Hugging Face / HF-Mirror / ModelScope."""

    source: str
    repo_id: str
    name: str
    downloads: int = 0
    likes: int = 0
    license_spdx: str = "UNKNOWN"
    tags: list[str] = Field(default_factory=list)


def _extract_quant(name: str) -> str:
    match = _QUANT_RE.search(name)
    if match:
        return match.group(1).upper()
    return "UNKNOWN"


def _infer_model_spec(repo_id: str, variant_bytes: int, quant: str) -> ModelCatalogEntry:
    """Synthesize a ``ModelCatalogEntry`` from repo name and file size for ProfileSolver."""
    m = _PARAMS_RE.search(repo_id)
    params_b = float(m.group(1)) if m else max(1.0, round((variant_bytes / 1e9) * (8.0 / 4.85), 1))
    is_moe = "moe" in repo_id.lower() or "a3b" in repo_id.lower() or "mixtral" in repo_id.lower()
    active_b = round(params_b * 0.15, 1) if is_moe else params_b
    layers = 32 if params_b <= 9 else (48 if params_b <= 35 else 64)
    return ModelCatalogEntry(
        id=repo_id.lower().replace("/", "--"),
        name=repo_id.split("/")[-1],
        total_params_b=params_b,
        active_params_b=active_b,
        is_moe=is_moe,
        layers=layers,
        kv_heads=4 if is_moe else 8,
        head_dim=128,
        default_ctx=8192,
    )


class RepoInspector:
    """Inspects Hugging Face / HF-Mirror / ModelScope repos and annotates fit tiers."""

    def __init__(
        self,
        router: SourceRouter | None = None,
        solver: ProfileSolver | None = None,
        *,
        fetcher: HttpJsonFetcher | None = None,
    ) -> None:
        self.router = router or SourceRouter()
        self.solver = solver or ProfileSolver()
        self._fetcher = fetcher

    def _candidate_specs(self, source: str) -> list[SourceSpec]:
        """Return primary source spec plus automatic HF-Mirror fallback when region is auto."""
        primary = self.router.resolve_source(source)
        specs = [primary]
        if (
            primary.name == "huggingface"
            and self.router.mirror.region == "auto"
            and not self.router.mirror.custom_hf_endpoint
        ):
            specs.append(
                SourceSpec(
                    name="hf-mirror",
                    base_url=DEFAULT_ENDPOINTS["hf-mirror"],
                    proxy_url=primary.proxy_url,
                    has_auth_token=primary.has_auth_token,
                )
            )
        return specs

    @staticmethod
    def _is_retryable_upstream_error(exc: Exception) -> bool:
        if isinstance(exc, aiohttp.ClientResponseError):
            return exc.status >= 500
        return isinstance(exc, (aiohttp.ClientError, TimeoutError, OSError))

    async def _request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        proxy: str | None,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        if self._fetcher is not None:
            return await self._fetcher(url, headers)
        async with (
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=15),
                trust_env=True,
            ) as session,
            session.request(
                method,
                url,
                headers=headers,
                json=json_body,
                proxy=proxy,
            ) as resp,
        ):
            resp.raise_for_status()
            return await resp.json()

    async def _get_json(self, url: str, headers: dict[str, str], proxy: str | None) -> Any:
        return await self._request_json("GET", url, headers, proxy)

    async def search(
        self,
        source: str,
        query: str,
        *,
        limit: int = 12,
    ) -> list[SearchedRepo]:
        """Search Hugging Face / HF-Mirror / ModelScope repositories by keyword."""
        clean_query = query.strip()
        if not clean_query:
            return []

        specs = self._candidate_specs(source)
        last_exc: Exception | None = None

        for spec in specs:
            headers = self.router.auth_headers(spec.name)
            try:
                if spec.name == "modelscope":
                    url = self.router.search_url(spec.name, clean_query, limit=limit)
                    payload = {
                        "PageSize": max(1, min(int(limit), 30)),
                        "PageNumber": 1,
                        "SortBy": "Default",
                        "Name": clean_query,
                    }
                    raw = await self._request_json(
                        "PUT",
                        url,
                        {"Content-Type": "application/json", **headers},
                        spec.proxy_url,
                        json_body=payload,
                    )
                    return self._normalize_modelscope_search(raw, limit=limit)

                url = self.router.search_url(
                    spec.name, clean_query, limit=limit, filter_gguf=True
                )
                raw = await self._request_json("GET", url, headers, spec.proxy_url)
                results = self._normalize_hf_search(spec.name, raw, limit=limit)
                if not results:
                    broad_url = self.router.search_url(
                        spec.name, clean_query, limit=limit, filter_gguf=False
                    )
                    raw_broad = await self._request_json("GET", broad_url, headers, spec.proxy_url)
                    results = self._normalize_hf_search(spec.name, raw_broad, limit=limit)
                return results
            except Exception as exc:
                last_exc = exc
                if not self._is_retryable_upstream_error(exc):
                    raise

        if last_exc is not None:
            raise last_exc
        return []

    @staticmethod
    def _normalize_hf_search(
        source_name: str, raw: Any, *, limit: int = 12
    ) -> list[SearchedRepo]:
        if not isinstance(raw, list):
            return []
        items: list[SearchedRepo] = []
        for entry in raw[:limit]:
            if not isinstance(entry, dict):
                continue
            repo_id = str(entry.get("id") or entry.get("modelId") or "").strip()
            if not repo_id:
                continue
            tags_raw = [str(t) for t in (entry.get("tags") or []) if isinstance(t, str)]
            lic_tags = [t.split(":", 1)[1] for t in tags_raw if t.startswith("license:")]
            license_spdx = lic_tags[0] if lic_tags else "UNKNOWN"
            clean_tags = [t for t in tags_raw if not t.startswith("license:")][:6]
            items.append(
                SearchedRepo(
                    source=source_name,
                    repo_id=repo_id,
                    name=repo_id.split("/")[-1],
                    downloads=int(entry.get("downloads") or 0),
                    likes=int(entry.get("likes") or 0),
                    license_spdx=license_spdx,
                    tags=clean_tags,
                )
            )
        return items

    @staticmethod
    def _normalize_modelscope_search(raw: Any, *, limit: int = 12) -> list[SearchedRepo]:
        if not isinstance(raw, dict):
            return []
        data = raw.get("Data") if isinstance(raw.get("Data"), dict) else raw.get("data")
        if not isinstance(data, dict):
            return []
        model_wrap = data.get("Model") if isinstance(data.get("Model"), dict) else data.get("model")
        if not isinstance(model_wrap, dict):
            return []
        models_list = model_wrap.get("Models") if isinstance(model_wrap.get("Models"), list) else model_wrap.get("models")
        if not isinstance(models_list, list):
            return []

        items: list[SearchedRepo] = []
        for entry in models_list[:limit]:
            if not isinstance(entry, dict):
                continue
            owner = str(entry.get("Path") or entry.get("path") or "").strip()
            name_slug = str(entry.get("Name") or entry.get("name") or "").strip()
            if not owner or not name_slug:
                continue
            repo_id = f"{owner}/{name_slug}"
            display_name = str(
                entry.get("ChineseName") or entry.get("chineseName") or name_slug
            ).strip()
            tags = [str(t) for t in (entry.get("Tags") or entry.get("tags") or [])[:6] if t]
            items.append(
                SearchedRepo(
                    source="modelscope",
                    repo_id=repo_id,
                    name=display_name or name_slug,
                    downloads=int(entry.get("Downloads") or entry.get("downloads") or 0),
                    likes=int(entry.get("Stars") or entry.get("stars") or 0),
                    license_spdx=str(entry.get("License") or entry.get("license") or "UNKNOWN"),
                    tags=tags,
                )
            )
        return items

    async def inspect(
        self,
        source: str,
        repo_id: str,
        hw: HardwareProfile,
        *,
        revision: str = "main",
    ) -> InspectedRepo:
        """Fetch repo tree + metadata, group shards/mmproj, and compute ProfileSolver fits."""
        specs = self._candidate_specs(source)
        last_exc: Exception | None = None

        for spec in specs:
            headers = self.router.auth_headers(spec.name)
            meta_data: dict[str, Any] = {}
            try:
                raw_meta = await self._get_json(
                    self.router.repo_meta_url(spec.name, repo_id), headers, spec.proxy_url
                )
                if isinstance(raw_meta, dict):
                    meta_data = raw_meta
            except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
                meta_data = {}

            try:
                tree_raw = await self._get_json(
                    self.router.repo_tree_url(spec.name, repo_id, revision=revision),
                    headers,
                    spec.proxy_url,
                )
            except Exception as exc:
                last_exc = exc
                if not self._is_retryable_upstream_error(exc):
                    raise
                continue

            files = self._normalize_tree(spec.name, tree_raw)
            license_spdx, gated = self._extract_license_and_gated(spec.name, meta_data)
            variants = self._group_variants(repo_id, files, hw)

            return InspectedRepo(
                source=spec.name,
                repo_id=repo_id,
                license_spdx=license_spdx,
                gated=gated,
                variants=variants,
            )

        if last_exc is not None:
            raise last_exc
        return InspectedRepo(source=specs[0].name, repo_id=repo_id)

    @staticmethod
    def _normalize_tree(source_name: str, raw: Any) -> list[InspectedFile]:
        items: list[dict[str, Any]] = []
        if source_name == "modelscope" and isinstance(raw, dict):
            data = raw.get("Data", raw.get("data", {}))
            items = data.get("Files", []) if isinstance(data, dict) else []
        elif isinstance(raw, list):
            items = raw

        normalized: list[InspectedFile] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            entry_type = str(entry.get("type") or entry.get("Type") or "file").lower()
            if entry_type in {"directory", "tree", "dir"}:
                continue
            path = str(entry.get("path") or entry.get("Path") or "")
            if not path:
                continue
            lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
            size = int(lfs.get("size") or entry.get("size") or entry.get("Size") or 0)
            sha = lfs.get("sha256") or entry.get("sha256") or entry.get("Sha256")
            normalized.append(
                InspectedFile(path=path, size_bytes=size, sha256=str(sha) if sha else None)
            )
        return normalized

    @staticmethod
    def _extract_license_and_gated(source_name: str, meta: dict[str, Any]) -> tuple[str, bool]:
        if source_name == "modelscope":
            data = meta.get("Data", meta) if isinstance(meta.get("Data"), dict) else meta
            lic = str(data.get("License") or "UNKNOWN")
            gated = bool(data.get("Gated", False))
            return lic, gated

        gated = bool(meta.get("gated", False))
        card = meta.get("cardData") if isinstance(meta.get("cardData"), dict) else {}
        lic_val = card.get("license") or meta.get("license")
        if isinstance(lic_val, list) and lic_val:
            lic_str = str(lic_val[0])
        elif lic_val:
            lic_str = str(lic_val)
        else:
            tags = meta.get("tags", [])
            lic_tags = [str(t).split(":", 1)[1] for t in tags if str(t).startswith("license:")]
            lic_str = lic_tags[0] if lic_tags else "UNKNOWN"
        return lic_str, gated

    def _group_variants(
        self,
        repo_id: str,
        files: list[InspectedFile],
        hw: HardwareProfile,
    ) -> list[InspectedVariant]:
        mmproj_files = [f for f in files if "mmproj" in Path(f.path).name.lower() and f.path.lower().endswith(".gguf")]
        default_mmproj = mmproj_files[0].path if mmproj_files else None

        gguf_shards: dict[str, list[tuple[int, InspectedFile]]] = {}
        single_ggufs: list[InspectedFile] = []
        safetensors_files: list[InspectedFile] = []
        config_files: list[InspectedFile] = []

        for f in files:
            low = f.path.lower()
            name = Path(f.path).name
            if "mmproj" in name.lower():
                continue
            if low.endswith(".gguf"):
                m = _SHARD_RE.match(f.path)
                if m:
                    gguf_shards.setdefault(m.group("stem"), []).append((int(m.group("idx")), f))
                else:
                    single_ggufs.append(f)
            elif low.endswith(".safetensors"):
                safetensors_files.append(f)
            elif name in {"config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"}:
                config_files.append(f)

        variants: list[InspectedVariant] = []

        # Single GGUFs
        for f in single_ggufs:
            name = Path(f.path).name
            quant = _extract_quant(name)
            attached_files = [f] + ([mmproj_files[0]] if mmproj_files else [])
            total = sum(item.size_bytes for item in attached_files)
            variants.append(
                self._annotate(
                    repo_id=repo_id,
                    name=name,
                    quant=quant,
                    fmt="gguf",
                    total_bytes=total,
                    shards=[f.path],
                    files=attached_files,
                    has_mmproj=bool(default_mmproj),
                    mmproj_file=default_mmproj,
                    hw=hw,
                )
            )

        # Sharded GGUFs
        for stem, shard_list in sorted(gguf_shards.items()):
            shard_list.sort(key=lambda item: item[0])
            shard_files = [item[1] for item in shard_list]
            attached_files = shard_files + ([mmproj_files[0]] if mmproj_files else [])
            total = sum(item.size_bytes for item in attached_files)
            base_name = f"{Path(stem).name}.gguf"
            quant = _extract_quant(base_name)
            variants.append(
                self._annotate(
                    repo_id=repo_id,
                    name=base_name,
                    quant=quant,
                    fmt="gguf",
                    total_bytes=total,
                    shards=[sf.path for sf in shard_files],
                    files=attached_files,
                    has_mmproj=bool(default_mmproj),
                    mmproj_file=default_mmproj,
                    hw=hw,
                )
            )

        # Safetensors repo group
        if safetensors_files:
            all_st = sorted(safetensors_files, key=lambda item: item.path) + config_files
            total = sum(item.size_bytes for item in all_st)
            variants.append(
                self._annotate(
                    repo_id=repo_id,
                    name="Safetensors (Full Weights)",
                    quant="BF16",
                    fmt="safetensors",
                    total_bytes=total,
                    shards=[sf.path for sf in sorted(safetensors_files, key=lambda x: x.path)],
                    files=all_st,
                    has_mmproj=False,
                    mmproj_file=None,
                    hw=hw,
                )
            )

        return variants

    def _annotate(
        self,
        *,
        repo_id: str,
        name: str,
        quant: str,
        fmt: Literal["gguf", "safetensors", "strata"],
        total_bytes: int,
        shards: list[str],
        files: list[InspectedFile],
        has_mmproj: bool,
        mmproj_file: str | None,
        hw: HardwareProfile,
    ) -> InspectedVariant:
        spec = _infer_model_spec(repo_id, total_bytes, quant)
        fit = self.solver.evaluate(hw, spec, quant)
        return InspectedVariant(
            name=name,
            quant=quant,
            format=fmt,
            total_bytes=total_bytes,
            shards=shards,
            files=files,
            has_mmproj=has_mmproj,
            mmproj_file=mmproj_file,
            fit_tier=fit.fit_tier,
            estimated_vram_mib=fit.estimated_vram_mib,
            reason=fit.reason,
        )
