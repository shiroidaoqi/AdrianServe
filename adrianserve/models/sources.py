"""Three-source model hub router (Hugging Face, HF-Mirror, ModelScope) with latency probing."""

from __future__ import annotations

import time
from typing import Literal
from urllib.parse import quote

import aiohttp
from pydantic import BaseModel

from adrianserve.config.models import MirrorConfig

SourceName = Literal["huggingface", "hf-mirror", "modelscope"]

DEFAULT_ENDPOINTS: dict[str, str] = {
    "huggingface": "https://huggingface.co",
    "hf-mirror": "https://hf-mirror.com",
    "modelscope": "https://modelscope.cn",
}


class SourceSpec(BaseModel):
    """Resolved download source endpoint and headers."""

    name: SourceName
    base_url: str
    proxy_url: str | None = None
    has_auth_token: bool = False


class SourceRouter:
    """Routes model inspection and downloads across Hugging Face, HF-Mirror, and ModelScope."""

    def __init__(
        self,
        mirror: MirrorConfig | None = None,
        *,
        hf_token: str | None = None,
    ) -> None:
        self.mirror = mirror or MirrorConfig()
        self._hf_token = hf_token

    def get_base_url(self, source: str) -> str:
        """Return base URL for ``source`` respecting ``custom_hf_endpoint`` and region."""
        norm = source.strip().lower()
        if norm in {"hf", "huggingface"}:
            if self.mirror.custom_hf_endpoint:
                return self.mirror.custom_hf_endpoint.rstrip("/")
            if self.mirror.region == "cn":
                return DEFAULT_ENDPOINTS["hf-mirror"]
            return DEFAULT_ENDPOINTS["huggingface"]
        if norm in {"hf-mirror", "hfmirror"}:
            if self.mirror.custom_hf_endpoint:
                return self.mirror.custom_hf_endpoint.rstrip("/")
            return DEFAULT_ENDPOINTS["hf-mirror"]
        if norm in {"ms", "modelscope"}:
            return DEFAULT_ENDPOINTS["modelscope"]
        raise ValueError(f"Unsupported model source: {source!r}")

    def resolve_source(self, requested_source: str = "huggingface") -> SourceSpec:
        """Resolve source metadata and effective base URL."""
        norm = requested_source.strip().lower()
        if norm == "hf":
            norm = "huggingface"
        elif norm == "ms":
            norm = "modelscope"

        if norm == "huggingface" and self.mirror.region == "cn" and not self.mirror.custom_hf_endpoint:
            effective_name: SourceName = "hf-mirror"
        elif norm in {"huggingface", "hf-mirror", "modelscope"}:
            effective_name = norm  # type: ignore[assignment]
        else:
            raise ValueError(f"Unsupported model source: {requested_source!r}")

        return SourceSpec(
            name=effective_name,
            base_url=self.get_base_url(effective_name),
            proxy_url=self.mirror.proxy_url,
            has_auth_token=bool(self._hf_token and effective_name != "modelscope"),
        )

    def auth_headers(self, source: str) -> dict[str, str]:
        """Build request headers; attaches ``hf_token`` only to Hugging Face / HF-Mirror."""
        headers = {"User-Agent": "AdrianServe/0.1"}
        norm = source.strip().lower()
        if self._hf_token and norm in {"hf", "huggingface", "hf-mirror"}:
            headers["Authorization"] = f"Bearer {self._hf_token}"
        return headers

    def search_url(
        self,
        source: str,
        query: str,
        limit: int = 12,
        *,
        filter_gguf: bool = True,
    ) -> str:
        """Construct the API URL to search repositories by keyword."""
        spec = self.resolve_source(source)
        capped = max(1, min(int(limit), 30))
        if spec.name == "modelscope":
            return f"{spec.base_url}/api/v1/dolphin/models"
        q = quote(query.strip())
        filter_part = "&filter=gguf" if filter_gguf else ""
        return (
            f"{spec.base_url}/api/models?search={q}{filter_part}"
            f"&sort=downloads&direction=-1&limit={capped}"
        )

    def repo_tree_url(self, source: str, repo_id: str, revision: str = "main") -> str:
        """Construct the API URL to list repository files."""
        spec = self.resolve_source(source)
        clean_repo = repo_id.strip("/")
        if spec.name == "modelscope":
            rev = "master" if revision == "main" else revision
            return (
                f"{spec.base_url}/api/v1/models/{clean_repo}/repo/files"
                f"?Revision={quote(rev)}&Recursive=True"
            )
        return f"{spec.base_url}/api/models/{clean_repo}/tree/{quote(revision)}?recursive=true"

    def repo_meta_url(self, source: str, repo_id: str) -> str:
        """Construct the API URL for repository metadata (license, gated status)."""
        spec = self.resolve_source(source)
        clean_repo = repo_id.strip("/")
        if spec.name == "modelscope":
            return f"{spec.base_url}/api/v1/models/{clean_repo}"
        return f"{spec.base_url}/api/models/{clean_repo}"

    def file_download_url(self, source: str, repo_id: str, filepath: str, revision: str = "main") -> str:
        """Construct the direct download URL for a file inside ``repo_id``."""
        spec = self.resolve_source(source)
        clean_repo = repo_id.strip("/")
        clean_path = filepath.lstrip("/")
        encoded_path = "/".join(quote(part) for part in clean_path.split("/"))
        if spec.name == "modelscope":
            rev = "master" if revision == "main" else revision
            return f"{spec.base_url}/models/{clean_repo}/resolve/{quote(rev)}/{encoded_path}"
        return f"{spec.base_url}/{clean_repo}/resolve/{quote(revision)}/{encoded_path}"

    async def probe_latencies(
        self,
        *,
        session: aiohttp.ClientSession | None = None,
        timeout_seconds: float = 3.0,
    ) -> dict[str, float | None]:
        """Measure latency (ms) to Hugging Face, HF-Mirror, and ModelScope."""
        owns = session is None
        client = session or aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=timeout_seconds),
            trust_env=True,
        )
        results: dict[str, float | None] = {}
        try:
            for name, base in DEFAULT_ENDPOINTS.items():
                t0 = time.perf_counter()
                try:
                    async with client.head(base, proxy=self.mirror.proxy_url) as resp:
                        if resp.status < 500:
                            results[name] = round((time.perf_counter() - t0) * 1000.0, 1)
                        else:
                            results[name] = None
                except (aiohttp.ClientError, TimeoutError, OSError):
                    results[name] = None
        finally:
            if owns:
                await client.close()
        return results

    async def choose_fastest_hf_source(
        self,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> SourceSpec:
        """Select fastest HF endpoint when ``mirror.region == 'auto'``."""
        if self.mirror.region != "auto" or self.mirror.custom_hf_endpoint:
            return self.resolve_source("huggingface")
        latencies = await self.probe_latencies(session=session)
        hf_lat = latencies.get("huggingface")
        mirror_lat = latencies.get("hf-mirror")
        if mirror_lat is not None and (hf_lat is None or mirror_lat < hf_lat):
            return SourceSpec(
                name="hf-mirror",
                base_url=DEFAULT_ENDPOINTS["hf-mirror"],
                proxy_url=self.mirror.proxy_url,
                has_auth_token=bool(self._hf_token),
            )
        return self.resolve_source("huggingface")
