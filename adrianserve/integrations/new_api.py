"""Optional New API upstream gateway registration client (disabled by default)."""

from __future__ import annotations

from typing import Any

import aiohttp


class NewApiClient:
    """Generic, opt-in New API gateway client using user-configured URL and token."""

    def __init__(self, *, base_url: str = "", api_token: str | None = None) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.api_token = api_token

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_token)

    async def probe_status(self, *, session: aiohttp.ClientSession | None = None) -> dict[str, Any]:
        """Check reachability of a user-configured New API instance."""
        if not self.base_url:
            return {"ok": False, "error": "New API base_url is not configured."}
        headers = {"Accept": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        owns = session is None
        client = session or aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5),
            trust_env=True,
        )
        try:
            async with client.get(f"{self.base_url}/api/status", headers=headers) as resp:
                ok = resp.status < 400
                return {"ok": ok, "status": resp.status}
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if owns:
                await client.close()

    async def sync_channel_models(
        self,
        *,
        channel_name: str,
        upstream_url: str,
        models: list[str],
        session: aiohttp.ClientSession | None = None,
    ) -> dict[str, Any]:
        """Register or update an OpenAI-compatible channel on a user-configured New API server."""
        if not self.is_configured:
            return {"ok": False, "error": "New API base_url and token are required."}
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "name": channel_name,
            "type": 1,
            "base_url": upstream_url.rstrip("/"),
            "models": ",".join(models),
        }
        owns = session is None
        client = session or aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=8),
            trust_env=True,
        )
        try:
            async with client.post(
                f"{self.base_url}/api/channel/", headers=headers, json=payload
            ) as resp:
                return {"ok": resp.status < 400, "status": resp.status}
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if owns:
                await client.close()
