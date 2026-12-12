"""Optional asynchronous webhook notifier with optional HMAC-SHA256 signing."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from typing import Any

import aiohttp


class WebhookNotifier:
    """Sends lifecycle and download events to a user-configured webhook URL."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        url: str = "",
        events: list[str] | None = None,
        secret: str | None = None,
    ) -> None:
        self.enabled = enabled
        self.url = url.strip()
        self.events = set(events or ["engine_error", "download_complete"])
        self.secret = secret

    async def send(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> bool:
        if not self.enabled or not self.url:
            return False
        if self.events and event_type not in self.events:
            return False

        body = json.dumps(
            {
                "event": event_type,
                "timestamp": datetime.now(UTC).isoformat(),
                "data": payload,
            },
            separators=(",", ":"),
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "AdrianServe-Webhook/0.1",
        }
        if self.secret:
            sig = hmac.new(self.secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
            headers["X-AdrianServe-Signature"] = f"sha256={sig}"

        owns = session is None
        client = session or aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5),
            trust_env=True,
        )
        try:
            async with client.post(self.url, data=body, headers=headers) as resp:
                return resp.status < 400
        except (aiohttp.ClientError, TimeoutError, OSError):
            return False
        finally:
            if owns:
                await client.close()
