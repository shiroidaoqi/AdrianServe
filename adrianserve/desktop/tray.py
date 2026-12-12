"""Optional zero-VRAM system tray companion (clean no-op when headless or optional deps absent)."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
import webbrowser
from typing import Any


def is_headless_linux() -> bool:
    """Return True on Linux when neither X11 nor Wayland display is present."""
    if sys.platform.startswith("linux"):
        return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return False


def _create_prism_icon(color: tuple[int, int, int] = (10, 132, 255)) -> Any:
    """Render a minimal zero-VRAM rounded prism 'A' icon using Pillow."""
    from PIL import Image, ImageDraw

    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((4, 4, size - 5, size - 5), radius=14, fill=(*color, 255))
    draw.polygon([(32, 14), (48, 48), (40, 48), (32, 30), (24, 48), (16, 48)], fill=(255, 255, 255, 245))
    draw.rectangle((25, 37, 39, 42), fill=(255, 255, 255, 245))
    return img


def _api_post(base_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    url = f"{base_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, ValueError, OSError):
        return None


def _api_get(base_url: str, path: str) -> dict[str, Any] | None:
    url = f"{base_url.rstrip('/')}{path}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, ValueError, OSError):
        return None


def run_tray(base_url: str = "http://127.0.0.1:8088") -> int:
    """Launch optional system tray icon; exits 0 cleanly if headless or pystray/Pillow unavailable."""
    if is_headless_linux():
        return 0

    try:
        import pystray
        from PIL import Image  # noqa: F401
    except ImportError:
        return 0

    def on_open(icon: Any, item: Any) -> None:
        webbrowser.open(base_url)

    def on_toggle_game_mode(icon: Any, item: Any) -> None:
        st = _api_get(base_url, "/api/v1/status")
        locked = bool((st or {}).get("lifecycle", {}).get("game_mode_locked", False))
        _api_post(base_url, "/api/v1/lifecycle/game-mode", {"locked": not locked})

    def on_quit(icon: Any, item: Any) -> None:
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Open AdrianServe Console", on_open, default=True),
        pystray.MenuItem("Toggle Game Mode Lock", on_toggle_game_mode),
        pystray.MenuItem("Quit Tray", on_quit),
    )
    icon = pystray.Icon("adrianserve", _create_prism_icon(), "AdrianServe", menu)
    icon.run()
    return 0
