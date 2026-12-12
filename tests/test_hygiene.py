from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "live API token",
        re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{24,})\b"),
    ),
    (
        "hardcoded Windows user path",
        re.compile(r"[A-Za-z]:[\\/]Users[\\/](?!TestUser\b|<user>\b|username\b|you\b)[A-Za-z0-9._-]+"),
    ),
    (
        "hardcoded RFC1918 LAN IP",
        re.compile(r"\b192\.168\.(?!0\.1\b|1\.1\b)\d{1,3}\.\d{1,3}\b"),
    ),
]

FORBIDDEN_TRADEMARK_ICONS = [
    "onedrive",
    "raidrive",
    "steam",
    "epicgames",
    "logitech",
    "discord",
]

FORBIDDEN_BINARY_EXTENSIONS = {
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".gguf",
    ".safetensors",
    ".strata",
    ".bin",
}

SCAN_DIRS = [
    ROOT / "adrianserve",
    ROOT / "web" / "src",
    ROOT / "schema",
    ROOT / "recipes",
    ROOT / "skills",
    ROOT / "scripts",
    ROOT / "tests",
]

SKIP_DIR_NAMES = {".venv", "node_modules", "__pycache__", ".git", ".pytest_cache", ".ruff_cache", "web_dist"}


def _iter_source_files(base: Path) -> list[Path]:
    files: list[Path] = []
    if not base.exists():
        return files
    for p in base.rglob("*"):
        if any(part in SKIP_DIR_NAMES for part in p.parts):
            continue
        if p.is_file():
            files.append(p)
    return files


def test_required_oss_docs_present() -> None:
    required = [
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES.md",
        "SECURITY.md",
        "CONTRIBUTING.md",
        "AGENTS.md",
        "README.md",
        "README.zh-CN.md",
        "pyproject.toml",
        ".gitignore",
    ]
    for rel in required:
        p = ROOT / rel
        assert p.is_file(), f"Missing required OSS document: {rel}"
        assert p.stat().st_size > 50, f"Document appears empty: {rel}"

    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text

    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").lower()
    for upstream in ("bilalgursen/liquid-glass", "@ui-sdk", "@hugeicons", "llama.cpp", "ik_llama.cpp", "vllm"):
        assert upstream in notices, f"Missing attribution for {upstream} in THIRD_PARTY_NOTICES.md"


def test_liquid_glass_mit_headers_preserved() -> None:
    lg_dir = ROOT / "web" / "src" / "components" / "liquid-glass"
    assert lg_dir.is_dir()
    files = list(lg_dir.rglob("*.ts*"))
    assert len(files) >= 28
    # At least the core components retain MIT attribution from upstream
    card_text = (lg_dir / "glass-card.tsx").read_text(encoding="utf-8")
    assert "bilalgursen/liquid-glass" in card_text


def test_no_forbidden_personal_strings_or_binaries() -> None:
    self_file = Path(__file__).resolve()
    tests_dir = (ROOT / "tests").resolve()
    text_exts = {".py", ".ts", ".tsx", ".css", ".html", ".json", ".yaml", ".yml", ".md", ".ps1", ".sh", ".toml"}
    extra_forbidden = [
        item.strip()
        for item in os.environ.get("ADRIANSERVE_HYGIENE_FORBIDDEN", "").split(",")
        if item.strip()
    ]

    all_files: list[Path] = []
    for d in SCAN_DIRS:
        all_files.extend(_iter_source_files(d))
    for top in ROOT.iterdir():
        if top.is_file() and top.name not in {".gitattributes"}:
            all_files.append(top)

    for path in all_files:
        resolved = path.resolve()
        if resolved == self_file:
            continue
        assert path.suffix.lower() not in FORBIDDEN_BINARY_EXTENSIONS, f"Forbidden binary asset in repo: {path}"
        if path.suffix.lower() in text_exts or path.name in {"Dockerfile", "LICENSE", "NOTICE"}:
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                pytest.fail(f"Non-UTF8 text file detected: {path}")
            low = content.lower()
            for needle in extra_forbidden:
                assert needle.lower() not in low, f"Forbidden string '{needle}' leaked in {path}"
            is_test_file = tests_dir in resolved.parents
            if not is_test_file:
                for label, pattern in FORBIDDEN_REGEXES:
                    assert not pattern.search(content), f"Potential {label} detected in {path}"


def test_no_trademark_desktop_icons() -> None:
    cat_icons = (ROOT / "web" / "src" / "components" / "CategoryIcons.tsx").read_text(encoding="utf-8").lower()
    for brand in FORBIDDEN_TRADEMARK_ICONS:
        assert brand not in cat_icons, f"Trademarked app name '{brand}' found in CategoryIcons.tsx"


def test_web_dist_embedded_and_self_contained() -> None:
    dist = ROOT / "adrianserve" / "web_dist"
    index = dist / "index.html"
    assert index.is_file(), "Embedded SPA build missing at adrianserve/web_dist/index.html"
    html = index.read_text(encoding="utf-8")
    assert "cdn." not in html.lower()
    assert "AdrianServe" in html
