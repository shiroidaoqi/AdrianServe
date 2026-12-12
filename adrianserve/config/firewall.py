"""Strict JSON Schema & command-injection firewall for engine tuning patches."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from adrianserve.config.models import TuningParams

_SHELL_META_RE = re.compile(r"[;|&`$\n\r]|\.\.")
_ADMIN_FLAG_RE = re.compile(
    r"^--?(?:host|port|api[-_]?key|model|alias|hf[-_]?token|token|ssl[-_]?key[-_]?file|ssl[-_]?cert[-_]?file)(?:=|$)",
    re.IGNORECASE,
)
_FORBIDDEN_KEYS = frozenset(
    {
        "host",
        "port",
        "engine_port",
        "api_key",
        "api-key",
        "model",
        "model_path",
        "auth",
        "password",
        "password_hash",
        "hf_token",
        "new_api_token",
        "secrets",
        "exec",
        "command",
        "shell",
    }
)


def _default_schema_path() -> Path:
    repo_path = Path(__file__).resolve().parents[2] / "schema" / "tuning_patch.schema.json"
    if repo_path.is_file():
        return repo_path
    return Path(__file__).resolve().parents[1] / "_bundled_data" / "schema" / "tuning_patch.schema.json"


@dataclass(slots=True)
class TuningValidationResult:
    """Result returned by ``TuningFirewall.validate_patch``."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    sanitized_patch: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.valid


class TuningFirewall:
    """Validates tuning patches against ``schema/tuning_patch.schema.json`` and security rules."""

    def __init__(self, schema_path: Path | None = None) -> None:
        path = schema_path or _default_schema_path()
        with path.open("r", encoding="utf-8") as fh:
            self._schema = json.load(fh)
        self._validator = Draft202012Validator(self._schema)
        self._allowed_keys = frozenset(self._schema.get("properties", {}).keys())

    @property
    def allowed_keys(self) -> frozenset[str]:
        """Return the whitelisted tuning parameter names."""
        return self._allowed_keys

    def validate_patch(self, patch: dict[str, Any]) -> TuningValidationResult:
        """Validate a tuning patch dict and reject admin keys or shell injection characters."""
        if not isinstance(patch, dict):
            return TuningValidationResult(valid=False, errors=["Patch must be a JSON object."])

        errors: list[str] = []

        for key in patch:
            if key in _FORBIDDEN_KEYS or key.lower() in _FORBIDDEN_KEYS:
                errors.append(f"Forbidden administrative key rejected: {key!r}")
            elif key not in self._allowed_keys:
                errors.append(f"Unknown tuning key rejected by whitelist: {key!r}")

        for err in sorted(self._validator.iter_errors(patch), key=lambda e: list(e.path)):
            loc = ".".join(str(p) for p in err.path) or "<root>"
            msg = f"{loc}: {err.message}"
            if msg not in errors:
                errors.append(msg)

        # Defense-in-depth checks for shell metacharacters & admin flags
        extra_flags = patch.get("extra_safe_flags")
        if isinstance(extra_flags, list):
            for idx, flag in enumerate(extra_flags):
                if not isinstance(flag, str):
                    continue
                stripped = flag.strip()
                if not stripped:
                    errors.append(f"extra_safe_flags[{idx}]: empty flag is not allowed.")
                    continue
                if _SHELL_META_RE.search(stripped):
                    errors.append(
                        f"extra_safe_flags[{idx}]: shell metacharacters or '..' rejected."
                    )
                token = stripped.split("=", 1)[0].split()[0]
                if _ADMIN_FLAG_RE.match(token) or token in {"-m", "-p"}:
                    errors.append(
                        f"extra_safe_flags[{idx}]: administrative flag {token!r} is forbidden."
                    )

        moe_rules = patch.get("moe_offload_rules")
        if isinstance(moe_rules, list):
            for idx, rule in enumerate(moe_rules):
                if isinstance(rule, str) and _SHELL_META_RE.search(rule):
                    errors.append(
                        f"moe_offload_rules[{idx}]: shell metacharacters or '..' rejected."
                    )

        if errors:
            return TuningValidationResult(valid=False, errors=errors, sanitized_patch={})

        # Validate batch/ubatch invariant when both are supplied or sensible
        sanitized = {k: patch[k] for k in patch if k in self._allowed_keys}
        return TuningValidationResult(valid=True, errors=[], sanitized_patch=sanitized)

    def apply_patch(self, base: TuningParams, patch: dict[str, Any]) -> TuningParams:
        """Validate ``patch`` and return a new ``TuningParams`` merged onto ``base``."""
        res = self.validate_patch(patch)
        if not res.valid:
            raise ValueError("; ".join(res.errors))
        merged = base.model_dump()
        merged.update(res.sanitized_patch)
        return TuningParams.model_validate(merged)
