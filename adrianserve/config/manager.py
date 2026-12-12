"""Atomic config storage, PBKDF2 auth, secret isolation, and LKG rollback."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from adrianserve.config.models import AppConfig, AuthConfig, StorageConfig, TuningParams

_PBKDF2_ITERATIONS = 210_000
_SECRET_KEYS = ("hf_token", "new_api_token", "webhook_secret")


class SecurityConfigError(ValueError):
    """Raised when network bind / authentication configuration violates security policy."""


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` resolves statically to a loopback address."""
    normalized = host.strip().lower()
    if normalized in {"localhost", "127.0.0.1", "::1", "[::1]"}:
        return True
    try:
        addr = ipaddress.ip_address(normalized.strip("[]"))
        return addr.is_loopback
    except ValueError:
        return False


def hash_password(password: str) -> str:
    """Hash a password with salted PBKDF2-HMAC-SHA256."""
    if not password or len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    """Verify ``password`` against a stored PBKDF2-HMAC-SHA256 hash."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(candidate, expected)


def _atomic_write_json(path: Path, payload: Any, *, mode: int | None = None) -> None:
    """Atomically write JSON to ``path`` using a same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        os.replace(tmp_path, path)
        if mode is not None:
            try:
                os.chmod(path, mode)
            except OSError:
                pass
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class ConfigManager:
    """Manages AdrianServe config, isolated secrets, security policies, and LKG rollback."""

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "config.json"
        self.secrets_path = self.data_dir / "secrets.json"
        self.lkg_path = self.data_dir / "last_known_good.json"
        self.lkg_history_path = self.data_dir / "lkg_history.json"
        self._config = self._load_or_init()

    @property
    def config(self) -> AppConfig:
        """Return the current in-memory ``AppConfig``."""
        return self._config

    def _default_storage(self) -> StorageConfig:
        return StorageConfig(
            data_dir=str(self.data_dir),
            models_dir=str(self.data_dir / "models"),
            engines_dir=str(self.data_dir / "engines"),
        )

    def _load_or_init(self) -> AppConfig:
        if self.config_path.exists():
            with self.config_path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            cfg = AppConfig.model_validate(raw)
        else:
            cfg = AppConfig(storage=self._default_storage())
            self._enforce_security_policy(cfg)
            _atomic_write_json(self.config_path, cfg.model_dump(mode="json"))

        # Ensure storage directories are populated
        changed = False
        if not cfg.storage.data_dir:
            cfg.storage.data_dir = str(self.data_dir)
            changed = True
        if not cfg.storage.models_dir:
            cfg.storage.models_dir = str(self.data_dir / "models")
            changed = True
        if not cfg.storage.engines_dir:
            cfg.storage.engines_dir = str(self.data_dir / "engines")
            changed = True
        Path(cfg.storage.models_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.storage.engines_dir).mkdir(parents=True, exist_ok=True)
        if changed:
            _atomic_write_json(self.config_path, cfg.model_dump(mode="json"))
        return cfg

    @staticmethod
    def _enforce_security_policy(cfg: AppConfig) -> None:
        if not is_loopback_host(cfg.server.host):
            if cfg.auth.mode != "password":
                raise SecurityConfigError(
                    f"Binding to non-loopback host {cfg.server.host!r} forbids 'local_bypass'. "
                    "Set auth.mode='password' and configure a password first."
                )
            if not cfg.auth.password_hash:
                raise SecurityConfigError(
                    f"Binding to non-loopback host {cfg.server.host!r} requires a configured password."
                )
        if cfg.auth.mode == "password" and not cfg.auth.password_hash:
            raise SecurityConfigError("auth.mode='password' requires a password_hash.")

    def save(self, cfg: AppConfig | None = None) -> AppConfig:
        """Validate security policy and atomically persist ``cfg`` (or current config)."""
        target = cfg or self._config
        self._enforce_security_policy(target)
        Path(target.storage.models_dir or (self.data_dir / "models")).mkdir(
            parents=True, exist_ok=True
        )
        Path(target.storage.engines_dir or (self.data_dir / "engines")).mkdir(
            parents=True, exist_ok=True
        )
        _atomic_write_json(self.config_path, target.model_dump(mode="json"))
        self._config = target
        return self._config

    def set_password(self, password: str, *, mode: str = "password") -> AppConfig:
        """Hash and set the UI/API password, persisting atomically."""
        hashed = hash_password(password)
        updated = self._config.model_copy(
            update={"auth": AuthConfig(mode=mode, password_hash=hashed, session_ttl_hours=self._config.auth.session_ttl_hours)}  # type: ignore[arg-type]
        )
        return self.save(updated)

    def verify_password(self, password: str) -> bool:
        """Verify ``password`` against the stored password hash."""
        return verify_password(password, self._config.auth.password_hash)

    def update_security(
        self,
        *,
        host: str | None = None,
        auth_mode: str | None = None,
        password: str | None = None,
    ) -> AppConfig:
        """Update server bind host and authentication settings atomically."""
        cfg = self._config.model_copy(deep=True)
        if host is not None:
            cfg.server.host = host.strip()
        if password:
            cfg.auth.password_hash = hash_password(password)
        if auth_mode is not None:
            cfg.auth.mode = auth_mode  # type: ignore[assignment]
        return self.save(cfg)

    # --- Secret Isolation (never stored in config.json or redacted output) ---

    def _read_secrets(self) -> dict[str, str]:
        if not self.secrets_path.exists():
            return {}
        with self.secrets_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {str(k): str(v) for k, v in data.items() if v is not None}

    def set_secret(self, name: str, value: str | None) -> None:
        """Store or remove a named secret in ``secrets.json`` with restrictive permissions."""
        if name not in _SECRET_KEYS and not name.startswith("custom_engine_key:"):
            raise ValueError(f"Unsupported secret key: {name!r}")
        data = self._read_secrets()
        if value is None or value == "":
            data.pop(name, None)
        else:
            data[name] = value
        _atomic_write_json(self.secrets_path, data, mode=0o600)

    def delete_secret(self, name: str) -> None:
        """Remove a named secret from ``secrets.json`` if present."""
        data = self._read_secrets()
        if name in data:
            data.pop(name, None)
            _atomic_write_json(self.secrets_path, data, mode=0o600)

    def get_secret(self, name: str) -> str | None:
        """Retrieve a named secret from ``secrets.json``."""
        return self._read_secrets().get(name)

    def redact_config(self, cfg: AppConfig | None = None) -> dict[str, Any]:
        """Return a safe, redacted config dict for API responses or exports."""
        target = cfg or self._config
        dump = target.model_dump(mode="json")
        if dump["auth"].get("password_hash"):
            dump["auth"]["password_hash"] = "***"
        dump["auth"]["has_password"] = bool(target.auth.password_hash)
        secrets_map = self._read_secrets()
        dump["secrets_status"] = {key: bool(secrets_map.get(key)) for key in _SECRET_KEYS}
        return dump

    # --- Last Known Good (LKG) snapshots & rollback ---

    def save_lkg(
        self,
        *,
        label: str = "verified",
        tuning: TuningParams | None = None,
        engine_id: str | None = None,
        model_id: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a verified Last Known Good (LKG) configuration snapshot and append to history."""
        snapshot = {
            "id": uuid.uuid4().hex[:12],
            "label": label,
            "saved_at": datetime.now(UTC).isoformat(),
            "active_engine": engine_id if engine_id is not None else self._config.active_engine,
            "active_model_id": model_id if model_id is not None else self._config.active_model_id,
            "tuning": (tuning or self._config.tuning).model_dump(mode="json"),
            "metrics": metrics or {},
        }
        _atomic_write_json(self.lkg_path, snapshot)
        history = self.list_lkg_history(limit=50)
        history.insert(0, snapshot)
        _atomic_write_json(self.lkg_history_path, history[:25])
        return snapshot

    def load_lkg(self) -> dict[str, Any] | None:
        """Load the latest LKG snapshot if present."""
        if not self.lkg_path.exists():
            return None
        with self.lkg_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def list_lkg_history(self, limit: int = 20) -> list[dict[str, Any]]:
        """List stored LKG history snapshots (newest first)."""
        if not self.lkg_history_path.exists():
            return []
        with self.lkg_history_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            return []
        return data[:limit]

    def rollback_to_lkg(self, entry_id: str | None = None) -> AppConfig:
        """Roll back tuning/engine/model to the latest LKG snapshot (or specified history id)."""
        snapshot: dict[str, Any] | None = None
        if entry_id:
            for item in self.list_lkg_history(limit=50):
                if item.get("id") == entry_id:
                    snapshot = item
                    break
        else:
            snapshot = self.load_lkg()

        if not snapshot:
            raise FileNotFoundError("No Last Known Good (LKG) snapshot available for rollback.")

        cfg = self._config.model_copy(deep=True)
        cfg.tuning = TuningParams.model_validate(snapshot["tuning"])
        if "active_engine" in snapshot:
            cfg.active_engine = snapshot["active_engine"]
        if "active_model_id" in snapshot:
            cfg.active_model_id = snapshot["active_model_id"]
        return self.save(cfg)
