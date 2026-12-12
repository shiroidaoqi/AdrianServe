"""Community recipe loader, hardware similarity ranker, and sanitized exporter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

from adrianserve.config.firewall import TuningFirewall
from adrianserve.hardware.prober import HardwareProfile

_PATH_LIKE_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"']+|/(?:home|Users|root|var|etc|tmp)/[^\s\"']+)",
    re.IGNORECASE,
)


def _default_recipes_dir() -> Path:
    repo_dir = Path(__file__).resolve().parents[2] / "recipes"
    if repo_dir.is_dir():
        return repo_dir
    return Path(__file__).resolve().parents[1] / "_bundled_data" / "recipes"


def _default_recipe_schema_path() -> Path:
    repo_path = Path(__file__).resolve().parents[2] / "schema" / "recipe.schema.json"
    if repo_path.is_file():
        return repo_path
    return Path(__file__).resolve().parents[1] / "_bundled_data" / "schema" / "recipe.schema.json"


class RecipeManager:
    """Loads, validates, ranks, and safely exports community tuning recipes."""

    def __init__(
        self,
        recipes_dir: Path | None = None,
        schema_path: Path | None = None,
    ) -> None:
        self.recipes_dir = recipes_dir or _default_recipes_dir()
        s_path = schema_path or _default_recipe_schema_path()
        with s_path.open("r", encoding="utf-8") as fh:
            schema = json.load(fh)
        # Resolve $ref to tuning_patch.schema.json using a local registry
        tuning_schema_path = s_path.parent / "tuning_patch.schema.json"
        with tuning_schema_path.open("r", encoding="utf-8") as fh:
            tuning_schema = json.load(fh)
        schema_resolved = dict(schema)
        if "properties" in schema_resolved and "tuning" in schema_resolved["properties"]:
            schema_resolved["properties"] = dict(schema_resolved["properties"])
            schema_resolved["properties"]["tuning"] = tuning_schema
        self._validator = Draft202012Validator(schema_resolved)
        self._firewall = TuningFirewall(tuning_schema_path)

    def load_all(self) -> list[dict[str, Any]]:
        """Load and validate all YAML recipes from ``recipes_dir``."""
        if not self.recipes_dir.exists():
            return []
        recipes: list[dict[str, Any]] = []
        for yaml_file in sorted(self.recipes_dir.glob("*.yaml")):
            with yaml_file.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
            if not isinstance(data, dict):
                continue
            errors = list(self._validator.iter_errors(data))
            if not errors:
                recipes.append(data)
        return recipes

    def rank_for_hardware(self, hw: HardwareProfile) -> list[dict[str, Any]]:
        """Rank loaded community recipes by hardware similarity to ``hw``."""
        recipes = self.load_all()
        scored: list[tuple[float, dict[str, Any]]] = []
        gpu_names = " ".join(g.name for g in hw.gpus).lower()
        gpu_vendors = {g.vendor for g in hw.gpus}
        os_norm = "windows" if hw.os.lower().startswith("win") else hw.os.lower()

        for rec in recipes:
            hw_req = rec.get("hardware", {})
            score = 0.0

            rec_vendor = hw_req.get("gpu_vendor", "none")
            if (rec_vendor == "none" and not hw.gpus) or rec_vendor in gpu_vendors:
                score += 40.0
            elif rec_vendor == "none" and hw.gpus:
                score += 5.0

            pattern = str(hw_req.get("gpu_name_pattern") or "").strip()
            if pattern and gpu_names:
                try:
                    if re.search(pattern, gpu_names, re.IGNORECASE):
                        score += 35.0
                except re.error:
                    pass

            rec_os = str(hw_req.get("os", "any")).lower()
            if rec_os == "any" or rec_os == os_norm:
                score += 15.0

            if hw_req.get("backend") == hw.recommended_backend:
                score += 20.0

            rec_vram = int(hw_req.get("vram_mib", 0) or 0)
            if rec_vram > 0 and hw.vram_total_mib > 0:
                diff_ratio = abs(hw.vram_total_mib - rec_vram) / max(hw.vram_total_mib, rec_vram)
                score += max(0.0, 20.0 * (1.0 - diff_ratio))

            scored.append((score, {**rec, "match_score": round(score, 1)}))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored]

    def sanitize_export(
        self,
        *,
        title: str,
        hw: HardwareProfile,
        model_id: str,
        repo_id: str,
        quant: str,
        engine_id: str,
        tuning: dict[str, Any],
        contributor: str = "community",
        description: str = "",
        notes: str = "",
    ) -> tuple[dict[str, Any], str]:
        """Sanitize and export a shareable community recipe YAML string (zero secrets/paths)."""
        fw_res = self._firewall.validate_patch(tuning)
        if not fw_res.valid:
            raise ValueError(f"Unsafe tuning parameters cannot be exported: {fw_res.errors}")

        # Strip any file paths or personal indicators from text fields
        clean_title = _PATH_LIKE_RE.sub("<path>", title).strip()[:120] or "Custom Recipe"
        clean_desc = _PATH_LIKE_RE.sub("<path>", description).strip()[:900]
        clean_notes = _PATH_LIKE_RE.sub("<path>", notes).strip()[:1200]
        clean_contrib = re.sub(r"[^a-zA-Z0-9_\-. ]", "", contributor).strip()[:60] or "community"
        slug = re.sub(r"[^a-z0-9]+", "-", clean_title.lower()).strip("-")[:60] or "custom-recipe"
        if len(slug) < 3:
            slug = f"recipe-{slug}"

        primary_vendor = hw.gpus[0].vendor if hw.gpus else "none"
        if primary_vendor not in {"nvidia", "amd", "intel", "apple", "none"}:
            primary_vendor = "none"
        os_norm = "windows" if hw.os.lower().startswith("win") else (
            "linux" if "linux" in hw.os.lower() else "any"
        )
        backend = hw.recommended_backend
        if backend not in {"cuda", "rocm", "vulkan", "sycl", "metal", "cpu"}:
            backend = "cpu"

        recipe_obj: dict[str, Any] = {
            "schema_version": "1.0",
            "id": slug,
            "title": clean_title,
            "description": clean_desc or f"Sanitized AdrianServe recipe for {model_id} ({quant}).",
            "contributor": clean_contrib,
            "hardware": {
                "gpu_vendor": primary_vendor,
                "gpu_name_pattern": hw.gpus[0].name if hw.gpus else "",
                "vram_mib": hw.vram_total_mib,
                "ram_mib": hw.ram_total_mib,
                "os": os_norm,
                "backend": backend,
            },
            "model": {
                "model_id": model_id,
                "repo_id": repo_id,
                "quant": quant,
                "format": "gguf",
            },
            "engine_id": engine_id if engine_id in {"llama.cpp", "ik_llama.cpp", "strata", "vllm", "byo"} else "llama.cpp",
            "tuning": fw_res.sanitized_patch,
        }
        if clean_notes:
            recipe_obj["notes"] = clean_notes

        errors = list(self._validator.iter_errors(recipe_obj))
        if errors:
            raise ValueError("; ".join(e.message for e in errors))

        yaml_text = yaml.safe_dump(recipe_obj, sort_keys=False, allow_unicode=True)
        return recipe_obj, yaml_text
