"""Curated model catalog, hardware-aware ProfileSolver, and community RecipeManager."""

from adrianserve.catalog.recipes import RecipeManager
from adrianserve.catalog.solver import (
    FitEvaluation,
    ModelCatalogEntry,
    ProfileSolver,
    QuantSpec,
    load_catalog,
)

__all__ = [
    "FitEvaluation",
    "ModelCatalogEntry",
    "ProfileSolver",
    "QuantSpec",
    "RecipeManager",
    "load_catalog",
]
