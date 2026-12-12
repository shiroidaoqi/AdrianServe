"""Inference engine adapters, hardware recommendation registry, and safe installer."""

from adrianserve.engines.base import EngineAdapter, EngineCompatibility, ReleaseArtifact
from adrianserve.engines.byo import ByoAdapter
from adrianserve.engines.custom import CustomEngineAdapter
from adrianserve.engines.ik_llama_cpp import IkLlamaCppAdapter
from adrianserve.engines.installer import (
    ChecksumMismatchError,
    EngineInstaller,
    UnsafeArchiveError,
    safe_extract_tar,
    safe_extract_zip,
)
from adrianserve.engines.llama_cpp import LlamaCppAdapter
from adrianserve.engines.ollama import OllamaAdapter
from adrianserve.engines.registry import EngineRegistry
from adrianserve.engines.scanner import EngineDiscovery, scan_local_engines
from adrianserve.engines.sglang import SGLangAdapter
from adrianserve.engines.strata import StrataAdapter
from adrianserve.engines.vllm import VllmAdapter

__all__ = [
    "ByoAdapter",
    "ChecksumMismatchError",
    "CustomEngineAdapter",
    "EngineAdapter",
    "EngineCompatibility",
    "EngineDiscovery",
    "EngineInstaller",
    "EngineRegistry",
    "IkLlamaCppAdapter",
    "LlamaCppAdapter",
    "OllamaAdapter",
    "ReleaseArtifact",
    "SGLangAdapter",
    "StrataAdapter",
    "UnsafeArchiveError",
    "VllmAdapter",
    "safe_extract_tar",
    "safe_extract_zip",
    "scan_local_engines",
]
