"""Cross-platform Windows/Linux hardware prober with clean test-mocking hooks."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import psutil
from pydantic import BaseModel, Field

CommandRunner = Callable[[list[str]], tuple[int, str, str]]


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def default_command_runner(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    """Run a probe command synchronously without opening a Windows console window."""
    if not cmd or shutil.which(cmd[0]) is None:
        return (127, "", f"executable not found: {cmd[0] if cmd else ''}")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=_subprocess_creationflags(),
        )
        return (proc.returncode, proc.stdout or "", proc.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return (1, "", str(exc))


class GpuDevice(BaseModel):
    """Detected GPU accelerator."""

    index: int = 0
    vendor: Literal["nvidia", "amd", "intel", "apple", "unknown"] = "unknown"
    name: str
    vram_total_mib: int = 0
    vram_free_mib: int = 0
    driver_version: str | None = None
    backend_support: list[str] = Field(default_factory=list)


class DiskVolume(BaseModel):
    """Mounted storage volume summary."""

    mountpoint: str
    fstype: str = ""
    total_bytes: int = 0
    free_bytes: int = 0


class HardwareProfile(BaseModel):
    """Aggregated host CPU, RAM, GPU, disk, and recommended inference backend."""

    os: str
    arch: str
    cpu_name: str = ""
    cpu_cores_physical: int = 1
    cpu_cores_logical: int = 1
    simd_flags: list[str] = Field(default_factory=list)
    ram_total_mib: int = 0
    ram_available_mib: int = 0
    gpus: list[GpuDevice] = Field(default_factory=list)
    disks: list[DiskVolume] = Field(default_factory=list)
    is_desktop_session: bool = True
    recommended_backend: Literal["cuda", "rocm", "vulkan", "sycl", "cpu"] = "cpu"
    vram_total_mib: int = 0
    vram_free_mib: int = 0
    rocm_available: bool = False
    vulkan_available: bool = False
    sycl_available: bool = False


def parse_nvidia_smi_output(stdout: str) -> list[GpuDevice]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader,nounits``."""
    devices: list[GpuDevice] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            idx = len(devices)
        name = parts[1]
        try:
            total_mib = int(float(parts[2]))
        except ValueError:
            total_mib = 0
        try:
            free_mib = int(float(parts[3]))
        except ValueError:
            free_mib = total_mib
        driver = parts[4] if len(parts) > 4 and parts[4] else None
        devices.append(
            GpuDevice(
                index=idx,
                vendor="nvidia",
                name=name,
                vram_total_mib=total_mib,
                vram_free_mib=free_mib,
                driver_version=driver,
                backend_support=["cuda", "vulkan"],
            )
        )
    return devices


def parse_rocm_smi_output(stdout: str) -> list[GpuDevice]:
    """Parse ``rocm-smi --showproductname --showmeminfo vram --json`` or text output."""
    text = stdout.strip()
    if not text:
        return []
    devices: list[GpuDevice] = []
    if text.startswith("{"):
        try:
            payload = json.loads(text)
            for idx, (card_key, info) in enumerate(sorted(payload.items())):
                if not isinstance(info, dict):
                    continue
                name = str(
                    info.get("Card series")
                    or info.get("Card Model")
                    or info.get("Product Name")
                    or card_key
                )
                total_b = int(info.get("VRAM Total Memory (B)", 0) or 0)
                used_b = int(info.get("VRAM Total Used Memory (B)", 0) or 0)
                total_mib = total_b // (1024 * 1024)
                free_mib = max(0, (total_b - used_b) // (1024 * 1024))
                devices.append(
                    GpuDevice(
                        index=idx,
                        vendor="amd",
                        name=name,
                        vram_total_mib=total_mib,
                        vram_free_mib=free_mib,
                        backend_support=["rocm", "vulkan"],
                    )
                )
            return devices
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback text parse for rocm-smi
    for idx, match in enumerate(
        re.finditer(r"GPU\[(\d+)\].*?VRAM Total Memory \(B\):\s*(\d+)", text, re.DOTALL)
    ):
        total_mib = int(match.group(2)) // (1024 * 1024)
        devices.append(
            GpuDevice(
                index=int(match.group(1)) if match.group(1).isdigit() else idx,
                vendor="amd",
                name="AMD Radeon GPU",
                vram_total_mib=total_mib,
                vram_free_mib=total_mib,
                backend_support=["rocm", "vulkan"],
            )
        )
    return devices


def parse_xpu_smi_output(stdout: str) -> list[GpuDevice]:
    """Parse ``xpu-smi discovery -j`` JSON output for Intel Arc / Data Center GPUs."""
    text = stdout.strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    devices: list[GpuDevice] = []
    raw_list = payload.get("device_list", []) if isinstance(payload, dict) else []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            continue
        name = str(item.get("device_name") or "Intel GPU")
        mem_mib = 0
        mem_raw = item.get("memory_physical_size_byte") or item.get("max_mem_alloc_size_byte")
        if mem_raw is not None:
            try:
                mem_mib = int(mem_raw) // (1024 * 1024)
            except (ValueError, TypeError):
                mem_mib = 0
        devices.append(
            GpuDevice(
                index=int(item.get("device_id", idx)),
                vendor="intel",
                name=name,
                vram_total_mib=mem_mib,
                vram_free_mib=mem_mib,
                driver_version=str(item.get("driver_version") or "") or None,
                backend_support=["sycl", "vulkan"],
            )
        )
    return devices


def parse_vulkaninfo_output(stdout: str) -> list[GpuDevice]:
    """Parse ``vulkaninfo --summary`` for GPU names and vendors."""
    devices: list[GpuDevice] = []
    current_name: str | None = None
    current_vendor: Literal["nvidia", "amd", "intel", "apple", "unknown"] = "unknown"
    current_driver: str | None = None

    def _flush() -> None:
        if current_name:
            # Skip pure CPU/software rasterizers like llvmpipe
            lowered = current_name.lower()
            if "llvmpipe" not in lowered and "swiftshader" not in lowered:
                backends = ["vulkan"]
                if current_vendor == "nvidia":
                    backends.insert(0, "cuda")
                elif current_vendor == "amd":
                    backends.insert(0, "rocm")
                elif current_vendor == "intel":
                    backends.insert(0, "sycl")
                devices.append(
                    GpuDevice(
                        index=len(devices),
                        vendor=current_vendor,
                        name=current_name,
                        driver_version=current_driver,
                        backend_support=backends,
                    )
                )

    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("deviceName"):
            _flush()
            current_name = stripped.split("=", 1)[-1].strip()
            low = current_name.lower()
            if "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low:
                current_vendor = "nvidia"
            elif "amd" in low or "radeon" in low:
                current_vendor = "amd"
            elif "intel" in low or "arc" in low:
                current_vendor = "intel"
            else:
                current_vendor = "unknown"
            current_driver = None
        elif stripped.startswith("vendorID") and current_vendor == "unknown":
            val = stripped.split("=", 1)[-1].strip().lower()
            if "0x10de" in val:
                current_vendor = "nvidia"
            elif "0x1002" in val:
                current_vendor = "amd"
            elif "0x8086" in val:
                current_vendor = "intel"
        elif stripped.startswith("driverInfo"):
            current_driver = stripped.split("=", 1)[-1].strip()
    _flush()
    return devices


def parse_wmi_gpu_output(stdout: str) -> list[GpuDevice]:
    """Parse JSON from PowerShell ``Get-CimInstance Win32_VideoController``."""
    text = stdout.strip()
    if not text:
        return []
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return []
    items = raw if isinstance(raw, list) else [raw]
    devices: list[GpuDevice] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        if not name or "microsoft basic display" in name.lower():
            continue
        low = name.lower()
        vendor: Literal["nvidia", "amd", "intel", "apple", "unknown"] = "unknown"
        if "nvidia" in low or "geforce" in low or "rtx" in low:
            vendor = "nvidia"
        elif "amd" in low or "radeon" in low:
            vendor = "amd"
        elif "intel" in low or "arc" in low:
            vendor = "intel"
        adapter_ram = int(item.get("AdapterRAM") or 0)
        # Note: Win32_VideoController caps AdapterRAM at 4 GiB uint32; still useful as fallback floor
        vram_mib = max(0, adapter_ram // (1024 * 1024))
        backends = ["vulkan"]
        if vendor == "nvidia":
            backends.insert(0, "cuda")
        elif vendor == "amd":
            backends.insert(0, "rocm")
        elif vendor == "intel":
            backends.insert(0, "sycl")
        devices.append(
            GpuDevice(
                index=idx,
                vendor=vendor,
                name=name,
                vram_total_mib=vram_mib,
                vram_free_mib=vram_mib,
                driver_version=str(item.get("DriverVersion") or "") or None,
                backend_support=backends,
            )
        )
    return devices


def detect_simd_flags(cpuinfo_text: str | None = None) -> list[str]:
    """Detect SIMD capabilities (avx2, avx512, neon) cross-platform."""
    flags: list[str] = []
    machine = platform.machine().lower()
    if "arm" in machine or "aarch64" in machine:
        flags.append("neon")

    if cpuinfo_text is not None:
        lower = cpuinfo_text.lower()
        if "avx2" in lower:
            flags.append("avx2")
        if "avx512f" in lower or "avx512" in lower:
            flags.append("avx512")
        if ("asimd" in lower or "neon" in lower) and "neon" not in flags:
            flags.append("neon")
        return sorted(set(flags))

    if sys.platform == "linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            try:
                return detect_simd_flags(cpuinfo.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    elif sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40, PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
            if kernel32.IsProcessorFeaturePresent(40):
                flags.append("avx2")
            if kernel32.IsProcessorFeaturePresent(41):
                flags.append("avx512")
        except (AttributeError, OSError):
            pass

    return sorted(set(flags))


def detect_desktop_session(os_name: str | None = None, env: dict[str, str] | None = None) -> bool:
    """Return True if running in an interactive desktop session where OS compositor uses VRAM."""
    target_os = (os_name or sys.platform).lower()
    environ = env if env is not None else os.environ
    if target_os.startswith("win") or target_os == "darwin":
        # Windows Server Core / SSH-only without session name could be headless,
        # but standard desktop Windows always reserves DWM VRAM.
        session_name = environ.get("SESSIONNAME", "")
        return not (environ.get("SSH_CONNECTION") and not session_name)
    return bool(environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY"))


def select_recommended_backend(
    gpus: list[GpuDevice],
    *,
    rocm_available: bool = False,
    vulkan_available: bool = False,
    sycl_available: bool = False,
) -> Literal["cuda", "rocm", "vulkan", "sycl", "cpu"]:
    """Determine optimal inference backend from discovered GPUs and runtimes."""
    if any(g.vendor == "nvidia" for g in gpus):
        return "cuda"
    if any(g.vendor == "amd" for g in gpus):
        if rocm_available:
            return "rocm"
        return "vulkan"
    if any(g.vendor == "intel" for g in gpus):
        if sycl_available:
            return "sycl"
        return "vulkan"
    if gpus and vulkan_available:
        return "vulkan"
    return "cpu"


class HardwareProber:
    """Cross-platform hardware prober with injectable command runner for unit testing."""

    def __init__(
        self,
        runner: CommandRunner | None = None,
        *,
        os_name: str | None = None,
    ) -> None:
        self._runner = runner or default_command_runner
        self._os_name = os_name or ("windows" if sys.platform == "win32" else sys.platform)

    def probe_sync(self) -> HardwareProfile:
        """Probe GPUs, CPU, SIMD, RAM, disks, and compute recommended backend."""
        gpus: list[GpuDevice] = []
        rocm_available = False
        vulkan_available = False
        sycl_available = False

        # 1. NVIDIA via nvidia-smi
        rc, out, _ = self._runner(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
        if rc == 0 and out.strip():
            gpus.extend(parse_nvidia_smi_output(out))

        # 2. AMD via rocm-smi
        rc, out, _ = self._runner(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"]
        )
        if rc == 0 and out.strip():
            amd_gpus = parse_rocm_smi_output(out)
            if amd_gpus:
                rocm_available = True
                gpus.extend(amd_gpus)

        # 3. Intel via xpu-smi
        rc, out, _ = self._runner(["xpu-smi", "discovery", "-j"])
        if rc == 0 and out.strip():
            intel_gpus = parse_xpu_smi_output(out)
            if intel_gpus:
                sycl_available = True
                gpus.extend(intel_gpus)

        # 4. Vulkan fallback / capability check
        rc, out, _ = self._runner(["vulkaninfo", "--summary"])
        if rc == 0 and out.strip():
            vk_gpus = parse_vulkaninfo_output(out)
            if vk_gpus:
                vulkan_available = True
                known_names = {g.name.lower() for g in gpus}
                for vg in vk_gpus:
                    if vg.name.lower() not in known_names:
                        gpus.append(vg)

        # 5. Windows WMI fallback when no dedicated CLI returned AMD/Intel VRAM
        if self._os_name == "windows" and not gpus:
            rc, out, _ = self._runner(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress",
                ]
            )
            if rc == 0 and out.strip():
                gpus.extend(parse_wmi_gpu_output(out))

        # Re-index GPUs cleanly
        for i, gpu in enumerate(gpus):
            gpu.index = i

        vm = psutil.virtual_memory()
        ram_total_mib = int(vm.total // (1024 * 1024))
        ram_available_mib = int(vm.available // (1024 * 1024))

        disks: list[DiskVolume] = []
        seen_mounts: set[str] = set()
        for part in psutil.disk_partitions(all=False):
            if part.mountpoint in seen_mounts:
                continue
            seen_mounts.add(part.mountpoint)
            try:
                usage = psutil.disk_usage(part.mountpoint)
                disks.append(
                    DiskVolume(
                        mountpoint=part.mountpoint,
                        fstype=part.fstype,
                        total_bytes=int(usage.total),
                        free_bytes=int(usage.free),
                    )
                )
            except OSError:
                continue

        vram_total_mib = sum(g.vram_total_mib for g in gpus)
        vram_free_mib = sum(g.vram_free_mib for g in gpus)
        is_desktop = detect_desktop_session(self._os_name)
        backend = select_recommended_backend(
            gpus,
            rocm_available=rocm_available,
            vulkan_available=vulkan_available,
            sycl_available=sycl_available,
        )

        return HardwareProfile(
            os=self._os_name,
            arch=platform.machine() or "x86_64",
            cpu_name=platform.processor() or platform.machine() or "CPU",
            cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
            cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
            simd_flags=detect_simd_flags(),
            ram_total_mib=ram_total_mib,
            ram_available_mib=ram_available_mib,
            gpus=gpus,
            disks=disks,
            is_desktop_session=is_desktop,
            recommended_backend=backend,
            vram_total_mib=vram_total_mib,
            vram_free_mib=vram_free_mib,
            rocm_available=rocm_available,
            vulkan_available=vulkan_available,
            sycl_available=sycl_available,
        )

    async def probe(self) -> HardwareProfile:
        """Async wrapper around ``probe_sync``."""
        return await asyncio.to_thread(self.probe_sync)


def format_profile_summary(profile: HardwareProfile) -> dict[str, Any]:
    """Return a JSON-serializable summary dict for status API responses."""
    return profile.model_dump(mode="json")
