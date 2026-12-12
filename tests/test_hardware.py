"""Tests for cross-platform HardwareProber and TelemetrySampler."""

from __future__ import annotations

from adrianserve.hardware import HardwareProber, TelemetrySampler


def test_hardware_prober_nvidia_win() -> None:
    def mock_runner(cmd: list[str]) -> tuple[int, str, str]:
        if cmd[0] == "nvidia-smi":
            return (0, "0, NVIDIA GeForce RTX 4060, 8188, 7400, 566.14\n", "")
        return (127, "", "not found")

    prober = HardwareProber(runner=mock_runner, os_name="windows")
    hw = prober.probe_sync()
    assert hw.recommended_backend == "cuda"
    assert len(hw.gpus) == 1
    assert hw.gpus[0].vendor == "nvidia"
    assert hw.gpus[0].vram_total_mib == 8188


def test_hardware_prober_amd_rocm_linux() -> None:
    rocm_json = '{"card0": {"Card series": "AMD Radeon RX 7900 XTX", "VRAM Total Memory (B)": 25769803776, "VRAM Total Used Memory (B)": 1073741824}}'

    def mock_runner(cmd: list[str]) -> tuple[int, str, str]:
        if cmd[0] == "rocm-smi":
            return (0, rocm_json, "")
        return (127, "", "")

    prober = HardwareProber(runner=mock_runner, os_name="linux")
    hw = prober.probe_sync()
    assert hw.recommended_backend == "rocm"
    assert hw.gpus[0].vendor == "amd"
    assert hw.gpus[0].vram_total_mib == 24576


def test_hardware_prober_intel_sycl_and_cpu_fallback() -> None:
    xpu_json = '{"device_list": [{"device_id": 0, "device_name": "Intel Arc A770", "memory_physical_size_byte": 17179869184}]}'

    def intel_runner(cmd: list[str]) -> tuple[int, str, str]:
        if cmd[0] == "xpu-smi":
            return (0, xpu_json, "")
        return (127, "", "")

    hw_intel = HardwareProber(runner=intel_runner, os_name="linux").probe_sync()
    assert hw_intel.recommended_backend == "sycl"
    assert hw_intel.gpus[0].vram_total_mib == 16384

    hw_cpu = HardwareProber(runner=lambda _c: (127, "", ""), os_name="linux").probe_sync()
    assert hw_cpu.recommended_backend == "cpu"
    assert hw_cpu.gpus == []


def test_telemetry_sampler_ring_buffer() -> None:
    def mock_runner(cmd: list[str]) -> tuple[int, str, str]:
        if cmd[0] == "nvidia-smi":
            return (0, "1200, 6988, 8188, 42, 58\n", "")
        return (127, "", "")

    sampler = TelemetrySampler(maxlen=60, runner=mock_runner)
    for _ in range(65):
        sampler.sample_once_sync()

    hist = sampler.history()
    assert len(hist) == 60
    latest = sampler.latest()
    assert latest is not None
    assert latest.gpu_used_mib == 1200
    assert latest.gpu_total_mib == 8188
    assert latest.gpu_util_pct == 42.0
    assert latest.gpu_temp_c == 58.0
