from __future__ import annotations

import torch

from banglaclip.utilities.telemetry import (
    GpuUsageSampler,
    cuda_memory_summary,
    hardware_summary,
)


def test_gpu_sampler_reports_cpu_monitoring_unavailable() -> None:
    report = GpuUsageSampler(torch.device("cpu")).stop()

    assert report["sample_count"] == 0
    assert report["gpu_utilization_mean_pct"] is None
    assert report["unavailable_reason"]


def test_gpu_sampler_summarizes_samples() -> None:
    samples = [
        {"gpu_utilization_pct": 20.0, "memory_used_mib": 300.0},
        {"gpu_utilization_pct": 80.0, "memory_used_mib": 500.0},
    ]

    assert GpuUsageSampler._mean(samples, "gpu_utilization_pct") == 50.0
    assert GpuUsageSampler._peak(samples, "gpu_utilization_pct") == 80.0
    assert GpuUsageSampler._mean(samples, "memory_used_mib") == 400.0
    assert GpuUsageSampler._peak(samples, "memory_used_mib") == 500.0
    assert GpuUsageSampler._peak(samples, "power_w") is None


def test_gpu_sampler_snapshot_reports_only_new_samples() -> None:
    sampler = GpuUsageSampler(torch.device("cpu"))
    sampler._samples.extend(
        [
            {"gpu_utilization_pct": 25.0, "memory_used_mib": 400.0},
            {"gpu_utilization_pct": 75.0, "memory_used_mib": 600.0},
        ]
    )

    first = sampler.snapshot()
    second = sampler.snapshot()

    assert first["sample_count"] == 2
    assert first["gpu_utilization_mean_pct"] == 50.0
    assert first["memory_used_mean_mib"] == 500.0
    assert second["sample_count"] == 0
    assert second["memory_used_mean_mib"] is None


def test_gpu_sampler_parses_nvidia_smi_values() -> None:
    assert GpuUsageSampler._parse_number(" 42 ") == 42.0
    assert GpuUsageSampler._parse_number("N/A") is None
    assert GpuUsageSampler._parse_number("not-a-number") is None


def test_cpu_hardware_and_memory_reports_are_explicit() -> None:
    device = torch.device("cpu")

    hardware = hardware_summary(device)
    assert hardware["device"] == "cpu"
    assert hardware["device_type"] == "cpu"
    assert hardware["device_name"] == "CPU"
    assert "processor" in hardware
    assert all(value is None for value in cuda_memory_summary(device).values())
