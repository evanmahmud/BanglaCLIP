"""Lightweight timing and GPU-resource telemetry for experiment records."""

from __future__ import annotations

import csv
import platform
import shutil
import subprocess
import threading
from statistics import fmean

import torch


class GpuUsageSampler:
    """Sample NVIDIA utilization and power through ``nvidia-smi`` when available."""

    def __init__(self, device: torch.device, interval_seconds: float = 1.0) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive.")
        self.device = device
        self.interval_seconds = interval_seconds
        self._samples: list[dict[str, float]] = []
        self._snapshot_index = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._executable = shutil.which("nvidia-smi") if device.type == "cuda" else None

    def start(self) -> None:
        """Take an initial sample and start periodic sampling for CUDA devices."""
        if self._executable is None:
            return
        self._sample_once()
        self._thread = threading.Thread(target=self._run, name="banglaclip-gpu-monitor", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample_once()

    def _sample_once(self) -> None:
        device_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        try:
            result = subprocess.run(
                [
                    self._executable or "nvidia-smi",
                    "--id",
                    str(device_index),
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                check=True,
                text=True,
                timeout=3.0,
            )
            row = next(csv.reader(result.stdout.splitlines()))
            values = [self._parse_number(value) for value in row]
            if len(values) != 4:
                return
            sample = {
                key: value
                for key, value in zip(
                    ("gpu_utilization_pct", "memory_utilization_pct", "memory_used_mib", "power_w"),
                    values,
                )
                if value is not None
            }
            if sample:
                with self._lock:
                    self._samples.append(sample)
        except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
            # Monitoring is supplementary; a missing driver command must not stop training.
            return

    @staticmethod
    def _parse_number(value: str) -> float | None:
        cleaned = value.strip()
        if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NOT SUPPORTED"}:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None

    def stop(self) -> dict[str, object]:
        """Stop sampling and return utilization, VRAM, and power summaries."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=4.0)
            self._thread = None
            self._sample_once()
        with self._lock:
            samples = list(self._samples)

        return self._summarize(samples)

    def snapshot(self) -> dict[str, object]:
        """Return telemetry since the previous snapshot, suitable for epoch rows."""
        if self._executable:
            self._sample_once()
        with self._lock:
            samples = self._samples[self._snapshot_index :]
            self._snapshot_index = len(self._samples)
        return self._summarize(samples)

    def _summarize(self, samples: list[dict[str, float]]) -> dict[str, object]:
        report: dict[str, object] = {
            "source": "nvidia-smi" if self._executable else None,
            "sample_interval_seconds": self.interval_seconds,
            "sample_count": len(samples),
            "gpu_utilization_mean_pct": self._mean(samples, "gpu_utilization_pct"),
            "gpu_utilization_peak_pct": self._peak(samples, "gpu_utilization_pct"),
            "memory_utilization_mean_pct": self._mean(samples, "memory_utilization_pct"),
            "memory_utilization_peak_pct": self._peak(samples, "memory_utilization_pct"),
            "memory_used_mean_mib": self._mean(samples, "memory_used_mib"),
            "memory_used_peak_mib": self._peak(samples, "memory_used_mib"),
            "power_mean_w": self._mean(samples, "power_w"),
            "power_peak_w": self._peak(samples, "power_w"),
        }
        if not self._executable:
            report["unavailable_reason"] = (
                "Selected device is not CUDA."
                if self.device.type != "cuda"
                else "nvidia-smi was not found on PATH."
            )
        elif not samples:
            report["unavailable_reason"] = "nvidia-smi returned no usable samples."
        return report

    @staticmethod
    def _mean(samples: list[dict[str, float]], key: str) -> float | None:
        values = [sample[key] for sample in samples if key in sample]
        return round(fmean(values), 2) if values else None

    @staticmethod
    def _peak(samples: list[dict[str, float]], key: str) -> float | None:
        values = [sample[key] for sample in samples if key in sample]
        return round(max(values), 2) if values else None


def cuda_memory_summary(device: torch.device) -> dict[str, int | None]:
    """Return peak and current CUDA allocated/reserved memory in bytes."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "peak_allocated_bytes": None,
            "peak_reserved_bytes": None,
            "current_allocated_bytes": None,
            "current_reserved_bytes": None,
        }
    torch.cuda.synchronize(device)
    return {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "current_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "current_reserved_bytes": int(torch.cuda.memory_reserved(device)),
    }


def hardware_summary(device: torch.device) -> dict[str, object]:
    """Describe the selected accelerator without requiring optional packages."""
    summary: dict[str, object] = {"device": str(device), "device_type": device.type}
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        driver_version = None
        executable = shutil.which("nvidia-smi")
        if executable:
            try:
                result = subprocess.run(
                    [
                        executable,
                        "--id",
                        str(index),
                        "--query-gpu=driver_version",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    check=True,
                    text=True,
                    timeout=3.0,
                )
                driver_version = result.stdout.strip().splitlines()[0]
            except (OSError, subprocess.SubprocessError, IndexError):
                pass
        summary.update(
            {
                "device_index": index,
                "device_name": properties.name,
                "total_memory_bytes": int(properties.total_memory),
                "compute_capability": f"{properties.major}.{properties.minor}",
                "cuda_runtime_version": torch.version.cuda,
                "driver_version": driver_version,
            }
        )
    elif device.type == "mps":
        summary["device_name"] = "Apple Metal Performance Shaders"
    else:
        summary["device_name"] = "CPU"
        summary["processor"] = platform.processor() or platform.machine()
    return summary
