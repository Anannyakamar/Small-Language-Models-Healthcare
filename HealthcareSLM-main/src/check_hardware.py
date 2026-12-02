"""Hardware and ML dependency inspection script.

Phase 7 — Model Configuration and Training Preparation.

Works cleanly on both CPU-only machines and CUDA GPU environments, recording
only actual observed measurements to ``results/metrics/hardware_report.json``.
"""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
from typing import Any


def get_project_root() -> Path:
    """Return the configurable project root directory."""
    env_root = os.environ.get("HEALTHCARESLM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parent.parent


def _get_system_ram_gb() -> float | None:
    """Return total physical system RAM in GB (cross-platform)."""
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        return round(mem.ullTotalPhys / (1024**3), 2)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024**2), 2)
    return None


def _package_version(pkg_name: str) -> str:
    try:
        mod = __import__(pkg_name)
        return str(getattr(mod, "__version__", "installed"))
    except ImportError:
        return "not_installed"


def collect_hardware_report(project_root: Path | None = None) -> dict[str, Any]:
    """Collect actual hardware, OS, disk, and ML library measurements."""
    root = project_root or get_project_root()
    disk = shutil.disk_usage(root)

    cuda_available = False
    cuda_version = "unavailable"
    gpu_name = "none"
    gpu_vram_gb = 0.0
    torch_version = _package_version("torch")

    if torch_version != "not_installed":
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_version = str(torch.version.cuda or "unavailable")
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)

    bnb_version = _package_version("bitsandbytes")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "system_ram_gb": _get_system_ram_gb(),
        "available_disk_space_gb": round(disk.free / (1024**3), 2),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "bitsandbytes_available": bnb_version != "not_installed",
        "bitsandbytes_version": bnb_version,
        "transformers_version": _package_version("transformers"),
        "peft_version": _package_version("peft"),
        "trl_version": _package_version("trl"),
        "accelerate_version": _package_version("accelerate"),
        "datasets_version": _package_version("datasets"),
        "qlora_training_ready_locally": bool(
            cuda_available
            and bnb_version != "not_installed"
            and _package_version("peft") != "not_installed"
        ),
    }

    out_path = root / "results" / "metrics" / "hardware_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    print(json.dumps(collect_hardware_report(), indent=2))
