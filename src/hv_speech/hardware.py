"""What this machine can run, checked by running something on it."""

import os
import platform
import shutil


def pick_device(name: str = "auto"):
    """A torch device. Asking for one that is missing is an error, never a quiet CPU run.

    "auto" means CUDA, else CPU. MPS is opt-in: on an M4 it trained the BiLSTM about four times
    slower than the CPU did (docs/training/compute-budget.md). Measure again for a Conformer.
    """
    import torch

    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name == "auto":
        name = "cuda" if available["cuda"] else "cpu"
    if not available.get(name, False):
        raise RuntimeError(f"device {name!r} is not available here")
    return torch.device(name)


def _works(device: str) -> str:
    import torch

    try:
        a = torch.randn(64, 64, device=device)
        torch.nn.LSTM(64, 8, batch_first=True).to(device)(a[None])[0].sum().backward()
        return "ok"
    except Exception as e:  # report whatever the driver raises
        return f"FAILED: {type(e).__name__}: {e}"


def report() -> dict:
    info: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "free_disk_gb": round(shutil.disk_usage(".").free / 1e9, 1),
    }
    if hasattr(os, "sysconf"):
        info["memory_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    try:
        import torch
    except ImportError:
        return info | {"torch": "not installed (uv sync --extra train)"}
    info |= {"torch": torch.__version__, "auto_device": str(pick_device())}
    info["devices"] = {"cpu": {"forward_backward": _works("cpu")}}
    if torch.backends.mps.is_available():
        info["devices"]["mps"] = {
            "forward_backward": _works("mps"),
            "recommended_max_gb": round(torch.mps.recommended_max_memory() / 2**30, 1),
        }
    for i in range(torch.cuda.device_count()):
        card = torch.cuda.get_device_properties(i)
        info["devices"][f"cuda:{i}"] = {
            "name": card.name,
            "memory_gb": round(card.total_memory / 2**30, 1),
            "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
            "forward_backward": _works(f"cuda:{i}"),
        }
    return info
