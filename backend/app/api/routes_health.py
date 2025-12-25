from __future__ import annotations

import os
import time
from typing import Any

import psutil
from fastapi import APIRouter


router = APIRouter()


@router.get("/health")
async def health() -> dict[str, Any]:
    now = time.time()

    cpu_percent = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()

    proc = psutil.Process(os.getpid())
    proc_mem = proc.memory_info()

    return {
        "status": "ok",
        "ts": now,
        "cpu": {
            "percent": float(cpu_percent),
            "count": int(psutil.cpu_count(logical=True) or 0),
        },
        "ram": {
            "total": int(vm.total),
            "available": int(vm.available),
            "used": int(vm.used),
            "percent": float(vm.percent),
        },
        "process": {
            "pid": int(proc.pid),
            "rss": int(proc_mem.rss),
            "vms": int(proc_mem.vms),
        },
        "gpu": _read_gpu(),
    }


def _read_gpu() -> list[dict[str, Any]] | None:
    try:
        from pynvml import (
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetName,
            nvmlDeviceGetUtilizationRates,
            nvmlInit,
            nvmlShutdown,
        )
    except Exception:
        return None

    try:
        nvmlInit()
        count = int(nvmlDeviceGetCount())
        gpus: list[dict[str, Any]] = []
        for idx in range(count):
            handle = nvmlDeviceGetHandleByIndex(idx)
            name = nvmlDeviceGetName(handle)
            util = nvmlDeviceGetUtilizationRates(handle)
            mem = nvmlDeviceGetMemoryInfo(handle)

            gpus.append(
                {
                    "index": idx,
                    "name": name.decode("utf-8", errors="ignore")
                    if isinstance(name, (bytes, bytearray))
                    else str(name),
                    "util_gpu": float(getattr(util, "gpu", 0.0)),
                    "util_mem": float(getattr(util, "memory", 0.0)),
                    "mem_total": int(mem.total),
                    "mem_used": int(mem.used),
                    "mem_free": int(mem.free),
                }
            )
        return gpus
    except Exception:
        return None
    finally:
        try:
            nvmlShutdown()
        except Exception:
            pass
