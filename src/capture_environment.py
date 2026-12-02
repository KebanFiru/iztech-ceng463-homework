"""Writes the hardware/software summary of the current run to
results/environment.txt.

Host details that are invisible inside a container are read from environment
variables set by run_docker.sh; without them they are reported as such.
"""
from __future__ import annotations

import os
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy
import pandas
import scipy.linalg
import sklearn
from threadpoolctl import threadpool_info

from common import N_JOBS, ROOT, SEED

OUT = ROOT / "results" / "environment.txt"


def proc_value(path: str, key: str) -> str | None:
    try:
        for line in Path(path).read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip() == key:
                return value.strip()
    except OSError:
        pass
    return None


def os_name() -> str:
    try:
        return platform.freedesktop_os_release()["PRETTY_NAME"]
    except (OSError, KeyError):
        return platform.system()


def main() -> None:
    ram_kb = proc_value("/proc/meminfo", "MemTotal")
    ram = f"{int(ram_kb.split()[0]) / 1024**2:.1f} GiB" if ram_kb else "unknown"
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    gpu = "visible to this run" if list(Path("/dev").glob("nvidia*")) else "none visible to this run"
    in_docker = Path("/.dockerenv").exists()

    lines = [
        "[Runtime]",
        f"Container: {'Docker' if in_docker else 'no'}",
        f"Base image: {os.environ.get('BASE_IMAGE', 'not provided')}",
        f"Python: {platform.python_version()}",
        f"OS: {os_name()}",
        f"Kernel: {platform.system()} {platform.release()} ({platform.machine()})",
        f"CPU: {proc_value('/proc/cpuinfo', 'model name') or 'unknown'}",
        f"Logical cores: {os.cpu_count()} (usable: {usable})",
        f"RAM: {ram}",
        f"GPU: {gpu} (not used by any script)",
        "",
        "[Host]",
        f"Machine: {os.environ.get('HOST_MACHINE', 'not provided')}",
        f"Host OS: {os.environ.get('HOST_OS', 'not provided')}",
        f"Host kernel: {os.environ.get('HOST_KERNEL', 'not provided')}",
        f"Host GPU: {os.environ.get('HOST_GPU', 'not provided')}",
        f"Docker version: {os.environ.get('DOCKER_VERSION', 'not provided')}",
        "",
        "[Packages]",
        *(f"{p}: {version(p)}" for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")),
        "",
        "[Settings]",
        f"n_jobs: {N_JOBS}",
        f"Global seed: {SEED}",
        "Native thread pools (library defaults, not overridden):",
        *(f"  {p['internal_api']} ({p['user_api']}, {Path(p['filepath']).name}): "
          f"{p['num_threads']} threads" for p in threadpool_info()),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
