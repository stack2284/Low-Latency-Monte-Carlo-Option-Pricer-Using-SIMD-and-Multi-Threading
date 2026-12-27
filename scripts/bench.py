#!/usr/bin/env python3
"""Benchmark built Monte Carlo option pricers and print a Markdown table."""

from __future__ import annotations

import os
import pathlib
import platform
import re
import statistics
import subprocess
import sys

PATHS = 10_000_000
SEED = 1337
WARMUP_RUNS = 1
MEASURED_RUNS = 7

ALL_PROGRAMS = [
    "pricer",
    "pricer_threaded",
    "pricer_neon",
    "pricer_neon_fully_vectorized",
]

LINE_RE = re.compile(
    r"^price=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"stderr=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"paths=(\d+)\s+"
    r"seconds=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)$"
)


def get_machine_info() -> str:
    cpu = ""
    system = platform.system()
    if system == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cpu = out
        except (OSError, subprocess.CalledProcessError):
            pass
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
        except (OSError, subprocess.CalledProcessError):
            pass

    if not cpu:
        cpu = platform.processor() or platform.machine()

    cores = os.cpu_count()
    core_str = f", {cores} logical cores" if cores else ""
    return f"{cpu} ({platform.system()} {platform.machine()}{core_str})"


def get_compiler_version() -> str:
    cxx = os.environ.get("CXX", "clang++")
    try:
        proc = subprocess.run(
            [cxx, "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        output = (proc.stdout or proc.stderr).strip()
        first_line = output.splitlines()[0] if output else "unknown"
        return f"{cxx}: {first_line}"
    except OSError:
        return f"{cxx}: unavailable"


def run_once(exe: pathlib.Path) -> float:
    proc = subprocess.run(
        [str(exe), str(PATHS), str(SEED)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{exe.name} failed with exit code {proc.returncode}:\n{proc.stderr}"
        )

    for line in proc.stdout.splitlines():
        m = LINE_RE.match(line.strip())
        if m:
            reported_paths = int(m.group(3))
            if reported_paths != PATHS:
                raise RuntimeError(
                    f"{exe.name} reported paths={reported_paths}, expected {PATHS}"
                )
            return float(m.group(4))

    raise RuntimeError(f"{exe.name} did not emit a parseable summary line:\n{proc.stdout}")


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    build_dir = repo_root / "build"

    programs = [build_dir / name for name in ALL_PROGRAMS if (build_dir / name).is_file()]
    if not programs or programs[0].name != "pricer":
        print(
            f"ERROR: {build_dir / 'pricer'} not found. Run `make` first.",
            file=sys.stderr,
        )
        return 1

    print(f"Machine:  {get_machine_info()}")
    print(f"Compiler: {get_compiler_version()}")
    print(
        f"Config:   {PATHS:,} paths, seed={SEED}, "
        f"{WARMUP_RUNS} warm-up + {MEASURED_RUNS} measured runs\n"
    )

    results: list[tuple[str, float, float, float]] = []
    for exe in programs:
        for _ in range(WARMUP_RUNS):
            run_once(exe)
        times = [run_once(exe) for _ in range(MEASURED_RUNS)]
        results.append((exe.name, statistics.median(times), min(times), max(times)))

    base_median = results[0][1]

    print("| Program | Median (s) | Min (s) | Max (s) | Speed-up vs base |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for name, med, lo, hi in results:
        speedup = f"{base_median / med:.2f}x" if med > 0.0 else "inf"
        print(f"| `{name}` | {med:.6f} | {lo:.6f} | {hi:.6f} | {speedup} |")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
