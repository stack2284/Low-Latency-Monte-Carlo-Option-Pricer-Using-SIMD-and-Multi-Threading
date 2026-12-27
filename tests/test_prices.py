#!/usr/bin/env python3
"""Validate Monte Carlo option pricers against closed-form Black-Scholes."""

from __future__ import annotations

import math
import pathlib
import platform
import re
import subprocess
import sys

S0 = 100.0
K = 105.0
R = 0.05
SIGMA = 0.2
T = 1.0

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


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_call(s0: float, k: float, r: float, sigma: float, t: float) -> float:
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s0 / k) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return s0 * norm_cdf(d1) - k * math.exp(-r * t) * norm_cdf(d2)


def run_pricer(exe: pathlib.Path, args: list[str]) -> tuple[float, float, int, float]:
    proc = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"{exe.name} {' '.join(args)} exited with {proc.returncode}:\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )

    matches = [
        m for line in proc.stdout.splitlines() if (m := LINE_RE.match(line.strip()))
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"{exe.name} {' '.join(args)} expected 1 stable output line, found {len(matches)}:\n"
            f"{proc.stdout}"
        )

    price = float(matches[0].group(1))
    stderr = float(matches[0].group(2))
    paths = int(matches[0].group(3))
    seconds = float(matches[0].group(4))
    return price, stderr, paths, seconds


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    build_dir = repo_root / "build"

    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    required = ALL_PROGRAMS if is_arm64 else ["pricer", "pricer_threaded"]

    missing = [name for name in required if not (build_dir / name).is_file()]
    if missing:
        print(f"ERROR: Missing built executables in {build_dir}: {', '.join(missing)}", file=sys.stderr)
        return 1

    programs = [build_dir / name for name in ALL_PROGRAMS if (build_dir / name).is_file()]
    bs_price = black_scholes_call(S0, K, R, SIGMA, T)
    print(f"Black-Scholes reference call price: {bs_price:.6f}")

    accuracy_cases = [
        (1_000_003, 1337),
        (500_000, 42),
    ]

    for exe in programs:
        for paths, seed in accuracy_cases:
            price, stderr, reported_paths, seconds = run_pricer(exe, [str(paths), str(seed)])
            if reported_paths != paths:
                raise AssertionError(
                    f"{exe.name}: requested paths={paths}, got paths={reported_paths}"
                )
            if not (math.isfinite(price) and math.isfinite(stderr) and stderr > 0.0):
                raise AssertionError(
                    f"{exe.name}: invalid price={price} or stderr={stderr}"
                )
            if seconds < 0.0:
                raise AssertionError(f"{exe.name}: negative seconds={seconds}")
            diff = abs(price - bs_price)
            if diff >= 4.0 * stderr:
                raise AssertionError(
                    f"{exe.name} (paths={paths}, seed={seed}): "
                    f"|price - BS| = {diff:.6f} >= 4 * stderr ({4.0 * stderr:.6f}); "
                    f"price={price:.6f}, BS={bs_price:.6f}, stderr={stderr:.6f}"
                )
            print(
                f"PASS {exe.name:28s} paths={reported_paths:9d} seed={seed:4d} "
                f"price={price:.6f} stderr={stderr:.6f} |diff|={diff:.6f} ({diff / stderr:.2f} sigma)"
            )

        # Edge cases: tiny path counts (< 4 and < thread count)
        for small_n in (1, 3):
            price, stderr, reported_paths, _ = run_pricer(exe, [str(small_n), "1337"])
            if reported_paths != small_n or not math.isfinite(price) or not math.isfinite(stderr):
                raise AssertionError(
                    f"{exe.name} (paths={small_n}): got paths={reported_paths}, price={price}, stderr={stderr}"
                )

        # Reproducibility with a fixed seed
        p1, se1, _, _ = run_pricer(exe, ["100003", "12345"])
        p2, se2, _, _ = run_pricer(exe, ["100003", "12345"])
        if p1 != p2 or se1 != se2:
            raise AssertionError(
                f"{exe.name}: non-deterministic with fixed seed: ({p1}, {se1}) vs ({p2}, {se2})"
            )

        # Invalid input validation
        for bad_args in (["0"], ["-5"], ["abc"], ["100", "-1"], ["100", "42", "extra"]):
            proc = subprocess.run([str(exe), *bad_args], capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                raise AssertionError(
                    f"{exe.name} accepted invalid args {bad_args}: stdout={proc.stdout!r}"
                )

    print(f"All tests passed for {len(programs)} program(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
