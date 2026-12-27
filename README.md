# Low-Latency Monte Carlo Option Pricer

This repository implements four progressively optimized C++17 programs that price a European call option under the Black-Scholes model using Monte Carlo simulation. It compares a single-threaded scalar baseline, a multi-threaded scalar version, a multi-threaded version that uses ARM NEON only for payoff and accumulation, and a multi-threaded version that vectorizes random number generation, math functions, and payoffs with ARM NEON and SLEEF. All four programs compute a price and standard error for hard-coded option parameters and emit a parseable summary line for tests and benchmarks.

## How it works

- `base/pricer.cpp` (`pricer`): Single-threaded `double` loop using `std::mt19937`, `std::normal_distribution<double>`, and `std::exp`.
- `threaded/pricer_threaded.cpp` (`pricer_threaded`): Splits paths across `std::thread::hardware_concurrency()` threads (falling back to one thread if unavailable, capped at the path count). Each thread seeds its own `std::mt19937` via `splitmix64` and `std::seed_seq`, simulates in `double`, and returns partial sums and squared sums for reduction.
- `SIMD/pricer_neon.cpp` (`pricer_neon`): Multi-threaded like `pricer_threaded`, but simulates paths in `float` using scalar `std::normal_distribution<float>` and scalar `std::exp`. It loads every 4 terminal prices into a `float32x4_t` vector, computes payoffs with ARM NEON (`vsubq_f32`, `vmaxq_f32`), and widens to `float64x2_t` double lanes for payoff and squared-payoff accumulation. Any remainder below 4 paths runs scalarly.
- `SIMD/pricer_neon_fully_vectorized.cpp` (`pricer_neon_fully_vectorized`): Multi-threaded with a 4-lane ARM NEON `xoshiro128++` generator (`PRNG_NEON`), seeded per thread and lane with `splitmix64`. It maps integers to odd scaled values strictly inside the open unit interval so `log` never sees zero, runs a Box-Muller transform with SLEEF vector `log` and `sincos` plus NEON square root (producing two vectors of 4 normals per pair), evaluates the exponential with SLEEF vector `exp`, computes payoffs in `float32x4_t`, and accumulates in `float64x2_t` double lanes. If a thread has a tail of 4 or more paths, it uses one normal vector from an extra pair; any final remainder below 4 paths uses a per-thread scalar `std::mt19937` and `std::normal_distribution<float>`.

## Quick start

On ARM (`arm64` / `aarch64`), install SLEEF first for the fully vectorized target (`brew install sleef` on macOS; override `SLEEF_PREFIX` if installed elsewhere). On non-ARM hosts, the `Makefile` skips the two SIMD targets and builds only `pricer` and `pricer_threaded`.

```bash
make        # build targets into build/ with clang++ (-O3 -std=c++17 -Wall -Wextra -pthread)
make test   # run tests/test_prices.py
make bench  # run scripts/bench.py
make clean  # remove build/
```

Each binary accepts optional `[paths] [seed]` arguments (for example, `./build/pricer <paths> <seed>`). `CXX`, `CXXFLAGS`, `PYTHON`, and `SLEEF_PREFIX` can be overridden on the `make` command line.

## Tests

`make test` runs `tests/test_prices.py` against all required built executables. It executes 8 accuracy checks (two path-count/seed cases per program) and verifies that each simulated price falls within 4 standard errors of the closed-form Black-Scholes call price `8.021352`. It also checks small path counts, fixed-seed repeatability, reported path counts, finite positive standard errors, non-negative timings, and non-zero exits on invalid arguments.

## Benchmark

Command: `make bench` (runs `scripts/bench.py` with a fixed seed).
Machine: Apple M4 Pro, 14 cores, Apple clang 21, macOS, 2026-12-27.
Workload: 10M paths, median of 7 runs after a warm-up.

| Program | Median (s) | Min (s) | Max (s) | Speed-up vs base |
| :--- | ---: | ---: | ---: | ---: |
| `pricer` | 0.287038 | 0.284050 | 0.293404 | 1.00x |
| `pricer_threaded` | 0.030554 | 0.028559 | 0.032149 | 9.39x |
| `pricer_neon` | 0.008177 | 0.008131 | 0.008591 | 35.10x |
| `pricer_neon_fully_vectorized` | 0.003813 | 0.003405 | 0.004020 | 75.28x |

## How to read the numbers

The speed-up is not SIMD alone. The two scalar programs use `double` precision, whereas the two NEON programs use `float` for path simulation, and `float` normals need fewer random draws. In `pricer_neon`, random number generation and `std::exp` are still scalar; only the payoff and accumulation use NEON.

To separate precision from SIMD, the following were measured at 50M paths:

- Threaded with `double`: 0.137 s
- Same threaded program with only its random numbers and price path switched to `float` (temporary edit, not in the repo): 0.073 s
- Threaded + NEON (`pricer_neon`): 0.033 s
- Fully vectorized (`pricer_neon_fully_vectorized`): 0.016 s

Timing boundaries also differ slightly: `pricer` starts its timer after generator seeding, while the three threaded programs include thread creation, per-thread seeding, joining, and final reduction inside their timed region.

## Project layout

- `Makefile` - build, test, benchmark, and clean targets
- `base/pricer.cpp` - single-threaded `double` baseline
- `threaded/pricer_threaded.cpp` - multi-threaded `double` version
- `SIMD/pricer_neon.cpp` - multi-threaded `float` paths with NEON payoff and `double` accumulators
- `SIMD/pricer_neon_fully_vectorized.cpp` - multi-threaded NEON `xoshiro128++`, SLEEF math, and NEON payoff
- `tests/test_prices.py` - Black-Scholes accuracy, edge-case, determinism, and CLI checks
- `scripts/bench.py` - benchmark runner producing the Markdown table
- `LICENSE` - MIT License

## Known limits

- Option parameters are hard-coded; only path count and seed are configurable via CLI.
- Prices a single European call only (no puts, Greeks, path-dependent payoffs, or variance reduction).
- `pricer_neon` leaves RNG and `std::exp` scalar; only payoff and accumulation are vectorized.
- Precision differs between scalar (`double`) and NEON (`float` paths with `double` accumulators) versions.
- SIMD programs require ARM (`arm64` / `aarch64`); `pricer_neon_fully_vectorized` requires SLEEF (Homebrew on macOS by default).
- Default seeding and timing differ: `pricer` uses a fixed default seed and excludes RNG setup from its timer, while the threaded versions draw a default seed from `std::random_device` and time thread spawn, seeding, and join.
- `pricer_neon_fully_vectorized` discards the second normal vector for a short tail of 4 or more paths and uses a scalar `std::mt19937` fallback for any final remainder below 4 paths.

## Earlier results (not reproduced)

Recorded in an earlier version of this README on a MacBook Pro (Apple M4, 14 cores) for 10,000,000 simulations with `g++-15` (and different compiler flags on the last target). The multi-threaded row was estimated by multiplying a 1M-simulation run (`0.003056 s`) by 10.

| Version | Time Elapsed (s) | Speedup (vs. Baseline) |
| :--- | ---: | ---: |
| 1. Baseline (Single-Thread, `double`) | 0.205796 | 1.00x |
| 2. Multi-Threaded (14 Cores, `double`) | ~0.03056 | ~6.73x |
| 3. Threaded + NEON (14 Cores, `float`) | 0.012407 | 16.60x |
| 4. Threaded + sleef + NEON (14 Cores, `float`) | 0.00719 | 28.60x |

## Licence

MIT License. See [LICENSE](LICENSE).
