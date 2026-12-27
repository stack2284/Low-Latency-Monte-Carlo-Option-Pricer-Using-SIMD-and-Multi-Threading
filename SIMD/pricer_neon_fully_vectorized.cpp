// brew install sleef
// Build via `make` (builds into build/pricer_neon_fully_vectorized)

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#include <arm_neon.h>
#include <sleef.h>

namespace {

inline std::uint64_t splitmix64(std::uint64_t &state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

bool parse_positive_int64(const char *s, std::int64_t &out) {
    if (s == nullptr || s[0] < '0' || s[0] > '9') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    long long val = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || val <= 0) {
        return false;
    }
    out = static_cast<std::int64_t>(val);
    return true;
}

bool parse_seed(const char *s, std::uint64_t &out) {
    if (s == nullptr || s[0] < '0' || s[0] > '9') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    unsigned long long val = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    out = static_cast<std::uint64_t>(val);
    return true;
}

struct ThreadResult {
    double sum = 0.0;
    double sum_sq = 0.0;
};

} // namespace

/**
 * 4-way parallel SIMD Pseudo-Random Number Generator (PRNG).
 * Implements xoshiro128++ adapted for ARM NEON.
 */
struct PRNG_NEON
{
    // Four parallel states, one for each "lane" of the SIMD register
    uint32x4_t s0, s1, s2, s3;

    // Seed all 4 lanes independently from (seed, thread_id) via splitmix64
    PRNG_NEON(std::uint64_t seed, int thread_id)
    {
        std::uint64_t sm_state = seed ^ (static_cast<std::uint64_t>(thread_id) * 0x9e3779b97f4a7c15ULL);
        sm_state = splitmix64(sm_state);

        std::uint32_t s0_arr[4];
        std::uint32_t s1_arr[4];
        std::uint32_t s2_arr[4];
        std::uint32_t s3_arr[4];

        for (int lane = 0; lane < 4; ++lane)
        {
            std::uint64_t r0 = splitmix64(sm_state);
            std::uint64_t r1 = splitmix64(sm_state);
            s0_arr[lane] = static_cast<std::uint32_t>(r0);
            s1_arr[lane] = static_cast<std::uint32_t>(r0 >> 32);
            s2_arr[lane] = static_cast<std::uint32_t>(r1);
            s3_arr[lane] = static_cast<std::uint32_t>(r1 >> 32);
            if ((s0_arr[lane] | s1_arr[lane] | s2_arr[lane] | s3_arr[lane]) == 0u)
            {
                s0_arr[lane] = 1u;
            }
        }

        s0 = vld1q_u32(s0_arr);
        s1 = vld1q_u32(s1_arr);
        s2 = vld1q_u32(s2_arr);
        s3 = vld1q_u32(s3_arr);
    }

    // Compile-time shift rotation required by NEON immediate shift intrinsics
    template <int K>
    static inline uint32x4_t rotl(const uint32x4_t x)
    {
        static_assert(K > 0 && K < 32, "Rotation shift must be in (0, 32)");
        return vorrq_u32(vshlq_n_u32(x, K), vshrq_n_u32(x, 32 - K));
    }

    // Generate 4 parallel random 32-bit integers using xoshiro128++
    inline uint32x4_t next_u32()
    {
        const uint32x4_t result = vaddq_u32(rotl<7>(vaddq_u32(s0, s3)), s0);
        const uint32x4_t t = vshlq_n_u32(s1, 9);

        s2 = veorq_u32(s2, s0);
        s3 = veorq_u32(s3, s1);
        s1 = veorq_u32(s1, s2);
        s0 = veorq_u32(s0, s3);

        s2 = veorq_u32(s2, t);
        s3 = rotl<11>(s3);

        return result;
    }

    // Generate 4 parallel floats strictly in (0, 1):
    // Maps the top 23 random bits to odd integers in {1, 3, ..., 2^24 - 1} * 2^-24,
    // which lies in [2^-24, 1 - 2^-24] so 0.0f is never passed to log.
    inline float32x4_t next_float()
    {
        const uint32x4_t u = next_u32();
        const uint32x4_t odd24 = vorrq_u32(vshrq_n_u32(u, 8), vdupq_n_u32(1u));
        return vmulq_f32(vcvtq_f32_u32(odd24), vdupq_n_f32(1.0f / 16777216.0f));
    }

    // Box-Muller transform producing 8 standard normal values (both cos and sin)
    inline void next_normal_pair(float32x4_t &z1, float32x4_t &z2)
    {
        const float32x4_t v_two_pi = vdupq_n_f32(6.28318530717958647692f);
        const float32x4_t v_minus_two = vdupq_n_f32(-2.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);

        float32x4_t u1 = next_float();
        float32x4_t u2 = next_float();

        float32x4_t v_log_u1 = Sleef_logf4_u35(u1);
        float32x4_t v_rad = vmulq_f32(u2, v_two_pi);

        // Sleef_sincosf4_u35 computes sin (.x) and cos (.y) together
        Sleef_float32x4_t_2 v_sincos = Sleef_sincosf4_u35(v_rad);

        float32x4_t v_neg2log = vmaxq_f32(v_zero, vmulq_f32(v_minus_two, v_log_u1));
        float32x4_t common = vsqrtq_f32(v_neg2log);

        z1 = vmulq_f32(common, v_sincos.y);
        z2 = vmulq_f32(common, v_sincos.x);
    }
};

void run_simulation_thread(
    std::int64_t N_Thread,
    int thread_id,
    std::uint64_t seed,
    float S0,
    float K,
    float r,
    float sigma,
    float T,
    ThreadResult &output_thread)
{
    PRNG_NEON rng(seed, thread_id);

    // Pre-calculate constants
    const float drift = (r - 0.5f * sigma * sigma) * T;
    const float vol_sqrt_T = sigma * std::sqrt(T);

    // Pre-load constants into NEON registers
    const float32x4_t v_S0 = vdupq_n_f32(S0);
    const float32x4_t v_K = vdupq_n_f32(K);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_drift = vdupq_n_f32(drift);
    const float32x4_t v_vol_sqrt_T = vdupq_n_f32(vol_sqrt_T);

    // Double-precision vector accumulators for payoff and payoff^2
    float64x2_t v_sum_lo = vdupq_n_f64(0.0);
    float64x2_t v_sum_hi = vdupq_n_f64(0.0);
    float64x2_t v_sq_lo = vdupq_n_f64(0.0);
    float64x2_t v_sq_hi = vdupq_n_f64(0.0);

    auto accumulate_4 = [&](float32x4_t v_Z) {
        float32x4_t v_term = vmlaq_f32(v_drift, v_vol_sqrt_T, v_Z);
        float32x4_t v_exp = Sleef_expf4_u10(v_term);
        float32x4_t v_ST = vmulq_f32(v_S0, v_exp);
        float32x4_t v_payoff = vmaxq_f32(v_zero, vsubq_f32(v_ST, v_K));

        float64x2_t p_lo = vcvt_f64_f32(vget_low_f32(v_payoff));
        float64x2_t p_hi = vcvt_f64_f32(vget_high_f32(v_payoff));
        v_sum_lo = vaddq_f64(v_sum_lo, p_lo);
        v_sum_hi = vaddq_f64(v_sum_hi, p_hi);
        v_sq_lo = vfmaq_f64(v_sq_lo, p_lo, p_lo);
        v_sq_hi = vfmaq_f64(v_sq_hi, p_hi, p_hi);
    };

    // Process 8 simulations per Box-Muller pair (using both cos and sin)
    std::int64_t remaining = N_Thread;
    while (remaining >= 8)
    {
        float32x4_t z1, z2;
        rng.next_normal_pair(z1, z2);
        accumulate_4(z1);
        accumulate_4(z2);
        remaining -= 8;
    }

    if (remaining >= 4)
    {
        float32x4_t z1, z2;
        rng.next_normal_pair(z1, z2);
        (void)z2;
        accumulate_4(z1);
        remaining -= 4;
    }

    double total_sum = vgetq_lane_f64(v_sum_lo, 0) + vgetq_lane_f64(v_sum_lo, 1)
                     + vgetq_lane_f64(v_sum_hi, 0) + vgetq_lane_f64(v_sum_hi, 1);
    double total_sum_sq = vgetq_lane_f64(v_sq_lo, 0) + vgetq_lane_f64(v_sq_lo, 1)
                        + vgetq_lane_f64(v_sq_hi, 0) + vgetq_lane_f64(v_sq_hi, 1);

    // Process remaining 0..3 simulations with a single per-thread scalar generator
    if (remaining > 0)
    {
        std::uint64_t tail_state = seed ^ ((static_cast<std::uint64_t>(thread_id) + 1ULL) * 0x517cc1b727220a95ULL);
        std::seed_seq tail_seq{
            static_cast<std::uint32_t>(splitmix64(tail_state)),
            static_cast<std::uint32_t>(splitmix64(tail_state))
        };
        std::mt19937 scalar_gen(tail_seq);
        std::normal_distribution<float> scalar_dist(0.0f, 1.0f);

        while (remaining > 0)
        {
            --remaining;
            float Z = scalar_dist(scalar_gen);
            float ST = S0 * std::exp(drift + vol_sqrt_T * Z);
            double payoff = static_cast<double>(std::max(0.0f, ST - K));
            total_sum += payoff;
            total_sum_sq += payoff * payoff;
        }
    }

    output_thread.sum = total_sum;
    output_thread.sum_sq = total_sum_sq;
}

int main(int argc, char *argv[])
{
    const float S0 = 100.0f;
    const float K = 105.0f;
    const float r = 0.05f;
    const float sigma = 0.2f;
    const float T = 1.0f;

    std::int64_t N = 10000000;
    std::uint64_t seed = 0;
    bool has_seed = false;

    if (argc > 3) {
        std::cerr << "Usage: " << argv[0] << " [paths] [seed]\n";
        return 1;
    }
    if (argc >= 2 && !parse_positive_int64(argv[1], N)) {
        std::cerr << "Invalid path count: " << argv[1] << "\n";
        return 1;
    }
    if (argc >= 3) {
        if (!parse_seed(argv[2], seed)) {
            std::cerr << "Invalid seed: " << argv[2] << "\n";
            return 1;
        }
        has_seed = true;
    }
    if (!has_seed) {
        std::random_device rd;
        seed = (static_cast<std::uint64_t>(rd()) << 32) | static_cast<std::uint64_t>(rd());
    }

    unsigned int hw_threads = std::thread::hardware_concurrency();
    if (hw_threads == 0) {
        hw_threads = 1;
    }
    const int num_threads = static_cast<int>(std::min<std::int64_t>(hw_threads, N));
    const std::int64_t base_paths = N / num_threads;
    const std::int64_t remainder = N % num_threads;

    std::vector<std::thread> threads(num_threads);
    std::vector<ThreadResult> partial_outputs(num_threads);

    std::cout << "--- Fully Vectorized (NEON + SLEEF) Monte Carlo ---" << std::endl;
    std::cout << "Total Simulations: " << N << std::endl;
    std::cout << "Using " << num_threads << " threads" << std::endl;
    std::cout << "Sims per thread:   " << base_paths << std::endl;

    auto start = std::chrono::steady_clock::now();

    std::int64_t total_paths = 0;
    for (int i = 0; i < num_threads; ++i)
    {
        std::int64_t thread_paths = base_paths + (static_cast<std::int64_t>(i) < remainder ? 1 : 0);
        total_paths += thread_paths;
        threads[i] = std::thread(
            run_simulation_thread,
            thread_paths,
            i,
            seed,
            S0,
            K,
            r,
            sigma,
            T,
            std::ref(partial_outputs[i])
        );
    }

    for (std::thread &it : threads)
    {
        it.join();
    }

    double total_payoff = 0.0;
    double total_payoff_sq = 0.0;
    for (const ThreadResult &it : partial_outputs)
    {
        total_payoff += it.sum;
        total_payoff_sq += it.sum_sq;
    }

    const double discount = std::exp(-static_cast<double>(r) * static_cast<double>(T));
    double mean_payoff = total_payoff / static_cast<double>(total_paths);
    double option_price = mean_payoff * discount;
    double stderr_price = 0.0;
    if (total_paths > 1) {
        double variance = (total_payoff_sq - static_cast<double>(total_paths) * mean_payoff * mean_payoff) / static_cast<double>(total_paths - 1);
        if (variance < 0.0) {
            variance = 0.0;
        }
        stderr_price = discount * std::sqrt(variance / static_cast<double>(total_paths));
    }

    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double> duration = end - start;

    std::cout << "Option Price:      " << option_price << std::endl;
    std::cout << "Time Elapsed:    " << duration.count() << " seconds" << std::endl;
    std::cout << std::fixed << std::setprecision(6)
              << "price=" << option_price
              << " stderr=" << stderr_price
              << " paths=" << total_paths
              << " seconds=" << duration.count() << std::endl;

    return 0;
}

