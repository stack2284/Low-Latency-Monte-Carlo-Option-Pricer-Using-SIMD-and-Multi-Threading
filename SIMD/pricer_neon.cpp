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

// ARM NEON header
#include <arm_neon.h>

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

void run_simulation_thread(
    std::int64_t N_thread,
    int thread_id,
    std::uint64_t seed,
    float S0,
    float K,
    float r,
    float sigma,
    float T,
    ThreadResult &output_thread)
{
    std::uint64_t sm_state = seed ^ (static_cast<std::uint64_t>(thread_id) * 0x9e3779b97f4a7c15ULL);
    sm_state = splitmix64(sm_state);
    std::seed_seq seq{
        static_cast<std::uint32_t>(splitmix64(sm_state)),
        static_cast<std::uint32_t>(splitmix64(sm_state)),
        static_cast<std::uint32_t>(splitmix64(sm_state)),
        static_cast<std::uint32_t>(splitmix64(sm_state))
    };
    std::mt19937 generator(seq);
    std::normal_distribution<float> distribution_normal(0.0f, 1.0f);

    // Precalculate scalar constants
    const float drift = (r - 0.5f * sigma * sigma) * T;
    const float vol_sqrt_t = sigma * std::sqrt(T);

    // Preloading constants in vectors
    const float32x4_t v_K = vdupq_n_f32(K);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);

    // Accumulate payoff and payoff^2 in double lanes to avoid float32 drift
    float64x2_t v_sum_lo = vdupq_n_f64(0.0);
    float64x2_t v_sum_hi = vdupq_n_f64(0.0);
    float64x2_t v_sq_lo = vdupq_n_f64(0.0);
    float64x2_t v_sq_hi = vdupq_n_f64(0.0);

    std::int64_t sim_cnt = N_thread;
    float ST_array[4];

    while (sim_cnt >= 4)
    {
        sim_cnt -= 4;

        // --- SCALAR PART ---
        for (int i = 0; i < 4; ++i)
        {
            float Z = distribution_normal(generator);
            ST_array[i] = S0 * std::exp(drift + Z * vol_sqrt_t);
        }

        // --- VECTOR PART ---
        float32x4_t v_ST = vld1q_f32(ST_array);
        float32x4_t v_payoff = vmaxq_f32(v_zero, vsubq_f32(v_ST, v_K));

        float64x2_t p_lo = vcvt_f64_f32(vget_low_f32(v_payoff));
        float64x2_t p_hi = vcvt_f64_f32(vget_high_f32(v_payoff));
        v_sum_lo = vaddq_f64(v_sum_lo, p_lo);
        v_sum_hi = vaddq_f64(v_sum_hi, p_hi);
        v_sq_lo = vfmaq_f64(v_sq_lo, p_lo, p_lo);
        v_sq_hi = vfmaq_f64(v_sq_hi, p_hi, p_hi);
    }

    double total_sum = vgetq_lane_f64(v_sum_lo, 0) + vgetq_lane_f64(v_sum_lo, 1)
                     + vgetq_lane_f64(v_sum_hi, 0) + vgetq_lane_f64(v_sum_hi, 1);
    double total_sum_sq = vgetq_lane_f64(v_sq_lo, 0) + vgetq_lane_f64(v_sq_lo, 1)
                        + vgetq_lane_f64(v_sq_hi, 0) + vgetq_lane_f64(v_sq_hi, 1);

    while (sim_cnt > 0)
    {
        --sim_cnt;
        float Z = distribution_normal(generator);
        float ST = S0 * std::exp(drift + vol_sqrt_t * Z);
        double payoff = static_cast<double>(std::max(0.0f, ST - K));
        total_sum += payoff;
        total_sum_sq += payoff * payoff;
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

    std::cout << "--- Multi-Threaded + NEON SIMD Monte Carlo ---" << std::endl;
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
