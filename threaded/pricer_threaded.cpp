// clang++ -O3 -std=c++17 -pthread pricer_threaded.cpp -o pricer_threaded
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
    std::int64_t N_Thread,
    int thread_id,
    std::uint64_t seed,
    double S0,
    double K,
    double r,
    double sigma,
    double T,
    ThreadResult &output_thread
) {
    std::uint64_t sm_state = seed ^ (static_cast<std::uint64_t>(thread_id) * 0x9e3779b97f4a7c15ULL);
    sm_state = splitmix64(sm_state);
    std::seed_seq seq{
        static_cast<std::uint32_t>(splitmix64(sm_state)),
        static_cast<std::uint32_t>(splitmix64(sm_state)),
        static_cast<std::uint32_t>(splitmix64(sm_state)),
        static_cast<std::uint32_t>(splitmix64(sm_state))
    };
    std::mt19937 generator(seq);
    std::normal_distribution<double> distribution_normal(0.0, 1.0);

    double total_thread_sum = 0.0;
    double total_thread_sum_sq = 0.0;

    const double sqrt_t = std::sqrt(T);
    const double drift = (r - 0.5 * sigma * sigma) * T;
    const double vol_sqrt_T = sigma * sqrt_t;

    for (std::int64_t i = 0; i < N_Thread; ++i) {
        double Z = distribution_normal(generator);
        double ST = S0 * std::exp(drift + Z * vol_sqrt_T);
        double payoff = std::max(0.0, ST - K);
        total_thread_sum += payoff;
        total_thread_sum_sq += payoff * payoff;
    }
    output_thread.sum = total_thread_sum;
    output_thread.sum_sq = total_thread_sum_sq;
}

int main(int argc, char *argv[]) {
    const double S0 = 100.0;
    const double K = 105.0;
    const double r = 0.05;
    const double sigma = 0.2;
    const double T = 1.0;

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

    std::cout << "--- Multi-Threaded Monte Carlo ---" << std::endl;
    std::cout << "Total Simulations: " << N << std::endl;
    std::cout << "Using " << num_threads << " threads" << std::endl;
    std::cout << "Sims per thread:   " << base_paths << std::endl;

    auto start = std::chrono::steady_clock::now();

    std::int64_t total_paths = 0;
    for (int i = 0; i < num_threads; ++i) {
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

    for (std::thread &it : threads) {
        it.join();
    }

    double total_payoff = 0.0;
    double total_payoff_sq = 0.0;
    for (const ThreadResult &it : partial_outputs) {
        total_payoff += it.sum;
        total_payoff_sq += it.sum_sq;
    }

    const double discount = std::exp(-r * T);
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

