#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>

namespace {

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

} // namespace

int main(int argc, char *argv[]) {
    /*
    init stock price
    strike price
    risk free interest
    volatility
    time to maturity
    no of sims
    */
    const double S0 = 100.0;
    const double K = 105.0;
    const double r = 0.05;
    const double sigma = 0.2;
    const double T = 1.0;

    std::int64_t N = 10000000;
    std::uint64_t seed = 1337;

    if (argc > 3) {
        std::cerr << "Usage: " << argv[0] << " [paths] [seed]\n";
        return 1;
    }
    if (argc >= 2 && !parse_positive_int64(argv[1], N)) {
        std::cerr << "Invalid path count: " << argv[1] << "\n";
        return 1;
    }
    if (argc >= 3 && !parse_seed(argv[2], seed)) {
        std::cerr << "Invalid seed: " << argv[2] << "\n";
        return 1;
    }

    std::mt19937 generator(static_cast<std::uint32_t>(seed ^ (seed >> 32)));
    std::normal_distribution<double> distribution(0.0, 1.0);

    const double drift = (r - 0.5 * sigma * sigma) * T;
    const double vol_sqrt_T = sigma * std::sqrt(T);
    const double discount = std::exp(-r * T);

    double total_payoff = 0.0;
    double total_payoff_sq = 0.0;

    auto start_timer = std::chrono::steady_clock::now();

    for (std::int64_t i = 0; i < N; ++i) {
        double Z = distribution(generator);
        double ST = S0 * std::exp(drift + vol_sqrt_T * Z);
        double payoff = std::max(0.0, ST - K);
        total_payoff += payoff;
        total_payoff_sq += payoff * payoff;
    }

    double mean_payoff = total_payoff / static_cast<double>(N);
    // multiplying so we adjust for interest rate
    double options_price = mean_payoff * discount;
    double stderr_price = 0.0;
    if (N > 1) {
        double variance = (total_payoff_sq - static_cast<double>(N) * mean_payoff * mean_payoff) / static_cast<double>(N - 1);
        if (variance < 0.0) {
            variance = 0.0;
        }
        stderr_price = discount * std::sqrt(variance / static_cast<double>(N));
    }

    auto end_time = std::chrono::steady_clock::now();
    std::chrono::duration<double> duration = end_time - start_timer;

    std::cout << "--- Baseline Monte Carlo ---" << std::endl;
    std::cout << "Simulations:    " << N << std::endl;
    std::cout << "Option Price:   " << options_price << std::endl;
    std::cout << "Time Elapsed: " << duration.count() << " seconds" << std::endl;
    std::cout << std::fixed << std::setprecision(6)
              << "price=" << options_price
              << " stderr=" << stderr_price
              << " paths=" << N
              << " seconds=" << duration.count() << std::endl;

    return 0;
}
