#include "softmax.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
std::vector<float> make_workload(std::size_t count) {
    std::vector<float> out(count);
    std::uint32_t state = 42;
    for (float& value : out) {
        state = state * 1664525u + 1013904223u;
        // Mix moderate magnitudes; the stable path never evaluates a
        // positive exponent regardless of the range.
        value = static_cast<float>(static_cast<int>(state % 4001) - 2000) /
                100.0f;
    }
    return out;
}

double best_ns_per_call(const std::span<const float> input,
                        std::vector<double> (*fn)(std::span<const float>),
                        int repetitions) {
    volatile double checksum = 0.0;
    double best = 1e18;
    for (int run = 0; run < 9; ++run) {
        const auto start = std::chrono::steady_clock::now();
        for (int repeat = 0; repeat < repetitions; ++repeat) {
            auto out = fn(input);
            checksum = checksum + out[out.size() / 2];
        }
        const auto stop = std::chrono::steady_clock::now();
        if (run)
            best = std::min(best,
                std::chrono::duration<double, std::nano>(stop - start).count()
                    / repetitions);
    }
    return best;
}
}  // namespace

int main() {
    for (std::size_t count : {15u, 127u, 1024u, 4097u, 1u << 20, 1u << 22}) {
        const auto values = make_workload(count);
        const std::span<const float> input(values);

        const auto prod = adc014::softmax(input);
        const auto ref = adc014::softmax_reference_f64(input);
        double prod_sum = 0.0, ref_sum = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            if (std::abs(prod[i] - ref[i]) > 1e-12 + 1e-12 * std::abs(ref[i]))
                throw std::runtime_error("softmax bench: mismatch at index");
            prod_sum += prod[i];
            ref_sum += ref[i];
        }
        if (std::abs(prod_sum - 1.0) > 1e-10 ||
            std::abs(ref_sum - 1.0) > 1e-10)
            throw std::runtime_error("softmax bench: outputs do not sum to 1");

        const int repetitions = count < 1024 ? 2000 : (count < 100000 ? 200 : 5);
        const double prod_ns = best_ns_per_call(input, adc014::softmax,
                                                repetitions);
        const double ref_ns = best_ns_per_call(
            input, adc014::softmax_reference_f64, repetitions);
        std::cout << "n=" << count
                  << " prod_ns=" << prod_ns
                  << " prod_ns_per_elem=" << prod_ns / static_cast<double>(count)
                  << " ref_ns=" << ref_ns
                  << " ref_ns_per_elem=" << ref_ns / static_cast<double>(count)
                  << " speedup=" << ref_ns / prod_ns
                  << " sum_err=" << std::abs(prod_sum - 1.0) << "\n";
    }
}
