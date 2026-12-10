#include "softmax.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace adc014 {
namespace {
struct MergeState {
    double max = 0.0;
    double sum = 0.0;
};

// Merge a completed chunk (chunk_max, chunk_sum measured relative to
// chunk_max) into the running state. Every exponent is <= 0.
void merge_chunk(MergeState& state, double chunk_max, double chunk_sum,
                 bool first_chunk) {
    if (first_chunk) {
        state.max = chunk_max;
        state.sum = chunk_sum;
        return;
    }
    if (chunk_max <= state.max) {
        state.sum += chunk_sum * std::exp(chunk_max - state.max);
    } else {
        const double correction = std::exp(state.max - chunk_max);
        state.sum = state.sum * correction + chunk_sum;
        state.max = chunk_max;
    }
}
}  // namespace

std::vector<double> softmax(std::span<const float> input) {
    const std::size_t n = input.size();
    if (n == 0) return {};

    MergeState state;
    for (std::size_t begin = 0; begin < n; begin += softmax_chunk_size) {
        const std::size_t len = std::min(softmax_chunk_size, n - begin);
        const auto chunk = input.subspan(begin, len);

        double chunk_max = static_cast<double>(chunk[0]);
        if (!std::isfinite(chunk[0]))
            throw std::invalid_argument("softmax: non-finite input at index " +
                                        std::to_string(begin));
        for (std::size_t i = 1; i < len; ++i) {
            const float value = chunk[i];
            if (!std::isfinite(value))
                throw std::invalid_argument(
                    "softmax: non-finite input at index " +
                    std::to_string(begin + i));
            chunk_max = std::max(chunk_max, static_cast<double>(value));
        }

        double chunk_sum = 0.0;
        for (float value : chunk)
            chunk_sum += std::exp(static_cast<double>(value) - chunk_max);
        merge_chunk(state, chunk_max, chunk_sum, begin == 0);
    }

    std::vector<double> output(n);
    // Output with an explicit division instead of exp(x - (max + log(sum))):
    // when the maximum is strongly negative, log(sum) (order 1) would be
    // swallowed when added to max and every weight would collapse to 1.
    // Here every exponent stays <= 0 and the two factors are combined by
    // division at the output's own magnitude.
    const double inv_total = 1.0 / state.sum;
    for (std::size_t i = 0; i < n; ++i)
        output[i] =
            std::exp(static_cast<double>(input[i]) - state.max) * inv_total;
    return output;
}

std::vector<double> softmax_reference_f64(std::span<const float> input) {
    const std::size_t n = input.size();
    if (n == 0) return {};
    double max_value = static_cast<double>(input[0]);
    for (std::size_t i = 1; i < n; ++i)
        max_value = std::max(max_value, static_cast<double>(input[i]));
    double total = 0.0;
    for (float value : input)
        total += std::exp(static_cast<double>(value) - max_value);
    std::vector<double> output(n);
    for (std::size_t i = 0; i < n; ++i)
        output[i] = std::exp(static_cast<double>(input[i]) - max_value) / total;
    return output;
}
}  // namespace adc014
