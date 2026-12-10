#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace adc014 {
// Numerically stable softmax over a float span.
//
// Empty input returns an empty vector. Any NaN, +inf or -inf element makes
// the call fail with std::invalid_argument before the result buffer is
// allocated. The implementation keeps one chunk-max / chunk-sum pair per
// block and rescales running totals when merging blocks, so every exponent
// evaluated is <= 0: large values cannot overflow and strongly negative
// values only underflow to zero without corrupting the total.
//
// Residency: apart from the input, the call owns exactly one heap block,
// the returned vector of n doubles; block state is scalar.
std::vector<double> softmax(std::span<const float> input);

// Element-wise two-pass reference in double precision: pass one finds the
// maximum, pass two accumulates exp(x - max), then every output is divided
// by that sum. Used as the in-process high-precision cross-check and as
// the benchmark counterpart.
std::vector<double> softmax_reference_f64(std::span<const float> input);

// Chunk width used by the production path; exposed for boundary tests.
inline constexpr std::size_t softmax_chunk_size = 1024;
}
