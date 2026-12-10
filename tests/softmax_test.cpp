#include "softmax.hpp"
#include <algorithm>
#include <cassert>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
// --- Heap residency accounting ---------------------------------------------
// Every allocation routed through the replaceable global operators is
// counted. The softmax contract permits exactly one resident block beyond
// the input: the result vector.
std::size_t g_live_blocks = 0;
std::size_t g_live_bytes = 0;
std::size_t g_peak_live_blocks = 0;

void track_new(std::size_t size) {
    ++g_live_blocks;
    g_live_bytes += size;
    g_peak_live_blocks = std::max(g_peak_live_blocks, g_live_blocks);
}
void track_delete(void* ptr, std::size_t size) noexcept {
    if (ptr == nullptr) return;
    --g_live_blocks;
    g_live_bytes -= size;
}
}  // namespace

void* operator new(std::size_t size) {
    if (void* p = std::malloc(size)) { track_new(size); return p; }
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    if (void* p = std::malloc(size)) { track_new(size); return p; }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t size) noexcept { track_delete(p, size); std::free(p); }
void operator delete[](void* p, std::size_t size) noexcept { track_delete(p, size); std::free(p); }

namespace {
constexpr double kSumTol = 1e-10;

void check_against_f64(const std::vector<float>& values) {
    const std::span<const float> input(values);
    const auto got = adc014::softmax(input);
    const auto ref = adc014::softmax_reference_f64(input);
    assert(got.size() == ref.size());
    double total = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        assert(std::isfinite(got[i]));
        assert(std::abs(got[i] - ref[i]) <= 1e-12 + 1e-12 * std::abs(ref[i]));
        total += got[i];
    }
    if (!values.empty()) assert(std::abs(total - 1.0) <= kSumTol);
}

void softmax_guard_check() {
    const long page = sysconf(_SC_PAGESIZE);
    assert(page > 0);
    void* memory = mmap(nullptr, static_cast<std::size_t>(page) * 2,
                        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(memory != MAP_FAILED);
    auto* boundary = static_cast<char*>(memory) + page;
    assert(mprotect(boundary, static_cast<std::size_t>(page), PROT_NONE) == 0);
    // A valid span ending on the guard page must fit entirely in the
    // readable page: at most page/sizeof(float) elements. Lengths beyond
    // that cannot be represented here and belong to the ordinary sweep.
    const std::size_t capacity =
        static_cast<std::size_t>(page) / sizeof(float);  // 1024 on 4 KiB
    const std::size_t lengths[] = {0, 1, 2, 3, 7, 15, 31, 63, 127, 255,
                                   capacity - 1, capacity};
    for (std::size_t count : lengths) {
        auto* start = reinterpret_cast<float*>(boundary) - count;
        for (std::size_t i = 0; i < count; ++i)
            start[i] = static_cast<float>(static_cast<int>(i % 11) - 5);
        const std::span<const float> input(start, count);
        if (count == 0) {
            assert(adc014::softmax(input).empty());
            continue;
        }
        const auto got = adc014::softmax(input);  // over-read would SIGSEGV
        const auto ref = adc014::softmax_reference_f64(input);
        assert(got.size() == count);
        double total = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            assert(std::abs(got[i] - ref[i]) <= 1e-12 + 1e-12 * std::abs(ref[i]));
            total += got[i];
        }
        assert(std::abs(total - 1.0) <= kSumTol);
    }
    munmap(memory, static_cast<std::size_t>(page) * 2);
}

void check_nonfinite_rejected(const std::vector<float>& values,
                              std::size_t bad_index) {
    try {
        (void)adc014::softmax(values);
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        assert(message.find(std::to_string(bad_index)) != std::string::npos);
        return;
    }
    assert(!"non-finite input must raise invalid_argument with its index");
}
}  // namespace

int main() {
    // Empty input has an explicit empty-result boundary.
    {
        const std::vector<float> empty;
        const auto out = adc014::softmax(empty);
        assert(out.empty());
    }

    // Length and offset sweep around the 1024-element chunk width.
    for (std::size_t count = 0; count <= 2100; ++count) {
        std::vector<float> values(count + 3);
        std::uint32_t state = 42;
        for (float& v : values) {
            state = state * 1664525u + 1013904223u;
            v = static_cast<float>(static_cast<int>(state % 2001) - 1000) /
                1000.0f;
        }
        for (std::size_t offset = 0; offset < 4; ++offset)
            check_against_f64(std::vector<float>(
                values.begin() + static_cast<std::ptrdiff_t>(offset),
                values.begin() + static_cast<std::ptrdiff_t>(offset + count)));
    }

    // Strongly negative values: naive exp(x) underflows; the stable path
    // must keep the full, correctly shaped distribution.
    check_against_f64({-1000.0f, -1001.5f, -1003.25f, -1000.0f, -1010.0f});
    check_against_f64({-1e30f, -1e30f - 1.0f, -1e30f - 2.0f});

    // Nearly equal largest-finite values: direct exp() would yield inf.
    const uint32_t max_bits = 0x7F7FFFFFu;
    const float flt_max = std::bit_cast<float>(max_bits);
    const float flt_max_1 = std::bit_cast<float>(max_bits - 1);
    const float flt_max_2 = std::bit_cast<float>(max_bits - 2);
    check_against_f64({flt_max, flt_max_1, flt_max_2, flt_max});

    // Nearly equal values separated by single f32 ulps near 1.0.
    check_against_f64({1.0f, std::nextafter(1.0f, 2.0f), 1.0f,
                       std::nextafter(1.0f, 0.0f)});

    // Non-finite inputs fail loudly with the offending index, including in
    // a guard tail after a full chunk.
    check_nonfinite_rejected({1.0f, std::numeric_limits<float>::infinity(), 2.0f}, 1);
    check_nonfinite_rejected({1.0f, -std::numeric_limits<float>::infinity(), 2.0f}, 1);
    check_nonfinite_rejected({1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f}, 1);
    {
        std::vector<float> tail_bad(1025, 0.5f);
        tail_bad[1024] = std::numeric_limits<float>::infinity();
        check_nonfinite_rejected(tail_bad, 1024);
    }

    // Residency: at most one live heap block beyond the input, and after
    // return exactly the result vector's block remains accounted for.
    {
        const std::vector<float> values(5000, 0.25f);
        const std::size_t before_blocks = g_live_blocks;
        const std::size_t before_bytes = g_live_bytes;
        g_peak_live_blocks = before_blocks;
        auto out = adc014::softmax(values);
        assert(g_peak_live_blocks - before_blocks <= 1);
        assert(g_live_blocks - before_blocks == 1);
        assert(g_live_bytes - before_bytes == out.size() * sizeof(double));
    }
    {
        const std::vector<float> empty;
        const std::size_t before_blocks = g_live_blocks;
        g_peak_live_blocks = before_blocks;
        auto out = adc014::softmax(empty);
        assert(g_peak_live_blocks == before_blocks);
        assert(g_live_blocks == before_blocks);
        (void)out;
    }

    // Guard-page tail: the last valid element abuts an unreadable page.
    softmax_guard_check();

    std::cout << "softmax finite/nonfinite, residency and guard-page "
                 "checks passed\n";
}
