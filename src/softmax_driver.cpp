// Driver for the independent high-precision cross-check.
//
// Protocol (single case per invocation):
//   argv[1] = "prod" (default) runs adc014::softmax, "ref" runs the f64
//   two-pass reference.
//   stdin:  n followed by n float hex tokens (float.hex()), whitespace
//           separated.
//   stdout: on success, n lines of double hex tokens; on rejected input a
//           single line starting with "ERROR".
#include "softmax.hpp"
#include <cstddef>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::size_t n = 0;
    if (!(std::cin >> n)) return 2;
    std::vector<float> input(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::string token;
        if (!(std::cin >> token)) return 2;
        input[i] = std::stof(token);  // supports 0x...p... hex floats
    }
    try {
        const auto output = (argc > 1 && std::string(argv[1]) == "ref")
                                ? adc014::softmax_reference_f64(input)
                                : adc014::softmax(input);
        for (double value : output)
            std::cout << std::hexfloat << value << '\n';
    } catch (const std::exception& error) {
        std::cout << "ERROR " << error.what() << '\n';
        return 1;
    }
    return 0;
}
