#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <dsp/util/FFT.hpp>
#include <gtest/gtest.h>
#include <numbers>
#include <vector>

namespace {

std::vector<std::complex<double>> naiveDft(const std::vector<std::complex<double>>& input) {
    const std::size_t n = input.size();
    std::vector<std::complex<double>> output(n, {0.0, 0.0});
    const double angle_step = -2.0 * std::numbers::pi / static_cast<double>(n);

    for (std::size_t k = 0; k < n; ++k) {
        std::complex<double> sum {0.0, 0.0};
        for (std::size_t m = 0; m < n; ++m) {
            const double angle = angle_step * static_cast<double>(k * m);
            sum += input[m] * std::polar(1.0, angle);
        }
        output[k] = sum;
    }
    return output;
}

void expectComplexNear(std::complex<double> actual,
                       std::complex<double> expected,
                       double tol,
                       std::size_t index) {
    EXPECT_NEAR(actual.real(), expected.real(), tol) << "real at bin " << index;
    EXPECT_NEAR(actual.imag(), expected.imag(), tol) << "imag at bin " << index;
}

} // namespace

TEST(FFT, EmptyAndSizeOneAreNoOps) {
    std::vector<std::complex<double>> empty;
    std::vector<std::complex<double>> empty_scratch;
    dsp::fft(empty, empty_scratch);
    EXPECT_TRUE(empty.empty());

    std::vector<std::complex<double>> single {{3.5, -2.25}};
    std::vector<std::complex<double>> scratch(1);
    dsp::fft(single, scratch);
    expectComplexNear(single[0], {3.5, -2.25}, 1e-12, 0);
}

TEST(FFT, SizeTwoExact) {
    const std::complex<double> a {1.5, -0.5};
    const std::complex<double> b {-0.25, 2.0};
    std::vector<std::complex<double>> buffer {a, b};
    std::vector<std::complex<double>> scratch(2);

    dsp::fft(buffer, scratch);

    expectComplexNear(buffer[0], a + b, 1e-12, 0);
    expectComplexNear(buffer[1], a - b, 1e-12, 1);
}

TEST(FFT, ImpulseAndDelayedImpulse) {
    constexpr std::size_t kN = 32;
    std::vector<std::complex<double>> buffer(kN, {0.0, 0.0});
    std::vector<std::complex<double>> scratch(kN);
    buffer[0] = {1.0, 0.0};

    dsp::fft(buffer, scratch);
    for (std::size_t k = 0; k < kN; ++k) {
        expectComplexNear(buffer[k], {1.0, 0.0}, 1e-12, k);
    }

    constexpr std::size_t kDelay = 5;
    std::fill(buffer.begin(), buffer.end(), std::complex<double> {0.0, 0.0});
    buffer[kDelay] = {1.0, 0.0};

    dsp::fft(buffer, scratch);
    for (std::size_t k = 0; k < kN; ++k) {
        const double angle =
            -2.0 * std::numbers::pi * static_cast<double>(k * kDelay) / static_cast<double>(kN);
        expectComplexNear(buffer[k], std::polar(1.0, angle), 1e-12, k);
    }
}

TEST(FFT, ConstantSignalInDcBin) {
    constexpr std::size_t kN = 64;
    const std::complex<double> value {2.5, -1.25};
    std::vector<std::complex<double>> buffer(kN, value);
    std::vector<std::complex<double>> scratch(kN);

    dsp::fft(buffer, scratch);

    expectComplexNear(buffer[0], value * static_cast<double>(kN), 1e-11, 0);
    for (std::size_t k = 1; k < kN; ++k) {
        expectComplexNear(buffer[k], {0.0, 0.0}, 1e-11, k);
    }
}

TEST(FFT, PureComplexExponentialCosineAndSine) {
    constexpr std::size_t kN = 64;
    constexpr std::size_t kBin = 7;
    std::vector<std::complex<double>> buffer(kN);
    std::vector<std::complex<double>> scratch(kN);

    for (std::size_t n = 0; n < kN; ++n) {
        const double angle =
            2.0 * std::numbers::pi * static_cast<double>(kBin * n) / static_cast<double>(kN);
        buffer[n] = std::polar(1.0, angle);
    }
    dsp::fft(buffer, scratch);
    for (std::size_t k = 0; k < kN; ++k) {
        const std::complex<double> expected =
            (k == kBin) ? std::complex<double> {static_cast<double>(kN), 0.0}
                        : std::complex<double> {0.0, 0.0};
        expectComplexNear(buffer[k], expected, 1e-10, k);
    }

    for (std::size_t n = 0; n < kN; ++n) {
        const double angle =
            2.0 * std::numbers::pi * static_cast<double>(kBin * n) / static_cast<double>(kN);
        buffer[n] = {std::cos(angle), 0.0};
    }
    dsp::fft(buffer, scratch);
    for (std::size_t k = 0; k < kN; ++k) {
        std::complex<double> expected {0.0, 0.0};
        if (k == kBin || k == kN - kBin) {
            expected = {static_cast<double>(kN) / 2.0, 0.0};
        }
        expectComplexNear(buffer[k], expected, 1e-10, k);
    }

    for (std::size_t n = 0; n < kN; ++n) {
        const double angle =
            2.0 * std::numbers::pi * static_cast<double>(kBin * n) / static_cast<double>(kN);
        buffer[n] = {std::sin(angle), 0.0};
    }
    dsp::fft(buffer, scratch);
    for (std::size_t k = 0; k < kN; ++k) {
        std::complex<double> expected {0.0, 0.0};
        if (k == kBin) {
            expected = {0.0, -static_cast<double>(kN) / 2.0};
        } else if (k == kN - kBin) {
            expected = {0.0, static_cast<double>(kN) / 2.0};
        }
        expectComplexNear(buffer[k], expected, 1e-10, k);
    }
}

TEST(FFT, MatchesNaiveDftAcrossSizes) {
    const std::size_t sizes[] = {4, 8, 16, 64, 256};

    for (const std::size_t n : sizes) {
        std::vector<std::complex<double>> input(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double t = static_cast<double>(i);
            input[i] = {std::sin(0.37 * t) + 0.5 * std::cos(1.13 * t),
                        std::cos(0.71 * t) - 0.25 * std::sin(2.09 * t)};
        }

        const auto expected = naiveDft(input);
        auto actual = input;
        std::vector<std::complex<double>> scratch(n);
        dsp::fft(actual, scratch);

        for (std::size_t k = 0; k < n; ++k) {
            expectComplexNear(actual[k], expected[k], 1e-9, k);
        }
    }
}

TEST(FFT, ParsevalEnergyConservation) {
    constexpr std::size_t kN = 1024;
    std::vector<std::complex<double>> buffer(kN);
    double time_energy = 0.0;
    for (std::size_t n = 0; n < kN; ++n) {
        const double t = static_cast<double>(n);
        buffer[n] = {std::sin(0.11 * t) + 0.3 * std::cos(0.47 * t), -0.4 * std::sin(0.83 * t)};
        time_energy += std::norm(buffer[n]);
    }

    std::vector<std::complex<double>> scratch(kN);
    dsp::fft(buffer, scratch);

    double freq_energy = 0.0;
    for (const auto& bin : buffer) {
        freq_energy += std::norm(bin);
    }
    freq_energy /= static_cast<double>(kN);

    EXPECT_NEAR(freq_energy, time_energy, 1e-9);
}

TEST(FFT, LinearityAndRealConjugateSymmetry) {
    constexpr std::size_t kN = 128;
    const std::complex<double> alpha {1.5, -0.75};
    const std::complex<double> beta {-0.4, 2.25};

    std::vector<std::complex<double>> x(kN);
    std::vector<std::complex<double>> y(kN);
    std::vector<std::complex<double>> combined(kN);
    for (std::size_t n = 0; n < kN; ++n) {
        const double t = static_cast<double>(n);
        x[n] = {std::sin(0.23 * t), 0.0};
        y[n] = {std::cos(0.61 * t), -0.5 * std::sin(0.19 * t)};
        combined[n] = alpha * x[n] + beta * y[n];
    }

    std::vector<std::complex<double>> scratch(kN);
    dsp::fft(x, scratch);
    dsp::fft(y, scratch);
    dsp::fft(combined, scratch);

    for (std::size_t k = 0; k < kN; ++k) {
        expectComplexNear(combined[k], alpha * x[k] + beta * y[k], 1e-10, k);
    }

    // x was purely real, so X[N - k] == conj(X[k]).
    for (std::size_t k = 1; k < kN / 2; ++k) {
        expectComplexNear(x[kN - k], std::conj(x[k]), 1e-10, k);
    }
}

TEST(FFT, InvertibleViaConjugation) {
    constexpr std::size_t kN = 128;
    std::vector<std::complex<double>> original(kN);
    for (std::size_t n = 0; n < kN; ++n) {
        const double t = static_cast<double>(n);
        original[n] = {std::sin(0.31 * t), std::cos(0.53 * t)};
    }

    auto buffer = original;
    std::vector<std::complex<double>> scratch(kN);
    dsp::fft(buffer, scratch);

    for (auto& value : buffer) {
        value = std::conj(value);
    }
    dsp::fft(buffer, scratch);
    for (auto& value : buffer) {
        value = std::conj(value) / static_cast<double>(kN);
    }

    for (std::size_t n = 0; n < kN; ++n) {
        expectComplexNear(buffer[n], original[n], 1e-10, n);
    }
}

TEST(FFT, LargerScratchAccepted) {
    constexpr std::size_t kN = 32;
    std::vector<std::complex<double>> a(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        a[i] = {static_cast<double>(i), -static_cast<double>(i) * 0.5};
    }
    auto b = a;

    std::vector<std::complex<double>> exact_scratch(kN);
    std::vector<std::complex<double>> large_scratch(kN * 3);
    dsp::fft(a, exact_scratch);
    dsp::fft(b, large_scratch);

    for (std::size_t k = 0; k < kN; ++k) {
        expectComplexNear(b[k], a[k], 1e-12, k);
    }
}

TEST(FFT, DeinterleaveEvenAndOddLength) {
    const std::vector<int> even_in {0, 1, 2, 3, 4, 5};
    std::vector<int> even_out(3);
    std::vector<int> odd_out(3);
    dsp::detail::deinterleave<int>(even_in, even_out, odd_out);
    EXPECT_EQ(even_out, (std::vector<int> {0, 2, 4}));
    EXPECT_EQ(odd_out, (std::vector<int> {1, 3, 5}));

    const std::vector<int> odd_in {10, 20, 30, 40, 50};
    std::vector<int> even_out2(3);
    std::vector<int> odd_out2(2);
    dsp::detail::deinterleave<int>(odd_in, even_out2, odd_out2);
    EXPECT_EQ(even_out2, (std::vector<int> {10, 30, 50}));
    EXPECT_EQ(odd_out2, (std::vector<int> {20, 40}));
}
