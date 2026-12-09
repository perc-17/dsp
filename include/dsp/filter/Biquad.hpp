#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>

namespace dsp {

/// Normalized biquad transfer-function coefficients (a0 = 1).
struct BiquadCoefficients {
    std::array<double, 3> b {1.0, 0.0, 0.0}; ///< b0, b1, b2
    std::array<double, 3> a {1.0, 0.0, 0.0}; ///< a0, a1, a2
};

/// Direct Form I biquad.
///
/// y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
///
/// Coefficients with a0 != 1 (and a0 != 0) are normalized automatically by a0.
/// The processing path does not allocate and never throws. A non-finite output clears the delay
/// state and returns 0. A non-zero result smaller than the smallest normalized Sample is flushed
/// to 0.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class Biquad {
public:
    /// Pass-through: b = {1, 0, 0}, a = {1, 0, 0}, delay state cleared.
    Biquad() noexcept = default;

    /// Copies (and normalizes if needed) the coefficients and clears the delay state.
    Biquad(const std::array<Sample, 3>& b, const std::array<Sample, 3>& a) noexcept {
        setCoefficients(b, a);
    }

    /// Initializes from normalized double-precision BiquadCoefficients and clears delay state.
    explicit Biquad(const BiquadCoefficients& coeffs) noexcept { setCoefficients(coeffs); }

    /// Clears the delay state. Coefficients stay unchanged.
    void reset() noexcept { x1_ = x2_ = y1_ = y2_ = Sample {0}; }

    /// Replaces the coefficients. The delay state stays unchanged.
    void setCoefficients(std::array<Sample, 3> b, std::array<Sample, 3> a) noexcept {
        if (a[0] != Sample {1} && a[0] != Sample {0}) {
            const Sample invA0 = Sample {1} / a[0];
            for (Sample& v : b) {
                v *= invA0;
            }
            for (Sample& v : a) {
                v *= invA0;
            }
            a[0] = Sample {1};
        }
        b_ = b;
        a_ = a;
    }

    /// Replaces the coefficients from BiquadCoefficients. The delay state stays unchanged.
    void setCoefficients(const BiquadCoefficients& coeffs) noexcept {
        setCoefficients({static_cast<Sample>(coeffs.b[0]),
                         static_cast<Sample>(coeffs.b[1]),
                         static_cast<Sample>(coeffs.b[2])},
                        {static_cast<Sample>(coeffs.a[0]),
                         static_cast<Sample>(coeffs.a[1]),
                         static_cast<Sample>(coeffs.a[2])});
    }

    /// Filters one sample.
    [[nodiscard]] Sample processSample(Sample sample) noexcept {
        Sample y = b_[0] * sample + b_[1] * x1_ + b_[2] * x2_ - a_[1] * y1_ - a_[2] * y2_;
        x2_ = x1_;
        x1_ = sample;
        y2_ = y1_;
        if (!std::isfinite(y)) {
            reset();
            return Sample {0};
        }
        if (y != Sample {0} && std::abs(y) < std::numeric_limits<Sample>::min()) {
            y = Sample {0};
        }
        y1_ = y;

        return y1_;
    }

    /// Filters a block in place.
    void process(std::span<Sample> buffer) noexcept {
        for (Sample& sample : buffer) {
            sample = processSample(sample);
        }
    }

    /// Filters a block into out.
    ///
    /// in and out must have the same size. A debug build asserts that. A release build processes
    /// min(in.size(), out.size()) samples and leaves any extra output samples unchanged.
    void process(std::span<const Sample> in, std::span<Sample> out) noexcept {
        assert(in.size() == out.size());
        const std::size_t n = std::min(in.size(), out.size());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = processSample(in[i]);
        }
    }

private:
    std::array<Sample, 3> b_ {Sample {1}, Sample {0}, Sample {0}};
    std::array<Sample, 3> a_ {Sample {1}, Sample {0}, Sample {0}};
    Sample x1_ {0};
    Sample x2_ {0};
    Sample y1_ {0};
    Sample y2_ {0};
};

} // namespace dsp
