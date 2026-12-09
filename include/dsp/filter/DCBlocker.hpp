#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>

namespace dsp {

/// First-order DC-blocking highpass filter: y[n] = x[n] - x[n-1] + R * y[n-1].
///
/// The pole R is computed from sampleRate and cutoffHz as exp(-2 * pi * cutoffHz / sampleRate).
/// Non-finite outputs reset the delay state and return 0; subnormals are flushed to 0.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class DCBlocker {
public:
    /// Constructs a DC blocker configured for sampleRate and cutoffHz.
    explicit DCBlocker(double sampleRate = 48000.0, double cutoffHz = 20.0) noexcept {
        prepare(sampleRate, cutoffHz);
    }

    /// Configures sample rate and cutoff frequency and updates the pole coefficient.
    ///
    /// Non-finite or non-positive sampleRate keeps the previous sample rate.
    void prepare(double sampleRate, double cutoffHz = 20.0) noexcept {
        if (std::isfinite(sampleRate) && sampleRate > 0.0) {
            sampleRate_ = sampleRate;
        }
        setCutoff(cutoffHz);
    }

    /// Updates cutoff frequency in hertz, clamped to [0.1, 0.49 * sampleRate].
    void setCutoff(double cutoffHz) noexcept {
        const double maxCutoff = 0.49 * sampleRate_;
        if (!std::isfinite(cutoffHz)) {
            cutoffHz_ = std::min(20.0, maxCutoff);
        } else {
            cutoffHz_ = std::clamp(cutoffHz, 0.1, maxCutoff);
        }
        pole_ = static_cast<Sample>(std::exp(-2.0 * std::numbers::pi * cutoffHz_ / sampleRate_));
    }

    /// Clears the delay state. Sample rate and cutoff stay unchanged.
    void reset() noexcept {
        x1_ = Sample {0};
        y1_ = Sample {0};
    }

    /// Returns the configured sample rate in hertz.
    [[nodiscard]] double sampleRate() const noexcept { return sampleRate_; }

    /// Returns the active cutoff frequency in hertz.
    [[nodiscard]] double cutoff() const noexcept { return cutoffHz_; }

    /// Returns the feedback pole coefficient R.
    [[nodiscard]] Sample pole() const noexcept { return pole_; }

    /// Filters one sample.
    [[nodiscard]] Sample processSample(Sample sample) noexcept {
        Sample y = sample - x1_ + pole_ * y1_;
        x1_ = sample;
        if (!std::isfinite(y)) {
            reset();
            return Sample {0};
        }
        if (y != Sample {0} && std::abs(y) < std::numeric_limits<Sample>::min()) {
            y = Sample {0};
        }
        y1_ = y;
        return y;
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
    double sampleRate_ {48000.0};
    double cutoffHz_ {20.0};
    Sample pole_ {Sample {0.99738544}};
    Sample x1_ {0};
    Sample y1_ {0};
};

} // namespace dsp
