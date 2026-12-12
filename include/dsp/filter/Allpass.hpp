#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <dsp/delay/DelayLine.hpp>
#include <limits>
#include <span>

namespace dsp {

/// Schroeder allpass diffuser: H(z) = (-g + z^-D) / (1 - g * z^-D).
///
/// Preserves unity magnitude response across all frequencies while dispersing phase over time.
/// Uses a fixed-size power-of-two DelayLine for real-time-safe storage (never allocates or
/// throws). Non-finite feedback resets the delay state and returns 0; subnormals are flushed.
///
/// @tparam Size Internal DelayLine capacity in samples; must be a power of two >= 4.
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::size_t Size, std::floating_point Sample = float>
class Allpass {
    static_assert(Size >= 4 && (Size & (Size - 1)) == 0, "Size must be a power of two >= 4");

public:
    /// Internal delay buffer capacity in samples.
    static constexpr std::size_t size = Size;
    /// Minimum valid feedback delay in samples.
    static constexpr std::size_t minDelay = 1;
    /// Maximum valid feedback delay in samples.
    static constexpr std::size_t maxDelay = Size;
    /// Maximum absolute feedback/feedforward gain for guaranteed stability (|g| < 1).
    static constexpr Sample maxGain = Sample {0.999};

    /// Constructs a Schroeder allpass filter with the given delay length and gain.
    ///
    /// delaySamples is clamped to [minDelay, maxDelay]; gain is clamped to [-maxGain, maxGain]
    /// (non-finite gain leaves the default 0.5).
    explicit Allpass(std::size_t delaySamples = minDelay, Sample gain = Sample {0.5}) noexcept {
        setDelay(delaySamples);
        setGain(gain);
    }

    /// Sets the delay length in samples, clamped to [minDelay, maxDelay].
    void setDelay(std::size_t delaySamples) noexcept {
        delaySamples_ = std::clamp(delaySamples, minDelay, maxDelay);
    }

    /// Sets the feedback/feedforward gain g, clamped to [-maxGain, maxGain].
    /// Non-finite values are ignored.
    void setGain(Sample gain) noexcept {
        if (!std::isfinite(gain))
            return;
        gain_ = std::clamp(gain, -maxGain, maxGain);
    }

    /// Clears the internal delay line to 0. Delay length and gain stay unchanged.
    void reset() noexcept { delay_.reset(); }

    /// Processes a single audio sample through the allpass diffuser.
    [[nodiscard]] Sample processSample(Sample sample) noexcept {
        const Sample delayed = delay_.read(delaySamples_ - 1);
        Sample v = sample + gain_ * delayed;
        if (!std::isfinite(v)) {
            reset();
            return Sample {0};
        }
        if (std::abs(v) < std::numeric_limits<Sample>::min()) {
            v = Sample {0};
        }
        delay_.push(v);
        return delayed - gain_ * v;
    }

    /// Processes a buffer of audio samples in place.
    void process(std::span<Sample> buffer) noexcept {
        for (std::size_t i = 0; i < buffer.size(); ++i) {
            buffer[i] = processSample(buffer[i]);
        }
    }

    /// Processes a buffer from in into out.
    ///
    /// in and out must have the same size. A debug build asserts that; a release build
    /// processes min(in.size(), out.size()) samples.
    void process(std::span<const Sample> in, std::span<Sample> out) noexcept {
        assert(in.size() == out.size());
        const std::size_t n = std::min(in.size(), out.size());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = processSample(in[i]);
        }
    }

    /// Returns the active delay length in samples in [minDelay, maxDelay].
    [[nodiscard]] std::size_t delay() const noexcept { return delaySamples_; }

    /// Returns the active feedback/feedforward gain g in [-maxGain, maxGain].
    [[nodiscard]] Sample gain() const noexcept { return gain_; }

private:
    DelayLine<Size, Sample> delay_ {};
    std::size_t delaySamples_ {minDelay};
    Sample gain_ {Sample {0.5}};
};

} // namespace dsp
