#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>

namespace dsp {

/// Sample-rate-reduction bitcrusher using zero-order sample-and-hold.
///
/// Holds each latched input sample for downsampleFactor host samples (supporting fractional
/// factors >= 1.0). A factor of 1.0 passes audio through unchanged with zero latency.
/// Real-time safe: never allocates or throws.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class Bitcrusher {
public:
    /// Minimum (bypass) downsample factor: 1.0 = original host sample rate.
    static constexpr double minDownsampleFactor = 1.0;

    /// Constructs a bitcrusher with the given downsample factor (clamped to >= 1.0).
    /// Non-finite values leave the default (1.0).
    explicit Bitcrusher(double downsampleFactor = minDownsampleFactor) noexcept {
        setDownsampleFactor(downsampleFactor);
    }

    /// Sets the sample-rate reduction factor (>= 1.0; e.g. 2.0 = half sample rate).
    ///
    /// Values below 1.0 are clamped to 1.0; non-finite values (NaN / Inf) are ignored.
    void setDownsampleFactor(double factor) noexcept {
        if (!std::isfinite(factor))
            return;
        downsampleFactor_ = std::max(minDownsampleFactor, factor);
    }

    /// Resets held sample and phase so the next input sample is latched immediately.
    /// Configured downsample factor stays unchanged.
    void reset() noexcept {
        phase_ = 1.0;
        heldSample_ = 0;
    }

    /// Processes a single audio sample through the sample-rate reducer.
    [[nodiscard]] Sample processSample(Sample input) noexcept {
        if (phase_ >= 1.0) {
            heldSample_ = input;
            phase_ -= 1.0;
        }
        phase_ += 1.0 / downsampleFactor_;
        return heldSample_;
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

    /// Returns the active downsample factor (>= 1.0).
    [[nodiscard]] double downsampleFactor() const noexcept { return downsampleFactor_; }

    /// Returns the currently held output sample.
    [[nodiscard]] Sample heldSample() const noexcept { return heldSample_; }

private:
    double downsampleFactor_ {minDownsampleFactor};
    double phase_ {1.0}; ///< Starts at 1.0 so the very first sample is latched immediately.
    Sample heldSample_ {0};
};

} // namespace dsp
