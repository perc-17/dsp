#pragma once

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>

namespace dsp {

/// Cubic soft clipper based on:
/// https://ccrma.stanford.edu/realsimple/faust_strings/Cubic_Nonlinear_Distortion.html
///
/// Scales each input sample by drive, clamps outside [-1, 1] to +/- 2/3, and applies
/// x - x^3 / 3 inside (-1, 1). Real-time safe: never allocates or throws.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class SoftClipper {
public:
    /// Constructs a soft clipper with the given input drive gain.
    /// @param drive Input scaling factor applied before clipping (default 1).
    explicit SoftClipper(Sample drive = Sample {1}) noexcept : drive_(drive) {}

    /// Sets the input drive gain applied before clipping.
    void setDrive(Sample drive) noexcept { drive_ = drive; }

    /// Returns the current input drive gain.
    [[nodiscard]] Sample drive() const noexcept { return drive_; }

    /// Soft-clips one sample.
    [[nodiscard]] Sample processSample(Sample sample) const noexcept {
        constexpr Sample limit = Sample {2} / Sample {3};
        sample = sample * drive_;

        if (sample <= Sample {-1}) {
            return -limit;
        }
        if (sample >= Sample {1}) {
            return limit;
        }
        return sample - (sample * sample * sample) / Sample {3};
    }

    /// Soft-clips a block in place.
    void process(std::span<Sample> buffer) const noexcept {
        for (Sample& sample : buffer) {
            sample = processSample(sample);
        }
    }

    /// Soft-clips a block into out.
    ///
    /// in and out must have the same size. A debug build asserts that. A release build processes
    /// min(in.size(), out.size()) samples and leaves any extra output samples unchanged.
    void process(std::span<const Sample> in, std::span<Sample> out) const noexcept {
        assert(in.size() == out.size());
        const std::size_t n = std::min(in.size(), out.size());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = processSample(in[i]);
        }
    }

private:
    Sample drive_ {1};
};

} // namespace dsp
