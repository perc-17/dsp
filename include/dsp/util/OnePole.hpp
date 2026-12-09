#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>

namespace dsp {

/// One-pole exponential smoother gliding from current toward target.
///
/// processSample() applies current += (target - current) * coeff. coeff is 1 by default, so
/// the first step reaches the target immediately.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class OnePole {
public:
    /// Constructs a smoother with current and target at 0 and coeff at 1.
    OnePole() noexcept = default;

    /// Constructs a smoother with both current and target initialized to initialValue.
    explicit OnePole(Sample initialValue) noexcept
        : current_(initialValue), target_(initialValue) {}

    /// Sets the smoothing coefficient from a time constant in seconds.
    ///
    /// Each processSample() call represents stepSamples audio samples, so the glide keeps its
    /// time constant at control rate. Non-positive seconds, sampleRate, or stepSamples snaps
    /// (coeff becomes 1).
    void setTime(double seconds, double sampleRate, int stepSamples = 1) noexcept {
        if (!std::isfinite(seconds) || !std::isfinite(sampleRate) || seconds <= 0.0 ||
            sampleRate <= 0.0 || stepSamples <= 0) {
            coeff_ = Sample {1};
            return;
        }
        coeff_ = static_cast<Sample>(
            1.0 - std::exp(-static_cast<double>(stepSamples) / (seconds * sampleRate)));
    }

    /// Sets the per-step blend coefficient directly, clamped to [0, 1].
    void setCoeff(Sample coeff) noexcept { coeff_ = std::clamp(coeff, Sample {0}, Sample {1}); }

    /// Sets the target value that current glides toward.
    void setTarget(Sample target) noexcept { target_ = target; }

    /// Jumps both current and target immediately to value.
    void snap(Sample value) noexcept {
        current_ = value;
        target_ = value;
    }

    /// Jumps current immediately to target.
    void snapToTarget() noexcept { current_ = target_; }

    /// Resets current and target to 0. Smoothing coefficient stays unchanged.
    void reset() noexcept {
        current_ = Sample {0};
        target_ = Sample {0};
    }

    /// Advances current one step toward target and returns it.
    [[nodiscard]] Sample processSample() noexcept {
        const Sample diff = target_ - current_;
        if (std::abs(diff) < std::numeric_limits<Sample>::min()) {
            current_ = target_;
            return current_;
        }
        current_ += diff * coeff_;
        return current_;
    }

    /// Returns the current smoothed value.
    [[nodiscard]] Sample current() const noexcept { return current_; }

    /// Returns the target value.
    [[nodiscard]] Sample target() const noexcept { return target_; }

    /// Returns the per-step smoothing coefficient in [0, 1].
    [[nodiscard]] Sample coeff() const noexcept { return coeff_; }

private:
    Sample current_ {0};
    Sample target_ {0};
    Sample coeff_ {1};
};

} // namespace dsp
