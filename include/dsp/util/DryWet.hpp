#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>

namespace dsp {

/// Equal-power dry/wet crossfade. mix is clamped to [0, 1] (0 = dry, 1 = wet).
template <std::floating_point Sample>
[[nodiscard]] inline Sample dryWetMix(Sample dry, Sample wet, Sample mix) noexcept {
    constexpr Sample halfPi = std::numbers::pi_v<Sample> * Sample {0.5};
    const Sample clamped = std::clamp(mix, Sample {0}, Sample {1});
    const Sample angle = clamped * halfPi;

    return dry * std::cos(angle) + wet * std::sin(angle);
}

} // namespace dsp
