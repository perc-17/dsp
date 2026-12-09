#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>

namespace dsp {

/// Equal-power dry/wet crossfade.
///
/// Computes dry * cos(mix * pi / 2) + wet * sin(mix * pi / 2), clamping mix to [0, 1].
///
/// @tparam Sample Floating-point sample type.
/// @param dry Unprocessed signal sample.
/// @param wet Processed signal sample.
/// @param mix Blend factor in [0, 1] (0 = fully dry, 1 = fully wet).
/// @return Equal-power mixed sample.
template <std::floating_point Sample>
[[nodiscard]] inline Sample dryWetMix(Sample dry, Sample wet, Sample mix) noexcept {
    constexpr Sample halfPi = std::numbers::pi_v<Sample> * Sample {0.5};
    const Sample clamped = std::clamp(mix, Sample {0}, Sample {1});
    const Sample angle = clamped * halfPi;

    return dry * std::cos(angle) + wet * std::sin(angle);
}

} // namespace dsp
