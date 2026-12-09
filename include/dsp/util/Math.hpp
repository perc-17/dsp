#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>

namespace dsp::math {

/// Converts decibels to linear gain, returning 0 at or below minDb.
template <std::floating_point Sample>
[[nodiscard]] inline Sample dbToGain(Sample db, Sample minDb = Sample {-100}) noexcept {
    if (db <= minDb) {
        return Sample {0};
    }
    return std::pow(Sample {10}, db / Sample {20});
}

/// Converts linear gain to decibels, clamped at minDb for non-positive or tiny inputs.
template <std::floating_point Sample>
[[nodiscard]] inline Sample gainToDb(Sample gain, Sample minDb = Sample {-100}) noexcept {
    if (gain <= Sample {0}) {
        return minDb;
    }
    return std::max(Sample {20} * std::log10(gain), minDb);
}

} // namespace dsp::math
