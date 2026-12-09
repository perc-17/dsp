#pragma once

#include "dsp/filter/Biquad.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>

namespace dsp {

/// Evaluates the cascade magnitude response in dB at freqHz for the given sampleRate.
///
/// |H|^2 is a quadratic in cos(w), so each frequency requires a single cosine evaluation.
/// An empty cascade or non-positive/non-finite sampleRate returns 0 dB.
///
/// @param sections Biquad stages in series.
/// @param sampleRate Sample rate in hertz.
/// @param freqHz Evaluation frequency in hertz.
/// @return Combined magnitude response in decibels.
[[nodiscard]] inline double cascadeMagnitudeDb(std::span<const BiquadCoefficients> sections,
                                               double sampleRate,
                                               double freqHz) noexcept {
    if (sections.empty() || !std::isfinite(sampleRate) || sampleRate <= 0.0) {
        return 0.0;
    }

    const double c = std::cos(2.0 * std::numbers::pi * freqHz / sampleRate);
    const double c2 = c * c;
    const auto power = [c, c2](const auto& k) noexcept {
        return (k[0] * k[0] + k[1] * k[1] + k[2] * k[2] - 2.0 * k[0] * k[2]) +
               2.0 * (k[0] * k[1] + k[1] * k[2]) * c + 4.0 * k[0] * k[2] * c2;
    };

    double totalDb = 0.0;
    for (const auto& section : sections) {
        const double magSq = power(section.b) / std::max(power(section.a), 1e-30);
        totalDb += 10.0 * std::log10(std::max(magSq, 1e-30));
    }
    return totalDb;
}

} // namespace dsp
