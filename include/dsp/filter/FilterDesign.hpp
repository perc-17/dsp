#pragma once

#include "dsp/filter/Biquad.hpp"
#include "dsp/filter/FilterChain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>

/// Biquad coefficient and filter factories (RBJ Audio EQ Cookbook, plus Butterworth cascades).
///
/// Sample rate and frequencies are in hertz. Q is the cookbook quality factor: a larger Q is a
/// narrower band. Shelves use this Q, not the shelf slope S. Gain is in decibels and may be
/// negative.
///
/// Public design functions throw std::invalid_argument unless the sample rate is finite and
/// positive and the frequency is finite, positive, and below Nyquist. A Q argument must be finite
/// and positive. A dB-gain argument must be finite. Order limits are stated on each function.
///
/// Coefficients are ordered b0, b1, b2 and a0, a1, a2, with a0 normalized to 1.
namespace dsp::filter {

using dsp::BiquadCoefficients;

/// Supported filter responses.
enum class FilterType { Lowpass, Highpass, Bandpass, Notch, Peaking, LowShelf, HighShelf, Allpass };

/// Cascaded biquad stages. Only the first stageCount entries are valid.
struct DesignedBand {
    std::array<BiquadCoefficients, 4> stages {};
    std::size_t stageCount = 0;

    [[nodiscard]] std::span<const BiquadCoefficients> span() const noexcept {
        return {stages.data(), stageCount};
    }
};

namespace detail {

[[nodiscard]] inline double calculateAngularFrequency(double sampleRate,
                                                      double frequencyHz) noexcept {
    return 2.0 * std::numbers::pi * frequencyHz / sampleRate;
}

[[nodiscard]] inline double calculateAlpha(double angularFrequency, double q) noexcept {
    return std::sin(angularFrequency) / (2.0 * q);
}

inline void normalizeCoefficients(std::array<double, 3>& coefficients,
                                  double normalizationValue) noexcept {
    for (double& coeff : coefficients) {
        coeff /= normalizationValue;
    }
}

inline void validateParameters(double sampleRate, double cutoffHz) {
    if (!std::isfinite(sampleRate) || sampleRate <= 0.0) {
        throw std::invalid_argument("Invalid sample rate.");
    }

    if (!std::isfinite(cutoffHz) || cutoffHz <= 0.0 || cutoffHz >= sampleRate / 2.0) {
        throw std::invalid_argument("Invalid cutoff frequency.");
    }
}

inline void validateParameters(double sampleRate, double cutoffHz, double q) {
    validateParameters(sampleRate, cutoffHz);

    if (!std::isfinite(q) || q <= 0.0) {
        throw std::invalid_argument("Invalid Q value.");
    }
}

inline void validateParameters(double sampleRate, double cutoffHz, double q, double dbGain) {
    validateParameters(sampleRate, cutoffHz, q);

    if (!std::isfinite(dbGain)) {
        throw std::invalid_argument("Invalid dB gain.");
    }
}

inline void validateParameters(double sampleRate, double cutoffHz, int order) {
    validateParameters(sampleRate, cutoffHz);
    if (order < 1) {
        throw std::invalid_argument("Invalid order.");
    }
}

[[nodiscard]] inline BiquadCoefficients firstOrderLowpassCoeffsUnchecked(double sampleRate,
                                                                         double cutoffHz) noexcept {
    const double omega = std::tan(std::numbers::pi * cutoffHz / sampleRate);
    const double a0 = 1.0 + omega;
    BiquadCoefficients coefficients {};
    coefficients.b = {omega / a0, omega / a0, 0.0};
    coefficients.a = {1.0, (omega - 1.0) / a0, 0.0};
    return coefficients;
}

[[nodiscard]] inline BiquadCoefficients
firstOrderHighpassCoeffsUnchecked(double sampleRate, double cutoffHz) noexcept {
    const double omega = std::tan(std::numbers::pi * cutoffHz / sampleRate);
    const double a0 = 1.0 + omega;
    BiquadCoefficients coefficients {};
    coefficients.b = {1.0 / a0, -1.0 / a0, 0.0};
    coefficients.a = {1.0, (omega - 1.0) / a0, 0.0};
    return coefficients;
}

[[nodiscard]] inline BiquadCoefficients calculateCoefficients(FilterType filterType,
                                                              double sampleRate,
                                                              double cutoffHz,
                                                              double q,
                                                              double dbGain = 0.0) noexcept {
    BiquadCoefficients coefficients {};

    const double w0 = calculateAngularFrequency(sampleRate, cutoffHz);
    const double alpha = calculateAlpha(w0, q);
    const double cosW0 = std::cos(w0);

    const double A = std::pow(10.0, dbGain / 40.0);

    switch (filterType) {
    case FilterType::Lowpass:
        coefficients.b[0] = (1.0 - cosW0) / 2.0;
        coefficients.b[1] = 1.0 - cosW0;
        coefficients.b[2] = (1.0 - cosW0) / 2.0;
        coefficients.a[0] = 1.0 + alpha;
        coefficients.a[1] = -2.0 * cosW0;
        coefficients.a[2] = 1.0 - alpha;
        break;

    case FilterType::Highpass:
        coefficients.b[0] = (1.0 + cosW0) / 2.0;
        coefficients.b[1] = -(1.0 + cosW0);
        coefficients.b[2] = (1.0 + cosW0) / 2.0;
        coefficients.a[0] = 1.0 + alpha;
        coefficients.a[1] = -2.0 * cosW0;
        coefficients.a[2] = 1.0 - alpha;
        break;

    case FilterType::Bandpass:
        coefficients.b[0] = alpha;
        coefficients.b[1] = 0.0;
        coefficients.b[2] = -alpha;
        coefficients.a[0] = 1.0 + alpha;
        coefficients.a[1] = -2.0 * cosW0;
        coefficients.a[2] = 1.0 - alpha;
        break;

    case FilterType::Allpass:
        coefficients.b[0] = 1.0 - alpha;
        coefficients.b[1] = -2.0 * cosW0;
        coefficients.b[2] = 1.0 + alpha;
        coefficients.a[0] = 1.0 + alpha;
        coefficients.a[1] = -2.0 * cosW0;
        coefficients.a[2] = 1.0 - alpha;
        break;

    case FilterType::Notch:
        coefficients.b[0] = 1.0;
        coefficients.b[1] = -2.0 * cosW0;
        coefficients.b[2] = 1.0;
        coefficients.a[0] = 1.0 + alpha;
        coefficients.a[1] = -2.0 * cosW0;
        coefficients.a[2] = 1.0 - alpha;
        break;

    case FilterType::Peaking:
        coefficients.b[0] = 1.0 + alpha * A;
        coefficients.b[1] = -2.0 * cosW0;
        coefficients.b[2] = 1.0 - alpha * A;
        coefficients.a[0] = 1.0 + (alpha / A);
        coefficients.a[1] = -2.0 * cosW0;
        coefficients.a[2] = 1.0 - (alpha / A);
        break;

    case FilterType::LowShelf:
        coefficients.b[0] = A * ((A + 1.0) - (A - 1.0) * cosW0 + 2.0 * std::sqrt(A) * alpha);
        coefficients.b[1] = 2.0 * A * ((A - 1.0) - (A + 1.0) * cosW0);
        coefficients.b[2] = A * ((A + 1.0) - (A - 1.0) * cosW0 - 2.0 * std::sqrt(A) * alpha);
        coefficients.a[0] = (A + 1.0) + (A - 1.0) * cosW0 + 2.0 * std::sqrt(A) * alpha;
        coefficients.a[1] = -2.0 * ((A - 1.0) + (A + 1.0) * cosW0);
        coefficients.a[2] = (A + 1.0) + (A - 1.0) * cosW0 - 2.0 * std::sqrt(A) * alpha;
        break;

    case FilterType::HighShelf:
        coefficients.b[0] = A * ((A + 1.0) + (A - 1.0) * cosW0 + 2.0 * std::sqrt(A) * alpha);
        coefficients.b[1] = -2.0 * A * ((A - 1.0) + (A + 1.0) * cosW0);
        coefficients.b[2] = A * ((A + 1.0) + (A - 1.0) * cosW0 - 2.0 * std::sqrt(A) * alpha);
        coefficients.a[0] = (A + 1.0) - (A - 1.0) * cosW0 + 2.0 * std::sqrt(A) * alpha;
        coefficients.a[1] = 2.0 * ((A - 1.0) - (A + 1.0) * cosW0);
        coefficients.a[2] = (A + 1.0) - (A - 1.0) * cosW0 - 2.0 * std::sqrt(A) * alpha;
        break;
    }

    const double a0 = coefficients.a[0];
    normalizeCoefficients(coefficients.b, a0);
    normalizeCoefficients(coefficients.a, a0);

    return coefficients;
}

template <typename AddStage>
inline void appendButterworthStagesUnchecked(
    FilterType type,
    int order,
    double sampleRate,
    double frequencyHz,
    AddStage addStage) noexcept(noexcept(addStage(std::declval<const BiquadCoefficients&>()))) {
    if (order % 2 == 1) {
        addStage(type == FilterType::Lowpass
                     ? firstOrderLowpassCoeffsUnchecked(sampleRate, frequencyHz)
                     : firstOrderHighpassCoeffsUnchecked(sampleRate, frequencyHz));
    }

    const int pairs = order / 2;
    for (int i = 1; i <= pairs; ++i) {
        const double stageQ =
            1.0 / (2.0 * std::sin((2 * i - 1) * std::numbers::pi / (2.0 * order)));
        addStage(calculateCoefficients(type, sampleRate, frequencyHz, stageQ));
    }
}

/// Real-time-safe band design used internally during audio-thread parameter smoothing.
/// Clamps inputs into strictly valid ranges and never throws.
[[nodiscard]] inline DesignedBand designBandUnchecked(FilterType type,
                                                      int order,
                                                      double sampleRate,
                                                      double frequencyHz,
                                                      double q,
                                                      double dbGain = 0.0) noexcept {
    DesignedBand designed {};
    const double safeSr = (std::isfinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
    const double nyquist = safeSr * 0.5;
    const double safeFreq = std::isfinite(frequencyHz)
                                ? std::clamp(frequencyHz, 1e-6, std::nextafter(nyquist, 0.0))
                                : std::min(1000.0, nyquist * 0.5);
    const double safeQ = (std::isfinite(q) && q > 0.0) ? std::max(q, 1e-6) : 0.707;
    const double safeGain = std::isfinite(dbGain) ? dbGain : 0.0;
    const int maxOrder = static_cast<int>(designed.stages.size()) * 2;
    const int safeOrder = std::clamp(order, 1, maxOrder);

    const bool isCutoff = type == FilterType::Lowpass || type == FilterType::Highpass;
    if (!isCutoff) {
        designed.stages[0] = calculateCoefficients(type, safeSr, safeFreq, safeQ, safeGain);
        designed.stageCount = 1;
        return designed;
    }

    std::size_t stage = 0;
    appendButterworthStagesUnchecked(
        type, safeOrder, safeSr, safeFreq, [&](const BiquadCoefficients& coeffs) noexcept {
            designed.stages[stage] = coeffs;
            ++stage;
        });
    designed.stageCount = stage;
    return designed;
}

} // namespace detail

/// @name First-order filters
/// Bilinear-transform sections. b2 and a2 are 0.
/// @{

/// First-order lowpass coefficients.
/// @throws std::invalid_argument Invalid sample rate or cutoff.
[[nodiscard]] inline BiquadCoefficients firstOrderLowpassCoeffs(double sampleRate,
                                                                double cutoffHz) {
    detail::validateParameters(sampleRate, cutoffHz);
    return detail::firstOrderLowpassCoeffsUnchecked(sampleRate, cutoffHz);
}

/// First-order highpass coefficients.
/// @throws std::invalid_argument Invalid sample rate or cutoff.
[[nodiscard]] inline BiquadCoefficients firstOrderHighpassCoeffs(double sampleRate,
                                                                 double cutoffHz) {
    detail::validateParameters(sampleRate, cutoffHz);
    return detail::firstOrderHighpassCoeffsUnchecked(sampleRate, cutoffHz);
}

/// First-order lowpass biquad. Coefficients match firstOrderLowpassCoeffs().
template <std::floating_point Sample = float>
[[nodiscard]] inline Biquad<Sample> firstOrderLowpass(double sampleRate, double cutoffHz) {
    return Biquad<Sample>(firstOrderLowpassCoeffs(sampleRate, cutoffHz));
}

/// First-order highpass biquad. Coefficients match firstOrderHighpassCoeffs().
template <std::floating_point Sample = float>
[[nodiscard]] inline Biquad<Sample> firstOrderHighpass(double sampleRate, double cutoffHz) {
    return Biquad<Sample>(firstOrderHighpassCoeffs(sampleRate, cutoffHz));
}

/// @}

/// @name Butterworth cascades
/// Cascaded first- and second-order Butterworth sections. An odd order includes one first-order
/// stage. Q of each second-order stage is set by the pole position.
/// @{

/// Butterworth lowpass.
/// @param sampleRate Sample rate in hertz.
/// @param cutoffHz Cutoff frequency in hertz.
/// @param order Order of at least 1.
/// @throws std::invalid_argument Invalid sample rate, cutoff, or order.
template <std::floating_point Sample = float>
[[nodiscard]] inline FilterChain<Sample>
butterworthLowpass(double sampleRate, double cutoffHz, int order) {
    detail::validateParameters(sampleRate, cutoffHz, order);
    FilterChain<Sample> chain {};
    detail::appendButterworthStagesUnchecked(
        FilterType::Lowpass, order, sampleRate, cutoffHz, [&](const BiquadCoefficients& coeffs) {
            chain.add(Biquad<Sample>(coeffs));
        });
    return chain;
}

/// Butterworth highpass.
/// @param sampleRate Sample rate in hertz.
/// @param cutoffHz Cutoff frequency in hertz.
/// @param order Order of at least 1.
/// @throws std::invalid_argument Invalid sample rate, cutoff, or order.
template <std::floating_point Sample = float>
[[nodiscard]] inline FilterChain<Sample>
butterworthHighpass(double sampleRate, double cutoffHz, int order) {
    detail::validateParameters(sampleRate, cutoffHz, order);
    FilterChain<Sample> chain {};
    detail::appendButterworthStagesUnchecked(
        FilterType::Highpass, order, sampleRate, cutoffHz, [&](const BiquadCoefficients& coeffs) {
            chain.add(Biquad<Sample>(coeffs));
        });
    return chain;
}

/// @}

/// Second-order RBJ coefficients for one section.
///
/// The frequency is the cutoff for lowpass and highpass, the center frequency for bandpass,
/// notch, peaking, and allpass, and the shelf corner otherwise. Bandpass uses constant skirt
/// gain, so the peak at the center equals Q. dbGain affects only peaking and the shelves; Q and
/// dbGain are still validated for every type. The given Q is always used.
///
/// @throws std::invalid_argument Invalid sample rate, frequency, Q, or gain.
[[nodiscard]] inline BiquadCoefficients biquadCoeffs(
    FilterType type, double sampleRate, double frequencyHz, double q, double dbGain = 0.0) {
    detail::validateParameters(sampleRate, frequencyHz, q, dbGain);
    return detail::calculateCoefficients(type, sampleRate, frequencyHz, q, dbGain);
}

/// Initialized Biquad for the section from biquadCoeffs().
/// @throws std::invalid_argument Invalid sample rate, frequency, Q, or gain.
template <std::floating_point Sample = float>
[[nodiscard]] inline Biquad<Sample>
biquad(FilterType type, double sampleRate, double frequencyHz, double q, double dbGain = 0.0) {
    return Biquad<Sample>(biquadCoeffs(type, sampleRate, frequencyHz, q, dbGain));
}

/// Designs one band as cascaded biquads.
///
/// Lowpass and highpass are a Butterworth cascade of the requested order. An odd order starts
/// with one first-order stage; Q is computed per second-order stage and the q argument is ignored.
/// Every other type is a single second-order section. order is then only range-checked.
///
/// @param type Filter response type.
/// @param order Order from 1 to 8 (at most four biquad stages).
/// @param sampleRate Sample rate in hertz.
/// @param frequencyHz Cutoff, center, or shelf corner frequency in hertz.
/// @param q Quality factor. Ignored for lowpass and highpass.
/// @param dbGain Gain in decibels. Used by peaking and both shelves.
/// @throws std::invalid_argument Invalid sample rate, frequency, Q, gain, or order.
[[nodiscard]] inline DesignedBand designBand(FilterType type,
                                             int order,
                                             double sampleRate,
                                             double frequencyHz,
                                             double q,
                                             double dbGain = 0.0) {
    DesignedBand designed {};
    const int maxOrder = static_cast<int>(designed.stages.size()) * 2;
    if (order < 1 || order > maxOrder) {
        throw std::invalid_argument("Invalid filter order.");
    }

    const bool isCutoff = type == FilterType::Lowpass || type == FilterType::Highpass;
    if (!isCutoff) {
        designed.stages[0] = biquadCoeffs(type, sampleRate, frequencyHz, q, dbGain);
        designed.stageCount = 1;
        return designed;
    }

    detail::validateParameters(sampleRate, frequencyHz);
    std::size_t stage = 0;
    detail::appendButterworthStagesUnchecked(
        type, order, sampleRate, frequencyHz, [&](const BiquadCoefficients& coeffs) noexcept {
            designed.stages[stage] = coeffs;
            ++stage;
        });
    designed.stageCount = stage;
    return designed;
}

} // namespace dsp::filter
