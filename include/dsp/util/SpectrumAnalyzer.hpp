#pragma once

#include "dsp/util/FFT.hpp"
#include "dsp/util/Math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>

namespace dsp {

/// Hann-windowed FFT spectrum analyzer with instant attack and exponential release.
///
/// Computes single-sided bin magnitudes in decibels using fixed-size internal buffers.
/// Real-time safe: never allocates or throws.
///
/// @tparam FFTSize Power-of-two FFT frame size (at least 2, defaulting to 2048).
template <std::size_t FFTSize = 2048>
class SpectrumAnalyzer {
    static_assert(FFTSize >= 2 && (FFTSize & (FFTSize - 1)) == 0,
                  "FFTSize must be a power of two >= 2");

public:
    /// Number of time-domain samples per frame.
    static constexpr std::size_t fftSize = FFTSize;
    /// Number of single-sided frequency bins.
    static constexpr std::size_t numBins = FFTSize / 2;
    /// Floor magnitude in decibels.
    static constexpr float noiseFloorDb = -120.0f;

    /// Precomputes the Hann window and initializes all bin magnitudes to noiseFloorDb.
    SpectrumAnalyzer() noexcept {
        for (std::size_t n = 0; n < FFTSize; ++n) {
            const double phase = (2.0 * std::numbers::pi * static_cast<double>(n)) /
                                 static_cast<double>(FFTSize - 1);
            window_[n] = static_cast<float>(0.5 * (1.0 - std::cos(phase)));
        }
        reset();
    }

    /// Resets all smoothed bin magnitudes to noiseFloorDb.
    void reset() noexcept { magnitudesDb_.fill(noiseFloorDb); }

    /// Analyzes one frame of FFTSize samples and updates the smoothed bin magnitudes.
    ///
    /// Rising bins track instantaneously; falling bins decay exponentially using releaseCoeff.
    ///
    /// @param samples Input frame of FFTSize real-valued samples.
    /// @param releaseCoeff Exponential release factor, clamped to [0, 1] (0 = no smoothing).
    void processFrame(std::span<const float, FFTSize> samples,
                      float releaseCoeff = 0.85f) noexcept {
        const float release = std::clamp(releaseCoeff, 0.0f, 1.0f);

        for (std::size_t i = 0; i < FFTSize; ++i) {
            fftBuffer_[i] = {static_cast<double>(samples[i] * window_[i]), 0.0};
        }

        dsp::fft(fftBuffer_, scratch_);

        constexpr double scale = 4.0 / static_cast<double>(FFTSize);
        for (std::size_t k = 0; k < numBins; ++k) {
            const double mag = std::abs(fftBuffer_[k]) * scale;
            const float targetDb =
                static_cast<float>(dsp::math::gainToDb(mag, static_cast<double>(noiseFloorDb)));

            if (targetDb > magnitudesDb_[k]) {
                magnitudesDb_[k] = targetDb;
            } else {
                magnitudesDb_[k] = release * magnitudesDb_[k] + (1.0f - release) * targetDb;
            }
        }
    }

    /// Returns a read-only view of the smoothed single-sided bin magnitudes in decibels.
    [[nodiscard]] std::span<const float, numBins> getMagnitudesDb() const noexcept {
        return magnitudesDb_;
    }

private:
    std::array<float, FFTSize> window_ {};
    std::array<std::complex<double>, FFTSize> fftBuffer_ {};
    std::array<std::complex<double>, FFTSize> scratch_ {};
    std::array<float, numBins> magnitudesDb_ {};
};

} // namespace dsp
