#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <dsp/delay/SpanDelayLine.hpp>
#include <numbers>
#include <utility>

namespace dsp {

/// Dual-tap Hann-windowed reader over a SpanDelayLine for click-free variable-speed playback.
///
/// Maintains two read taps offset by half a window (phase and phase + 0.5 mod 1.0) and blends
/// them with a complementary Hann window (wA + wB == 1.0). Because each tap's weight reaches 0
/// at its wrap boundary, speed changes, reverse playback, pitch shifting, and micro-looping stay
/// click-free. Real-time safe: never allocates or throws.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class WindowedReader {
public:
    /// Minimum valid window length in samples.
    static constexpr double minWindowLength = 1.0;
    /// Default window length in samples (~42.7 ms at 48 kHz).
    static constexpr double defaultWindowLength = 2048.0;
    /// Minimum and default base delay offset in samples (matches SpanDelayLine::minHermiteDelay).
    static constexpr double defaultBaseDelay = 1.0;

    /// Constructs a windowed reader at phase 0.
    ///
    /// Invalid or non-finite arguments fall back to clamped/default values.
    explicit WindowedReader(double windowLength = defaultWindowLength,
                            double speed = 1.0,
                            double baseDelay = defaultBaseDelay) noexcept {
        setWindowLength(windowLength);
        setSpeed(speed);
        setBaseDelay(baseDelay);
    }

    /// Sets the crossfade window length in samples (clamped to >= minWindowLength).
    /// Non-finite values are ignored.
    void setWindowLength(double lengthSamples) noexcept {
        if (!std::isfinite(lengthSamples))
            return;
        lengthSamples = std::max(minWindowLength, lengthSamples);
        windowLength_ = lengthSamples;
    }

    /// Sets playback speed (1.0 = normal, 2.0 = octave up, 0.5 = octave down, -1.0 = reverse,
    /// 0.0 = freeze). Non-finite values are ignored.
    void setSpeed(double speed) noexcept {
        if (!std::isfinite(speed))
            return;
        speed_ = speed;
    }

    /// Sets the minimum delay offset in samples (clamped to >= defaultBaseDelay).
    /// Non-finite values are ignored.
    void setBaseDelay(double delaySamples) noexcept {
        if (!std::isfinite(delaySamples))
            return;
        delaySamples = std::max(defaultBaseDelay, delaySamples);
        baseDelay_ = delaySamples;
    }

    /// Selects whether the backing delay line is live (push() called every sample, default)
    /// or frozen (push() paused).
    ///
    /// Live mode moves delay at (1.0 - speed) samples/sample; frozen mode moves delay at -speed.
    void setFrozen(bool frozen) noexcept { frozen_ = frozen; }

    /// Resets the window phase to 0. Window length, speed, base delay, and frozen state stay
    /// unchanged.
    void reset() noexcept { phase_ = 0.0; }

    /// Reads the Hann-windowed 2-tap output from delay at the current phase without advancing.
    ///
    /// Returns 0 if delay has fewer than SpanDelayLine::minSize samples.
    [[nodiscard]] Sample read(const SpanDelayLine<Sample>& delay) const noexcept {
        if (delay.size() < SpanDelayLine<Sample>::minSize)
            return Sample {0};
        const double pA = phase_;
        double pB = phase_ + 0.5;
        if (pB >= 1.0)
            pB -= 1.0;

        const Sample wA = hannWindow(pA);
        const Sample wB = Sample {1} - wA;
        return readWithWeights(delay, pA, pB, wA, wB);
    }

    /// Advances the normalized window phase by one host sample, wrapped into [0, 1).
    void advance() noexcept {
        const double deltaDelay = frozen_ ? -speed_ : (1.0 - speed_);
        phase_ += deltaDelay / windowLength_;
        phase_ -= std::floor(phase_);
    }

    /// Reads one mono sample from delay at the current phase and advances by one host sample.
    [[nodiscard]] Sample processSample(const SpanDelayLine<Sample>& delay) noexcept {
        const Sample sample = read(delay);
        advance();
        return sample;
    }

    /// Reads a phase-locked stereo pair from left and right, then advances by one host sample.
    [[nodiscard]] std::pair<Sample, Sample>
    processStereo(const SpanDelayLine<Sample>& left, const SpanDelayLine<Sample>& right) noexcept {
        const double pA = phase_;
        double pB = phase_ + 0.5;
        if (pB >= 1.0)
            pB -= 1.0;

        const Sample wA = hannWindow(pA);
        const Sample wB = Sample {1} - wA;
        const Sample outL = readWithWeights(left, pA, pB, wA, wB);
        const Sample outR = readWithWeights(right, pA, pB, wA, wB);
        advance();
        return {outL, outR};
    }

    /// Returns the active window length in samples.
    [[nodiscard]] double windowLength() const noexcept { return windowLength_; }

    /// Returns the active playback speed.
    [[nodiscard]] double speed() const noexcept { return speed_; }

    /// Returns the base delay offset in samples.
    [[nodiscard]] double baseDelay() const noexcept { return baseDelay_; }

    /// Returns true when operating in frozen-buffer mode.
    [[nodiscard]] bool frozen() const noexcept { return frozen_; }

    /// Returns the normalized window phase in [0, 1).
    [[nodiscard]] double phase() const noexcept { return phase_; }

private:
    /// Complementary Hann window weight in [0, 1] for normalized phase in [0, 1).
    [[nodiscard]] static Sample hannWindow(double phase) noexcept {
        return static_cast<Sample>(0.5 * (1.0 - std::cos(2.0 * std::numbers::pi * phase)));
    }

    [[nodiscard]] Sample readWithWeights(const SpanDelayLine<Sample>& delay,
                                         double pA,
                                         double pB,
                                         Sample wA,
                                         Sample wB) const noexcept {
        if (delay.size() < SpanDelayLine<Sample>::minSize)
            return Sample {0};
        const double maxD = static_cast<double>(delay.maxHermiteDelay());
        const double base = std::min(baseDelay_, maxD);
        const double len = std::min(windowLength_, maxD - base);

        const Sample tapA = delay.hermiteRead(static_cast<Sample>(base + pA * len));
        const Sample tapB = delay.hermiteRead(static_cast<Sample>(base + pB * len));
        return tapA * wA + tapB * wB;
    }

    double windowLength_ {defaultWindowLength};
    double speed_ {1.0};
    double baseDelay_ {defaultBaseDelay};
    double phase_ {0.0};
    bool frozen_ {false};
};

} // namespace dsp
