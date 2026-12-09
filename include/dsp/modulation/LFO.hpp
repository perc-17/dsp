#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>

namespace dsp {

/// Low-frequency oscillator supporting sine, triangle, saw, and square waveforms.
///
/// Output values lie in [-1, 1]. Phase is normalized to [0, 1) and wraps automatically.
/// Real-time safe: never allocates or throws.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class LFO {
public:
    /// Supported oscillator waveform shapes.
    enum class Waveform {
        Sine,     ///< Sine wave: sin(2 * pi * phase).
        Triangle, ///< Symmetric triangle wave from 1 down to -1 and back.
        Saw,      ///< Rising sawtooth wave from -1 to 1.
        Square,   ///< Bipolar square wave: 1 for phase < 0.5, -1 otherwise.
    };

    /// Constructs an LFO at phase 0.
    ///
    /// Non-finite or non-positive sampleRate leaves the default (48000 Hz); non-finite
    /// frequencyHz leaves the default (1 Hz).
    ///
    /// @param sampleRate Sample rate in hertz.
    /// @param frequencyHz Oscillation frequency in hertz (may be negative or zero).
    /// @param waveform Initial waveform shape.
    explicit LFO(double sampleRate = 48000.0,
                 double frequencyHz = 1.0,
                 Waveform waveform = Waveform::Sine) noexcept
        : waveform_(waveform) {
        if (std::isfinite(sampleRate) && sampleRate > 0.0) {
            sampleRate_ = sampleRate;
        }
        if (std::isfinite(frequencyHz)) {
            frequencyHz_ = frequencyHz;
        }
        updateIncrement();
    }

    /// Updates sample rate while preserving current phase.
    ///
    /// Non-finite or non-positive sampleRate halts phase advancement (increment becomes 0).
    void prepare(double sampleRate) noexcept {
        if (!std::isfinite(sampleRate) || sampleRate <= 0.0) {
            phaseIncrement_ = 0.0;
            return;
        }
        sampleRate_ = sampleRate;
        updateIncrement();
    }

    /// Sets the oscillation frequency in hertz. Non-finite values are ignored.
    void setFrequency(double frequencyHz) noexcept {
        if (!std::isfinite(frequencyHz)) {
            return;
        }
        frequencyHz_ = frequencyHz;
        updateIncrement();
    }

    /// Selects the output waveform shape.
    void setWaveform(Waveform waveform) noexcept { waveform_ = waveform; }

    /// Sets the normalized phase, wrapped into [0, 1). Non-finite values are ignored.
    void setPhase(double phase) noexcept {
        if (!std::isfinite(phase)) {
            return;
        }
        phase_ = phase - std::floor(phase);
    }

    /// Resets the oscillator phase to 0.
    void reset() noexcept { phase_ = 0.0; }

    /// Returns the configured sample rate in hertz.
    [[nodiscard]] double sampleRate() const noexcept { return sampleRate_; }

    /// Returns the configured oscillation frequency in hertz.
    [[nodiscard]] double frequency() const noexcept { return frequencyHz_; }

    /// Returns the active waveform shape.
    [[nodiscard]] Waveform waveform() const noexcept { return waveform_; }

    /// Returns the current normalized phase in [0, 1).
    [[nodiscard]] double phase() const noexcept { return phase_; }

    /// Generates one sample and advances the phase by one sample period.
    [[nodiscard]] Sample processSample() noexcept {
        double out = 0.0;

        switch (waveform_) {
        case Waveform::Sine:
            out = std::sin(twoPi * phase_);
            break;
        case Waveform::Triangle:
            out = 4.0 * std::abs(phase_ - 0.5) - 1.0;
            break;
        case Waveform::Saw:
            out = 2.0 * phase_ - 1.0;
            break;
        case Waveform::Square:
            out = (phase_ < 0.5) ? 1.0 : -1.0;
            break;
        }

        phase_ += phaseIncrement_;
        if (phase_ >= 1.0 || phase_ < 0.0) {
            phase_ -= std::floor(phase_);
        }

        return static_cast<Sample>(out);
    }

    /// Fills out with consecutive oscillator samples.
    void process(std::span<Sample> out) noexcept {
        for (Sample& sample : out) {
            sample = processSample();
        }
    }

private:
    void updateIncrement() noexcept { phaseIncrement_ = frequencyHz_ / sampleRate_; }

    static constexpr double twoPi = 2.0 * std::numbers::pi;

    double sampleRate_ {48000.0};
    double frequencyHz_ {1.0};
    double phase_ {0.0};
    double phaseIncrement_ {0.0};
    Waveform waveform_ {Waveform::Sine};
};

} // namespace dsp
