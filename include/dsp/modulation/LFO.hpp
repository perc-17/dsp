#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>

namespace dsp {

/// Low-frequency oscillator supporting sine, triangle, saw, and square waveforms.
template <std::floating_point Sample = float>
class LFO {
public:
    enum class Waveform {
        Sine,
        Triangle,
        Saw,
        Square,
    };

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
    void prepare(double sampleRate) noexcept {
        if (!std::isfinite(sampleRate) || sampleRate <= 0.0) {
            phaseIncrement_ = 0.0;
            return;
        }
        sampleRate_ = sampleRate;
        updateIncrement();
    }

    void setFrequency(double frequencyHz) noexcept {
        if (!std::isfinite(frequencyHz)) {
            return;
        }
        frequencyHz_ = frequencyHz;
        updateIncrement();
    }

    void setWaveform(Waveform waveform) noexcept { waveform_ = waveform; }

    void setPhase(double phase) noexcept {
        if (!std::isfinite(phase)) {
            return;
        }
        phase_ = phase - std::floor(phase);
    }

    void reset() noexcept { phase_ = 0.0; }

    [[nodiscard]] double sampleRate() const noexcept { return sampleRate_; }
    [[nodiscard]] double frequency() const noexcept { return frequencyHz_; }
    [[nodiscard]] Waveform waveform() const noexcept { return waveform_; }
    [[nodiscard]] double phase() const noexcept { return phase_; }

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
