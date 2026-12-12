#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>

namespace dsp {

/// Fractional stepped sample-rate clock with hysteresis-quantized rate selection.
///
/// Accumulates fractional phase at one of 7 discrete rate ratios (0.25x to 2.0x) and emits
/// output samples via linear interpolation or sample-and-hold. Real-time safe: never
/// allocates or throws.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class SteppedClock {
public:
    /// Output reconstruction mode between clock ticks.
    enum class Mode {
        Linear,     ///< Linear interpolation between previous and current tick samples.
        SampleHold, ///< Zero-order sample-and-hold of the latest tick sample.
    };

    /// Number of discrete clock rate steps.
    static constexpr std::size_t stepCount = 7;
    /// Discrete rate multipliers relative to the host sample rate.
    static constexpr std::array<Sample, stepCount> rates = {
        Sample {0.25},
        Sample {0.375},
        Sample {0.5},
        Sample {0.75},
        Sample {1.0},
        Sample {1.5},
        Sample {2.0},
    };
    /// Default step index (1.0x).
    static constexpr std::size_t defaultStepIndex = 4;
    /// Default knob hysteresis half-band in normalized [0, 1] units.
    static constexpr double defaultHysteresis = 0.015;
    /// Maximum allowed knob hysteresis half-band (stays below half a zone width).
    static constexpr double maxHysteresis = 0.06;

    /// Constructs a clock at 1.0x with the given reconstruction mode and hysteresis.
    explicit SteppedClock(Mode mode = Mode::Linear,
                          double hysteresis = defaultHysteresis) noexcept {
        mode_ = mode;
        setHysteresis(hysteresis);
    }

    /// Quantizes a normalized knob value in [0, 1] to a rate step using hysteresis.
    ///
    /// NaN inputs are ignored; out-of-range values are clamped to [0, 1].
    void setKnob(Sample value) noexcept {
        if (std::isnan(value))
            return;
        const double v = std::clamp(static_cast<double>(value), 0.0, 1.0);
        const double stepWidth = 1.0 / static_cast<double>(stepCount);
        while (stepIndex_ < stepCount - 1 &&
               v >= static_cast<double>(stepIndex_ + 1) * stepWidth + hysteresis_) {
            ++stepIndex_;
        }
        while (stepIndex_ > 0 && v < static_cast<double>(stepIndex_) * stepWidth - hysteresis_) {
            --stepIndex_;
        }
    }

    /// Quantizes a normalized knob value in [0, 1] immediately without hysteresis.
    ///
    /// NaN inputs are ignored; out-of-range values are clamped to [0, 1].
    void snapKnob(Sample value) noexcept {
        if (std::isnan(value))
            return;
        const double v = std::clamp(static_cast<double>(value), 0.0, 1.0);
        setStep(static_cast<std::size_t>(std::floor(v * static_cast<double>(stepCount))));
    }

    /// Selects a rate step directly, clamped to [0, stepCount - 1].
    void setStep(std::size_t index) noexcept { stepIndex_ = std::min(index, stepCount - 1); }

    /// Sets the knob hysteresis half-band, clamped to [0, maxHysteresis]. NaN is ignored.
    void setHysteresis(double hysteresis) noexcept {
        if (std::isnan(hysteresis))
            return;
        hysteresis_ = std::clamp(hysteresis, 0.0, maxHysteresis);
    }

    /// Sets the output reconstruction mode.
    void setMode(Mode mode) noexcept { mode_ = mode; }

    /// Resets phase and held tick samples to 0. Rate step, hysteresis, and mode stay unchanged.
    void reset() noexcept {
        phase_ = 0.0;
        prevSample_ = Sample {0};
        currSample_ = Sample {0};
    }

    /// Advances phase by one host sample and returns the number of elapsed clock ticks.
    [[nodiscard]] int advance() noexcept {
        phase_ += static_cast<double>(rate());
        const int ticks = static_cast<int>(std::floor(phase_));
        phase_ -= static_cast<double>(ticks);
        return ticks;
    }

    /// Pushes a new sample produced on a clock tick into the 2-sample output window.
    void pushSample(Sample sample) noexcept {
        prevSample_ = currSample_;
        currSample_ = sample;
    }

    /// Reads the reconstructed output sample at the current fractional phase.
    [[nodiscard]] Sample readOutput() const noexcept {
        if (mode_ == Mode::SampleHold)
            return currSample_;
        return prevSample_ + (currSample_ - prevSample_) * static_cast<Sample>(phase_);
    }

    /// Advances one host sample, invoking onTick once per elapsed tick, and returns the output.
    template <typename TickFn>
        requires std::invocable<TickFn&> &&
                 std::convertible_to<std::invoke_result_t<TickFn&>, Sample>
    [[nodiscard]] Sample processSample(TickFn&& onTick) noexcept(noexcept(onTick())) {
        const int ticks = advance();
        for (int i = 0; i < ticks; ++i) {
            pushSample(static_cast<Sample>(onTick()));
        }
        return readOutput();
    }

    /// Processes a single audio input sample through the stepped clock.
    [[nodiscard]] Sample processSample(Sample input) noexcept {
        return processSample([input] { return input; });
    }

    /// Processes a buffer from in into out; both spans must have equal length.
    void process(std::span<const Sample> in, std::span<Sample> out) noexcept {
        assert(in.size() == out.size());
        const std::size_t n = std::min(in.size(), out.size());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = processSample(in[i]);
        }
    }

    /// Processes a buffer of audio samples in place.
    void process(std::span<Sample> buffer) noexcept {
        for (std::size_t i = 0; i < buffer.size(); ++i) {
            buffer[i] = processSample(buffer[i]);
        }
    }

    /// Returns the active clock rate multiplier.
    [[nodiscard]] Sample rate() const noexcept { return rates[stepIndex_]; }

    /// Returns the active step index in [0, stepCount - 1].
    [[nodiscard]] std::size_t stepIndex() const noexcept { return stepIndex_; }

    /// Returns the fractional clock phase in [0, 1).
    [[nodiscard]] double phase() const noexcept { return phase_; }

    /// Returns the knob hysteresis half-band in [0, maxHysteresis].
    [[nodiscard]] double hysteresis() const noexcept { return hysteresis_; }

    /// Returns the active output reconstruction mode.
    [[nodiscard]] Mode mode() const noexcept { return mode_; }

private:
    std::size_t stepIndex_ {defaultStepIndex};
    double hysteresis_ {defaultHysteresis};
    double phase_ {0.0};
    Sample prevSample_ {0};
    Sample currSample_ {0};
    Mode mode_ {Mode::Linear};
};

} // namespace dsp
