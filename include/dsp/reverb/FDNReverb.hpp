#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <dsp/delay/DelayLine.hpp>
#include <dsp/filter/Allpass.hpp>
#include <dsp/filter/DCBlocker.hpp>
#include <dsp/modulation/LFO.hpp>
#include <dsp/util/OnePole.hpp>
#include <limits>
#include <numbers>
#include <span>
#include <type_traits>
#include <utility>

namespace dsp {

/// 8-channel Feedback Delay Network (FDN) stereo reverb with orthogonal Hadamard mixing.
///
/// Signal flow per stereo sample:
/// 1. Input diffusion via cascaded Schroeder allpass filters (gain set by setDiffusion()).
/// 2. Modulated fractional delay reads across 8 mutually prime delay lines using staggered LFOs.
/// 3. Per-channel one-pole lowpass damping (bypassed when frozen) and decay scaling g_i
///    (forced to 1.0 when frozen).
/// 4. Normalized 8x8 Walsh-Hadamard feedback mixing (H_8 / sqrt(8)).
/// 5. Zero-overhead feedback insert callback onFeedback(std::array<Sample, 8>&), invoked directly
///    after the Hadamard matrix and before writing back into the delay lines.
/// 6. Per-channel DC blocking (after onFeedback so nonlinear inserts cannot accumulate DC),
///    non-finite reset and subnormal flushing, input injection (muted when frozen), and delay
///    write-back.
/// 7. Decorrelated stereo output mix returned as std::pair<Sample, Sample>.
///
/// Real-time safe: all processing, configuration, and reset methods are noexcept (conditional on
/// FeedbackFn for callback overloads) and never allocate.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
/// @tparam MaxDelaySize Capacity in samples of each internal FDN DelayLine; must be a power of
///         two >= 64.
/// @tparam MaxAllpassSize Capacity in samples of each internal input-diffusion Allpass; must be
///         a power of two >= 16.
template <std::floating_point Sample = float,
          std::size_t MaxDelaySize = 8192,
          std::size_t MaxAllpassSize = 2048>
class FDNReverb {
    static_assert(MaxDelaySize >= 64 && (MaxDelaySize & (MaxDelaySize - 1)) == 0,
                  "MaxDelaySize must be a power of two >= 64");
    static_assert(MaxAllpassSize >= 16 && (MaxAllpassSize & (MaxAllpassSize - 1)) == 0,
                  "MaxAllpassSize must be a power of two >= 16");

public:
    /// Number of parallel FDN delay channels.
    static constexpr std::size_t channelCount = 8;
    /// Per-channel delay buffer capacity in samples.
    static constexpr std::size_t maxDelaySize = MaxDelaySize;
    /// Per-stage input-allpass buffer capacity in samples.
    static constexpr std::size_t maxAllpassSize = MaxAllpassSize;

    /// Default sample rate in hertz.
    static constexpr double defaultSampleRate = 48000.0;
    /// Minimum supported RT60 decay time in seconds.
    static constexpr double minDecaySeconds = 0.2;
    /// Maximum supported RT60 decay time in seconds.
    static constexpr double maxDecaySeconds = 30.0;
    /// Default RT60 decay time in seconds.
    static constexpr double defaultDecaySeconds = 2.0;

    /// Minimum damping lowpass cutoff frequency in hertz.
    static constexpr double minDampingHz = 200.0;
    /// Default damping lowpass cutoff frequency in hertz.
    static constexpr double defaultDampingHz = 6000.0;

    /// Minimum LFO modulation rate in hertz.
    static constexpr double minModRateHz = 0.0;
    /// Maximum LFO modulation rate in hertz.
    static constexpr double maxModRateHz = 10.0;
    /// Default LFO modulation rate in hertz.
    static constexpr double defaultModRateHz = 0.5;
    /// Default LFO modulation depth in samples.
    static constexpr double defaultModDepthSamples = 8.0;

    /// Minimum input-diffusion allpass gain.
    static constexpr Sample minDiffusion = Sample {0};
    /// Maximum input-diffusion allpass gain.
    static constexpr Sample maxDiffusion = Sample {0.75};
    /// Default input-diffusion allpass gain.
    static constexpr Sample defaultDiffusion = Sample {0.5};

    /// Constructs an FDN reverb configured for sampleRate with default parameters.
    ///
    /// Non-finite or non-positive sampleRate leaves defaultSampleRate.
    ///
    /// @param sampleRate Host sample rate in hertz.
    explicit FDNReverb(double sampleRate = defaultSampleRate) noexcept {
        if (!std::isfinite(sampleRate) || sampleRate <= 0.0)
            sampleRate = defaultSampleRate;
        prepare(sampleRate);
        reset();
    }

    /// Configures the reverb for sampleRate, scaling delay lengths, input allpasses, DC blockers,
    /// LFOs, damping filter coefficients, and per-channel decay gains g_i.
    ///
    /// Non-finite or non-positive sampleRate is ignored (keeps previous sample rate).
    ///
    /// @param sampleRate Host sample rate in hertz.
    void prepare(double sampleRate) noexcept {
        if (!std::isfinite(sampleRate) || sampleRate <= 0.0)
            return;
        sampleRate_ = sampleRate;
        const double scale = sampleRate_ / defaultSampleRate;

        const double apScale =
            std::min(scale, static_cast<double>(MaxAllpassSize) / allpassRefR48k.back());
        for (std::size_t i = 0; i < diffusionStages; ++i) {
            inputAllpassL_[i].setDelay(
                static_cast<std::size_t>(std::llround(allpassRefL48k[i] * apScale)));
            inputAllpassL_[i].setGain(diffusion_);
            inputAllpassR_[i].setDelay(
                static_cast<std::size_t>(std::llround(allpassRefR48k[i] * apScale)));
            inputAllpassR_[i].setGain(diffusion_);
        }

        double maxBase =
            0.95 * static_cast<double>(DelayLine<MaxDelaySize, Sample>::maxHermiteDelay);
        double delayScale = std::min(scale, maxBase / baseDelayRef48k.back());

        for (std::size_t i = 0; i < channelCount; ++i) {
            baseDelays_[i] = std::max(2.0, baseDelayRef48k[i] * delayScale);
            dcBlockers_[i].prepare(sampleRate_, dcBlockerCutoffHz);
            lfos_[i].prepare(sampleRate_);
        }

        setDecayTime(decaySeconds_);
        setDamping(dampingHz_);
        setModulation(modRateHz_, modDepthSamples_);
        inputGainSmoother_.setTime(freezeFadeSeconds, sampleRate_);
    }

    /// Clears all delay lines, input allpasses, damping filters, and DC blockers to 0, and
    /// restores staggered LFO start phases. Configured parameters remain unchanged.
    void reset() noexcept {
        for (std::size_t i = 0; i < diffusionStages; ++i) {
            inputAllpassL_[i].reset();
            inputAllpassR_[i].reset();
        }
        for (std::size_t i = 0; i < channelCount; ++i) {
            delayLines_[i].reset();
            dcBlockers_[i].reset();
            lfos_[i].setPhase(static_cast<double>(i) / static_cast<double>(channelCount));
        }
        dampState_.fill(Sample {0});
        inputGainSmoother_.snap(frozen_ ? Sample {0} : Sample {1});
    }

    /// Sets the RT60 decay time in seconds and updates the 8 per-channel feedback gains g_i.
    ///
    /// Clamped to [minDecaySeconds, maxDecaySeconds]. Non-finite values are ignored.
    /// Updating decay time while frozen stores the new target without disturbing the frozen loop;
    /// unfreezing resumes with the updated gains.
    ///
    /// @param seconds Target RT60 decay time in seconds.
    void setDecayTime(double seconds) noexcept {
        if (!std::isfinite(seconds))
            return;
        decaySeconds_ = std::clamp(seconds, minDecaySeconds, maxDecaySeconds);
        for (std::size_t i = 0; i < channelCount; ++i) {
            decayGains_[i] = static_cast<Sample>(
                std::pow(10.0, -3.0 * baseDelays_[i] / (sampleRate_ * decaySeconds_)));
        }
    }

    /// Sets the feedback-path lowpass damping cutoff frequency in hertz.
    ///
    /// Clamped to [minDampingHz, 0.49 * sampleRate()]. Non-finite values are ignored.
    ///
    /// @param cutoffHz Lowpass cutoff frequency in hertz.
    void setDamping(double cutoffHz) noexcept {
        if (!std::isfinite(cutoffHz))
            return;
        double maxCutoff = 0.49 * sampleRate();
        double minCutoff = std::min(minDampingHz, maxCutoff);
        dampingHz_ = std::clamp(cutoffHz, minCutoff, maxCutoff);
        dampCoeff_ =
            static_cast<Sample>(std::exp(-2.0 * std::numbers::pi * dampingHz_ / sampleRate_));
    }

    /// Configures LFO modulation rate and excursion depth across the 8 delay lines.
    ///
    /// Non-finite arguments are ignored independently. rateHz is clamped to
    /// [minModRateHz, maxModRateHz]; depthSamples is clamped to [0.0, maxSafeDepth] so every
    /// modulated read stays within the valid Hermite interpolation range.
    ///
    /// @param rateHz Base LFO frequency in hertz.
    /// @param depthSamples Peak delay excursion in samples.
    void setModulation(double rateHz, double depthSamples) noexcept {
        if (std::isfinite(rateHz)) {
            modRateHz_ = std::clamp(rateHz, minModRateHz, maxModRateHz);
            for (std::size_t i = 0; i < channelCount; ++i) {
                lfos_[i].setFrequency(modRateHz_ * lfoRateFactors[i]);
            }
        }

        if (std::isfinite(depthSamples)) {
            const double minHermite =
                static_cast<double>(DelayLine<MaxDelaySize, Sample>::minHermiteDelay);
            const double maxHermite =
                static_cast<double>(DelayLine<MaxDelaySize, Sample>::maxHermiteDelay);
            double maxSafeDepth = maxHermite;
            for (std::size_t i = 0; i < channelCount; ++i) {
                const double center = baseDelays_[i] - 1.0;
                maxSafeDepth = std::min({maxSafeDepth, center - minHermite, maxHermite - center});
            }
            maxSafeDepth = std::max(0.0, maxSafeDepth);
            modDepthSamples_ = std::clamp(depthSamples, 0.0, maxSafeDepth);
        }
    }

    /// Sets the input-diffusion allpass gain.
    ///
    /// Clamped to [minDiffusion, maxDiffusion]. Non-finite values are ignored.
    ///
    /// @param gain Allpass feedback/feedforward gain in [0.0, 0.75].
    void setDiffusion(Sample gain) noexcept {
        if (!std::isfinite(gain))
            return;
        diffusion_ = std::clamp(gain, minDiffusion, maxDiffusion);
        for (std::size_t i = 0; i < diffusionStages; ++i) {
            inputAllpassL_[i].setGain(diffusion_);
            inputAllpassR_[i].setGain(diffusion_);
        }
    }

    /// Enables or disables endless wet-freeze mode.
    ///
    /// While frozen, input injection is muted, effective feedback gains g_i are held at 1.0, and
    /// damping is bypassed so the recirculating tail sustains indefinitely. DC blocking and the
    /// onFeedback callback remain active.
    ///
    /// @param frozen True to engage freeze, false to return to normal decay.
    void setFrozen(bool frozen) noexcept {
        frozen_ = frozen;
        inputGainSmoother_.setTarget(frozen_ ? Sample {0} : Sample {1});
    }

    /// Processes one stereo sample pair with a zero-overhead feedback callback.
    ///
    /// Invokes onFeedback(feedback) with a mutable reference to the 8-channel feedback vector
    /// directly after the Hadamard mixing matrix and before DC blocking / delay write-back.
    ///
    /// @tparam FeedbackFn Callable matching void(std::array<Sample, channelCount>&).
    /// @param inL Left input sample.
    /// @param inR Right input sample.
    /// @param onFeedback In-place feedback-loop processor (e.g. SoftClipper / Bitcrusher).
    /// @return Wet stereo output pair {outL, outR}.
    template <typename FeedbackFn>
        requires std::invocable<FeedbackFn&, std::array<Sample, channelCount>&>
    [[nodiscard]] std::pair<Sample, Sample>
    processStereo(Sample inL, Sample inR, FeedbackFn&& onFeedback) noexcept(
        std::is_nothrow_invocable_v<FeedbackFn&, std::array<Sample, channelCount>&>) {
        if (!frozen_ && (!std::isfinite(inL) || !std::isfinite(inR))) {
            reset();
            return {Sample {0}, Sample {0}};
        }
        Sample diffL = frozen_ ? Sample {0} : inL;
        Sample diffR = frozen_ ? Sample {0} : inR;
        for (std::size_t i = 0; i < diffusionStages; ++i) {
            diffL = inputAllpassL_[i].processSample(diffL);
            diffR = inputAllpassR_[i].processSample(diffR);
        }

        std::array<Sample, channelCount> delayed {};
        for (std::size_t i = 0; i < channelCount; ++i) {
            const double modOffset =
                static_cast<double>(lfos_[i].processSample()) * modDepthSamples_;
            const double readDelay = (baseDelays_[i] - 1.0) + modOffset;
            delayed[i] = delayLines_[i].hermiteRead(static_cast<Sample>(readDelay));
        }

        std::array<Sample, channelCount> feedback {};
        const Sample oneMinusDamp = Sample {1} - dampCoeff_;
        for (std::size_t i = 0; i < channelCount; ++i) {
            if (frozen_) {
                dampState_[i] = delayed[i];
                feedback[i] = delayed[i];
            } else {
                dampState_[i] = oneMinusDamp * delayed[i] + dampCoeff_ * dampState_[i];
                if (dampState_[i] != Sample {0} &&
                    std::abs(dampState_[i]) < std::numeric_limits<Sample>::min()) {
                    dampState_[i] = Sample {0};
                }
                feedback[i] = dampState_[i] * decayGains_[i];
            }
        }

        hadamard8(feedback);
        onFeedback(feedback);

        const Sample inputGain = Sample {0.5} * inputGainSmoother_.processSample();
        for (std::size_t i = 0; i < channelCount; ++i) {
            const Sample dcNorm = Sample {0.5} * (Sample {1} + dcBlockers_[i].pole());
            const Sample fb = dcBlockers_[i].processSample(feedback[i]) * dcNorm;
            const Sample injected = ((i & 1u) == 0u) ? (diffL * inputGain) : (diffR * inputGain);
            Sample toWrite = fb + injected;
            if (!std::isfinite(toWrite)) {
                reset();
                return {Sample {0}, Sample {0}};
            }
            if (toWrite != Sample {0} && std::abs(toWrite) < std::numeric_limits<Sample>::min()) {
                toWrite = Sample {0};
            }
            delayLines_[i].push(toWrite);
        }

        constexpr Sample outGain = Sample {0.5};
        const Sample outL = (delayed[0] - delayed[2] + delayed[4] - delayed[6]) * outGain;
        const Sample outR = (delayed[1] - delayed[3] + delayed[5] - delayed[7]) * outGain;
        return {outL, outR};
    }

    /// Processes one stereo sample pair through the standard FDN reverb (no feedback insert).
    ///
    /// Delegates to the callback overload with a no-op identity lambda.
    ///
    /// @param inL Left input sample.
    /// @param inR Right input sample.
    /// @return Wet stereo output pair {outL, outR}.
    [[nodiscard]] std::pair<Sample, Sample> processStereo(Sample inL, Sample inR) noexcept {
        return processStereo(inL, inR, [](std::array<Sample, channelCount>&) noexcept {});
    }

    /// Processes a stereo block in place with a zero-overhead feedback callback.
    ///
    /// left and right must have the same size. A debug build asserts that; a release build
    /// processes min(left.size(), right.size()) samples.
    template <typename FeedbackFn>
        requires std::invocable<FeedbackFn&, std::array<Sample, channelCount>&>
    void process(std::span<Sample> left, std::span<Sample> right, FeedbackFn&& onFeedback) noexcept(
        std::is_nothrow_invocable_v<FeedbackFn&, std::array<Sample, channelCount>&>) {
        assert(left.size() == right.size());
        const std::size_t n = std::min(left.size(), right.size());
        for (std::size_t i = 0; i < n; ++i) {
            const auto [outL, outR] = processStereo(left[i], right[i], onFeedback);
            left[i] = outL;
            right[i] = outR;
        }
    }

    /// Processes a stereo block in place through the standard FDN reverb.
    ///
    /// left and right must have the same size. A debug build asserts that; a release build
    /// processes min(left.size(), right.size()) samples.
    void process(std::span<Sample> left, std::span<Sample> right) noexcept {
        process(left, right, [](std::array<Sample, channelCount>&) noexcept {});
    }

    /// Processes a stereo block from inL/inR into outL/outR with a zero-overhead feedback callback.
    ///
    /// All four spans must have the same size. A debug build asserts that; a release build
    /// processes min({inL.size(), inR.size(), outL.size(), outR.size()}) samples.
    template <typename FeedbackFn>
        requires std::invocable<FeedbackFn&, std::array<Sample, channelCount>&>
    void process(
        std::span<const Sample> inL,
        std::span<const Sample> inR,
        std::span<Sample> outL,
        std::span<Sample> outR,
        FeedbackFn&&
            onFeedback) noexcept(std::is_nothrow_invocable_v<FeedbackFn&,
                                                             std::array<Sample, channelCount>&>) {
        assert(inL.size() == inR.size() && inL.size() == outL.size() && inL.size() == outR.size());
        const std::size_t n = std::min({inL.size(), inR.size(), outL.size(), outR.size()});
        for (std::size_t i = 0; i < n; ++i) {
            const auto [l, r] = processStereo(inL[i], inR[i], onFeedback);
            outL[i] = l;
            outR[i] = r;
        }
    }

    /// Processes a stereo block from inL/inR into outL/outR through the standard FDN reverb.
    ///
    /// All four spans must have the same size. A debug build asserts that; a release build
    /// processes min({inL.size(), inR.size(), outL.size(), outR.size()}) samples.
    void process(std::span<const Sample> inL,
                 std::span<const Sample> inR,
                 std::span<Sample> outL,
                 std::span<Sample> outR) noexcept {
        process(inL, inR, outL, outR, [](std::array<Sample, channelCount>&) noexcept {});
    }

    /// Returns the configured host sample rate in hertz.
    [[nodiscard]] double sampleRate() const noexcept { return sampleRate_; }

    /// Returns the configured RT60 decay time in seconds.
    [[nodiscard]] double decayTime() const noexcept { return decaySeconds_; }

    /// Returns the configured feedback damping cutoff frequency in hertz.
    [[nodiscard]] double damping() const noexcept { return dampingHz_; }

    /// Returns the configured LFO modulation rate in hertz.
    [[nodiscard]] double modulationRate() const noexcept { return modRateHz_; }

    /// Returns the active LFO modulation depth in samples.
    [[nodiscard]] double modulationDepth() const noexcept { return modDepthSamples_; }

    /// Returns the active input-diffusion allpass gain.
    [[nodiscard]] Sample diffusion() const noexcept { return diffusion_; }

    /// Returns true when endless wet-freeze mode is active.
    [[nodiscard]] bool frozen() const noexcept { return frozen_; }

private:
    static void hadamard8(std::array<Sample, channelCount>& x) noexcept {
        for (std::size_t stride = 1; stride < channelCount; stride <<= 1) {
            for (std::size_t i = 0; i < channelCount; i += stride * 2) {
                for (std::size_t j = 0; j < stride; ++j) {
                    const Sample a = x[i + j];
                    const Sample b = x[i + j + stride];
                    x[i + j] = a + b;
                    x[i + j + stride] = a - b;
                }
            }
        }
        constexpr Sample invSqrt8 = Sample {0.3535533905932737622};
        for (Sample& v : x)
            v *= invSqrt8;
    }

    double sampleRate_ {defaultSampleRate};
    double decaySeconds_ {defaultDecaySeconds};
    double dampingHz_ {defaultDampingHz};
    double modRateHz_ {defaultModRateHz};
    double modDepthSamples_ {defaultModDepthSamples};
    Sample diffusion_ {defaultDiffusion};
    bool frozen_ {false};

    static constexpr std::size_t diffusionStages = 4;
    static constexpr std::array<double, channelCount> baseDelayRef48k = {
        1481.0, 1777.0, 2111.0, 2477.0, 2897.0, 3313.0, 3769.0, 4219.0};
    static constexpr std::array<double, diffusionStages> allpassRefL48k = {
        149.0, 211.0, 317.0, 461.0};
    static constexpr std::array<double, diffusionStages> allpassRefR48k = {
        163.0, 229.0, 337.0, 487.0};
    static constexpr std::array<double, channelCount> lfoRateFactors = {
        0.83, 0.91, 0.97, 1.01, 1.07, 1.11, 1.17, 1.23};

    static constexpr double dcBlockerCutoffHz = 10.0;
    static constexpr double freezeFadeSeconds = 0.008;

    std::array<Allpass<MaxAllpassSize, Sample>, diffusionStages> inputAllpassL_;
    std::array<Allpass<MaxAllpassSize, Sample>, diffusionStages> inputAllpassR_;
    std::array<DelayLine<MaxDelaySize, Sample>, channelCount> delayLines_ {};
    std::array<DCBlocker<Sample>, channelCount> dcBlockers_;
    std::array<LFO<Sample>, channelCount> lfos_;
    std::array<Sample, channelCount> dampState_ {};
    Sample dampCoeff_ {};
    std::array<double, channelCount> baseDelays_ {};
    std::array<Sample, channelCount> decayGains_ {};
    OnePole<Sample> inputGainSmoother_ {Sample {1}};
};

} // namespace dsp
