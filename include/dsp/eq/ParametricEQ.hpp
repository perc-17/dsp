#pragma once

#include "dsp/filter/Biquad.hpp"
#include "dsp/filter/FilterDesign.hpp"
#include "dsp/util/FrequencyResponse.hpp"
#include "dsp/util/OnePole.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>

namespace dsp {

/// Parameters for one parametric EQ band.
/// Defaults to a bypassed peaking filter at 1 kHz, order 2, Q 0.707, 0 dB.
struct EQBand {
    filter::FilterType type = filter::FilterType::Peaking;
    int order = 2;               ///< 1 to 8. See dsp::filter::designBand().
    double frequencyHz = 1000.0; ///< Hertz.
    double q = 0.707;
    double dbGain = 0.0;
    bool bypassed = true;
};

/// Multi-band parametric EQ.
///
/// Each band is a cascade of at most four biquads, designed by dsp::filter::designBand(). Bands
/// run in series. A bypassed band is skipped. Band parameters use the units and limits of
/// designBand(): hertz, RBJ Q, and decibels. The audio processing path never allocates or throws.
///
/// Frequency, Q, and gain glide toward new targets when the smoothing time is positive.
/// Frequency glides in octaves. Coefficients are redesigned every 32 samples along that glide.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
/// @tparam NumBands Number of series EQ bands, defaulting to 8.
template <std::floating_point Sample = float, std::size_t NumBands = 8>
class ParametricEQ {
public:
    using Band = EQBand;

    static constexpr std::size_t numBands = NumBands;
    static constexpr std::size_t maxStagesPerBand = 4;

    /// Designs every band at sampleRate and clears the delay state.
    /// @throws std::invalid_argument sampleRate is invalid.
    explicit ParametricEQ(double sampleRate = 48000.0) { prepare(sampleRate); }

    /// Redesigns every band at the new sample rate, snaps smoothers, and clears delay state.
    ///
    /// Strong exception guarantee: if any band cannot be redesigned at sampleRate, the previous
    /// sample rate and filter state remain untouched.
    /// @throws std::invalid_argument sampleRate is invalid or a band cannot be redesigned at it.
    void prepare(double sampleRate) {
        std::array<filter::DesignedBand, NumBands> designed {};
        for (std::size_t i = 0; i < NumBands; ++i) {
            const Band& band = bands_[i];
            designed[i] = filter::designBand(
                band.type, band.order, sampleRate, band.frequencyHz, band.q, band.dbGain);
        }

        sampleRate_ = sampleRate;
        configureSmoothers();
        for (std::size_t i = 0; i < NumBands; ++i) {
            snapSmoother(i);
            applyDesigned(i, designed[i], true);
        }
        samplesUntilDesign_ = kDesignInterval;
    }

    /// Clears all delay lines and snaps parameter smoothers to their targets.
    void reset() noexcept {
        for (std::size_t i = 0; i < NumBands; ++i) {
            snapSmoother(i);
            updateBandNoexcept(i, true);
        }
        samplesUntilDesign_ = kDesignInterval;
    }

    /// Replaces one band.
    ///
    /// With smoothing off, frequency, Q, and gain take effect immediately. With smoothing on,
    /// those three glide from their current values. A change of type or order clears that band's
    /// delay state. A thrown exception leaves the previous band in place.
    ///
    /// @param index Band index, from 0 to numBands - 1.
    /// @param band New band parameters.
    /// @throws std::out_of_range index is out of range.
    /// @throws std::invalid_argument The band fails the checks in dsp::filter::designBand().
    void setBand(std::size_t index, const Band& band) {
        const Band& prev = bands_.at(index);
        const bool resetStages = prev.type != band.type || prev.order != band.order;
        const filter::DesignedBand designed = filter::designBand(
            band.type, band.order, sampleRate_, band.frequencyHz, band.q, band.dbGain);

        bands_[index] = band;
        frequency_[index].setTarget(std::log2(band.frequencyHz));
        q_[index].setTarget(band.q);
        gain_[index].setTarget(band.dbGain);

        if (smoothingSeconds_ <= 0.0) {
            frequency_[index].snapToTarget();
            q_[index].snapToTarget();
            gain_[index].snapToTarget();
            applyDesigned(index, designed, resetStages);
            return;
        }

        samplesUntilDesign_ = 0;
        if (resetStages) {
            updateBandNoexcept(index, true);
        }
    }

    /// Returns the configured parameters of one band.
    /// @throws std::out_of_range index is out of range.
    [[nodiscard]] const Band& getBand(std::size_t index) const { return bands_.at(index); }

    /// Returns the currently active biquad coefficients for one band.
    /// @throws std::out_of_range index is out of range.
    [[nodiscard]] std::span<const BiquadCoefficients> getBandCoefficients(std::size_t index) const {
        return designed_.at(index).span();
    }

    /// Returns the combined magnitude response of all active (non-bypassed) bands in dB.
    [[nodiscard]] double magnitudeDb(double freqHz) const noexcept {
        double totalDb = 0.0;
        for (std::size_t i = 0; i < NumBands; ++i) {
            if (bands_[i].bypassed) {
                continue;
            }
            totalDb += dsp::cascadeMagnitudeDb(designed_[i].span(), sampleRate_, freqHz);
        }
        return totalDb;
    }

    [[nodiscard]] double sampleRate() const noexcept { return sampleRate_; }
    [[nodiscard]] double smoothingTime() const noexcept { return smoothingSeconds_; }

    /// Sets the glide time for frequency, Q, and gain.
    ///
    /// A non-positive value disables smoothing and snaps those parameters to their targets
    /// without clearing the delay state.
    void setSmoothingTime(double seconds) noexcept {
        smoothingSeconds_ = (std::isfinite(seconds) && seconds > 0.0) ? seconds : 0.0;
        configureSmoothers();
        if (smoothingSeconds_ > 0.0) {
            return;
        }
        for (std::size_t i = 0; i < NumBands; ++i) {
            frequency_[i].snapToTarget();
            q_[i].snapToTarget();
            gain_[i].snapToTarget();
            updateBandNoexcept(i, false);
        }
    }

    /// Filters one sample through the active bands, in series.
    [[nodiscard]] Sample processSample(Sample sample) noexcept {
        if (smoothingSeconds_ > 0.0) {
            if (samplesUntilDesign_ <= 0) {
                advanceSmoothers();
                samplesUntilDesign_ = kDesignInterval;
            }
            --samplesUntilDesign_;
        }

        for (std::size_t band = 0; band < NumBands; ++band) {
            if (bands_[band].bypassed) {
                continue;
            }
            const std::size_t count = designed_[band].stageCount;
            for (std::size_t stage = 0; stage < count; ++stage) {
                sample = stages_[band][stage].processSample(sample);
            }
        }
        return sample;
    }

    /// Filters a block in place.
    void process(std::span<Sample> buffer) noexcept {
        for (Sample& sample : buffer) {
            sample = processSample(sample);
        }
    }

    /// Filters a block into out.
    ///
    /// in and out must have the same size. A debug build asserts that. A release build processes
    /// min(in.size(), out.size()) samples and leaves any extra output samples unchanged.
    void process(std::span<const Sample> in, std::span<Sample> out) noexcept {
        assert(in.size() == out.size());
        const std::size_t n = std::min(in.size(), out.size());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = processSample(in[i]);
        }
    }

private:
    static constexpr int kDesignInterval = 32;

    void configureSmoothers() noexcept {
        for (OnePole<double>& pole : frequency_) {
            pole.setTime(smoothingSeconds_, sampleRate_, kDesignInterval);
        }
        for (OnePole<double>& pole : q_) {
            pole.setTime(smoothingSeconds_, sampleRate_, kDesignInterval);
        }
        for (OnePole<double>& pole : gain_) {
            pole.setTime(smoothingSeconds_, sampleRate_, kDesignInterval);
        }
    }

    void snapSmoother(std::size_t index) noexcept {
        const Band& band = bands_[index];
        frequency_[index].snap(std::log2(band.frequencyHz));
        q_[index].snap(band.q);
        gain_[index].snap(band.dbGain);
    }

    void updateBandNoexcept(std::size_t index, bool resetStages) noexcept {
        const Band& band = bands_[index];
        const filter::DesignedBand designed =
            filter::detail::designBandUnchecked(band.type,
                                                band.order,
                                                sampleRate_,
                                                std::exp2(frequency_[index].current()),
                                                q_[index].current(),
                                                gain_[index].current());
        applyDesigned(index, designed, resetStages);
    }

    void applyDesigned(std::size_t index,
                       const filter::DesignedBand& designed,
                       bool resetStages) noexcept {
        designed_[index] = designed;
        for (std::size_t stage = 0; stage < designed.stageCount; ++stage) {
            stages_[index][stage].setCoefficients(designed.stages[stage]);
            if (resetStages) {
                stages_[index][stage].reset();
            }
        }
    }

    void advanceSmoothers() noexcept {
        for (std::size_t i = 0; i < NumBands; ++i) {
            (void)frequency_[i].processSample();
            (void)q_[i].processSample();
            (void)gain_[i].processSample();
            updateBandNoexcept(i, false);
        }
    }

    double sampleRate_ {48000.0};
    double smoothingSeconds_ {0.0};
    int samplesUntilDesign_ {kDesignInterval};
    std::array<Band, NumBands> bands_ {};
    std::array<filter::DesignedBand, NumBands> designed_ {};
    std::array<std::array<Biquad<Sample>, maxStagesPerBand>, NumBands> stages_ {};
    std::array<OnePole<double>, NumBands> frequency_ {};
    std::array<OnePole<double>, NumBands> q_ {};
    std::array<OnePole<double>, NumBands> gain_ {};
};

} // namespace dsp
