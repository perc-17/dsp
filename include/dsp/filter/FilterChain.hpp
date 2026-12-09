#pragma once

#include "dsp/filter/Biquad.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace dsp {

/// Series cascade of dynamically added biquad stages.
///
/// Adding stages may allocate; processSample(), process(), and reset() never allocate or throw.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class FilterChain {
public:
    /// Appends a single biquad stage to the end of the chain.
    void add(Biquad<Sample> stage) { stages_.push_back(std::move(stage)); }

    /// Appends all stages from another FilterChain in order.
    void add(FilterChain other) {
        stages_.reserve(stages_.size() + other.stages_.size());
        for (auto& stage : other.stages_) {
            stages_.push_back(std::move(stage));
        }
    }

    /// Removes all stages from the chain.
    void clear() noexcept { stages_.clear(); }

    /// Returns the number of stages in the chain.
    [[nodiscard]] std::size_t size() const noexcept { return stages_.size(); }

    /// Returns true if the chain contains no stages.
    [[nodiscard]] bool empty() const noexcept { return stages_.empty(); }

    /// Clears the delay state of every stage. Coefficients stay unchanged.
    void reset() noexcept {
        for (Biquad<Sample>& stage : stages_) {
            stage.reset();
        }
    }

    /// Replaces the coefficients of the stage at index without clearing its delay state.
    /// @throws std::out_of_range index is out of range.
    void setCoefficients(std::size_t index, std::array<Sample, 3> b, std::array<Sample, 3> a) {
        stages_.at(index).setCoefficients(b, a);
    }

    /// Replaces the coefficients of the stage at index from BiquadCoefficients.
    /// @throws std::out_of_range index is out of range.
    void setCoefficients(std::size_t index, const BiquadCoefficients& coeffs) {
        stages_.at(index).setCoefficients(coeffs);
    }

    /// Filters one sample through all stages in series.
    [[nodiscard]] Sample processSample(Sample sample) noexcept {
        Sample processed = sample;
        for (auto& stage : stages_) {
            processed = stage.processSample(processed);
        }
        return processed;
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
    std::vector<Biquad<Sample>> stages_;
};

} // namespace dsp
