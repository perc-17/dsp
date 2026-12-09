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
template <std::floating_point Sample = float>
class FilterChain {
public:
    void add(Biquad<Sample> stage) { stages_.push_back(std::move(stage)); }

    void add(FilterChain other) {
        stages_.reserve(stages_.size() + other.stages_.size());
        for (auto& stage : other.stages_) {
            stages_.push_back(std::move(stage));
        }
    }

    void clear() noexcept { stages_.clear(); }

    [[nodiscard]] std::size_t size() const noexcept { return stages_.size(); }
    [[nodiscard]] bool empty() const noexcept { return stages_.empty(); }

    void reset() noexcept {
        for (Biquad<Sample>& stage : stages_) {
            stage.reset();
        }
    }

    void setCoefficients(std::size_t index, std::array<Sample, 3> b, std::array<Sample, 3> a) {
        stages_.at(index).setCoefficients(b, a);
    }

    void setCoefficients(std::size_t index, const BiquadCoefficients& coeffs) {
        stages_.at(index).setCoefficients(coeffs);
    }

    [[nodiscard]] Sample processSample(Sample sample) noexcept {
        Sample processed = sample;
        for (auto& stage : stages_) {
            processed = stage.processSample(processed);
        }
        return processed;
    }

    void process(std::span<Sample> buffer) noexcept {
        for (Sample& sample : buffer) {
            sample = processSample(sample);
        }
    }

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
