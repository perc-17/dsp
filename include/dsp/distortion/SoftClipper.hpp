#pragma once

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <span>

namespace dsp {

/// Cubic soft clipper based on:
/// https://ccrma.stanford.edu/realsimple/faust_strings/Cubic_Nonlinear_Distortion.html
template <std::floating_point Sample = float>
class SoftClipper {
public:
    explicit SoftClipper(Sample drive = Sample {1}) noexcept : drive_(drive) {}

    void setDrive(Sample drive) noexcept { drive_ = drive; }
    [[nodiscard]] Sample drive() const noexcept { return drive_; }

    [[nodiscard]] Sample processSample(Sample sample) const noexcept {
        constexpr Sample limit = Sample {2} / Sample {3};
        sample = sample * drive_;

        if (sample <= Sample {-1}) {
            return -limit;
        }
        if (sample >= Sample {1}) {
            return limit;
        }
        return sample - (sample * sample * sample) / Sample {3};
    }

    void process(std::span<Sample> buffer) const noexcept {
        for (Sample& sample : buffer) {
            sample = processSample(sample);
        }
    }

    void process(std::span<const Sample> in, std::span<Sample> out) const noexcept {
        assert(in.size() == out.size());
        const std::size_t n = std::min(in.size(), out.size());
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = processSample(in[i]);
        }
    }

private:
    Sample drive_ {1};
};

} // namespace dsp
