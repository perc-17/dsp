#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>

namespace dsp {

/// Fixed-size, power-of-two ring-buffer delay line with 4-point Hermite interpolation.
///
/// Delay offsets are measured relative to the most recently pushed sample: after push(x),
/// delay 0 refers to x, delay 1 to the previous sample, and so on. Real-time safe: never
/// allocates or throws.
///
/// @tparam Size Ring-buffer length in samples; must be a power of two >= 4.
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::size_t Size, std::floating_point Sample = float>
class DelayLine {
    static_assert(Size >= 4 && (Size & (Size - 1)) == 0, "Size must be a power of two >= 4");

public:
    /// Total ring-buffer length in samples.
    static constexpr std::size_t size = Size;
    /// Maximum integer delay offset for read().
    static constexpr std::size_t maxDelay = Size - 1;
    /// Minimum fractional delay offset for 4-point hermiteRead().
    static constexpr Sample minHermiteDelay = Sample {1};
    /// Maximum fractional delay offset for 4-point hermiteRead().
    static constexpr Sample maxHermiteDelay = static_cast<Sample>(Size - 2);

    /// Constructs a zero-initialized delay line.
    DelayLine() noexcept = default;

    /// Writes one sample into the delay line and advances the write position.
    void push(Sample sample) noexcept {
        buffer_[writePos_] = sample;
        writePos_ = (writePos_ + 1) & mask_;
    }

    /// Reads the sample delayed by an integer number of samples.
    ///
    /// delaySamples == 0 returns the most recently pushed sample. Values above maxDelay
    /// are clamped to maxDelay.
    [[nodiscard]] Sample read(std::size_t delaySamples) const noexcept {
        const std::size_t clamped = std::min(delaySamples, maxDelay);
        return buffer_[(writePos_ - 1 - clamped) & mask_];
    }

    /// Reads a fractionally delayed sample using 4-point, 3rd-order Hermite interpolation.
    ///
    /// delaySamples is clamped to [minHermiteDelay, maxHermiteDelay]. Non-finite inputs
    /// return 0.
    [[nodiscard]] Sample hermiteRead(Sample delaySamples) const noexcept {
        if (!std::isfinite(delaySamples)) {
            return Sample {0};
        }

        const Sample clamped = std::clamp(delaySamples, minHermiteDelay, maxHermiteDelay);
        std::size_t intDelay = static_cast<std::size_t>(std::floor(clamped));
        if (intDelay > Size - 3) {
            intDelay = Size - 3;
        }
        const Sample frac =
            std::clamp(clamped - static_cast<Sample>(intDelay), Sample {0}, Sample {1});

        const Sample xm1 = buffer_[(writePos_ - intDelay) & mask_];
        const Sample x0 = buffer_[(writePos_ - 1 - intDelay) & mask_];
        const Sample x1 = buffer_[(writePos_ - 2 - intDelay) & mask_];
        const Sample x2 = buffer_[(writePos_ - 3 - intDelay) & mask_];

        const Sample c0 = x0;
        const Sample c1 = Sample {0.5} * (x1 - xm1);
        const Sample c2 = xm1 - Sample {2.5} * x0 + Sample {2.0} * x1 - Sample {0.5} * x2;
        const Sample c3 = Sample {0.5} * (x2 - xm1) + Sample {1.5} * (x0 - x1);

        return ((c3 * frac + c2) * frac + c1) * frac + c0;
    }

    /// Clears all buffered samples to 0 and resets the write position.
    void reset() noexcept {
        buffer_.fill(Sample {0});
        writePos_ = 0;
    }

private:
    static constexpr std::size_t mask_ = Size - 1;

    std::array<Sample, Size> buffer_ {};
    std::size_t writePos_ {0};
};

} // namespace dsp
