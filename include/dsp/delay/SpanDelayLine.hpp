#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>

namespace dsp {

/// Non-owning ring-buffer delay line backed by an external std::span<Sample>.
///
/// Designed for caller-managed storage such as embedded SDRAM buffers while keeping the same
/// interface and 4-point Hermite interpolation as DelayLine. Supports any buffer length >= 4
/// (not restricted to powers of two). Real-time safe: never allocates or throws.
///
/// Delay offsets are measured relative to the most recently pushed sample: after push(x),
/// delay 0 refers to x, delay 1 to the previous sample, and so on.
///
/// @tparam Sample Floating-point sample type, defaulting to float.
template <std::floating_point Sample = float>
class SpanDelayLine {
public:
    /// Minimum valid buffer length in samples (required for 4-point Hermite interpolation).
    static constexpr std::size_t minSize = 4;
    /// Minimum fractional delay offset for 4-point hermiteRead().
    static constexpr Sample minHermiteDelay = Sample {1};

    /// Constructs an unattached (empty) delay line. Call setBuffer() before processing.
    SpanDelayLine() noexcept = default;

    /// Constructs a delay line backed by buffer and zeroes its contents.
    ///
    /// buffer.size() must be >= minSize (4). Debug builds assert that; release builds leave the
    /// delay line empty (safe no-op) if the buffer is too small.
    explicit SpanDelayLine(std::span<Sample> buffer) noexcept { setBuffer(buffer); }

    /// Attaches an external backing buffer and resets its contents and write position to 0.
    ///
    /// buffer.size() must be >= minSize (4). Debug builds assert that; release builds leave the
    /// delay line empty (safe no-op) if the buffer is too small.
    void setBuffer(std::span<Sample> buffer) noexcept {
        assert(buffer.size() >= minSize);
        if (buffer.size() < minSize) {
            buffer_ = {};
            writePos_ = 0;
            return;
        }
        buffer_ = buffer;
        reset();
    }

    /// Writes one sample into the delay line and advances the write position.
    void push(Sample sample) noexcept {
        if (buffer_.empty()) {
            return;
        }
        buffer_[writePos_] = sample;
        if (++writePos_ >= buffer_.size()) {
            writePos_ = 0;
        }
    }

    /// Reads the sample delayed by an integer number of samples.
    ///
    /// delaySamples == 0 returns the most recently pushed sample. Values above maxDelay()
    /// are clamped to maxDelay(). Returns 0 if no buffer is attached.
    [[nodiscard]] Sample read(std::size_t delaySamples) const noexcept {
        if (buffer_.empty()) {
            return Sample {0};
        }
        const std::size_t clamped = std::min(delaySamples, maxDelay());
        return buffer_[indexBack(clamped + 1)];
    }

    /// Reads a fractionally delayed sample using 4-point, 3rd-order Hermite interpolation.
    ///
    /// delaySamples is clamped to [minHermiteDelay, maxHermiteDelay()]. Non-finite inputs or an
    /// unattached buffer return 0.
    [[nodiscard]] Sample hermiteRead(Sample delaySamples) const noexcept {
        if (buffer_.size() < minSize || !std::isfinite(delaySamples)) {
            return Sample {0};
        }

        const Sample clamped = std::clamp(delaySamples, minHermiteDelay, maxHermiteDelay());
        std::size_t intDelay = static_cast<std::size_t>(std::floor(clamped));
        if (intDelay > buffer_.size() - 3) {
            intDelay = buffer_.size() - 3;
        }
        const Sample frac =
            std::clamp(clamped - static_cast<Sample>(intDelay), Sample {0}, Sample {1});

        const Sample xm1 = buffer_[indexBack(intDelay)];
        const Sample x0 = buffer_[indexBack(intDelay + 1)];
        const Sample x1 = buffer_[indexBack(intDelay + 2)];
        const Sample x2 = buffer_[indexBack(intDelay + 3)];

        const Sample c0 = x0;
        const Sample c1 = Sample {0.5} * (x1 - xm1);
        const Sample c2 = xm1 - Sample {2.5} * x0 + Sample {2.0} * x1 - Sample {0.5} * x2;
        const Sample c3 = Sample {0.5} * (x2 - xm1) + Sample {1.5} * (x0 - x1);

        return ((c3 * frac + c2) * frac + c1) * frac + c0;
    }

    /// Clears all buffered samples to 0 and resets the write position.
    void reset() noexcept {
        std::fill(buffer_.begin(), buffer_.end(), Sample {0});
        writePos_ = 0;
    }

    /// Returns the backing buffer length in samples (0 if unattached).
    [[nodiscard]] std::size_t size() const noexcept { return buffer_.size(); }

    /// Returns true if no valid backing buffer is attached.
    [[nodiscard]] bool empty() const noexcept { return buffer_.empty(); }

    /// Returns the maximum integer delay offset for read().
    [[nodiscard]] std::size_t maxDelay() const noexcept {
        return buffer_.empty() ? 0 : buffer_.size() - 1;
    }

    /// Returns the maximum fractional delay offset for 4-point hermiteRead().
    [[nodiscard]] Sample maxHermiteDelay() const noexcept {
        return (buffer_.size() >= minSize) ? static_cast<Sample>(buffer_.size() - 2) : Sample {0};
    }

private:
    /// Returns (writePos_ - backOffset) wrapped into [0, buffer_.size()), for backOffset in
    /// [1, buffer_.size()], without division or unsigned underflow.
    [[nodiscard]] std::size_t indexBack(std::size_t backOffset) const noexcept {
        return (writePos_ >= backOffset) ? (writePos_ - backOffset)
                                         : (buffer_.size() - (backOffset - writePos_));
    }

    std::span<Sample> buffer_ {};
    std::size_t writePos_ {0};
};

} // namespace dsp
