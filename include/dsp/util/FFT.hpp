#pragma once

#include <cassert>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>

namespace dsp {

namespace detail {

template <typename T>
inline void
deinterleave(std::span<const T> in, std::span<T> evenOut, std::span<T> oddOut) noexcept {
    const std::size_t half = in.size() / 2;
    const std::size_t rem = in.size() & 1;

    assert(evenOut.size() >= half + rem);
    assert(oddOut.size() >= half);

    const T* src = in.data();
    T* dstEven = evenOut.data();
    T* dstOdd = oddOut.data();

    for (std::size_t i = 0; i < half; ++i) {
        dstEven[i] = src[2 * i];
        dstOdd[i] = src[2 * i + 1];
    }
    if (rem != 0) {
        dstEven[half] = src[in.size() - 1];
    }
}

} // namespace detail

/// In-place radix-2 Cooley-Tukey forward FFT.
///
/// Transforms buffer in place without allocating. buffer.size() must be 0, 1, or a power of two,
/// and scratch.size() must be at least buffer.size().
///
/// @param buffer Input time-domain samples, overwritten with complex frequency bins.
/// @param scratch Caller-supplied temporary workspace of at least buffer.size() elements.
inline void fft(std::span<std::complex<double>> buffer,
                std::span<std::complex<double>> scratch) noexcept {
    const std::size_t n = buffer.size();
    if (n <= 1) {
        return;
    }

    assert((n & (n - 1)) == 0);
    assert(scratch.size() >= n);

    const std::size_t half = n / 2;
    auto evenOut = scratch.subspan(0, half);
    auto oddOut = scratch.subspan(half, half);

    detail::deinterleave<std::complex<double>>(buffer, evenOut, oddOut);

    fft(evenOut, buffer.subspan(0, half));
    fft(oddOut, buffer.subspan(0, half));

    const double angleStep = -2.0 * std::numbers::pi / static_cast<double>(n);
    for (std::size_t k = 0; k < half; ++k) {
        const std::complex<double> twiddle = std::polar(1.0, angleStep * static_cast<double>(k));
        const auto t = twiddle * oddOut[k];
        buffer[k] = evenOut[k] + t;
        buffer[k + half] = evenOut[k] - t;
    }
}

} // namespace dsp
