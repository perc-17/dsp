#include <cmath>
#include <cstddef>
#include <dsp/delay/DelayLine.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

TEST(DelayLine, DefaultStateAndNoexcept) {
    dsp::DelayLine<16> delayFloat;
    dsp::DelayLine<16, double> delayDouble;

    static_assert(dsp::DelayLine<16>::size == 16);
    static_assert(dsp::DelayLine<16>::maxDelay == 15);
    static_assert(dsp::DelayLine<16>::minHermiteDelay == 1.0f);
    static_assert(dsp::DelayLine<16>::maxHermiteDelay == 14.0f);

    static_assert(noexcept(delayFloat.push(1.0f)));
    static_assert(noexcept(delayFloat.read(0)));
    static_assert(noexcept(delayFloat.hermiteRead(1.5f)));
    static_assert(noexcept(delayFloat.reset()));

    static_assert(noexcept(delayDouble.push(1.0)));
    static_assert(noexcept(delayDouble.read(0)));
    static_assert(noexcept(delayDouble.hermiteRead(1.5)));
    static_assert(noexcept(delayDouble.reset()));

    for (std::size_t d = 0; d < delayFloat.size; ++d) {
        EXPECT_FLOAT_EQ(delayFloat.read(d), 0.0f);
    }
    EXPECT_FLOAT_EQ(delayFloat.hermiteRead(1.0f), 0.0f);
    EXPECT_DOUBLE_EQ(delayDouble.hermiteRead(5.25), 0.0);
}

TEST(DelayLine, PushAndIntegerRead) {
    dsp::DelayLine<8, double> delay;

    for (int i = 1; i <= 8; ++i) {
        delay.push(static_cast<double>(i * 10));
    }

    for (std::size_t d = 0; d < delay.size; ++d) {
        const double expected = static_cast<double>((8 - d) * 10);
        EXPECT_DOUBLE_EQ(delay.read(d), expected) << "delay " << d;
    }

    // Out-of-range integer delays clamp to maxDelay (oldest sample in buffer).
    EXPECT_DOUBLE_EQ(delay.read(8), 10.0);
    EXPECT_DOUBLE_EQ(delay.read(100), 10.0);
}

TEST(DelayLine, RingBufferWraparound) {
    constexpr std::size_t kSize = 16;
    dsp::DelayLine<kSize, double> delay;

    constexpr int kTotalSamples = 53; // > 3 * kSize, non-multiple of kSize
    for (int n = 0; n < kTotalSamples; ++n) {
        delay.push(static_cast<double>(n));
    }

    const int latest = kTotalSamples - 1;
    for (std::size_t d = 0; d < kSize; ++d) {
        EXPECT_DOUBLE_EQ(delay.read(d), static_cast<double>(latest - static_cast<int>(d)));
    }

    for (double d : {1.0, 2.25, 7.5, 13.75, 14.0}) {
        EXPECT_NEAR(delay.hermiteRead(d), static_cast<double>(latest) - d, 1e-12) << "delay " << d;
    }
}

TEST(DelayLine, HermiteMatchesExactTapsAtIntegerDelays) {
    constexpr std::size_t kSize = 32;
    dsp::DelayLine<kSize, double> delay;

    for (int n = 0; n < 45; ++n) {
        const double sample =
            std::sin(0.37 * static_cast<double>(n)) + 0.5 * std::cos(1.13 * static_cast<double>(n));
        delay.push(sample);
    }

    for (std::size_t d = 1; d <= kSize - 2; ++d) {
        EXPECT_NEAR(delay.hermiteRead(static_cast<double>(d)), delay.read(d), 1e-12)
            << "delay " << d;
    }
}

TEST(DelayLine, HermiteReconstructsLinearAndQuadraticSignals) {
    constexpr std::size_t kSize = 32;
    dsp::DelayLine<kSize, double> linearDelay;
    dsp::DelayLine<kSize, double> quadDelay;

    constexpr int kSamples = 40;
    for (int n = 0; n < kSamples; ++n) {
        const double t = static_cast<double>(n);
        linearDelay.push(3.5 * t - 2.0);
        quadDelay.push(0.25 * t * t - 1.5 * t + 4.0);
    }

    const double latestT = static_cast<double>(kSamples - 1);
    for (double d : {1.0, 1.25, 3.5, 10.73, 29.5, 30.0}) {
        const double t = latestT - d;
        const double expectedLinear = 3.5 * t - 2.0;
        const double expectedQuad = 0.25 * t * t - 1.5 * t + 4.0;

        EXPECT_NEAR(linearDelay.hermiteRead(d), expectedLinear, 1e-11) << "delay " << d;
        EXPECT_NEAR(quadDelay.hermiteRead(d), expectedQuad, 1e-10) << "delay " << d;
    }
}

TEST(DelayLine, HermiteReconstructsDelayedSineWave) {
    constexpr std::size_t kSize = 64;
    constexpr double kSampleRate = 48000.0;
    constexpr double kFreqHz = 1000.0;
    constexpr double kOmega = 2.0 * std::numbers::pi * kFreqHz / kSampleRate;
    constexpr double kDelay = 12.37;

    dsp::DelayLine<kSize, double> delay;

    double maxHermiteError = 0.0;
    double maxLinearError = 0.0;

    for (int n = 0; n < 256; ++n) {
        delay.push(std::sin(kOmega * static_cast<double>(n)));

        if (n >= 64) {
            const double expected = std::sin(kOmega * (static_cast<double>(n) - kDelay));
            const double hermite = delay.hermiteRead(kDelay);

            const auto intDelay = static_cast<std::size_t>(std::floor(kDelay));
            const double frac = kDelay - static_cast<double>(intDelay);
            const double linear =
                delay.read(intDelay) + frac * (delay.read(intDelay + 1) - delay.read(intDelay));

            maxHermiteError = std::max(maxHermiteError, std::abs(hermite - expected));
            maxLinearError = std::max(maxLinearError, std::abs(linear - expected));
        }
    }

    EXPECT_LT(maxHermiteError, 1e-4);
    EXPECT_LT(maxHermiteError, maxLinearError * 0.1);
}

TEST(DelayLine, HermiteClampsOutOfRangeAndHandlesNonFinite) {
    constexpr std::size_t kSize = 8;
    dsp::DelayLine<kSize, double> delay;

    // Distinct non-linear values so any accidental wraparound into delay 0 is immediately caught.
    const double values[kSize] = {100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 9999.0};
    for (double v : values) {
        delay.push(v);
    }
    // After pushing: read(0) = 9999, read(1) = 700, ..., read(6) = 200, read(7) = 100.

    EXPECT_DOUBLE_EQ(delay.hermiteRead(-10.0), 700.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(0.0), 700.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(0.5), 700.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(1.0), 700.0);

    // Upper bound is Size - 2 == 6.0 (tap value 200.0); must not wrap into 9999.0.
    EXPECT_DOUBLE_EQ(delay.hermiteRead(6.0), 200.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(7.0), 200.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(1000.0), 200.0);

    EXPECT_DOUBLE_EQ(delay.hermiteRead(std::numeric_limits<double>::quiet_NaN()), 0.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(-std::numeric_limits<double>::infinity()), 0.0);
}

TEST(DelayLine, MinimumSizeBufferWorks) {
    dsp::DelayLine<4, double> delay;

    for (int n = 0; n < 11; ++n) {
        delay.push(static_cast<double>(n));
    }
    // Buffer holds: read(0) = 10, read(1) = 9, read(2) = 8, read(3) = 7.

    EXPECT_DOUBLE_EQ(delay.hermiteRead(1.0), 9.0);
    EXPECT_NEAR(delay.hermiteRead(1.5), 8.5, 1e-12);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(2.0), 8.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(3.0), 8.0);
}

TEST(DelayLine, ResetClearsBufferAndWritePosition) {
    dsp::DelayLine<16> delay;

    for (int i = 0; i < 23; ++i) {
        delay.push(static_cast<float>(i + 1));
    }

    delay.reset();

    for (std::size_t d = 0; d < delay.size; ++d) {
        EXPECT_FLOAT_EQ(delay.read(d), 0.0f);
    }
    EXPECT_FLOAT_EQ(delay.hermiteRead(1.0f), 0.0f);
    EXPECT_FLOAT_EQ(delay.hermiteRead(7.5f), 0.0f);

    delay.push(1.0f);
    delay.push(2.0f);
    EXPECT_FLOAT_EQ(delay.read(0), 2.0f);
    EXPECT_FLOAT_EQ(delay.read(1), 1.0f);
    EXPECT_FLOAT_EQ(delay.read(2), 0.0f);
}
