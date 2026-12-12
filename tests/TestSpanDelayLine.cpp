#include <array>
#include <cmath>
#include <cstddef>
#include <dsp/delay/DelayLine.hpp>
#include <dsp/delay/SpanDelayLine.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <vector>

TEST(SpanDelayLine, UnattachedDefaultStateAndNoexcept) {
    dsp::SpanDelayLine<float> delayFloat;
    dsp::SpanDelayLine<double> delayDouble;
    std::array<float, 16> storage {};

    static_assert(noexcept(delayFloat.setBuffer(storage)));
    static_assert(noexcept(delayFloat.push(1.0f)));
    static_assert(noexcept(delayFloat.read(0)));
    static_assert(noexcept(delayFloat.hermiteRead(1.5f)));
    static_assert(noexcept(delayFloat.reset()));
    static_assert(noexcept(delayFloat.size()));
    static_assert(noexcept(delayFloat.empty()));
    static_assert(noexcept(delayFloat.maxDelay()));
    static_assert(noexcept(delayFloat.maxHermiteDelay()));

    EXPECT_TRUE(delayFloat.empty());
    EXPECT_EQ(delayFloat.size(), 0u);
    EXPECT_EQ(delayFloat.maxDelay(), 0u);
    EXPECT_FLOAT_EQ(delayFloat.maxHermiteDelay(), 0.0f);

    // Safe no-ops when unattached.
    delayFloat.push(42.0f);
    delayFloat.reset();
    EXPECT_FLOAT_EQ(delayFloat.read(0), 0.0f);
    EXPECT_FLOAT_EQ(delayFloat.hermiteRead(1.5f), 0.0f);
    EXPECT_DOUBLE_EQ(delayDouble.read(0), 0.0);
    EXPECT_DOUBLE_EQ(delayDouble.hermiteRead(1.5), 0.0);
}

TEST(SpanDelayLine, SetBufferZeroesUninitializedStorage) {
    std::array<float, 16> sdramGarbage;
    sdramGarbage.fill(999.0f);

    dsp::SpanDelayLine<float> delay(sdramGarbage);
    EXPECT_FALSE(delay.empty());
    EXPECT_EQ(delay.size(), 16u);
    EXPECT_EQ(delay.maxDelay(), 15u);
    EXPECT_FLOAT_EQ(delay.maxHermiteDelay(), 14.0f);

    for (std::size_t d = 0; d < delay.size(); ++d) {
        EXPECT_FLOAT_EQ(delay.read(d), 0.0f);
        EXPECT_FLOAT_EQ(sdramGarbage[d], 0.0f);
    }
    EXPECT_FLOAT_EQ(delay.hermiteRead(3.5f), 0.0f);
}

TEST(SpanDelayLine, NonPowerOfTwoBufferWraparoundAndHermite) {
    constexpr std::size_t kSize = 13; // Non-power-of-two length
    std::array<double, kSize> storage {};
    dsp::SpanDelayLine<double> delay(storage);

    constexpr int kTotalSamples = 50;
    for (int n = 0; n < kTotalSamples; ++n) {
        delay.push(static_cast<double>(n));
    }

    const int latest = kTotalSamples - 1;
    for (std::size_t d = 0; d < kSize; ++d) {
        EXPECT_DOUBLE_EQ(delay.read(d), static_cast<double>(latest - static_cast<int>(d)))
            << "delay " << d;
    }

    // Out-of-range integer delays clamp to maxDelay().
    EXPECT_DOUBLE_EQ(delay.read(kSize), static_cast<double>(latest - static_cast<int>(kSize - 1)));
    EXPECT_DOUBLE_EQ(delay.read(500), static_cast<double>(latest - static_cast<int>(kSize - 1)));

    for (double d : {1.0, 1.75, 5.25, 10.5, 11.0}) {
        EXPECT_NEAR(delay.hermiteRead(d), static_cast<double>(latest) - d, 1e-12) << "delay " << d;
    }
}

TEST(SpanDelayLine, MatchesFixedDelayLineBitForBit) {
    constexpr std::size_t kSize = 32;
    std::array<double, kSize> storage {};

    dsp::DelayLine<kSize, double> fixedDelay;
    dsp::SpanDelayLine<double> spanDelay(storage);

    for (int n = 0; n < 100; ++n) {
        const double x =
            std::sin(0.29 * static_cast<double>(n)) + 0.4 * std::cos(0.83 * static_cast<double>(n));
        fixedDelay.push(x);
        spanDelay.push(x);

        if (n >= 32) {
            for (double d : {1.0, 2.37, 15.8, 29.5, 30.0}) {
                EXPECT_DOUBLE_EQ(spanDelay.hermiteRead(d), fixedDelay.hermiteRead(d))
                    << "n=" << n << " d=" << d;
            }
            for (std::size_t d : {0u, 1u, 17u, 31u}) {
                EXPECT_DOUBLE_EQ(spanDelay.read(d), fixedDelay.read(d)) << "n=" << n << " d=" << d;
            }
        }
    }
}

TEST(SpanDelayLine, HermiteReconstructsDelayedSineWave) {
    constexpr std::size_t kSize = 50; // Non-power-of-two
    constexpr double kSampleRate = 48000.0;
    constexpr double kFreqHz = 1000.0;
    constexpr double kOmega = 2.0 * std::numbers::pi * kFreqHz / kSampleRate;
    constexpr double kDelay = 12.37;

    std::vector<double> storage(kSize);
    dsp::SpanDelayLine<double> delay(storage);

    double maxHermiteError = 0.0;
    for (int n = 0; n < 256; ++n) {
        delay.push(std::sin(kOmega * static_cast<double>(n)));
        if (n >= static_cast<int>(kSize)) {
            const double expected = std::sin(kOmega * (static_cast<double>(n) - kDelay));
            maxHermiteError =
                std::max(maxHermiteError, std::abs(delay.hermiteRead(kDelay) - expected));
        }
    }

    EXPECT_LT(maxHermiteError, 1e-4);
}

TEST(SpanDelayLine, HermiteClampsOutOfRangeAndHandlesNonFinite) {
    constexpr std::size_t kSize = 8;
    std::array<double, kSize> storage {};
    dsp::SpanDelayLine<double> delay(storage);

    const double values[kSize] = {100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 9999.0};
    for (double v : values) {
        delay.push(v);
    }

    EXPECT_DOUBLE_EQ(delay.hermiteRead(-10.0), 700.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(0.0), 700.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(1.0), 700.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(6.0), 200.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(7.0), 200.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(1000.0), 200.0);

    EXPECT_DOUBLE_EQ(delay.hermiteRead(std::numeric_limits<double>::quiet_NaN()), 0.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(-std::numeric_limits<double>::infinity()), 0.0);
}

TEST(SpanDelayLine, MinimumSizeAndRebindBuffer) {
    std::array<double, 4> smallStorage {};
    dsp::SpanDelayLine<double> delay(smallStorage);

    for (int n = 0; n < 11; ++n) {
        delay.push(static_cast<double>(n));
    }
    EXPECT_DOUBLE_EQ(delay.hermiteRead(1.0), 9.0);
    EXPECT_NEAR(delay.hermiteRead(1.5), 8.5, 1e-12);
    EXPECT_DOUBLE_EQ(delay.hermiteRead(2.0), 8.0);

    // Rebinding to a larger buffer resets state and updates size/limits.
    std::array<double, 10> largerStorage;
    largerStorage.fill(77.0);
    delay.setBuffer(largerStorage);

    EXPECT_EQ(delay.size(), 10u);
    EXPECT_EQ(delay.maxDelay(), 9u);
    EXPECT_DOUBLE_EQ(delay.maxHermiteDelay(), 8.0);
    EXPECT_DOUBLE_EQ(delay.read(0), 0.0);

    delay.push(3.0);
    delay.push(5.0);
    EXPECT_DOUBLE_EQ(delay.read(0), 5.0);
    EXPECT_DOUBLE_EQ(delay.read(1), 3.0);
    EXPECT_DOUBLE_EQ(delay.read(2), 0.0);
}
