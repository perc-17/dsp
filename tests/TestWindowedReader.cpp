#include <array>
#include <cmath>
#include <dsp/delay/SpanDelayLine.hpp>
#include <dsp/delay/WindowedReader.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <vector>

TEST(WindowedReader, DefaultStateAndNoexcept) {
    dsp::WindowedReader<double> reader;
    dsp::SpanDelayLine<double> emptyDelay;

    static_assert(noexcept(reader.setWindowLength(512.0)));
    static_assert(noexcept(reader.setSpeed(2.0)));
    static_assert(noexcept(reader.setBaseDelay(4.0)));
    static_assert(noexcept(reader.setFrozen(true)));
    static_assert(noexcept(reader.reset()));
    static_assert(noexcept(reader.read(emptyDelay)));
    static_assert(noexcept(reader.advance()));
    static_assert(noexcept(reader.processSample(emptyDelay)));
    static_assert(noexcept(reader.processStereo(emptyDelay, emptyDelay)));

    EXPECT_DOUBLE_EQ(reader.windowLength(), dsp::WindowedReader<double>::defaultWindowLength);
    EXPECT_DOUBLE_EQ(reader.speed(), 1.0);
    EXPECT_DOUBLE_EQ(reader.baseDelay(), dsp::WindowedReader<double>::defaultBaseDelay);
    EXPECT_FALSE(reader.frozen());
    EXPECT_DOUBLE_EQ(reader.phase(), 0.0);

    // Unattached delay line safely returns 0.
    EXPECT_DOUBLE_EQ(reader.read(emptyDelay), 0.0);
    EXPECT_DOUBLE_EQ(reader.processSample(emptyDelay), 0.0);

    dsp::WindowedReader<float> custom(512.0, -1.0, 8.0);
    EXPECT_DOUBLE_EQ(custom.windowLength(), 512.0);
    EXPECT_DOUBLE_EQ(custom.speed(), -1.0);
    EXPECT_DOUBLE_EQ(custom.baseDelay(), 8.0);

    dsp::WindowedReader<float> invalid(
        std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), -5.0);
    EXPECT_DOUBLE_EQ(invalid.windowLength(), dsp::WindowedReader<float>::defaultWindowLength);
    EXPECT_DOUBLE_EQ(invalid.speed(), 1.0);
    EXPECT_DOUBLE_EQ(invalid.baseDelay(), dsp::WindowedReader<float>::defaultBaseDelay);
}

TEST(WindowedReader, SettersClampAndIgnoreNonFinite) {
    dsp::WindowedReader<double> reader;

    reader.setWindowLength(128.0);
    EXPECT_DOUBLE_EQ(reader.windowLength(), 128.0);
    reader.setWindowLength(std::numeric_limits<double>::quiet_NaN());
    reader.setWindowLength(std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(reader.windowLength(), 128.0);
    reader.setWindowLength(0.0);
    EXPECT_DOUBLE_EQ(reader.windowLength(), dsp::WindowedReader<double>::minWindowLength);
    reader.setWindowLength(-10.0);
    EXPECT_DOUBLE_EQ(reader.windowLength(), dsp::WindowedReader<double>::minWindowLength);

    reader.setBaseDelay(10.0);
    EXPECT_DOUBLE_EQ(reader.baseDelay(), 10.0);
    reader.setBaseDelay(std::numeric_limits<double>::quiet_NaN());
    EXPECT_DOUBLE_EQ(reader.baseDelay(), 10.0);
    reader.setBaseDelay(0.25);
    EXPECT_DOUBLE_EQ(reader.baseDelay(), dsp::WindowedReader<double>::defaultBaseDelay);

    reader.setSpeed(-2.0);
    EXPECT_DOUBLE_EQ(reader.speed(), -2.0);
    reader.setSpeed(std::numeric_limits<double>::quiet_NaN());
    reader.setSpeed(-std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(reader.speed(), -2.0);

    reader.setFrozen(true);
    EXPECT_TRUE(reader.frozen());
    reader.setFrozen(false);
    EXPECT_FALSE(reader.frozen());
}

TEST(WindowedReader, ConstantDCPreservedAcrossSpeedsAndModes) {
    constexpr double kDC = 0.75;
    std::vector<double> storage(256);
    dsp::SpanDelayLine<double> delay(storage);
    for (std::size_t i = 0; i < storage.size(); ++i) {
        delay.push(kDC);
    }

    for (bool frozen : {false, true}) {
        for (double speed : {-2.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0}) {
            dsp::WindowedReader<double> reader(64.0, speed, 2.0);
            reader.setFrozen(frozen);

            for (int n = 0; n < 200; ++n) {
                if (!frozen) {
                    delay.push(kDC);
                }
                const double out = reader.processSample(delay);
                EXPECT_NEAR(out, kDC, 1e-12)
                    << "frozen=" << frozen << " speed=" << speed << " n=" << n;
                EXPECT_GE(reader.phase(), 0.0);
                EXPECT_LT(reader.phase(), 1.0);
            }
        }
    }
}

TEST(WindowedReader, LiveUnitySpeedReadsAtConstantDelay) {
    std::vector<double> storage(256);
    dsp::SpanDelayLine<double> delay(storage);

    // At phase == 0.0, Tap A has Hann weight 0 and Tap B has weight 1 at baseDelay + 0.5 * window.
    constexpr double kBase = 4.0;
    constexpr double kWindow = 64.0;
    constexpr double kExpectedDelay = kBase + 0.5 * kWindow; // 36.0 samples

    dsp::WindowedReader<double> reader(kWindow, 1.0, kBase);

    for (int n = 0; n < 120; ++n) {
        delay.push(static_cast<double>(n));
        const double out = reader.processSample(delay);
        EXPECT_DOUBLE_EQ(reader.phase(), 0.0);

        if (n >= 64) {
            EXPECT_NEAR(out, static_cast<double>(n) - kExpectedDelay, 1e-11) << "n=" << n;
        }
    }
}

TEST(WindowedReader, LivePitchShiftScalesSineFrequencySmoothly) {
    constexpr double kSampleRate = 48000.0;
    constexpr double kFreqHz = 200.0;
    constexpr double kOmega = 2.0 * std::numbers::pi * kFreqHz / kSampleRate;
    constexpr int kWarmup = 4096;
    constexpr int kMeasure = 4800; // 0.1 s -> 20 cycles at 200 Hz

    auto measureZeroCrossingsAndMaxJump = [&](double speed) {
        std::vector<double> storage(8192);
        dsp::SpanDelayLine<double> delay(storage);
        dsp::WindowedReader<double> reader(2048.0, speed, 2.0);

        int risingCrossings = 0;
        double maxJump = 0.0;
        double prev = 0.0;

        for (int n = 0; n < kWarmup + kMeasure; ++n) {
            delay.push(std::sin(kOmega * static_cast<double>(n)));
            const double out = reader.processSample(delay);

            if (n > kWarmup) {
                if (prev <= 0.0 && out > 0.0) {
                    ++risingCrossings;
                }
                maxJump = std::max(maxJump, std::abs(out - prev));
            }
            prev = out;
        }
        return std::pair {risingCrossings, maxJump};
    };

    const auto [crossUp, jumpUp] = measureZeroCrossingsAndMaxJump(2.0);
    const auto [crossDown, jumpDown] = measureZeroCrossingsAndMaxJump(0.5);

    // 200 Hz * 0.1 s = 20 cycles -> 2.0x gives ~40 cycles, 0.5x gives ~10 cycles.
    EXPECT_NEAR(static_cast<double>(crossUp), 40.0, 2.0);
    EXPECT_NEAR(static_cast<double>(crossDown), 10.0, 2.0);

    // Smooth crossfades prevent large wraparound clicks.
    EXPECT_LT(jumpUp, 0.15);
    EXPECT_LT(jumpDown, 0.08);
}

TEST(WindowedReader, FrozenForwardAndReverseDirection) {
    // Use a sine wave with an exact integer number of cycles per window (4 cycles / 64 samples)
    // so both taps stay phase-aligned across the Hann crossfade.
    constexpr std::size_t kBufferSize = 256;
    constexpr double kWindow = 64.0;
    constexpr double kBase = 4.0;
    constexpr double kOmega = 2.0 * std::numbers::pi * 4.0 / kWindow;

    std::vector<double> storage(kBufferSize);
    dsp::SpanDelayLine<double> delay(storage);
    for (int n = 0; n < static_cast<int>(kBufferSize); ++n) {
        delay.push(std::sin(kOmega * static_cast<double>(n)));
    }

    // Starting at phase 0, Tap B (weight 1) sits at delay = kBase + 0.5 * kWindow = 36.
    constexpr double kStartT = static_cast<double>(kBufferSize - 1) - (kBase + 0.5 * kWindow);

    // Frozen forward (speed = +1.0): reads forward in time (t = kStartT + i).
    {
        dsp::WindowedReader<double> reader(kWindow, 1.0, kBase);
        reader.setFrozen(true);

        for (int i = 0; i < 128; ++i) {
            const double out = reader.processSample(delay);
            const double expected = std::sin(kOmega * (kStartT + static_cast<double>(i)));
            EXPECT_NEAR(out, expected, 1e-3) << "frozen forward i=" << i;
        }
    }

    // Frozen reverse (speed = -1.0): reads backward in time (t = kStartT - i).
    {
        dsp::WindowedReader<double> reader(kWindow, -1.0, kBase);
        reader.setFrozen(true);

        for (int i = 0; i < 128; ++i) {
            const double out = reader.processSample(delay);
            const double expected = std::sin(kOmega * (kStartT - static_cast<double>(i)));
            EXPECT_NEAR(out, expected, 1e-3) << "frozen reverse i=" << i;
        }
    }
}

TEST(WindowedReader, ClampsWindowToSmallDelayBuffer) {
    std::array<float, 16> smallStorage {};
    dsp::SpanDelayLine<float> delay(smallStorage);
    for (std::size_t i = 0; i < smallStorage.size(); ++i) {
        delay.push(1.25f);
    }

    // Requested windowLength (2048) far exceeds buffer size (16).
    dsp::WindowedReader<float> reader(2048.0, 2.0, 2.0);
    for (int n = 0; n < 64; ++n) {
        delay.push(1.25f);
        const float out = reader.processSample(delay);
        EXPECT_NEAR(out, 1.25f, 1e-5f) << "n=" << n;
    }
}

TEST(WindowedReader, ProcessStereoIsPhaseLocked) {
    std::vector<double> storageL(256);
    std::vector<double> storageR(256);
    dsp::SpanDelayLine<double> delayL(storageL);
    dsp::SpanDelayLine<double> delayR(storageR);

    dsp::WindowedReader<double> stereoReader(64.0, 1.5, 2.0);
    dsp::WindowedReader<double> monoL(64.0, 1.5, 2.0);
    dsp::WindowedReader<double> monoR(64.0, 1.5, 2.0);

    for (int n = 0; n < 200; ++n) {
        const double xL = std::sin(0.11 * static_cast<double>(n));
        const double xR = std::cos(0.17 * static_cast<double>(n));
        delayL.push(xL);
        delayR.push(xR);

        const auto [outL, outR] = stereoReader.processStereo(delayL, delayR);
        EXPECT_DOUBLE_EQ(outL, monoL.processSample(delayL)) << "n=" << n;
        EXPECT_DOUBLE_EQ(outR, monoR.processSample(delayR)) << "n=" << n;
        EXPECT_DOUBLE_EQ(stereoReader.phase(), monoL.phase()) << "n=" << n;
    }
}

TEST(WindowedReader, ResetRestoresPhaseAndPreservesConfig) {
    dsp::WindowedReader<double> reader(512.0, -0.5, 12.0);
    reader.setFrozen(true);

    for (int i = 0; i < 10; ++i) {
        reader.advance();
    }
    EXPECT_GT(reader.phase(), 0.0);

    reader.reset();
    EXPECT_DOUBLE_EQ(reader.phase(), 0.0);
    EXPECT_DOUBLE_EQ(reader.windowLength(), 512.0);
    EXPECT_DOUBLE_EQ(reader.speed(), -0.5);
    EXPECT_DOUBLE_EQ(reader.baseDelay(), 12.0);
    EXPECT_TRUE(reader.frozen());
}
