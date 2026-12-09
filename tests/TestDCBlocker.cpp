#include <cmath>
#include <complex>
#include <cstddef>
#include <dsp/filter/DCBlocker.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

TEST(DCBlocker, ProcessingIsNoexcept) {
    dsp::DCBlocker<double> blocker;
    std::vector<double> buf(4);
    static_assert(noexcept(blocker.prepare(48000.0, 20.0)));
    static_assert(noexcept(blocker.setCutoff(20.0)));
    static_assert(noexcept(blocker.reset()));
    static_assert(noexcept(blocker.processSample(1.0)));
    static_assert(noexcept(blocker.process(buf)));
    static_assert(noexcept(blocker.process(buf, buf)));
}

TEST(DCBlocker, StepResponseMatchesExactExponentialDecay) {
    dsp::DCBlocker<double> blocker(48000.0, 20.0);
    const double r = blocker.pole();
    EXPECT_NEAR(r, std::exp(-2.0 * std::numbers::pi * 20.0 / 48000.0), 1e-12);

    for (int n = 0; n < 32; ++n) {
        EXPECT_NEAR(blocker.processSample(1.0), std::pow(r, n), 1e-12) << "sample " << n;
    }

    double last = 0.0;
    for (int n = 32; n < 10000; ++n) {
        last = blocker.processSample(1.0);
    }
    EXPECT_NEAR(last, 0.0, 1e-6);

    dsp::DCBlocker<double> negative(48000.0, 20.0);
    for (int n = 0; n < 10000; ++n) {
        last = negative.processSample(-0.5);
    }
    EXPECT_NEAR(last, 0.0, 1e-6);
}

TEST(DCBlocker, ImpulseResponseMatchesDifferenceEquation) {
    dsp::DCBlocker<double> blocker(48000.0, 20.0);
    const double r = blocker.pole();
    EXPECT_NEAR(blocker.processSample(1.0), 1.0, 1e-12);

    for (int n = 1; n < 32; ++n) {
        const double expected = std::pow(r, n - 1) * (r - 1.0);
        EXPECT_NEAR(blocker.processSample(0.0), expected, 1e-12) << "sample " << n;
    }
}

TEST(DCBlocker, PrepareAdjustsPoleForSampleRateAndCutoff) {
    dsp::DCBlocker<double> blocker;
    blocker.prepare(96000.0, 20.0);
    EXPECT_DOUBLE_EQ(blocker.sampleRate(), 96000.0);
    EXPECT_DOUBLE_EQ(blocker.cutoff(), 20.0);
    EXPECT_NEAR(blocker.pole(), std::exp(-2.0 * std::numbers::pi * 20.0 / 96000.0), 1e-12);

    blocker.setCutoff(40.0);
    EXPECT_NEAR(blocker.pole(), std::exp(-2.0 * std::numbers::pi * 40.0 / 96000.0), 1e-12);

    // Invalid inputs stay stable (0 < pole < 1).
    blocker.prepare(-100.0, -5.0);
    EXPECT_GT(blocker.pole(), 0.0);
    EXPECT_LT(blocker.pole(), 1.0);
}

TEST(DCBlocker, RemovesDcOffsetWhilePreservingAcSignal) {
    constexpr double kSampleRate = 48000.0;
    constexpr double kFrequency = 1000.0;
    constexpr double kDcOffset = 0.5;
    const double omega = 2.0 * std::numbers::pi * kFrequency / kSampleRate;

    dsp::DCBlocker<double> blocker(kSampleRate, 20.0);
    const double r = blocker.pole();
    const int period = static_cast<int>(std::lround(kSampleRate / kFrequency));
    const int warmup = 10000;
    const int measured = period * 40;

    for (int n = 0; n < warmup; ++n) {
        (void)blocker.processSample(kDcOffset + std::sin(omega * n));
    }

    double sum = 0.0;
    double sum_sin = 0.0;
    double sum_cos = 0.0;
    for (int i = 0; i < measured; ++i) {
        const int n = warmup + i;
        const double y = blocker.processSample(kDcOffset + std::sin(omega * n));
        sum += y;
        sum_sin += y * std::sin(omega * n);
        sum_cos += y * std::cos(omega * n);
    }

    const double mean = sum / static_cast<double>(measured);
    const double gain = 2.0 * std::hypot(sum_sin, sum_cos) / static_cast<double>(measured);

    const std::complex<double> z_inv = std::polar(1.0, -omega);
    const double expected_gain = std::abs(1.0 - z_inv) / std::abs(1.0 - r * z_inv);

    EXPECT_NEAR(mean, 0.0, 1e-5);
    EXPECT_NEAR(gain, expected_gain, 1e-4);
}

TEST(DCBlocker, ResetClearsDelayState) {
    dsp::DCBlocker<double> blocker;
    for (int i = 0; i < 64; ++i) {
        (void)blocker.processSample(1.0);
    }
    blocker.reset();

    EXPECT_NEAR(blocker.processSample(0.0), 0.0, 1e-12);

    dsp::DCBlocker<double> fresh;
    const double samples[] = {0.7, -0.3, 0.25, 0.0, -0.9};
    for (const double s : samples) {
        EXPECT_NEAR(blocker.processSample(s), fresh.processSample(s), 1e-12);
    }
}

TEST(DCBlocker, NonFiniteResetsAndSubnormalFlushes) {
    dsp::DCBlocker<double> blocker;
    (void)blocker.processSample(1.0);
    EXPECT_DOUBLE_EQ(blocker.processSample(std::numeric_limits<double>::quiet_NaN()), 0.0);
    EXPECT_DOUBLE_EQ(blocker.processSample(0.0), 0.0);

    const double subnormal = std::numeric_limits<double>::min() * 0.5;
    EXPECT_DOUBLE_EQ(blocker.processSample(subnormal), 0.0);
}

TEST(DCBlocker, BlockProcessInPlaceAndSplitBlocks) {
    constexpr std::size_t kTotal = 512;
    constexpr std::size_t kSplit = 192;

    std::vector<double> input(kTotal);
    for (std::size_t i = 0; i < kTotal; ++i) {
        input[i] = 0.3 + std::sin(0.05 * static_cast<double>(i));
    }

    std::vector<double> sample_by_sample(kTotal);
    dsp::DCBlocker<double> scalar;
    for (std::size_t i = 0; i < kTotal; ++i) {
        sample_by_sample[i] = scalar.processSample(input[i]);
    }

    std::vector<double> whole(kTotal);
    dsp::DCBlocker<double> block;
    block.process(input, whole);

    std::vector<double> inplace_buf = input;
    dsp::DCBlocker<double> inplace;
    inplace.process(inplace_buf, inplace_buf);

    std::vector<double> single_span = input;
    dsp::DCBlocker<double> inplace_single;
    inplace_single.process(single_span);

    std::vector<double> split(kTotal);
    dsp::DCBlocker<double> chunked;
    chunked.process(std::span<const double>(input).first(kSplit),
                    std::span<double>(split).first(kSplit));
    chunked.process(std::span<const double>(input).subspan(kSplit),
                    std::span<double>(split).subspan(kSplit));

    for (std::size_t i = 0; i < kTotal; ++i) {
        EXPECT_NEAR(whole[i], sample_by_sample[i], 1e-12) << "whole sample " << i;
        EXPECT_NEAR(inplace_buf[i], sample_by_sample[i], 1e-12) << "inplace sample " << i;
        EXPECT_NEAR(single_span[i], sample_by_sample[i], 1e-12) << "single-span sample " << i;
        EXPECT_NEAR(split[i], sample_by_sample[i], 1e-12) << "split sample " << i;
    }

    std::vector<double> empty;
    block.process(empty, empty);
}

TEST(DCBlocker, DefaultFloatSpecializationRemovesDc) {
    dsp::DCBlocker<> blocker;
    float last = 1.0f;
    for (int i = 0; i < 10000; ++i) {
        last = blocker.processSample(1.0f);
    }
    EXPECT_NEAR(last, 0.0f, 1e-4f);
}
