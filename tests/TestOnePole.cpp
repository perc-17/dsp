#include <cmath>
#include <dsp/util/OnePole.hpp>
#include <gtest/gtest.h>
#include <limits>

TEST(OnePole, DefaultStateSnapsImmediately) {
    dsp::OnePole<double> pole;
    static_assert(noexcept(pole.setTime(0.05, 48000.0)));
    static_assert(noexcept(pole.processSample()));
    static_assert(noexcept(pole.reset()));

    EXPECT_EQ(pole.current(), 0.0);
    EXPECT_EQ(pole.target(), 0.0);
    EXPECT_EQ(pole.coeff(), 1.0);

    pole.setTarget(5.0);
    EXPECT_NEAR(pole.processSample(), 5.0, 1e-12);
    EXPECT_NEAR(pole.current(), 5.0, 1e-12);
    EXPECT_NEAR(pole.processSample(), 5.0, 1e-12);
}

TEST(OnePole, ZeroCoeffHoldsCurrent) {
    dsp::OnePole<double> pole(2.5);
    pole.setTarget(10.0);
    pole.setCoeff(0.0);

    for (int i = 0; i < 16; ++i) {
        EXPECT_NEAR(pole.processSample(), 2.5, 1e-12);
    }
}

TEST(OnePole, NonPositiveTimeOrSampleRateSnaps) {
    const struct {
        double seconds;
        double sample_rate;
        int step_samples;
    } cases[] = {
        {0.0, 48000.0, 1},
        {-0.05, 48000.0, 1},
        {0.05, 0.0, 1},
        {0.05, -48000.0, 1},
        {0.05, 48000.0, 0},
    };

    for (const auto& c : cases) {
        dsp::OnePole<double> pole;
        pole.setCoeff(0.1);
        pole.setTime(c.seconds, c.sample_rate, c.step_samples);
        EXPECT_EQ(pole.coeff(), 1.0);

        pole.setTarget(3.0);
        EXPECT_NEAR(pole.processSample(), 3.0, 1e-12);
    }
}

TEST(OnePole, TimeConstantReachesOneMinusInvE) {
    constexpr double kSampleRate = 48000.0;
    constexpr double kSeconds = 0.05;
    constexpr int kSteps = 2400; // 0.05 * 48000

    dsp::OnePole<double> rising;
    rising.setTime(kSeconds, kSampleRate);
    rising.setTarget(1.0);
    for (int i = 0; i < kSteps; ++i) {
        (void)rising.processSample();
    }
    EXPECT_NEAR(rising.current(), 1.0 - std::exp(-1.0), 1e-12);

    dsp::OnePole<double> falling(1.0);
    falling.setTarget(0.0);
    falling.setTime(kSeconds, kSampleRate);
    for (int i = 0; i < kSteps; ++i) {
        (void)falling.processSample();
    }
    EXPECT_NEAR(falling.current(), std::exp(-1.0), 1e-12);
}

TEST(OnePole, StepSamplesMatchesPerSampleGlide) {
    constexpr double kSampleRate = 48000.0;
    constexpr double kSeconds = 0.02;
    constexpr int kBlockSize = 32;
    constexpr int kBlocks = 50;

    dsp::OnePole<double> per_sample;
    per_sample.setTime(kSeconds, kSampleRate, 1);
    per_sample.setTarget(1.0);

    dsp::OnePole<double> control_rate;
    control_rate.setTime(kSeconds, kSampleRate, kBlockSize);
    control_rate.setTarget(1.0);

    for (int b = 0; b < kBlocks; ++b) {
        for (int s = 0; s < kBlockSize; ++s) {
            (void)per_sample.processSample();
        }
        (void)control_rate.processSample();
        EXPECT_NEAR(control_rate.current(), per_sample.current(), 1e-12) << "block " << b;
    }
}

TEST(OnePole, MonotonicConvergenceAndTargetChangeMidGlide) {
    dsp::OnePole<double> pole;
    pole.setTime(0.01, 48000.0);
    pole.setTarget(1.0);

    double prev = pole.current();
    for (int i = 0; i < 200; ++i) {
        const double value = pole.processSample();
        EXPECT_GT(value, prev);
        EXPECT_LT(value, 1.0);
        prev = value;
    }

    const double turnaround = pole.current();
    pole.setTarget(-1.0);
    const double first_down = pole.processSample();
    EXPECT_LT(first_down, turnaround);
    EXPECT_GT(first_down, -1.0);
}

TEST(OnePole, SnapResetAndDenormalFlush) {
    dsp::OnePole<> pole;
    pole.setTime(0.1, 48000.0);
    pole.snap(0.5f);
    EXPECT_FLOAT_EQ(pole.current(), 0.5f);
    EXPECT_FLOAT_EQ(pole.target(), 0.5f);

    pole.reset();
    EXPECT_FLOAT_EQ(pole.current(), 0.0f);
    EXPECT_FLOAT_EQ(pole.target(), 0.0f);

    pole.snap(std::numeric_limits<float>::min() * 0.25f);
    pole.setTarget(0.0f);
    EXPECT_FLOAT_EQ(pole.processSample(), 0.0f);
}
