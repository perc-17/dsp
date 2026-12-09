#include <cmath>
#include <cstddef>
#include <dsp/distortion/SoftClipper.hpp>
#include <gtest/gtest.h>
#include <vector>

TEST(SoftClipper, DefaultConstructorUsesUnityDrive) {
    dsp::SoftClipper<> clipper;
    EXPECT_FLOAT_EQ(clipper.drive(), 1.0f);
    EXPECT_NEAR(clipper.processSample(0.5f), 0.5f - (0.125f / 3.0f), 1e-6f);

    std::vector<float> buf(4);
    static_assert(noexcept(clipper.setDrive(2.0f)));
    static_assert(noexcept(clipper.processSample(0.5f)));
    static_assert(noexcept(clipper.process(buf)));
    static_assert(noexcept(clipper.process(buf, buf)));
}

TEST(SoftClipper, ZeroInputReturnsZero) {
    const double drives[] = {0.0, 0.5, 1.0, 2.5, 10.0};
    for (const double drive : drives) {
        dsp::SoftClipper<double> clipper(drive);
        EXPECT_DOUBLE_EQ(clipper.processSample(0.0), 0.0);
    }
}

TEST(SoftClipper, CubicCurveInsideLinearRegion) {
    dsp::SoftClipper<double> clipper(1.0);
    const double inputs[] = {-0.99, -0.75, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 0.75, 0.99};

    for (const double x : inputs) {
        const double expected = x - (x * x * x) / 3.0;
        EXPECT_NEAR(clipper.processSample(x), expected, 1e-12) << "x = " << x;
    }
}

TEST(SoftClipper, SaturatesAtPlusMinusTwoThirds) {
    constexpr double kLimit = 2.0 / 3.0;
    dsp::SoftClipper<double> clipper(1.0);

    EXPECT_NEAR(clipper.processSample(1.0), kLimit, 1e-12);
    EXPECT_NEAR(clipper.processSample(1.5), kLimit, 1e-12);
    EXPECT_NEAR(clipper.processSample(100.0), kLimit, 1e-12);

    EXPECT_NEAR(clipper.processSample(-1.0), -kLimit, 1e-12);
    EXPECT_NEAR(clipper.processSample(-1.5), -kLimit, 1e-12);
    EXPECT_NEAR(clipper.processSample(-100.0), -kLimit, 1e-12);

    // Continuity at the +-1 boundary.
    const double just_below = clipper.processSample(1.0 - 1e-6);
    EXPECT_NEAR(just_below, kLimit, 1e-11);
}

TEST(SoftClipper, OddSymmetryAndMonotonicity) {
    dsp::SoftClipper<double> clipper(1.5);

    double prev = clipper.processSample(-3.0);
    for (int i = -299; i <= 300; ++i) {
        const double x = static_cast<double>(i) * 0.01;
        const double y = clipper.processSample(x);
        EXPECT_GE(y, prev - 1e-15) << "monotonicity at x = " << x;
        EXPECT_NEAR(clipper.processSample(-x), -y, 1e-12) << "odd symmetry at x = " << x;
        prev = y;
    }
}

TEST(SoftClipper, DriveScalingAndSetDrive) {
    constexpr double kLimit = 2.0 / 3.0;
    dsp::SoftClipper<double> clipper(2.0);

    EXPECT_NEAR(clipper.processSample(0.5), kLimit, 1e-12);
    EXPECT_NEAR(clipper.processSample(-0.5), -kLimit, 1e-12);
    EXPECT_NEAR(clipper.processSample(0.25), 0.5 - (0.125 / 3.0), 1e-12);

    clipper.setDrive(0.0);
    EXPECT_DOUBLE_EQ(clipper.drive(), 0.0);
    EXPECT_DOUBLE_EQ(clipper.processSample(0.8), 0.0);
    EXPECT_DOUBLE_EQ(clipper.processSample(-5.0), 0.0);

    clipper.setDrive(0.5);
    EXPECT_NEAR(clipper.processSample(1.0), 0.5 - (0.125 / 3.0), 1e-12);
    EXPECT_NEAR(clipper.processSample(2.0), kLimit, 1e-12);
}

TEST(SoftClipper, BlockProcessMatchesSampleAndInPlace) {
    dsp::SoftClipper<double> clipper(1.75);
    std::vector<double> input(256);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = -2.0 + 4.0 * static_cast<double>(i) / static_cast<double>(input.size() - 1);
    }

    std::vector<double> separate(input.size());
    clipper.process(input, separate);

    std::vector<double> inplace = input;
    clipper.process(inplace, inplace);

    std::vector<double> singleSpan = input;
    clipper.process(singleSpan);

    for (std::size_t i = 0; i < input.size(); ++i) {
        const double expected = clipper.processSample(input[i]);
        EXPECT_NEAR(separate[i], expected, 1e-12) << "separate sample " << i;
        EXPECT_NEAR(inplace[i], expected, 1e-12) << "inplace sample " << i;
        EXPECT_NEAR(singleSpan[i], expected, 1e-12) << "single-span sample " << i;
    }

    std::vector<double> empty;
    clipper.process(empty, empty);
    clipper.process(empty);
}

TEST(SoftClipper, FloatSpecialization) {
    dsp::SoftClipper<> clipper(1.0f);
    EXPECT_NEAR(clipper.processSample(0.5f), 0.5f - (0.125f / 3.0f), 1e-6f);
    EXPECT_NEAR(clipper.processSample(2.0f), 2.0f / 3.0f, 1e-6f);
    EXPECT_NEAR(clipper.processSample(-2.0f), -2.0f / 3.0f, 1e-6f);
}
