#include <dsp/distortion/Bitcrusher.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

TEST(Bitcrusher, DefaultStateAndNoexcept) {
    dsp::Bitcrusher<double> crusher;

    static_assert(noexcept(crusher.setDownsampleFactor(2.0)));
    static_assert(noexcept(crusher.reset()));
    static_assert(noexcept(crusher.processSample(0.5)));
    static_assert(noexcept(crusher.downsampleFactor()));
    static_assert(noexcept(crusher.heldSample()));

    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 1.0);
    EXPECT_DOUBLE_EQ(crusher.heldSample(), 0.0);

    dsp::Bitcrusher<float> custom(4.0);
    EXPECT_DOUBLE_EQ(custom.downsampleFactor(), 4.0);

    dsp::Bitcrusher<float> clamped(0.25);
    EXPECT_DOUBLE_EQ(clamped.downsampleFactor(), 1.0);

    dsp::Bitcrusher<float> nanFactor(std::numeric_limits<double>::quiet_NaN());
    EXPECT_DOUBLE_EQ(nanFactor.downsampleFactor(), 1.0);

    dsp::Bitcrusher<float> infFactor(std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(infFactor.downsampleFactor(), 1.0);
}

TEST(Bitcrusher, SetDownsampleFactorClampingAndNonFinite) {
    dsp::Bitcrusher<double> crusher;

    crusher.setDownsampleFactor(3.5);
    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 3.5);

    crusher.setDownsampleFactor(std::numeric_limits<double>::quiet_NaN());
    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 3.5);

    crusher.setDownsampleFactor(std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 3.5);

    crusher.setDownsampleFactor(-std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 3.5);

    crusher.setDownsampleFactor(0.0);
    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 1.0);

    crusher.setDownsampleFactor(-10.0);
    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 1.0);
}

TEST(Bitcrusher, FactorOneIsZeroLatencyBypass) {
    dsp::Bitcrusher<float> crusher(1.0);
    const std::vector<float> input = {0.1f, -0.5f, 0.9f, 0.0f, -0.25f, 0.75f};

    for (float x : input) {
        EXPECT_FLOAT_EQ(crusher.processSample(x), x);
        EXPECT_FLOAT_EQ(crusher.heldSample(), x);
    }
}

TEST(Bitcrusher, IntegerFactorHoldsExpectedSamples) {
    dsp::Bitcrusher<double> crusher(4.0);
    const std::vector<double> input = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    const std::vector<double> expected = {1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0};

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_DOUBLE_EQ(crusher.processSample(input[i]), expected[i]) << "i=" << i;
        EXPECT_DOUBLE_EQ(crusher.heldSample(), expected[i]) << "i=" << i;
    }
}

TEST(Bitcrusher, FractionalFactorMatchesAverageLatchRate) {
    constexpr int kNumSamples = 1000;
    for (double factor : {2.5, 3.0, 5.5}) {
        dsp::Bitcrusher<double> crusher(factor);
        int latches = 0;
        double prev = -1.0;

        for (int i = 0; i < kNumSamples; ++i) {
            const double out = crusher.processSample(static_cast<double>(i));
            if (out != prev) {
                ++latches;
                prev = out;
            }
        }

        const double expected = static_cast<double>(kNumSamples) / factor;
        EXPECT_NEAR(static_cast<double>(latches), expected, 1.0) << "factor=" << factor;
    }
}

TEST(Bitcrusher, InPlaceAndOutOfPlaceMatchSampleBySample) {
    const std::vector<float> input = {
        0.1f, 0.4f, -0.2f, 0.9f, -0.7f, 0.3f, 0.6f, -0.5f, 0.2f, -0.8f, 0.5f, -0.1f};

    dsp::Bitcrusher<float> sampleCrusher(2.5);
    dsp::Bitcrusher<float> outOfPlaceCrusher(2.5);
    dsp::Bitcrusher<float> inPlaceCrusher(2.5);

    std::vector<float> expected(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        expected[i] = sampleCrusher.processSample(input[i]);
    }

    std::vector<float> outOfPlace(input.size());
    outOfPlaceCrusher.process(input, outOfPlace);

    std::vector<float> inPlace = input;
    inPlaceCrusher.process(inPlace);

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_FLOAT_EQ(outOfPlace[i], expected[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(inPlace[i], expected[i]) << "i=" << i;
    }
}

TEST(Bitcrusher, ResetLatchesNextSampleAndPreservesFactor) {
    dsp::Bitcrusher<double> crusher(4.0);

    EXPECT_DOUBLE_EQ(crusher.processSample(1.0), 1.0);
    EXPECT_DOUBLE_EQ(crusher.processSample(2.0), 1.0);

    crusher.reset();
    EXPECT_DOUBLE_EQ(crusher.downsampleFactor(), 4.0);
    EXPECT_DOUBLE_EQ(crusher.heldSample(), 0.0);

    // Next sample is latched immediately rather than continuing the old hold period.
    EXPECT_DOUBLE_EQ(crusher.processSample(9.0), 9.0);
    EXPECT_DOUBLE_EQ(crusher.processSample(10.0), 9.0);
}
