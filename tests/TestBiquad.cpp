#include <array>
#include <cmath>
#include <dsp/filter/Biquad.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <vector>

TEST(Biquad, ProcessingIsNoexcept) {
    dsp::Biquad<double> filter;
    std::vector<double> buf(4);
    static_assert(noexcept(filter.reset()));
    static_assert(noexcept(filter.setCoefficients({1.0, 0.0, 0.0}, {1.0, 0.0, 0.0})));
    static_assert(noexcept(filter.setCoefficients(dsp::BiquadCoefficients {})));
    static_assert(noexcept(filter.processSample(1.0)));
    static_assert(noexcept(filter.process(buf)));
    static_assert(noexcept(filter.process(buf, buf)));
}

TEST(Biquad, Identity) {
    const std::array<double, 3> b {1.0, 0.0, 0.0};
    const std::array<double, 3> a {1.0, 0.0, 0.0};
    dsp::Biquad<double> filter(b, a);

    EXPECT_NEAR(filter.processSample(1.0), 1.0, 1e-9);
}

TEST(Biquad, Reset) {
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, -0.2, 0.1};
    dsp::Biquad<double> filter(b, a);

    (void)filter.processSample(1.0);
    (void)filter.processSample(0.5);
    (void)filter.processSample(0.25);
    filter.reset();

    EXPECT_NEAR(filter.processSample(0.0), 0.0, 1e-9);
}

TEST(Biquad, Impulse) {
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, 0.0, 0.0};
    dsp::Biquad<double> filter(b, a);

    EXPECT_NEAR(filter.processSample(1.0), 0.5, 1e-9);
    EXPECT_NEAR(filter.processSample(0.0), 0.3, 1e-9);
    EXPECT_NEAR(filter.processSample(0.0), 0.2, 1e-9);
}

TEST(Biquad, AcceptsBiquadCoefficientsAndNormalizesA0) {
    const dsp::BiquadCoefficients coeffs {{1.0, 0.6, 0.4}, {2.0, -0.4, 0.2}};
    dsp::Biquad<double> fromStruct(coeffs);
    dsp::Biquad<double> normalized({0.5, 0.3, 0.2}, {1.0, -0.2, 0.1});

    const double inputs[] = {1.0, 0.5, -0.25, 0.75, 0.0, 0.0};
    for (const double x : inputs) {
        EXPECT_NEAR(fromStruct.processSample(x), normalized.processSample(x), 1e-12);
    }
}

TEST(Biquad, SplitBlocksMatchWholeBuffer) {
    constexpr std::size_t kTotal = 1024;
    constexpr std::size_t kBlock = 512;
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, -0.2, 0.1};

    std::vector<double> input(kTotal);
    for (std::size_t i = 0; i < kTotal; ++i) {
        input[i] = std::sin(0.01 * static_cast<double>(i));
    }

    std::vector<double> whole(kTotal);
    std::vector<double> split(kTotal);

    dsp::Biquad<double> one_shot(b, a);
    one_shot.process(input, whole);

    dsp::Biquad<double> chunked(b, a);
    chunked.process(std::span<const double>(input).first(kBlock),
                    std::span<double>(split).first(kBlock));
    chunked.process(std::span<const double>(input).subspan(kBlock),
                    std::span<double>(split).subspan(kBlock));

    for (std::size_t i = 0; i < kTotal; ++i) {
        EXPECT_NEAR(split[i], whole[i], 1e-12) << "sample " << i;
    }
}

TEST(Biquad, InPlaceMatchesSeparateOutput) {
    constexpr std::size_t kLength = 1024;
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, -0.2, 0.1};

    std::vector<double> input(kLength);
    for (std::size_t i = 0; i < kLength; ++i) {
        input[i] = std::sin(0.01 * static_cast<double>(i));
    }

    std::vector<double> separate(kLength);
    dsp::Biquad<double> reference(b, a);
    reference.process(input, separate);

    std::vector<double> buffer = input;
    dsp::Biquad<double> inplaceTwoArg(b, a);
    inplaceTwoArg.process(buffer, buffer);

    std::vector<double> singleSpan = input;
    dsp::Biquad<double> inplaceOneArg(b, a);
    inplaceOneArg.process(singleSpan);

    for (std::size_t i = 0; i < kLength; ++i) {
        EXPECT_NEAR(buffer[i], separate[i], 1e-12) << "sample " << i;
        EXPECT_NEAR(singleSpan[i], separate[i], 1e-12) << "single-span sample " << i;
    }
}

TEST(Biquad, SetCoefficientsKeepsState) {
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, -0.2, 0.1};
    const std::array<double, 3> next_b {0.2, 0.5, 0.3};
    const std::array<double, 3> next_a {1.0, -0.1, 0.2};
    const double warmup[] = {1.0, 0.5, -0.25, 0.75};

    dsp::Biquad<double> kept(b, a);
    dsp::Biquad<double> wiped(b, a);
    for (const double sample : warmup) {
        (void)kept.processSample(sample);
        (void)wiped.processSample(sample);
    }

    kept.setCoefficients(b, a);
    wiped.reset();

    EXPECT_NEAR(wiped.processSample(0.0), 0.0, 1e-12);
    EXPECT_GT(std::abs(kept.processSample(0.0)), 1e-9);

    dsp::Biquad<double> live(b, a);
    dsp::Biquad<double> reference(b, a);
    for (const double sample : warmup) {
        EXPECT_NEAR(live.processSample(sample), reference.processSample(sample), 1e-12);
    }

    live.setCoefficients(next_b, next_a);
    reference.setCoefficients(next_b, next_a);

    const double after[] = {0.0, 0.3, -0.1, 0.8, 0.0, 0.0};
    for (const double sample : after) {
        EXPECT_NEAR(live.processSample(sample), reference.processSample(sample), 1e-12);
    }
}

TEST(Biquad, DefaultConstructorIsIdentity) {
    dsp::Biquad<double> filter;
    const double inputs[] = {0.0, 1.0, -0.5, 0.25, -2.5};
    for (const double x : inputs) {
        EXPECT_DOUBLE_EQ(filter.processSample(x), x);
    }
}

TEST(Biquad, NonFiniteOutputResetsStateAndReturnsZero) {
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, -0.2, 0.1};

    const double non_finite[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };

    for (const double bad : non_finite) {
        dsp::Biquad<double> filter(b, a);
        (void)filter.processSample(1.0);
        (void)filter.processSample(0.5);

        EXPECT_DOUBLE_EQ(filter.processSample(bad), 0.0);
        EXPECT_DOUBLE_EQ(filter.processSample(0.0), 0.0);

        dsp::Biquad<double> fresh(b, a);
        EXPECT_NEAR(filter.processSample(0.75), fresh.processSample(0.75), 1e-12);
    }
}

TEST(Biquad, SubnormalOutputFlushesToZero) {
    dsp::Biquad<double> filter;
    const double subnormal = std::numeric_limits<double>::min() * 0.5;
    EXPECT_DOUBLE_EQ(filter.processSample(subnormal), 0.0);
    EXPECT_DOUBLE_EQ(filter.processSample(-subnormal), 0.0);
}

TEST(Biquad, DefaultFloatSpecializationMatchesIdentityAndImpulse) {
    dsp::Biquad<> identity;
    EXPECT_FLOAT_EQ(identity.processSample(0.75f), 0.75f);

    const std::array<float, 3> b {0.5f, 0.3f, 0.2f};
    const std::array<float, 3> a {1.0f, 0.0f, 0.0f};
    dsp::Biquad<> fir(b, a);
    EXPECT_NEAR(fir.processSample(1.0f), 0.5f, 1e-6f);
    EXPECT_NEAR(fir.processSample(0.0f), 0.3f, 1e-6f);
    EXPECT_NEAR(fir.processSample(0.0f), 0.2f, 1e-6f);
}
