#include <array>
#include <cmath>
#include <dsp/filter/FilterChain.hpp>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {

std::vector<double> sine(std::size_t length) {
    std::vector<double> samples(length);
    for (std::size_t i = 0; i < length; ++i) {
        samples[i] = std::sin(0.01 * static_cast<double>(i));
    }
    return samples;
}

} // namespace

TEST(FilterChain, ProcessingIsNoexceptAndTracksSize) {
    dsp::FilterChain<double> chain;
    std::vector<double> buf(4);
    static_assert(noexcept(chain.clear()));
    static_assert(noexcept(chain.size()));
    static_assert(noexcept(chain.empty()));
    static_assert(noexcept(chain.reset()));
    static_assert(noexcept(chain.processSample(0.0)));
    static_assert(noexcept(chain.process(buf)));
    static_assert(noexcept(chain.process(buf, buf)));

    EXPECT_TRUE(chain.empty());
    EXPECT_EQ(chain.size(), 0U);
    chain.add(dsp::Biquad<double> {});
    EXPECT_FALSE(chain.empty());
    EXPECT_EQ(chain.size(), 1U);
    chain.clear();
    EXPECT_TRUE(chain.empty());
}

TEST(FilterChain, EmptyChainIsIdentity) {
    const std::vector<double> input = sine(64);
    std::vector<double> output(input.size(), 7.0);

    dsp::FilterChain<double> chain;
    chain.process(input, output);

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(output[i], input[i], 1e-12) << "sample " << i;
    }

    std::vector<double> buffer = input;
    chain.process(buffer);
    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(buffer[i], input[i], 1e-12) << "inplace sample " << i;
    }
}

TEST(FilterChain, SingleStageMatchesBiquad) {
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, -0.2, 0.1};
    const std::vector<double> input = sine(256);

    std::vector<double> from_biquad(input.size());
    std::vector<double> from_chain(input.size());

    dsp::Biquad<double> biquad(b, a);
    biquad.process(input, from_biquad);

    dsp::FilterChain<double> chain;
    chain.add(dsp::Biquad<double>(b, a));
    chain.process(input, from_chain);

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(from_chain[i], from_biquad[i], 1e-12) << "sample " << i;
    }
}

TEST(FilterChain, TwoStagesMatchManualCascade) {
    const std::array<double, 3> b0 {0.5, 0.3, 0.2};
    const std::array<double, 3> a0 {1.0, -0.2, 0.1};
    const std::array<double, 3> b1 {0.2, 0.5, 0.3};
    const std::array<double, 3> a1 {1.0, -0.1, 0.2};
    const std::vector<double> input = sine(256);

    std::vector<double> mid(input.size());
    std::vector<double> manual(input.size());
    std::vector<double> chained(input.size());

    dsp::Biquad<double> first(b0, a0);
    dsp::Biquad<double> second(b1, a1);
    first.process(input, mid);
    second.process(mid, manual);

    dsp::FilterChain<double> chain;
    chain.add(dsp::Biquad<double>(b0, a0));
    chain.add(dsp::Biquad<double>(b1, a1));
    chain.process(input, chained);

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(chained[i], manual[i], 1e-12) << "sample " << i;
    }
}

TEST(FilterChain, ResetClearsStateButKeepsStages) {
    const std::array<double, 3> b {0.5, 0.3, 0.2};
    const std::array<double, 3> a {1.0, -0.2, 0.1};

    dsp::FilterChain<double> chain;
    chain.add(dsp::Biquad<double>(b, a));

    (void)chain.processSample(1.0);
    (void)chain.processSample(0.5);
    (void)chain.processSample(-0.25);
    chain.reset();

    EXPECT_NEAR(chain.processSample(0.0), 0.0, 1e-12);

    dsp::Biquad<double> fresh(b, a);
    const double samples[] = {0.8, -0.4, 0.2, 0.0, 0.0};
    for (const double sample : samples) {
        EXPECT_NEAR(chain.processSample(sample), fresh.processSample(sample), 1e-12);
    }
}

TEST(FilterChain, SetCoefficientsUpdatesOneStage) {
    const std::array<double, 3> b0 {0.5, 0.3, 0.2};
    const std::array<double, 3> a0 {1.0, -0.2, 0.1};
    const std::array<double, 3> b1 {0.2, 0.5, 0.3};
    const std::array<double, 3> a1 {1.0, -0.1, 0.2};
    const dsp::BiquadCoefficients identity {{1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
    const std::vector<double> input = sine(128);

    dsp::FilterChain<double> chain;
    chain.add(dsp::Biquad<double>(b0, a0));
    chain.add(dsp::Biquad<double>(b1, a1));
    chain.setCoefficients(1, identity);

    std::vector<double> from_chain(input.size());
    std::vector<double> from_first_only(input.size());
    chain.process(input, from_chain);

    dsp::Biquad<double> first_only(b0, a0);
    first_only.process(input, from_first_only);

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(from_chain[i], from_first_only[i], 1e-12) << "sample " << i;
    }

    EXPECT_THROW(chain.setCoefficients(2, identity), std::out_of_range);
}

TEST(FilterChain, AddChainAppendsStages) {
    const std::array<double, 3> b0 {0.5, 0.3, 0.2};
    const std::array<double, 3> a0 {1.0, -0.2, 0.1};
    const std::array<double, 3> b1 {0.2, 0.5, 0.3};
    const std::array<double, 3> a1 {1.0, -0.1, 0.2};
    const std::array<double, 3> b2 {0.4, 0.4, 0.2};
    const std::array<double, 3> a2 {1.0, -0.3, 0.05};
    const std::vector<double> input = sine(256);

    dsp::FilterChain<double> head;
    head.add(dsp::Biquad<double>(b0, a0));
    head.add(dsp::Biquad<double>(b1, a1));

    dsp::FilterChain<double> tail;
    tail.add(dsp::Biquad<double>(b2, a2));

    dsp::FilterChain<double> combined = head;
    combined.add(tail);
    combined.add(dsp::FilterChain<double> {});
    EXPECT_EQ(combined.size(), 3U);

    dsp::FilterChain<double> manual;
    manual.add(dsp::Biquad<double>(b0, a0));
    manual.add(dsp::Biquad<double>(b1, a1));
    manual.add(dsp::Biquad<double>(b2, a2));

    std::vector<double> from_combined(input.size());
    std::vector<double> from_manual(input.size());
    combined.process(input, from_combined);
    manual.process(input, from_manual);

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(from_combined[i], from_manual[i], 1e-12) << "sample " << i;
    }
}
