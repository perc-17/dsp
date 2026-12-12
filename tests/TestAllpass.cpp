#include <cmath>
#include <dsp/filter/Allpass.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <vector>

TEST(Allpass, DefaultStateAndNoexcept) {
    dsp::Allpass<16, double> ap;

    static_assert(dsp::Allpass<16, double>::size == 16);
    static_assert(dsp::Allpass<16, double>::minDelay == 1);
    static_assert(dsp::Allpass<16, double>::maxDelay == 16);

    static_assert(noexcept(ap.setDelay(4)));
    static_assert(noexcept(ap.setGain(0.5)));
    static_assert(noexcept(ap.reset()));
    static_assert(noexcept(ap.processSample(1.0)));
    static_assert(noexcept(ap.delay()));
    static_assert(noexcept(ap.gain()));

    EXPECT_EQ(ap.delay(), 1u);
    EXPECT_DOUBLE_EQ(ap.gain(), 0.5);

    dsp::Allpass<16, float> custom(7, -0.6f);
    EXPECT_EQ(custom.delay(), 7u);
    EXPECT_FLOAT_EQ(custom.gain(), -0.6f);

    dsp::Allpass<16, double> clamped(0, 2.0);
    EXPECT_EQ(clamped.delay(), 1u);
    EXPECT_DOUBLE_EQ(clamped.gain(), (dsp::Allpass<16, double>::maxGain));

    dsp::Allpass<16, double> nanGain(100, std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(nanGain.delay(), 16u);
    EXPECT_DOUBLE_EQ(nanGain.gain(), 0.5);
}

TEST(Allpass, SettersClampAndIgnoreNonFinite) {
    dsp::Allpass<8, double> ap;

    ap.setDelay(0);
    EXPECT_EQ(ap.delay(), 1u);
    ap.setDelay(999);
    EXPECT_EQ(ap.delay(), 8u);
    ap.setDelay(5);
    EXPECT_EQ(ap.delay(), 5u);

    ap.setGain(5.0);
    EXPECT_DOUBLE_EQ(ap.gain(), (dsp::Allpass<8, double>::maxGain));
    ap.setGain(-5.0);
    EXPECT_DOUBLE_EQ(ap.gain(), -(dsp::Allpass<8, double>::maxGain));

    ap.setGain(0.35);
    ap.setGain(std::numeric_limits<double>::quiet_NaN());
    ap.setGain(std::numeric_limits<double>::infinity());
    ap.setGain(-std::numeric_limits<double>::infinity());
    EXPECT_DOUBLE_EQ(ap.gain(), 0.35);
}

TEST(Allpass, ZeroGainActsAsPureDelay) {
    for (std::size_t d : {1u, 5u, 8u}) {
        dsp::Allpass<8, double> ap(d, 0.0);

        for (std::size_t n = 0; n < 16; ++n) {
            const double in = (n == 0) ? 1.0 : 0.0;
            const double out = ap.processSample(in);
            EXPECT_DOUBLE_EQ(out, (n == d) ? 1.0 : 0.0) << "d=" << d << " n=" << n;
        }
    }
}

TEST(Allpass, ImpulseResponseMatchesFormulaAndPreservesEnergy) {
    constexpr std::size_t kDelay = 5;

    for (double g : {0.6, -0.5}) {
        dsp::Allpass<16, double> ap(kDelay, g);

        double energy = 0.0;
        for (std::size_t n = 0; n < 250; ++n) {
            const double in = (n == 0) ? 1.0 : 0.0;
            const double y = ap.processSample(in);
            energy += y * y;

            if (n < 30) {
                double expected = 0.0;
                if (n == 0) {
                    expected = -g;
                } else if (n % kDelay == 0) {
                    const std::size_t k = n / kDelay;
                    expected = (1.0 - g * g) * std::pow(g, static_cast<double>(k - 1));
                }
                EXPECT_NEAR(y, expected, 1e-12) << "g=" << g << " n=" << n;
            }
        }

        // Parseval: total impulse energy of an allpass filter is exactly 1.0.
        EXPECT_NEAR(energy, 1.0, 1e-9) << "g=" << g;
    }
}

TEST(Allpass, UnityMagnitudeResponseAcrossFrequencies) {
    constexpr double kSampleRate = 48000.0;
    constexpr int kSettle = 2000;
    constexpr int kMeasure = 4800;

    for (double g : {0.7, -0.7}) {
        for (double freqHz : {0.0, 100.0, 1000.0, 5000.0, 12000.0}) {
            dsp::Allpass<64, double> ap(13, g);
            const double omega = 2.0 * std::numbers::pi * freqHz / kSampleRate;

            double inSq = 0.0;
            double outSq = 0.0;
            for (int n = 0; n < kSettle + kMeasure; ++n) {
                const double x = (freqHz == 0.0) ? 1.0 : std::sin(omega * static_cast<double>(n));
                const double y = ap.processSample(x);
                if (n >= kSettle) {
                    inSq += x * x;
                    outSq += y * y;
                }
            }

            const double gainRatio = std::sqrt(outSq / inSq);
            EXPECT_NEAR(gainRatio, 1.0, 1e-3) << "g=" << g << " freqHz=" << freqHz;
        }
    }
}

TEST(Allpass, BufferProcessMatchesSampleBySample) {
    const std::vector<float> input = {
        0.5f, -0.3f, 0.8f, -0.1f, 0.2f, 0.9f, -0.6f, 0.0f, 0.4f, -0.7f, 0.1f, -0.2f};

    dsp::Allpass<16, float> sampleAp(5, 0.65f);
    dsp::Allpass<16, float> outOfPlaceAp(5, 0.65f);
    dsp::Allpass<16, float> inPlaceAp(5, 0.65f);

    std::vector<float> expected(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        expected[i] = sampleAp.processSample(input[i]);
    }

    std::vector<float> outOfPlace(input.size());
    outOfPlaceAp.process(input, outOfPlace);

    std::vector<float> inPlace = input;
    inPlaceAp.process(inPlace);

    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_FLOAT_EQ(outOfPlace[i], expected[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(inPlace[i], expected[i]) << "i=" << i;
    }
}

TEST(Allpass, NonFiniteResetsAndSubnormalFlushes) {
    dsp::Allpass<8, float> ap(3, 0.5f);
    (void)ap.processSample(1.0f);
    (void)ap.processSample(0.5f);

    EXPECT_FLOAT_EQ(ap.processSample(std::numeric_limits<float>::quiet_NaN()), 0.0f);
    // Delay line was reset by the NaN, so zeros follow cleanly.
    EXPECT_FLOAT_EQ(ap.processSample(0.0f), 0.0f);
    EXPECT_FLOAT_EQ(ap.processSample(0.0f), 0.0f);

    // Subnormal input is flushed to 0 inside feedback node without corrupting state.
    const float subnormal = std::numeric_limits<float>::min() * 0.25f;
    EXPECT_FLOAT_EQ(ap.processSample(subnormal), 0.0f);
    EXPECT_FLOAT_EQ(ap.processSample(0.0f), 0.0f);
    EXPECT_FLOAT_EQ(ap.processSample(0.0f), 0.0f);
    EXPECT_FLOAT_EQ(ap.processSample(0.0f), 0.0f);
}

TEST(Allpass, ResetClearsStateAndPreservesConfig) {
    dsp::Allpass<16, double> ap(4, 0.7);

    (void)ap.processSample(1.0);
    (void)ap.processSample(0.0);

    ap.reset();
    EXPECT_EQ(ap.delay(), 4u);
    EXPECT_DOUBLE_EQ(ap.gain(), 0.7);

    for (int i = 0; i < 8; ++i) {
        EXPECT_DOUBLE_EQ(ap.processSample(0.0), 0.0);
    }
}
