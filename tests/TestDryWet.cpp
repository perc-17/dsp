#include <cmath>
#include <dsp/util/DryWet.hpp>
#include <gtest/gtest.h>
#include <numbers>

TEST(DryWet, EndpointsPassDryOrWet) {
    EXPECT_NEAR(dsp::dryWetMix(0.75, -0.4, 0.0), 0.75, 1e-12);
    EXPECT_NEAR(dsp::dryWetMix(0.75, -0.4, 1.0), -0.4, 1e-12);

    EXPECT_NEAR(dsp::dryWetMix(-1.2f, 0.8f, 0.0f), -1.2f, 1e-6f);
    EXPECT_NEAR(dsp::dryWetMix(-1.2f, 0.8f, 1.0f), 0.8f, 1e-6f);
}

TEST(DryWet, MidpointUsesEqualPowerGain) {
    const double expected_gain = 1.0 / std::numbers::sqrt2;
    EXPECT_NEAR(dsp::dryWetMix(1.0, 0.0, 0.5), expected_gain, 1e-12);
    EXPECT_NEAR(dsp::dryWetMix(0.0, 1.0, 0.5), expected_gain, 1e-12);
    EXPECT_NEAR(dsp::dryWetMix(1.0, 1.0, 0.5), std::numbers::sqrt2, 1e-12);

    const float expected_gain_f = 1.0f / std::numbers::sqrt2_v<float>;
    EXPECT_NEAR(dsp::dryWetMix(1.0f, 0.0f, 0.5f), expected_gain_f, 1e-6f);
    EXPECT_NEAR(dsp::dryWetMix(0.0f, 1.0f, 0.5f), expected_gain_f, 1e-6f);
}

TEST(DryWet, ConstantPowerAcrossRange) {
    for (int i = 0; i <= 100; ++i) {
        const double mix = static_cast<double>(i) / 100.0;
        const double dry_gain = dsp::dryWetMix(1.0, 0.0, mix);
        const double wet_gain = dsp::dryWetMix(0.0, 1.0, mix);
        EXPECT_NEAR(dry_gain * dry_gain + wet_gain * wet_gain, 1.0, 1e-12) << "mix = " << mix;

        const float mix_f = static_cast<float>(mix);
        const float dry_gain_f = dsp::dryWetMix(1.0f, 0.0f, mix_f);
        const float wet_gain_f = dsp::dryWetMix(0.0f, 1.0f, mix_f);
        EXPECT_NEAR(dry_gain_f * dry_gain_f + wet_gain_f * wet_gain_f, 1.0f, 1e-6f)
            << "mix_f = " << mix_f;
    }
}

TEST(DryWet, ClampsOutOfRangeMix) {
    EXPECT_NEAR(dsp::dryWetMix(0.6, -0.3, -0.25), 0.6, 1e-12);
    EXPECT_NEAR(dsp::dryWetMix(0.6, -0.3, -100.0), 0.6, 1e-12);
    EXPECT_NEAR(dsp::dryWetMix(0.6, -0.3, 1.25), -0.3, 1e-12);
    EXPECT_NEAR(dsp::dryWetMix(0.6, -0.3, 100.0), -0.3, 1e-12);

    EXPECT_NEAR(dsp::dryWetMix(0.6f, -0.3f, -2.0f), 0.6f, 1e-6f);
    EXPECT_NEAR(dsp::dryWetMix(0.6f, -0.3f, 2.0f), -0.3f, 1e-6f);
}

TEST(DryWet, LinearInSignalInputs) {
    const double a = 2.5;
    const double b = -1.3;
    const double d1 = 0.4;
    const double d2 = -0.9;
    const double w1 = -0.2;
    const double w2 = 0.7;
    const double mix = 0.37;

    const double combined = dsp::dryWetMix(a * d1 + b * d2, a * w1 + b * w2, mix);
    const double separate = a * dsp::dryWetMix(d1, w1, mix) + b * dsp::dryWetMix(d2, w2, mix);
    EXPECT_NEAR(combined, separate, 1e-12);
}
