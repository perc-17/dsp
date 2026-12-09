#include <cmath>
#include <dsp/util/Math.hpp>
#include <gtest/gtest.h>
#include <limits>

TEST(Math, DbToGainKnownValues) {
    EXPECT_NEAR(dsp::math::dbToGain(0.0), 1.0, 1e-12);
    EXPECT_NEAR(dsp::math::dbToGain(20.0), 10.0, 1e-12);
    EXPECT_NEAR(dsp::math::dbToGain(-20.0), 0.1, 1e-12);
    EXPECT_NEAR(dsp::math::dbToGain(-60.0), 0.001, 1e-12);
    EXPECT_NEAR(dsp::math::dbToGain(6.0), std::pow(10.0, 6.0 / 20.0), 1e-12);
    EXPECT_NEAR(dsp::math::dbToGain(-6.0), std::pow(10.0, -6.0 / 20.0), 1e-12);

    EXPECT_NEAR(dsp::math::dbToGain(0.0f), 1.0f, 1e-6f);
    EXPECT_NEAR(dsp::math::dbToGain(20.0f), 10.0f, 1e-5f);
    EXPECT_NEAR(dsp::math::dbToGain(-20.0f), 0.1f, 1e-6f);
}

TEST(Math, DbToGainClampsAtAndBelowMinDb) {
    EXPECT_EQ(dsp::math::dbToGain(-100.0), 0.0);
    EXPECT_EQ(dsp::math::dbToGain(-150.0), 0.0);
    EXPECT_EQ(dsp::math::dbToGain(-std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_NEAR(dsp::math::dbToGain(-99.0), std::pow(10.0, -99.0 / 20.0), 1e-12);

    EXPECT_EQ(dsp::math::dbToGain(-60.0, -60.0), 0.0);
    EXPECT_EQ(dsp::math::dbToGain(-60.5, -60.0), 0.0);
    EXPECT_NEAR(dsp::math::dbToGain(-59.0, -60.0), std::pow(10.0, -59.0 / 20.0), 1e-12);

    EXPECT_EQ(dsp::math::dbToGain(-100.0f), 0.0f);
    EXPECT_EQ(dsp::math::dbToGain(-40.0f, -40.0f), 0.0f);
}

TEST(Math, GainToDbKnownValues) {
    EXPECT_NEAR(dsp::math::gainToDb(1.0), 0.0, 1e-12);
    EXPECT_NEAR(dsp::math::gainToDb(10.0), 20.0, 1e-12);
    EXPECT_NEAR(dsp::math::gainToDb(0.1), -20.0, 1e-12);
    EXPECT_NEAR(dsp::math::gainToDb(0.5), 20.0 * std::log10(0.5), 1e-12);
    EXPECT_NEAR(dsp::math::gainToDb(2.0), 20.0 * std::log10(2.0), 1e-12);

    EXPECT_NEAR(dsp::math::gainToDb(1.0f), 0.0f, 1e-6f);
    EXPECT_NEAR(dsp::math::gainToDb(10.0f), 20.0f, 1e-5f);
    EXPECT_NEAR(dsp::math::gainToDb(0.1f), -20.0f, 1e-5f);
}

TEST(Math, GainToDbHandlesNonPositiveAndFloor) {
    EXPECT_EQ(dsp::math::gainToDb(0.0), -100.0);
    EXPECT_EQ(dsp::math::gainToDb(-0.0), -100.0);
    EXPECT_EQ(dsp::math::gainToDb(-1.0), -100.0);
    EXPECT_EQ(dsp::math::gainToDb(1e-7), -100.0);

    EXPECT_EQ(dsp::math::gainToDb(0.0, -60.0), -60.0);
    EXPECT_EQ(dsp::math::gainToDb(-0.5, -60.0), -60.0);
    EXPECT_EQ(dsp::math::gainToDb(1e-4, -60.0), -60.0);
    EXPECT_NEAR(dsp::math::gainToDb(1e-2, -60.0), -40.0, 1e-12);

    EXPECT_EQ(dsp::math::gainToDb(0.0f), -100.0f);
    EXPECT_EQ(dsp::math::gainToDb(1e-7f), -100.0f);
}

TEST(Math, RoundTrip) {
    const double db_values[] = {-90.0, -48.0, -12.0, -3.0, 0.0, 3.0, 12.0, 24.0};
    for (const double db : db_values) {
        EXPECT_NEAR(dsp::math::gainToDb(dsp::math::dbToGain(db)), db, 1e-10);
        const float db_f = static_cast<float>(db);
        EXPECT_NEAR(dsp::math::gainToDb(dsp::math::dbToGain(db_f)), db_f, 1e-4f);
    }

    const double gain_values[] = {1e-4, 0.01, 0.25, 0.5, 1.0, 2.0, 10.0};
    for (const double gain : gain_values) {
        EXPECT_NEAR(dsp::math::dbToGain(dsp::math::gainToDb(gain)), gain, 1e-10);
        const float gain_f = static_cast<float>(gain);
        EXPECT_NEAR(dsp::math::dbToGain(dsp::math::gainToDb(gain_f)), gain_f, 1e-5f * gain_f);
    }
}
