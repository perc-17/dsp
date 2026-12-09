#include <cmath>
#include <cstddef>
#include <dsp/modulation/LFO.hpp>
#include <gtest/gtest.h>
#include <numbers>
#include <vector>

TEST(LFO, SineWaveformAndPeriodicity) {
    dsp::LFO<double> lfo(8.0, 1.0, dsp::LFO<double>::Waveform::Sine);

    for (int i = 0; i < 16; ++i) {
        const double expected = std::sin(2.0 * std::numbers::pi * static_cast<double>(i % 8) / 8.0);
        EXPECT_NEAR(lfo.processSample(), expected, 1e-12) << "sample " << i;
    }
}

TEST(LFO, TriangleWaveform) {
    dsp::LFO<double> lfo(8.0, 1.0, dsp::LFO<double>::Waveform::Triangle);
    const double expected_cycle[] = {1.0, 0.5, 0.0, -0.5, -1.0, -0.5, 0.0, 0.5};

    for (int i = 0; i < 16; ++i) {
        EXPECT_NEAR(lfo.processSample(), expected_cycle[i % 8], 1e-12) << "sample " << i;
    }
}

TEST(LFO, SawWaveform) {
    dsp::LFO<double> lfo(4.0, 1.0, dsp::LFO<double>::Waveform::Saw);
    const double expected_cycle[] = {-1.0, -0.5, 0.0, 0.5};

    for (int i = 0; i < 12; ++i) {
        EXPECT_NEAR(lfo.processSample(), expected_cycle[i % 4], 1e-12) << "sample " << i;
    }
}

TEST(LFO, SquareWaveform) {
    dsp::LFO<double> lfo(8.0, 1.0, dsp::LFO<double>::Waveform::Square);
    const double expected_cycle[] = {1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0};

    for (int i = 0; i < 16; ++i) {
        EXPECT_DOUBLE_EQ(lfo.processSample(), expected_cycle[i % 8]) << "sample " << i;
    }
}

TEST(LFO, SetPhaseNormalizesAndWraps) {
    dsp::LFO<double> lfo(16.0, 1.0, dsp::LFO<double>::Waveform::Saw);

    lfo.setPhase(0.25);
    EXPECT_NEAR(lfo.processSample(), -0.5, 1e-12);

    lfo.setPhase(1.25);
    EXPECT_NEAR(lfo.processSample(), -0.5, 1e-12);

    lfo.setPhase(-0.25);
    EXPECT_NEAR(lfo.processSample(), 0.5, 1e-12);

    lfo.setPhase(2.0);
    EXPECT_NEAR(lfo.processSample(), -1.0, 1e-12);
}

TEST(LFO, NegativeAndHighFrequenciesWrapSafely) {
    dsp::LFO<double> negative(4.0, -1.0, dsp::LFO<double>::Waveform::Saw);
    const double expectedNeg[] = {-1.0, 0.5, 0.0, -0.5};
    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(negative.processSample(), expectedNeg[i % 4], 1e-12) << "neg sample " << i;
        EXPECT_GE(negative.phase(), 0.0);
        EXPECT_LT(negative.phase(), 1.0);
    }

    dsp::LFO<double> fast(4.0, 5.0, dsp::LFO<double>::Waveform::Saw);
    const double expectedFast[] = {-1.0, -0.5, 0.0, 0.5};
    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(fast.processSample(), expectedFast[i % 4], 1e-12) << "fast sample " << i;
        EXPECT_GE(fast.phase(), 0.0);
        EXPECT_LT(fast.phase(), 1.0);
    }

    // Non-positive sample rate stays finite and holds phase.
    dsp::LFO<double> invalidSr(48000.0, 2.0, dsp::LFO<double>::Waveform::Sine);
    invalidSr.prepare(0.0);
    EXPECT_TRUE(std::isfinite(invalidSr.processSample()));
}

TEST(LFO, ResetRestartsFromZeroPhase) {
    dsp::LFO<double> lfo(16.0, 1.0, dsp::LFO<double>::Waveform::Sine);
    for (int i = 0; i < 5; ++i) {
        (void)lfo.processSample();
    }
    lfo.reset();

    dsp::LFO<double> fresh(16.0, 1.0, dsp::LFO<double>::Waveform::Sine);
    for (int i = 0; i < 16; ++i) {
        EXPECT_NEAR(lfo.processSample(), fresh.processSample(), 1e-12) << "sample " << i;
    }
}

TEST(LFO, PrepareAndSetFrequencyUpdateRateContinuously) {
    dsp::LFO<double> lfo(8.0, 1.0, dsp::LFO<double>::Waveform::Saw);

    // Phase starts at 0.0 -> output -1.0, advances to 0.125.
    EXPECT_NEAR(lfo.processSample(), -1.0, 1e-12);

    // Double frequency: increment becomes 0.25, phase stays at 0.125.
    lfo.setFrequency(2.0);
    EXPECT_DOUBLE_EQ(lfo.frequency(), 2.0);
    EXPECT_NEAR(lfo.processSample(), 2.0 * 0.125 - 1.0, 1e-12);
    EXPECT_NEAR(lfo.processSample(), 2.0 * 0.375 - 1.0, 1e-12);

    // Double sample rate: increment returns to 0.125, phase stays at 0.625.
    lfo.prepare(16.0);
    EXPECT_DOUBLE_EQ(lfo.sampleRate(), 16.0);
    EXPECT_NEAR(lfo.processSample(), 2.0 * 0.625 - 1.0, 1e-12);
    EXPECT_NEAR(lfo.processSample(), 2.0 * 0.75 - 1.0, 1e-12);
}

TEST(LFO, SetWaveformPreservesPhase) {
    dsp::LFO<double> lfo(4.0, 1.0, dsp::LFO<double>::Waveform::Sine);
    EXPECT_NEAR(lfo.processSample(), 0.0, 1e-12); // phase 0.0 -> 0.25

    lfo.setWaveform(dsp::LFO<double>::Waveform::Saw);
    EXPECT_EQ(lfo.waveform(), dsp::LFO<double>::Waveform::Saw);
    EXPECT_NEAR(lfo.processSample(), -0.5, 1e-12); // phase 0.25 -> 0.5

    lfo.setWaveform(dsp::LFO<double>::Waveform::Square);
    EXPECT_DOUBLE_EQ(lfo.processSample(), -1.0); // phase 0.5 -> 0.75

    lfo.setWaveform(dsp::LFO<double>::Waveform::Triangle);
    EXPECT_NEAR(lfo.processSample(), 0.0, 1e-12); // phase 0.75 -> 0.0
}

TEST(LFO, ZeroFrequencyHoldsConstantOutput) {
    dsp::LFO<double> lfo(48000.0, 0.0, dsp::LFO<double>::Waveform::Sine);
    lfo.setPhase(0.25);

    for (int i = 0; i < 16; ++i) {
        EXPECT_NEAR(lfo.processSample(), 1.0, 1e-12);
    }
}

TEST(LFO, BlockProcessMatchesSampleBySample) {
    dsp::LFO<double> scalar(48000.0, 3.5, dsp::LFO<double>::Waveform::Triangle);
    dsp::LFO<double> block(48000.0, 3.5, dsp::LFO<double>::Waveform::Triangle);

    std::vector<double> block_out(256);
    block.process(block_out);

    for (std::size_t i = 0; i < block_out.size(); ++i) {
        EXPECT_NEAR(block_out[i], scalar.processSample(), 1e-12) << "sample " << i;
    }

    std::vector<double> empty;
    block.process(empty);
}

TEST(LFO, DefaultFloatSpecialization) {
    dsp::LFO<> lfo(4.0, 1.0, dsp::LFO<>::Waveform::Sine);
    EXPECT_NEAR(lfo.processSample(), 0.0f, 1e-6f);
    EXPECT_NEAR(lfo.processSample(), 1.0f, 1e-6f);
    EXPECT_NEAR(lfo.processSample(), 0.0f, 1e-6f);
    EXPECT_NEAR(lfo.processSample(), -1.0f, 1e-6f);
}
