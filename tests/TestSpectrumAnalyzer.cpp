#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <dsp/util/SpectrumAnalyzer.hpp>
#include <gtest/gtest.h>
#include <numbers>

namespace {

template <std::size_t FFTSize>
std::array<float, FFTSize> sineFrame(std::size_t bin, float amplitude = 1.0f) {
    std::array<float, FFTSize> frame {};
    for (std::size_t n = 0; n < FFTSize; ++n) {
        const double phase = 2.0 * std::numbers::pi * static_cast<double>(bin * n) /
                             static_cast<double>(FFTSize);
        frame[n] = amplitude * static_cast<float>(std::sin(phase));
    }
    return frame;
}

} // namespace

TEST(SpectrumAnalyzer, InitialStateAndBinCount) {
    constexpr std::size_t kSize = 256;
    dsp::SpectrumAnalyzer<kSize> analyzer;

    EXPECT_EQ(dsp::SpectrumAnalyzer<kSize>::fftSize, kSize);
    EXPECT_EQ(dsp::SpectrumAnalyzer<kSize>::numBins, kSize / 2);
    const auto mags = analyzer.getMagnitudesDb();
    EXPECT_EQ(mags.size(), kSize / 2);

    for (std::size_t k = 0; k < mags.size(); ++k) {
        EXPECT_FLOAT_EQ(mags[k], dsp::SpectrumAnalyzer<kSize>::noiseFloorDb) << "bin " << k;
    }
}

TEST(SpectrumAnalyzer, ResetRestoresNoiseFloor) {
    constexpr std::size_t kSize = 256;
    dsp::SpectrumAnalyzer<kSize> analyzer;
    analyzer.processFrame(sineFrame<kSize>(16, 1.0f), 0.99f);
    ASSERT_GT(analyzer.getMagnitudesDb()[16], -10.0f);

    analyzer.reset();
    for (float db : analyzer.getMagnitudesDb()) {
        EXPECT_FLOAT_EQ(db, dsp::SpectrumAnalyzer<kSize>::noiseFloorDb);
    }
}

TEST(SpectrumAnalyzer, SilenceDropsToNoiseFloor) {
    constexpr std::size_t kSize = 256;
    dsp::SpectrumAnalyzer<kSize> analyzer;
    const std::array<float, kSize> silence {};

    analyzer.processFrame(silence, 0.0f);

    const auto mags = analyzer.getMagnitudesDb();
    for (std::size_t k = 0; k < mags.size(); ++k) {
        EXPECT_NEAR(mags[k], -120.0f, 1e-4f) << "bin " << k;
    }
}

TEST(SpectrumAnalyzer, PureSinePeaksAtExpectedBinNearZeroDb) {
    constexpr std::size_t kSize = 512;
    constexpr std::size_t kTargetBin = 32;
    dsp::SpectrumAnalyzer<kSize> analyzer;

    const auto frame = sineFrame<kSize>(kTargetBin, 1.0f);
    analyzer.processFrame(frame, 0.0f);

    const auto mags = analyzer.getMagnitudesDb();
    const auto max_it = std::max_element(mags.begin(), mags.end());
    const auto peak_bin = static_cast<std::size_t>(std::distance(mags.begin(), max_it));

    EXPECT_EQ(peak_bin, kTargetBin);
    EXPECT_NEAR(mags[kTargetBin], 0.0f, 0.1f);

    for (std::size_t k = 0; k < mags.size(); ++k) {
        const std::size_t dist = (k > kTargetBin) ? (k - kTargetBin) : (kTargetBin - k);
        if (dist >= 8) {
            EXPECT_LT(mags[k], -40.0f) << "bin " << k;
        }
    }
}

TEST(SpectrumAnalyzer, AmplitudeScalingReflectsInDb) {
    constexpr std::size_t kSize = 512;
    constexpr std::size_t kTargetBin = 24;

    dsp::SpectrumAnalyzer<kSize> full_scale;
    full_scale.processFrame(sineFrame<kSize>(kTargetBin, 1.0f), 0.0f);

    dsp::SpectrumAnalyzer<kSize> half_scale;
    half_scale.processFrame(sineFrame<kSize>(kTargetBin, 0.5f), 0.0f);

    const float diff =
        half_scale.getMagnitudesDb()[kTargetBin] - full_scale.getMagnitudesDb()[kTargetBin];
    EXPECT_NEAR(diff, static_cast<float>(20.0 * std::log10(0.5)), 0.05f);
}

TEST(SpectrumAnalyzer, InstantAttackAndExponentialRelease) {
    constexpr std::size_t kSize = 256;
    constexpr std::size_t kTargetBin = 16;
    const auto tone = sineFrame<kSize>(kTargetBin, 1.0f);
    const std::array<float, kSize> silence {};

    dsp::SpectrumAnalyzer<kSize> analyzer;
    analyzer.processFrame(silence, 0.0f);
    ASSERT_NEAR(analyzer.getMagnitudesDb()[kTargetBin], -120.0f, 1e-4f);

    // Attack is instant even with a very slow release coefficient.
    analyzer.processFrame(tone, 0.99f);
    const float peak = analyzer.getMagnitudesDb()[kTargetBin];
    EXPECT_NEAR(peak, 0.0f, 0.1f);

    // Exponential release blends toward the noise floor (-120 dB).
    constexpr float kRelease = 0.85f;
    analyzer.processFrame(silence, kRelease);
    const float expected_after_one = kRelease * peak + (1.0f - kRelease) * (-120.0f);
    EXPECT_NEAR(analyzer.getMagnitudesDb()[kTargetBin], expected_after_one, 1e-3f);

    // releaseCoeff = 1.0 holds the value indefinitely.
    const float held = analyzer.getMagnitudesDb()[kTargetBin];
    analyzer.processFrame(silence, 1.0f);
    EXPECT_FLOAT_EQ(analyzer.getMagnitudesDb()[kTargetBin], held);

    // releaseCoeff = 0.0 drops immediately to the floor.
    analyzer.processFrame(silence, 0.0f);
    EXPECT_NEAR(analyzer.getMagnitudesDb()[kTargetBin], -120.0f, 1e-4f);
}

TEST(SpectrumAnalyzer, DefaultFftSize2048) {
    dsp::SpectrumAnalyzer<> analyzer;
    EXPECT_EQ(dsp::SpectrumAnalyzer<>::numBins, 1024U);

    constexpr std::size_t kTargetBin = 64;
    const auto frame = sineFrame<2048>(kTargetBin, 1.0f);
    analyzer.processFrame(frame, 0.0f);

    const auto mags = analyzer.getMagnitudesDb();
    const auto max_it = std::max_element(mags.begin(), mags.end());
    EXPECT_EQ(static_cast<std::size_t>(std::distance(mags.begin(), max_it)), kTargetBin);
    EXPECT_NEAR(mags[kTargetBin], 0.0f, 0.1f);
}
