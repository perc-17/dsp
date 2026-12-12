#include <array>
#include <cmath>
#include <dsp/distortion/Bitcrusher.hpp>
#include <dsp/distortion/SoftClipper.hpp>
#include <dsp/reverb/FDNReverb.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numbers>
#include <vector>

namespace {

template <typename Sample>
double rmsStereo(const std::vector<Sample>& left,
                 const std::vector<Sample>& right,
                 std::size_t begin,
                 std::size_t end) {
    double sumSq = 0.0;
    for (std::size_t i = begin; i < end; ++i) {
        const double l = static_cast<double>(left[i]);
        const double r = static_cast<double>(right[i]);
        sumSq += l * l + r * r;
    }
    const std::size_t count = (end > begin) ? (2 * (end - begin)) : 1;
    return std::sqrt(sumSq / static_cast<double>(count));
}

} // namespace

TEST(FDNReverb, DefaultStateAndNoexcept) {
    using Reverb = dsp::FDNReverb<double>;
    auto rev = std::make_unique<Reverb>();
    auto cb = [](std::array<double, Reverb::channelCount>&) noexcept {};

    static_assert(Reverb::channelCount == 8);
    static_assert(Reverb::maxDelaySize == 8192);
    static_assert(Reverb::maxAllpassSize == 2048);

    static_assert(noexcept(rev->prepare(48000.0)));
    static_assert(noexcept(rev->reset()));
    static_assert(noexcept(rev->setDecayTime(2.0)));
    static_assert(noexcept(rev->setDamping(6000.0)));
    static_assert(noexcept(rev->setModulation(0.5, 8.0)));
    static_assert(noexcept(rev->setDiffusion(0.5)));
    static_assert(noexcept(rev->setFrozen(false)));
    static_assert(noexcept(rev->processStereo(0.0, 0.0)));
    static_assert(noexcept(rev->processStereo(0.0, 0.0, cb)));
    static_assert(noexcept(rev->sampleRate()));
    static_assert(noexcept(rev->decayTime()));
    static_assert(noexcept(rev->damping()));
    static_assert(noexcept(rev->modulationRate()));
    static_assert(noexcept(rev->modulationDepth()));
    static_assert(noexcept(rev->diffusion()));
    static_assert(noexcept(rev->frozen()));

    EXPECT_DOUBLE_EQ(rev->sampleRate(), Reverb::defaultSampleRate);
    EXPECT_DOUBLE_EQ(rev->decayTime(), Reverb::defaultDecaySeconds);
    EXPECT_DOUBLE_EQ(rev->damping(), Reverb::defaultDampingHz);
    EXPECT_DOUBLE_EQ(rev->modulationRate(), Reverb::defaultModRateHz);
    EXPECT_DOUBLE_EQ(rev->modulationDepth(), Reverb::defaultModDepthSamples);
    EXPECT_DOUBLE_EQ(rev->diffusion(), Reverb::defaultDiffusion);
    EXPECT_FALSE(rev->frozen());

    auto custom = std::make_unique<dsp::FDNReverb<float, 1024, 256>>(96000.0);
    EXPECT_DOUBLE_EQ(custom->sampleRate(), 96000.0);

    for (double badRate : {0.0,
                           -48000.0,
                           std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
        auto fallback = std::make_unique<dsp::FDNReverb<float, 1024, 256>>(badRate);
        EXPECT_DOUBLE_EQ(fallback->sampleRate(), Reverb::defaultSampleRate);
    }
}

TEST(FDNReverb, SettersClampAndIgnoreNonFinite) {
    using Reverb = dsp::FDNReverb<double, 1024, 256>;
    auto rev = std::make_unique<Reverb>(48000.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // prepare() ignores invalid sample rates.
    rev->prepare(44100.0);
    EXPECT_DOUBLE_EQ(rev->sampleRate(), 44100.0);
    rev->prepare(0.0);
    rev->prepare(-1000.0);
    rev->prepare(nan);
    rev->prepare(inf);
    EXPECT_DOUBLE_EQ(rev->sampleRate(), 44100.0);

    // setDecayTime()
    rev->setDecayTime(0.01);
    EXPECT_DOUBLE_EQ(rev->decayTime(), Reverb::minDecaySeconds);
    rev->setDecayTime(999.0);
    EXPECT_DOUBLE_EQ(rev->decayTime(), Reverb::maxDecaySeconds);
    rev->setDecayTime(3.5);
    rev->setDecayTime(nan);
    rev->setDecayTime(inf);
    rev->setDecayTime(-inf);
    EXPECT_DOUBLE_EQ(rev->decayTime(), 3.5);

    // setDamping()
    rev->setDamping(10.0);
    EXPECT_DOUBLE_EQ(rev->damping(), Reverb::minDampingHz);
    rev->setDamping(50000.0);
    EXPECT_DOUBLE_EQ(rev->damping(), 0.49 * 44100.0);
    rev->setDamping(4200.0);
    rev->setDamping(nan);
    rev->setDamping(inf);
    EXPECT_DOUBLE_EQ(rev->damping(), 4200.0);

    // Very low sample rate where 0.49 * sampleRate < minDampingHz must stay valid.
    rev->prepare(100.0);
    rev->setDamping(500.0);
    EXPECT_DOUBLE_EQ(rev->damping(), 49.0);
    rev->prepare(48000.0);

    // setModulation() ignores non-finite arguments independently and clamps safely.
    rev->setModulation(-5.0, -10.0);
    EXPECT_DOUBLE_EQ(rev->modulationRate(), Reverb::minModRateHz);
    EXPECT_DOUBLE_EQ(rev->modulationDepth(), 0.0);

    rev->setModulation(99.0, 100000.0);
    EXPECT_DOUBLE_EQ(rev->modulationRate(), Reverb::maxModRateHz);
    EXPECT_GT(rev->modulationDepth(), 0.0);
    EXPECT_LT(rev->modulationDepth(), static_cast<double>(Reverb::maxDelaySize));

    rev->setModulation(1.5, 6.0);
    rev->setModulation(nan, 10.0);
    EXPECT_DOUBLE_EQ(rev->modulationRate(), 1.5);
    EXPECT_DOUBLE_EQ(rev->modulationDepth(), 10.0);

    rev->setModulation(2.5, nan);
    EXPECT_DOUBLE_EQ(rev->modulationRate(), 2.5);
    EXPECT_DOUBLE_EQ(rev->modulationDepth(), 10.0);

    // setDiffusion()
    rev->setDiffusion(-0.5);
    EXPECT_DOUBLE_EQ(rev->diffusion(), Reverb::minDiffusion);
    rev->setDiffusion(0.99);
    EXPECT_DOUBLE_EQ(rev->diffusion(), Reverb::maxDiffusion);
    rev->setDiffusion(0.42);
    rev->setDiffusion(nan);
    rev->setDiffusion(inf);
    EXPECT_DOUBLE_EQ(rev->diffusion(), 0.42);

    // setFrozen()
    rev->setFrozen(true);
    EXPECT_TRUE(rev->frozen());
    rev->setFrozen(false);
    EXPECT_FALSE(rev->frozen());
}

TEST(FDNReverb, ImpulseResponseProducesDecorrelatedStereoTail) {
    auto rev = std::make_unique<dsp::FDNReverb<double>>(48000.0);
    rev->setDecayTime(1.0);
    rev->setDamping(12000.0);
    rev->setDiffusion(0.6);

    constexpr std::size_t kSamples = 48000;
    std::vector<double> outL(kSamples, 0.0);
    std::vector<double> outR(kSamples, 0.0);

    double diffEnergy = 0.0;
    for (std::size_t n = 0; n < kSamples; ++n) {
        const double in = (n == 0) ? 1.0 : 0.0;
        const auto [l, r] = rev->processStereo(in, in);
        ASSERT_TRUE(std::isfinite(l));
        ASSERT_TRUE(std::isfinite(r));
        outL[n] = l;
        outR[n] = r;
        const double d = l - r;
        diffEnergy += d * d;
    }

    const double earlyRms = rmsStereo(outL, outR, 1000, 12000);
    const double lateRms = rmsStereo(outL, outR, 36000, 48000);

    EXPECT_GT(earlyRms, 1e-4);
    EXPECT_LT(lateRms, earlyRms * 0.25);
    // Identical mono input (inL == inR) must still produce decorrelated stereo L != R.
    EXPECT_GT(diffEnergy, 1e-3);
}

TEST(FDNReverb, DecayTimeControlsTailLength) {
    auto shortRev = std::make_unique<dsp::FDNReverb<double>>(48000.0);
    auto longRev = std::make_unique<dsp::FDNReverb<double>>(48000.0);

    shortRev->setDecayTime(0.3);
    longRev->setDecayTime(6.0);
    shortRev->setDamping(18000.0);
    longRev->setDamping(18000.0);
    shortRev->setModulation(0.0, 0.0);
    longRev->setModulation(0.0, 0.0);

    constexpr std::size_t kSamples = 36000; // 0.75 s at 48 kHz
    std::vector<double> shortL(kSamples), shortR(kSamples);
    std::vector<double> longL(kSamples), longR(kSamples);

    for (std::size_t n = 0; n < kSamples; ++n) {
        const double in = (n < 64) ? std::sin(2.0 * std::numbers::pi * 440.0 * n / 48000.0) : 0.0;
        std::tie(shortL[n], shortR[n]) = shortRev->processStereo(in, in);
        std::tie(longL[n], longR[n]) = longRev->processStereo(in, in);
    }

    const double shortLateRms = rmsStereo(shortL, shortR, 24000, 36000);
    const double longLateRms = rmsStereo(longL, longR, 24000, 36000);
    const double shortEarlyRms = rmsStereo(shortL, shortR, 2000, 8000);

    EXPECT_GT(longLateRms, shortLateRms * 10.0);
    EXPECT_LT(shortLateRms, shortEarlyRms * 0.05);
}

TEST(FDNReverb, DampingAttenuatesHighFrequenciesMoreThanLow) {
    constexpr double kSampleRate = 48000.0;
    constexpr std::size_t kBurst = 256;
    constexpr std::size_t kTotal = 24000;

    auto measureTailRms = [&](double dampingHz, double freqHz) {
        auto rev = std::make_unique<dsp::FDNReverb<double>>(kSampleRate);
        rev->setDecayTime(3.0);
        rev->setDamping(dampingHz);
        rev->setModulation(0.0, 0.0);

        std::vector<double> outL(kTotal), outR(kTotal);
        for (std::size_t n = 0; n < kTotal; ++n) {
            const double x =
                (n < kBurst) ? std::sin(2.0 * std::numbers::pi * freqHz * n / kSampleRate) : 0.0;
            std::tie(outL[n], outR[n]) = rev->processStereo(x, x);
        }
        return rmsStereo(outL, outR, 12000, kTotal);
    };

    const double hfDark = measureTailRms(600.0, 12000.0);
    const double hfBright = measureTailRms(18000.0, 12000.0);
    const double lfDark = measureTailRms(600.0, 200.0);
    const double lfBright = measureTailRms(18000.0, 200.0);

    EXPECT_LT(hfDark, hfBright * 0.1);
    EXPECT_GT(lfDark / lfBright, 0.4);
}

TEST(FDNReverb, FreezeSustainsEnergyMutesInputAndResumesUpdatedDecay) {
    constexpr double kSampleRate = 48000.0;
    auto frozenSilence = std::make_unique<dsp::FDNReverb<double>>(kSampleRate);
    auto frozenLoud = std::make_unique<dsp::FDNReverb<double>>(kSampleRate);

    for (auto* rev : {frozenSilence.get(), frozenLoud.get()}) {
        rev->setDecayTime(2.0);
        rev->setDamping(3000.0);
        rev->setModulation(0.0, 0.0);
    }

    // Excite both identically with a 440 Hz burst and let it enter the FDN.
    for (std::size_t n = 0; n < 6000; ++n) {
        const double x =
            (n < 512) ? std::sin(2.0 * std::numbers::pi * 440.0 * n / kSampleRate) : 0.0;
        (void)frozenSilence->processStereo(x, x);
        (void)frozenLoud->processStereo(x, x);
    }

    frozenSilence->setFrozen(true);
    frozenLoud->setFrozen(true);

    // Updating decay time while frozen must not collapse the frozen loop.
    frozenSilence->setDecayTime(0.2);

    constexpr std::size_t kFrozenSamples = 48000; // 1.0 s frozen
    std::vector<double> outL(kFrozenSamples), outR(kFrozenSamples);
    for (std::size_t n = 0; n < kFrozenSamples; ++n) {
        const auto [l0, r0] = frozenSilence->processStereo(0.0, 0.0);
        const double loudIn = (n == 100) ? 100.0 : 0.0;
        const auto [l1, r1] = frozenLoud->processStereo(loudIn, -loudIn);

        // Input injection is muted while frozen, and setDecayTime() did not alter frozen gains.
        EXPECT_DOUBLE_EQ(l0, l1);
        EXPECT_DOUBLE_EQ(r0, r1);
        outL[n] = l0;
        outR[n] = r0;
    }

    const double earlyFrozenRms = rmsStereo(outL, outR, 0, 12000);
    const double lateFrozenRms = rmsStereo(outL, outR, 36000, kFrozenSamples);
    EXPECT_GT(earlyFrozenRms, 1e-3);
    // Unitary Hadamard + g_i = 1.0 + damping bypass keeps energy steady (only 10 Hz DCBlocker).
    EXPECT_GT(lateFrozenRms, earlyFrozenRms * 0.85);
    EXPECT_LT(lateFrozenRms, earlyFrozenRms * 1.15);

    // Unfreezing resumes normal decay with the 0.2 s decay time set while frozen.
    frozenSilence->setFrozen(false);
    std::vector<double> unfreezeL(24000), unfreezeR(24000);
    for (std::size_t n = 0; n < unfreezeL.size(); ++n) {
        std::tie(unfreezeL[n], unfreezeR[n]) = frozenSilence->processStereo(0.0, 0.0);
    }
    const double unfreezeLateRms = rmsStereo(unfreezeL, unfreezeR, 18000, 24000);
    EXPECT_LT(unfreezeLateRms, lateFrozenRms * 0.05);
}

TEST(FDNReverb, FeedbackCallbackControlsRecirculationAndSupportsSoupChain) {
    // Zeroing the feedback vector kills recirculation after one delay pass.
    {
        auto rev = std::make_unique<dsp::FDNReverb<double>>(48000.0);
        rev->setDecayTime(10.0);
        rev->setModulation(0.0, 0.0);

        std::size_t calls = 0;
        auto killFeedback = [&](std::array<double, 8>& fb) noexcept {
            ++calls;
            fb.fill(0.0);
        };

        std::vector<double> outL(16000), outR(16000);
        for (std::size_t n = 0; n < outL.size(); ++n) {
            const double x = (n == 0) ? 1.0 : 0.0;
            std::tie(outL[n], outR[n]) = rev->processStereo(x, x, killFeedback);
        }

        EXPECT_EQ(calls, outL.size());
        // First pass through input allpasses + single FDN delay produces output.
        EXPECT_GT(rmsStereo(outL, outR, 1000, 7000), 1e-4);
        // Without feedback recirculation, tail dies cleanly after the longest delay + allpasses.
        EXPECT_LT(rmsStereo(outL, outR, 10000, 16000), 1e-4);
    }

    // Soup-mode integration: SoftClipper + Bitcrusher directly inside the feedback loop.
    {
        auto cleanRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);
        auto soupRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);

        dsp::SoftClipper<float> clipper(2.5f);
        std::array<dsp::Bitcrusher<float>, 8> crushers;
        for (auto& c : crushers)
            c.setDownsampleFactor(4.0);

        auto soupInsert = [&](std::array<float, 8>& fb) noexcept {
            for (std::size_t i = 0; i < fb.size(); ++i) {
                fb[i] = clipper.processSample(crushers[i].processSample(fb[i]));
            }
        };

        double diffSq = 0.0;
        for (int n = 0; n < 12000; ++n) {
            const float x = (n < 128) ? 0.8f * std::sin(0.1f * static_cast<float>(n)) : 0.0f;
            const auto [cL, cR] = cleanRev->processStereo(x, x);
            const auto [sL, sR] = soupRev->processStereo(x, x, soupInsert);
            ASSERT_TRUE(std::isfinite(sL));
            ASSERT_TRUE(std::isfinite(sR));
            EXPECT_LT(std::abs(sL), 10.0f);
            EXPECT_LT(std::abs(sR), 10.0f);
            diffSq += static_cast<double>((cL - sL) * (cL - sL) + (cR - sR) * (cR - sR));
        }
        EXPECT_GT(diffSq, 1e-2);
    }
}

TEST(FDNReverb, ModulationAltersTailSafely) {
    auto staticRev = std::make_unique<dsp::FDNReverb<double>>(48000.0);
    auto modRev = std::make_unique<dsp::FDNReverb<double>>(48000.0);

    staticRev->setModulation(0.0, 0.0);
    modRev->setModulation(2.0, 24.0);

    double diffSq = 0.0;
    for (int n = 0; n < 16000; ++n) {
        const double x = (n == 0) ? 1.0 : 0.0;
        const auto [sL, sR] = staticRev->processStereo(x, x);
        const auto [mL, mR] = modRev->processStereo(x, x);
        ASSERT_TRUE(std::isfinite(mL));
        ASSERT_TRUE(std::isfinite(mR));
        diffSq += (sL - mL) * (sL - mL) + (sR - mR) * (sR - mR);
    }
    EXPECT_GT(diffSq, 1e-4);
}

TEST(FDNReverb, BufferProcessMatchesSampleBySample) {
    constexpr std::size_t kLen = 4096;
    std::vector<float> inL(kLen), inR(kLen);
    for (std::size_t i = 0; i < kLen; ++i) {
        inL[i] = (i < 64) ? std::sin(0.07f * static_cast<float>(i)) : 0.0f;
        inR[i] = (i < 64) ? std::cos(0.09f * static_cast<float>(i)) : 0.0f;
    }

    // Standard overloads (no callback).
    {
        auto sampleRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);
        auto inPlaceRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);
        auto outOfPlaceRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);

        std::vector<float> expL(kLen), expR(kLen);
        for (std::size_t i = 0; i < kLen; ++i) {
            std::tie(expL[i], expR[i]) = sampleRev->processStereo(inL[i], inR[i]);
        }

        std::vector<float> ipL = inL, ipR = inR;
        inPlaceRev->process(ipL, ipR);

        std::vector<float> oopL(kLen), oopR(kLen);
        outOfPlaceRev->process(inL, inR, oopL, oopR);

        for (std::size_t i = 0; i < kLen; ++i) {
            EXPECT_FLOAT_EQ(ipL[i], expL[i]) << "i=" << i;
            EXPECT_FLOAT_EQ(ipR[i], expR[i]) << "i=" << i;
            EXPECT_FLOAT_EQ(oopL[i], expL[i]) << "i=" << i;
            EXPECT_FLOAT_EQ(oopR[i], expR[i]) << "i=" << i;
        }
    }

    // Callback overloads.
    {
        auto sampleRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);
        auto inPlaceRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);
        auto outOfPlaceRev = std::make_unique<dsp::FDNReverb<float>>(48000.0);
        auto scaleCb = [](std::array<float, 8>& fb) noexcept {
            for (float& s : fb)
                s *= 0.85f;
        };

        std::vector<float> expL(kLen), expR(kLen);
        for (std::size_t i = 0; i < kLen; ++i) {
            std::tie(expL[i], expR[i]) = sampleRev->processStereo(inL[i], inR[i], scaleCb);
        }

        std::vector<float> ipL = inL, ipR = inR;
        inPlaceRev->process(ipL, ipR, scaleCb);

        std::vector<float> oopL(kLen), oopR(kLen);
        outOfPlaceRev->process(inL, inR, oopL, oopR, scaleCb);

        for (std::size_t i = 0; i < kLen; ++i) {
            EXPECT_FLOAT_EQ(ipL[i], expL[i]) << "i=" << i;
            EXPECT_FLOAT_EQ(ipR[i], expR[i]) << "i=" << i;
            EXPECT_FLOAT_EQ(oopL[i], expL[i]) << "i=" << i;
            EXPECT_FLOAT_EQ(oopR[i], expR[i]) << "i=" << i;
        }
    }
}

TEST(FDNReverb, ResetClearsStateAndPreservesConfig) {
    auto rev = std::make_unique<dsp::FDNReverb<double>>(48000.0);
    auto fresh = std::make_unique<dsp::FDNReverb<double>>(48000.0);

    for (auto* r : {rev.get(), fresh.get()}) {
        r->setDecayTime(4.5);
        r->setDamping(3500.0);
        r->setModulation(1.2, 14.0);
        r->setDiffusion(0.65);
    }

    // Excite rev with audio.
    for (int n = 0; n < 5000; ++n) {
        (void)rev->processStereo((n < 100) ? 1.0 : 0.0, (n < 100) ? -0.5 : 0.0);
    }

    rev->reset();

    // Config stays intact.
    EXPECT_DOUBLE_EQ(rev->sampleRate(), 48000.0);
    EXPECT_DOUBLE_EQ(rev->decayTime(), 4.5);
    EXPECT_DOUBLE_EQ(rev->damping(), 3500.0);
    EXPECT_DOUBLE_EQ(rev->modulationRate(), 1.2);
    EXPECT_DOUBLE_EQ(rev->modulationDepth(), 14.0);
    EXPECT_DOUBLE_EQ(rev->diffusion(), 0.65);
    EXPECT_FALSE(rev->frozen());

    // Silence in -> exact silence out.
    for (int n = 0; n < 5000; ++n) {
        const auto [l, r] = rev->processStereo(0.0, 0.0);
        EXPECT_DOUBLE_EQ(l, 0.0);
        EXPECT_DOUBLE_EQ(r, 0.0);
    }

    // Re-reset restores LFO phases too -> matches freshly constructed reverb bit-for-bit.
    rev->reset();
    for (int n = 0; n < 4000; ++n) {
        const double x = (n == 0) ? 1.0 : 0.0;
        const auto [l1, r1] = rev->processStereo(x, -x);
        const auto [l2, r2] = fresh->processStereo(x, -x);
        EXPECT_DOUBLE_EQ(l1, l2) << "n=" << n;
        EXPECT_DOUBLE_EQ(r1, r2) << "n=" << n;
    }
}

TEST(FDNReverb, NonFiniteInputAndCallbackSafety) {
    auto rev = std::make_unique<dsp::FDNReverb<float>>(48000.0);
    for (int n = 0; n < 3000; ++n) {
        (void)rev->processStereo((n == 0) ? 1.0f : 0.0f, (n == 0) ? 1.0f : 0.0f);
    }

    // Non-finite input resets and returns {0, 0}.
    const auto [nanL, nanR] = rev->processStereo(std::numeric_limits<float>::quiet_NaN(), 0.0f);
    EXPECT_FLOAT_EQ(nanL, 0.0f);
    EXPECT_FLOAT_EQ(nanR, 0.0f);

    for (int n = 0; n < 2000; ++n) {
        const auto [l, r] = rev->processStereo(0.0f, 0.0f);
        EXPECT_FLOAT_EQ(l, 0.0f);
        EXPECT_FLOAT_EQ(r, 0.0f);
    }

    // Non-finite input while frozen does not destroy the frozen tail.
    for (int n = 0; n < 5000; ++n) {
        const float x = (n < 256) ? std::sin(0.08f * static_cast<float>(n)) : 0.0f;
        (void)rev->processStereo(x, x);
    }
    rev->setFrozen(true);
    (void)rev->processStereo(std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity());
    double frozenEnergy = 0.0;
    for (int n = 0; n < 4000; ++n) {
        const auto [l, r] = rev->processStereo(0.0f, 0.0f);
        ASSERT_TRUE(std::isfinite(l));
        ASSERT_TRUE(std::isfinite(r));
        frozenEnergy += static_cast<double>(l * l + r * r);
    }
    EXPECT_GT(frozenEnergy, 1e-3);

    // Non-finite values injected by onFeedback never poison subsequent samples.
    rev->setFrozen(false);
    auto poison = [](std::array<float, 8>& fb) noexcept {
        fb[0] = std::numeric_limits<float>::quiet_NaN();
        fb[1] = std::numeric_limits<float>::infinity();
    };
    const auto [pL, pR] = rev->processStereo(0.5f, 0.5f, poison);
    EXPECT_TRUE(std::isfinite(pL));
    EXPECT_TRUE(std::isfinite(pR));

    for (int n = 0; n < 4000; ++n) {
        const auto [l, r] = rev->processStereo(0.0f, 0.0f);
        ASSERT_TRUE(std::isfinite(l));
        ASSERT_TRUE(std::isfinite(r));
    }
}

TEST(FDNReverb, SampleRateScalingPreservesDecayTime) {
    auto measureRatio = [](double sampleRate) {
        auto rev = std::make_unique<dsp::FDNReverb<double, 16384, 4096>>(sampleRate);
        rev->setDecayTime(0.6);
        rev->setDamping(16000.0);
        rev->setModulation(0.0, 0.0);

        const std::size_t burstSamples = static_cast<std::size_t>(0.005 * sampleRate);
        const std::size_t totalSamples = static_cast<std::size_t>(0.5 * sampleRate);
        const std::size_t earlyBegin = static_cast<std::size_t>(0.08 * sampleRate);
        const std::size_t earlyEnd = static_cast<std::size_t>(0.18 * sampleRate);
        const std::size_t lateBegin = static_cast<std::size_t>(0.38 * sampleRate);
        const std::size_t lateEnd = static_cast<std::size_t>(0.48 * sampleRate);

        std::vector<double> outL(totalSamples), outR(totalSamples);
        for (std::size_t n = 0; n < totalSamples; ++n) {
            const double x = (n < burstSamples)
                                 ? std::sin(2.0 * std::numbers::pi * 500.0 * n / sampleRate)
                                 : 0.0;
            std::tie(outL[n], outR[n]) = rev->processStereo(x, x);
        }

        const double earlyRms = rmsStereo(outL, outR, earlyBegin, earlyEnd);
        const double lateRms = rmsStereo(outL, outR, lateBegin, lateEnd);
        return lateRms / earlyRms;
    };

    const double ratio48k = measureRatio(48000.0);
    const double ratio96k = measureRatio(96000.0);

    // Over 0.3 s at RT60 = 0.6 s, expected amplitude ratio is 10^(-3 * 0.3 / 0.6) = 10^(-1.5) ≈
    // 0.0316.
    EXPECT_GT(ratio48k, 0.01);
    EXPECT_LT(ratio48k, 0.08);
    EXPECT_NEAR(ratio96k, ratio48k, ratio48k * 0.35);
}

TEST(FDNReverb, FreezeStaysBoundedAtNyquist) {
    // Nyquist excitation (+1, -1) tests the worst-case gain of the DC blocker:
    // with (1 + R)/2 normalization, |H(e^{j*pi})| == 1.0 so long freeze cannot grow.
    auto rev = std::make_unique<dsp::FDNReverb<double>>(48000.0);
    rev->setDecayTime(5.0);
    rev->setDamping(20000.0);
    rev->setModulation(0.0, 0.0);

    for (int n = 0; n < 4000; ++n) {
        const double x = (n < 256) ? ((n % 2 == 0) ? 0.5 : -0.5) : 0.0;
        (void)rev->processStereo(x, -x);
    }

    rev->setFrozen(true);

    // Measure early vs late RMS over 5 seconds (240,000 samples) of continuous freeze.
    constexpr std::size_t kWindow = 12000;
    constexpr std::size_t kTotal = 240000;
    double earlySumSq = 0.0;
    double lateSumSq = 0.0;
    double peak = 0.0;

    for (std::size_t n = 0; n < kTotal; ++n) {
        const auto [l, r] = rev->processStereo(0.0, 0.0);
        ASSERT_TRUE(std::isfinite(l));
        ASSERT_TRUE(std::isfinite(r));
        peak = std::max({peak, std::abs(l), std::abs(r)});
        if (n < kWindow) {
            earlySumSq += l * l + r * r;
        } else if (n >= kTotal - kWindow) {
            lateSumSq += l * l + r * r;
        }
    }

    const double earlyRms = std::sqrt(earlySumSq / static_cast<double>(2 * kWindow));
    const double lateRms = std::sqrt(lateSumSq / static_cast<double>(2 * kWindow));
    EXPECT_GT(earlyRms, 1e-3);
    EXPECT_LE(lateRms, earlyRms * 1.05);
    EXPECT_GT(lateRms, earlyRms * 0.85);
    EXPECT_LT(peak, 2.0);
}

TEST(FDNReverb, UnfreezeDoesNotLeakStaleAllpassTail) {
    auto rev = std::make_unique<dsp::FDNReverb<double>>(48000.0);
    rev->setDiffusion(0.75);
    rev->setModulation(0.0, 0.0);

    // Inject a loud impulse into the input allpasses, then immediately freeze.
    (void)rev->processStereo(1.0, 1.0);
    rev->setFrozen(true);

    // Run frozen with feedback zeroed so only input-allpass contents could later emerge.
    auto zeroFb = [](std::array<double, 8>& fb) noexcept { fb.fill(0.0); };
    for (int n = 0; n < 24000; ++n) {
        (void)rev->processStereo(0.0, 0.0, zeroFb);
    }

    // Unfreeze with silence: input allpasses drained during freeze, so no stale burst leaks out.
    rev->setFrozen(false);
    double maxLeak = 0.0;
    for (int n = 0; n < 12000; ++n) {
        const auto [l, r] = rev->processStereo(0.0, 0.0, zeroFb);
        maxLeak = std::max({maxLeak, std::abs(l), std::abs(r)});
    }
    EXPECT_LT(maxLeak, 1e-6);
}
