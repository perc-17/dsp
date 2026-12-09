#include <cmath>
#include <cstddef>
#include <dsp/filter/FilterDesign.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {

using dsp::Biquad;
using dsp::FilterChain;
using dsp::filter::BiquadCoefficients;
using dsp::filter::DesignedBand;
using dsp::filter::FilterType;

constexpr double kSampleRate = 48000.0;
constexpr double kCutoff = 1000.0;
constexpr double kQ = 1.0 / std::numbers::sqrt2;
constexpr double kDbGain = 6.0;
constexpr double kTolerance = 1e-4;

double linearGain(double db_gain) {
    return std::pow(10.0, db_gain / 20.0);
}

template <typename Filter>
double steadyDc(Filter& filter) {
    double output = 0.0;
    for (int i = 0; i < 20000; ++i) {
        output = filter.processSample(1.0);
    }
    return output;
}

template <typename Filter>
double steadyNyquist(Filter& filter) {
    double input = 0.0;
    double output = 0.0;
    for (int i = 0; i < 20000; ++i) {
        input = (i % 2 == 0) ? 1.0 : -1.0;
        output = filter.processSample(input);
    }
    return output / input;
}

template <typename Filter>
double steadySineGain(Filter& filter, double frequency) {
    const double omega = 2.0 * std::numbers::pi * frequency / kSampleRate;
    const int period = static_cast<int>(std::lround(kSampleRate / frequency));
    const int warmup = period * 400;
    const int measured = period * 40;

    for (int n = 0; n < warmup; ++n) {
        (void)filter.processSample(std::sin(omega * n));
    }

    double sum_sin = 0.0;
    double sum_cos = 0.0;
    for (int i = 0; i < measured; ++i) {
        const int n = warmup + i;
        const double output = filter.processSample(std::sin(omega * n));
        sum_sin += output * std::sin(omega * n);
        sum_cos += output * std::cos(omega * n);
    }

    return 2.0 * std::hypot(sum_sin, sum_cos) / static_cast<double>(measured);
}

testing::AssertionResult invalidArgument(const char* expected_message, auto&& design) {
    try {
        (void)design();
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()) != expected_message) {
            return testing::AssertionFailure()
                   << "message \"" << error.what() << "\", expected \"" << expected_message << "\"";
        }
        return testing::AssertionSuccess();
    } catch (const std::exception& error) {
        return testing::AssertionFailure() << "threw \"" << error.what() << "\"";
    }

    return testing::AssertionFailure() << "did not throw";
}

} // namespace

TEST(FilterDesign, Lowpass) {
    auto dc = dsp::filter::biquad<double>(FilterType::Lowpass, kSampleRate, kCutoff, kQ);
    auto cutoff = dsp::filter::biquad<double>(FilterType::Lowpass, kSampleRate, kCutoff, kQ);
    auto nyquist = dsp::filter::biquad<double>(FilterType::Lowpass, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(dc), 1.0, kTolerance);
    EXPECT_NEAR(steadySineGain(cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 0.0, kTolerance);
}

TEST(FilterDesign, Highpass) {
    auto dc = dsp::filter::biquad<double>(FilterType::Highpass, kSampleRate, kCutoff, kQ);
    auto cutoff = dsp::filter::biquad<double>(FilterType::Highpass, kSampleRate, kCutoff, kQ);
    auto nyquist = dsp::filter::biquad<double>(FilterType::Highpass, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(dc), 0.0, kTolerance);
    EXPECT_NEAR(steadySineGain(cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 1.0, kTolerance);
}

TEST(FilterDesign, Bandpass) {
    auto dc = dsp::filter::biquad<double>(FilterType::Bandpass, kSampleRate, kCutoff, kQ);
    auto center = dsp::filter::biquad<double>(FilterType::Bandpass, kSampleRate, kCutoff, 2.0);
    auto nyquist = dsp::filter::biquad<double>(FilterType::Bandpass, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(dc), 0.0, kTolerance);
    EXPECT_NEAR(steadySineGain(center, kCutoff), 1.0, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 0.0, kTolerance);
}

TEST(FilterDesign, Notch) {
    auto dc = dsp::filter::biquad<double>(FilterType::Notch, kSampleRate, kCutoff, kQ);
    auto center = dsp::filter::biquad<double>(FilterType::Notch, kSampleRate, kCutoff, kQ);
    auto nyquist = dsp::filter::biquad<double>(FilterType::Notch, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(dc), 1.0, kTolerance);
    EXPECT_NEAR(steadySineGain(center, kCutoff), 0.0, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 1.0, kTolerance);
}

TEST(FilterDesign, Allpass) {
    auto dc = dsp::filter::biquad<double>(FilterType::Allpass, kSampleRate, kCutoff, kQ);
    auto center = dsp::filter::biquad<double>(FilterType::Allpass, kSampleRate, kCutoff, kQ);
    auto nyquist = dsp::filter::biquad<double>(FilterType::Allpass, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(dc), 1.0, kTolerance);
    EXPECT_NEAR(steadySineGain(center, kCutoff), 1.0, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 1.0, kTolerance);
}

TEST(FilterDesign, Peaking) {
    const double boosted = linearGain(kDbGain);
    auto dc = dsp::filter::biquad<double>(FilterType::Peaking, kSampleRate, kCutoff, kQ, kDbGain);
    auto center =
        dsp::filter::biquad<double>(FilterType::Peaking, kSampleRate, kCutoff, kQ, kDbGain);
    auto nyquist =
        dsp::filter::biquad<double>(FilterType::Peaking, kSampleRate, kCutoff, kQ, kDbGain);

    EXPECT_NEAR(steadyDc(dc), 1.0, kTolerance);
    EXPECT_NEAR(steadySineGain(center, kCutoff), boosted, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 1.0, kTolerance);
}

TEST(FilterDesign, LowShelf) {
    const double boosted = linearGain(kDbGain);
    auto dc = dsp::filter::biquad<double>(FilterType::LowShelf, kSampleRate, kCutoff, kQ, kDbGain);
    auto nyquist =
        dsp::filter::biquad<double>(FilterType::LowShelf, kSampleRate, kCutoff, kQ, kDbGain);

    EXPECT_NEAR(steadyDc(dc), boosted, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 1.0, kTolerance);
}

TEST(FilterDesign, HighShelf) {
    const double boosted = linearGain(kDbGain);
    auto dc = dsp::filter::biquad<double>(FilterType::HighShelf, kSampleRate, kCutoff, kQ, kDbGain);
    auto nyquist =
        dsp::filter::biquad<double>(FilterType::HighShelf, kSampleRate, kCutoff, kQ, kDbGain);

    EXPECT_NEAR(steadyDc(dc), 1.0, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), boosted, kTolerance);
}

TEST(FilterDesign, NegativeGain) {
    const double cut = linearGain(-kDbGain);
    auto peaking =
        dsp::filter::biquad<double>(FilterType::Peaking, kSampleRate, kCutoff, kQ, -kDbGain);
    auto low_shelf =
        dsp::filter::biquad<double>(FilterType::LowShelf, kSampleRate, kCutoff, kQ, -kDbGain);
    auto high_shelf =
        dsp::filter::biquad<double>(FilterType::HighShelf, kSampleRate, kCutoff, kQ, -kDbGain);

    EXPECT_NEAR(steadySineGain(peaking, kCutoff), cut, kTolerance);
    EXPECT_NEAR(steadyDc(low_shelf), cut, kTolerance);
    EXPECT_NEAR(steadyNyquist(high_shelf), cut, kTolerance);
}

TEST(FilterDesign, FirstOrderLowpass) {
    auto dc = dsp::filter::firstOrderLowpass<double>(kSampleRate, kCutoff);
    auto cutoff = dsp::filter::firstOrderLowpass<double>(kSampleRate, kCutoff);
    auto nyquist = dsp::filter::firstOrderLowpass<double>(kSampleRate, kCutoff);

    EXPECT_NEAR(steadyDc(dc), 1.0, kTolerance);
    EXPECT_NEAR(steadySineGain(cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 0.0, kTolerance);
}

TEST(FilterDesign, FirstOrderHighpass) {
    auto dc = dsp::filter::firstOrderHighpass<double>(kSampleRate, kCutoff);
    auto cutoff = dsp::filter::firstOrderHighpass<double>(kSampleRate, kCutoff);
    auto nyquist = dsp::filter::firstOrderHighpass<double>(kSampleRate, kCutoff);

    EXPECT_NEAR(steadyDc(dc), 0.0, kTolerance);
    EXPECT_NEAR(steadySineGain(cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadyNyquist(nyquist), 1.0, kTolerance);
}

TEST(FilterDesign, FirstOrderCoeffsMatchConvenience) {
    const auto lowpass_coeffs = dsp::filter::firstOrderLowpassCoeffs(kSampleRate, kCutoff);
    Biquad<double> from_coeffs(lowpass_coeffs);
    Biquad<double> convenience = dsp::filter::firstOrderLowpass<double>(kSampleRate, kCutoff);

    EXPECT_NEAR(steadyDc(from_coeffs), steadyDc(convenience), kTolerance);
    EXPECT_NEAR(
        steadySineGain(from_coeffs, kCutoff), steadySineGain(convenience, kCutoff), kTolerance);

    const auto highpass_coeffs = dsp::filter::firstOrderHighpassCoeffs(kSampleRate, kCutoff);
    Biquad<double> highpass_from_coeffs(highpass_coeffs);
    Biquad<double> highpass_convenience =
        dsp::filter::firstOrderHighpass<double>(kSampleRate, kCutoff);

    EXPECT_NEAR(steadyDc(highpass_from_coeffs), steadyDc(highpass_convenience), kTolerance);
    EXPECT_NEAR(steadySineGain(highpass_from_coeffs, kCutoff),
                steadySineGain(highpass_convenience, kCutoff),
                kTolerance);
}

TEST(FilterDesign, FirstOrderInvalidParameters) {
    EXPECT_TRUE(invalidArgument("Invalid sample rate.",
                                [] { return dsp::filter::firstOrderLowpass(0.0, kCutoff); }));
    EXPECT_TRUE(invalidArgument(
        "Invalid sample rate.",
        [] { return dsp::filter::firstOrderHighpass(-kSampleRate, kCutoff); }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.",
                                [] { return dsp::filter::firstOrderLowpass(kSampleRate, 0.0); }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [] {
        return dsp::filter::firstOrderHighpass(kSampleRate, kSampleRate / 2.0);
    }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [] {
        return dsp::filter::firstOrderHighpassCoeffs(
            kSampleRate, std::numeric_limits<double>::quiet_NaN());
    }));
}

TEST(FilterDesign, ButterworthLowpassOrder2) {
    FilterChain<double> butter_dc = dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 2);
    FilterChain<double> butter_cutoff =
        dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 2);
    FilterChain<double> butter_nyquist =
        dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 2);
    FilterChain<double> butter_cmp =
        dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 2);
    Biquad<double> rbj = dsp::filter::biquad<double>(FilterType::Lowpass, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(butter_dc), 1.0, kTolerance);
    EXPECT_NEAR(steadySineGain(butter_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadyNyquist(butter_nyquist), 0.0, kTolerance);
    EXPECT_NEAR(steadySineGain(butter_cmp, kCutoff), steadySineGain(rbj, kCutoff), kTolerance);
}

TEST(FilterDesign, ButterworthHighpassOrder2) {
    FilterChain<double> butter = dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 2);
    Biquad<double> rbj =
        dsp::filter::biquad<double>(FilterType::Highpass, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(butter), 0.0, kTolerance);

    FilterChain<double> butter_cutoff =
        dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 2);
    EXPECT_NEAR(steadySineGain(butter_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);

    FilterChain<double> butter_nyquist =
        dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 2);
    EXPECT_NEAR(steadyNyquist(butter_nyquist), 1.0, kTolerance);

    FilterChain<double> butter_cmp =
        dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 2);
    EXPECT_NEAR(steadySineGain(butter_cmp, kCutoff), steadySineGain(rbj, kCutoff), kTolerance);
}

TEST(FilterDesign, ButterworthOrder4SteeperThanOrder2) {
    const double stop = 2.0 * kCutoff;

    FilterChain<double> lp2 = dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 2);
    FilterChain<double> lp4 = dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 4);
    FilterChain<double> lp2_cutoff =
        dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 2);
    FilterChain<double> lp4_cutoff =
        dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 4);

    EXPECT_NEAR(steadySineGain(lp2_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadySineGain(lp4_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_LT(steadySineGain(lp4, stop), steadySineGain(lp2, stop));

    FilterChain<double> hp2 = dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 2);
    FilterChain<double> hp4 = dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 4);
    FilterChain<double> hp2_cutoff =
        dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 2);
    FilterChain<double> hp4_cutoff =
        dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 4);
    const double below = 0.5 * kCutoff;

    EXPECT_NEAR(steadySineGain(hp2_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadySineGain(hp4_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_LT(steadySineGain(hp4, below), steadySineGain(hp2, below));
}

TEST(FilterDesign, ButterworthOrder3) {
    FilterChain<double> lp = dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 3);
    FilterChain<double> lp_cutoff =
        dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 3);
    FilterChain<double> lp_nyquist =
        dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 3);

    EXPECT_NEAR(steadyDc(lp), 1.0, kTolerance);
    EXPECT_NEAR(steadySineGain(lp_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadyNyquist(lp_nyquist), 0.0, kTolerance);

    FilterChain<double> hp = dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 3);
    FilterChain<double> hp_cutoff =
        dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 3);
    FilterChain<double> hp_nyquist =
        dsp::filter::butterworthHighpass<double>(kSampleRate, kCutoff, 3);

    EXPECT_NEAR(steadyDc(hp), 0.0, kTolerance);
    EXPECT_NEAR(steadySineGain(hp_cutoff, kCutoff), 1.0 / std::numbers::sqrt2, kTolerance);
    EXPECT_NEAR(steadyNyquist(hp_nyquist), 1.0, kTolerance);
}

TEST(FilterDesign, ButterworthInvalidOrder) {
    EXPECT_TRUE(invalidArgument(
        "Invalid order.", [] { return dsp::filter::butterworthLowpass(kSampleRate, kCutoff, 0); }));
    EXPECT_TRUE(invalidArgument("Invalid order.", [] {
        return dsp::filter::butterworthHighpass(kSampleRate, kCutoff, -1);
    }));
    EXPECT_TRUE(invalidArgument(
        "Invalid sample rate.", [] { return dsp::filter::butterworthLowpass(0.0, kCutoff, 2); }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [] {
        return dsp::filter::butterworthHighpass(kSampleRate, 0.0, 4);
    }));
}

TEST(FilterDesign, InvalidSampleRate) {
    EXPECT_TRUE(invalidArgument("Invalid sample rate.", [] {
        return dsp::filter::biquad(FilterType::Lowpass, 0.0, kCutoff, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid sample rate.", [] {
        return dsp::filter::biquad(FilterType::Lowpass, -kSampleRate, kCutoff, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid sample rate.", [] {
        return dsp::filter::biquad(
            FilterType::Lowpass, std::numeric_limits<double>::quiet_NaN(), kCutoff, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid sample rate.", [] {
        return dsp::filter::biquad(
            FilterType::Lowpass, std::numeric_limits<double>::infinity(), kCutoff, kQ);
    }));
}

TEST(FilterDesign, InvalidCutoff) {
    const double nyquist = kSampleRate / 2.0;

    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [] {
        return dsp::filter::biquad(FilterType::Lowpass, kSampleRate, 0.0, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [] {
        return dsp::filter::biquad(FilterType::Lowpass, kSampleRate, -100.0, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [&] {
        return dsp::filter::biquad(FilterType::Lowpass, kSampleRate, nyquist, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [&] {
        return dsp::filter::biquad(FilterType::Lowpass, kSampleRate, nyquist + 1.0, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [] {
        return dsp::filter::biquad(
            FilterType::Lowpass, kSampleRate, std::numeric_limits<double>::quiet_NaN(), kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid cutoff frequency.", [] {
        return dsp::filter::biquad(
            FilterType::Lowpass, kSampleRate, std::numeric_limits<double>::infinity(), kQ);
    }));
    EXPECT_NO_THROW((void)dsp::filter::biquad(
        FilterType::Lowpass, kSampleRate, std::nextafter(nyquist, 0.0), kQ));
}

TEST(FilterDesign, InvalidQ) {
    EXPECT_TRUE(invalidArgument("Invalid Q value.", [] {
        return dsp::filter::biquad(FilterType::Lowpass, kSampleRate, kCutoff, 0.0);
    }));
    EXPECT_TRUE(invalidArgument("Invalid Q value.", [] {
        return dsp::filter::biquad(FilterType::Lowpass, kSampleRate, kCutoff, -1.0);
    }));
    EXPECT_TRUE(invalidArgument("Invalid Q value.", [] {
        return dsp::filter::biquad(
            FilterType::Lowpass, kSampleRate, kCutoff, std::numeric_limits<double>::quiet_NaN());
    }));
    EXPECT_TRUE(invalidArgument("Invalid Q value.", [] {
        return dsp::filter::biquad(
            FilterType::Lowpass, kSampleRate, kCutoff, std::numeric_limits<double>::infinity());
    }));
    EXPECT_NO_THROW((void)dsp::filter::biquad(
        FilterType::Lowpass, kSampleRate, kCutoff, std::numeric_limits<double>::min()));
}

TEST(FilterDesign, InvalidGain) {
    const double gains[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };

    for (const double gain : gains) {
        EXPECT_TRUE(invalidArgument("Invalid dB gain.", [&] {
            return dsp::filter::biquad(FilterType::Peaking, kSampleRate, kCutoff, kQ, gain);
        }));
        EXPECT_TRUE(invalidArgument("Invalid dB gain.", [&] {
            return dsp::filter::biquad(FilterType::LowShelf, kSampleRate, kCutoff, kQ, gain);
        }));
        EXPECT_TRUE(invalidArgument("Invalid dB gain.", [&] {
            return dsp::filter::biquad(FilterType::HighShelf, kSampleRate, kCutoff, kQ, gain);
        }));
    }

    EXPECT_TRUE(invalidArgument("Invalid sample rate.", [] {
        return dsp::filter::biquad(
            FilterType::Peaking, 0.0, kCutoff, kQ, std::numeric_limits<double>::quiet_NaN());
    }));
}

TEST(FilterDesign, CoeffsMatchConvenienceBiquad) {
    const auto lowpass_coeffs =
        dsp::filter::biquadCoeffs(FilterType::Lowpass, kSampleRate, kCutoff, kQ);
    Biquad<double> from_coeffs(lowpass_coeffs);
    Biquad<double> convenience =
        dsp::filter::biquad<double>(FilterType::Lowpass, kSampleRate, kCutoff, kQ);

    EXPECT_NEAR(steadyDc(from_coeffs), steadyDc(convenience), kTolerance);
    EXPECT_NEAR(
        steadySineGain(from_coeffs, kCutoff), steadySineGain(convenience, kCutoff), kTolerance);

    const auto peaking_coeffs =
        dsp::filter::biquadCoeffs(FilterType::Peaking, kSampleRate, kCutoff, kQ, kDbGain);
    Biquad<double> peaking_from_coeffs(peaking_coeffs);
    Biquad<double> peaking_convenience =
        dsp::filter::biquad<double>(FilterType::Peaking, kSampleRate, kCutoff, kQ, kDbGain);

    EXPECT_NEAR(steadySineGain(peaking_from_coeffs, kCutoff),
                steadySineGain(peaking_convenience, kCutoff),
                kTolerance);
}

TEST(FilterDesign, EveryDesignRejectsZeroQ) {
    const FilterType types[] = {
        FilterType::Lowpass,
        FilterType::Highpass,
        FilterType::Bandpass,
        FilterType::Allpass,
        FilterType::Notch,
    };

    for (const FilterType type : types) {
        EXPECT_TRUE(invalidArgument("Invalid Q value.",
                                    [&] { return dsp::filter::biquad(type, kSampleRate, kCutoff, 0.0); }));
    }

    EXPECT_TRUE(invalidArgument("Invalid Q value.", [] {
        return dsp::filter::biquad(FilterType::Peaking, kSampleRate, kCutoff, 0.0, kDbGain);
    }));
    EXPECT_TRUE(invalidArgument("Invalid Q value.", [] {
        return dsp::filter::biquad(FilterType::LowShelf, kSampleRate, kCutoff, 0.0, kDbGain);
    }));
    EXPECT_TRUE(invalidArgument("Invalid Q value.", [] {
        return dsp::filter::biquad(FilterType::HighShelf, kSampleRate, kCutoff, 0.0, kDbGain);
    }));
}

void expectSameCoefficients(const BiquadCoefficients& actual, const BiquadCoefficients& expected) {
    for (std::size_t i = 0; i < actual.b.size(); ++i) {
        EXPECT_NEAR(actual.b[i], expected.b[i], kTolerance);
        EXPECT_NEAR(actual.a[i], expected.a[i], kTolerance);
    }
}

TEST(FilterDesign, DesignBandPeakingIsOneStage) {
    const DesignedBand designed =
        dsp::filter::designBand(FilterType::Peaking, 4, kSampleRate, kCutoff, kQ, kDbGain);

    EXPECT_EQ(designed.stageCount, 1U);
    EXPECT_EQ(designed.span().size(), 1U);
    expectSameCoefficients(
        designed.stages[0],
        dsp::filter::biquadCoeffs(FilterType::Peaking, kSampleRate, kCutoff, kQ, kDbGain));
}

TEST(FilterDesign, DesignBandLowpassOrder4HasTwoStages) {
    const DesignedBand designed =
        dsp::filter::designBand(FilterType::Lowpass, 4, kSampleRate, kCutoff, kQ);

    EXPECT_EQ(designed.stageCount, 2U);
    expectSameCoefficients(designed.stages[0],
                           dsp::filter::biquadCoeffs(FilterType::Lowpass,
                                                     kSampleRate,
                                                     kCutoff,
                                                     1.0 / (2.0 * std::sin(std::numbers::pi / 8.0))));
    expectSameCoefficients(
        designed.stages[1],
        dsp::filter::biquadCoeffs(FilterType::Lowpass,
                                  kSampleRate,
                                  kCutoff,
                                  1.0 / (2.0 * std::sin(3.0 * std::numbers::pi / 8.0))));
}

TEST(FilterDesign, DesignBandLowpassOrder2MatchesButterworthQ) {
    const DesignedBand designed =
        dsp::filter::designBand(FilterType::Lowpass, 2, kSampleRate, kCutoff, 12.0);

    EXPECT_EQ(designed.stageCount, 1U);
    expectSameCoefficients(
        designed.stages[0],
        dsp::filter::biquadCoeffs(FilterType::Lowpass, kSampleRate, kCutoff, kQ));
}

TEST(FilterDesign, DesignBandOddHighpassStartsWithFirstOrder) {
    const DesignedBand designed =
        dsp::filter::designBand(FilterType::Highpass, 3, kSampleRate, kCutoff, kQ);

    EXPECT_EQ(designed.stageCount, 2U);
    expectSameCoefficients(designed.stages[0],
                           dsp::filter::firstOrderHighpassCoeffs(kSampleRate, kCutoff));
}

TEST(FilterDesign, DesignBandRejectsAnImpossibleOrder) {
    EXPECT_TRUE(invalidArgument("Invalid filter order.", [] {
        return dsp::filter::designBand(FilterType::Lowpass, 0, kSampleRate, kCutoff, kQ);
    }));
    EXPECT_TRUE(invalidArgument("Invalid filter order.", [] {
        return dsp::filter::designBand(FilterType::Lowpass, 9, kSampleRate, kCutoff, kQ);
    }));
}

TEST(FilterDesign, DefaultFactoriesReturnFloatFilters) {
    dsp::Biquad<> lp = dsp::filter::biquad(FilterType::Lowpass, kSampleRate, kCutoff, kQ);
    dsp::FilterChain<> bw = dsp::filter::butterworthLowpass(kSampleRate, kCutoff, 4);
    EXPECT_EQ(bw.size(), 2U);
    EXPECT_TRUE(std::isfinite(lp.processSample(1.0f)));
    EXPECT_TRUE(std::isfinite(bw.processSample(1.0f)));
}
