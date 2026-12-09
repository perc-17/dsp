#include <array>
#include <cmath>
#include <complex>
#include <dsp/filter/FilterDesign.hpp>
#include <dsp/util/FrequencyResponse.hpp>
#include <gtest/gtest.h>
#include <numbers>
#include <span>

namespace {

using dsp::BiquadCoefficients;
using dsp::FilterChain;
using dsp::filter::FilterType;

constexpr double kSampleRate = 48000.0;

double analyticalSectionDb(const BiquadCoefficients& c, double sampleRate, double freqHz) {
    const double omega = 2.0 * std::numbers::pi * freqHz / sampleRate;
    const std::complex<double> z1 = std::polar(1.0, -omega);
    const std::complex<double> z2 = std::polar(1.0, -2.0 * omega);

    const std::complex<double> num = c.b[0] + c.b[1] * z1 + c.b[2] * z2;
    const std::complex<double> den = c.a[0] + c.a[1] * z1 + c.a[2] * z2;
    const double mag_sq = std::norm(num) / std::max(std::norm(den), 1e-30);
    return 10.0 * std::log10(std::max(mag_sq, 1e-30));
}

double steadySineGain(FilterChain<double>& chain, double frequency) {
    const double omega = 2.0 * std::numbers::pi * frequency / kSampleRate;
    const int period = static_cast<int>(std::lround(kSampleRate / frequency));
    const int warmup = period * 400;
    const int measured = period * 40;

    for (int n = 0; n < warmup; ++n) {
        (void)chain.processSample(std::sin(omega * n));
    }

    double sum_sin = 0.0;
    double sum_cos = 0.0;
    for (int i = 0; i < measured; ++i) {
        const int n = warmup + i;
        const double output = chain.processSample(std::sin(omega * n));
        sum_sin += output * std::sin(omega * n);
        sum_cos += output * std::cos(omega * n);
    }

    return 2.0 * std::hypot(sum_sin, sum_cos) / static_cast<double>(measured);
}

} // namespace

TEST(FrequencyResponse, EmptyCascadeIsZeroDb) {
    const std::span<const BiquadCoefficients> empty;
    EXPECT_DOUBLE_EQ(dsp::cascadeMagnitudeDb(empty, kSampleRate, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(dsp::cascadeMagnitudeDb(empty, kSampleRate, 1000.0), 0.0);
    EXPECT_DOUBLE_EQ(dsp::cascadeMagnitudeDb(empty, kSampleRate, kSampleRate / 2.0), 0.0);
}

TEST(FrequencyResponse, IdentityAndPureGainSections) {
    const std::array<BiquadCoefficients, 1> identity {
        BiquadCoefficients {{1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}},
    };
    const double freqs[] = {0.0, 100.0, 1000.0, 12000.0, kSampleRate / 2.0};
    for (const double f : freqs) {
        EXPECT_NEAR(dsp::cascadeMagnitudeDb(identity, kSampleRate, f), 0.0, 1e-12);
    }

    const std::array<BiquadCoefficients, 1> gain_section {
        BiquadCoefficients {{2.5, 0.0, 0.0}, {1.0, 0.0, 0.0}},
    };
    const double expected_db = 20.0 * std::log10(2.5);
    for (const double f : freqs) {
        EXPECT_NEAR(dsp::cascadeMagnitudeDb(gain_section, kSampleRate, f), expected_db, 1e-12);
    }
}

TEST(FrequencyResponse, MatchesComplexTransferFunctionForAllFilterTypes) {
    const FilterType types[] = {
        FilterType::Lowpass,
        FilterType::Highpass,
        FilterType::Bandpass,
        FilterType::Notch,
        FilterType::Peaking,
        FilterType::LowShelf,
        FilterType::HighShelf,
        FilterType::Allpass,
    };
    const double freqs[] = {0.0, 250.0, 1000.0, 4000.0, 12000.0, kSampleRate / 2.0};

    for (const FilterType type : types) {
        const auto coeffs = dsp::filter::biquadCoeffs(type, kSampleRate, 1000.0, 1.2, 6.0);
        const std::array<BiquadCoefficients, 1> sections {coeffs};

        for (const double f : freqs) {
            const double expected = analyticalSectionDb(coeffs, kSampleRate, f);
            const double actual = dsp::cascadeMagnitudeDb(sections, kSampleRate, f);
            if (expected < -100.0) {
                EXPECT_TRUE(std::isfinite(actual)) << "freq = " << f;
                EXPECT_LT(actual, -100.0) << "freq = " << f;
            } else {
                EXPECT_NEAR(actual, expected, 1e-6) << "freq = " << f;
            }
        }
    }

    const std::array<BiquadCoefficients, 2> first_orders {
        dsp::filter::firstOrderLowpassCoeffs(kSampleRate, 1000.0),
        dsp::filter::firstOrderHighpassCoeffs(kSampleRate, 500.0),
    };
    for (const auto& coeffs : first_orders) {
        const std::array<BiquadCoefficients, 1> sections {coeffs};
        for (const double f : freqs) {
            const double expected = analyticalSectionDb(coeffs, kSampleRate, f);
            const double actual = dsp::cascadeMagnitudeDb(sections, kSampleRate, f);
            if (expected < -100.0) {
                EXPECT_TRUE(std::isfinite(actual)) << "freq = " << f;
                EXPECT_LT(actual, -100.0) << "freq = " << f;
            } else {
                EXPECT_NEAR(actual, expected, 1e-6) << "freq = " << f;
            }
        }
    }
}

TEST(FrequencyResponse, CascadeAddsSectionResponsesInDb) {
    const auto s1 = dsp::filter::biquadCoeffs(FilterType::Peaking, kSampleRate, 1000.0, 1.5, 6.0);
    const auto s2 =
        dsp::filter::biquadCoeffs(FilterType::LowShelf, kSampleRate, 400.0, 0.707, -4.5);
    const auto s3 = dsp::filter::biquadCoeffs(FilterType::Lowpass, kSampleRate, 6000.0, 0.707);

    const std::array<BiquadCoefficients, 1> only1 {s1};
    const std::array<BiquadCoefficients, 1> only2 {s2};
    const std::array<BiquadCoefficients, 1> only3 {s3};
    const std::array<BiquadCoefficients, 3> all {s1, s2, s3};

    const double freqs[] = {50.0, 400.0, 1000.0, 3000.0, 6000.0, 15000.0};
    for (const double f : freqs) {
        const double sum = dsp::cascadeMagnitudeDb(only1, kSampleRate, f) +
                           dsp::cascadeMagnitudeDb(only2, kSampleRate, f) +
                           dsp::cascadeMagnitudeDb(only3, kSampleRate, f);
        EXPECT_NEAR(dsp::cascadeMagnitudeDb(all, kSampleRate, f), sum, 1e-12) << "freq = " << f;
    }
}

TEST(FrequencyResponse, MatchesSteadyStateTimeDomainFilter) {
    constexpr double kCutoff = 1000.0;
    const auto designed =
        dsp::filter::designBand(FilterType::Lowpass, 4, kSampleRate, kCutoff, 0.707);

    const double freqs[] = {250.0, 1000.0, 2000.0, 4000.0};
    for (const double f : freqs) {
        FilterChain<double> chain =
            dsp::filter::butterworthLowpass<double>(kSampleRate, kCutoff, 4);
        const double measured_db = 20.0 * std::log10(steadySineGain(chain, f));
        const double predicted_db = dsp::cascadeMagnitudeDb(designed.span(), kSampleRate, f);
        EXPECT_NEAR(predicted_db, measured_db, 1e-2) << "freq = " << f;
    }
}

TEST(FrequencyResponse, ZeroMagnitudeClampsToFloor) {
    const std::array<BiquadCoefficients, 1> zero_num {
        BiquadCoefficients {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}},
    };
    const double zero_db = dsp::cascadeMagnitudeDb(zero_num, kSampleRate, 1000.0);
    EXPECT_TRUE(std::isfinite(zero_db));
    EXPECT_NEAR(zero_db, -300.0, 1e-9);

    const std::array<BiquadCoefficients, 1> notch {
        dsp::filter::biquadCoeffs(FilterType::Notch, kSampleRate, 1000.0, 1.0),
    };
    const double notch_db = dsp::cascadeMagnitudeDb(notch, kSampleRate, 1000.0);
    EXPECT_TRUE(std::isfinite(notch_db));
    EXPECT_LT(notch_db, -100.0);
}
