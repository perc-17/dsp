#include <array>
#include <cmath>
#include <dsp/util/SteppedClock.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

TEST(SteppedClock, DefaultStateAndNoexcept) {
    dsp::SteppedClock<double> clock;
    auto tickFn = []() noexcept { return 1.0; };

    static_assert(noexcept(clock.setKnob(0.5)));
    static_assert(noexcept(clock.snapKnob(0.5)));
    static_assert(noexcept(clock.setStep(0)));
    static_assert(noexcept(clock.setHysteresis(0.01)));
    static_assert(noexcept(clock.setMode(dsp::SteppedClock<double>::Mode::SampleHold)));
    static_assert(noexcept(clock.reset()));
    static_assert(noexcept(clock.advance()));
    static_assert(noexcept(clock.pushSample(0.0)));
    static_assert(noexcept(clock.readOutput()));
    static_assert(noexcept(clock.processSample(tickFn)));
    static_assert(noexcept(clock.processSample(0.0)));

    EXPECT_EQ(clock.mode(), dsp::SteppedClock<double>::Mode::Linear);
    EXPECT_EQ(clock.stepIndex(), dsp::SteppedClock<double>::defaultStepIndex);
    EXPECT_DOUBLE_EQ(clock.rate(), 1.0);
    EXPECT_DOUBLE_EQ(clock.phase(), 0.0);
    EXPECT_DOUBLE_EQ(clock.hysteresis(), dsp::SteppedClock<double>::defaultHysteresis);
    EXPECT_DOUBLE_EQ(clock.readOutput(), 0.0);

    dsp::SteppedClock<float> custom(dsp::SteppedClock<float>::Mode::SampleHold, 0.03);
    EXPECT_EQ(custom.mode(), dsp::SteppedClock<float>::Mode::SampleHold);
    EXPECT_DOUBLE_EQ(custom.hysteresis(), 0.03);

    dsp::SteppedClock<float> nanHyst(dsp::SteppedClock<float>::Mode::Linear,
                                     std::numeric_limits<double>::quiet_NaN());
    EXPECT_DOUBLE_EQ(nanHyst.hysteresis(), dsp::SteppedClock<float>::defaultHysteresis);
}

TEST(SteppedClock, SetStepAndHysteresisClamping) {
    dsp::SteppedClock<double> clock;

    for (std::size_t i = 0; i < dsp::SteppedClock<double>::stepCount; ++i) {
        clock.setStep(i);
        EXPECT_EQ(clock.stepIndex(), i);
        EXPECT_DOUBLE_EQ(clock.rate(), dsp::SteppedClock<double>::rates[i]);
    }

    clock.setStep(999);
    EXPECT_EQ(clock.stepIndex(), dsp::SteppedClock<double>::stepCount - 1);
    EXPECT_DOUBLE_EQ(clock.rate(), 2.0);

    clock.setHysteresis(-0.5);
    EXPECT_DOUBLE_EQ(clock.hysteresis(), 0.0);

    clock.setHysteresis(1.0);
    EXPECT_DOUBLE_EQ(clock.hysteresis(), dsp::SteppedClock<double>::maxHysteresis);

    clock.setHysteresis(0.02);
    clock.setHysteresis(std::numeric_limits<double>::quiet_NaN());
    EXPECT_DOUBLE_EQ(clock.hysteresis(), 0.02);
}

TEST(SteppedClock, SnapKnobMapsAllZones) {
    dsp::SteppedClock<double> clock;
    constexpr double kSteps = static_cast<double>(dsp::SteppedClock<double>::stepCount);

    for (std::size_t i = 0; i < dsp::SteppedClock<double>::stepCount; ++i) {
        clock.snapKnob((static_cast<double>(i) + 0.5) / kSteps);
        EXPECT_EQ(clock.stepIndex(), i);
    }

    clock.snapKnob(-1.0);
    EXPECT_EQ(clock.stepIndex(), 0u);
    clock.snapKnob(0.0);
    EXPECT_EQ(clock.stepIndex(), 0u);
    clock.snapKnob(1.0);
    EXPECT_EQ(clock.stepIndex(), dsp::SteppedClock<double>::stepCount - 1);
    clock.snapKnob(2.5);
    EXPECT_EQ(clock.stepIndex(), dsp::SteppedClock<double>::stepCount - 1);

    clock.setStep(3);
    clock.snapKnob(std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(clock.stepIndex(), 3u);

    // snapKnob ignores hysteresis and jumps immediately across a boundary.
    clock.setHysteresis(dsp::SteppedClock<double>::maxHysteresis);
    clock.setStep(3);
    clock.snapKnob(4.0 / kSteps + 0.001);
    EXPECT_EQ(clock.stepIndex(), 4u);
}

TEST(SteppedClock, SetKnobHysteresisPreventsChatter) {
    constexpr double kSteps = static_cast<double>(dsp::SteppedClock<double>::stepCount);
    constexpr double kHyst = 0.02;
    constexpr double kBoundary = 4.0 / kSteps; // Between step 3 and step 4

    dsp::SteppedClock<double> clock(dsp::SteppedClock<double>::Mode::Linear, kHyst);
    clock.setStep(3);

    // Wobbling inside [kBoundary - kHyst, kBoundary + kHyst) stays at step 3.
    clock.setKnob(kBoundary);
    EXPECT_EQ(clock.stepIndex(), 3u);
    clock.setKnob(kBoundary + kHyst - 1e-4);
    EXPECT_EQ(clock.stepIndex(), 3u);

    // Crossing kBoundary + kHyst switches up to step 4.
    clock.setKnob(kBoundary + kHyst + 1e-4);
    EXPECT_EQ(clock.stepIndex(), 4u);

    // Wobbling back across kBoundary stays at step 4 until kBoundary - kHyst.
    clock.setKnob(kBoundary);
    EXPECT_EQ(clock.stepIndex(), 4u);
    clock.setKnob(kBoundary - kHyst + 1e-4);
    EXPECT_EQ(clock.stepIndex(), 4u);

    // Crossing kBoundary - kHyst switches back down to step 3.
    clock.setKnob(kBoundary - kHyst - 1e-4);
    EXPECT_EQ(clock.stepIndex(), 3u);

    // Large jumps traverse multiple steps in a single call.
    clock.setKnob(1.0);
    EXPECT_EQ(clock.stepIndex(), dsp::SteppedClock<double>::stepCount - 1);
    clock.setKnob(0.0);
    EXPECT_EQ(clock.stepIndex(), 0u);

    // NaN leaves the current step unchanged.
    clock.setStep(2);
    clock.setKnob(std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(clock.stepIndex(), 2u);
}

TEST(SteppedClock, SetKnobWithZeroHysteresisMatchesSnapKnob) {
    dsp::SteppedClock<double> stepped(dsp::SteppedClock<double>::Mode::Linear, 0.0);
    dsp::SteppedClock<double> snapped(dsp::SteppedClock<double>::Mode::Linear, 0.0);

    for (int i = 0; i <= 100; ++i) {
        const double v = static_cast<double>(i) / 100.0;
        stepped.setKnob(v);
        snapped.snapKnob(v);
        EXPECT_EQ(stepped.stepIndex(), snapped.stepIndex()) << "upward v=" << v;
    }

    for (int i = 100; i >= 0; --i) {
        const double v = static_cast<double>(i) / 100.0;
        stepped.setKnob(v);
        snapped.snapKnob(v);
        EXPECT_EQ(stepped.stepIndex(), snapped.stepIndex()) << "downward v=" << v;
    }
}

TEST(SteppedClock, AdvanceTickCountsAcrossAllRates) {
    constexpr int kHostSamples = 800; // Exact integer tick count for every rate in rates[].

    for (std::size_t step = 0; step < dsp::SteppedClock<double>::stepCount; ++step) {
        dsp::SteppedClock<double> clock;
        clock.setStep(step);

        int totalTicks = 0;
        for (int n = 0; n < kHostSamples; ++n) {
            totalTicks += clock.advance();
            EXPECT_GE(clock.phase(), 0.0);
            EXPECT_LT(clock.phase(), 1.0);
        }

        const int expectedTicks = static_cast<int>(std::llround(kHostSamples * clock.rate()));
        EXPECT_EQ(totalTicks, expectedTicks) << "step=" << step << " rate=" << clock.rate();
    }

    // Explicit per-sample tick sequences for 0.25x, 1.5x, and 2.0x.
    dsp::SteppedClock<double> clock;

    clock.setStep(0); // 0.25x -> 0, 0, 0, 1
    clock.reset();
    EXPECT_EQ(clock.advance(), 0);
    EXPECT_EQ(clock.advance(), 0);
    EXPECT_EQ(clock.advance(), 0);
    EXPECT_EQ(clock.advance(), 1);

    clock.setStep(5); // 1.5x -> 1, 2, 1, 2
    clock.reset();
    EXPECT_EQ(clock.advance(), 1);
    EXPECT_DOUBLE_EQ(clock.phase(), 0.5);
    EXPECT_EQ(clock.advance(), 2);
    EXPECT_DOUBLE_EQ(clock.phase(), 0.0);
    EXPECT_EQ(clock.advance(), 1);
    EXPECT_EQ(clock.advance(), 2);

    clock.setStep(6); // 2.0x -> 2, 2
    clock.reset();
    EXPECT_EQ(clock.advance(), 2);
    EXPECT_EQ(clock.advance(), 2);
}

TEST(SteppedClock, SampleHoldAndLinearReadOutput) {
    dsp::SteppedClock<double> hold(dsp::SteppedClock<double>::Mode::SampleHold);
    dsp::SteppedClock<double> linear(dsp::SteppedClock<double>::Mode::Linear);
    hold.setStep(0);   // 0.25x
    linear.setStep(0); // 0.25x

    // Seed prevSample_ = 0.0, currSample_ = 1.0 before advancing.
    hold.pushSample(1.0);
    linear.pushSample(1.0);

    // 3 fractional steps (phase = 0.25, 0.5, 0.75) without a tick:
    const std::array<double, 3> expectedLinear = {0.25, 0.5, 0.75};
    for (std::size_t i = 0; i < expectedLinear.size(); ++i) {
        EXPECT_EQ(hold.advance(), 0);
        EXPECT_EQ(linear.advance(), 0);
        EXPECT_DOUBLE_EQ(hold.readOutput(), 1.0);
        EXPECT_NEAR(linear.readOutput(), expectedLinear[i], 1e-12);
    }

    // 4th step triggers a tick (phase wraps to 0.0), push next sample 3.0.
    EXPECT_EQ(hold.advance(), 1);
    EXPECT_EQ(linear.advance(), 1);
    hold.pushSample(3.0);
    linear.pushSample(3.0);

    EXPECT_DOUBLE_EQ(hold.readOutput(), 3.0);
    // At phase == 0.0, Linear outputs prevSample_ (= 1.0) before gliding toward 3.0.
    EXPECT_NEAR(linear.readOutput(), 1.0, 1e-12);

    EXPECT_EQ(linear.advance(), 0);
    EXPECT_NEAR(linear.readOutput(), 1.5, 1e-12); // 1.0 + (3.0 - 1.0) * 0.25
}

TEST(SteppedClock, ProcessSampleCallbackHandlesMultiTick) {
    // Rate 1.5x: ticks are 1, 2, 1, 2; callback produces 1, 2, 3, 4, 5, 6.
    {
        dsp::SteppedClock<double> clock(dsp::SteppedClock<double>::Mode::Linear);
        clock.setStep(5); // 1.5x
        double counter = 0.0;
        auto nextVal = [&]() noexcept { return ++counter; };

        // Sample 1: 1 tick -> prev=0, curr=1, phase=0.5 -> 0.5
        EXPECT_NEAR(clock.processSample(nextVal), 0.5, 1e-12);
        EXPECT_DOUBLE_EQ(counter, 1.0);

        // Sample 2: 2 ticks -> push(2), push(3) -> prev=2, curr=3, phase=0.0 -> 2.0
        EXPECT_NEAR(clock.processSample(nextVal), 2.0, 1e-12);
        EXPECT_DOUBLE_EQ(counter, 3.0);

        // Sample 3: 1 tick -> push(4) -> prev=3, curr=4, phase=0.5 -> 3.5
        EXPECT_NEAR(clock.processSample(nextVal), 3.5, 1e-12);
        EXPECT_DOUBLE_EQ(counter, 4.0);
    }

    // Rate 2.0x in SampleHold: 2 ticks per host sample -> returns every 2nd generated value.
    {
        dsp::SteppedClock<double> clock(dsp::SteppedClock<double>::Mode::SampleHold);
        clock.setStep(6); // 2.0x
        double counter = 0.0;
        auto nextVal = [&]() noexcept { return ++counter; };

        EXPECT_DOUBLE_EQ(clock.processSample(nextVal), 2.0);
        EXPECT_DOUBLE_EQ(clock.processSample(nextVal), 4.0);
        EXPECT_DOUBLE_EQ(clock.processSample(nextVal), 6.0);
    }
}

TEST(SteppedClock, BufferProcessMatchesSampleBySample) {
    const std::vector<float> input = {0.1f, 0.4f, -0.2f, 0.9f, -0.7f, 0.3f, 0.6f, -0.5f, 0.2f};

    for (auto mode :
         {dsp::SteppedClock<float>::Mode::Linear, dsp::SteppedClock<float>::Mode::SampleHold}) {
        dsp::SteppedClock<float> sampleClock(mode);
        dsp::SteppedClock<float> outOfPlaceClock(mode);
        dsp::SteppedClock<float> inPlaceClock(mode);
        sampleClock.setStep(1); // 0.375x
        outOfPlaceClock.setStep(1);
        inPlaceClock.setStep(1);

        std::vector<float> expected(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            expected[i] = sampleClock.processSample(input[i]);
        }

        std::vector<float> outOfPlace(input.size());
        outOfPlaceClock.process(input, outOfPlace);

        std::vector<float> inPlace = input;
        inPlaceClock.process(inPlace);

        for (std::size_t i = 0; i < input.size(); ++i) {
            EXPECT_FLOAT_EQ(outOfPlace[i], expected[i]) << "i=" << i;
            EXPECT_FLOAT_EQ(inPlace[i], expected[i]) << "i=" << i;
        }
    }
}

TEST(SteppedClock, ResetClearsStateAndPreservesConfig) {
    dsp::SteppedClock<double> clock(dsp::SteppedClock<double>::Mode::SampleHold, 0.04);
    clock.setStep(2); // 0.5x

    EXPECT_DOUBLE_EQ(clock.processSample(1.0), 0.0);
    EXPECT_DOUBLE_EQ(clock.processSample(2.0), 2.0);
    (void)clock.advance();
    EXPECT_GT(clock.phase(), 0.0);

    clock.reset();
    EXPECT_DOUBLE_EQ(clock.phase(), 0.0);
    EXPECT_DOUBLE_EQ(clock.readOutput(), 0.0);

    // Config stays intact.
    EXPECT_EQ(clock.mode(), dsp::SteppedClock<double>::Mode::SampleHold);
    EXPECT_EQ(clock.stepIndex(), 2u);
    EXPECT_DOUBLE_EQ(clock.hysteresis(), 0.04);

    // Linear mode also sees prevSample_ == 0 and currSample_ == 0 after reset.
    clock.setMode(dsp::SteppedClock<double>::Mode::Linear);
    EXPECT_DOUBLE_EQ(clock.readOutput(), 0.0);
}
