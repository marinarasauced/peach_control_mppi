
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "peach_control_mppi/runtime/delay.cuh"
#include "peach_control_mppi/runtime/parameters.cuh"


namespace {

using peach::control::mppi::runtime::Delay;
using peach::control::mppi::runtime::DelayParameters;
using peach::control::mppi::runtime::RuntimeParametersError;
using peach::control::mppi::runtime::impl::Ring;

constexpr double COMMAND_PERIOD = 0.002;


DelayParameters params(
)
{
    return {.min = 0.0, .max = 0.02, .margin = 0.001, .window = 3};
}

} // namespace


TEST(Delay, FirstCycleUsesTheLargestDelay)
{
    const Delay delay(params(), COMMAND_PERIOD);

    EXPECT_EQ(delay.delay(), 0.02);
    EXPECT_NEAR(delay.anchor(1.0), 1.02, 1e-9);
}

TEST(Delay, IsTheLongestRecentCyclePlusTheMarginRoundedUp)
{
    Delay delay(params(), COMMAND_PERIOD);

    for (const double seconds : {0.003, 0.007, 0.005}) {
        delay.record(seconds);
    }

    EXPECT_NEAR(delay.delay(), 0.008, 1e-9);
}

TEST(Delay, IsLimitedToTheRange)
{
    DelayParameters p = params();
    p.min = 0.01;
    Delay short_delay(p, COMMAND_PERIOD);
    Delay long_delay(params(), COMMAND_PERIOD);

    short_delay.record(0.001);
    long_delay.record(0.1);

    EXPECT_NEAR(short_delay.delay(), 0.01, 1e-9);
    EXPECT_NEAR(long_delay.delay(), 0.02, 1e-9);
}

TEST(Delay, ForgetsCyclesThatLeftTheWindow)
{
    Delay delay(params(), COMMAND_PERIOD);

    delay.record(0.015);
    for (int i = 0; i < 3; ++i) {
        delay.record(0.003);
    }

    EXPECT_NEAR(delay.delay(), 0.004, 1e-9);
}

TEST(Delay, AnchorIsTheClockTimePlusTheDelayOnAMultipleOfTheCommandPeriod)
{
    Delay delay(params(), COMMAND_PERIOD);

    delay.record(0.005);

    const double anchor = delay.anchor(1.0003);
    const double periods = anchor / COMMAND_PERIOD;

    EXPECT_NEAR(periods, std::round(periods), 1e-6);
    EXPECT_GE(anchor, 1.0003 + delay.delay() - 1e-9);
    EXPECT_LT(anchor, 1.0003 + delay.delay() + COMMAND_PERIOD);
}

TEST(Delay, FactorIsOneBeforeTheFirstEstimate)
{
    Delay delay(params(), COMMAND_PERIOD);

    EXPECT_EQ(delay.factor(), 1.0);
    delay.observe(1.0, 5.0);
    EXPECT_EQ(delay.factor(), 1.0) << "one reading gives no estimate";
}

TEST(Delay, FactorFollowsTheRateOfTheClock)
{
    for (const double rate : {0.5, 1.0, 2.0}) {
        Delay delay(params(), COMMAND_PERIOD);

        for (int k = 0; k < 8; ++k) {
            const double wall = 0.02 * k;
            delay.observe(10.0 + rate * wall, 3.0 + wall);
        }

        EXPECT_NEAR(delay.factor(), rate, 1e-9) << "rate " << rate;
    }
}

TEST(Delay, ConvertsTheCycleTimeWithTheFactor)
{
    DelayParameters p = params();
    p.margin = 0.0;
    Delay delay(p, COMMAND_PERIOD);

    for (int k = 0; k < 8; ++k) {
        const double wall = 0.02 * k;
        delay.observe(2.0 * wall, wall);
    }
    delay.record(0.004);

    EXPECT_NEAR(delay.delay(), 0.008, 1e-9);
}

TEST(Delay, FactorIsTheLargestOfTheRecentEstimates)
{
    DelayParameters p = params();
    p.window = 4;
    Delay delay(p, COMMAND_PERIOD);
    double clock = 0.0;
    double wall = 0.0;
    const auto advance = [&](double rate, int steps) {
        for (int i = 0; i < steps; ++i) {
            wall += 0.02;
            clock += 0.02 * rate;
            delay.observe(clock, wall);
        }
    };

    advance(1.0, 6);
    EXPECT_NEAR(delay.factor(), 1.0, 1e-9);
    advance(0.74, 2);
    EXPECT_GT(delay.factor(), 0.9) << "a short drop leaves the factor near 1";
    advance(0.74, 12);
    EXPECT_NEAR(delay.factor(), 0.74, 1e-9) << "a long drop lowers it";
    advance(1.0, 1);
    EXPECT_GT(delay.factor(), 0.74) << "the return raises it";
}

TEST(Delay, ReadingsThatDoNotAdvanceGiveNoEstimate)
{
    DelayParameters p = params();
    p.window = 1;
    Delay delay(p, COMMAND_PERIOD);

    delay.observe(1.0, 1.0);
    delay.observe(1.0, 2.0);
    delay.observe(0.5, 3.0);
    delay.observe(2.0, 3.0);

    EXPECT_EQ(delay.factor(), 1.0);
}

TEST(DelayParameters, CheckRejectsEachInvalidValue)
{
    DelayParameters p = params();

    EXPECT_EQ(p.check(), RuntimeParametersError::None);
    p.min = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(p.check(), RuntimeParametersError::DelayMin);
    p = params();
    p.min = 0.01;
    p.max = 0.0;
    EXPECT_EQ(p.check(), RuntimeParametersError::DelayMax);
    p = params();
    p.margin = -1.0;
    EXPECT_EQ(p.check(), RuntimeParametersError::DelayMargin);
    p = params();
    p.window = 0;
    EXPECT_EQ(p.check(), RuntimeParametersError::DelayWindow);
}

TEST(Ring, IsEmptyAtFirst)
{
    const Ring<double> ring(3);

    EXPECT_EQ(ring.size(), 0u);
}

TEST(Ring, KeepsTheValuesUntilItIsFull)
{
    Ring<double> ring(3);

    ring.push(2.0);
    ring.push(5.0);

    EXPECT_EQ(ring.size(), 2u);
    EXPECT_EQ(ring.oldest(), 2.0);
    EXPECT_EQ(ring.largest(), 5.0);
}

TEST(Ring, DropsTheOldestValueWhenItIsFull)
{
    Ring<double> ring(3);

    for (const double x : {9.0, 1.0, 2.0, 3.0}) {
        ring.push(x);
    }

    EXPECT_EQ(ring.size(), 3u);
    EXPECT_EQ(ring.oldest(), 1.0);
    EXPECT_EQ(ring.largest(), 3.0) << "the dropped value is not the largest";

    for (int k = 0; k < 5; ++k) {
        ring.push(10.0 + k);
    }

    EXPECT_EQ(ring.size(), 3u);
    EXPECT_EQ(ring.oldest(), 12.0);
    EXPECT_EQ(ring.largest(), 14.0);
}
