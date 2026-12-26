
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "peach_control_mppi/runtime/parameters.cuh"
#include "support/runtime_params.cuh"


namespace {

using peach::control::mppi::runtime::RuntimeParameters;
using peach::control::mppi::runtime::RuntimeParametersError;
using support::runtime::runtime_params;


template <typename F>
RuntimeParametersError check_with(
    F edit
)
{
    RuntimeParameters p = runtime_params();
    edit(p);

    return p.check();
}

} // namespace


TEST(RuntimeParameters, ValidParametersPass)
{
    EXPECT_EQ(runtime_params().check(), RuntimeParametersError::None);
    EXPECT_EQ(runtime_params().check_orders(1), RuntimeParametersError::None);
}

TEST(RuntimeParameters, CheckRejectsEachInvalidValue)
{
    const RuntimeParameters ok = runtime_params();

    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.data_timeout = 0.0; }), RuntimeParametersError::DataTimeout);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.data_timeout = std::nan(""); }), RuntimeParametersError::DataTimeout);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.iterations = 0; }), RuntimeParametersError::Iterations);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.command_period = 0.0; }), RuntimeParametersError::CommandPeriod);
    EXPECT_EQ(check_with([&](RuntimeParameters& p) { p.plan_period = ok.command_period / 2.0; }), RuntimeParametersError::PlanPeriod);
    EXPECT_EQ(check_with([&](RuntimeParameters& p) { p.plan_timeout = ok.plan_period; }), RuntimeParametersError::PlanTimeout);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.plan_timeout = std::numeric_limits<double>::infinity(); }), RuntimeParametersError::PlanTimeout);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.delay.min = -0.01; }), RuntimeParametersError::DelayMin);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.delay.min = 0.06; }), RuntimeParametersError::DelayMax);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.delay.margin = -1.0; }), RuntimeParametersError::DelayMargin);
    EXPECT_EQ(check_with([](RuntimeParameters& p) { p.delay.window = 0; }), RuntimeParametersError::DelayWindow);
}

TEST(RuntimeParameters, LargestDelayMustBeLessThanThePlanPeriod)
{
    // A plan must be ready before the next cycle starts.
    RuntimeParameters p = runtime_params();
    p.delay.max = p.plan_period;

    EXPECT_EQ(p.check(), RuntimeParametersError::DelayMax);
}

TEST(RuntimeParameters, KeepOrdersCannotExceedTheOrdersOfTheController)
{
    RuntimeParameters p = runtime_params();
    p.keep_orders = 2;

    EXPECT_EQ(p.check_orders(2), RuntimeParametersError::None);
    EXPECT_EQ(p.check_orders(1), RuntimeParametersError::KeepOrders);
}

TEST(RuntimeParameters, ErrorsHaveAMessage)
{
    EXPECT_STREQ(peach::control::mppi::runtime::message(RuntimeParametersError::Iterations), "iterations must be at least 1");
}
