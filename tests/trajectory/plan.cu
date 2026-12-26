
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/trajectory/plan.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/fixtures.cuh"


namespace {

namespace plan = peach::control::mppi::trajectory::plan;
namespace spline = peach::control::mppi::trajectory::spline;

using peach::control::mppi::trajectory::Spline;
using support::array1;


} // namespace


TEST(Plan, SampleAtAStepInterpolatesBetweenTheKnots)
{
    const auto p = support::uniform<1>(2.0f, 0.5f, 0.5f, 4);
    const float knots[3] = {0.0f, 4.0f, 8.0f};

    for (std::size_t steps = 0; steps < 7; ++steps) {
        const std::size_t i = steps / 4;
        const std::size_t r = steps % 4;
        const float want = knots[i] + (knots[i + 1] - knots[i]) * static_cast<float>(r) / 4.0f;
        EXPECT_NEAR((plan::sample<1, 1>(p, knots, 3, static_cast<float>(steps) * p.dt)[0][0]), want, 1e-6f) << "step " << steps;
    }
}

TEST(Plan, SampleAtAStepOfAZeroOrderHoldIsTheKnotOfTheSegment)
{
    auto held = support::uniform<1>(2.0f, 0.5f, 0.5f, 4);
    held.spline = Spline::Zero;
    const float knots[3] = {1.5f, -2.0f, 0.5f};

    for (std::size_t t = 0; t < 4; ++t) {
        EXPECT_EQ((plan::sample<1, 1>(held, knots, 3, static_cast<float>(t) * held.dt)[0]), array1(knots[0])) << "step " << t;
    }
    EXPECT_EQ((plan::sample<1, 1>(held, knots, 3, 4.0f * held.dt)[0]), array1(knots[1])) << "the next segment";
}

TEST(Plan, SampleEqualsTheSplineSampleForASmoothSpline)
{
    const auto p = support::uniform<1>(2.0f, 0.5f, 0.5f, 2);
    const float knots[3] = {1.0f, 3.0f, 5.0f};
    const float h = p.h();

    for (const float t : {0.0f, 0.5f * h, 1.25f * h, 3.0f * h}) {
        EXPECT_EQ((plan::sample<1, 1>(p, knots, 3, t)), (spline::sample<1, 1>(p.spline, knots, 3, t, h))) << "t " << t;
    }
}

TEST(Plan, SampleOfAZeroOrderHoldHoldsTheKnots)
{
    auto held = support::uniform<1>(2.0f, 0.5f, 0.5f, 2);
    held.spline = Spline::Zero;
    const float knots[3] = {1.0f, 3.0f, 5.0f};
    const float h = held.h();

    const auto first = plan::sample<1, 1>(held, knots, 3, 0.5f * h);
    EXPECT_EQ(first[0], array1(knots[0]));
    EXPECT_EQ(first[1], array1(0.0f));
    EXPECT_EQ(first[2], array1(0.0f));
    EXPECT_EQ((plan::sample<1, 1>(held, knots, 3, 1.5f * h)[0]), array1(knots[1]));
    EXPECT_EQ((plan::sample<1, 1>(held, knots, 3, 9.0f * h)[0]), array1(knots[2])) << "past the last knot";
}

TEST(Plan, ElapsedIsThePhaseTimePlusTheTimeSinceTheAnchor)
{
    const auto p = support::uniform<2>(2.0f, 0.5f, 0.5f, 3);

    EXPECT_NEAR((plan::elapsed<1, 2>(p, 2, 10.0, 10.25)), 2.0f * p.dt + 0.25f, 1e-6f);
    EXPECT_EQ((plan::elapsed<1, 2>(p, 0, 10.0, 10.0)), 0.0f);
}

TEST(Plan, ElapsedWorksForAZeroOrderHold)
{
    auto held = support::uniform<1>(2.0f, 0.5f, 0.5f, 3);
    held.spline = Spline::Zero;

    EXPECT_EQ((plan::elapsed<1, 1>(held, 0, 0.0, 1.0)), 1.0f);
}

TEST(Plan, HoldWritesTheValueAndZeroDerivativesToEveryKnot)
{
    std::vector<float> knots(3 * 2 * 2, 9.0f);
    plan::hold<2, 2>(knots.data(), knots.size(), ::cuda::std::array<float, 2>{{1.0f, -1.0f}});

    EXPECT_EQ(knots, (std::vector<float>{1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f}));
}
