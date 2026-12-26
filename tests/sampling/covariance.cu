
#include <gtest/gtest.h>

#include <cmath>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/sampling/covariance.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"


namespace {

using peach::control::mppi::Parameters;
using peach::control::mppi::sampling::CovarianceAdapter;
using peach::control::mppi::sampling::CovarianceParameters;
using peach::control::mppi::trajectory::Spline;

} // namespace


TEST(Covariance, ParametersValidateRanges)
{
    CovarianceParameters p{};
    EXPECT_TRUE(p.valid());

    p.enabled = true;
    EXPECT_TRUE(p.valid());

    p.beta_down = 0.0f;
    EXPECT_FALSE(p.valid());

    p = CovarianceParameters{.enabled = true, .min_multiplier = 0.5f, .max_multiplier = 0.2f};
    EXPECT_FALSE(p.valid());

    p = CovarianceParameters{.enabled = true, .wide_fraction = 1.0f};
    EXPECT_FALSE(p.valid());

    p = CovarianceParameters{.enabled = true, .path_rate = 0.0f};
    EXPECT_FALSE(p.valid());

    p = CovarianceParameters{.enabled = true, .path_gain = 0.0f};
    EXPECT_FALSE(p.valid());
}


TEST(Covariance, ContractsAtLowMomentAndExpandsAtHighMoment)
{
    const auto params = Parameters<2, 1>::uniform({{0.0f}}, 0.01f, {{0.2f}}, 6, Spline::Linear, 0.3f);
    const CovarianceParameters cma{.enabled = true, .beta_down = 0.25f, .beta_up = 0.50f, .min_multiplier = 0.10f, .max_multiplier = 1.50f, .wide_fraction = 0.125f};
    CovarianceAdapter<2, 1> adapter{};
    adapter.reset(cma, 256);

    EXPECT_TRUE(adapter.enabled);
    EXPECT_EQ(adapter.wide_count, 32u);
    EXPECT_EQ(adapter.multiplier(0, 0, 0), 1.0f);
    EXPECT_EQ(adapter.multiplier(32, 0, 0), 1.0f);

    const float moments[2] = {0.0f, 4.0f * 0.2f * 0.2f};
    adapter.update(cma, params, moments);

    EXPECT_NEAR(adapter.std_multiplier[0][0], std::sqrt(0.75f), 1e-6f);
    EXPECT_NEAR(adapter.std_multiplier[0][1], 1.50f, 1e-6f);
    EXPECT_EQ(adapter.multiplier(10, 0, 0), 1.0f) << "wide-tail rollout stays at 1.0x";
    EXPECT_NEAR(adapter.multiplier(40, 0, 0), std::sqrt(0.75f), 1e-6f) << "core rollout uses adapted multiplier";
}

TEST(Covariance, EvolutionPathContractsAtRestAndWakesWhenWideScoutWins)
{
    const auto params = Parameters<1, 1>::uniform({{0.0f}}, 0.01f, {{0.2f}}, 6, Spline::Linear, 0.3f);
    const CovarianceParameters cma{.enabled = true, .beta_down = 0.25f, .beta_up = 0.50f, .min_multiplier = 0.005f, .max_multiplier = 1.50f, .wide_fraction = 0.125f, .path_rate = 0.25f, .path_gain = 6.0f};
    CovarianceAdapter<1, 1> adapter{};
    adapter.reset(cma, 256);

    const std::size_t knot_count = 4;
    float before[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float after[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float path[4] = {};
    const float stalled_moment[1] = {0.2f * 0.2f};

    for (int step = 0; step < 60; ++step) {
        const float sign = (step % 2 == 0) ? 1.0f : -1.0f;
        for (std::size_t i = 1; i < knot_count; ++i) {
            after[i] = sign * 1e-4f;
        }
        adapter.update(cma, params, stalled_moment, peach::control::mppi::sampling::WideTail::None, before, after, knot_count, path);
    }
    EXPECT_LT(adapter.std_multiplier[0][0], 0.01f) << "contracts past E_w[du^2] stall when narrow dominates";

    adapter.update(cma, params, stalled_moment, peach::control::mppi::sampling::WideTail::Won, before, after, knot_count, path);
    EXPECT_GT(adapter.std_multiplier[0][0], 0.65f) << "expands immediately when a wide scout beats the narrow cloud";
}
