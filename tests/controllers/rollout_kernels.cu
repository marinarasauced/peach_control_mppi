
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/args.cuh"
#include "peach_control_mppi/controllers/kernels.cuh"
#include "peach_control_mppi/controllers/rollout_kernels.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/device.cuh"
#include "support/fixtures.cuh"


namespace {

namespace controllers = peach::control::mppi::controllers;

using support::Integrator;

using ArgsT = controllers::Args<Integrator, Integrator, 1, 1, 1>;

constexpr std::uint32_t SAMPLES = 70;
constexpr std::uint32_t HORIZON = 6;
constexpr std::uint32_t SEGMENT = 2;
constexpr float START = 1.0f;
constexpr float VALUE = 0.4f;


peach::control::mppi::Parameters<1, 1> params(
    float noise_std,
    float weight
)
{
    return support::uniform<1>(weight, 0.5f, noise_std, SEGMENT);
}


std::vector<float> constant_knots()
{
    return std::vector<float>(peach::control::mppi::trajectory::knots::count_for_horizon(HORIZON, SEGMENT), VALUE);
}


std::vector<float> rollout_costs(
    support::Device& device,
    const peach::control::mppi::Parameters<1, 1>& p
)
{
    const auto knots = constant_knots();
    auto d_noise = device.zeroed<float>(knots.size() * SAMPLES);
    const auto d_args = device.upload(std::vector<ArgsT>{ArgsT{Integrator{}, Integrator{}, peach::control::mppi::dynamics::NoField, p, peach::control::mppi::sampling::Key::from_seed(3, 1), {{START}}, 0, HORIZON, {}, d_noise.data(), SAMPLES}});
    const auto d_knots = device.upload(knots);
    auto d_costs = device.upload(std::vector<float>(SAMPLES + 4, -7.0f));

    controllers::rollout_noise<ArgsT><<<support::grid(SAMPLES, controllers::BLOCK), controllers::BLOCK, 0, device.stream()>>>(d_args.data(), d_noise.data(), SAMPLES, static_cast<std::uint32_t>(knots.size()));
    controllers::rollout_costs<ArgsT><<<support::grid(SAMPLES, controllers::ROLLOUT_BLOCK), controllers::ROLLOUT_BLOCK, 0, device.stream()>>>(d_args.data(), d_knots.data(), knots.size(), d_costs.data(), SAMPLES);

    return device.download(d_costs);
}

} // namespace


TEST(RolloutKernels, WithoutNoiseEveryRolloutHasTheCostOfTheMeanPlan)
{
    const auto p = params(0.0f, 0.0f);
    support::Device device;

    const auto costs = rollout_costs(device, p);

    ASSERT_DEVICE_OK(device);
    const float want = support::constant_plan_cost(START, VALUE, p.dt, HORIZON);
    for (std::uint32_t k = 0; k < SAMPLES; ++k) {
        EXPECT_NEAR(costs[k], want, 1e-5f) << "rollout " << k;
    }
}

TEST(RolloutKernels, WithNoiseTheRolloutsHaveDifferentFiniteCosts)
{
    support::Device device;

    const auto costs = rollout_costs(device, params(0.5f, 1.0f));

    ASSERT_DEVICE_OK(device);
    for (std::uint32_t k = 0; k < SAMPLES; ++k) {
        EXPECT_TRUE(std::isfinite(costs[k])) << "rollout " << k;
    }
    EXPECT_LT(*std::min_element(costs.begin(), costs.begin() + SAMPLES), *std::max_element(costs.begin(), costs.begin() + SAMPLES));
}

TEST(RolloutKernels, RolloutCostsOnlyWritesTheRequestedRollouts)
{
    support::Device device;

    const auto costs = rollout_costs(device, params(0.5f, 1.0f));

    ASSERT_DEVICE_OK(device);
    for (std::uint32_t k = SAMPLES; k < SAMPLES + 4; ++k) {
        EXPECT_EQ(costs[k], -7.0f) << "entry " << k << " is past the last rollout";
    }
}
