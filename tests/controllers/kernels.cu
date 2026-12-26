
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/kernels.cuh"
#include "peach_control_mppi/cuda/launch.cuh"
#include "peach_control_mppi/sampling/covariance.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "peach_control_mppi/update/update.cuh"
#include "peach_control_mppi/update/weighting.cuh"
#include "support/device.cuh"
#include "support/fixtures.cuh"
#include "support/noise.cuh"
#include "support/weighting.cuh"


namespace {

namespace kernels = peach::control::mppi::controllers;

constexpr float INF = std::numeric_limits<float>::infinity();

constexpr std::uint32_t SAMPLES = 300;
constexpr std::size_t KNOTS = 4;


struct TestArgs {

    static constexpr std::size_t NU = 1;
    static constexpr std::size_t ND = 1;

    peach::control::mppi::Parameters<1, 1> params;
    peach::control::mppi::sampling::Key key;
    peach::control::mppi::sampling::CovarianceAdapter<1, 1> covariance{};
    const float* noise = nullptr;
    std::uint32_t noise_samples = 0;
};


struct Outcome {

    std::vector<float> weights;
    std::vector<float> stats;
    std::vector<float> next_knots;
};


class Kernels : public ::testing::Test {
protected:

    Outcome run_update()
    {
        const std::uint32_t chunks = peach::control::mppi::cuda::blocks(SAMPLES, kernels::SPAN);
        const std::uint32_t partial_count = static_cast<std::uint32_t>(KNOTS) * chunks;

        auto d_noise = device.zeroed<float>(KNOTS * SAMPLES);
        TestArgs a = args;
        a.noise = d_noise.data();
        a.noise_samples = SAMPLES;

        const auto d_args = device.upload(std::vector<TestArgs>{a});
        const auto d_costs = device.upload(costs);
        const auto d_knots = device.upload(knots);
        auto d_weights = device.zeroed<float>(SAMPLES);
        auto d_stats = device.zeroed<float>(3);
        auto d_next = device.zeroed<float>(KNOTS);
        auto d_partials = device.zeroed<peach::control::mppi::trajectory::Knot<1, 1>>(partial_count);

        kernels::rollout_noise<TestArgs><<<support::grid(SAMPLES, kernels::BLOCK), kernels::BLOCK, 0, device.stream()>>>(d_args.data(), d_noise.data(), SAMPLES, static_cast<std::uint32_t>(KNOTS));
        kernels::rollout_weights<TestArgs><<<1, kernels::NORMALIZER_BLOCK, 0, device.stream()>>>(d_args.data(), d_costs.data(), SAMPLES, d_weights.data(), d_stats.data());
        kernels::rollout_noise_sums<TestArgs><<<support::grid(partial_count * kernels::WARP, kernels::BLOCK), kernels::BLOCK, 0, device.stream()>>>(d_args.data(), d_weights.data(), SAMPLES, chunks, partial_count, d_partials.data());
        kernels::combine<TestArgs><<<support::grid(KNOTS * kernels::WARP, kernels::BLOCK), kernels::BLOCK, 0, device.stream()>>>(d_partials.data(), chunks, d_stats.data(), d_knots.data(), KNOTS, d_next.data());

        return {device.download(d_weights), device.download(d_stats), device.download(d_next)};
    }


    std::vector<float> noise_of_the_rollouts()
    {
        std::vector<support::Request> requests;
        for (std::uint32_t k = 0; k < SAMPLES; ++k) {
            for (std::uint32_t i = 0; i < KNOTS; ++i) {
                requests.push_back({k, i});
            }
        }

        std::vector<float> noise;
        for (const auto& knot : support::noise<1, 1>(device, args.params, args.key, requests)) {
            noise.push_back(knot[0][0]);
        }

        return noise;
    }


    support::Device device;
    const TestArgs args{peach::control::mppi::Parameters<1, 1>::uniform({{0.0f}}, 0.1f, {{0.5f}}, 2, peach::control::mppi::trajectory::Spline::Linear, 1.0f), peach::control::mppi::sampling::Key::from_seed(5, 2)};
    std::vector<float> costs = support::uneven_costs(SAMPLES);
    const std::vector<float> knots = {0.5f, -1.0f, 2.0f, 0.25f};
};

} // namespace


TEST_F(Kernels, WeightsMatchTheHostWeights)
{
    const auto out = run_update();

    ASSERT_DEVICE_OK(device);
    const float min = *std::min_element(costs.begin(), costs.end());
    const float temperature = support::weighting::effective_temperature(args.params.temperature, costs.data(), costs.size());
    for (std::uint32_t k = 0; k < SAMPLES; ++k) {
        EXPECT_NEAR(out.weights[k], peach::control::mppi::weighting::weight(costs[k], min, temperature), 1e-4f) << "rollout " << k;
    }
}

TEST_F(Kernels, StatsAreTheMinimumCostAndTheSumsOfTheWeights)
{
    const auto out = run_update();

    ASSERT_DEVICE_OK(device);
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (const float w : out.weights) {
        sum += w;
        sum_sq += w * w;
    }
    EXPECT_EQ(out.stats[0], *std::min_element(costs.begin(), costs.end()));
    EXPECT_NEAR(out.stats[1], sum, 1e-3f * sum);
    EXPECT_NEAR(out.stats[2], sum_sq, 1e-3f * sum_sq);
}

TEST_F(Kernels, AnInfiniteCostHasZeroWeight)
{
    costs[13] = INF;

    const auto out = run_update();

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(out.weights[13], 0.0f);
    EXPECT_GT(out.stats[1], 0.0f);
}

TEST_F(Kernels, UpdatedKnotsAddTheWeightedMeanNoise)
{
    const auto out = run_update();
    const auto noise = noise_of_the_rollouts();

    ASSERT_DEVICE_OK(device);
    float weight_sum = 0.0f;
    for (const float w : out.weights) {
        weight_sum += w;
    }
    for (std::size_t i = 0; i < KNOTS; ++i) {
        float weighted = 0.0f;
        for (std::uint32_t k = 0; k < SAMPLES; ++k) {
            weighted += out.weights[k] * noise[k * KNOTS + i];
        }
        EXPECT_NEAR(out.next_knots[i], peach::control::mppi::update(knots[i], weighted, weight_sum), 1e-4f) << "knot " << i;
    }
}

TEST_F(Kernels, TheFirstKnotKeepsItsValue)
{
    const auto out = run_update();

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(out.next_knots[0], knots[0]) << "the first knot has no noise";
    EXPECT_NE(out.next_knots[1], knots[1]);
}

TEST_F(Kernels, KnotsStayWhenEveryCostIsInfinite)
{
    costs.assign(SAMPLES, INF);

    const auto out = run_update();

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(out.next_knots, knots);
}
