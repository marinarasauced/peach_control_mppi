
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "peach_control_mppi/update/weighting.cuh"
#include "support/fixtures.cuh"
#include "support/weighting.cuh"


namespace {

constexpr float INF = std::numeric_limits<float>::infinity();


std::vector<float> weights(
    const std::vector<float>& costs,
    float temperature
)
{
    const float min = *std::min_element(costs.begin(), costs.end());
    std::vector<float> w;

    for (const float c : costs) {
        w.push_back(peach::control::mppi::weighting::weight(c, min, temperature));
    }

    return w;
}

} // namespace


TEST(Weighting, WeightIsOneAtTheMinimumCost)
{
    EXPECT_EQ(peach::control::mppi::weighting::weight(3.0f, 3.0f, 0.1f), 1.0f);
}

TEST(Weighting, WeightFallsAsTheCostRises)
{
    EXPECT_LT(peach::control::mppi::weighting::weight(3.1f, 3.0f, 0.1f), peach::control::mppi::weighting::weight(3.05f, 3.0f, 0.1f));
    EXPECT_GT(peach::control::mppi::weighting::weight(3.1f, 3.0f, 0.1f), 0.0f);
}

TEST(Weighting, WeightIsZeroAtInfiniteCost)
{
    EXPECT_EQ(peach::control::mppi::weighting::weight(INF, 1.0f, 1.0f), 0.0f);
}

TEST(Weighting, WeightFallsByEOverTheTemperature)
{
    const float temperature = 0.25f;
    const float w = peach::control::mppi::weighting::weight(2.0f + temperature, 2.0f, temperature);

    EXPECT_NEAR(w, std::exp(-1.0f), 1e-6f);
}

TEST(Weighting, WeightIgnoresAnOffsetOfTheCosts)
{
    EXPECT_NEAR(peach::control::mppi::weighting::weight(5.5f, 5.0f, 2.0f), peach::control::mppi::weighting::weight(105.5f, 105.0f, 2.0f), 1e-5f);
}

TEST(Weighting, EffectiveSampleSizeOfEqualCostsIsTheNumberOfRollouts)
{
    const std::vector<float> equal(8, 3.0f);

    EXPECT_EQ(support::weighting::effective_sample_size(equal.data(), equal.size(), 1.0f), 8.0f);
}

TEST(Weighting, EffectiveSampleSizeOfOneCheapRolloutIsOne)
{
    const float costs[] = {0.0f, 100.0f, 100.0f, 100.0f};

    EXPECT_NEAR(support::weighting::effective_sample_size(costs, 4, 1.0f), 1.0f, 1e-6f);
}

TEST(Weighting, EffectiveSampleSizeStaysBetweenOneAndTheNumberOfRollouts)
{
    const std::vector<float> costs = support::uneven_costs(64);

    for (const float temperature : {0.05f, 0.5f, 5.0f, 500.0f}) {
        const float ess = support::weighting::effective_sample_size(costs.data(), costs.size(), temperature);
        EXPECT_GE(ess, 1.0f - 1e-5f) << "temperature " << temperature;
        EXPECT_LE(ess, 64.0f + 1e-3f) << "temperature " << temperature;
    }
}

TEST(Weighting, EffectiveSampleSizeGrowsWithTheTemperature)
{
    const std::vector<float> costs = support::uneven_costs(64);

    EXPECT_LT(support::weighting::effective_sample_size(costs.data(), costs.size(), 0.1f), support::weighting::effective_sample_size(costs.data(), costs.size(), 10.0f));
}

TEST(Weighting, EffectiveSampleSizeIgnoresInfiniteCosts)
{
    const float one_finite[] = {1.0f, INF};
    const float none_finite[] = {INF, INF, INF, INF};

    EXPECT_EQ(support::weighting::effective_sample_size(one_finite, 2, 1.0f), 1.0f);
    EXPECT_EQ(support::weighting::effective_sample_size(none_finite, 4, 1.0f), 0.0f);
}

TEST(Weighting, EffectiveTemperatureIsTheTemperatureTimesTheSpreadOfTheCosts)
{
    const float costs[] = {10.0f, 12.0f, 14.0f, INF};
    const float temperature = 0.5f;

    float mean = 0.0f;
    float mean_square = 0.0f;
    for (int i = 0; i < 3; ++i) {
        const float d = costs[i] - costs[0];
        mean += d / 3.0f;
        mean_square += d * d / 3.0f;
    }
    const float spread = std::sqrt(mean_square - mean * mean);

    EXPECT_NEAR(support::weighting::effective_temperature(temperature, costs, 4), temperature * spread, 1e-6f);
}

TEST(Weighting, WeightsDoNotDependOnTheScaleOfTheCosts)
{
    const std::vector<float> costs = {10.0f, 12.0f, 14.0f, 11.0f};
    std::vector<float> scaled;

    for (const float c : costs) {
        scaled.push_back(7.0f * c);
    }

    const auto a = weights(costs, support::weighting::effective_temperature(0.5f, costs.data(), costs.size()));
    const auto b = weights(scaled, support::weighting::effective_temperature(0.5f, scaled.data(), scaled.size()));

    for (std::size_t i = 0; i < costs.size(); ++i) {
        EXPECT_NEAR(a[i], b[i], 1e-5f) << "rollout " << i;
    }
}

TEST(Weighting, EffectiveTemperatureStaysPositiveForEqualCosts)
{
    const float costs[] = {3.0f, 3.0f, 3.0f};

    EXPECT_GT(support::weighting::effective_temperature(0.5f, costs, 3), 0.0f);
}

TEST(Weighting, EffectiveTemperatureWithoutFiniteCostsIsTheTemperature)
{
    const float costs[] = {INF, INF};

    EXPECT_EQ(support::weighting::effective_temperature(0.5f, costs, 2), 0.5f);
    EXPECT_EQ(support::weighting::effective_temperature(0.5f, nullptr, 0), 0.5f);
}
