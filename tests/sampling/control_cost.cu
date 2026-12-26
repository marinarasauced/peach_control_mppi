
#include <gtest/gtest.h>

#include <cstdint>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/sampling/control_cost.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/device.cuh"
#include "support/fixtures.cuh"


namespace {

peach::control::mppi::Parameters<1, 1> params(
    float weight
)
{
    return support::uniform<1>(weight, 0.1f, 1.0f, 1);
}


__host__ __device__ peach::control::mppi::trajectory::Knot<1, 1> knot(
    float value
)
{
    peach::control::mppi::trajectory::Knot<1, 1> k{};
    k[0][0] = value;

    return k;
}


struct CostCase {
    peach::control::mppi::Parameters<1, 1> p;
    float mean;
    float noise;

    __device__ void operator()(
        float* out
    ) const
    {
        out[0] = peach::control::mppi::sampling::control_cost(p, knot(mean), knot(noise));
    }
};


float cost(
    support::Device& device,
    const peach::control::mppi::Parameters<1, 1>& p,
    float mean,
    float noise
)
{
    return device.run(CostCase{p, mean, noise}, 1)[0];
}


struct TwoByTwoCase {
    peach::control::mppi::Parameters<2, 2> p;

    __device__ void operator()(
        float* out
    ) const
    {
        peach::control::mppi::trajectory::Knot<2, 2> mean{};
        peach::control::mppi::trajectory::Knot<2, 2> du{};

        for (int d = 0; d < 2; ++d) {
            for (int u = 0; u < 2; ++u) {
                mean[d][u] = 0.5f + 0.25f * static_cast<float>(2 * d + u);
                du[d][u] = 0.125f * static_cast<float>(2 * d + u + 1);
            }
        }

        out[0] = peach::control::mppi::sampling::control_cost(p, mean, du);
    }
};

} // namespace


TEST(ControlCost, IsZeroWithoutWeight)
{
    support::Device device;

    const float zero = cost(device, params(0.0f), 1.5f, -0.5f);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(zero, 0.0f);
}

TEST(ControlCost, IsLinearInTheWeight)
{
    support::Device device;

    const float one = cost(device, params(1.0f), 1.5f, -0.5f);
    const float three = cost(device, params(3.0f), 1.5f, -0.5f);

    ASSERT_DEVICE_OK(device);
    EXPECT_NEAR(three, 3.0f * one, 1e-5f);
}

TEST(ControlCost, IsHalfTheWeightTimesTheSquaredMeanWithoutNoise)
{
    const float weight = 2.0f;
    const float mean = 1.5f;
    support::Device device;

    const float c = cost(device, params(weight), mean, 0.0f);

    ASSERT_DEVICE_OK(device);
    EXPECT_NEAR(c, 0.5f * weight * mean * mean, 1e-6f);
}

TEST(ControlCost, IsZeroWhenMeanIsZero)
{
    support::Device device;

    const float with_noise = cost(device, params(2.0f), 0.0f, 3.0f);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(with_noise, 0.0f) << "a zero mean has no cross term and no squared mean term";
}

TEST(ControlCost, CrossTermChangesSignWithTheNoise)
{
    const auto p = params(2.0f);
    const float mean = 1.5f;
    const float noise = 0.5f;
    support::Device device;

    const float up = cost(device, p, mean, noise);
    const float down = cost(device, p, mean, -noise);

    ASSERT_DEVICE_OK(device);
    EXPECT_NEAR(up - down, 2.0f * 2.0f * mean * noise, 1e-5f) << "twice the weight times the mean times the noise";
    EXPECT_LT(down, up) << "noise against the mean costs less";
}

TEST(ControlCost, AddsOneTermPerOrderAndChannel)
{
    peach::control::mppi::Parameters<2, 2> p{};
    for (auto& row : p.noise_std) {
        row.fill(1.0f);
    }
    support::Device device;

    const float none = device.run(TwoByTwoCase{p}, 1)[0];

    float terms[2][2] = {};
    for (int d = 0; d < 2; ++d) {
        for (int u = 0; u < 2; ++u) {
            auto only = p;
            only.control_cost[d][u] = 1.0f;
            terms[d][u] = device.run(TwoByTwoCase{only}, 1)[0];
        }
    }

    auto all = p;
    for (auto& row : all.control_cost) {
        row.fill(1.0f);
    }
    const float total = device.run(TwoByTwoCase{all}, 1)[0];

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(none, 0.0f);
    float sum = 0.0f;
    for (int d = 0; d < 2; ++d) {
        for (int u = 0; u < 2; ++u) {
            EXPECT_NE(terms[d][u], 0.0f) << "order " << d << ", channel " << u;
            sum += terms[d][u];
        }
    }
    EXPECT_NEAR(total, sum, 1e-5f) << "the total is the sum of the terms";
}
