
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/sampling/noise.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/device.cuh"
#include "support/fixtures.cuh"
#include "support/noise.cuh"


namespace {

using support::Request;

constexpr std::uint32_t VARIANCE_SAMPLES = 50000;


template <std::size_t NU, std::size_t ND>
peach::control::mppi::trajectory::Knot<NU, ND> device_noise(
    support::Device& device,
    const peach::control::mppi::Parameters<NU, ND>& p,
    peach::control::mppi::sampling::Key key,
    std::uint32_t k,
    std::uint32_t i
)
{
    return support::noise<NU, ND>(device, p, key, {Request{k, i}})[0];
}


template <std::size_t NU, std::size_t ND>
peach::control::mppi::Parameters<NU, ND> params(
    float noise_std
)
{
    return peach::control::mppi::Parameters<NU, ND>::uniform(support::filled<ND>(0.0f), 0.5f, support::filled<ND>(noise_std), 3, support::smooth_spline(ND), 1.0f);
}

} // namespace


TEST(Noise, HasTheSamplingVariance)
{
    const auto p = params<1, 1>(0.5f);
    const auto key = peach::control::mppi::sampling::Key::from_seed(42, 3);
    support::Device device;

    const auto du = support::noise<1, 1>(device, p, key, support::one_knot_of_each_rollout(VARIANCE_SAMPLES, 1));

    ASSERT_DEVICE_OK(device);
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const auto& v : du) {
        sum += v[0][0];
        sum_sq += static_cast<double>(v[0][0]) * v[0][0];
    }
    EXPECT_NEAR(sum / VARIANCE_SAMPLES, 0.0, 0.02) << "zero mean";
    EXPECT_NEAR(sum_sq / VARIANCE_SAMPLES, 0.5 * 0.5, 0.015) << "variance is the squared standard deviation";
}

TEST(Noise, IsReproducible)
{
    const auto p = params<1, 1>(0.5f);
    const auto key = peach::control::mppi::sampling::Key::from_seed(42, 3);
    support::Device device;

    const auto first = device_noise(device, p, key, 5, 7);
    const auto second = device_noise(device, p, key, 5, 7);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(first, second);
}

TEST(Noise, DependsOnTheRolloutTheKnotAndTheKey)
{
    const auto p = params<1, 1>(0.5f);
    const auto key = peach::control::mppi::sampling::Key::from_seed(42, 3);
    support::Device device;

    const auto base = device_noise(device, p, key, 5, 7);
    const auto rollout = device_noise(device, p, key, 6, 7);
    const auto knot = device_noise(device, p, key, 5, 8);
    const auto iteration = device_noise(device, p, peach::control::mppi::sampling::Key::from_seed(42, 4), 5, 7);
    const auto seed = device_noise(device, p, peach::control::mppi::sampling::Key::from_seed(43, 3), 5, 7);

    ASSERT_DEVICE_OK(device);
    EXPECT_NE(base, rollout) << "another rollout";
    EXPECT_NE(base, knot) << "another knot";
    EXPECT_NE(base, iteration) << "another iteration";
    EXPECT_NE(base, seed) << "another seed";
}

TEST(Noise, FirstKnotHasNoNoise)
{
    const auto p = params<1, 2>(0.5f);
    const auto key = peach::control::mppi::sampling::Key::from_seed(4, 1);
    support::Device device;

    const auto first = device_noise(device, p, key, 7, 0);
    const auto second = device_noise(device, p, key, 7, 1);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(first, (peach::control::mppi::trajectory::Knot<1, 2>{}));
    EXPECT_NE(second, (peach::control::mppi::trajectory::Knot<1, 2>{}));
}

TEST(Noise, ZeroOrderHoldSamplesFirstKnot)
{
    auto p = params<1, 1>(0.5f);
    p.spline = peach::control::mppi::trajectory::Spline::Zero;
    const auto key = peach::control::mppi::sampling::Key::from_seed(4, 1);
    support::Device device;

    const auto first = device_noise(device, p, key, 7, 0);

    ASSERT_DEVICE_OK(device);
    EXPECT_NE(first[0][0], 0.0f);
}

TEST(Noise, EveryOrderHasItsOwnNoise)
{
    const auto key = peach::control::mppi::sampling::Key::from_seed(9, 2);
    support::Device device;

    const auto linear = device_noise(device, params<1, 1>(0.5f), key, 4, 5);
    const auto cubic = device_noise(device, params<1, 2>(0.5f), key, 4, 5);
    const auto quintic = device_noise(device, params<1, 3>(0.5f), key, 4, 5);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(linear[0], cubic[0]) << "order zero does not depend on the number of orders";
    EXPECT_EQ(linear[0], quintic[0]);
    EXPECT_EQ(cubic[1], quintic[1]);
    EXPECT_NE(quintic[0], quintic[1]);
    EXPECT_NE(quintic[1], quintic[2]);
}

TEST(Noise, FillsMoreThanFourChannels)
{
    support::Device device;

    const auto du = device_noise(device, params<9, 2>(1.0f), peach::control::mppi::sampling::Key::from_seed(1, 0), 1, 1);

    ASSERT_DEVICE_OK(device);
    for (int d = 0; d < 2; ++d) {
        for (int u = 0; u < 9; ++u) {
            EXPECT_NE(du[d][u], 0.0f) << "order " << d << ", channel " << u;
        }
    }
    EXPECT_NE(du[0][0], du[0][4]) << "channels of different groups of four";
    EXPECT_NE(du[0][4], du[0][8]);
    EXPECT_NE(du[0][8], du[1][8]);
}

TEST(Noise, IsLinearInTheStandardDeviation)
{
    const auto key = peach::control::mppi::sampling::Key::from_seed(3, 3);
    support::Device device;

    const auto small = device_noise(device, params<2, 1>(0.5f), key, 2, 3);
    const auto large = device_noise(device, params<2, 1>(1.0f), key, 2, 3);

    ASSERT_DEVICE_OK(device);
    for (int u = 0; u < 2; ++u) {
        EXPECT_EQ(large[0][u], 2.0f * small[0][u]) << "channel " << u;
    }
}

TEST(Noise, AnOrderWithZeroStandardDeviationDrawsNoNoise)
{
    const auto key = peach::control::mppi::sampling::Key::from_seed(11, 5);
    auto p = params<1, 3>(0.5f);
    support::Device device;

    const auto all = device_noise(device, p, key, 2, 4);
    p.noise_std[2][0] = 0.0f;
    const auto without = device_noise(device, p, key, 2, 4);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(without[2][0], 0.0f);
    EXPECT_EQ(without[0], all[0]) << "the other orders keep their noise";
    EXPECT_EQ(without[1], all[1]);
}
