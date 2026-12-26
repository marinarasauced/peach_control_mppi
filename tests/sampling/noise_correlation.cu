
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/sampling/noise.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/device.cuh"
#include "support/fixtures.cuh"
#include "support/noise.cuh"


namespace {

using support::Request;

constexpr std::uint32_t SAMPLES = 40000;


peach::control::mppi::Parameters<1, 1> params(
    std::uint32_t m,
    float tau
)
{
    auto p = support::uniform<1>(0.0f, 0.5f, 0.5f, m);
    p.noise_correlation_time = tau;

    return p;
}


/// Returns the noise of knots `a` and `b` of each rollout.
std::pair<std::vector<float>, std::vector<float>> pair_of_knots(
    const peach::control::mppi::Parameters<1, 1>& p,
    std::uint32_t a,
    std::uint32_t b
)
{
    support::Device device;
    const auto key = peach::control::mppi::sampling::Key::from_seed(7, 2);
    const auto na = support::noise<1, 1>(device, p, key, support::one_knot_of_each_rollout(SAMPLES, a));
    const auto nb = support::noise<1, 1>(device, p, key, support::one_knot_of_each_rollout(SAMPLES, b));
    EXPECT_TRUE(device.status().ok()) << device.status().message();
    std::vector<float> xa(SAMPLES), xb(SAMPLES);
    for (std::uint32_t k = 0; k < SAMPLES; ++k) {
        xa[k] = na[k][0][0];
        xb[k] = nb[k][0][0];
    }

    return {xa, xb};
}


double variance(const std::vector<float>& x)
{
    double s = 0.0;
    for (const float v : x) { s += static_cast<double>(v) * v; }

    return s / static_cast<double>(x.size());
}


double correlation(const std::vector<float>& x, const std::vector<float>& y)
{
    double sxy = 0.0;
    for (std::size_t k = 0; k < x.size(); ++k) { sxy += static_cast<double>(x[k]) * y[k]; }

    return sxy / static_cast<double>(x.size()) / std::sqrt(variance(x) * variance(y));
}

} // namespace


TEST(NoiseCorrelation, ZeroTimeKeepsIndependentKnots)
{
    const auto [a, b] = pair_of_knots(params(3, 0.0f), 2, 3);
    EXPECT_NEAR(correlation(a, b), 0.0, 0.02);
    EXPECT_NEAR(variance(a), 0.25, 0.01);
}

TEST(NoiseCorrelation, KeepsTheVarianceOfEachKnot)
{
    for (std::uint32_t i : {1u, 2u, 5u}) {
        const auto [a, b] = pair_of_knots(params(3, 3.0f), i, i);
        EXPECT_NEAR(variance(a), 0.25, 0.01) << "knot " << i;
    }
}

TEST(NoiseCorrelation, AdjacentKnotsCorrelateByTheirTimeApart)
{
    // h = 3 * 0.5 = 1.5 s, tau = 3 s : rho = exp(-0.5)
    const auto [a, b] = pair_of_knots(params(3, 3.0f), 2, 3);
    EXPECT_NEAR(correlation(a, b), std::exp(-0.5), 0.02);
}

TEST(NoiseCorrelation, CorrelationDependsOnTimeNotOnKnotCount)
{
    // the same 3 s apart : two knots at h = 1.5 s, one knot at h = 3 s
    const auto [a1, b1] = pair_of_knots(params(3, 3.0f), 2, 4);
    const auto [a2, b2] = pair_of_knots(params(6, 3.0f), 2, 3);
    EXPECT_NEAR(correlation(a1, b1), std::exp(-1.0), 0.02);
    EXPECT_NEAR(correlation(a2, b2), std::exp(-1.0), 0.02);
}

TEST(NoiseCorrelation, RejectsANegativeTime)
{
    EXPECT_NE(params(3, -1.0f).check(), peach::control::mppi::ParametersError::None);
}

TEST(NoiseBuffer, MatchesTheAR1Recurrence)
{
    const std::uint32_t samples = 64;
    const std::uint32_t knots = 7;
    const auto key = peach::control::mppi::sampling::Key::from_seed(7, 3);
    support::Device device;
    const auto white = support::noise_buffer<1, 1>(device, params(3, 0.0f), key, samples, knots);
    const auto correlated = support::noise_buffer<1, 1>(device, params(3, 3.0f), key, samples, knots);
    ASSERT_DEVICE_OK(device);
    const float rho = std::exp(-1.5f / 3.0f);
    const float gain = std::sqrt(1.0f - rho * rho);

    for (std::uint32_t k = 0; k < samples; ++k) {
        const std::size_t first = peach::control::mppi::sampling::impl::noise_index<1, 1>(samples, k, 1, 0, 0);
        float e = white[first];
        EXPECT_NEAR(correlated[first], e, 1e-6f) << "k " << k << " i 1";
        for (std::uint32_t i = 2; i < knots; ++i) {
            const std::size_t idx = peach::control::mppi::sampling::impl::noise_index<1, 1>(samples, k, i, 0, 0);
            e = rho * e + gain * white[idx];
            EXPECT_NEAR(correlated[idx], e, 1e-5f) << "k " << k << " i " << i;
        }
    }
}
