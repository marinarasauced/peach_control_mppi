
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>

#include "peach_control_mppi/config.cuh"


namespace {

using peach::control::mppi::ParametersError;
using peach::control::mppi::trajectory::Spline;


peach::control::mppi::Parameters<1, 2> valid()
{
    return peach::control::mppi::Parameters<1, 2>::uniform({{0.0f, 0.0f}}, 0.01f, {{0.5f, 1.0f}}, 6, Spline::Hermite3, 1.0f);
}

} // namespace


TEST(Config, ValidParametersPass)
{
    EXPECT_EQ(valid().check(), ParametersError::None);
    EXPECT_EQ(valid().check_size(50, 1024), ParametersError::None);
}

TEST(Config, UniformCopiesTheValuesToEveryChannel)
{
    const auto p = peach::control::mppi::Parameters<3, 2>::uniform({{1.0f, 2.0f}}, 0.01f, {{0.5f, 0.25f}}, 6, Spline::Hermite3, 1.0f);

    for (int u = 0; u < 3; ++u) {
        EXPECT_EQ(p.control_cost[0][u], 1.0f);
        EXPECT_EQ(p.control_cost[1][u], 2.0f);
        EXPECT_EQ(p.noise_std[0][u], 0.5f);
        EXPECT_EQ(p.noise_std[1][u], 0.25f);
    }
}

TEST(Config, EachCheckRejectsItsField)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto with = [](auto change) {
        auto p = valid();
        change(p);

        return p.check();
    };

    EXPECT_EQ(with([](auto& p) { p.dt = 0.0f; }), ParametersError::Dt);
    EXPECT_EQ(with([&](auto& p) { p.dt = nan; }), ParametersError::Dt);
    EXPECT_EQ(with([](auto& p) { p.spline = Spline::Hermite5; }), ParametersError::Spline);
    EXPECT_EQ(with([](auto& p) { p.steps_per_spline_segment = 0; }), ParametersError::StepsPerSplineSegment);
    EXPECT_EQ(with([](auto& p) { p.noise_std[1][0] = -0.1f; }), ParametersError::NoiseStd);
    EXPECT_EQ(with([&](auto& p) { p.control_cost[0][0] = nan; }), ParametersError::Cost);
    EXPECT_EQ(with([](auto& p) { p.control_cost[1][0] = -1.0f; }), ParametersError::Cost);
}

TEST(Config, TemperatureMustBeFiniteAndPositive)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto with = [](float temperature) {
        auto p = valid();
        p.temperature = temperature;

        return p.check();
    };

    EXPECT_EQ(with(0.0f), ParametersError::Temperature);
    EXPECT_EQ(with(-1.0f), ParametersError::Temperature);
    EXPECT_EQ(with(nan), ParametersError::Temperature);
    EXPECT_EQ(with(0.5f), ParametersError::None);
}

TEST(Config, ProblemSizeMustFitIn32Bits)
{
    EXPECT_EQ(valid().check_size(0, 1), ParametersError::Horizon);
    EXPECT_EQ(valid().check_size(50, 0), ParametersError::Samples);
    EXPECT_EQ(valid().check_size(static_cast<std::size_t>(1) << 33, 1), ParametersError::Horizon);
    EXPECT_EQ(valid().check_size(50, static_cast<std::size_t>(1) << 33), ParametersError::Samples);
}

TEST(Config, StructureMustNotChange)
{
    const auto p = valid();
    EXPECT_EQ(p.check_compatible(p), ParametersError::None);

    auto q = p;
    q.temperature = 3.0f;
    q.noise_std[0][0] = 0.1f;
    EXPECT_EQ(p.check_compatible(q), ParametersError::None) << "the weights and the noise may change";

    q = p;
    q.steps_per_spline_segment = 7;
    EXPECT_EQ(p.check_compatible(q), ParametersError::Structure);

    q = p;
    q.dt = 0.02f;
    EXPECT_EQ(p.check_compatible(q), ParametersError::Structure);

    q = p;
    q.spline = Spline::Linear;
    EXPECT_EQ(p.check_compatible(q), ParametersError::Structure);
}

TEST(Config, SegmentDurationIsTheSegmentStepsTimesDt)
{
    EXPECT_NEAR(valid().h(), static_cast<float>(valid().steps_per_spline_segment) * valid().dt, 1e-6f);
}

TEST(Config, EveryErrorHasItsOwnMessage)
{
    std::set<std::string> messages;

    for (std::uint8_t e = static_cast<std::uint8_t>(ParametersError::None); e <= static_cast<std::uint8_t>(ParametersError::Threads); ++e) {
        const std::string message = peach::control::mppi::message(static_cast<ParametersError>(e));
        EXPECT_FALSE(message.empty()) << "error " << static_cast<int>(e);
        EXPECT_NE(message, "unknown error") << "error " << static_cast<int>(e);
        messages.insert(message);
    }

    EXPECT_EQ(messages.size(), static_cast<std::size_t>(ParametersError::Threads) + 1) << "the messages are different";
}
