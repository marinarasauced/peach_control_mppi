
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/baseline/mppi.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/update/weighting.cuh"
#include "support/fixtures.cuh"
#include "support/weighting.cuh"


namespace {

using support::FieldCost;
using support::Integrator;
using support::knots_of;

constexpr std::size_t HORIZON = 10;
constexpr std::size_t SAMPLES = 64;
constexpr std::uint64_t SEED = 5;


peach::control::mppi::Parameters<1, 1> params()
{
    return support::uniform<1>(0.0f, 0.02f, 0.5f, 5);
}


struct Baseline {

    template <typename Cost>
    using With = peach::control::mppi::controllers::baseline::BaselineMPPI<Integrator, Cost, 1, 1, 1>;
};


template <typename T>
class ControllerEngine : public ::testing::Test {
protected:

    template <typename Cost = Integrator>
    static auto make(
        Cost cost = Cost{}
    )
    {
        using C = typename T::template With<Cost>;
        auto c = std::make_unique<C>();
        EXPECT_TRUE(c->init(Integrator{}, cost, params(), HORIZON, SAMPLES, SEED).ok());

        return c;
    }
};


using Controllers = ::testing::Types<Baseline>;
TYPED_TEST_SUITE(ControllerEngine, Controllers);

} // namespace


TYPED_TEST(ControllerEngine, SizesFollowTheProblem)
{
    const auto c = TestFixture::make();

    EXPECT_EQ(c->samples(), SAMPLES);
    EXPECT_EQ(c->knots_length(), peach::control::mppi::trajectory::knots::count_for_horizon(HORIZON, params().steps_per_spline_segment));
    EXPECT_EQ(c->phase(), 0u);
}

TYPED_TEST(ControllerEngine, StartsWithAZeroPlan)
{
    const auto c = TestFixture::make();

    for (const float k : knots_of(*c)) {
        EXPECT_EQ(k, 0.0f);
    }
}

TYPED_TEST(ControllerEngine, ParametersAreTheOnesOfInit)
{
    const auto c = TestFixture::make();

    EXPECT_EQ(c->params().dt, params().dt);
    EXPECT_EQ(c->params().noise_std[0][0], params().noise_std[0][0]);
}

TYPED_TEST(ControllerEngine, SetKnotsReplacesTheMeanAndChecksTheLength)
{
    auto c = TestFixture::make();
    std::vector<float> knots(c->knots_length(), 0.25f);

    ASSERT_TRUE(c->set_knots(knots.data(), knots.size()).ok());
    EXPECT_EQ(knots_of(*c), knots);

    const auto wrong = c->set_knots(knots.data(), knots.size() - 1);
    EXPECT_FALSE(wrong.ok());
    EXPECT_EQ(wrong.config, peach::control::mppi::ParametersError::Knot);
    EXPECT_EQ(knots_of(*c), knots) << "a wrong length changes nothing";
}

TYPED_TEST(ControllerEngine, SetParamsKeepsTheStructure)
{
    auto c = TestFixture::make();
    auto p = params();
    p.temperature = 3.0f;
    p.noise_std[0][0] = 0.25f;

    ASSERT_TRUE(c->set_params(p).ok());
    EXPECT_EQ(c->params().temperature, 3.0f);

    p.steps_per_spline_segment = 7;
    const auto s = c->set_params(p);
    EXPECT_FALSE(s.ok());
    EXPECT_EQ(s.config, peach::control::mppi::ParametersError::Structure);
    EXPECT_EQ(c->params().steps_per_spline_segment, 5u);
}

TYPED_TEST(ControllerEngine, SetParamsRejectsInvalidParameters)
{
    auto c = TestFixture::make();
    auto p = params();
    p.dt = -1.0f;

    EXPECT_FALSE(c->set_params(p).ok());
}

TYPED_TEST(ControllerEngine, NoiseKeyIsTheKeyOfTheLastIteration)
{
    auto c = TestFixture::make();
    ASSERT_TRUE(c->optimize({{1.0f}}).ok());
    EXPECT_TRUE(c->noise_key() == peach::control::mppi::sampling::Key::from_seed(SEED, 0));

    ASSERT_TRUE(c->optimize({{1.0f}}).ok());
    EXPECT_TRUE(c->noise_key() == peach::control::mppi::sampling::Key::from_seed(SEED, 1));
}

TYPED_TEST(ControllerEngine, CostsAreFiniteAndTheSizeIsChecked)
{
    auto c = TestFixture::make();
    ASSERT_TRUE(c->optimize({{1.0f}}).ok());
    std::vector<float> costs(SAMPLES);

    ASSERT_TRUE(c->costs(costs.data(), costs.size()).ok());
    for (const float cost : costs) {
        EXPECT_TRUE(std::isfinite(cost));
    }
    EXPECT_FALSE(c->costs(costs.data(), costs.size() - 1).ok());
}

TYPED_TEST(ControllerEngine, EffectiveSampleSizeIsBetweenOneAndTheNumberOfRollouts)
{
    auto c = TestFixture::make();
    ASSERT_TRUE(c->optimize({{1.0f}}).ok());

    const float ess = c->effective_sample_size();
    EXPECT_GE(ess, 1.0f);
    EXPECT_LE(ess, static_cast<float>(SAMPLES));
}

TYPED_TEST(ControllerEngine, EffectiveSampleSizeMatchesTheHostValue)
{
    auto c = TestFixture::make();
    ASSERT_TRUE(c->optimize({{1.0f}}).ok());
    std::vector<float> costs(SAMPLES);
    ASSERT_TRUE(c->costs(costs.data(), costs.size()).ok());

    const float temperature = support::weighting::effective_temperature(c->params().temperature, costs.data(), costs.size());
    const float host = support::weighting::effective_sample_size(costs.data(), costs.size(), temperature);

    EXPECT_NEAR(c->effective_sample_size(), host, 1e-3f * host);
}

TYPED_TEST(ControllerEngine, SetFieldReplacesTheDataThatTheCostReads)
{
    auto c = TestFixture::template make<FieldCost>();
    std::vector<float> costs(SAMPLES);

    const float one[2] = {1.0f, 0.0f};
    const float three[2] = {3.0f, 0.0f};
    ASSERT_TRUE(c->set_field(one, 2).ok());
    ASSERT_TRUE(c->optimize({{1.0f}}).ok());
    ASSERT_TRUE(c->costs(costs.data(), costs.size()).ok());
    const float first = costs[0];

    auto d = TestFixture::template make<FieldCost>();
    ASSERT_TRUE(d->set_field(three, 2).ok());
    ASSERT_TRUE(d->optimize({{1.0f}}).ok());
    ASSERT_TRUE(d->costs(costs.data(), costs.size()).ok());

    EXPECT_NEAR(costs[0], 3.0f * first, 1e-4f * costs[0]) << "the running cost is linear in the field";
}

TYPED_TEST(ControllerEngine, AnEmptyFieldKeepsTheOldOne)
{
    auto c = TestFixture::template make<FieldCost>();
    const float two[2] = {2.0f, 0.0f};
    ASSERT_TRUE(c->set_field(two, 2).ok());
    ASSERT_TRUE(c->set_field(nullptr, 0).ok());
    std::vector<float> costs(SAMPLES);

    ASSERT_TRUE(c->optimize({{1.0f}}).ok());
    ASSERT_TRUE(c->costs(costs.data(), costs.size()).ok());
    EXPECT_GT(costs[0], 0.0f) << "the field of two is still used";
}

TYPED_TEST(ControllerEngine, GraphGivesTheSameIterationsAsPlainLaunches)
{
    auto plain = TestFixture::make();
    auto graph = TestFixture::make();
    ASSERT_TRUE(graph->enable_graph().ok());

    for (int i = 0; i < 5; ++i) {
        ASSERT_TRUE(plain->optimize({{1.0f}}).ok());
        ASSERT_TRUE(graph->optimize({{1.0f}}).ok());
        EXPECT_EQ(knots_of(*plain), knots_of(*graph)) << "iteration " << i;
    }
}

TYPED_TEST(ControllerEngine, ParametersChangedAfterTheCaptureReachTheGraph)
{
    auto plain = TestFixture::make();
    auto graph = TestFixture::make();
    ASSERT_TRUE(graph->enable_graph().ok());
    ASSERT_TRUE(plain->optimize({{1.0f}}).ok());
    ASSERT_TRUE(graph->optimize({{1.0f}}).ok());

    auto p = params();
    p.temperature = 0.5f;
    ASSERT_TRUE(plain->set_params(p).ok());
    ASSERT_TRUE(graph->set_params(p).ok());
    ASSERT_TRUE(plain->optimize({{1.0f}}).ok());
    ASSERT_TRUE(graph->optimize({{1.0f}}).ok());

    EXPECT_EQ(knots_of(*plain), knots_of(*graph));
}

TYPED_TEST(ControllerEngine, SyncAndStreamAreAvailable)
{
    const auto c = TestFixture::make();

    EXPECT_TRUE(c->sync().ok());
    EXPECT_NE(c->stream().get(), nullptr);
}
