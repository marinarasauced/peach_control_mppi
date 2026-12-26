
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <cuda/std/array>
#include <cuda/std/limits>
#include <cuda/std/utility>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/cost.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/rollout.cuh"
#include "peach_control_mppi/sampling/noise.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/device.cuh"
#include "support/fixtures.cuh"


namespace {

namespace spline = peach::control::mppi::trajectory::spline;

using support::array1;
using support::FieldCost;
using support::Integrator;

constexpr float INF = std::numeric_limits<float>::infinity();


struct Shaped : Integrator {
    __host__ __device__ float terminal_cost(
        const ::cuda::std::array<float, 1>& x
    ) const
    {
        return 10.0f * x[0];
    }
};


struct FieldDynamics : Integrator {
    __host__ __device__ peach::control::mppi::dynamics::Step<1, peach::control::mppi::dynamics::NoInfo> step_with_field(
        const ::cuda::std::array<float, 1>& x,
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3>& u,
        float dt,
        peach::control::mppi::dynamics::Field field
    ) const
    {
        return {{{x[0] + field[0] * u[0][0] * dt}}, {}};
    }
};


struct Diverging : Integrator {
    __host__ __device__ peach::control::mppi::dynamics::Step<1, peach::control::mppi::dynamics::NoInfo> step(
        const ::cuda::std::array<float, 1>&,
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3>&,
        float
    ) const
    {
        return {{{::cuda::std::numeric_limits<float>::quiet_NaN()}}, {}};
    }
};


template <std::size_t ND>
struct Knots {

    float v[16 * ND]{};
    std::uint32_t count = 0;


    __device__ static Knots constant(
        std::uint32_t horizon,
        std::uint32_t m,
        float value
    )
    {
        Knots k{};
        k.count = static_cast<std::uint32_t>(peach::control::mppi::trajectory::knots::count_for_horizon(horizon, m));
        for (std::uint32_t i = 0; i < k.count; ++i) {
            k.v[i] = value;
        }

        return k;
    }


    __device__ static Knots ramp(
        std::uint32_t horizon,
        std::uint32_t m,
        float slope,
        float offset
    )
    {
        Knots k{};
        k.count = static_cast<std::uint32_t>(peach::control::mppi::trajectory::knots::count_for_horizon(horizon, m));
        for (std::uint32_t e = 0; e < k.count * ND; ++e) {
            k.v[e] = slope * static_cast<float>(e) + offset;
        }

        return k;
    }
};


template <std::size_t ND>
__device__ void sample_all(
    const peach::control::mppi::Parameters<1, ND>& p,
    peach::control::mppi::sampling::Key key,
    float* buffer,
    std::uint32_t samples,
    std::uint32_t count
)
{
    for (std::uint32_t k = 0; k < samples; ++k) {
        peach::control::mppi::sampling::sample_noise<1, ND>(p, key, {}, buffer, samples, count, k);
    }
}


template <std::size_t ND>
__device__ ::cuda::std::array<::cuda::std::array<float, 1>, 3> reference_control(
    const peach::control::mppi::rollout::Batch<1, ND>& r,
    std::uint32_t k,
    std::uint32_t t
)
{
    const peach::control::mppi::Parameters<1, ND>& p = *r.params;
    const std::uint32_t m = p.steps_per_spline_segment;
    const std::uint32_t i = (r.phase + t) / m;
    const std::uint32_t s = (r.phase + t) % m;
    const auto a = peach::control::mppi::rollout::knot(r, k, i).first;
    const auto b = i + 1 < r.count ? peach::control::mppi::rollout::knot(r, k, i + 1).first : a;

    return spline::evaluate<1, ND>(p.spline, a, b, s, m, p.h());
}


// The cost of the mean plan when every knot has the same value and there is no noise.
struct ConstantPlanCase {
    peach::control::mppi::Parameters<1, 1> p;
    float value;
    float x0;
    std::uint32_t horizon;

    __device__ void operator()(
        float* out
    ) const
    {
        const auto knots = Knots<1>::constant(horizon, p.steps_per_spline_segment, value);
        const peach::control::mppi::rollout::Batch<1, 1> r{&p, knots.v, knots.count, 0};
        out[0] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, Integrator{}, peach::control::mppi::dynamics::NoField, array1(x0), horizon, 0);
    }
};


// The cost of a noisy rollout against a loop written out step by step.
template <std::size_t ND>
struct ReferenceCase {
    peach::control::mppi::Parameters<1, ND> p1 = support::uniform<ND>(2.0f, 0.5f, 0.5f, 1);
    peach::control::mppi::Parameters<1, ND> p3 = support::uniform<ND>(2.0f, 0.5f, 0.5f, 3);

    __device__ float reference(
        const peach::control::mppi::rollout::Batch<1, ND>& r,
        std::uint32_t horizon,
        std::uint32_t k
    ) const
    {
        const peach::control::mppi::Parameters<1, ND>& p = *r.params;

        ::cuda::std::array<float, 1> x = array1(1.0f);
        float state_sum = 0.0f;
        for (std::uint32_t t = 0; t < horizon; ++t) {
            x = Integrator{}.step(x, reference_control(r, k, t), p.dt).first;
            state_sum += Integrator{}.running_cost(x, peach::control::mppi::dynamics::NoInfo{}) * p.dt;
        }

        float control_sum = 0.0f;
        for (std::uint32_t i = 0; i < r.count; ++i) {
            control_sum += peach::control::mppi::rollout::knot(r, k, i).second;
        }

        return state_sum + control_sum * p.h();
    }

    __device__ void operator()(
        float* out
    ) const
    {
        const peach::control::mppi::sampling::Key key = peach::control::mppi::sampling::Key::from_seed(3, 1);
        const std::uint32_t horizon = 7;
        int n = 0;

        for (int mi = 0; mi < 2; ++mi) {
            const peach::control::mppi::Parameters<1, ND>& p = mi == 0 ? p1 : p3;
            const std::uint32_t m = p.steps_per_spline_segment;
            const auto knots = Knots<ND>::ramp(horizon, m, 0.1f, -0.3f);

            float noise_buf[16 * ND * 4]{};
            sample_all(p, key, noise_buf, 4, knots.count);

            for (int pi = 0; pi < 2; ++pi) {
                const std::uint32_t phase = pi == 0 ? 0 : m - 1;
                const peach::control::mppi::rollout::Batch<1, ND> r{&p, knots.v, knots.count, phase, noise_buf, 4};

                for (std::uint32_t k = 0; k < 4; ++k) {
                    out[n++] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, Integrator{}, peach::control::mppi::dynamics::NoField, array1(1.0f), horizon, k);
                    out[n++] = reference(r, horizon, k);
                }
            }
        }
    }
};


// The cost with and without the control cost weight, and the control costs of the knots.
struct ControlCostCase {
    peach::control::mppi::Parameters<1, 1> weighted = support::uniform<1>(3.0f, 0.5f, 0.5f, 2);
    peach::control::mppi::Parameters<1, 1> unweighted = support::uniform<1>(0.0f, 0.5f, 0.5f, 2);

    __device__ void operator()(
        float* out
    ) const
    {
        const std::uint32_t horizon = 6;
        const auto knots = Knots<1>::ramp(horizon, 2, 0.2f, 0.1f);

        const auto key = peach::control::mppi::sampling::Key::from_seed(5, 2);
        float noise_buf[16 * 4]{};
        sample_all(weighted, key, noise_buf, 4, knots.count);
        const peach::control::mppi::rollout::Batch<1, 1> a{&weighted, knots.v, knots.count, 0, noise_buf, 4};
        const peach::control::mppi::rollout::Batch<1, 1> b{&unweighted, knots.v, knots.count, 0, noise_buf, 4};

        out[0] = peach::control::mppi::rollout::cost_to_go(a, Integrator{}, Integrator{}, peach::control::mppi::dynamics::NoField, array1(1.0f), horizon, 3);
        out[1] = peach::control::mppi::rollout::cost_to_go(b, Integrator{}, Integrator{}, peach::control::mppi::dynamics::NoField, array1(1.0f), horizon, 3);

        float knot_costs = 0.0f;
        for (std::uint32_t i = 0; i < knots.count; ++i) {
            knot_costs += peach::control::mppi::rollout::knot(a, 3, i).second;
        }
        out[2] = knot_costs * weighted.h();
    }
};


// The terminal cost of the final state, the final state itself, and the cost without the terminal cost.
struct TerminalCase {
    peach::control::mppi::Parameters<1, 1> p = support::uniform<1>(0.0f, 0.5f, 0.0f, 2);

    __device__ void operator()(
        float* out
    ) const
    {
        const std::uint32_t horizon = 5;
        const auto knots = Knots<1>::constant(horizon, 2, 0.3f);
        const peach::control::mppi::rollout::Batch<1, 1> r{&p, knots.v, knots.count, 0};

        out[0] = peach::control::mppi::rollout::cost_to_go(r, Shaped{}, Shaped{}, peach::control::mppi::dynamics::NoField, array1(1.0f), horizon, 0);
        out[1] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, Integrator{}, peach::control::mppi::dynamics::NoField, array1(1.0f), horizon, 0);
        out[2] = Shaped{}.terminal_cost(array1(1.0f + 0.3f * p.dt * static_cast<float>(horizon)));
    }
};


// The costs for two fields.
struct FieldCase {
    peach::control::mppi::Parameters<1, 1> p = support::uniform<1>(0.0f, 0.5f, 0.0f, 2);

    __device__ void operator()(
        float* out
    ) const
    {
        const std::uint32_t horizon = 4;
        const auto knots = Knots<1>::constant(horizon, 2, 0.5f);
        const peach::control::mppi::rollout::Batch<1, 1> r{&p, knots.v, knots.count, 0};
        const float one[2] = {1.0f, 0.0f};
        const float two[2] = {2.0f, 0.0f};
        const float terminal[2] = {0.0f, 3.0f};
        const float none[2] = {0.0f, 0.0f};

        out[0] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, FieldCost{}, peach::control::mppi::dynamics::Field{one, 2}, array1(1.0f), horizon, 0);
        out[1] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, FieldCost{}, peach::control::mppi::dynamics::Field{two, 2}, array1(1.0f), horizon, 0);
        out[2] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, FieldCost{}, peach::control::mppi::dynamics::Field{terminal, 2}, array1(1.0f), horizon, 0);
        out[3] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, FieldCost{}, peach::control::mppi::dynamics::Field{none, 2}, array1(1.0f), horizon, 0);
        out[4] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, Integrator{}, peach::control::mppi::dynamics::Field{one, 2}, array1(1.0f), horizon, 0);
        out[5] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, Integrator{}, peach::control::mppi::dynamics::Field{two, 2}, array1(1.0f), horizon, 0);
    }
};


// The costs when the dynamics reads the field.
struct DynamicsFieldCase {
    peach::control::mppi::Parameters<1, 1> p = support::uniform<1>(0.0f, 0.5f, 0.0f, 2);

    __device__ void operator()(
        float* out
    ) const
    {
        const std::uint32_t horizon = 4;
        const auto knots = Knots<1>::constant(horizon, 2, 0.5f);
        const peach::control::mppi::rollout::Batch<1, 1> r{&p, knots.v, knots.count, 0};
        const float one[1] = {1.0f};
        const float two[1] = {2.0f};
        const float zero[1] = {0.0f};

        out[0] = peach::control::mppi::rollout::cost_to_go(r, FieldDynamics{}, Integrator{}, peach::control::mppi::dynamics::Field{one, 1}, array1(1.0f), horizon, 0);
        out[1] = peach::control::mppi::rollout::cost_to_go(r, Integrator{}, Integrator{}, peach::control::mppi::dynamics::Field{one, 1}, array1(1.0f), horizon, 0);
        out[2] = peach::control::mppi::rollout::cost_to_go(r, FieldDynamics{}, Integrator{}, peach::control::mppi::dynamics::Field{two, 1}, array1(1.0f), horizon, 0);
        out[3] = peach::control::mppi::rollout::cost_to_go(r, FieldDynamics{}, Integrator{}, peach::control::mppi::dynamics::Field{zero, 1}, array1(1.0f), horizon, 0);
    }
};


// The control of a rollout against the spline of the sampled knots, for every phase and step.
template <std::size_t ND>
struct ControlCase {
    peach::control::mppi::Parameters<1, ND> p = support::uniform<ND>(1.0f, 0.5f, 0.5f, 3);

    __device__ void operator()(
        float* out
    ) const
    {
        const peach::control::mppi::sampling::Key key = peach::control::mppi::sampling::Key::from_seed(2, 1);
        const std::uint32_t horizon = 8;
        const std::uint32_t m = p.steps_per_spline_segment;
        const auto knots = Knots<ND>::ramp(horizon, m, 0.05f, -0.2f);

        float noise_buf[16 * ND * 3]{};
        sample_all(p, key, noise_buf, 3, knots.count);

        float worst = 0.0f;
        for (std::uint32_t phase = 0; phase < m; ++phase) {
            const peach::control::mppi::rollout::Batch<1, ND> r{&p, knots.v, knots.count, phase, noise_buf, 3};

            for (std::uint32_t k = 0; k < 3; ++k) {
                peach::control::mppi::rollout::impl::Walker<1, ND> walker = peach::control::mppi::rollout::impl::Walker<1, ND>::start(r, k);

                for (std::uint32_t t = 0; t < horizon; ++t) {
                    const float want = reference_control(r, k, t)[0][0];
                    worst = fmaxf(worst, fabsf(walker.input()[0][0] - want));
                    walker.advance();
                }
            }
        }

        out[0] = worst;
    }
};


struct DivergingCase {
    peach::control::mppi::Parameters<1, 1> p = support::uniform<1>(0.0f, 0.5f, 0.0f, 1);

    __device__ void operator()(
        float* out
    ) const
    {
        float knots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const peach::control::mppi::rollout::Batch<1, 1> r{&p, knots, 4, 0};

        out[0] = peach::control::mppi::rollout::cost_to_go(r, Diverging{}, Diverging{}, peach::control::mppi::dynamics::NoField, array1(1.0f), 2, 0);
    }
};


template <typename N>
class RolloutByOrder : public ::testing::Test {};

TYPED_TEST_SUITE(RolloutByOrder, support::Orders);

} // namespace


TEST(Rollout, CostOfAConstantPlanWithoutNoiseIsTheSumOfTheSquaredStates)
{
    const auto p = support::uniform<1>(0.0f, 0.5f, 0.0f, 2);
    const float value = 0.4f;
    const float x0 = 1.0f;
    const std::uint32_t horizon = 6;
    support::Device device;

    const auto o = device.run(ConstantPlanCase{p, value, x0, horizon}, 1);

    ASSERT_DEVICE_OK(device);
    EXPECT_NEAR(o[0], support::constant_plan_cost(x0, value, p.dt, horizon), 1e-5f);
}

TYPED_TEST(RolloutByOrder, CostWithNoiseMatchesAStepByStepReference)
{
    support::Device device;

    const auto o = device.run(ReferenceCase<TypeParam::value>{}, 32);

    ASSERT_DEVICE_OK(device);
    for (int i = 0; i < 16; ++i) {
        EXPECT_NEAR(o[2 * i], o[2 * i + 1], support::relative(o[2 * i + 1])) << "case " << i;
    }
}

TEST(Rollout, ControlCostIsTheSumOfTheKnotCostsTimesTheSegmentDuration)
{
    support::Device device;

    const auto o = device.run(ControlCostCase{}, 3);

    ASSERT_DEVICE_OK(device);
    EXPECT_GT(o[2], 0.0f);
    EXPECT_NEAR(o[0] - o[1], o[2], support::relative(o[0]));
}

TEST(Rollout, TerminalCostIsAddedOnceToTheCostOfTheFinalState)
{
    support::Device device;

    const auto o = device.run(TerminalCase{}, 3);

    ASSERT_DEVICE_OK(device);
    EXPECT_NEAR(o[0] - o[1], o[2], 1e-4f);
}

TEST(Rollout, CostReadsTheField)
{
    support::Device device;

    const auto o = device.run(FieldCase{}, 6);

    ASSERT_DEVICE_OK(device);
    EXPECT_NEAR(o[1], 2.0f * o[0], 1e-5f) << "the running cost is linear in the first field value";
    EXPECT_GT(o[2], 0.0f) << "the terminal cost reads the second field value";
    EXPECT_EQ(o[3], 0.0f) << "a zero field gives no cost";
    EXPECT_EQ(o[4], o[5]) << "a cost without field members ignores the field";
    EXPECT_NEAR(o[4], o[0], 1e-6f) << "a unit field gives the plain running cost";
}

TEST(Rollout, DynamicsReadsTheField)
{
    support::Device device;

    const auto o = device.run(DynamicsFieldCase{}, 4);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(o[0], o[1]) << "a unit field gives the plain step";
    EXPECT_GT(o[2], o[1]) << "the field scales the input of the cost to go";
    EXPECT_NEAR(o[3], support::constant_plan_cost(1.0f, 0.0f, 0.5f, 4), 1e-5f) << "a zero field stops the state";
}

TYPED_TEST(RolloutByOrder, ControlIsTheSplineOfTheSampledKnots)
{
    support::Device device;

    const auto o = device.run(ControlCase<TypeParam::value>{}, 1);

    ASSERT_DEVICE_OK(device);
    EXPECT_LT(o[0], 1e-6f);
}

TEST(Rollout, CostIsInfiniteWhenTheStateIsNotANumber)
{
    support::Device device;

    const auto o = device.run(DivergingCase{}, 1);

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(o[0], INF);
}
