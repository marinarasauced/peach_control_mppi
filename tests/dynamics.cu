
#include <gtest/gtest.h>

#include <cuda/std/array>

#include "peach_control_mppi/dynamics.cuh"
#include "support/fixtures.cuh"


namespace mock {

struct WithField {
    using Info = peach::control::mppi::dynamics::NoInfo;

    __host__ __device__ peach::control::mppi::dynamics::Step<1, peach::control::mppi::dynamics::NoInfo> step(
        const ::cuda::std::array<float, 1>& x,
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3>&,
        float
    ) const
    {
        return {{{x[0]}}, {}};
    }

    __host__ __device__ peach::control::mppi::dynamics::Step<1, peach::control::mppi::dynamics::NoInfo> step_with_field(
        const ::cuda::std::array<float, 1>&,
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3>&,
        float,
        peach::control::mppi::dynamics::Field field
    ) const
    {
        return {{{field[0]}}, {}};
    }
};


struct NotTrivial {
    using Info = peach::control::mppi::dynamics::NoInfo;

    NotTrivial() {}
    NotTrivial(const NotTrivial&) {}

    peach::control::mppi::dynamics::Step<1, peach::control::mppi::dynamics::NoInfo> step(
        const ::cuda::std::array<float, 1>& x,
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3>&,
        float
    ) const
    {
        return {{{x[0]}}, {}};
    }
};

} // namespace mock


static_assert(peach::control::mppi::Dynamics<support::Integrator, 1, 1>);
static_assert(peach::control::mppi::Dynamics<mock::WithField, 1, 1>);
static_assert(!peach::control::mppi::Dynamics<support::Integrator, 2, 1>, "the state size must match");
static_assert(!peach::control::mppi::Dynamics<support::Integrator, 1, 2>, "the control size must match");
static_assert(!peach::control::mppi::Dynamics<float, 1, 1>, "a number has no step");
static_assert(!peach::control::mppi::Dynamics<mock::NotTrivial, 1, 1>, "a kernel takes the dynamics by value");


TEST(Dynamics, StepReturnsTheNextStateAndTheInfo)
{
    const support::Integrator d;
    const ::cuda::std::array<float, 1> x{{2.0f}};
    ::cuda::std::array<::cuda::std::array<float, 1>, 3> u{};
    u[0][0] = 3.0f;

    EXPECT_EQ(d.step(x, u, 0.5f).first[0], 3.5f);
}

TEST(Dynamics, StepWithFieldIsTheStepWhenTheTypeHasNoFieldMember)
{
    const support::Integrator d;
    const ::cuda::std::array<float, 1> x{{2.0f}};
    ::cuda::std::array<::cuda::std::array<float, 1>, 3> u{};
    u[0][0] = 3.0f;
    const float field[1] = {7.0f};

    EXPECT_EQ(peach::control::mppi::dynamics::step_with_field(d, x, u, 0.5f, peach::control::mppi::dynamics::Field{field, 1}).first, d.step(x, u, 0.5f).first);
}

TEST(Dynamics, StepWithFieldCallsTheMemberWhenTheTypeHasOne)
{
    const mock::WithField d;
    const ::cuda::std::array<float, 1> x{{2.0f}};
    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> u{};
    const float field[1] = {7.0f};
    const peach::control::mppi::dynamics::Field f{field, 1};

    EXPECT_EQ(peach::control::mppi::dynamics::step_with_field(d, x, u, 0.5f, f).first, d.step_with_field(x, u, 0.5f, f).first);
    EXPECT_NE(peach::control::mppi::dynamics::step_with_field(d, x, u, 0.5f, f).first, d.step(x, u, 0.5f).first) << "the member replaces the step";
}

TEST(Dynamics, TheEmptyFieldHasNoValues)
{
    EXPECT_EQ(peach::control::mppi::dynamics::NoField.size(), 0u);
}
