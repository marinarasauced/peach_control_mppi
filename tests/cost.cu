
#include <gtest/gtest.h>

#include <cuda/std/array>

#include "peach_control_mppi/cost.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "support/fixtures.cuh"


namespace {

using support::Integrator;


struct WithMembers {
    __host__ __device__ float running_cost(
        const ::cuda::std::array<float, 1>&,
        const peach::control::mppi::dynamics::NoInfo&
    ) const
    {
        return 1.0f;
    }

    __host__ __device__ float running_cost_with_field(
        const ::cuda::std::array<float, 1>&,
        const peach::control::mppi::dynamics::NoInfo&,
        peach::control::mppi::dynamics::Field field
    ) const
    {
        return field[0];
    }

    __host__ __device__ float terminal_cost(
        const ::cuda::std::array<float, 1>&
    ) const
    {
        return 5.0f;
    }

    __host__ __device__ float terminal_cost_with_field(
        const ::cuda::std::array<float, 1>&,
        peach::control::mppi::dynamics::Field field
    ) const
    {
        return field[1];
    }
};

} // namespace


static_assert(peach::control::mppi::Cost<Integrator, 1, peach::control::mppi::dynamics::NoInfo>);
static_assert(peach::control::mppi::Cost<WithMembers, 1, peach::control::mppi::dynamics::NoInfo>);
static_assert(!peach::control::mppi::Cost<float, 1, peach::control::mppi::dynamics::NoInfo>, "a number has no running cost");


TEST(Cost, TerminalCostIsZeroWhenTheTypeHasNone)
{
    const ::cuda::std::array<float, 1> x{{2.0f}};

    EXPECT_EQ(peach::control::mppi::cost::terminal_cost(Integrator{}, x), 0.0f);
}

TEST(Cost, TerminalCostCallsTheMemberWhenTheTypeHasOne)
{
    const ::cuda::std::array<float, 1> x{{2.0f}};
    const WithMembers c;

    EXPECT_EQ(peach::control::mppi::cost::terminal_cost(c, x), c.terminal_cost(x));
}

TEST(Cost, RunningCostWithFieldIsTheRunningCostWhenTheTypeHasNoFieldMember)
{
    const ::cuda::std::array<float, 1> x{{2.0f}};
    const float field[2] = {7.0f, 9.0f};
    const Integrator c;

    EXPECT_EQ(peach::control::mppi::cost::running_cost_with_field(c, x, peach::control::mppi::dynamics::NoInfo{}, peach::control::mppi::dynamics::Field{field, 2}), c.running_cost(x, peach::control::mppi::dynamics::NoInfo{}));
}

TEST(Cost, RunningCostWithFieldCallsTheMemberWhenTheTypeHasOne)
{
    const ::cuda::std::array<float, 1> x{{2.0f}};
    const float field[2] = {7.0f, 9.0f};
    const peach::control::mppi::dynamics::Field f{field, 2};
    const WithMembers c;
    const peach::control::mppi::dynamics::NoInfo info{};

    EXPECT_EQ(peach::control::mppi::cost::running_cost_with_field(c, x, info, f), c.running_cost_with_field(x, info, f));
    EXPECT_NE(peach::control::mppi::cost::running_cost_with_field(c, x, info, f), c.running_cost(x, info)) << "the member replaces the running cost";
}

TEST(Cost, TerminalCostWithFieldIsTheTerminalCostWhenTheTypeHasNoFieldMember)
{
    const ::cuda::std::array<float, 1> x{{2.0f}};
    const float field[2] = {7.0f, 9.0f};
    const Integrator c;

    EXPECT_EQ(peach::control::mppi::cost::terminal_cost_with_field(c, x, peach::control::mppi::dynamics::Field{field, 2}), peach::control::mppi::cost::terminal_cost(c, x));
}

TEST(Cost, TerminalCostWithFieldCallsTheMemberWhenTheTypeHasOne)
{
    const ::cuda::std::array<float, 1> x{{2.0f}};
    const float field[2] = {7.0f, 9.0f};
    const peach::control::mppi::dynamics::Field f{field, 2};
    const WithMembers c;

    EXPECT_EQ(peach::control::mppi::cost::terminal_cost_with_field(c, x, f), c.terminal_cost_with_field(x, f));
    EXPECT_NE(peach::control::mppi::cost::terminal_cost_with_field(c, x, f), peach::control::mppi::cost::terminal_cost(c, x)) << "the member replaces the terminal cost";
}
