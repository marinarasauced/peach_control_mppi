
#include <gtest/gtest.h>

#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/runtime/task.cuh"
#include "support/runtime.cuh"


namespace {

using support::runtime::Sample;
using support::runtime::State;
using support::runtime::Unit;
using support::runtime::Weighted;

} // namespace


// Not anonymous, because nvcc warns about members that are declared and never used there.
namespace checks {

    /// Converter with no stop command.
    struct NoStop {

        using Command = float;


        float command(double, const Sample&);
    };


    /// Converter with no command type.
    struct NoCommandType {

        float command(double, const Sample&);
        float stop() const;
    };


    /// Converter that cannot be copied.
    struct NoCopy {

        using Command = float;

        NoCopy() = default;
        NoCopy(const NoCopy&) = delete;
        NoCopy& operator=(const NoCopy&) = delete;


        float command(double, const Sample&);
        float stop() const;
    };


    /// Converter whose stop command has another type than `Command`.
    struct StopOfAnotherType {

        using Command = float;


        float command(double, const Sample&);
        double stop() const;
    };


    /// Task with no `converter` method.
    struct NoConverter {

        using Input = Unit;
        using Cost = Weighted;
        using Converter = support::runtime::Speed;


        Weighted update(const Unit&, const State&, std::vector<float>&);
        template <typename P> State predict(const State&, double, double, const P&);
        State rest(const State&) const;
    };

} // namespace checks


static_assert(peach::control::mppi::runtime::Converter<support::runtime::Speed, 1>);
static_assert(!peach::control::mppi::runtime::Converter<checks::NoStop, 1>);
static_assert(!peach::control::mppi::runtime::Converter<checks::NoCommandType, 1>);
static_assert(!peach::control::mppi::runtime::Converter<checks::NoCopy, 1>);
static_assert(!peach::control::mppi::runtime::Converter<checks::StopOfAnotherType, 1>);
static_assert(!peach::control::mppi::runtime::Converter<support::runtime::Speed, 2>, "the plan sample has the wrong size");

static_assert(peach::control::mppi::runtime::Task<support::runtime::Regulator<support::runtime::Speed>, 1, 1>);
static_assert(!peach::control::mppi::runtime::Task<checks::NoConverter, 1, 1>);
static_assert(!peach::control::mppi::runtime::Task<support::runtime::Regulator<checks::NoStop>, 1, 1>);
static_assert(!peach::control::mppi::runtime::Task<support::runtime::Regulator<support::runtime::Speed>, 2, 1>, "the state has the wrong size");


TEST(Estimate, IsAStateWithAClockTime)
{
    const peach::control::mppi::runtime::Estimate<2> e{{{1.0f, 2.0f}}, 3.5};

    EXPECT_EQ(e.value[0], 1.0f);
    EXPECT_EQ(e.value[1], 2.0f);
    EXPECT_EQ(e.stamp, 3.5);
}
