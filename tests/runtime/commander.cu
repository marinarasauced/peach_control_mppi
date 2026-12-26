
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "peach_control_mppi/runtime/commander.cuh"
#include "peach_control_mppi/runtime/planner.cuh"
#include "support/runtime.cuh"


namespace {

using namespace support::runtime;
using peach::control::mppi::runtime::Cycle;

using SpeedCommander = peach::control::mppi::runtime::Commander<Speed, 1, 1>;


/**
 * @brief Runs plan cycles with commands in between.
 * 
 * @param planner Planner.
 * @param commander Commander of the planner.
 * @param cycles Number of plan cycles.
 * 
 * @return Clock time of the next cycle in seconds.
 */
double warm_up(
    Planner<Speed>& planner,
    SpeedCommander& commander,
    int cycles
)
{
    const int commands = static_cast<int>(std::lround(DT / COMMAND_PERIOD));

    for (int k = 0; k < cycles; ++k) {
        const double now = DT * k;
        cycle_of(run(planner, now, 1.0f, now));
        for (int i = 0; i < commands; ++i) {
            commander.command(now + COMMAND_PERIOD * i);
        }
    }

    return DT * cycles;
}

} // namespace


TEST(Commander, SendsTheStopCommandBeforeTheFirstPlan)
{
    auto planner = make_planner();
    auto commander = planner->commander();

    EXPECT_EQ(commander.command(0.0), 0.0f);
    EXPECT_EQ(commander.faults().late_plans, 0u);
    EXPECT_EQ(commander.faults().stale_commands, 1u);
}

TEST(Commander, FirstPlanRunsFromItsAnchorTime)
{
    auto planner = make_planner();
    auto commander = planner->commander();
    const Cycle c = cycle_of(run(*planner, 1.0, 1.0f, 1.0));

    commander.command(1.0);
    EXPECT_EQ(commander.faults().stale_commands, 1u) << "the plan waits for its anchor time";
    commander.command(c.anchor);
    EXPECT_EQ(commander.faults().stale_commands, 1u) << "the plan runs from its anchor time";
    EXPECT_EQ(commander.faults().late_plans, 0u);
}

TEST(Commander, CommandIsContinuousAtTheSwitchToANewPlan)
{
    auto planner = make_planner();
    auto commander = planner->commander();
    const double now = warm_up(*planner, commander, 30);
    std::vector<double> times;
    std::vector<float> old;

    for (int i = 0; i < 20; ++i) {
        times.push_back(now + COMMAND_PERIOD * i);
        old.push_back(planner->controller().sample(times.back())[0][0]);
    }

    const Cycle c = cycle_of(run(*planner, now, 1.0f, now));
    const float jump = std::abs(planner->task().last_plan_at_anchor - planner->controller().sample(c.anchor)[0][0]);
    float changed = 0.0f;

    EXPECT_LT(jump, 1e-6f) << "the new plan differs from the old plan at the anchor time";
    for (std::size_t i = 0; i < times.size(); ++i) {
        const float command = commander.command(times[i]);
        if (times[i] + 1e-9 < c.anchor) {
            EXPECT_EQ(command, old[i]) << "old plan at " << times[i];
        } else {
            const float updated = planner->controller().sample(times[i])[0][0];
            EXPECT_NEAR(command, updated, 1e-6f) << "new plan at " << times[i];
            changed = std::max(changed, std::abs(updated - old[i]));
        }
    }
    EXPECT_GT(changed, 1e-4f) << "the update does not change the plan after the anchor time";
    EXPECT_EQ(commander.faults().late_plans, 0u);
}

TEST(Commander, LatePlanRunsFromTheCommandThatGetsItAndIsCounted)
{
    auto planner = make_planner();
    auto commander = planner->commander();
    const double now = warm_up(*planner, commander, 30);

    EXPECT_EQ(commander.faults().late_plans, 0u);

    const Cycle c = cycle_of(run(*planner, now, 1.0f, now));
    const double late = c.anchor + 4.0 * COMMAND_PERIOD;
    const float command = commander.command(late);

    EXPECT_EQ(commander.faults().late_plans, 1u);
    EXPECT_NEAR(command, planner->controller().sample(late)[0][0], 1e-6f);
}

TEST(Commander, StalePlanSendsTheStopCommandUntilANewPlan)
{
    auto planner = make_planner();
    auto commander = planner->commander();
    const double now = warm_up(*planner, commander, 30);
    const double timeout = planner->params().plan_timeout;
    const double last = now - DT;
    const double fresh = last + 0.5 * timeout;
    const float value = planner->controller().sample(fresh)[0][0];
    const std::uint64_t before = commander.faults().stale_commands;

    EXPECT_NE(value, 0.0f);
    EXPECT_NEAR(commander.command(fresh), value, 1e-6f);
    EXPECT_EQ(commander.faults().stale_commands, before);
    EXPECT_EQ(commander.command(last + 1.2 * timeout), 0.0f);
    EXPECT_EQ(commander.faults().stale_commands, before + 1);

    const Cycle c = cycle_of(run(*planner, last + 1.3 * timeout, 1.0f, last + 1.3 * timeout));
    commander.command(c.anchor);
    EXPECT_EQ(commander.faults().stale_commands, before + 1) << "the new plan ends the stop";
}
