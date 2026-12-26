
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <vector>

#include "peach_control_mppi/trajectory/knots.cuh"


TEST(Knots, CountInIsTheNumberOfWholeKnotsInTheFloats)
{
    EXPECT_EQ((peach::control::mppi::trajectory::knots::count<1, 1>(1)), 1u);
    EXPECT_EQ((peach::control::mppi::trajectory::knots::count<2, 3>(18)), 3u);
    EXPECT_EQ((peach::control::mppi::trajectory::knots::count<3, 2>(24)), 4u);
    EXPECT_EQ((peach::control::mppi::trajectory::knots::count<3, 2>(0)), 0u);
}

TEST(Knots, KnotReadsTheOrdersAndChannelsAtItsIndex)
{
    constexpr std::size_t NU = 3;
    constexpr std::size_t ND = 2;
    std::vector<float> sequence(4 * ND * NU);

    for (std::size_t e = 0; e < sequence.size(); ++e) {
        sequence[e] = static_cast<float>(e);
    }

    EXPECT_EQ((peach::control::mppi::trajectory::knots::count<NU, ND>(sequence.size())), 4u);

    const peach::control::mppi::trajectory::Knot<NU, ND> knot2 = peach::control::mppi::trajectory::knots::knot<NU, ND>(sequence.data(), 2);

    for (std::size_t d = 0; d < ND; ++d) {
        for (std::size_t u = 0; u < NU; ++u) {
            EXPECT_EQ(knot2[d][u], static_cast<float>(2 * ND * NU + d * NU + u));
        }
    }
}

TEST(Knots, CountForHorizonIsTheSmallestThatCoversEveryPhase)
{
    for (std::size_t horizon = 1; horizon < 60; ++horizon) {
        for (std::size_t m = 1; m < 12; ++m) {
            std::size_t needed = 0;

            for (std::size_t phase = 0; phase < m; ++phase) {
                for (std::size_t t = 0; t < horizon; ++t) {
                    const std::size_t steps = phase + t;
                    needed = std::max(needed, steps % m == 0 ? steps / m + 1 : steps / m + 2);
                }
            }

            ASSERT_EQ(peach::control::mppi::trajectory::knots::count_for_horizon(horizon, m), needed) << "horizon " << horizon << ", steps per segment " << m;
        }
    }
}
