
#include <gtest/gtest.h>

#include <cstdint>

#include "peach_control_mppi/sampling/noise_key.cuh"


TEST(NoiseKey, SplitsTheSeedIntoTwoWords)
{
    const std::uint64_t seed = 0x0123456789abcdefull;
    const auto key = peach::control::mppi::sampling::Key::from_seed(seed, 5);

    EXPECT_EQ(key.philox[0], 0x89abcdefu) << "the low word";
    EXPECT_EQ(key.philox[1], 0x01234567u) << "the high word";
    EXPECT_EQ(key.iteration, 5u);
}

TEST(NoiseKey, SameSeedAndIterationGiveEqualKeys)
{
    EXPECT_TRUE(peach::control::mppi::sampling::Key::from_seed(42, 3) == peach::control::mppi::sampling::Key::from_seed(42, 3));
}

TEST(NoiseKey, ADifferentSeedOrIterationGivesADifferentKey)
{
    const auto key = peach::control::mppi::sampling::Key::from_seed(42, 3);

    EXPECT_FALSE(key == peach::control::mppi::sampling::Key::from_seed(43, 3));
    EXPECT_FALSE(key == peach::control::mppi::sampling::Key::from_seed(42, 4));
    EXPECT_FALSE(key == peach::control::mppi::sampling::Key::from_seed(42ull << 32, 3)) << "the high word of the seed counts";
}

TEST(NoiseKey, KeyCanBeBuiltAtCompileTime)
{
    constexpr auto KEY = peach::control::mppi::sampling::Key::from_seed(7, 1);

    static_assert(KEY.iteration == 1);
    EXPECT_EQ(KEY.philox[0], 7u);
}
