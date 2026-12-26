
#include <gtest/gtest.h>

#include <cmath>

#include "peach_control_mppi/update/update.cuh"


TEST(Update, AddsTheAverageNoiseToTheMean)
{
    const float mean = 1.0f;
    const float noise_sum = 2.0f;
    const float weight_sum = 4.0f;

    EXPECT_EQ(peach::control::mppi::update(mean, noise_sum, weight_sum), mean + noise_sum / weight_sum);
}

TEST(Update, ZeroNoiseKeepsTheMean)
{
    EXPECT_EQ(peach::control::mppi::update(1.5f, 0.0f, 3.0f), 1.5f);
}

TEST(Update, KeepsTheMeanWithoutWeight)
{
    EXPECT_EQ(peach::control::mppi::update(1.0f, 2.0f, 0.0f), 1.0f);
    EXPECT_EQ(peach::control::mppi::update(1.0f, 2.0f, -1.0f), 1.0f);
}

TEST(Update, KeepsTheMeanForANotANumberWeight)
{
    EXPECT_EQ(peach::control::mppi::update(1.0f, std::nanf(""), std::nanf("")), 1.0f);
}

TEST(Update, DoublingTheWeightsKeepsTheUpdate)
{
    EXPECT_NEAR(peach::control::mppi::update(0.5f, 3.0f, 6.0f), peach::control::mppi::update(0.5f, 6.0f, 12.0f), 1e-6f);
}
