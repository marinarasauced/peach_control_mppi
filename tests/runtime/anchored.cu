
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "peach_control_mppi/runtime/anchored.cuh"


namespace {

using peach::control::mppi::runtime::AnchoredBuffer;
using peach::control::mppi::runtime::AnchoredKnots;

} // namespace


TEST(AnchoredBuffer, ReadGivesAPublishedPlanOnce)
{
    AnchoredBuffer buffer(3);
    AnchoredKnots plan = AnchoredKnots::zero(3);
    const float first[3] = {1.0f, 2.0f, 3.0f};
    const float second[3] = {4.0f, 5.0f, 6.0f};

    EXPECT_EQ(buffer.read(0, plan), 0u) << "nothing published";

    buffer.publish(first, 3, 5.0, 4.9, 4.5);
    const std::uint64_t seen = buffer.read(0, plan);
    ASSERT_NE(seen, 0u);
    EXPECT_EQ(plan.knots, (std::vector<float>{1.0f, 2.0f, 3.0f}));
    EXPECT_EQ(plan.anchor, 5.0);
    EXPECT_EQ(plan.origin, 4.9);
    EXPECT_EQ(plan.measured, 4.5);
    EXPECT_EQ(buffer.read(seen, plan), 0u) << "already seen";

    buffer.publish(second, 3, 6.0, 6.0, 5.5);
    const std::uint64_t version = buffer.read(seen, plan);
    EXPECT_GT(version, seen);
    EXPECT_EQ(plan.knots, (std::vector<float>{4.0f, 5.0f, 6.0f}));
}

TEST(AnchoredBuffer, ReaderNeverGetsAPlanThatOverlapsAWrite)
{
    // The writer waits for the first read after its first plan, so that the reader gets at least one plan. The other reads overlap the writes.
    AnchoredBuffer buffer(64);
    std::atomic<bool> done{false};
    std::atomic<bool> first_read{false};
    std::thread writer([&] {
        std::vector<float> knots(64, 0.0f);
        for (std::uint32_t k = 1; k <= 50000; ++k) {
            std::fill(knots.begin(), knots.end(), static_cast<float>(k));
            buffer.publish(knots.data(), knots.size(), k, k, k);
            while (k == 1 && !first_read.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        done.store(true, std::memory_order_release);
    });

    AnchoredKnots plan = AnchoredKnots::zero(64);
    std::uint64_t seen = 0;
    std::uint32_t reads = 0;
    double last = 0.0;
    int torn = 0;
    int backward = 0;

    while (!done.load(std::memory_order_acquire)) {
        if (const std::uint64_t version = buffer.read(seen, plan); version != 0) {
            seen = version;
            reads += 1;
            for (const float k : plan.knots) {
                torn += static_cast<double>(k) != plan.anchor;
            }
            torn += plan.measured != plan.anchor;
            backward += plan.anchor < last;
            last = plan.anchor;
            first_read.store(true, std::memory_order_release);
        }
    }
    writer.join();

    EXPECT_GT(reads, 0u);
    EXPECT_EQ(torn, 0);
    EXPECT_EQ(backward, 0) << "plans go backward";
}

TEST(AnchoredBuffer, PlanIsCutToTheShorterLength)
{
    AnchoredBuffer buffer(2);
    AnchoredKnots plan = AnchoredKnots::zero(3);
    const float knots[4] = {1.0f, 2.0f, 3.0f, 4.0f};

    buffer.publish(knots, 4, 1.0, 1.0, 1.0);

    ASSERT_NE(buffer.read(0, plan), 0u);
    EXPECT_EQ(plan.knots, (std::vector<float>{1.0f, 2.0f, 0.0f})) << "the buffer keeps 2 values";
}
