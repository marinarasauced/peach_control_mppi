
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

#include "peach_control_mppi/runtime/seqlock.cuh"


namespace {

using peach::control::mppi::runtime::Seqlock;

} // namespace


TEST(Seqlock, NothingIsPublishedAtFirst)
{
    const Seqlock lock(4);
    std::uint64_t version = 1;

    EXPECT_EQ(lock.words(), 4u);
    EXPECT_FALSE(lock.begin_read(0, version));
    EXPECT_EQ(version, 0u);
}

TEST(Seqlock, ReadGivesWhatTheWriterStored)
{
    Seqlock lock(4);
    std::uint64_t version = 0;

    const std::uint64_t token = lock.begin_write();
    lock.store(0, std::uint32_t{0xDEADBEEFu});
    lock.store(1, 0.25f);
    lock.end_write(token);

    ASSERT_TRUE(lock.begin_read(0, version));
    EXPECT_EQ(lock.load_word(0), 0xDEADBEEFu);
    EXPECT_EQ(lock.load_float(1), 0.25f);
    EXPECT_TRUE(lock.validate(version));
}

TEST(Seqlock, DoubleKeepsAllBits)
{
    Seqlock lock(6);
    std::uint64_t version = 0;
    const double values[3] = {1.0 / 3.0, -1.0e300, std::numeric_limits<double>::denorm_min()};

    const std::uint64_t token = lock.begin_write();
    for (int i = 0; i < 3; ++i) {
        lock.store(2 * i, values[i]);
    }
    lock.end_write(token);

    ASSERT_TRUE(lock.begin_read(0, version));
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(lock.load_double(2 * i), values[i]) << "value " << i;
    }
}

TEST(Seqlock, ReadFailsWhileTheWriterWrites)
{
    Seqlock lock(1);
    std::uint64_t version = 0;

    const std::uint64_t token = lock.begin_write();
    EXPECT_FALSE(lock.begin_read(0, version));
    EXPECT_EQ(version % 2, 1u) << "the version is odd during a write";

    lock.end_write(token);
    EXPECT_TRUE(lock.begin_read(0, version));
    EXPECT_EQ(version % 2, 0u);
}

TEST(Seqlock, ValidateFailsIfAWriteStartsAfterTheRead)
{
    Seqlock lock(1);
    std::uint64_t version = 0;

    lock.end_write(lock.begin_write());
    ASSERT_TRUE(lock.begin_read(0, version));

    const std::uint64_t token = lock.begin_write();
    EXPECT_FALSE(lock.validate(version)) << "during the write";
    lock.end_write(token);
    EXPECT_FALSE(lock.validate(version)) << "after the write";
}

TEST(Seqlock, ReadOfASeenVersionGivesNothingNew)
{
    Seqlock lock(1);
    std::uint64_t seen = 0;
    std::uint64_t version = 0;

    lock.end_write(lock.begin_write());
    ASSERT_TRUE(lock.begin_read(0, seen));

    EXPECT_FALSE(lock.begin_read(seen, version));
    lock.end_write(lock.begin_write());
    EXPECT_TRUE(lock.begin_read(seen, version));
    EXPECT_GT(version, seen);
}
