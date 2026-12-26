
#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include <cuda/devices>
#include <cuda/stream>

#include "peach_control_mppi/cuda/memory.cuh"
#include "peach_control_mppi/status.cuh"


namespace {

class Memory : public ::testing::Test {
protected:

    ::cuda::stream stream{::cuda::device_ref{0}};
};

} // namespace


TEST_F(Memory, DeviceBufferStartsZeroed)
{
    auto buffer = peach::control::mppi::cuda::make_zeroed<float>(stream, 64);
    std::vector<float> host(64, 1.0f);

    ASSERT_TRUE(peach::control::mppi::cuda::copy(stream.get(), host.data(), buffer.data(), host.size(), cudaMemcpyDeviceToHost).ok());
    for (const float v : host) {
        EXPECT_EQ(v, 0.0f);
    }
}

TEST_F(Memory, BufferHasTheRequestedSize)
{
    EXPECT_EQ(peach::control::mppi::cuda::make_zeroed<float>(stream, 17).size(), 17u);
    EXPECT_EQ(peach::control::mppi::cuda::make_pinned<float>(stream, 9).size(), 9u);
}

TEST_F(Memory, PinnedBufferStartsZeroedAndCanBeReadOnTheHost)
{
    auto buffer = peach::control::mppi::cuda::make_pinned<float>(stream, 32);
    stream.sync();

    for (std::size_t i = 0; i < buffer.size(); ++i) {
        EXPECT_EQ(buffer.data()[i], 0.0f);
    }
}

TEST_F(Memory, CopyRoundTripKeepsTheValues)
{
    auto buffer = peach::control::mppi::cuda::make_zeroed<float>(stream, 100);
    std::vector<float> in(100);
    for (std::size_t i = 0; i < in.size(); ++i) {
        in[i] = 0.5f * static_cast<float>(i) - 7.0f;
    }
    std::vector<float> out(100, 0.0f);

    ASSERT_TRUE(peach::control::mppi::cuda::copy(stream.get(), buffer.data(), in.data(), in.size(), cudaMemcpyHostToDevice).ok());
    ASSERT_TRUE(peach::control::mppi::cuda::copy(stream.get(), out.data(), buffer.data(), out.size(), cudaMemcpyDeviceToHost).ok());

    EXPECT_EQ(out, in);
}

TEST_F(Memory, AsyncCopyIsDoneAfterTheStreamSynchronizes)
{
    auto device = peach::control::mppi::cuda::make_zeroed<float>(stream, 16);
    auto pinned_in = peach::control::mppi::cuda::make_pinned<float>(stream, 16);
    auto pinned_out = peach::control::mppi::cuda::make_pinned<float>(stream, 16);
    stream.sync();

    for (std::size_t i = 0; i < 16; ++i) {
        pinned_in.data()[i] = static_cast<float>(i);
    }

    ASSERT_TRUE(peach::control::mppi::cuda::copy_async(stream.get(), device.data(), pinned_in.data(), 16, cudaMemcpyHostToDevice).ok());
    ASSERT_TRUE(peach::control::mppi::cuda::copy_async(stream.get(), pinned_out.data(), device.data(), 16, cudaMemcpyDeviceToHost).ok());
    stream.sync();

    for (std::size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(pinned_out.data()[i], static_cast<float>(i));
    }
}

TEST_F(Memory, CopyReportsACudaError)
{
    float host = 0.0f;

    const peach::control::mppi::Status s = peach::control::mppi::cuda::copy<float>(stream.get(), nullptr, &host, 1, cudaMemcpyHostToDevice);

    EXPECT_FALSE(s.ok());
    EXPECT_EQ(s.kind(), peach::control::mppi::Error::Cuda);
    cudaGetLastError();
}
