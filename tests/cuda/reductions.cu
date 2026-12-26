
#include <gtest/gtest.h>

#include <limits>
#include <utility>
#include <vector>

#include "peach_control_mppi/cuda/reductions.cuh"
#include "support/device.cuh"


namespace {

__global__ void warp_kernel(
    const float* in,
    float* sum,
    float* min
)
{
    const float v = in[threadIdx.x];
    const float s = peach::control::mppi::cuda::warp_sum(v);
    const float m = peach::control::mppi::cuda::warp_min(v);

    if (threadIdx.x == 0) {
        *sum = s;
        *min = m;
    }
}


std::pair<float, float> reduce(
    support::Device& device,
    const std::vector<float>& lanes
)
{
    const auto in = device.upload(lanes);
    auto out = device.zeroed<float>(2);
    warp_kernel<<<1, 32, 0, device.stream()>>>(in.data(), out.data(), out.data() + 1);
    const auto host = device.download(out);

    return {host[0], host[1]};
}

} // namespace


TEST(Reductions, WarpSumAddsEveryLane)
{
    std::vector<float> lanes(32);
    float want = 0.0f;
    for (int i = 0; i < 32; ++i) {
        lanes[i] = static_cast<float>(i + 1);
        want += lanes[i];
    }
    support::Device device;

    const float sum = reduce(device, lanes).first;

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(sum, want);
}

TEST(Reductions, WarpSumOfEqualLanesIsTheLaneCountTimesTheValue)
{
    support::Device device;

    const float sum = reduce(device, std::vector<float>(32, 0.5f)).first;

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(sum, 16.0f);
}

TEST(Reductions, WarpMinIsTheSmallestLane)
{
    std::vector<float> lanes(32, 4.0f);
    lanes[17] = -2.5f;
    lanes[3] = 1.0f;
    support::Device device;

    const float min = reduce(device, lanes).second;

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(min, -2.5f);
}

TEST(Reductions, WarpMinIgnoresNotANumber)
{
    std::vector<float> lanes(32, 4.0f);
    lanes[5] = std::numeric_limits<float>::quiet_NaN();
    lanes[20] = 1.5f;
    support::Device device;

    const float min = reduce(device, lanes).second;

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(min, 1.5f);
}

TEST(Reductions, WarpMinOfInfiniteLanesIsInfinite)
{
    const float inf = std::numeric_limits<float>::infinity();
    support::Device device;

    const float min = reduce(device, std::vector<float>(32, inf)).second;

    ASSERT_DEVICE_OK(device);
    EXPECT_EQ(min, inf);
}
