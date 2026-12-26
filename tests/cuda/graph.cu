
#include <gtest/gtest.h>

#include <utility>

#include <cuda_runtime_api.h>

#include "peach_control_mppi/cuda/graph.cuh"
#include "peach_control_mppi/status.cuh"
#include "support/device.cuh"


namespace {

__global__ void add_one(
    int* counter
)
{
    atomicAdd(counter, 1);
}


struct Fixture {

    support::Device device;
    peach::control::mppi::cuda::DeviceBuffer<int> counter = device.zeroed<int>(1);


    int value(
    )
    {
        return device.download(counter)[0];
    }


    peach::control::mppi::Status capture_adds(
        peach::control::mppi::cuda::Graph& graph,
        int adds
    )
    {
        return graph.capture(device.stream(), [&] {
            for (int i = 0; i < adds; ++i) {
                add_one<<<1, 1, 0, device.stream()>>>(counter.data());
            }

            return peach::control::mppi::Status::from(cudaGetLastError());
        });
    }
};

} // namespace


TEST(Graph, IsNotCapturedByDefault)
{
    const peach::control::mppi::cuda::Graph graph;

    EXPECT_FALSE(graph.captured());
}

TEST(Graph, CaptureDoesNotRunTheWork)
{
    Fixture f;
    peach::control::mppi::cuda::Graph graph;

    ASSERT_TRUE(f.capture_adds(graph, 1).ok());
    EXPECT_TRUE(graph.captured());
    EXPECT_EQ(f.value(), 0);
}

TEST(Graph, EveryLaunchRunsTheCapturedWorkOnce)
{
    Fixture f;
    peach::control::mppi::cuda::Graph graph;
    ASSERT_TRUE(f.capture_adds(graph, 1).ok());

    for (int i = 1; i <= 3; ++i) {
        ASSERT_TRUE(graph.launch(f.device.stream()).ok());
        EXPECT_EQ(f.value(), i);
    }
}

TEST(Graph, FailedWorkLeavesNothingCaptured)
{
    Fixture f;
    peach::control::mppi::cuda::Graph graph;

    const auto status = graph.capture(f.device.stream(), [] {
        return peach::control::mppi::Status::from(cudaErrorInvalidValue);
    });

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.cuda, cudaErrorInvalidValue);
    EXPECT_FALSE(graph.captured());
}

TEST(Graph, CapturingAgainReplacesTheGraph)
{
    Fixture f;
    peach::control::mppi::cuda::Graph graph;

    ASSERT_TRUE(f.capture_adds(graph, 1).ok());
    ASSERT_TRUE(f.capture_adds(graph, 2).ok());

    ASSERT_TRUE(graph.launch(f.device.stream()).ok());
    EXPECT_EQ(f.value(), 2) << "only the second graph runs";
}

TEST(Graph, MovingTransfersTheCapturedGraph)
{
    Fixture f;
    peach::control::mppi::cuda::Graph graph;
    ASSERT_TRUE(f.capture_adds(graph, 1).ok());

    peach::control::mppi::cuda::Graph moved = std::move(graph);

    EXPECT_TRUE(moved.captured());
    EXPECT_FALSE(graph.captured());
    ASSERT_TRUE(moved.launch(f.device.stream()).ok());
    EXPECT_EQ(f.value(), 1);
}
