
#include <gtest/gtest.h>

#include <cuda_runtime_api.h>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/status.cuh"


TEST(Status, DefaultIsSuccess)
{
    const peach::control::mppi::Status s{};

    EXPECT_TRUE(s.ok());
    EXPECT_STREQ(s.message(), "ok");
}

TEST(Status, NoErrorGivesSuccess)
{
    EXPECT_TRUE(peach::control::mppi::Status::from(peach::control::mppi::ParametersError::None).ok());
    EXPECT_TRUE(peach::control::mppi::Status::from(cudaSuccess).ok());
}

TEST(Status, ParameterErrorKeepsTheErrorAndItsMessage)
{
    const auto s = peach::control::mppi::Status::from(peach::control::mppi::ParametersError::Dt);

    EXPECT_FALSE(s.ok());
    EXPECT_EQ(s.kind(), peach::control::mppi::Error::Config);
    EXPECT_EQ(s.config, peach::control::mppi::ParametersError::Dt);
    EXPECT_STREQ(s.message(), peach::control::mppi::message(peach::control::mppi::ParametersError::Dt));
}

TEST(Status, CudaErrorKeepsTheCodeAndItsMessage)
{
    const auto s = peach::control::mppi::Status::from(cudaErrorMemoryAllocation);

    EXPECT_FALSE(s.ok());
    EXPECT_EQ(s.kind(), peach::control::mppi::Error::Cuda);
    EXPECT_EQ(s.cuda, cudaErrorMemoryAllocation);
    EXPECT_STREQ(s.message(), cudaGetErrorString(cudaErrorMemoryAllocation));
}

TEST(Status, ResultHoldsAValueOrTheStatus)
{
    const peach::control::mppi::Result<int> good = 7;
    const peach::control::mppi::Result<int> bad = ::cuda::std::unexpected(peach::control::mppi::Status::from(peach::control::mppi::ParametersError::Samples));

    EXPECT_EQ(good.value(), 7);
    EXPECT_FALSE(bad.has_value());
    EXPECT_EQ(bad.error().config, peach::control::mppi::ParametersError::Samples);
}
