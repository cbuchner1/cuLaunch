// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_launch/cu_launch.hpp>

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>

namespace
{
  namespace cg = cooperative_groups;

  __global__ void add_kernel(int* out, int value)
  {
    if(blockIdx.x == 0 && threadIdx.x == 0)
      out[0] = value;
  }

  __global__ void dynamic_shared_kernel(int* out)
  {
    extern __shared__ int shared[];
    if(blockIdx.x == 0 && threadIdx.x == 0)
    {
      shared[0] = 73;
      out[0] = shared[0];
    }
  }

  __global__ void cooperative_kernel(int* out)
  {
    if(threadIdx.x == 0)
      out[blockIdx.x] = static_cast<int>(blockIdx.x);
    cg::this_grid().sync();
  }

  class LaunchTest : public ::testing::Test
  {
  protected:
    void SetUp() override
    {
      int count = 0;
      if(::cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        GTEST_SKIP() << "no CUDA device available";
      ASSERT_EQ(cudaSuccess, ::cudaGetDevice(&deviceOrdinal));
      ASSERT_EQ(cudaSuccess,
                cu_launch::query_device_properties(deviceOrdinal, device));
    }

    cu_launch::LaunchPlan make_plan(
        cu_launch::ScopeKind scope,
        cu_launch::Dim3 grid,
        cu_launch::Dim3 block,
        const cu_launch::ScratchPlan& scratch = {},
        int carveoutPercent = -1) const
    {
      return cu_launch::make_launch_plan(
          device, scope, 1, grid, block, scratch, carveoutPercent);
    }

    cu_launch::ScratchPlan no_scratch(cu_launch::ScopeKind scope,
                                      unsigned int blockThreads) const
    {
      cu_launch::ScratchRequest request;
      request.mode = cu_launch::ScratchMode::Disabled;
      const auto mapping =
          cu_launch::make_scope_mapping(scope, blockThreads);
      return cu_launch::plan_scratch(request, mapping, device);
    }

    int deviceOrdinal = -1;
    cu_launch::DeviceProperties device;
  };

  TEST_F(LaunchTest, OrdinaryLaunchWithArguments)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));

    const auto scratch = no_scratch(cu_launch::ScopeKind::Block, 32);
    const auto plan = make_plan(
        cu_launch::ScopeKind::Block, {1, 1, 1}, {32, 1, 1}, scratch);
    EXPECT_EQ(cudaSuccess,
              cu_launch::launch_with_plan(
                  add_kernel, plan, static_cast<cudaStream_t>(0), output, 42));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int hostValue = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&hostValue, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(hostValue, 42);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchTest, OptInDynamicSharedMemory)
  {
    if(device.sharedMemPerBlockOptin <= device.sharedMemPerBlock)
      GTEST_SKIP() << "device has no opt-in shared-memory capacity";

    const std::size_t requested = device.sharedMemPerBlock + 64;
    if(requested > device.sharedMemPerBlockOptin)
      GTEST_SKIP() << "not enough opt-in shared memory for this test";

    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));

    const auto mapping =
        cu_launch::make_scope_mapping(cu_launch::ScopeKind::Block, 32);
    cu_launch::ScratchRequest request;
    request.mode = cu_launch::ScratchMode::FitIfAvailable;
    request.placement = cu_launch::ScratchPlacement::SharedWork;
    request.bytesPerGroup = requested;
    request.alignment = 64;
    request.allowOptIn = true;
    const auto scratch =
        cu_launch::plan_scratch(request, mapping, device);
    ASSERT_EQ(scratch.status, cu_launch::ScratchStatus::FitsOptInLimit);

    const auto plan = make_plan(
        cu_launch::ScopeKind::Block, {1, 1, 1}, {32, 1, 1}, scratch);
    ASSERT_TRUE(cu_launch::validate_launch_plan(
                    plan, device, cu_launch::KernelProperties{})
                    .valid);
    EXPECT_EQ(cudaSuccess,
              cu_launch::launch_with_plan(
                  dynamic_shared_kernel, plan,
                  static_cast<cudaStream_t>(0), output));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int hostValue = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&hostValue, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(hostValue, 73);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchTest, CarveoutAttribute)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));

    const auto scratch = no_scratch(cu_launch::ScopeKind::Block, 32);
    const auto plan = make_plan(
        cu_launch::ScopeKind::Block, {1, 1, 1}, {32, 1, 1}, scratch, 50);
    EXPECT_EQ(cudaSuccess,
              cu_launch::launch_with_plan(
                  add_kernel, plan, static_cast<cudaStream_t>(0), output, 7));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchTest, CooperativeGridLaunch)
  {
    if(!device.supportsCooperativeLaunch)
      GTEST_SKIP() << "device does not support cooperative launch";

    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, 2 * sizeof(int)));

    const auto scratch = no_scratch(cu_launch::ScopeKind::Grid, 64);
    const auto plan = make_plan(
        cu_launch::ScopeKind::Grid, {2, 1, 1}, {64, 1, 1}, scratch);
    EXPECT_EQ(cudaSuccess,
              cu_launch::launch_with_plan(
                  cooperative_kernel, plan,
                  static_cast<cudaStream_t>(0), output));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int hostValues[2] = {-1, -1};
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(hostValues, output, 2 * sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(hostValues[0], 0);
    EXPECT_EQ(hostValues[1], 1);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchTest, DeviceMismatchAndInvalidCarveout)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));
    const auto scratch = no_scratch(cu_launch::ScopeKind::Block, 32);
    auto plan = make_plan(
        cu_launch::ScopeKind::Block, {1, 1, 1}, {32, 1, 1}, scratch);

    auto wrongDevice = plan;
    wrongDevice.device.ordinal = deviceOrdinal + 1;
    EXPECT_EQ(cudaErrorInvalidDevice,
              cu_launch::launch_with_plan(
                  add_kernel, wrongDevice, static_cast<cudaStream_t>(0),
                  output, 1));

    auto badCarveout = plan;
    badCarveout.carveoutPercent = 101;
    EXPECT_EQ(cudaErrorInvalidConfiguration,
              cu_launch::launch_with_plan(
                  add_kernel, badCarveout, static_cast<cudaStream_t>(0),
                  output, 1));
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchTest, ShapeRequestAndPreparedLaunch)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));

    cu_launch::LaunchRequest request;
    request.scope = cu_launch::ScopeKind::Block;
    request.grid = cu_launch::Dim3{1, 1, 1};
    request.block = cu_launch::Dim3{32, 1, 1};
    const auto plan =
        cu_launch::make_launch_plan_from_shape(device, request);

    cu_launch::PreparedLaunch prepared;
    ASSERT_EQ(cudaSuccess,
              cu_launch::prepare_launch(add_kernel, plan, prepared));
    EXPECT_EQ(cudaSuccess,
              cu_launch::launch_prepared(
                  add_kernel, prepared, static_cast<cudaStream_t>(0),
                  output, 314));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int hostValue = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&hostValue, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(hostValue, 314);
    EXPECT_EQ(cudaErrorInvalidValue,
              cu_launch::launch_prepared(
                  dynamic_shared_kernel, prepared,
                  static_cast<cudaStream_t>(0), output));
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchTest, PreparedCooperativeGridLaunch)
  {
    if(!device.supportsCooperativeLaunch)
      GTEST_SKIP() << "device does not support cooperative launch";

    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, 2 * sizeof(int)));

    cu_launch::LaunchRequest request;
    request.scope = cu_launch::ScopeKind::Grid;
    request.grid = cu_launch::Dim3{2, 1, 1};
    request.block = cu_launch::Dim3{64, 1, 1};
    const auto plan =
        cu_launch::make_launch_plan_from_shape(device, request);

    cu_launch::PreparedLaunch prepared;
    ASSERT_EQ(cudaSuccess,
              cu_launch::prepare_launch(cooperative_kernel, plan, prepared));
    ASSERT_EQ(cudaSuccess,
              cu_launch::launch_prepared(
                  cooperative_kernel, prepared,
                  static_cast<cudaStream_t>(0), output));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int hostValues[2] = {-1, -1};
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(hostValues, output, 2 * sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(hostValues[0], 0);
    EXPECT_EQ(hostValues[1], 1);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchTest, ShapeRequestOptInDynamicShared)
  {
    if(device.sharedMemPerBlockOptin <= device.sharedMemPerBlock)
      GTEST_SKIP() << "device has no opt-in shared-memory capacity";
    const std::size_t requested = device.sharedMemPerBlock + 64;
    if(requested > device.sharedMemPerBlockOptin)
      GTEST_SKIP() << "not enough opt-in shared memory for this test";

    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));

    cu_launch::LaunchRequest request;
    request.scope = cu_launch::ScopeKind::Block;
    request.grid = cu_launch::Dim3{1, 1, 1};
    request.block = cu_launch::Dim3{32, 1, 1};
    request.dynamicSharedBytes = requested;
    request.allowOptIn = true;
    const auto plan =
        cu_launch::make_launch_plan_from_shape(device, request);
    ASSERT_TRUE(plan.requiresOptIn);
    ASSERT_EQ(plan.scratch.granularity,
              cu_launch::ScratchGranularity::PerBlock);

    cu_launch::PreparedLaunch prepared;
    ASSERT_EQ(cudaSuccess,
              cu_launch::prepare_launch(
                  dynamic_shared_kernel, plan, prepared));
    EXPECT_EQ(cudaSuccess,
              cu_launch::launch_prepared(
                  dynamic_shared_kernel, prepared,
                  static_cast<cudaStream_t>(0), output));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int hostValue = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&hostValue, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(hostValue, 73);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }
} // namespace
