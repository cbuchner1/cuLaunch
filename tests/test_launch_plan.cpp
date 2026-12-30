// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_launch/launch_plan.hpp>
#include <cu_launch/launch_request.hpp>
#include <cu_launch/scratch.hpp>

#include <gtest/gtest.h>

#include <cstddef>

namespace
{
  cu_launch::DeviceProperties make_device()
  {
    cu_launch::DeviceProperties device;
    device.identity.ordinal = 0;
    device.identity.major = 7;
    device.identity.minor = 0;
    device.identity.uuid[0] = 0x42;
    device.name = "test-device";
    device.multiProcessorCount = 80;
    device.sharedMemPerBlock = 49152;
    device.sharedMemPerBlockOptin = 98304;
    device.sharedMemPerMultiprocessor = 131072;
    device.regsPerMultiprocessor = 65536;
    device.maxThreadsPerMultiProcessor = 2048;
    device.maxBlocksPerMultiProcessor = 32;
    device.maxThreadsPerBlock = 1024;
    device.warpSize = 32;
    device.supportsCooperativeLaunch = true;
    return device;
  }

  cu_launch::LaunchPlan make_valid_plan(
      const cu_launch::DeviceProperties& device)
  {
    const cu_launch::ScopeMapping mapping =
        cu_launch::make_scope_mapping(cu_launch::ScopeKind::Block, 128);
    cu_launch::ScratchRequest request;
    request.mode = cu_launch::ScratchMode::FitIfAvailable;
    request.placement = cu_launch::ScratchPlacement::SharedWork;
    request.bytesPerGroup = 4096;
    request.alignment = 64;
    const cu_launch::ScratchPlan scratch =
        cu_launch::plan_scratch(request, mapping, device);
    return cu_launch::make_launch_plan(
        device, cu_launch::ScopeKind::Block, 1,
        cu_launch::Dim3{1, 1, 1}, cu_launch::Dim3{128, 1, 1}, scratch);
  }
} // namespace

TEST(CuLaunchPlan, ScopeMapping)
{
  using cu_launch::ScopeKind;

  auto thread = cu_launch::make_scope_mapping(ScopeKind::Thread, 128);
  EXPECT_TRUE(thread.valid);
  EXPECT_EQ(thread.groupsPerBlock, 128u);

  auto tile = cu_launch::make_scope_mapping(ScopeKind::Tile, 128, 8);
  EXPECT_TRUE(tile.valid);
  EXPECT_EQ(tile.groupsPerBlock, 16u);

  auto block = cu_launch::make_scope_mapping(ScopeKind::Block, 128);
  EXPECT_TRUE(block.valid);
  EXPECT_EQ(block.groupsPerBlock, 1u);

  auto grid = cu_launch::make_scope_mapping(ScopeKind::Grid, 128);
  EXPECT_TRUE(grid.valid);
  EXPECT_EQ(grid.groupsPerBlock, 0u);
  EXPECT_FALSE(cu_launch::scope_supports_shared_scratch(ScopeKind::Grid));

  auto unspecified =
      cu_launch::make_scope_mapping(ScopeKind::Unspecified, 128);
  EXPECT_TRUE(unspecified.valid);
  EXPECT_EQ(unspecified.groupsPerBlock, 1u);
  EXPECT_FALSE(
      cu_launch::scope_supports_shared_scratch(ScopeKind::Unspecified));

  auto invalidTile = cu_launch::make_scope_mapping(ScopeKind::Tile, 128, 10);
  EXPECT_FALSE(invalidTile.valid);
  EXPECT_EQ(invalidTile.groupsPerBlock, 0u);

  auto zeroBlock = cu_launch::make_scope_mapping(ScopeKind::Block, 0);
  EXPECT_FALSE(zeroBlock.valid);
}

TEST(CuLaunchPlan, ScratchModes)
{
  const auto device = make_device();
  const auto mapping =
      cu_launch::make_scope_mapping(cu_launch::ScopeKind::Block, 64);

  cu_launch::ScratchRequest disabled;
  auto plan = cu_launch::plan_scratch(disabled, mapping, device);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::Disabled);
  EXPECT_FALSE(plan.useScratch);

  cu_launch::ScratchRequest heap;
  heap.mode = cu_launch::ScratchMode::FitIfAvailable;
  heap.placement = cu_launch::ScratchPlacement::Heap;
  plan = cu_launch::plan_scratch(heap, mapping, device);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::Heap);
  EXPECT_FALSE(plan.useScratch);
  EXPECT_FALSE(plan.requiresOptIn);

  cu_launch::ScratchRequest zero = heap;
  zero.placement = cu_launch::ScratchPlacement::SharedWork;
  zero.bytesPerGroup = 0;
  plan = cu_launch::plan_scratch(zero, mapping, device);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::ZeroBytes);

  cu_launch::ScratchRequest misaligned = zero;
  misaligned.bytesPerGroup = 64;
  misaligned.alignment = 48;
  plan = cu_launch::plan_scratch(misaligned, mapping, device);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::InvalidRequest);
}

TEST(CuLaunchPlan, ScratchFitsAndOptIn)
{
  const auto device = make_device();
  const auto mapping =
      cu_launch::make_scope_mapping(cu_launch::ScopeKind::Tile, 128, 32);

  cu_launch::ScratchRequest request;
  request.mode = cu_launch::ScratchMode::FitIfAvailable;
  request.placement = cu_launch::ScratchPlacement::SharedWork;
  request.bytesPerGroup = 4096;
  request.alignment = 64;

  auto plan = cu_launch::plan_scratch(request, mapping, device);
  ASSERT_EQ(plan.status, cu_launch::ScratchStatus::FitsDefaultLimit);
  EXPECT_TRUE(plan.useScratch);
  EXPECT_TRUE(plan.fitsDeviceLimit);
  EXPECT_FALSE(plan.requiresOptIn);
  EXPECT_EQ(plan.groupsPerBlock, 4u);
  EXPECT_EQ(plan.bytesPerGroup, 4096u);
  EXPECT_EQ(plan.dynamicSharedBytes, 16384u);
  EXPECT_TRUE(cu_launch::is_scratch_fit(plan.status));

  cu_launch::ScratchRequest optIn = request;
  optIn.bytesPerGroup = 20000;
  optIn.allowOptIn = true;
  plan = cu_launch::plan_scratch(optIn, mapping, device);
  ASSERT_EQ(plan.status, cu_launch::ScratchStatus::FitsOptInLimit);
  EXPECT_TRUE(plan.useScratch);
  EXPECT_TRUE(plan.requiresOptIn);
  EXPECT_EQ(plan.bytesPerGroup, 20032u);
  EXPECT_EQ(plan.dynamicSharedBytes, 80128u);

  cu_launch::ScratchRequest disallowed = optIn;
  disallowed.allowOptIn = false;
  plan = cu_launch::plan_scratch(disallowed, mapping, device);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::OptInDisallowed);
  EXPECT_FALSE(plan.useScratch);
  EXPECT_EQ(plan.dynamicSharedBytes, 0u);

  cu_launch::ScratchRequest tooLarge = request;
  tooLarge.bytesPerGroup = 30000;
  tooLarge.allowOptIn = true;
  plan = cu_launch::plan_scratch(tooLarge, mapping, device);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::ExceedsDeviceLimit);
  EXPECT_FALSE(plan.useScratch);

  auto grid = cu_launch::make_scope_mapping(cu_launch::ScopeKind::Grid, 128);
  plan = cu_launch::plan_scratch(request, grid, device);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::UnsupportedScope);

  cu_launch::ScratchRequest kernelLimited = request;
  cu_launch::KernelProperties kernel;
  kernel.maxDynamicSharedBytes = 1000;
  kernelLimited.bytesPerGroup = 2048;
  const auto blockMapping =
      cu_launch::make_scope_mapping(cu_launch::ScopeKind::Block, 64);
  plan = cu_launch::plan_scratch(
      kernelLimited, blockMapping, device, kernel);
  EXPECT_EQ(plan.status, cu_launch::ScratchStatus::ExceedsKernelLimit);
}

TEST(CuLaunchPlan, PlanValidation)
{
  const auto device = make_device();
  const auto plan = make_valid_plan(device);
  cu_launch::KernelProperties kernel;
  kernel.maxThreadsPerBlock = 1024;
  kernel.staticSharedBytes = 0;
  const auto good = cu_launch::validate_launch_plan(plan, device, kernel);
  ASSERT_TRUE(good.valid) << good.message;

  auto wrongGroups = plan;
  wrongGroups.groupsPerBlock = 2;
  EXPECT_FALSE(
      cu_launch::validate_launch_plan(wrongGroups, device, kernel).valid);

  auto wrongDevice = plan;
  wrongDevice.device.ordinal = 1;
  EXPECT_FALSE(
      cu_launch::validate_launch_plan(wrongDevice, device, kernel).valid);

  auto wrongUuid = plan;
  wrongUuid.device.uuid[0] = 0x99;
  EXPECT_FALSE(
      cu_launch::validate_launch_plan(wrongUuid, device, kernel).valid);

  auto badCarveout = plan;
  badCarveout.carveoutPercent = 101;
  EXPECT_FALSE(
      cu_launch::validate_launch_plan(badCarveout, device, kernel).valid);

  auto scratchMismatch = plan;
  scratchMismatch.scratch.dynamicSharedBytes += 64;
  EXPECT_FALSE(cu_launch::validate_launch_plan(
                   scratchMismatch, device, kernel)
                   .valid);

  auto blockTooLarge = plan;
  blockTooLarge.block = cu_launch::Dim3{2048, 1, 1};
  blockTooLarge.groupsPerBlock = 1;
  EXPECT_FALSE(cu_launch::validate_launch_plan(
                   blockTooLarge, device, kernel)
                   .valid);

  cu_launch::KernelProperties tightKernel;
  tightKernel.maxThreadsPerBlock = 64;
  EXPECT_FALSE(cu_launch::validate_launch_plan(plan, device, tightKernel).valid);
}

TEST(CuLaunchPlan, CooperativeGridValidation)
{
  const auto device = make_device();
  const auto mapping =
      cu_launch::make_scope_mapping(cu_launch::ScopeKind::Grid, 64);
  cu_launch::ScratchRequest request;
  request.mode = cu_launch::ScratchMode::Disabled;
  const auto scratch = cu_launch::plan_scratch(request, mapping, device);
  auto plan = cu_launch::make_launch_plan(
      device, cu_launch::ScopeKind::Grid, 1,
      cu_launch::Dim3{2, 1, 1}, cu_launch::Dim3{64, 1, 1}, scratch);

  cu_launch::KernelProperties kernel;
  kernel.maxThreadsPerBlock = 1024;
  cu_launch::OccupancyInfo occupancy;
  occupancy.activeBlocksPerSM = 16;
  occupancy.maxActiveGridBlocks = 16u * device.multiProcessorCount;

  const auto valid = cu_launch::validate_launch_plan(
      plan, device, kernel, &occupancy);
  ASSERT_TRUE(valid.valid) << valid.message;

  auto tooLarge = plan;
  tooLarge.grid = cu_launch::Dim3{
      static_cast<unsigned int>(occupancy.maxActiveGridBlocks) + 1u,
      1, 1};
  EXPECT_FALSE(cu_launch::validate_launch_plan(
                   tooLarge, device, kernel, &occupancy)
                   .valid);

  auto noCooperative = device;
  noCooperative.supportsCooperativeLaunch = false;
  EXPECT_FALSE(cu_launch::validate_launch_plan(
                   plan, noCooperative, kernel, &occupancy)
                   .valid);
}

TEST(CuLaunchPlan, ShapeRequestPlan)
{
  const auto device = make_device();
  cu_launch::LaunchRequest request;
  request.scope = cu_launch::ScopeKind::Block;
  request.grid = cu_launch::Dim3{1, 1, 1};
  request.block = cu_launch::Dim3{64, 1, 1};
  request.dynamicSharedBytes = 4096;

  const auto plan = cu_launch::make_launch_plan_from_shape(device, request);
  EXPECT_EQ(plan.dynamicSharedBytes, 4096u);
  EXPECT_TRUE(plan.scratch.useScratch);
  EXPECT_FALSE(plan.requiresOptIn);
  EXPECT_EQ(plan.scratch.granularity,
            cu_launch::ScratchGranularity::PerBlock);
  EXPECT_EQ(plan.scratch.groupsPerBlock, 1u);
  EXPECT_EQ(plan.scratch.bytesPerGroup, 4096u);
  EXPECT_EQ(plan.scratch.status,
            cu_launch::ScratchStatus::FitsDefaultLimit);
  EXPECT_TRUE(cu_launch::validate_launch_plan(
                  plan, device, cu_launch::KernelProperties{})
                  .valid);

  auto optIn = request;
  optIn.dynamicSharedBytes = 50000;
  optIn.allowOptIn = true;
  const auto optInPlan = cu_launch::make_launch_plan_from_shape(
      device, optIn);
  EXPECT_TRUE(optInPlan.requiresOptIn);
  EXPECT_EQ(optInPlan.scratch.status,
            cu_launch::ScratchStatus::FitsOptInLimit);
  EXPECT_TRUE(cu_launch::validate_launch_plan(
                  optInPlan, device, cu_launch::KernelProperties{})
                  .valid);

  auto disallowed = optIn;
  disallowed.allowOptIn = false;
  const auto disallowedPlan =
      cu_launch::make_launch_plan_from_shape(device, disallowed);
  EXPECT_FALSE(disallowedPlan.scratch.useScratch);
  EXPECT_EQ(disallowedPlan.scratch.status,
            cu_launch::ScratchStatus::OptInDisallowed);
  EXPECT_FALSE(cu_launch::validate_launch_plan(
                   disallowedPlan, device,
                   cu_launch::KernelProperties{})
                   .valid);

  auto tooLarge = request;
  tooLarge.dynamicSharedBytes = 120000;
  const auto tooLargePlan =
      cu_launch::make_launch_plan_from_shape(device, tooLarge);
  EXPECT_FALSE(tooLargePlan.scratch.useScratch);
  EXPECT_EQ(tooLargePlan.scratch.status,
            cu_launch::ScratchStatus::ExceedsDeviceLimit);
  EXPECT_FALSE(cu_launch::validate_launch_plan(
                   tooLargePlan, device, cu_launch::KernelProperties{})
                   .valid);
}

TEST(CuLaunchPlan, ShapeRequestUnspecifiedScope)
{
  const auto device = make_device();
  cu_launch::LaunchRequest request;
  request.scope = cu_launch::ScopeKind::Unspecified;
  request.grid = cu_launch::Dim3{1, 1, 1};
  request.block = cu_launch::Dim3{32, 1, 1};
  request.dynamicSharedBytes = 1024;

  auto plan = cu_launch::make_launch_plan_from_shape(device, request);
  EXPECT_EQ(plan.scope, cu_launch::ScopeKind::Unspecified);
  EXPECT_EQ(plan.groupsPerBlock, 1u);
  EXPECT_EQ(plan.scratch.granularity,
            cu_launch::ScratchGranularity::PerBlock);
  EXPECT_TRUE(cu_launch::validate_launch_plan(
                  plan, device, cu_launch::KernelProperties{})
                  .valid);

  auto badGranularity = plan;
  badGranularity.scratch.groupsPerBlock = 2;
  EXPECT_FALSE(cu_launch::validate_launch_plan(
                   badGranularity, device,
                   cu_launch::KernelProperties{})
                   .valid);
}
