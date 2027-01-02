// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_launch/device_properties.hpp>
#include <cu_launch/scratch.hpp>
#include <cu_launch/scope.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace cu_launch
{
  /** Neutral three-dimensional launch extent. */
  struct Dim3
  {
    unsigned int x = 1;
    unsigned int y = 1;
    unsigned int z = 1;
  };

  constexpr unsigned int block_thread_count(const Dim3& block) noexcept
  {
    return block.x * block.y * block.z;
  }

#if !defined(CU_LAUNCH_HOST_ONLY)
  inline dim3 to_cuda_dim3(const Dim3& value) noexcept
  {
    return dim3(value.x, value.y, value.z);
  }

  inline Dim3 from_cuda_dim3(const dim3& value) noexcept
  {
    return Dim3{value.x, value.y, value.z};
  }
#endif

  /**
   * Device-specific, validated launch plan.
   *
   * The plan is deliberately plain data so it can be inspected, copied, and
   * exposed by adapters. Its fields follow the combined launch-policy design;
   * legacy solver-policy metadata is retained for compatibility with cuDense's
   * existing launch-plan inspection tests.
   */
  struct LaunchPlan
  {
    static constexpr unsigned int current_version = 1;

    DeviceIdentity device;
    ScopeKind scope = ScopeKind::Block;
    unsigned int tileSize = 1;
    Dim3 grid;
    Dim3 block;
    unsigned int totalTiles = 0;
    unsigned int warpsPerBlock = 0;
    unsigned int blocksPerSM = 0;
    unsigned int groupsPerBlock = 0;

    ScratchPlan scratch;
    std::size_t dynamicSharedBytes = 0;
    bool requiresOptIn = false;
    int carveoutPercent = -1;

    unsigned int batchChunk = 0;
    unsigned int minSaturationBatch = 0;
    OccupancyInfo occupancy;
    unsigned int planVersion = current_version;
  };

  /** Result of validating a plan against device and kernel limits. */
  struct PlanValidationResult
  {
    bool valid = false;
    const char* message = "invalid launch plan";
  };

  inline PlanValidationResult plan_valid()
  {
    return PlanValidationResult{true, "ok"};
  }

  inline PlanValidationResult plan_invalid(const char* message)
  {
    return PlanValidationResult{false, message};
  }

  /**
   * Validate device identity, scope shape, scratch metadata, opt-in status,
   * carveout, and optional cooperative-grid occupancy.
   *
   * The launcher calls this after querying the current device, kernel
   * properties, and grid-scope occupancy. Host-only callers can use the same
   * function with manually constructed properties.
   */
  inline PlanValidationResult validate_launch_plan(
      const LaunchPlan& plan,
      const DeviceProperties& device,
      const KernelProperties& kernel,
      const OccupancyInfo* occupancy = nullptr) noexcept
  {
    if(!device_identity_matches(plan.device, device.identity))
      return plan_invalid("plan targets a different device");

    if(plan.grid.x == 0 || plan.grid.y == 0 || plan.grid.z == 0 ||
       plan.block.x == 0 || plan.block.y == 0 || plan.block.z == 0)
      return plan_invalid("grid and block dimensions must be nonzero");

    const ScopeMapping mapping = make_scope_mapping(
        plan.scope, block_thread_count(plan.block), plan.tileSize);
    if(!mapping.valid)
      return plan_invalid("invalid scope mapping");
    if(plan.groupsPerBlock != mapping.groupsPerBlock)
      return plan_invalid("groupsPerBlock does not match scope mapping");

    const unsigned int threads = block_thread_count(plan.block);
    if(threads > device.maxThreadsPerBlock)
      return plan_invalid("block exceeds device thread limit");
    if(kernel.maxThreadsPerBlock != 0 &&
       threads > kernel.maxThreadsPerBlock)
      return plan_invalid("block exceeds kernel thread limit");

    if(plan.carveoutPercent < -1 || plan.carveoutPercent > 100)
      return plan_invalid("carveout percent is outside 0..100");

    if(plan.scratch.useScratch)
    {
      if(!is_scratch_fit(plan.scratch.status))
        return plan_invalid("launch plan uses a non-fitting scratch plan");
      if(plan.dynamicSharedBytes != plan.scratch.dynamicSharedBytes)
        return plan_invalid("scratch metadata and dynamic shared bytes disagree");
      if(plan.requiresOptIn != plan.scratch.requiresOptIn)
        return plan_invalid("opt-in metadata disagrees with scratch plan");
      if(plan.scratch.granularity == ScratchGranularity::PerBlock)
      {
        if(plan.scratch.groupsPerBlock != 1)
          return plan_invalid("block-level scratch must use one marker group");
        if(plan.scratch.bytesPerGroup != plan.dynamicSharedBytes)
          return plan_invalid("block-level scratch size disagrees with dynamic shared bytes");
      }
      else if(plan.scratch.groupsPerBlock != plan.groupsPerBlock)
      {
        return plan_invalid("per-group scratch groups disagree with scope mapping");
      }
    }
    else
    {
      if(plan.scratch.requiresOptIn)
        return plan_invalid("opt-in set without using scratch");
      if(plan.dynamicSharedBytes != 0)
        return plan_invalid("dynamic shared bytes set without scratch");
    }

    if(kernel.staticSharedBytes >
       std::numeric_limits<std::size_t>::max() - plan.dynamicSharedBytes)
      return plan_invalid("shared-memory size overflow");
    const std::size_t totalShared =
        plan.dynamicSharedBytes + kernel.staticSharedBytes;
    if(totalShared > device.sharedMemPerBlockOptin)
      return plan_invalid("shared-memory request exceeds device opt-in limit");
    if(totalShared > device.sharedMemPerBlock && !plan.requiresOptIn)
      return plan_invalid("shared-memory request requires opt-in");
    if(plan.requiresOptIn &&
       plan.dynamicSharedBytes > static_cast<std::size_t>(
                                   std::numeric_limits<int>::max()))
      return plan_invalid("dynamic shared-memory request exceeds int range");

    if(plan.scope == ScopeKind::Grid)
    {
      if(!device.supportsCooperativeLaunch)
        return plan_invalid("device does not support cooperative launch");
      if(occupancy != nullptr)
      {
        if(occupancy->activeBlocksPerSM == 0)
          return plan_invalid("kernel has no cooperative occupancy");
        const unsigned long long gridBlocks =
            static_cast<unsigned long long>(plan.grid.x) *
            static_cast<unsigned long long>(plan.grid.y) *
            static_cast<unsigned long long>(plan.grid.z);
        if(gridBlocks > occupancy->maxActiveGridBlocks)
          return plan_invalid("cooperative grid exceeds resident capacity");
      }
    }

    return plan_valid();
  }

  /**
   * Build a plan from an explicit launch shape and scratch plan.
   *
   * This is a convenience for tests and adapters; policy selection belongs to
   * the consuming library.
   */
  inline LaunchPlan make_launch_plan(const DeviceProperties& device,
                                     ScopeKind scope,
                                     unsigned int tileSize,
                                     Dim3 grid,
                                     Dim3 block,
                                     ScratchPlan scratch = {},
                                     int carveoutPercent = -1,
                                     unsigned int batchChunk = 0,
                                     unsigned int minSaturationBatch = 0) noexcept
  {
    LaunchPlan plan;
    plan.device = device.identity;
    plan.scope = scope;
    plan.tileSize = tileSize;
    plan.grid = grid;
    plan.block = block;
    const unsigned int threads = block_thread_count(block);
    const ScopeMapping mapping =
        make_scope_mapping(scope, threads, tileSize);
    plan.groupsPerBlock = mapping.groupsPerBlock;
    plan.warpsPerBlock = (threads + 31u) / 32u;
    plan.scratch = scratch;
    plan.dynamicSharedBytes = scratch.dynamicSharedBytes;
    plan.requiresOptIn = scratch.requiresOptIn;
    plan.carveoutPercent = carveoutPercent;
    plan.batchChunk = batchChunk;
    plan.minSaturationBatch = minSaturationBatch;
    return plan;
  }
} // namespace cu_launch
