// SPDX-License-Identifier: MIT
//
// Copyright 2026 Christian Buchner

#pragma once

#include <cu_launch/device_properties.hpp>
#include <cu_launch/launch_plan.hpp>
#include <cu_launch/scratch.hpp>
#include <cu_launch/scope.hpp>

#include <cstddef>

namespace cu_launch
{
  /**
   * Neutral request for a launch described by a raw shape.
   *
   * This is the compatibility path for external launch helpers that receive
   * grid/block dimensions and one per-block dynamic shared-memory size rather
   * than a solver-owned ScratchRequest. The dynamic shared request is modeled
   * as a single PerBlock scratch region.
   */
  struct LaunchRequest
  {
    ScopeKind scope = ScopeKind::Block;
    unsigned int tileSize = 1;
    Dim3 grid;
    Dim3 block;
    std::size_t dynamicSharedBytes = 0;
    bool allowOptIn = false;
    int carveoutPercent = -1;
    unsigned int batchChunk = 0;
    unsigned int minSaturationBatch = 0;
  };

  /**
   * Build a plan from a raw launch shape and the selected device.
   *
   * No kernel query is performed here. The launcher revalidates kernel static
   * shared memory, dynamic limits, and cooperative occupancy before launch.
   * If the dynamic shared request cannot fit under the device limits, the
   * returned plan retains the request and is rejected by plan validation; it
   * is never silently reduced to zero.
   */
  inline LaunchPlan make_launch_plan_from_shape(
      const DeviceProperties& device,
      const LaunchRequest& request) noexcept
  {
    ScratchPlan scratch;
    if(request.dynamicSharedBytes != 0)
    {
      scratch.placement = ScratchPlacement::SharedWork;
      scratch.granularity = ScratchGranularity::PerBlock;
      scratch.bytesPerGroup = request.dynamicSharedBytes;
      scratch.groupsPerBlock = 1;
      scratch.dynamicSharedBytes = request.dynamicSharedBytes;

      if(request.dynamicSharedBytes <= device.sharedMemPerBlock)
      {
        scratch.useScratch = true;
        scratch.fitsDeviceLimit = true;
        scratch.status = ScratchStatus::FitsDefaultLimit;
      }
      else if(request.dynamicSharedBytes <= device.sharedMemPerBlockOptin)
      {
        if(request.allowOptIn)
        {
          scratch.useScratch = true;
          scratch.requiresOptIn = true;
          scratch.fitsDeviceLimit = true;
          scratch.status = ScratchStatus::FitsOptInLimit;
        }
        else
        {
          scratch.status = ScratchStatus::OptInDisallowed;
        }
      }
      else
      {
        scratch.status = ScratchStatus::ExceedsDeviceLimit;
      }
    }

    return make_launch_plan(
        device, request.scope, request.tileSize, request.grid, request.block,
        scratch, request.carveoutPercent, request.batchChunk,
        request.minSaturationBatch);
  }

#if !defined(CU_LAUNCH_HOST_ONLY)
  /**
   * Convenience overload that resolves the current device before building the
   * plan. Legacy launch helpers can delegate here instead of duplicating the
   * device query.
   */
  inline cudaError_t make_launch_plan_from_shape(
      const LaunchRequest& request, LaunchPlan& out)
  {
    DeviceProperties device;
    const cudaError_t error = query_current_device_properties(device);
    if(error != cudaSuccess)
      return error;
    out = make_launch_plan_from_shape(device, request);
    return cudaSuccess;
  }
#endif
} // namespace cu_launch
