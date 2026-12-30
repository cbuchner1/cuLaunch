// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_launch/device_properties.hpp>
#include <cu_launch/scope.hpp>

#include <cstddef>
#include <limits>

namespace cu_launch
{
  /** How strongly a solver requires launch-managed scratch. */
  enum class ScratchMode
  {
    Disabled,
    FitIfAvailable,
    Require
  };

  /** Where a solver can place its per-group scratch. */
  enum class ScratchPlacement
  {
    Heap,
    SharedWork,
    SharedWorkAndOutput
  };

  /** Result of checking shared-scratch placement against device limits. */
  enum class ScratchStatus
  {
    Disabled,
    Heap,
    ZeroBytes,
    InvalidRequest,
    UnsupportedScope,
    FitsDefaultLimit,
    FitsOptInLimit,
    ExceedsDeviceLimit,
    ExceedsKernelLimit,
    OptInDisallowed
  };

  /**
   * Granularity of the dynamic shared-memory request in a ScratchPlan.
   *
   * PerGroup is solver scratch multiplied by the scope's groups per block.
   * PerBlock is one raw dynamic shared allocation for the whole block, as
   * passed by legacy launch helpers. PerBlock plans use one marker group and
   * store the whole block request in bytesPerGroup.
   */
  enum class ScratchGranularity
  {
    PerGroup,
    PerBlock
  };

  /**
   * Solver-owned scratch request.
   *
   * bytesPerGroup is the unaligned per-group payload requested by the solver.
   * The planner applies alignment and multiplies by the number of groups per
   * block. The solver owns any Heap fallback; this package only plans shared
   * scratch placement.
   */
  struct ScratchRequest
  {
    ScratchMode mode = ScratchMode::Disabled;
    ScratchPlacement placement = ScratchPlacement::Heap;
    std::size_t bytesPerGroup = 0;
    std::size_t alignment = 64;
    bool allowOptIn = false;
  };

  /** Launch-planning result for shared scratch. */
  struct ScratchPlan
  {
    bool useScratch = false;
    bool requiresOptIn = false;
    bool fitsDeviceLimit = false;
    ScratchPlacement placement = ScratchPlacement::Heap;
    std::size_t bytesPerGroup = 0;
    unsigned int groupsPerBlock = 0;
    std::size_t dynamicSharedBytes = 0;
    ScratchStatus status = ScratchStatus::Disabled;
    ScratchGranularity granularity = ScratchGranularity::PerGroup;
  };

  /** True for statuses that permit shared-scratch use. */
  constexpr bool is_scratch_fit(ScratchStatus status) noexcept
  {
    return status == ScratchStatus::FitsDefaultLimit ||
           status == ScratchStatus::FitsOptInLimit;
  }

  /** Align value upward to a power-of-two alignment, saturating on overflow. */
  constexpr std::size_t align_up(std::size_t value,
                                 std::size_t alignment) noexcept
  {
    if(alignment == 0 || (alignment & (alignment - 1)) != 0)
      return std::numeric_limits<std::size_t>::max();
    if(value > std::numeric_limits<std::size_t>::max() - (alignment - 1))
      return std::numeric_limits<std::size_t>::max();
    return (value + alignment - 1) & ~(alignment - 1);
  }

  /**
   * Plan per-group shared scratch for a host-side device and kernel.
   *
   * This function is pure and host-only. The launcher revalidates the final
   * dynamic shared size against the selected kernel before launching.
   */
  inline ScratchPlan plan_scratch(const ScratchRequest& request,
                                  const ScopeMapping& mapping,
                                  const DeviceProperties& device,
                                  const KernelProperties& kernel = {}) noexcept
  {
    ScratchPlan plan;
    plan.placement = request.placement;
    plan.granularity = ScratchGranularity::PerGroup;
    plan.groupsPerBlock = mapping.groupsPerBlock;

    if(request.mode == ScratchMode::Disabled)
    {
      plan.status = ScratchStatus::Disabled;
      return plan;
    }

    if(!mapping.valid || mapping.groupsPerBlock == 0 ||
       !scope_supports_shared_scratch(mapping.scope))
    {
      plan.status = ScratchStatus::UnsupportedScope;
      return plan;
    }

    if(request.placement == ScratchPlacement::Heap)
    {
      plan.status = ScratchStatus::Heap;
      return plan;
    }

    if(request.alignment == 0 ||
       (request.alignment & (request.alignment - 1)) != 0)
    {
      plan.status = ScratchStatus::InvalidRequest;
      return plan;
    }

    if(request.bytesPerGroup == 0)
    {
      plan.status = ScratchStatus::ZeroBytes;
      return plan;
    }

    const std::size_t aligned = align_up(request.bytesPerGroup,
                                         request.alignment);
    if(aligned == std::numeric_limits<std::size_t>::max() ||
       (mapping.groupsPerBlock != 0 &&
        aligned > std::numeric_limits<std::size_t>::max() /
                      mapping.groupsPerBlock))
    {
      plan.status = ScratchStatus::ExceedsDeviceLimit;
      return plan;
    }

    plan.bytesPerGroup = aligned;
    plan.dynamicSharedBytes =
        aligned * static_cast<std::size_t>(mapping.groupsPerBlock);

    if(kernel.maxDynamicSharedBytes !=
           std::numeric_limits<std::size_t>::max() &&
       plan.dynamicSharedBytes > kernel.maxDynamicSharedBytes &&
       !request.allowOptIn)
    {
      plan.status = ScratchStatus::ExceedsKernelLimit;
      plan.dynamicSharedBytes = 0;
      return plan;
    }

    if(kernel.staticSharedBytes >
       std::numeric_limits<std::size_t>::max() -
           plan.dynamicSharedBytes)
    {
      plan.status = ScratchStatus::ExceedsDeviceLimit;
      plan.dynamicSharedBytes = 0;
      return plan;
    }

    const std::size_t totalShared =
        plan.dynamicSharedBytes + kernel.staticSharedBytes;
    const std::size_t defaultLimit = device.sharedMemPerBlock;
    const std::size_t optInLimit = device.sharedMemPerBlockOptin;

    if(totalShared > optInLimit)
    {
      plan.status = ScratchStatus::ExceedsDeviceLimit;
      plan.dynamicSharedBytes = 0;
      return plan;
    }
    if(totalShared > defaultLimit)
    {
      if(!request.allowOptIn)
      {
        plan.status = ScratchStatus::OptInDisallowed;
        plan.dynamicSharedBytes = 0;
        return plan;
      }
      plan.fitsDeviceLimit = true;
      plan.requiresOptIn = true;
      plan.useScratch = true;
      plan.status = ScratchStatus::FitsOptInLimit;
      return plan;
    }

    plan.fitsDeviceLimit = true;
    plan.useScratch = true;
    plan.status = ScratchStatus::FitsDefaultLimit;
    return plan;
  }
} // namespace cu_launch
