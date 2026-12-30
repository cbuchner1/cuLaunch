// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_launch/launch_plan.hpp>

#include <cstddef>

#if !defined(CU_LAUNCH_HOST_ONLY)
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#endif

namespace cu_launch
{
#if !defined(CU_LAUNCH_HOST_ONLY)
  /**
   * Cached kernel and occupancy data for repeated launches of the same plan.
   *
   * Prepare it once with prepare_launch() and reuse it with launch_prepared().
   * The plan is copied into the prepared object, so later plan changes do not
   * affect launches using the prepared object.
   */
  struct PreparedLaunch
  {
    const void* kernel = nullptr;
    LaunchPlan plan;
    KernelProperties kernelProperties;
    OccupancyInfo occupancy;
    bool hasOccupancy = false;
    bool valid = false;
  };

  namespace detail
  {
    template<class Kernel, class Tuple, std::size_t... I>
    inline cudaError_t launch_ex_cuda(
        Kernel kernel,
        const cudaLaunchConfig_t& config,
        Tuple& arguments,
        std::index_sequence<I...>)
    {
      if constexpr(sizeof...(I) == 0)
      {
        return ::cudaLaunchKernelExC(
            &config, reinterpret_cast<const void*>(kernel), nullptr);
      }
      else
      {
        void* argumentPointers[] = {
            static_cast<void*>(&std::get<I>(arguments))...};
        return ::cudaLaunchKernelExC(
            &config, reinterpret_cast<const void*>(kernel),
            argumentPointers);
      }
    }

    template<class Kernel, class Tuple, std::size_t... I>
    inline cudaError_t launch_legacy_cuda(
        Kernel kernel,
        dim3 grid,
        dim3 block,
        cudaStream_t stream,
        std::size_t dynamicSharedBytes,
        bool cooperative,
        Tuple& arguments,
        std::index_sequence<I...>)
    {
      if constexpr(sizeof...(I) == 0)
      {
        if(cooperative)
        {
          return ::cudaLaunchCooperativeKernel(
              reinterpret_cast<const void*>(kernel), grid, block,
              nullptr, dynamicSharedBytes, stream);
        }
        return ::cudaLaunchKernel(
            reinterpret_cast<const void*>(kernel), grid, block,
            nullptr, dynamicSharedBytes, stream);
      }
      else
      {
        void* argumentPointers[] = {
            static_cast<void*>(&std::get<I>(arguments))...};
        if(cooperative)
        {
          return ::cudaLaunchCooperativeKernel(
              reinterpret_cast<const void*>(kernel), grid, block,
              argumentPointers, dynamicSharedBytes, stream);
        }
        return ::cudaLaunchKernel(
            reinterpret_cast<const void*>(kernel), grid, block,
            argumentPointers, dynamicSharedBytes, stream);
      }
    }

    inline cudaError_t apply_max_dynamic_shared(
        const LaunchPlan& plan, const void* kernel)
    {
      if(!plan.requiresOptIn || plan.dynamicSharedBytes == 0)
        return cudaSuccess;
      if(plan.dynamicSharedBytes >
         static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
      return ::cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(plan.dynamicSharedBytes));
    }

    template<class Kernel>
    inline cudaError_t query_launch_data(
        Kernel kernel,
        const LaunchPlan& plan,
        const DeviceProperties& device,
        KernelProperties& kernelProperties,
        OccupancyInfo& occupancy,
        bool& hasOccupancy)
    {
      cudaError_t error = query_kernel_properties(kernel, kernelProperties);
      if(error != cudaSuccess)
        return error;

      if(plan.scope == ScopeKind::Grid)
      {
        error = query_occupancy(
            kernel, block_thread_count(plan.block),
            plan.dynamicSharedBytes, device, occupancy);
        if(error != cudaSuccess)
          return error;
        hasOccupancy = true;
      }
      else
      {
        occupancy = {};
        hasOccupancy = false;
      }
      return cudaSuccess;
    }

    template<class Kernel, class... Args>
    inline cudaError_t launch_cuda_plan(
        Kernel kernel,
        const LaunchPlan& plan,
        cudaStream_t stream,
        Args&&... args)
    {
      auto arguments =
          std::tuple<std::decay_t<Args>...>(std::forward<Args>(args)...);
      const dim3 grid = to_cuda_dim3(plan.grid);
      const dim3 block = to_cuda_dim3(plan.block);

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12090
      cudaLaunchAttribute attributes[2]{};
      unsigned int attributeCount = 0;
      if(plan.carveoutPercent >= 0)
      {
        attributes[attributeCount].id =
            cudaLaunchAttributePreferredSharedMemoryCarveout;
        attributes[attributeCount].val.sharedMemCarveout =
            static_cast<unsigned int>(plan.carveoutPercent);
        ++attributeCount;
      }
      if(plan.scope == ScopeKind::Grid)
      {
        attributes[attributeCount].id = cudaLaunchAttributeCooperative;
        attributes[attributeCount].val.cooperative = 1;
        ++attributeCount;
      }

      cudaLaunchConfig_t config{};
      config.gridDim = grid;
      config.blockDim = block;
      config.dynamicSmemBytes = plan.dynamicSharedBytes;
      config.stream = stream;
      config.attrs = attributeCount == 0 ? nullptr : attributes;
      config.numAttrs = attributeCount;
      return launch_ex_cuda(
          kernel, config, arguments, std::index_sequence_for<Args...>{});
#else
      // Fallback for CUDA releases without per-launch carveout attributes.
      // Function attributes are device-scoped; restore the default immediately
      // after the launch call so no stale preference is left on the kernel.
      cudaError_t error = cudaSuccess;
      if(plan.carveoutPercent >= 0)
      {
        error = ::cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            plan.carveoutPercent);
        if(error != cudaSuccess)
          return error;
      }
      error = launch_legacy_cuda(
          kernel, grid, block, stream, plan.dynamicSharedBytes,
          plan.scope == ScopeKind::Grid, arguments,
          std::index_sequence_for<Args...>{});
      if(plan.carveoutPercent >= 0)
      {
        const cudaError_t restore = ::cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            static_cast<int>(cudaSharedmemCarveoutDefault));
        if(error == cudaSuccess)
          error = restore;
      }
      return error;
#endif
    }
  } // namespace detail

  /**
   * Prepare cached kernel/occupancy data for repeated plan-aware launches.
   *
   * This validates the plan against the current device and kernel. It is the
   * preferred path when the same kernel and plan are launched repeatedly.
   * Passing an explicit stream to launch_prepared() is required; the removed
   * default-stream overload was ambiguous with a literal 0 first kernel
   * argument.
   */
  template<class Kernel>
  inline cudaError_t prepare_launch(
      Kernel kernel, const LaunchPlan& plan, PreparedLaunch& out)
  {
    int currentDevice = -1;
    cudaError_t error = ::cudaGetDevice(&currentDevice);
    if(error != cudaSuccess)
      return error;

    DeviceProperties device;
    error = query_device_properties(currentDevice, device);
    if(error != cudaSuccess)
      return error;
    if(!device_identity_matches(plan.device, device.identity))
      return cudaErrorInvalidDevice;

    KernelProperties kernelProperties;
    OccupancyInfo occupancy;
    bool hasOccupancy = false;
    error = detail::query_launch_data(
        kernel, plan, device, kernelProperties, occupancy, hasOccupancy);
    if(error != cudaSuccess)
      return error;

    const PlanValidationResult validation = validate_launch_plan(
        plan, device, kernelProperties,
        hasOccupancy ? &occupancy : nullptr);
    if(!validation.valid)
      return cudaErrorInvalidConfiguration;

    PreparedLaunch prepared;
    prepared.kernel = reinterpret_cast<const void*>(kernel);
    prepared.plan = plan;
    prepared.kernelProperties = kernelProperties;
    prepared.occupancy = occupancy;
    prepared.hasOccupancy = hasOccupancy;
    prepared.valid = true;
    out = prepared;
    return cudaSuccess;
  }

  /**
   * Launch using a PreparedLaunch.
   *
   * The kernel pointer must match the kernel from prepare_launch(). The
   * current device must still match the plan, and the plan is revalidated
   * against the cached kernel/occupancy data.
   */
  template<class Kernel, class... Args>
  inline cudaError_t launch_prepared(
      Kernel kernel,
      const PreparedLaunch& prepared,
      cudaStream_t stream,
      Args&&... args)
  {
    if(!prepared.valid ||
       prepared.kernel != reinterpret_cast<const void*>(kernel))
      return cudaErrorInvalidValue;

    int currentDevice = -1;
    cudaError_t error = ::cudaGetDevice(&currentDevice);
    if(error != cudaSuccess)
      return error;

    DeviceProperties device;
    error = query_device_properties(currentDevice, device);
    if(error != cudaSuccess)
      return error;
    if(!device_identity_matches(prepared.plan.device, device.identity))
      return cudaErrorInvalidDevice;

    const PlanValidationResult validation = validate_launch_plan(
        prepared.plan, device, prepared.kernelProperties,
        prepared.hasOccupancy ? &prepared.occupancy : nullptr);
    if(!validation.valid)
      return cudaErrorInvalidConfiguration;

    error = detail::apply_max_dynamic_shared(
        prepared.plan, reinterpret_cast<const void*>(kernel));
    if(error != cudaSuccess)
      return error;
    return detail::launch_cuda_plan(
        kernel, prepared.plan, stream, std::forward<Args>(args)...);
  }

  /**
   * Launch a kernel from a validated, device-specific launch plan.
   *
   * The function queries the current device and kernel properties, validates
   * the plan (including cooperative occupancy for Grid scope), applies the
   * required max-dynamic-shared opt-in, applies carveout as a per-launch
   * attribute where supported, and propagates every runtime error.
   *
   * @param kernel Kernel function to launch.
   * @param plan Validated plan whose target device must match the current
   *             device.
   * @param stream Destination CUDA stream.
   * @param args Kernel arguments.
   */
  template<class Kernel, class... Args>
  inline cudaError_t launch_with_plan(
      Kernel kernel,
      const LaunchPlan& plan,
      cudaStream_t stream,
      Args&&... args)
  {
    int currentDevice = -1;
    cudaError_t error = ::cudaGetDevice(&currentDevice);
    if(error != cudaSuccess)
      return error;

    DeviceProperties device;
    error = query_device_properties(currentDevice, device);
    if(error != cudaSuccess)
      return error;

    if(!device_identity_matches(plan.device, device.identity))
      return cudaErrorInvalidDevice;

    KernelProperties kernelProperties;
    OccupancyInfo occupancy;
    bool hasOccupancy = false;
    error = detail::query_launch_data(
        kernel, plan, device, kernelProperties, occupancy, hasOccupancy);
    if(error != cudaSuccess)
      return error;

    const PlanValidationResult validation = validate_launch_plan(
        plan, device, kernelProperties,
        hasOccupancy ? &occupancy : nullptr);
    if(!validation.valid)
      return cudaErrorInvalidConfiguration;

    error = detail::apply_max_dynamic_shared(
        plan, reinterpret_cast<const void*>(kernel));
    if(error != cudaSuccess)
      return error;
    return detail::launch_cuda_plan(
        kernel, plan, stream, std::forward<Args>(args)...);
  }
#endif
} // namespace cu_launch
