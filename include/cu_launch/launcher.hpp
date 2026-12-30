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
  } // namespace detail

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
    error = query_kernel_properties(kernel, kernelProperties);
    if(error != cudaSuccess)
      return error;

    OccupancyInfo occupancy;
    const OccupancyInfo* occupancyPtr = nullptr;
    if(plan.scope == ScopeKind::Grid)
    {
      error = query_occupancy(
          kernel, block_thread_count(plan.block),
          plan.dynamicSharedBytes, device, occupancy);
      if(error != cudaSuccess)
        return error;
      occupancyPtr = &occupancy;
    }

    const PlanValidationResult validation =
        validate_launch_plan(plan, device, kernelProperties, occupancyPtr);
    if(!validation.valid)
      return cudaErrorInvalidConfiguration;

    error = detail::apply_max_dynamic_shared(
        plan, reinterpret_cast<const void*>(kernel));
    if(error != cudaSuccess)
      return error;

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
    return detail::launch_ex_cuda(
        kernel, config, arguments, std::index_sequence_for<Args...>{});
#else
    // Fallback for CUDA releases without per-launch carveout attributes.
    // Function attributes are device-scoped; restore the default immediately
    // after the launch call so no stale preference is left on the kernel.
    if(plan.carveoutPercent >= 0)
    {
      error = ::cudaFuncSetAttribute(
          reinterpret_cast<const void*>(kernel),
          cudaFuncAttributePreferredSharedMemoryCarveout,
          plan.carveoutPercent);
      if(error != cudaSuccess)
        return error;
    }
    error = detail::launch_legacy_cuda(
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

  /** Launch on the default stream from a plan. */
  template<class Kernel, class... Args>
  inline cudaError_t launch_with_plan(
      Kernel kernel, const LaunchPlan& plan, Args&&... args)
  {
    return launch_with_plan(kernel, plan, static_cast<cudaStream_t>(0),
                            std::forward<Args>(args)...);
  }
#endif
} // namespace cu_launch
