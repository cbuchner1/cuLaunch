// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

#if !defined(CU_LAUNCH_HOST_ONLY)
#include <cuda_runtime.h>
#endif

namespace cu_launch
{
  /**
   * Stable identity of a CUDA device.
   *
   * ordinal is the process-visible CUDA device ordinal. UUID and architecture
   * are filled by query_device_properties() and are used to reject plans that
   * target a different physical device.
   */
  struct DeviceIdentity
  {
    int ordinal = -1;
    int major = 0;
    int minor = 0;
    std::array<unsigned char, 16> uuid{};
  };

  /** Host-side cache of the launch-relevant properties of one device. */
  struct DeviceProperties
  {
    DeviceIdentity identity;
    std::string name;
    unsigned int multiProcessorCount = 0;
    std::size_t sharedMemPerBlock = 0;
    std::size_t sharedMemPerBlockOptin = 0;
    std::size_t sharedMemPerMultiprocessor = 0;
    unsigned int regsPerMultiprocessor = 0;
    unsigned int maxThreadsPerMultiProcessor = 0;
    unsigned int maxBlocksPerMultiProcessor = 0;
    unsigned int maxThreadsPerBlock = 0;
    unsigned int warpSize = 32;
    bool supportsCooperativeLaunch = false;
  };

  /** Kernel-side limits used by planning and validation. */
  struct KernelProperties
  {
    unsigned int maxThreadsPerBlock = 0;
    unsigned int numRegs = 0;
    std::size_t staticSharedBytes = 0;
    std::size_t maxDynamicSharedBytes =
        std::numeric_limits<std::size_t>::max();
  };

  /** Result of a device occupancy query for one kernel launch shape. */
  struct OccupancyInfo
  {
    unsigned int activeBlocksPerSM = 0;
    unsigned long long maxActiveGridBlocks = 0;
  };

  /**
   * Match a plan's target identity against the currently executing device.
   *
   * An ordinal is always authoritative when present. UUIDs and architecture
   * are checked when the plan supplied them; a plan with only an ordinal
   * remains usable. A plan with no target device is invalid.
   */
  inline bool device_identity_matches(const DeviceIdentity& target,
                                      const DeviceIdentity& current) noexcept
  {
    if(target.ordinal < 0 || target.ordinal != current.ordinal)
      return false;

    bool targetUuidSet = false;
    bool currentUuidSet = false;
    for(std::size_t i = 0; i < target.uuid.size(); ++i)
    {
      targetUuidSet = targetUuidSet || target.uuid[i] != 0;
      currentUuidSet = currentUuidSet || current.uuid[i] != 0;
    }
    if(targetUuidSet)
    {
      if(!currentUuidSet || target.uuid != current.uuid)
        return false;
    }

    if((target.major != 0 || target.minor != 0) &&
       (target.major != current.major || target.minor != current.minor))
      return false;

    return true;
  }

#if !defined(CU_LAUNCH_HOST_ONLY)
  namespace detail
  {
    struct DevicePropertiesCacheEntry
    {
      std::mutex mutex;
      bool initialized = false;
      cudaError_t error = cudaSuccess;
      DeviceProperties properties;
    };

    inline cudaError_t query_device_properties_uncached(
        int device, DeviceProperties& out)
    {
      if(device < 0)
        return cudaErrorInvalidDevice;

      cudaDeviceProp prop{};
      cudaError_t error = ::cudaGetDeviceProperties(&prop, device);
      if(error != cudaSuccess)
        return error;

      int cooperative = 0;
      error = ::cudaDeviceGetAttribute(
          &cooperative, cudaDevAttrCooperativeLaunch, device);
      if(error != cudaSuccess)
        return error;

      DeviceProperties result;
      result.identity.ordinal = device;
      result.identity.major = prop.major;
      result.identity.minor = prop.minor;
      for(std::size_t i = 0; i < result.identity.uuid.size(); ++i)
        result.identity.uuid[i] =
            static_cast<unsigned char>(prop.uuid.bytes[i]);
      result.name = prop.name;
      result.multiProcessorCount =
          static_cast<unsigned int>(prop.multiProcessorCount);
      result.sharedMemPerBlock =
          static_cast<std::size_t>(prop.sharedMemPerBlock);
      result.sharedMemPerBlockOptin =
          static_cast<std::size_t>(prop.sharedMemPerBlockOptin);
      result.sharedMemPerMultiprocessor =
          static_cast<std::size_t>(prop.sharedMemPerMultiprocessor);
      result.regsPerMultiprocessor =
          static_cast<unsigned int>(prop.regsPerMultiprocessor);
      result.maxThreadsPerMultiProcessor =
          static_cast<unsigned int>(prop.maxThreadsPerMultiProcessor);
      result.maxBlocksPerMultiProcessor =
          static_cast<unsigned int>(prop.maxBlocksPerMultiProcessor);
      result.maxThreadsPerBlock =
          static_cast<unsigned int>(prop.maxThreadsPerBlock);
      result.warpSize = static_cast<unsigned int>(prop.warpSize);
      result.supportsCooperativeLaunch = cooperative != 0;
      out = std::move(result);
      return cudaSuccess;
    }

    inline DevicePropertiesCacheEntry& device_properties_cache_entry(
        int device) noexcept
    {
      static std::array<DevicePropertiesCacheEntry, 256> entries{};
      return entries[static_cast<std::size_t>(device)];
    }
  } // namespace detail

  /**
   * Query and cache launch-relevant properties for one CUDA device.
   *
   * The cache is keyed by device ordinal. Devices beyond the cache capacity
   * are queried directly rather than falling back to device 0.
   */
  inline cudaError_t query_device_properties(int device,
                                             DeviceProperties& out)
  {
    if(device < 0)
      return cudaErrorInvalidDevice;
    if(device < 256)
    {
      auto& entry = detail::device_properties_cache_entry(device);
      std::lock_guard<std::mutex> lock(entry.mutex);
      if(!entry.initialized)
      {
        entry.error = detail::query_device_properties_uncached(
            device, entry.properties);
        entry.initialized = true;
      }
      if(entry.error != cudaSuccess)
        return entry.error;
      out = entry.properties;
      return cudaSuccess;
    }
    return detail::query_device_properties_uncached(device, out);
  }

  /** Query the properties of the currently selected CUDA device. */
  inline cudaError_t query_current_device_properties(DeviceProperties& out)
  {
    int device = 0;
    cudaError_t error = ::cudaGetDevice(&device);
    if(error != cudaSuccess)
      return error;
    return query_device_properties(device, out);
  }

  /** Query function limits for the currently loaded kernel on this device. */
  template<class Kernel>
  inline cudaError_t query_kernel_properties(Kernel kernel,
                                             KernelProperties& out)
  {
    cudaFuncAttributes attributes{};
    cudaError_t error = ::cudaFuncGetAttributes(
        &attributes, reinterpret_cast<const void*>(kernel));
    if(error != cudaSuccess)
      return error;

    KernelProperties result;
    result.maxThreadsPerBlock =
        static_cast<unsigned int>(attributes.maxThreadsPerBlock);
    result.numRegs = static_cast<unsigned int>(attributes.numRegs);
    result.staticSharedBytes =
        static_cast<std::size_t>(attributes.sharedSizeBytes);
    result.maxDynamicSharedBytes =
        static_cast<std::size_t>(attributes.maxDynamicSharedSizeBytes);
    out = result;
    return cudaSuccess;
  }

  /** Query active-block occupancy for a kernel/block/shared-memory shape. */
  template<class Kernel>
  inline cudaError_t query_occupancy(Kernel kernel,
                                     unsigned int blockThreads,
                                     std::size_t dynamicSharedBytes,
                                     const DeviceProperties& device,
                                     OccupancyInfo& out)
  {
    if(blockThreads == 0)
      return cudaErrorInvalidConfiguration;
    int activeBlocks = 0;
    cudaError_t error =
        ::cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &activeBlocks, reinterpret_cast<const void*>(kernel),
            static_cast<int>(blockThreads), dynamicSharedBytes);
    if(error != cudaSuccess)
      return error;
    OccupancyInfo result;
    result.activeBlocksPerSM =
        activeBlocks > 0 ? static_cast<unsigned int>(activeBlocks) : 0u;
    result.maxActiveGridBlocks =
        static_cast<unsigned long long>(result.activeBlocksPerSM) *
        static_cast<unsigned long long>(device.multiProcessorCount);
    out = result;
    return cudaSuccess;
  }
#endif
} // namespace cu_launch
