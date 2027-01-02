// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cstdint>

namespace cu_launch
{
  /**
   * Neutral execution-scope kinds shared by cuDense and cuSTL.
   *
   * The numeric values are intentionally stable: future profile and plan
   * serialization may use them. The semantics match cuDense's MatrixScope and
   * cuSTL's host-side scope tags.
   */
  enum class ScopeKind : std::uint8_t
  {
    Thread = 0,
    Tile = 1,
    Block = 2,
    Grid = 3,
    Unspecified = 4
  };

  /** Return a stable lowercase name for diagnostics and profiles. */
  constexpr const char* to_string(ScopeKind kind) noexcept
  {
    switch(kind)
    {
      case ScopeKind::Thread:
        return "thread";
      case ScopeKind::Tile:
        return "tile";
      case ScopeKind::Block:
        return "block";
      case ScopeKind::Grid:
        return "grid";
      case ScopeKind::Unspecified:
        return "unspecified";
    }
    return "unknown";
  }

  /**
   * Host-side result of mapping a launch scope to per-block groups.
   *
   * Grid scope has no per-block shared scratch; its groupsPerBlock value is
   * zero. For Block scope the whole block is one group. For Tile scope the
   * block must be exactly divisible by tileSize. Unspecified carries no team
   * size semantics and uses one marker group.
   */
  struct ScopeMapping
  {
    ScopeKind scope = ScopeKind::Block;
    unsigned int tileSize = 1;
    unsigned int blockThreads = 0;
    unsigned int groupsPerBlock = 0;
    bool valid = false;
  };

  /** Whether this scope can use per-block shared scratch in the current model. */
  constexpr bool scope_supports_shared_scratch(ScopeKind kind) noexcept
  {
    return kind == ScopeKind::Thread || kind == ScopeKind::Tile ||
           kind == ScopeKind::Block;
  }

  /**
   * Compute the host-side group mapping for a launch shape.
   *
   * This is the single source of truth for both host planners and device-side
   * helpers. A zero blockThreads or an invalid Tile shape yields valid=false
   * and groupsPerBlock=0.
   */
  constexpr ScopeMapping make_scope_mapping(ScopeKind kind,
                                            unsigned int blockThreads,
                                            unsigned int tileSize = 1) noexcept
  {
    ScopeMapping result;
    result.scope = kind;
    result.tileSize = tileSize;
    result.blockThreads = blockThreads;

    if(blockThreads == 0)
      return result;

    if(kind == ScopeKind::Grid)
    {
      result.groupsPerBlock = 0;
      result.valid = true;
      return result;
    }

    if(kind == ScopeKind::Block)
    {
      result.groupsPerBlock = 1;
      result.valid = true;
      return result;
    }

    if(kind == ScopeKind::Unspecified)
    {
      result.groupsPerBlock = 1;
      result.valid = true;
      return result;
    }

    if(kind == ScopeKind::Thread)
    {
      result.groupsPerBlock = blockThreads;
      result.valid = true;
      return result;
    }

    if(tileSize == 0 || blockThreads % tileSize != 0)
      return result;

    result.groupsPerBlock = blockThreads / tileSize;
    result.valid = true;
    return result;
  }

#if defined(__CUDACC__)
  namespace detail
  {
    __device__ inline unsigned int current_linear_thread_id() noexcept
    {
#if defined(__CUDA_ARCH__)
      return (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x +
             threadIdx.x;
#else
      return 0;
#endif
    }

    __device__ inline unsigned int current_block_thread_count() noexcept
    {
#if defined(__CUDA_ARCH__)
      return blockDim.x * blockDim.y * blockDim.z;
#else
      return 0;
#endif
    }
  } // namespace detail

  /** Device-side linear thread id within the current block. */
  __device__ inline unsigned int current_linear_thread_id() noexcept
  {
    return detail::current_linear_thread_id();
  }

  /** Device-side number of threads in the current block. */
  __device__ inline unsigned int current_block_thread_count() noexcept
  {
    return detail::current_block_thread_count();
  }

  /**
   * Device-side group index for a compile-time scope kind.
   *
   * The formulas are identical to make_scope_mapping(). Grid scope has no
   * per-block group and returns zero.
   */
  template<ScopeKind Scope>
  __device__ inline unsigned int current_group_index(
      unsigned int tileSize = 1) noexcept
  {
    const unsigned int linear = current_linear_thread_id();
    if constexpr(Scope == ScopeKind::Thread)
      return linear;
    else if constexpr(Scope == ScopeKind::Tile)
      return tileSize == 0 ? 0 : linear / tileSize;
    else
      return 0;
  }

  /** Device-side number of groups in the current block for a scope. */
  template<ScopeKind Scope>
  __device__ inline unsigned int current_group_count(
      unsigned int tileSize = 1) noexcept
  {
    const unsigned int blockThreads = current_block_thread_count();
    if constexpr(Scope == ScopeKind::Thread)
      return blockThreads;
    else if constexpr(Scope == ScopeKind::Tile)
      return tileSize == 0 ? 0 : blockThreads / tileSize;
    else if constexpr(Scope == ScopeKind::Block)
      return 1;
    else
      return 0;
  }

  /** Device-side group index and count for a compile-time scope. */
  struct GroupCoordinates
  {
    unsigned int index = 0;
    unsigned int count = 0;
  };

  template<ScopeKind Scope>
  __device__ inline GroupCoordinates current_group(
      unsigned int tileSize = 1) noexcept
  {
    return GroupCoordinates{
        current_group_index<Scope>(tileSize),
        current_group_count<Scope>(tileSize)};
  }
#endif
} // namespace cu_launch
