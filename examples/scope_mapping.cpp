// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_launch/launch_plan.hpp>
#include <cu_launch/scratch.hpp>

#include <cstdio>

int main()
{
  for(cu_launch::ScopeKind kind :
      {cu_launch::ScopeKind::Thread, cu_launch::ScopeKind::Tile,
       cu_launch::ScopeKind::Block, cu_launch::ScopeKind::Grid})
  {
    const auto mapping = cu_launch::make_scope_mapping(kind, 128, 8);
    std::printf("%-6s valid=%d groups=%u\n", cu_launch::to_string(kind),
                mapping.valid ? 1 : 0, mapping.groupsPerBlock);
  }
  return 0;
}
