# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

add_executable(scope_mapping scope_mapping.cpp)
target_link_libraries(scope_mapping PRIVATE cu_launch::cu_launch)
