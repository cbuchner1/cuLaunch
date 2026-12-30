# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

find_package(Threads REQUIRED)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.zip
  URL_HASH SHA256=63b9c77751a5b8f492486005f67533fdc58682b67476fcb91650be5958d5195a
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

function(cu_launch_add_test target)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE
    cu_launch::cu_launch
    GTest::gtest_main
    Threads::Threads)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES
    RUN_SERIAL TRUE
    LABELS "unit")
endfunction()

cu_launch_add_test(test_launch_plan test_launch_plan.cpp)

if(NOT CU_LAUNCH_HOST_ONLY)
  cu_launch_add_test(test_launch test_launch.cu)
endif()
