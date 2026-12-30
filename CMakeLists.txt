# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.20)

option(CU_LAUNCH_HOST_ONLY
  "Build cuLaunch for host-only planning without CUDA" OFF)
option(CU_LAUNCH_ENABLE_CPU_SANITIZERS
  "Build host-only C++ targets with AddressSanitizer and UndefinedBehaviorSanitizer"
  OFF)

if(CU_LAUNCH_HOST_ONLY)
  project(cuLaunch VERSION 0.2.0 LANGUAGES CXX)
else()
  project(cuLaunch VERSION 0.2.0 LANGUAGES CXX CUDA)
endif()

if(CU_LAUNCH_ENABLE_CPU_SANITIZERS)
  if(NOT CU_LAUNCH_HOST_ONLY)
    message(FATAL_ERROR
      "CU_LAUNCH_ENABLE_CPU_SANITIZERS requires a host-only build; set CU_LAUNCH_HOST_ONLY=ON.")
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "CU_LAUNCH_ENABLE_CPU_SANITIZERS requires GCC or Clang.")
  endif()
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer
                      -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
  message(STATUS
    "cuLaunch: CPU sanitizers enabled (AddressSanitizer + UndefinedBehaviorSanitizer)")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(NOT CU_LAUNCH_HOST_ONLY)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING
      "CUDA architectures for cuLaunch")
  endif()
  find_package(CUDAToolkit REQUIRED)
endif()

add_library(cu_launch INTERFACE)
add_library(cu_launch::cu_launch ALIAS cu_launch)

target_include_directories(cu_launch INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(cu_launch INTERFACE cxx_std_20)

if(CU_LAUNCH_HOST_ONLY)
  target_compile_definitions(cu_launch INTERFACE CU_LAUNCH_HOST_ONLY=1)
else()
  target_compile_features(cu_launch INTERFACE cuda_std_20)
  target_link_libraries(cu_launch INTERFACE CUDA::cudart)
endif()

install(TARGETS cu_launch EXPORT cu_launchTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/cu_launch)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/cu_launchConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cu_launchConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/cu_launchConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cu_launch)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/cu_launchConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/cu_launchConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cu_launch)

install(EXPORT cu_launchTargets
  FILE cu_launchTargets.cmake
  NAMESPACE cu_launch::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cu_launch)

export(EXPORT cu_launchTargets
  FILE ${CMAKE_CURRENT_BINARY_DIR}/cu_launchTargets.cmake
  NAMESPACE cu_launch::)

include(CTest)
option(CU_LAUNCH_BUILD_TESTS "Build cuLaunch tests" ${BUILD_TESTING})
option(CU_LAUNCH_BUILD_EXAMPLES "Build cuLaunch examples" ON)

if(CU_LAUNCH_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(tests)
endif()

if(CU_LAUNCH_BUILD_EXAMPLES AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(examples)
endif()
