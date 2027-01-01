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
  project(cuLaunch VERSION 0.2.1 LANGUAGES CXX)
else()
  # CMake initializes CMAKE_CUDA_ARCHITECTURES to the compiler default after
  # project() when the caller did not set it. Record whether it was supplied
  # directly (or through CMake's CUDAARCHS environment variable, which CMake
  # applies after project()) so the cuLaunch default can be applied below.
  if(DEFINED CMAKE_CUDA_ARCHITECTURES AND
     NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(_cu_launch_cuda_arch_explicit TRUE)
  elseif(DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    set(_cu_launch_cuda_arch_explicit TRUE)
  else()
    set(_cu_launch_cuda_arch_explicit FALSE)
  endif()

  # Clang's CMake CUDA integration locates clang-linker-wrapper during
  # compiler identification. Check for it early so a missing tool reports an
  # actionable error rather than an internal CMake failure.
  if(CMAKE_CUDA_COMPILER)
    get_filename_component(_cu_launch_cuda_compiler_name
        "${CMAKE_CUDA_COMPILER}" NAME)
    if(_cu_launch_cuda_compiler_name MATCHES "^clang(\\+\\+)?(-[0-9.]+)?$")
      find_program(_CU_LAUNCH_CLANG_LINKER_WRAPPER NAMES clang-linker-wrapper)
      if(NOT _CU_LAUNCH_CLANG_LINKER_WRAPPER)
        message(FATAL_ERROR
            "Clang as CMAKE_CUDA_COMPILER requires clang-linker-wrapper on "
            "PATH (part of the LLVM clang-tools package). Add the LLVM bin "
            "directory to PATH, or use nvcc as CMAKE_CUDA_COMPILER.")
      endif()
    endif()
  endif()

  project(cuLaunch VERSION 0.2.1 LANGUAGES CXX CUDA)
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
  find_package(CUDAToolkit REQUIRED)

  if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 20)
      message(FATAL_ERROR
        "Clang 20 or newer is required for CUDA. Found Clang "
        "${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}.")
    endif()
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 22)
        message(FATAL_ERROR
          "Clang 22 or newer is required with CUDA Toolkit "
          "${CUDAToolkit_VERSION}. Found Clang "
          "${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}. Clang 21 "
          "and older cannot compile the CUDA 13 headers; use nvcc or a newer "
          "Clang.")
      endif()
      if(CMAKE_VERSION VERSION_LESS 4.5)
        message(FATAL_ERROR
          "CMake 4.5 or newer is required when Clang is used with CUDA "
          "Toolkit ${CUDAToolkit_VERSION}. Found CMake ${CMAKE_VERSION}. Older "
          "CMake versions emit a legacy Clang device-link step using "
          "'fatbinary -im', which CUDA 13 no longer supports. Use CMake 4.5.2 "
          "or newer, or use nvcc as CMAKE_CUDA_COMPILER.")
      endif()
    endif()
  endif()

  # When no architecture was requested, try to select every compatible GPU
  # architecture installed on the build host. cuLaunch's cooperative Grid
  # launches require compute capability 6.0 or newer; detection also requires
  # CUDA Toolkit support. If detection fails or no installed GPU is
  # compatible, fall back to the portable default: sm_70 for CUDA 12.x, sm_75
  # for CUDA 13.x. An explicit CMAKE_CUDA_ARCHITECTURES or CUDAARCHS value
  # always wins.
  if(NOT _cu_launch_cuda_arch_explicit)
    set(_cu_launch_detected_cuda_arches)

    if(CMAKE_CROSSCOMPILING)
      message(STATUS
          "cuLaunch: cross-compiling; using the portable CUDA architecture default")
    elseif(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
      set(_cu_launch_nvcc "${CUDAToolkit_NVCC_EXECUTABLE}")
      if(NOT _cu_launch_nvcc AND CUDAToolkit_BIN_DIR)
        find_program(_CU_LAUNCH_NVCC NAMES nvcc
            HINTS "${CUDAToolkit_BIN_DIR}")
        set(_cu_launch_nvcc "${_CU_LAUNCH_NVCC}")
      endif()
      if(NOT _cu_launch_nvcc AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        set(_cu_launch_nvcc "${CMAKE_CUDA_COMPILER}")
      endif()

      set(_cu_launch_supported_arches)
      if(_cu_launch_nvcc AND EXISTS "${_cu_launch_nvcc}")
        execute_process(
            COMMAND "${_cu_launch_nvcc}" --list-gpu-arch
            RESULT_VARIABLE _cu_launch_nvcc_result
            OUTPUT_VARIABLE _cu_launch_nvcc_output
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(_cu_launch_nvcc_result EQUAL 0)
          string(REPLACE "\r" "" _cu_launch_nvcc_output
              "${_cu_launch_nvcc_output}")
          string(REPLACE "\n" ";" _cu_launch_nvcc_lines
              "${_cu_launch_nvcc_output}")
          foreach(_cu_launch_line IN LISTS _cu_launch_nvcc_lines)
            string(STRIP "${_cu_launch_line}" _cu_launch_line)
            if(_cu_launch_line MATCHES "^compute_([0-9]+)$")
              list(APPEND _cu_launch_supported_arches "${CMAKE_MATCH_1}")
            endif()
          endforeach()
        endif()
      endif()

      if(_cu_launch_supported_arches)
        find_program(_CU_LAUNCH_NVIDIA_SMI NAMES nvidia-smi)
        if(_CU_LAUNCH_NVIDIA_SMI)
          execute_process(
              COMMAND "${_CU_LAUNCH_NVIDIA_SMI}"
                  --query-gpu=compute_cap --format=csv,noheader
              RESULT_VARIABLE _cu_launch_smi_result
              OUTPUT_VARIABLE _cu_launch_smi_output
              ERROR_QUIET
              OUTPUT_STRIP_TRAILING_WHITESPACE
              TIMEOUT 5)
          if(_cu_launch_smi_result EQUAL 0)
            string(REPLACE "\r" "" _cu_launch_smi_output
                "${_cu_launch_smi_output}")
            string(REPLACE "\n" ";" _cu_launch_smi_lines
                "${_cu_launch_smi_output}")
            set(_cu_launch_installed_arches)
            foreach(_cu_launch_line IN LISTS _cu_launch_smi_lines)
              string(STRIP "${_cu_launch_line}" _cu_launch_line)
              if(_cu_launch_line MATCHES "^([0-9]+)\\.([0-9]+)$")
                math(EXPR _cu_launch_cc
                    "${CMAKE_MATCH_1} * 10 + ${CMAKE_MATCH_2}")
                list(APPEND _cu_launch_installed_arches "${_cu_launch_cc}")
              endif()
            endforeach()
            list(REMOVE_DUPLICATES _cu_launch_installed_arches)
          endif()
        endif()

        if(_cu_launch_installed_arches)
          set(_cu_launch_excluded_arches)
          foreach(_cu_launch_cc IN LISTS _cu_launch_installed_arches)
            list(FIND _cu_launch_supported_arches
                "${_cu_launch_cc}" _cu_launch_supported_index)
            if(_cu_launch_cc LESS 60 OR
               _cu_launch_supported_index EQUAL -1)
              list(APPEND _cu_launch_excluded_arches "${_cu_launch_cc}")
            else()
              list(APPEND _cu_launch_detected_cuda_arches "${_cu_launch_cc}")
            endif()
          endforeach()
          if(_cu_launch_excluded_arches)
            message(WARNING
                "cuLaunch: installed GPU architecture(s) "
                "${_cu_launch_excluded_arches} cannot be targeted by automatic "
                "selection: compute capability 6.0 or newer is required, and "
                "CUDA Toolkit ${CUDAToolkit_VERSION} must support the "
                "architecture. Ignoring them; set CMAKE_CUDA_ARCHITECTURES "
                "explicitly to override.")
          endif()
          if(_cu_launch_detected_cuda_arches)
            list(SORT _cu_launch_detected_cuda_arches COMPARE NATURAL)
            message(STATUS
                "cuLaunch: detected compatible installed GPU architecture(s): "
                "${_cu_launch_detected_cuda_arches}")
          else()
            message(STATUS
                "cuLaunch: no compatible installed GPU architecture detected; "
                "using the portable CUDA architecture default")
          endif()
        elseif(_CU_LAUNCH_NVIDIA_SMI)
          message(STATUS
              "cuLaunch: nvidia-smi did not report any installed NVIDIA GPUs; "
              "using the portable CUDA architecture default")
        else()
          message(STATUS
              "cuLaunch: nvidia-smi not found; using the portable CUDA "
              "architecture default")
        endif()
      else()
        message(STATUS
            "cuLaunch: could not determine the CUDA Toolkit supported "
            "architectures; using the portable CUDA architecture default")
      endif()
    endif()

    if(_cu_launch_detected_cuda_arches)
      set(CMAKE_CUDA_ARCHITECTURES ${_cu_launch_detected_cuda_arches}
          CACHE STRING "CUDA architectures for cuLaunch" FORCE)
      message(STATUS
          "cuLaunch: selected CMAKE_CUDA_ARCHITECTURES="
          "${CMAKE_CUDA_ARCHITECTURES} from installed GPUs")
    else()
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
        set(_cu_launch_default_cuda_arch 75)
      else()
        set(_cu_launch_default_cuda_arch 70)
      endif()
      set(CMAKE_CUDA_ARCHITECTURES ${_cu_launch_default_cuda_arch}
          CACHE STRING "CUDA architectures for cuLaunch" FORCE)
      message(STATUS
          "cuLaunch: default CMAKE_CUDA_ARCHITECTURES="
          "${CMAKE_CUDA_ARCHITECTURES} (CUDA Toolkit ${CUDAToolkit_VERSION})")
    endif()
  endif()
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
  target_compile_options(cu_launch INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:Clang>>:-Wno-unknown-cuda-version>)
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
