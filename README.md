# cuLaunch – neutral launch planning and scratch policy for CUDA kernels

<p align="center">
  <img src="images/cuLaunch.png" alt="cuLaunch logo" width="512">
</p>

<p align="center">
  cuLaunch is an independent project and is not affiliated with nVidia or
  sponsored by nVidia.
</p>

<p align="center">
  <a href="https://cbuchner1.github.io/cuLaunch/"><strong>Developer documentation</strong></a>
</p>

## Motivation

CUDA solver libraries and container libraries often need the same launch
decisions: how a matrix scope maps to thread groups, how much dynamic shared
memory is safe, whether opt-in shared memory is required, which carveout hint
to use, and whether a cooperative grid fits on the selected device. Repeating
that machinery in every library makes policies drift and hides why a launch
shape was chosen.

cuLaunch is the small neutral layer for those decisions. cuDense keeps its
solver traits and measurements, cuSTL keeps its execution-policy adapters, and
both consume the same plan, scratch, device-property, and launch helpers.
cuManaged remains the allocator and multi-device model; cuLaunch does not
depend on heap internals.

## Overview

cuLaunch is a header-only C++20 library in namespace `cu_launch`, with CMake
package and target name `cu_launch` / `cu_launch::cu_launch`.

The first implementation phase provides:

- `ScopeKind`, `ScopeMapping`, and host/device group mapping helpers for
  Thread, Tile, Block, Grid, and Unspecified scopes;
- per-device `DeviceProperties` with a device-ordinal cache, kernel limits, and
  occupancy queries;
- `ScratchRequest` and `ScratchPlan` with explicit `Disabled`,
  `FitIfAvailable`, and `Require` modes, per-group/per-block granularity,
  shared placement, alignment, opt-in, and fallback statuses;
- `LaunchPlan` with target device identity, scope/shape, scratch metadata,
  batch hints, occupancy, carveout, and plan version;
- `LaunchRequest` and `make_launch_plan_from_shape` for raw grid/block and
  per-block dynamic shared-memory legacy paths;
- `launch_with_plan` with device validation, max-dynamic-shared opt-in,
  per-launch carveout attributes on CUDA 12.9+, cooperative-grid occupancy
  checks, and error propagation; the stream argument is explicit;
- `PreparedLaunch`/`prepare_launch`/`launch_prepared` for caching kernel
  properties and cooperative occupancy across repeated launches;
- cuDense and cuSTL adapters, including cuSTL's `thread_scope` and plan-aware
  launch entry points.

JSON tuning profiles, runtime autotune, compound-pipeline policy, and the
remaining solver migration phases are deferred to a follow-up goal.

## Requirements

- CMake 3.20 or newer; CMake 4.5 or newer when Clang is used with CUDA 13.x
- C++20
- CUDA 12.9 or newer for device builds
- Clang 20+ when Clang is the CUDA compiler; Clang 22+ with CUDA 13.x
- CUDA compute capability 6.0 or newer for cooperative Grid-scope launches
- CUDA-capable device for device tests

Host-only builds need no CUDA Toolkit and exercise the pure planning layer.

When `CMAKE_CUDA_ARCHITECTURES` and `CUDAARCHS` are unset, a top-level CUDA
build detects the NVIDIA GPUs installed on the build host with `nvidia-smi` and
selects every architecture supported by the CUDA Toolkit
(`nvcc --list-gpu-arch`) from compute capability 6.0 onward. Installed GPUs
that are below 6.0 or unsupported by the toolkit are reported and ignored. If
detection is unavailable, the build is cross-compiling, or no compatible GPU is
found, the portable fallback is 70 for CUDA 12.x and 75 for CUDA 13.x. Explicit
`CMAKE_CUDA_ARCHITECTURES` values (including CMake's `native` value with CMake
3.24+) and `CUDAARCHS` always win. Detection is top-level only; subproject
builds use the parent's architecture setting when present, otherwise the
portable fallback. Detected architectures are normal CMake entries, so both
real and virtual code is generated. The selected list is cached in the build
tree; use a fresh build tree or an explicit list after changing GPUs. Set
`CMAKE_CUDA_ARCHITECTURES` explicitly for reproducible, CI, or cross-compiled
builds.

## Building

```sh
cmake --preset clang
cmake --build --preset clang
ctest --preset clang --output-on-failure
```

Host-only planning build:

```sh
cmake --preset host
cmake --build --preset host
ctest --preset host --output-on-failure
```

The package installs with:

```sh
cmake --install build/clang --prefix /path/to/cu_launch/install
```

Set `CMAKE_PREFIX_PATH` to that prefix when configuring consumers such as
cuDense and cuSTL.

## Quick start

```cpp
#include <cu_launch/cu_launch.hpp>

cu_launch::DeviceProperties device;
cudaGetDevice(&device.identity.ordinal);
cu_launch::query_device_properties(device.identity.ordinal, device);

const auto mapping =
    cu_launch::make_scope_mapping(cu_launch::ScopeKind::Block, 128);
cu_launch::ScratchRequest request;
request.mode = cu_launch::ScratchMode::FitIfAvailable;
request.placement = cu_launch::ScratchPlacement::SharedWork;
request.bytesPerGroup = 4096;
request.allowOptIn = true;

const auto scratch =
    cu_launch::plan_scratch(request, mapping, device);
const auto plan = cu_launch::make_launch_plan(
    device, cu_launch::ScopeKind::Block, 1,
    cu_launch::Dim3{1, 1, 1}, cu_launch::Dim3{128, 1, 1}, scratch,
    50);

// launch_with_plan(kernel, plan, stream, args...) validates the plan,
// applies opt-in/carveout, and launches. An explicit stream is required.
//
// Legacy shape callers can use:
//   cu_launch::LaunchRequest request{...};
//   const auto plan = cu_launch::make_launch_plan_from_shape(device, request);
// and repeated launches can use prepare_launch()/launch_prepared().
```

## Documentation

- [Design and implementation status](docs/design.md)
- [Testing tiers](docs/testing.md)
- [API reference](docs/api/index.md)
- [Launch request helper](docs/api/request.md)

## License

cuLaunch is licensed under the MIT License; see [LICENSE](LICENSE).
