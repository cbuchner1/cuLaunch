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

cuLaunch is the small neutral layer for those decisions. Jacusi keeps its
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
- Jacusi and cuSTL adapters, including cuSTL's `thread_scope` and plan-aware
  launch entry points.

JSON tuning profiles, runtime autotune, compound-pipeline policy, and the
remaining solver migration phases are deferred to a follow-up goal.

## Requirements

- CMake 3.20 or newer
- C++20
- CUDA 12.9 or newer for device builds
- CUDA-capable device for device tests

Host-only builds need no CUDA Toolkit and exercise the pure planning layer.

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
Jacusi and cuSTL.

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
