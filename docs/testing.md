# Testing

cuLaunch has a host planning test and a CUDA launcher test target.

## Host planning tests

The host-only preset builds `test_launch_plan`, which covers:

- Thread/Tile/Block/Grid group mappings and validation;
- scratch mode, placement, alignment, default-limit, opt-in, kernel-limit,
  device-limit, and unsupported-scope statuses;
- launch-plan validation, device identity/UUID matching, carveout range,
  scratch metadata consistency, block limits, and cooperative-grid occupancy.

```sh
cmake --preset host
cmake --build --preset host
ctest --preset host --output-on-failure
```

## CUDA launcher tests

The clang/nvcc presets build `test_launch`, covering:

- ordinary launches with kernel arguments;
- opt-in dynamic shared memory beyond the default per-block limit;
- per-launch carveout attributes;
- cooperative Grid launches with occupancy validation;
- device mismatch and invalid-plan rejection.

```sh
cmake --preset clang
cmake --build --preset clang
ctest --preset clang --output-on-failure
```

The host-only build does not build CUDA tests.

The `clang` and `nvcc` presets do not pin `CMAKE_CUDA_ARCHITECTURES`. A
top-level configure auto-selects compatible installed GPU architectures
(compute capability 6.0 or newer) when `CMAKE_CUDA_ARCHITECTURES` and
`CUDAARCHS` are unset, falling back to 70 for CUDA 12.x or 75 for CUDA 13.x.
Set `CMAKE_CUDA_ARCHITECTURES` or `CUDAARCHS` explicitly to override. With CUDA
13.x, Clang as the CUDA compiler requires Clang 22+ and CMake 4.5+.

## Sanitizers

Host-only builds can use the `host-sanitize` preset for AddressSanitizer and
UndefinedBehaviorSanitizer coverage. CUDA tests can be run with
`compute-sanitizer` when it is available in the configured CUDA toolkit.

## Consumer tests

The cuDense and cuSTL adapters are exercised in their own repositories:

- cuDense `CuLaunchAdapter` tests convert legacy block/tile plans and launch
  kernels from neutral plans.
- cuSTL `LaunchPlanTest` tests `thread_scope`, plan-aware block launches,
  cooperative Grid plans, and scope-mismatch rejection.
