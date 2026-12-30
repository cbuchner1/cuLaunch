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

## Sanitizers

Host-only builds can use the `host-sanitize` preset for AddressSanitizer and
UndefinedBehaviorSanitizer coverage. CUDA tests can be run with
`compute-sanitizer` when it is available in the configured CUDA toolkit.

## Consumer tests

The Jacusi and cuSTL adapters are exercised in their own repositories:

- Jacusi `CuLaunchAdapter` tests convert legacy block/tile plans and launch
  kernels from neutral plans.
- cuSTL `LaunchPlanTest` tests `thread_scope`, plan-aware block launches,
  cooperative Grid plans, and scope-mismatch rejection.
