# Design and implementation

cuLaunch is the neutral launch-policy core described in the combined
launch-policy design. It owns generic launch mechanics; solver traits,
workspace layouts, built-in solver profiles, and algorithm profitability remain
in cuDense and cuSTL.

## Layers

1. **Plan and scratch types** are plain data in namespace `cu_launch`.
2. **Device and kernel queries** are per-device host helpers. The device
   properties cache is keyed by CUDA device ordinal.
3. **Plan validation** checks device identity, scope/shape consistency, block
   limits, scratch metadata, opt-in state, carveout, and cooperative-grid
   occupancy.
4. **The launcher** applies the plan atomically: max-dynamic-shared opt-in,
   per-launch carveout on CUDA releases that support it, cooperative launch
   for Grid scope, and error propagation.

## Scope mapping

`make_scope_mapping()` is the host source of truth:

| Scope | groups per block | group index |
|---|---:|---|
| Thread | block threads | linear thread id |
| Tile | block threads / tile size | linear thread id / tile size |
| Block | 1 | 0 |
| Grid | 0 (no per-block shared scratch) | n/a |
| Unspecified | 1 marker group | n/a |

The device helpers in `scope.hpp` use the same formulas. Tile scope requires
the block thread count to be divisible by the tile size. Unspecified carries no
team-size semantics and is used for legacy coalesced/scope-agnostic launch
paths.

## Scratch planning

`ScratchRequest` declares mode, placement, unaligned bytes per group,
alignment, and whether opt-in is allowed. `plan_scratch()` returns a
`ScratchPlan` with the aligned per-group size, group count, dynamic shared
bytes, fit state, opt-in requirement, granularity, and one of:

- `Disabled`, `Heap`, `ZeroBytes`, `InvalidRequest`, `UnsupportedScope`;
- `FitsDefaultLimit`, `FitsOptInLimit`;
- `ExceedsDeviceLimit`, `ExceedsKernelLimit`, `OptInDisallowed`.

`FitIfAvailable` preserves the solver's heap fallback. `Require` is reported
through the status so callers can fail planning instead of silently launching
without scratch. `ScratchGranularity::PerGroup` is the solver scratch model;
`PerBlock` is one raw per-block dynamic shared region used by legacy shape
plans. The launcher revalidates the plan against the actual kernel and device.

## Launch plan

`LaunchPlan` carries target device identity, scope and tile size, grid/block
shape, group count, scratch metadata, dynamic shared bytes, opt-in flag,
carveout percentage, batch hints, occupancy, and plan version.

Legacy cuDense launch plans remain valid for existing launch helpers. The
adapter in `cu_dense/backend/cu_launch_adapter.hpp` converts them to neutral
plans and preserves their dynamic shared request and shape. cuSTL's
`launch_with_plan` consumes neutral plans and validates the selected host scope.

## Launcher safety

`launch_with_plan()`:

1. queries the current device and compares it with the plan identity;
2. queries kernel limits and, for Grid scope, cooperative occupancy;
3. validates the plan;
4. sets `cudaFuncAttributeMaxDynamicSharedMemorySize` when the plan requires
   opt-in;
5. applies carveout through `cudaLaunchAttributePreferredSharedMemoryCarveout`
   on CUDA 12.9+ (function-attribute fallback otherwise);
6. launches ordinary or cooperative kernels and propagates every runtime
   error.

The stream argument is explicit; cuLaunch intentionally has no default-stream
overload because `launch_with_plan(kernel, plan, 0, ...)` would be ambiguous
with a literal `0` first kernel argument. `prepare_launch()` caches kernel
properties and cooperative occupancy for repeated launches with the same plan;
`launch_prepared()` still validates device identity and the plan on each call.

## Adapters

- **cuDense** keeps its existing `LaunchPlan`, `BlockSolverPolicy`, and
  `BatchLaunchPolicy`. It adds neutral-plan conversion, scope mapping, and
  plan-aware launch helpers without changing existing launch behavior.
- **cuSTL** adds `execution::thread_scope` and plan-aware launch helpers in
  `<cu_stl/cooperative>`. `coalesced_scope` remains distinct and is not accepted
  as a neutral Thread-scope alias.

## Deferred work

- JSON profile schema `cu.launch-policy.v1` (with a
  `cu_dense.launch-policy.v1` compatibility alias), parser, matching, and
  built-in profile registry;
- opt-in runtime autotune and profile export;
- solver/benchmark policy migration and full scratch-setter integration;
- compound-pipeline policy and mixed cuSTL/cuDense benchmark cases.
