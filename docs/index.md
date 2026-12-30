# cuLaunch

cuLaunch is a small neutral C++20 header-only library for CUDA launch plans,
scratch admission, scope mapping, device properties, and plan-aware launches.
It is shared by Jacusi and cuSTL but does not depend on either library or on
CUDAManagedHeap.

The first implementation phase covers the plan/scratch/scope contracts and the
plan-aware launcher. JSON profiles, runtime autotune, and compound-pipeline
policy are intentionally deferred.

```{toctree}
:maxdepth: 2
:caption: Guides

design
testing
api/index
```
