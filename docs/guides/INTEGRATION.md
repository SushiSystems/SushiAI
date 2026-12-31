# Integrating SushiAI

How to consume SushiAI from another project today, at AI-1.

---

## 1. The fact that shapes everything

**SushiAI submits no SYCL work of its own, yet every consumer needs a SYCL compiler.** The library has a
graph IR, the differentiation transform, layers, losses, optimizers, a `Dataset` seam and a
`Trainer`, and all compute is drawn from `SushiBLAS::sushiblas`, which SushiAI links `PUBLIC`.

So the SYCL requirement a consumer inherits is transitive. SushiBLAS's public headers include
the SYCL headers, and its target links the SYCL library, so you need the SYCL toolchain's compiler even
if you only call `SushiAI::version_string()`. Neither adds `-fsycl` to your compile or your link, since the
kernels are linked into the shared libraries of SushiBLAS and SushiAI; only the CMake package of Intel
oneAPI adds it to every unit. See SushiBLAS's
[integration guide §1](https://github.com/SushiSystems/SushiBLAS/blob/main/docs/guides/INTEGRATION.md#1-where-the-kernels-are-compiled).

One consequence worth planning around: `modules/layers/umbrella/include/SushiAI/SushiAI.hpp` pulls in
both lanes. The **host lane** (`dtype/dtype.hpp`, `ops/ops.hpp`,
`shape/shape.hpp`, `failure/check.hpp`, `failure/status.hpp`, `failure/result.hpp`,
`graph/ir.hpp`, `graph/builder.hpp`, `graph/memory_plan.hpp`,
`graph/fusion.hpp`, `graph/precision.hpp`, `graph/cast_insertion.hpp`,
`autograd/`, `nn/module.hpp`, `nn/layers.hpp`, `nn/loss.hpp`) reaches no SushiBLAS *engine*
and no SYCL (only sibling *vocabulary* headers: the dtype/layout enums, the
message formatter, `SushiRuntime::span` and `OpID`), so a translation unit
that only builds or inspects a graph can include those headers directly and
stay off the device compiler. Everything else, `allocation/allocation.hpp` and
`seam/seam.hpp` included, is the device lane. See
[ARCHITECTURE.md §3](../architecture/ARCHITECTURE.md#3-the-library-target).

---

## 2. Consuming the package

### From an installed prefix

```bash
# In SushiAI's tree
sa build
cmake --install build/sushisycl-debug --prefix /opt/sushiai

# In your project. CMAKE_PREFIX_PATH names SushiAI's prefix and those of
# SushiBLAS, SushiRuntime, SushiLog and SushiProfiler.
cmake -S . -B build \
    -DCMAKE_PREFIX_PATH="/opt/sushiai;/opt/sushiblas;/opt/sushiruntime;/opt/sushilog;/opt/sushiprofiler" \
    -DCMAKE_CXX_COMPILER=<the same SYCL compiler SushiAI was built with>
```

```cmake
find_package(SushiAI REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE SushiAI::sushiai)
```

`tests/package/` in this repository is a complete, working example of
exactly this.

### From a source checkout

`add_subdirectory(path/to/sushiai)` also works and gives you the same `SushiAI::sushiai` target.
SushiAI does not build its libraries: your configure has to find SushiLog, SushiProfiler,
SushiRuntime and SushiBLAS as packages, through `CMAKE_PREFIX_PATH` or each `<Package>_DIR`
([ARCHITECTURE.md §2](../architecture/ARCHITECTURE.md#2-the-sibling-dependency-chain-d3)).

Set `SA_BUILD_TESTS=OFF` before that `add_subdirectory` if you do not want SushiAI's suite
compiled and registered into your own CTest run. It defaults to `ON`.

### Version compatibility

`SameMinorVersion` compatibility while pre-1.0:
`find_package(SushiAI 0.1 REQUIRED)` accepts 0.1.x and rejects 0.2.0.

---

## 3. What you inherit, and what you must supply

Linking `SushiAI::sushiai` gives you:

| Inherited | Why |
|---|---|
| Include directories, the library itself | Obviously. |
| Everything `SushiBLAS::sushiblas` exports `PUBLIC` (its include paths, the SYCL headers and library, and SushiRuntime's floating-point contract) | SushiAI links SushiBLAS `PUBLIC`: see §1. |

You do **not** inherit SushiAI's own warnings/sanitizer/architecture policy
targets (`-Wall -Wextra -Werror -pedantic` is a rule for this tree, not for
yours); see `cmake/SushiAIBuildPolicy.cmake`
and SushiBLAS's
[packaging page](https://github.com/SushiSystems/SushiBLAS/blob/main/docs/architecture/PACKAGING.md).

You must supply:

- **The same SYCL compiler** every library in the chain was built with.
- **C++17**, the standard SushiAI, SushiBLAS and SushiRuntime are built at. `tests/package/`
  builds its consumer at C++17, and no test builds one at a later standard.
- **`CMAKE_PREFIX_PATH` naming the install prefixes** of SushiAI, SushiBLAS, SushiRuntime,
  SushiLog and SushiProfiler, unless they share one prefix.
- **The shared libraries of those packages on the loader path** at run time.

---

## 4. Checking the binary you actually linked

```cpp
#include <SushiAI/version.hpp>

std::printf("Built against SushiAI headers %s\n", SUSHIAI_VERSION_STRING);
```
Source: not compiled

The SushiAI libraries are static, except `sushiai_device`, the shared library that
holds the kernels. Ship it from the build you linked: `SUSHIAI_VERSION_STRING` states
the version of the headers and cannot tell which `sushiai_device` was loaded.

---

## 5. Troubleshooting

**`find_package(SushiAI)` fails to resolve a dependency.** `CMAKE_PREFIX_PATH` must name every
install prefix of section 2: `SushiAIConfig.cmake` calls `find_dependency` for SushiLog,
SushiRuntime, SushiBLAS and Threads, for SushiProfiler when SushiAI was built with the profiler, and
for JPEG and PNG when it was built with vision.

**A parse error or link error mentioning `sycl`.** Your translation unit (or
the whole target) is being compiled by a non-SYCL compiler; see §1.

**A warning about an ignored return value.** These device-lane entry points
are `[[nodiscard]]` and return a `Status` or a `Result<T>`: `Trainer::make`,
`AdamW::make`, `SGD::make`, `CompiledStep::compile`, `bind_parameters`,
`NN::initialize`, `Trainer::fit`. Test `is_ok()` or `has_value()` before
`value()`; reading the value of a failed `Result` stops the process. Host-lane
calls such as `Train::build_classifier` and `Autograd::differentiate` report a
bad graph through a `Status` or a `Result`.

**Link errors on a BLAS symbol you expected `SushiAI` to provide.** SushiAI
defines no ops of its own: check you're calling `SushiBLAS::sushiblas`'s API
through its operation views, such as `SushiBLAS::BLASOps`. SushiAI's own surface is the graph, the
differentiation transform, and the `nn`/`optim`/`data`/`train` layers built on
top of it.
