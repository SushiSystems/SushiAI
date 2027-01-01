# Install SushiAI

You need Git, Python 3.11 or newer and CMake 3.29 or newer. You don't need a SYCL compiler or any of the other Sushi libraries beforehand. Setup downloads them.

## Standalone

```bash
git clone https://github.com/SushiSystems/SushiAI.git
cd SushiAI
pip install -e ./cli
sa setup
sa build
sa test
```

`pip` installs `sa`, the command you'll use for everything here, along with `sushicore` from PyPI
at the version `cli/pyproject.toml` pins.

`sa setup` is the big step. It downloads SushiSYCL, the SYCL compiler a build uses unless you choose
another with `sa toolchain`, and the libraries SushiAI is built on (SushiRuntime, SushiBLAS, SushiLog
and SushiProfiler), at the versions pinned in `cli/sushistack.deps.toml`. To see what it found on your machine, run `sa config`.

Working on SushiRuntime or SushiBLAS at the same time? Keep your checkout next to this one, or
point `SUSHIRUNTIME_DIR` or `SUSHIBLAS_DIR` at it, and SushiAI builds against yours.

## With SushiHub

If you already use SushiHub, let it do the cloning. `hub install` downloads the compiler and
libraries once for every module in your workspace.

```bash
hub add sushiai            # clone it into the workspace
hub install-cli sushiai    # put sa on the path
hub link sushiai <path>    # adopt a checkout you already have, instead of hub add
```

A checkout you made by hand links as it is. `hub link` doesn't change anything in it.
