# `polygnition`
A fast `constexpr` oriented dense polynomial library.

# Build
Use CMake with Ninja.

# Test
`-DENABLE_TESTING=ON` will build tests.
Run them with ctest at build dir.

# Bundle
Create agent bundle with `git bundle create polygnition-agent.bundle refs/heads/dev`.

# Verification
No change is complete without:
```shell
cmake -S . -B build -G Ninja -DENABLE_TESTING=ON && ninja -C build && ctest --test-dir build
```
