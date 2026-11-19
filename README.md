# polygnition

`polygnition` is a small, header-only C++23 library for dense polynomials that
need to disappear into the generated code.

```cpp
#include <polygnition/poly.hpp>

constexpr auto p = polygnition::polynomial::polynomial_t{2, -3, 1};
static_assert(p(2) == 3);
```

Coefficients are stored in mathematical order: `c_n, c_{n-1}, ..., c_0`.

## Add it to a CMake project

```cmake
add_subdirectory(polygnition)
target_link_libraries(app PRIVATE polygnition::polygnition)
```

No runtime library is produced; the target is an interface target exporting the
`include/` directory and C++23 requirement.

## Test and benchmark

```sh
cmake -S . -B build -G Ninja -DENABLE_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## License

MIT. See [LICENSE](LICENSE).
