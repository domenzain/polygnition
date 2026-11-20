# Compiler compatibility

The release sweep on 20 November 2026 used the normal CMake build and all 44
CTest cases, including generated-code checks. Each range includes every public
point release between its endpoints. Linux ran on an AMD Ryzen 7 6800U and
macOS on an Intel Core i7-8850H. [GCC releases](https://gcc.gnu.org/releases.html) ·
[LLVM 23.1.6](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.6)

| Host | Compiler | Result |
| --- | --- | --- |
| Linux | GCC 14.1–14.4, 15.1–15.3, 16.1–16.2 | 44/44 on each |
| Linux | LLVM Clang 18.1.0–18.1.8, 19.1.0–19.1.7, 20.1.0–20.1.8 | 44/44 on each |
| Linux | LLVM Clang 21.1.0–21.1.8, 22.1.0–22.1.8, 23.1.0–23.1.6 | 44/44 on each |
| Linux | LLVM Clang 17.0.1–17.0.6 | Public header fails to compile on each |
| Linux | GCC 15.0.1 experimental | 44/44 |
| macOS 15.8.3 | Apple Clang 17.0.0 (1700.6.4.2), GCC 15.2.0 and 16.2.0, LLVM Clang 22.1.6, 23.1.6 and 24.0.0git | 44/44 on each |

The Linux Clang suites used libstdc++ 15. The macOS Clang suites used libc++
and the macOS 26.2 SDK.

Upstream Clang 17 rejects two public C++ features independently. The explicit
object parameter on `operator()` supplies the actual derived polynomial or
Taylor type to dispatch. `literal<0.25>()` uses a floating-point template
argument to carry its coefficient. Both language probes failed without any
standard headers. The Apple result uses Xcode 26.3, the last Xcode supported
on macOS 15.8.3. [Call operator](../include/polygnition/poly.hpp#L209) ·
[Clang language support](https://clang.llvm.org/cxx_status.html) ·
[Xcode system requirements](https://developer.apple.com/xcode/system-requirements/)

To repeat the suite for one compiler, set `CXX` to its executable and use a fresh
build directory.

```sh
cmake -S . -B build-release -G Ninja -DENABLE_TESTING=ON -DCMAKE_CXX_COMPILER="$CXX"
ninja -C build-release
ctest --test-dir build-release --output-on-failure
```

## Zero-initialized Taylor coefficients

GCC 14.1–14.3 and 15.1 hit an internal compiler error in `verify_ctor_sanity`
on this expression. GCC 14.4, 15.2–15.3 and 16.1–16.2 accept it.

```cpp
struct E {};
struct S { int n; };
struct A : S, E {};
struct B : A {};

static_assert(B{}.n == 0);
```

In a value-initialized Taylor series, reading the inherited coefficient array
triggers the same failure. Both `B()` and `B{{{}, {}}}` work in the reduced
case. The library also has to support a caller writing `constexpr dual<double> d{};`.
A private constructor overload on an empty implementation base avoids the
faulty evaluation path throughout the public API. Its default constructor stays trivial. Putting the overload
directly on the public callable interface would cost that type its aggregate
status. GCC's upstream fix makes value-initialization of an aggregate subobject
explicit in the constant evaluator. [Implementation](../include/polygnition/poly.hpp#L193) ·
[Aggregate and layout tests](../tests/test_taylor_series.cpp#L13) ·
[GCC PR 120577 fix](https://github.com/gcc-mirror/gcc/commit/f23b5df56e237df9f66b615ca4babc564d5f75de)

A first-order Taylor value over `double` occupies 16 bytes with 8-byte alignment
on both hosts. The optimized instruction bytes and relocations matched the
previous implementation in all 24 comparisons. The kernels evaluated a runtime
quartic by Horner, applied an affine calibration to a dual passed by value, and
evaluated a quartic and its derivative by graded Dorn. The comparisons used AMD
GCC 14.2, 15.0.1, 15.2 and 16.2, and Intel GCC 15.2 and 16.2, Apple Clang 17,
and LLVM Clang 23.1.6.

## Selecting Motzkin for safe quartics

Clang 18.1.0–18.1.8 silently discard the optimized path when the requirement
uses a local stateless lambda variable as `std::bool_constant<safe()>`. Calling
the same lambda directly succeeds. Constructing the closure inside the
requirement, `std::bool_constant<decltype(safe){}()>`, selects Motzkin for safe
coefficients and retains the fallback for constant-expression overflow. Every
Clang 19.1 release accepts both spellings. On AMD with Clang 18.1.0, the
README’s lens calibration originally compiled to four dependent FMAs. After
the change, its automatic call matches explicit Motzkin in both instructions
and constants. [Safety check](../include/polygnition/detail/selection.hpp#L139) ·
[Selection tests](../tests/test_algorithm_selection.cpp#L279)

## Symbol names and customization lookup

GCC 16 quotes ELF function names in its assembly output. The code-generation
test recognizes the quoted entry, size directive and cold section so it inspects
the same hot instructions on GCC 14 through 16. In GCC 16.2’s ELF output,
16 of the 26 probe bodies ended at a size directive and ten ended at a cold
label. [Assembly reader and fixtures](../tests/check_codegen_contracts.py#L23)

The deleted `tag_invoke()` declaration follows the callable object's definition.
The original single-variable and multivariate calls work in either order on
the release GCCs tested. A separate two-translation-unit check also exercised
an external customization, a hidden friend, a failed requirement and
`noexcept`. Both orders passed on all nine GCC releases and on every supported
upstream Clang point release in the table. These cases did not reproduce the historical lookup failure.
[Customization point](../include/polygnition/util.hpp#L41)
