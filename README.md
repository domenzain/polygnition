# polygnition

`polygnition` is a small, header-only C++23 library for dense polynomials that
need to disappear into the generated code.

```cpp
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;

constexpr auto p = poly::literal<2.0, -3.0, 0.5, 7.0>(); // 2x³ - 3x² + 0.5x + 7
static_assert(p(2.0) == 12.0);                          // automatic strategy

constexpr auto same_value = poly::evaluate(poly::horner, p, 2.0);
static_assert(same_value == p(2.0));
```

Coefficients are stored in mathematical order: `c_n, c_{n-1}, ..., c_0`.

## Why care this much about polynomial evaluation?

Because in the hot paths below, the polynomial is not a line item. It is the
inner loop.

### 1. Real-time lens models: half a billion evaluations per second

A 3840×2160 stream at 60 Hz contains 497,664,000 pixels per second. If a
wide-angle camera pipeline applies one radial scale polynomial per pixel, the
budget is already about half a billion polynomial evaluations per second before
stereo, 360° seams, supersampling, iterative inverse maps, or multiple streams.

Radial distortion models are naturally polynomial. With `q = x² + y²`, a common
scale has the shape

```text
s(q) = 1 + k1 q + k2 q² + k3 q³ + k4 q⁴
```

`polygnition` lets that become a static degree-4 polynomial. Automatic dispatch
selects the Motzkin path for this exact case when the constexpr Motzkin
precomputation gate says the coefficient shape is numerically safe; otherwise it
falls back to the table's general quartic row.

```cpp
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;

struct normalized_xy {
  double x;
  double y;
};

struct distorted_xy {
  double x;
  double y;
};

[[nodiscard]] constexpr auto distort(normalized_xy const p) -> distorted_xy {
  // s(q) = 1 + k1 q + k2 q² + k3 q³ + k4 q⁴
  // coefficients are high-to-low: k4, k3, k2, k1, 1
  constexpr auto radial_scale = poly::literal<0.001621, -0.009271, 0.026731,
                                              -0.041442, 1.0>();
  auto const q = (p.x * p.x) + (p.y * p.y);
  auto const s = radial_scale(q);
  return {.x = p.x * s, .y = p.y * s};
}
```

### 2. Filter sweeps: complex polynomial ratios on the unit circle

Interactive EQs, loudspeaker crossovers, control loops, modem filters, and DSP
design tools all ask the same question over and over:

```text
H(e^{-jω}) = B(e^{-jω}) / A(e^{-jω})
```

Each sample on the frequency grid needs numerator and denominator polynomial
evaluations at a complex point. A design-space search can multiply that by
thousands of candidate filters; a responsive UI can do it repeatedly while a
user drags a control.

The two quadratics below use Horner. For real polynomials of degree four or
higher at complex arguments, automatic evaluation selects Knuth's recurrence.

```cpp
#include <cmath>
#include <complex>
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;

struct response_t {
  std::complex<double> h;
  double magnitude_db;
};

[[nodiscard]] auto response_at(double const radians_per_sample) -> response_t {
  // freqz-style coefficient order is b0 + b1 z⁻¹ + b2 z⁻².
  // polygnition wants high-to-low powers of u = z⁻¹: b2, b1, b0.
  constexpr auto b = poly::literal<0.206572083826147,
                                   0.413144167652294,
                                   0.206572083826147>();
  constexpr auto a = poly::literal<0.195815712655833,
                                   -0.369527377351241,
                                   1.0>();

  auto const u = std::complex<double>{std::cos(radians_per_sample),
                                      -std::sin(radians_per_sample)};
  auto const h = b(u) / a(u);
  return {.h = h, .magnitude_db = 20.0 * std::log10(std::abs(h))};
}
```

## Evaluation strategies

| Strategy | Use it for |
| --- | --- |
| `poly::horner` | Small degrees, integral rings, custom rings, and the boring reliable baseline. |
| `poly::estrin` | Explicit shorter dependency trees by recursively evaluating coefficient pairs in powers of `x²`. |
| `poly::dorn<K>` | Medium and high-degree floating-point polynomials where extra independent multiply chains expose instruction-level parallelism. |
| `poly::knuth` | Real-coefficient polynomials evaluated at `std::complex<T>` points. |
| `poly::knuth_unit_circle` | Real coefficients at an argument the caller knows has unit modulus. |
| `poly::motzkin` | Degree-4 floating-point polynomials with a non-zero leading coefficient, especially static quartics whose constexpr cancellation estimate is safe or runtime quartics preprocessed once with `poly::preprocess_motzkin`. |
| `poly::compensated` | Error-free-transform Horner for users who want a high-accuracy explicit path while staying constexpr-friendly in C++23. |
| `poly::multivariate_horner` | Polynomials whose coefficients are themselves callable polynomials. |

`polygnition/knuth_eve.hpp` adds a preprocessed Knuth-Eve evaluator for users
who can supply the roots of the odd part of `p(x + shift)`. Raw polynomials are
not automatically transformed into Knuth-Eve form because root selection is a
numerical policy. The preprocessed form supports `evaluate`, `error_bound`, and automatic selection.

```cpp
#include <array>
#include <polygnition/knuth_eve.hpp>

namespace poly = polygnition::polynomial;

constexpr auto p = poly::literal<2.0, 3.0, 4.0, -7.0, -70.0, -29.0>();
constexpr auto odd = poly::knuth_eve_odd_part(p);
static_assert(odd == poly::literal<2.0, 4.0, -70.0>());

constexpr auto pre = poly::preprocess_knuth_eve(p, std::array{5.0, -7.0});
static_assert(pre(0.25) == poly::evaluate(poly::horner, p, 0.25));

constexpr auto eve_error = poly::error_bound(poly::knuth_eve, pre, 1.0);
static_assert(eve_error > 0.0);
```

The codegen contract checks that constexpr-preprocessed Knuth-Eve evaluation
stays straight-line FMA code with no runtime preprocessing. Its error bound is
computed on the preprocessed quadratic-chain representation, so it stays useful
even when the source coefficients are no longer in hand.

## Algebra helpers

`polygnition/arithmetic.hpp` provides dense polynomial arithmetic while keeping
the static storage degree visible in the type. The arithmetic operators share
one coefficient-kernel/materialization path for `static_poly` values, runtime
arrays, and mixed operands; they preserve the computed storage degree until
`poly::trim(p)` is requested for static compile-time coefficients. `operator==` is structural: the
static degree and every stored coefficient are part of the representation and
comparison. Use `poly::same_polynomial(a, b)` when extra stored leading zeros
should be ignored.

Dense polynomials store `[cₙ, …, c₀]`; indexing/ranges use storage order, while
`coeff<D>()` and `coeff(int)` use degree order. `poly::effective_degree(p)`
returns the mathematical degree and reports `-1` for the zero polynomial.
`poly::differentiate(p)` returns the formal derivative. `poly::trim(p)` removes
stored leading zeroes from `static_poly` values; runtime polynomials keep their
stored extent.

`poly::divide(u, f)` performs quotient/remainder long division over
`poly::field_coefficient` domains: coefficient types where approximate-field
division is semantically accepted (floating-point scalars and complex
floating-point scalars by default). A `polynomial_t<T, M>` divisor must actually
have degree `M`; `divide` throws `std::invalid_argument` if the stored leading
coefficient is zero.


## Polynomial constants and Taylor arithmetic

`poly::constant<V>` represents a constant as a static degree-zero polynomial.
For example, `poly::constant<2> * 3` and
`poly::constant<2> + poly::constant<3>` both return polynomial values. Use
`V` itself where a scalar is required.

When migrating from the historical API, use `poly::constant<V>` for a
type-level polynomial constant and ordinary `taylor_series` multiplication
for a truncated product. The earlier interfaces were named `cval` and
`multiply_truncated`. The series order determines how many coefficients the
product retains.

`POLYGNITION_DETAIL_ALWAYS_INLINE` is intentionally left defined after including
`poly.hpp`.  It is prefixed, implementation-only, and shared by follow-on
headers that participate in the same inline/codegen contract.

A coefficient-bearing polynomial subject is a sized random-access range of
exactly `degree + 1` coefficients. `p[i]` and iteration follow the dense
high-to-low storage order `[c_n, ..., c_0]`, while `p.coeff(degree)` provides
degree-oriented access. Both accessors yield the trait's `coefficient_type` by
value or reference. Built-in polynomial types additionally provide
`p.template coeff<Degree>()` for compile-time degree checks.
`polynomial_subject_traits` describes subject metadata and does not customize
ordinary coefficient access.

The `poly::compensated` strategy implements an error-free-transform Horner path
using Dekker `two_prod`/`two_sum`, avoiding a dependency on `std::fma` for
constexpr C++23. `test_accuracy_contracts` keeps a small corpus of randomish,
Wilkinson-like, and clustered-root polynomials and asserts per-strategy accuracy
envelopes. Near clustered roots it uses absolute forward-error envelopes because
ULP counts around zero mostly measure exponent-bin changes rather than useful
relative accuracy.

## Taylor series

`polygnition/taylor.hpp` exposes `poly::taylor_series<T, Order>` and the common
first-order alias `poly::dual<T>`. Coefficients are normalized Taylor
coefficients, stored high-to-low: `[a_N, ..., a_1, value]`, where
`a_k = f⁽ᵏ⁾(x) / k!`.

`poly::series_expansion<Order>(p, x)` evaluates `p` at `x + ε` and returns a
`taylor_series`, preserving the series type through scalar operations and all
explicit evaluation strategies.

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
