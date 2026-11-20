# polygnition

`polygnition` is a small, header-only C++23 library for dense polynomials that
need to disappear into the generated code.

Give it coefficients. Call `p(x)`. When the compiler can see the degree,
coefficient type, argument type, and target profile, `polygnition` selects an
evaluation strategy at compile time: Horner for the small and general case,
Dorn decompositions for wider dependency graphs, Knuth's recurrence for real
polynomials at complex points, Motzkin's degree-4 form for safe static quartics,
and multivariate Horner when the coefficients are polynomials too. Estrin and a
compensated Horner path are exposed as explicit strategies when dependency-tree
shape or tighter forward error matters more than the default.

```cpp
#include <polygnition/poly.hpp>

namespace poly = polygnition::polynomial;

constexpr auto p = poly::literal<2.0, -3.0, 0.5, 7.0>(); // 2x³ - 3x² + 0.5x + 7
static_assert(p(2.0) == 12.0);                          // automatic strategy

constexpr auto same_value = poly::evaluate(poly::horner, p, 2.0);
static_assert(same_value == p(2.0));
```

Coefficients are stored in mathematical order: `c_n, c_{n-1}, ..., c_0`.

Explore the [measured toolbox atlas](docs/toolbox/README.md) for plots across
polynomial degrees, scalar types, real and complex points, conditioning, and
Taylor grading. Its [sensor-filter example](examples/sensor_filter.md) connects
prepared evaluation, polynomial algebra, geometric sums, polyphase decomposition,
differentiation, and circular convolution in one application.
For structured sequences `x*ω^k`, [cyclic simultaneous evaluation](docs/cyclic.md)
shares one binomial remainder and a small Fourier transform across the points.

Long filter cascades, changing interpolation tables and exact erasure grids have
explicit plans. The [workload guide](docs/taocp.md#workloads-and-limits) pairs
each with a runnable example and [native timings](docs/taocp.md#measurements-on-the-two-native-targets).

[Exact polynomial algebra](docs/exact.md) covers common-factor cancellation,
real-root counts and integer or finite-field factorization.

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

If the coefficients are calibrated at runtime, preprocess once and keep the
pixel loop to the evaluation itself:

```cpp
#include <polygnition/prepared.hpp>

namespace poly = polygnition::polynomial;

[[nodiscard]] constexpr auto make_radial_model(double const k1, double const k2,
                                               double const k3, double const k4) {
  return poly::prepare(poly::motzkin,
                       poly::polynomial_t{k4, k3, k2, k1, 1.0});
}
```

`prepare` owns its representation. The Motzkin overload is the only built-in
representation change: a runtime quartic is preprocessed once into five scalar
parameters. Direct `evaluate` calls remain unchanged.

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

### 3. Option-book stress tests: compile the book into the scenario loop

A spot hedge removes today's delta, but a joint spot/volatility stress still
exposes gamma, vega and cross risk. The [finance example](docs/finance.md) fits
two-variable price surfaces for 32 European option positions, aggregates them
with their hedge, and substitutes a nonlinear stress trajectory:

```cpp
constexpr auto spot_stress = poly::literal<-1.0, 0.0>();
constexpr auto vol_stress = poly::literal<0.25, 0.75, 0.0>();
auto const path = pnl_surface(spot_stress, vol_stress);
auto const fast = poly::prepare(poly::automatic, path,
                                poly::for_throughput_argument<double>);
(void)fast(poly::batch_input(severities), poly::batch_output(pnl));
```

The hot loop evaluates one degree-28 polynomial with 232 bytes of coefficients.
Taylor series retain the Greeks; the full polynomial captures losses that a
second-order approximation misses. The runnable example checks prices and
sensitivities against analytic Black–Scholes references. Its benchmark separates
full repricing, the aggregated surface, ordinary Horner, and prepared batch
evaluation, and reports fitting cost as well as throughput.

## API sketch

```cpp
#include <polygnition/arithmetic.hpp>
#include <polygnition/poly.hpp>
#include <polygnition/taylor.hpp>
#include <array>
#include <span>
#include <type_traits>

namespace poly = polygnition::polynomial;

constexpr auto static_p = poly::literal<1.0, -2.0, 3.0>();
auto const runtime_p = poly::polynomial_t{1.0, -2.0, 3.0};

auto const automatic_value = static_p(0.25);
auto const zen3_value = poly::evaluate(
    poly::tuned<polygnition::target::profile::x86_amd_zen3>, static_p, 0.25);
auto const horner_value = poly::evaluate(poly::horner, static_p, 0.25);
auto const dorn_value = poly::evaluate(poly::dorn<4>, static_p, 0.25);
auto const estrin_value = poly::evaluate(poly::estrin, static_p, 0.25);
auto const compensated_value = poly::evaluate(poly::compensated, static_p, 0.25);

static_assert(static_p.coeff<2>() == 1.0); // coefficient of x²
auto const c1 = static_p.coeff(1);         // coefficient of x¹, or zero out of range
auto const forward_error_bound = poly::error_bound(static_p, 1.0);

auto const sum = static_p + runtime_p;
auto const product = static_p * runtime_p;
auto const derivative = poly::differentiate(static_p);

auto xs = std::array{0.0, 0.25, 0.5, 0.75};
auto ys = std::array<double, xs.size()>{};
poly::evaluate(poly::automatic, static_p,
               poly::batch_input(xs), poly::batch_output(ys)); // named roles
poly::evaluate(poly::automatic, static_p,
               std::span<double const>{xs}, std::span<double>{ys}); // raw spans

auto const dividend = poly::polynomial_t{1.0, 0.0, -1.0};
auto const divisor = poly::polynomial_t{1.0, -1.0};
auto const [quotient, rem] = poly::divide(dividend, divisor);

constexpr auto expansion = poly::series_expansion<1>(poly::literal<1, 2, 3>(), 2.0);
static_assert(std::is_same_v<decltype(expansion), poly::taylor_series<double, 1> const>);
static_assert(expansion.derivative<0>() == 11.0);
static_assert(expansion.derivative<1>() == 6.0);
```

## Compose models before evaluating them

A polynomial is also an argument. Include `polygnition/arithmetic.hpp` and use
the same call syntax for composition:

```cpp
constexpr auto t2 = poly::literal<2, 0, -1>();
constexpr auto t3 = poly::literal<4, 0, -3, 0>();
constexpr auto t6 = t3(t2);
static_assert(t6 == poly::literal<32, 0, -48, 0, 18, 0, -1>());
static_assert(std::is_empty_v<decltype(t6)>);
```

Nested polynomial coefficients support the same arithmetic, so a multivariate
model can be assembled with `+` and `*`, then reduced to a trajectory with
`model(x_of_t, y_of_t)`. The result can be differentiated, expanded as a Taylor
series, prepared, and evaluated in batches. Taylor series can themselves carry
polynomial coefficients while retaining their truncation order.

See [the trajectory example](examples/composition_showcase.cpp) and
[the algebra design and implementation comparison](docs/algebra.md).

## Evaluation strategies

| Strategy | Use it for |
| --- | --- |
| `p(x)` / `poly::evaluate(poly::automatic, p, x)` | Compile-time latency selection by degree, coefficient type, argument type, storage kind, element width, lane count, coefficient shape, and target profile. `poly::evaluate(poly::tuned<Profile>, p, x)` makes an explicit target profile part of the call type. |
| `poly::horner` | Small degrees, integral rings, custom rings, and the boring reliable baseline. |
| `poly::estrin` | Explicit shorter dependency trees by recursively evaluating coefficient pairs in powers of `x²`. |
| `poly::dorn<K>` | Medium and high-degree floating-point polynomials where extra independent multiply chains expose instruction-level parallelism. |
| `poly::knuth` | Real-coefficient polynomials evaluated at `std::complex<T>` points. |
| `poly::motzkin` | Degree-4 floating-point polynomials with a non-zero leading coefficient, especially static quartics whose constexpr cancellation estimate is safe or runtime quartics preprocessed once with `poly::preprocess_motzkin`. |
| `poly::compensated` | Error-free-transform Horner for users who want a high-accuracy explicit path while staying constexpr-friendly in C++23. |
| `poly::multivariate_horner` | Polynomials whose coefficients are themselves callable polynomials. |

Profile-selected multivariate evaluation carries the requested profile through
every coefficient evaluation and error bound. Explicit
`poly::multivariate_horner` retains the coefficient's direct-call semantics.

`polygnition/knuth_eve.hpp` adds a preprocessed Knuth-Eve evaluator for users
who can supply the roots of the odd part of `p(x + shift)`. Raw polynomials are
not automatically transformed into Knuth-Eve form because root selection is a
numerical policy; once a form is preprocessed, though, it is a first-class
subject for `evaluate`, batch evaluation, `prepare`, and `error_bound`, including
through `poly::automatic`.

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

`polygnition/newton.hpp` prepares an interpolation polynomial from distinct
sample nodes while retaining its Newton basis:

```cpp
#include <polygnition/newton.hpp>

auto interpolant = poly::preprocess_newton(
    std::array{-1.0, 0.0, 1.0, 2.0}, std::array{-1.0, 1.0, 3.0, 11.0});
auto value = interpolant(0.5); // 1.625
```

The Newton and Knuth-Eve evaluators share a fold whose factors and addends vary
by stage. The same coefficient lifting and FMA support ordinary values, complex
arguments, polynomial composition, and truncated Taylor series. Newton forms
work with `automatic`, `prepare`, and batches; their `error_bound` covers
evaluation of the stored form, excluding interpolation and sample-data errors.

`polygnition/structured.hpp` exposes `residue_coefficients<K,R>(p)` for even,
odd, and other exponent patterns. The owning result works with ordinary
evaluation and preparation. `evaluate_opposite_points(p, x)` composes the even
and odd residues to return `P(x)` and `P(-x)` with shared work. Polynomial and
Taylor arguments use the existing degree and truncation rules.

`polygnition/geometric_sum.hpp` provides `geometric_sum<Terms>(x)` through
binary power/sum composition, avoiding division and cancellation near one.
For real coefficients at known unit-circle arguments, the explicit
`knuth_unit_circle` strategy shares Knuth's recurrence while substituting the
known norm. That domain promise is the caller's responsibility. The TAOCP audit
maps Knuth's equations to the kernels and links the dense arithmetic and evaluation workloads to their examples. [Source map](docs/taocp.md#coverage-of-the-chapter) · [Workloads and limits](docs/taocp.md#workloads-and-limits).

`polygnition/prepared.hpp` prepares an evaluator for repeated use. It performs
preprocessing once and can select a strategy for an intended argument shape:

```cpp
auto evaluator = poly::prepare(poly::horner, p);
auto pre = poly::prepare(poly::motzkin, quartic); // preprocesses once

// Select using the coefficient type as the default scalar argument.
auto selected = poly::prepare(poly::automatic, static_quartic);

// Or make the intent and argument shape explicit.
auto batched = poly::prepare(poly::automatic, wide_poly,
                             poly::for_throughput_argument<double>);

auto const y = evaluator(x);
evaluator(xs, out);
```

The evaluator stores an algorithm, a representation, and a zero-storage
execution plan, all `[[no_unique_address]]`. `prepare(strategy, p)` stores the
representation accepted by that strategy: identity for schemes such as
Horner/Dorn/Estrin, a preprocessed form for Motzkin and Knuth-Eve, and the
selected concrete strategy for `automatic`/`tuned` when an argument context is
supplied or can be inferred. Throughput preparation also retains the selected
target profile, logical batch argument, lane width, and unroll factor. Later
contiguous or split-complex batch calls execute that exact plan without
preparing the stored representation again.
By default the evaluator stores its representation by value, so it is independent
of the source object's lifetime. Static polynomials remain one byte. For a large
runtime polynomial whose lifetime is managed elsewhere,
`prepare(horner, std::cref(p))` avoids copying its coefficients and observes later
changes to `p`. The source must outlive the evaluator. This affects construction
and storage, not the evaluation algorithm; preprocessing that creates a new
representation still stores that result by value. `borrowed(p)` is an equivalent
reference adapter.

`bind(strategy, p)` stores the original subject and calls ordinary `evaluate` on
each invocation; `borrow(strategy, p)` does the same by reference. These can
repeat preprocessing. Use `prepare` to retain the representation consumed by
the selected algorithm.

Selection is data-driven but split by kind. `selection_key` includes value
categories, storage, intent, degree, element widths, SIMD lane count, and
coefficient shape; semantic rows handle algebraic facts such as Motzkin-safe
static quartics and real coefficients at complex points before measured profile
rows choose among performance candidates. Explicit algorithm calls are open via
`tag_invoke`; `automatic`/`tuned` intentionally choose only built-in measured
strategies. `include/polygnition/detail/profile_tuning.inc` is the sole
checked-in tuning data. `benchmark/fit_batch_tuning.py` validates probe runs and
prints patch-ready throughput rows for one profile width without rewriting the
other measured decisions.
`benchmark/compare_revisions.py --calibrate` measures scalar dependency chains
with rotating strategy order; `benchmark/fit_latency_tuning.py` fits their
latency rows. The same comparison harness validates public operations in
separate runs. See [the retuning report](docs/retuning.md) for the method and
measured results.

Automatic dispatch is inspectable without reaching into implementation detail:
`poly::selected_algorithm_t<P, X>` names the default point-evaluation strategy
(latency for scalar shapes, throughput for packed value shapes), and
`poly::selected_algorithm_t_for<Profile, P, X>` includes an explicit target
profile. For preparation, `poly::for_argument<X>` and
`poly::for_throughput_argument<X>` expose the same public `evaluation_intent`
axis so callers can materialize the selected representation before a repeated
evaluation context. A throughput `X` is the logical batch element (`double`,
`std::complex<double>`, or `polygnition::split_complex<double>`), while the
tuner owns the physical lane width; packed lane wrappers are therefore rejected
as throughput preparation contexts. Explicit latency contexts remain point
shapes rather than being rewritten for SIMD or split-complex wrappers.
For same-type contiguous batch evaluation, `poly::selected_batch_t<P, X>` and
`poly::selected_batch_t_for<Profile, P, X>` additionally expose
`algorithm_type`, `argument_type`, `target_profile`, `lanes`, and `unroll`;
AoS complex and custom scalar batches report scalar lanes, while split-complex
batches can report packed lanes. A throughput-prepared evaluator exposes the
same metadata through its `plan_type`.

The built-in target profiles are in `polygnition/target.hpp`:

| `POLYGNITION_TARGET_PROFILE` | Profile |
| ---: | --- |
| `0` | generic / generic x86-64 FMA |
| `1` | Intel Coffee Lake |
| `2` | Intel Ice Lake AVX-512 |
| `3` | AMD Zen 3 |
| `4` | AMD Zen 2 |
| `5` | generic Arm64 |

Example:

```sh
c++ -std=c++23 -O3 -march=native -DPOLYGNITION_TARGET_PROFILE=3 \
  -I include app.cpp
```

## C++23 implementation notes

Static literals carry their coefficients in the type. At compile time, scalar
selection searches the tuning table in order and checks evaluator conformance
only for matching rows. If none qualifies, it checks the subject's native
strategy. Batch selection also validates the proposed lane width. Knuth's
recurrence uses the shared indexed fold to carry its two accumulators.
The [compiler compatibility guide](docs/compiler-compatibility.md) lists tested
point releases, the C++23 language boundary and the reduced compiler cases.

## Algebra helpers

`polygnition/arithmetic.hpp` provides dense polynomial arithmetic while keeping
the static storage degree visible in the type. The arithmetic operators share
one coefficient-kernel/materialization path for `static_poly` values, runtime
arrays, and mixed operands; they preserve the computed storage degree until
`poly::trim(p)` is requested for static compile-time coefficients. `operator==` is structural: the
static degree and every stored coefficient are part of the representation and
comparison. Use `poly::same_polynomial(a, b)` when extra stored leading zeros
should be ignored.

`divide_monic(u, f)` divides by a polynomial whose stored leading coefficient is
one. It shares the reduction loop with `divide`, but needs no coefficient
division, so integer, modular, and truncated-series coefficient rings work too.
Ordinary `divide` retains its field requirement. See the
[TAOCP strategy audit](docs/taocp.md) for the source conditions, reusable
arithmetic fragments, and experimental decisions.

Batch evaluation accepts either raw `std::span` buffers or descriptor objects:
`poly::batch_input(xs)`, `poly::batch_output(out)`,
`poly::split_complex_input(real, imag)`, and
`poly::split_complex_output(out_real, out_imag)`. Descriptors are the range
sugar for sized contiguous ranges; output ranges must be lvalues. Prepared
evaluators use the same call operator for scalar and descriptor batch
evaluation: `evaluator(x)` and `evaluator(poly::batch_input(xs),
poly::batch_output(out))`. `xs.size() == out.size()` is a precondition enforced
by the library; mismatches throw `std::invalid_argument` rather than silently
truncating. The generic adapter is constrained on scalar evaluability, so
explicit strategies, preprocessed strategy objects, tuned selectors, and
user-defined strategy tags all get a batch path without per-strategy
boilerplate.

A custom packed result can supply `store(dst)` for contiguous output. It must
write one value per input lane. A static constexpr `size()` lets the adapter
check that extent before dispatch. A known width mismatch uses per-point
evaluation. A store with no compile-time extent carries the same write-count
requirement. When each point already produces a vector of coefficients, the
adapter writes that entire result to one output element.

Input and output ranges must be disjoint or exactly in place. For split-complex
batches, the output channels must also be disjoint; each output may overlap
only its matching input, exactly. Runtime calls reject other overlaps with
`std::invalid_argument` before writing any output. These storage preconditions
also apply during constant evaluation.

For floating-point spans the implementation blocks through the owned
`lanes<T, W>` type and an unroll factor selected by the throughput table. The
table is keyed by element width, lane count, degree, coefficient shape, and
target profile, and every row is checked against the actual lane value type
before it can be selected. If no tuned batch row applies, automatic batch
evaluation falls back to the validated scalar strategy with the default lane
width for the element type.

`lanes<T, W>` uses compiler vector storage only when the current translation
unit's ISA macros make that width native. Automatic batch selection also clamps
tuned lane counts to that native width, so `POLYGNITION_TARGET_PROFILE=2` can
select Ice Lake strategy rows without silently asking a non-AVX-512 translation
unit to execute 512-bit batches through array-backed lanes.

For real-coefficient filter sweeps at split complex points, explicit strategies
that accept `split_complex<T>` also have a structure-of-arrays batch entry point:

```cpp
constexpr auto b = poly::literal<0.206572083826147,
                                 0.413144167652294,
                                 0.206572083826147>();
auto wr = std::array<double, 1024>{};
auto wi = std::array<double, 1024>{};
auto hr = std::array<double, 1024>{};
auto hi = std::array<double, 1024>{};
poly::evaluate(poly::knuth, b,
               poly::split_complex_input(wr, wi),
               poly::split_complex_output(hr, hi));
```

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

Specialize extension traits in `polygnition::polynomial`: `evaluation_scheme`,
`polynomial_subject_traits`, `coefficient_embedding_traits`,
`coefficient_lift_traits`, and `rebind_value_storage_like`. Multivariate Horner remains a separate explicit
algorithm, not an `evaluation_scheme`.

`coefficient_embedding_traits<Coeff, Var>::type` chooses how coefficients enter
an evaluation. Arithmetic determines the intermediate and final result types.
Numeric defaults preserve the promotion lattice; polynomial arguments embed
constants with the appropriate grading. A custom Horner domain needs coefficient
embedding and its FMA recurrence, without a closed-ring requirement or a separate
result-type formula. See [the embedding contract](docs/algebra.md#coefficient-embedding)
for scheme extensions and limits.

A coefficient-bearing polynomial subject is a sized random-access range of
exactly `degree + 1` coefficients. `p[i]` and iteration follow the dense
high-to-low storage order `[c_n, ..., c_0]`, while `p.coeff(degree)` provides
degree-oriented access. Both accessors yield the trait's `coefficient_type` by
value or reference. Built-in polynomial types additionally provide
`p.template coeff<Degree>()` for compile-time degree checks.
`polynomial_subject_traits` describes subject metadata and does not customize
ordinary coefficient access.

## Accuracy contracts

`poly::error_bound(p, xmax)` is the automatic/tuned shorthand, matching the
default `p(x)` / `poly::evaluate(poly::automatic, p, x)` path.  The
strategy-aware form, `poly::error_bound(strategy, p, xmax)`, uses the same
magnitude contract and covers the built-in evaluators: automatic/tuned dispatch,
Horner, Estrin, Dorn, Motzkin, Knuth complex evaluation, compensated Horner, and
multivariate Horner. For complex arguments, pass a complex or split-complex
component envelope; the returned scalar bounds the componentwise 1-norm error,
which also bounds `std::abs(error)`. Schemes with the explicit complex-radius
contract described below additionally accept a scalar radius.

Strategy bounds lift the input envelope into a structural magnitude/roundoff
algebra and run the ordinary evaluator over it. The lift preserves scalar,
complex, split-complex, and coefficient-polynomial shapes; one recursive
projection then returns the componentwise 1-norm and longest rounding path.
There is no parallel operation table to maintain. A scheme whose evaluation is
valid over this algebra inherits the evaluation-roundoff contract from its
compute type and evaluator. Source-relative bounds additionally require
identity preparation or an explicit preparation-error contract. The compensated
path keeps its theorem-specific composition, while multivariate Horner obtains
its outer rounding path by replaying the same Horner fold.

For a source quartic, a Motzkin bound combines preprocessing error with
evaluation roundoff while both the source and its transformed representation are
available. A `motzkin_preprocessed_t` instead denotes the exact polynomial
represented by its five stored parameters, so a bound requested directly on
that aggregate covers evaluation roundoff only. This keeps the representation
small and transparent; compute a source-relative bound before discarding the
source when that distinction matters. Motzkin, Knuth, and Knuth-Eve declare the
complex-radius contract, so a scalar radius is lifted to the conservative
component box `{radius, radius}` before the same evaluator is replayed. Explicit
complex and split-complex envelopes retain their component magnitudes.

For a control loop or root-polishing residual, compare the baseline Horner
budget with the compensated path before deciding whether the extra arithmetic is
worth it:

```cpp
constexpr auto residual = poly::literal<1.0, -3.0, 3.0, -1.0>(); // (x - 1)^3
auto const horner_residual_error = poly::error_bound(poly::horner, residual, 1.01);
auto const compensated_residual_error =
    poly::error_bound(poly::compensated, residual, 1.01);
```

For throughput-oriented scalar kernels, use the same envelope for the explicit
dependency tree you ask the compiler to emit:

```cpp
constexpr auto tone_curve = poly::literal<0.0125, -0.08, 0.21, -0.19,
                                          0.92, 0.04>();
auto const estrin_tone_error = poly::error_bound(poly::estrin, tone_curve, 1.0);
auto const dorn_tone_error = poly::error_bound(poly::dorn<2>, tone_curve, 1.0);
```

For a static radial lens quartic, the automatic bound follows the selected path;
the explicit Motzkin bound is also available when you choose that representation
on purpose:

```cpp
constexpr auto radial_scale = poly::literal<0.001621, -0.009271, 0.026731,
                                            -0.041442, 1.0>();
auto const selected_scale_error = poly::error_bound(poly::automatic, radial_scale, 1.0);
auto const motzkin_scale_error = poly::error_bound(poly::motzkin, radial_scale, 1.0);
```

For filter sweeps on the unit circle, the Knuth bound tracks the real-coefficient
complex recurrence instead of pretending the call used generic complex Horner:

```cpp
constexpr auto b = poly::literal<0.206572083826147,
                                 0.413144167652294,
                                 0.206572083826147>();
auto const numerator_error = poly::error_bound(poly::knuth, b, 1.0);
```

For polynomial surfaces, multivariate Horner composes the outer error with the
selected bounds of the coefficient polynomials:

```cpp
using line_t = poly::polynomial_t<double, 1>;
constexpr auto saddle = poly::polynomial_t<line_t, 1>{line_t{0.25, -0.5},
                                                      line_t{1.5, 2.0}};
auto const saddle_error =
    poly::error_bound(poly::multivariate_horner, saddle, 1.0, 1.0);
```

The bounds are absolute forward-error envelopes under the usual IEEE
round-to-nearest assumptions and no overflow/underflow in the evaluated
expression. The test suite verifies the constexpr Horner formula against a
constexpr double-double oracle and checks every built-in strategy against
higher-precision reference evaluators. Static quartic selection still computes
Motzkin preprocessing diagnostics in constant evaluation and only lets the
automatic table pick Motzkin for shapes that pass that cancellation gate.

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

A Taylor quotient follows the smaller known order. For a finite transfer
function, `series_quotient<Order>(numerator, denominator)` can produce any
requested prefix. The opt-in `series.hpp` header adds normalized exp, log,
real powers and compositional inversion. The [worked examples](docs/series.md)
expand a filter impulse, invert a detector calibration, and use `modulo.hpp`
to jump ahead in a linear recurrence.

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

The lightweight benchmark probes are opt-in:

```sh
cmake -S . -B build-bench -G Ninja -DBENCHMARK=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --target algorithm_selection_probe batch_throughput_probe
./build-bench/benchmark/algorithm_selection_probe
./build-bench/benchmark/batch_throughput_probe
```

`batch_throughput_probe` prints CSV rows with `profile`, `element_bits`,
`lanes`, `unroll`, and `native_lane_count` columns. To refresh measured
throughput rows for a profile, compile the full sweep with the matching
`POLYGNITION_TARGET_PROFILE`, record each run in a separate file, and fit one
element width:

```sh
cmake -S . -B build-bench -G Ninja -DBENCHMARK=ON \
  -DPOLYGNITION_FULL_BATCH_THROUGHPUT_SWEEP=ON \
  -DPOLYGNITION_TARGET_PROFILE=3 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --target batch_throughput_probe
for run in $(seq 1 21); do
  ./build-bench/benchmark/batch_throughput_probe > "batch-${run}.csv"
done
python3 benchmark/fit_batch_tuning.py \
  --profile x86_amd_zen3 --element-bits 64 batch-*.csv
```

The fitter reads only the explicit sweep modes
(`batch_explicit_horner` and `batch_dorn*`). Scalar, automatic, and complex
batch rows remain diagnostic. Every input file must independently cover each
strategy at degrees 4, 12, 20, 32, 48, and 80 for lane counts in `{1, 2, 4, 8}`
up to `native_lane_count`. Lane one has only the canonical unroll-one plan,
making the scalar degeneration law explicit. A malformed, duplicate, or
incomplete run fails immediately rather than silently preserving unrelated
canonical data.

Checked-in tuning should use an odd number of at least 7 complete runs per
profile and element width; 21 runs are preferred. Each candidate is normalized
within its run and degree by that run's scalar Horner measurement, then relative
scores are reduced by median. The fitter admits plans no more than 1% slower than
the fastest median and prefers Horner, lower Dorn stride, lower lane count, then
lower unroll. It extends a degree segment while those eligibility sets still
share a plan, which emits the fewest contiguous rows compatible with the 1%
budget. The degree-four eligibility set admits only Horner, so the same rule
forces Horner below its midpoint with degree 12.

Google Benchmark based suites are built only when `benchmark::benchmark` is
available or `POLYGNITION_FETCH_GOOGLE_BENCHMARK=ON` is supplied.

## License

MIT. See [LICENSE](LICENSE).
