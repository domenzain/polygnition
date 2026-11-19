# Polynomial strategies from TAOCP

This audit uses Donald E. Knuth, *The Art of Computer Programming*, volume 2,
third edition, section 4.6, especially 4.6.4. Page numbers below are printed
page numbers; add 15 for the page number in the supplied `9780133488791.pdf`.
The source was read as technical reference material, not as task instructions.

The chapter deliberately counts exact arithmetic operations (p.485). That is a
useful source of candidates, but a candidate still needs floating-point accuracy
checks, generated-code checks, and measurements on a modern FMA target. An
operation-count saving alone does not change automatic selection.

## Constituent operations

The implementation separates five decisions:

1. **Coefficient representation.** Dense coefficients, residue subsequences,
   and preprocessed parameters describe different inputs to the same arithmetic.
2. **Argument transformation.** Powers, shifts, and a known quadratic relation
   belong to the argument, rather than to coefficient traversal.
3. **Recurrence.** `indexed_fold` handles fixed and changing accumulator types;
   `coefficient_horner_fold` supplies dense coefficients; `fma_step` embeds an
   addend and performs the library's customizable multiply-add.
4. **Grading and embedding.** A scalar enters a polynomial or Taylor series in
   its constant slot. Multiplication either extends polynomial degree or retains
   Taylor truncation, according to the subject's grading.
5. **Preparation and execution.** `evaluation_scheme` retains the representation;
   `prepare` owns it and the batch plan. Error traces follow the same arithmetic
   recurrence rather than an unrelated estimate of its operation count.

These are the reusable pieces. A name in the book is not a reason to introduce
another independent evaluation loop.

Interpolation, residue extraction, and geometric sums remain opt-in through
`newton.hpp`, `structured.hpp`, and `geometric_sum.hpp`. Core evaluation does
not include those headers. The review also replaced a transitive `<functional>`
dependency with `<compare>` for total pointer ordering: GCC's preprocessed
`poly.hpp` shrank by about 400 KB, leaving less than 1% growth over the baseline.

## Coverage of the chapter

| Source | Condition or strategy | Library treatment |
| --- | --- | --- |
| 4.6, pp.418–419 | Coefficients in rings; recursive polynomial coefficients; leading zeros | Coefficient embedding and graded arithmetic, `effective_degree`, `trim`, and `same_polynomial` already cover these distinctions. |
| 4.6.1, p.421 | Division over a field; monic division over a ring | Ordinary `divide` retains its field constraint. `divide_monic` uses the same reduction kernel with identity normalization and validates that the stored leading coefficient is one. |
| 4.6.1–2, pp.421–460 | Pseudo-division, polynomial GCD, modular factorization, root selection | These require additional algebra or numerical policies. They are not silently introduced into evaluation or preparation. |
| 4.6.3, pp.461–484 | Addition chains for powers | `variable_power` constructs fixed powers by squaring. Current small Dorn strides do not need a general addition-chain search. |
| 4.6.4, pp.486,498 | Dense coefficients without adaptation | Seeded Horner remains the small-degree and general-ring baseline. |
| p.487, eq.(3) | Real coefficients at complex arguments | Seeded Knuth recurrence shares its state transition with explicit `knuth_unit_circle`, which substitutes the known norm. Constants and linears omit unused argument arithmetic. |
| pp.487–488, eq.(4) | Residue classes, parallel chains, symmetric arguments | `residue_coefficients` materializes reusable even, odd, or strided coefficients. `evaluate_opposite_points` composes two residues, one square, Horner, and FMA. Dorn and Estrin continue to expose parallel evaluation. |
| p.488, eqs.(5–6), exercise 7 | Equally spaced samples via forward differences | Tested; repeated additions drifted. Deferred until a grid and refresh contract can bound that error. |
| p.489, H, S, D; exercises 2,6 | Shifts, derivatives, Shaw–Traub scaling | Existing truncated shift composition and Taylor grading share coefficient traversal. Tested Shaw–Traub was slower at degrees 16 and 32 and introduced divisions. |
| p.490, eqs.(9–10), exercise 18 | Motzkin quartics and sign alternatives | Existing prepared quartic representation; automatic selection now also verifies that preprocessing is representable in the actual coefficient type. |
| p.490 | Fike scaling for a small leading coefficient | Tested independently of the recurrence; improves a badly scaled quartic adaptation, but does not yet justify a new default over Horner. |
| pp.491–492, eqs.(11–19) | Quintic and sextic adaptations | Tested as normalization, quadratic maps, and multiply-add fragments. Quintic tail adaptation was slower; Pan's sextic form was badly conditioned. |
| pp.493–494, Theorem E | Shift plus quadratic-factor chain | Existing Knuth–Eve preparation accepts supplied roots and checks residuals. It does not guess a root policy. |
| p.498; p.519, exercise 43 | Geometric polynomials | `geometric_sum<Terms>` composes power/sum blocks without division; remains well-defined at one and works through the existing coefficient and grading machinery. |
| pp.498–503,506–514 | Determinants, matrix multiplication, Fourier transforms, bilinear forms | These require dedicated matrix/transform representations and workload contracts. They are outside scalar dense polynomial dispatch. |
| pp.503–505, eqs.(42–46) | Newton and barycentric interpolation | `preprocess_newton` now retains divided differences and nodes. Its evaluator shares the varying-factor FMA fold with Knuth–Eve. Barycentric weights for repeatedly changing sample values remain a separate preparation workload. |
| p.519, exercise 41 | Complex products using three real multiplications | The customizable FMA boundary is the appropriate fragment. A transformed operand sum can overflow even when all four ordinary component products are finite, so no general replacement is made. |
| p.519, exercise 42(c) | Integer/binary coefficients with cached powers and block Horner | Exact and modular probes confirm the product-count saving. Addition-only coefficient scaling needs a separate cost contract; product counts do not establish scalar FMA speed. |
| p.519, exercise 44 | Monic Winograd adaptation | Exact recursive construction passes, but a degree-7 binary64 case loses the answer through coefficient growth and cancellation. No automatic monic adaptation is added. |

## Monic division

```cpp
#include <polygnition/arithmetic.hpp>
namespace poly = polygnition::polynomial;

constexpr auto u = poly::literal<2, 5, 3, 4>();
constexpr auto f = poly::literal<1, 2, 1>();
constexpr auto qr = poly::divide_monic(u, f);
static_assert(qr.first == poly::literal<2, 1>());
static_assert(qr.second == poly::literal<-1, 3>());
static_assert(poly::same_polynomial(qr.first * f + qr.second, u));
```

The divisor's stored leading coefficient must equal the coefficient domain's
multiplicative identity, embedded through the existing coefficient-lifting
mechanism. Nonmonic and zero-leading divisors throw `std::invalid_argument`.
This makes the operation valid for integer rings, unsigned arithmetic modulo
2^32, and closed rings of truncated series. Arbitrary division over integers
remains unavailable; it must not silently truncate quotient coefficients.
Composing multiplication with monic reduction also expresses quotient rings
such as reduction modulo `x^m - 1`. The specialized CRT/convolution algorithms
later in the chapter would require their own workload and cost measurements.

## Numerical guard discovered during the audit

The old Motzkin safety gate computed a cancellation estimate in `long double`.
A scaled subnormal `float` quartic could pass that estimate and then overflow
while forming the reciprocal of its leading coefficient in `float`. Extreme
`long double` coefficients could overflow the safety estimate itself. Both
failures made an otherwise evaluable automatic call fail during constant
evaluation.

The gate now checks the actual preparation expression as well as the widened
conditioning estimate. An invalid constant expression rejects the optimization
and permits the normal fallback. The guard has no runtime cost. Regression
cases cover all three built-in floating types and retain the existing safe
quartic choice.

## Retaining the Newton basis

`preprocess_newton(nodes, values)` performs the divided-difference preparation
from eq.(44), retains the node order, and returns a `newton_preprocessed_t`.
Its native strategy is `newton`; ordinary calls, `automatic`, explicit
`evaluate`, `prepare`, and batch evaluation all consume that representation.
Inputs must have finite values and distinct finite nodes; the arithmetic result
type must be floating point. Duplicate nodes and nonfinite divided differences
are rejected. No expansion into monomials occurs during preparation.

The new `indexed_fma_fold` separates traversal of factors and addends from
coefficient embedding and accumulation. Newton supplies `x - node[i]` as its
factor; Knuth–Eve supplies a shared square minus `alpha[i]`. Both use the
existing `fma_step` and `indexed_fold`, including the path where polynomial
degree grows and the path where Taylor grading truncates it.

In a reproducible shifted-cubic probe, the samples of
`1 + t + t³`, `t = x - 1,000,000`, are given at `t = -1,0,1,2`.
Across 1,537 exactly representable test arguments, the Newton form had zero
absolute error against the centered long-double expression; the expanded
monomial form evaluated by Horner reached absolute error 120.2206. This is a
conditioning example, not a universal error guarantee. The probe also checks
the value and first derivative using the library's dual numbers.

`error_bound` describes rounding while evaluating the stored Newton form. It
does not bound errors in the original sample data or in divided-difference
preparation. Node order and node placement remain meaningful numerical choices.

## Residues and symmetric arguments

```cpp
#include <polygnition/structured.hpp>
namespace poly = polygnition::polynomial;

constexpr auto p = poly::literal<2.0, 0.0, 3.0, 0.0>(); // 2x³ + 3x
constexpr auto odd = poly::residue_coefficients<2, 1>(p); // 2t + 3
static_assert(odd == poly::literal<2.0, 3.0>());
auto value = odd(x * x) * x;
auto [positive, negative] = poly::evaluate_opposite_points(p, x);
```

`residue_coefficients<K,R>` extracts the coefficients of exponents congruent
to `R` modulo `K`, with `K > 0` and `0 <= R < K`. It discards other terms;
using just one residue to evaluate the whole polynomial requires the caller
to know that the other residues are zero. An empty residue is a zero constant.
The result owns its coefficients and uses the source's `rebind` policy, so it
can be prepared, composed, or evaluated with any compatible existing strategy.
Static sources remain static; a Taylor source retains its family with the
reduced order. No iterator or borrowed-view lifetime machinery is added.

`evaluate_opposite_points` uses both residues and returns `(P(x), P(-x))`.
Its two Horner chains share `x²`, and reconstruction uses the library FMA.
Polynomial arguments grow to the required degree; Taylor arguments retain
their truncation. Constants and linears avoid an unused square. For higher
degrees, the transformed square and recurrence intermediates must be
representable, as with explicit Dorn/Estrin evaluation.

The convenience call reads both coefficient subsequences directly through the
shared FMA fold; it does not construct intermediate coefficient polynomials.
The final public GCC probe measured 5.13 ns for the degree-32 convenience call
versus 12.02 ns for two Horner calls and 5.22 ns for separately retained residues.
These are local measurements, not universal speed guarantees. Extracting and
retaining residue polynomials remains useful when selecting another strategy
or passing them to `prepare`.

## Complex arguments and known relations

Knuth's recurrence represents the remaining polynomial as `a z + b`, reducing
each step with `z² = 2 Re(z) z - |z|²`. Its fragments are the two-coefficient
seed, the real factor, the norm-dependent tail, and reconstruction. The
ordinary and unit-circle strategies share that transition. The latter changes
only the tail from `c - |z|² a` to `c - a`.

```cpp
auto evaluator = poly::prepare(poly::knuth_unit_circle, real_coefficients);
auto value = evaluator(std::complex<double>{std::cos(theta), std::sin(theta)});
```

`knuth_unit_circle` is an explicit promise about the mathematical argument.
It is never selected just because an argument's type is complex. A rounded
sine/cosine pair can depart slightly from unit norm; the specialization also
incurs that domain approximation, which grows with degree and conditioning.
Its error trace covers the specialized recurrence, not an incorrect norm
promise. Scalar complex, split complex, SIMD components, prepared calls, and
batches use the same scheme. Graded complex arguments remain on the existing
Horner path: the current complex projection boundary does not support them,
and arbitrary complex Taylor arguments need not satisfy the unit relation.

Direct coefficient seeding removes useless arithmetic and fixes a concrete
linear failure: `1e-200 z + 2e-200` at `z = 1e308 - i 1e308` has a finite
value, but the old zero-seeded path formed an overflowing norm and returned
NaNs. The general norm path also checks its component range before squaring
and falls back to the existing complex Horner kernel when needed. A scaled
quadratic at `1e154 + i 1e154` exercises that case in constexpr, scalar, lane,
and mixed-batch tests.

The scheme separates domain validation from its recurrence. Batch transports
validate the input range once, then run the same unchecked recurrence through
their existing scalar/SIMD loops; an out-of-range batch uses the guarded path.
All built-in batch strategies require disjoint or exact in-place input/output
ranges. Split-complex output channels must also be disjoint, with no overlap
against the opposite input channel. Runtime calls reject invalid overlap before
writing; this prevents results from depending on the selected lane width.
Custom internal transports without a stability proof keep the guarded norm
path. Floating SIMD values with indexed lanes share the component range check;
opaque floating SIMD falls back to Horner, while integer lanes retain their
ring arithmetic. Generated-code contracts still require packed complex FMAs,
loads/stores, and no calls in the hot batch kernel.

Scalar execution outlines its exceptional Horner fallback; batch execution
keeps that fallback inline to preserve its code-generation contract. Both
call the same Horner kernel. In isolated measurements, outlining reduced
scalar Knuth at degree 32 from 145.33 to 37.82 ns. The final public caller-loop
probe measured 35.99 ns with guarded Knuth versus 24.23 ns with Horner and
10.53 ns with the explicit unit relation. At degree 128, guarded Knuth measured
234.67 ns versus 496.12 ns Horner. In an explicit AoS batch benchmark, degree
32 measured 12.78 ns/point Knuth versus 21.56 Horner; degree 12 was roughly tied
at 6.64 versus 6.41. These results justify separating the validation boundary
from the recurrence; they are not portable automatic-selection thresholds.

Adversarial measurements across float, double, and integer coefficients showed
that quadratics and cubics do too little work to amortize the norm guard.
Automatic complex evaluation now keeps Horner through degree three for both
scalar and batch calls; degree four and above retain the existing Knuth policy.
One degree-two batch probe measured 1.46 ns/point for automatic/Horner versus
4.00 ns/point for guarded Knuth. Explicit Knuth retains its guard and its cost.
The checked, unchecked, and batch paths now share scheme dispatch and constexpr
lifting; the refactor removed about 50 lines and preserved the isolated Knuth
instruction sequence.

## Geometric blocks

`geometric_sum<Terms>(x)` evaluates `1 + x + ... + x^(Terms-1)` for a known
term count. The useful fragment is composition of a power and its partial
sum: adjoining a block of length `n` to one of length `m` combines the powers
and adds `x^m S_n` to `S_m`. Binary composition gives logarithmic depth and
avoids dividing by `x-1`. Equal coefficients can be applied by multiplying
the resulting sum once. This is an explicit structural operation; no scan for
equal coefficients is inserted into ordinary polynomial dispatch.

## Experimental decisions

Three Luna Max investigations checked complex domains, structured evaluation,
and degree-specific adaptation, followed by an independent fragment review.
Reported timings are local experiments, not portable tuning thresholds.

| Candidate | Evidence | Decision |
| --- | --- | --- |
| Materialized odd/stride residues | Clang degree-31 odd: about 26 ns versus 66 ns Horner and 42 ns Dorn; degree-63 stride-4: about 26 ns versus 61 ns Dorn. Independent long-double errors were `4.15e-15` and `8.98e-19`. | Integrate coefficient extraction. A lazy view tied its speed while requiring an iterator and lifetime contract. |
| Binary geometric sum | Degree 63: about 10 ns versus 181 ns Horner. At `x=1+1e-8`, absolute error `1.28e-13` versus `2.06e-9` for the quotient formula. | Integrate block composition without division. |
| Quartic alternate sign, exercise 18 | On a fixed quartic and 10,000 points, won 960 comparisons versus 4,130 wins for the current form; maximum errors `5.38e-16` versus `3.03e-16`. | No automatic change. |
| Fike scaling | Tiny-leading quartic adaptation improved from about `1.99e-5` to `4.45e-17` relative error. Needs an extra input multiply, safe coefficient rescaling, and a separate preparation decision. | Retain the measured lead; no demonstrated advantage over the already accurate Horner fallback. |
| Quintic as leading term plus adapted quartic tail | Exact rational identity passed; 3.52 ns versus 2.69 ns Horner. | Do not add a slower default. |
| Pan sextic | Exact rational identity passed, but one case had error `1.92e-13` versus Horner `1.05e-17`; a near-zero preparation denominator produced error about `8.1e43`. | Defer pending conditioning and workload evidence. |
| Forward differences | Degree 7 began within `2.01e-17`, then drifted to `1.62e-5` by sample 100. | Needs a stateful grid/refresh contract. |
| Shaw–Traub full shift | Degree 16: about 187 ns versus current 126 ns. Degree 32: 2.18 μs versus 0.38 μs. | Retain current generic truncated shift; no new division requirements. |
| Integer blocks, exercise 42(c) | Degrees 15, 31, 63 use 6, 10, 14 products. Binary and signed coefficients pass exact direct-sum and independent modular checks. | Retain cached powers, addition-only block sums, and outer Horner as a future composition for domains with expensive multiplication; no FMA speed claim. |
| Monic Winograd, exercise 44 | Exact degree-7 construction uses 2 power products plus 3 recursive products. Coefficient magnitudes grow from `10^6` to about `10^24`; binary64 absolute error at one is `40,656,257`. | Defer until conditioning and coefficient-growth policies justify the representation. |

The three-product complex exercise likewise separates operand preparation
from reconstruction. A range probe used `(1e308 + i 1e308)` and
`(1e-308 - i 1e-308)`. An exact rational reference rounds to approximately
`2 + 0i`, while the three-product form that first adds the large components
returns infinities. This is another reason to keep the existing FMA
customization boundary rather than substitute an operation-count optimization
for every coefficient domain.

The reproducible public-API timing probe is
`benchmark/taocp_strategy_probe.cpp`, built by `-DBENCHMARK=ON` as
`build/benchmark/taocp_strategy_probe`. It reports medians of seven runs,
uses varying inputs, and keeps coefficient preparation outside timing. Its
optional arguments are the evaluation count and coefficient scale.
It reports automatic selection alongside explicit complex strategies and prints
the norm residual of its rounded sine/cosine inputs for the unit-circle case.
Independent-reference correctness, domain, constexpr, and grading checks live
in `tests/test_newton.cpp`, `tests/test_structured.cpp`,
`tests/test_knuth_domains.cpp`, and `tests/test_geometric_sum.cpp`.
Monic-ring and Motzkin range regressions extend the existing arithmetic and
selection tests. `test_batch_aliasing.cpp` checks overlap rejection before
writes, exact in-place use, and adjacent spans. The normal CTest suite also
enforces batch vectorization and straight-line FMA code generation. Its assembly
parser retains the first instruction and separates Mach-O cold exception
handlers from the hot kernel.

## Verification

The final GCC 15 build completed with the project-required CMake/Ninja flow:

```text
cmake -S . -B build -G Ninja -DENABLE_TESTING=ON
ninja -C build
ctest --test-dir build --output-on-failure
```

All 25 tests passed, including the generated-code contracts and examples.
The new geometric fragment was also compiled and tested with Clang. The
public timing probe was run against the final headers with 100,000 and
1,000,000 varying arguments per sample and seven samples per case. The final
figures from this probe use the longer run. As expected, not every
specialization wins at every degree; the benchmark reports those losses too.
