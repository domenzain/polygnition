# Polynomial strategies from TAOCP

Donald E. Knuth, *The Art of Computer Programming*, vol. 2,
*Seminumerical Algorithms*, 3rd ed. (1997), §4.6. The multiplication and Taylor
series entries also draw on §§4.3.3 and 4.7. Citations use printed pages.
Add 15 for the one-based page in the supplied PDF. [Author’s edition listing](https://www-cs-faculty.stanford.edu/~knuth/taocp.html)

## Workloads and limits

| Workload | Code and source | Example |
| --- | --- | --- |
| Recover filter taps from a finite transfer function | [`series_quotient`](../include/polygnition/taylor.hpp) expands a finite numerator and denominator through order K. Taylor division uses the same recurrence for a unit denominator, §4.7, eq. (3), p. 525. The finite denominator bounds the number of products per output tap. | [Impulse response and prepared recurrence jumps](series.md) |
| Jump a linear recurrence directly to a future sample | [`modulo`](../include/polygnition/modulo.hpp) and `power` keep a representative below the degree of a static monic modulus. Binary powering uses logarithmically many products in that ring. §4.6.3, ex. 26, answer p. 695. | [Run-length constrained encoder](series.md#jump-ahead-in-a-run-length-constrained-encoder) |
| Convert detector voltage back into the measured signal | Normalized [`series_exp`](../include/polygnition/series.hpp), `series_log` and `series_power` use differential identities. `revert_series` solves the inverse calibration by doubling the known order, using truncated composition, differentiation and division. §4.7, eq. (9), ex. 4 and Algorithm N, pp. 526–533. | [Attenuation and inverse calibration](series.md) |
| Simplify an exact transfer function and detect tangencies at a pressure limit | [`pseudo_divide`](../include/polygnition/exact.hpp) (Algorithm R), field Euclid, integer primitive and subresultant GCDs (Algorithms E and C), and a signed Sturm sequence. §4.6.1, pp. 424–434. Coefficients may grow during reduction. | [Transfer-function reduction and threshold contacts](../examples/exact_calibration.cpp) |
| Recover repeated filter sections and integer factors | Squarefree decomposition, Berlekamp splitting with [`factor_mod_prime`](../include/polygnition/factor.hpp) over prime fields, Kronecker integer factoring, and modular lifting with [`factor_integer_modular`](../include/polygnition/hensel.hpp). §4.6.2, pp. 439–452. The public routines expose their coefficient domain and workspace limits. | [Factor recovery, bounds and method selection](exact.md) |
| Assemble a cascade of long FIR filters | [`multiply_karatsuba`](../include/polygnition/dense_product.hpp) splits a balanced product into three half-size products. [`prepare_fft_product`](../include/polygnition/fft_product.hpp) pads enough to recover the full linear convolution. Its floating working type determines precision. §4.6, ex. 5, p. 420 and §4.6.4, ex. 57, p. 521. | [Cascaded FIR impulse response](../examples/cascaded_fir.cpp) |
| Resample a trace between clock ticks | [`prepare_barycentric`](../include/polygnition/barycentric.hpp) retains node weights as the four samples in the moving window change. Exact node hits return the supplied sample. §4.6.4, eqs. (45–46), pp. 504–505. | [Trace resampler](../examples/trace_resampler.cpp) |
| Encode multiple erasure-code shards over a fixed grid | [`prepare_remainder_tree`](../include/polygnition/multipoint.hpp) retains products of linear factors and evaluates via monic remainders. The grid uses an exact ring. For floating data, use the prepared Horner batch evaluator. The benchmark records cancellation on clustered points. §4.6.4, p. 505. | [Erasure recovery over GF(257)](../examples/erasure_shards.md) |
| Compare noise before and after filtering the same 96-sample record | [`prepare_chirp_points`](../include/polygnition/chirp.hpp) retains the chirp spectrum and computes the requested bins by padded radix-two convolution. The example reads the synthetic sensor trace shipped with the toolbox. §4.3.3, ex. 16, p. 318, answer p. 634. | [Noise power by frequency](../examples/sensor_spectrum.cpp) |

The fast product and transform plans are explicit. The direct convolution,
ordinary floating-point batches and small-degree evaluators remain useful
baselines. Karatsuba reorganizes floating-point sums, FFT products round even
with integer inputs, and fixed-size exact factoring can exceed its checked
working range. The remainder tree currently uses schoolbook monic division.
The quasi-linear multipoint bound in §4.6.4, p. 505 also requires fast division.

## Measurements on the two native targets

Each cell divides the time of the first method by the time of the second.
A value above 1 means the second method was faster. The columns use the
Intel Core i7-8850H on macOS and the AMD Ryzen 7 6800U on Linux. Each entry
is the median ratio from three native-build runs with C++23 and
`-O3 -march=native`. Grid application excludes retained-plan construction.
The 64-node grid uses arithmetic modulo 2³². The erasure encoder uses GF(257).

| Workload and methods | Intel GCC 15.2 | Intel Apple Clang 17 | AMD GCC 15.0.1 | AMD Clang 20 |
| --- | ---: | ---: | ---: | ---: |
| 2,048 × 2,048 taps, direct / Karatsuba | 3.35× | 2.19× | 3.22× | 2.12× |
| 2,048 × 2,048 taps, direct / FFT | 6.46× | 1.54× | 11.46× | 4.37× |
| 96 frequency bins, direct / Bluestein | 4.63× | 0.62× | 6.79× | 1.34× |
| 32 changing samples, Newton / barycentric | 9.22× | 6.98× | 3.57× | 2.88× |
| 64 exact nodes, Horner / remainder tree | 0.96× | 1.07× | 0.30× | 0.29× |
| 128 erasure shards from 64 symbols over GF(257), Horner / remainder tree | 2.49× | 2.58× | 2.87× | 2.79× |
| 13 filter taps, padded / finite quotient | 11.33× | 2.79× | 16.95× | 8.32× |
| Inverse calibration at one point, quadratic formula / retained series | 1.44× | 1.71× | 2.50× | 3.46× |
| Jump weights, fast doubling / residue powering | 0.34× | 1.01× | 0.37× | 0.68× |
| Recover two filter sections, Kronecker / Hensel | 14.82× | 19.26× | 9.71× | 10.08× |

At 2,048 double coefficients the product probe compares every output
against long-double convolution. For clustered real nodes near one,
a remainder tree for x⁶⁴ amplifies cancellation while Horner stays
within 1.5e−15 absolute error. The public tree accepts exact domains.
For the 128-shard GF(257) workload, retaining the tree pays off on all four builds.
A chirp plan preserves a nonbinary frequency grid, but its speed depends
on the compiler and frame length. These measurements leave automatic
dispatch with its existing strategies.

Configure with `-DBENCHMARK=ON` and build `dense_workloads_probe`,
`series_residue_probe` and `exact_algebra_probe` explicitly to reproduce
the comparisons. The probes also report product errors, calibration
accuracy, changing versus fixed interpolation tables, and setup versus
application costs.

### Comparison with the sibling implementation

The common APIs were measured against `experiment/composable-evaluation`
at `fabe761b5`. Both header sets compiled the same translation unit with
`-O3 -march=native`. Twelve alternating pairs used the same 512 varying
inputs and produced bit-identical checksums. Each cell gives median
nanoseconds per operation as **sibling → merged**.

| Operation | Intel GCC 15.2 | Intel Apple Clang 17 | AMD GCC 15.0.1 | AMD Clang 20 |
| --- | ---: | ---: | ---: | ---: |
| Order-12 dense Taylor division | 251.8 → 250.3 | 193.8 → 190.4 | 127.9 → 128.0 | 58.2 → 58.2 |
| Prepare a varying 40-bit recurrence jump | 245.2 → 250.7 | 184.5 → 175.4 | 140.1 → 141.2 | 108.5 → 108.3 |


Constructing the accumulator from its scalar identity inside the shared
binary-power loop gives both Clangs the same hot-loop instructions as the
sibling residue implementation. AMD GCC measured about 1 ns more per jump.
Timing differences for applying an already prepared value were small on AMD
and more variable on the Intel host.

The complete suite passed all 44 tests on Intel macOS with GCC 15.2,
Apple Clang 17 and LLVM Clang 24, and on AMD Linux with GCC 14.2,
GCC 15.0.1 and Clang 20.1. The suite includes the generated-code contracts.
The [compiler compatibility guide](compiler-compatibility.md) extends this
check to individual GCC and LLVM point releases.
The existing 79-case GCC regression harness compared the pre-audit
`dev` tip (`67a43ca2b`) with these headers. Across eleven paired samples
per case, the geometric mean of the new-to-old timing ratios was
0.9997 on Intel and 0.9998 on AMD. The largest individual
median ratio was 1.012 on Intel (`batch_complex_split_12`) and 1.004 on AMD.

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

| TAOCP vol. 2, printed page | What polygnition implements | Main code |
| --- | --- | --- |
| §4.6, pp. 418–419 | Dense storage has a fixed extent. Leading zeros can lower the mathematical degree. `effective_degree` returns −1 for the zero polynomial, and `trim` can shorten a static polynomial. | [`effective_degree`](../include/polygnition/poly.hpp#L1800) · [`trim`](../include/polygnition/arithmetic.hpp#L632) |
| §4.6, eq. (4), p. 418 and §4.7, eq. (2), p. 525 | The same coefficient convolution gives a full dense product or just the coefficients through the Taylor order. | [`graded_convolution`](../include/polygnition/arithmetic.hpp#L223) |
| §4.6.1, Algorithm D, p. 421 | `divide` normalizes each leading term. `divide_monic` uses identity normalization over a ring, and `remainder_monic` omits the quotient output. | [`reduce_polynomials`](../include/polygnition/arithmetic.hpp#L506) |
| §4.6.3, p. 461 and §4.6.4, ex. 43, p. 519 | Fixed powers use binary squaring. Finite geometric sums carry both the power and partial sum along a binary addition chain. | [`variable_power`](../include/polygnition/poly.hpp#L1492) · [`geometric_block_for`](../include/polygnition/geometric_sum.hpp#L42) |
| §4.6.4, eq. (2), p. 486 and ex. 3, p. 515 | Seeded Horner traverses dense coefficients from highest degree down. Nested polynomial coefficients enable multivariate Horner. | [`horner_indexed`](../include/polygnition/poly.hpp#L1390) · [`evaluate_multivariate`](../include/polygnition/poly.hpp#L1283) |
| §4.6.4, eq. (3), p. 487 | **Real coefficients at a complex point.** `knuth` reduces to two real accumulators and reconstructs `a*z + b`. `knuth_unit_circle` uses the same recurrence with squared norm one. Complex coefficients at a **real** point use ordinary evaluation, e.g. Horner on both components. | [`knuth_split_components_indexed`](../include/polygnition/poly.hpp#L1549) · [Complex-coefficient/real-point test](../tests/test_evaluation.cpp#L1019) |
| §4.6.4, eq. (4), pp. 487–488 | Even/odd chains share work at `x` and `−x`. Dorn generalizes this to exponent classes modulo `K`. Estrin uses the separate pairwise tree illustrated on p. 488. | [`evaluate_opposite_points`](../include/polygnition/structured.hpp#L137) · [`evaluate_dorn_as`](../include/polygnition/poly.hpp#L1869) · [`estrin_blocks`](../include/polygnition/poly.hpp#L1889) |
| §4.6.4, eq. (7), p. 489 and ex. 2, p. 515 | Horner substitution at `x + ε`, retaining the requested Taylor coefficients, gives the value and normalized derivatives. | [`truncated_shift_composition`](../include/polygnition/poly.hpp#L1306) · [`series_expansion`](../include/polygnition/taylor.hpp#L252) |
| §4.6.4, eqs. (9–10), p. 490 | Motzkin quartic evaluation uses a prepared quadratic in the argument. The implementation checks representability and cancellation before automatic selection. | [Coefficient preparation](../include/polygnition/detail/motzkin.hpp#L30) · [`evaluate_motzkin_as`](../include/polygnition/poly.hpp#L1851) |
| §4.6.4, Theorem E, eqs. (20–23), pp. 493–494 | Knuth–Eve preparation shifts the polynomial, extracts its odd coefficients, and uses caller-supplied real roots to form a chain of quadratic factors. The caller chooses the shift and root order. | [`knuth_eve_odd_part`](../include/polygnition/knuth_eve.hpp#L126) · [`preprocess_knuth_eve`](../include/polygnition/knuth_eve.hpp#L158) |
| §4.6.4, eqs. (42–44), pp. 503–504 | In-place divided differences prepare the Newton coefficients. Nested multiplication with factors `x − node[i]` evaluates them in that basis. | [`preprocess_newton`](../include/polygnition/newton.hpp#L39) · [Newton evaluator](../include/polygnition/newton.hpp#L89) |
| §4.6.4, pp. 487–488, ex. 14, p. 516 and §4.3.3, eq. (35), p. 305 | On a cyclic orbit, reduction modulo `tᴺ − xᴺ` gives one short polynomial. A positive-exponent radix-two DFT evaluates the reduced, scaled coefficients for power-of-two lengths. Other lengths use direct evaluation. | [`remainder_binomial`](../include/polygnition/structured.hpp#L106) · [`cyclic_transform`](../include/polygnition/cyclic.hpp#L25) |

Several evaluation alternatives already have experimental results below,
including forward differences on an arithmetic grid (§4.6.4, eqs. (5–6),
p. 488) and the Shaw–Traub full shift (S1–S4, p. 489). The specialized
value-and-first-derivative procedure D1–D4 on that page is a separate
candidate. Likewise, the quartic-tail and Pan sextic probes do not establish
how the cubic-solve preparations of eqs. (11–12), p. 491, would behave.
Knuth counts exact operations (p. 485). A change to automatic dispatch here
also needs floating-point error and timing measurements at the intended degree.
[Experimental decisions](#experimental-decisions)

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
such as reduction modulo `x^m - 1`. The cyclic evaluator specializes binomial
reduction and the forward transform. The ordinary product uses direct convolution. Explicit Karatsuba and FFT
products cover larger balanced inputs. [Cyclic evaluation](cyclic.md)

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

The three-product complex exercise (§4.6.4, ex. 41, p. 519) separates operand preparation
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

## Verification of the original evaluation experiments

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
