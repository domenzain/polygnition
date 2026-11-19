# Simultaneous evaluation on cyclic sequences

For points `x, x*ω, ..., x*ω^(N-1)`, with `ω^N = 1`, reduce the polynomial once
modulo `t^N - x^N`. Every point has the same N-th power, so evaluating that
remainder gives the same values in exact arithmetic.

This generalizes the even/odd decomposition used by
`evaluate_opposite_points`. The specialized reduction uses the existing residue
Horner folds directly; it does not construct a quotient or run dense division.

## Three constituent operations

Write

```text
P(t) = Q₀(tᴺ) + t Q₁(tᴺ) + ... + tᴺ⁻¹ Qₙ₋₁(tᴺ).
a    = xᴺ
R(t) = Q₀(a) + t Q₁(a) + ... + tᴺ⁻¹ Qₙ₋₁(a)
bᵣ   = xʳ Qᵣ(a)
P(xωᵏ) = Σᵣ bᵣ ωᵏʳ.
```

The implementation keeps these operations separate:

1. **Fold the residue coefficients.** `remainder_binomial<N>(p, a)` computes
   `p(t) mod (t^N-a)` through the same indexed FMA fold as Horner and opposite-point
   evaluation. For degree `D`, it uses `D+1-min(N,D+1)` FMA steps.
2. **Scale for the orbit's origin.** Multiply remainder coefficient `r` by `x^r`.
   Powers are shared, and `x^N` is skipped when the polynomial's degree is below N.
3. **Transform the reduced coefficients.** A positive-exponent discrete Fourier
   transform gives the values in increasing `k` order. Power-of-two counts use
   radix-two butterflies. Other counts use Horner on the reduced polynomial.

For power-of-two N, the work is O(D + N log N), compared with O(ND) for independent
Horner evaluations. Other counts currently take O(D + N²). These are arithmetic
costs; batching, vectorization, type, and generated code determine the measured
speedup. The library retains the same FMA and coefficient-embedding mechanisms
for scalars and Taylor jets.

`remainder_monic(p, divisor)` is also available when only the remainder of a
monic division is needed. It shares the existing division kernel while
avoiding construction of the quotient object. The sparse binomial
route above avoids dense division altogether. The division view connects to
[Moenck and Borodin's polynomial-evaluation work](https://doi.org/10.1145/800152.804900).

## API

```cpp
#include <polygnition/cyclic.hpp>

namespace poly = polygnition::polynomial;
constexpr auto p = poly::literal<1.0, 2.0, 3.0, 4.0, 5.0>();

auto circle = poly::prepare_cyclic_points<16>();
auto values = circle(p);                         // P(ω^k), origin x = 1
auto rotated = circle(p, std::complex<double>{0.7, 0.2});

// Supply an exact fourth root, including the desired orientation.
constexpr auto four = poly::prepare_cyclic_points<4>(std::complex<double>{0, -1});
auto quadrants = four(p, 0.5);                   // 0.5, -0.5i, -0.5, 0.5i

// One-shot form when retaining the roots is unnecessary.
auto opposite = poly::evaluate_cyclic_points<2>(p, 0.5, -1.0);
auto remainder = poly::remainder_binomial<2>(p, 0.25);
```

`prepare_cyclic_points<N, float>()` selects single-precision complex roots; the
convenience factory defaults to double. It computes each root independently and
keeps cardinal roots exact, avoiding accumulated radial drift from repeatedly
multiplying one rounded root. The plan owns its root table, uses no dynamic
allocation, and can be reused across both polynomials and orbit origins. Its
root-table storage is `N*sizeof(Root)` bytes.

The no-origin form `circle(p)` passes the exact scalar one. For real
coefficients, the binomial remainder is then computed as real coefficient sums;
complex arithmetic starts at the transform. A rotated orbit `circle(p, z)`
usually needs complex residue folds as well.

The explicit-root factory is `constexpr` and also accepts exact rings, such as
modular arithmetic. The caller supplies a primitive N-th root and commuting
coefficient/point arithmetic. Radix-two butterflies additionally need the
half-turn identity `ω^(N/2) = -1`; this follows over fields but does not follow
from primitivity over every ring. These algebraic relations are caller promises.
The floating-point convenience roots satisfy them approximately.
Results use the joined coefficient, argument, and root algebra. The default
complex-root factory therefore returns complex values even for N=1; pass a
real root explicitly when a real result is wanted.

Taylor arguments and Taylor coefficients keep their truncation order:

```cpp
#include <polygnition/taylor.hpp>

auto origin = poly::dual<std::complex<double>>{
    std::complex<double>{0, -1}, std::complex<double>{1, 0}};
auto responses = circle(p, origin);
// responses[k].derivative<1>() differentiates P(origin * ω^k).
```

The feature is opt-in through `cyclic.hpp`; ordinary polynomial and batch
selection are unchanged.

## Applied use: all alias bands of a decimator

The [sensor-filter example](../examples/sensor_filter.cpp) checks the response
at `z` and `-z` when discussing downsampling by two. Downsampling by N has N
alias bands, with responses `P(z*ω^k)`. The same FIR polynomial therefore gives
a natural use for the whole cyclic sequence. A dual origin also carries the
frequency derivative through every residue fold and butterfly:

```cpp
using C = std::complex<double>;
constexpr auto boxcar = poly::literal<1.0/3, 1.0/3, 1.0/3>();
constexpr auto smoother = boxcar * boxcar;        // cascade convolves taps
auto bands = poly::prepare_cyclic_points<8>();
double theta = 0.2;
C z = std::polar(1.0, -theta);
auto origin = poly::dual<C>{C{0, -1} * z, z};    // dz/dθ, then z
auto response = bands(smoother, origin);
auto value = response[3].derivative<0>();
auto slope = response[3].derivative<1>();
// At nonzero responses, group delay = -imag(slope / value).
```

Index `k` corresponds to frequency `theta - 2πk/N`, modulo `2π`. This evaluates
the alias-band responses; the downsampling operation still combines bands
according to the input spectrum. A long FIR can amortize the transform across
many coefficients. The five-tap smoother here explains the API; the measurements
below show why short filters need not benefit from sharing.

## Measured speed and accuracy

![Cyclic speedup against the fastest independent path](toolbox/figures/cyclic_speedup.svg)

Each cell compares shared cyclic evaluation against the **fastest measured
independent path**: separate Horner calls, separate automatic calls, automatic
batching, and explicit unit-circle Knuth batching when that relation applies.
A value below one means a slowdown. N=3 demonstrates the direct DFT fallback.
These speed ratios do not imply equal accuracy; the second chart compares
errors for the same inputs.

For **degree 256 and N=32**, this run measured:

| Coefficients | Point sequence | Best independent, ns/point | Cyclic, ns/point | Speedup |
|---|---|---:|---:|---:|
| double | Interior circles | 567.55 | 91.69 | **6.19×** |
| double | Roots of unity, x=1 | 133.39 | 48.51 | **2.75×** |
| double | Rotated unit circles | 133.21 | 83.68 | **1.59×** |
| float | Interior circles | 503.05 | 237.35 | **2.12×** |
| float | Roots of unity, x=1 | 65.61 | 42.08 | **1.56×** |
| float | Rotated unit circles | 52.99 | 202.35 | **0.26×** |

The winning independent baseline is automatic batching for the interior cases
and explicit unit-circle Knuth batching for the other four. Shared work wins
most clearly when many coefficients feed enough output points. A large
transform on a short polynomial can lose badly: for degree 8, float, N=32 on
the canonical grid, the measured ratio is only 0.03×. Knowing `x=1` changes the
cost of the residue folds, but does not remove transform overhead.

The run covers degrees 8, 32, 128, and 256; N=2, 3, 4, 8, 16, and 32; float and
double real coefficients; and three structured domains: the canonical roots
of unity (`x=1`), interior circles, and rotated unit circles. A canonical call
evaluates one N-point grid; the other calls visit 128 different orbit origins.
Every method in a cell writes the same number of outputs. The panels therefore
also differ in batch size, not only the origin's algebraic properties.
Seven samples rotate the method order. The independent paths receive already materialized points,
so their timings include no point-generation cost. Both sides retain their
plans and reuse buffers; setup, reference checks, and output reduction are
outside timing.
Interior radii range from 0.25 to 0.90. The compiler is GCC 15.2 with
`-O3 -march=native` on an Intel Core i7-8850H; no fast-math flags are used.
The canonical kernel recomputes its coefficient sums on every timed call;
opaque calls and memory barriers prevent reuse of a previously computed answer.

![Accuracy measured at the same rounded points](toolbox/figures/cyclic_accuracy.svg)

Every output is checked against a separate long-double power sum at its actual
rounded point. The raw maximum errors and residuals of the root identities are
retained. Floating-point cyclic reduction reorders arithmetic and uses an
approximate algebraic relation, so it need not match independent evaluation
bit-for-bit. The accuracy chart displays measured absolute errors, rather than
claiming an error certificate. Coefficient scale and conditioning still matter.
Forming `x^N` and scaling by powers of `x` can also overflow or underflow even
when another evaluation order stays in range. The sampled radii are at most one;
this run does not characterize large-radius range limits.
Leading-zero padding does not remove that risk: a stored cubic `{0,0,0,1}` at
`x=1e200` can produce NaNs through `0*infinity` in the shared square, while
ordinary Horner still returns one. Near cancellation, rounded root identities
can also cause large relative errors. Use independent evaluation when these
range or accuracy requirements outweigh the shared work.

The environment and exact commands are in
[cyclic_environment.json](toolbox/data/cyclic_environment.json); raw measurements
are in [cyclic_points.csv](toolbox/data/cyclic_points.csv). These results are for
one machine and one deterministic coefficient set per degree.

## Reproduce

```sh
cmake -S . -B build -G Ninja -DENABLE_TESTING=ON -DBENCHMARK=ON
cmake --build build --target cyclic_points_probe
./build/benchmark/cyclic_points_probe --check-only
mkdir -p output
./build/benchmark/cyclic_points_probe > output/cyclic_points.csv
uv run --with matplotlib python benchmark/plot_cyclic_points.py --data output/cyclic_points.csv
```

The probe is excluded from default builds. Its
[source](../benchmark/cyclic_points_probe.cpp) reports per-point medians and
min/max samples, the seed, point counts, plan size, and accuracy diagnostics.
The [tests](../tests/test_cyclic.cpp) cover independent power sums, exact modular
roots, Taylor grading, constants, degree boundaries, and agreement with monic
reduction and opposite-point evaluation.
An [optimized regression fixture](../tests/test_cyclic_optimized.cpp) also
distinguishes the original GCC 15 SLP failure from the corrected butterfly.
