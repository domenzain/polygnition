# Filters, calibration and recurrence jumps

## Recover a digital filter’s impulse response

A one-pole smoother with coefficient 0.75 obeys
`y[n] = 0.25 u[n] + 0.75 y[n-1]`. For zero initial state, its impulse
coefficients are the Taylor coefficients of `0.25 / (1 - 0.75q)`, where
each power of `q` represents one sample of delay.

```cpp
#include <polygnition/taylor.hpp>
namespace p = polygnition::polynomial;

constexpr auto h = p::series_quotient<12>(0.25, p::literal<-.75, 1.>());
static_assert(h.coeff(0) == .25 && h.coeff(3) == 27./256);
```

The finite denominator determines the requested prefix. The quotient
recurrence in Knuth §4.7, p.525, eq.3 uses at most one product per tap here,
or two for a two-pole filter. For measured Taylor prefixes, ordinary division
limits the output to the shorter known order. A scalar numerator, including
one for a reciprocal, can use the denominator's full order. The denominator
constant must be a unit. For real and complex fields it must be nonzero, for
signed integers it must be ±1, and for an unsigned word it must be odd.
Unsigned arithmetic then takes place modulo the word size's power of two.

## Recover a physical signal from voltage

Suppose a calibrated detector produces `v = 2s - s²/2` near its dark point.
The zero constant locates that point, and the nonzero slope selects its local
inverse. A fifth-order calibration can be prepared once for a stream of
voltages. Its coefficients are normalized derivatives with respect to voltage.

```cpp
#include <polygnition/series.hpp>
namespace p = polygnition::polynomial;

constexpr p::taylor_series<double, 5> s{0, 0, 0, 0, 1, 0};
constexpr auto voltage = 2.0*s - .5*s*s;
constexpr auto calibrated_signal = p::revert_series(voltage);
static_assert(calibrated_signal.coeff(1) == .5 && calibrated_signal.coeff(2) == 1./16.);
static_assert(voltage(calibrated_signal) == s);
auto estimate = calibrated_signal(.1);
```

Knuth’s Algorithm N (§4.7, pp.529–530) doubles the number of correct
coefficients using substitution, differentiation and series division.
This example also has an independent reference `v/(1+sqrt(1-v/2))`.
The inverse series is local. Accuracy at a voltage of interest depends on
both its distance from the dark point and the retained order.

If the fraction transmitted through an optical path is `1-s`, its optical
depth is `-series_log(1.0-s)`. Apply `series_exp(-depth)` to recover
transmission, or `series_power(1.0-s, 0.5)` to predict transmission through
half the original path. These fixed-order real recurrences follow §4.7, p.526,
eq.9 and p.533, exercise 4. Exponential requires constant zero. Logarithm
and real power require constant one. A positive nonunit transmission can be
factored into its scalar baseline times a normalized series. Coefficient
arithmetic uses the input floating type and the computed results must fit it.

## Jump ahead in a run-length constrained encoder

The number of binary strings of length `n` that never contain two consecutive
ones satisfies `c[n+2] = c[n+1] + c[n]`, with initial counts 1 and 2. Reduce
`x^n` modulo `x²-x-1` to obtain two weights. They apply to any pair of initial
counts, so the same jump can be reused across boundary conditions.

```cpp
#include <cstdint>
#include <polygnition/modulo.hpp>
namespace p = polygnition::polynomial;
using word = std::uint32_t;
constexpr auto x = p::modulo(p::literal<word{1}, word(-1), word(-1)>());
constexpr auto w = p::power(x, 1000000000000ULL);
constexpr word count_low_word = w.coeff(0) + word{2} * w.coeff(1);
```

The unsigned result is the low 32 bits of the exact count. A modulus of degree
`d` retains `d` coefficient slots and requires a leading coefficient of one.
The nonnegative power costs O(d² log n) arithmetic operations with direct
multiplication, as in §4.6.3, exercise 26 and its answer on p.695. Binary
powering in an approximate floating quotient ring can accumulate roundoff.
For signed machine integers, the intermediate product and reduction coefficients
must be representable. Use an unsigned coefficient for arithmetic modulo a word.

## Reproduce the comparisons

```shell
cmake -S . -B build-bench -G Ninja -DBENCHMARK=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --target series_residue_probe
./build-bench/benchmark/series_residue_probe
```

The probe checks 13 filter taps against analytic partial fractions, compares
discounted finite sums to the independent recurrence, and measures the
truncation against the infinite transfer function. It checks the sensor’s
series against the quadratic solution and validates encoder weights against
integer stepping and independent fast doubling at trillion-sample horizons.
Pass `--check-only` to run the numerical checks alone. Timing rows report the
median, minimum and maximum nanoseconds per operation over seven repetitions,
with setup and repeated evaluation measured separately.
