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
