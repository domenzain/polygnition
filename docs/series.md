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

GCC 14 and experimental GCC 15.0 use an initialized empty member to work around
a compiler crash when reading a zero-initialized Taylor series in a constant
expression. Taylor values on these versions retain their size, alignment,
aggregate initialization and trivial copying. They lose standard layout and
trivial default construction.
