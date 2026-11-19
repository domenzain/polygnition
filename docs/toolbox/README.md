# The polynomial toolbox, measured

These plots separate three decisions: **which representation to retain, which
algebra to evaluate in, and which recurrence to schedule**. A polynomial's degree
alone cannot answer all three. The examples below use the existing public API;
the CSV generators and plotting script are checked in alongside the figures.

## Degree, type, and evaluation domain

The checked-in run uses an Intel Core i7-8850H, GCC 15.2, `-O3 -march=native`,
and the Coffee Lake target profile (`POLYGNITION_TARGET_PROFILE=1`), with fast
math disabled. Changing the target profile can change automatic scheduling.

![Relative throughput across degrees, types, and domains](figures/performance.svg)

Each cell is Horner's median time divided by the strategy's median time. Values
above one are faster. The same generated coefficients and input buffer are used
for every strategy in a degree/type/domain group. Coefficients are real `float`
or `double`; the complex panels change the **argument type**, retaining real
coefficients so that Knuth's recurrence applies. Float and double start from the
same generated values and round them to their respective types.

Automatic preparation uses `for_throughput_argument<X>` to select a throughput
plan. Explicit strategies use `prepare(strategy, p)` and their default batch
plans. The chart therefore compares complete public API choices, including their
scheduling, rather than isolating recurrence arithmetic. The unit-circle method
additionally accepts the caller's knowledge that the argument has unit norm.
A dash means inapplicable and a dot means unsampled: complex Estrin and Dorn are sampled
only at degrees 2 and 128; ordinary and unit-circle Knuth cover all shown degrees
where applicable. A blank cell is no evidence that a method is slower.

![Absolute throughput and variation](figures/throughput.svg)

Absolute cost gives the ratios context. The dashed curve is the fastest **tested**
choice, not a claim of optimality; its candidate set changes where complex tree
methods were not sampled. The vertical bars are the minimum and maximum of seven
repeats. Narrow wins inside that spread should not drive a dispatch policy change.

The workload is 128 calls per repeat to a prepared evaluator on the same
4,096-element buffer, with varying points inside each call. Preparation, input
generation, reference checks, and output reduction are outside the clock. This
measures cached batch throughput, not one-point latency, preparation break-even,
cold-cache streaming, or compile time. Only one deterministic coefficient set is
sampled per degree, so these plots describe this workload rather than tuning the
library from a single run. See [the recorded environment](data/environment.json)
and [the raw measurements](data/performance.csv).

The degree-128 complex-float cost increase is visible in both absolute and
relative plots. Its size is a measurement of this compiled batch path, not a
prediction from multiplication counts; the plots do not identify its compiler
or scheduling cause. The unit-circle strategy keeps a much lower cost there.

## Representation controls cancellation

![Accuracy of expanded versus centered repeated-root polynomials](figures/conditioning.svg)

For `p(x) = (x - 1)^N`, the expanded binomial coefficients are exactly representable
at these degrees. Their evaluation near one still subtracts large nearly equal
terms to produce a tiny result. Rearranging the dependency tree can change where
accuracy is lost; compensated Horner can postpone the loss. Evaluating `y^N` at
`y = x - 1` avoids that expanded-basis cancellation using ordinary Horner.

The reference uses the **represented input**, not an ideal decimal input. The
sampled nonzero offsets are binary powers; their factored reference values fit
in long double. Samples at the exact root have undefined relative error and are
omitted. The shaded float region has no representable input strictly between one
and the next float. Centering also has a range limit: high-degree float results
can underflow to zero, so even the centered curve can eventually lose every
relative digit. The chart caps displayed digits at the type precision and
respects the reference floor; a capped curve does not establish correct rounding
for arbitrary inputs.

![Retained Newton form and division-free geometric sums](figures/representations.svg)

The shifted cubic is `1 + t + t^3`, with `t = x - 1,000,000`. Keeping its Newton
nodes retains small local differences. Expanding first produces large
coefficients that lose information when rounded; compensated evaluation then
accurately evaluates a polynomial that has already changed. The error here is
against the original shifted cubic. The exported evaluation bounds cover the
stored representation, **not** interpolation or expansion error.

For `1 + x + ... + x^255`, the direct quotient `(x^256 - 1)/(x - 1)` introduces
cancellation near one and becomes `0/0` at one. `geometric_sum<256>` combines a
power and a sum by binary decomposition without division. Horner is also stable
on these positive inputs; this accuracy chart does not claim that the binary sum
always has smaller error. Values below the long-double reference floor are
plotted at that floor. The quotient probe forms its numerator power by repeated
multiplication, so changing the power implementation can change its curve.

## Share work across structured point sequences

[Cyclic simultaneous evaluation](../cyclic.md) generalizes the opposite-point
pair to `x*ω^k`. The new measurements compare shared binomial reduction and a
small Fourier transform against the fastest applicable independent evaluator,
including tuned batching and unit-circle Knuth. They also report accuracy at
the actual rounded points.

![Cyclic simultaneous evaluation speedup](figures/cyclic_speedup.svg)

## Grading controls which coefficients exist

![Full polynomial versus Taylor composition costs](figures/grading.svg)

Both paths evaluate the same outer polynomial with the same Horner/FMA fold.
With a polynomial argument of degree `M`, full composition retains degree `N*M`.
With a `taylor_series` argument of order `M`, the algebra discards terms beyond
that order at each step. The retained coefficients are checked against the full
composition.

At `N=32, M=2`, the dense kernels perform **3,072 versus 192 scalar products**.
That factor of 16 is an arithmetic-count comparison, not a speedup measurement.
The probe uses a counting scalar and a monomial argument to keep integer
coefficients bounded; the runtime dense kernels still visit its zero coefficients.
At very small outer degrees the fixed-width Taylor fold can cost more than full
composition. Grading pays when it avoids enough unwanted terms.

This is why Taylor truncation belongs in the algebra and its FMA operation.
It should not require a second hand-written version of every evaluator.

## Applied example: a causal sensor smoother

A sensor stream needs a cheap noise smoother, a predictable delay, and a way to
inspect attenuation before choosing a sampling or decimation scheme. Cascade two
three-sample averages:

```cpp
#include <polygnition/arithmetic.hpp>

namespace poly = polygnition::polynomial;
constexpr auto average = poly::literal<1.0/3, 1.0/3, 1.0/3>();
constexpr auto filter = average * average;
// H(z) = (1 + z + z²)² / 9, with z = exp(-iω).
```

The [complete runnable example](../../examples/sensor_filter.cpp) uses this same
filter throughout. Its [companion explanation](../../examples/sensor_filter.md)
spells out coefficient order and boundary conventions.

| Application question | API fragment | Why it belongs here |
| --- | --- | --- |
| What does cascading do? | Static literals and polynomial multiplication | Convolution of the taps is multiplication of the transfer polynomials. |
| What response does the filter have? | `prepare(knuth_unit_circle, ...)` and split-complex batches | The frequency grid explicitly supplies the unit-circle relation. |
| How does it compare with one average? | `geometric_sum<3>` | The boxcar has equal coefficients, so the sum's structure is available directly. |
| What survives a two-phase split? | `residue_coefficients<2, 0/1>` | Even and odd taps reconstruct `E(z²) + z O(z²)`. |
| What enters the opposite alias band? | `evaluate_opposite_points` | Shared residue evaluation gives both `H(z)` and `H(-z)`. |
| How much delay does it introduce? | A complex `dual` passed through Horner | Supplying `dz/dω = -i z` gives `dH/dω`, then delay is `-Im((dH/dω)/H)`. |
| Does ordinary evaluation meet its estimate? | `error_bound(horner, ...)` | A separate long-double power sum checks the stored coefficients at the actual rounded point. |
| What changes with periodic boundaries? | Multiplication and `remainder_binomial<4>(..., 1.0)` | Reduction modulo z⁴−1 implements four-point circular convolution and is checked against a direct sum. |

![Filter response and group delay](figures/sensor_response.svg)

The cascade doubles the attenuation in decibels relative to one average and has
a two-sample group delay wherever its response is nonzero. The zero at `2π/3`
makes the delay quotient undefined; the plot shows the limiting delay with an
open marker. The opposite-point curve exposes the alias-band response. The
specialized recurrence uses a unit-norm promise, while computed sine and cosine
coordinates only satisfy it to rounding accuracy. The example measures that
small discrepancy and checks its response independently.

![Causal smoothing, aligned reference, and residuals](figures/sensor_trace.svg)

On this deterministic trace, noise-only RMS falls from **0.027045 to 0.014162**
(about 48%). That is measured by filtering the known clean and noisy traces and
subtracting their outputs. The larger residual around the pulse is smoothing
distortion; aligning the clean reference by two samples does not remove it.
The time-domain plot starts with zero history. The circular-convolution check
uses periodic boundaries as a separate model, rather than silently wrapping
the plotted trace.

Only the used feature headers are included by the example. The atlas introduces
no new dependency or umbrella include into the library.

## Reproduce and inspect

Build with a C++23 compiler supported by the library, CMake, and Ninja. Enable the
benchmark targets explicitly; they do not require Google Benchmark. The atlas
generators are excluded from the default build, even with `BENCHMARK=ON`:

```sh
cmake -S . -B build-atlas -G Ninja -DBENCHMARK=ON -DENABLE_TESTING=ON
cmake --build build-atlas --target toolbox_landscape toolbox_accuracy toolbox_grading polygnition_sensor_filter
mkdir -p output/toolbox-atlas
./build-atlas/benchmark/toolbox_landscape > output/toolbox-atlas/performance.csv
./build-atlas/benchmark/toolbox_accuracy output/toolbox-atlas/accuracy
./build-atlas/benchmark/toolbox_grading > output/toolbox-atlas/grading.csv
./build-atlas/examples/polygnition_sensor_filter output/toolbox-atlas/applied
uv run --with matplotlib python benchmark/plot_toolbox.py --data output/toolbox-atlas --output output/toolbox-atlas/figures
```

Run the timing probe on an otherwise idle machine. Strategies run in fixed order,
so thermal or clock drift can bias later rows despite repeated samples; the
results should be checked with independent runs before tuning. The source records compiler,
CPU, effective feature flags, type widths, seed, batch size, repeat count,
checksum, and maximum spot-check error. A loose degree/type-scaled tolerance
checks the first 64 outputs of each row; the raw maximum errors are retained.
The separate accuracy datasets state their reference floors. The checked-in environment additionally
records the exact compile commands and target profile. `--quick` and `--medium`
are shorter smoke measurements, not substitutes for the plotted full run.

To redraw the checked-in data alone, run `uv run --with matplotlib python benchmark/plot_toolbox.py`.
Every figure is available as editable SVG and a PNG preview. The generators are
[toolbox_landscape.cpp](../../benchmark/toolbox_landscape.cpp),
[toolbox_accuracy.cpp](../../benchmark/toolbox_accuracy.cpp), and
[toolbox_grading.cpp](../../benchmark/toolbox_grading.cpp); rendering lives in
[plot_toolbox.py](../../benchmark/plot_toolbox.py).
