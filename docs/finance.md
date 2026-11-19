# An option book that compiles into its stress test

A desk has a hedged option inventory and needs to sweep spot/volatility stresses
whenever a position, hedge, or stress assumption changes. Full revaluation costs
one pricing call per position per scenario. A delta–gamma approximation is cheap,
but can miss material losses once volatility moves with spot.

This example builds a reusable polynomial price surface, aggregates positions,
adds a spot hedge, and substitutes a stress trajectory. The resulting valuation
kernel reads **29 doubles (232 bytes)**, independent of the number of positions.
It retains nonlinear risk beyond the second-order approximation.

A five-point stress report alone would not justify this machinery. The intended
workload is a reusable risk bucket inside a larger scenario engine, or repeated
sweeps across many candidate stress paths. For example, 1,000 underlying buckets
and 65,537 scenario identifiers require 65.5 million bucket valuations per
refresh. Each bucket can have its own coefficients and path; the caller owns
scenario generation and alignment across buckets. The benchmark isolates one
such valuation kernel, without claiming to measure that whole system.

The implementation is split into a readable [model](../examples/option_stress.hpp),
a [worked example and accuracy checks](../examples/option_stress.cpp), and an
opt-in [benchmark](../benchmark/option_stress_probe.cpp). It uses only C++23 and
the library; there is no financial-data feed or extra dependency.

## The financial question

The synthetic inventory contains 32 European calls and puts on one underlying.
Strikes span $80–$120; remaining maturities span 0.75–2 years. Each position has
25–55 contracts with a 100-share multiplier; two out of three positions are
short. The initial spot is $100, volatility is 25%, the continuously compounded
rate is 3%, and dividends are zero. A cash-equity hedge neutralizes the initial
spot delta and then stays fixed throughout the stress.

The reference valuation is Black–Scholes:

\[
 C=S\Phi(d_1)-Ke^{-rT}\Phi(d_2),\qquad
 P=Ke^{-rT}\Phi(-d_2)-S\Phi(-d_1),
\]
\[
 d_1=\frac{\log(S/K)+rT}{\sigma\sqrt T}+\frac{\sigma\sqrt T}{2},
 \qquad d_2=d_1-\sigma\sqrt T.
\]

The call/put formulas and analytic Greek conventions can also be checked against
[QuantLib's Black calculator](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/blackcalculator.cpp).
This example implements the formulas directly so validation has no external
library dependency. Greek checks use separate analytic expressions, rather than
finite differences of the fitted polynomial.

Normalize the two risk factors to a small, well-conditioned interval:

\[
 S(x)=100+15x,\quad \sigma(y)=0.25+0.05y,\quad (x,y)\in[-1,1]^2.
\]

The question is: **how does the hedged book's P&L change as a spot selloff is
accompanied by a nonlinear volatility rise?** Use the family

\[
 x(t)=-t,\qquad y(t)=0.75t+0.25t^2,\qquad t\in[-1,1].
\]

At severity one, spot falls 15% and volatility rises five percentage points.
The whole trajectory stays in the fitting rectangle: `x` spans [-1,1] and `y`
increases from -0.5 to 1. Severity is a scenario coordinate, **not elapsed time**;
maturities, rates, positions and the hedge are held fixed. No probability
distribution is assigned, so these outputs are stress P&Ls, not VaR estimates.

## Why the polynomial algebra matters

For each option, sample the pricing formula at 13 × 9 Chebyshev root nodes.
A separable cosine transform constructs a degree-(12,8) tensor interpolant:

\[
 \widehat V_i(x,y)=\sum_{j=0}^{12}\sum_{k=0}^{8}a^{(i)}_{jk}T_j(x)T_k(y).
\]

`chebyshev<N>()` constructs the basis at compile time with ordinary polynomial
arithmetic, using `T_n = 2x T_(n-1) - T_(n-2)`. The runtime fitting transform
accepts either scalar samples or polynomial-valued samples. The same code first
fits volatility slices and then fits the outer spot polynomial. Sampling and
basis conversion use `long double`; the stored model uses `double` coefficients.

This applies the interpolation approach studied by
[Gaß, Glau, Mahlstedt and Mair](https://arxiv.org/abs/1505.04648) to a small,
reproducible pricing problem. Reusing such approximants for repeated portfolio
valuation is also discussed by
[Zeron Medina Laris and Ruiz](https://arxiv.org/abs/1805.00898).
Those papers motivate the architecture; their error and speed claims are not
being used as measurements or certificates for this implementation.

The stored type is literally a polynomial with polynomial coefficients:

```cpp
using vol_polynomial = poly::polynomial_t<double, 8>;
using surface = poly::polynomial_t<vol_polynomial, 12>;
```

Position quantities enter as algebra, `value = value + units * fit(option)`.
The hedge is `-differentiate(value)(0, 0) / 15` shares. Add its linear dollar
value to the surface and subtract today's value to obtain a P&L surface `pnl`.
A constant cash balance would cancel in this same-time P&L difference.

Then substitute both trajectories at once:

```cpp
constexpr auto x_path = poly::literal<-1.0, 0.0>();
constexpr auto y_path = poly::literal<0.25, 0.75, 0.0>();

auto const path = model.pnl(x_path, y_path);
static_assert(decltype(path)::degree == 28); // 12*1 + 8*2

auto const fast = poly::prepare(poly::automatic, path,
                                poly::for_throughput_argument<double>);
(void)fast(poly::batch_input(severities), poly::batch_output(values));
```

The trajectories and degrees are known at compile time. Market-dependent
coefficients are fitted, aggregated and composed at runtime, once per model or
path update. **Calling the prepared evaluator does none of that construction.**

| Library feature | Purpose in this example |
| --- | --- |
| Static literals and polynomial arithmetic | Construct Chebyshev bases and express the stress assumptions. |
| Nested coefficients | Retain independent spot and volatility risk, including cross terms. |
| Scalar/polynomial arithmetic | Aggregate long/short positions and add the cash-equity hedge. |
| Multivariate substitution | Reduce a reusable surface to a small valuation kernel for each path. |
| Differentiation | Hedge spot delta; obtain the slope and curvature of stress P&L. |
| Taylor series with polynomial coefficients | Expand in spot while keeping volatility dependence and vanna. |
| Prepared throughput evaluation | Keep the chosen strategy and execution plan across scenario batches. |
| Strategy-specific error bounds | Budget rounding error in evaluation of the stored path coefficients. |

This is useful when the surface also serves arbitrary two-factor shocks, Greeks,
and multiple stress trajectories. If only a single immutable trajectory is ever
needed, directly fitting a univariate proxy is a simpler alternative and may
need fewer samples and a lower degree. The bivariate model earns its cost through
reuse. Changing a path requires composition and preparation, without refitting
the original options while the path remains inside the validated rectangle.

## Hedged does not mean linear

`series_expansion<2>(model.pnl, 0.0)` produces a Taylor series whose coefficients
are still volatility polynomials. Its first spot derivative, divided by 15,
gives delta as a function of volatility. Differentiating that coefficient in
volatility and dividing by another 0.05 gives vanna. The second spot derivative
is divided by 15² for gamma. Volatility derivatives are converted from unit
volatility to **one percentage point** by factors 0.01 and 0.0001.

For the composed path, `series_expansion<2>(path, 0.0)` gives today's value,
directional slope, and curvature. Those are derivatives of the entire polynomial
proxy. They can also be checked against the original model's chain rule:

\[
 f'=\Delta S'+\nu\sigma',
\]
\[
 f''=\Gamma(S')^2+2\,\mathrm{vanna}\,S'\sigma'
      +\mathrm{volga}(\sigma')^2+\nu\sigma''.
\]

Here `S''=0` and the initial hedged delta is zero. The volatility and curvature
terms remain economically significant. The second-order approximation is
`f'(0)t + f''(0)t²/2`; it includes cross risk and the nonlinear path's local
curvature, so it is a stronger baseline than a spot-only delta–gamma shortcut.

The executable produces these dollar P&Ls:

| Severity | Spot | Volatility | Full polynomial | Second-order approximation |
| ---: | ---: | ---: | ---: | ---: |
| -1.0 | 115.00 | 22.50% | 5,988.75 | 7,360.45 |
| -0.5 | 107.50 | 23.44% | 19,748.79 | 20,092.86 |
| 0.0 | 100.00 | 25.00% | 0.00 | 0.00 |
| 0.5 | 92.50 | 27.19% | -52,291.54 | -52,918.13 |
| 1.0 | 85.00 | 30.00% | -132,905.30 | -138,661.53 |

At severity one, truncating to second order overstates the loss by **$5,756.23**.
The fitted path's tested discrepancy from full repricing is below $0.00004.
Preserving higher-order terms has a concrete risk-reporting benefit here.

## Accuracy checks and their scope

The CTest example checks 1,599 points over the full two-factor rectangle,
including its edges and corners, plus 1,009 severities along the stress path.
These are independent of the fitting nodes. It compares prices, delta, gamma,
vega, vanna and volga with `long double` analytic references. It also verifies
the stress chain rule, substitution agreement, Taylor derivatives, the initial
hedge, and an odd-sized batch's vector-block/remainder behavior.

Observed on the local GCC 15.2 build:

| Check | Largest observed absolute error |
| --- | ---: |
| P&L over the full rectangle | $0.00003894 |
| P&L along the trajectory | $0.00003513 |
| Delta | 0.00000745 shares |
| Gamma | 0.00001282 shares / $ |
| Vega | $0.000628 / volatility point |
| Vanna | $0.000108 / ($ spot × volatility point) |
| Volga | $0.003385 / volatility point² |
| Composed versus nested evaluation | $4.37 × 10⁻¹¹ |
| Batch versus wider-precision evaluation of stored coefficients | $2.14 × 10⁻¹¹ |
| Computed path evaluation roundoff envelope | $5.98 × 10⁻¹⁰ |

Price tolerances are one cent per whole-book scenario, not one cent per option.
Tests reject non-finite outputs explicitly. Severity validation rejects NaN,
infinity and values outside [-1,1]; the low-level polynomial remains an ordinary
unchecked algebraic object.

There are three distinct errors: financial-model error, proxy construction error
(interpolation, basis conversion, aggregation and substitution), and evaluation
roundoff. `error_bound(algorithm{}, path, 1.0)` addresses **only the last** for the
stored path and chosen evaluation strategy, under the library's floating-point
assumptions. The wider-precision comparison includes its own evaluation budget.
Held-out numerical checks are evidence for approximation accuracy, not a uniform
mathematical certificate for the whole rectangle.

The smoothness assumptions matter. Very short maturities, near-zero volatility,
discontinuous payoffs and large fitting rectangles can need domain subdivision
or a different representation. Converting high-degree Chebyshev expansions to
monomials can become poorly conditioned. Do not increase these degrees or
extrapolate without revalidating prices **and derivatives**. A production caller
would reject or reprice scenarios outside its validated model domain.

The model has a common volatility factor, constant rates and no dividend or
volatility-skew dynamics. Changing those assumptions, the remaining maturities,
or option terms requires refitting; this example rebuilds on inventory changes
as well. A cached collection of instrument surfaces could instead be reweighted
when only quantities change. None of these computations establishes agreement
with observed market prices.

## Performance: measure the reductions separately

The benchmark uses 65,537 permuted severities and five methods. All write a full
double output array. Inputs, allocation and domain checks are outside timing;
every output is checked before measurement. Invariants such as log strikes,
square-root maturities and discounted strikes are precomputed for full
Black–Scholes repricing too.

Each method is warmed, calibrated to at least 30 ms per sample, and timed in
rotating order across seven rounds. The report contains median, minimum, maximum
and a consumed checksum. An optimizer barrier preserves every completed output;
the checksum reduction happens outside timing. Ordinary Horner is allowed the
compiler's normal auto-vectorization and FMA contraction. There is no timing
threshold in CTest.

The [saved run](finance-results.txt) on 2026-09-06 used GCC 15.2.0, macOS x86-64, `-O3 -march=native`, AVX2/FMA,
and target profile 1 (Coffee Lake). Automatic preparation chose Dorn-4, with one
logical lane and unroll one. This particular winning plan exposes independent
arithmetic chains within a scenario; the result is not a claim that automatic
selection always chooses SIMD. Explicit batch Horner also exercises the
library's batch machinery.

| Method | Median ns / whole-book scenario | Million scenarios / second |
| --- | ---: | ---: |
| Full Black–Scholes book | 2,221.234 | 0.450 |
| Aggregated bivariate surface | 16.060 | 62.266 |
| Ordinary Horner on the composed coefficients | 21.438 | 46.646 |
| Library explicit batch Horner | 8.148 | 122.736 |
| Library prepared automatic batch | 3.029 | 330.103 |

The approximately 733× ratio against full repricing includes **approximation,
portfolio aggregation, composition and evaluation**. It is not an isolated
polynomial-evaluator speedup. The comparison on identical composed coefficients
is about **7.1×** against ordinary Horner and **2.7×** against explicit library
batch Horner. Merely composing and then using ordinary Horner is actually slower
than the nested surface in this run: choosing an efficient dependency graph
matters, rather than assuming algebraic simplification guarantees faster code.

Fitting 32 × 117 option samples and building the prepared path took about 6 ms.
The probe prints a fit-and-compile break-even count against full repricing, using
`setup_time / (reference_time - prepared_time)`; it is roughly 2,700 scenarios in
this run. This excludes financial acceptance validation, market-data processing,
and scenario generation. It measures the reusable valuation kernel, not a
complete risk system. Timings vary with compiler, CPU, cache state and profile;
the five baselines and raw spread are retained so this is easy to remeasure.

## Run it

Use a C++23 compiler supporting floating-point non-type template parameters
(the measured build uses GCC 15). Configure the requested profile for your own
machine; `1` below reproduces the measured tuning selection.

```sh
cmake -S . -B build-finance -G Ninja \
  -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTING=ON -DBENCHMARK=ON -DPOLYGNITION_TARGET_PROFILE=1
cmake --build build-finance --target polygnition_option_stress option_stress_probe
ctest --test-dir build-finance -R '^example_option_stress$' --output-on-failure
./build-finance/examples/polygnition_option_stress
./build-finance/benchmark/option_stress_probe
```

The example prints accuracy diagnostics, the hedge and base Greeks, and the
stress/second-order comparison. The benchmark prints compiler, profile, degree,
coefficient size, selected lane/unroll plan, reference mantissa width, setup
time, and timings. `BENCHMARK=ON` adds the probe without fetching Google Benchmark.
