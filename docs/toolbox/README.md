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

## Reproduce the figures

Run `uv run --with matplotlib python benchmark/plot_toolbox.py` to redraw the checked-in measurements.
