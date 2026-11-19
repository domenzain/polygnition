# Algebra and performance, 5 September 2026

The algebra proposal is compared with commit
`b34b6fc1b904c0dd27293483392750c88ff5b4e2`, with both revisions retuned for the
machine running them. Measurements use runtime coefficients. Compile-time
composition is covered separately by constant-expression and code-generation
contracts.

## Ownership

`prepare(strategy, p)` stores its representation by value. For an identity
preparation such as Horner, `std::cref(p)` can avoid copying runtime
coefficients. It observes later changes to `p` and requires `p` to outlive the
evaluator. Preparation that produces a new representation still retains that
result by value. Static polynomials already need effectively no coefficient
storage.

The construction benchmark forces the evaluator's representation to be
materialized, modeling an evaluator that escapes its creation scope. Copying a
degree-80 polynomial means copying 81 doubles, or 648 bytes. Final measurements
were 30.3 ns versus 3.9 ns on the Mac, and 22.2 ns versus 2.7 ns on dev, for a
value versus a reference. Reusing an evaluator showed effectively equal
evaluation latency, around 130 ns on the Mac and 72 ns on dev. Inline construction
can eliminate the copy, so this is a benefit for actual retained runtime data,
not an inherent speed advantage for every call.

The README now leads with preparation and ordinary value semantics. The
reference adapter remains available as an optional C++ storage choice.
`bind`/`borrow` are also documented accurately: they retain the original subject
and follow ordinary evaluation on every call, which can repeat preprocessing.

## What the experiments changed

**Dorn's additive identity.** Removing the final zero addition changed floating
point contraction. An independent product could become part of the dependent
sum, increasing latency. Initial complex cases regressed by up to about 27%
on the local machine. Four alternatives isolated the cause: changing the
multiply-add helper alone did not help; keeping the sum in one expression
fixed complex cases but retained a low-degree real regression; retaining the
zero addition preserved the original performance.

The resulting implementation uses `constant_shape_t<Return>{}` for the empty
sum. Its degree is zero for an ordinary polynomial, while Taylor truncation
orders are retained. This preserves composition's correct degree and the
independent numerical products using the existing algebraic machinery.

**Estrin's input copy.** The initial generalization copied every input
coefficient into a tuple before reducing blocks. On Zen 3, degree-80 double
evaluation regressed by about 85%. We compared that implementation with direct
coefficient access using tuple blocks, and with direct access using arrays for
homogeneous blocks. The array alternative still regressed at several higher
degrees. Direct access with tuples removed the regressions and was often
faster than the baseline. It now materializes only reduced intermediate blocks,
whose types retain their actual degrees.

Both experiments preserved the algebraic behavior. Neither requires a new
public policy or a degree-specific evaluation special case.

## Measurement method

| Machine | Processor | Compiler | Profile |
| --- | --- | --- | --- |
| Local Mac | Intel Core i7-8850H | GCC 15.2.0 | `x86_intel_coffee_lake` (1) |
| `dev` | AMD Ryzen 7 6800U | GCC 15.0.1 | `x86_amd_zen3` (3) |

The comparison harness compiles each header tree into a distinct namespace and
links both into one process. This prevents cross-revision ODR merging. Both
use C++23, `-O3 -march=native -fno-ipa-icf`, identical inputs, and identical
iteration counts. Runs alternate the revisions in ABBA order and check finite,
numerically agreeing results. Our compilers and benchmarks do not run
concurrently on the same host. Dev measurements are pinned to CPU 2; the Mac
uses the normal scheduler.

Scalar calibration measures 260 explicit Horner/Dorn cases. Each evaluation
feeds its result into the next, unlike the earlier independent-point probe.
The five strategies rotate within each degree's samples. Float and double have
equal weight when fitting the width-neutral real latency rows.

Batch calibration sweeps degrees 4, 12, 20, 32, 48, and 80, for float and double,
across Horner and Dorn 2/4/5/6, all native lane widths, and unroll factors
1/2/4/8. That is 660 explicit plans per complete run. Seven runs per revision
were repeated after the Dorn fix. The second proposal build partitions the
existing probe by degree to reduce compiler memory use; its kernels and work
are unchanged.

Both revisions are initially fitted independently. Separate validation resolves
unstable near-ties and chooses common defaults when the same numerical kernels
benefit from the same plan. In particular, it rejected several large-degree
batch choices from the normalized probe fit. The final comparison uses those
same validated defaults for both revisions, followed by fresh measurements.

The final suite contains 79 cases: scalar and complex evaluation, Estrin through
degree 128, Taylor orders one and two, multivariate evaluation, preprocessed
forms, evaluator construction/reuse, short batches of 63, and batches of 8192,
including prepared and split-complex calls. Dev uses 61 paired samples per case;
the noisier Mac uses 121. The target duration is 8 ms per revision per sample.
Ratios are proposal time divided by baseline time. Confidence intervals use
4,000 bootstrap resamples of the paired median. A repeatable slowdown above 2%
was the investigation threshold, established before the final runs.

## Results

No slowdown above the 2% investigation threshold repeated in the final
validation and focused reruns.

| Machine | Geometric mean time ratio, 79 cases | Largest median ratio in full run | Follow-up |
| --- | ---: | ---: | --- |
| Local Mac | 0.9435 | 1.0381 | Four cases above 1.02 were each repeated twice with 201 samples; none repeated above 1.02 |
| Dev | 0.9341 | 1.0067 | Every case below 1.01; the largest ratio's 95% interval is [1.0036, 1.0090] |

The geometric means weight these benchmark cases equally; they are not
predictions of application speedup. Local timing has visibly wider intervals.
All original outliers are retained, alongside their reruns:

| Local workload | Full-run ratio | Repeat 1 | Repeat 2 |
| --- | ---: | ---: | ---: |
| Double degree 4, batch of 63 | 1.0381 | 0.9991 | 0.9909 |
| Float degree 32, batch of 63 | 1.0268 | 0.9977 | 0.9925 |
| Float degree 80, batch of 63 | 1.0341 | 1.0184 | 0.9848 |
| Double degree 48, batch of 8192 | 1.0229 | 1.0023 | 1.0012 |

Four local scalar-calibration outliers were also repeated twice; their repeat
medians were all within 1% of the baseline. No source changes were made to
obtain these repeat measurements.

The substantial improvements are in the generalized arithmetic and Estrin:

| Workload | Local time ratio | Dev time ratio |
| --- | ---: | ---: |
| Degree 7, second-order Taylor argument | 0.1495 | 0.1598 |
| Degree 20, second-order Taylor argument | 0.1337 | 0.1375 |
| Double Estrin, degree 64 | 0.7707 | 0.7443 |
| Double Estrin, degree 128 | 0.6822 | 0.7290 |

Second-order Taylor evaluation is about 6.3–7.5 times faster in these cases.
First-order Taylor evaluation remains effectively unchanged. The degree-128
double Estrin case is about 27–32% faster. Ordinary scalar evaluation and the
validated batch plans generally retain their previous performance.

Full CMake/Ninja/CTest verification passes all 18 tests on both machines,
using GCC 15.2.0 on the Mac with profile 1 and Clang 20.1.2 on dev with
profile 3. The composition grid retains every compile-time case within the
compiler's default evaluation limits. Code-generation checks confirm that
composed and literal Chebyshev polynomials produce identical evaluation code.
Profile-sensitive tests now select their intended target explicitly, and exact
batch comparisons use the batch plan's selected point recurrence.

Dev's GCC 15.0.1 encounters an internal compiler error during constant-expression
aggregate evaluation in the test suite. The same failure was reproduced on the
baseline. Runtime tuning and paired measurements still use GCC as listed above;
full correctness verification on dev uses the installed Clang instead. No
compile-time checks were disabled or compiler evaluation limits increased.

## Reproduction and evidence

Use `benchmark/compare_revisions.py` with two source trees:

```sh
python3 benchmark/compare_revisions.py \
  --baseline BASELINE_TREE --proposal PROPOSAL_TREE \
  --profile 1 --output RESULTS --samples 121 --milliseconds 8
```

For dev, use profile 3, 61 samples, and `--cpu 2`. Add `--calibrate` to measure
the scalar strategy grid. `benchmark/fit_latency_tuning.py --variant baseline`
or `--variant proposal` fits its CSV; `benchmark/fit_batch_tuning.py` fits the
complete batch probe runs. The checked-in profile table remains the source of
truth. Other machine profiles were left unchanged.

The original run wrote its raw samples, build commands, fits, and validation
results to the local directory `output/retuning-20260904-234924`. Its manifest
recorded the baseline commit and the initial proposal diff hash.

These measurements establish a bounded performance result for the tested
compilers, machines, degrees, and workloads. They do not establish a universally
optimal strategy or rule out smaller differences and regressions in unmeasured
programs.
