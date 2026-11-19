# Substitution is evaluation

The central change is that an algebra is a family of storage types. Multiplying
`polynomial_t<T, N>` by `polynomial_t<U, M>` produces a polynomial of degree
`N + M`; that result need not fit either operand's type. The same rule applies
recursively when a coefficient is another polynomial.

This makes ordinary function application useful for symbolic work:

```cpp
#include <polygnition/taylor.hpp>
namespace poly = polygnition::polynomial;

constexpr auto t2 = poly::literal<2, 0, -1>();
constexpr auto t3 = poly::literal<4, 0, -3, 0>();
constexpr auto t6 = t3(t2);
static_assert(t6 == poly::literal<32, 0, -48, 0, 18, 0, -1>());
static_assert(t2(t3) == t6);

constexpr auto jet = poly::series_expansion<2>(t3, t2);
static_assert(poly::same_polynomial(jet.derivative<1>(),
                                   poly::differentiate(t3)(t2)));
```

`jet` contains polynomials: its entries are the coefficients of
`T3(T2(t) + epsilon)`. The first derivative is with respect to epsilon, so it
is `T3'(T2(t))`. Differentiating `t6` instead gives the derivative with respect
to t, including the chain-rule factor `T2'(t)`.

The executable `examples/composition_showcase.cpp` builds a bivariate energy
`E(x, y) = x*x + x*y + 2*y*y`, substitutes a Chebyshev trajectory, proves its
chain rule at compile time, and feeds the resulting polynomial to a prepared
batch evaluator. Construction, differentiation, Taylor expansion, preparation,
and batching use their existing interfaces.

## What changes internally

Three common mechanisms carry the behavior:

1. Arithmetic deduces coefficient results recursively, per operation. Addition
   asks for addition; convolution asks for multiplication and accumulation.
   Scalar leaves still use the existing promotion lattice and coefficient-lift
   customization. Nested polynomial degrees are deduced from operations instead
   of being forced through one common closed coefficient type.
2. Coefficients enter through one embedding trait; recurrences determine their
   own result types. Horner and the Knuth–Eve chain share an indexed fold. The
   same implementation supplies Horner's result query and execution. If all
   steps preserve an assignable type, it uses a flat fold. Roundoff tracing
   supplies a trace-valued coefficient embedding and replays the same arithmetic.
3. One fused convolution handles ordinary polynomials and Taylor series,
   including nested coefficients. The grading determines whether degrees grow
   or truncate. Only products whose source coefficients exist are visited.

The last point removes the Taylor-specific fused multiply-add implementation.
Grading-aware coefficient lifting also replaces the Taylor-specific lift.
Taylor expansion keeps its sparse shift recurrence: expanding a degree-seven
polynomial through order two still costs 21 scalar multiply-adds, compared with
42 for evaluation at a general order-two Taylor argument.

Dorn retains its residue-class decomposition. Its empty sum uses a degree-zero
identity: this keeps composition's degree exact and preserves the independent
products under floating-point contraction. Estrin reads source coefficients
directly and holds only the reduced blocks in a tuple, allowing an unmatched
leading coefficient to keep its actual degree.
Padding that block to the other blocks' degree would falsely enlarge subsequent
products. Motzkin and Knuth–Eve use constant-shaped parameters and the original
argument, so their preprocessed representations also support substitution.
Their numerical preprocessing restrictions still apply. Automatic substitution
uses the general Horner path: scalar profile measurements do not describe the
cost of symbolic convolution. Explicit strategies remain available.

## Coefficient embedding

`coefficient_embedding_traits<Coeff, Var>::type` names the constant type used to
start evaluation. The default joins numeric precision, complex structure and
lanes. Ordinary polynomial arguments start with degree-zero constants; Taylor
arguments retain their truncation order. These defaults recurse through nested
coefficient algebras.

To extend Horner to a new arithmetic family, specialize that trait. Its type
must accept the coefficients through conversion or `coefficient_lift_traits`.
Supply `polygnition::fma(accumulator, argument, embedded_coefficient)` for each
intermediate type. Neither multiplication in isolation nor a closed ring is
required. A missing later operation makes evaluation fail its constraints;
there is no separate result formula to keep synchronized with execution.
`tests/test_embedding.cpp` demonstrates a family whose type changes at each
step, using only FMA, together with automatic selection, preparation and span
batching. It also checks immutable values, reference-returning operations,
cv/ref-sensitive overloads, and a fold that changes type after an initially
stable step. A fold always returns a value; references to local accumulators
must not escape through result deduction.

Coefficients are explicitly embedded at each step. Merely detecting a valid
raw FMA is insufficient: an ordinary polynomial coefficient must enter the
constant term of a Taylor algebra, even when another mixed FMA is available.
The argument stays in its original representation whenever the recurrence
accepts it, preserving real-argument complex FMA behavior.

The existing scheme hook `compute_type<Rep, Var>` now supplies the coefficient
embedding used by built-in kernels. Scheme extensions that delegate to those
kernels should use `coefficient_embedding_traits<coefficient_type, Var>::type`,
rather than predict a final polynomial degree. Scalar compute types retain
their existing meaning. Numerical traces override the embedding with trace
values; their result shape grows through the same operations.

This extension opens arbitrary user-defined families through Horner and its
automatic selection. Dorn and Estrin retain their existing admitted scalar and
polynomial families and their additional arithmetic requirements. Extending
those algorithms' constraints is a separate step, rather than imposing their
requirements on the minimal Horner contract.

The embedding experiment compared three fold implementations. Plain recursive
`auto` return deduction produced a hard error on an unsupported later step.
A homogeneous iterator fold passed the scalar evaluation tests but lost packed
FMA generation in the split-complex batch code-generation contract. The indexed
fold retained that contract and lets the constraint query and execution share
one implementation. Named adapter structs initially passed the isolated
code-generation checks, but paired measurements exposed a roughly 30% slowdown
in a 63-element float batch: GCC packed two scalar tail evaluations into vectors
and introduced excess moves and spills. Returning constrained closures for the
coefficient-access and Horner-step adapters removed that regression and reduced
boilerplate. Neither profile tuning nor compiler flags changed. The final design
removes the old polynomial-specific result predictor, seed adaptation and
separate stable/composition Horner branches.

The paired regression harness compared this change with `27e3c13d3` using GCC
15.2.0 on macOS x86-64, `-O3 -march=native`, and Coffee Lake profile 1. Across
79 cases with 61 paired samples each (nominally 10 ms per measurement), the
geometric mean proposal/baseline ratio was **0.9998**. The formerly regressing
63-element degree-12 float batch measured **1.0015**, with a bootstrap 95%
interval of **[0.9523, 1.0407]**. No case's interval lay wholly above a 2%
slowdown. These measurements establish parity on this compiler and profile,
not a universal performance claim. The final reference-result guards produced
byte-identical benchmark code and constant sections. The required CMake/Ninja
build and all 19 CTest checks, including the code-generation contracts, passed.

## Alternatives exercised

`benchmark/composition_probe.cpp` contains three executable implementations:

- A growing Horner fold using the shared arithmetic kernel.
- A fixed final-capacity accumulator with an explicitly tracked active degree.
- An independent sum of successive powers.

All three are checked for coefficient agreement. Both experimental alternatives
also pass a constant-expression Chebyshev identity. The probe reports exact
scalar operation counts, not wall-clock performance estimates.

| Outer degree | Inner degree | Growing fold multiplications | Fixed capacity multiplications | Sum of powers multiplications |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 27 | 27 | 39 |
| 7 | 3 | 280 | 280 | 367 |
| 12 | 2 | 432 | 432 | 597 |

The early growing prototype performed arithmetic on zero padding. Bounding the
shared convolution removed that excess work. With the same multiplication count
as the capacity-based kernel, the growing fold has the stronger fit here: its
types describe each intermediate exactly, and nested grading works through the
same operations. The capacity-based prototype would require more machinery to
track active degrees at multiple nesting levels. Sum of powers exposes useful
independence but does more work in these examples. These measurements do not
establish a universally fastest runtime composition algorithm.

## Representation and limits

- For ordinary scalar-coefficient inputs of stored degrees N and M, composition
  has stored degree N*M. Leading zeros stay in the representation. Explicit
  `trim` can remove them when the coefficients are static.
- Literal-to-literal composition through identity-prepared strategies returns a
  zero-storage `static_poly`. Runtime inputs return ordinary value storage; they
  remain usable in constant expressions when their values are known.
- Nesting denotes independent variables. Operators align the corresponding
  nesting levels, as before. Two separately named univariate polynomials do not
  acquire distinct variables merely from their names.
- Taylor orders truncate; inner ordinary polynomial degrees may still grow.
  Lifting between ordinary polynomial degrees permits widening. Lifting between
  Taylor orders permits dropping higher terms, but does not invent unknown
  higher-order coefficients. Ordinary values lift into the constant term of a
  Taylor algebra.
- The library remains dense and its degree bounds are static. A large symbolic
  expansion necessarily costs coefficient storage and compiler work. Stable
  scalar recurrences avoid recursive template depth; growing recurrences need
  distinct intermediate types. Sparse storage and expression simplification are
  separate design questions.

`tests/test_composition.cpp` checks a compile-time degree grid, derivative
identities, nested arithmetic, mixed precision, complex values, and prepared
forms. The code-generation contract additionally compares composed Chebyshev
evaluation with a directly written literal, requiring the same instruction
shape and no runtime composition calls or branches. Existing numerical,
roundoff, SIMD, batching, and strategy tests continue to cover scalar behavior.

[The retuning report](retuning.md) records the runtime alternatives, measurements
on Coffee Lake and Zen 3, and the distinction between preparation cost and
repeated evaluation cost.
