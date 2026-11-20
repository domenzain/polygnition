# Exact polynomial algebra

A transfer function may have a pole and a zero at exactly the same location. Cancelling their common factor reduces the order of the model. A calibration curve may also touch a threshold without crossing it. Its real-root count detects that contact. The [worked sensor example](../examples/exact_calibration.cpp) uses integer coefficients for both calculations.

## Operations

| Operation | Coefficients and result | TAOCP vol. 2, third edition |
| --- | --- | --- |
| `pseudo_divide(u,v)` | For a commutative ring, returns `scale`, `quotient`, and `remainder` satisfying `scale*u = quotient*v + remainder` and `deg(remainder) < deg(v)`. | §4.6.1 Algorithm R, pp. 425–426 |
| `exact_gcd(a,b)` | Signed integers give a positive-leading GCD with coefficient content. An exact field gives a monic GCD. Two zero inputs give zero. | §4.6.1 pp. 424–427, Algorithm E over integers |
| `exact_gcd<integer_gcd::subresultant>(a,b)` | Signed integers, with exact division by the subresultant scaling factors at each degree drop. | §4.6.1 Algorithm C, pp. 428–429 |
| `squarefree_decompose(p)` | One factor per distinct multiplicity. Prime fields use inverse Frobenius when the derivative vanishes. | §4.6.2 pp. 439–441, exercises 34–36 |
| `sturm_count(p,a,b)` | Number of distinct real roots in the half-open interval `(a,b]`, for signed integer coefficients and endpoints. | §4.6.1 eq. (29), p. 434 |
| `factor_mod_prime(p)` | Monic irreducible factors and multiplicities over `prime_field<p>`. Berlekamp's null space separates the factors. The splitting loop scans residues, favoring small primes. | §4.6.2 B1–B4, pp. 441–442 |
| `factor_integer(p)` | Positive-leading primitive irreducible integer factors and their multiplicities, using Kronecker's divisor search. | §4.6.2 pp. 449–450 |
| `factor_integer_modular<Prime>(p)` | The same integer factorization, using Berlekamp modulo the selected prime, Hensel lifting and exact divisibility checks. | §4.6.2 F1–F3, p. 452 and exercise 22 |

The first five operations live in `polygnition/exact.hpp`. Include `polygnition/prime_field.hpp` for prime-field coefficients, `polygnition/factor.hpp` for Berlekamp and Kronecker, or `polygnition/hensel.hpp` for modular integer factorization. An application can opt its own exact field into GCD and squarefree decomposition by specializing `enable_exact_field<T>`. A field of positive characteristic also needs `T::characteristic` and `T::inverse_frobenius(x)` to extract inseparable factors. The built-in prime field implements both.

Each factorization includes a scalar multiplier and the occupied prefix of a fixed-capacity array. A constant has zero factors. Factoring zero throws `std::domain_error`. Polynomial input and result buffers may have leading zero slots. Use `effective_degree` and `same_polynomial` to inspect them.

```cpp
#include <polygnition/hensel.hpp>
namespace p = polygnition::polynomial;

constexpr auto a = p::literal<2, 1, 31>();
constexpr auto b = p::literal<3, 2, 41>();
constexpr auto f = p::factor_integer_modular<5>(a * b);
static_assert(f.size == 2 && f.scalar == 1);
static_assert(p::same_polynomial(f.factors[0].polynomial * f.factors[1].polynomial,
                                 a * b));
```

Built-in signed coefficient operations check products, sums, differences and exact divisions for representability. A calculation whose intermediate values exceed the working type throws `std::overflow_error`, including during constant evaluation when the expression consequently cannot be a constant. Integer factoring widens its workspace to `std::intmax_t` and checks conversion back to the input type. The exponent of the pseudo-division scale is based on the effective input degrees. For degrees `m >= n` the scale is `lc(v)^(m-n+1)`. For `m < n`, the scale is one.

## Cost of integer factoring

For a primitive input of degree `n`, Kronecker tries factor degrees `d = 1,...,floor(n/2)`. For each degree, it interpolates possible factors from signed divisors of `f(0),...,f(d-1)` and a positive divisor of its leading coefficient. If a sample vanishes, it immediately produces a linear factor. Otherwise the candidate count at degree `d` is bounded by `2^d * tau(abs(lc(f))) * product(tau(abs(f(i))), i=0..d-1)`, where `tau` counts positive divisors. Trial enumeration visits integers through the square root of each sampled magnitude. The search can be expensive at small degrees when sampled values have many divisors.

The modular path first checks that the prime preserves the degree and squarefreeness of the primitive part. A good prime lets it lift each irreducible factor modulo increasing prime powers until centered residues determine all possible integer factors. It tries subsets of the lifted factors and certifies each accepted factor by exact polynomial division. With `r` modular factors the subset search can take exponential time in `r`. A prime that destroys the leading term or merges factors, or a reconstruction modulus beyond the workspace, selects Kronecker's search. The first factor in Kronecker's ascending-degree search is irreducible. Repeated exact division recovers its multiplicity directly, including when every prime image has a repeated factor.

## Measurements

The `exact_algebra_probe` target times an entire operation including coefficient normalization and factor recovery. Build it with `-DBENCHMARK=ON`. The following medians are from five runs on x86-64 macOS with `-O3 -march=native`.

| Workload | GCC 15.2 | LLVM Clang 24 |
| --- | ---: | ---: |
| Primitive GCD, degrees 6 and 5 | 0.95 µs | 1.05 µs |
| Subresultant GCD, same inputs | 0.82 µs | 0.91 µs |
| Primitive GCD, Knuth's degrees 8 and 6 | 1.56 µs | 1.42 µs |
| Subresultant GCD, same inputs | 1.48 µs | 1.48 µs |
| Kronecker, two cascaded filter sections | 182.70 µs | 194.66 µs |
| Hensel modulo 5, same inputs | 12.58 µs | 9.76 µs |

The filter sweep varies 21 pairs of damped second-order sections with nonmonic denominators. Its two integer factors have negative discriminants and are independently known to be irreducible. The subresultant GCD led on both compilers in the degree-(6,5) sweep. The timing difference on Knuth's inputs was smaller and changed sign between compilers. Primitive PRS remains the default, and callers can select the subresultant method explicitly.
