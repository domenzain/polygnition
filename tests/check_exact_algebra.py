"""Check both GCD and integer factor strategies against small independent oracles."""
import argparse
from fractions import Fraction
from itertools import product
import math
from random import Random
import subprocess
import tempfile


def trim(p):
    while p and not p[-1]:
        p.pop()
    return p


def divrem(a, b):
    q, r = [0] * len(a), list(map(Fraction, a))
    while r and len(r) >= len(b):
        degree, lead = len(r) - len(b), r[-1] / b[-1]
        q[degree] = lead
        for j, v in enumerate(b):
            r[degree + j] -= lead * v
        trim(r)
    return trim(q), r


def monic_gcd(a, b):
    while b:
        a, b = b, divrem(a, b)[1]
    return [Fraction(x, a[-1]) for x in a] if a else []


def multiply(a, b):
    result = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] += x * y
    return trim(result)


def derivative(p):
    return [i * p[i] for i in range(1, len(p))]


def sturm(a, left, right):
    if not a:
        return -1
    squarefree = divrem(a, monic_gcd(a, derivative(a)))[0]
    sequence = [squarefree, derivative(squarefree)]
    while sequence[-1]:
        sequence.append([-v for v in divrem(sequence[-2], sequence[-1])[1]])

    def changes(x):
        values = [sum(v * x**i for i, v in enumerate(p)) for p in sequence]
        signs = [v > 0 for v in values if v]
        return sum(a != b for a, b in zip(signs, signs[1:]))

    return changes(left) - changes(right)


def irreducible(f):
    degree = len(f) - 1
    if degree == 1:
        return True
    if degree < 1 or not f[0]:
        return False
    constants = [c for c in range(-abs(f[0]), abs(f[0]) + 1) if c and f[0] % c == 0]
    leads = [b for b in range(1, f[-1] + 1) if f[-1] % b == 0]
    for c, b in product(constants, leads):
        if not divrem(f, [c, b])[1]:
            return False
    if degree == 4:
        # The Landau-Mignotte bound covers every integer quadratic divisor.
        bound = 16 * (1 + math.isqrt(sum(v * v for v in f)))
        for c, b in product(constants, leads):
            for middle in range(-bound, bound + 1):
                other, remainder = divmod(f[3] - middle * (f[-1] // b), b)
                if not remainder and multiply([c, middle, b], [f[0] // c, other, f[-1] // b]) == f:
                    return False
    return True


def cases():
    rng = Random(41)
    for _ in range(750):
        a = trim([rng.randint(-3, 3) for _ in range(5)])
        b = trim([rng.randint(-3, 3) for _ in range(5)])
        left, right = sorted(rng.sample(range(-5, 6), 2))
        yield left, right, a, b
    for _ in range(250):
        f = [rng.randint(-2, 2), rng.choice([-2, -1, 1, 2])]
        a = multiply(multiply(f, f), [rng.randint(-2, 2), rng.randint(-2, 2), 1])
        b = multiply(f, [rng.randint(-2, 2), rng.randint(-2, 2), 1])
        yield -2, 2, a, b


def padded(a):
    return [0] * (5 - len(a)) + list(reversed(a))


def check(case, line):
    left, right, a, b = case
    values = iter(map(int, line.split()))
    gcd = trim([next(values) for _ in range(5)][::-1])
    count, scalar, size = [next(values) for _ in range(3)]
    expected = monic_gcd(a, b)
    scale = math.lcm(*(c.denominator for c in expected)) * math.gcd(*a, *b)
    assert gcd == [int(v * scale) for v in expected], (case, gcd, expected)
    assert count == sturm(a, left, right), (case, count)
    factors = set()
    reconstructed = [scalar]
    for _ in range(size):
        multiplicity = next(values)
        f = trim([next(values) for _ in range(5)][::-1])
        assert multiplicity > 0 and irreducible(f), (case, f)
        assert math.gcd(*f) == 1 and f[-1] > 0 and tuple(f) not in factors
        factors.add(tuple(f))
        for _ in range(multiplicity):
            reconstructed = multiply(reconstructed, f)
    assert trim(reconstructed) == a, (a, reconstructed)
    assert next(values, None) is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver")
    args = parser.parse_args()
    inputs = list(cases())
    with tempfile.TemporaryFile(mode="w+") as stream:
        for left, right, a, b in inputs:
            print(left, right, *padded(a), *padded(b), file=stream)
        stream.seek(0)
        lines = subprocess.check_output([args.driver], stdin=stream, text=True).splitlines()
    assert len(lines) == len(inputs)
    for case, line in zip(inputs, lines):
        check(case, line)


if __name__ == "__main__":
    main()
