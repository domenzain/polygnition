# Sensor filter example

`sensor_filter.cpp` follows a deterministic noisy sensor trace through a
causal FIR smoother and checks the same filter in the time and frequency
domains.  It is a cascade of two three-sample moving averages:

\[
H(z) = \frac{(1 + z + z^2)^2}{9}, \qquad z = e^{-i\omega}.
\]

For a causal filter, `y[n] = sum(h[k] * x[n-k])`, so a positive power of `z`
is a sample delay.  `polygnition` stores a polynomial as
`[c_n, ..., c_0]`; the literal for this filter is therefore
`[1/9, 2/9, 3/9, 2/9, 1/9]`, while tap `h[k]` is read with `p.coeff(k)`.
The zero-state time-domain pass makes the startup boundary explicit.  The
ideal signal in `signal.csv` is the clean signal delayed by two samples, the
filter's DC group delay; it is zero for those two startup samples.

The frequency sweep prepares `knuth_unit_circle` once and evaluates all
`z = (cos(omega), -sin(omega))` points as a split-complex batch.  The unit
circle is an explicit caller promise; the rounded `sin`/`cos` coordinates are
still compared with an independent long-double direct sum.  The example also
uses `geometric_sum<3>(z) / 3` for the one-stage moving-average baseline,
extracts even and odd polyphase residues, and evaluates `H(z)` and `H(-z)` as
an alias-band pair.  A complex first-order dual argument differentiates the
response with respect to `omega`, giving `group_delay = -Im(H'(omega)/H)`.

Finally, `remainder_binomial<4>(block * smoother, 1.0)` reduces the filtered
block modulo `z^4 - 1`. Powers four samples apart contribute to the same
output coefficient. An independent four-point circular convolution checks
each coefficient.

Run the executable without arguments for deterministic validation.  Passing a
directory additionally writes `signal.csv` and `frequency.csv`; these contain
the columns used for signal, gain/phase, group-delay, and alias-response plots.
