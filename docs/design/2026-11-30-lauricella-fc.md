# Lauricella's F_C and the banana integral

Design note for `feynkit/lauricella.py`: `lauricella_fc`, `banana_terms`, `banana_series` and
`banana_bessel`.

References: Lauricella, Rend. Circ. Mat. Palermo 7 (1893) 111-158; Kalmykov and Kniehl,
arXiv:1612.06637 (KK); Bönisch, Duhr, Fischbach, Klemm and Nega, arXiv:2108.05310 (BDFKN);
the NIST Digital Library of Mathematical Functions, https://dlmf.nist.gov (DLMF). Equation
numbers are those of the arXiv versions, read on the page.

Everything here is floating-point evidence at a stated precision, with a heuristic error
estimate. Agreement of two evaluations is a test of a published formula, never a proof.

## Definitions

For $a, b \in \mathbb C$, $c \in \mathbb C^K$ with no $c_k$ a non-positive integer, and
$x \in \mathbb C^K$,
$$F_C(a, b; c; x) = \sum_{n \in \mathbb N_0^K} (a)_{|n|}\,(b)_{|n|} \prod_{k=1}^K
\frac{x_k^{n_k}}{(c_k)_{n_k}\, n_k!}, \qquad |n| = \sum_k n_k,$$
where $(a)_n = a(a+1)\cdots(a+n-1)$. This is BDFKN, Eq. (C.1), and KK, Eq. (2.8). It converges
for $\sum_k \sqrt{|x_k|} < 1$, whatever $a$, $b$, $c$ (BDFKN, Eq. (C.5)).

The banana integral with $N = L + 1$ propagators, Euclidean external momentum $p > 0$, $D = 2s$
and powers $\nu_i > 0$ is
$$I = \int \prod_{l=1}^L \frac{d^D k_l}{\pi^{s}}\ \prod_{i=1}^N (q_i^2 + m_i^2)^{-\nu_i},
\qquad q_1 + \dots + q_N = p, \quad m_i > 0 .$$
Write $y_i = m_i^2/p^2$.

## The series for F_C

The terms of total degree $t$ are $(a)_t (b)_t$ times the coefficient of $T^t$ in
$\prod_k \sum_n x_k^n T^n/((c_k)_n n!)$. The code builds the one-variable sequences with the
recurrence $u_n = u_{n-1}\, x_k/((c_k + n - 1)\, n)$ and convolves them one variable at a time,
so a degree costs $O(Kt)$ multiplications and the number of variables enters linearly.

The sum is carried at the requested digits plus 12 and extended by doubling the degree. The
tail after degree $T$ is estimated by $|T_T|\,r/(1 - r)$, with $T_T$ the last term and $r$ the
larger of the last ratio of absolute terms and $\rho = (\sum_k \sqrt{|x_k|})^2$, the ratio the
terms approach (their size is $\rho^t$ times a power of $t$). The loop stops when the tail is
below $10^{-\text{precision}}$ of the sum. The reported error adds the rounding of the working
precision on the sum of the absolute values of the terms. A series that terminates (a
non-positive integer $a$ or $b$) stops once three consecutive terms are exactly zero. The tail
rule is a heuristic, which the tests below check against closed forms; it is not a bound.

Inputs are rejected with `ValidationError` when the lists are empty or of different lengths,
when some $c_k \in \{0, -1, -2, \dots\}$, or when $\sum_k \sqrt{|x_k|} \ge 1$ (the boundary
included). `ComputationError` is raised when `max_degree` is reached without the tail estimate
falling below the tolerance.

## The banana integral by F_C

KK, Eq. (2.9), expands the Mellin-Barnes function $\Phi(A, B; \{C_j\}; \{z_j\})$ of its
Eq. (2.1), which for the $L$-loop sunrise integral has (KK, Eq. (4.3))
$A = \alpha - \tfrac n2 L$, $B = \tfrac n2 (L+1) - \alpha$, $C_j = \tfrac n2 - \alpha_j$, in
$2^K$ Lauricella terms. With $n = D = 2s$, $\alpha_j = \nu_j$ and the normalisation
$\Phi_J = \prod_k \Gamma(\alpha_k)\, J / ([i^{1-n}\pi^{n/2}]^L (p^2)^{\frac n2 L - \alpha})$ (KK,
Eq. (4.2)), the term of Eq. (2.9) for a subset $J$ of the propagators, in which
$(-z_j)^{C_j}$ appears for $j \in J$, reads, with $R$ the complement,
$$\prod_{j \in J} (-z_j)^{C_j}\,\Gamma(-C_j)\ \prod_{a \in R} \Gamma(C_a)\
\frac{\Gamma(A + \sum_J C_j)}{\Gamma(B - \sum_J C_j)}\
F_C\big(A + \textstyle\sum_J C_j,\ 1 - B + \sum_J C_j;\ \{1 - C_a\}_R, \{1 + C_j\}_J;\ \{-z\}\big).$$
Eq. (2.9) prints $J = \emptyset$, $|J| = 1$ and $|J| = 2$ and the last two terms, with dots for
the rest. The term for a general $J$ is the pattern of those printed. The term with
$J = \{1, \dots, N\}$ has $B - \sum_J C_j = 0$, so it carries $1/\Gamma(0)$, and KK says so
below the equation. That leaves $2^N - 1$ terms. In terms of $\nu$ and $s$:
$$a = \nu_R - (|R| - 1)s,\quad b = 1 + \nu_R - |R| s,\quad
c_k = \begin{cases} 1 - \nu_k + s & k \in J \\ 1 + \nu_k - s & k \in R,\end{cases}\quad
\nu_R = \sum_{k \in R} \nu_k,$$
$$I = (p^2)^{Ls - \sum_i \nu_i} \sum_{J \subsetneq [N]}
\frac{\Gamma(a)}{\Gamma(1 - b)} \prod_{j \in J} \frac{\Gamma(\nu_j - s)}{\Gamma(\nu_j)}
\prod_{k \in R} \frac{\Gamma(s - \nu_k)}{\Gamma(\nu_k)}\ \prod_{j \in J} y_j^{s - \nu_j}\
F_C(a, b; c; -y).$$
The sum is valid for $\sum_k m_k < p$, which is $\sum_k \sqrt{y_k} < 1$.

BDFKN Eq. (5.18) prints the same sum for $D = 2 - 2\epsilon$, $\nu_i = 1 + \delta_i$, with $j_i = 0$
for $i \in J$ and $j_i = 1$ for $i \in R$, in the variable $-1/p^2$ of Minkowski
signature, so that $p^2_{\mathrm{M}} = -p^2$ here. Its parameters $1 + j\epsilon + \delta\cdot j$ and
$1 + (j-1)\epsilon + \delta\cdot j$ are $b$ and $a$ above, in the other order, which does not
matter since $F_C$ is symmetric in them; its $c_i = 1 + (-1)^{j_i + 1}(\delta_i + \epsilon)$
are the same. Its $\tilde I$ is a different normalisation. A test (`test_banana_series_matches_the_printed_form_of_bdfkn`) compares term by term, at
$\epsilon = 0.23$ and $\delta = (0,0,0)$, $(1,0,2)$, that each of the 7 terms of Eq. (5.18) (the term with $j = 0$ vanishes) divided by the
corresponding term above is one constant, $\prod_i \Gamma(\nu_i)/\Gamma(\nu - Ls)$, $\nu - Ls = 1 + L\epsilon + \delta$,
so $\tilde I = [\prod_i \Gamma(\nu_i)/\Gamma(\nu - Ls)]\, I$. This is the normalisation of a Feynman-parameter integral without Gamma prefactors, as BDFKN Eq. (3.36) prints one; I have
not checked that their $\tilde I$ is exactly that integral, only the constant found numerically. The sign factor $(-1)^{\delta + \delta\cdot j}$ of Eq. (5.18) is a sign only for integer $\delta_i$, which the
test used; for non-integer $\delta_i$ the printed exponent is not defined, and the formula above is the one
used.

Where the code goes beyond what is printed:

1. **General powers.** KK states the sunrise formula for positive integer $\alpha_j$; BDFKN for
   $\nu_i = 1 + \delta_i$ and integer $\delta_i$ in the sign factor. The formula above is the residue
   sum of the Mellin-Barnes integral of KK, Eq. (4.1), in which $\alpha_j$ enters analytically, so
   real $\nu_i > 0$ is the natural extension; I did not rederive the residue sum. The check is numerical: agreement with the Bessel
   integral below, which has no integrality assumption, at $\nu = (0.7, 0.93, 1.12, 0.81, \dots)$.
2. **The general-$J$ term and Euclidean signs.** KK's Eq. (2.9) is printed for Minkowski
   $z_j = -M_j^2/p^2$ with the loop measure $[i^{1-n}\pi^{n/2}]^L$; in the Euclidean region the phases
   are absorbed, and the signs of the arguments, $-y_k$, and the positive $y_j^{s - \nu_j}$ are those
   that the numerical agreement with the Bessel integral supports and that the term-by-term comparison
   with BDFKN supports for integer $\delta_i$. KK prints $(-z_j)^{C_j}$, where the residue of its
   Eq. (2.1) gives $z_j^{C_j}$; I read the printed phase as a convention and do not claim it.
3. **Printed irregularities in Eq. (2.9).** The term printed with the sum over $b$ has a parameter $C_n$ with no
   definition, and the printed $|J| = 1$ term ends its parameter list with $1 - C_k$, a lower-case $k$
   where the list runs to $K$. The code does not use those lines; it uses the pattern of the first lines,
   which is the one that agrees numerically.

Conditions, all checked: $\sum_k m_k < p$; $\nu_k - s \notin \mathbb Z$ (the poles of
$\Gamma(\nu_k - s)$, $\Gamma(s - \nu_k)$ and the non-positive integer values of $c_k$); and for each proper $J$ the
parameter $a \notin \{0, -1, \dots\}$. Where $b$ is a positive integer, $1/\Gamma(1 - b) = 0$ and the term is zero.
Every resonant case, $\nu_k - s \in \mathbb Z$, is outside the formula, which needs logarithmic terms.

## The integral in position space

Each propagator has the Schwinger form $(q^2 + m^2)^{-\nu} = \Gamma(\nu)^{-1}\int_0^\infty t^{\nu - 1}
e^{-t(q^2 + m^2)} dt$. The Fourier transform of a Gaussian gives
$\int d^D q\, e^{i q\cdot x} e^{-t q^2} = (\pi/t)^s e^{-x^2/4t}$, so the transform of the propagator is
$\pi^s \Gamma(\nu)^{-1}\int_0^\infty t^{\nu - s - 1} e^{-t m^2 - x^2/4t}\, dt$. Put $t = u/m^2$ and use DLMF 10.32.10,
$K_\mu(z) = \tfrac12 (\tfrac12 z)^\mu \int_0^\infty \exp(-u - z^2/4u)\, u^{-\mu - 1} du$ for $|\mathrm{ph}\, z| < \tfrac14\pi$,
with $\mu = s - \nu$, $z = m x$, and DLMF 10.27.3, $K_{-\mu} = K_\mu$. Then, with $x = |x|$,
$$\int \frac{d^D q}{(2\pi)^D}\ \frac{e^{i q\cdot x}}{(q^2 + m^2)^\nu}
= (4\pi)^{-s}\ \kappa_\nu(x), \qquad
\kappa_\nu(x) = \frac{2}{\Gamma(\nu)} \Big(\frac{x}{2m}\Big)^{\nu - s} K_{\nu - s}(m x),\ x = |x|.$$
The $N$ propagators in a chain with $\sum q_i = p$ and the measure $d^Dk/\pi^s$ per loop turn into a
product in position space (convolution theorem): the factor $(2\pi)^{LD}\pi^{-Ls} = (4\pi)^{sL}$ combines with $(4\pi)^{-sN}$ to
$$I = (4\pi)^{-s} \int d^D x\ e^{-i p\cdot x} \prod_{i=1}^N \kappa_{\nu_i}(|x|).$$
For a radial function the angular integral is $\int d\Omega\, e^{-i p\cdot x} = (2\pi)^s
(p x)^{1-s} J_{s-1}(p x)$, which follows from Poisson's integral DLMF 10.9.4,
$J_\mu(z) = (\tfrac12 z)^\mu \pi^{-1/2}\Gamma(\mu + \tfrac12)^{-1}\int_0^\pi \cos(z\cos\theta)\sin^{2\mu}\theta\, d\theta$ for
$\mathrm{Re}\,\mu > -\tfrac12$, with $\mu = s - 1$ (so $s > \tfrac12$ there, and by analytic continuation in $s$ for $s > 0$), and
the volume element $x^{D-1}\,dx\, d\Omega$ in polar coordinates. Then
$$I = 2^{-s} p^{1-s} \int_0^\infty x^s J_{s-1}(px) \prod_{i=1}^N \kappa_{\nu_i}(x)\, dx.$$
For $N = 1$ this is the classical $\int_0^\infty x^{s} J_{s-1}(px)\,\kappa$ integral and gives $(p^2 + m^2)^{-\nu}$,
which the tests check.

BDFKN Eq. (6.1) prints this formula for $\nu_i = 1$, equal masses $m = 1$ and $D = 2 - 2\epsilon$ ($s = 1 - \epsilon$),
with $I_{-\epsilon}(\sqrt t\, x)$ in place of $J_{s-1}(p x)$, $\sqrt t$ in place of $p$ (the continuation $p^2 \to -p^2$,
as $J_\mu(iz) = i^\mu I_\mu(z)$) and the prefactor
$2^{l(1-\epsilon)} t^{\epsilon/2}/\Gamma(1 + l\epsilon)$. With $\nu_i = 1$, $m_i = 1$ my prefactor is
$2^{-s}p^{1-s}\, 2^N\, 2^{-N(1-s)} = 2^{l(1-\epsilon)} p^{\epsilon}$, since $-s + N - N\epsilon = l(1 - \epsilon)$, and the power
of $x$ is $x^{s + N\epsilon} = x^{1 + l\epsilon}$, as printed. The only difference is the factor
$1/\Gamma(\nu - Ls) = 1/\Gamma(1 + l\epsilon)$, the same normalisation as for $\tilde I$ above. KK, Appendix B, prints the same two steps for the sunrise integral: the Fourier transform of the Euclidean
massive propagator, Eq. (B.1), and the angular integral with $J_{n/2-1}$, giving the one-fold integral, Eq. (B.2), in
which the proportionality constants are not written ($\sim$) and the factor $x^s$ and the powers of $m_i$ appear as
$t^{\ldots}$ and $(M/x)^{n/2-\alpha}$. The constants above are mine, derived from the classical formulas cited.

**Convergence.** At $x \to 0$, DLMF 10.7.3 ($J_\mu(z) \sim (z/2)^\mu/\Gamma(\mu + 1)$), 10.27.3 ($K_{-\mu} = K_\mu$) and 10.30.2-3
($K_\mu(z) \sim \tfrac12\Gamma(\mu)(z/2)^{-\mu}$ for $\mathrm{Re}\,\mu > 0$, $K_0 \sim -\ln z$) give for the factor of
propagator $i$ the order $x^0$ if $\nu_i \ge s$ (a logarithm at equality) and $x^{2(\nu_i - s)}$ if $\nu_i < s$, so the
integrand is of order $x^{2s - 1 + 2\sum_i \min(\nu_i - s, 0)}$. It is integrable iff
$s - \sum_i \max(s - \nu_i, 0) > 0$, and $s > 0$ for $J_{s-1}$; both are checked. At infinity the
$K$'s decay like $e^{-m_i x}$, so the integral converges for every $p > 0$, with no relation between $p$ and the
masses. Where the momentum integral diverges but this converges, the integral is the analytic continuation in
$\nu$ and $s$.

The code splits $[0, X]$ at the multiples of $\pi/p$ and applies tanh-sinh quadrature to each piece. $X$
makes $e^{-X\sum m_i}$ times the polynomial growth of the integrand fall below $10^{-(\text{precision} + 10)}$. The error estimate is the sum of the quadrature errors
plus the Bessel-asymptotic envelope of the integrand at $X$ divided by $\sum m_i$.

## What the tests show

`tests/test_lauricella.py`:

- $F_C$ in one variable equals Gauss's ${}_2F_1$ and in two variables Appell's $F_4$ (mpmath's `hyp2f1` and
  `appellf4`), to $10^{-28}$ at 30 digits; permuting the variables changes nothing beyond $10^{-23}$; a
  complex argument and a terminating series agree; errors for the boundary, the region, non-positive
  integer $c_k$, mismatched lists; a point near the boundary needs a higher degree, and a low `max_degree`
  raises `ComputationError`.
- The banana: $N = 1$ against the closed form $(p^2 + m^2)^{-\nu}$ by both routes; $N = 2, 3, 4$ series against integral to
  relative $10^{-20}$ at $p = 5\sum m_i$, $s = 0.41$, $\nu = (0.7, 0.93, 1.12, 0.81)$,
  $m = (1, 1.3, 0.8, 1.1)$; $N = 5, 6$ in the `slow` tier; an equal-mass point with integer powers $(1, 1, 2)$ and
  $s = 0.37$; the structure of the terms (count, $a$, $b$, which exponents are non-zero); every condition of the
  two functions; the integral evaluated where the series is refused ($p < \sum m_i$).
- A transcription of BDFKN Eq. (5.18) agrees with `banana_series` up to the constant $\prod_i\Gamma(\nu_i)/\Gamma(\nu - Ls)$ to
  $10^{-25}$, for $\delta = (0,0,0)$ and $(1,0,2)$ at $\epsilon = 0.23$.
- At 24 digits the two routes agree to $5.7\times10^{-25}$, $5.5\times10^{-25}$ and $3.6\times10^{-25}$ for $N = 2, 3, 4$ (the
  tests ask for $10^{-20}$ at 22 digits, to keep their run time down; the integral takes about 30 s per call), and the $N = 5, 6$ tests pass in the slow tier.

These are floating-point checks at the stated digits. They do not show the formulas for resonant parameters,
for $\nu_k - s \in \mathbb Z$, or for $p$ in the region where the series fails to converge.
