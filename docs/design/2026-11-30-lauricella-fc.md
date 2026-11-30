# Lauricella's F_C and the banana integral

Design note for `feynkit/lauricella.py`: `lauricella_fc`, `banana_terms`, `banana_series` and
`banana_bessel`.

References: Lauricella, Rend. Circ. Mat. Palermo 7 (1893) 111-158; Brunello, Flieger, Goto,
Matsubara-Heo and Takayama, arXiv:2611.27546 (BFGMT); Kalmykov and Kniehl,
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

**The printed statement.** Brunello, Flieger, Goto, Matsubara-Heo and Takayama (BFGMT below),
arXiv:2611.27546, Sec. 5, define for a subset $J \subseteq \{1, \dots, n\}$ (here $n = N$ propagators,
$d = D = 2s$, $L = n - 1$) the function (Eq. (5.1), p. 13)
$$F_J(x;\nu) = x_0^{\frac{(n-1)d}{2} - |\nu|} \prod_{i \in J} \Big(\frac{x_i}{x_0}\Big)^{\frac d2 - \nu_i}
F_C\Big(\!\begin{smallmatrix} -\frac{(n-1-|J|)d}{2} + |\nu_{\bar J}|,\ -\frac{(n-|J|)d}{2} + |\nu_{\bar J}| + 1 \\
(\frac d2 - \nu_i + 1)_{i \in J},\ (\nu_i + 1 - \frac d2)_{i \notin J} \end{smallmatrix};
\frac{x_1}{x_0}, \dots, \frac{x_n}{x_0}\Big),$$
and prove in Theorem 5.2 (p. 16) that, for $\arg x_0 = -\pi$, $\arg(x_i/x_0) = \pi$ and $|x_i| \ll |x_0|$,
$$\tilde I_{\nu_1, \dots, \nu_n} = \sum_{J \subsetneq \{1, \dots, n\}} C_J(\nu)\, F_J(x;\nu), \quad (5.9)$$
$$C_J(\nu) = e^{\pi i\left(\frac{(n-|J|-1)d}{2} - \sum_{i \notin J} \nu_i\right)}\,
\Gamma\Big(\sum_{i \notin J} \nu_i - \frac{(n-|J|-1)d}{2}\Big)\,
\frac{\prod_{i \in J} \Gamma(\nu_i - \frac d2)\prod_{i \notin J}\Gamma(\frac d2 - \nu_i)}
{\Gamma\big(\frac{(n-|J|)d}{2} - \sum_{i \notin J}\nu_i\big)}. \quad (5.10)$$
Their relation after Eq. (5.3) is $I_\nu = (-1)^{|\nu|} e^{\varepsilon L\gamma_E}\,\tilde I_\nu/\prod_i \Gamma(\nu_i)$,
with $I_\nu$ the integral of their Eq. (2.3); the theorem is for $\tilde I$. They say that the expansion appeared before
in Bönisch et al. (BDFKN, arXiv:2108.05310, Eq. (5.18)); for the sunrise integral Kalmykov and Kniehl
(KK, arXiv:1612.06637, Eq. (2.9)) expand the Mellin-Barnes function of their Eq. (2.1) in the same $2^K$ Lauricella
functions, printing the terms for $J = \emptyset$, $|J| = 1$, $|J| = 2$ and the last two.

**Comparison term by term.** Put $x_0 = -p^2$ and $x_i = m_i^2$, so $x_i/x_0 = -y_i$ with $y_i = m_i^2/p^2$, and
$R = \bar J$ the complement of $J$. With $\arg x_0 = -\pi$ and $\arg(x_i/x_0) = \pi$ the phases are
$e^{-i\pi(\frac{(n-1)d}{2} - |\nu|)}$ from $x_0^{\ldots}$, $e^{i\pi(\frac{|J|d}{2} - \nu_J)}$ from the factors with $i \in J$ and the
phase of $C_J$, whose exponents sum to $0$, so every term is real. The remaining factors are
$$I = (p^2)^{Ls - \sum_i \nu_i} \sum_{J \subsetneq [N]}
\frac{\Gamma(a)}{\Gamma(1 - b)} \prod_{j \in J} \frac{\Gamma(\nu_j - s)}{\Gamma(\nu_j)}
\prod_{k \in R} \frac{\Gamma(s - \nu_k)}{\Gamma(\nu_k)}\ \prod_{j \in J} y_j^{s - \nu_j}\
F_C(a, b; c; -y),$$
$$a = \nu_R - (|R| - 1)s,\quad b = 1 + \nu_R - |R| s,\quad
c_k = \begin{cases} 1 - \nu_k + s & k \in J \\ 1 + \nu_k - s & k \in R,\end{cases}\quad
\nu_R = \sum_{k \in R} \nu_k,$$
where $I = \tilde I/\prod_i \Gamma(\nu_i)$ is the Euclidean integral of the introduction, without the
factor $(-1)^{|\nu|}e^{\varepsilon L\gamma_E}$ of their convention. Checked against (5.1) and (5.10): the upper parameters
$-\frac{(n-1-|J|)d}{2} + |\nu_{\bar J}| = a$ and $-\frac{(n-|J|)d}{2} + |\nu_{\bar J}| + 1 = b$; the lower
ones are $c$; $\Gamma(\sum_{i\notin J}\nu_i - \frac{(n-|J|-1)d}{2}) = \Gamma(a)$ and
$\Gamma(\frac{(n-|J|)d}{2} - \nu_R) = \Gamma(1 - b)$; the products of Gamma functions and the exponents
$\frac d2 - \nu_i$ of $y_i$ for $i \in J$ are the same; the full subset $J = \{1, \dots, n\}$ is absent from
the sum, as it is from (5.9), because $B - \sum_J C_j = 0$ in the notation of KK, so that
term carries $1/\Gamma(0)$, as KK say below their Eq. (2.9). That leaves $2^N - 1$ terms. That the Euclidean $I$ is $\tilde I/\prod\Gamma(\nu_i)$ without the convention factor is our
identification; the agreement of the sum with the Bessel integral below, which is computed without
the series, supports it numerically.

BDFKN Eq. (5.18) is the same sum for $D = 2 - 2\epsilon$, $\nu_i = 1 + \delta_i$ in the variable $-1/p^2$, with
$j_i = 0$ for $i \in J$ and $j_i = 1$ for $i \notin J$. A test
(`test_banana_terms_match_the_printed_form_of_bdfkn`) compares it with each term of `banana_terms` for integer
$\delta_i$, at $\epsilon = 0.23$ and $\delta = (0,0,0)$ and $(1,0,2)$. Its upper parameters are $b$ and $a$ in the other
order, which $F_C$ does not see, and its normalisation differs by $\prod_i \Gamma(\nu_i)/\Gamma(\nu - Ls)$, the same constant in each
of the 7 terms ($j = 0$ vanishes). Its sign $(-1)^{\delta + \delta\cdot j}$ is defined only for integer $\delta_i$.

**Powers.** BFGMT write $\nu_i$ without restriction and $C_J(\nu)$ as a meromorphic function of them (in $\nu$ and
$d$); they do not say for which real powers their Mellin-Barnes contours are valid. Our use for real $\nu_i > 0$ and
real $s$, away from the poles, rests on meromorphic continuation in $\nu$ and $s$ of the two sides; that step
is ours. KK print the sunrise case for integer powers and BDFKN integer $\delta_i$ in the sign factor. The check
is numerical, the agreement with the Bessel integral below, which has no integrality assumption, at
$\nu = (0.7, 0.93, 1.13, \dots)$.

KK print $(-z_j)^{C_j}$ with a Minkowski $z_j$; the Euclidean form above follows BFGMT, whose phases cancel.

Conditions, all checked: $\sum_k m_k < p$ (BDFKN Eq. (C.5)); $\nu_k - s \notin \mathbb Z$ (the poles of
$\Gamma(\nu_k - s)$, $\Gamma(s - \nu_k)$ and the non-positive integer values of $c_k$); and for each proper $J$ the
parameter $a \notin \{0, -1, \dots\}$. Where $b$ is a positive integer, $1/\Gamma(1 - b) = 0$ and the term is zero,
so the tests avoid such parameters, checking in exact arithmetic that no $\nu_k - s$, $\nu_R - |R|s$ or
$\nu_R - (|R| - 1)s$ is an integer. The resonant cases $\nu_k - s \in \mathbb Z$ are outside the formula, which then
needs logarithmic terms.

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

The code splits $[0, X]$ at the multiples of $\pi/p$, the spacing of the zeros of $J$, and integrates the
first piece, which has the power singularity at $0$, by tanh-sinh quadrature and the others by Gauss-Legendre
(mpmath's `quad`). $X$ makes $e^{-X\sum m_i}$ times the polynomial growth of the integrand fall below
$10^{-(\text{precision} + 6)}$. The error estimate is the sum of mpmath's quadrature error estimates plus a tail estimate:
the envelope of the integrand at $X$, from the leading asymptotics of the Bessel functions, divided by $\sum m_i$. Both are
heuristics, not bounds.

## What the tests show

`tests/test_lauricella.py`:

- $F_C$ in one variable equals Gauss's ${}_2F_1$ and in two variables Appell's $F_4$ (mpmath's `hyp2f1` and
  `appellf4`), to $10^{-28}$ at 30 digits; permuting the variables changes nothing beyond $10^{-23}$; a
  complex argument and a terminating series agree; errors for the boundary, the region, non-positive
  integer $c_k$, mismatched lists; a point near the boundary needs a higher degree, and a low `max_degree`
  raises `ComputationError`.
- The banana, default tier at 12 digits: $N = 1$ against the closed form $(p^2 + m^2)^{-\nu}$ by both routes, and $N = 2$ series against
  integral, $p = 5\sum m_i$, $s = 0.41$, $\nu = (0.7, 0.93, 1.13, 0.81, 1.27, 0.66)$, $m = (1, 1.3, 0.8, 1.1, 0.9, 1.2)$
  (the first $N$ entries). In the `slow` tier at 22 digits, to $10^{-20}$: $N = 3, 4, 5, 6$, and an equal-mass point with integer
  powers $(1, 1, 2)$ and $s = 0.37$. The parameters are checked in exact arithmetic to have no integer $\nu_k - s$,
  $\nu_R - |R|s$ or $\nu_R - (|R| - 1)s$, so that no term vanishes. The structure of the terms (count, $a$, $b$, which
  exponents are non-zero), every condition of the two functions, and the integral evaluated where the series is refused
  ($p < \sum m_i$) are tested too.
- $F_C(5, 6; \tfrac12; -0.81)$ has terms $10^4$ times the sum; `lauricella_fc` raises the working precision, as the test checks,
  to give $10^{-20}$ where precision + 12 digits would give about $10^{-18}$.
- The terms of `banana_terms` agree one by one with a transcription of BDFKN Eq. (5.18), up to $\prod_i\Gamma(\nu_i)/\Gamma(\nu - Ls)$,
  to $10^{-25}$, for $\delta = (0,0,0)$ and $(1,0,2)$ at $\epsilon = 0.23$.
- The slow-tier tests pass at 22 digits to $10^{-20}$; the integral takes about 30 s per call at that precision. The default
  tier of the new tests takes about 15 s.

These are floating-point checks at the stated digits. They do not show the formulas for resonant parameters,
for $\nu_k - s \in \mathbb Z$, or for $p$ in the region where the series fails to converge.
