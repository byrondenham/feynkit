# Escaping critical points

Design note for `feynkit/escaping_points.py`: the critical points of the logarithmic potential of
an Euler integrand that leave the torus as a parameter approaches a special value, and how fast
they leave.

## Purpose

For a polynomial $G(u; z)$ in $u_1, \dots, u_N$ and generic exponents $\nu_e$ and $D$, the
function
$$\Phi = \sum_e \nu_e \log u_e - \frac{D}{2} \log G$$
has finitely many critical points on $X = (\mathbb{C}^*)^N \setminus \{G = 0\}$, all regular, and
their number is $|\chi(X)|$. `critical_point_count` counts them at one point $z$. Where the count
drops, some critical points have left $X$: they have gone to the boundary of the torus or onto
$\{G = 0\}$. `escaping_critical_points` says which, along a line $z(\tau)$ through the special
point $\tau = 0$: how many branches leave, at what rates each coordinate, $G$ and the Hessian
determinant go to zero or infinity, and how the branches are ramified.

## Sources

- FMT24: C. Fevola, S. Mizera and S. Telen, "Principal Landau determinants", Comput. Phys.
  Commun. 303 (2024) 109278, arXiv:2311.16219: the critical points of $\Phi$ number $|\chi(X)|$
  for generic exponents and are all regular (proof of Theorem 3.1, eq. (3.2)), after
  J. Huh, "The maximum likelihood degree of a very affine variety", Compos. Math. 149 (2013)
  1245, arXiv:1207.0553.
- ABFKST23: D. Agostini, T. Brysiewicz, C. Fevola, L. Kühne, B. Sturmfels and S. Telen,
  "Likelihood degenerations", Adv. Math. 414 (2023) 108863, arXiv:2107.10518: critical points over
  a field of Puiseux series and their valuations, the tropical critical points.
- msolve: J. Berthomieu, C. Eder and M. Safey El Din, "msolve: a library for solving polynomial
  systems", ISSAC 2021, arXiv:2104.03572: the rational parametrisation over $\mathbb{Q}$ (option
  `-P 1`, version 0.10.1).
- Arb, through python-flint: F. Johansson, "Arb: efficient arbitrary-precision midpoint-radius
  interval arithmetic", IEEE Trans. Comput. 66 (2017) 1281, arXiv:1611.02831.

## What is computed

The line sets one quantity, the parameter, to $a + \tau$ and fixes every other symbol of $G$.
Over the field of Puiseux series in $\tau$ the critical points at generic exponents are branches
$u(\tau)$ with $u_e = c_e \tau^{v_e} + \dots$, $v_e \in \mathbb{Q}$. A branch escapes when some
$v(u_e)$ or $v(G)$ is not zero: it then tends to a coordinate hyperplane, to infinity or to
$\{G = 0\}$, and so leaves $X$ at $\tau = 0$. Branches that stay in $X$ converge to critical points
at $\tau = 0$, counted there with multiplicity, so the number of escaping branches is the drop of
the count, which the function checks.

For each group of escaping branches with the same valuations it reports $v(u_e)$, $v(G)$,
$v(\det H)$, the number of branches, the least common denominator of the valuations, and the
leading coefficients $u_e/\tau^{v_e}$ and $G/\tau^{v(G)}$ at the smallest $\tau$.

**The Hessian.** $H$ is taken in the coordinates $w_e = \log u_e$ by default:
$$H_{ij} = -\frac{D}{2}\Big(\frac{\theta_i\theta_j G}{G} - \frac{\theta_i G\,\theta_j G}{G^2}\Big),
\qquad \theta_i = u_i \frac{\partial}{\partial u_i}.$$
These coordinates are those of the torus: a monomial change of variables changes $H$ by a
unimodular congruence and leaves $\det H$ unchanged. In the affine coordinates $u_e$,
$H^{\mathrm{aff}}_{ij} = \partial_i\partial_j \Phi$, and at a critical point, where
$\partial_i \Phi = 0$, $H = \mathrm{diag}(u)\, H^{\mathrm{aff}}\, \mathrm{diag}(u)$, so
$$v(\det H^{\mathrm{aff}}) = v(\det H) - 2 \sum_e v(u_e).$$
`hessian="affine"` reports that value instead; nothing else changes, and a test checks the
relation.

**Ramification.** The reported ramification is the least common denominator of the valuations
of a branch. It divides the ramification index, the length of the cycle of Puiseux series the
branch lies in, and is smaller when only later terms of the series are fractional.

## Method

1. Draw $D/2$ and $\nu_1, \dots, \nu_N$ with `random.Random(seed)`, each $1/2 + k/1000$ with
   $k$ from 1 to 999 and never 1. These are narrower than the draws of `critical_point_count`,
   rationals with numerator and denominator up to $10^6$, because the size of the exponents
   enters the Puiseux coefficients and so the rate at which the slopes below converge.
2. Count the critical points at the largest $\tau$ and at $\tau = 0$ with
   `critical_point_count` (modulo two large primes).
3. At $\tau = 10^{-k}$ for the given $k$, default 15, 20 and 25, write the critical equations
   $\nu_e G - (D/2)\, u_e\, \partial G/\partial u_e$ and $1 - t\, u_1 \cdots u_N\, G$ with integer
   coefficients and let msolve compute a rational univariate representation over $\mathbb{Q}$:
   an eliminant $w(T)$ for a linear form $T$, and each coordinate as a rational function of $T$.
   Its degree must equal the generic count.
4. Isolate the complex roots of $w$ with python-flint and evaluate the coordinates, $G$ and
   $\det H$ in ball arithmetic, starting at 512 bits and doubling up to four times until every
   $\log|u_e|$, $\log|G|$ and $\log|\det H|$ has radius below $10^{-20}$. Each point is checked
   against the critical equations, which catches a misread representation.
5. Follow each point $c$ of the smallest $\tau$ back: join it to the point $b$ of the step before
   whose slope from $b$ to $c$, continued back one step, lands nearest a point $a$ of the step
   before that, comparing the logarithms of $u$ and $G$. Conjugate branches of a ramified cycle
   have the same moduli to leading order, so the choice among them does not change the slopes.
6. The two slopes of each logarithm, from $a$ to $b$ and from $b$ to $c$, against $\log\tau$,
   estimate its valuation (step 7). Points whose $u$ and $G$ slopes are all 0 stay in $X$; the
   others are grouped by their valuations.
7. Repeat with the exponents of `check_seed`; the groups must agree.

## What is exact and what is numerical

Exact, or as reliable as `critical_point_count`: the generic and special counts (with
multiplicity, modulo two primes), the representation at each $\tau$ and the number of critical
points there. Certified: the balls around $u_e$, $G$ and $\det H$ at each point.

Numerical: the joining of points across values of $\tau$, the valuations and the leading
coefficients. A valuation is a rational that the slopes approach within the tolerance below, not
a proof that the Puiseux series has that order.

**Tolerance.** If $u_e = c\,\tau^{v}(1 + \alpha\tau^{1/r} + \dots)$ on a branch of
ramification index $r$, the slope between $\tau_a > \tau_b$ is
$$v + \frac{\log|1 + \alpha\tau_b^{1/r}| - \log|1 + \alpha\tau_a^{1/r}|}{\log\tau_b - \log\tau_a}
= v + O\Big(\frac{|\alpha|\,\tau_a^{1/r}}{\log(\tau_a/\tau_b)}\Big).$$
So each slope is rounded to the nearest rational $q$ of denominator at most `max_denominator`
(default 6); with $r$ the least common denominator of the candidates of a point, the Hessian's included
(a cusp $G = (x - 1)^3 + z$ has $v(x) = 0$, $v(G) = 1$ and $v(\det H) = -1/2$), both slopes of
every quantity must lie within
$$100\, \tau_a^{1/r} / \log(\tau_a/\tau_b)$$
of $q$, or within $10^{-12}$, and that bound must be below half the least distance between two
rationals of denominator at most `max_denominator`, $1/(2m(m-1))$ for $m$ = `max_denominator`,
so that the rounding cannot pick a neighbour. The factor 100 allows a first correction up to 100
times the leading term. With the default steps the bound at $r = 1$ is the floor $10^{-12}$, at
$r = 2$ about $3 \cdot 10^{-7}$, at $r = 4$ about $1.5 \cdot 10^{-3}$; at $r = 6$ it is about
$0.03$, above the spacing $1/60$, so a branch of ramification 6 needs the extra step. When a slope
fails, one more value $\tau = 10^{-(2k_{\mathrm{last}} - k_{\mathrm{before}})}$, $10^{-30}$ by
default, is solved and the last three values are read again; if a slope still fails,
`ComputationError` is raised. The largest distance of an accepted slope from its valuation is
reported as `deviation`.

## Tests

By hand and by an exact Puiseux expansion (a shape basis of the critical ideal over
$\mathbb{Q}(\tau)$, its univariate polynomial expanded term by term):

- the bubble with $m_1^2 = 1$, $m_2^2 = 4$ along $s = 9 + \tau$, its threshold: one unramified
  branch through infinity, $v(u) = (-1, -1)$, $v(G) = -1$, $v(\det H) = -1$ (3 affine), counts
  3 and 2;
- the bubble with equal masses along $s = \tau$: a ramified pair, $v(u) = (-1/2, -1/2)$,
  $v(G) = 0$, $v(\det H) = -1$, ramification 2, counts 3 and 1;
- the bubble along $s = 5 + \tau$, where nothing happens: counts 3 and 3, nothing escapes;
- the same threshold along $m_2^2 = 4 + \tau$; the independence of the seed; the affine
  determinant; the refusal of $-1/2$ with `max_denominator=1`; one extra value of $\tau$; the
  validation of every argument and the parsing of msolve's output.

Acceptance, marked slow (about a second each): the sunrise with $m_e^2 = 1, 4, 16$ at its
threshold $s = 49$, its pseudo-thresholds 25, 9 and 1, and at $s = 0$, where the count drops from
7 to 6, 6, 6, 6 and 4 and the escaping branches number the drop; at the threshold one branch with
$v(u_e) = -1$ and $v(G) = -2$, at $s = 0$ three branches with $v(u_e) = 0$ and $v(G) = 1$.

## Limits

- Lines only, through a rational special value, approached from $\tau > 0$; the valuations do not
  depend on the side, but the leading coefficients are those of $\tau^{p/r}$ real and positive.
- The cost is three or four msolve runs per seed over $\mathbb{Q}$, with coefficients of up to
  $25 \deg$ digits. Families with hundreds of critical points will take minutes or more.
- Valuations with denominators above `max_denominator`, or Puiseux coefficients so large that
  the slopes have not settled by $\tau = 10^{-30}$, are refused, not guessed; a smaller steps
  sequence or a larger one can be passed.
- The acceptance rule checks that each slope lies within the bound of a rational of denominator
  at most `max_denominator`, not that the slopes converge. A valuation whose true denominator is
  above `max_denominator` is refused, or, for a very large denominator, could be mistaken for a
  nearby rational of small denominator.
- The function does not certify the valuations: an exact Newton-polygon computation over
  $\mathbb{Q}(\tau)$ would, but costs far more beyond a few variables.
