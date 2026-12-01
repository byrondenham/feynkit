# Differential equations of an integral family

Design note for `feynkit/family_deq.py` and the reduction reader `read_reductions` in
`feynkit/exporters/kira.py`: the derivative of a family integral with respect to a kinematic
invariant as a combination of integrals of the family, the reduction of those integrals by Kira,
and the connection matrix of the master integrals along a line in the space of invariants, in the
form `feynkit.deq` takes.

## Sources

- Wei22: S. Weinzierl, Feynman Integrals, Springer 2022, arXiv:2201.03593v2. Page numbers are
  the printed ones of the arXiv version.
- AM07: M. Argeri and P. Mastrolia, "Feynman diagrams and differential equations",
  arXiv:0707.4037. Printed page numbers.
- GR00: T. Gehrmann and E. Remiddi, "Differential equations for two-loop four-point functions",
  arXiv:hep-ph/9912329. Printed page numbers.
- Rem97: E. Remiddi, "Differential equations for Feynman graph amplitudes",
  arXiv:hep-th/9711188. Printed page numbers, read from the page images.
- LR04: S. Laporta and E. Remiddi, "Analytic treatment of the two loop equal mass sunrise
  graph", arXiv:hep-ph/0406160. Printed page numbers, read from the page image.

## Conventions

A family (`feynkit.family`) has functions
$D_\alpha = l^{\mathsf T} a_\alpha l + 2\,l^{\mathsf T} b_\alpha p + p^{\mathsf T} e_\alpha p + c_\alpha$,
propagators $-q^2 + m^2$ in feynkit's sign, the metric of Wei22 (a timelike $p^2$ is positive:
the bubble has $\mathcal F = -p^2 a_1 a_2 + \dots$, Wei22 Eq. (2.176), p. 48), and integrals
$J(n) = \int \prod_r d^D l_r/(i\pi^{D/2}) \prod_\alpha D_\alpha^{-n_\alpha}$. The normalisation does
not depend on the invariants, so it does not enter a differential equation. Neither does the
energy scale: the factor $1/\mu^2$ in feynkit's $\mathcal F$ belongs to the parametric form, and
nothing here uses that form.

The external momenta $p_1, \dots, p_E$ are those of the routing, with Gram matrix
$G_{km} = p_k \cdot p_m$ written in the integral's momentum products, as the Kira export writes
its scalar-product rules. The *invariants* of a family are the free symbols of $G$ and of the
constants $c_\alpha$, which are the squared masses. Every integral is a function of these.

## Derivatives

**Masses.** $\partial_{c_\alpha} D_\alpha^{-n_\alpha} = -n_\alpha D_\alpha^{-n_\alpha - 1}$, so for an
invariant $x$
$$\partial_x J(n) \supset \sum_\alpha (\partial_x c_\alpha)\,(-n_\alpha)\,J(n + e_\alpha).$$
This is Wei22 Eqs. (6.48)-(6.50), pp. 167-168, with the sum over all propagators that carry the
mass; the chain rule extends it to a mass that also enters the external kinematics, which Wei22
excludes from (6.49) only because he differentiates there with $G$ held fixed.

**External invariants.** Following AM07 Sec. 4.1, Eqs. (32)-(34), pp. 14-15, and GR00
Eq. (3.1), p. 5, let $O_{jk} = p_j \cdot \partial/\partial p_k$ act on the integrand. With
$\partial D_\alpha/\partial p_k = 2 \sum_i b_\alpha^{ik} l_i + 2 \sum_m e_\alpha^{km} p_m$,
$$O_{jk} J(n) = \sum_\alpha (-n_\alpha) \int D_\alpha^{-n_\alpha - 1}
\Big(2\sum_i b_\alpha^{ik}\,l_i\cdot p_j + 2\sum_m e_\alpha^{km} G_{jm}\Big)
\prod_{\beta \ne \alpha} D_\beta^{-n_\beta}.$$
The family is complete, so the scalar products $\sigma$ (the $l_i\cdot l_j$, $i \le j$, then the
$l_i \cdot p_k$) satisfy $D = K\sigma + w$ with $K$ the invertible coefficient matrix and
$w_\alpha = e_\alpha : G + c_\alpha$. Then $l_i \cdot p_j = \sum_\beta (K^{-1})_{(ij),\beta}
(D_\beta - w_\beta)$, and $O_{jk} J(n)$ is a combination of $J(n + e_\alpha - e_\beta)$ and
$J(n + e_\alpha)$ with coefficients polynomial in $G$ and the masses.

The integral is a function $f(G)$ of the symmetric matrix $G$, with independent entries $g_{ab}$,
$a \le b$. By the chain rule, $p_j \cdot \partial g_{ab}/\partial p_k = \delta_{ak} G_{jb} +
\delta_{bk} G_{ja}$, so
$$O_{jk} f = 2 \sum_b G_{jb} \Phi_{bk}, \qquad \Phi_{aa} = \partial f/\partial g_{aa},\quad
\Phi_{ab} = \Phi_{ba} = \tfrac12 \partial f/\partial g_{ab}\ (a < b).$$
Hence $\Phi = \frac12 G^{-1} O$ where $G$ is invertible, and for an invariant $x$
$$\partial_x J(n) = \tfrac12 \sum_{j,k} (G^{-1}\,\partial_x G)_{jk}\, O_{jk} J(n)
+ \sum_\alpha (\partial_x c_\alpha)(-n_\alpha) J(n + e_\alpha).$$
For $E = 1$ this is $p^2\,\partial_{p^2} = \frac12 p\cdot\partial_p$, AM07 Eq. (36), p. 15, and
Rem97 Eq. (19), p. 6. The matrix $G^{-1}O$ need not be symmetric as a combination of integrals;
it is symmetric modulo the Lorentz-invariance identities (GR00 Eq. (2.9), p. 3), which IBP
reduction implies, and the formula above takes its symmetric part. A family whose $G$ is singular
for every value of the invariants is rejected.

**Tests without an IBP program.** The expansion of $O_{jk}$ is an identity of integrands: it is
checked by evaluating both sides at random rational momenta in four dimensions, in exact
arithmetic, for one- and two-loop families. The step from $O$ to $\partial_x$ uses Lorentz
invariance, so it is checked on integrals: the tadpole, Wei22 Eq. (2.123), p. 37; the massless
bubble at any powers, Wei22 Eq. (2.181), p. 49; and one-loop families with equal masses, whose
Taylor series in the external invariants at $m^2 = 1$ follow exactly from the Feynman parameter
representation, Wei22 Eq. (2.170), p. 47, with $\mathcal U$ and $\mathcal F$ from Eqs. (2.156)
and (2.157), p. 44: on the simplex $\mathcal F = m^2 + Q(a)$ with $Q$ linear in $G$, and
$\int_{\text{simplex}} \prod a_j^{\beta_j - 1} = \prod \Gamma(\beta_j)/\Gamma(\sum\beta_j)$. Both
sides are compared order by order, as rational functions of $D$.

## Reduction by Kira

**Masters.** Kira's, as read back: a first job without integrals (`kira_job(family, name=...)`)
reduces the top sector and lists the masters in `results/<name>/masters` (`read_masters`). The
integrals needed are the masters' derivatives along the chosen invariants,
`system_integrals(family, masters, invariants)`. A second job, `kira_job(family, name=...,
integrals=...)`, reduces exactly these. If its reductions use an integral outside the given
masters, the assembly stops with an error rather than mixing two bases.

**Table.** The second job writes `results/<name>/kira_integrals.inc`, for FORM: blocks
`id name(n1,...,nN) = + name(m)*(coefficient) ... ;`, with `num(...)` and `den(...)` around the
numerator and denominator, `^` for powers, `d` for the dimension and the invariants under the
names of the export. `read_reductions(directory, name, invariants)` reads it into
`{n: {m: coefficient}}` in Kira's sign and names. The file is not evaluated: a small
recursive-descent parser reads integers, names, `+ - * /`, `^` with a non-negative integer
exponent (the only powers Kira writes), parentheses, `num(...)` and `den(...)`, and builds the
coefficient from SymPy's constructors; the only names it accepts are `d` and the invariants of
the job, and anything else is an error that names the line. Masters do not appear as targets. An integral
of a zero sector reduces to zero; the zero sectors are read from `sectormappings/<name>/
trivialsector` (`read_trivial_sectors`).

**Signs and names.** Kira's integrals are $J^K(n) = \prod_\alpha s_\alpha^{n_\alpha} J(n)$ with the
signs `KiraJob.signs` (the module docstring of `kira.py`), so a reduction
$J^K(n) = \sum c_m J^K(m)$ becomes $J(n) = \sum_m \sigma(n)\sigma(m)\,c_m\, J(m)$,
$\sigma(n) = \prod s_\alpha^{n_\alpha}$. Kira's names go back to the family's symbols by
`KiraJob.symbols`, and `d` to the dimension of the integral. `kira_reductions(family, job,
directory)` does both.

## The connection matrix

For masters $m_1, \dots, m_r$ and an invariant $x$, $\partial_x J(m_i)$ is reduced to
$\sum_k M^x_{ik} J(m_k)$; `connection_matrix(family, masters, reductions, x)` returns $M^x$ with
entries in the invariants and the dimension. Integrability is $\partial_x M^y - \partial_y M^x +
[M^y, M^x] = 0$ in this convention, $Y' = MY$ (Wei22 Eq. (6.57), p. 169, writes it for
$A = -M$).

On a line $z(t) = z_0 + t v$ with rational $z_0$, $v$, every invariant given a value in $z_0$, the
system is $dY/dt = M(t) Y$, $M = \sum_x v_x M^x(z(t))$. **Numbers are substituted** after the
reduction: Kira reduces with symbolic invariants and dimension, and the line and a rational
dimension are put into the derivative coefficients and into each reduction coefficient before
they are combined, so that only rational functions of $t$ over $\mathbb Q$ are added.
`line_system(family, masters, reductions, base, direction, dimension=...)` returns this matrix,
which `feynkit.deq.local_analysis` accepts. With `dimension=None` the dimension stays a symbol
and the matrix is over $\mathbb Q(D)(t)$, which costs nothing extra but is not accepted by
`feynkit.deq`.

**Checks against print.** The bubble with masses $m_1 \ne m_2$ in $p^2$ against Rem97 Eqs. (20)
and (21), pp. 6-7 (Euclidean $p^2$ there, so $p^2_{\text{Rem97}} = -p^2$): the masters' row
entries exactly, and the exponents at $p^2 = 0$, the pseudo-threshold $(m_1 - m_2)^2$, the
threshold $(m_1 + m_2)^2$ and infinity against the residues of Eq. (21). The equal-mass bubble
against Wei22 Eq. (6.66), p. 170. The equal-mass sunrise against the system of Wei22
Eqs. (6.84)-(6.87), p. 175, with $x = -p^2/m^2$, $m^2 = 1$, and the second-order equation of its top
sector derived from the assembled system against LR04 Eq. (2.9), p. 3 ($z = -p^2$ there). A
triangle with equal masses, $p_1^2 = 0$ and two external invariants $p_2^2$, $p_3^2$: the
integrability condition for every pair of invariants, exactly, at one rational point, and a line
that is not a coordinate axis. The homogeneity relation $\sum_x w_x\, x\, M^x = \operatorname{diag}(LD/2 - |m_i|)$
(Wei22 Eq. (6.51), p. 168, with $w_x = 1$ for an invariant of mass dimension two), which every
assembled system must satisfy, is a further check on every family.

## Module and functions

`feynkit/family_deq.py`:

- `family_invariants(family)`: the invariants, sorted by name.
- `derivative(family, n, invariant)`: $\partial_x J(n)$ as `{index: coefficient}`.
- `system_integrals(family, masters, invariants=None)`: the integrals to reduce.
- `kira_reductions(family, job, directory)`: the table in the family's signs and symbols.
- `connection_matrix(family, masters, reductions, invariant)`: $M^x$.
- `line_system(family, masters, reductions, base, direction, dimension=None, variable=None)`:
  $M(t)$.

`feynkit/exporters/kira.py`: `read_reductions(directory, name, invariants)`.

feynkit does not run Kira. The tests that do are skipped unless the environment variables
`FEYNKIT_KIRA` (the binary) and `FERMATPATH` are set; the assembly is tested without Kira from
tables stored under `tests/data/kira/`.

## Not done

Dimension-shift relations (Wei22 Sec. 6.2) are not needed and not used. No choice of masters
other than Kira's; no preferred-masters file. No canonical or Fuchsian form, no change of
master basis beyond what a test does by hand. Integrals with symbolic powers. Families whose
Gram matrix of external momenta is singular. Speed: the coefficients are combined in SymPy,
which suits the small families in view and not large reductions.
