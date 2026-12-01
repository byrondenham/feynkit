# Local analysis of linear systems

Design note for `feynkit/deq.py`: the singular places of a system $Y' = M(t)\,Y$, with $M$ an
$n \times n$ matrix over $\mathbb{Q}(t)$, whether each is a regular singularity, and the local
exponents there, in exact arithmetic; and a helper that fits exponents affine in one parameter.

## Sources

- Lee14: R. N. Lee, "Reducing differential equations for multiloop master integrals",
  arXiv:1411.0911, JHEP 04 (2015) 108. Page numbers are those of the arXiv PDF.
- BM14: M. A. Barkatou and S. S. Maddah, "On the reduction of singularly-perturbed linear
  differential systems", arXiv:1401.5438. Page numbers are those of the arXiv PDF.
- Bar17: M. A. Barkatou, "Apparent singularities of differential systems with rational function
  coefficients", slides of a talk at the ESI workshop "Computer Algebra in Combinatorics",
  Vienna, November 2017, numbered as in the PDF (43 slides).
- Mat15: K. Matsumoto, "Monodromy representations of hypergeometric systems with respect to
  fundamental series solutions", arXiv:1502.01826.

Moser's paper (J. Moser, "The order of a singularity in Fuchs' theory", Math. Z. 72 (1960)
379-398) and the papers of Barkatou and Pflügel on Moser reduction were not available to read.
Moser's theorems are used here as BM14 and Bar17 state them, with BM14's pointer to Theorems 1
and 2, p. 381 of Moser's paper.

## Definitions

A place of $\mathbb{Q}(t)$ is a monic irreducible $f \in \mathbb{Q}[t]$ or infinity. At a finite
place with root $\alpha$, set $x = t - \alpha$; at infinity set $x = 1/t$, so that
$dY/dx = -x^{-2} M(1/x)\,Y$ (Lee14 Def. 2, p. 3 uses the same chart). Write the local matrix as
$$M(x) = A_0 x^{-p-1} + A_1 x^{-p} + O(x^{-p+1}), \qquad A_0 \ne 0.$$
$p$ is the Poincaré rank; $p = 0$ is a simple pole, and $A_0$ is then the residue (Lee14 Def. 2,
p. 3). A change of basis $Y = T\,\tilde Y$ with $T \in GL_n$ over the Laurent series gives
$\tilde M = T^{-1}(MT - T')$ (Bar17 slide 4). A place is singular for the module when it is a pole
of $M$; the module reports exactly the poles of the given $M$, including those a change of basis
could remove. The point is a regular singularity when solutions grow at most like a power of $x$
in sectors (Lee14 Def. 1, p. 3), equivalently when some change of basis gives a simple pole
(Bar17 slide 7).

## Algorithm

**Choice.** Reduction to a simple pole, place by place, with the rank-lowering step of Lee14
Sec. 3 (pp. 4-8), which follows Moser and Barkatou and Pflügel (Lee14 p. 8). The alternative, a
cyclic vector and the indicial polynomial of the scalar operator, was rejected for three reasons:
the operator has apparent singularities where the cyclic vector degenerates, so its singular places
are not those of the system; its exponents at a true singular place are shifted by integers that
depend on the chosen vector; and its coefficients grow quickly with $n$, while the reduction works
on one local expansion at a time with $n \times n$ constant matrices.

**Moser's criterion.** With $r = \operatorname{rank} A_0$, Moser's rank is
$m(A) = \max(0, p + r/n)$, and $\mu$ is its minimum over changes of basis; the system is regular
singular when $\mu \le 1$, and for $m(A) > 1$ one has $m(A) > \mu$ if and only if
$x^r \det(\lambda I + A_0/x + A_1)|_{x=0}$ vanishes identically in $\lambda$ (BM14 pp. 3-4, Eqs. (3)
and (4), citing Moser's Theorems 1 and 2; Bar17 slides 14 and 15, which also give the converse:
regular singular if and only if $\mu = 1$ in their normalisation). A nilpotent $A_0$ is necessary
for lowering $p$ (Lee14 p. 4; Bar17 slide 14).

**The step.** For $p \ge 1$ and nilpotent $A_0$, take a Jordan basis $u_k^{(\alpha)}$ of $A_0$
ordered by decreasing cell size and its dual $v_k^{(\alpha)}$ (Lee14 (3.3)-(3.7), p. 5). The
criterion is equivalent to $\det(L_0 + \lambda L_1) \equiv 0$ with
$L(\lambda) = [v_k^{(0)\dagger}(A_1 + \lambda I)u_l^{(0)}]$ (Lee14 (3.10)-(3.11), p. 5). Lee14's
Algorithm 1 (p. 6) changes the Jordan basis so that $L_0$ has the zero pattern of Claim 1, and
then the projector $P = \sum_{k \in S \cup \{k_0\}} u_k^{(0)} v_k^{(n_k)\dagger}$ (Claim 2, (3.20),
p. 7) gives a transformation that strictly lowers the rank of $A_0$, with new leading term
$\bar P A_0 + \bar P A_1 P$, $\bar P = I - P$ ((3.22), p. 7). Lee14 uses the balance
$\bar P + \frac{x - x_2}{x} P$ between $0$ and a second point $x_2$ ((2.6), p. 4); the factor
$\frac{x - x_2}{x}$ is $\frac{1}{x}$ times a unit at $0$, so locally the module applies
$T = \bar P + x^{-1}P$, $T^{-1} = \bar P + xP$, for which
$$\tilde M = (\bar P + xP)\,M\,(\bar P + x^{-1}P) + x^{-1}P .$$
Each step lowers $\operatorname{rank} A_0$, and when $A_0$ reaches zero $p$ drops by one
(Lee14 p. 8). The loop stops in one of three ways.

- A simple pole: the place is regular.
- $p \ge 1$, $A_0$ nilpotent and the criterion failing: the form is Moser-irreducible, so
  $m(A) = \mu$, and $\mu = p + r/n > 1$ since $r \ge 1$; the place is irregular (BM14 pp. 3-4;
  Bar17 slide 15).
- $p \ge 1$ and $A_0$ not nilpotent: here Moser's rank need not be minimal. With
  $A_0 = \operatorname{diag}(1, N)$, $N$ a nilpotent Jordan block of size two, and
  $(A_1)_{32} = 0$, the polynomial $\theta$ vanishes identically, so a Moser reduction exists and
  lowers $r$ while $p$ stays the same. What is used instead is that a nilpotent leading term is
  necessary for any change of basis that lowers the Poincaré rank (Lee14 p. 4, citing Moser).
  So no form at this place has Poincaré rank below $p \ge 1$, in particular no
  simple pole, and the place is irregular (Bar17 slide 7). The underlying reason, a formal
  solution whose exponential part has slope $p$, is not argued here or in the sources read.

Lee14 p. 8 states both irregular cases together ("If at some step either of these two conditions
fails, then the point is irregular").

**Regularity is decided exactly**, by these two tests on exact matrices.

For an irregular place the module also returns the Poincaré rank $p$ at which the loop stopped,
and this is the least Poincaré rank over all changes of basis. When $A_0$ is not nilpotent this is
the necessary condition just quoted. When $A_0$ is nilpotent and the criterion fails, the
stopping form has $m = \mu$ with $r \ge 1$, and a form of rank $p' \le p - 1$ would have
$m \le p' + 1 \le p < \mu$, which is impossible.

**Precision.** The module works with truncated Laurent series. One step needs the coefficient
of $x^{k+1}$ of $M$ to produce that of $x^k$ of $\tilde M$, so each step costs one term. The rank
of $A_0$ falls at each step and $p$ falls when it reaches zero, so there are at most $n(p_0 + 1)$
steps from an initial rank $p_0$, and the expansion is taken to that many terms beyond the residue
plus a margin. An exhausted expansion would raise an error rather than return a guess.

## Places of degree above one

At a place $f$ of degree $d > 1$ the computation runs in the residue field
$K = \mathbb{Q}[t]/(f)$, with $\alpha$ the class of $t$ and $x = t - \alpha$: the expansions of the
entries are Taylor shifts and power-series quotients over $K$, and every step above uses field
operations only. The result is the same at every root of $f$ up to the conjugation of $K$, since a
field embedding $K \to \mathbb{C}$ sending $\alpha$ to a root carries the whole computation to the
computation at that root. In particular the characteristic polynomial of the residue has
coefficients in $K$, and when they are rational the exponents are the same at all $d$ roots.

Exact arithmetic in $K$ was chosen over the alternative of reducing at primes where $f$ splits
and reconstructing from two primes: the sizes in view are small, and arithmetic in a number field
of small degree $d$ costs a factor of order $d^2$ per operation over $\mathbb{Q}$, while the
modular route would need a proof that the pivots and ranks of the reduction survive reduction
modulo $p$, at each step.

## What is returned

For each place: the place, its degree, the pole order in the given basis, whether it is regular,
and for an irregular place its least Poincaré rank. For a regular place: the characteristic
polynomial of the residue of the simple-pole form reached, its factorisation into irreducible
factors with multiplicities, and the exponents, the roots of the linear factors with
multiplicities.

**When the polynomial does not split.** The factorisation is over $\mathbb{Q}$ when all the
coefficients are rational, and over $K$ otherwise. The exponents list holds the roots of the linear
factors only, `split` is false, and the irreducible factors of higher degree are returned as
polynomials, with coefficients written as polynomials in $t$ reduced modulo $f$. No floating-point
roots are given.

## What is invariant under a change of basis

Let $T$ be invertible over $\mathbb{C}((x))$, possibly with poles at the place.

1. **Regularity** does not depend on the basis: it is defined by the growth of solutions, which a
   matrix with at most poles changes by a power of $x$ (Lee14 Def. 1, p. 3; Bar17 slide 7).
2. **Holomorphic changes of basis.** If $T$ and $T^{-1}$ are power series ($T(0)$ invertible,
   Lee14 Def. 3, p. 4) and $M$ has a simple pole with residue $A_0$, then $\tilde M$ has a simple
   pole with residue $T(0)^{-1}A_0T(0)$: the term $T^{-1}T'$ is holomorphic. The exponents are then
   unchanged, with multiplicities. If the given $M$ already has a simple pole at a place, the
   module applies no transformation and returns the eigenvalues of its residue, so for such inputs
   the exponents are exactly invariant under holomorphic changes of basis.
3. **Meromorphic changes of basis.** The multiset of exponents modulo $\mathbb{Z}$, with
   multiplicities, is invariant, and nothing finer is. The argument: the balances of Lee14 Claim 3
   (p. 9) change one eigenvalue of the residue by $\pm 1$ and leave the others (Prop. 1, p. 8), and
   bring any simple-pole form to one whose eigenvalues have real parts in $[a, a + 1)$; for that
   form the local monodromy is conjugate to $\exp(2\pi i A_0)$ (Lee14 (3.33), p. 9). Its eigenvalues
   are $e^{2\pi i\lambda}$ for the eigenvalues $\lambda$ of any simple-pole form. A change of basis
   by a matrix that is single-valued near the place conjugates the monodromy, so the
   $e^{2\pi i \lambda}$ with multiplicities do not depend on the basis.
4. **Not invariant.** The individual integer shifts are not: the companion system of Gauss's
   equation in the basis $(y, y')$ has residue eigenvalues $\{0, -c\}$ at $0$, and in the basis
   $(y, x y')$ $\{0, 1 - c\}$. Neither is their sum, which a change of basis moves by the order of
   $\det T$ at the place, since $\operatorname{tr}(T^{-1}T') = (\det T)'/\det T$.

The module therefore states its exponents as those of a simple-pole form; tests after a random
change of basis compare multisets modulo $\mathbb{Z}$, and tests on bases that already have simple
poles compare exact values. The module does not normalise the residue (Lee14 Claim 3) and so does
not decide whether a regular place is apparent; Lee14 (p. 9) and Bar17 (slides 7-8) describe how.

## Parameters

Version one takes numbers for every parameter. `fit_affine_exponents` substitutes rational values
$\nu_1, \dots, \nu_k$ of one parameter, computes the exponents at one place for each, and looks
for $n$ affine functions $a_i + b_i\nu$ whose values at every $\nu_j$ are the computed multiset. It
pairs the exponents at the first two values in all ways, keeps the lines that pass through an
exponent at every other fitting value, and searches for a selection of $n$ lines that reproduces
every multiset. It then checks the fit at a further value not used in fitting. It raises an error
when no fit exists, when more than one does (more values are needed), or when the check fails. The
fit is evidence on finitely many values, not a proof of affine dependence. Because exponents are
defined only modulo $\mathbb{Z}$ across bases, the values should avoid those at which the residue
becomes resonant and the reduction may pick other integer shifts.

## Tests

Gauss's equation in the basis $(y, x(1-x)y')$, with simple poles at $0$ and $1$ and Poincaré rank
one at infinity, against the Riemann scheme of Mat15 (2), p. 3: exponents $\{0, 1 - c\}$ and
$\{0, c - a - b\}$ exactly, $\{a, b\}$ modulo $\mathbb{Z}$; the companion system of ${}_3F_2$ in the
basis $(y, \theta y, \theta^2 y)$ against Mat15 (7), p. 8, exactly at $0$ and modulo $\mathbb{Z}$ at $1$
and infinity; Gauss pulled back by $x = t^2 + 1$, with a place $t^2 + 1$ of degree two above
$x = 0$ (exponents unchanged, since $x$ is unramified there) and ramified places $t = 0$ and
infinity (exponents doubled, since $dx/x = 2\,dt/t$ there up to a holomorphic term); each of these
after a random rational change of basis with poles at the place, fixed seed, compared modulo
$\mathbb{Z}$; Bessel's equation, regular at $0$ with exponents $\pm\nu$ and irregular of Poincaré
rank one at infinity; a place at which every exponent is a non-negative integer, both Gauss with
$c$ a negative integer and a pole created by a change of basis of $Y' = 0$; the affine fit on
Gauss with one parameter varied; and the example of Bar17 (slides 11-13), a system of rank four
with a place $z^3 - 2$ of degree three, regular there and irregular at $0$, whose exponents at
$z^3 - 2$ must agree modulo $\mathbb{Z}$ with those of the equivalent simple-pole system printed on
the same slide. There the characteristic polynomial has a cubic factor irreducible over the residue
field, which tests the non-split output.

## Out of scope

Normalising residues and deciding apparent singularities; the exponential parts at an irregular
place (Newton polygons, ramification); parameters kept symbolic; global reduction to a Fuchsian
form.
