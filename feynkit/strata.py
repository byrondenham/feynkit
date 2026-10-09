"""
Euler characteristics of subvarieties of the torus, and the strata of the singular locus of a
face polynomial.

:func:`singular_strata` and :func:`singular_strata_from_polynomial` cut the singular locus of
the polynomial on the orbit of every face of the Newton polytope into locally closed pieces on
which the torus-cut Milnor number is constant; see :class:`StrataAnalysis`. Faces whose
normal cone is not smooth are handled in the chart of a finite quotient when the cone is
simplicial, and otherwise through a smooth subdivision of the cone.
:func:`stratum_sum` and :func:`stratum_sum_from_polynomial` add the Euler characteristics of the
pieces, cut with a generic hypersurface, weigh them by mu^T and compare the sum with the drop of
the number of critical points below the volume of the Newton polytope; see :class:`StratumSum`.

:func:`torus_euler_characteristic` computes chi((V(I) cap T) minus V(h)), the topological
Euler characteristic of the closed subvariety V(I) of the torus T = (C^*)^d with the
hypersurface V(h) removed.

Let A be a closed irreducible subvariety of T of dimension k and h a function that does not
vanish identically on A. If A is smooth, the very affine variety A minus V(h) has
(-1)^k chi(A minus V(h)) critical points of t^b h^(-s) for generic exponents b and s, counted
with multiplicity (J. Huh, "The maximum likelihood degree of a very affine variety", Compos.
Math. 149 (2013) 1245-1266, Thm 1(iii); p. 2 of the arXiv version, arXiv:1207.0553v3). For singular A let u be a combination of the minors of the
Jacobian matrix that cut out Sing A, with random coefficients. Then A minus V(hu) is smooth, and

    chi(A minus V(h)) = (-1)^k #crit(t^b h^(-s_1) u^(-s_2)) on A minus V(hu)
                        + chi((A cap V(u)) minus V(h)),

the second term being of lower dimension (additivity of chi over the closed set V(u)). The
critical points are the points of A where the log-differential of t^b h^(-s_1) u^(-s_2) lies in
the span of the differentials of the generators of A: Lagrange multipliers where A is cut out by
codim A generators, the minors of size codim A + 1 of the Jacobian matrix, bordered by that
differential, otherwise. A Rabinowitsch variable w with 1 - w t_1 ... t_d h u = 0 removes the
points on the coordinate hyperplanes, V(h) and V(u). A closed set that is not irreducible is
cut into its prime components, and chi of the union follows by inclusion and exclusion over
their intersections. A point set counts the points off V(h).

The computation runs over a prime field F_p, at the two largest primes below 2^29 that divide
no numerator or denominator of a coefficient of the input, once for each prime, and the two
values must agree. The decompositions are Singular's (minAssGTZ), the exponents and the
coefficients of u are drawn from a seed, and the critical points are counted by the dimension of
the quotient ring, with multiplicity: by Singular's vdim, or with ``backend="msolve"`` by
msolve. Like :func:`~feynkit.point_count.critical_point_count`, the result holds for all but
finitely many primes and generic exponents, so it is a cross-check, not a certificate. The
Euler characteristics of the components of a variety over F_p stand in for those over Q.

Every ComputationError raised for an input the computation cannot decide has a message that
starts with "undecided: " and goes on with the reason.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import random
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import sympy as sp

from .core.exceptions import ComputationError, ValidationError
from .degeneracy import _support
from .landau import _check_timeout, _singular_binary
from .lattice_invariants import lattice_points
from .milnor import (
    NumberField,
    TorusCutMilnorNumber,
    _field,
    _smooth_chart,
    torus_cut_milnor_number,
)
from .point_count import (
    _msolve_binary,
    _msolve_count,
    _singular_polynomial,
    critical_point_count,
)
from .polytope import PolytopeData, lattice_coordinates, polytope_data
from .toric import (
    NormalCone,
    OrbitChart,
    normal_cone,
    orbit_chart,
    orbit_cones,
    quotient_chart,
    smooth_subdivision,
)

if TYPE_CHECKING:
    from .integral import FeynmanIntegral

__all__ = [
    "ConditionFailure",
    "StrataAnalysis",
    "Stratum",
    "StratumSum",
    "singular_strata",
    "singular_strata_from_polynomial",
    "stratum_sum",
    "stratum_sum_from_polynomial",
    "torus_euler_characteristic",
]

# Primes stay below 2^29, where Singular's prime fields work in every ring and msolve 0.10.1
# (which fails above about 1.5e9) runs in little memory.
_PRIME_LIMIT = 2**29

_BACKENDS = ("singular", "msolve")

_HEADER = 'LIB "primdec.lib";\nLIB "elim.lib";\n'


@dataclass(frozen=True)
class _Component:
    """A prime component of a closed set of the torus, over F_p."""

    gens: str
    dim: int
    count: int  # the number of generators in ``gens``
    key: str  # the reduced Gröbner basis, the same for equal sets


def _undecided(reason: str) -> ComputationError:
    return ComputationError(f"undecided: {reason}")


def _singular_run(text: str, singular: str, timeout: float) -> str:
    """What Singular prints for the script text.

    Raises
    ------
    ComputationError
        If Singular runs past the timeout, exits with an error status or reports an error.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "strata.sing"
        path.write_text(text)
        try:
            run = subprocess.run(
                [singular, "-q", "--no-warn", str(path)],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                timeout=timeout,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired as exc:
            raise _undecided(f"Singular ran past timeout={timeout} s") from exc
    # Singular reports an error in the script on stdout, after a question mark.
    error = next((line for line in run.stdout.splitlines() if line.lstrip().startswith("?")), None)
    if run.returncode != 0 or error is not None:
        reason = " ".join((error or run.stderr).split())[:100] or f"exit status {run.returncode}"
        raise _undecided(f"Singular failed: {reason}")
    return run.stdout


class _Run:
    """The computation at one prime."""

    def __init__(
        self,
        *,
        prime: int,
        dimension: int,
        removed: str,
        seed: int,
        backend: str,
        timeout: float,
        singular: str,
        msolve: str | None,
    ) -> None:
        self.prime = prime
        self.d = dimension
        self.names = [f"v{i}" for i in range(dimension)]
        self.product = "*".join(self.names)
        self.removed = removed
        self.rng = random.Random(f"{seed}:{prime}")
        self.backend = backend
        self.timeout = timeout
        self.singular = singular
        self.msolve = msolve

    # -- running the solvers ------------------------------------------------------------------

    def ring(self) -> str:
        return f"ring R = {self.prime}, ({','.join(self.names)}), dp;\n"

    def singular_output(self, script: str) -> str:
        """What Singular prints for the script.

        Raises
        ------
        ComputationError
            If Singular runs past the timeout, exits with an error status or reports an error.
        """
        return _singular_run(
            _HEADER + self.ring() + script + "quit;\n", self.singular, self.timeout
        )

    def msolve_count(self, names: Sequence[str], system: str) -> int:
        """The number of solutions of the system modulo the prime, with multiplicity.

        Raises
        ------
        ComputationError
            If msolve runs past the timeout, the solutions are not a finite set, or msolve
            fails or prints something else.
        """
        assert self.msolve is not None
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "strata.ms"
            target = Path(tmp) / "strata.out"
            lines = system.replace(",", ",\n")
            source.write_text(f"{','.join(names)}\n{self.prime}\n{lines}\n")
            try:
                run = subprocess.run(
                    [self.msolve, "-t", "1", "-f", str(source), "-o", str(target)],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    check=False,
                    timeout=self.timeout,
                    cwd=tmp,
                )
            except subprocess.TimeoutExpired as exc:
                raise _undecided(f"msolve ran past timeout={self.timeout} s") from exc
            output = target.read_text() if target.exists() else ""
        if run.returncode != 0 or not output.strip():
            shown = " ".join((run.stderr or run.stdout or "nothing").split())[:100]
            raise _undecided(f"msolve failed: {shown}")
        try:
            count = _msolve_count(output)
        except RuntimeError as exc:
            raise _undecided(f"msolve printed an unexpected result: {exc}") from exc
        if count < 0:
            raise _undecided("the critical points do not form a finite set")
        return count

    # -- decomposition ------------------------------------------------------------------------

    def components(self, gens: str) -> list[_Component]:
        """The prime components over F_p of V(gens) in the torus."""
        out = self.singular_output(
            f"ideal Z = {gens};\n"
            f"Z = sat(Z, ideal({self.product}));\n"
            'if (dim(std(Z)) < 0) { print("EMPTY"); quit; }\n'
            "list L = minAssGTZ(Z);\n"
            "ideal C;\n"
            "option(redSB);\n"
            "for (int i = 1; i <= size(L); i++) {\n"
            "  C = simplify(L[i], 2);\n"
            '  print("COMP " + string(dim(std(C))) + " " + string(size(C)) + " " + string(std(C)) + " ; " + string(C));\n'
            "}\n"
        )
        if "EMPTY" in out:
            return []
        found = [
            _Component(m.group(4).strip(), int(m.group(1)), int(m.group(2)), m.group(3).strip())
            for m in re.finditer(r"^COMP (-?\d+) (\d+) (.*) ; (.*)$", out, re.MULTILINE)
        ]
        if not found:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of components")
        return found

    def transverse(self, gens: str, dimension: int, removed: Sequence[str]) -> bool:
        """Whether d(h) restricted to the piece never vanishes on the piece and V(h).

        The piece is V(gens), of the given dimension, less the sets V(R) for R in ``removed``,
        which lie inside it. It is smooth, so its Jacobian matrix has rank equal to its
        codimension c at its points, and d(h) restricted to it vanishes at a point of V(h)
        exactly when the Jacobian matrix of the generators and h has rank at most c there:
        when its minors of size c + 1 vanish. The piece is transverse to V(h) when no point
        of the piece satisfies this.
        """
        codim = self.d - dimension
        script = (
            f"ideal G = {gens};\npoly h = {self.removed};\nideal I = G, h;\n"
            "matrix J = jacob(I);\n"
            f"if (nrows(J) >= {codim + 1} && ncols(J) >= {codim + 1}) "
            f"{{ I = I, minor(J, {codim + 1}); }}\n"
            f"I = sat(I, ideal({self.product}));\n"
        )
        for ideal in removed:
            script += f"I = sat(I, ideal({ideal}));\n"
        script += 'if (dim(std(I)) < 0) { print("TRANSVERSE"); } else { print("NOT"); }\n'
        out = self.singular_output(script)
        if "TRANSVERSE" in out:
            return True
        if "NOT" in out:
            return False
        raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of a verdict")

    # -- Euler characteristics ----------------------------------------------------------------

    def closed(self, gens: str) -> int:
        """chi(V(gens) minus V(h)) in the torus."""
        return self.union(self.components(gens))

    def union(self, family: Sequence[_Component]) -> int:
        """chi of the union of the sets V(A) in the family, minus V(h).

        The union is the disjoint union of the sets A_i minus the earlier A_j, and chi is
        additive over disjoint unions of constructible pieces, so
        chi(union) = sum_i [chi(A_i) - chi(A_i cap (A_1 cup ... cup A_{i-1}))], the last set
        being the union of the components of the intersections A_i cap A_j, handled the same
        way. A member inside an earlier one adds nothing. Larger sets come first, so each
        intersection has smaller dimension than A_i unless A_i lies inside A_j.
        """
        ordered = sorted({c.key: c for c in family}.values(), key=lambda c: -c.dim)
        total = 0
        for i, comp in enumerate(ordered):
            pool: dict[str, _Component] = {}
            inside = False
            for earlier in ordered[:i]:
                found = self.components(f"{comp.gens},{earlier.gens}")
                if any(c.key == comp.key for c in found):
                    inside = True
                    break
                pool.update((c.key, c) for c in found)
            if inside:
                continue
            total += self.open(comp)
            if pool:
                total -= self.union(list(pool.values()))
        return total

    def open(self, comp: _Component) -> int:
        """chi(A minus V(h)) for the irreducible A = V(comp) of the torus."""
        d, k = self.d, comp.dim
        c = d - k
        prime, rng = self.prime, self.rng
        exponents = [rng.randrange(1, prime) for _ in range(d)]
        s1, s2 = rng.randrange(1, prime), rng.randrange(1, prime)
        script = (
            f"ideal A = {comp.gens};\nint m = size(A);\npoly h = {self.removed};\nint i;\nint j;\n"
            "ideal sA = std(A);\n"
            'if (reduce(h, sA) == 0) { print("VANISH"); quit; }\n'
        )
        if k == 0:
            script += 'ideal Zh = sat(A, ideal(h));\nprint("POINTS " + string(vdim(std(Zh))));\n'
            return self._read_points(self.singular_output(script))
        # u, a random combination of the minors that cut out the singular locus.
        if c == 0:
            script += "ideal MI = 1;\n"
        else:
            script += (
                f"matrix JC[m][{d}];\n"
                f"for (i = 1; i <= m; i++) {{ for (j = 1; j <= {d}; j++) "
                "{ JC[i, j] = diff(A[i], var(j)); } }\n"
                f"ideal MI = minor(JC, {c});\n"
            )
        most = math.comb(comp.count, c) * math.comb(d, c) if c else 1
        coefficients = ",".join(str(rng.randrange(1, prime)) for _ in range(most))
        script += (
            f"ideal SA = sat(A + MI, ideal({self.product}));\n"
            "poly u = 1;\n"
            "if (dim(std(SA)) >= 0) {\n"
            f"  intvec cf = {coefficients};\n"
            "  u = 0;\n"
            "  for (i = 1; i <= ncols(MI); i++) { u = u + cf[i] * MI[i]; }\n"
            "  u = reduce(u, sA);\n"
            '  if (u == 0) { print("UZERO"); quit; }\n'
            "}\n"
            "ideal AU = 1;\n"
            "if (u != 1) { AU = sat(A + ideal(u), ideal(" + self.product + ")); }\n"
            'print("AU " + string(AU));\n'
            'print("AUDIM " + string(dim(std(AU))));\n'
        )
        # The critical system, in a ring that adds the multipliers and the Rabinowitsch variable.
        lagrange = comp.count == c
        extra = [f"l{i}" for i in range(c)] if lagrange else []
        system_names = [*self.names, *extra, "w"]
        script += f"ring S = {prime}, ({','.join(system_names)}), dp;\n"
        script += "ideal A = imap(R, A);\npoly h = imap(R, h);\npoly u = imap(R, u);\n"
        script += "ideal G = A;\n"
        border = [
            f"{exponents[j]}*h*u - {s1}*{self.names[j]}*diff(h, {self.names[j]})*u"
            f" - {s2}*{self.names[j]}*diff(u, {self.names[j]})*h"
            for j in range(d)
        ]
        if lagrange:
            for j in range(d):
                terms = "".join(
                    f" - {extra[i]}*{self.names[j]}*diff(A[{i + 1}], {self.names[j]})"
                    for i in range(c)
                )
                script += f"G = G + ideal({border[j]}{terms});\n"
        else:
            script += f"matrix M[{comp.count + 1}][{d}];\n"
            for i in range(comp.count):
                for j in range(d):
                    script += f"M[{i + 1}, {j + 1}] = {self.names[j]}*diff(A[{i + 1}], {self.names[j]});\n"
            for j in range(d):
                script += f"M[{comp.count + 1}, {j + 1}] = {border[j]};\n"
            script += f"G = G + minor(M, {c + 1});\n"
        script += f"G = G + ideal(1 - w*{self.product}*h*u);\n"
        if self.backend == "singular":
            script += (
                'ideal GS = std(G);\nprint("CRIT " + string(dim(GS)) + " " + string(vdim(GS)));\n'
            )
        else:
            script += 'print("SYSTEM " + string(simplify(G, 2)));\n'
        out = self.singular_output(script)
        if "VANISH" in out:
            return 0
        if "UZERO" in out:
            raise _undecided("the random combination of minors vanished on a component")
        count = self._read_count(out, system_names)
        value = -count if k % 2 else count
        rest = re.search(r"^AU (.*)$", out, re.MULTILINE)
        rest_dim = re.search(r"^AUDIM (-?\d+)$", out, re.MULTILINE)
        if rest is None or rest_dim is None:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of the cut by u")
        if int(rest_dim.group(1)) >= k:
            raise _undecided("the random combination of minors vanished on a component")
        if rest.group(1).strip() != "1":
            value += self.closed(rest.group(1).strip())
        return value

    def _read_points(self, out: str) -> int:
        if "VANISH" in out:
            return 0
        found = re.search(r"^POINTS (\d+)$", out, re.MULTILINE)
        if found is None:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of a point count")
        return int(found.group(1))

    def _read_count(self, out: str, names: Sequence[str]) -> int:
        """The number of critical points in the output of the system script."""
        if self.backend == "singular":
            found = re.search(r"^CRIT (-?\d+) (\d+)$", out, re.MULTILINE)
            if found is None:
                raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of a count")
            if found.group(1) not in ("0", "-1"):
                raise _undecided("the critical points do not form a finite set")
            return int(found.group(2))
        system = re.search(r"^SYSTEM (.*)$", out, re.MULTILINE)
        if system is None:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of a system")
        return self.msolve_count(names, system.group(1).strip())


def _validate(
    generators: object, variables: object, remove: object, seed: object, backend: object
) -> tuple[list[sp.Poly], tuple[sp.Symbol, ...], sp.Poly | None]:
    if backend not in _BACKENDS:
        raise ValidationError(f"backend must be 'singular' or 'msolve', not {backend!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValidationError(f"seed must be an integer, not {seed!r:.60}")
    if (
        not isinstance(variables, Sequence)
        or isinstance(variables, str)
        or not variables
        or not all(isinstance(x, sp.Symbol) for x in variables)
        or len(set(variables)) != len(variables)
    ):
        raise ValidationError("variables must be one or more distinct symbols")
    names = tuple(variables)
    if isinstance(generators, str) or not isinstance(generators, Sequence):
        raise ValidationError("generators must be a sequence of polynomials")

    def poly(expr: object, what: str) -> sp.Poly:
        try:
            value = sp.sympify(expr)
        except (sp.SympifyError, TypeError) as exc:
            raise ValidationError(f"{what} must be a polynomial, not {expr!r:.60}") from exc
        if value.free_symbols - set(names):
            raise ValidationError(f"{what} has symbols other than the variables")
        try:
            return sp.Poly(sp.expand(value), *names, domain="QQ")
        except (sp.PolynomialError, sp.CoercionFailed) as exc:
            raise ValidationError(
                f"{what} must be a polynomial with rational coefficients in the variables"
            ) from exc

    polys = [poly(g, "a generator") for g in generators]
    removed = None if remove is None else poly(remove, "remove")
    return polys, names, removed


def _two_primes(polys: Sequence[sp.Poly]) -> list[int]:
    """The two largest primes below 2^29 that divide no numerator or denominator of a
    coefficient of the polynomials."""
    avoided = {abs(int(n)) for poly in polys for q in poly.coeffs() for n in (q.p, q.q)}
    primes: list[int] = []
    p = _PRIME_LIMIT
    while len(primes) < 2:
        p = sp.prevprime(p)
        if all(n % p for n in avoided):
            primes.append(p)
    return primes


def torus_euler_characteristic(
    generators: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    *,
    remove: sp.Expr | None = None,
    seed: int = 0,
    backend: str = "singular",
    timeout: float = 300,
) -> int:
    """chi((V(I) cap T) minus V(h)), the Euler characteristic of a subvariety of the torus.

    T = (C^*)^d, I is the ideal generated by ``generators`` and h is ``remove``. The Euler
    characteristic is the topological one, with compact support or not alike for complex
    varieties. With no generators, or generators that are all 0, V(I) is the torus. Where
    nothing of V(I) lies in the torus, or all of it lies in V(h), the result is 0.

    The computation follows the formula in the module docstring, after J. Huh, Compos. Math.
    149 (2013) 1245-1266, Thm 1(iii) (p. 2 of the arXiv version): the number of critical points of a generic master
    function on the smooth part, plus the Euler characteristic of the lower-dimensional locus
    where a combination of the minors of the Jacobian matrix vanishes. For almost all Laurent
    polynomials f in d variables whose support lies in a polytope Gamma, A. G. Kouchnirenko,
    Invent. Math. 32 (1976) 1-31, Thm IV, p. 30, gives chi(V(f) cap T) = (-1)^(d-1) d!
    Vol(Gamma), the normalised volume of Gamma.

    Singular decomposes and counts over F_p at the two largest primes below 2^29 that divide no
    numerator or denominator of a coefficient, and the two values must agree. With
    ``backend="msolve"`` the critical points are counted by msolve instead, at the same primes;
    the decompositions stay in Singular.

    Parameters
    ----------
    generators
        Polynomials in ``variables`` with rational coefficients.
    variables
        The d coordinates of the torus, distinct symbols.
    remove
        The polynomial h, or None to remove nothing.
    seed
        Seed of the random exponents and combinations.
    timeout
        The most seconds to give each Singular or msolve run, at most 2,000,000.
    backend
        "singular" or "msolve".

    Raises
    ------
    RuntimeError
        If the backend, or Singular, is not installed.
    ValidationError
        If ``backend`` is neither "singular" nor "msolve", ``variables`` are not one or more
        distinct symbols, ``seed`` is not an integer, ``timeout`` is not a number greater than
        0 and at most 2,000,000, or a generator or ``remove`` is not a polynomial with
        rational coefficients in the variables.
    ComputationError
        With a message that starts with "undecided: ": if a solver runs past the timeout or
        fails, the two primes give different values, or the critical points do not form a
        finite set.
    """
    polys, names, removed = _validate(generators, variables, remove, seed, backend)
    _check_timeout(timeout, optional=False)
    singular = _singular_binary()
    if singular is None:
        raise RuntimeError("torus_euler_characteristic needs Singular, which was not found")
    msolve = _msolve_binary() if backend == "msolve" else None
    if backend == "msolve" and msolve is None:
        raise RuntimeError("torus_euler_characteristic with backend='msolve' needs msolve")
    if removed is not None and removed.is_zero:
        return 0
    if removed is not None and removed.is_ground:
        removed = None
    polys = [poly for poly in polys if not poly.is_zero]
    if any(poly.is_ground for poly in polys):
        return 0
    integral = [poly.clear_denoms(convert=True)[1] for poly in polys]
    h_integral = None if removed is None else removed.clear_denoms(convert=True)[1]
    primes = _two_primes([*polys, *([removed] if removed else [])])

    values = []
    for prime in primes:
        run = _Run(
            prime=prime,
            dimension=len(names),
            removed="1" if h_integral is None else _singular_polynomial(h_integral, prime),
            seed=seed,
            backend=backend,
            timeout=timeout,
            singular=singular,
            msolve=msolve,
        )
        gens = ",".join(_singular_polynomial(poly, prime) for poly in integral) or "0"
        values.append(run.closed(gens))
    if values[0] != values[1]:
        raise _undecided(
            f"the Euler characteristic is {values[0]} modulo {primes[0]} and {values[1]} "
            f"modulo {primes[1]}"
        )
    return values[0]


# --- singular strata ---------------------------------------------------------------------------

# The most members a face may have before the closure gives up.
_MAX_MEMBERS = 120

# How many random fibres are tried when looking for rational points on a member.
_POINT_TRIES = 15


@dataclass(frozen=True)
class Stratum:
    """A locally closed piece of the singular locus of a face polynomial.

    Let F be a face of the Newton polytope P of G, O_F its torus orbit, with coordinates
    t_1, ..., t_d in the chart of :class:`~feynkit.toric.OrbitChart`, and Sing_F the singular
    locus of the face polynomial in O_F. The piece is the closure V(generators) in O_F, less
    the closures V(removed) of the smaller pieces inside it, so that mu^T is constant on it.

    Attributes
    ----------
    face
        The point indices of F, as in :attr:`StrataAnalysis.points`.
    dimension
        The dimension of the closure, or None if the face itself is undecided.
    generators
        Generators over Q of the prime ideal of the closure in the coordinates t_1, ..., t_d,
        as symbols t1, ..., td; empty if the face is undecided.
    degree
        The degree of the closure: the number of points of a closure of dimension 0, and for
        higher dimension the multiplicity of its ideal for a degree ordering. None if the face
        is undecided.
    removed
        The generators of each closed set removed from the closure.
    mu_t
        mu^T on the piece, (-1)^(N-1) beta, N the dimension of P, and None if undecided. See
        :class:`~feynkit.milnor.TorusCutMilnorNumber`.
    euler
        chi of the piece minus V(H), in the chart torus, as :func:`stratum_sum` fills it in
        for the pieces on which mu^T is decided and not 0; None otherwise, and always None in
        a :class:`StrataAnalysis`.
    chart
        The chart of the face in which the piece was computed, None if there is none.
    reason
        Why the piece is undecided, or None. When set, ``mu_t`` is None.
    method
        "smooth chart" if the normal cone of the face is smooth and mu^T comes from the chart
        of the face; "quotient chart" if the cone is simplicial but not smooth and mu^T is the
        value of the lifted polynomial in the smooth chart of the finite quotient, divided by
        the multiplicity of the cone (see :class:`StrataAnalysis`); "subdivision" if the cone is
        not simplicial and mu^T is the sum over the orbits of a smooth subdivision of the cone,
        pushed forward to the orbit of the face; None where the face is undecided before any is
        chosen.
    """

    face: tuple[int, ...]
    dimension: int | None
    generators: tuple[sp.Expr, ...]
    degree: int | None
    removed: tuple[tuple[sp.Expr, ...], ...]
    mu_t: int | None
    euler: int | None
    chart: OrbitChart | None
    reason: str | None
    method: str | None = None


@dataclass(frozen=True)
class ConditionFailure:
    """A member and coordinate subset at which the criterion of :class:`StrataAnalysis` fails.

    Attributes
    ----------
    face
        The point indices of the face.
    dimension
        The dimension of the member.
    generators
        Generators of the prime ideal of the member, as in :class:`Stratum`.
    coordinates
        The set I of the normal coordinates, counted from 0, that are set to 0.
    reason
        What fails.

    Notes
    -----
    On a face decided through a subdivision, the member and the subset are those of a corner
    chart or of the chart of an orbit of the subdivision, and the reason names the chart (its
    rays). For an orbit with a fibre, ``generators``, ``dimension`` and ``coordinates`` are in
    the torus coordinates (t, z) of that chart, where z are the fibre coordinates, not in those
    of the face.
    """

    face: tuple[int, ...]
    dimension: int
    generators: tuple[sp.Expr, ...]
    coordinates: tuple[int, ...]
    reason: str


@dataclass(frozen=True)
class StrataAnalysis:
    """The singular strata of every face of the Newton polytope, from
    :func:`singular_strata_from_polynomial`.

    For each face F of the Newton polytope P of G, the top face included, the singular locus of
    the face polynomial in the orbit O_F is cut into locally closed pieces on which the
    torus-cut Milnor number mu^T of :func:`~feynkit.milnor.torus_cut_milnor_number` is
    constant, with its value on each. Faces whose singular locus is empty have none.

    The pieces come from members: the prime components of the singular locus, and, level by
    level, the components of the jump candidates of the members of positive dimension and of
    the intersections of the members. For a member A and a subset I of the normal coordinates
    y of the chart, let f_I be the local equation g restricted to y_I = 0. The candidates
    follow the jump loci of the Euler characteristic of the Milnor fibre of f_I along A, after
    Massey's Le cycles: the singular locus of A; A meets the critical locus of f_I; where A is
    inside it, the singular loci of the components of the critical locus through A, the other
    components, and the traces on A of the polar varieties and Le cycles of f_I for a random
    flag of coordinates. beta is computed at two points of each member outside the smaller members, which must
    agree: rational points, and where a member has fewer than two, points with coordinates in
    a number field (a root of a component of a slice, as in :class:`~feynkit.milnor.NumberField`);
    a member that is a single point is computed twice, with two seeds, and a member joins the piece of the smallest member containing it, when that is
    unique, if they have the same value. Where the critical locus has a component through A
    that is singular along A, or the polar variety of that component contains A, the
    condition below fails.

    ``complete`` is True exactly when every member of positive dimension satisfies the
    following condition for every subset I of the normal coordinates, in every chart in which
    the candidates are computed, and no piece is undecided. Let Crit(f_I) be the critical locus of f_I in the
    torus. The member A, of dimension k, satisfies it for I when
    A is not inside Crit(f_I); or A is an irreducible component of Crit(f_I); or every
    irreducible component of Crit(f_I) through A is smooth at the generic point of A and
    either has dimension at most k + 1, or has dimension s > k + 1 with A outside the polar
    variety of f_I of dimension s for two random flags. This is feynkit's sufficient criterion
    for the candidate set to contain every jump of the Euler characteristic of the Milnor
    fibre of f_I along A; with it beta is constant on every piece. It rests on the Le cycles
    and Le numbers of D. B. Massey (Le Cycles and Hypersurface Singularities, Lecture Notes in
    Mathematics 1615, Springer 1995, Def. 1.26, p. 26, on prepolar coordinates and Thm 1.28,
    p. 27, on their existence for generic coordinates; Non-isolated hypersurface singularities
    and Le cycles, arXiv:1410.3312, Thm 2.23, p. 14, and Thm 4.1, p. 22, on the Milnor fibre
    as a complex with cells attached in numbers given by the Le numbers). It is a criterion for
    generic flags over Q, applied with one random flag per pair.

    If the cone is simplicial, with primitive rays of multiplicity m, the toric variety of the
    face is the quotient of a smooth chart C^r x (C^*)^(d-r) by a group of order m, which acts
    freely on the torus and trivially on the orbit of the face (:func:`~feynkit.toric.
    quotient_chart`). The lift of G to that chart has the same face polynomial on the same
    orbit, and nearby cycles commute with the finite map (A. Dimca, Sheaves in Topology,
    Springer 2004, Prop. 4.2.11, p. 109), so beta of G at a point of the orbit is beta of the
    lift at the point over it, divided by m: the Milnor fibre of the lift, cut by the torus,
    covers that of G with m sheets. The members, the candidates and the condition are those of
    the lift in its one smooth chart, as for a smooth face.

    If the cone is not simplicial it is subdivided into smooth cones, and beta at a point of
    the orbit is the sum, over the orbits of the subdivision above it, of the integral over the
    fibre of beta in the chart of the orbit (the same Prop. 4.2.11). Along a member A the
    candidates for the jumps of beta are those of the corner charts of the subdivision, for
    which the condition above is checked for A in every chart, together with the closed sets
    of A outside which the Euler characteristic of each fibre of a closed set of the orbit
    charts is constant. Those sets are the images in A of the singular points, the points
    where the projection is not etale and the boundary points of the relative-dimension 0
    parts, and, for a part of larger relative dimension, of the same for its intersection with
    a random hypersurface V(u) through its singular points and for the critical points on the
    fibres of a random master function z^nu u^nu_0, whose number is the Euler characteristic
    of a smooth very affine fibre up to sign (J. Huh, "The maximum likelihood degree of a very
    affine variety", Compos. Math. 149 (2013) 1245-1266, Thm 1; for the use of the
    critical points of a potential on the fibres of a family, S. Telen and M. Wiesmann, "Euler
    stratifications of hypersurface families", arXiv:2407.18176 (2024), p. 19, and Thm 5.1,
    p. 16, for the family of all coefficients on a fixed support). The Euler characteristic of the fibres of a morphism is constructible
    (Dimca 2004, Prop. 4.1.31, p. 98). The hypersurface and the exponents are drawn twice, with
    independent seeds, and only the intersection of the two sets is kept; each draw is checked
    to give a critical locus that is reduced and finite over A, and is drawn again if not. The
    condition above must also hold for the members of the charts of the orbits, which are
    checked and listed in ``failures``. ``complete`` is a statement under these conditions
    and for generic random choices, as for a smooth face.

    Attributes
    ----------
    points
        The exponent vectors of the support, in the order of the point indices that name faces.
    strata
        The pieces, by face and then by decreasing dimension.
    primes
        The primes of the Le computations behind the values of mu^T, in increasing order. The
        decompositions are exact, over Q.
    seed
        The seed.
    complete
        As above.
    failures
        The members and subsets at which the condition fails, and so why ``complete`` is
        False when it is not because a piece is undecided.
    subdivided
        The faces whose normal cone is not simplicial and whose face polynomial is singular in
        the orbit, which were computed through a smooth subdivision of the cone. It records the
        method, not a gap: a face in it can be fully decided.

    ``complete`` is False when a piece is undecided or the condition fails. On the examples
    with large supports the cause is mostly the time limit of a Singular run (a decomposition,
    or the points of a member) or a member with fewer than two points outside the smaller
    members, and ``failures`` is empty; this is a limit of the computation, not of the method.
    """

    points: tuple[tuple[int, ...], ...]
    strata: tuple[Stratum, ...]
    primes: tuple[int, ...]
    seed: int
    complete: bool
    failures: tuple[ConditionFailure, ...] = ()
    subdivided: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class _Comp:
    """A prime component over Q of a closed set of a torus."""

    gens: str
    dim: int
    degree: int
    key: str


@dataclass
class _Member:
    comp: _Comp
    beta: int | None = None
    primes: tuple[int, ...] = ()
    reason: str | None = None
    points_used: int = 0


def _poly(terms: Mapping[tuple[int, ...], Fraction], names: Sequence[str]) -> str:
    """The polynomial with the given exponents and coefficients, as Singular reads it."""
    pieces = []
    for exponent, c in terms.items():
        monomial = "*".join(f"{n}^{e}" for n, e in zip(names, exponent, strict=True) if e)
        coefficient = f"({c.numerator}/{c.denominator})"
        pieces.append(f"{coefficient}*{monomial}" if monomial else coefficient)
    return "+".join(pieces) or "0"


def _parse(gens: str, names: Sequence[str]) -> tuple[sp.Expr, ...]:
    """The comma-separated polynomials Singular printed, as expressions in symbols of names."""
    local = {n: sp.Symbol(n) for n in names}
    out = []
    depth, start = 0, 0
    for i, ch in enumerate(gens + ","):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            text = gens[start:i].strip()
            start = i + 1
            if text:
                out.append(sp.parse_expr(text.replace("^", "**"), local_dict=local))
    return tuple(out)


@dataclass(frozen=True)
class _Point:
    """A point of a member: rational coordinates, or polynomials in the generator a of a
    number field."""

    coordinates: tuple[Fraction | sp.Expr, ...]
    field: NumberField | None = None


_GENERATOR = sp.Dummy("a")

# The most random linear forms tried when looking for a primitive element of a set of points.
_SHAPE_TRIES = 6


def _random_flag(rng: random.Random, n: int) -> str:
    return ",".join(str(rng.randint(1, 997)) for _ in range(n * n))


class _Face:
    """The strata of one face in a smooth chart C^r_y x (C^*)^d_t, or in several charts over
    the same torus t, the pieces of a subdivision.

    ``sections`` are pairs (r, local): the number of normal coordinates and the local equation
    of each chart. The face polynomial and the members come from the first, the candidates from
    all of them. ``evaluate(point, seed)`` gives beta at a point of a member.
    """

    def __init__(
        self,
        *,
        key: tuple[int, ...],
        chart: OrbitChart | None,
        d: int,
        sections: Sequence[tuple[int, Mapping[tuple[int, ...], Fraction]]],
        evaluate: Callable[[_Point, int], TorusCutMilnorNumber],
        sign: int,
        seed: int,
        timeout: float,
        singular: str,
        salt: str = "",
        method: str = "smooth chart",
        fibres: Mapping[int, _OrbitStrata] | None = None,
    ) -> None:
        self.method = method
        self.fibres = fibres
        self.key = key
        self.chart = chart
        self.d = d
        self.sections = []
        for r, local in sections:
            shift = [max(0, -min(e[a] for e in local)) for a in range(d)] if local else [0] * d
            self.sections.append(
                (
                    r,
                    {
                        tuple(e[a] + shift[a] for a in range(d)) + tuple(e[d:]): c
                        for e, c in local.items()
                    },
                )
            )
        self.r, self.g = self.sections[0]
        self.tnames = [f"t{i + 1}" for i in range(self.d)]
        self.product = "*".join(self.tnames)
        self.evaluate = evaluate
        self.salt = salt
        self.sign = sign
        self.seed = seed
        self.timeout = timeout
        self.singular = singular
        self.failures: list[ConditionFailure] = []
        self.members: list[_Member] = []
        self.candidate_reasons: dict[int, list[str]] = {}

    # -- Singular ------------------------------------------------------------------------------

    def run(self, script: str, names: Sequence[str] | None = None) -> str:
        ring = f"ring R = 0, ({','.join(names or self.tnames)}), dp;\n"
        return _singular_run(_HEADER + ring + script + "quit;\n", self.singular, self.timeout)

    def components(self, gens: str, prefix: str = "") -> list[_Comp]:
        """The prime components over Q of V(gens) in the torus of t."""
        out = self.run(
            f"{prefix}ideal Z = {gens};\n"
            f"Z = sat(Z, ideal({self.product}));\n"
            'if (dim(std(Z)) < 0) { print("EMPTY"); quit; }\n'
            "list L = minAssGTZ(Z);\n"
            "ideal C; ideal S;\n"
            "option(redSB);\n"
            "for (int i = 1; i <= size(L); i++) {\n"
            "  C = simplify(L[i], 2); S = std(C);\n"
            '  print("COMP " + string(dim(S)) + " " + string(mult(S)) + " " + string(S)'
            ' + " ; " + string(C));\n'
            "}\n"
        )
        if "EMPTY" in out:
            return []
        found = [
            _Comp(m.group(4).strip(), int(m.group(1)), int(m.group(2)), m.group(3).strip())
            for m in re.finditer(r"^COMP (-?\d+) (\d+) (.*) ; (.*)$", out, re.MULTILINE)
        ]
        if not found:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of components")
        return found

    def inside(self, comps: Sequence[_Comp]) -> set[tuple[int, int]]:
        """The pairs (i, j), i != j, with V(comps[i]) inside V(comps[j])."""
        if len(comps) < 2:
            return set()
        lines = ["list G; list S; ideal Gj;"]
        for i, c in enumerate(comps, start=1):
            lines.append(f"G[{i}] = ideal({c.gens}); S[{i}] = std(G[{i}]);")
        lines += [
            f"int n = {len(comps)}; int i; int j; int jj; int ok;",
            "for (i = 1; i <= n; i++) { for (j = 1; j <= n; j++) { if (i != j) {",
            "  ok = 1; Gj = G[j];",
            "  for (jj = 1; jj <= ncols(Gj); jj++) { if (reduce(Gj[jj], S[i]) != 0) { ok = 0; } }",
            '  if (ok == 1) { print("IN " + string(i) + " " + string(j)); } } } }',
        ]
        out = self.run("\n".join(lines) + "\n")
        return {
            (int(m.group(1)) - 1, int(m.group(2)) - 1)
            for m in re.finditer(r"^IN (\d+) (\d+)$", out, re.MULTILINE)
        }

    # -- the members -------------------------------------------------------------------------

    def singular_locus(self) -> list[_Comp]:
        terms = {e[: self.d]: c for e, c in self.g.items() if not any(e[self.d :])}
        partials = ", ".join(f"diff(f, t{i + 1})" for i in range(self.d))
        return self.components(f"f, {partials}", f"poly f = {_poly(terms, self.tnames)};\n")

    def singular_part(self, member: _Comp) -> list[str]:
        """The singular locus of the member, as ideals."""
        if member.dim == self.d:
            return []
        out = self.run(
            f"ideal A = {member.gens};\n"
            f"ideal SC = sat(A + minor(jacob(A), {self.d - member.dim}), ideal({self.product}));\n"
            'if (dim(std(SC)) >= 0) { print("CAND " + string(SC)); }\n'
        )
        return re.findall(r"^CAND (.*)$", out, re.MULTILINE)

    def pair(
        self, member: _Comp, subset: tuple[int, ...], flag: int
    ) -> tuple[list[str], str, list[str], dict[int, bool]]:
        """The jump candidates of the member for the coordinate subset, as ideals in t.

        Returns the candidate ideals, the kind of the pair ("N" if the member is not inside the
        critical locus, "K" if it is a component, "E" otherwise), the reasons the condition
        fails, and, for each dimension j of a polar variety computed, whether the member lies
        inside it.
        """
        d, r, k = self.d, self.r, member.dim
        free = [j for j in range(r) if j not in subset]
        names = [*self.tnames, *(f"y{j + 1}" for j in free)]
        n = len(names)
        terms = {
            e[:d] + tuple(e[d + j] for j in free): c
            for e, c in self.g.items()
            if not any(e[d + j] for j in subset)
        }
        rng = random.Random(f"{self.seed}:{self.key}{self.salt}:{member.key}:{subset}:{flag}")
        yprod = "*".join(f"y{j + 1}" for j in free)
        partials = ", ".join(f"diff(f, var({c}))" for c in range(1, n + 1))
        center = ", ".join([member.gens, *(f"y{j + 1}" for j in free)])

        def candidate(expression: str) -> str:
            eliminate = f"PT = eliminate(PT, {yprod}); " if free else ""
            return (
                f"PT = sat({expression}, ideal({self.product}));\n"
                f'if (dim(std(PT)) >= 0) {{ {eliminate}print("CAND " + string(PT)); }}\n'
            )

        script = (
            f"poly f = {_poly(terms, names)};\n"
            f"ideal JI = {partials};\n"
            f"ideal IC = {center};\nideal ICs = std(IC);\n"
            "int i; int jj; int inC = 1; ideal PT;\n"
            "for (i = 1; i <= ncols(JI); i++) { if (reduce(JI[i], ICs) != 0) { inC = 0; } }\n"
            'if (inC == 0) {\n  print("CASE N");\n  ' + candidate("IC + JI") + "  quit;\n}\n"
            'print("CASE C");\n'
            f"ideal CR = sat(JI, ideal({self.product}));\n"
            "list CC = minAssGTZ(CR);\n"
            "int s = -1; int ncont = 0; int insing = 0; int dc; int ok2; int a; int h;\n"
            "ideal Ca; ideal SMa; matrix JC;\n"
            "for (a = 1; a <= size(CC); a++) {\n"
            "  Ca = CC[a]; ok2 = 1;\n"
            "  for (jj = 1; jj <= ncols(Ca); jj++) { if (reduce(Ca[jj], ICs) != 0) { ok2 = 0; } }\n"
            "  if (ok2 == 1) {\n"
            "    ncont++; dc = dim(std(Ca)); if (dc > s) { s = dc; }\n"
            f"    if (dc < {n}) {{\n"
            f"      JC = jacob(Ca); SMa = Ca + minor(JC, {n} - dc); ok2 = 1;\n"
            "      for (jj = 1; jj <= ncols(SMa); jj++) {"
            " if (reduce(SMa[jj], ICs) != 0) { ok2 = 0; } }\n"
            "      if (ok2 == 1) { insing = 1; } else {\n        "
            + candidate("IC + SMa")
            + "      }\n"
            "    }\n"
            "  } else {\n    " + candidate("IC + Ca") + "  }\n"
            "}\n"
            'print("S " + string(s) + " " + string(ncont));\n'
            'print("INSING " + string(insing));\n'
            f"matrix RW[{n}][{n}] = {_random_flag(rng, n)};\n"
            "intvec JJ;\n"
            f"if (s == {k}) {{ JJ = {k}; }} else {{ if (s == {k + 1}) {{ JJ = {k}, {k + 1}; }}"
            " else { JJ = s; } }\n"
            "int jv; int b; int c; int q; ideal GM; ideal GC; list GL;\n"
            "for (q = 1; q <= size(JJ); q++) {\n"
            f"  jv = JJ[q]; matrix MP[jv + 1][{n}];\n"
            f"  for (c = 1; c <= {n}; c++) {{ MP[1, c] = diff(f, var(c)); }}\n"
            f"  for (b = 1; b <= jv; b++) {{ for (c = 1; c <= {n}; c++) {{ MP[b + 1, c] = RW[b, c]; }} }}\n"
            f"  GM = sat(minor(MP, jv + 1), JI); GM = sat(GM, ideal({self.product}));\n"
            "  ok2 = 1;\n"
            "  for (jj = 1; jj <= ncols(GM); jj++) { if (reduce(GM[jj], ICs) != 0) { ok2 = 0; } }\n"
            '  print("POLAR " + string(jv) + " " + string(ok2));\n'
            "  if (ok2 == 0) {\n    " + candidate("IC + GM") + "  }\n"
            f"  if (s == {k + 1} && jv == {k + 1}) {{\n"
            f"    GC = sat(GM + JI, ideal({self.product}));\n"
            "    if (dim(std(GC)) >= 0) {\n"
            "      GL = minAssGTZ(GC);\n"
            "      for (h = 1; h <= size(GL); h++) {\n"
            "        Ca = GL[h]; ok2 = 1;\n"
            "        for (jj = 1; jj <= ncols(Ca); jj++) {"
            " if (reduce(Ca[jj], ICs) != 0) { ok2 = 0; } }\n"
            "        if (ok2 == 0) {\n          " + candidate("IC + Ca") + "        }\n"
            "      }\n"
            "      kill GL;\n"
            "    }\n"
            "  }\n"
            "  kill MP;\n"
            "}\n"
        )
        out = self.run(script, names)
        parts = re.findall(r"^CAND (.*)$", out, re.MULTILINE)
        polar = {
            int(a): b == "1" for a, b in re.findall(r"^POLAR (\d+) ([01])$", out, re.MULTILINE)
        }
        if "CASE N" in out:
            return parts, "N", [], polar
        found = re.search(r"^S (-?\d+) (\d+)$", out, re.MULTILINE)
        if found is None or "CASE C" not in out:
            raise _undecided(
                f"Singular printed {out.strip()[:100]!r} instead of the critical locus"
            )
        s, count = int(found.group(1)), int(found.group(2))
        reasons: list[str] = []
        if s == k and count == 1:
            kind = "K"
        else:
            kind = "E"
            if re.search(r"^INSING 1$", out, re.MULTILINE):
                reasons.append(
                    "the member lies in the singular locus of a component of the critical locus"
                )
        if polar.get(k):
            reasons.append("the member lies in the polar variety of its own dimension")
        if s >= k + 2:
            if polar.get(s) is None:
                raise _undecided("no polar variety was computed")
            if polar[s]:
                reasons.append(f"the member lies in the polar variety of dimension {s}")
        return parts, kind, reasons, polar

    def candidates(self, index: int) -> list[_Comp]:
        """The components of the jump candidates of the member.

        The union runs over the sections of the face, the corner charts of a subdivision, with
        the condition checked for the member in each. On a subdivided face the closed sets of
        :func:`_fibre_candidates` are added, which locate the jumps of the fibre integral that
        come from inside the exceptional fibre; if they cannot be computed the member is
        undecided, with the reason.
        """
        member = self.members[index]
        comp = member.comp
        parts = self.singular_part(comp)
        failed: list[str] = []
        corners = len(self.sections)
        for position, section in enumerate(self.sections):
            self.r, self.g = section
            for size in range(self.r + 1):
                for subset in itertools.combinations(range(self.r), size):
                    try:
                        found, kind, reasons, polar = self.pair(comp, subset, 0)
                        big = [s for s in polar if s >= comp.dim + 2]
                        if kind == "E" and big and not any(polar[s] for s in big):
                            # Case (ii): a second flag must keep the member outside the polar
                            # variety as well.
                            again = self.pair(comp, subset, 1)
                            if any(again[3].get(s) for s in big):
                                reasons = [
                                    *reasons,
                                    "a second random flag puts the member in the polar variety",
                                ]
                    except ComputationError as exc:
                        if not str(exc).startswith("undecided: "):
                            raise
                        failed.append(
                            f"coordinates {list(subset)}: {str(exc)[len('undecided: ') :]}"
                        )
                        continue
                    parts += found
                    for text in reasons:
                        shown = f"in the corner chart {position}: {text}" if corners > 1 else text
                        self.failures.append(
                            ConditionFailure(
                                self.key, comp.dim, _parse(comp.gens, self.tnames), subset, shown
                            )
                        )
        self.r, self.g = self.sections[0]
        if self.fibres:
            try:
                parts += _fibre_candidates(
                    self.fibres,
                    self.d,
                    comp.gens,
                    comp.dim,
                    label=f"{self.key}:{comp.key}",
                    seed=self.seed,
                    singular=self.singular,
                    timeout=self.timeout,
                )
            except ComputationError as exc:
                if not str(exc).startswith("undecided: "):
                    raise
                failed.append(f"fibre candidates: {str(exc)[len('undecided: ') :]}")
        if failed:
            self.candidate_reasons.setdefault(index, []).extend(failed)
        out: list[_Comp] = []
        for part in parts:
            try:
                out += self.components(part)
            except ComputationError as exc:
                if not str(exc).startswith("undecided: "):
                    raise
                self.candidate_reasons.setdefault(index, []).append(
                    f"a candidate set was not decomposed: {str(exc)[len('undecided: ') :]}"
                )
        return out

    def closure(self) -> None:
        """Build the members level by level."""
        index: dict[str, int] = {}

        def add(comp: _Comp) -> bool:
            if comp.key in index:
                return False
            index[comp.key] = len(self.members)
            self.members.append(_Member(comp))
            return True

        for comp in self.singular_locus():
            add(comp)
        frontier = list(range(len(self.members)))
        while frontier:
            pending: list[_Comp] = []
            for i in frontier:
                if self.members[i].comp.dim >= 1:
                    pending += self.candidates(i)
            relations = self.inside([m.comp for m in self.members])
            for i in frontier:
                for j in range(len(self.members)):
                    if j == i or (j in frontier and j < i):
                        continue
                    if (i, j) in relations or (j, i) in relations:
                        continue
                    pending += self.components(
                        f"{self.members[i].comp.gens}, {self.members[j].comp.gens}"
                    )
            frontier = []
            for comp in pending:
                if add(comp):
                    frontier.append(len(self.members) - 1)
            if len(self.members) > _MAX_MEMBERS:
                raise _undecided(f"the face has more than {_MAX_MEMBERS} members")

    # -- beta ----------------------------------------------------------------------------------

    def shape(self, comp: _Comp, rng: random.Random) -> _Point | None:
        """One point of a prime component of dimension 0 and degree above 1, with coordinates in
        the number field Q(a) of its points: a minimal polynomial m of a primitive element a,
        and each coordinate as a polynomial in a (the shape lemma, from a lexicographic
        Groebner basis of the component with u = a). None if no primitive element is found."""
        names = [*self.tnames, "u"]
        symbols = [sp.Symbol(n) for n in names]
        for _ in range(_SHAPE_TRIES):
            form = "+".join(f"{rng.randint(1, 97)}*{n}" for n in self.tnames)
            ring = f"ring R = 0, ({','.join(names)}), lp;\n"
            script = (
                f"option(redSB); ideal I = {comp.gens}, u - ({form}); ideal G = std(I);\n"
                'print("SHAPE " + string(G));\n'
            )
            out = _singular_run(_HEADER + ring + script + "quit;\n", self.singular, self.timeout)
            found = re.search(r"^SHAPE (.*)$", out, re.MULTILINE)
            if found is None:
                continue
            basis = _parse(found.group(1), names)
            if len(basis) != self.d + 1:
                continue
            rows: dict[sp.Symbol, sp.Expr] = {}
            minimal: sp.Expr | None = None
            for g in basis:
                if g.free_symbols == {symbols[-1]}:
                    minimal = g
                    continue
                for t in symbols[:-1]:
                    poly = sp.Poly(g, t)
                    if poly.degree() == 1 and g.free_symbols - {t} <= {symbols[-1]}:
                        rows[t] = sp.solve(g, t)[0]
            if minimal is None or set(rows) != set(symbols[:-1]):
                continue
            if sp.Poly(minimal, symbols[-1]).degree() != comp.degree:
                continue
            a = _GENERATOR
            field = NumberField(sp.expand(minimal.subs(symbols[-1], a)), a)
            coordinates = tuple(sp.expand(rows[t].subs(symbols[-1], a)) for t in symbols[:-1])
            return _Point(coordinates, field)
        return None

    def points(self, comp: _Comp, avoid: Sequence[_Comp], want: int) -> list[_Point]:
        """Points on the member outside the members inside it, or fewer: rational points when
        there are enough, and otherwise, for the others, points with coordinates in a number
        field, from components of the slices that are not rational."""
        rng = random.Random(f"{self.seed}:{self.key}{self.salt}:{comp.key}:points")
        symbols = [sp.Symbol(n) for n in self.tnames]
        avoiders = [_parse(a.gens, self.tnames) for a in avoid]
        found: list[tuple[Fraction, ...]] = []
        irrational: dict[str, _Comp] = {}
        values = [Fraction(a, b) for a in range(-9, 10) if a for b in (1, 2, 3)]
        for _ in range(_POINT_TRIES):
            if len(found) >= want:
                break
            if comp.dim == 0:
                fixed: list[str] = []
            else:
                chosen = rng.sample(range(self.d), comp.dim)
                fixed = [
                    f"t{j + 1} - ({(c := rng.choice(values)).numerator}/{c.denominator})"
                    for j in chosen
                ]
            gens = ", ".join([comp.gens, *fixed])
            for found_comp in self.components(gens):
                if found_comp.dim != 0:
                    continue
                if found_comp.degree != 1:
                    irrational.setdefault(found_comp.key, found_comp)
                    continue
                solutions = sp.solve(list(_parse(found_comp.key, self.tnames)), symbols, dict=True)
                if len(solutions) != 1 or set(solutions[0]) != set(symbols):
                    continue
                point = [Fraction(int(solutions[0][s].p), int(solutions[0][s].q)) for s in symbols]
                exact = {
                    s: sp.Rational(v.numerator, v.denominator)
                    for s, v in zip(symbols, point, strict=True)
                }
                if any(all(g.subs(exact) == 0 for g in gens_) for gens_ in avoiders):
                    continue
                if tuple(point) not in found and all(v != 0 for v in point):
                    found.append(tuple(point))
        out = [_Point(p) for p in found]
        # The points of a prime component are conjugate: none lies on a smaller member unless
        # all do, so one test of the first point decides, as for a rational point.
        for found_comp in sorted(irrational.values(), key=lambda c: (c.degree, c.key)):
            if len(out) >= want:
                break
            point_ = self.shape(found_comp, rng)
            if point_ is None or point_.field is None:
                continue
            field = point_.field
            minimal = sp.Poly(field.minimal_polynomial, field.generator)
            exact = dict(zip(symbols, point_.coordinates, strict=True))
            if any(
                all(sp.rem(sp.expand(g.subs(exact)), minimal, field.generator) == 0 for g in gens_)
                for gens_ in avoiders
            ):
                continue
            if any(sp.rem(sp.expand(c), minimal, field.generator) == 0 for c in point_.coordinates):
                continue
            out.append(point_)
        return out

    def beta(self, index: int, avoid: Sequence[_Comp]) -> None:
        member = self.members[index]
        comp = member.comp
        want = 1 if comp.dim == 0 else 2
        try:
            points = self.points(comp, avoid, want)
        except ComputationError as exc:
            if not str(exc).startswith("undecided: "):
                raise
            member.reason = f"no point was found: {str(exc)[len('undecided: ') :]}"
            return
        if len(points) < want:
            member.reason = (
                f"only {len(points)} points off the smaller members were found over Q or a "
                f"number field, {want} are needed"
            )
            return
        values: list[int] = []
        primes: list[int] = []
        # A point is computed twice, with two seeds, when the member is a point.
        for n, point in enumerate(points if comp.dim else points * 2):
            result = self.evaluate(point, self.seed + n)
            if result.reason is not None or result.beta is None:
                member.reason = f"beta at a point is undecided: {result.reason}"
                return
            values.append(result.beta)
            if result.prime is not None:
                primes.append(result.prime)
        if len(set(values)) != 1:
            member.reason = f"beta differs between points of the member: {values}"
            return
        member.beta = values[0]
        member.primes = tuple(primes)

    # -- the pieces --------------------------------------------------------------------------

    def strata(self) -> list[Stratum]:
        comps = [m.comp for m in self.members]
        relation = self.inside(comps)
        count = len(comps)
        above = [{j for j in range(count) if (i, j) in relation} for i in range(count)]
        for i in range(count):
            avoid = [comps[j] for j in range(count) if (j, i) in relation]
            self.beta(i, avoid)
        parent: dict[int, int] = {}
        for i in range(count):
            minimal = [j for j in above[i] if not any(j in above[m] for m in above[i])]
            if len(minimal) == 1:
                j = minimal[0]
                a, b = self.members[i], self.members[j]
                if a.beta is not None and a.beta == b.beta:
                    parent[i] = j

        def root(i: int) -> int:
            while i in parent:
                i = parent[i]
            return i

        owner = [root(i) for i in range(count)]
        out = []
        for i in sorted(set(owner), key=lambda i: (-comps[i].dim, comps[i].key)):
            absorbed = [j for j in range(count) if owner[j] == i]
            reasons: list[str] = []
            for j in absorbed:
                if (own := self.members[j].reason) is not None:
                    reasons.append(own)
                reasons += self.candidate_reasons.get(j, [])
            lower = [j for j in range(count) if (j, i) in relation and owner[j] != i]
            removed = [j for j in lower if not any((j, m) in relation for m in lower if m != j)]
            reason = "; ".join(reasons) or None
            beta = self.members[i].beta
            out.append(
                Stratum(
                    face=self.key,
                    dimension=comps[i].dim,
                    generators=_parse(comps[i].gens, self.tnames),
                    degree=comps[i].degree,
                    removed=tuple(_parse(comps[j].gens, self.tnames) for j in sorted(removed)),
                    mu_t=None if reason or beta is None else self.sign * beta,
                    euler=None,
                    chart=self.chart,
                    reason=reason if reason or beta is not None else "beta was not computed",
                    method=self.method,
                )
            )
        return out


# --- candidates from the fibres of the orbits of a subdivision ---------------------------------

# How many times the exponents of the master function are drawn again when the critical locus is
# not reduced or is not finite over the member.
_MASTER_DRAWS = 5


class _Fibre:
    """Closed sets of a member A of a face that contain every point where the Euler
    characteristic of the fibre of a family in the torus can jump.

    Let A be an irreducible closed subset of the orbit torus, with coordinates t_1, ..., t_k, and
    Z a closed subset of the product of A with the torus of the coordinates t_(k+1), ..., t_(k+e)
    of a fibre. For q in A the fibre Z_q is the set of the fibre coordinates over q.
    :meth:`bifurcation` returns closed sets of A, outside which q -> chi(Z_q) is constant:

    - the singular locus of A, and the images of the components of Z that do not dominate A;
    - for the dominant components of relative dimension 0, the images of their singular points,
      of the points where the projection to A is not etale, and of their boundary points in the
      product of A with (P^1)^e: the covering of A by Z, a finite etale cover off these, has a
      constant number of points in a fibre;
    - for the dominant components of relative dimension d >= 1, taken one at a time, the sets of
      the intersections of at least two of them, and of the intersection of the component with a
      hypersurface V(u) through its singular and non-submersive points, and the sets of the
      points of the family of critical points of a master function z^nu u^nu_0 on the fibres off
      V(u), a family of relative dimension 0. For a generic exponent nu the Euler characteristic
      of a smooth very affine fibre is, up to sign, the number of those critical points
      (J. Huh, "The maximum likelihood degree of a very affine variety", Compos. Math. 149
      (2013) 1245-1266, Thm 1). The critical locus is reduced and finite over A, which
      is checked, and the exponent is drawn again if it is not.

    Counting the critical points of a logarithmic potential in a family to find where the Euler
    characteristic of the fibre jumps is the device of S. Telen and M. Wiesmann ("Euler
    stratifications of hypersurface families", arXiv:2407.18176 (2024), p. 19, and Thm 5.1,
    p. 16, for all coefficients on a fixed support). The Euler characteristic of the fibres of
    a morphism is a constructible function of the base (A. Dimca, Sheaves in Topology, Springer
    2004, Prop. 4.1.31, p. 98), so it is constant off a proper closed set. All sets are
    computed over Q by Singular.
    """

    def __init__(
        self,
        k: int,
        e: int,
        ideal: str,
        dimension: int,
        rng: random.Random,
        singular: str,
        timeout: float,
    ) -> None:
        self.k, self.e = k, e
        self.ia, self.ka = ideal, dimension
        self.t = [f"t{i + 1}" for i in range(k)]
        self.z = [f"t{k + i + 1}" for i in range(e)]
        self.names = [*self.t, *self.z]
        self.tprod = "*".join(self.t)
        self.zprod = "*".join(self.z)
        self.allprod = "*".join(self.names)
        self.rng = rng
        self.singular = singular
        self.timeout = timeout

    def run(self, script: str, extra: Sequence[str] = ()) -> str:
        ring = f"ring R = 0, ({','.join([*self.names, *extra])}), dp;\noption(redSB);\n"
        return _singular_run(_HEADER + ring + script + "quit;\n", self.singular, self.timeout)

    def line(self, out: str, tag: str) -> str:
        found = re.search(rf"^{tag} (.*)$", out, re.MULTILINE)
        if found is None:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of {tag}")
        return found.group(1).strip()

    def components(self, gens: str) -> list[tuple[str, int]]:
        """The prime components over Q of V(gens) in the torus of t and z, with dimensions."""
        out = self.run(
            f"ideal Z = {gens};\nZ = sat(Z, ideal({self.allprod}));\n"
            'if (dim(std(Z)) < 0) { print("EMPTY"); quit; }\n'
            "list L = minAssGTZ(Z); int i; ideal C;\n"
            "for (i = 1; i <= size(L); i++) { C = std(L[i]);"
            ' print("COMP " + string(dim(C)) + " ; " + string(C)); }\n'
        )
        return [
            (m.group(2).strip(), int(m.group(1)))
            for m in re.finditer(r"^COMP (-?\d+) ; (.*)$", out, re.MULTILINE)
        ]

    def image(self, gens: str) -> tuple[str, int]:
        """The ideal in t of the closure of the projection of V(gens) to A, and its dimension
        (-1 if empty)."""
        out = self.run(
            f"ideal Q = sat(eliminate(sat(ideal({gens}), ideal({self.allprod})), {self.zprod}),"
            f" ideal({self.tprod}));\nQ = std(Q);"
            ' print("IMG " + string(dim(Q)) + " ; " + string(Q));\n'
        )
        found = re.search(r"^IMG (-?\d+) ; (.*)$", out, re.MULTILINE)
        if found is None:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of an image")
        dim = int(found.group(1))
        return found.group(2).strip(), (dim - self.e if dim >= 0 else -1)

    def intersect(self, ideals: Sequence[str]) -> str:
        if len(ideals) == 1:
            return ideals[0]
        body = ", ".join(f"ideal({g})" for g in ideals)
        out = self.run(f'ideal I = intersect({body});\nI = std(I); print("INT " + string(I));\n')
        return self.line(out, "INT")

    def escape(self, gens: str) -> list[str]:
        """The images in A of the boundary points of the closure of V(gens) in A x (P^1)^e.

        A boundary point has some z_i equal to 0 or infinity, so it maps to a boundary point of
        the closure of the image in A x P^1; that image is computed by eliminating the other
        fibre coordinates, and its points at 0 and at infinity (the chart u = 1/z_i) are
        projected to A."""
        found = []
        for zi in self.z:
            others = "*".join(c for c in self.z if c != zi)
            reduced = (
                f"ideal Ii = sat(eliminate(sat(ideal({gens}), ideal({self.allprod})), {others}),"
                f" ideal({self.allprod}));\n"
                if others
                else f"ideal Ii = sat(ideal({gens}), ideal({self.allprod}));\n"
            )
            out = self.run(
                reduced + f"ideal E0 = sat(Ii + ideal({zi}), ideal({self.tprod}));\n"
                f"ideal Q0 = sat(eliminate(E0, {zi}), ideal({self.tprod})); Q0 = std(Q0);\n"
                f"ideal J = eliminate(Ii + ideal({zi}*u - 1), {zi});\n"
                f"ideal E1 = sat(J + ideal(u), ideal({self.tprod}));\n"
                f"ideal Q1 = sat(eliminate(E1, u), ideal({self.tprod})); Q1 = std(Q1);\n"
                'print("ESC " + string(dim(Q0)) + " ; " + string(Q0));\n'
                'print("ESC " + string(dim(Q1)) + " ; " + string(Q1));\n',
                extra=("u",),
            )
            for m in re.finditer(r"^ESC (-?\d+) ; (.*)$", out, re.MULTILINE):
                if int(m.group(1)) >= 0:
                    found.append(m.group(2).strip())
        return found

    def jacobian_sets(self, gens: str, delta: int) -> tuple[str, str]:
        """The ideals of V(gens) at the points where the z-Jacobian has rank below e - delta
        (the projection is not a submersion) and where the Jacobian has rank below the
        codimension (the singular points)."""
        n = self.k + self.e
        out = self.run(
            f"ideal Z = sat(ideal({gens}), ideal({self.allprod}));\n"
            "matrix J = jacob(Z);\n"
            f"matrix Jzz[nrows(J)][{self.e}]; int a; int b;\n"
            f"for (a = 1; a <= nrows(J); a++) {{ for (b = 1; b <= {self.e}; b++)"
            f" {{ Jzz[a, b] = J[a, {self.k} + b]; }} }}\n"
            f"ideal RAM = Z + minor(Jzz, {self.e - delta});\n"
            f"ideal SNG = Z + minor(J, {n - self.ka - delta});\n"
            'print("RAM " + string(RAM)); print("SNG " + string(SNG));\n'
        )
        return self.line(out, "RAM"), self.line(out, "SNG")

    def classify(
        self, gens: str, equidimensional: bool = False
    ) -> tuple[list[str], dict[int, list[str]], bool]:
        """The parts of V(gens, A): the images that do not dominate A, the dominant parts by
        relative dimension, and whether a part is all of A x torus (relative dimension e).

        ``equidimensional`` takes the equidimensional parts in place of the prime components,
        which is cheaper and enough for a family of relative dimension 0, since a part that
        does not dominate A and lies in a dominant one has vertical tangents and is caught by
        the ideal of the points where the projection is not etale."""
        if equidimensional:
            out = self.run(
                f"ideal Z = sat(ideal({gens}, {self.ia}), ideal({self.allprod}));\n"
                'if (dim(std(Z)) < 0) { print("EMPTY"); quit; }\n'
                "list L = equidim(Z); int i; ideal C;\n"
                "for (i = 1; i <= size(L); i++) { C = std(L[i]);"
                ' print("COMP " + string(dim(C)) + " ; " + string(C)); }\n'
            )
            parts = [
                (m.group(2).strip(), int(m.group(1)))
                for m in re.finditer(r"^COMP (-?\d+) ; (.*)$", out, re.MULTILINE)
            ]
        else:
            parts = self.components(f"{gens}, {self.ia}")
        small: list[str] = []
        groups: dict[int, list[str]] = {}
        vertical = False
        for ideal, dim in parts:
            image, image_dim = self.image(ideal)
            if image_dim < self.ka:
                small.append(image)
                continue
            delta = dim - self.ka
            vertical = vertical or delta == self.e
            groups.setdefault(delta, []).append(ideal)
        return small, groups, vertical

    def bifurcation(self, gens: str, depth: int = 0) -> list[str]:
        """Closed sets of the torus of t (ideals) containing the q in A where chi(Z_q) differs
        from its value at a generic point of A, for Z = V(gens) (the singular locus of A is
        added by the caller)."""
        small, groups, vertical = self.classify(gens)
        found = list(small)
        if vertical:
            return found  # Z contains the whole fibre over A: chi of a torus is 0
        unions = {d: self.intersect(parts) for d, parts in groups.items()}
        deltas = sorted(unions)
        for size in range(2, len(deltas) + 1):
            for chosen in itertools.combinations(deltas, size):
                found += self.bifurcation(", ".join(unions[d] for d in chosen), depth + 1)
        for delta in deltas:
            family = unions[delta]
            if delta == 0:
                found += self.finite_family(family)
                continue
            found += self.positive_family(family, delta, groups[delta], depth)
        return found

    def finite_family(self, gens: str) -> list[str]:
        """The sets for a family of relative dimension 0: the images of its non-etale points,
        of its singular points and of its boundary points at infinity."""
        ramified, singular = self.jacobian_sets(gens, 0)
        return [self.image(ramified)[0], self.image(singular)[0], *self.escape(gens)]

    def positive_family(
        self, gens: str, delta: int, components: Sequence[str], depth: int
    ) -> list[str]:
        """The sets for a family of relative dimension delta >= 1: those of its intersection
        with V(u), and those of the family of critical points of the master function."""
        ramified, singular = self.jacobian_sets(gens, delta)
        bad = self.intersect([ramified, singular])
        coefficients = [self.rng.randint(1, 97) for _ in range(64)]
        radical = self.run(
            f'ideal SG = radical(ideal({bad})); SG = std(SG);\nprint("RAD " + string(SG));\n'
        )
        bad = self.line(radical, "RAD")
        image, image_dim = self.image(bad)
        modulo = gens
        if image_dim < self.ka:
            # The bad points lie over a proper closed subset of A: u can be taken in t alone, so
            # that it is constant on the fibres and the master function is z^nu.
            bad, modulo = image, self.ia
        out = self.run(
            f"ideal SG = {bad}; ideal SZ = std(ideal({modulo}));\n"
            f"intvec cf = {','.join(map(str, coefficients))};\n"
            "poly u = 0; int i;\n"
            "for (i = 1; i <= ncols(SG); i++) { if (reduce(SG[i], SZ) != 0) {"
            " u = u + cf[(i - 1) % 64 + 1] * reduce(SG[i], SZ); } }\n"
            'print("U " + string(u));\n'
        )
        u = self.line(out, "U")
        if u == "0":
            raise _undecided(
                "the singular and non-submersive locus of a fibre contains a component"
            )
        for part in components:
            checked = self.run(
                f"ideal P = std(ideal({part})); poly u = {u};\n"
                'print("RED " + string(reduce(u, P) == 0));\n'
            )
            if self.line(checked, "RED") == "1":
                raise _undecided(
                    "the hypersurface through the singular points contains a component"
                )
        found = self.bifurcation(f"{gens}, {u}", depth + 1)
        for _ in range(_MASTER_DRAWS):
            sets = self.critical_sets(gens, u, delta)
            if sets is not None:
                return found + sets
        raise _undecided(
            f"the critical points of the master function are not a reduced finite family over "
            f"the member in {_MASTER_DRAWS} draws"
        )

    def critical_sets(self, gens: str, u: str, delta: int) -> list[str] | None:
        """The sets of the family of critical points on the fibres of z^nu' u^nu_0 of a fibre of
        relative dimension delta cut by V(u), for a random nu; None if the family is not of
        relative dimension 0 over A or its top part is not reduced, so that nu must be drawn
        again."""
        nu = [self.rng.randint(1, 97) for _ in range(self.e + 1)]
        n = len(self.z)
        out = self.run(
            f"ideal Z = sat(ideal({gens}), ideal({self.allprod}));\npoly u = {u};\n"
            f"int r = ncols(Z); matrix M[r + 1][{n}]; int a; int b;\n"
            f"for (a = 1; a <= r; a++) {{ for (b = 1; b <= {n}; b++) {{"
            f" M[a, b] = var({self.k} + b) * diff(Z[a], var({self.k} + b)); }} }}\n"
            f"intvec nu = {','.join(map(str, nu))};\n"
            f"for (b = 1; b <= {n}; b++) {{ M[r + 1, b] = nu[b] * u +"
            f" nu[{n} + 1] * var({self.k} + b) * diff(u, var({self.k} + b)); }}\n"
            f"ideal C = sat(Z + minor(M, {self.e - delta + 1}), ideal(u * {self.allprod}));\n"
            'C = std(C); print("CRIT " + string(dim(C)) + " ; " + string(C));\n'
            f"ideal CU = sat(C + ideal(u), ideal({self.allprod}));\n"
            'print("CU " + string(CU));\n'
            # The part of dimension dim A is the relative-dimension-0 family: it must be reduced,
            # or the Jacobian loci below fill one of its components.
            "list EQ = equidim(C); ideal T = 1; int j;\n"
            f"for (j = 1; j <= size(EQ); j++) {{ if (dim(std(EQ[j])) == {self.ka}) {{"
            " T = EQ[j]; } }\n"
            "ideal RT = radical(T); ideal ST = std(T); int red = 1;\n"
            "for (j = 1; j <= ncols(RT); j++) { if (reduce(RT[j], ST) != 0) { red = 0; } }\n"
            'print("REDUCED " + string(red));\n'
        )
        critical = re.search(r"^CRIT (-?\d+) ; (.*)$", out, re.MULTILINE)
        if critical is None:
            raise _undecided(f"Singular printed {out.strip()[:100]!r} instead of the critical set")
        if int(critical.group(1)) < 0:
            return []
        if self.line(out, "REDUCED") != "1":
            return None
        found: list[str] = []
        at_infinity = self.line(out, "CU")
        if at_infinity not in ("1", "_[1]=1"):
            image, image_dim = self.image(at_infinity)
            if image_dim >= 0:
                found.append(image)
        small, groups, vertical = self.classify(critical.group(2).strip(), equidimensional=True)
        found += small
        if vertical or any(d > 0 for d in groups):
            return None
        if 0 in groups:
            family = self.intersect(groups[0])
            found += self.finite_family(family)
        return found


def _fibre_candidates(
    fibres: Mapping[int, _OrbitStrata],
    k: int,
    ideal: str,
    dimension: int,
    *,
    label: str,
    seed: int,
    singular: str,
    timeout: float,
) -> list[str]:
    """Closed subsets of a member A of a face that contain every point where beta can jump
    because the Euler characteristic of a fibre of the subdivision jumps.

    ``fibres`` are the strata of the charts of the orbits of the subdivision with a fibre of
    dimension e >= 1, which have the coordinates t_1, ..., t_k of the orbit of the face and e
    coordinates of the fibre, by the index of the orbit; ``ideal`` and ``dimension`` are the
    generators and the dimension of A. beta at a point q of A is the sum over the orbits and the
    pieces of the orbit's chart of the value on the piece times the Euler characteristic of the
    piece cut with the fibre over q (:class:`_OrbitStrata`), so a jump of beta along A is a jump
    of the Euler characteristic of the fibre of one closed set of the pieces, those with a value
    other than 0, cut with the closed sets removed from them. For each such set
    :meth:`_Fibre.bifurcation` gives a closed set of A, and the singular locus of A is added.

    The sets depend on random choices (the hypersurface V(u) and the exponents nu of the master
    function), and each draw contains the jump set. The result is the intersection of two
    independent draws, which drops the points that depend on the draw.

    Raises
    ------
    ComputationError
        Starting with "undecided: ", if a piece of an orbit's chart is undecided, a critical
        locus is not reduced or not finite in several draws, or a Singular run fails.
    """
    draws: list[dict[str, int]] = []
    for draw in (0, 1):
        rng = random.Random(f"{seed}:{label}:fibre:{draw}")
        found: list[str] = []
        base = _Fibre(k, 0, ideal, dimension, rng, singular, timeout)
        out = base.run(
            f"ideal A = std(ideal({ideal}));\n"
            f"ideal SA = sat(A + minor(jacob(A), {k - dimension}), ideal({base.tprod}));\n"
            'print("SA " + string(dim(std(SA))) + " ; " + string(SA));\n'
        )
        sing = re.search(r"^SA (-?\d+) ; (.*)$", out, re.MULTILINE)
        if sing is not None and int(sing.group(1)) >= 0 and dimension < k:
            found.append(sing.group(2).strip())
        for index in sorted(fibres):
            orbit = fibres[index]
            family = _Fibre(k, orbit.extra, ideal, dimension, rng, singular, timeout)
            for piece in orbit.strata:
                if piece.mu_t is None:
                    raise _undecided(f"a piece of an orbit's chart is undecided: {piece.reason}")
                if piece.mu_t == 0:
                    continue
                closure = [_singular_text(g) for g in piece.generators]
                removed = [[_singular_text(g) for g in r] for r in piece.removed]
                for size in range(len(removed) + 1):
                    for chosen in itertools.combinations(removed, size):
                        gens = ", ".join([*closure, *itertools.chain.from_iterable(chosen)])
                        found += family.bifurcation(gens)
        # the components, over Q, of the sets inside A, of dimension below A
        parts: dict[str, int] = {}
        for text in found:
            for comp in base.components(f"{text}, {ideal}"):
                if comp[1] < dimension:
                    parts[comp[0]] = comp[1]
        draws.append(parts)
    kept: dict[str, int] = {}
    base = _Fibre(k, 0, ideal, dimension, random.Random(0), singular, timeout)
    for first in draws[0]:
        for second in draws[1]:
            if first == second:
                kept[first] = draws[0][first]
                continue
            for text, dim in base.components(f"{first}, {second}"):
                if 0 <= dim < dimension:
                    kept.setdefault(text, dim)
    return list(kept)


def _singular_text(expression: sp.Expr) -> str:
    """The polynomial as text for Singular."""
    return str(sp.expand(expression)).replace("**", "^")


class _Cover:
    """The orbits of a smooth subdivision of the normal cone of a face that lie over the
    orbit of the face, with the local equation of G on each.

    The charts of the maximal cones share the torus coordinates t of the orbit of the face
    (:func:`~feynkit.toric.orbit_chart`). The orbit of a cone tau of the subdivision whose
    relative interior lies in that of the cone of the face has torus coordinates (t, z), z the
    coordinates of the rays of a maximal cone containing tau that are not in tau, and normal
    coordinates the rays of tau: it is the chart of the face tau, with the torus basis
    extended by those rays. Over a point q of the orbit of the face it is the torus z, the
    fibre of the orbit of tau over q.
    """

    def __init__(
        self,
        data: PolytopeData,
        key: tuple[int, ...],
        base: NormalCone,
        terms: Mapping[tuple[int, ...], Fraction],
        seed: int,
        timeout: float,
        pieces: Sequence[NormalCone] | None = None,
    ) -> None:
        if pieces is None:
            pieces = smooth_subdivision(base, seed=seed, timeout=timeout)
        coefficients: dict[Sequence[int], Fraction] = {
            tuple(data.chart.coordinates[i]): terms[data.points[i]] for i in range(len(data.points))
        }
        self.charts = [orbit_chart(data, key, cone=piece) for piece in pieces]
        self.sections = [(c.normal_dimension, c.local_equation(coefficients)) for c in self.charts]
        self.orbits: list[tuple[OrbitChart, dict[tuple[int, ...], Fraction]]] = []
        self.strata: dict[int, _OrbitStrata] = {}
        self.k = self.charts[0].torus_dimension
        for rays in orbit_cones(data, pieces):
            if not rays:
                continue
            chart = next(c for c in self.charts if set(rays) <= set(c.rays))
            rest = tuple(u for u in chart.rays if u not in rays)
            orbit = OrbitChart(chart.face, rays, (*chart.torus_basis, *rest), chart.vertex)
            self.orbits.append((orbit, orbit.local_equation(coefficients)))

    def fibre(self, index: int, *, seed: int, timeout: float, singular: str) -> _OrbitStrata:
        """The strata of the chart of the orbit of that index, whose fibre over the orbit of the
        face has dimension at least 1, built once."""
        if index not in self.strata:
            orbit, local = self.orbits[index]
            self.strata[index] = _OrbitStrata(
                local,
                self.k,
                orbit.torus_dimension - self.k,
                orbit.normal_dimension,
                seed=seed,
                timeout=timeout,
                singular=singular,
                salt=f":{orbit.rays}",
            )
        return self.strata[index]

    def fibres(self, *, seed: int, timeout: float, singular: str) -> dict[int, _OrbitStrata]:
        """The strata of every orbit whose fibre has dimension at least 1, by orbit index."""
        return {
            index: self.fibre(index, seed=seed, timeout=timeout, singular=singular)
            for index, (orbit, _) in enumerate(self.orbits)
            if orbit.torus_dimension > self.k
        }


class _OrbitStrata:
    """The strata of constant beta of a smooth chart of an orbit of the subdivision, in its torus
    coordinates (t, z): t the coordinates of the orbit of the face, z those of the fibre.

    beta of the chart is the one of :func:`~feynkit.milnor.torus_cut_milnor_number`, with the
    normal coordinates of the orbit. The strata are computed once for all points q, and the
    integral over the fibre {t = q} sums beta times the Euler characteristic of each stratum
    cut with the fibre.
    """

    def __init__(
        self,
        local: dict[tuple[int, ...], Fraction],
        k: int,
        extra: int,
        r: int,
        *,
        seed: int,
        timeout: float,
        singular: str,
        salt: str,
    ) -> None:
        self.k, self.extra = k, extra
        self.timeout = timeout
        self.seed = seed
        self.primes: list[int] = []
        shift = [max(0, -min(e[a] for e in local)) for a in range(k + extra)] if local else []

        def evaluate(point: _Point, n: int) -> TorusCutMilnorNumber:
            result = _smooth_chart(
                local, k + extra, r, point.coordinates, shift, n, timeout, 1, _field(point.field)
            )
            if result.prime is not None:
                self.primes.append(result.prime)
            return result

        self.face = _Face(
            key=(),
            chart=None,
            d=k + extra,
            sections=[(r, local)],
            evaluate=evaluate,
            sign=1,
            seed=seed,
            timeout=timeout,
            singular=singular,
            salt=salt,
        )
        self.face.closure()
        self.strata = self.face.strata()
        self.names = [sp.Symbol(f"t{i + 1}") for i in range(k + extra)]

    def integral(self, point: Sequence[Fraction]) -> int:
        """The integral over the fibre {t = point} of beta, by Euler characteristic.

        Raises
        ------
        ComputationError
            Starting with "undecided: ", if a stratum that meets the fibre is undecided or an
            Euler characteristic is, or if the condition (H) failed in the orbit.
        """
        if self.face.failures:
            raise _undecided(
                "the condition on the polar varieties failed in the orbit: "
                f"{self.face.failures[0].reason}"
            )
        fixed = {
            self.names[i]: sp.Rational(q.numerator, q.denominator) for i, q in enumerate(point)
        }
        z = self.names[self.k :]
        total = 0
        for stratum in self.strata:
            pieces = [
                [sp.expand(g.subs(fixed)) for g in generators]
                for generators in (stratum.generators, *stratum.removed)
            ]
            closure = pieces[0]
            if any(g.is_number and g != 0 for g in closure):
                continue  # the closure misses the fibre
            if stratum.reason is not None or stratum.mu_t is None:
                raise _undecided(f"the fibre is undecided: {stratum.reason}")
            euler = 0
            removed = pieces[1:]
            for size in range(len(removed) + 1):
                for chosen in itertools.combinations(removed, size):
                    generators = [*closure, *itertools.chain.from_iterable(chosen)]
                    euler += (-1) ** size * torus_euler_characteristic(
                        generators, z, seed=self.seed, timeout=self.timeout
                    )
            total += stratum.mu_t * euler
        return total


def _pushed_forward_beta(
    cover: _Cover,
    point: Sequence[Fraction],
    *,
    seed: int,
    timeout: float,
    singular: str,
) -> tuple[int, list[int]]:
    """beta at a point of the orbit of the face, as the sum over the orbits of the subdivision
    above it of the integral over the fibre of beta of the smooth chart.

    Nearby cycles commute with the push-forward along the proper toric morphism pi from the
    subdivided variety (A. Dimca, Sheaves in Topology, Springer 2004, Prop. 4.2.11, p. 109, with
    Prop. 4.1.31 to 4.1.33, pp. 98-99), and pi is an isomorphism over the torus. So the Euler
    characteristic of the Milnor fibre of G at q, cut by the torus, is the integral over pi^-1(q)
    of the same number computed in a smooth chart at the point of pi^-1(q); the fibre over q of the
    orbit O_tau is a torus, and the integral is the sum over the orbits and over the pieces of
    the torus on which the number is constant.

    Raises
    ------
    ComputationError
        Starting with "undecided: ", if a term is undecided.
    """
    k = len(point)
    total = 0
    primes: list[int] = []
    for index, (orbit, local) in enumerate(cover.orbits):
        extra = orbit.torus_dimension - k
        r = orbit.normal_dimension
        if extra == 0:
            shift = [max(0, -min(e[a] for e in local)) for a in range(k)] if local else [0] * k
            result = _smooth_chart(local, k, r, list(point), shift, seed, timeout, 1)
            if result.reason is not None or result.beta is None:
                raise _undecided(str(result.reason))
            total += result.beta
            if result.prime is not None:
                primes.append(result.prime)
            continue
        fibre = cover.fibre(index, seed=seed, timeout=timeout, singular=singular)
        total += fibre.integral(point)
        primes += fibre.primes
    return total, primes


def _prepare(
    polynomial: sp.Expr,
    variables: Sequence[sp.Symbol],
    point: Mapping[sp.Expr, int | Fraction] | None,
    scale: sp.Symbol | None,
) -> tuple[dict[tuple[int, ...], Fraction], PolytopeData, sp.Expr]:
    """The terms of G at the point, the polytope data of their support and G as an expression."""
    support = _support(polynomial, tuple(variables), {} if point is None else point, scale)
    terms = {
        tuple(p): Fraction(int(c.p), int(c.q))
        for p, c in zip(support.points, support.coefficients, strict=True)
    }
    data = polytope_data(sorted(terms))
    expression = sum(
        (
            sp.Rational(c.numerator, c.denominator)
            * sp.Mul(*(x**e for x, e in zip(variables, p, strict=True)))
            for p, c in terms.items()
        ),
        start=sp.Integer(0),
    )
    return terms, data, expression


def _analyse(
    polynomial: sp.Expr,
    variables: Sequence[sp.Symbol],
    point: Mapping[sp.Expr, int | Fraction] | None,
    scale: sp.Symbol | None,
    seed: int,
    timeout: float,
    faces: Sequence[Sequence[int]] | None,
) -> StrataAnalysis:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValidationError(f"seed must be an integer, not {seed!r:.60}")
    _check_timeout(timeout, optional=False)
    terms, data, expression = _prepare(polynomial, variables, point, scale)
    singular = _singular_binary()
    if singular is None:
        raise RuntimeError("singular_strata needs Singular, which was not found")
    sign = (-1) ** (data.dimension - 1)
    strata: list[Stratum] = []
    failures: list[ConditionFailure] = []
    subdivided: list[tuple[int, ...]] = []
    primes: set[int] = set()
    wanted: set[tuple[int, ...]] | None = None
    if faces is not None:
        if isinstance(faces, (str, bytes)) or not isinstance(faces, Sequence):
            raise ValidationError("faces must be a sequence of faces, each a sequence of indices")
        known = {tuple(sorted(indices)) for _, indices in data.faces}
        wanted = set()
        for entry in faces:
            try:
                key = tuple(sorted(int(i) for i in entry))
            except (TypeError, ValueError):
                raise ValidationError("faces must be sequences of point indices") from None
            if key not in known:
                raise ValidationError(f"{list(key)} are not the point indices of a face")
            wanted.add(key)
    for dimension, indices in data.faces:
        if dimension < 1 or (wanted is not None and tuple(sorted(indices)) not in wanted):
            continue
        key = tuple(indices)
        if len(key) == dimension + 1:
            continue  # affinely independent points: the face polynomial is smooth
        base = normal_cone(data, key)
        exps = [data.points[i] for i in key]
        if not base.smooth:
            found, found_failures, used, used_primes = _non_smooth(
                data, key, base, terms, exps, sign, seed, singular, timeout
            )
            strata += found
            failures += found_failures
            primes.update(used_primes)
            if used:
                subdivided.append(key)
            continue
        chart = orbit_chart(data, key)
        local = chart.local_equation(
            {
                tuple(data.chart.coordinates[i]): terms[data.points[i]]
                for i in range(len(data.points))
            }
        )

        def evaluate(
            point: _Point, n: int, chart: OrbitChart = chart, exps: list = exps
        ) -> TorusCutMilnorNumber:
            return torus_cut_milnor_number(
                expression,
                variables,
                exps,
                list(point.coordinates),
                seed=n,
                timeout=timeout,
                chart=chart,
                field=point.field,
            )

        face = _Face(
            key=key,
            chart=chart,
            d=chart.torus_dimension,
            sections=[(chart.normal_dimension, local)],
            evaluate=evaluate,
            sign=sign,
            seed=seed,
            timeout=timeout,
            singular=singular,
        )
        try:
            face.closure()
            pieces = face.strata()
        except ComputationError as exc:
            if not str(exc).startswith("undecided: "):
                raise
            strata.append(
                Stratum(key, None, (), None, (), None, None, chart, str(exc)[len("undecided: ") :])
            )
            continue
        strata += pieces
        failures += face.failures
        for member in face.members:
            primes.update(member.primes)
    complete = not failures and all(s.reason is None for s in strata)
    return StrataAnalysis(
        points=data.points,
        strata=tuple(strata),
        primes=tuple(sorted(primes)),
        seed=seed,
        complete=complete,
        failures=tuple(failures),
        subdivided=tuple(subdivided),
    )


def _non_smooth(
    data: PolytopeData,
    key: tuple[int, ...],
    base: NormalCone,
    terms: Mapping[tuple[int, ...], Fraction],
    exps: Sequence[tuple[int, ...]],
    sign: int,
    seed: int,
    singular: str,
    timeout: float,
) -> tuple[list[Stratum], list[ConditionFailure], bool, set[int]]:
    """The pieces of a face whose normal cone is not smooth, the failures of the condition, whether
    a subdivision was used, and the primes of the Le computations.

    No pieces if the face polynomial has no singular point in its orbit. If the cone is
    simplicial the face goes through the finite quotient chart (:func:`_quotient`), with no
    subdivision. Otherwise the cone is subdivided into smooth cones (``smooth_subdivision`` with
    a time limit, undecided past it), the members come from the candidates of the corner charts
    of all the pieces and of the fibres of the orbits above the face (:func:`_fibre_candidates`),
    and beta at a point of a member is the push-forward sum of :func:`_pushed_forward_beta`, with
    the subdivision of seed ``seed + n`` for the n-th point, so that the two points of a member
    also compare two subdivisions. The failures of the condition in the charts of the orbits
    are returned with those of the corner charts.
    """
    coordinates = lattice_coordinates(list(exps))
    d = len(coordinates[0])
    names = [f"t{i + 1}" for i in range(d)]
    f = _poly(
        {tuple(c): terms[e] for c, e in zip(coordinates, exps, strict=True)},
        names,
    )
    partials = ", ".join(f"diff(f, t{i + 1})" for i in range(d))
    ring = f"ring R = 0, ({','.join(names)}), dp;\n"
    script = (
        f"poly f = {f};\nideal Z = f, {partials};\n"
        f"Z = sat(Z, ideal({'*'.join(names)}));\n"
        'print("DIM " + string(dim(std(Z))));\n'
    )

    def undecided(reason: str) -> tuple[list[Stratum], list[ConditionFailure], bool, set[int]]:
        return [Stratum(key, None, (), None, (), None, None, None, reason)], [], False, set()

    try:
        out = _singular_run(_HEADER + ring + script + "quit;\n", singular, timeout)
    except ComputationError as exc:
        if not str(exc).startswith("undecided: "):
            raise
        return undecided(str(exc)[len("undecided: ") :])
    found = re.search(r"^DIM (-?\d+)$", out, re.MULTILINE)
    if found is None:
        raise ComputationError(f"Singular printed {out.strip()[:100]!r} instead of a dimension")
    if int(found.group(1)) < 0:
        return [], [], False, set()
    if base.simplicial and _QUOTIENT_CHART:
        return _quotient(data, key, base, terms, sign, seed, singular, timeout)
    covers: dict[int, _Cover] = {}

    def cover(n: int) -> _Cover:
        if n not in covers:
            covers[n] = _Cover(data, key, base, terms, seed + n, timeout)
        return covers[n]

    try:
        first = cover(0)
    except ComputationError as exc:
        if not str(exc).startswith("undecided: "):
            raise
        return undecided(str(exc)[len("undecided: ") :])

    def evaluate(point: _Point, n: int) -> TorusCutMilnorNumber:
        def refused(reason: str) -> TorusCutMilnorNumber:
            return TorusCutMilnorNumber(None, None, "subdivision", (), None, reason)

        if point.field is not None:
            return refused(
                "the point has coordinates in a number field and the subdivision path takes "
                "rational points only"
            )
        try:
            beta, primes = _pushed_forward_beta(
                cover(n - seed),
                [c for c in point.coordinates if isinstance(c, Fraction)],
                seed=n,
                timeout=timeout,
                singular=singular,
            )
        except ComputationError as exc:
            if not str(exc).startswith("undecided: "):
                raise
            return refused(str(exc)[len("undecided: ") :])
        return TorusCutMilnorNumber(
            sign * beta, beta, "subdivision", (), min(primes, default=None), None
        )

    try:
        fibres = first.fibres(seed=seed, timeout=timeout, singular=singular)
    except ComputationError as exc:
        if not str(exc).startswith("undecided: "):
            raise
        return undecided(str(exc)[len("undecided: ") :])
    face = _Face(
        key=key,
        chart=first.charts[0],
        d=first.charts[0].torus_dimension,
        sections=first.sections,
        evaluate=evaluate,
        sign=sign,
        seed=seed,
        timeout=timeout,
        singular=singular,
        method="subdivision",
        fibres=fibres,
    )
    try:
        face.closure()
        pieces = face.strata()
    except ComputationError as exc:
        if not str(exc).startswith("undecided: "):
            raise
        return undecided(str(exc)[len("undecided: ") :])
    # The condition must also hold for the members of the charts of the orbits with a fibre.
    failures = list(face.failures)
    for cover_ in covers.values():
        for index, orbit in cover_.strata.items():
            rays = cover_.orbits[index][0].rays
            failures += [
                dataclasses.replace(
                    f,
                    face=key,
                    reason=(
                        f"in the orbit of the subdivision with rays {list(rays)}, in its torus "
                        f"coordinates (t, z) with the fibre coordinates z: {f.reason}"
                    ),
                )
                for f in orbit.face.failures
            ]
    return pieces, failures, True, {p for member in face.members for p in member.primes}


# Whether a face with a simplicial non-smooth cone goes through the finite quotient chart; the
# tests of the subdivision path switch it off.
_QUOTIENT_CHART = True


def _quotient(
    data: PolytopeData,
    key: tuple[int, ...],
    base: NormalCone,
    terms: Mapping[tuple[int, ...], Fraction],
    sign: int,
    seed: int,
    singular: str,
    timeout: float,
) -> tuple[list[Stratum], list[ConditionFailure], bool, set[int]]:
    """The pieces of a face with a simplicial normal cone that is not smooth, in the chart of the
    finite quotient.

    Let sigma be the cone, m its multiplicity and N' the lattice spanned by its rays and the
    torus basis of the chart, of index m in the lattice N of the chart
    (:func:`~feynkit.toric.quotient_chart`). The toric variety of (sigma, N) is the quotient of
    the smooth chart C^r x (C^*)^(d-r) of (sigma, N') by a group of order m, which acts freely
    on the torus and trivially on the orbit of the face, so a point q of the orbit has the one
    preimage (0, q). The lifted polynomial g is the local equation in that chart. Nearby cycles
    commute with the finite map (A. Dimca, Sheaves in Topology, Springer 2004, Prop. 4.2.11,
    p. 109), and the Milnor fibre of g at the preimage, cut by the torus, covers that of G at q
    with m sheets, so that beta = beta(g)/m: the Euler characteristic of a covering is the
    degree times that of the base. The members, their candidates and the condition on the
    polar varieties are those of the one smooth chart of g, and ``complete`` holds there as
    for a smooth face.
    """
    chart = quotient_chart(data, key)
    m = base.multiplicity
    assert m is not None
    local = chart.local_equation(
        {tuple(data.chart.coordinates[i]): terms[data.points[i]] for i in range(len(data.points))}
    )
    k, r = chart.torus_dimension, chart.normal_dimension
    shift = [max(0, -min(e[a] for e in local)) for a in range(k)] if local else [0] * k

    def evaluate(point: _Point, n: int) -> TorusCutMilnorNumber:
        def refused(reason: str) -> TorusCutMilnorNumber:
            return TorusCutMilnorNumber(None, None, "quotient chart", (), None, reason)

        lifted = _smooth_chart(
            local, k, r, point.coordinates, shift, n, timeout, 1, _field(point.field)
        )
        if lifted.reason is not None or lifted.beta is None:
            return refused(str(lifted.reason))
        if lifted.beta % m:
            return refused(f"the value {lifted.beta} in the covering chart is not divisible by {m}")
        beta = lifted.beta // m
        return TorusCutMilnorNumber(
            sign * beta, beta, "quotient chart", lifted.terms, lifted.prime, None
        )

    face = _Face(
        key=key,
        chart=chart,
        d=k,
        sections=[(r, local)],
        evaluate=evaluate,
        sign=sign,
        seed=seed,
        timeout=timeout,
        singular=singular,
        method="quotient chart",
    )
    try:
        face.closure()
        pieces = face.strata()
    except ComputationError as exc:
        if not str(exc).startswith("undecided: "):
            raise
        reason = str(exc)[len("undecided: ") :]
        return [Stratum(key, None, (), None, (), None, None, chart, reason)], [], False, set()
    return pieces, face.failures, False, {p for member in face.members for p in member.primes}


def singular_strata_from_polynomial(
    polynomial: sp.Expr,
    variables: Sequence[sp.Symbol],
    point: Mapping[sp.Expr, int | Fraction] | None = None,
    *,
    scale: sp.Symbol | None = None,
    seed: int = 0,
    timeout: float = 120,
    faces: Sequence[Sequence[int]] | None = None,
) -> StrataAnalysis:
    """The strata of constant mu^T on the singular locus of every face of the Newton polytope.

    For each face F of the Newton polytope P of G, the top face included, the singular locus
    of the face polynomial G_F in the orbit O_F is cut into locally closed pieces on which the
    torus-cut Milnor number mu^T = (-1)^(N-1) beta is constant, N the dimension of P, with
    its value on each; see :class:`StrataAnalysis` for the construction, the criterion behind
    ``complete`` and the fields. A face whose polynomial is smooth in its orbit has no piece. Where
    the normal cone of F is smooth, the chart of :func:`~feynkit.toric.orbit_chart` is
    used and beta comes from :func:`~feynkit.milnor.torus_cut_milnor_number`, at two points of
    each member, which must agree: rational points, or, where a member has fewer than two,
    points with coordinates in a number field. The decompositions are exact, over Q, by
    Singular; a member with fewer than two points outside the smaller members is undecided.

    Where the cone is simplicial but not smooth and the polynomial is singular in the orbit, the
    face is computed in the chart of the finite quotient: the polynomial is lifted to a smooth
    chart that covers the toric chart with m sheets, m the multiplicity of the cone, and beta at
    a point of the orbit is beta of the lift at the point over it, divided by m (A. Dimca,
    Sheaves in Topology, Springer 2004, Prop. 4.2.11, p. 109). The pieces are
    ``method="quotient chart"``, and everything else is as for a smooth face.

    Where the cone is not simplicial and the polynomial is singular in the orbit, the cone is
    subdivided into smooth cones (:func:`~feynkit.toric.smooth_subdivision`, within
    ``timeout``; past it the face is undecided). The members come from the candidates of the
    charts of all the pieces and of the fibres of the orbits of the subdivision, as described
    in :class:`StrataAnalysis`, and beta at a rational point q of a member is the sum, over the
    orbits of the subdivision above the orbit of the face, of the integral over the fibre of
    q of beta in the smooth chart of the orbit: the fibre is a torus, cut into the pieces
    on which beta is constant by the same construction in the chart of the orbit, and
    integrated by the Euler characteristic of each piece cut with the fibre. This is the
    push-forward of the nearby cycles (Dimca 2004, Prop. 4.2.11, p. 109). The two points of a
    member use the subdivisions of seeds ``seed`` and ``seed + 1``, which must agree; the
    pieces are then ``method="subdivision"`` and the face is listed in
    :attr:`StrataAnalysis.subdivided`. A member with fewer than two rational points, or a
    point over a number field, is undecided there, and so is a member of a chart of an orbit
    for which the condition on the polar varieties fails.

    Parameters
    ----------
    polynomial
        G, with coefficients that are rational functions, with rational coefficients, of the
        symbols other than ``variables``.
    variables
        The variables of G.
    point
        A rational kinematic point, keyed as for
        :func:`~feynkit.degeneracy.face_degeneracy_from_polynomial`; None, the default, when G has
        no other symbols.
    scale
        The energy scale, set to 1.
    seed
        Seed of the random flags, points and Le computations.
    timeout
        The most seconds each Singular run gets, at most 2,000,000.
    faces
        The point indices of the faces to analyse, as in :attr:`StrataAnalysis.points`; None,
        the default, analyses every face of dimension 1 or more. ``complete`` then speaks of
        these faces only.

    Raises
    ------
    RuntimeError
        If Singular is not installed.
    ValidationError
        If the arguments are not as for :func:`~feynkit.degeneracy.face_degeneracy_from_polynomial`,
        ``seed`` is not an integer, or ``faces`` are not faces of the Newton polytope.
    """
    return _analyse(polynomial, variables, point, scale, seed, timeout, faces)


def singular_strata(
    integral: FeynmanIntegral,
    point: Mapping[sp.Expr, int | Fraction] | None = None,
    *,
    seed: int = 0,
    timeout: float = 120,
    faces: Sequence[Sequence[int]] | None = None,
) -> StrataAnalysis:
    """The strata of constant mu^T for G = U + F of an integral at a rational kinematic point.

    The point is keyed as
    :attr:`~feynkit.point_count.TorusCount.point` gives it, with the energy scale set to 1.
    See :func:`singular_strata_from_polynomial` for the arguments and errors. At a generic
    point no face polynomial is singular in its orbit (A. G. Kouchnirenko, Invent. Math. 32
    (1976) 1-31, Thm IV, p. 30, and :func:`~feynkit.degeneracy.face_degeneracy`), so there are no
    pieces.

    Raises
    ------
    ValidationError
        Also if the integral has kinematic constraints, which are not applied.
    """
    if integral.kinematic_constraints:
        raise ValidationError(
            "singular_strata does not apply kinematic_constraints; substitute them in the "
            "momentum products"
        )
    sym = integral.symanzik
    return _analyse(
        sym.g, list(sym.lp_parameters), point, integral.graph.energy_scale, seed, timeout, faces
    )


# --- the stratum sum ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StratumSum:
    """The stratum sum of a polynomial G beside its volume and its number of critical points.

    Let P be the Newton polytope of G, of dimension N equal to the number of variables, T the
    torus, and H a polynomial supported on the lattice points of P with generic coefficients.
    The identity is

        vol(P) - |chi| = sum over the strata S of the singular loci of mu^T_S chi(S minus V(H)),

    where vol is the volume normalised to the lattice Z^N, |chi| = |chi(T minus V(G))| and
    S runs over the pieces of :class:`StrataAnalysis`, of every face of P, the top face
    included, on each of which the torus-cut Milnor number mu^T of
    :func:`~feynkit.milnor.torus_cut_milnor_number` is constant. It is the toric, torus-cut
    form of the formula of A. Parusinski and P. Pragacz (J. Algebraic Geom. 4 (1995) 337-351,
    Prop. 7); equivalently, it follows from J. Schuermann,
    arXiv:math/0202175, Cor. 0.2 (p. 8), or from S. M. Gusein-Zade, I. Luengo and
    A. Melle-Hernandez, Proc. Steklov Inst. Math. 225 (1999) 156-164, Thm 2 (p. 4 of
    arXiv:math/9804071). The volume is the Euler characteristic of a generic hypersurface in the
    torus up to sign (A. G. Kouchnirenko, Invent. Math. 32 (1976) 1-31, Thm IV, p. 30), and
    J. Huh (Compos. Math. 149 (2013) 1245-1266, Thm 1(iii)) reads |chi| as a number of critical
    points. The left side is the drop of the number of master integrals below its generic
    value, vol.

    The sum is computed in the coordinates of the lattice that the differences of the exponents
    span, in which every Euler characteristic is of a subvariety of a torus of the strata's
    charts, and multiplied by the index of that lattice in Z^N, which is 1 for the Feynman
    integrals in the tests. The coefficients of H are drawn from ``seed`` in a range far above
    the number of conditions on them, and H is a section of the ample line bundle of P, not a
    generic polynomial: (G2) below is a probability-one condition on it. It is checked on every
    decided piece, those on which mu^T is 0 included, because the pieces that count end in
    them. If it fails, H is drawn again from a seed derived from ``seed``, up to four draws
    in all.

    ``agrees`` compares ``total`` with ``drop``. It is None, never True, whenever the sum may
    be partial or unproved: when any piece of the strata is undecided (it has a ``reason``) or
    ``complete`` of the analysis is False, because the pieces are not known to cover every
    locus where mu^T jumps (a missed jump would change the total silently); when an Euler
    characteristic could not be decided; and when H is not transverse to a piece in any of the
    draws. The cause is then in ``reason``. A False means the sum is complete in this sense, H
    was transverse to every decided piece, and the sum still differs from the drop, so a
    stratum or a value is wrong.

    Attributes
    ----------
    volume
        The volume of P normalised to Z^N.
    master_count
        |chi|, the number of critical points of a generic master function on T minus V(G), by
        :func:`~feynkit.point_count.critical_point_count` at the seeds ``seed`` and
        ``seed + 1``, which must agree.
    strata
        The pieces of :func:`singular_strata_from_polynomial`, with ``euler`` set to
        chi(S minus V(H)) in the chart torus of the piece, for the pieces on which mu^T is
        decided and not 0, which are the only ones that count. The others keep ``euler`` None.
    total
        The sum, or None if it is partial because a piece or an Euler characteristic is
        undecided.
    agrees
        Whether ``total`` equals ``drop``, or None where that is undecided; see above.
    transverse
        Condition (G2) for the last draw of H, on every decided piece (those with mu^T = 0
        included): whether d(h) restricted to a piece is non-zero at every point of the piece
        and V(h), where h is H in the chart of the face. True when it holds for every piece,
        False when it fails for one in every draw, None if a check is undecided. Failing is a
        reason to try another ``seed``.
    primes
        The primes of the computations, in increasing order: those of the analysis and those of
        the Euler characteristics and transversality checks.
    seed
        The seed.
    complete
        ``complete`` of the analysis.
    reason
        Why ``agrees`` or ``total`` is None, or None.
    """

    volume: int
    master_count: int
    strata: tuple[Stratum, ...]
    total: int | None
    agrees: bool | None
    transverse: bool | None
    primes: tuple[int, ...]
    seed: int
    complete: bool = False
    reason: str | None = None

    @property
    def drop(self) -> int:
        """vol - |chi|, the number of master integrals lost to the degeneracy."""
        return self.volume - self.master_count


def _face_h(
    data: PolytopeData,
    stratum: Stratum,
    h_terms: Mapping[tuple[int, ...], int],
    names: Sequence[sp.Symbol],
) -> sp.Poly:
    """H on the face of the stratum, as a polynomial in the chart coordinates t of the face.

    A lattice point of P lies on the face F when every inner normal of a facet through F is 0
    on its difference from a vertex of F. The monomials t^a of the face's polynomial are then
    multiplied by a monomial so that the exponents are non-negative, which does not change
    the zero set in the torus.
    """
    chart = stratum.chart
    assert chart is not None
    rays = normal_cone(data, stratum.face).rays
    out: dict[tuple[int, ...], int] = {}
    for c, coefficient in h_terms.items():
        shifted = [a - b for a, b in zip(c, chart.vertex, strict=True)]
        if any(sum(u * s for u, s in zip(ray, shifted, strict=True)) for ray in rays):
            continue
        key = tuple(
            sum(w * s for w, s in zip(row, shifted, strict=True)) for row in chart.torus_basis
        )
        out[key] = out.get(key, 0) + coefficient
    shift = [max(0, -min(e[a] for e in out)) for a in range(len(names))]
    expression = sum(
        (
            sp.Integer(c) * sp.Mul(*(t ** (e[a] + shift[a]) for a, t in enumerate(names)))
            for e, c in out.items()
        ),
        start=sp.Integer(0),
    )
    return sp.Poly(expression, *names, domain="QQ")


def _piece(
    stratum: Stratum,
    h: sp.Poly,
    *,
    seed: int,
    backend: str,
    timeout: float,
    singular: str,
    msolve: str | None,
    count: bool = True,
) -> tuple[int | None, bool, list[int]]:
    """chi(S minus V(h)) for the piece S of the stratum, whether h is transverse to S, and the
    primes used. With ``count`` False the Euler characteristic is not computed and is None.

    S is the closure V(generators) less the closures V(removed), which lie inside it, so
    chi(S minus V(h)) = chi(V(generators) minus V(h)) - chi(union of V(removed) minus V(h)),
    computed at the two primes, which must agree.

    Raises
    ------
    ComputationError
        With a message that starts with "undecided: ", as :func:`torus_euler_characteristic`.
    """
    chart = stratum.chart
    assert chart is not None and stratum.dimension is not None
    d = chart.torus_dimension
    names = h.gens

    def poly(expr: sp.Expr) -> sp.Poly:
        return sp.Poly(sp.expand(expr), *names, domain="QQ")

    generators = [q for q in map(poly, stratum.generators) if not q.is_zero]
    removed = [[q for q in map(poly, r) if not q.is_zero] for r in stratum.removed]
    primes = _two_primes([*generators, *(q for r in removed for q in r), h])
    values: list[tuple[int | None, bool]] = []
    for prime in primes:
        run = _Run(
            prime=prime,
            dimension=d,
            removed=_singular_polynomial(h.clear_denoms(convert=True)[1], prime),
            seed=seed,
            backend=backend,
            timeout=timeout,
            singular=singular,
            msolve=msolve,
        )

        def ideal(polys: Sequence[sp.Poly], prime: int = prime) -> str:
            integral = [q.clear_denoms(convert=True)[1] for q in polys]
            return ",".join(_singular_polynomial(q, prime) for q in integral) or "0"

        gens = ideal(generators)
        value = None
        if count:
            family = [c for r in removed for c in run.components(ideal(r))]
            value = run.closed(gens) - (run.union(family) if family else 0)
        values.append((value, run.transverse(gens, stratum.dimension, [ideal(r) for r in removed])))
    if values[0][0] != values[1][0]:
        raise _undecided(
            f"the Euler characteristic of a piece is {values[0][0]} modulo {primes[0]} and "
            f"{values[1][0]} modulo {primes[1]}"
        )
    return values[0][0], values[0][1] and values[1][1], primes


_H_ATTEMPTS = 4
_H_RANGE = 10**8  # below every prime used (about 2^29), so no coefficient vanishes modulo one


def _random_h(data: PolytopeData, seed: int, attempt: int = 0) -> dict[tuple[int, ...], int]:
    """Random non-zero integer coefficients on every lattice point of P, in chart coordinates.

    The attempt number derives a new set of coefficients from the same seed.
    """
    rng = random.Random(f"H:{seed}" if attempt == 0 else f"H:{seed}:{attempt}")
    points = lattice_points(data.chart.coordinates, lattice="ambient")
    return {p: rng.randint(1, _H_RANGE) for p in points}


def _stratum_sum(
    polynomial: sp.Expr,
    variables: Sequence[sp.Symbol],
    point: Mapping[sp.Expr, int | Fraction] | None,
    scale: sp.Symbol | None,
    seed: int,
    timeout: float,
    backend: str,
) -> StratumSum:
    if backend not in _BACKENDS:
        raise ValidationError(f"backend must be 'singular' or 'msolve', not {backend!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValidationError(f"seed must be an integer, not {seed!r:.60}")
    _check_timeout(timeout, optional=False)
    terms, data, expression = _prepare(polynomial, variables, point, scale)
    if not data.is_full_dimensional:
        raise ValidationError(
            f"the Newton polytope has dimension {data.dimension} in {data.ambient_dimension} "
            "variables; the stratum sum needs it to be full-dimensional"
        )
    singular = _singular_binary()
    if singular is None:
        raise RuntimeError("stratum_sum needs Singular, which was not found")
    msolve = _msolve_binary() if backend == "msolve" else None
    if backend == "msolve" and msolve is None:
        raise RuntimeError("stratum_sum with backend='msolve' needs msolve")
    index = data.sublattice_index
    volume = data.normalized_volume * index
    counts = [
        critical_point_count(
            expression, variables, {}, seed=seed + k, timeout=timeout, backend=backend
        )
        for k in (0, 1)
    ]
    if counts[0] != counts[1]:
        raise ComputationError(
            f"the number of critical points is {counts[0]} at seed {seed} and {counts[1]} at "
            f"seed {seed + 1}"
        )
    analysis = _analyse(polynomial, variables, point, scale, seed, timeout, None)

    names = tuple(sp.Symbol(f"t{i + 1}") for i in range(data.dimension))
    primes = set(analysis.primes)
    attempts = 0
    while True:
        h_terms = _random_h(data, seed, attempts)
        attempts += 1
        h_faces: dict[tuple[int, ...], sp.Poly] = {}
        reasons: list[str] = []
        transverse: bool | None = True
        total = 0
        strata: list[Stratum] = []
        partial = False
        for stratum in analysis.strata:
            if stratum.reason is not None or stratum.mu_t is None:
                partial = True
                reasons.append(f"a piece of the face {list(stratum.face)}: {stratum.reason}")
                strata.append(stratum)
                continue
            if stratum.chart is None or stratum.dimension is None:
                strata.append(stratum)
                continue
            # Every decided piece is checked for transversality, those with mu^T = 0 included:
            # the counted pieces end in them, and H must not pass through such an end.
            counted = stratum.mu_t != 0
            key = stratum.face
            if key not in h_faces:
                h_faces[key] = _face_h(
                    data, stratum, h_terms, names[: stratum.chart.torus_dimension]
                )
            try:
                euler, is_transverse, used = _piece(
                    stratum,
                    h_faces[key],
                    seed=seed,
                    backend=backend,
                    timeout=timeout,
                    singular=singular,
                    msolve=msolve,
                    count=counted,
                )
            except ComputationError as exc:
                if not str(exc).startswith("undecided: "):
                    raise
                if counted:
                    partial = True
                transverse = None if transverse else transverse
                reasons.append(f"a piece of the face {list(key)}: {str(exc)[len('undecided: ') :]}")
                strata.append(stratum)
                continue
            primes.update(used)
            if not is_transverse:
                transverse = False
            if counted:
                assert euler is not None
                total += stratum.mu_t * euler
                strata.append(dataclasses.replace(stratum, euler=euler))
            else:
                strata.append(stratum)
        if transverse is not False or attempts >= _H_ATTEMPTS:
            break
    total *= index

    if partial:
        reasons.insert(0, "the sum is partial")
    elif not analysis.complete:
        reasons.append(
            "the strata are not known to be complete: "
            + (
                f"{len(analysis.failures)} condition(s) fail"
                if analysis.failures
                else "a piece is undecided"
            )
        )
    if transverse is False:
        reasons.append(
            f"H was not transverse to a piece in any of {attempts} draws; try another seed"
        )
    undecided = partial or not analysis.complete or transverse is not True
    return StratumSum(
        volume=volume,
        master_count=counts[0],
        strata=tuple(strata),
        total=None if partial else total,
        agrees=None if undecided else total == volume - counts[0],
        transverse=transverse,
        primes=tuple(sorted(primes)),
        seed=seed,
        complete=analysis.complete,
        reason="; ".join(reasons) or None,
    )


def stratum_sum_from_polynomial(
    polynomial: sp.Expr,
    variables: Sequence[sp.Symbol],
    point: Mapping[sp.Expr, int | Fraction] | None = None,
    *,
    scale: sp.Symbol | None = None,
    seed: int = 0,
    timeout: float = 120,
    backend: str = "singular",
) -> StratumSum:
    """The stratum sum of a polynomial: the drop of its number of critical points, and the sum.

    Computes the volume of the Newton polytope P of G, |chi| by
    :func:`~feynkit.point_count.critical_point_count` at the seeds ``seed`` and ``seed + 1``
    (which must agree), the strata of :func:`singular_strata_from_polynomial` and
    sum mu^T_S chi(S minus V(H)) over them, H a polynomial with random coefficients on every
    lattice point of P, and compares the sum with vol - |chi|. The identity and its sources
    are in :class:`StratumSum`. A piece of the strata with mu^T = 0 does not count, so its
    Euler characteristic is not computed.

    ``agrees`` is None, never True, when the strata may be incomplete or partial: when
    :func:`singular_strata_from_polynomial` leaves any piece undecided (a ``reason`` set) or
    ``complete`` is False, when an Euler characteristic is undecided, and when H is not
    transverse to a piece. ``reason`` then says why, and ``total`` is None where the sum is
    partial.

    Parameters
    ----------
    polynomial, variables, point, scale
        As for :func:`singular_strata_from_polynomial`. The Newton polytope of G at the point
        must be full-dimensional.
    seed
        Seed of the strata, the random exponents of the counts and the coefficients of H.
    timeout
        The most seconds each Singular or msolve run gets, at most 2,000,000.
    backend
        "singular" or "msolve", for the counts of critical points of the Euler characteristics
        and of |chi|; the decompositions stay in Singular.

    Raises
    ------
    RuntimeError
        If Singular, or msolve for ``backend="msolve"``, is not installed.
    ValidationError
        If the arguments are not as for :func:`singular_strata_from_polynomial`, ``backend``
        is neither "singular" nor "msolve", or the Newton polytope is not full-dimensional.
    ComputationError
        If the counts of critical points at the two seeds differ, or a solver fails in a way
        other than being undecided.
    """
    return _stratum_sum(polynomial, variables, point, scale, seed, timeout, backend)


def stratum_sum(
    integral: FeynmanIntegral,
    point: Mapping[sp.Expr, int | Fraction] | None = None,
    *,
    seed: int = 0,
    timeout: float = 120,
    backend: str = "singular",
) -> StratumSum:
    """The stratum sum for G = U + F of an integral at a rational kinematic point.

    The point is keyed as :attr:`~feynkit.point_count.TorusCount.point` gives it, with the
    energy scale set to 1. See :func:`stratum_sum_from_polynomial` for the arguments, the
    errors and when ``agrees`` is None, and :class:`StratumSum` for the identity.

    Raises
    ------
    ValidationError
        Also if the integral has kinematic constraints, which are not applied.
    """
    if integral.kinematic_constraints:
        raise ValidationError(
            "stratum_sum does not apply kinematic_constraints; substitute them in the "
            "momentum products"
        )
    sym = integral.symanzik
    return _stratum_sum(
        sym.g, list(sym.lp_parameters), point, integral.graph.energy_scale, seed, timeout, backend
    )
