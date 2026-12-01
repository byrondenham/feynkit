"""
Kira inputs from an integral family.

Kira (Maierhoefer, Usovitsch and Uwer, arXiv:1705.05610; Klappert, Lange, Maierhoefer and
Usovitsch, arXiv:2008.06494) reads a job directory: ``jobs.yaml``, and under ``config`` the
files ``integralfamilies.yaml`` and ``kinematics.yaml``. :func:`kira_job` writes their text
from an :class:`~feynkit.family.IntegralFamily`, and the ``read_*`` functions read back what a
run wrote: the masters, the zero sectors, the sector mappings and the reductions. Nothing here
runs Kira.

Signs. Kira writes a propagator ``[q, m^2]`` as 1/(q^2 - m^2) (Weinzierl, Feynman Integrals,
Springer 2022, App. J, Eq. J.259), feynkit's is 1/(-q^2 + m^2). Each function D_alpha is
exported as the Kira function D^K_alpha = s_alpha D_alpha, with s_alpha = -1 for a squared
function -q^2 + m^2 and for -l_i . p_k, and +1 for l_i . p_k, Kira's ``bilinear`` function.
Hence J(n) = prod_alpha s_alpha^(n_alpha) J^K(n), for J the integrals of the family and J^K
those Kira computes; :attr:`KiraJob.signs` holds s.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

import sympy as sp

from ..core.exceptions import ValidationError
from ..family import FamilyFunction, IntegralFamily, _gram

__all__ = [
    "KiraJob",
    "kira_job",
    "read_masters",
    "read_reductions",
    "read_sector_mappings",
    "read_trivial_sectors",
]

# Names that Kira or its algebra system read as something else.
RESERVED = frozenset({"d", "I", "Pi", "Euler", "Catalan", "pi", "e", "E", "den"})
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
MOMENTUM_NAME = re.compile(r"^[lp][0-9]+$")


def _text(expr: object) -> str:
    """An expression in Kira's syntax: ``^`` for powers."""
    return str(sp.sstr(sp.sympify(expr))).replace("**", "^")


def _momentum_text(loop: Sequence[int], external: Sequence[int]) -> str:
    """q as ``l1-l2+2*p1``, the first coefficient positive."""
    names = [f"l{i}" for i in range(1, len(loop) + 1)]
    names += [f"p{k}" for k in range(1, len(external) + 1)]
    out = ""
    for c, name in zip((*loop, *external), names, strict=True):
        if not c:
            continue
        term = name if abs(c) == 1 else f"{abs(c)}*{name}"
        out += (("" if c > 0 else "-") if not out else ("+" if c > 0 else "-")) + term
    return out


def _root(x: Fraction) -> Fraction | None:
    """The non-negative rational square root of x, or None."""
    if x < 0:
        return None
    a, b = math.isqrt(x.numerator), math.isqrt(x.denominator)
    return Fraction(a, b) if a * a == x.numerator and b * b == x.denominator else None


def _classify(f: FamilyFunction) -> tuple:
    """
    How Kira writes a function, and the sign s with D^K = s D.

    Returns ("squared", loop, external, mass_squared, -1) for -q^2 + m^2 with integer q,
    or ("bilinear", i, k, s) for s l_i . p_k.
    """
    a, b, e, c = f.form
    loops, externals = f.loops, f.externals
    if all(x == 0 for row in a for x in row):
        flat = [(i, k, b[i][k]) for i in range(loops) for k in range(externals) if b[i][k]]
        if (
            len(flat) == 1
            and abs(flat[0][2]) == Fraction(1, 2)
            and all(x == 0 for row in e for x in row)
            and c == 0
        ):
            i, k, x = flat[0]
            return ("bilinear", i, k, 1 if x > 0 else -1)
        raise ValidationError(
            f"Kira cannot express {f.label}: with no quadratic part it must be one scalar "
            "product l_i . p_k, up to a sign"
        )
    head = next((r for r in range(loops) if a[r][r]), None)
    lam_i = None if head is None else _root(-a[head][head])
    if head is None or lam_i is None or lam_i == 0:
        raise ValidationError(f"Kira cannot express {f.label}: its quadratic part is not -q^2")
    lam = [-a[head][j] / lam_i for j in range(loops)]
    lam[head] = lam_i
    kap = [-b[head][k] / lam_i for k in range(externals)]
    rebuilt = (
        tuple(tuple(-x * y for y in lam) for x in lam),
        tuple(tuple(-x * y for y in kap) for x in lam),
        tuple(tuple(-x * y for y in kap) for x in kap),
    )
    if rebuilt != (a, b, e):
        raise ValidationError(
            f"Kira cannot express {f.label}: its form is not -q^2 + m^2 for one momentum q"
        )
    if any(x.denominator != 1 for x in (*lam, *kap)):
        raise ValidationError(
            f"Kira cannot express {f.label}: its momentum has fractional coefficients"
        )
    return (
        "squared",
        tuple(int(x) for x in lam),
        tuple(int(x) for x in kap),
        c,
        -1,
    )


def _weights(expressions: Iterable[sp.Expr], symbols: list[sp.Symbol]) -> dict[sp.Symbol, int]:
    """
    The mass dimension of each symbol: 1 for one that only has even powers, else 2.

    Every expression must then be homogeneous of dimension 2.
    """
    polys = []
    for expr in expressions:
        try:
            polys.append(sp.Poly(expr, *symbols) if symbols else None)
        except sp.PolynomialError as err:
            raise ValidationError(
                f"the kinematic expression {_text(expr)} is not a polynomial in the invariants"
            ) from err
    odd: set[sp.Symbol] = set()
    for poly in polys:
        if poly is None:
            continue
        for monomial in poly.monoms():
            odd.update(s for s, p in zip(symbols, monomial, strict=True) if p % 2)
    weight = {s: (2 if s in odd else 1) for s in symbols}
    for expr, poly in zip(expressions, polys, strict=True):
        if poly is None or poly.is_zero:
            continue
        for monomial in poly.monoms():
            if sum(weight[s] * p for s, p in zip(symbols, monomial, strict=True)) != 2:
                raise ValidationError(
                    f"the kinematic expression {_text(expr)} does not have mass dimension 2"
                )
    return weight


@dataclass(frozen=True)
class KiraJob:
    """
    The text of a Kira job directory.

    Attributes
    ----------
    name
        The name of the family in the job files.
    integralfamilies, kinematics, jobs
        The text of ``config/integralfamilies.yaml``, ``config/kinematics.yaml`` and
        ``jobs.yaml``.
    integrals
        The text of ``integrals``, one integral per line as ``name[n1,...,nN]``, or None.
    signs
        s_alpha for each function, so that J(n) = prod_alpha s_alpha^(n_alpha) J^K(n).
    symbols
        The invariants whose names were changed for Kira, as (feynkit name, Kira name).
    """

    name: str
    integralfamilies: str
    kinematics: str
    jobs: str
    integrals: str | None
    signs: tuple[int, ...]
    symbols: tuple[tuple[str, str], ...] = ()

    def files(self) -> dict[str, str]:
        """The files of the job directory, by their path under it."""
        out = {
            "jobs.yaml": self.jobs,
            "config/integralfamilies.yaml": self.integralfamilies,
            "config/kinematics.yaml": self.kinematics,
        }
        if self.integrals is not None:
            out["integrals"] = self.integrals
        return out

    def write(self, directory: str | Path, *, overwrite: bool = False) -> None:
        """
        Write the files under a directory, which is created if it does not exist.

        Raises
        ------
        ValidationError
            If a file exists and overwrite is False; nothing is written then.
        """
        root = Path(directory)
        files = self.files()
        if not overwrite:
            clash = sorted(str(root / p) for p in files if (root / p).exists())
            if clash:
                raise ValidationError(
                    f"refusing to overwrite {', '.join(clash)}; pass overwrite=True"
                )
        for path, text in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)


def _invariants(
    family: IntegralFamily, functions: Sequence[tuple]
) -> tuple[list[tuple[int, int, sp.Expr]], dict[sp.Symbol, int], dict[sp.Symbol, sp.Symbol]]:
    n = family.integral.graph.external_legs
    gram = _gram(family.integral, n)
    rules = [(j + 1, k + 1, sp.expand(gram[j][k])) for j in range(n - 1) for k in range(j, n - 1)]
    expressions = [r[2] for r in rules]
    for item in functions:
        if item[0] == "squared":
            expressions.append(sp.expand(item[3]))
    symbols: set[sp.Symbol] = set()
    for expr in expressions:
        symbols |= expr.free_symbols
    ordered = sorted(symbols, key=lambda s: s.name)
    renamed: dict[sp.Symbol, sp.Symbol] = {}
    for s in ordered:
        new = s.name.replace("^2", "sq")
        if not NAME.match(new):
            raise ValidationError(f"Kira cannot parse the symbol name {s.name!r}")
        if new in RESERVED or MOMENTUM_NAME.match(new):
            raise ValidationError(f"the symbol name {s.name!r} is reserved by Kira or the export")
        renamed[s] = sp.Symbol(new)
    if len({s.name for s in renamed.values()}) != len(renamed):
        raise ValidationError("two invariants have the same name once made fit for Kira")
    rules = [(j, k, expr.subs(renamed, simultaneous=True)) for j, k, expr in rules]
    expressions = [x.subs(renamed, simultaneous=True) for x in expressions]
    weights = _weights(expressions, [renamed[s] for s in ordered])
    return rules, weights, renamed


def kira_job(
    family: IntegralFamily,
    *,
    name: str = "family",
    top_sectors: Sequence[int] | None = None,
    integrals: Sequence[Sequence[int]] = (),
    r: int | None = None,
    s: int | None = None,
    replace_by_one: str | None = None,
) -> KiraJob:
    """
    The Kira job directory of a family: its functions and kinematics.

    The loop momenta are ``l1, ..., lL`` of the family's routing and all external legs are
    incoming, ``p1, ..., pn``, with ``pn`` eliminated by momentum conservation. The
    scalar-product rules are those of the integral's momentum products. The invariants are
    the free symbols of those and of the masses; a symbol that occurs only in even powers,
    such as a mass, is given mass dimension 1 and the others 2.

    Parameters
    ----------
    family
        The family.
    name
        The name of the family in Kira, a word of letters, digits and underscores.
    top_sectors
        The sector identities N_id to reduce, by default only the sector of every
        propagator.
    integrals
        Integrals n = (n_1, ..., n_N) to reduce; their reductions are written by Kira to
        ``results/<name>/kira_integrals.inc``, for FORM. Kira then selects only the equations
        that suffice for them. Without any, it selects those that suffice for every integral
        of the top sectors within the bounds r and s, and the masters are what remains.
    r, s
        The bounds on the sum of the positive indices and on minus the sum of the negative
        ones. By default r is the larger of P + 1, for P propagators, and the largest
        positive sum among the integrals, and s the largest negative sum among them, but at
        least 1, since a subsector needs numerators of its absent lines. A range that is too
        small overcounts the masters: the double box lists 13 at s = 0 and its 8 at s = 1, and
        the massless two-point kite 3 at s = 0 and its 2 at s = 1, as integrals at the edge of
        the range stay unreduced and Kira lists them. Raise r and s until the list stops
        changing.
    replace_by_one
        An invariant that Kira sets to one; its dependence is then reconstructed back.

    Raises
    ------
    ValidationError
        If a function is not one that Kira writes (-q^2 + m^2 for an integer combination q,
        or +-l_i . p_k); if a symbol name is reserved or cannot be parsed, or the
        kinematics are not homogeneous; or if an argument is malformed.
    """
    if not isinstance(name, str) or not NAME.match(name):
        raise ValidationError(f"the family name must be a word of letters and digits; got {name!r}")
    legs = family.integral.graph.external_legs
    functions = [_classify(f) for f in family.functions]
    count = family._propagator_count
    signs = tuple(item[-1] for item in functions)
    rules, weights, rename = _invariants(family, functions)
    changed = tuple((s.name, new.name) for s, new in rename.items() if s.name != new.name)

    lines = ["integralfamilies:", f'  - name: "{name}"']
    loop_names = ", ".join(f"l{i}" for i in range(1, family.routing.loops + 1))
    lines.append(f"    loop_momenta: [{loop_names}]")
    sectors = [(1 << count) - 1] if top_sectors is None else [int(x) for x in top_sectors]
    for sector in sectors:
        if not 0 < sector < 1 << count:
            raise ValidationError(f"the top sector {sector} is not a sector of {count} propagators")
    lines.append(f"    top_level_sectors: [{', '.join(map(str, sectors))}]")
    lines.append("    propagators:")
    for item in functions:
        if item[0] == "squared":
            _, loop, external, mass, _sign = item
            mass = mass.subs(rename, simultaneous=True)
            mass_text = "0" if mass == 0 else f'"{_text(mass)}"'
            lines.append(f'      - ["{_momentum_text(loop, external)}", {mass_text}]')
        else:
            _, i, k, _sign = item
            lines.append(f'      - {{ bilinear: [ ["l{i + 1}", "p{k + 1}"], 0 ] }}')
    families = "\n".join(lines) + "\n"

    legs_text = ", ".join(f"p{k}" for k in range(1, legs + 1))
    rest = "-".join(f"p{k}" for k in range(1, legs))
    kin = ["kinematics:", f"  incoming_momenta: [{legs_text}]", "  outgoing_momenta: []"]
    if legs:
        kin.append(f"  momentum_conservation: [p{legs}, -{rest}]")
    if weights:
        kin.append("  kinematic_invariants:")
        kin += [f"    - [{sym.name}, {w}]" for sym, w in weights.items()]
    kin.append("  scalarproduct_rules:" if rules else "  scalarproduct_rules: []")
    for j, k, expr in rules:
        kin.append(f"    - [[p{j}, p{k}], {_text(expr)}]")
    if replace_by_one is not None:
        if replace_by_one not in {sym.name for sym in weights}:
            raise ValidationError(f"{replace_by_one!r} is not one of the invariants")
        kin.append(f"  symbol_to_replace_by_one: {replace_by_one}")
    kinematics = "\n".join(kin) + "\n"

    rows = [family._indices(n) for n in integrals]
    r = max([count + 1, *(sum(x for x in n if x > 0) for n in rows)]) if r is None else int(r)
    s = max([1, *(-sum(x for x in n if x < 0) for n in rows)]) if s is None else int(s)
    if r < 0 or s < 0:
        raise ValidationError(f"r and s must be non-negative; got r = {r}, s = {s}")
    bounds = f"{{topologies: [{name}], sectors: [{', '.join(map(str, sectors))}], r: {r}, s: {s}}}"
    job = [
        "jobs:",
        "  - reduce_sectors:",
        "      reduce:",
        f"        - {bounds}",
        "      select_integrals:",
    ]
    if rows:
        job += ["        select_mandatory_list:", f"          - [{name}, integrals]"]
    else:
        job += ["        select_mandatory_recursively:", f"          - {bounds}"]
    job += [
        "      run_symmetries: true",
        "      run_initiate: true",
        "      run_triangular: true",
        "      run_back_substitution: true",
    ]
    if rows:
        job += ["  - kira2form:", "      target:", f"        - [{name}, integrals]"]
        if replace_by_one is not None:
            job.append("      reconstruct_mass: true")
    return KiraJob(
        name=name,
        integralfamilies=families,
        kinematics=kinematics,
        jobs="\n".join(job) + "\n",
        integrals="".join(f"{name}[{','.join(map(str, n))}]\n" for n in rows) if rows else None,
        signs=signs,
        symbols=changed,
    )


def _read(directory: str | Path, *parts: str) -> str:
    path = Path(directory).joinpath(*parts)
    try:
        return path.read_text()
    except OSError as err:
        raise ValidationError(f"cannot read the Kira output {path}: {err.strerror}") from err


def _below(ids: Iterable[int], propagators: int | None) -> Iterable[int]:
    if propagators is None:
        return ids
    return (i for i in ids if i < 1 << propagators)


def _check_name(name: object) -> None:
    """A family name, which becomes a path component: a word that starts with a letter."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValidationError(
            f"the family name must be a word of letters, digits and underscores; got {name!r}"
        )


def read_trivial_sectors(
    directory: str | Path, name: str, *, propagators: int | None = None
) -> frozenset[int]:
    """
    The zero sectors of a family that a Kira run found, as sector identities N_id.

    Reads ``sectormappings/<name>/trivialsector`` under the job directory. Kira counts the
    ISPs among the functions, so it also lists sectors with an ISP in a denominator; with
    ``propagators`` = P only the identities below 2^P are kept.

    Raises
    ------
    ValidationError
        If the file is missing or is not a comma-separated list of integers, or the name
        is not a word that starts with a letter.
    """
    _check_name(name)
    text = _read(directory, "sectormappings", name, "trivialsector").strip()
    try:
        ids = [int(x) for x in text.split(",")] if text else []
    except ValueError as err:
        raise ValidationError(f"{name}: the trivialsector file is not a list of integers") from err
    return frozenset(_below(ids, propagators))


def read_sector_mappings(
    directory: str | Path, name: str, *, propagators: int | None = None
) -> dict[int, int]:
    """
    The sector mappings of a Kira run: each sector it maps to an equivalent one.

    Reads ``sectormappings/<name>/sectorRelations``, whose lines start with the mapped
    sector and hold the sector it is mapped to. A line reads: the sector, 2L columns of loop
    momentum maps, a sign, the target sector, its number of propagators, a zero and two
    braced substitution lists, so the target sits three fields before the first brace and
    does not depend on the loop order L. Integrals of the
    first are expressed by those of the second, which is the one that holds the masters:
    in the double box, sector 28 maps to 42 and the masters are in 42. ``propagators`` keeps
    only the sectors below 2^P, as in :func:`read_trivial_sectors`.

    Raises
    ------
    ValidationError
        If the file is missing or malformed, a sector is mapped to two others, or the name
        is not a word that starts with a letter.
    """
    _check_name(name)
    out: dict[int, int] = {}
    for number, line in enumerate(
        _read(directory, "sectormappings", name, "sectorRelations").splitlines(), 1
    ):
        if not line.strip():
            continue
        fields = line.split()
        try:
            brace = next(i for i, x in enumerate(fields) if x.startswith("{"))
            source, sign, target = int(fields[0]), int(fields[brace - 4]), int(fields[brace - 3])
            if abs(sign) != 1 or brace < 5:
                raise ValueError(line)
        except (StopIteration, IndexError, ValueError) as err:
            raise ValidationError(
                f"{name}: line {number} of sectorRelations is not a sector relation"
            ) from err
        if out.setdefault(source, target) != target:
            raise ValidationError(
                f"{name}: sector {source} is mapped to {out[source]} and {target}"
            )
    keep = set(_below(out, propagators))
    return {s: t for s, t in out.items() if s in keep}


_TARGET = re.compile(r"id\s+(\w+)\(\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\)\s*=(.*?);", re.DOTALL)
_TOKEN = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|(\S))")

#: The largest exponent the reduction reader accepts. Kira writes powers of the invariants and
#: of the dimension, which stay small (at most 4 in the stored tables; a few tens in large
#: reductions); a larger power would only make SymPy expand an enormous number or polynomial.
MAX_EXPONENT = 64
#: The most digits of a number in a reduction table, below Python's default limit of 4300
#: digits for converting text to an integer.
MAX_DIGITS = 4000
#: The deepest nesting of parentheses, num(...), den(...) and unary signs in a coefficient.
#: Kira nests a few levels; the bound keeps the recursive parser well inside Python's stack.
MAX_DEPTH = 100
#: The most digits of an index in an integral name(n1,...,nN).
MAX_INDEX_DIGITS = 6


class _Coefficient:
    """
    A parser for Kira's coefficients that never evaluates the text.

    The grammar is expr = term (("+" | "-") term)*, term = unary (("*" | "/") unary)*,
    unary = ("+" | "-") unary | power, power = atom ("^" integer)?, and atom = integer |
    name | "(" expr ")" | ("num" | "den") "(" expr ")". A name must be one of the given
    symbols; an exponent is a non-negative integer literal of at most :data:`MAX_EXPONENT`; a
    number has at most :data:`MAX_DIGITS` digits and the nesting is at most :data:`MAX_DEPTH`
    deep. Every check is made before SymPy builds anything. The value is built from SymPy's
    constructors.
    """

    def __init__(self, text: str, symbols: dict[str, sp.Symbol], where: str) -> None:
        self.where = where
        self.symbols = symbols
        self.depth = 0
        self.tokens: list[tuple[str, str]] = []
        position = 0
        text = text.rstrip()
        while position < len(text):
            match = _TOKEN.match(text, position)
            if match is None:  # pragma: no cover - the pattern matches any non-space
                break
            number, word, other = match.groups()
            if number is not None:
                if len(number) > MAX_DIGITS:
                    self._fail(f"a number of more than {MAX_DIGITS} digits")
                self.tokens.append(("number", number))
            elif word is not None:
                self.tokens.append(("word", word))
            elif other in "+-*/^()":
                self.tokens.append(("op", other))
            else:
                self._fail(f"the character {other!r}")
            position = match.end()
        self.position = 0

    def _fail(self, what: str) -> NoReturn:
        raise ValidationError(f"{self.where}: cannot read {what} in a coefficient")

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def _take(self, kind: str, value: str | None = None) -> str:
        token = self._peek()
        if token is None or token[0] != kind or (value is not None and token[1] != value):
            self._fail(f"{token[1]!r}" if token else "the end")
        self.position += 1
        return token[1]

    def parse(self) -> sp.Expr:
        if not self.tokens:
            return sp.Integer(1)
        value = self._expr()
        if self._peek() is not None:
            self._fail(f"{self._peek()[1]!r}")  # type: ignore[index]
        return value

    def _expr(self) -> sp.Expr:
        terms = [self._term()]
        while (token := self._peek()) in (("op", "+"), ("op", "-")):
            self.position += 1
            value = self._term()
            terms.append(-value if token == ("op", "-") else value)
        return sp.Add(*terms)

    def _term(self) -> sp.Expr:
        value = self._unary()
        while (token := self._peek()) in (("op", "*"), ("op", "/")):
            self.position += 1
            other = self._unary()
            value = sp.Mul(value, other if token == ("op", "*") else self._inverse(other))
        return value

    def _inverse(self, value: sp.Expr) -> sp.Expr:
        if value == 0:
            self._fail("a division by zero")
        return sp.Pow(value, -1)

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            self._fail(f"a nesting deeper than {MAX_DEPTH}")

    def _unary(self) -> sp.Expr:
        token = self._peek()
        if token in (("op", "+"), ("op", "-")):
            self.position += 1
            self._enter()
            value = self._unary()
            self.depth -= 1
            return -value if token == ("op", "-") else value
        return self._power()

    def _power(self) -> sp.Expr:
        base = self._atom()
        if self._peek() == ("op", "^"):
            self.position += 1
            digits = self._take("number")
            if len(digits) > len(str(MAX_EXPONENT)) or int(digits) > MAX_EXPONENT:
                self._fail(f"an exponent above {MAX_EXPONENT}")
            exponent = int(digits)
            if base == 0 and exponent == 0:
                self._fail("0^0")
            return sp.Pow(base, sp.Integer(exponent))
        return base

    def _atom(self) -> sp.Expr:
        token = self._peek()
        if token is None:
            self._fail("the end")
        kind, value = token
        self.position += 1
        if kind == "number":
            return sp.Integer(int(value))
        if token == ("op", "("):
            self._enter()
            inner = self._expr()
            self._take("op", ")")
            self.depth -= 1
            return inner
        if kind == "word" and value in ("num", "den") and self._peek() == ("op", "("):
            self.position += 1
            self._enter()
            inner = self._expr()
            self._take("op", ")")
            self.depth -= 1
            return inner if value == "num" else self._inverse(inner)
        if kind == "word" and value in self.symbols:
            return self.symbols[value]
        self._fail(f"{value!r}")


def _indices(text: str, where: str) -> tuple[int, ...]:
    """The indices n1,...,nN of an integral, each of at most MAX_INDEX_DIGITS digits."""
    parts = [x.strip() for x in text.split(",")]
    if any(len(x.lstrip("-")) > MAX_INDEX_DIGITS for x in parts):
        raise ValidationError(f"{where}: an index has more than {MAX_INDEX_DIGITS} digits")
    return tuple(int(x) for x in parts)


def read_reductions(
    directory: str | Path, name: str, invariants: Iterable[str]
) -> dict[tuple[int, ...], dict[tuple[int, ...], sp.Expr]]:
    """
    The reductions that a Kira job with a list of integrals wrote, as {n: {m: c_m}}.

    Reads ``results/<name>/kira_integrals.inc``, written by the ``kira2form`` step of a job
    from :func:`kira_job` with ``integrals``. Each block ``id name(n) = + name(m)*(c) ... ;``
    states J^K(n) = sum_m c_m J^K(m) in Kira's sign of the functions (see :class:`KiraJob`).
    Masters are not listed as targets, and a block with no terms is an integral that reduces
    to zero.

    The file is not evaluated: each coefficient is parsed by a small grammar of integers,
    names, ``+ - * /``, ``^`` with a non-negative integer exponent, parentheses, and
    ``num(...)`` and ``den(...)``, and built from SymPy's constructors. The only names allowed
    are ``d``, the dimension, and the invariants, in Kira's names (those of the job's
    ``kinematics.yaml``); each becomes a plain SymPy symbol of that name. Exponents above
    :data:`MAX_EXPONENT`, numbers of more than :data:`MAX_DIGITS` digits, indices of more than
    :data:`MAX_INDEX_DIGITS` digits and nesting deeper than :data:`MAX_DEPTH` are rejected.

    Parameters
    ----------
    directory
        The job directory after the run.
    name
        The name of the family in the job.
    invariants
        Kira's names of the invariants.

    Raises
    ------
    ValidationError
        If the file is missing, a block belongs to another family or has a term that is not
        an integral times a coefficient, an integral is listed twice, or a coefficient has a
        name, a function or a form outside the grammar or the bounds; the message gives the
        line. Also if name is not a word of letters, digits and underscores starting with a
        letter, which keeps the path inside the directory.
    """
    _check_name(name)
    text = _read(directory, "results", name, "kira_integrals.inc")
    symbols = {"d": sp.Symbol("d")}
    for word in invariants:
        if not isinstance(word, str) or not NAME.match(word) or "__" in word:
            raise ValidationError(f"{word!r} is not the name of an invariant")
        symbols[word] = sp.Symbol(word)
    out: dict[tuple[int, ...], dict[tuple[int, ...], sp.Expr]] = {}
    term = re.compile(rf"([+-])\s*{re.escape(name)}\(\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\)")

    def line(position: int) -> str:
        return f"{name}: kira_integrals.inc, line {text.count(chr(10), 0, position) + 1}"

    end = 0
    for block in _TARGET.finditer(text):
        if text[end : block.start()].strip():
            raise ValidationError(f"{line(end)}: text outside an id block")
        end = block.end()
        family, indices, body = block.groups()
        if family != name:
            raise ValidationError(f"{line(block.start())}: an integral of {family}")
        target = _indices(indices, line(block.start()))
        if target in out:
            raise ValidationError(f"{line(block.start())}: {target} is reduced twice")
        offset = block.start(3)
        terms = list(term.finditer(body))
        if body[: terms[0].start() if terms else len(body)].strip():
            raise ValidationError(f"{line(offset)}: a term is not an integral times a coefficient")
        row: dict[tuple[int, ...], sp.Expr] = {}
        for k, match in enumerate(terms):
            stop = terms[k + 1].start() if k + 1 < len(terms) else len(body)
            rest = body[match.end() : stop].strip()
            where = line(offset + match.start())
            if rest and not rest.startswith("*"):
                raise ValidationError(f"{where}: a term is not an integral times a coefficient")
            master = _indices(match.group(2), where)
            value = _Coefficient(rest[1:], symbols, where).parse()
            row[master] = row.get(master, sp.Integer(0)) + (
                -value if match.group(1) == "-" else value
            )
        out[target] = row
    if text[end:].strip():
        raise ValidationError(f"{line(end)}: text outside an id block")
    return out


def read_masters(directory: str | Path, name: str) -> tuple[tuple[int, ...], ...]:
    """
    The master integrals of a Kira run, as index tuples in the order Kira lists them.

    Reads ``results/<name>/masters.final``, or ``masters`` when that is missing. Pass an
    index tuple to :meth:`~feynkit.family.IntegralFamily.sector_id` for its sector.

    Raises
    ------
    ValidationError
        If neither file exists, a line is not ``name[n1,...,nN]  # sector``, or the name is
        not a word that starts with a letter.
    """
    _check_name(name)
    root = Path(directory) / "results" / name
    path = "masters.final" if (root / "masters.final").exists() else "masters"
    out = []
    pattern = re.compile(r"^(\w+)\[(-?\d+(?:,-?\d+)*)\]\s*#\s*\d+\s*$")
    for line in _read(directory, "results", name, path).splitlines():
        if not line.strip():
            continue
        match = pattern.match(line)
        if match is None or match.group(1) != name:
            raise ValidationError(f"{name}: {path} has a line that is not a master: {line!r}")
        out.append(tuple(int(x) for x in match.group(2).split(",")))
    return tuple(out)
