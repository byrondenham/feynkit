# Changelog

## Unreleased

### Breaking changes

- `FeynmanIntegral.gkz` now has one column per monomial of G. Earlier versions
  kept monomials whose coefficients cancel at special kinematics, such as
  on-shell legs or p_1^2 = m_1^2, so the A-matrix, the toric ideal, the symmetry
  pairs and the report's z-table, monomial count, codimension and Schwinger
  column check described a larger configuration than the Newton polytope: for
  the massless box with p_i^2 = 0, 10 columns and 10 toric generators instead of
  6 and 1. Integrals whose coefficients do not cancel, among them every integral
  at generic kinematics and so every integral `fk` builds, are unchanged.
  Database files are repaired when first opened for writing, and toric
  generators that releases up to 0.4.0 store in them afterwards for the larger
  configuration are recomputed rather than read. Those releases read repaired
  rows inconsistently.
- `fk compare` exits with status 3 when none of its checks finds an
  equivalence, including when the ambient dimensions differ; it exited with 0
  whatever the verdict. Status 0 means that some check found a map, not that a
  GKZ identity follows: a `unimodular` or `affine_polytope` map alone gives 0.
  Status 1 still means an error. A script that runs `fk compare` under
  `set -e`, or treats any non-zero status as a failure, must now allow 3, and
  a Python caller of `feynkit.cli.main` now gets `SystemExit(3)`.
- The bare form needs a `|` in its first argument, which every CNickel string
  that fk prints or documents has; a first argument without one is read as a
  command.
  `fk 0:n` and `fk -- 0:n`, which analysed the massive tadpole in 0.4.0, and
  `fk 0:n 00:nn`, which compared two diagrams, now exit with status 2 as usage
  errors. So do `fk e` and `fk abc`, which exited with 1 after reading their
  argument as a CNickel string. A first argument such as `0:n`, a CNickel
  string without a `|`, gets a hint to name the command, as in
  `fk analyse "0:n"`.
- `Graph.cnickel()` minimises over the names of shared masses as well as over
  the vertex labellings. It names them `a`, `b`, `c` in order of first
  appearance and writes a mass that one propagator alone carries as `n`,
  whatever its symbol: `12e|2e|e|:aab` gives `12e|2e|e|:aan`, `:sss` gives
  `:aaa`, `:bbn` gives `:aan` and `:nan` gives `:nnn`. Strings with only `z`
  and `n` do not change. The change reaches `FeynmanIntegral.cnickel`, the
  analysis report, `fk analyse` and `fk compare`. A graph with more than 23
  classes of equal masses, which the letters cannot name, raises
  `NotImplementedError`. Database rows keep the string they were stored with,
  since a store never overwrites the `cnickel` column; lookups go by the
  fingerprint of the Newton polytope and still find them, but a stored string
  can differ from what `cnickel()` now returns for the same graph.
- `Graph.from_cnickel` rejects the mass codes `1` to `9`. The code `1` gave the
  symbol `m_1`, which `n` also gives propagator 1, so two different masses
  could become one. `0` still means massless. `cnickel()` never wrote digits.
- `Graph.from_cnickel` strips only the terminating `|` of the topology. A
  superfluous one, as in `12e|2e|e||`, describes a vertex without propagators
  or legs and raises `ValueError`, where it was ignored. So does any vertex
  without propagators or legs, wherever its entry sits, when there are two or
  more vertices; the message names the vertex. `e||e|` gave a graph with an
  isolated vertex.
- The analysis report computes the symmetries of every Newton polytope, and
  `AnalysisReport.symmetries_omitted` and the type `SymmetriesOmitted` of
  `feynkit.io.report` are gone: a report built with the `symmetries` section
  always carries them. `Polynomials` gains `scaleless` and `Symmetries` gains
  `full_dimensional`, both without defaults, so code that builds either by
  hand must pass them.
- A database file written by 0.4.0 or earlier loses its automorphism results
  in the repair described under Fixed: `lookup` returns `None` for
  `poly_aut_order`, `graph_aut_order`, `coeff_pres_order` and `vertex_orbits`
  of every stored integral until it is stored again with
  `compute_automorphisms=True`, and `find_equivalent` recomputes every
  verdict. Code that reads those fields must allow `None`.
- A failure of Singular in the Landau analysis raises `ComputationError`, where
  it raised `RuntimeError`, so `except RuntimeError` no longer catches it.
- `FaceDiscriminant.principal` and `FaceDiscriminant.discriminant` change on
  eliminated faces when the elimination runs at mu = 1 (see Changed), which
  drops the factor mu and the component at mu = 0. Many faces with two
  generators then have one: the massive bubble's polygon is principal with
  discriminant s, where it gave mu s (s - (m_1 + m_2)^2) (s - (m_1 - m_2)^2).
  The report's lists by face dimension shrink with them. The Landau surfaces
  are unchanged by that change on every graph tried.
- When the elimination ideal of a face has several generators, the Landau
  analysis takes the factors of their greatest common divisor, the
  codimension-one part of their common zeros, where it took every factor of
  every generator, some of which are not components. Each face thus gives the
  codimension-one part of its locus, as the face computations of the principal
  Landau determinant database of Fevola, Mizera and Telen do. The Landau
  surfaces lose the other factors: m_1 - m_2, m_1 + m_2 and a quartic for
  `11e|2|e|:nnz`. With faces of up to 30 points eliminated, the database's
  massive kite now gives exactly the ten components the database computed
  from faces, where it gave fourteen factors; at the default `max_face_points`
  it is unchanged. The result is the principal Landau determinant, which at
  special kinematics can leave out a component that the one-loop closed form
  keeps, such as p_2^2 - p_3^2 for the massive triangle `12e|2e|e|:nnn` at
  p_1^2 = 0; such components are now reported as limit surfaces (see Added).
  The discriminants of faces with several generators shrink, and the report's
  lists by face dimension with them. Where they shrink, the primes
  `count_torus_points` excludes, and so those it fits and verifies at, can
  change: `11e|2|e|:nnz` no longer excludes 23. On the graphs tried, the
  candidate did not change.
- `landau_analysis` and `landau_analysis_from_polynomial` give Singular at
  most `timeout` seconds for each face by default, `DEFAULT_FACE_TIMEOUT` of
  `feynkit.landau`, 60 s, where they set no limit, and skip a face that runs
  past it, listing it in `skipped_faces`, where they raised
  `ComputationError`. `timeout=None` sets no limit, and a failure of Singular
  still raises. No face of the graphs the tests and the report exercise at the
  default `max_face_points` has taken more than about 8 s. Faces past the
  time limit are skipped: the generic massive parachute `12ee|22e|e|:nnnn`
  skips a face of 14 points, which Singular had not eliminated after 400 s,
  and its analysis takes about a minute where it did not finish. Their default
  `max_face_points` is 14, where it was 12, which covers every one-loop box: a
  box with three or four massive propagators, whose polytope has 13 or 14
  points, now gets its own factor, and `12e|3e|3e|e|:nnnn` takes about 6 s
  where it took 2 s. `count_torus_points`, `FeynmanIntegral.torus_count`,
  `to_latex` and `to_text`, `AnalysisReport.from_integral` and `fk analyse`
  run their Landau analysis at the new default. The massless pentagon's
  polytope, of 15 points, is still skipped: Singular had not eliminated it
  after 20 minutes.
- `Conventions` of `feynkit.io.report` gains `kinematic_axes` and
  `kinematic_class`, without defaults, so code that builds it by hand must pass
  them. `AnalysisReport.summary()` gains the row `Kinematic class` after
  `External legs`, which moves every later row down by one, and the JSON
  summary of `fk analyse --json` gains the key `kinematic_class`.
  `FeynkitDatabase.summary()` gains a column `classes` before `label`.
- `AnalysisReport.summary()` gains the rows `Lattice points`,
  `Interior lattice points`, `Gorenstein index` and `Normal configuration`
  after `Normalised volume` and the candidate master count, which moves every
  later row down by four, and the JSON summary of `fk analyse --json` gains
  the keys `lattice_points`, `interior_lattice_points`, `gorenstein_index`
  (null when the polytope is not Gorenstein) and `normal_configuration`.
- `landau_analysis` and `landau_analysis_from_polynomial` attempt every face,
  smallest first, by number of points and then by dimension, and list the
  faces in the polytope's order as before. `max_face_points` is None by
  default, no limit, where it was 14; without Singular it is still 14, since
  SymPy's elimination cannot be stopped. A face of up to 14 points,
  `LARGE_FACE_POINTS`, still gets `timeout`, 60 s by default; a larger one
  gets the new `large_face_timeout`, a probe of 5 s by default,
  `DEFAULT_LARGE_FACE_TIMEOUT`. The number of points is a poor measure of the
  cost: on the graphs measured, the large faces that gave a component took
  under a second, and those that took longer gave nothing new. A face past
  its limit is listed in `skipped_faces` and in the new `timed_out_faces`.
  The new `total_timeout`, None by default, limits the faces of more than 14
  points together; the large faces left when it runs out, the one it cut
  short included, are listed in `skipped_faces` and in the new
  `unattempted_faces`. Faces of up to 14 points do not count against it and
  are treated exactly as before. A parent family gets the same limits and a
  total of its own. Results gain the factors of faces above
  14 points: the generic massive parachute `12ee|22e|e|:nnnn` gains
  lambda(p_3^2, p_4^2, s_12) from its polytope, of 19 points, the component
  lambda(M_3, M_4, s) of par in the principal Landau determinant database of
  Fevola, Mizera and Telen; the massive dunce's cap `12e|22e|e|:nnnn` gains
  lambda(p_1^2, p_2^2, p_3^2), the component of its leading Landau variety
  that Eq. 6.6 of Klausen (arXiv:2109.07584) parametrises; and the database's
  Hj-npl-dbox gains M_2 - s, which completes its components computed from
  faces; on one machine its analysis took about 100 s where it took 40 s. The
  massless
  pentagon and hexagon still miss 1 and 8 factors of the one-loop closed
  form, since their faces of 15 and 21 points run past the probe. Other
  analyses take 5 s more for each large face that does not finish.
  `count_torus_points` and the degeneracy section's point, when they are not
  given an analysis, run theirs at the new defaults;
  `FeynmanIntegral.torus_count` still passes `max_face_points=14`.
- The report's Landau analysis has no face limit by default and a time budget
  of 60 s for its faces of more than 14 points, `LANDAU_BUDGET` of
  `feynkit.io.report`, which `AnalysisReport.from_integral` takes as
  `landau_budget`; faces of up to 14 points are treated exactly as before,
  whatever the budget. `to_latex`, `to_text` and
  `AnalysisReport.from_integral` default `max_face_points` to None, where it
  was 14. The section names the faces left when the budget runs out, counted
  by size, and states both time limits when faces run past them; with
  `limits`, the parent family's analysis has a budget of its own. On one
  machine, the Landau section took about 9 s for the massless pentagon where
  it took 4 s, 65 s for the massless hexagon where it took 24 s, 19 s for the
  massive kite `12e|23|3|e|:nnnnn` where it took 7 s, and 146 s for the
  massless double box `15e|24|3e|4e|5|e|:zzzzzzz` where it took 101 s.

### Added

- `feynkit.escaping_points.escaping_critical_points`, which finds the critical points of
  $\sum_e \nu_e \log u_e - (D/2) \log G$ that leave the complement of $\{G = 0\}$ in the torus as
  one parameter of $G$ approaches a special value along a line, and returns, for each group of
  escaping branches with the same rates, the valuations of the coordinates, of $G$ and of the
  determinant of the Hessian (in logarithmic coordinates, or affine ones on request), the
  ramification and leading coefficients, with the counts of `critical_point_count` at a generic
  point of the line and at the special point. msolve gives the critical points exactly as a
  rational univariate representation at three small values of the parameter, python-flint
  isolates them in ball arithmetic, and the valuations are the slopes of the logarithms, accepted
  only within a tolerance that allows for ramified branches and checked at a second draw of the
  exponents; the number of escaping branches must equal the drop of the count. It needs msolve
  and python-flint. Checked on the bubble at its threshold and with equal masses at $s = 0$, and
  on the sunrise at its threshold, pseudo-thresholds and $s = 0$. See the design note
  `docs/design/2026-12-03-escaping-critical-points.md` and the guide section "Escaping critical
  points".
- `feynkit.deq`, the local analysis of a linear system $Y' = M(t)\,Y$ with $M$ a square matrix of
  rational functions over $\mathbb{Q}$. `singular_places` lists the poles of $M$ (irreducible
  polynomials and infinity); `local_exponents` decides whether a place is a regular singularity
  and returns the local exponents there with multiplicities, and `local_analysis` does both at
  every pole. The reduction to a simple pole follows Lee (arXiv:1411.0911, Sec. 3) with Moser's
  criterion, in exact arithmetic over $\mathbb{Q}$ or over the residue field of a place of higher
  degree. An irregular place comes with its least Poincaré rank; a characteristic polynomial that
  does not split is returned as irreducible factors. Exponents are exact for a matrix that already
  has a simple pole and are otherwise defined modulo the integers, which is what a change of basis
  preserves. `fit_affine_exponents` fits exponents affine in one parameter from several rational
  values and checks the fit at a further value. See the design note
  `docs/design/2026-12-01-linear-systems.md` and the guide section "Local analysis of linear
  systems".
- `feynkit.family_deq`, the differential equations of an integral family from IBP reductions.
  `derivative` writes the derivative of a family integral in a squared mass or an invariant of
  the external momenta as a combination of integrals of the family, through
  $p_j \cdot \partial/\partial p_k$ and the inverse Gram matrix (Argeri and Mastrolia,
  arXiv:0707.4037, Sec. 4.1). `system_integrals` lists what a Kira job must reduce for a set of
  masters, `kira_reductions` reads the reductions into the family's signs and symbols,
  `connection_matrix` gives the matrix of the masters in one invariant, and `line_system` the
  matrix along a line $z_0 + t\,v$ with rational $z_0$, $v$ and dimension, in the form
  `feynkit.deq` takes. Checked against Remiddi's equation for the bubble with two masses
  (arXiv:hep-th/9711188, Eqs. (20)-(21)), Weinzierl's systems for the equal-mass bubble and
  sunrise (Feynman Integrals, Eqs. (6.66) and (6.87)) and Laporta and Remiddi's second-order
  equation for the sunrise (arXiv:hep-ph/0406160, Eq. (2.9)). See the design note
  `docs/design/2026-12-01-family-systems.md` and the guide section "Differential equations of a
  family".
- `feynkit.exporters.read_reductions` reads the table `kira_integrals.inc` that a Kira job with
  a list of integrals writes. It parses the coefficients with a small grammar and does not
  evaluate the file; the only names it accepts are the dimension and the given invariants.
  Exponents above 64, numbers of more than 4000 digits and nesting deeper than 100 are rejected.
- `feynkit.monodromy`, exact arithmetic on monodromy tuples. `RootOfUnityField` maps the roots
  of unity $e^{\pi ix}$, $x$ rational, into a prime field $\mathbb{F}_p$ with
  $p \equiv 1 \bmod 2d$. `MonodromyTuple` checks product relations and commutations and computes
  Jordan types, centraliser dimensions, the index of rigidity, the dimension of the algebra
  generated (so irreducibility, which an algebra of dimension $n^2$ modulo $p$ proves in
  characteristic zero), invariant pairings between two tuples, and restrictions to and quotients
  by invariant subspaces. `at_primes` repeats a computation at several primes and compares the
  values. python-flint is used when installed; without it tuples of size above 8 are undecided.
  `lauricella_fc_monodromy` returns the circuit matrices of Lauricella's $F_C$ in $m$ variables
  in Goto's two bases (arXiv:1403.1654, Cor. 5.5, 5.9 and 6.3) and in that of Goto and Koike
  (arXiv:1807.10890, Prop. 2.5), with the printed intersection matrices. See the design note
  `docs/design/2026-11-30-monodromy-tuples.md` and the guide section "Monodromy tuples".
- `feynkit.lauricella`: Lauricella's $F_C$ and the banana integral, each evaluated in two independent
  ways. `lauricella_fc(a, b, c, x)` sums the series in its region $\sum_k \sqrt{|x_k|} < 1$ by
  convolving the one-variable sequences, and returns the value, the degree used and an error estimate;
  it raises `ValidationError` outside the region or for a $c_k$ that is a non-positive integer.
  `banana_series(nu, masses, p, s)` evaluates the $L$-loop banana integral at Euclidean $p$ and
  $s = D/2$ as the sum of $2^N - 1$ $F_C$ terms (Brunello et al., arXiv:2611.27546, Thm 5.2, Eq. (5.9);
  earlier Bönisch et al., arXiv:2108.05310, Eq. (5.18), and Kalmykov and Kniehl, arXiv:1612.06637,
  Eq. (2.9)), valid for $\sum m_k < p$, and `banana_bessel` as the
  one-dimensional Bessel integral of position space. `banana_terms` returns the terms, with their
  subset, coefficient, exponents and $F_C$ parameters. `lauricella_fc` raises its working precision when the terms cancel. The checks are floating point at stated digits,
  not proofs. See `docs/design/2026-11-30-lauricella-fc.md`.
- `feynkit.bank`, a bank of integral families with the numbers published for them, for checking
  feynkit against the literature. A family is a TOML file under `feynkit/bank/data/`, a `graph`, a
  `polynomial` or a `reference`, with exact points and published data; `sources.toml` lists the
  papers. Each datum gives its paper, the section, equation or table and the page, and whether the
  number was read from the text or an image of the page; a number quoted by one paper from another is
  `cite-only`, cannot be `published` and needs a second datum read from the text or an image, or a
  `gap` note. The datum also records the convention of the count: its
  scope, whether tadpole products are left out and whether symmetries were used. `load`,
  `list_families`, `BankFamily.integral` and `BankFamily.polynomial_at` give the family and its
  polynomial at a point. The first families are the two-loop sunrise with generic and equal masses
  (Kalmykov and Kniehl, Remiddi and Tancredi), with massless lines, and on shell at the point J011;
  the kite with three massive lines; the planar massless double box (Henn, with the pair of
  Table 1 of Fevola, Mizera and Telen); and the two-site and three-site chains of cosmology as
  hyperplane arrangements (Fevola, Pimentel, Sattelberger and Westerdijk; Arkani-Hamed, Baumann,
  Hillman, Joyce, Lee and Pimentel), where the 25 and the 16 of the three-site chain are two
  different quantities (the 16 is typed `system_size`, an upper bound on the rank of the
  wavefunction's system), and the 23 printed singular factors of the three-site chain are
  tested for equality with the factors of the maximal minors of M_G. The tests are in `tests/test_bank_*.py`: the schema and the cheap counts run
  by default, the rest are marked `slow`, and the new marker `bank_open` is for data that is open or
  disputed, whose tests report, never fail on a mismatch and fail on a solver crash. `tomli` is now a dependency under
  Python 3.10. See "The benchmark bank" in the guide.

- Four more families in `feynkit.bank`: the planar double box of massive Bhabha scattering (Henn and
  Smirnov), the planar penta-box (Gehrmann, Henn and Lo Presti), sector 350 of the four-loop g-2
  family, a polynomial with a non-isolated critical locus (Lee and Pomeransky), and the soft one-loop
  box of post-Minkowskian scattering (Parra-Martinez, Ruf and Zeng). A polynomial family may have no
  parameters. The test adapter converts a count of scope `sector` to the top sector by inclusion and
  exclusion over the subsectors, and the Newton volume it compares with is taken in Z^N. For
  sector 350 the converted count is written to a report beside the published numbers, and the strata
  code is undecided on the 3-dimensional first piece of the singular locus, so that test skips with
  its reason when a solver ran past its limit and fails on any other solver failure. The soft box
  shows that `family.py` takes linear propagators as functions with no
  quadratic part, with the constraints u_i . q = 0 entered as products of a carrier graph.

- `stratum_sum(fi, point)` and `stratum_sum_from_polynomial(g, variables, point)` in
  `feynkit.strata` compute the drop of a polynomial G below its volume as a sum over strata. For G
  with a full-dimensional Newton polytope P, they take a polynomial H with random coefficients on the
  lattice points of P and sum mu^T times chi(S minus V(H)) over the strata S of `singular_strata`,
  for every face including the top one, then compare the sum with the normalised volume less the
  number of critical points, counted at two seeds that must agree. This is the toric, torus-cut
  form of Prop. 7 of Parusinski and Pragacz (J. Algebraic Geom. 4 (1995) 337-351), equivalently
  Cor. 0.2 of Schuermann (arXiv:math/0202175) or Thm 2 of Gusein-Zade, Luengo and Melle-Hernandez
  (Proc. Steklov Inst. Math. 225 (1999) 156-164). The result is a `StratumSum` with `volume`,
  `master_count`, `drop`, `strata` (each with its `euler`), `total`, `agrees`, `transverse`, `primes`,
  `seed`, `complete` and `reason`. `agrees` is None, never True, when a piece of the strata is
  undecided or `complete` is False, since the sum may then be missing a locus where mu^T jumps, when an
  Euler characteristic is undecided, and when H is not transverse to a piece. The Euler characteristic
  of a piece is a count of critical points modulo the two largest primes below 2^29 that divide no
  coefficient, so it is a cross-check, not a certificate; `backend="msolve"` counts with msolve.
  When the exponents span a sublattice of index k in Z^N, the sum is taken in that lattice and
  multiplied by k. The massless box on shell gives 0 = 3 - 3, the vacuum sunrise with one massive
  line 2 = 3 - 1, and the sunsets of Klausen (JHEP 04 (2020) 121, Table 1) with one, two and three
  massive lines the drops 1, 2 and 3. `Stratum.euler`, which `singular_strata` leaves None, is
  filled in for the pieces that count. See "Strata and the stratum sum" in the guide.

- The strata that the sum rests on, `feynkit.toric`, `feynkit.milnor` and `feynkit.strata`.
  `singular_strata(fi, point)` and `singular_strata_from_polynomial` cut the singular locus of the
  polynomial of every face of the Newton polytope, in the orbit of the face, into locally closed
  pieces on which the torus-cut Milnor number mu^T is constant, with its value on each, and say in
  `complete` whether a sufficient criterion for the pieces to be all of them holds. A face whose normal
  cone is simplicial but not smooth is computed in the chart of the finite quotient: the polynomial
  is lifted to a smooth chart that covers the toric chart with m sheets, m the multiplicity of the
  cone, and the torus-cut Milnor number of the lift is divided by m (Dimca, Sheaves in Topology,
  Springer 2004, Prop. 4.2.11, p. 109); `Stratum.method` is `"quotient chart"` and `complete` can be
  True there. A face whose cone is not simplicial is computed through a smooth subdivision of the
  cone, with the jumps of the Euler characteristic of the fibres of the subdivision located by the
  singular, ramified and escaping points of the fibres and by the critical points of a random
  master function on them (Huh, Compos. Math. 149 (2013) 1245-1266, Thm 1; Telen and
  Wiesmann, arXiv:2407.18176, p. 19), and `complete` can be True there too, under the same
  condition on the polar varieties, which is now also checked in the corner charts and the charts
  of the orbits of the subdivision. `feynkit.toric` gives the normal cones, orbit charts, the
  chart of the finite quotient (`quotient_chart`) and smooth subdivisions, `feynkit.milnor` the Le numbers and the reduced
  Euler characteristic of the Milnor fibre of a hypersurface germ, and the torus-cut Milnor number at
  a point, and `torus_euler_characteristic` the Euler characteristic of a subvariety of the torus
  with a hypersurface removed.

- The Kira export, `feynkit.exporters`. `kira_job(family, name, top_sectors, integrals, r, s,
  replace_by_one)` returns a `KiraJob` holding the text of `jobs.yaml`, `config/integralfamilies.yaml`,
  `config/kinematics.yaml` and a list of integrals, and `KiraJob.write(directory)` writes them
  without overwriting. Kira's propagator is 1/(q^2 - m^2), so each function is exported as
  s D with s = -1 for -q^2 + m^2 and for -l_i . p_k, and s = +1 for l_i . p_k (Kira's
  `bilinear`); `KiraJob.signs` holds s, and `KiraJob.symbols` the invariants renamed to fit Kira
  (`p1^2` becomes `p1sq`). A function Kira cannot express, a reserved or unparsable invariant
  name and kinematics that are not homogeneous of mass dimension 2 raise `ValidationError`.
  `read_trivial_sectors`, `read_sector_mappings` and `read_masters` read what a Kira 3.1 run
  writes into sector identities and index tuples, for any number of loops. Without integrals the
  seed range has s of at least 1, since s = 0 overcounts the masters; a
  vacuum family is exported without momentum conservation. Running Kira needs Fermat. The package
  exports the new names.

- `critical_point_count` takes `backend="msolve"`, which solves the same system with msolve
  (0.10.1 or later, optional) at the two largest primes below 2^30 that avoid its denominators.
  `fixed_point_euler_characteristic`, `sector_hierarchy` and `FeynmanIntegral.sectors` pass
  `backend` on. The default stays `"singular"`.
- The sector hierarchy, `feynkit.sectors`. `sector_hierarchy(fi)` reads every one of the 2^N
  sectors of an integral off the support of G, numbered by Weinzierl's N_id, as cut by a cycle,
  scaleless by Lee's criterion (arXiv:1310.1145) or non-zero, with the face of the Newton
  polytope it spans. Each sector gets the count for generic coefficients from the volume of that
  face and, with `counts="critical"` or `"torus"`, the number of master integrals with its
  subsectors and alone at one rational kinematic point (Bitoun, Bogner, Klausen and Panzer,
  arXiv:1712.09215), the second signed and flagged where it is negative. A point that is not given
  is drawn from [1, 2^20], and the top sector's count is checked at a second point. The non-zero
  sectors are grouped into orbits by the bijections of propagators that map the terms of one
  sector polynomial onto those of another with equal coefficients (`parameter_permutations`,
  `stabiliser`, `SectorHierarchy.maps`), each with its stabiliser and, with a count at a point,
  the Euler characteristics of its fixed sets (`fixed_point_euler_characteristic`) and the count
  with symmetries in the absolute and the signed form of Duhr, Maggio, Semper and Stawinski
  (arXiv:2604.08332), with a flag where they differ. The optional `sectors` report section lists
  the non-zero sectors beside the resonance of their faces, `fk analyse --sectors` prints it and
  `--sectors-counts` asks for counts at a point. The package exports the new names.

- Integral families, `feynkit.family`. `IntegralFamily.from_integral(fi, isps="auto",
  chords=None)` routes the momenta through a spanning tree in edge-index order
  (`momentum_routing`, `MomentumRouting`), takes the propagators -q^2 + m^2 by edge index and
  completes them with irreducible numerators, given as `FamilyFunction.squared` and
  `FamilyFunction.product` or chosen greedily from -(l_i + p_k)^2 and -(l_i - l_j)^2, into a
  complete basis of L(L + 1)/2 + L E functions. It raises on an incomplete basis, a repeated
  function or propagators in series. `polynomials()` gives U, F and G of the family from the
  quadratic form (Lee, arXiv:1310.1145, Eqs. 8-9); at z = 0 they equal `fi.symanzik` exactly, so
  the graph's Newton polytope is the face of `newton_polytope()` with no ISP exponent.
  `numerator_layer(h)` gives the terms of G of total ISP degree h, `beta(n, d0)` the parameter
  (-D/2, -n) as beta0 + eps beta1, and `sector`, `sector_id` and `corner` number sectors by
  Weinzierl's N_id, the first propagator the least significant bit. A family belongs to one
  graph: an ISP with a positive index raises. The package exports the new names.

- Hasse diagrams of the face lattice. `DecoratedConfiguration.covers` and `lower_covers` give the
  faces one dimension up and down. `feynkit.visualisation.hasse` draws a view of the lattice as
  TikZ, with each face coloured by its resonance, ringed when degenerate and labelled by its
  identification: `hasse_tikz`, `hasse_document` and `save_hasse_tikz`, with views of every face,
  the faces up to a codimension, the faces above or below one face, and the faces a filter selects.
  A view over 200 faces raises with its size. `infrared_facets` and `soft_collinear_cones` find
  the collinear facets of a massless box and the faces where two of them meet. `fk analyse --hasse
  FILE` writes the diagram, and the optional `hasse` report section puts it in the LaTeX report.
  The levels of a face's flag record whether F vanishes on their minor. The LaTeX report loads
  `graphicx`.

- `fk analyze` is an alias of `fk analyse`.
- An optional extra `backends`, `pip install "feynkit[backends]"`, installs
  PyNormaliz (Linux and macOS) and python-flint, which the development
  dependencies now include. PyNormaliz decides IDP and gives the Ehrhart
  polynomial of large Newton polytopes and offers facet candidates to
  `polytope_data(backend="normaliz")`; python-flint is the `flint` backend of
  the torus point counts, an independent cross-check. Installing python-flint
  also makes SymPy use FLINT integers throughout, unless
  `SYMPY_GROUND_TYPES=python` is set; continuous integration runs one job each
  way. The tests of both backends, which skipped before, now run.
- `feynkit.generate`, with `generate_graphs` (also exported from `feynkit`) and
  `mass_colourings`. `generate_graphs` yields the connected, bridgeless graphs
  with given loops, legs and propagators in which every vertex has degree at
  least 3, counting a self-loop twice and a leg once, as canonical CNickel
  strings: each graph once, with every mass colouring up to its automorphisms.
  Colourings are massless or with a mass of their own (`"zn"`, the default),
  massless only (`"z"`) or with equal masses as well (`"shared"`). Options allow
  self-loops, several legs at a vertex and only one-vertex-irreducible graphs.
  One loop with 2 to 6 legs gives 34 graphs, two loops with 2 to 4 legs 675.
  The counts are checked against an independent enumeration, closed forms and
  OEIS A000029.
- `generate_graphs` checks its arguments when it is called, not at the first
  string: loops, legs or propagators that are not integers or are out of
  range, a `max_legs_per_vertex` other than a positive integer or None, an
  unknown alphabet or a block of more than 10 vertices raise `ValidationError`.
- `nickel_index` and `cnickel()` accept graphs with 10 vertices, the most that
  one-digit labels allow; the limit was 9.
- Property-based tests over relabellings of the generated graphs, with
  `hypothesis` as a development dependency. `HYPOTHESIS_PROFILE=feynkit-dev`
  runs a larger random search than the default, derandomised profile. Running
  the tests needs the development dependencies (`uv sync`), since
  `tests/conftest.py` imports `hypothesis`.
- `FeynmanIntegral.is_scaleless`: whether G satisfies Lee's criterion of a
  zero sector (R. N. Lee, arXiv:1310.1145, section 3), that is whether the
  origin lies outside the affine hull of the Newton polytope. Dimensional
  regularisation sets such an integral to zero. The Newton polytope of an
  integral that satisfies the criterion is not full-dimensional, but the
  converse fails: `1ee|1|:zn`, whose massless line carries no momentum, does
  not satisfy it. The criterion is sufficient, not necessary, so a false flag
  says only that the criterion does not apply.
- The report's summary, `fk analyse -n` and `fk analyse --json` say whether
  the integral is scaleless (`Scaleless`, and `scaleless` as a JSON boolean).
  Below full dimension the Newton polytope section also says whether it is and
  what follows for the integral.
- `landau_analysis` and `landau_analysis_from_polynomial` take `timeout`, the
  most seconds Singular may spend eliminating one face; None, the default, sets
  no limit. Any other value that is not a number of seconds greater than 0 and
  at most 2,000,000 raises `ValidationError`.
- `one_loop_bridge_poles(integral)` returns the factors of the poles
  m_b^2 = q_b^2 of the bridges of a one-loop graph, the internal edges on no
  cycle, q_b being the momentum through bridge b. The report's `Landau` gains
  the field `bridge_poles`, last and empty by default, and its Landau section
  lists them after the closed form's first-type and second-type factors.
- Kinematic classes. `FeynmanIntegral.kinematic_axes` gives the internal axis
  (`zero`, `equal`, `generic` or `other`, from the masses m_e) and the external
  axis (`off_shell`, `on_shell`, `equal` or `other`, from the momentum products
  and any kinematic constraints), and `kinematic_class` the class they name:
  `generic`, `massless_off_shell`, `massless_on_shell`, `equal_masses` or
  `other`. The four named classes are the kinematics of the entries
  `generic_generic`, `zero_generic`, `zero_zero` and `equal_generic` of the
  principal Landau determinant database of Fevola, Mizera and Telen. Both are
  derived from the integral as it stands and never raise.
  `with_kinematics(name)` and the `kinematics` keyword of `from_cnickel` and
  `from_nickel` impose a class by substitution: `massless_on_shell` sets every
  p_i^2 to 0, and `equal_masses` gives every propagator the mass m_a of the
  code `a`. `feynkit.kinematics` has the functions `kinematic_axes`,
  `kinematic_class` and `impose_kinematics` and the constants
  `KINEMATIC_CLASSES`, `IMPOSABLE_CLASSES` and `CLASS_OF_AXES`; `feynkit`
  exports the three functions and `KINEMATIC_CLASSES`.
- The database records, for each polytope, the CNickel string and kinematic
  axes of every graph stored with it, in a new table `kinematic_classes`, so
  that kinematics sharing a Newton polytope, such as the generic and the
  equal-mass massive box, are both recorded. `IntegralRecord.kinematics` holds
  them as `feynkit.database.StoredKinematics`, `all_integrals` takes
  `kinematic_class`, `internal_axis` and `external_axis`, and `summary()` gains
  a column `classes`. A file is given the table when first opened for writing;
  its stored polytopes have no class until stored again. Releases up to 0.4.0
  still read and write such a file, and record no class.
- The analysis report names the kinematic class in its conventions and in its
  summary (`Kinematic class`, and `kinematic_class` in the JSON of
  `fk analyse --json`). `Conventions` gains `kinematic_axes` and
  `kinematic_class`.
- `fk analyse --kinematics CLASS` imposes `generic`, `massless_off_shell`,
  `massless_on_shell` or `equal_masses` before the analysis; a class the
  integral cannot take exits with status 1. The header prints the kinematic
  class.
- `fk analyse --set SYMBOL=VALUE`, repeatable, sets a kinematic symbol to 0, a
  rational number, another symbol or a linear combination of them, read
  exactly, after `--kinematics`; `--set 'p4^2=0'` gives the three-mass box.
  Unknown symbols and values that are not linear exit with status 1. The
  header, the reports and the JSON (`substitutions`) state the substitutions.
  `render_latex` and `render_text` take a `substitutions` argument for this.
- The test-suite checks the normalised volume of the Newton polytope of G
  against a second computation, from the volumes of the Newton polytopes of U
  and F, which span the two hyperplanes of a Cayley polytope. The
  mathematics reference gives the argument.
- `feynkit.lattice_invariants` computes the lattice invariants of a lattice
  polytope exactly, in integers and fractions: `lattice_points` and
  `count_lattice_points` list and count the lattice points of kP and of its
  interior, `ehrhart_polynomial` and `h_star_vector` give the Ehrhart
  polynomial and the h*-vector, `gorenstein_index` and `polar_dual` the
  Gorenstein index and the dual of a reflexive polytope, `lattice_width` the
  width with a direction that attains it, and `is_idp` the integer
  decomposition property. `lattice_invariants` gathers them in a
  `LatticeInvariants`, which also says whether the monoid NA of the
  configuration is normal: whether the points are all the lattice points of P
  and P has IDP. Each function measures P in the lattice its points generate,
  that of the normalised volume, or with `lattice="ambient"` in
  aff(P) cap Z^n; `invariant_chart` gives the chart that widths and duals
  refer to. The lattice points come from the projections of P with certified
  facets, the Ehrhart polynomial from the dilates up to d/2 by reciprocity,
  and IDP from the dilates up to (d - 1)P (Bruns, Gubeladze and Trung 1997).
  The tests check them against brute force, and against Normaliz and Sage at
  test time, when installed, on the Newton polytopes of generated graphs.
- `is_idp` and `lattice_invariants` take `backend`: `"python"`, `"normaliz"`,
  through PyNormaliz, or `"auto"`, the default, which uses PyNormaliz when it
  is installed and Python otherwise or when it fails. In Python the
  invariants of the kite `12e|23|3|e|:nnnnn` take 0.16 s together, those of
  the massless pentagon 0.04 s and of the massless hexagon 0.15 s; for the
  three-loop `123|24|e|45|5|e|:znzzzzzz`, of dimension 8, the IDP check takes
  minutes in Python and 0.05 s in Normaliz.
- `lattice_invariants` takes `budget`, the most steps of pure-Python work for
  the Ehrhart polynomial and the IDP check, and `timeout`, the most seconds
  each run of Normaliz may take, in a child process that is ended when the
  time is up; `is_idp` takes `timeout`. Over budget,
  Normaliz supplies the Ehrhart polynomial, from its Hilbert series checked
  against the volume and the lattice points of P, and IDP; without it
  `ehrhart`, `h_star`, `idp` and `normal` are None, though `normal` is False
  whenever the support misses a lattice point. With `backend="auto"` a
  failure of Normaliz falls back to Python only within the budget. Without a
  budget, the default, everything is computed.
- `FeynmanIntegral.lattice_invariants(lattice="support", backend="auto",
  budget=None, timeout=None)`, cached for each choice of the arguments.
  When NA is normal, C[NA] is Cohen-Macaulay (Hochster 1972), and for a
  full-dimensional Newton polytope there are then no rank jumps: the
  holonomic rank is the normalised volume for every beta (Matusevich, Miller
  and Walther 2005). A monoid that is not normal can still be Cohen-Macaulay.
- The report's Newton polytope section and `fk analyse -n` give the lattice
  points, the h*-vector, the lattice width, the Gorenstein index and whether
  NA is normal, with the Cohen-Macaulay certificate when it is. They compute
  the invariants once, within `LATTICE_BUDGET`, 2 * 10^7 steps or about five
  seconds of pure Python, and `NORMALIZ_TIMEOUT`, 60 s, both in
  `feynkit.io.report`, and say what they leave uncomputed. `Polytope` of
  `feynkit.io.report` gains the field `invariants`, last and None by default.
  The report cites Beck and Robins, Bruns, Gubeladze and Trung, Hochster and
  Batyrev, which the mathematics reference and the guide list too.
- Limit surfaces, on request. For a Feynman integral whose momentum products
  are not the generic ones, `landau_analysis(limits=True)` also analyses the
  parent family, the same
  graph and masses with generic external kinematics, restricts its surfaces,
  and tests each irreducible factor that does not vanish and is not among
  `landau_surfaces` for a drop of the Euler characteristic:
  `critical_point_count` counts critical points at a random rational point
  of the family and at two random rational points of the factor. The drop is
  evidence, not proof. `LandauAnalysis` gains `limit_surfaces`, the factors
  whose counts dropped, `limit_candidates`, the others with the reason, and
  `parent`, the parent's analysis; `LimitSurface` holds each factor with its
  parent surfaces, points and counts. With p_1^2 = 0 the massive triangle
  `12e|2e|e|:nnn` has the limit surface p_2^2 - p_3^2, where |chi| drops
  from 6 to 5. On the 121 bubbles, triangles and boxes with massless legs
  checked, the Landau surfaces and the limit surfaces together give the
  one-loop closed form. `landau_analysis` takes `limits`, `confirm`,
  `confirm_timeout` and `seed`; `landau_analysis_from_polynomial` has a
  parent only when given one, as `parent` and `restriction`. The report's
  Landau section lists the limit surfaces apart from the Landau surfaces,
  labelled as confirmed by a drop of the count at random points, with the
  counts, and the candidates with their reasons; `AnalysisReport.summary()`
  gains the rows `Limit surfaces` and `Limit candidates` after
  `Landau surfaces`, and `fk analyse --json` the keys `limit_surfaces` and
  `limit_candidates`, when they were asked for and the kinematics specialise
  the generic ones. The
  point counts leave the parent out. The parent is analysed with the same
  `max_face_points` and `timeout`, and when it skips faces the limit surfaces
  may be incomplete: the report says so, and its summary has the row
  `Parent skipped faces` after `Limit candidates`, `parent_skipped_faces` in
  `fk analyse --json`. The report's sentence on skipped faces names those
  that ran past the time limit. Its analysis is kept for the next integral of the same
  family. Kinematics that are the generic ones in renamed invariants have no
  parent. They are off by default, since at one loop the closed form of
  `one_loop_landau_surfaces`, which the report prints, already gives them, and
  beyond one loop the analysis of the parent family roughly triples the cost:
  the massless double box on shell takes about 40 s without it and about
  two minutes with it. `DEFAULT_LIMITS` of `feynkit.landau` sets whether
  `landau_analysis` looks for limit surfaces when `limits` is not given: True,
  False or "one-loop"; it is False. `fk analyse --limits` switches them on for
  the report, and `AnalysisReport.from_integral`, `FeynmanIntegral.to_latex`
  and `FeynmanIntegral.to_text` take `limits`.
- `feynkit.resonance` says, for each facet of a GKZ configuration, at which
  eps it is resonant or admissible when D = D_0 - 2 eps and the powers are
  integers, and whether the system is then reducible. `classify_facets(data,
  nu, d0=4)` reads the facets of a `PolytopeData` for the Lee-Pomeransky
  parameter; `classify_configuration` takes any homogeneous A with a parameter
  linear in D and the powers. Each `FacetResonance` holds the functional l_F,
  primitive on ZA, the form l_F(beta) in D and the powers, the resonant eps as
  an `EpsilonSet` (every eps, a progression offset + period Z, one value or
  none), where the facet is admissible, the number of columns off it, and
  `reducible`, True when Theorem 4.1 of Schulze and Walther (arXiv:1009.3569)
  applies and None when the facet does not decide it. `span_epsilons` gives
  the eps at which beta lies in the span of A below full dimension, and
  `admissible(a_matrix, face, beta)` whether beta lies in the span of any set
  of columns, with numbers or symbols. `EpsilonSet`, `FacetResonance` and
  `classify_facets` are also exported from `feynkit`. The design note
  `docs/design/2026-09-30-resonance.md` proves the criteria for any lattice
  ZA of full rank.
- The report has a `resonance` section, built by default after the GKZ
  system: with D = D_0 - 2 eps and the integral's powers, or 1 on every edge
  when they are not all integers, one row per facet with its inequality and
  l_F(beta), where it is resonant, whether at eps = 0, where it is admissible
  and whether it makes the system reducible, then the resonant values with
  -1 <= eps <= 1, and below full dimension where beta lies in the span of A.
  `AnalysisReport.from_integral` takes `d0`; by default D_0 is read from the
  dimension of the integral when that is D_0 - 2 epsilon with D_0 a number,
  and is 4 otherwise, as `feynkit.resonance.choose_d0` decides, and the
  section says which. The report holds the section as
  `AnalysisReport.resonance`, a `Resonance`, or None. It
  cites Schulze and Walther (arXiv:1009.3569). `fk analyse -r` prints the
  same classification on the terminal, and `--d0 VALUE`, an integer or a
  fraction such as 7/2, sets D_0 for both.
- `FeynmanIntegral.facet_resonance(d0=None, *, nu=None, system="gkz")`
  classifies the facets of `fi.gkz`, with point indices into its columns, or
  with `system="schwinger"` those of `fi.schwinger_gkz`, computed from the
  Cayley columns with the Cayley parameter written in D and the powers. The
  powers are the integral's, which must then be integers, or `nu`, a mapping
  from edge index to integer. On ten graphs from the bubble to the banana the
  two systems classify corresponding facets alike. D_0 is chosen as in the
  report. `FeynmanIntegral.to_latex` and `FeynmanIntegral.to_text` take `d0`.
- `lp_to_cayley(n_edges, loop_count)` in `feynkit.systems.cayley`, the
  unimodular matrix T taking the Lee-Pomeransky configuration and parameter
  to the Cayley ones; it was private to the report.
- `Graph.contract(edges)` and `Graph.delete(edges)` return the minors
  Gamma/S and Gamma - D. Contraction identifies the two ends of each
  propagator in S and removes it, so a set with a cycle contracts each of its
  components to a vertex. Legs move with their vertices, and a vertex left
  without propagators is removed with its legs. Edges keep their indices,
  masses and exponents, and so their Schwinger parameters. A minor need not be
  connected. The tests check deletion-contraction for U, Kirchhoff's
  spanning-tree counts and the loop numbers of the minors.
- `minor_polynomials(graph, momentum_products, *, contract=(), delete=(),
  parameters=None)` in `feynkit.polynomials` gives U and F of the minor
  (Gamma - D)/C in the parameters of Gamma, its legs carrying the momenta
  they carry in Gamma. A minor that is not connected follows the forest
  convention: U is the product over its components c and
  F = sum_c F_c prod_{c' != c} U_{c'}. On the whole graph it gives
  `FeynmanIntegral.symanzik`'s U and F; the tests also check the face of the
  terms free of a_e against G of Gamma/e (Britto, Grimm and Hoefnagels,
  arXiv:2606.09978, Eq. 21) and the leading term of G under
  a_gamma -> eps a_gamma against U_gamma G_{Gamma/gamma} on the massive
  parachute (Fevola, Mizera and Telen, arXiv:2311.16219, Eq. 3.13).
- `feynkit.face_identification`, with `identify_faces(fi, *, max_codimension=2,
  data=None)` (also exported from `feynkit`), names each face F of the Newton
  polytope of G by a product of Symanzik polynomials of minors. The weight
  w = -sum m over the facets containing F gives a flag of minors
  H_j = sigma_j/sigma_(j-1), one for each value of w_e; the prediction is the
  product of the U(H_j), with G, F or U of the last level whose F is not
  zero as its weight is zero, negative or positive, and a face is identified
  only when G|_F equals it exactly. Each `FaceIdentification` holds the flag
  as `FlagLevel`s, the class (`whole`, `contraction`, `product_uv`,
  `product_ir`, `u_layer`, `f_layer` or `unidentified`), G|_F, the
  prediction and a `name()` such as `U({3,4}) G(Gamma/{3,4})`. The faces of a
  polytope that is not full-dimensional are not identified. The tests check
  the parachute's nine rays and Eq. 3.15 on its subgraph facets (Fevola,
  Mizera and Telen), the massive sunrise's three UV bubble facets and the
  three-mass box's IR facet with the restricted U and F of Arkani-Hamed,
  Hillman and Mizera (arXiv:2202.12296, App. B), and the edge faces of
  Britto, Grimm and Hoefnagels, with a massless line on the bubble and the
  sunrise. The default takes about 0.3 s on the massless double box, and
  every face 1.5 s.
- A face whose G|_F is not the prediction of its flag but whose exponents are
  exactly the sums of one exponent of each predicted factor, the product of
  their supports, has the class `support_product`, with
  `FaceIdentification.support_verified` true and `verified` false. The point
  sets are compared exactly. The massless box with p_2^2 = 0 has four such
  faces, among them its facet x_1 + x_3 <= 1, whose G|_F is irreducible; the
  massless double box with p_i^2 = 0 has 22 of the 932 faces that are not
  identified. A face identified before keeps its class. The report counts
  the class, marks such a facet "(support)" and lists it with the faces that
  are not identified; `fk analyse` names it on the terminal.
- `FeynmanIntegral.face_identification(max_codimension=2)` gives
  `identify_faces(fi, max_codimension=...)`, cached for each argument.
- The analysis report has a `faces` section, built by default:
  how a face is compared with the prediction of its flag, a table of the
  facets with their inequalities and graphs, the number of faces of each
  class and codimension up to 2, and up to ten unidentified faces with G|_F
  and the prediction written out. It cites Arkani-Hamed, Hillman and Mizera
  (arXiv:2202.12296), and the summary gains `Unidentified faces`. The report
  holds the section as `AnalysisReport.faces`, a `Faces`, or None.
  `fk analyse` prints the facets and the counts on the terminal, as
  `-f` (`--faces`) does alone; `-f` also adds the section to a report whose
  `--sections` leave it out.
- Section 5.7 of the mathematics reference and the design note
  `docs/design/2026-09-30-face-identification.md` describe the
  identification of faces. The note proves that the initial form of U for a
  weight w is the product of the U of the minors of its flag, and shows how
  the prediction reproduces Eqs. 3.13 and 3.15 of Fevola, Mizera and Telen
  and Eq. 21 of Britto, Grimm and Hoefnagels. Both, and the guide, describe
  the support products.
- The summary of the analysis report has a row "Support product faces", and
  `fk analyse --json` a field `support_product_faces`, counting the faces whose
  exponents are those of their prediction but whose coefficients are not; they
  come with the `faces` section, after the unidentified faces.
- `feynkit.face_lattice` decorates every face of a GKZ configuration, the
  empty face included, with the eps at which it is resonant and admissible,
  its lattice defect, the number of columns off it and whether A is a pyramid
  over it. `decorate_faces(fi, d0=None, *, nu=None, identify_codimension=2)`,
  also exported from `feynkit`, does this for the Lee-Pomeransky
  configuration of an integral: its faces are indexed by the points of
  `fi.newton_polytope`, with maps to the columns of `fi.gkz` and
  `fi.schwinger_gkz`, and those up to codimension 2 carry their
  identification. `decorate_configuration(a_matrix, beta0, beta1=None)` takes
  any homogeneous A and a parameter beta0 + eps beta1. A face is resonant
  exactly when the integer forms vanishing on it are integers on beta; the
  facets containing it decide this when their forms span those, which a
  lattice defect of 1 says. `centres(eps)` gives the minimal resonant faces
  and `reducible(eps)` decides reducibility at any rational eps or at generic
  eps by Theorems 4.1 and 5.1 of Schulze and Walther (arXiv:1009.3569): True,
  False, or None when A does not have full rank and off the span of A.
  `check_schwinger()` decorates the Cayley configuration from its own columns
  and compares the two face by face. The tests check every facet against
  `classify_facets`, the statements of Britto, Grimm and Hoefnagels on the
  bubble and the sunrise, Schulze and Walther's quadric cone, whose empty
  face has lattice defect 2, the single-exchange configuration of Grimm and
  Hoefnagels (arXiv:2409.13815), the massless bubble, which is resonant but
  irreducible, and the Cayley side on 21 graphs up to the double box. The
  double box's 2246 faces take about 0.8 s.
- `FeynmanIntegral.face_lattice(d0=None, *, nu=None, identify_codimension=2)`
  gives `decorate_faces` for the integral, cached for each choice of the
  arguments, with D_0 chosen as for `facet_resonance`.
- The analysis report has a `face_lattice` section, built by default after
  the faces section. With the D_0 and powers of the resonance section it
  counts the faces of each dimension, the empty face included, by where they
  are resonant; gives the resonance centres at generic eps and at eps = 0,
  named by the facets containing them and by their graph up to codimension 2,
  and says whether the GKZ system is then reducible; and lists the faces
  besides P over which A is a pyramid and those with a non-trivial lattice
  defect, when there are any. `AnalysisReport.from_integral` takes
  `check_schwinger`, off by default, which adds the face-by-face comparison
  with the Cayley configuration. The summary gains `Resonance centres at
  generic D` and `Reducible at generic D`. The report holds the section as
  `AnalysisReport.face_lattice`, a `FaceLattice`, or None; it takes about
  1.2 s on the massless double box.
- `fk analyse -L` (`--face-lattice`) prints the faces of each dimension by
  where they are resonant, the resonance centres at generic eps and at
  eps = 0 and whether the GKZ system is reducible there, and compares the
  Cayley side face by face. It adds the `face_lattice` section, with that
  comparison, to the reports, and `--d0` applies to it. Without section
  flags `fk analyse` prints the same, without the comparison.
  `fk analyse --json` gains `resonance_centres_at_generic_d` and
  `reducible_at_generic_d`, which is null when reducibility is not decided.
- Section 4.9 of the mathematics reference, the guide and the design note
  `docs/design/2026-09-30-face-lattice.md` describe the resonance of every
  face. The note proves the face test for any lattice ZA, that the facets
  containing a face decide its resonance for every beta exactly when its
  lattice defect is 1, and that reducibility follows at full rank from
  Theorems 4.1 and 5.1 and Proposition 3.8 of Schulze and Walther.
- `feynkit.degeneracy`, with `face_degeneracy` and
  `face_degeneracy_from_polynomial` (also exported from `feynkit`), decides
  for every face of the Newton polytope of G, the polytope included, whether
  G restricted to it has a singular point in the torus. At a rational
  kinematic point the faces are those of the polytope of the coefficients
  that do not vanish there, and the difference of the volumes is reported as
  support loss; without a point each face of the polytope is decided at the
  generic point of the kinematics, over the field of rational functions in
  its symbols. Vertices and faces with affinely independent points need no
  computation, edges are decided by an exact discriminant, and the other
  faces by a saturation in Singular, which also gives the dimension of the
  singular locus and, when it is finite, its Tjurina number in the lattice
  coordinates of the face. All faces go to Singular in one run with a time
  limit, 120 s by default; a face that passes the limit alone is recorded as
  undecided, never guessed. A second run over F_p, at the largest prime below
  2^29 that divides no coefficient, gives a probabilistic cross-check that
  never decides. When the polytope is full-dimensional and no face is
  degenerate, the principal A-determinant does not vanish and |chi| equals
  the normalised volume, by Gelfand, Kapranov and Zelevinsky and Theorem 2.3
  of Fevola, Mizera and Telen (arXiv:2311.16219). The tests check faces
  worked by hand, the shortcuts against the Gröbner path, the verdict over
  F_p, generic mode against `FaceDiscriminant.dominant`,
  `critical_point_count` against the volume, and examples of Fevola, Mizera
  and Telen and of Klausen (arXiv:1910.08651, arXiv:2109.07584).
- `FeynmanIntegral.face_degeneracy(point=None, *, check=True, timeout=120)`
  gives `face_degeneracy` for the integral, cached for each choice of the
  arguments. Kinematic constraints are refused.
- `FeynmanIntegral.face_lattice` takes `degeneracy`, off by default; with it
  each `DecoratedFace` carries `degenerate`, its verdict at the generic point.
- `feynkit.point_count.kinematic_point` gives the kinematic point that
  `count_torus_points` draws with a seed, without counting.
- The analysis report has a `degeneracy` section, after the Landau section
  and not built by default. It decides the faces at the kinematic point of
  the torus counts, drawn with the report's seed, and lists the degenerate
  ones with their dimension, number of points, graph, singular dimension
  and Tjurina number, with the result of the check over F_p; when no face is
  degenerate it states that |chi| is the normalised volume, and where the
  torus counts give a candidate at the same point it sets the difference
  from the volume beside the list. `AnalysisReport.from_integral` takes
  `degeneracy_mode`, `"point"` by default or `"generic"`. The summary gains
  `Degenerate faces`. The report holds the section as
  `AnalysisReport.degeneracy`, a `Degeneracy`, or None.
- `fk analyse -D` (`--degeneracy`) prints the degenerate faces at the
  kinematic point of the point counts, which `--seed` chooses, and adds the
  `degeneracy` section to the reports. `fk analyse --json` with the section
  gains `degenerate_faces`.
- `fk analyse --degeneracy-mode {point,generic}` chooses where `-D` decides
  the faces: at the kinematic point, the default, or at the generic point of
  the kinematics, which can take minutes. It needs `-D` or the `degeneracy`
  section, and reaches the reports.
- Section 10.6 of the mathematics reference, the guide and the design note
  `docs/design/2026-10-01-face-degeneracy.md` describe degenerate faces. The
  note proves the reduction to the face polynomial in lattice coordinates,
  the shortcuts for vertices, simplices and edges, the Gröbner test, the
  criterion at the generic point of a family, and, from Gelfand, Kapranov
  and Zelevinsky, that the principal A-determinant vanishes exactly when some
  face is degenerate.
- `tests/test_regression_tables.py` checks published tables against what
  feynkit computes, citing the page of each row: Table 1 of Klausen
  (arXiv:1910.08651), with N, the corank, the volume, |U|, |F| and the number
  of master integrals C of 28 graphs, and whether some face is degenerate; dim
  E and the f-vectors of Table 3 of Fevola, Mizera and Telen
  (arXiv:2311.16219), and the degrees of its components for inner-dbox, which
  run with `-m slow`; the triangle's face discriminants and the dunce's cap's
  leading Landau variety from Klausen (arXiv:2109.07584); C in Tables 1 and 2,
  Props. 54 to 56 and Exs. 57 and 59 of Bitoun, Bogner, Klausen and Panzer;
  and the GKZ ranks and their restrictions of Chestnov, Matsubara-Heo, Munch
  and Takayama (arXiv:2305.01585), now in the guide's references. C is not
  checked for Klausen's three amputated cap rows. The headers of six more
  entries of the Landau determinant database are committed under
  `tests/data/pld/`.

### Changed

- `read_masters`, `read_sector_mappings` and `read_trivial_sectors` reject a family name that
  is not a word of letters, digits and underscores starting with a letter, as `kira_job` does,
  so that the name cannot lead outside the job directory; they read such a path before.
- Tests have a wall-clock limit from pytest-timeout (300 s, and 1200 s for the
  slow and examples tiers), so that a hung computation fails the test instead
  of stalling the suite; `--timeout=0` removes it.
- `CayleyGKZSystem.restrict_to_f_block` warns with a `UserWarning` when the
  Cayley parameter does not lie in the span of the F~ block's columns, the
  condition under which the restriction is a true subsystem (Britto, Grimm and
  Hoefnagels, arXiv:2606.09978); for a block of full rank it is
  nu = (L+1) D/2. With D or the exponents symbols the condition must hold for
  all their values, so the default integral warns. The report builds the
  restriction without the warning, and its Schwinger section now says whether
  the parameter lies in that span, where it said that the condition is
  nu = (L+1) D/2 and printed that equation. The equation is the condition only
  for a block that spans y_0 = 0: for the massless bubble at D = 3 and
  nu = (1, 2) it holds, but the block is the one column (0, 1, 1) and the
  restriction is not a true subsystem.

- The test suite runs in parallel by default through pytest-xdist, about 2.5 times
  faster on four cores; `pytest -n 0` runs it in one process.
- The Landau analysis factors its polynomials with python-flint when Singular
  is not on the path and python-flint is installed (the `backends` extra),
  instead of with SymPy. The factors, their forms and their order are the
  same. Factoring is far quicker and no longer depends on the state of SymPy's
  random generator, which made some factorisations run for minutes. The
  analysis of faces still needs Singular beyond small cases: without it SymPy's
  Gröbner elimination had not finished on the massless pentagon after 300 s.
- `nickel_index`, `cnickel()` and `compute_graph_automorphisms` find the
  canonical labelling by an exact branch and bound over breadth-first
  labellings instead of a scan of all V! labellings, and give the same strings
  and the same automorphisms, in lexicographic order. Graphs with 9 or 10
  vertices take milliseconds unless their automorphism group is large: the
  9-gon takes about a millisecond instead of about 6 s. The Notes of
  `Graph.nickel_index` give the slow cases, such as the complete graph with 10
  vertices, which takes minutes.
- Below full dimension `polytope_automorphisms` is the group of the Newton
  polytope as a lattice polytope in its affine hull: the affine maps of the
  affine hull that preserve its integer points and the polytope. `maps` holds
  one extension (U, t) of each to Z^n, whose linear part U fixes a complement
  of the direction space of the affine hull, and `order` counts them; the
  unimodular maps of Z^n that take the polytope to itself form an infinite
  group there. The witnesses of the equivalence tests are such extensions. In
  full dimension nothing changes.
- The searches for automorphisms, symmetry pairs and unimodular equivalences
  label each vertex by its Liu-Cai label paired with the same determinant over
  all the other vertices, which separates more vertices. The groups, pairs
  and verdicts do not change, though the pairs can come in another order.
- `polytope_automorphisms` and `is_unimodular_equivalent` take the basis of
  their search among the neighbours of an anchor vertex in the 1-skeleton, and
  map it only to neighbours of each candidate image with the same labels and the
  same edges among them, since an affine bijection of the vertices maps the
  neighbours of a vertex onto those of its image. The equivalence search tries
  the translation first, so that equal or translated vertex sets get the
  identity. `symmetry_pairs` takes the pairs from the automorphisms, as those
  that send every point to a point, instead of searching again. The results, and
  their order, do not change, except that `is_unimodular_equivalent` can return
  another witness where there are several. Where every vertex carries one label
  nothing else prunes. Against 0.4.0, `is_unimodular_equivalent` of
  `123|24|e|5e|5e|e|:znnzzzz` and a relabelling takes about a second instead of
  about 66 s, and the massless hexagon against images of its support under maps
  of GL_6(Z) takes under a second. The automorphisms and pairs of the massless
  pentagon take about 0.3 s and 0.4 s instead of about 130 s and 220 s, and
  those of the massless hexagon, of order 5040, about 2 s each, where 0.4.0 did
  not finish in 20 minutes. Where 0.4.0 was faster it was wrong: the
  automorphisms and pairs of `123|4e|4e|5e|5|e|:nnnnnnn` take about 0.3 s and
  0.5 s, where 0.4.0 found 1 of 48 in 0.3 s and 0.2 s. `symmetry_pairs` on the
  columns of A of `112|3|4e|5e|5e|e|:nnnnzzz` takes about 0.4 s, as 0.4.0 did.
- `is_affinely_equivalent` and `is_point_config_equivalent` find their maps
  with the vertex search of `is_unimodular_equivalent`, with rational maps and
  in integer arithmetic, where they tried every affine basis of both
  configurations, with a SymPy rank for each. Their labels are the two
  Liu-Cai determinants at each vertex divided by the sum of the second over
  the vertices, which every affine bijection keeps. For the massive kite
  `12e|23|3|e|:nnnnn`, 34 points in R^5, against itself or a relabelling, both
  take about 0.3 s, where the first took about 8 minutes and the second did
  not finish in 15. The verdicts do not change. The witness can be another map
  where there are several, and the translation comes first, so that a
  configuration compared with itself gets the identity.
  `is_point_config_equivalent` raises `ValidationError` in full dimension too
  on a coordinate that is not an exact rational number, as it did below full
  dimension; in full dimension it computed with such a coordinate as given.
- The report and `fk analyse -S` can list the same symmetry pairs in another
  order than 0.4.0 did, since the search now takes its vertices and labels from
  the exact face lattice: 4 of 380 generated one- and two-loop graphs checked,
  among them `1123|e|3e|e|:zzzzz`. Where 0.4.0 listed other pairs, it was wrong.
- The report's symmetry section and `fk analyse -S` show the symmetries of a
  Newton polytope of dimension below 2 or below full dimension, which they
  left out. Below full dimension the order is that of the group in the affine
  hull, and the symmetry pairs are counted but not listed, since the
  identities they give hold only trivially. `fk compare` runs its `unimodular`,
  `affine_polytope` and `finite_index` checks in every dimension, where it
  printed n/a below dimension 2 and, for all three, below full dimension, and
  so exits with 0 for more pairs of diagrams.
- The Landau analysis reads Singular's output term by term. SymPy's parser,
  which it used, recursed once per term and raised `RecursionError` on a
  generator of 13,730 terms, with a message of hundreds of kilobytes. A failure
  of Singular, output the analysis cannot read and a run past `timeout` raise
  `ComputationError`, which `fk` reports in one line.
- Faces are eliminated at mu = 1, where the energy scale was a variable, and in
  fresh symbols for their distinct coefficients when these are linearly
  independent linear forms in the kinematic symbols or their squares. The
  analysis sets mu = 1 when every coefficient of G is mu^k times a factor free
  of mu, with k affine in the exponent, as it is when the kinematics are free
  of mu. Otherwise, as after setting a momentum product to mu^2, mu stays a
  variable, as before. On every graph tried the Landau surfaces do not change.
  At mu = 1 the square test of `count_torus_points` leaves out a principal face
  with monomials of U and of F whose monomials of F are affinely dependent, so
  that on every graph tried it takes the same factors as before.
- `one_loop_landau_surfaces` and `one_loop_principal_a_determinant` include
  the bridge poles, so that they agree with the face computation on graphs
  with bridges. `one_loop_landau_surfaces_by_type` describes the cycle, with
  the legs of each tree attached to it moved to the vertex where the tree
  meets it.
- The documentation describes `landau_surfaces` as the principal Landau
  determinant of Fevola, Mizera and Telen by definition, says why it can leave
  out a component at special kinematics, where a singular point of a face
  leaves the torus, and what stays open: whether every limit surface lies in
  the Euler discriminant, and that beyond one loop the Landau and limit
  surfaces together need not be all of it.
- The documentation of `max_face_points` and `LandauAnalysis.skipped_faces`
  says that the factors of a skipped face are missing from `landau_surfaces`
  and `principal_a_determinant`, whatever the kinematics; the report names
  each skipped face.
- The documentation of `timeout` in `landau_analysis` says that it limits each
  face and is not a bound on the whole analysis: the SymPy fallback, the
  discriminants of edges and the factorisations are not limited.
- Each section of the analysis report has a module of its own in
  `feynkit.io.sections`, with its data type, its builder, its text and LaTeX
  renderers and its summary rows. `feynkit.io.sections.SECTIONS` lists them in
  document order; a new section adds a module, a line there and a field of
  `AnalysisReport`. The reports, the JSON and the names in `feynkit.io.report`
  are unchanged; the private helpers of `report_text`, `report_latex` and
  `_report_shared` moved to the section modules and to `_text_kit` and
  `_latex_kit`.

### Fixed

- Docs: the degree bound for the integer decomposition property now cites
  Corollary 1.3.4 of Bruns, Gubeladze and Trung (1997) for the lattice
  generated by the lattice points of P, and says that the ambient lattice
  rests on the triangulation argument in their proof of Theorem 1.3.3.

- The discriminant of an edge in `feynkit.landau` was Res(P, P') / lc^(n-1)
  for a univariate P of degree n, not the polynomial discriminant
  (-1)^(n(n-1)/2) Res(P, P') / lc. It differed by a sign and by a factor
  lc^(n-2), so for an edge with four or more lattice points it was a rational
  function. `FaceDiscriminant.discriminant` now equals `sympy.discriminant`.
  The leading coefficient is a vertex coefficient, so the surfaces on the torus
  are unchanged, and so are the Landau surfaces and the report of every integral
  tried; only the sign of a quadratic edge discriminant differs.
- `Graph.get_loop_count` returned E - V + 1 whatever the graph, which is wrong
  for a disconnected one. It now returns E - V + c, with c the number of
  connected components, and so `FeynmanIntegral.loop_count` does too. Connected
  graphs are unchanged. The one-loop closed forms in `feynkit.landau` check
  connectivity first, so a disconnected graph is still refused as not
  connected rather than as not one-loop.
- `maximal_pairing_matrix` did not return the lexicographic maximum under row
  and column permutations: it placed one column per row, never branched on
  rows that tie, and kept only the last of the columns that tie. It returned a
  smaller matrix for most small random matrices, and for the A-matrix of the
  massless triangle a matrix that `is_canonical` rejected. It now searches
  row by row and keeps every arrangement that ties, so `PM_max` is the maximum
  and changes for most inputs. `row_permutation` and `col_permutation` now give
  `PM_max`, with `PM_max[i, j] == PM[row_permutation[i], col_permutation[j]]`;
  the row permutation used to drop a swap. `is_canonical(PM)` holds exactly
  when PM is the maximum of its orbit, and so for every `PM_max`. The search
  costs more the more arrangements tie, as for an identity matrix.
  `examples/dissertation_overview.py` and
  `examples/dissertation_overview_enhanced.py` print the new maximum of the
  triangle, which is canonical, where the second reported a failed check.
- `fk` reported an unknown option or a surplus argument with its top-level
  usage; it now shows the usage of `fk analyse` or `fk compare`. As a first
  argument without a `|` is read as a command, `fk analyze "12e|2e|e|"` no
  longer runs `fk compare` on `analyze` and `12e|2e|e|`, and a misspelt
  command such as `fk anlyse` gets argparse's invalid-choice message.
  `fk --help` shows the bare form `fk A B` beside `fk CNICKEL`. An option of
  the subcommand given before it, as in `fk --no-db analyse "12e|2e|e|"`, is
  reported as one that must follow the command.
- `fk analyse --latex FILE` and `--text FILE` found that the file could not be
  written only after the analysis, which can take minutes. A file in a missing
  or read-only directory, or a directory given as the file, now stops `fk`
  before the analysis, with the same one-line error and exit status 1.
- `fk analyse -S` printed `|Aut(P)|  (polytope automorphisms)` as a key wider
  than the column of the others, which pushed its value out of line. The key
  is now `|Aut(P)|`, and the note follows the number.
- `finite_index_map` returned the first map it met, which could be singular or
  send two columns to one: det M = 0 for the sunrise `111e|e|:nnn` and for the
  massive kite `12e|23|3|e|:nnnnn`, each against itself, and `fk compare`
  printed such a map as `finite_index YES (det = 0)`. It tried the images of
  its affine basis only in increasing index order, so it missed the map of
  (0, 0), (1, 0), (0, 2) onto (0, 0), (0, 2), (1, 0), and it tested candidates
  with a floating inverse, rounding and a tolerance. It now returns only
  integral maps with det M != 0 that send the source columns injectively to
  target columns, a bijection when there are as many on both sides, and
  searches in integer arithmetic until it finds one: with as many columns,
  among the maps of `is_point_config_equivalent`, and otherwise over every
  ordering of each basis image with a determinant filter. Below full
  dimension, where it raised `NonSquareMatrixError`, it searches in the
  lattice charts and returns the extension that maps a complement of one
  direction space onto a complement of the other, which has the least
  |det M|; with fewer source than target points it raises
  `NotImplementedError` there. `fk compare "12e|2e|e|:znn" "12e|2e|e|:nzn"`
  now finds a `finite_index` map, with det 1 and its identity.
- `Graph.from_cnickel` parses strings with an empty last entry, which
  `cnickel()` returns for the sunrise with one leg (`111e||:zzz`), the vacuum
  sunrise (`111||`) and three chains of two propagators (`123|4e|4e|4e||`), and
  which raised `ValueError`. `Graph.from_cnickel(s).cnickel() == s` now holds
  for the canonical string of every graph in which each vertex has a
  propagator or a leg.
- Section 1.4 of the mathematics reference listed the digits 1 to 9 as shared
  mass labels, and `docs/automorphism_groups.md` said that
  `compute_graph_automorphisms` tries all V! vertex permutations; both now
  describe what the code does. The `nickel_index` docstring gave the box as
  `13e|2e|3e|e|`, which is not canonical; it is `12e|3e|3e|e|`.
- Section 5.7 of the mathematics reference, the guide and the report's faces
  section cited Arkani-Hamed, Hillman and Mizera's description of the
  ultraviolet and infrared facets without qualification. All three now
  restrict it to generic kinematics, after
  Theorem 3.6 of Borinsky, Munch and Tellander (arXiv:2302.08955), and cite
  their QED triangle, whose Newton polytope of F is a segment where the
  subgraph inequalities cut out a polygon, as an exception at exceptional
  kinematics.
- `polytope_automorphisms`, `symmetry_pairs` and the equivalence tests took the
  vertices and edges of a Newton polytope from a floating convex hull, which
  could take points that are not vertices for vertices and diagonals of facets
  for edges. The groups then came out too small, and depended on the order of
  the points: `112|3|4e|5e|5e|e|:nnnnnzz`, `:nnnnzzz` and `:zznnnzz` got 4, 12
  and 12 automorphisms instead of 24, 24 and 72, and a relabelled support or a
  relabelled massive double box was not unimodularly equivalent to the original.
  `hull_vertex_indices` and `vertex_edge_graph` now take the vertices and edges
  from the certified face lattice of `polytope_data`, and `vertex_permutations`
  and `vertex_orbits` index `polytope_data(points).vertices`, the list the
  report numbers v_1, v_2, .... The massive tadpole's segment gets its
  reflection, where `polytope_automorphisms` and `symmetry_pairs` raised
  `ValueError`.
- Below full dimension `polytope_automorphisms` found only the identity,
  `is_unimodular_equivalent` found a Newton polytope not equivalent even to
  itself, and `is_affinely_equivalent` and `is_point_config_equivalent`
  returned witnesses of arbitrary determinant, singular for three points
  compared with themselves. They now work in the lattice chart of the vertices,
  or of all the points, where the polytope is full-dimensional:
  `012e|2e|e|:znnn`, the massive triangle with a massless self-loop, gets the 6
  automorphisms of the triangle and is unimodularly equivalent to
  `12e|12e|e|:nnzn`, and two segments are unimodularly equivalent exactly when
  their lattice lengths agree. A single point repeated, compared with another,
  gets the translation between them, with M the identity.
- `is_affinely_equivalent` read SymPy rationals as their integer parts, so a
  triangle with rational vertices was not equivalent to the unit triangle. It
  now scales each configuration by the least common denominator of its
  coordinates and scales the witness back, and `is_point_config_equivalent`
  does the same below full dimension, so both accept rational points in every
  dimension. `is_unimodular_equivalent` and `compute_polytope_automorphisms`
  raise `ValidationError` on a coordinate that is not an integer: they
  truncated SymPy rationals, and raised `ValueError` on other floats. A float
  counts as an integer only when it equals one exactly, at its own precision,
  so a SymPy Float of 30 digits that rounds to 1 as a double is rejected.
- `symmetry_pairs` and `finite_index_map` read a coordinate that is not an
  integer, such as 0.5 or `Fraction(1, 2)`, as its integer part. They now
  raise `ValidationError`, as `compute_polytope_automorphisms` does.
- The basis searches of `compute_polytope_automorphisms`,
  `is_unimodular_equivalent` and `symmetry_pairs` tested linear independence
  with a floating rank, which fails for large coordinates. For the triangle
  with a point on an edge (0, 0), (1, 0), (2, 0), (k, 1), whose group has
  order 2, `polytope_automorphisms` found the identity alone from k = 8 * 10^7,
  and `symmetry_pairs` found no pairs or recursed without end. They now use an
  exact integer rank.
- `polytope_automorphisms`, `symmetry_pairs` and `is_unimodular_equivalent`
  computed each candidate map W_b W_a^-1 in floating point, rounded it and
  filtered it by a floating determinant, so the images of polytopes under
  unimodular maps with large entries lost automorphisms. Under
  [[1, k], [k, k^2 + 1]], in GL_2(Z), the unit triangle kept 2 of its 6
  automorphisms and symmetry pairs at k = 1000, and at k = 10^4
  `symmetry_pairs` found none, the identity included. Each candidate is now
  found in integer arithmetic, as W_b adj(W_a) / det(W_a), and kept only when
  it is integral; the products, and those of the Liu-Cai labels, use Python
  integers where int64 could overflow.
- `symmetry_pairs` returned no pairs, not even the identity, for a
  configuration that is not full-dimensional. It now finds them in the
  lattice chart of the points and extends each to Z^n as
  `polytope_automorphisms` does: 6 for `012e|2e|e|:znnn`, as for the massive
  triangle.
- Database files keep the automorphism orders, vertex orbits and equivalence
  verdicts that releases up to 0.4.0 computed, and `find_equivalent` never
  recomputed a cached verdict: `012e|2e|e|:znnn` stayed not equivalent to
  `12e|12e|e|:nnzn`. A file is repaired when first opened for writing, after
  the repair of its GKZ matrices: every cached verdict is deleted, and the
  automorphism columns are set to NULL until the next store with
  `compute_automorphisms=True`. Those releases, writing to a repaired file,
  cache their own verdicts again.
- `critical_point_count` raises `ValidationError` unless `timeout` is a number
  of seconds greater than 0 and at most 2,000,000. True was taken as 1 s, and
  None, a string, inf and values past about 2.1 million raised `TypeError` or
  `OverflowError`.
- The Landau analysis gave nothing for a face whose elimination ideal is zero,
  which happens when a component of the face's incidence variety projects onto
  all of kinematic space. The principal Landau determinant leaves out only that
  component (Fevola, Mizera and Telen 2024, definition 3.5). The analysis now
  eliminates each minimal prime of the face's ideal, found with Singular's
  `minAssChar`, and keeps the hypersurfaces the other components project onto:
  their example 3.9, (1 + a_1)(a + b a_1 + c a_2 + d a_1 a_2), gains
  bc - ad. `FaceDiscriminant` gains `dominant`, set on such faces. Without
  Singular the decomposition is not made and such a face still gives nothing.
- The Landau analysis of the massless pentagon `12e|3e|4e|4e|e|:zzzzz` had not
  finished after forty minutes, and that of the massless hexagon
  `12e|3e|4e|5e|5e|e|:zzzzzz` failed after about six. They take about 3 s and
  15 s.
- The one-loop closed form, and with it `fk analyse` and the report, raised
  `KeyError` for a graph with a bridge and a leg beyond it, such as
  `01e|e|:zn`, or `StopIteration`, as for `13e|23|e|e|:nnnn`, and gave wrong
  factors when the first internal edge was a bridge, as for `1e|22|e|:nnn`,
  whose cycle it took to have four edges. A disconnected graph that feynkit
  counts as one loop, such as `11e|e|33e|e|`, raises `ValueError`.
- The report's one-loop closed form expanded every principal minor of the
  modified Cayley matrix in the invariants: about 40 s for the massless
  pentagon, and unfinished after 47 minutes for the hexagon. It takes the
  minors in a symbol per entry, factors them, and substitutes the entries back
  in the polynomial ring of the invariants: under a second for the pentagon,
  about 7 s for the hexagon and 80 s for the all-massive hexagon. With Singular
  installed it factors them there, in one run. SymPy's factorisation draws
  evaluation points from a random generator the whole process shares, and from
  some of its states it runs for minutes on a polynomial it otherwise factors
  in a fraction of a second, as on a Gram minor of the hexagon and a Cayley
  minor of the massive box `12e|3e|3e|e|:nnnn` without Mandelstam variables.
  Without Singular, SymPy factors them and can still take that long.
- The Landau analysis could stall on massive boxes: from some states of its
  random generator, SymPy's factorisation of a face's generator ran for over
  ten minutes on `12e|3e|3e|e|:nnnn` with p_1^2 = p_2^2 = 0, and now and then
  on `12e|3e|3e|e|:nnzz`; 0.4.0 could stall the same way. With Singular
  installed the analysis now factors with it, as the closed form does, and
  the results are the same. SymPy still factors each edge's discriminant to
  write it for display; these have had at most 36 terms on the graphs tried.
- The one-loop closed form took each p_a^2 from the standard invariants, not
  from the momentum products that F uses, so a change to the products such as
  p_2^2 = 0 did not reach it: for `12e|2e|e|:nnn` its factors kept p_2^2, which
  F no longer contains. A product given under (j, i), with j > i, which F
  accepts, was read as 0. The closed form now takes every squared momentum
  from the products, reading each under either order of its legs, as F does.
- The documentation said more of Schulze and Walther's theorems than they
  prove. Their Theorem 5.1 gives irreducible monodromy, not an irreducible
  D-module: the massless bubble at D = 4 is a reducible D-module of rank 1,
  and the face-lattice and resonance notes, the guide and the mathematics
  reference now say so. The rank exceeds the volume only at exceptional
  parameters, which exist only when the toric ring is not Cohen-Macaulay;
  resonance alone does not move it. The face-lattice note keeps their
  F-resonance apart from the resonance of a face, the resonance note says
  which theorem of Britto, Grimm and Hoefnagels' first arXiv version is
  Theorem 4.1, and the bibliographies give the issue and last page of the
  paper.
- Docs: "admissible" is feynkit's own term, not the name of Britto, Grimm and
  Hoefnagels, who note only that the face system is then a true subsystem; the
  guide, mathematics reference, design notes, docstrings and the resonance
  report now say so, and the report no longer credits them with the facet
  criterion for admissibility. Eq. 21 of their paper is stated for a
  one-particle-irreducible graph, which the attributions now say, and their
  mention of lower-dimensional resonant faces is cited as an outlook remark
  (p. 51).

## 0.4.0 (2026-09-27)

### Breaking changes

- `intrinsic_lattice_model` and `AConfiguration.intrinsic_model` give
  `intrinsic_coords` in the Hermite normal form basis of the lattice L spanned
  by the differences of the points, the basis `lattice_chart` uses, with the
  first point at 0. Where the old coordinates were right they can differ from
  the new ones by a unimodular change of basis, and for the massless triangle
  they do. The new field `IntrinsicModel.basis`, which defaults to (), holds
  the basis, so that point i is base_point + sum_t intrinsic_coords[i][t]
  basis[t]. The field takes part in equality, so a four-field `IntrinsicModel`
  built by hand, or unpickled from an older version, no longer equals a
  computed one whose basis is non-empty. For a single point, or copies of one,
  each coordinate is the empty tuple, where it was the zero vector of length n.
- `feynkit.io.report.SECTION_NAMES` gains `torus`, the finite-field point
  counts (see Added), which take seconds for five propagators; seven exceed
  the default budget. Code that passes `SECTION_NAMES` to build every section
  now counts points too, and raises `ValidationError` where the count cannot
  run, as for an integral with kinematic constraints or seven propagators. The
  new `DEFAULT_SECTIONS`, every section but `torus`, is what `from_integral`,
  `to_latex`, `to_text` and `fk analyse --sections` use by default.
- `faces`, `polytope_data`, `lattice_coordinates` and `intrinsic_lattice_model`
  raise `ValidationError` on a non-integer coordinate, which `faces` used as a
  float and the others truncated, and on points with different numbers of
  coordinates, which raised `ValueError` or `TypeError`. Integral floats such as
  `2.0` are still accepted. `intrinsic_lattice_model` also raises
  `ValidationError` when there are no points, where it raised `IndexError`.
- An `AConfiguration` without points raises `ValidationError` from
  `normalized_volume`, where it returned 1. `AConfiguration.normalized_volume`,
  `faces` and `polytope_data` raise `ComputationError` if a consistency check of
  the exact computation fails, which would be a bug; the volume used to be 0
  whenever Qhull failed.
- `PolytopeData` gains four fields and `Facet` three (see Added). The new
  `PolytopeData` fields have no defaults, so code that builds a `PolytopeData`
  by hand must pass them. The new `Facet` fields have defaults but take part in
  equality, so a `Facet(normal, offset, point_indices)` built by hand no longer
  equals the facet `polytope_data` returns.

### Added

- Finite-field point counts of G = 0 in the torus, in the new module
  `feynkit.point_count`. `count_torus_points` counts the points of V = {G = 0}
  in (F_p^*)^N for finitely many primes p at one rational kinematic point, drawn
  with a seed or given, and fits a polynomial P(q) exactly. The draw prefers a
  point where the square-test factors, the irreducible factors of the principal
  discriminants of the faces of dimension 1 or more, are rational squares.
  When the fit passes the tests below, it reports P(q), the candidate Euler
  characteristic chi(X) = -P(1) of the complement X of V in the torus, and the
  candidate master count C = (-1)^N chi(X) of Bitoun, Bogner, Klausen and
  Panzer (Corollary 37). These are candidates, not proofs: Katz's theorem needs
  every finite field of all but finitely many characteristics. The result is a
  frozen `TorusCount`; its `max_prime` is the largest prime the count could
  use, up to which `excluded_primes` lists the primes left out.
  `backend="flint"` counts with python-flint, which feynkit does not depend on,
  instead of numpy: a cross-check 75 to 180 times slower.
- The fit is tested in this order: integer coefficients; no q^N term;
  0 <= C <= N! Vol(Newt G), with Vol the Euclidean volume of the Newton
  polytope Newt G of G at the point (Bitoun et al., Theorem 44, after
  Kouchnirenko), computed as `normalized_volume * sublattice_index`, or 0 when
  the polytope is not full-dimensional; a guard; and a check at further
  primes. The guard fails when the Newton polytope has an edge of lattice
  length 3 or more, or a face of dimension 2 or more whose lattice quotient has
  exponent (largest Smith invariant) 3 or more, since the counts may then
  depend on characters of order above 2. The check takes `verification`
  primes, 4 by default, and more until every non-trivial product of the
  quadratic characters of -1 and of the non-zero values of the vertex
  coefficients, the face-discriminant factors, written in the squared masses,
  and the edge discriminants has taken both signs; the constants of the
  discriminants of faces of dimension 2 or more, and the discriminants of
  skipped faces, are not covered. The divisors of the edge discriminants are
  among the primes left out, and a factor f odd in a mass m enters through its
  norm f(m) f(-m). A fit that fails a test gives no candidate, and `reason`
  names the test. Massive graphs and off-shell legs often give no candidate at
  the drawn point, since many factors must be squares at once: the off-shell
  massless box `12e|3e|3e|e|:zzzz` gives none at seeds 0 to 149, and 11 at
  p_i^2 = (-12, -6, 5, -4), s12 = 20, s23 = -41, where its square-test factors
  are squares.
- `fk analyse --torus-count` prints the point counts and the candidates, or why
  the counts give no candidate. Runs without section flags leave it out.
  `--seed N`, 0 or more, and `--torus-budget N`, 1 or more, set the seed of the
  kinematic point and the most evaluations of G (2 * 10^9 by default), for
  `--torus-count` or a report whose `--sections` names `torus`, which is how
  `--json` gets the counts; the JSON summary then gains
  `candidate_master_count`, which is null when the counts give no candidate. A
  count over the budget stops with an error naming `--torus-budget`. Given
  `--torus-count` and a report, the count runs once if the report has `torus`,
  and otherwise uses the report's Landau analysis if it has `landau`.
- The analysis report gains the section `torus`, "Candidate Euler characteristic
  from point counts", after the Newton polytope, and a "Candidate master count"
  row in its summary. With it the Newton polytope section points to the
  candidate, or says that the counts give no candidate, instead of saying that
  the Euler characteristic is not computed. `AnalysisReport` gains the field
  `torus`, and `from_integral` the arguments `torus_seed` and `torus_budget`;
  the `torus` and `landau` sections share one Landau analysis.
- `FeynmanIntegral.torus_count` substitutes `on_shell` into the momentum
  products and counts the points of G. The values of `on_shell` are exact
  expressions without floats and contain none of its keys, and a symbol in them
  that shares its name with one of the integral's symbols must be that symbol.
  String values are parsed by SymPy, so "p1^2" means p1**2.
- `critical_point_count`, also in `feynkit.point_count`, counts the critical
  points of sum_e nu_e log u_e - (D/2) log G on X with Singular, which number
  |chi(X)| for generic exponents (Fevola, Mizera and Telen 2024, proof of
  Theorem 3.1, after Huh 2013). It counts modulo two primes near 2^31. A count
  modulo a prime can differ from the count over Q, so it is a cross-check, not
  a certificate, and requiring the two primes to agree guards against an
  unlucky prime. It raises `ComputationError` after `timeout` seconds, 300 by
  default. feynkit does not depend on Singular.
- `feynkit.polytope.normalized_volume(points)`, the exact normalised volume, and
  a keyword `backend` of `faces`, `polytope_data` and `normalized_volume` that
  chooses where facet candidates come from: `"python"` (integer beneath-beyond,
  the reference, which the default `"auto"` uses), `"qhull"` or `"normaliz"`.
  Every candidate is verified exactly, and when Qhull or Normaliz fails, or its
  list fails the completeness certificate, beneath-beyond takes over, so all
  backends give the same result. `"normaliz"` needs PyNormaliz, which feynkit
  detects at run time and does not depend on. `faces` and `lattice_coordinates`
  also accept a sequence of points, not only an array.
- Facets of lower-dimensional polytopes and lattice-primitive facet forms.
  `PolytopeData` gains `relative_facets`, the facets relative to the affine hull
  for a polytope of any dimension at least 1, as primitive integer inequalities
  that cut out the polytope together with the equations in the new field
  `affine_hull`; `chart`, a `LatticeChart` x = o + B c in which the points
  generate Z^d affinely, as the new `feynkit.polytope.lattice_chart` returns it;
  `smith_invariants`, the non-zero Smith invariants of the difference matrix;
  and the property `sublattice_index`, their product. `Facet` gains
  `lattice_normal` and `lattice_offset`, the facet in the chart, and
  `lattice_index`, the gcd g_F of b - m . alpha_j over the points, and the
  properties `homogenised_form`, (b, -m), and `lattice_form`, (b, -m) / g_F,
  the facet form primitive with respect to the lattice ZA.
- A `slow` pytest marker, deselected by default like `examples`, and acceptance
  tests against the f-vectors of the principal Landau determinant database of
  Fevola, Mizera and Telen (2024). Three entries are committed under
  `tests/data/pld/` with their attribution and CC BY 4.0 licence; set
  `FEYNKIT_PLD_DATA` to the unpacked database to check all 114, three of them
  only with the `slow` marker.
- Acceptance tests of the candidate master counts. At seeds 0 and 1 the
  massless, one-mass and two-mass bubbles, the massless triangle, the massless
  box with p_i^2 = 0 and the massless kite give the master counts of Fevola,
  Mizera and Telen (2024, Tables 1 and 2) and Bitoun et al. (Example 53); the
  one-mass bubble, which neither lists, gives the C = 2 derived in section 4.7
  of the mathematics reference. The off-shell massless box gives 11 at the
  point above. The massless triangle at p_i^2 = (1, 4, 9), where the Källén
  function vanishes, raises unless `allow_singular` is set, and then gives 3.
  The two-mass bubble, the massless triangle and the three-mass sunrise give no
  candidate at a point where a square-test factor is not a square, and there
  `critical_point_count` gives their generic master counts, 3, 4 and 7. It
  also gives the candidate at the seed-0 point of each of the first six graphs.
  The committed entry `A4_zero_generic` of the database, and `A4_zero_zero`
  when `FEYNKIT_PLD_DATA` is set, give the Euler characteristic the database
  lists for generic kinematics. With the `slow` marker as well, every entry
  with at most five variables is counted at seed 0: the eight that give a
  candidate there must give that Euler characteristic after a check at four
  primes or more, and any other candidate must equal it.

### Changed

- `faces` and `polytope_data` work in integer arithmetic. The facets come from
  an integer beneath-beyond construction, and the list is certified complete,
  from the face lattice it generates, before anything is derived from it. They
  used to come from Qhull with a tolerance of 1e-7 and were not checked; Qhull
  and Normaliz are now optional sources of candidates (see Added).
  `polytope_data` is faster on large polytopes: about 0.13 s instead of 1 s for
  the massless planar double box.
- The normalised volume comes from a pulling triangulation of the certified
  face lattice. `AConfiguration.normalized_volume` delegates to it and is
  cached; on large polytopes it is slower than the floating hull was, about
  0.12 s instead of 0.01 s for the massless planar double box.
- `faces` lists every point on a face, so every copy of a repeated endpoint of a
  segment is now in its vertex face, where only one was kept, and the two
  vertices of a segment are sorted by index like all other faces. As a result
  `landau_analysis_from_polynomial` can list the two vertex `face_discriminants`
  of a polynomial whose Newton polytope is a segment in the other order, as for
  x + s x^2 y^2 in x and y. Feynman polytopes keep their order, and the
  discriminants and surfaces do not change.

### Fixed

- `AConfiguration.normalized_volume` was wrong on configurations that are not
  full-dimensional: it projected onto the wrong singular vectors and divided by
  the product of the Smith invariants where the covolume of the difference
  lattice was needed. It raised a NumPy shape error for (0, 0), (1, 1), (2, 2),
  whose volume is 2; gave 0 for (0, 0), (2, 2) and for (0, 0, 0), (1, 0, 0),
  (0, 1, 1), and 2 for (0, 0, 0), (1, -1, 0), (1, 0, -1), whose volumes are 1;
  and gave 1 for the unit square in a coordinate plane of R^4, whose volume
  is 2. `examples/bms_g_polynomial_analysis.py` therefore prints 1 for the
  lower and upper sub-configurations of BMS_n, which are unimodular simplices,
  where it printed 0 for n = 2 and 2 for n >= 3.
- `AConfiguration.normalized_volume` gave 0 for a segment in Z^1, such as the
  Newton polytope (1), (2) of the massive tadpole `0|:n`, which now gives 1. On
  full-dimensional input with large coordinates its floating hull could be
  wrong: for the pentagon (-177677, 2), (266518, -3), (266516, -3),
  (-177679, 2), (-10^10, 0) it gave 50000000005, where the volume is
  50000000015.
- `faces` and `polytope_data` could return a wrong face lattice for large
  coordinates, where the floating tolerances of Qhull and of the rank
  computation misplaced points. For the pentagon above `faces` found three of
  its five vertices and `polytope_data` raised, and the cube [0, 2]^3 sheared by
  x -> (x_1 + 10^9 x_2, x_2 + 10^9 x_3, x_3) was taken to be 2-dimensional.
- `AConfiguration.affine_dim` used a floating rank and gave 1 for (0, 0, 0),
  (1, 10^17, 0), (2, 2 * 10^17 + 1, 0), whose affine dimension is 2.
  `AConfiguration.smith_invariants` and `lattice_coordinates` took the
  differences of the points in int64, which overflows silently for coordinates
  near 2^62, and returned wrong invariants and coordinates there. All three
  are now computed exactly in pure Python.
- `intrinsic_lattice_model`, and so `AConfiguration.intrinsic_model`, took as
  its basis the first linearly independent differences of the points and
  truncated each coordinate towards zero, so its coordinates were wrong whenever
  those differences were not a basis of the lattice all the differences span:
  for the points 0, 2, 3 in Z the basis was 2 and the last point got the
  coordinate 1, where it is 3/2. When the points were neither full-dimensional
  nor all equal, as for the Newton polytopes of `01e|e|:zn` and
  `012e|2e|e|:zzzz`, it raised `NonSquareMatrixError`; `fk` 0.3.0 therefore left
  the lattice base point out of its Newton section, and now prints it. Its rank
  came from a floating-point `matrix_rank`, and it took the differences in
  int64. It is now built on `lattice_chart` in integer arithmetic (see Breaking
  changes): the coordinates are integers that reproduce every point, it works
  in every dimension, and `intrinsic_rank` and `smith_invariants` are exact,
  the latter equal to `AConfiguration.smith_invariants`.
- Section 4.5 of the mathematics reference and section 4.3 of the literature
  review called |chi|, the number of master integrals, the Lee-Pomeransky
  count. Lee and Pomeransky count the critical points of G itself; the master
  count is due to Bitoun et al. (2019), and both documents now attribute it to
  them. Both, the Newton polytope section of the analysis report, the docstring
  of `compute_toric_ideal_generators`, `docs/automorphism_groups.md` and two
  example scripts also bounded it by the normalised volume without a
  hypothesis. The bound is N! Vol, with Vol the Euclidean volume, which equals
  the normalised volume only when the exponent differences span Z^N: for
  1 + x^2, |chi| = 2 and the normalised volume is 1. The README and the guide
  gave the title of Lee and Pomeransky (2013) as "Critical points and master
  integrals"; it is "Critical points and number of master integrals".
- The documents said that the holonomic rank equals the normalised volume
  without limiting this to full-dimensional configurations: section 5.3 of the
  mathematics reference, the `AConfiguration` table of the guide ("= holonomic
  rank"), the `feynkit.polytope` module docstring ("whatever the ambient
  dimension"), the `AConfiguration.normalized_volume` docstring, two passages of
  `docs/automorphism_groups.md` and the statement of Klausen's Theorem 2.2 and
  section 4.3 of the literature review. Below full dimension the rows of the
  homogenised A are linearly dependent, and for generic beta the system has no
  non-zero solutions. They now state the hypothesis, and section 4.5 states it
  as full row rank of the homogenised A.
- `examples/bms_g_polynomial_analysis.py` printed that the holonomic rank of
  BMS_n was "confirmed" to be 2^{n-1} for n = 2, 3, 4, 5, although feynkit
  computes only the volume. It now prints whether the normalised volume
  vol_0(BMS_n) is 2^{n-1} and says that for generic beta the holonomic rank is
  vol_0(BMS_n); its other statements about the rank now say "for generic beta"
  too.
- The intrinsic lattice model example in section 16 of the guide raised
  `AttributeError`: it printed `model.basis` and `model.intrinsic_points`, and
  `IntrinsicModel` had neither. It now prints the fields `IntrinsicModel` has,
  for three points on a line in Z^2, and a test runs it and checks its output
  against the guide.
- Section 5.4 of the mathematics reference said that the intrinsic coordinates
  W^-1 (alpha_j - alpha_1) are integers for any r independent rows W of the
  difference matrix. They are integers only when the columns of W form a basis
  of the lattice L the differences span. The section now describes the
  Hermite normal form basis of L that `AConfiguration.intrinsic_model` uses,
  and says that the product of the Smith invariants is the index of L in its
  saturation, which is [Z^n : L] only for a full-dimensional configuration.
- Section 6.3 of the mathematics reference said that a toric operator relates
  integrals with shifted propagator exponents. Since A u = A v, d^u I_A and
  d^v I_A are the same multiple of I_A(beta - A u, z), so a toric operator is a
  differential equation in z, not a reduction between different integrals.

## 0.3.0 (2026-09-25)

### Breaking changes

- Kinematic invariants. With `use_mandelstam=True` the external dot products
  are now written in the standard invariants: the external masses p_i^2 and
  the planar invariants s_{i...j-1} = (p_i + ... + p_{j-1})^2, so that for four
  legs the variables are s, t and p_1^2 ... p_4^2. For two legs the single
  invariant is s = p^2 with p_1 . p_2 = -s, so the massive bubble's threshold
  sits at s = (m_1 + m_2)^2 as in the literature. Previously s_ij meant
  2 p_i . p_j and the bubble threshold sat at s = -2 (m_1 + m_2)^2. A graph
  with fewer than two external legs, such as the tadpole `0|:n`, now raises
  `ValueError` with `use_mandelstam=True`, the default; build it with
  `use_mandelstam=False`, as `fk` does.
- `feynkit.landau` now computes the reduced principal A-determinant over all
  faces of the Newton polytope, not only its edges, and the edge computation
  used a wrong exponent (the dot product with the direction instead of the
  lattice coordinate), which squared the Källén factor of the bubble and
  produced spurious surfaces for the massless triangle. `EdgeDiscriminant`
  is replaced by `FaceDiscriminant`, `landau_polynomial` by
  `principal_a_determinant`, and `skipped_faces` is added.
- The GKZ parameter vector `FeynmanIntegral.gkz.beta_parameters` is now
  beta = (-D/2, -nu_1, ..., -nu_N), the value the Euler equations
  sum_j A_rj z_j d/dz_j Phi = beta_r Phi require for the Lee-Pomeransky
  integral (de la Cruz 2019; Klausen 2020). Earlier versions reported
  (sum(nu) - D/2, nu_1, ..., nu_N), which does not satisfy those equations. A
  numerical homogeneity test now pins the correct values. The A-matrix, toric
  ideal and polytope data are unchanged.
- `FeynmanIntegral.to_latex` and `to_text` now produce the analysis report
  (see Added) and take `sections=None, *, title=None, max_face_points=12`.
  They no longer accept `author`, `polytope_tikz` or any other keyword
  argument, and the default title is "Feynman integral" followed by the
  CNickel string.
- The exporters behind the old documents are removed: `parametrisation_to_latex`,
  `gkz_system_to_latex`, `toric_ideal_to_latex` and `_create_analysis_document`
  from `feynkit.io.latex`, and `parametrisation_to_text`, `gkz_system_to_text`,
  `toric_ideal_to_text` and `_create_analysis_report` from `feynkit.io.text`.
  Build an `AnalysisReport` and pass it to `render_latex` or `render_text`
  instead.
- `landau_analysis` no longer counts the energy scale mu as a Landau surface or
  as a factor of `principal_a_determinant`: mu only normalises the
  coefficients z_j. Where it appeared the surface count drops by one, from 6
  to 5 for the massive bubble and from 9 to 8 for the one-mass triangle and
  the massive sunrise. `FaceDiscriminant.discriminant` still carries mu.
- `fk` no longer accepts abbreviated long options, such as `--sym` for `--symanzik`, and section
  flags given with two diagrams are a usage error (exit status 2) rather than ignored.

### Added

- `FeynmanIntegral.schwinger_gkz`: the two-block Cayley GKZ system of the
  Schwinger representation (Jimenez-Santacruz, Lopez-Arcos, Quintero Velez
  2026; Klausen 2023, section 3.4), with its toric ideal and the face
  subsystem on the F block. `SchwingerParametrisation.get_A_matrix` now
  delegates to it.
- `one_loop_landau_surfaces` and `one_loop_principal_a_determinant`: the
  one-loop closed form of Dlapa, Helmer, Papathanasiou and Tellander (2023)
  from the principal minors of the modified Cayley matrix, used to check the
  face computation.
- Singular is used for the elimination ideals of non-simplex faces when the
  `Singular` binary is installed; SymPy is the fallback.
- `feynkit.kinematics` now exports `KinematicInvariants` and
  `standard_invariants`.
- An opt-in smoke test that runs every script in `examples/` and checks that it
  exits 0 without writing into the working directory. It is skipped by default;
  run it with `pytest -m examples`.
- `hull_vertex_indices` is now exported from `feynkit.normal_forms`, so callers
  no longer have to reach into the private `_invariants` module.
- `feynkit.polytope`: `polytope_data(points)` returns a `PolytopeData` with the
  vertices, the face lattice, the normalised volume and, for a full-dimensional
  polytope, the facet inequalities m . x <= b as `Facet` objects with primitive
  integer outward normals. All three names are exported from `feynkit`.
- `feynkit.io.AnalysisReport`, a frozen record of everything feynkit computes
  for one integral, built by `AnalysisReport.from_integral(fi, sections)`, and
  the renderers `render_latex` and `render_text`, which write it as a LaTeX
  article or as plain text. The report states its conventions and cites a
  source for each claim. It gives the Symanzik polynomials with the
  coefficients z_j at their physical values, the three parametric
  representations with the convergence region of the Lee-Pomeransky integral,
  the Newton polytope and the conditions under which the holonomic rank equals
  its volume, the GKZ system, the symmetries and the identity each symmetry
  pair gives, the Landau surfaces, and the Schwinger-representation system. It
  also names what feynkit does not compute. The monomials of F are counted by
  exponent vector, so terms that share a monomial count once.
- The report leaves the symmetries out, and says why, when the Newton polytope
  has dimension below 2, as for the massive tadpole `0|:n`, whose polytope is
  a segment, or is not full-dimensional, as for `012e|2e|e|:znnn`: the
  automorphism computation is built for full-dimensional polytopes of
  dimension 2 and above.
- `feynkit.io.latex.factor_energy_scale(expr, scale)`, which writes an
  expression as numerator / scale^k with the numerator free of the scale, and
  `to_latex_lines`, which breaks the LaTeX of a long sum into lines.
- `one_loop_landau_surfaces_by_type`, which splits the one-loop closed form into
  first-type (Cayley) and second-type (Gram) factors, and a keyword-only `scale`
  argument of `landau_analysis_from_polynomial` that keeps that symbol out of
  the surfaces.
- A test that compiles the report of the massive bubble, the massless triangle
  and the massless box with pdflatex and fails on errors, overfull lines or
  undefined references. It is skipped when pdflatex is not installed, and for
  the box when Singular is not. CI installs TeX Live so that it runs there.
- `fk` has two subcommands: `fk analyse CNICKEL` for one diagram and `fk compare A B` for two.
  The bare forms `fk CNICKEL` and `fk A B` still work and run them. `fk --version` prints the
  version.
- `fk --no-db` skips the database.
- `fk analyse --latex FILE` and `--text FILE` write the analysis report of
  `FeynmanIntegral.to_latex` and `to_text`, with `--sections` choosing its sections, and
  `fk analyse --json` prints the report's summary and the CNickel string as JSON. The report is
  built once however many of the three are asked for.
- `fk --verbose` prints the time of each stage on stderr, and `fk` flushes its output after each
  section.
- `CITATION.cff`, so that GitHub and reference managers can cite feynkit.

### Changed

- The examples keep their output out of the repository root: the survey
  databases and text reports, and the TikZ files of
  `examples/visualisation_example.py`, are written under `examples/output/`.
  `examples/toric_survey.py` now has a database of its own rather than sharing
  `examples/feynkit_survey.py`'s, because its equivalence analysis iterates
  every record in the database and sharing a file would report classes over
  `feynkit_survey.py`'s conformal configurations too.
- The two slow examples have an `--all` flag, as `examples/landau_analysis.py`
  already had, and their default runs take seconds rather than minutes.
  `examples/equivalence_survey.py` surveys the triangle, box and pentagon and
  takes the 64 hexagon variants only under `--all`;
  `examples/higher_analogues_search.py` keeps the lattice invariants and the
  finite-index and unimodular verdicts of phases 1 and 2, and takes the
  phase-2 affine-equivalence searches and the phase-3 sweep over 2,825,761
  candidate maps only under `--all`.
- `FeynkitDatabase.summary()` now shows `0` for a cached toric ideal with no
  generators, rather than the same `?` it shows for one that was never
  computed.
- `feynkit.io.latex.to_latex` writes products by juxtaposition (`2 x y`) rather
  than with `\cdot`.
- `one_loop_landau_surfaces` lists the first-type (Cayley) factors before the
  second-type (Gram) ones, as `one_loop_landau_surfaces_by_type` splits them.
  The set of factors is unchanged.
- `graph_to_tikz` places each external leg outward from its own vertex and
  lays out one-loop graphs as polygons along the walk of internal edges.
  It draws a self-loop as a loop, where it used to draw a line from the vertex
  to itself, and several self-loops at one vertex take the sides above, below,
  left and right in turn.
- `docs/triangle_analysis.tex`, `.pdf` and `.txt` are regenerated from the new
  report. They describe the same graph as before, the triangle with three
  distinct masses (`12e|2e|e|:nnn`).
- The `fk` help quotes every CNickel example, since an unquoted | is a shell pipe, and no longer
  repeats the section flags in its epilog.
- `fk` reports a CNickel string that does not parse, a feynkit error or a database error in one
  line on stderr, without a traceback, and exits with status 1; a parse error also gives the
  CNickel grammar and a quoted example. Usage errors still exit with status 2. When the reader of
  the output closes the pipe early, as `head` does, `fk` stops quietly with status 141, which is
  128 + SIGPIPE. The database is closed on every path.
- The guide's CLI section and the README describe `fk analyse` and `fk compare`, the report and
  JSON options, `--no-db`, `--verbose` and the exit status, and quote every CNickel string. A test
  takes each `fk` command in the `bash` blocks of those two sections and checks that it quotes its
  CNickel strings, that `fk` accepts its arguments and that its CNickel strings parse; it also
  checks that the guide's section names every long option other than `--help`.
- The error for a CNickel string with the wrong number of mass codes says "Mass-colour" rather
  than "Mass-color".

### Fixed

- Section 4.5 of the mathematics reference no longer says that resonant parameters raise the
  holonomic rank. It now says that the rank can exceed the volume only when the toric ring is
  not Cohen-Macaulay (Matusevich, Miller, Walther 2005), gives the hypotheses of Klausen's
  Theorem 3.4.2 under which Feynman configurations are Cohen-Macaulay, notes that
  Cohen-Macaulayness can fail outside them (Michaelsen, Tellander 2025), and that resonance
  means reducibility (Schulze, Walther 2012). The literature review is corrected in the same
  way, and the 1989 Gelfand, Zelevinsky, Kapranov paper now has its correct title.
- `examples/dissertation_overview_enhanced.py` died part way through: section 13
  passed an `AConfiguration` to `hull_vertex_indices`, which wants an array of
  points, and section 20 looked up a malformed cnickel string. It now runs to
  the end.
- A cached integral with an empty toric ideal (e.g. the massless bubble) no
  longer raises on lookup.
- The symmetry-pair identity was stated with the permutation on the wrong side,
  as I_A(beta, z) = I_A(T beta, z_P), which fails whenever P is not an
  involution. It now reads I_A(beta, z_P) = I_A(T beta, z), with
  z_P = (z_{P(1)}, ..., z_{P(N)}) and I_A the integral without Gamma prefactors.
- For a map between two diagrams, `fk` and `examples/feynkit_survey.py` printed
  I_A(beta, z_P) = I_A(T*beta, z), which lacks the factor |det M| and names A
  where the target B is meant. They also gave the exponent map
  u_i = sum_j M_ij v_j + t_i as the change of variables. They now print P, the
  substitution u_i = prod_k v_k^(M_ki) and I_A(beta, z_P) = |det M| I_B(T beta, z),
  and only for maps of every column (point_config, finite_index); a map of the
  hull vertices gives no identity. The docstrings no longer say that
  `symmetry_pairs` can return maps with |det M| > 1.
- The LaTeX document did not escape its title, so a title with `_`, `&` or `%`
  failed to compile. It showed at most five Euler equations; the report writes
  one Euler operator per row of A.
- The documents called the toric generators IBP relations and the Euler
  equations Horn-type. The report describes the toric operators as an analogue
  of IBP relations (Chestnov et al. 2022) and makes no Horn claim. The guide,
  the README, the mathematics reference and the `feynkit.algebra.toric`
  docstrings no longer call the toric generators IBP relations either.
- `fk` called the toric ideal "IBP relations in z-space" and, for a trivial
  toric ideal, printed "no IBP relations, single master integral", which does
  not follow: the massless tadpole has a trivial toric ideal and no master
  integral. It now prints the toric ideal, glosses its generators as an
  analogue of IBP relations and calls a trivial one the zero ideal. The
  symmetry section no longer counts finite-index symmetry pairs, since every
  self-map has |det M| = 1.
- The LaTeX document pointed to github.com/feynkit/feynkit, which does not
  exist.
- `graph_to_tikz` drew parallel propagators, as in the bubble and the sunrise,
  as one line; it now bends them apart.
- `to_latex_split` could break a line inside a `\left( ... \right)` pair and
  leave its delimiters unbalanced.
- The mathematics reference gave the exponent map u -> Mu + t as the change of
  integration variables, called point-configuration equivalence unimodular
  although it allows a rational M, and said the conformal companion maps to
  BMS_n with |det M| = 2 for every n and unimodularly for n = 3. It now gives
  the substitution u_i = prod_k v_k^(M_ki), the identity
  I_A(beta, z_P) = |det M| I_B(T beta, z) for a map of every column, and
  |det M| = 2/(n-2), an integer map only for n = 3. The de la Cruz (2024)
  reference has its arXiv number, 2404.03564.
- The guide listed a `witness_matrix` field of `SymmetryPair`, which is
  `linear_map`, split symmetry pairs into unimodular and finite-index ones,
  although every self-map has |det M| = 1, wrote the Lee-Pomeransky integrand
  with G^(d/2 - E/2) instead of G^(-D/2), and said the Newton polytope of the
  triangle is a line segment; its dimension is 3.
- `examples/symmetry_pairs_example.py` and the mathematics reference put
  |det M| = 1 for self-maps down to Smith invariants equal to 1; it holds for
  every full-dimensional configuration, since P has finite order k and so
  M^k = I. The `finite_index_map` docstring had the index the wrong way round:
  the image M Z^n of the source lattice has index |det M| in the target
  lattice Z^n.
- `docs/automorphism_groups.md` and the `coefficient_preserving_indices`
  docstring claimed functional equations I(z) = I(sigma . z) between kinematic
  points. A coefficient-preserving automorphism gives
  I_A(beta, z) = I_A(T beta, z), a relation between parameter vectors at one
  kinematic point. The literature review no longer says the IBP-like relations
  are the polytope-symmetry relations, the Euler equations are no longer called
  Horn equations, and the conformal companion's map to BMS_n is no longer said
  to have det 2 for every n. The mathematics reference now defines the
  normalised volume in the lattice the points span, as feynkit computes it.
  The guide cited de la Cruz (2019) as arXiv:1907.01007; it is 1907.00507.
- `FeynkitDatabase` left its SQLite connection open when opening failed, for example on a file
  that is not a database; it now closes it before raising.
- `fk compare` printed the canonical CNickel string for both diagrams, so two inputs with the
  same canonical form looked identical. `fk` now prints each string as given, with the
  canonical form beside it when they differ.
- The Newton polytope section of `fk analyse` calls the normalised volume the holonomic rank
  for generic beta, not the holonomic rank.
- The examples `dissertation_overview.py`, `dissertation_overview_enhanced.py`,
  `complete_analysis.py`, `feynkit_survey.py`, `toric_ideal_example.py`,
  `automorphism_survey.py`, `conformal_simplex_comparison.py`,
  `dissertation_configuration_analysis.py` and `symmetry_pairs_example.py` called the toric
  generators IBP relations or identities, inferred a single master integral from a trivial toric
  ideal or a volume of 1, equated the holonomic rank with the number of master integrals,
  counted finite-index symmetry pairs, of which there are none, and stated functional equations
  I(z) = I(sigma z). They now call the toric operators an analogue of IBP relations (Chestnov et
  al. 2022), say that a trivial toric ideal gives no master-integral count and that the volume
  only bounds it, and give I_A(beta, z) = I_A(T beta, z) for a coefficient-preserving
  automorphism. They also give A with E+1 rows rather than L+1, use the library's
  beta = (-D/2, -nu_1, ..., -nu_n), and write the finite-index identity as one term with the
  factor |det M|. They no longer cite an epsilon-expansion or resonance module, which feynkit
  does not have, or claim conformal invariance of the triangle in D = 2. An audit of the nine
  scripts removed further unsupported statements, among them a database index on volume and
  Smith invariants that does not exist, a parity projection in the triangle to triple-K map,
  and a sunrise with two thresholds where the output lists four.
- The guide said that a trivial toric ideal often indicates a master integral; such an ideal
  gives no master-integral count.
- The mathematics reference gave the polytope automorphism group of the L-loop massless banana
  as S_{L+1}, of order (L+1)!. Its L + 1 propagators give L + 2 monomials forming a unimodular
  simplex, so the group is S_{L+2}, of order (L+2)!: 6 for the bubble, 24 and 120 for three and
  four propagators.
- The symbol tables of the mathematics reference swapped the Schwinger and Feynman parameters.
  U, F and the Feynman representation use the Schwinger parameters `a_{e.idx}` of
  `graph.schwinger_parameters`, and the Schwinger representation renames them `alpha_{e.idx}`.
- The mathematics reference labelled Klausen's thesis, arXiv:2302.13184, as Klausen (2022) in
  two places, a clash with the 2022 JHEP paper, and the literature review and the analysis
  report's bibliography dated the thesis 2022. All three now give 2023, and
  `docs/triangle_analysis.tex`, `.pdf` and `.txt` are regenerated.
- The Symanzik section of `fk analyse` listed the Schwinger representation's parameters alpha_e
  above U and F, which are written in the a_e. It now lists the Schwinger parameters a_e of
  `graph.schwinger_parameters`.
- `fk` ended in an uncaught ValueError traceback on the massive tadpole `0|:n`, part way through
  the Newton section: the tadpole's Newton polytope is a segment, on which the convex hull of
  `AConfiguration` fails. When the Newton polytope has dimension below 2, `fk analyse` now takes
  its vertices and volume from `polytope_data` and leaves out the symmetries, as the report does,
  and `fk compare` skips the unimodular and affine-polytope checks. `fk` builds a graph with fewer
  than two external legs without the Mandelstam invariants, which need two legs, and reports an
  integral that cannot be built in one line, apart from parse errors and without the CNickel
  grammar.
- `fk analyse -g` wrote every term of an Euler equation with coefficient 1, so the equations of
  a massive diagram, whose A-matrix has entries 2, were wrong: for `11e|e|:nn` it printed
  `z_1 d_1 + z_2 d_2 + z_4 d_4 = -nu_1` for the row (2, 1, 0, 1, 0). It now writes each term as
  A_rj z_j d_j, here `2 z_1 d_1 + z_2 d_2 + z_4 d_4 = -nu_1`, in the order of the columns rather
  than with z_10 before z_2.
- `fk analyse -n` ended in a traceback when the Newton polytope was not full-dimensional, as for a
  graph with a massless self-loop: at the lattice base point for `01e|e|:zn`, whose polytope is a
  segment in R^2, after giving its volume as 0, and at the normalised volume for `011e|e|:znn` and
  `012e|2e|e|:zzzz`, whose polytopes have dimension 2 in R^3 and 3 in R^4. `fk compare` failed at
  the normalised volume or in the finite-index check, and printed `unimodular no` even for a
  diagram and itself. For such a polytope `fk analyse` and `fk compare` now take the vertices and
  the volume from `polytope_data`, as the report does, the Newton section leaves out the lattice
  base point, which the report does not show either, and `fk compare` prints n/a for the
  unimodular, affine-polytope and finite-index checks. Nor does the Newton section call the
  normalised volume the holonomic rank for generic beta there: the rows of A are dependent, so for
  generic beta the Euler equations contradict each other and the rank is 0. The analysis report
  says the same.
- `fk analyse -S` gave |Aut(P)| = 1 when the Newton polytope was not full-dimensional, as for
  `012e|2e|e|:znnn`, although all six permutations of u_2, u_3 and u_4 preserve the monomials of
  G: the automorphism computation is built for full-dimensional polytopes. The symmetry section
  now leaves out the symmetries of such a polytope and says why, as the report does.

### Removed

- The unused `matplotlib` dependency.
- `test_installation.py`, superseded by the test suite.
- The empty `feynkit.utils` package.
- The tracked LaTeX build files under `docs/` (`.aux`, `.fdb_latexmk`, `.fls`,
  `.out`, `.toc`); these are now git-ignored.

## 0.2.0 (2026-09-19)

### Breaking changes

- Python 3.10 or newer is required; 3.9 reached end of life in October 2025.
- The `method` keyword has been removed from `is_affinely_equivalent`,
  `is_point_config_equivalent` and `FeynmanIntegral.is_affinely_equivalent_to`.
  The `"sage"` option it accepted was a placeholder that ran the SymPy search anyway.

### Added

- `feynkit.algebra.ideal_quotient` and `feynkit.algebra.intersect_ideals`, computed
  by elimination.
- `feynkit.algebra.compute_syzygy_module`, which returns generators of the first
  syzygy module via Buchberger's algorithm with cofactor tracking.
- `SchwingerParametrisation.dehomogenised_symanzik_polynomials` and
  `SchwingerParametrisation.get_A_matrix`, giving the GKZ form of the Schwinger
  representation.
- `reduce_polynomial` and `is_in_ideal` accept an `order` argument so the reduction
  can match the monomial order of the supplied Gröbner basis.
- `feynkit.io.latex.to_latex_split` now splits long expressions at top-level
  plus and minus signs instead of returning them unchanged.
- A GitHub Actions workflow runs the test suite on Python 3.10 and 3.14 and the
  full pre-commit hook set.
- Tests for the database, the `fk` command line, the section exporters and the
  3D geometry helpers.

### Fixed

- `import feynkit` failed on Python 3.13 and earlier because of an invalid
  annotation in the Schwinger module.
- The SQLite toric-ideal cache raised an `IndexError` on every hit, so results
  were never reused.
- `FeynkitDatabase.find_equivalent` computed the toric ideal of the query
  integral without using it.
- An undefined name in `examples/higher_analogues_search.py`.

### Removed

- The Sphinx configuration entries and the readthedocs URL. `docs/guide.md` is the
  documentation.
- Saved CLI output files from the repository root.
- Unreachable planar-polytope code in `feynkit.visualisation.geometry`.

## 0.1.0

Initial release.
