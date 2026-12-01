"""
Feynkit: A unified toolkit for symbolic Feynman integral computations.

The primary interface is :class:`FeynmanIntegral`, an immutable object that
exposes every representation of an integral, graph topology, Symanzik /
Lee-Pomeransky polynomials, parametric representations, GKZ system, Newton
polytope, and toric ideal, as a ``cached_property`` derived lazily from
one underlying graph and its kinematic data.

Quick Start
-----------
>>> import sympy as sp
>>> from feynkit import Edge, Graph, FeynmanIntegral
>>>
>>> e1 = Edge(idx=1, v1=1, v2=2, is_internal=True)
>>> e2 = Edge(idx=2, v1=2, v2=1, is_internal=True)
>>> ex1 = Edge(idx=3, v1=1, v2=3, is_internal=False)
>>> ex2 = Edge(idx=4, v1=2, v2=4, is_internal=False)
>>> graph = Graph(internal_vertices=2, external_legs=2, edges=[e1, e2, ex1, ex2])
>>>
>>> integral = FeynmanIntegral(graph)
>>> integral.symanzik.u                     # Symanzik U
>>> integral.gkz.a_matrix                   # GKZ A-matrix
>>> integral.toric_ideal.generators         # toric ideal of A
>>> integral.is_affinely_equivalent_to(other)
>>> integral.to_latex()                     # full analysis document
>>>
>>> # Derive a related integral with a different dimension; cache is fresh.
>>> integral.with_(dimension=4)

Submodules
----------
core
    Edge, Graph, validation utilities, error types.
polynomials
    Polynomial transforms (inversion, rescaling, projective forms).
parametrisations
    Schwinger / Feynman / Lee-Pomeransky representation classes.
systems
    GKZ A-matrix, monomial support, Euler operators.
algebra
    Toric ideal, syzygy, monomial-change utilities.
normal_forms
    Pairing-matrix canonicalisation and polytope equivalence.
kinematics
    Momentum products, Mandelstam variables and kinematic classes.
visualisation
    TikZ generation and Newton polytope rendering.
io
    The analysis report, its LaTeX and text renderers, and formatters.

References
----------
.. [1] Weinzierl, S. (2022). "Feynman Integrals: A Comprehensive Treatment
        for Students and Researchers." Springer.
.. [2] de la Cruz, L. (2019). "Feynman integrals as A-hypergeometric functions."
        JHEP 12, 123.
.. [3] Gelfand, I.M., Kapranov, M.M., Zelevinsky, A.V. (1994).
        "Discriminants, Resultants and Multidimensional Determinants."
        Birkhäuser.
.. [4] Sturmfels, B. (1996). "Gröbner Bases and Convex Polytopes."
        American Mathematical Society.
"""

from feynkit.a_configuration import (
    AConfiguration,
    FiniteIndexResult,
    IntrinsicModel,
    SymmetryPair,
    finite_index_map,
    intrinsic_lattice_model,
    symmetry_pairs,
)
from feynkit.artifacts.conformal import (
    bms_simplex_a_config,
    complete_graph_a_config,
    conformal_companion_a_config,
    massless_polygon_a_config,
)
from feynkit.core import (
    Edge,
    FeynkitError,
    Graph,
    ValidationError,
    __version__,
)
from feynkit.database import FeynkitDatabase
from feynkit.degeneracy import (
    DegeneracyAnalysis,
    FaceDegeneracy,
    face_degeneracy,
    face_degeneracy_from_polynomial,
)
from feynkit.deq import (
    LocalExponents,
    Place,
    fit_affine_exponents,
    local_analysis,
    local_exponents,
    singular_places,
)
from feynkit.exporters import (
    KiraJob,
    kira_job,
    read_masters,
    read_sector_mappings,
    read_trivial_sectors,
)
from feynkit.face_identification import FaceIdentification, FlagLevel, identify_faces
from feynkit.face_lattice import DecoratedFace, DecoratedFaceLattice, decorate_faces
from feynkit.family import (
    FamilyFunction,
    FamilyPolynomials,
    IntegralFamily,
    MomentumRouting,
    momentum_routing,
)
from feynkit.generate import generate_graphs
from feynkit.integral import FeynmanIntegral
from feynkit.io.report import AnalysisReport
from feynkit.kinematics import (
    KINEMATIC_CLASSES,
    impose_kinematics,
    kinematic_axes,
    kinematic_class,
)
from feynkit.landau import (
    FaceDiscriminant,
    LandauAnalysis,
    LimitSurface,
    landau_analysis,
    landau_analysis_from_polynomial,
    one_loop_bridge_poles,
    one_loop_landau_surfaces,
    one_loop_landau_surfaces_by_type,
    one_loop_principal_a_determinant,
)
from feynkit.lauricella import (
    BananaTerm,
    BananaValue,
    FcValue,
    banana_bessel,
    banana_series,
    banana_terms,
    lauricella_fc,
)
from feynkit.monodromy import (
    JordanBlocks,
    JordanType,
    LauricellaFCMonodromy,
    MonodromyTuple,
    PrimeComparison,
    RootOfUnityField,
    at_primes,
    lauricella_fc_monodromy,
)
from feynkit.normal_forms import PairingMatrixResult
from feynkit.parametrisations import ParametrisationResult
from feynkit.polytope import Facet, PolytopeData, polytope_data
from feynkit.resonance import EpsilonSet, FacetResonance, classify_facets
from feynkit.sectors import Sector, SectorHierarchy, SectorTotals, sector_hierarchy
from feynkit.systems import CayleyGKZSystem, GKZSystem
from feynkit.types import (
    NewtonPolytope,
    PolytopeAutomorphisms,
    PolytopeEquivalence,
    SymanzikPolynomials,
    ToricIdeal,
)

__all__ = [
    "__version__",
    # Errors
    "FeynkitError",
    "ValidationError",
    # Inputs
    "Edge",
    "Graph",
    # Unified facade
    "FeynmanIntegral",
    # Graph generation
    "generate_graphs",
    # Analysis report
    "AnalysisReport",
    # Kinematic classes
    "KINEMATIC_CLASSES",
    "impose_kinematics",
    "kinematic_axes",
    "kinematic_class",
    # Conformal artifacts
    "massless_polygon_a_config",
    "bms_simplex_a_config",
    "complete_graph_a_config",
    "conformal_companion_a_config",
    # A-configurations (arbitrary GKZ inputs)
    "AConfiguration",
    "FiniteIndexResult",
    "IntrinsicModel",
    "SymmetryPair",
    "finite_index_map",
    "intrinsic_lattice_model",
    "symmetry_pairs",
    # Database
    "FeynkitDatabase",
    # Value types
    "SymanzikPolynomials",
    "NewtonPolytope",
    "ToricIdeal",
    "PolytopeEquivalence",
    "PolytopeAutomorphisms",
    "ParametrisationResult",
    "GKZSystem",
    "CayleyGKZSystem",
    "PairingMatrixResult",
    # Polytopes
    "Facet",
    "PolytopeData",
    "polytope_data",
    # Resonance
    "EpsilonSet",
    "FacetResonance",
    "classify_facets",
    # Graphs of faces
    "FaceIdentification",
    "FlagLevel",
    "identify_faces",
    # The decorated face lattice
    "DecoratedFace",
    "DecoratedFaceLattice",
    "decorate_faces",
    # Integral families
    "FamilyFunction",
    "FamilyPolynomials",
    "IntegralFamily",
    "MomentumRouting",
    "momentum_routing",
    # Exporters
    "KiraJob",
    "kira_job",
    "read_masters",
    "read_sector_mappings",
    "read_trivial_sectors",
    # The sector hierarchy
    "Sector",
    "SectorHierarchy",
    "SectorTotals",
    "sector_hierarchy",
    # Degenerate faces
    "DegeneracyAnalysis",
    "FaceDegeneracy",
    "face_degeneracy",
    "face_degeneracy_from_polynomial",
    # Monodromy tuples
    "JordanBlocks",
    "JordanType",
    "LauricellaFCMonodromy",
    "MonodromyTuple",
    "PrimeComparison",
    "RootOfUnityField",
    "at_primes",
    "lauricella_fc_monodromy",
    # Lauricella F_C and the banana integral
    "BananaTerm",
    "BananaValue",
    "FcValue",
    "banana_bessel",
    "banana_series",
    "banana_terms",
    "lauricella_fc",
    # Local analysis of linear differential systems
    "LocalExponents",
    "Place",
    "fit_affine_exponents",
    "local_analysis",
    "local_exponents",
    "singular_places",
]
