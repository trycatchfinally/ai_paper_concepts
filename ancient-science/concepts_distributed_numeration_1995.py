"""
Zhang & Norman (1995) — "The Representation of Numbers"
NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""
from __future__ import annotations
# fmt: off

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── §1: Dimensionality of numeration systems ──────────────────────────────────

class Dimensionality(Enum):
    """Paper §"The Dimensionality of Numeration Systems".
    1D: linear (stone counting, body counting) — value encoded by a single dimension.
    D1x1: polynomial Σ aᵢxⁱ — base × power, two dimensions.
    D1x1x1: polynomial ΣΣ (bᵢⱼyʲ)xⁱ — (sub-base × sub-power) × main-power.
    """
    ONE_D    = auto()   # 1D  — e.g. Stone-Counting, Body-Counting
    ONE_X_ONE_D = auto()  # 1×1D — e.g. Arabic, Egyptian, Greek
    NESTED   = auto()   # (1×1)×1D — e.g. Babylonian (base-60/10), Mayan (base-20/5), Roman


# ── §2: Physical properties that represent dimensions ─────────────────────────

class PhysicalProp(Enum):
    """Paper §"The Level of Dimensional Representations".
    The three physical dimensions used to encode abstract dimensions.
    QUANTITY  → ratio scale externally (e.g. tallies, beads)
    POSITION  → ratio scale externally (place-value)
    SHAPE     → nominal scale externally (arbitrary glyphs)
    """
    QUANTITY = auto()   # Q — ratio; the count of marks; externally ordinal/ratio
    POSITION = auto()   # P — ratio; left-to-right or up-down placement
    SHAPE    = auto()   # S — nominal; arbitrary glyph identity


# ── §3: Psychological scales (Stevens 1946, cited in §"Psychological Scales") ─

class ScaleType(Enum):
    """Paper §"Psychological Scales".
    Formal properties accumulate upward: RATIO ⊃ INTERVAL ⊃ ORDINAL ⊃ NOMINAL.
    Key insight: only QUANTITY and POSITION are ratio/ordinal externally; SHAPE is
    nominal — it only carries category, not magnitude or interval information.
    """
    NOMINAL  = 1   # category only
    ORDINAL  = 2   # + magnitude
    INTERVAL = 3   # + equal interval
    RATIO    = 4   # + absolute zero


PHYSICAL_PROP_SCALE: dict[PhysicalProp, ScaleType] = {
    PhysicalProp.QUANTITY: ScaleType.RATIO,    # |||| is twice ‖
    PhysicalProp.POSITION: ScaleType.RATIO,    # place-value position is ratio
    PhysicalProp.SHAPE:    ScaleType.NOMINAL,  # "4" vs "7" — no perceptual order
}


# ── §4: Separability of dimensions ────────────────────────────────────────────

class Separability(Enum):
    """Paper §"The Interaction between Dimensions".
    EXTERNAL: base and power dimensions are separate physical properties —
              perceptual inspection alone suffices to decompose them.
    INTERNAL: both dimensions share one physical property (shape); decomposition
              requires memory retrieval, not perception.
    """
    EXTERNAL = auto()  # e.g. Arabic: shape (base) + position (power)
    INTERNAL = auto()  # e.g. Greek: a single shape encodes both base and power


# ── §5: Numeration system descriptor ─────────────────────────────────────────

@dataclass(frozen=True)
class NumerationSystem:
    """Paper §"Hierarchical Structure and Cognitive Taxonomy".
    Captures a system at all four levels of the cognitive taxonomy:
      1. dimensionality
      2. dimensional representations (base_prop, power_prop)
      3. base size
      4. symbol set (not modelled here; see 'note')
    """
    name: str
    dimensionality: Dimensionality
    base_prop: PhysicalProp       # physical property carrying the base (aᵢ) dimension
    power_prop: PhysicalProp      # physical property carrying the power (xⁱ) dimension
    base: int                     # numeric base, level-3 in taxonomy
    separability: Separability    # whether base+power are externally separable
    note: str = ""


# Representative systems from Figures 2 & 3 of the paper
ARABIC    = NumerationSystem("Arabic",    Dimensionality.ONE_X_ONE_D, PhysicalProp.SHAPE,    PhysicalProp.POSITION, 10, Separability.EXTERNAL, "S×P; gold standard for distributed representation")
EGYPTIAN  = NumerationSystem("Egyptian",  Dimensionality.ONE_X_ONE_D, PhysicalProp.QUANTITY, PhysicalProp.SHAPE,    10, Separability.EXTERNAL, "Q×S; base values perceptually available")
GREEK     = NumerationSystem("Greek",     Dimensionality.ONE_X_ONE_D, PhysicalProp.SHAPE,    PhysicalProp.SHAPE,    10, Separability.INTERNAL,  "S×S; single physical dimension; hardest for multiplication")
BABYLONIAN= NumerationSystem("Babylonian",Dimensionality.NESTED,      PhysicalProp.QUANTITY, PhysicalProp.POSITION, 60, Separability.EXTERNAL, "(Q×S)×P; sub-base 10; sexagesimal")
ROMAN     = NumerationSystem("Roman",     Dimensionality.NESTED,      PhysicalProp.QUANTITY, PhysicalProp.SHAPE,    10, Separability.INTERNAL,  "(Q×S)×S; sub-power/main-power share shape → internally sep only")
MAYAN     = NumerationSystem("Mayan",     Dimensionality.NESTED,      PhysicalProp.QUANTITY, PhysicalProp.POSITION, 20, Separability.EXTERNAL, "(Q×S)×P; sub-base 5; vigesimal; 2nd power = 20×18 for calendar")


# ── §6: Distributed representation of scale information ───────────────────────

class InfoLocation(Enum):
    """Paper §"Distributed Representation of Scale Information".
    Where a piece of information lives in a distributed representation.
    EXTERNAL: picked up by perceptual processes directly from the environment.
    INTERNAL: must be retrieved from memory (working memory / long-term memory).
    """
    EXTERNAL = auto()
    INTERNAL = auto()


class ScaleProperty(Enum):
    """The four formal properties of a ratio scale (paper §"Psychological Scales").
    A dimension on a ratio scale carries all four; a nominal dimension only CATEGORY.
    """
    CATEGORY       = auto()
    MAGNITUDE      = auto()
    EQUAL_INTERVAL = auto()
    ABSOLUTE_ZERO  = auto()


def scale_info_location(prop: PhysicalProp) -> dict[ScaleProperty, InfoLocation]:
    """Paper §"Distributed Representation of Scale Information", Figure 5.
    Maps each scale property to where it is represented for a given physical prop.
    SHAPE (nominal) → only CATEGORY is external; the other three must be memorised.
    QUANTITY / POSITION (ratio) → all four properties are external.
    """
    if prop == PhysicalProp.SHAPE:
        return {
            ScaleProperty.CATEGORY:       InfoLocation.EXTERNAL,
            ScaleProperty.MAGNITUDE:      InfoLocation.INTERNAL,
            ScaleProperty.EQUAL_INTERVAL: InfoLocation.INTERNAL,
            ScaleProperty.ABSOLUTE_ZERO:  InfoLocation.INTERNAL,
        }
    # QUANTITY and POSITION are ratio externally → all four properties perceptible
    return {p: InfoLocation.EXTERNAL for p in ScaleProperty}


def count_internal_scale_props(sys: NumerationSystem) -> int:
    """Count how many scale properties of the base dimension must be retrieved from
    memory. Used as a proxy for cognitive load on the base dimension.
    Paper §"The Distributed Representation of Dimensions": Arabic base (SHAPE) has
    three internal scale properties; Egyptian base (QUANTITY) has zero.
    """
    return sum(
        1 for loc in scale_info_location(sys.base_prop).values()
        if loc == InfoLocation.INTERNAL
    )


# ── §7: Six steps of term multiplication (polynomial method) ──────────────────

class MulStep(Enum):
    """Paper §"The Polynomial Method of Multiplication", Figure 7.
    The six universal steps for multiplying two terms aᵢxⁱ × bⱼxʲ under any
    1×1D system. Step 1 must precede all others; Step 4 must be last.
    """
    SEP_DIMS      = 1   # Step 1: separate power & base dimensions
    GET_BASE_VALS = 2   # Step 2a: retrieve base values aᵢ, bⱼ
    MUL_BASE_VALS = 3   # Step 2b: multiply base values → cᵢⱼ
    GET_POW_VALS  = 4   # Step 3a: retrieve power values i, j
    ADD_POW_VALS  = 5   # Step 3b: add power values → pᵢⱼ = i + j
    ATTACH_POW    = 6   # Step 4: combine cᵢⱼ × x^pᵢⱼ → final term


def term_mul_step_locations(sys: NumerationSystem) -> dict[MulStep, InfoLocation]:
    """Paper §"The Polynomial Method of Multiplication", Figure 7 & 8.
    Determine whether each of the six steps is serviced by perception (EXTERNAL)
    or memory retrieval (INTERNAL) for a given system.

    Key rules derived from the paper:
    - Step 1 (SEP_DIMS):   EXTERNAL iff base and power props are physically distinct
                            (externally separable); else INTERNAL (Greek).
    - Step 2a (GET_BASE):  EXTERNAL iff base_prop is QUANTITY; else INTERNAL.
    - Step 2b (MUL_BASE):  always INTERNAL — multiplication table is memorised.
    - Step 3a (GET_POW):   EXTERNAL iff power_prop is POSITION; else INTERNAL.
    - Step 3b (ADD_POW):   EXTERNAL iff power_prop is POSITION (shift positions);
                            else INTERNAL (addition table lookup).
    - Step 4 (ATTACH_POW): EXTERNAL iff power_prop is POSITION (write shifted pos);
                            else INTERNAL.
    """
    sep   = sys.separability
    bp    = sys.base_prop
    pp    = sys.power_prop

    return {
        MulStep.SEP_DIMS:      InfoLocation.EXTERNAL if sep == Separability.EXTERNAL else InfoLocation.INTERNAL,
        MulStep.GET_BASE_VALS: InfoLocation.EXTERNAL if bp == PhysicalProp.QUANTITY   else InfoLocation.INTERNAL,
        MulStep.MUL_BASE_VALS: InfoLocation.INTERNAL,                                    # always internal
        MulStep.GET_POW_VALS:  InfoLocation.EXTERNAL if pp == PhysicalProp.POSITION   else InfoLocation.INTERNAL,
        MulStep.ADD_POW_VALS:  InfoLocation.EXTERNAL if pp == PhysicalProp.POSITION   else InfoLocation.INTERNAL,
        MulStep.ATTACH_POW:    InfoLocation.EXTERNAL if pp == PhysicalProp.POSITION   else InfoLocation.INTERNAL,
    }


def internal_step_count(sys: NumerationSystem) -> int:
    """Paper §"The Polynomial Method of Multiplication": number of the six term-
    multiplication steps that require memory retrieval. Paper predicts difficulty order:
    Greek (6 internal) > Egyptian (4 internal) > Arabic (2 internal).
    """
    locs = term_mul_step_locations(sys)
    return sum(1 for loc in locs.values() if loc == InfoLocation.INTERNAL)


# ── §8: Cognitive taxonomy — similarity via shared level ─────────────────────

class TaxonomyLevel(Enum):
    """Paper §"Hierarchical Structure and Cognitive Taxonomy", Figure 4.
    Two systems are 'in the same group' at the lowest level they agree on.
    Lower level = more similar.
    """
    DIMENSIONALITY         = 1   # all systems that represent the same entities
    DIMENSIONAL_REPR       = 2   # same dimensionality, same physical props
    BASE                   = 3   # same dim repr, same base size
    SYMBOL_REPRESENTATION  = 4   # same everything above, different glyphs only


def taxonomy_similarity(a: NumerationSystem, b: NumerationSystem) -> TaxonomyLevel:
    """Return the lowest (most specific) taxonomy level at which a and b coincide.
    Paper §"Hierarchical Structure and Cognitive Taxonomy": Egyptian and Cretan share
    all four levels (same dim repr, same base) — only symbols differ. Arabic and
    Babylonian share only dimensionality (both polynomial) but differ in dim repr.
    """
    if a.dimensionality != b.dimensionality:
        return TaxonomyLevel.DIMENSIONALITY
    if a.base_prop != b.base_prop or a.power_prop != b.power_prop or a.separability != b.separability:
        return TaxonomyLevel.DIMENSIONALITY           # same class but different repr
    if a.base != b.base:
        return TaxonomyLevel.DIMENSIONAL_REPR
    # same dimensionality, same dimensional repr, same base → only symbols differ
    return TaxonomyLevel.SYMBOL_REPRESENTATION


# ── §9: Distributed cognition model summary ───────────────────────────────────

class DistributedCognitionModel(NamedTuple):
    """Paper §"A Cognitive Model of Distributed Numerical Cognition", Figure 10.
    Three-aspect decomposition of any distributed cognitive task.
    """
    formal_structure: str    # what information must be processed (e.g. six mul steps)
    representations: str     # how that info is split across internal/external
    processes: str           # perceptual (external) vs memorial (internal) mechanisms


ARABIC_MUL_MODEL = DistributedCognitionModel(
    formal_structure   = "six basic steps of term multiplication aᵢxⁱ × bⱼxʲ",
    representations    = "Steps 1,3a,3b,4 external (position); Steps 2a,2b internal (shape+table)",
    processes          = "perceptual: dimension separation, position shifting; "
                         "memorial: base value lookup, multiplication table retrieval",
)


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_example_internal_steps_order() -> None:
    """Paper Fig 8: Greek(6) > Egyptian(4) > Arabic(2) internal steps."""
    greek_n    = internal_step_count(GREEK)
    egyptian_n = internal_step_count(EGYPTIAN)
    arabic_n   = internal_step_count(ARABIC)
    assert greek_n == 6,    f"Greek expected 6 internal steps, got {greek_n}"
    assert egyptian_n == 4, f"Egyptian expected 4 internal steps, got {egyptian_n}"
    assert arabic_n == 2,   f"Arabic expected 2 internal steps, got {arabic_n}"
    assert greek_n > egyptian_n > arabic_n


def test_example_arabic_step_locations() -> None:
    """Paper Fig 7: Arabic is EXTERNAL on steps 1, 3a, 3b, 4 and INTERNAL on 2a, 2b."""
    locs = term_mul_step_locations(ARABIC)
    assert locs[MulStep.SEP_DIMS]      == InfoLocation.EXTERNAL   # position ≠ shape
    assert locs[MulStep.GET_BASE_VALS] == InfoLocation.INTERNAL   # shape is nominal
    assert locs[MulStep.MUL_BASE_VALS] == InfoLocation.INTERNAL   # always internal
    assert locs[MulStep.GET_POW_VALS]  == InfoLocation.EXTERNAL   # position
    assert locs[MulStep.ADD_POW_VALS]  == InfoLocation.EXTERNAL   # shift positions
    assert locs[MulStep.ATTACH_POW]    == InfoLocation.EXTERNAL   # shift positions


def test_example_greek_all_internal() -> None:
    """Paper §mul: Greek has a single shape dimension for both base and power,
    making all six steps internal except where the paper explicitly notes external."""
    locs = term_mul_step_locations(GREEK)
    # All six steps are internal for Greek (single physical shape dimension)
    assert all(loc == InfoLocation.INTERNAL for loc in locs.values())


def test_example_scale_info_shape_vs_quantity() -> None:
    """Paper Fig 5: SHAPE carries only CATEGORY externally; QUANTITY carries all four."""
    shape_locs    = scale_info_location(PhysicalProp.SHAPE)
    quantity_locs = scale_info_location(PhysicalProp.QUANTITY)
    assert shape_locs[ScaleProperty.CATEGORY]       == InfoLocation.EXTERNAL
    assert shape_locs[ScaleProperty.MAGNITUDE]      == InfoLocation.INTERNAL
    assert shape_locs[ScaleProperty.EQUAL_INTERVAL] == InfoLocation.INTERNAL
    assert shape_locs[ScaleProperty.ABSOLUTE_ZERO]  == InfoLocation.INTERNAL
    assert all(loc == InfoLocation.EXTERNAL for loc in quantity_locs.values())


def test_example_taxonomy_similarity() -> None:
    """Paper §taxonomy: Egyptian and Cretan are more similar than Arabic and Babylonian.
    Egyptian/Cretan share dim repr and base; Arabic/Babylonian share only dimensionality.
    We approximate Cretan as Egyptian with different symbols (same structure).
    """
    cretan = NumerationSystem("Cretan", Dimensionality.ONE_X_ONE_D,
                              PhysicalProp.QUANTITY, PhysicalProp.SHAPE,
                              10, Separability.EXTERNAL, "Q×S base-10 like Egyptian")
    eg_cr_sim  = taxonomy_similarity(EGYPTIAN, cretan)
    ar_ba_sim  = taxonomy_similarity(ARABIC, BABYLONIAN)
    # Egyptian/Cretan agree down to symbol level; Arabic/Babylonian diverge at dim repr
    assert eg_cr_sim == TaxonomyLevel.SYMBOL_REPRESENTATION
    assert ar_ba_sim == TaxonomyLevel.DIMENSIONALITY
    # Egyptian/Cretan are "more similar" (higher level number = lower in hierarchy)
    assert eg_cr_sim.value > ar_ba_sim.value


def test_example_dimensionality_encoding_efficiency() -> None:
    """Paper §dimensionality: polynomial (1×1D) systems encode numbers in O(log N)
    symbols vs linear (1D) systems which need O(N) symbols.
    """
    import math

    def symbols_needed_linear(n: int) -> int:
        # 1D: one mark per unit
        return n

    def symbols_needed_polynomial(n: int, base: int) -> int:
        # 1×1D: number of digits = floor(log_base(n)) + 1
        if n == 0:
            return 1
        return math.floor(math.log(n, base)) + 1

    for n in (10, 100, 1000):
        assert symbols_needed_polynomial(n, 10) < symbols_needed_linear(n)


def test_example_arabic_special_integration() -> None:
    """Paper §"Is the Arabic System Special?": Arabic is best among the three systems
    the paper analyses for multiplication (Greek, Egyptian, Arabic). Babylonian also
    scores low on internal steps (Q base + P power) but fails on base-size: a base-60
    multiplication table is far harder to memorise. The paper's claim is that Arabic
    uniquely combines representation and calculation efficiency across all four levels.
    We verify the paper's explicit ordering (Greek > Egyptian > Arabic) and confirm
    Babylonian's structural advantage is offset by its base size.
    """
    # Paper's explicit claim (§multiplication, Fig 8): Greek 6 > Egyptian 4 > Arabic 2
    assert internal_step_count(GREEK)    > internal_step_count(EGYPTIAN)
    assert internal_step_count(EGYPTIAN) > internal_step_count(ARABIC)

    # Babylonian has Q base + P power: structurally fewer internal steps than Arabic,
    # but base 60 requires a 3600-cell multiplication table vs Arabic's 100-cell table.
    # Paper §"Is the Arabic System Special?" explicitly cites base size as a counter.
    babylonian_internal = internal_step_count(BABYLONIAN)
    arabic_internal     = internal_step_count(ARABIC)
    assert babylonian_internal < arabic_internal, (
        "Babylonian's Q+P encoding is structurally cheaper in the six-step model "
        "but its base-60 table is the practical disqualifier"
    )
    assert BABYLONIAN.base > ARABIC.base  # base-60 table load outweighs structural win


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: magnitude comparison task analysis — paper §"Magnitude Comparison" derives
#   when relative-magnitude information is external vs internal for 1D and 1×1D systems
#   (e.g. Arabic: external when numbers have different highest power, internal otherwise);
#   modelling this requires comparing digit sequences rather than a single system attribute
# uncovered: partial product addition in full multiplication — paper (and Zhang 1992)
#   shows that the difficulty ordering Greek > Egyptian > Arabic extends to the complete
#   multiplication task (term mul + partial product addition); only term multiplication
#   is modelled here
# uncovered: (1×1)×1D multiplication steps — paper focuses on 1×1D systems for the
#   six-step analysis; nested systems (Babylonian, Mayan, Roman) add a sub-base step
#   that is not decomposed here
# uncovered: object numeration systems (abacus, counting board, knotted strings) —
#   paper §taxonomy maps these to the same dimensional taxonomy (e.g. Russian abacus
#   is Q×P, soroban is (Q×P)×P); not instantiated as NumerationSystem objects here
# uncovered: Greek vs Standard multiplication algorithm comparison — paper §"Multiplication
#   Algorithms" contrasts spatial grouping of partial products (Standard) vs non-spatial
#   (Greek); algorithm choice is orthogonal to the six-step model and not modelled here
