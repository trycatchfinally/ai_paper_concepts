"""
Feigenbaum & Buchanan (1993, retrospective on 1978) — "DENDRAL and Meta-DENDRAL:
roots of knowledge systems and expert system applications"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The paper is a 1993 retrospective on the 1978 AI Journal special-issue article.
Core contributions modelled here:
  - DENDRAL: hypothesis formation for organic molecular structure from mass spectral data
  - Knowledge-is-power hypothesis: domain knowledge >> general problem-solving power
  - Production rules as modular situation-action knowledge representation
  - Meta-DENDRAL: machine learning of mass spectral fragmentation rules
  - Version Spaces (Mitchell, generalised from Meta-DENDRAL learning algorithm)
  - Expert system lineage: DENDRAL → MYCIN → EMYCIN → industrial expert systems
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

# ── Mass Spectrometry Domain Model ────────────────────────────────────────────

@dataclass
class MassSpectrum:
    """Raw instrument output: a set of (m/z, intensity) peaks."""
    peaks: list[tuple[float, float]]  # paper: "x-y points" (§Meta-DENDRAL section)

class BondType(Enum):
    SINGLE = auto()
    DOUBLE = auto()
    AROMATIC = auto()

@dataclass
class Atom:
    element: str          # e.g. "C", "H", "O", "N"
    mass: float           # atomic mass units

@dataclass
class Bond:
    atom_a: Atom
    atom_b: Atom
    bond_type: BondType

@dataclass
class MolecularStructure:
    """A candidate hypothesis for the molecule's connectivity."""
    atoms: list[Atom]
    bonds: list[Bond]
    formula: str          # e.g. "C6H12O"

# ── DENDRAL: Hypothesis Formation ─────────────────────────────────────────────

# Paper: "inferring from one set of spectral data one (or a few) candidate
# molecular structure(s)"
# DENDRAL's architecture: generate-and-test with domain knowledge pruning

@dataclass
class FragmentationRule:
    """A production rule encoding one mass spectral fragmentation pattern.

    By 1967 DENDRAL faced a "crisis of knowledge representation" — LISP code
    was unmanageable. Inspired by Newell-Simon productions, the team re-encoded
    all chemistry knowledge as modular situation-action rules. (§History)
    """
    name: str
    # Situation (LHS): structural feature that triggers fragmentation
    precondition_bond_type: BondType
    precondition_atoms: list[str]          # element symbols involved
    # Action (RHS): predicted mass loss
    fragment_mass_loss: float              # Daltons lost upon cleavage

@dataclass
class KnowledgeBase:
    """The domain knowledge store; managed as a set of production rules.

    Paper: "the knowledge-based paradigm" — knowledge is first-class, not
    buried in control flow. (§Knowledge-is-power)
    """
    rules: list[FragmentationRule] = field(default_factory=list)

    def add_rule(self, rule: FragmentationRule) -> None:
        self.rules.append(rule)

def generate_candidate_structures(formula: str) -> list[MolecularStructure]:
    """Systematic enumeration of all structures consistent with a molecular formula.

    Paper: DENDRAL used a graph-theoretic structure generator — the "enumerate"
    phase of generate-and-test. (§History)
    """
    # stub: real enumeration is a combinatorial graph problem
    return []

def predict_spectrum(
    structure: MolecularStructure,
    kb: KnowledgeBase,
) -> MassSpectrum:
    """Apply fragmentation rules to predict expected peaks for a candidate structure.

    Paper: rules fire on structural features to predict m/z values. (§History)
    """
    predicted_peaks: list[tuple[float, float]] = []
    for rule in kb.rules:
        for bond in structure.bonds:
            if bond.bond_type == rule.precondition_bond_type:
                # simplified: real matching checks atom environment
                mass_fragment = sum(a.mass for a in structure.atoms) - rule.fragment_mass_loss
                predicted_peaks.append((mass_fragment, 1.0))
    return MassSpectrum(peaks=predicted_peaks)

def score_candidate(
    candidate: MolecularStructure,
    observed: MassSpectrum,
    kb: KnowledgeBase,
) -> float:
    """Score how well the candidate's predicted spectrum matches the observed one.

    Paper: test phase of generate-and-test; domain knowledge guides scoring. (§History)
    """
    predicted = predict_spectrum(candidate, kb)
    observed_set = {p[0] for p in observed.peaks}
    predicted_set = {p[0] for p in predicted.peaks}
    overlap = len(observed_set & predicted_set)
    return overlap / max(len(observed_set), 1)

def dendral_hypothesize(
    spectrum: MassSpectrum,
    formula: str,
    kb: KnowledgeBase,
    top_k: int = 5,
) -> list[MolecularStructure]:
    """DENDRAL top-level: return the top-k candidate structures for a spectrum.

    Paper: "hypothesis formation problem of inferring from one set of spectral
    data one (or a few) candidate molecular structure(s)". (§History)
    """
    candidates = generate_candidate_structures(formula)
    scored = [(score_candidate(c, spectrum, kb), c) for c in candidates]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]

# ── Knowledge-is-Power Hypothesis ─────────────────────────────────────────────

class ProblemSolvingParadigm(Enum):
    GENERALITY_BASED = auto()   # GPS-era: powerful general methods, little knowledge
    KNOWLEDGE_BASED   = auto()  # DENDRAL/expert-systems: domain knowledge is primary

@dataclass
class AISystem:
    """Minimal descriptor for comparing paradigm-era systems."""
    name: str
    paradigm: ProblemSolvingParadigm
    domain_knowledge_volume: str   # qualitative: "minimal", "moderate", "extensive"
    performance_level: str         # qualitative: "subexpert", "expert", "superexpert"

# Paper: "what we found was that we needed, more than anything else, more
# domain-specific knowledge … more knowledge was crucial". (§History)
KNOWLEDGE_IS_POWER_EXAMPLES: list[AISystem] = [
    AISystem("GPS",     ProblemSolvingParadigm.GENERALITY_BASED, "minimal",   "subexpert"),
    AISystem("DENDRAL", ProblemSolvingParadigm.KNOWLEDGE_BASED,  "extensive", "expert"),
    AISystem("MYCIN",   ProblemSolvingParadigm.KNOWLEDGE_BASED,  "extensive", "expert"),
]

# ── Expert System Lineage ──────────────────────────────────────────────────────

@dataclass
class ExpertSystem:
    """A knowledge-based system positioned in the DENDRAL lineage.

    Paper traces: DENDRAL → MYCIN → EMYCIN (shell) → broad applications. (§Impact)
    """
    name: str
    domain: str
    year_introduced: int
    parent: str | None           # predecessor in the lineage
    is_shell: bool = False       # True for domain-independent inference engines

EXPERT_SYSTEM_LINEAGE: list[ExpertSystem] = [
    ExpertSystem("DENDRAL", "organic mass spectrometry",     1965, None),
    ExpertSystem("MYCIN",   "bacterial infection diagnosis", 1972, "DENDRAL"),
    ExpertSystem("EMYCIN",  "domain-independent shell",      1979, "MYCIN", is_shell=True),
]

# ── Knowledge Acquisition ─────────────────────────────────────────────────────

class KnowledgeAcquisitionMethod(Enum):
    MANUAL_ELICITATION = auto()   # paper: "painstaking one-on-one" with domain experts
    MACHINE_LEARNING   = auto()   # paper: "infer the knowledge directly from data"

@dataclass
class KnowledgeEngineeringSession:
    """One round of knowledge acquisition from a domain expert.

    Paper: acquiring rules from Djerassi's chemist team was the original approach;
    eventually unscalable, motivating Meta-DENDRAL. (§History)
    """
    expert_name: str
    rules_acquired: list[FragmentationRule]
    method: KnowledgeAcquisitionMethod

# ── Meta-DENDRAL: Machine Learning of Rules ───────────────────────────────────

# Paper: "knowledge acquisition is itself a knowledge-based task". (§Meta-DENDRAL)

class InstanceLabel(Enum):
    POSITIVE  = auto()
    NEGATIVE  = auto()
    UNLABELED = auto()   # paper: "unclassified data" — key challenge

@dataclass
class SpectralInstance:
    """One x-y data point with optional label; Meta-DENDRAL received unlabeled sets.

    Paper: "Meta-DENDRAL was given sets of x-y points without having those points
    labeled as positive or negative instances of a concept." (§Meta-DENDRAL)
    """
    mz_ratio: float       # x: mass-to-charge ratio
    intensity: float      # y: signal intensity
    label: InstanceLabel = InstanceLabel.UNLABELED

@dataclass
class RuleHypothesis:
    """A candidate fragmentation rule under evaluation by Meta-DENDRAL.

    Paper: the learning target — rules of the form "bond X in context Y cleaves". (§ML section)
    """
    bond_type: BondType
    atom_context: list[str]        # structural neighbourhood
    predicted_mass_loss: float
    confidence: float = 0.0        # updated during learning

@dataclass
class MetaDendralLearner:
    """Meta-DENDRAL: learns fragmentation rules from mass spectral data.

    Three challenges (§Meta-DENDRAL):
      1. Noisy data — incomplete/spurious x-y points
      2. Multiple concepts — unknown number of rule types to discover
      3. Unclassified data — no pre-labelled positive/negative instances
    """
    instances: list[SpectralInstance] = field(default_factory=list)
    hypotheses: list[RuleHypothesis] = field(default_factory=list)
    confirmed_rules: list[FragmentationRule] = field(default_factory=list)

    def generate_explanations(self, inst: SpectralInstance) -> list[RuleHypothesis]:
        """For an unlabeled point, generate all plausible rule explanations.

        Paper: "we first had to generate possible explanations of each x-y point
        before we could consider positive and negative evidence". (§Meta-DENDRAL)
        """
        # stub: real generation uses known molecular structures
        return []

    def update_evidence(
        self,
        hypothesis: RuleHypothesis,
        supporting: list[SpectralInstance],
        contradicting: list[SpectralInstance],
    ) -> None:
        """Update hypothesis confidence from (noisy) evidence.

        Paper: "We could not assume that the empirical data … were complete
        and correct." (§Meta-DENDRAL)
        """
        support = len(supporting)
        contra  = len(contradicting)
        total   = support + contra
        hypothesis.confidence = support / total if total > 0 else 0.0

    def promote_to_rule(self, hypothesis: RuleHypothesis, threshold: float = 0.8) -> bool:
        """Promote a sufficiently confident hypothesis to a confirmed rule."""
        if hypothesis.confidence >= threshold:
            self.confirmed_rules.append(
                FragmentationRule(
                    name=f"rule_{len(self.confirmed_rules)}",
                    precondition_bond_type=hypothesis.bond_type,
                    precondition_atoms=hypothesis.atom_context,
                    fragment_mass_loss=hypothesis.predicted_mass_loss,
                )
            )
            return True
        return False

# ── Version Spaces (Mitchell, from Meta-DENDRAL) ──────────────────────────────

# Paper: "an important part of Meta-DENDRAL's learning algorithms were
# generalizable. The generalization — to Version Spaces — was done by
# Mitchell in his thesis". (§Meta-DENDRAL)

class GeneralizationDirection(Enum):
    MORE_GENERAL   = auto()   # version space: move toward S (specific) boundary
    MORE_SPECIFIC  = auto()   # version space: move toward G (general) boundary

@dataclass
class VersionSpace:
    """Candidate elimination: maintain S (most specific) and G (most general) boundaries.

    Mitchell (1978) generalised Meta-DENDRAL's rule-induction into this framework.
    A hypothesis is consistent if it lies between S and G.
    """
    s_boundary: list[RuleHypothesis] = field(default_factory=list)  # most specific consistent
    g_boundary: list[RuleHypothesis] = field(default_factory=list)  # most general consistent

    def is_converged(self) -> bool:
        """Version space collapses to a single concept when S and G each hold exactly
        one hypothesis and that hypothesis is identical (same bond type, context, loss)."""
        if len(self.s_boundary) != 1 or len(self.g_boundary) != 1:
            return False
        s, g = self.s_boundary[0], self.g_boundary[0]
        return (
            s.bond_type == g.bond_type
            and s.atom_context == g.atom_context
            and s.predicted_mass_loss == g.predicted_mass_loss
        )

    def eliminate(
        self,
        instance: SpectralInstance,
        label: InstanceLabel,
    ) -> None:
        """Update boundaries given a newly labelled instance.

        Paper: candidate elimination requires classified instances;
        Meta-DENDRAL's unclassified-data problem made this harder. (§ML section)
        """
        # stub: real candidate elimination prunes s_boundary / g_boundary
        ...

# ── Paradigm Shift Summary ─────────────────────────────────────────────────────

class AIParadigmEra(NamedTuple):
    label: str
    years: tuple[int, int]
    primary_concern: str
    representative_systems: list[str]

PARADIGM_HISTORY: list[AIParadigmEra] = [
    AIParadigmEra(
        label="Generality era",
        years=(1956, 1966),
        primary_concern="general problem-solving methods (GPS, theorem proving)",
        representative_systems=["GPS", "resolution theorem provers"],
    ),
    AIParadigmEra(
        label="Knowledge-based era",
        years=(1966, 1985),
        primary_concern="domain knowledge as primary lever for performance",
        representative_systems=["DENDRAL", "MYCIN", "MACSYMA"],
    ),
    AIParadigmEra(
        label="Expert systems industry",
        years=(1980, 1995),
        primary_concern="technology transfer, rule-based shells, commercial deployment",
        representative_systems=["EMYCIN", "XCON", "industrial rule engines"],
    ),
]

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_dendral_generate_and_test() -> None:
    # Illustrates DENDRAL's core loop: generate candidate structures,
    # score against observed spectrum using domain rules, return top-k.
    kb = KnowledgeBase(rules=[
        FragmentationRule(
            name="alpha_cleavage",
            precondition_bond_type=BondType.SINGLE,
            precondition_atoms=["C", "C"],
            fragment_mass_loss=15.0,  # loss of CH3
        )
    ])
    spectrum = MassSpectrum(peaks=[(57.0, 100.0), (43.0, 60.0)])
    results = dendral_hypothesize(spectrum, "C4H8O", kb, top_k=3)
    assert isinstance(results, list)

def test_example_knowledge_is_power_paradigm() -> None:
    # Illustrates the contrast between generality-based and knowledge-based systems
    # that DENDRAL helped establish as the field's dominant paradigm.
    gps    = KNOWLEDGE_IS_POWER_EXAMPLES[0]
    dendral = KNOWLEDGE_IS_POWER_EXAMPLES[1]
    assert gps.paradigm == ProblemSolvingParadigm.GENERALITY_BASED
    assert dendral.paradigm == ProblemSolvingParadigm.KNOWLEDGE_BASED
    assert dendral.performance_level == "expert"

def test_example_production_rule_knowledge_base() -> None:
    # Illustrates the rule-based re-representation of 1968 that resolved DENDRAL's
    # knowledge management crisis and seeded MYCIN's architecture.
    kb = KnowledgeBase()
    kb.add_rule(FragmentationRule(
        name="retro_diels_alder",
        precondition_bond_type=BondType.DOUBLE,
        precondition_atoms=["C", "C"],
        fragment_mass_loss=54.0,
    ))
    assert len(kb.rules) == 1
    assert kb.rules[0].precondition_bond_type == BondType.DOUBLE

def test_example_meta_dendral_noisy_unlabeled_learning() -> None:
    # Illustrates the three learning challenges Meta-DENDRAL faced:
    # noisy data, multiple concepts, unclassified instances.
    learner = MetaDendralLearner(instances=[
        SpectralInstance(mz_ratio=57.0, intensity=100.0, label=InstanceLabel.UNLABELED),
        SpectralInstance(mz_ratio=43.0, intensity=60.0,  label=InstanceLabel.UNLABELED),
    ])
    hyp = RuleHypothesis(
        bond_type=BondType.SINGLE,
        atom_context=["C", "O"],
        predicted_mass_loss=28.0,
    )
    # simulate noisy evidence update
    learner.update_evidence(hyp, supporting=learner.instances[:1], contradicting=[])
    assert hyp.confidence == 1.0
    promoted = learner.promote_to_rule(hyp, threshold=0.8)
    assert promoted
    assert len(learner.confirmed_rules) == 1

def test_example_version_spaces_from_meta_dendral() -> None:
    # Illustrates the Version Space framework that Mitchell generalised from
    # Meta-DENDRAL's learning algorithm. S and G boundaries bracket valid hypotheses.
    vs = VersionSpace(
        s_boundary=[RuleHypothesis(BondType.SINGLE, ["C","O"], 28.0, confidence=0.9)],
        g_boundary=[RuleHypothesis(BondType.SINGLE, [],        28.0, confidence=0.5)],
    )
    assert not vs.is_converged()
    # after enough labelled examples, boundaries collapse
    vs.g_boundary = vs.s_boundary
    assert vs.is_converged()

def test_example_expert_system_lineage() -> None:
    # Illustrates the project genealogy: DENDRAL coined "expert system",
    # MYCIN applied the approach to medicine, EMYCIN extracted the shell.
    names = [s.name for s in EXPERT_SYSTEM_LINEAGE]
    assert names == ["DENDRAL", "MYCIN", "EMYCIN"]
    shells = [s for s in EXPERT_SYSTEM_LINEAGE if s.is_shell]
    assert shells[0].name == "EMYCIN"

def test_example_paradigm_shift_timeline() -> None:
    # Illustrates the historical arc from generality-era AI to the knowledge-based
    # paradigm that DENDRAL helped catalyse.
    assert PARADIGM_HISTORY[0].years[0] == 1956   # AI founding
    assert PARADIGM_HISTORY[1].years[0] == 1966   # DENDRAL's influence takes hold
    assert "DENDRAL" in PARADIGM_HISTORY[1].representative_systems

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SUMEX facility / ARPAnet distribution — technology infrastructure; not a conceptual AI contribution
# uncovered: technology transfer failures (social/psychological/business barriers) — qualitative narrative, no formal model adds insight
# uncovered: androstane fragmentation rules (1976 JACS paper) — specific chemistry; the learning algorithm is what matters for AI
# uncovered: MACSYMA / Mathlab (MIT parallel) — tangential; paper mentions briefly as contemporaneous supporter
# uncovered: Quinlan induction algorithms — mentioned only in passing as a marginal ML success; not elaborated in this paper
# uncovered: protein structure derivation (Brinkley et al.) — cited as downstream application; not a core contribution of this paper
