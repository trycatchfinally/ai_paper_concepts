"""
Olah et al. (2020) — "Zoom In: An Introduction to Circuits"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Sequence


# ── Three Speculative Claims (§Three Speculative Claims) ──────────────────────

class CircuitsClaim(Enum):
    """The three normative/empirical claims the paper stakes out.

    Modelled on Theodor Schwann's three-claim structure for cell theory (paper §intro).
    """
    FEATURES     = auto()   # Claim 1: neurons correspond to meaningful, understandable features
    CIRCUITS     = auto()   # Claim 2: features are connected by weights forming interpretable circuits
    UNIVERSALITY = auto()   # Claim 3: analogous features and circuits form across models and tasks


# ── Claim 1: Features ─────────────────────────────────────────────────────────

@dataclass
class Feature:
    """A single detectable concept associated with a neuron or direction (Claim 1).

    Paper: "Features are the fundamental unit of neural networks. They correspond to directions."
    Examples: curve detector, high-low frequency detector, dog head detector.
    """
    layer:        str          # e.g. "mixed3b"
    neuron_id:    int
    description:  str          # human-readable concept label
    orientation:  float | None = None   # degrees; features often come in orientation families


@dataclass
class FeatureFamily:
    """A family of neurons detecting the *same* feature at different orientations (Claim 1).

    Example: curve detectors in InceptionV1 mixed3b — one per orientation,
    together spanning the full 360°.
    """
    base_description: str
    members:          list[Feature] = field(default_factory=list)

    def orientations(self) -> list[float]:
        return [f.orientation for f in self.members if f.orientation is not None]


class PolysematicityReason(Enum):
    """Why do polysemantic neurons form? (§Polysemantic Neurons)

    Paper's hypothesis: superposition — model packs more features than neurons
    by using "almost orthogonal" directions in high-dimensional space.
    """
    SUPERPOSITION = auto()   # feature spread across multiple neurons to save capacity
    UNKNOWN       = auto()


@dataclass
class PolysematicNeuron:
    """A neuron that responds to multiple *unrelated* inputs (§Polysemantic Neurons).

    Example from InceptionV1: one neuron responds to cat faces, car fronts, cat legs.
    Polysemantic neurons are a "major challenge for the circuits agenda" (paper).
    """
    neuron_id:  int
    responses:  list[str]              # list of distinct stimuli this neuron fires for
    reason:     PolysematicityReason = PolysematicityReason.SUPERPOSITION


# ── Claim 2: Circuits ─────────────────────────────────────────────────────────

@dataclass
class CircuitEdge:
    """A directional weighted connection between two features (Claim 2).

    In a CNN, each edge corresponds to a (spatial) filter weight.
    Positive weight = excitatory; negative weight = inhibitory.
    """
    source:      Feature
    target:      Feature
    weight:      float    # raw filter weight; positive → excites, negative → inhibits


@dataclass
class Circuit:
    """A sub-graph of tightly linked features and weights (§Claim 2).

    "The remarkable thing is how tractable and meaningful these circuits seem to be." (paper)
    """
    name:     str
    features: list[Feature]
    edges:    list[CircuitEdge]


class CircuitMotif(Enum):
    """Recurring structural patterns found across circuits and models (§Circuit Motifs).

    Analogous to motifs in biological transcription networks.
    """
    EQUIVARIANCE      = auto()   # circuit symmetry mirrors problem symmetry (curve detectors)
    UNION_OVER_CASES  = auto()   # two pathways (left/right) → invariant neuron (dog head)
    SUPERPOSITION     = auto()   # pure feature spread across polysemantic neurons (cars→dog detectors)


# ── Evidence Toolkit for Features (§Example 1) ────────────────────────────────

@dataclass
class FeatureEvidenceReport:
    """Seven-argument evidence toolkit used to verify a feature's identity (§Claim 1).

    Each argument is a bool indicating whether the evidence was collected.
    "None of these arguments are curve specific: they're a useful, general toolkit." (paper)
    """
    dataset_examples:      bool = False   # dataset examples that activate the neuron
    synthetic_examples:    bool = False   # synthetic inputs crafted to test causality
    feature_visualization: bool = False   # gradient-based visualization of preferred stimulus
    tuning_curves:         bool = False   # neuron's response as a function of stimulus parameter
    circuit_arguments:     bool = False   # incoming weights explain the feature
    weight_symmetry:       bool = False   # weight pattern mirrors feature's known symmetry
    cross_model_check:     bool = False   # same feature found in other architectures (universality)


# ── Superposition (§Circuit 3: Cars in Superposition) ─────────────────────────

@dataclass
class SuperpositionStructure:
    """A pure feature spread deliberately across neurons that primarily represent other features.

    Paper: car detector (mixed4c) → spread onto dog detectors.
    Motivation: more features can be stored than there are neurons, because co-occurring
    features can be orthogonalised in high-dimensional space.
    """
    pure_feature:       str          # the feature being spread (e.g. "car")
    host_neurons:       list[str]    # neurons primarily representing something else
    co_occurrence:      bool = False # if True, cars and dogs sometimes co-occur → bad idea


# ── Claim 3: Universality ──────────────────────────────────────────────────────

@dataclass
class UniversalityEvidence:
    """Evidence for/against the universality hypothesis (Claim 3).

    Strong form: features form a "periodic table of visual features" across architectures.
    Current state (2020): anecdotal evidence for low-level features.
    """
    feature_description:  str
    models_confirmed:     list[str]   # architectures where the feature was found
    tasks_confirmed:      list[str]   # training tasks/datasets
    confidence:           str         # "anecdotal" | "suggestive" | "strong"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_feature_family() -> None:
    # curve detectors form an orientation family covering 360°
    orientations = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    family = FeatureFamily(
        base_description="curve detector",
        members=[
            Feature(layer="mixed3b", neuron_id=i, description=f"curve@{o}°", orientation=o)
            for i, o in enumerate(orientations)
        ],
    )
    assert len(family.members) == 8
    assert 0.0 in family.orientations()


def test_example_polysemantic_neuron() -> None:
    # InceptionV1 unit responding to cat faces, car fronts, cat legs (paper §Polysemantic)
    p = PolysematicNeuron(
        neuron_id=42,
        responses=["cat faces", "car fronts", "cat legs"],
        reason=PolysematicityReason.SUPERPOSITION,
    )
    assert len(p.responses) == 3


def test_example_circuit_edge_signs() -> None:
    # curve detector assembled from earlier curve detectors via positive weights
    early = Feature(layer="mixed3b_early", neuron_id=1, description="early curve @45°", orientation=45.0)
    full  = Feature(layer="mixed3b",       neuron_id=2, description="full curve @45°",  orientation=45.0)
    edge  = CircuitEdge(source=early, target=full, weight=0.8)   # positive = excitatory
    # curves in opposite orientation should be inhibitory (negative weight)
    opp   = Feature(layer="mixed3b_early", neuron_id=3, description="early curve @225°", orientation=225.0)
    inh   = CircuitEdge(source=opp, target=full, weight=-0.6)
    assert edge.weight > 0
    assert inh.weight < 0


def test_example_union_over_cases_motif() -> None:
    # dog head detection: left/right pathways inhibit each other → invariant neuron (§Circuit 2)
    left_head  = Feature("layer4", 10, "dog head facing left")
    right_head = Feature("layer4", 11, "dog head facing right")
    invariant  = Feature("layer5", 20, "pose-invariant dog head")
    circuit = Circuit(
        name="oriented dog head detection",
        features=[left_head, right_head, invariant],
        edges=[
            CircuitEdge(left_head,  right_head, weight=-1.0),  # mutual inhibition (XOR-like)
            CircuitEdge(right_head, left_head,  weight=-1.0),
            CircuitEdge(left_head,  invariant,  weight=1.0),   # union at final layer
            CircuitEdge(right_head, invariant,  weight=1.0),
        ],
    )
    motif = CircuitMotif.UNION_OVER_CASES
    assert motif == CircuitMotif.UNION_OVER_CASES
    assert len(circuit.edges) == 4


def test_example_universality() -> None:
    # curve detectors observed across multiple architectures (§Claim 3)
    evidence = UniversalityEvidence(
        feature_description="curve detector",
        models_confirmed=["InceptionV1", "AlexNet", "InceptionV3", "ResNet"],
        tasks_confirmed=["ImageNet", "Places365"],
        confidence="suggestive",
    )
    assert "AlexNet" in evidence.models_confirmed


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: feature visualization algorithm — standard gradient-based method; not novel to paper
# uncovered: weight editing experiments — testing circuit theories by intervention; mentioned as future work
# uncovered: "periodic table of visual features" strong-form universality — speculative; no empirical content to model
# uncovered: detailed InceptionV1 layer topology — CNN-specific; not central to the claims framework
