"""
Fodor & Pylyshyn (1988) — "Connectionism and Cognitive Architecture: A Critical Analysis"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, FrozenSet, NamedTuple, Optional, Sequence


# ── Part 2: The Nature of the Dispute ─────────────────────────────────────────

# The paper's central architectural distinction: Classical vs. Connectionist.
# Classical = structured symbol expressions with combinatorial syntax/semantics.
# Connectionist = nodes (units or aggregates) connected by weighted edges; no
# part-whole relations among representational states.

@dataclass
class Symbol:
    """A Classical symbol — syntactically atomic or molecular."""
    label:       str
    constituents: tuple["Symbol", ...] = field(default_factory=tuple)
    # paper: constituents are physically instantiated parts (§2, footnote 10)

    def is_atomic(self) -> bool:
        return len(self.constituents) == 0

    def semantic_value(self) -> str:
        # paper: semantics of a molecular symbol is a function of its parts' semantics (§2.1)
        if self.is_atomic():
            return self.label
        return f"({' '.join(c.semantic_value() for c in self.constituents)})"


@dataclass
class ClassicalMachine:
    """
    Classical (Turing/Von Neumann) cognitive architecture.
    Operations are defined over the *syntactic structure* of symbol expressions.
    paper: "the principles by which mental states are transformed … are defined over
    structural properties of mental representations" (§2)
    """
    tape: list[Symbol] = field(default_factory=list)

    def write(self, sym: Symbol) -> None:
        self.tape.append(sym)

    def apply_conjunction_elimination(self) -> list[Symbol]:
        # paper: "whenever a token of the form P&Q appears … the machine writes P" (§2)
        # This operation is *sensitive to syntactic form* — it works for any conjunction,
        # regardless of content, because it reads constituent structure.
        results: list[Symbol] = []
        for sym in self.tape:
            if sym.label == "&" and len(sym.constituents) >= 2:
                results.append(sym.constituents[0])  # detach left conjunct
        return results


@dataclass
class ConnectNode:
    """
    A Connectionist node — semantically labelled but syntactically atomic.
    paper: "the node … has no semantically interpreted parts" (§2, Part 2 (i))
    Note: labels are NOT part of the causal structure; they are metadata for the
    modeller, not constituents the machine reasons over (§2, Part 2 (i)).
    """
    label:      str          # human-assigned; causally inert
    activation: float = 0.0


@dataclass
class ConnectEdge:
    source: ConnectNode
    target: ConnectNode
    weight: float


@dataclass
class ConnectNetwork:
    """
    Connectionist (PDP) architecture.
    paper: "causal connectedness" is the *only* primitive relation among nodes (§2)
    No constituency, no structural sensitivity — only weighted activation flow.
    """
    nodes: list[ConnectNode]   = field(default_factory=list)
    edges: list[ConnectEdge]   = field(default_factory=list)

    def settle(self, steps: int = 10) -> None:
        # paper: "relaxation processes … determine what output the device provides
        # for a given pattern of inputs" (§2, Reasoning)
        for _ in range(steps):
            new_activations: dict[str, float] = {n.label: n.activation for n in self.nodes}
            for edge in self.edges:
                new_activations[edge.target.label] += edge.source.activation * edge.weight
            for node in self.nodes:
                node.activation = float(new_activations[node.label] > 0.5)

    def learn(self, inputs: dict[str, float], target: dict[str, float]) -> None:
        # paper: weight adjustment "as a function of the statistical properties of inputs"
        # (§2, Learning) — analogous to Associationist co-occurrence statistics
        for edge in self.edges:
            if edge.source.label in inputs and edge.target.label in target:
                edge.weight += 0.01 * inputs[edge.source.label] * target[edge.target.label]


# ── Part 3: Productivity ───────────────────────────────────────────────────────

class ProductivityArgument(NamedTuple):
    """
    The productivity argument (§3, Productivity of Thought).
    If a system can express N propositions with finite means, its expressions
    must be generated from a finite base via recursive rules — i.e., they must
    have combinatorial (non-atomic) structure.
    paper: "unbounded expressive power … achieved by finite means … treat the system
    of representations as consisting of expressions belonging to a generated set" (§3)
    """
    base_symbols: FrozenSet[str]   # finite primitive vocabulary
    max_depth:    int              # idealized: unbounded; here bounded for illustration


def generate_sentences(base: FrozenSet[str], max_depth: int) -> list[str]:
    """
    Illustrates recursive generation: a finite grammar produces unbounded sentences.
    Connectionist models cannot support this because adding units changes connectivity,
    hence architecture — there is no tape-extension analogue. (§3, Productivity)
    """
    sentences: list[str] = list(base)
    if max_depth <= 0:
        return sentences
    sub = generate_sentences(base, max_depth - 1)
    for s1 in sub:
        for s2 in sub:
            sentences.append(f"({s1} AND {s2})")  # conjunctions grow the set
    return sentences


# ── Part 3: Systematicity ──────────────────────────────────────────────────────

@dataclass
class CognitiveCapacity:
    """
    paper: "the ability to produce/understand some sentences is intrinsically connected
    to the ability to produce/understand certain others" (§3, Systematicity)
    A capacity is represented as a set of thought-forms an agent can entertain.
    """
    thoughts: FrozenSet[str]

    def is_systematic(self) -> bool:
        # paper: you don't find speakers who understand "John loves the girl" but not
        # "the girl loves John". Systematicity = no arbitrary gaps between structurally
        # related thoughts. (§3)
        for t in self.thoughts:
            if t.startswith("loves(") and "," in t:
                parts = t[len("loves("):-1].split(",", 1)
                if len(parts) == 2:
                    a, b = parts[0].strip(), parts[1].strip()
                    inverse = f"loves({b},{a})"
                    if inverse not in self.thoughts:
                        return False
        return True


def classical_explains_systematicity(capacity: CognitiveCapacity) -> bool:
    """
    Classical architecture *predicts* systematicity as an architectural consequence:
    if "John loves the girl" uses NPs {John, the-girl} and Vt {loves}, then
    "the girl loves John" is automatically a sentence of the same grammar.
    paper: "constituent analysis implies a taxonomy of sentences by their syntactic
    form" (§3, Summary)
    """
    return capacity.is_systematic()


def connectionist_permits_gaps(
    capacity: CognitiveCapacity,
) -> bool:
    """
    Connectionist architecture is *indifferent* to systematicity gaps: there is no
    structural relation between the aRb node and the bRa node, so having one node
    does not imply the other. Systematicity must be stipulated as an independent
    postulate — but no mechanism enforces it. (§3, A final comment)
    """
    # A network can be built with the aRb node absent while bRa is present.
    # This returns True: gaps are *possible* in principle, even if not observed.
    return True   # gaps are architecturally permitted


# ── Part 3: Compositionality ───────────────────────────────────────────────────

@dataclass
class LexicalItem:
    """paper: constituents must make "approximately the same semantic contribution
    to each expression in which [they occur]" (§3, Compositionality)"""
    form:    str
    meaning: str   # context-invariant under compositionality


def compose(items: Sequence[LexicalItem]) -> str:
    """
    Compositionality: meaning of complex expression is a function of parts' meanings.
    paper: "the principle of compositionality: … a lexical item must make approximately
    the same semantic contribution to each expression in which it occurs" (§3)
    Idioms (e.g. 'kick the bucket') are the exception that proves the rule — their
    non-compositionality predicts they are *not* systematic (§3, Compositionality).
    """
    return " ".join(item.meaning for item in items)


def idiom_breaks_systematicity() -> bool:
    """
    'kicked the bucket' (died) is not systematic with 'kicked over the bucket'
    because 'kicked' does not carry its standard meaning.
    paper: "you don't find speakers who understand 'the man kicked the bucket' as
    equivalent to … 'kick over the bucket'" (§3)
    """
    standard_meaning = "physically-struck"
    idiomatic_meaning = "died"
    return standard_meaning != idiomatic_meaning   # True: idiom breaks compositionality


# ── Part 3: Inferential Coherence ─────────────────────────────────────────────

@dataclass
class LogicalForm:
    """
    paper: "mental processes apply to mental representations in virtue of their
    constituent structure" (§2, Structure sensitive operations)
    A logical form groups inferences by syntactic type; similar forms predict
    similar cognitive capacities. (§3, Systematicity of inference)
    """
    template: str   # e.g. "P&Q" → template for all conjunctions
    instances: list[str] = field(default_factory=list)

    def add_instance(self, instance: str) -> None:
        self.instances.append(instance)


def check_inferential_homogeneity(lf: LogicalForm) -> bool:
    """
    Classical prediction: if an agent can draw the inference P&Q → P,
    it can also draw P&Q&R → P (same syntactic rule, larger premises).
    paper: "you shouldn't … find a kind of mental life in which you get inferences
    from P&Q&R to P but you don't get inferences from P&Q to P" (§3, Inferential)
    Connectionist models *cannot* guarantee this: the P&Q&R node and the P&Q node
    bear no structural relation; either inference can exist without the other.
    """
    # Under Classical architecture all instances of the same template are handled
    # by the same structure-sensitive rule — homogeneity is enforced.
    return len(lf.instances) > 0   # placeholder: any real instance implies all same-type


# ── Part 2 / Part 4: The Role vs. Constituency Confusion ─────────────────────

class RoleSpecificDescriptor(NamedTuple):
    """
    Connectionist workaround: encode role bindings as primitive microfeatures,
    e.g. 'John-agent', 'Mary-patient'. (§2, Part 2 (iii); Hinton 1987)
    paper shows this fails because:
    1. not all subsets of features are constituents (§2 Part 2 (iii) point 1)
    2. role binding explodes primitives to sentence-scale (§2 Part 2 (iii) point 2)
    """
    entity: str  # e.g. "John"
    role:   str  # e.g. "agent"

    def label(self) -> str:
        return f"{self.entity}-{self.role}"


def role_descriptor_explosion_size(
    num_entities: int,
    avg_roles_per_belief: int,
    num_beliefs: int,
) -> int:
    """
    Illustrates the combinatorial explosion: to distinguish 'John loves Mary and
    Bill hates Sally' from 'John loves Sally and Bill hates Mary' using only
    primitive role-specific features, you need O(beliefs × roles) primitives.
    paper: "a number of the order of magnitude of the sentences of a natural language
    … George Miller once estimated … the order of magnitude of the number of seconds
    in the history of the universe" (§2 Part 2 (iii))
    """
    return num_entities * avg_roles_per_belief * num_beliefs


# ── Part 4: The Implementation Interpretation ──────────────────────────────────

@dataclass
class ImplementationHypothesis:
    """
    The most tenable reading of Connectionism (per Fodor & Pylyshyn):
    Connectionist networks are *implementation-level* models of Classical cognition,
    not cognitive-level alternatives to it.
    paper: "Connectionism may provide an account of the neural (or 'abstract
    neurological') structures in which Classical cognitive architecture is implemented"
    (Abstract; §4)
    """
    cognitive_level_architecture: str   # e.g. "Classical symbol processor"
    implementation_substrate:     str   # e.g. "PDP network"

    def is_coherent(self) -> bool:
        # paper: Classical architectures can be implemented in networks —
        # Connectionists themselves acknowledge this (footnote 6)
        return self.implementation_substrate != self.cognitive_level_architecture


# ── Part 4: Arguments Against Connectionism Rebutted ──────────────────────────

class ConnectArgumentType(NamedTuple):
    name:   str
    defect: str   # one of: "not_intrinsic" | "implementation_level"


CONNECTIONIST_ARGUMENTS: list[ConnectArgumentType] = [
    # paper classifies each pro-Connectionist argument into one of two defects (§4 Replies)
    ConnectArgumentType(
        "100-step constraint (speed)",
        "implementation_level",          # serial/parallel is an impl detail
    ),
    ConnectArgumentType(
        "Resistance to damage/noise",
        "implementation_level",          # neural distribution ≠ cognitive-level claim
    ),
    ConnectArgumentType(
        "Distributed representation",
        "implementation_level",          # distribution over units ≠ constituent structure
    ),
    ConnectArgumentType(
        "Classical rules are explicit / all-or-none",
        "not_intrinsic",                 # Classical allows implicit and graded rules
    ),
    ConnectArgumentType(
        "Implicit / intuitive knowledge",
        "not_intrinsic",                 # Classical doesn't require linguistic encoding
    ),
    ConnectArgumentType(
        "Graceful degradation",
        "not_intrinsic",                 # Classical + probabilistic processes can degrade
    ),
]


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_classical_conjunction_elimination() -> None:
    # illustrates §2: Classical machine applies structure-sensitive rule to any P&Q
    p = Symbol("A")
    q = Symbol("B")
    conj = Symbol("&", (p, q))
    machine = ClassicalMachine()
    machine.write(conj)
    results = machine.apply_conjunction_elimination()
    assert len(results) == 1
    assert results[0].label == "A"


def test_example_connectionist_labels_are_causally_inert() -> None:
    # illustrates §2 Part 2 (i): node labels play no causal role
    # The same network produces the same transitions regardless of what labels are assigned.
    node_ab = ConnectNode(label="A&B", activation=1.0)
    node_a  = ConnectNode(label="A",   activation=0.0)
    edge    = ConnectEdge(source=node_ab, target=node_a, weight=1.0)
    net     = ConnectNetwork(nodes=[node_ab, node_a], edges=[edge])
    net.settle(steps=1)
    # Relabelling node_ab to "X&Y" changes nothing about how activation flows.
    node_ab.label = "X&Y"
    net.settle(steps=1)
    assert node_a.activation == 1.0   # behaviour unchanged by label change


def test_example_productivity_generation() -> None:
    # illustrates §3 Productivity: finite base → unbounded sentences via recursion
    base = frozenset({"A", "B"})
    sentences = generate_sentences(base, max_depth=2)
    # depth-2 generates more sentences than the base alone
    assert len(sentences) > len(base)


def test_example_systematicity_classical() -> None:
    # illustrates §3 Systematicity: Classical architecture enforces no gaps
    cap = CognitiveCapacity(
        thoughts=frozenset({"loves(John,Mary)", "loves(Mary,John)"})
    )
    assert cap.is_systematic()


def test_example_systematicity_connectionist_gap() -> None:
    # illustrates §3: Connectionist architecture *permits* asymmetric gaps
    cap = CognitiveCapacity(
        thoughts=frozenset({"loves(John,Mary)"})   # bRa node absent
    )
    assert not cap.is_systematic()
    assert connectionist_permits_gaps(cap)   # architecture doesn't forbid this


def test_example_compositionality_brown_cow() -> None:
    # illustrates §3 Compositionality: "brown cow" entails "brown" and "cow"
    # because constituents retain meaning in context (unlike idioms)
    brown = LexicalItem("brown", "brown")
    cow   = LexicalItem("cow",   "cow")
    result = compose([brown, cow])
    assert "brown" in result and "cow" in result


def test_example_idiom_breaks_systematicity() -> None:
    # illustrates §3: idioms violate compositionality → not systematic
    assert idiom_breaks_systematicity()


def test_example_role_descriptor_explosion() -> None:
    # illustrates §2 Part 2 (iii): role-specific feature sets explode combinatorially
    size = role_descriptor_explosion_size(
        num_entities=10,
        avg_roles_per_belief=5,
        num_beliefs=1_000,
    )
    assert size == 50_000   # already > lexicon; scales to universe-sized for all English


def test_example_inferential_homogeneity() -> None:
    # illustrates §3 Inferential Coherence: Classical rule applies to all same-form premises
    conj_form = LogicalForm(template="S1 & S2 & ... & Sn → Si")
    conj_form.add_instance("P&Q → P")
    conj_form.add_instance("P&Q&R → P")
    assert check_inferential_homogeneity(conj_form)


def test_example_implementation_hypothesis() -> None:
    # illustrates §4: Connectionism is coherent as an implementation theory
    hyp = ImplementationHypothesis(
        cognitive_level_architecture="Classical symbol processor",
        implementation_substrate="PDP network",
    )
    assert hyp.is_coherent()


def test_example_connectionist_arguments_classified() -> None:
    # illustrates §4 Replies: each standard pro-Connectionist argument has one of two defects
    valid_defects = {"not_intrinsic", "implementation_level"}
    for arg in CONNECTIONIST_ARGUMENTS:
        assert arg.defect in valid_defects, f"Unexpected defect for: {arg.name}"


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: Eliminativism vs. Representationalism framing (§1 Levels of explanation)
#   — philosophical taxonomy; no data structure adds insight beyond the text
# uncovered: Smolensky's sub-symbolic / conceptual level distinction (§1, §3)
#   — code would merely restate the label; the critique is argumentative, not algorithmic
# uncovered: Rumelhart & McClelland past-tense learning model (cited in §3, §4)
#   — implementation details belong in a separate concepts file for that paper
# uncovered: Boltzmann Machine weight-setting algorithm (§2 Learning)
#   — statistical learning mechanics are the implementation level, not the paper's thesis
# uncovered: Hundred-step constraint / neural timing analysis (§4)
#   — empirical/physical argument; no useful type model
# uncovered: Graph-structure / constituency confusion (§2 Part 2 (iv))
#   — argumentative; the distinction is captured by the ConnectNetwork / Symbol split above
# uncovered: Hume / Associationist historical footnote (§3 footnote 29)
#   — historical aside; philosophical not algorithmic
