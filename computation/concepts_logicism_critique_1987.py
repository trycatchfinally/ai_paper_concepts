"""
Drew McDermott (1987) — "A Critique of Pure Reason"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

# ── The Logicist Position ──────────────────────────────────────────────────────

@dataclass
class LogicistManifesto:
    """
    McDermott's reconstruction of the 'logicist' position (§ The logicist argument),
    rooted in Hayes's Naive Physics Manifesto (1978, finally published in Hobbs & Moore 1985).

    The argument proceeds in four steps:
    1. Programs must be based on lots of knowledge.
    2. That knowledge must be represented somehow.
    3. We should write down the knowledge *before* writing programs ('free from exigencies of hacking').
    4. First-order logic (Tarskian semantics) is the right notation.

    Unspoken premise (McDermott's diagnosis): much human reasoning is essentially deductive.
    """
    step_1: str = "programs must be based on large amounts of knowledge"
    step_2: str = "knowledge must be represented explicitly in the program"
    step_3: str = (
        "write down commonsense knowledge first, before writing programs, "
        "to avoid oversimplification under programming pressure"
    )
    step_4: str = (
        "first-order logic with Tarskian semantics is the only viable notation — "
        "syntax is unimportant; Tarskian semantics has no rival candidate"
    )
    unspoken_premise: str = (
        "a significant portion of commonsense inference is deductive — "
        "without this, writing down facts regardless of use is groundless"
    )
    mcdermott_verdict: str = (
        "the unspoken premise is erroneous; most commonsense inference is non-deductive"
    )

# ── Inference Taxonomy ─────────────────────────────────────────────────────────

class InferenceType(Enum):
    DEDUCTIVE      = "deductive"       # logically valid; conclusion follows necessarily
    ABDUCTIVE      = "abductive"       # inference to best explanation (Peirce)
    PLANNING       = "planning"        # adopt a plan; cannot prove it will work
    DEFAULT        = "default"         # assume typical case unless contradicted

@dataclass
class InferenceExample:
    """
    Concrete example used by McDermott to argue inference types matter (§ Defending deduction).
    """
    description: str
    inference_type: InferenceType
    mcdermott_note: str

INFERENCE_EXAMPLES: Sequence[InferenceExample] = [
    InferenceExample(
        "water flows from a tilted cup; this cup is tilted; therefore water flows",
        InferenceType.DEDUCTIVE,
        "appears deductive but Hayes's own axioms don't deliver a valid proof (§ Defending deduction)",
    ),
    InferenceExample(
        "empty soda cup that was full; infer wife drank it",
        InferenceType.ABDUCTIVE,
        "'inference to best explanation' — not a deduction; only a Sherlock-Holmes-style abduction",
    ),
    InferenceExample(
        "adopt a plan to achieve a goal; cite 10 ways it might fail but proceed anyway",
        InferenceType.PLANNING,
        "real planning (and replanning during execution) is incompatible with proof-of-correctness model",
    ),
    InferenceExample(
        "bath overflows when tap runs long enough (Hayes liquid axioms)",
        InferenceType.DEDUCTIVE,
        "Hayes's two-step argument looks like beautiful short proofs but relies on hidden assumptions",
    ),
]

# ── Defenses of Logicism and Rebuttals ────────────────────────────────────────

@dataclass
class LogicistDefense:
    """
    Each of the six defenses of the logicist position that McDermott surveys and
    refutes (§ sections titled after each defense).
    """
    name: str
    statement: str
    mcdermott_rebuttal: str

LOGICIST_DEFENSES: Sequence[LogicistDefense] = [
    LogicistDefense(
        "idealization",
        "View deductive formulations as useful idealizations of real problems.",
        "Idealizations can be apt (ignoring a bribe in chess) or deeply askew. "
        "The danger: the idealized domain misses key real-world concepts entirely, "
        "and the coverage logicists expect is not available from an idealization.",
    ),
    LogicistDefense(
        "vocabulary",
        "Choose predicates freely — e.g. should-do(agent, plan) instead of provably-achieves(plan).",
        "Broadening vocabulary has not helped in practice. It either trivializes the problem "
        "(possible-diagnosis replaces diagnosis, losing all the hard work) or creates "
        "easy problems that dodge the actual inference challenge.",
    ),
    LogicistDefense(
        "queen of the sciences",
        "Abduction and other non-deductive inference can be cast as deduction at a meta-level; "
        "deduction is the centre of a grand theory of reasoning.",
        "Casting abduction as 'finding premises for an observed conclusion' is not helpful "
        "because there are infinitely many such premises — we need selection criteria that "
        "are themselves non-deductive.",
    ),
    LogicistDefense(
        "metatheory",
        "Posit deductive metatheories that reason about when object-level theories fail.",
        "Metatheories push the non-deductive problem up one level; they do not eliminate it.",
    ),
    LogicistDefense(
        "deducto-technology",
        "Logic programming (Prolog) shows realistic inference problems can be seen as deductive.",
        "Logic programming is not logic — Prolog's SLD resolution is a commitment to a fixed "
        "search strategy with the closed-world assumption. Mistaking it for pure deduction "
        "is the confusion McDermott warns against.",
    ),
    LogicistDefense(
        "nonmonotonic",
        "Extend classical logic with defeasible conclusions (e.g. default logic, circumscription).",
        "Nonmonotonic formalisms are valuable but do not rescue the core logicist claim: "
        "they are still symbolic, formal systems whose adequacy for commonsense reasoning "
        "remains unproven, and their computational cost is severe.",
    ),
]

# ── Data Dependencies (Doyle 1979) ────────────────────────────────────────────

@dataclass
class Justification:
    """
    Truth-Maintenance System (TMS) / data-dependency model (Doyle 1979) cited by McDermott
    (§ Defending deduction): a program may use any method to reach a conclusion but should
    record the premises that justify it, so that premise retraction propagates.
    """
    conclusion: str
    supporting_premises: list[str] = field(default_factory=list)
    valid: bool = True

    def retract_premise(self, premise: str) -> None:
        """Remove a premise; invalidate the conclusion if it was the only support."""
        if premise in self.supporting_premises:
            self.supporting_premises.remove(premise)
        if not self.supporting_premises:
            self.valid = False

# ── Naive Physics Formalization Attempt ───────────────────────────────────────

@dataclass
class NaivePhysicsAxiom:
    """
    An axiom in the style of Hayes's Liquids paper (referenced throughout McDermott §).
    McDermott's point: what can actually be written down as axioms is 'fairly puny' —
    the axiom set invariably falls far short of capturing real commonsense knowledge.
    """
    domain: str            # e.g. "liquids", "space", "time"
    predicate: str         # logical predicate name
    informal_content: str  # what the axiom is supposed to capture
    mcdermott_verdict: str # how well the formalisation succeeds

SAMPLE_LIQUID_AXIOMS: Sequence[NaivePhysicsAxiom] = [
    NaivePhysicsAxiom(
        "liquids",
        "filling(container, liquid, time)",
        "water accumulates in a container when a falling-history enters its top",
        "the 'beautiful proof' of bath overflow relies on steps that are not valid deductions",
    ),
    NaivePhysicsAxiom(
        "liquids",
        "leaving(container, liquid, time)",
        "liquid leaves a container when the container is tilted",
        "the proof requires an assumption P, no-contradiction => conclude P, which is invalid in deduction",
    ),
]

# ── Constructive Suggestion ────────────────────────────────────────────────────

@dataclass
class McDermottSuggestion:
    """
    McDermott ends with a partial positive: use logicist idealizations as a design aid
    (generate ontology and vocabulary) without expecting them to carry the full
    inferential load (§ closing paragraph, implicit in the paper).
    """
    use_axioms_for: str = (
        "ontology design and vocabulary commitment — articulate what entities and "
        "predicates the domain contains"
    )
    do_not_rely_on_axioms_for: str = (
        "full coverage of commonsense inference — the inferential work "
        "requires non-deductive mechanisms (algorithms, heuristics, analogy)"
    )

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_all_defenses_have_rebuttals() -> None:
    for defense in LOGICIST_DEFENSES:
        assert len(defense.mcdermott_rebuttal) > 0, f"missing rebuttal for: {defense.name}"

def test_example_most_inference_examples_nondeductive() -> None:
    non_deductive = [e for e in INFERENCE_EXAMPLES
                     if e.inference_type != InferenceType.DEDUCTIVE]
    deductive     = [e for e in INFERENCE_EXAMPLES
                     if e.inference_type == InferenceType.DEDUCTIVE]
    # McDermott's claim: most are non-deductive
    assert len(non_deductive) >= len(deductive)

def test_example_data_dependency_retraction() -> None:
    j = Justification("wife_drank_soda", supporting_premises=["cup_was_full", "wife_was_home"])
    assert j.valid
    j.retract_premise("cup_was_full")
    assert j.valid   # still one premise left
    j.retract_premise("wife_was_home")
    assert not j.valid   # no premises remain; conclusion is retracted

def test_example_logicist_manifesto_has_unspoken_premise() -> None:
    m = LogicistManifesto()
    assert "non-deductive" in m.mcdermott_verdict
    assert "deductive" in m.unspoken_premise   # the premise asserts much reasoning is deductive

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Hayes's Liquids axioms in full formal notation (§ cited in Hobbs & Moore 1985)
#            — the actual predicate-calculus encoding; would require a logic interpreter
#            and is not the paper's contribution (McDermott only analyses them critically)
# uncovered: AM (Lenat 1982) and why it was not a deductive program — mentioned as evidence
#            for the vocabulary defense's failure; a separate paper's internal design
# uncovered: formal treatment of nonmonotonic logic (circumscription, default logic) —
#            referenced as 'known' extensions; formalising them is outside this paper's scope
# uncovered: Rosenschein (1981) planning-as-theorem-proving framework — cited as example
#            of logicist planning; its formal details are in that separate paper
