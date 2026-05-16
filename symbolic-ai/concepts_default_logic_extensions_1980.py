"""
Reiter (1980) — "A Logic for Default Reasoning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import FrozenSet, Optional, Set

# ── Core Intuition ─────────────────────────────────────────────────────────────
# Default reasoning: "in the absence of any information to the contrary, assume…"
# Defaults fill gaps in an incomplete first-order theory.              (§1)
# Each set of default inferences produces an *extension* of the base theory.

# ── Default Rule ───────────────────────────────────────────────────────────────
# General form:  α : Mβ₁, …, Mβₙ / ω
#
#   α  = prerequisite (must be believed)
#   β  = justifications (must be consistent to assume)
#   ω  = consequent (what is believed if α holds and all βᵢ are consistent)
#
# Paper notation:  BIRD(x) : MFLY(x) / FLY(x)                        (§1.1.1, Eq. 1.1)

@dataclass(frozen=True)
class DefaultRule:
    prerequisite: str          # paper: α — antecedent condition
    justifications: tuple[str, ...]  # paper: β₁…βₙ — consistency checks (M-formulas)
    consequent: str            # paper: ω — conclusion drawn by default

    def is_normal(self) -> bool:
        # paper: normal default — justification and consequent are the same formula (§2)
        # α : Mω / ω   (single justification identical to consequent)
        return len(self.justifications) == 1 and self.justifications[0] == self.consequent

# ── Default Theory ─────────────────────────────────────────────────────────────
# A default theory Δ = (D, W) where W is first-order facts and D is a set of defaults.
# paper: "we propose a two-fold task: (1) define extensions, (2) provide proof theory"  (§1)

@dataclass
class DefaultTheory:
    defaults: list[DefaultRule] = field(default_factory=list)   # paper: D
    world: Set[str] = field(default_factory=set)                # paper: W (first-order facts)

# ── Extension of a Default Theory ────────────────────────────────────────────
# An extension E is a maximal set of beliefs produced by applying defaults
# consistently to W.  Extensions are defined as fixed points:
#
#   E = Th(W ∪ {ω : α:Mβ₁…Mβₙ/ω ∈ D, α∈E, ¬β₁∉E, …, ¬βₙ∉E})
#
# Different orderings of default application can yield different extensions.
# paper: "different applications of the defaults yield different extensions"  (§1.3)

@dataclass
class Extension:
    beliefs: Set[str] = field(default_factory=set)   # paper: E — the extension set

    def contains(self, formula: str) -> bool:
        return formula in self.beliefs

    def is_consistent_with(self, formula: str) -> bool:
        # paper: consistency check — ¬β must not be in the extension
        return f"¬{formula}" not in self.beliefs and f"-{formula}" not in self.beliefs

def apply_default(
    rule: DefaultRule,
    extension: Extension,
) -> bool:
    """Returns True if the default can fire given current extension beliefs."""
    # prerequisite α must be believed; empty string means no prerequisite (always satisfied)
    # paper: closed-world default has no prerequisite — ": M¬R(x…) / ¬R(x…)"  (§1.1.3)
    if rule.prerequisite and not extension.contains(rule.prerequisite):
        return False
    # all justifications βᵢ must be consistent (¬βᵢ not in extension)
    for justification in rule.justifications:
        if not extension.is_consistent_with(justification):
            return False
    return True

# ── Normal Default Schema ──────────────────────────────────────────────────────
# Most practical defaults have the form α : Mω / ω.                  (§2)
# Normal defaults always have *at least one* extension.
# They are used in the paper's decidable proof theory.

def make_normal_default(prerequisite: str, consequent: str) -> DefaultRule:
    # paper: "If x is a bird and it is consistent to believe that x can fly,
    #         then one may believe that x can fly"                    (§1.1.1)
    return DefaultRule(
        prerequisite=prerequisite,
        justifications=(consequent,),   # justification = consequent for normal defaults
        consequent=consequent,
    )

# ── Closed World Assumption as Default ───────────────────────────────────────
# For every relation R, the closed world default is:  : M¬R(x…) / ¬R(x…)
# paper: §1.1.3 — "if CONNECT(AC113,Van,NY) is not provable, infer its negation"

def closed_world_default(relation: str, args: tuple[str, ...]) -> DefaultRule:
    grounded = f"{relation}({', '.join(args)})"
    negated  = f"¬{grounded}"
    return DefaultRule(
        prerequisite="",        # no prerequisite — always applicable
        justifications=(negated,),
        consequent=negated,
    )

# ── Frame Default ─────────────────────────────────────────────────────────────
# For each relation R and state-transition f:
#   R(x,s) : MR(x,f(x,s)) / R(x,f(x,s))                            (§1.1.4)
# "Every action leaves every relation unaffected unless otherwise deducible."
# (Sandewall's STRIPS assumption, formalized as a default schema.)

def frame_default(relation: str, individual: str, state: str, action: str) -> DefaultRule:
    precondition = f"{relation}({individual},{state})"
    consequent   = f"{relation}({individual},{action}({individual},{state}))"
    return DefaultRule(
        prerequisite=precondition,
        justifications=(consequent,),
        consequent=consequent,
    )

# ── Multiple Extensions — Conflict ───────────────────────────────────────────
# When two defaults are mutually blocking, there are two extensions.  (§1.3)
# Example: spouse-hometown vs employer-hometown for Mary.
# One can derive Toronto or Vancouver but not both simultaneously.

@dataclass
class ConflictingDefaults:
    """Illustrates §1.3: two conflicting normal defaults that produce separate extensions."""
    d1: DefaultRule   # paper: "assume hometown = spouse's city"
    d2: DefaultRule   # paper: "assume hometown = employer's city"

    def compute_extensions(self, base_facts: Set[str]) -> list[Extension]:
        ext1 = Extension(beliefs=base_facts | {self.d1.consequent})
        ext2 = Extension(beliefs=base_facts | {self.d2.consequent})
        # Extensions are incompatible; d1's consequent blocks d2 in ext1 and vice versa.
        return [ext1, ext2]

# ── Nonmonotonicity of Default Logic ─────────────────────────────────────────
# Adding ¬α to W can invalidate an extension that included ω.        (§1.2)
# Example: theory {:MA/B} has B as belief.  Adding ¬A removes B from extensions.

def default_reasoning_is_nonmonotonic(
    base_world: Set[str],
    default: DefaultRule,
    new_fact: str,
) -> tuple[bool, bool]:
    # Returns (B in extension before, B in extension after adding new_fact).
    ext_before = Extension(beliefs=base_world.copy())
    fired_before = apply_default(default, ext_before)
    if fired_before:
        ext_before.beliefs.add(default.consequent)

    ext_after = Extension(beliefs=base_world | {new_fact})
    fired_after = apply_default(default, ext_after)
    if fired_after:
        ext_after.beliefs.add(default.consequent)

    return (
        ext_before.contains(default.consequent),
        ext_after.contains(default.consequent),
    )

# ── Belief Revision: Dependency Tracking ─────────────────────────────────────
# With each derived belief, record which defaults were used.          (§1.2)
# If new observations invalidate a default's justification, the belief is retracted.
# paper: "record, with each derived belief, the default assumptions made in deriving it"

@dataclass
class BeliefWithSupport:
    formula: str
    supporting_defaults: list[DefaultRule]   # paper: the default chain that produced this belief

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_bird_default() -> None:
    # Illustrates §1.1.1: BIRD(x) : MFLY(x) / FLY(x)
    d = make_normal_default("BIRD(tweety)", "FLY(tweety)")
    assert d.is_normal()
    ext = Extension(beliefs={"BIRD(tweety)"})
    assert apply_default(d, ext)
    ext.beliefs.add(d.consequent)
    assert ext.contains("FLY(tweety)")

def test_example_penguin_blocks_default() -> None:
    # Illustrates §1.1.1: exception PENGUIN(x) ⊃ ¬FLY(x) blocks the default.
    d = make_normal_default("BIRD(tweety)", "FLY(tweety)")
    ext = Extension(beliefs={"BIRD(tweety)", "PENGUIN(tweety)", "¬FLY(tweety)"})
    assert not apply_default(d, ext)   # justification FLY(tweety) inconsistent with ¬FLY(tweety)

def test_example_normal_default_form() -> None:
    # Illustrates §2: normal default has justification equal to consequent.
    normal = make_normal_default("P(a)", "Q(a)")
    assert normal.is_normal()
    non_normal = DefaultRule("P(a)", ("R(a)",), "Q(a)")
    assert not non_normal.is_normal()

def test_example_closed_world_default() -> None:
    # Illustrates §1.1.3: closed world default for airline connections.
    d = closed_world_default("CONNECT", ("AC113", "Van", "NY"))
    ext = Extension(beliefs=set())   # no CONNECT facts known
    assert apply_default(d, ext)
    ext.beliefs.add(d.consequent)
    assert ext.contains("¬CONNECT(AC113, Van, NY)")

def test_example_nonmonotonic_extension() -> None:
    # Illustrates §1.2: adding ¬A removes B from the extension.
    d = DefaultRule(prerequisite="", justifications=("A",), consequent="B")
    base: Set[str] = {"A"}   # A is known → consistent to assume A → derive B
    had_b, lost_b = default_reasoning_is_nonmonotonic(base, d, "¬A")
    assert had_b        # B was believed
    assert not lost_b   # B no longer believed after ¬A added

def test_example_conflicting_defaults() -> None:
    # Illustrates §1.3: two extensions for hometown problem.
    d1 = make_normal_default("SPOUSE(Mary,Tom)", "hometown(Mary)=Toronto")
    d2 = make_normal_default("EMPLOYER(Mary,VC)", "hometown(Mary)=Vancouver")
    conflict = ConflictingDefaults(d1, d2)
    facts: Set[str] = {"SPOUSE(Mary,Tom)", "EMPLOYER(Mary,VC)"}
    exts = conflict.compute_extensions(facts)
    assert len(exts) == 2
    assert any(e.contains("hometown(Mary)=Toronto") for e in exts)
    assert any(e.contains("hometown(Mary)=Vancouver") for e in exts)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal fixed-point definition of extensions — requires first-order theorem-prover closure; intractable to model faithfully
# uncovered: complete proof theory for normal defaults — detailed proof procedure; algorithmic but lengthy
# uncovered: interface with resolution theorem prover — implementation detail beyond paper's main conceptual contribution
# uncovered: semi-normal defaults (intermediate between normal and arbitrary) — minor variant, adding little conceptual new material here
# uncovered: criteria for belief revision — specific conditions in §3; largely repetitive of extension and consistency machinery already covered
