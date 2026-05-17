"""
Penn & Kiparsky (2002) — "On Pāṇini and the Generative Capacity of Contextualized
Replacement Systems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── §1  Chomsky Hierarchy ──────────────────────────────────────────────────────

class LanguageClass(Enum):
    """Chomsky hierarchy: RL ⊂ CFL ⊂ CSL ⊂ UL  (§1)."""
    RL  = auto()   # regular languages          — DFA/NFA/regex
    CFL = auto()   # context-free languages     — CFG / pushdown automaton
    CSL = auto()   # context-sensitive languages
    UL  = auto()   # unrestricted languages     — Turing-complete


# Intermediate classes added post-Chomsky (§6)
class MildlyContextSensitiveClass(Enum):
    """Language classes between CFL and CSL identified in later work (§6)."""
    k_MCFL  = auto()   # k-multiple-context-free languages; k=1 is CFL
    MCTAL_k = auto()   # multiple-component tree-adjoining languages


def count_language_capacity(k_mcfl: int) -> int:
    """Return the maximum j such that C(j) is in k-MCFL  (§6).

    Each k-MCFL recognises C(j) for all j ≤ 2k and no more.
    Each MCTAG(k) recognises C(j) for all j ≤ 4k and no more.
    The Pāṇinian class includes ALL C(j), so it exceeds every MCTAL(k).
    """
    return 2 * k_mcfl   # k-MCFL bound; MCTAG(k) would return 4*k


# ── §2  Two Question Schemes for Pāṇinian Grammar ─────────────────────────────

@dataclass
class QuestionScheme:
    """Penn & Kiparsky distinguish two distinct complexity questions (§2).

    Question A: which class does the *specific* Aṣṭādhyāyī grammar belong to?
         Answer: Hyman (2007) argues RL.
    Question B: which class does the Pāṇinian *formalism* (in general) belong to?
         Answer: this paper — strictly above every MCTAL(k).
    """
    label:       str   # "A" or "B"
    description: str
    answer:      str


# ── §2  Contextualized Rewrite Rule  (the φ → ψ / λ __ ρ notation) ───────────

@dataclass
class RewriteRule:
    """A single contextualized replacement rule  φ → ψ / λ __ ρ  (§2, §3).

    The rule rewrites *redex* (phi) to *reduct* (psi) when the redex is
    immediately preceded by left_context (lambda) and followed by right_context (rho).
    Any of phi, psi, lambda, rho may be the empty string.

    Note: the rule  φ → ψ / λ __ ρ  is NOT the same as the global replacement
    λφρ → λψρ because context reuse is tracked (§3).
    """
    phi:   str   # redex    — string being replaced; paper: sthāni
    psi:   str   # reduct   — replacement string
    lam:   str   # left context  λ
    rho:   str   # right context ρ


def can_apply(rule: RewriteRule, string: str, position: int) -> bool:
    """Check whether `rule` can fire at `position` in `string`.

    Position points to the start of the potential redex (phi).
    Does NOT enforce context-reuse restrictions — see NilakanthaCondition below.
    """
    lam_start = position - len(rule.lam)
    phi_end   = position + len(rule.phi)
    rho_end   = phi_end  + len(rule.rho)
    if lam_start < 0 or rho_end > len(string):
        return False
    return (
        string[lam_start:position] == rule.lam and
        string[position:phi_end]   == rule.phi and
        string[phi_end:rho_end]    == rule.rho
    )


def apply_rule(rule: RewriteRule, string: str, position: int) -> str:
    """Apply `rule` at `position`, returning the new string."""
    return string[:position] + rule.psi + string[position + len(rule.phi):]


# ── §3  Acyclicity vs. Nīlakaṇṭhadīkṣitar's Condition ────────────────────────

@dataclass
class RuleApplicationInstance:
    """One firing of a rule during a derivation (§3).

    Used to construct the dependency partial order:
      r1 < r2  iff  the input redex of r2 overlaps at least one output char of r1.
    """
    rule:         RewriteRule
    position:     int          # start position in the string *before* this firing
    output_range: tuple[int, int]  # (start, end) in the string *after* this firing


@dataclass
class DerivationChain:
    """A totally ordered chain of rule-application instances (§3).

    Acyclicity requires that *no rule* has more than k application instances
    in any chain, for some fixed k.  Often linguists assume k=1.

    Nīlakaṇṭhadīkṣitar's condition (laks.ye laks.aṇam sakṛd eva pravartate):
      a rule cannot fire again using the *same* context (lam, rho) that it
      already consumed.  This is strictly weaker than full acyclicity when
      redex length > 1  (§4).
    """
    instances: list[RuleApplicationInstance] = field(default_factory=list)

    def violates_acyclicity(self, k: int = 1) -> bool:
        """True if any rule fires more than k times in this chain."""
        from collections import Counter
        counts: Counter[str] = Counter()
        for inst in self.instances:
            key = f"{inst.rule.phi}->{inst.rule.psi}/{inst.rule.lam}__{inst.rule.rho}"
            counts[key] += 1
            if counts[key] > k:
                return True
        return False

    def violates_nilakantha(self, inst: RuleApplicationInstance) -> bool:
        """True if adding `inst` would reuse a context already consumed by the same rule.

        Nīlakaṇṭhadīkṣitar's condition: a rule may not apply again to the same
        (lam, rho) context it has already matched (§3, §4).
        """
        for prev in self.instances:
            if (prev.rule.phi  == inst.rule.phi  and
                prev.rule.psi  == inst.rule.psi  and
                prev.rule.lam  == inst.rule.lam  and
                prev.rule.rho  == inst.rule.rho  and
                prev.position  == inst.position):   # same context position
                return True
        return False


# ── §4  Why the Two Conditions Diverge at Redex Length > 1 ───────────────────

@dataclass
class ConditionComparison:
    """Illustrates §4's central claim via the paper's concrete examples.

    When phi and psi have length 1 (and contexts don't overlap), the two
    conditions coincide.  When |phi| > 1, Nīlakaṇṭhadīkṣitar's condition
    can fail to block cyclicity that acyclicity would block.

    Paper example (§4): the three-rule system
        aa → bb / b __ a
        b  → a  / b __ a
        b  → a  / __ bb
    is cyclic under Nīlakaṇṭhadīkṣitar's condition but not under acyclicity.
    """
    rule_system: list[RewriteRule]
    test_string:  str
    acyclic_outputs:    list[str]   # reachable strings under acyclicity
    nilakantha_outputs: list[str]   # reachable strings under N.'s condition


# ── §5  Redex Length > 1 in the Aṣṭādhyāyī ───────────────────────────────────

@dataclass
class AshtadhyayiRule:
    """A named rule from the Aṣṭādhyāyī with its section number and gloss (§5)."""
    section: str    # e.g. "6.1.84"
    gloss:   str    # English gloss from Sharma (2003)
    rule:    RewriteRule
    note:    str    # commentary on length or derivational-history dependency


# Rules cited in §5 — two input elements rewritten simultaneously (6.1.84)
rule_6_1_84 = AshtadhyayiRule(
    section = "6.1.84",
    gloss   = "one comes in place of both the preceding and following (in saṃhitā)",
    rule    = RewriteRule(phi="XY", psi="Z", lam="", rho=""),   # schematic
    note    = "Redex is a 2-element sequence (pūrvaparayoh.); both are replaced simultaneously.",
)

# Optional gemination rules (8.4.46, 8.4.47) — output length 2, input length 1
rule_8_4_46 = AshtadhyayiRule(
    section = "8.4.46",
    gloss   = "A yaR sound after vowel+r+h is optionally replaced with two",
    rule    = RewriteRule(phi="C", psi="CC", lam="VRH", rho=""),  # schematic
    note    = "Output length > input length; potential self-application (arka → arkka → arkkka?).",
)

rule_8_1_1 = AshtadhyayiRule(
    section = "8.1.1",
    gloss   = "Two occur in place of one whole form (āmreḍita, meta-rule / adhikāra)",
    rule    = RewriteRule(phi="W", psi="WW", lam="", rho=""),     # schematic
    note    = "Repetition (1→2) rather than single-character replacement; scope over 14 rules.",
)


# ── §6  Count Languages and Generative Capacity ───────────────────────────────

def count_language(j: int, n: int) -> str:
    """Return the string  a1^n a2^n ... aj^n  — one element of C(j)  (§6).

    C(2) = {a^n b^n | n ≥ 0} — the archetypal non-context-free language.
    The paper proves that the Pāṇinian formalism generates all C(j).
    """
    symbols = "abcdefghijklmnopqrstuvwxyz"
    if j > len(symbols):
        raise ValueError(f"j={j} exceeds available symbols")
    return "".join(symbols[i] * n for i in range(j))


@dataclass
class PaninianSystem:
    """A contextualized replacement system (CRS) — a finite ordered list of rules (§6).

    Rules apply in order; no meta-rule beyond Nīlakaṇṭhadīkṣitar's condition.
    The derivation is non-deterministic: wherever a rule can fire, it may.
    """
    rules: list[RewriteRule]

    def language_class_lower_bound(self) -> str:
        """The paper's main result: Pāṇinian languages ⊃ all MCTAL(k)  (§6)."""
        return "strictly above every MCTAL(k) — includes all count languages C(j)"


# The paper's CRS that generates C(2) = {a^n b^n | n ≥ 0}  (§6)
#
#   S → A  /  __ (empty right context)
#   A → abA / __ (empty right context)
#   A → ab  / __ (empty right context)
#   ba → X  / __ (empty right context)
#   X  → ab / __ (empty right context)
#
# Cycles occur (ba → X → ab can re-trigger ba → X), but never with the same
# context that was already consumed, so Nīlakaṇṭhadīkṣitar's condition is satisfied.

c2_generating_system = PaninianSystem(rules=[
    RewriteRule(phi="S",  psi="A",  lam="", rho=""),
    RewriteRule(phi="A",  psi="abA", lam="", rho=""),
    RewriteRule(phi="A",  psi="ab",  lam="", rho=""),
    RewriteRule(phi="ba", psi="X",   lam="", rho=""),
    RewriteRule(phi="X",  psi="ab",  lam="", rho=""),
])


# ── §7  Disambiguation — the Aṣṭādhyāyī's Unique Property ────────────────────

@dataclass
class DisambiguationProperty:
    """Pāṇini's rule-precedence conventions yield a single derivation per sentence (§7).

    Standard Chomskyan formalisms all overgener-ate: they assign multiple derivations
    to the same string.  This is why NLP resorted to statistical / numerical methods.
    Pāṇini avoided this by encoding precedence into the rule ordering itself.

    This property is orthogonal to generative capacity and is *not* modelled in the
    CRS formalism of this paper — it is flagged as future/orthogonal work.
    """
    grammar:        str   # e.g. "Aṣṭādhyāyī"
    unique_derivation_per_sentence: bool = True
    mechanism:      str = "rule precedence and meta-conventions (adhikāra, paribhāṣā)"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_can_apply_basic() -> None:
    # Illustrates §3: a rule fires only when both contexts and redex match.
    rule = RewriteRule(phi="a", psi="b", lam="c", rho="d")
    assert can_apply(rule, "cad", 1) is True
    assert can_apply(rule, "cad", 0) is False   # wrong position
    assert can_apply(rule, "xad", 1) is False   # wrong left context


def test_example_apply_rule() -> None:
    # Illustrates §3: a → b / c __ d applied to "cad" yields "cbd".
    rule = RewriteRule(phi="a", psi="b", lam="c", rho="d")
    result = apply_rule(rule, "cad", 1)
    assert result == "cbd"


def test_example_count_language_c2() -> None:
    # Illustrates §6: C(2) contains a^n b^n strings.
    assert count_language(2, 0) == ""
    assert count_language(2, 1) == "ab"
    assert count_language(2, 3) == "aaabbb"


def test_example_count_language_c3() -> None:
    # Illustrates §6: C(3) = {a^n b^n c^n} — requires Pāṇinian or higher capacity.
    assert count_language(3, 2) == "aabbcc"


def test_example_k_mcfl_bound() -> None:
    # Illustrates §6: k-MCFL can only recognise C(j) for j ≤ 2k.
    # k=1 (plain CFL) handles up to C(2); Pāṇinian handles all C(j).
    assert count_language_capacity(1) == 2   # CFL handles C(2) but not C(3)
    assert count_language_capacity(2) == 4   # 2-MCFL handles up to C(4)


def test_example_acyclicity_check() -> None:
    # Illustrates §3: a chain where the same rule fires twice violates k=1 acyclicity.
    rule = RewriteRule(phi="a", psi="b", lam="", rho="")
    inst1 = RuleApplicationInstance(rule=rule, position=0, output_range=(0, 1))
    inst2 = RuleApplicationInstance(rule=rule, position=1, output_range=(1, 2))
    chain = DerivationChain(instances=[inst1, inst2])
    assert chain.violates_acyclicity(k=1) is True
    assert chain.violates_acyclicity(k=2) is False


def test_example_c2_system_structure() -> None:
    # Illustrates §6: the paper's five-rule system that generates C(2).
    assert len(c2_generating_system.rules) == 5
    # The system relies on cycles that satisfy Nīlakaṇṭhadīkṣitar's condition.
    lower = c2_generating_system.language_class_lower_bound()
    assert "MCTAL" in lower


def test_example_ashtadhyayi_long_redex() -> None:
    # Illustrates §5: the Aṣṭādhyāyī does use multi-character redexes.
    assert len(rule_6_1_84.rule.phi) == 2   # two elements replaced simultaneously
    assert len(rule_8_4_46.rule.psi) == 2   # output is doubled (gemination)


def test_example_question_schemes() -> None:
    # Illustrates §2: Question A (specific grammar) vs. Question B (formalism class).
    q_a = QuestionScheme(
        label="A",
        description="Which class does the Aṣṭādhyāyī itself belong to?",
        answer="RL (Hyman 2007)",
    )
    q_b = QuestionScheme(
        label="B",
        description="Which class does the Pāṇinian formalism generate in general?",
        answer="strictly above every MCTAL(k)",
    )
    assert q_a.label != q_b.label
    assert "RL" in q_a.answer
    assert "MCTAL" in q_b.answer


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proof that C(j) ∈ Pāṇinian languages for all j — the proof
#   is a mathematical existence argument; code would not add insight over the
#   5-rule example system in §6.
# uncovered: proof that Nīlakaṇṭhadīkṣitar's condition ≠ acyclicity for |φ| > 1
#   (§4) — the argument is a case analysis on partial overlaps; better captured
#   in prose than in executable code.
# uncovered: Kaplan & Kay (1994) presentation of Johnson's (1970) result — the
#   paper references it for historical context only, not as a contribution.
# uncovered: saṃhitā phonology and specific Sanskrit sandhi rules — domain-
#   specific linguistics details beyond the formal-language scope of this file.
# uncovered: paribhāṣā (meta-rules) and full adhikāra scoping — rule-scope
#   inheritance in the Aṣṭādhyāyī requires a dedicated implementation beyond
#   this paper's scope.
# uncovered: disambiguation mechanism (rule precedence yielding unique derivation)
#   — flagged in §7 as orthogonal to the generative-capacity result; no formal
#   treatment is given in the paper.
