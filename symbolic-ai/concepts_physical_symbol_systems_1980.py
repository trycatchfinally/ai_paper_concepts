"""
Allen Newell (1980) — "Physical Symbol Systems"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Sequence

# ── Symbol and Expression ──────────────────────────────────────────────────────

Symbol = str   # paper: a physical token that is a component of an expression (§2)

@dataclass
class Expression:
    """
    A configuration of symbols. Newell's definition: an expression is an entity
    composed of symbols — the basic data structure of a physical symbol system.
    Expressions can themselves serve as components (i.e. they can be nested / pointed to).
    """
    components: list[Symbol | "Expression"] = field(default_factory=list)
    # paper: expressions designate objects — they can 'point to' other expressions or symbols

    def designates(self, target: "Expression | Symbol") -> bool:
        """
        Designation: an expression can be used to gain access to a designated entity.
        Left as a stub — the paper treats this as a primitive relationship, not an algorithm.
        """
        return False  # stub; implementation is domain-specific; designation is definitional in PSS

# ── Physical Symbol System ─────────────────────────────────────────────────────

@dataclass
class PhysicalSymbolSystem:
    """
    Six capabilities that jointly define a PSS (Newell §2, the 'six processes'):
      1. create — create new symbol structures
      2. modify — modify symbol structures
      3. destroy — destroy symbol structures
      4. copy — copy symbol structures
      5. read  — access a symbol structure via designation
      6. write — use an expression to name / create new designations

    The system has a memory of expressions and a process that operates over them.
    """
    memory: dict[Symbol, Expression] = field(default_factory=dict)  # stored expressions

    def create(self, name: Symbol, expr: Expression) -> None:
        """Process 1: create a new symbol structure in memory."""
        self.memory[name] = expr

    def modify(self, name: Symbol, index: int, new_component: Symbol | Expression) -> None:
        """Process 2: modify a component of an existing expression."""
        self.memory[name].components[index] = new_component

    def destroy(self, name: Symbol) -> None:
        """Process 3: remove a symbol structure from memory."""
        del self.memory[name]

    def copy(self, source: Symbol, dest: Symbol) -> None:
        """Process 4: copy a symbol structure to a new name."""
        import copy
        self.memory[dest] = copy.deepcopy(self.memory[source])

    def read(self, name: Symbol) -> Expression | None:
        """Process 5: retrieve a symbol structure via its name (designation)."""
        return self.memory.get(name)

    def write(self, name: Symbol, expr: Expression) -> None:
        """Process 6: same shape as create; distinguishes 'using a name' from creating one."""
        self.memory[name] = expr

# ── Physical Symbol System Hypothesis ─────────────────────────────────────────

@dataclass
class PSSHypothesis:
    """
    The central empirical claim of the paper (Newell & Simon 1976, restated here):
    'A physical symbol system has the necessary and sufficient means for general
    intelligent action.'

    This is a scientific hypothesis, not a logical necessity. It asserts that:
    - Necessity: any system exhibiting general intelligence IS a PSS (humans included).
    - Sufficiency: any PSS, suitably organised, CAN exhibit general intelligence.
    """
    necessary: bool = True     # every intelligent system is a PSS
    sufficient: bool = True    # every (suitably organised) PSS can be intelligent
    note: str = (
        "Newell explicitly frames this as analogous to cell doctrine in biology or "
        "germ theory in medicine — a broad orienting hypothesis, not a proof"
    )

# ── Constraints on Mind ────────────────────────────────────────────────────────

@dataclass
class MindConstraint:
    """
    Newell's 'baker's dozen' constraints on mind (§1.1, Figure 1).
    Each constraint is either a generator (can produce candidate systems) or
    primarily a test (can only filter, not generate).
    """
    label: str
    is_generator: bool    # True if the constraint provides a constructive class to search over
    notes: str = ""

MIND_CONSTRAINTS: Sequence[MindConstraint] = [
    MindConstraint("behave as (almost) arbitrary function of environment (universality)",
                   True,  "core: digital computers satisfy this"),
    MindConstraint("operate in real time",
                   False, "test only — no known constructive basis"),
    MindConstraint("exhibit rational / effective adaptive behavior",
                   True),
    MindConstraint("use vast amounts of knowledge",
                   True,  "motivates knowledge-representation research"),
    MindConstraint("behave robustly in face of error / unknown",
                   False, "test only; brittle degradation is the known failure mode"),
    MindConstraint("use symbols and abstractions",
                   True,  "the PSS constraint — primary generator in Newell's scheme"),
    MindConstraint("use natural language",
                   True,  "generative grammars provide a constructive basis"),
    MindConstraint("exhibit self-awareness / sense of self",
                   False, "hard to operationalize"),
    MindConstraint("learn from environment",
                   False, "test only; no general constructive characterization"),
    MindConstraint("acquire capabilities through development",
                   False, "test only"),
    MindConstraint("arise through evolution",
                   False, "generates huge diversity, not specifically mind-like systems"),
    MindConstraint("realizable in the brain as physical system",
                   True,  "neurophysiology constraint"),
    MindConstraint("realizable as a physical system",
                   True,  "most general physical realizability"),
]

# ── Symbol System as Theory of Mind ───────────────────────────────────────────

@dataclass
class CognitiveScientistPosition:
    """
    Newell's framing of the disciplinary landscape (§1.1):
    different groups of scientists each take one constraint as their generator.
    The PSS hypothesis argues that the symbol constraint is the most productive generator.
    """
    discipline: str
    primary_constraint: str
    generator_or_test: str   # "generator" | "test"

DISCIPLINARY_MAP: Sequence[CognitiveScientistPosition] = [
    CognitiveScientistPosition("Artificial Intelligence",
                               "use symbols and abstractions", "generator"),
    CognitiveScientistPosition("Linguistics",
                               "use natural language", "generator"),
    CognitiveScientistPosition("Neurophysiology",
                               "realizable in the brain", "generator/test"),
    CognitiveScientistPosition("Evolutionary biology / sociobiology",
                               "arise through evolution", "test (too unconstrained)"),
    CognitiveScientistPosition("Ashby / general systems",
                               "realizable as any physical system", "generator (too broad)"),
]

# ── Production Systems as PSS Instance ────────────────────────────────────────

@dataclass
class ProductionRule:
    """
    Production systems (Newell 1973) are Newell's preferred PSS instantiation.
    Each rule is a condition–action pair over the working memory (symbol structures).
    """
    condition: str    # pattern to match against working memory (paper: LHS)
    action: str       # symbol operations to perform when condition matches (paper: RHS)

@dataclass
class ProductionSystem:
    """
    A PSS whose process is a conflict-resolution cycle over a set of production rules.
    Conflict resolution: when multiple conditions match, select one rule to fire.
    """
    rules: list[ProductionRule] = field(default_factory=list)
    working_memory: list[str]   = field(default_factory=list)

    def match(self) -> list[ProductionRule]:
        """Return rules whose conditions appear in working memory."""
        return [r for r in self.rules if r.condition in self.working_memory]

    def fire(self, rule: ProductionRule) -> None:
        """Apply a rule's action — stub; actual effect is symbol-structure manipulation."""
        ...

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_pss_create_read() -> None:
    # basic symbol system memory operations
    pss = PhysicalSymbolSystem()
    expr = Expression(["cat", "sat"])
    pss.create("s1", expr)
    assert pss.read("s1") is not None
    assert pss.read("s1") is expr

def test_example_pss_copy_modify() -> None:
    pss = PhysicalSymbolSystem()
    pss.create("a", Expression(["x", "y"]))
    pss.copy("a", "b")
    pss.modify("b", 0, "z")
    # a and b are distinct after copy
    assert pss.read("a") is not pss.read("b")

def test_example_mind_constraints_generators() -> None:
    # at least the PSS (symbol) constraint is a generator
    generators = [c for c in MIND_CONSTRAINTS if c.is_generator]
    symbol_constraints = [c for c in generators if "symbols" in c.label]
    assert len(symbol_constraints) == 1

def test_example_production_match() -> None:
    ps = ProductionSystem(
        rules=[
            ProductionRule("hungry", "seek-food"),
            ProductionRule("tired", "seek-rest"),
        ],
        working_memory=["hungry", "alert"],
    )
    matched = ps.match()
    assert len(matched) == 1
    assert matched[0].action == "seek-food"

def test_example_pss_hypothesis_structure() -> None:
    h = PSSHypothesis()
    assert h.necessary and h.sufficient
    assert "germ" in h.note   # confirms the analogy Newell draws

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full formal definition of 'symbol' at the physical level — Newell
#            gives a philosophical-scientific argument, not an algorithm; proof sketch only
# uncovered: universality argument (Turing equivalence) — a mathematical existence proof;
#            code would not add insight beyond the stub designation() method
# uncovered: discussion of Lisp as an approximate pure symbol system — textual argument,
#            not a formal structure
# uncovered: detailed survey of evidence for PSS in cognitive psychology experiments —
#            citation-based; not a computational structure
# uncovered: Simon's parallel paper at the same conference — cited here but a separate work
