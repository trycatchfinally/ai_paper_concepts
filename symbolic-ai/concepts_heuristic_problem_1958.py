"""
Simon & Newell (1958) — "Heuristic Problem Solving: The Next Advance in Operations Research"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Well-Structured vs Ill-Structured Problems ───────────────────────────────
# Paper §"The Distinction": the central taxonomy of the talk.
# Well-structured (WS): numerical variables, explicit objective function, known
#   algorithms (linear programming, calculus of variations, Monte Carlo, etc.)
# Ill-structured (IS): symbolic/verbal variables, vague or nonquantitative goals,
#   NO known algorithms — the space of most important executive decisions.
# Operations research had only covered WS problems through 1957; the talk
# argues heuristic methods are about to extend science to IS problems.

class ProblemStructure(str, Enum):
    WELL_STRUCTURED = "well-structured"   # §Distinction: numerical, algorithmic
    ILL_STRUCTURED  = "ill-structured"    # §Distinction: symbolic, heuristic


@dataclass
class Problem:
    """
    A problem as defined in §The Distinction.
    well_defined_vars: True if variables are numerical (scalar/vector).
    objective_fn:      String description of objective; empty string = vague/nonexistent.
    has_algorithm:     True if a known computational procedure exists for solving it.
    """
    name:             str
    structure:        ProblemStructure
    well_defined_vars: bool   # True = numerical; False = symbolic/verbal
    objective_fn:     str     # paper: "maximization of profit" or "" if nonquantitative
    has_algorithm:    bool    # True = LP, calculus etc. applicable

    def can_use_operations_research(self) -> bool:
        """
        Pre-1957 operations research applicability criterion (§The Distinction).
        OR tools only apply to problems with all three WS properties.
        """
        return self.well_defined_vars and bool(self.objective_fn) and self.has_algorithm


# ── Algorithmic vs Heuristic Problem Solving ──────────────────────────────────
# §"The Theory": key distinction between two modes of problem solving.
# ALGORITHMIC: guaranteed to find a solution if one exists; may be slow;
#              applies when the problem is well-structured.
# HEURISTIC:   no guarantee of finding the optimal or any solution;
#              uses rules of thumb, selective search, pattern recognition;
#              applies when no algorithm exists — the IS case.
# Paper's claim: "we now have the elements of a theory of heuristic
# (as contrasted with algorithmic) problem solving."

class SolvingMode(str, Enum):
    ALGORITHMIC = "algorithmic"   # complete search; guaranteed if finite
    HEURISTIC   = "heuristic"     # selective search; no optimality guarantee

@dataclass
class Heuristic:
    """
    A rule of thumb that selects promising directions of search (§Theory).
    Heuristics are not guaranteed to find a solution — they reduce search cost
    by pruning the space, at the risk of missing solutions or optima.
    """
    name:        str
    description: str   # natural language specification of the heuristic
    domain:      str   # e.g. "theorem-proving", "chess", "scheduling"


# ── Logic Theory Machine (Logic Theorist) ─────────────────────────────────────
# §"The Theory": the primary existence proof for heuristic problem solving.
# Program written by Newell, Shaw & Simon at RAND/CMU.
# Task: prove mathematical theorems in Russell & Whitehead's Principia Mathematica.
# NOT verification (trivial algorithm exists) but DISCOVERY/PROOF SEARCH.
# Heuristics used: working backwards, similarity of expressions, substitution.
# Paper: "these machines learn to improve their performance … by reprogramming
# themselves in ways that parallel at least some human learning procedures."

@dataclass
class LogicTheorist:
    """
    Conceptual model of the Logic Theory Machine (§Theory).
    axioms:   the base logical truths from which proofs are constructed.
    theorems: truths proved so far — grown by the proof procedure.
    heuristics: selective rules guiding proof search (not exhaustive).
    """
    axioms:     list[str]
    theorems:   list[str] = field(default_factory=list)
    heuristics: list[Heuristic] = field(default_factory=list)

    def attempt_proof(self, target: str) -> bool:
        """
        Heuristically search for a proof of target (§Theory).
        True if the target can be derived from axioms + proved theorems.
        No completeness guarantee — may fail even when a proof exists.
        (Simplified: checks direct membership rather than full inference.)
        """
        return target in self.axioms or target in self.theorems

    def learn_theorem(self, result: str) -> None:
        """
        Extend the theorem store — enables subsequent proofs to build on past results
        (§Theory: "machines learn to improve their performance").
        """
        if result not in self.theorems:
            self.theorems.append(result)


# ── Human Parallel: Simulating Cognition ────────────────────────────────────
# §"The Theory": heuristic programs are simultaneously:
#   (1) tools for solving IS problems computationally
#   (2) models of how humans solve IS problems
# "The program … is also being used to predict the behavior of humans when
# solving such problems." — dual scientific purpose.
# This identifies the paper as the founding document of cognitive simulation.

@dataclass
class HeuristicProgram:
    """
    A computer program implementing heuristic problem solving (§Theory).
    task_domain: the problem class (chess, theorem-proving, design, etc.)
    heuristics:  selective search rules — parallel to human judgment.
    learns:      True if the program reprograms itself from experience (§Theory).
    Models both the computational tool and the human cognitive process.
    """
    task_domain: str
    heuristics:  list[Heuristic]
    learns:      bool   # paper: "within limits, these machines learn"

    def solves_mode(self) -> SolvingMode:
        """
        Heuristic programs operate in heuristic mode, not algorithmic (§Theory).
        They are applicable precisely where algorithms do not exist.
        """
        return SolvingMode.HEURISTIC


# ── 1957 State of the Art and Predictions ────────────────────────────────────
# §"Present and Future": Simon's bold ten-year predictions from 1957.
# Four concrete claims about what computers would do within ten years of 1957:
#   1. World chess champion (achieved ~1997 — 40 years later).
#   2. Prove an important new mathematical theorem.
#   3. Write music accepted by critics as aesthetically valuable.
#   4. Most psychology theories would take the form of computer programs.
# Paper's broader thesis: the range of problems machines handle "will be
# coextensive with the range to which the human mind has been applied."

class Prediction1957(str, Enum):
    """
    Simon's ten-year predictions announced at the 1957 ORSA banquet (§Future).
    Historical note: predictions 1 and 4 were fulfilled; 2 partially (AI proofs
    of novel theorems came much later); 3 debated.
    """
    CHESS_CHAMPION    = "world-chess-champion"   # within 10 years (achieved ~1997)
    MATH_THEOREM      = "new-math-theorem"        # important discovery
    MUSIC_COMPOSITION = "aesthetic-music"          # accepted by critics
    PSYCH_PROGRAMS    = "psychology-as-programs"   # most theories as computer programs


# ── Division of Labor Analogy ────────────────────────────────────────────────
# §Introduction: the paper opens with Adam Smith → Prony → Babbage lineage.
# Prony organized logarithm computation using Adam Smith's division of labor.
# Babbage saw machines could replace the human clerks in Prony's assembly line.
# The analogy: just as machines replaced PHYSICAL labor in the industrial
# revolution, heuristic machines will replace INTELLECTUAL labor in IS domains.
# Paper: "the heuristic problem solving revolution will force man to consider
# his role in a world in which his intellectual power … [is] outstripped."

@dataclass
class DivisionOfLaborAnalogy:
    """
    Historical argument linking division of labor → mechanization (§Introduction).
    Smith → Prony → Babbage is the canonical example of mechanizing cognitive work.
    """
    domain:          str    # "logarithm-tables", "chess", "theorem-proving"
    human_role:      str    # what humans did before mechanization
    machine_role:    str    # what machines can now do
    is_intellectual: bool   # True if the replaced labor is intellectual (IS domain)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_well_structured_problem() -> None:
    # §Distinction: linear programming is a WS problem — all three criteria met
    lp = Problem(
        name="production-scheduling",
        structure=ProblemStructure.WELL_STRUCTURED,
        well_defined_vars=True,
        objective_fn="minimize-cost",
        has_algorithm=True,
    )
    assert lp.can_use_operations_research()


def test_example_ill_structured_problem() -> None:
    # §Distinction: organizational design is IS — symbolic, vague goal, no algorithm
    org = Problem(
        name="organizational-design",
        structure=ProblemStructure.ILL_STRUCTURED,
        well_defined_vars=False,
        objective_fn="",  # vague: "effectiveness"
        has_algorithm=False,
    )
    assert not org.can_use_operations_research()


def test_example_logic_theorist_learns() -> None:
    # §Theory: Logic Theorist builds up theorem store from which further proofs follow
    lt = LogicTheorist(
        axioms=["P1", "P2"],
        heuristics=[Heuristic("working-backwards", "start from goal and work backward", "theorem-proving")],
    )
    lt.learn_theorem("T1")
    assert lt.attempt_proof("T1")
    assert not lt.attempt_proof("T2")   # not yet proved


def test_example_heuristic_not_algorithmic() -> None:
    # §Theory: programs for IS problems use heuristic mode
    h = Heuristic("similarity", "prefer expressions syntactically similar to goal", "theorem-proving")
    prog = HeuristicProgram("theorem-proving", [h], learns=True)
    assert prog.solves_mode() == SolvingMode.HEURISTIC


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Babbage/Prony historical narrative (§Introduction) — Adam Smith's
#            division of labor inspiration for mechanizing log tables; literary
#            argument, not a structural concept
# uncovered: Selfridge & Dinneen letter-recognition program (§Theory) — early
#            pattern recognition work cited as a parallel example; not detailed here
# uncovered: atomic energy parallel (§Future) — analogy between power generation
#            (economic threshold) and heuristic computing (technical feasibility);
#            the argument is rhetorical, not structural
# uncovered: the 1957 predictions timing/accuracy (§Future) — chess (40 years late),
#            mathematics (deep theorems came later), music (ongoing debate);
#            historical outcomes are commentary, not concepts
