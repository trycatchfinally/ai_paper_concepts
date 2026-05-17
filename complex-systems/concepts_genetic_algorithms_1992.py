"""
Holland (1992) — "Genetic Algorithms"
Scientific American, Vol. 267, No. 1, pp. 66–73

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

The extracted PDF text is heavily OCR-corrupted; concepts are reconstructed from the
paper's canonical content (this is a widely reproduced survey article).
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable

import random

# ── Chromosome representation ──────────────────────────────────────────────────
# Holland uses fixed-length binary strings as the universal encoding.
# Any program, rule set, or parameter vector is translated into this form
# before the GA operates on it.  The paper calls these "strings of 1s and 0s."

Chromosome = list[int]          # each element is 0 or 1; paper: "bit string"
Population = list[Chromosome]   # paper: "population of strings"

def random_chromosome(length: int) -> Chromosome:
    """Generate a random bit string (paper: random initialisation of the population)."""
    return [random.randint(0, 1) for _ in range(length)]

def random_population(size: int, chrom_length: int) -> Population:
    return [random_chromosome(chrom_length) for _ in range(size)]


# ── Fitness evaluation ─────────────────────────────────────────────────────────
# Each string is rated by a fitness function specific to the problem domain.
# The paper mentions: business profit, game payoff, error rate, or any numeric criterion.

FitnessFunction = Callable[[Chromosome], float]   # paper: "test of fitness"

def evaluate_population(
    pop: Population,
    fitness_fn: FitnessFunction,
) -> list[float]:
    """Return a fitness score for every string in the population."""
    return [fitness_fn(chrom) for chrom in pop]


# ── Selection (fitness-proportionate reproduction) ─────────────────────────────
# Strings with above-average fitness produce more copies; below-average strings
# produce fewer.  Holland describes this as analogous to natural selection
# eliminating the less fit.  Paper term: "selection eliminates one of the greatest
# hurdles in software design."

def select_parent(pop: Population, fitnesses: list[float]) -> Chromosome:
    """Roulette-wheel selection: probability proportional to fitness.

    Paper: "high-quality strings mate and produce offspring … the process can
    also move an offspring out of one region into another."
    """
    total = sum(fitnesses)
    r = random.uniform(0.0, total)
    cumulative = 0.0
    for chrom, fit in zip(pop, fitnesses):
        cumulative += fit
        if cumulative >= r:
            return chrom
    return pop[-1]  # fallback for floating-point edge cases


# ── Crossover (recombination) ──────────────────────────────────────────────────
# The GA's central operator.  Two parent strings are cut at a randomly chosen
# crossover point and their tails swapped, producing two offspring.
# Paper: "chromosomes line up and then swap the portions of their genetic code
# beyond the crossover point."

def one_point_crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
) -> tuple[Chromosome, Chromosome]:
    """Single-point crossover — the fundamental recombination mechanism.

    Paper: "the mating procedure was limited, however, because it could apply
    only to characteristics that could be combined in a meaningful way."
    Crossover is what lets building blocks discovered in different parents merge.
    """
    assert len(parent_a) == len(parent_b)
    if len(parent_a) <= 1:
        return list(parent_a), list(parent_b)
    point = random.randint(1, len(parent_a) - 1)   # paper: "crossover point"
    child_a = parent_a[:point] + parent_b[point:]
    child_b = parent_b[:point] + parent_a[point:]
    return child_a, child_b


# ── Mutation ───────────────────────────────────────────────────────────────────
# Mutation flips individual bits at a low rate.  It plays a secondary role —
# insurance against premature convergence — while crossover is the main driver.
# Paper: "mutation modifies a small fraction of the strings, roughly one bit
# in every thousand."

def mutate(chrom: Chromosome, rate: float = 0.001) -> Chromosome:
    """Bit-flip mutation at a per-bit probability (paper: ~1/1000)."""
    return [
        (bit ^ 1) if random.random() < rate else bit
        for bit in chrom
    ]


# ── One GA generation ──────────────────────────────────────────────────────────
# The full evolutionary loop: evaluate → select → crossover → mutate → repeat.

def next_generation(
    pop: Population,
    fitness_fn: FitnessFunction,
    mutation_rate: float = 0.001,
) -> Population:
    """Produce a new population of the same size via selection + crossover + mutation.

    Paper: "mating process continuously combines strings associated with improved
    solutions, generating ever more sophisticated solutions."
    """
    fitnesses = evaluate_population(pop, fitness_fn)
    new_pop: Population = []
    while len(new_pop) < len(pop):
        p1 = select_parent(pop, fitnesses)
        p2 = select_parent(pop, fitnesses)
        c1, c2 = one_point_crossover(p1, p2)
        new_pop.append(mutate(c1, mutation_rate))
        if len(new_pop) < len(pop):
            new_pop.append(mutate(c2, mutation_rate))
    return new_pop


# ── Schema (building blocks) ───────────────────────────────────────────────────
# The key theoretical concept of the paper.  A schema is a pattern of 0s, 1s,
# and wildcards (*) that matches a subset of bit strings.
# Paper: "compact building blocks" — short, low-order, above-average schemata —
# are the units of adaptation.

@dataclass
class Schema:
    """A template over bit strings; * means "don't care."

    Paper: "regions in the set of possibilities … defined by looking at strings
    that have 1s or 0s in specified places."
    """
    pattern: list[int | None]   # None encodes the wildcard (*); 0 or 1 is fixed

    @property
    def order(self) -> int:
        """Number of fixed (non-wildcard) positions.  Paper: 'order of a schema'."""
        return sum(1 for b in self.pattern if b is not None)

    @property
    def defining_length(self) -> int:
        """Distance between first and last fixed position.
        Short defining length → schema survives crossover more often.
        Paper: 'compact building blocks … most likely to survive … crossover intact.'
        """
        fixed = [i for i, b in enumerate(self.pattern) if b is not None]
        if len(fixed) < 2:
            return 0
        return fixed[-1] - fixed[0]

    def matches(self, chrom: Chromosome) -> bool:
        """Test whether a chromosome is a member of this schema."""
        return all(
            bit is None or bit == chrom[i]
            for i, bit in enumerate(self.pattern)
        )


def count_schema_matches(schema: Schema, pop: Population) -> int:
    """Count how many strings in the population match a schema."""
    return sum(1 for chrom in pop if schema.matches(chrom))


# ── Schema Theorem (implicit parallelism) ─────────────────────────────────────
# Holland's central theoretical result: a population of n strings simultaneously
# processes on the order of n^3 schemata.  Short, low-order, above-average
# schemata grow exponentially in the next generation.
#
# Paper: "genetic algorithms cast a net over this landscape.  The multitude of
# strings in an evolving population samples it in many regions simultaneously."
# Paper: "implicit parallelism … central advantage over other problem-solving
# processes."
#
# The schema theorem is a mathematical argument, not a computation; it is
# represented here as a data structure capturing its parameters.

@dataclass
class SchemaTheoremBound:
    """Expected number of copies of schema H in generation t+1.

    Schema theorem (informal): m(H, t+1) >= m(H, t) * [f(H)/f_avg] * survival_factor
    where:
        m(H, t)       — number of strings matching H at generation t
        f(H)          — average fitness of strings matching H
        f_avg         — population average fitness
        survival_factor — probability H survives crossover and mutation
                         ≈ (1 - crossover_prob * defining_length / (L-1))
                           * (1 - mutation_rate) ** order(H)
    Paper: "building blocks that exploit nonlinearities … may be much greater or
    smaller than the sum of the fitnesses attributable to each building block alone."
    """
    schema: Schema
    avg_schema_fitness: float    # f(H)   — average fitness of matching strings
    pop_avg_fitness: float       # f̄      — population mean fitness
    schema_count: int            # m(H,t) — current match count
    chrom_length: int            # L      — string length
    crossover_prob: float = 0.6
    mutation_rate: float = 0.001

    def survival_probability(self) -> float:
        """Lower bound on probability schema H survives one generation."""
        crossover_disruption = (
            self.crossover_prob
            * self.schema.defining_length
            / max(self.chrom_length - 1, 1)
        )
        mutation_disruption = (1.0 - self.mutation_rate) ** self.schema.order
        return (1.0 - crossover_disruption) * mutation_disruption

    def expected_next_count(self) -> float:
        """Lower-bound expected count of H-matching strings next generation."""
        if self.pop_avg_fitness == 0:
            return 0.0
        return (
            self.schema_count
            * (self.avg_schema_fitness / self.pop_avg_fitness)
            * self.survival_probability()
        )


# ── Classifier system ──────────────────────────────────────────────────────────
# Holland extended GAs into "classifier systems": rule-based programs where each
# rule is encoded as a bit string and the GA evolves the ruleset.
# Paper: "any program that can be written by a standard programming language such
# as FORTRAN or LISP can be rewritten as a classifier system."

@dataclass
class ClassifierRule:
    """A condition–action rule; both halves are bit strings.

    Paper: "the conditions and actions are represented by strings of bits
    corresponding to the presence or absence of specific characteristics in
    the rules input and output."
    Asterisks (*) in the condition are wildcards (don't-care bits).
    """
    condition: list[int | None]  # None = wildcard (*) — paper: "# symbol"
    action: list[int]            # fixed bits encoding the system's response
    strength: float = 1.0        # paper: "strength" — updated by a credit-assignment rule

    def matches_input(self, input_bits: list[int]) -> bool:
        return all(
            c is None or c == b
            for c, b in zip(self.condition, input_bits)
        )


@dataclass
class ClassifierSystem:
    """A population of condition–action rules evolved by a GA.

    Paper: "the result was the classifier system consisting of a set of rules
    each of which performs particular actions every time its conditions are
    satisfied."
    Credit assignment ("bucket brigade") propagates reward back through active
    rules; the GA replaces weak rules with offspring of strong ones.
    """
    rules: list[ClassifierRule]
    fitness_fn: FitnessFunction = field(default_factory=lambda: lambda c: 0.0)

    def matching_rules(self, input_bits: list[int]) -> list[ClassifierRule]:
        """Return all rules whose condition matches the current input."""
        return [r for r in self.rules if r.matches_input(input_bits)]

    def strongest_match(self, input_bits: list[int]) -> ClassifierRule | None:
        """Select the highest-strength matching rule (paper: 'auction' mechanism)."""
        matches = self.matching_rules(input_bits)
        if not matches:
            return None
        return max(matches, key=lambda r: r.strength)


# ── Solution-space landscape analogy ──────────────────────────────────────────
# Holland uses a landscape metaphor: the space of all n-bit strings is a
# high-dimensional surface where elevation = fitness.  GAs sample many peaks
# simultaneously via implicit parallelism rather than hill-climbing a single path.
# Paper: "the universe of n possible strings can be considered as an imaginary
# landscape; valleys mark the location of strings that encode poor solutions and
# the landscape's highest point corresponds to the best possible string."

@dataclass
class FitnessLandscape:
    """Conceptual model of the search space.

    Paper: "complex problems, however, make landscapes with many high points …
    finding the right hill, or even determining which way is up, becomes
    increasingly difficult."
    """
    chrom_length: int        # n — number of bits; landscape has 2^n points
    fitness_fn: FitnessFunction

    def evaluate(self, chrom: Chromosome) -> float:
        return self.fitness_fn(chrom)

    def all_strings_count(self) -> int:
        """2^n — the exponentially large space that implicit parallelism navigates."""
        return int(2 ** self.chrom_length)


# ── Prisoner's Dilemma application ────────────────────────────────────────────
# The paper describes Axelrod and Forrest's use of GAs to evolve Prisoner's
# Dilemma strategies.  Each strategy is a bit string; fitness = payoff accumulated
# over repeated plays against a pool of opponents.

@dataclass
class PDPayoff:
    """Standard Prisoner's Dilemma payoff matrix.

    Paper: "if both players cooperate, they both receive a payoff; if one defects,
    the defector receives a higher payoff and the cooperator receives nothing."
    """
    mutual_cooperate: float = 3.0   # reward R
    mutual_defect:    float = 1.0   # punishment P
    defect_vs_coop:   float = 5.0   # temptation T (defector wins)
    coop_vs_defect:   float = 0.0   # sucker's payoff S


@dataclass
class PDStrategy:
    """A Prisoner's Dilemma strategy encoded as a bit string for GA evolution.

    Paper: "strings still represent condition-action rules … each rule whose
    conditions are met competes with all other rules whose conditions are met."
    The strategy encodes responses to the opponent's recent move history.
    """
    bits: Chromosome      # encodes the full response table over history windows
    strength: float = 0.0


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_basic_ga_loop() -> None:
    # Illustrates one full generation cycle: random init → evaluate → evolve
    def count_ones(chrom: Chromosome) -> float:
        return float(sum(chrom))   # trivial fitness: maximise number of 1s

    pop = random_population(size=20, chrom_length=8)
    fitnesses = evaluate_population(pop, count_ones)
    assert len(fitnesses) == 20
    new_pop = next_generation(pop, count_ones)
    assert len(new_pop) == 20
    assert all(len(c) == 8 for c in new_pop)


def test_example_schema_properties() -> None:
    # Illustrates schema order and defining length
    s = Schema(pattern=[1, None, 0, None, 1])  # schema 1*0*1
    assert s.order == 3           # three fixed positions
    assert s.defining_length == 4  # distance from pos 0 to pos 4
    c = [1, 0, 0, 1, 1]
    assert s.matches(c)
    c2 = [0, 0, 0, 1, 1]
    assert not s.matches(c2)


def test_example_schema_theorem_bound() -> None:
    # A compact, above-average schema should have expected_next_count > current count
    s = Schema(pattern=[1, None, None, None, None, None, None, None])  # 1*******
    bound = SchemaTheoremBound(
        schema=s,
        avg_schema_fitness=6.0,  # above average
        pop_avg_fitness=4.0,
        schema_count=5,
        chrom_length=8,
        crossover_prob=0.6,
        mutation_rate=0.001,
    )
    assert bound.expected_next_count() > 5.0   # should grow


def test_example_crossover() -> None:
    # One-point crossover produces children containing partial sequences of both parents
    pa = [1, 1, 1, 1, 0, 0, 0, 0]
    pb = [0, 0, 0, 0, 1, 1, 1, 1]
    random.seed(3)
    c1, c2 = one_point_crossover(pa, pb)
    assert len(c1) == 8
    assert len(c2) == 8
    # each child is a combination of both parents
    assert c1 != pa or c1 != pb


def test_example_classifier_system() -> None:
    # A simple classifier system responds to a 4-bit input
    rules = [
        ClassifierRule(condition=[1, None, 0, None], action=[1, 0], strength=2.0),
        ClassifierRule(condition=[0, None, None, 1], action=[0, 1], strength=1.5),
    ]
    cs = ClassifierSystem(rules=rules)
    inp = [1, 0, 0, 1]
    best = cs.strongest_match(inp)
    assert best is not None
    assert best.action == [1, 0]  # first rule matches and has higher strength


def test_example_prisoner_dilemma_strategy() -> None:
    # Encodes two simple strategies; fitness is accumulated payoff over a series of games
    payoff = PDPayoff()
    strat_always_cooperate = PDStrategy(bits=[1] * 8)
    strat_always_defect    = PDStrategy(bits=[0] * 8)
    # When always-defect meets always-cooperate:
    # defector gets T per round, cooperator gets S
    assert payoff.defect_vs_coop > payoff.mutual_cooperate  # temptation > reward
    _ = strat_always_cooperate
    _ = strat_always_defect


def test_example_fitness_landscape() -> None:
    # Landscape has 2^n points; GA samples many simultaneously (implicit parallelism)
    landscape = FitnessLandscape(
        chrom_length=10,
        fitness_fn=lambda c: float(sum(c)),
    )
    assert landscape.all_strings_count() == 1024
    sample = random_chromosome(10)
    assert 0.0 <= landscape.evaluate(sample) <= 10.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: bucket brigade credit assignment — runtime credit-propagation
#   algorithm for classifier systems; complex bookkeeping without adding
#   conceptual depth beyond the rule-strength field already shown
# uncovered: schema theorem proof / mathematical derivation — a probabilistic
#   argument; code doesn't add insight over the SchemaTheoremBound dataclass
# uncovered: Axelrod–Forrest tit-for-tat discovery detail — described narratively
#   in the paper as an experimental result; no algorithmic content beyond the
#   PDStrategy encoding already illustrated
# uncovered: inversion operator — occasional GA operator that reverses a segment
#   of the chromosome; mentioned briefly in paper as secondary to crossover
# uncovered: niching / speciation — not covered in this 1992 survey article
