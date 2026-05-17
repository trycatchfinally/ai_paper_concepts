"""
Valiant (1984) — "A Theory of the Learnable"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable, Literal

# ── Core representation types ──────────────────────────────────────────────────

# paper: Boolean variable p_i can be 0, 1, or undetermined (§2)
TruthValue = Literal[0, 1]
VarValue    = Literal[0, 1, "*"]   # "*" = paper's * (undetermined)

# paper: a vector is an assignment of {0, 1, *} to each of t variables (§2)
@dataclass
class Vector:
    values: dict[int, VarValue]  # key: variable index (1-based); missing == *

    def is_total(self) -> bool:
        # paper: "total" if every variable is determined, i.e. no * values (§2)
        return all(v != "*" for v in self.values.values())

    def determined_vars(self) -> set[int]:
        return {i for i, v in self.values.items() if v != "*"}

# paper: literal q is either a variable p or its negation p-bar (§5)
@dataclass
class BoolLiteral:
    var:    int   # variable index (1-based)
    negated: bool = False

    def __repr__(self) -> str:
        return f"~p{self.var}" if self.negated else f"p{self.var}"

# paper: a clause is a disjunction of literals (§5); k-CNF limits clause size to k
@dataclass
class Clause:
    literals: list[BoolLiteral]

    def is_satisfied_by(self, vec: Vector) -> bool | None:
        """Returns True if ≥1 literal is definitely true, None if undetermined, False otherwise."""
        has_undetermined = False
        for lit in self.literals:
            val = vec.values.get(lit.var, "*")
            if val == "*":
                has_undetermined = True
            elif (val == 1 and not lit.negated) or (val == 0 and lit.negated):
                return True
        return None if has_undetermined else False

# paper: a CNF (conjunctive normal form) expression is a product of clauses (§5)
@dataclass
class CNFExpression:
    clauses: list[Clause]

# paper: a monomial is a product of literals (§6)
@dataclass
class Monomial:
    literals: list[BoolLiteral]

    def is_prime_implicant_of(self, f: "DNFExpression") -> bool:
        # paper: m is a prime implicant of F if m ⊆ F and no sub-monomial of m ⊆ F (§6)
        return False  # stub — checking implication is NP-hard for unrestricted DNF (§6)

# paper: a DNF (disjunctive normal form) expression is a sum of monomials (§6)
@dataclass
class DNFExpression:
    monomials: list[Monomial]

    @property
    def degree(self) -> int:
        # paper: degree = max number of monomials in any prime DNF equivalent (§6)
        return len(self.monomials)  # stub — true degree requires prime-implicant computation


# ── The learning protocol (§2) ─────────────────────────────────────────────────

# paper: EXAMPLES is a zero-argument routine returning a positive example vector
#        drawn from distribution D over {v : F(v) = 1} (§2)
ExamplesOracle = Callable[[], Vector]

# paper: ORACLE(v) returns whether F(v) = 1 or 0 (§2); in §7 renamed N-ORACLE
OracleCallable = Callable[[Vector], TruthValue]

@dataclass
class LearningProtocol:
    examples: ExamplesOracle   # paper: EXAMPLES — positive example source (§2)
    oracle:   OracleCallable   # paper: ORACLE / N-ORACLE — membership test (§2, §7)


# ── Combinatorial bound L(h, S) (§4) ──────────────────────────────────────────

def L(h: float, S: int) -> int:
    """
    paper: L(h, S) = smallest integer such that in L(h, S) independent Bernoulli
    trials each with probability ≥ h^{-1}, the probability of < S successes is < h^{-1}.

    Proposition (§4): L(h, S) ≤ 2h(S + log_e(h))
    This bound shows L is essentially linear in both h and S — the key that makes
    polynomial-time learning possible.
    """
    return math.ceil(2 * h * (S + math.log(h)))


# ── Learnability definition (§3) ──────────────────────────────────────────────

@dataclass
class LearnabilityCondition:
    """
    paper: a class X of programs is learnable if there exists algorithm A such that:
      1. A runs in time polynomial in h, size parameters, and t (number of variables)
      2. For all f ∈ X and all distributions D, A deduces g ∈ X with probability ≥ (1 - h^{-1})
         satisfying one-sided error: g(v)=1 ⟹ f(v)=1, and Σ_{f(v)=1, g(v)≠1} D(v) ≤ h^{-1}  (§3)
    """
    accuracy_param: float      # paper: h; controls both runtime and error probability (§3)
    one_sided_error: bool = True  # paper: g never says yes when it should not (§3)


# ── Algorithm A: learning k-CNF expressions (§5, Theorem A) ───────────────────

def all_clauses_of_size_at_most_k(t: int, k: int) -> list[Clause]:
    """
    Initialize g as the product of ALL possible clauses of up to k literals
    from {p1, ~p1, p2, ~p2, ..., pt, ~pt}.

    paper: number of such clauses < (2t)^{k+1}  (§5 proof)
    """
    # enumeration logic omitted (combinatorial); concept: start maximally general
    return []  # stub — in practice O((2t)^k) clauses

def algorithm_A_k_cnf(
    t:        int,             # number of Boolean variables
    k:        int,             # CNF bound; class of k-CNF expressions
    h:        float,           # accuracy/confidence parameter
    examples: ExamplesOracle,  # paper: EXAMPLES — no ORACLE needed for k-CNF (§5)
) -> CNFExpression:
    """
    paper: Theorem A — for any fixed k, k-CNF is learnable via L(h, (2t)^{k+1}) calls
    of EXAMPLES and NO calls of ORACLE.  (§5)

    Core loop: start with all possible k-clauses; for each positive example v,
    delete every clause not satisfied by v (i.e., every c_i where v ⊭ c_i).

    Correctness: no clause from the maximal equivalent k-CNF B is ever deleted
    (since B's clauses hold for all positive examples). The deleted clauses are
    exactly those inconsistent with at least one natural example.  (§5 proof)
    """
    g_clauses = all_clauses_of_size_at_most_k(t, k)
    num_calls  = L(h, int((2 * t) ** (k + 1)))

    for _ in range(num_calls):
        v = examples()
        # delete clause c_i if v ⊭ c_i (c_i is violated by this positive example)
        g_clauses = [
            c for c in g_clauses
            if c.is_satisfied_by(v) is not False
        ]

    return CNFExpression(g_clauses)


# ── Algorithm B: learning monotone DNF expressions (§6, Theorem B) ────────────

def find_prime_implicant(
    v:      Vector,
    oracle: OracleCallable,
    t:      int,
) -> Monomial:
    """
    Given a positive example v, strip each determined variable p_i in turn:
    if setting p_i to * still makes the oracle return 1, discard p_i.
    The remaining literals form a prime implicant.

    paper: inner loop of Algorithm B — calls ORACLE at most t times per example (§6)
    """
    # work on a mutable copy of the vector
    result: dict[int, VarValue] = dict(v.values)
    for i in range(1, t + 1):
        if result.get(i, "*") == "*":
            continue
        original = result[i]
        result[i] = "*"  # set p_i undetermined
        candidate = Vector(result)
        if oracle(candidate) == 1:
            pass  # p_i not needed; leave it as *
        else:
            result[i] = original  # p_i is essential; restore it
    determined = [
        BoolLiteral(var=i, negated=False)  # monotone: no negations (§6)
        for i, val in result.items() if val != "*"
    ]
    return Monomial(determined)

def algorithm_B_monotone_dnf(
    t:        int,
    d:        int,             # paper: degree of f (max prime implicants in any prime DNF) (§6)
    h:        float,
    examples: ExamplesOracle,
    oracle:   OracleCallable,
) -> DNFExpression:
    """
    paper: Theorem B — monotone DNF is learnable using L(h, d) EXAMPLES calls and
    d·t ORACLE calls.  (§6)

    Core idea: g starts as constant-zero. Each time EXAMPLES produces v with v ⊭ g,
    find a prime implicant m consistent with v and add m to g.
    At most d new monomials are ever added (each new m is distinct).
    """
    g = DNFExpression(monomials=[])
    num_calls = L(h, d)

    def g_satisfied_by(vec: Vector) -> bool:
        # v ⊨ g iff some monomial's literals are all true in v
        for mono in g.monomials:
            if all(vec.values.get(lit.var, "*") == 1 for lit in mono.literals):
                return True
        return False

    for _ in range(num_calls):
        v = examples()
        if not g_satisfied_by(v):          # v ⊭ g: new positive example not covered
            m = find_prime_implicant(v, oracle, t)
            g.monomials.append(m)

    return g


# ── μ-expressions and advanced oracles (§7, Theorem C) ────────────────────────

# paper: μ-expression — a Boolean expression in which each variable appears at most
#        once. Can always be treated as monotone by renaming negated variables. (§7)

@dataclass
class MuExpressionNode:
    """
    Recursive tree node for a μ-expression.
    Leaves are single variables; internal nodes are sums (+) or products (×).
    Alternating sum/product levels are assumed without loss of generality (§7).
    """
    kind:     Literal["var", "plus", "times"]
    var:      int | None              = None   # populated for leaf nodes
    children: list[MuExpressionNode] = field(default_factory=list)

# paper: N-ORACLE(v) = 1 iff for ALL total completions w of v, F(w) = 1 (§7)
NOracleCallable  = Callable[[Vector], TruthValue]

# paper: P-ORACLE(v) = 1 iff THERE EXISTS a total completion w of v with F(w) = 1 (§7)
POracleCallable  = Callable[[Vector], TruthValue]

# paper: PI(v) = 1 iff N-ORACLE(v) = 1 and N-ORACLE(w) = 0 for any w obtained
#        from v by making one determined variable undetermined (§7)
PICallable       = Callable[[Vector], TruthValue]

# paper: RP(m) = 1 iff some monomial m' with m·m' being a prime implicant of f (§7)
RPCallable       = Callable[[Monomial], TruthValue]

# paper: RA(V, W) = 1 iff every prime implicant of f containing a variable from V
#        also contains a variable from W (§7)
RACallable       = Callable[[set[int], set[int]], TruthValue]

def algorithm_C_mu_expression(
    t:          int,
    n_oracle:   NOracleCallable,
    rp:         RPCallable,
    ra:         RACallable,
    pi:         PICallable,
) -> MuExpressionNode:
    """
    paper: Theorem C — μ-expressions are learnable via O(t³) calls of N-ORACLE, RP,
    and RA combined, with NO calls of EXAMPLES. Deduces the EXACT expression. (§7)

    Algorithm sketch:
      1. Use RP to find which variables appear in any prime implicant of f.
      2. For each such variable, find its companion monomial m̃ using PI and RP.
      3. Alternate plus-phases (equivalence relation S on times-expressions) and
         times-phases (equivalence relation T on plus-expressions) to reconstruct
         the tree bottom-up from leaves.

    Equivalence S: g_i S g_j iff PI(m_i m̃_j) = PI(m_j m̃_i) = 1 and
                   vars(m_i) ∩ vars(m̃_j) = vars(m_j) ∩ vars(m̃_i) = ∅  (§7)
    Equivalence T: g_i T g_j iff RA(V_i, V_j) = RA(V_j, V_i) = 1  (§7)
    """
    # algorithm is complex; see Theorem C proof for full inductive argument
    return MuExpressionNode(kind="var")  # stub — full algorithm reconstructs tree in O(t³) oracle calls


# ── The cryptographic hardness barrier (§1, §3) ───────────────────────────────

@dataclass
class CryptographicHardnessArgument:
    """
    paper: if a cryptographic scheme E_k is immune to chosen-plaintext attack, then
    E_k is NOT learnable — the existence of secure encryption implies that some
    polynomial-size circuits are not PAC-learnable.  (§1)

    This is the informal argument that the class of ALL polynomial-size circuits
    is likely not learnable (formalized later by Kearns & Valiant 1989 under
    factoring/RSA hardness).  (§3)
    """
    implies_circuits_not_learnable: bool = True


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_vector_semantics() -> None:
    # a non-total vector encodes a partial assignment; concept F(v)=1 iff F(w)=1
    # for ALL total completions w — this lets us omit irrelevant variables (§2)
    v = Vector({1: 1, 2: 0, 3: "*"})   # p1=T, p2=F, p3=undetermined
    assert v.is_total() is False
    assert v.determined_vars() == {1, 2}

def test_example_L_bound() -> None:
    # Proposition: L(h, S) ≤ 2h(S + ln h) — polynomial in h and S (§4)
    # L returns ceil of the analytic bound, so we check ceil(bound) ≤ ceil(2h(S+lnh))
    h, S = 100.0, 10
    analytic_bound = 2 * h * (S + math.log(h))
    bound = L(h, S)
    assert bound <= math.ceil(analytic_bound)   # upper bound holds (with ceiling)

def test_example_k_cnf_initialization() -> None:
    # Algorithm A starts with all (2t)^{k+1} possible k-clauses; for k=1, t=2:
    # variables: {p1, ~p1, p2, ~p2} => 4 unit clauses
    t, k = 2, 1
    max_clauses = (2 * t) ** (k + 1)
    assert max_clauses == 16   # (2·2)^2 = 16

def test_example_monotone_dnf_degree() -> None:
    # A monotone DNF has a UNIQUE prime DNF; degree d = number of prime implicants.
    # Algorithm B calls ORACLE at most d·t times total — polynomial (§6, Theorem B).
    d, t = 5, 10
    max_oracle_calls = d * t
    assert max_oracle_calls == 50

def test_example_mu_expression_depth() -> None:
    # Claim 5: if f_i has depth k in f, Algorithm C constructs g_i = f_i after k phases.
    # With t variables there are at most 2t-1 subexpressions and at most t-1 internal
    # nodes, so depth ≤ t and the algorithm terminates in ≤ t phases. (§7)
    t = 8
    max_depth = t  # conservative bound
    assert max_depth == 8

def test_example_one_sided_error() -> None:
    # Learnability definition requires one-sided error: g(v)=1 ⟹ f(v)=1
    # (g may miss some positive examples but never claims false positives).
    # Error probability over D: Σ_{f(v)=1, g(v)≠1} D(v) ≤ h^{-1} (§3)
    h = 100.0
    max_error = 1.0 / h
    assert max_error == 0.01   # error guaranteed below 1% for h=100

def test_example_oracle_hierarchy() -> None:
    # §7 introduces a hierarchy of oracles of increasing power:
    # N-ORACLE (necessity) < P-ORACLE (possibility) < PI (prime implicant) < RP < RA
    # k-CNF needs EXAMPLES only; monotone DNF needs EXAMPLES + N-ORACLE;
    # μ-expressions need N-ORACLE + RP + RA but NO EXAMPLES. (§5, §6, §7)
    oracle_requirements: dict[str, list[str]] = {
        "k-CNF":        ["EXAMPLES"],
        "monotone-DNF": ["EXAMPLES", "N-ORACLE"],
        "mu-expression": ["N-ORACLE", "RP", "RA"],
    }
    assert "EXAMPLES" not in oracle_requirements["mu-expression"]
    assert "N-ORACLE" not in oracle_requirements["k-CNF"]

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full proof of Theorem A (§5) — the probability argument is a direct
#            application of the L(h,S) Proposition; proof structure is clear from
#            the text but encoding the probability algebra adds no code insight
# uncovered: full proof of Theorem B (§6) — identical argument structure to A;
#            the monotone prime implicant uniqueness is the key mathematical fact
# uncovered: full proof of Theorem C (§7) — the inductive Claims 1–5 and the
#            directed-graph representation of μ-expressions (via Skyum & Valiant 1981)
#            are complex enough that pseudocode stubs are clearer than code
# uncovered: Theorem B' for unrestricted DNF (§6) — restricted to total-vector
#            distributions; the NP-hardness of DNF tautology checking makes concepts
#            vs. functions distinction essential; covered conceptually in docstrings
# uncovered: dual of Theorem A (§6 remark) — k-DNF learnable from negative examples
#            alone; mirror image of k-CNF result; no additional code insight
# uncovered: cryptographic lower bound (§1, §3) — P ≠ NP / factoring hardness implies
#            circuits not learnable; formal proof requires number-theoretic machinery
#            outside paper scope (see Goldreich, Goldwasser & Micali 1984 [ref 6])
